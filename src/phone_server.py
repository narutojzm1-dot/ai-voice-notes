"""让手机在同一局域网内访问一个极简网页拍照上传，解决电脑没有摄像头/想直接用手机拍的场景。

没有做账号体系，只靠启动时随机生成的一次性 token 拼进 URL/二维码里做基础防护——
同一 WiFi 下的陌生设备如果不知道这个 token，访问首页/上传接口都会被拒绝（403）。
"""

import io
import ipaddress
import logging
import secrets
import socket
import threading

import qrcode
from flask import Flask, abort, request

logger = logging.getLogger("voice_record.phone_server")

_PAGE_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI听记 · 手机拍照</title>
<style>
body {{ font-family: -apple-system, "Microsoft YaHei", sans-serif; text-align: center;
       padding: 32px 20px; background: #faf7f2; color: #3e3f3a; }}
h1 {{ font-size: 20px; margin-bottom: 8px; }}
.status {{ margin: 16px 0; color: #55544f; font-size: 14px; }}
input[type=file] {{ font-size: 18px; padding: 14px 20px; }}
.msg {{ margin-top: 20px; font-weight: bold; font-size: 15px; }}
</style>
</head>
<body>
<h1>AI听记 · 手机拍照</h1>
<div class="status">{status}</div>
<form method="post" action="/upload?token={token}" enctype="multipart/form-data" id="f">
  <input type="file" name="photo" accept="image/*" capture="environment"
         onchange="document.getElementById('f').submit()">
</form>
<div class="msg">{message}</div>
</body>
</html>
"""


_BENCHMARK_RANGE = ipaddress.ip_network("198.18.0.0/15")  # RFC 2544 保留段，wintun 等 VPN 虚拟网卡常用这段


def _lan_ip_rank(ip: str) -> int:
    """越小越优先。VPN/虚拟网卡常见网段排到最后，避免生成一个手机连不上的地址。"""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return 99
    if addr.is_loopback or addr.is_link_local:
        return 99
    if addr in _BENCHMARK_RANGE:
        return 90
    if addr in ipaddress.ip_network("192.168.0.0/16"):
        return 0  # 家用路由器最常见的网段
    if addr in ipaddress.ip_network("10.0.0.0/8"):
        return 1
    if addr in ipaddress.ip_network("172.16.0.0/12"):
        return 2  # 也可能是 Docker/WSL 虚拟网卡，排在真实局域网段之后
    return 50


def get_lan_ip() -> str:
    """挑一个手机在同一 WiFi 下真的能连上的地址。

    电脑上如果同时有 VPN（比如 wintun 虚拟网卡）在跑，单纯用 UDP connect 探测出口网卡
    这种老办法会被 VPN 劫持默认路由，选出一个只有本机能用的虚拟地址（手机连不上，表现为 503/超时）。
    这里改成先枚举本机绑定的所有地址，按"像不像真实局域网段"排序，VPN 常用的基准测试保留段排最后。
    """
    candidates: list[str] = []
    try:
        _, _, addrs = socket.gethostbyname_ex(socket.gethostname())
        candidates = list(dict.fromkeys(addrs))
    except Exception:
        logger.exception("failed to enumerate local addresses")

    candidates.sort(key=_lan_ip_rank)
    if candidates and _lan_ip_rank(candidates[0]) < 90:
        return candidates[0]

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        if _lan_ip_rank(ip) < 90:
            return ip
    except Exception:
        pass
    finally:
        s.close()

    return candidates[0] if candidates else "127.0.0.1"


def make_qr_png_bytes(url: str) -> bytes:
    img = qrcode.make(url)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class PhoneUploadServer:
    def __init__(self, capture_service, get_active_session_title, port: int = 8765):
        self.capture_service = capture_service
        self.get_active_session_title = get_active_session_title
        self.port = port
        self.token = secrets.token_urlsafe(8)
        self.app = Flask(__name__)
        self.app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB，防止异常大文件把内存打爆
        self._register_routes()
        self._thread: threading.Thread | None = None

    def _render(self, message: str = "") -> str:
        title = self.get_active_session_title()
        status = f"当前正在录音：{title}" if title else "当前没有正在进行的录音，请先在电脑端开始录音再拍照"
        return _PAGE_TEMPLATE.format(status=status, token=self.token, message=message)

    def _register_routes(self) -> None:
        app = self.app

        @app.get("/")
        def index():
            if request.args.get("token") != self.token:
                abort(403)
            return self._render()

        @app.post("/upload")
        def upload():
            if request.args.get("token") != self.token:
                abort(403)
            file = request.files.get("photo")
            if file is None or file.filename == "":
                return self._render("没有收到图片，请重试")
            try:
                image_bytes = file.read()
                ok, msg = self.capture_service.submit_image(image_bytes, source="phone")
            except Exception:
                logger.exception("phone upload handling failed")
                ok, msg = False, "处理失败，请重试"
            return self._render(msg)

    def url(self) -> str:
        return f"http://{get_lan_ip()}:{self.port}/?token={self.token}"

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=lambda: self.app.run(
                host="0.0.0.0", port=self.port, threaded=True, use_reloader=False, debug=False
            ),
            name="phone-upload-server",
            daemon=True,
        )
        self._thread.start()
        logger.info("phone upload server started on port %d", self.port)
