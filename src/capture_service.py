"""摄像头拍摄和手机上传共用的统一处理入口：存图 -> 视觉模型识别 -> 识别出的专有名词计入术语表。"""

import io
import logging
import os
import threading
import time

from PIL import Image

from .vision_analyzer import analyze_image

logger = logging.getLogger("voice_record.capture_service")


class CaptureService:
    def __init__(
        self,
        storage,
        captures_dir: str,
        vision_cfg: dict,
        get_active_session_id,
        on_result=None,
    ):
        self.storage = storage
        self.captures_dir = captures_dir
        self.vision_cfg = vision_cfg
        self.get_active_session_id = get_active_session_id
        self.on_result = on_result

    def submit_image(self, image, source: str) -> tuple[bool, str]:
        """image: np.ndarray（RGB，来自摄像头）或 bytes（来自手机上传的原始图片文件内容）。
        返回 (是否成功提交, 给用户看的提示文字)。"""
        session_id = self.get_active_session_id()
        if not session_id:
            return False, "当前没有正在进行的录音，请先在电脑端开始录音"

        ts = time.time()
        session_dir = os.path.join(self.captures_dir, session_id)
        try:
            os.makedirs(session_dir, exist_ok=True)
            image_path = os.path.join(session_dir, f"{int(ts * 1000)}.png")
            if isinstance(image, (bytes, bytearray)):
                pil_img = Image.open(io.BytesIO(image)).convert("RGB")
            else:
                pil_img = Image.fromarray(image)
            pil_img.save(image_path, format="PNG")
        except Exception:
            logger.exception("failed to save capture image (source=%s)", source)
            return False, "图片保存失败，请重试"

        try:
            capture_id = self.storage.create_capture(session_id, ts, image_path, source)
        except Exception:
            logger.exception("failed to record capture in storage")
            return False, "记录截图失败，请重试"

        if not self.vision_cfg.get("enabled", True):
            self.storage.update_capture_result(capture_id, None, "skipped")
            self._notify(session_id, capture_id)
            return True, "已保存（未开启图片识别）"

        threading.Thread(
            target=self._process, args=(session_id, capture_id, image_path), daemon=True
        ).start()
        return True, "已上传，正在识别…"

    def _process(self, session_id: str, capture_id: int, image_path: str) -> None:
        vcfg = self.vision_cfg
        result = None
        try:
            result = analyze_image(
                image_path,
                base_url=vcfg["base_url"],
                api_key=vcfg["api_key"],
                model=vcfg.get("model"),
                request_timeout_s=vcfg.get("request_timeout_s", 30),
            )
        except Exception:
            logger.exception("vision analysis crashed for capture %d", capture_id)

        if result is None:
            try:
                self.storage.update_capture_result(capture_id, None, "failed")
            except Exception:
                logger.exception("failed to mark capture %d as failed", capture_id)
        else:
            try:
                self.storage.update_capture_result(capture_id, result["description"], "done")
            except Exception:
                logger.exception("failed to save capture result for %d", capture_id)
            for term in result["terms"]:
                try:
                    self.storage.add_term(term, source="capture")
                except Exception:
                    logger.exception("failed to add extracted term: %s", term)

        self._notify(session_id, capture_id)

    def _notify(self, session_id: str, capture_id: int) -> None:
        if self.on_result is None:
            return
        try:
            self.on_result(session_id, capture_id)
        except Exception:
            logger.exception("on_result callback failed")
