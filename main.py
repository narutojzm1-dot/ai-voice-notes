"""本地AI听记系统 CLI 入口。

用法:
    python main.py list-devices
    python main.py start [--device N] [--config config.yaml]
"""

import argparse
import logging
import sys

# Windows 控制台默认代码页可能不是 UTF-8，强制标准输出/错误按 UTF-8 编码，避免中文转录乱码
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from src.audio_capture import list_devices
from src.config import load_config, setup_logging
from src.pipeline import Pipeline


def cmd_list_devices(_args: argparse.Namespace) -> None:
    print(list_devices())


def cmd_start(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.device is not None:
        config["audio"]["device"] = args.device

    setup_logging(config["logging"]["log_dir"], config["logging"]["level"])
    logger = logging.getLogger("voice_record.main")
    logger.info("starting voice_record pipeline, config=%s", args.config)

    pipeline = Pipeline(config, title=args.title)
    pipeline.run_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="本地AI听记系统")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-devices", help="列出可用的音频输入设备")

    start_parser = sub.add_parser("start", help="启动持续监听与转录")
    start_parser.add_argument("--device", type=int, default=None, help="麦克风设备序号（见 list-devices）")
    start_parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    start_parser.add_argument("--title", type=str, default=None, help="给这次录音起个标题（可不填）")

    args = parser.parse_args()
    if args.command == "list-devices":
        cmd_list_devices(args)
    elif args.command == "start":
        cmd_start(args)


if __name__ == "__main__":
    main()
