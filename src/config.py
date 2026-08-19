"""配置加载与日志初始化，供 CLI (main.py) 与 GUI (gui.py) 共用。"""

import copy
import logging
import logging.handlers
import os
import sys

import yaml

logger = logging.getLogger("voice_record.config")

DEFAULT_CONFIG = {
    "audio": {"device": None, "samplerate": 16000, "channels": 1, "queue_maxsize": 100},
    "vad": {
        "threshold": 0.5,
        "min_silence_ms": 600,
        "max_utterance_s": 30,
        "pre_speech_ms": 300,
        "utterance_queue_maxsize": 20,
    },
    "asr": {
        "model_size": "medium",
        "compute_type": "int8",
        "language": None,
        "cpu_threads": 8,
        "retroactive_correction": True,
        "correction_backlog_threshold": 2,
    },
    "llm": {
        "enabled": True,
        "base_url": "http://localhost:1234/v1",
        "api_key": "lm-studio",
        "model": None,
        "batch_interval_s": 300,
        "batch_max_segments": 40,
        "request_timeout_s": 20,
    },
    "storage": {
        "db_path": "data/notes.db",
        "transcripts_dir": "data/transcripts",
        "captures_dir": "data/captures",
    },
    "logging": {"log_dir": "logs", "level": "INFO"},
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_secret(value: str) -> str:
    """支持在 config.yaml 里用 "env:VAR_NAME" 代替明文 key，接商业模型时真实 key 不用写进文件、
    也就不会被误提交进 git；不是 "env:" 开头就原样返回（本地 LM Studio 这种不校验 key 的场景直接写字符串即可）。"""
    if isinstance(value, str) and value.startswith("env:"):
        var_name = value[4:]
        resolved = os.environ.get(var_name)
        if resolved is None:
            logger.warning('config references "env:%s" but that environment variable is not set', var_name)
            return ""
        return resolved
    return value


def _resolve_secrets(config: dict) -> None:
    for section in ("llm", "vision"):
        section_cfg = config.get(section)
        if isinstance(section_cfg, dict) and "api_key" in section_cfg:
            section_cfg["api_key"] = resolve_secret(section_cfg["api_key"])


def load_config(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f) or {}
    else:
        user_config = {}
    config = _deep_merge(DEFAULT_CONFIG, user_config)
    _resolve_secrets(config)
    return config


def setup_logging(log_dir: str, level: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    root = logging.getLogger("voice_record")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    root.addHandler(console)

    file_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "voice_record.log"), maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)
