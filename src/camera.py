"""本地摄像头检测与单帧截图（不做常驻预览流，用一次开一次关，降低复杂度也避免占着摄像头）。"""

import logging

import cv2
import numpy as np

logger = logging.getLogger("voice_record.camera")


def detect_camera(index: int = 0) -> bool:
    try:
        cap = cv2.VideoCapture(index)
        ok = cap.isOpened()
        if ok:
            ok, _frame = cap.read()
        cap.release()
        return ok
    except Exception:
        logger.exception("camera detection failed")
        return False


def capture_frame(index: int = 0, warmup_frames: int = 2) -> np.ndarray | None:
    """返回 RGB 顺序的 numpy 数组；失败返回 None。"""
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            logger.warning("camera %d could not be opened", index)
            return None
        # 部分摄像头刚打开的头几帧曝光/白平衡还没稳定，丢弃几帧再取
        for _ in range(warmup_frames):
            cap.read()
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            logger.warning("camera %d returned no frame", index)
            return None
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        logger.exception("camera capture failed")
        return None
    finally:
        cap.release()
