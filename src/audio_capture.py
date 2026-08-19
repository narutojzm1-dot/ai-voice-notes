"""持续从麦克风采集音频，切成固定大小的帧放入队列。"""

import logging
import queue
import time

import numpy as np
import sounddevice as sd

logger = logging.getLogger("voice_record.audio_capture")


def list_devices() -> str:
    return str(sd.query_devices())


class AudioCapture:
    """用 sounddevice 持续采集麦克风，回调函数只做入队，不做重活。"""

    def __init__(self, samplerate: int, blocksize: int, channels: int,
                 device: int | None, out_queue: "queue.Queue[tuple[float, np.ndarray]]"):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.channels = channels
        self.device = device
        self.out_queue = out_queue
        self._stream: sd.InputStream | None = None
        self._dropped_frames = 0

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.warning("audio stream status: %s", status)
        chunk = indata[:, 0].copy() if self.channels == 1 else indata.copy()
        try:
            self.out_queue.put_nowait((time.time(), chunk))
        except queue.Full:
            # 采集回调绝不能阻塞：队列满了就丢最早的一帧，保证麦克风持续被读取
            self._dropped_frames += 1
            if self._dropped_frames % 50 == 1:
                logger.warning("audio queue full, dropped %d frames so far (downstream too slow?)",
                                self._dropped_frames)
            try:
                self.out_queue.get_nowait()
                self.out_queue.put_nowait((time.time(), chunk))
            except queue.Empty:
                pass

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            channels=self.channels,
            dtype="float32",
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()
        logger.info("audio capture started (device=%s, samplerate=%d, blocksize=%d)",
                    self.device, self.samplerate, self.blocksize)

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            logger.info("audio capture stopped")
