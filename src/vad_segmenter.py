"""用 silero-vad-lite 做流式端点检测，把连续音频流切成一句一句的语音片段。"""

import logging
import math
import queue
from collections import deque

import numpy as np
from silero_vad_lite import SileroVAD

logger = logging.getLogger("voice_record.vad_segmenter")


class VadSegmenter:
    def __init__(
        self,
        vad: SileroVAD,
        samplerate: int,
        threshold: float,
        min_silence_ms: int,
        max_utterance_s: float,
        pre_speech_ms: int,
        in_queue: "queue.Queue[tuple[float, np.ndarray]]",
        out_queue: "queue.Queue[tuple[float, float, np.ndarray]]",
        stop_event,
    ):
        self.vad = vad
        self.window_samples = vad.window_size_samples
        self.threshold = threshold
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.stop_event = stop_event

        frame_dur_s = self.window_samples / samplerate
        self.min_silence_frames = max(1, math.ceil((min_silence_ms / 1000) / frame_dur_s))
        self.max_utterance_frames = max(1, math.ceil(max_utterance_s / frame_dur_s))
        pre_speech_frames = max(1, math.ceil((pre_speech_ms / 1000) / frame_dur_s))
        self._pre_buffer: deque = deque(maxlen=pre_speech_frames)

    def _score(self, chunk: np.ndarray) -> float:
        if chunk.shape[0] != self.window_samples:
            # 最后一帧可能长度不足窗口大小，补零后再判断
            padded = np.zeros(self.window_samples, dtype=np.float32)
            padded[: chunk.shape[0]] = chunk
            chunk = padded
        chunk = np.ascontiguousarray(chunk, dtype=np.float32)
        return self.vad.process(memoryview(chunk.data))

    def _emit(self, frames: list, start_ts: float, end_ts: float) -> None:
        if not frames:
            return
        audio = np.concatenate([f[1] for f in frames])
        duration_s = end_ts - start_ts
        try:
            self.out_queue.put((start_ts, end_ts, audio), timeout=1.0)
        except queue.Full:
            logger.warning("utterance queue full, dropping a %.1fs utterance", duration_s)

    def run(self) -> None:
        speaking = False
        speech_frames: list = []
        silence_run = 0
        utt_start_ts = None
        last_ts = None

        while not self.stop_event.is_set():
            try:
                ts, chunk = self.in_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            self._pre_buffer.append((ts, chunk))
            last_ts = ts
            score = self._score(chunk)
            is_speech = score >= self.threshold

            if is_speech:
                if not speaking:
                    speaking = True
                    speech_frames = list(self._pre_buffer)
                    utt_start_ts = speech_frames[0][0]
                else:
                    speech_frames.append((ts, chunk))
                silence_run = 0
            elif speaking:
                speech_frames.append((ts, chunk))
                silence_run += 1
                if silence_run >= self.min_silence_frames:
                    self._emit(speech_frames, utt_start_ts, ts)
                    speaking = False
                    speech_frames = []
                    silence_run = 0

            if speaking and len(speech_frames) >= self.max_utterance_frames:
                self._emit(speech_frames, utt_start_ts, ts)
                speaking = False
                speech_frames = []
                silence_run = 0

        if speaking and speech_frames and last_ts is not None:
            self._emit(speech_frames, utt_start_ts, last_ts)
