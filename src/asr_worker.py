"""用 faster-whisper 把语音片段转成文字。"""

import logging
import queue

import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger("voice_record.asr_worker")


class AsrWorker:
    def __init__(
        self,
        model_size: str,
        compute_type: str,
        cpu_threads: int,
        language: str | None,
        in_queue: "queue.Queue[tuple[float, float, np.ndarray]]",
        out_queue: "queue.Queue[tuple[str, float, float, str]]",
        stop_event,
        model: WhisperModel | None = None,
        hotwords_fn=None,
        topic_prompt_fn=None,
        samplerate: int = 16000,
        retroactive_correction: bool = True,
        correction_backlog_threshold: int = 2,
    ):
        if model is not None:
            self.model = model
        else:
            logger.info("loading faster-whisper model %s (compute_type=%s)...", model_size, compute_type)
            self.model = WhisperModel(
                model_size, device="cpu", compute_type=compute_type, cpu_threads=cpu_threads
            )
            logger.info("faster-whisper model loaded")
        self.language = language
        self.in_queue = in_queue
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.hotwords_fn = hotwords_fn
        # 当前话题摘要（云端主题追踪功能产出的，本地专有名词表以外的另一路上下文提示）；
        # 不开主题追踪时这个恒为 None，转录行为跟没有这个功能时完全一样
        self.topic_prompt_fn = topic_prompt_fn
        self.samplerate = samplerate
        # 回溯修正要多解码一次，约等于给每句话多花一倍算力；如果待转录的 utterance 已经堆积
        # （说话比转录快），就临时跳过修正只做正常转录，优先保证不掉队——基础转录能跟上是硬要求，
        # 回溯修正是加分项，两者冲突时让后者让路
        self.retroactive_correction = retroactive_correction
        self.correction_backlog_threshold = correction_backlog_threshold

    def _transcribe(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        # 专有名词表/当前话题摘要随时可能变化，这里每次转录都实时读取，不在启动时做快照
        hotwords = self.hotwords_fn() if self.hotwords_fn is not None else None
        initial_prompt = self.topic_prompt_fn() if self.topic_prompt_fn is not None else None
        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            multilingual=self.language is None,
            vad_filter=False,
            beam_size=5,
            condition_on_previous_text=False,
            hotwords=hotwords or None,
            initial_prompt=initial_prompt or None,
        )
        # faster-whisper 自己会按语义/停顿把一段话切成多个 segment（各带相对该音频片段的起止时间），
        # 之前这里把它们拼成一整段字符串导致转录看起来完全没有分句；改成保留原生分句逐条输出
        result = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                result.append((seg.start, seg.end, text))
        return result

    def _emit(self, kind: str, ts_start: float, ts_end: float, text: str) -> None:
        try:
            self.out_queue.put((kind, ts_start, ts_end, text), timeout=1.0)
        except queue.Full:
            logger.warning("raw-transcript queue full, dropping %s event: %s", kind, text[:50])

    def _try_correct(self, prev: dict, next_sent_audio: np.ndarray) -> None:
        """把[上一句音频 + 当前句音频]合起来重新解码一次：多一点声学上下文，
        有机会把上一句里原本听岔的词修正过来。只回看一句，不做更大范围的回溯，控制成本。"""
        if prev["audio"].size == 0 or next_sent_audio.size == 0:
            return
        combined = np.concatenate([prev["audio"], next_sent_audio])
        try:
            combined_sentences = self._transcribe(combined)
        except Exception:
            logger.exception("retroactive re-decode failed, keeping original text for previous sentence")
            return
        boundary_s = len(prev["audio"]) / self.samplerate
        corrected_parts = [text for rel_start, _rel_end, text in combined_sentences if rel_start < boundary_s]
        corrected_text = " ".join(corrected_parts).strip()
        if corrected_text and corrected_text != prev["text"].strip():
            self._emit("correct", prev["abs_start"], prev["abs_end"], corrected_text)

    def run(self) -> None:
        prev: dict | None = None
        while not self.stop_event.is_set():
            try:
                start_ts, end_ts, audio = self.in_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            duration_s = end_ts - start_ts
            if duration_s < 0.2 or audio.size == 0:
                continue

            try:
                sentences = self._transcribe(audio)
            except Exception:
                logger.exception("ASR transcription failed for a %.1fs utterance, skipping", duration_s)
                continue

            for rel_start, rel_end, text in sentences:
                abs_start = start_ts + rel_start
                abs_end = start_ts + rel_end
                sent_audio = audio[int(rel_start * self.samplerate) : int(rel_end * self.samplerate)]

                if prev is not None and self.retroactive_correction:
                    if self.in_queue.qsize() <= self.correction_backlog_threshold:
                        self._try_correct(prev, sent_audio)
                    else:
                        logger.debug(
                            "utterance queue backlog (%d) over threshold, skipping retroactive "
                            "correction this round to catch up", self.in_queue.qsize(),
                        )

                self._emit("new", abs_start, abs_end, text)
                prev = {"audio": sent_audio, "abs_start": abs_start, "abs_end": abs_end, "text": text}
