"""把采集/断句/转录/LLM后处理/存储 各阶段串起来，跑在各自的看门狗线程里。"""

import datetime
import logging
import os
import queue
import threading
import time

from silero_vad_lite import SileroVAD

from .asr_worker import AsrWorker
from .audio_capture import AudioCapture
from .llm_postprocess import LlmPostProcessor
from .storage import Storage
from .topic_tracker import TopicTracker
from .vad_segmenter import VadSegmenter

logger = logging.getLogger("voice_record.pipeline")


def _watchdog_loop(name: str, fn, stop_event: threading.Event, restart_delay: float = 2.0) -> None:
    while not stop_event.is_set():
        try:
            fn()
            break  # fn 自己在 stop_event 被设置时正常返回，不需要再重启
        except Exception:
            logger.exception("thread '%s' crashed, restarting in %.1fs", name, restart_delay)
            if stop_event.wait(restart_delay):
                break


class Pipeline:
    def __init__(
        self,
        config: dict,
        shared_asr_model=None,
        shared_storage: Storage | None = None,
        on_segment=None,
        on_topic=None,
        on_correction=None,
        title: str | None = None,
    ):
        self.config = config
        self.stop_event = threading.Event()
        self.session_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.on_segment = on_segment
        self.on_topic = on_topic
        self.on_correction = on_correction
        self.title = title
        self._last_segment_id: int | None = None

        storage_cfg = config["storage"]
        if shared_storage is not None:
            self.storage = shared_storage
            self._owns_storage = False
        else:
            self.storage = Storage(storage_cfg["db_path"], storage_cfg["transcripts_dir"])
            self._owns_storage = True

        audio_cfg = config["audio"]
        vad_cfg = config["vad"]
        asr_cfg = config["asr"]
        llm_cfg = config["llm"]
        topic_cfg = config.get("topic", {})

        self.vad = SileroVAD(audio_cfg["samplerate"])

        self.audio_q: "queue.Queue" = queue.Queue(maxsize=audio_cfg["queue_maxsize"])
        self.utterance_q: "queue.Queue" = queue.Queue(maxsize=vad_cfg["utterance_queue_maxsize"])
        self.raw_q: "queue.Queue" = queue.Queue(maxsize=500)
        self.llm_q: "queue.Queue" = queue.Queue(maxsize=500)
        self.topic_q: "queue.Queue" = queue.Queue(maxsize=500)

        self.capture = AudioCapture(
            samplerate=audio_cfg["samplerate"],
            blocksize=self.vad.window_size_samples,
            channels=audio_cfg["channels"],
            device=audio_cfg["device"],
            out_queue=self.audio_q,
        )

        self.segmenter = VadSegmenter(
            vad=self.vad,
            samplerate=audio_cfg["samplerate"],
            threshold=vad_cfg["threshold"],
            min_silence_ms=vad_cfg["min_silence_ms"],
            max_utterance_s=vad_cfg["max_utterance_s"],
            pre_speech_ms=vad_cfg["pre_speech_ms"],
            in_queue=self.audio_q,
            out_queue=self.utterance_q,
            stop_event=self.stop_event,
        )

        self.asr = AsrWorker(
            model_size=asr_cfg["model_size"],
            compute_type=asr_cfg["compute_type"],
            cpu_threads=asr_cfg["cpu_threads"],
            language=asr_cfg["language"],
            in_queue=self.utterance_q,
            out_queue=self.raw_q,
            stop_event=self.stop_event,
            model=shared_asr_model,
            hotwords_fn=self.storage.get_hotwords_string,
            topic_prompt_fn=lambda: (
                self.storage.get_latest_open_topic_summary(self.session_id)
                if self.topic is not None else None
            ),
            samplerate=audio_cfg["samplerate"],
            retroactive_correction=asr_cfg.get("retroactive_correction", True),
            correction_backlog_threshold=asr_cfg.get("correction_backlog_threshold", 2),
        )

        self.llm = LlmPostProcessor(
            base_url=llm_cfg["base_url"],
            api_key=llm_cfg["api_key"],
            model=llm_cfg["model"],
            batch_interval_s=llm_cfg["batch_interval_s"],
            batch_max_segments=llm_cfg["batch_max_segments"],
            request_timeout_s=llm_cfg["request_timeout_s"],
            in_queue=self.llm_q,
            storage=self.storage,
            session_id=self.session_id,
            stop_event=self.stop_event,
        ) if llm_cfg.get("enabled", True) else None

        self.topic = self._build_topic_tracker(topic_cfg)

        self._threads: list[threading.Thread] = []

    def _build_topic_tracker(self, topic_cfg: dict) -> "TopicTracker | None":
        if not topic_cfg.get("enabled", False):
            return None
        base_url = os.environ.get(topic_cfg.get("base_url_env", "OPENCODE_BASE_URL"))
        api_key = os.environ.get(topic_cfg.get("api_key_env", "OPENCODE_API_KEY"))
        if base_url and not base_url.rstrip("/").endswith("/v1"):
            # OpenAI 兼容客户端要求 base_url 指向带版本号的 API 根路径，
            # 但常见的服务商文档/环境变量里给的往往是不带 /v1 的站点根地址
            base_url = base_url.rstrip("/") + "/v1"
        if not base_url or not api_key:
            logger.warning(
                "topic tracking enabled in config but %s/%s env vars not set, skipping topic tracker",
                topic_cfg.get("base_url_env", "OPENCODE_BASE_URL"),
                topic_cfg.get("api_key_env", "OPENCODE_API_KEY"),
            )
            return None
        return TopicTracker(
            base_url=base_url,
            api_key=api_key,
            model=topic_cfg["model"],
            interval_s=topic_cfg.get("interval_s", 45),
            request_timeout_s=topic_cfg.get("request_timeout_s", 20),
            in_queue=self.topic_q,
            storage=self.storage,
            session_id=self.session_id,
            stop_event=self.stop_event,
            on_topic=self.on_topic,
            pricing=topic_cfg.get("pricing", {}),
        )

    def topic_usage(self) -> dict | None:
        return self.topic.usage_snapshot() if self.topic is not None else None

    def set_topic_model(self, model: str) -> None:
        if self.topic is not None:
            self.topic.model = model

    def _storage_bridge_run(self) -> None:
        """把 ASR 结果落盘，并转发给 LLM 后处理队列（队列满则跳过后处理，原文已保存不受影响）。

        ASR 现在发的是打了标记的元组：("new", ...) 是一条新转录；("correct", ...) 是回溯修正
        上一句（只回看一句），只更新那条已入库记录的 raw_text，不重新转发给 LLM 清洗/主题追踪——
        避免同一句话被重复计费/重复分析，也避免刚更新完立刻又被别的批次覆盖的竞态。
        """
        while not self.stop_event.is_set():
            try:
                kind, ts_start, ts_end, text = self.raw_q.get(timeout=0.5)
            except queue.Empty:
                continue

            if kind == "correct":
                if self._last_segment_id is None:
                    continue
                try:
                    self.storage.update_raw_text(self._last_segment_id, text)
                except Exception:
                    logger.exception("failed to apply retroactive correction to segment %d", self._last_segment_id)
                    continue
                if self.on_correction is not None:
                    try:
                        self.on_correction(self.session_id, self._last_segment_id, text)
                    except Exception:
                        logger.exception("on_correction callback failed")
                continue

            seg_id = self.storage.insert_segment(self.session_id, ts_start, ts_end, text)
            self._last_segment_id = seg_id
            hhmmss = datetime.datetime.fromtimestamp(ts_start).strftime("%H:%M:%S")
            print(f"[{hhmmss}] {text}", flush=True)

            if self.on_segment is not None:
                try:
                    self.on_segment(self.session_id, seg_id, ts_start, text)
                except Exception:
                    logger.exception("on_segment callback failed")

            if self.llm is not None:
                try:
                    self.llm_q.put_nowait((seg_id, ts_start, ts_end, text))
                except queue.Full:
                    logger.warning("llm queue full, segment %d will not be cleaned/summarized", seg_id)

            if self.topic is not None:
                try:
                    self.topic_q.put_nowait((seg_id, ts_start, ts_end, text))
                except queue.Full:
                    logger.warning("topic queue full, segment %d will not be included in topic tracking", seg_id)

    def queue_sizes(self) -> dict[str, int]:
        return {
            "audio": self.audio_q.qsize(),
            "utterance": self.utterance_q.qsize(),
            "raw": self.raw_q.qsize(),
            "llm": self.llm_q.qsize() if self.llm is not None else 0,
            "topic": self.topic_q.qsize() if self.topic is not None else 0,
        }

    def _spawn(self, name: str, fn) -> threading.Thread:
        t = threading.Thread(
            target=_watchdog_loop, args=(name, fn, self.stop_event), name=name, daemon=True
        )
        t.start()
        return t

    def start(self) -> None:
        self.storage.create_session(self.session_id, time.time(), self.title)
        self.capture.start()
        self._threads = [
            self._spawn("vad", self.segmenter.run),
            self._spawn("asr", self.asr.run),
            self._spawn("storage-bridge", self._storage_bridge_run),
        ]
        if self.llm is not None:
            self._threads.append(self._spawn("llm", self.llm.run))
        if self.topic is not None:
            self._threads.append(self._spawn("topic", self.topic.run))
        logger.info("pipeline started (session=%s)", self.session_id)

    def run_forever(self) -> None:
        self.start()
        try:
            while not self.stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            logger.info("shutdown requested (Ctrl+C)")
        finally:
            self.stop()

    def stop(self) -> None:
        if self.stop_event.is_set():
            return
        self.stop_event.set()
        self.capture.stop()
        for t in self._threads:
            t.join(timeout=10)
        self.storage.end_session(self.session_id, time.time())
        if self._owns_storage:
            self.storage.close()
        logger.info("pipeline stopped, all data flushed")
