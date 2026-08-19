"""定时把一批原始转录发给本地 LM Studio，做标点清洗 + 摘要；LM Studio 不可用时优雅降级（保留原始转录）。"""

import json
import logging
import queue
import time

from openai import OpenAI

from .llm_common import parse_json_response

logger = logging.getLogger("voice_record.llm_postprocess")

_SYSTEM_PROMPT = "你是一个语音转录文本整理助手，只输出要求的 JSON，不要输出多余内容。"

_USER_PROMPT_TEMPLATE = """以下是若干条语音转录原文，按顺序编号。请完成两件事：
1. 给每一条做标点符号/断句清洗，修正明显的错别字，但不要改变原意，不要合并或拆分条目，
   输出条数必须与输入条数完全一致。
2. 用中文写一段不超过150字的内容摘要；如果发现待办事项/行动项，请在摘要末尾单独列出。

严格按下面的 JSON 格式输出，不要输出任何其它文字（不要用 markdown 代码块包裹）：
{{"cleaned": ["第0条清洗后文本", "第1条清洗后文本", ...], "summary": "摘要文本"}}

原文：
{segments_text}
"""


class LlmPostProcessor:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str | None,
        batch_interval_s: float,
        batch_max_segments: int,
        request_timeout_s: float,
        in_queue: "queue.Queue[tuple[int, float, float, str]]",
        storage,
        session_id: str,
        stop_event,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.batch_interval_s = batch_interval_s
        self.batch_max_segments = batch_max_segments
        self.request_timeout_s = request_timeout_s
        self.in_queue = in_queue
        self.storage = storage
        self.session_id = session_id
        self.stop_event = stop_event

    def _resolve_model(self) -> str | None:
        if self.model:
            return self.model
        try:
            models = self.client.models.list()
            if models.data:
                resolved = models.data[0].id
                logger.info("auto-detected LM Studio model: %s", resolved)
                return resolved
        except Exception:
            pass
        logger.info("LM Studio not reachable / no model loaded, skipping this batch's cleanup")
        return None

    def _flush(self, pending: list) -> None:
        model = self._resolve_model()
        if model is None:
            return

        segments_text = "\n".join(f"[{i}] {raw_text}" for i, (_id, _s, _e, raw_text) in enumerate(pending))
        user_prompt = _USER_PROMPT_TEMPLATE.format(segments_text=segments_text)

        try:
            resp = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                timeout=self.request_timeout_s,
            )
            content = resp.choices[0].message.content or ""
        except Exception:
            logger.exception("LM Studio request failed, keeping raw text for %d segments", len(pending))
            return

        data = parse_json_response(content)
        if data is None:
            logger.warning("could not parse LLM JSON response: %s", content[:200])
            return

        cleaned_list = data.get("cleaned")
        if isinstance(cleaned_list, list) and len(cleaned_list) == len(pending):
            for (seg_id, _s, _e, _raw), cleaned in zip(pending, cleaned_list):
                try:
                    self.storage.update_cleaned(seg_id, str(cleaned))
                except Exception:
                    logger.exception("failed to write cleaned text for segment %s", seg_id)
        else:
            logger.warning(
                "LLM cleaned-text count mismatch (expected %d, got %s), skipping per-segment cleanup",
                len(pending), len(cleaned_list) if isinstance(cleaned_list, list) else None,
            )

        summary = data.get("summary")
        if summary:
            ts_start, ts_end = pending[0][1], pending[-1][2]
            try:
                self.storage.insert_summary(self.session_id, ts_start, ts_end, str(summary))
            except Exception:
                logger.exception("failed to store summary")

    def run(self) -> None:
        pending: list = []
        last_flush = time.time()
        while not self.stop_event.is_set():
            remaining = self.batch_interval_s - (time.time() - last_flush)
            try:
                item = self.in_queue.get(timeout=max(0.1, min(remaining, 1.0)))
                pending.append(item)
            except queue.Empty:
                pass

            now = time.time()
            should_flush = pending and (
                len(pending) >= self.batch_max_segments or now - last_flush >= self.batch_interval_s
            )
            if should_flush:
                self._flush(pending)
                pending = []
                last_flush = now

        if pending:
            self._flush(pending)
