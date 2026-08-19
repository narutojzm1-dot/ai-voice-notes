"""滚动主题追踪：把当前会话的转录不断划分成'话题时间块'。

同一个话题还在继续时，最新一块会被不断重新总结（覆盖式 UPDATE 同一行）；
一旦判断话题已经切换，前面的块就定型（status='closed'）不再改动，只滚动分析新话题块。
用 OpenCode Zen 上的模型做分析（OPENAI 兼容协议），服务不可用/超时/返回格式不对时
直接跳过这一轮，不影响转录主流程——这是本项目一贯的优雅降级原则。
"""

import logging
import queue
import time

from openai import OpenAI

from .llm_common import parse_json_response

logger = logging.getLogger("voice_record.topic_tracker")

_SYSTEM_PROMPT = (
    "你是一个语音记录的主题追踪助手。你会不断收到同一场录音里最新一段"
    "尚未定型的转录文字，任务是把这段文字划分成若干个话题时间块"
    "（大多数时候只有一个块，因为话题还在继续）。只输出要求的 JSON，不要输出多余内容。"
)

_USER_PROMPT_TEMPLATE = """上一个已经定型的话题（仅供参考，不需要重复概括）：
{prev_topic}

以下是本场录音里，从上一个话题结束到现在的转录片段，按顺序编号（编号从0开始）：
{segments_text}

同一时间段内，用户自己手动记下的真实笔记（如果有，可以当成比转录更可靠的线索来判断话题）：
{notes_text}

请把这些片段划分成 1 个或多个连续的话题块（按编号连续切分，不能跳跃或重叠，必须覆盖到最后一个编号）。
最后一个块视为"仍在继续、还未定型"；如果整段内容仍然是同一个话题，就只返回 1 个块。
每个块给一句不超过30字的中文主题概括。

严格按下面的 JSON 格式输出，不要输出任何其它文字（不要用 markdown 代码块包裹）：
{{"blocks": [{{"end_index": 该块最后一个编号(int), "summary": "该块主题概括"}}, ...]}}
"""


class TopicTracker:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        interval_s: float,
        request_timeout_s: float,
        in_queue: "queue.Queue[tuple[int, float, float, str]]",
        storage,
        session_id: str,
        stop_event,
        on_topic=None,
        pricing: dict | None = None,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.interval_s = interval_s
        self.request_timeout_s = request_timeout_s
        self.in_queue = in_queue
        self.storage = storage
        self.session_id = session_id
        self.stop_event = stop_event
        self.on_topic = on_topic
        # 模型每百万 token 的美元价格，key 是模型 ID；没配的模型费用显示不出来，只显示 token 数
        self.pricing = pricing or {}

        self._open_segments: list[tuple[int, float, float, str]] = []
        self._open_topic_id: int | None = None
        self._prev_topic_summary = "（无，这是本场录音的第一段）"
        self._seq = 0

        # 用量统计：self.model 运行中可能被 GUI 热切换，所以按"调用时用的模型"分开累加
        self._usage_by_model: dict[str, dict[str, int]] = {}
        self.call_count = 0

    def _record_usage(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        bucket = self._usage_by_model.setdefault(model, {"prompt_tokens": 0, "completion_tokens": 0})
        bucket["prompt_tokens"] += prompt_tokens
        bucket["completion_tokens"] += completion_tokens
        self.call_count += 1

    def usage_snapshot(self) -> dict:
        """cost_usd 只累加有配置价格的模型；cost_partial=True 表示还有用量来自没配价格的模型，
        显示的费用是"至少"这么多，不是精确总数（没配价格的模型没法凭空算出美元数）。"""
        total_prompt = sum(b["prompt_tokens"] for b in self._usage_by_model.values())
        total_completion = sum(b["completion_tokens"] for b in self._usage_by_model.values())
        total_cost = 0.0
        cost_partial = False
        priced_any = False
        for model, bucket in self._usage_by_model.items():
            price = self.pricing.get(model)
            if price is None:
                cost_partial = True
                continue
            priced_any = True
            total_cost += bucket["prompt_tokens"] / 1_000_000 * price.get("prompt", 0)
            total_cost += bucket["completion_tokens"] / 1_000_000 * price.get("completion", 0)
        return {
            "model": self.model,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
            "calls": self.call_count,
            "cost_usd": total_cost if priced_any else None,
            "cost_partial": cost_partial,
        }

    def _upsert_open_topic(self, ts_start: float, ts_end: float, summary: str) -> None:
        if self._open_topic_id is None:
            self._seq += 1
            self._open_topic_id = self.storage.create_topic(
                self.session_id, self._seq, ts_start, ts_end, summary
            )
        else:
            self.storage.update_topic(self._open_topic_id, ts_end, summary)
        if self.on_topic is not None:
            try:
                self.on_topic(self.session_id, False)
            except Exception:
                logger.exception("on_topic callback failed")

    def _close_topic(self, ts_start: float, ts_end: float, summary: str) -> None:
        if self._open_topic_id is None:
            self._seq += 1
            self._open_topic_id = self.storage.create_topic(
                self.session_id, self._seq, ts_start, ts_end, summary
            )
        self.storage.close_topic(self._open_topic_id, ts_end, summary)
        if self.on_topic is not None:
            try:
                self.on_topic(self.session_id, True)
            except Exception:
                logger.exception("on_topic callback failed")
        self._open_topic_id = None
        self._prev_topic_summary = summary

    def _notes_text_for_window(self, ts_start: float, ts_end: float) -> str:
        try:
            notes = self.storage.get_notes(self.session_id)
        except Exception:
            logger.exception("failed to load notes for topic analysis")
            return "（无）"
        in_window = [n for n in notes if ts_start <= n["ts"] <= ts_end]
        if not in_window:
            return "（无）"
        return "\n".join(
            f"- [{time.strftime('%H:%M:%S', time.localtime(n['ts']))}] {n['note_text']}"
            for n in in_window
        )

    def _analyze(self) -> None:
        if not self._open_segments:
            return

        segments_text = "\n".join(
            f"[{i}] {text}" for i, (_id, _s, _e, text) in enumerate(self._open_segments)
        )
        window_start = self._open_segments[0][1]
        window_end = self._open_segments[-1][2]
        notes_text = self._notes_text_for_window(window_start, window_end)
        user_prompt = _USER_PROMPT_TEMPLATE.format(
            prev_topic=self._prev_topic_summary, segments_text=segments_text, notes_text=notes_text
        )

        model = self.model  # 调用期间可能被 GUI 热切换，固定住这次调用实际用的模型名，用量记账要对得上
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
            if resp.usage is not None:
                self._record_usage(model, resp.usage.prompt_tokens, resp.usage.completion_tokens)
        except Exception:
            logger.exception("topic-tracker LLM request failed, skipping this round")
            return

        data = parse_json_response(content)
        if not data:
            logger.warning("topic-tracker could not parse LLM JSON response: %s", content[:200])
            return

        blocks = data.get("blocks")
        if not isinstance(blocks, list) or not blocks:
            logger.warning("topic-tracker got malformed blocks: %s", content[:200])
            return

        n = len(self._open_segments)
        last_end = -1
        parsed_blocks: list[tuple[int, str]] = []
        for b in blocks:
            try:
                end_index = int(b["end_index"])
                summary = str(b["summary"]).strip()
            except (KeyError, TypeError, ValueError):
                continue
            if end_index <= last_end or end_index >= n or not summary:
                continue
            parsed_blocks.append((end_index, summary))
            last_end = end_index
        if not parsed_blocks:
            return
        if parsed_blocks[-1][0] != n - 1:
            # 模型没有覆盖到最后一条，强制把最后一块的终点补到末尾，避免丢内容
            last_idx, last_summary = parsed_blocks[-1]
            parsed_blocks[-1] = (n - 1, last_summary)

        start_idx = 0
        for i, (end_idx, summary) in enumerate(parsed_blocks):
            block_segments = self._open_segments[start_idx : end_idx + 1]
            ts_start = block_segments[0][1]
            ts_end = block_segments[-1][2]
            is_last = i == len(parsed_blocks) - 1
            if is_last:
                self._upsert_open_topic(ts_start, ts_end, summary)
            else:
                self._close_topic(ts_start, ts_end, summary)
            start_idx = end_idx + 1

        if len(parsed_blocks) > 1:
            new_window_start = parsed_blocks[-2][0] + 1
            self._open_segments = self._open_segments[new_window_start:]

    def run(self) -> None:
        last_analysis = time.time()
        new_since_last = 0
        while not self.stop_event.is_set():
            remaining = self.interval_s - (time.time() - last_analysis)
            try:
                item = self.in_queue.get(timeout=max(0.1, min(remaining, 1.0)))
                self._open_segments.append(item)
                new_since_last += 1
            except queue.Empty:
                pass

            now = time.time()
            if new_since_last > 0 and now - last_analysis >= self.interval_s:
                self._analyze()
                last_analysis = now
                new_since_last = 0

        if self._open_segments:
            self._analyze()
