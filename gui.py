"""本地AI听记系统 GUI 入口：开始/停止录音、实时转录显示、历史录音列表。

用法:
    python gui.py [--config config.yaml]
"""

import argparse
import datetime
import io
import logging
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import scrolledtext, simpledialog

import ttkbootstrap as tb
from faster_whisper import WhisperModel
from PIL import Image, ImageTk

# Windows 控制台默认代码页可能不是 UTF-8，强制标准输出/错误按 UTF-8 编码，避免中文转录乱码
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from src.camera import capture_frame, detect_camera
from src.capture_service import CaptureService
from src.config import load_config, setup_logging
from src.phone_server import PhoneUploadServer, make_qr_png_bytes
from src.pipeline import Pipeline
from src.storage import Storage

logger = logging.getLogger("voice_record.gui")

_FONT_FAMILY = "Microsoft YaHei UI"
_STATUS_STYLE = {
    "ready": ("就绪", "success"),
    "loading": ("加载中...", "secondary"),
    "recording": ("● 录音中", "danger"),
    "stopping": ("正在停止...", "secondary"),
    "error": ("出错了", "danger"),
}
_TERM_SOURCE_LABEL = {"manual": "手动", "capture": "截图识别"}
_CAPTURE_STATUS_LABEL = {
    "pending": "识别中...", "done": "已识别", "failed": "识别失败", "skipped": "未识别",
}
_THUMB_SIZE = (72, 40)
_TOPIC_MODEL_CHOICES = [
    "deepseek-v4-flash-free", "mimo-v2.5-free", "ling-3.0-flash-free",
    "deepseek-v4-flash", "deepseek-v4-pro",
    "claude-haiku-4-5", "claude-sonnet-4-6", "gemini-3.5-flash-lite", "gemini-3-flash",
]


def _fmt_ts(ts: float | None) -> str:
    if ts is None:
        return "-"
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _session_display_title(row) -> str:
    return row["title"] or _fmt_ts(row["started_at"])


class App:
    def __init__(self, root: tb.Window, config: dict):
        self.root = root
        self.config = config
        self.ui_queue: "queue.Queue[tuple]" = queue.Queue()

        self.storage = Storage(
            config["storage"]["db_path"], config["storage"]["transcripts_dir"]
        )
        self.model: WhisperModel | None = None
        self.pipeline: Pipeline | None = None
        self.displayed_session_id: str | None = None
        self._session_row_ids: dict[str, str] = {}
        self._transcript_ts: dict[int, str] = {}
        self._note_row_ids: dict[str, int] = {}
        self._term_row_ids: dict[str, int] = {}
        self._capture_row_ids: dict[str, int] = {}
        self._capture_thumbnails: dict[int, "ImageTk.PhotoImage"] = {}
        self.camera_available = False
        self._qr_photo: "ImageTk.PhotoImage | None" = None

        self.capture_service = CaptureService(
            storage=self.storage,
            captures_dir=config["storage"]["captures_dir"],
            vision_cfg=config.get("vision", {}),
            get_active_session_id=lambda: self.pipeline.session_id if self.pipeline else None,
            on_result=self._on_capture_result,
        )
        phone_cfg = config.get("phone_upload", {})
        self.phone_server = PhoneUploadServer(
            self.capture_service,
            get_active_session_title=lambda: (
                (self.pipeline.title or self.pipeline.session_id) if self.pipeline else None
            ),
            port=phone_cfg.get("port", 8765),
        )
        if phone_cfg.get("enabled", True):
            self.phone_server.start()

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._set_status("loading")
        self.start_btn.config(state="disabled")
        threading.Thread(target=self._load_model, daemon=True).start()
        threading.Thread(target=self._detect_camera, daemon=True).start()

        self._refresh_sessions()
        self._refresh_terms()
        self.root.after(100, self._poll_ui_queue)

    # ---------- UI 构建 ----------

    def _build_ui(self) -> None:
        self.root.title("本地AI听记")
        self.root.minsize(860, 540)
        # 显式指定窗口出现位置：部分多显示器/虚拟桌面环境下，不带偏移量的 geometry
        # 会让窗口管理器把窗口放到屏幕外的离谱坐标（观察到过 -18286,-18286），
        # 这里锚定在主屏幕左上角附近，保证窗口一定落在可见区域内。
        self.root.geometry("1080x680+80+60")
        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(200, lambda: self.root.attributes("-topmost", False))
        self.root.focus_force()

        style = tb.Style()
        muted = style.colors.secondary
        style.configure("Header.TLabel", font=(_FONT_FAMILY, 17, "bold"))
        style.configure("Sub.TLabel", font=(_FONT_FAMILY, 10), foreground=muted)
        style.configure("Status.TLabel", font=(_FONT_FAMILY, 10, "bold"))
        style.configure("Treeview", font=(_FONT_FAMILY, 10), rowheight=28)
        style.configure("Treeview.Heading", font=(_FONT_FAMILY, 10, "bold"))
        style.configure("TLabelframe.Label", font=(_FONT_FAMILY, 11, "bold"))
        style.configure("TButton", font=(_FONT_FAMILY, 10))
        self._muted_color = muted

        outer = tb.Frame(self.root, padding=18)
        outer.pack(side="top", fill="both", expand=True)

        # ---- 顶部标题栏 ----
        top = tb.Frame(outer)
        top.pack(side="top", fill="x", pady=(0, 14))

        title_box = tb.Frame(top)
        title_box.pack(side="left")
        tb.Label(title_box, text="本地AI听记", style="Header.TLabel").pack(anchor="w")
        tb.Label(title_box, text="持续监听 · 本地转录 · 全程离线", style="Sub.TLabel").pack(anchor="w")

        controls = tb.Frame(top)
        controls.pack(side="right")

        self.queue_status_var = tk.StringVar(value="")
        self.queue_status_label = tb.Label(
            controls, textvariable=self.queue_status_var, style="Sub.TLabel"
        )
        self.queue_status_label.pack(side="left", padx=(0, 16))

        self.status_var = tk.StringVar(value="加载中...")
        self.status_label = tb.Label(
            controls, textvariable=self.status_var, style="Status.TLabel", bootstyle="secondary"
        )
        self.status_label.pack(side="left", padx=(0, 16))

        self.start_btn = tb.Button(
            controls, text="▶  开始录音", command=self._on_start_clicked,
            bootstyle="success", width=13,
        )
        self.start_btn.pack(side="left", padx=(0, 8))

        self.stop_btn = tb.Button(
            controls, text="■  停止录音", command=self._on_stop_clicked,
            bootstyle="danger-outline", width=13, state="disabled",
        )
        self.stop_btn.pack(side="left", padx=(0, 8))

        self.capture_btn = tb.Button(
            controls, text="📷 拍摄", command=self._on_capture_clicked,
            bootstyle="info-outline", width=9, state="disabled",
        )
        self.capture_btn.pack(side="left", padx=(0, 8))

        self.phone_btn = tb.Button(
            controls, text="📱 手机拍照", command=self._on_phone_clicked,
            bootstyle="info-outline", width=11,
        )
        self.phone_btn.pack(side="left")

        # ---- 主体：左录音列表 + 右转录内容 ----
        body = tb.Panedwindow(outer, orient="horizontal")
        body.pack(side="top", fill="both", expand=True)

        left = tb.Labelframe(body, text="  录音记录  ", padding=12, bootstyle="secondary")
        body.add(left, weight=1)

        tree_container = tb.Frame(left)
        tree_container.pack(side="top", fill="both", expand=True)

        columns = ("title", "status", "count")
        self.session_tree = tb.Treeview(
            tree_container, columns=columns, show="headings", selectmode="browse", bootstyle="secondary"
        )
        self.session_tree.heading("title", text="标题")
        self.session_tree.heading("status", text="状态")
        self.session_tree.heading("count", text="段数")
        self.session_tree.column("title", width=150)
        self.session_tree.column("status", width=64, anchor="center")
        self.session_tree.column("count", width=48, anchor="center")
        self.session_tree.tag_configure("recording", foreground="#d9534f")
        self.session_tree.pack(side="left", fill="both", expand=True)
        self.session_tree.bind("<<TreeviewSelect>>", self._on_session_selected)

        tree_scroll = tb.Scrollbar(
            tree_container, orient="vertical", command=self.session_tree.yview, bootstyle="round"
        )
        self.session_tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side="right", fill="y")

        rename_row = tb.Frame(left)
        rename_row.pack(side="bottom", fill="x", pady=(8, 0))
        self.rename_btn = tb.Button(
            rename_row, text="重命名", command=self._on_rename_clicked,
            bootstyle="secondary-outline", state="disabled",
        )
        self.rename_btn.pack(side="left", fill="x", expand=True)

        transcript_frame = tb.Labelframe(body, text="  实时转录  ", padding=12, bootstyle="primary")
        body.add(transcript_frame, weight=3)

        self.transcript_text = scrolledtext.ScrolledText(
            transcript_frame, wrap="word", state="disabled", font=(_FONT_FAMILY, 11),
            borderwidth=0, highlightthickness=0, padx=6, pady=6,
        )
        self.transcript_text.tag_configure("ts", foreground=muted, font=(_FONT_FAMILY, 9))
        self.transcript_text.tag_configure("body", font=(_FONT_FAMILY, 11), spacing3=8)
        self.transcript_text.tag_configure(
            "corrected", font=(_FONT_FAMILY, 11), spacing3=8, foreground=style.colors.warning
        )
        self.transcript_text.pack(side="top", fill="both", expand=True)

        # 主题追踪是纯展示（不需要人工操作），单独常驻在上方；人工记录/专有名词/画面记录
        # 都需要手动操作（记录、改名词、拍照），放一组标签页里，跟"只看"的主题追踪分开
        right = tb.Panedwindow(body, orient="vertical")
        body.add(right, weight=2)

        # ---- 主题追踪（常驻，纯展示）----
        topics_frame = tb.Labelframe(right, text="  主题追踪  ", padding=12, bootstyle="info")
        right.add(topics_frame, weight=1)

        topics_header = tb.Frame(topics_frame)
        topics_header.pack(side="top", fill="x", pady=(0, 8))
        tb.Label(topics_header, text="模型", style="Sub.TLabel").pack(side="left", padx=(0, 6))
        self.topic_model_var = tk.StringVar(value="")
        self.topic_model_combo = tb.Combobox(
            topics_header, textvariable=self.topic_model_var, width=20,
            values=_TOPIC_MODEL_CHOICES, state="disabled", bootstyle="info",
        )
        self.topic_model_combo.pack(side="left")
        self.topic_model_combo.bind("<<ComboboxSelected>>", self._on_topic_model_change)
        self.topic_model_combo.bind("<Return>", self._on_topic_model_change)

        self.topic_usage_var = tk.StringVar(value="")
        tb.Label(topics_header, textvariable=self.topic_usage_var, style="Sub.TLabel").pack(
            side="left", padx=(10, 0)
        )

        self.topics_text = scrolledtext.ScrolledText(
            topics_frame, wrap="word", state="disabled", font=(_FONT_FAMILY, 10),
            borderwidth=0, highlightthickness=0, padx=6, pady=6,
        )
        self.topics_text.tag_configure("ts", foreground=muted, font=(_FONT_FAMILY, 9))
        self.topics_text.tag_configure("body", font=(_FONT_FAMILY, 10), spacing3=4)
        self.topics_text.tag_configure("open", foreground=style.colors.info, font=(_FONT_FAMILY, 9, "bold"))
        self.topics_text.pack(side="top", fill="both", expand=True)

        # ---- 下方标签页：人工记录 / 专有名词 / 画面记录（都需要手动操作）----
        right_tabs = tb.Notebook(right, bootstyle="secondary")
        right.add(right_tabs, weight=2)

        # ---- 人工记录 ----
        notes_frame = tb.Frame(right_tabs, padding=12)
        right_tabs.add(notes_frame, text="  人工记录  ")

        tb.Label(
            notes_frame, text="真值记录，双击某条可修改", style="Sub.TLabel"
        ).pack(side="top", anchor="w", pady=(0, 6))

        notes_tree_container = tb.Frame(notes_frame)
        notes_tree_container.pack(side="top", fill="both", expand=True, pady=(0, 8))

        self.notes_tree = tb.Treeview(
            notes_tree_container, columns=("time", "text"), show="headings",
            selectmode="browse", bootstyle="secondary", height=6,
        )
        self.notes_tree.heading("time", text="时间")
        self.notes_tree.heading("text", text="内容")
        self.notes_tree.column("time", width=68, anchor="center")
        self.notes_tree.column("text", width=160)
        self.notes_tree.pack(side="left", fill="both", expand=True)
        self.notes_tree.bind("<Double-1>", self._on_edit_note)

        notes_scroll = tb.Scrollbar(
            notes_tree_container, orient="vertical", command=self.notes_tree.yview, bootstyle="round"
        )
        self.notes_tree.configure(yscrollcommand=notes_scroll.set)
        notes_scroll.pack(side="right", fill="y")

        note_input_row = tb.Frame(notes_frame)
        note_input_row.pack(side="bottom", fill="x")
        self.note_entry = tb.Entry(note_input_row, font=(_FONT_FAMILY, 10), state="disabled")
        self.note_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.note_entry.bind("<Return>", lambda _e: self._on_add_note())
        self.note_add_btn = tb.Button(
            note_input_row, text="记录", command=self._on_add_note,
            bootstyle="info", width=8, state="disabled",
        )
        self.note_add_btn.pack(side="left")

        # ---- 专有名词 ----
        terms_frame = tb.Frame(right_tabs, padding=12)
        right_tabs.add(terms_frame, text="  专有名词  ")

        tb.Label(
            terms_frame, text="转录时会参考这些词提高准确率，双击可修改", style="Sub.TLabel"
        ).pack(side="top", anchor="w", pady=(0, 6))

        terms_tree_container = tb.Frame(terms_frame)
        terms_tree_container.pack(side="top", fill="both", expand=True, pady=(0, 8))

        self.terms_tree = tb.Treeview(
            terms_tree_container, columns=("term", "source"), show="headings",
            selectmode="browse", bootstyle="secondary", height=6,
        )
        self.terms_tree.heading("term", text="名词")
        self.terms_tree.heading("source", text="来源")
        self.terms_tree.column("term", width=140)
        self.terms_tree.column("source", width=72, anchor="center")
        self.terms_tree.pack(side="left", fill="both", expand=True)
        self.terms_tree.bind("<Double-1>", self._on_edit_term)

        terms_scroll = tb.Scrollbar(
            terms_tree_container, orient="vertical", command=self.terms_tree.yview, bootstyle="round"
        )
        self.terms_tree.configure(yscrollcommand=terms_scroll.set)
        terms_scroll.pack(side="right", fill="y")

        term_input_row = tb.Frame(terms_frame)
        term_input_row.pack(side="bottom", fill="x")
        self.term_entry = tb.Entry(term_input_row, font=(_FONT_FAMILY, 10))
        self.term_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.term_entry.bind("<Return>", lambda _e: self._on_add_term())
        tb.Button(
            term_input_row, text="添加", command=self._on_add_term, bootstyle="info", width=6,
        ).pack(side="left", padx=(0, 6))
        tb.Button(
            term_input_row, text="删除", command=self._on_delete_term, bootstyle="secondary-outline", width=6,
        ).pack(side="left")

        # ---- 画面记录 ----
        captures_frame = tb.Frame(right_tabs, padding=12)
        right_tabs.add(captures_frame, text="  画面记录  ")

        tb.Label(
            captures_frame, text="摄像头/手机拍的截图，双击看大图", style="Sub.TLabel"
        ).pack(side="top", anchor="w", pady=(0, 6))

        captures_tree_container = tb.Frame(captures_frame)
        captures_tree_container.pack(side="top", fill="both", expand=True)

        self.captures_tree = tb.Treeview(
            captures_tree_container, columns=("time", "status", "description"), show="tree headings",
            selectmode="browse", bootstyle="secondary", height=8,
        )
        self.captures_tree.heading("#0", text="")
        self.captures_tree.heading("time", text="时间")
        self.captures_tree.heading("status", text="状态")
        self.captures_tree.heading("description", text="识别内容")
        self.captures_tree.column("#0", width=_THUMB_SIZE[0] + 10, stretch=False)
        self.captures_tree.column("time", width=64, anchor="center")
        self.captures_tree.column("status", width=56, anchor="center")
        self.captures_tree.column("description", width=140)
        self.captures_tree.pack(side="left", fill="both", expand=True)
        self.captures_tree.bind("<Double-1>", self._on_view_capture)

        captures_scroll = tb.Scrollbar(
            captures_tree_container, orient="vertical", command=self.captures_tree.yview, bootstyle="round"
        )
        self.captures_tree.configure(yscrollcommand=captures_scroll.set)
        captures_scroll.pack(side="right", fill="y")

    # ---------- 后台加载 ----------

    def _load_model(self) -> None:
        asr_cfg = self.config["asr"]
        try:
            model = WhisperModel(
                asr_cfg["model_size"],
                device="cpu",
                compute_type=asr_cfg["compute_type"],
                cpu_threads=asr_cfg["cpu_threads"],
            )
        except Exception:
            logger.exception("failed to load ASR model")
            self.ui_queue.put(("model_load_failed",))
            return
        self.ui_queue.put(("model_loaded", model))

    # ---------- 录音控制 ----------

    def _on_start_clicked(self) -> None:
        if self.model is None or self.pipeline is not None:
            return
        title = simpledialog.askstring("开始录音", "给这次录音起个标题（可留空）：", parent=self.root)
        title = title.strip() if title else None
        self.start_btn.config(state="disabled")
        self._set_status("loading", "正在启动录音...")
        threading.Thread(target=self._start_pipeline, args=(title,), daemon=True).start()

    def _start_pipeline(self, title: str | None) -> None:
        try:
            pipeline = Pipeline(
                self.config,
                shared_asr_model=self.model,
                shared_storage=self.storage,
                on_segment=self._on_segment,
                on_topic=self._on_topic,
                on_correction=self._on_correction,
                title=title,
            )
            pipeline.start()
        except Exception:
            logger.exception("failed to start pipeline")
            self.ui_queue.put(("start_failed",))
            return
        self.ui_queue.put(("started", pipeline))

    def _on_stop_clicked(self) -> None:
        if self.pipeline is None:
            return
        self.stop_btn.config(state="disabled")
        self._set_status("stopping")
        pipeline = self.pipeline
        threading.Thread(target=self._stop_pipeline, args=(pipeline,), daemon=True).start()

    def _stop_pipeline(self, pipeline: Pipeline) -> None:
        try:
            pipeline.stop()
        except Exception:
            logger.exception("failed to stop pipeline")
        self.ui_queue.put(("stopped",))

    def _on_segment(self, session_id: str, seg_id: int, ts_start: float, text: str) -> None:
        self.ui_queue.put(("segment", session_id, seg_id, ts_start, text))

    def _on_topic(self, session_id: str, _closed: bool) -> None:
        self.ui_queue.put(("topic", session_id))

    def _on_correction(self, session_id: str, segment_id: int, text: str) -> None:
        self.ui_queue.put(("correction", session_id, segment_id, text))

    # ---------- 会话列表 / 转录展示 ----------

    def _refresh_sessions(self) -> None:
        rows = self.storage.list_sessions()
        self._session_row_ids.clear()
        self.session_tree.delete(*self.session_tree.get_children())
        for row in rows:
            is_recording = row["status"] == "recording"
            status_label = "录音中" if is_recording else "已结束"
            item_id = self.session_tree.insert(
                "", "end",
                values=(_session_display_title(row), status_label, row["segment_count"]),
                tags=("recording",) if is_recording else (),
            )
            self._session_row_ids[item_id] = row["session_id"]

    def _on_session_selected(self, _event=None) -> None:
        selection = self.session_tree.selection()
        if not selection:
            self.rename_btn.config(state="disabled")
            return
        session_id = self._session_row_ids.get(selection[0])
        if session_id is None:
            return
        self.rename_btn.config(state="normal")
        self._display_session(session_id)

    def _on_rename_clicked(self) -> None:
        selection = self.session_tree.selection()
        if not selection:
            return
        session_id = self._session_row_ids.get(selection[0])
        if session_id is None:
            return
        current = self.session_tree.item(selection[0], "values")[0]
        new_title = simpledialog.askstring("重命名", "新的标题：", initialvalue=current, parent=self.root)
        if new_title is None:
            return
        new_title = new_title.strip() or None
        try:
            self.storage.rename_session(session_id, new_title)
        except Exception:
            logger.exception("failed to rename session %s", session_id)
            return
        self._refresh_sessions()

    def _display_session(self, session_id: str) -> None:
        self.displayed_session_id = session_id
        segments = self.storage.get_segments(session_id)
        self._set_transcript_text("")
        for seg in segments:
            text = seg["cleaned_text"] or seg["raw_text"]
            self._append_transcript_line(seg["id"], seg["ts_start"], text)

        self._refresh_topics(session_id)
        self._refresh_captures(session_id)

        self._set_notes_text()
        for note in self.storage.get_notes(session_id):
            self._append_note_line(note["id"], note["ts"], note["note_text"])

        self._update_note_input_state()

    def _update_topic_controls_state(self) -> None:
        active = self.pipeline is not None and self.pipeline.topic is not None
        self.topic_model_combo.config(state="normal" if active else "disabled")
        if active:
            self.topic_model_var.set(self.pipeline.topic.model)
        else:
            self.topic_model_var.set("")
            self.topic_usage_var.set("")

    def _on_topic_model_change(self, _event=None) -> None:
        if self.pipeline is None or self.pipeline.topic is None:
            return
        model = self.topic_model_var.get().strip()
        if not model:
            return
        self.pipeline.set_topic_model(model)

    def _update_topic_usage(self) -> None:
        if self.pipeline is None or self.pipeline.topic is None:
            return
        usage = self.pipeline.topic_usage()
        if usage is None:
            return
        cost = usage["cost_usd"]
        if cost is None:
            cost_text = "费用未知"
        else:
            cost_text = f"约 ${cost:.4f}{'+' if usage['cost_partial'] else ''}"
        self.topic_usage_var.set(
            f"已用 {usage['total_tokens']:,} tokens（{cost_text}）· {usage['calls']} 次调用"
        )

    def _refresh_topics(self, session_id: str) -> None:
        topics = self.storage.list_topics(session_id)
        self.topics_text.config(state="normal")
        self.topics_text.delete("1.0", "end")
        for topic in topics:
            t0 = datetime.datetime.fromtimestamp(topic["ts_start"]).strftime("%H:%M:%S")
            t1 = datetime.datetime.fromtimestamp(topic["ts_end"]).strftime("%H:%M:%S")
            self.topics_text.insert("end", f"{t0}–{t1}  ", "ts")
            if topic["status"] == "open":
                self.topics_text.insert("end", "进行中  ", "open")
            self.topics_text.insert("end", f"{topic['topic_text']}\n", "body")
        self.topics_text.see("end")
        self.topics_text.config(state="disabled")

    def _update_note_input_state(self) -> None:
        active = self.pipeline is not None and self.displayed_session_id == self.pipeline.session_id
        state = "normal" if active else "disabled"
        self.note_entry.config(state=state)
        self.note_add_btn.config(state=state)

    def _on_add_note(self) -> None:
        if self.pipeline is None or self.displayed_session_id != self.pipeline.session_id:
            return
        text = self.note_entry.get().strip()
        if not text:
            return
        ts = time.time()
        session_id = self.pipeline.session_id
        try:
            note_id = self.storage.create_note(session_id, ts, text)
        except Exception:
            logger.exception("failed to save manual note")
            return
        self.note_entry.delete(0, "end")
        self._append_note_line(note_id, ts, text)

    def _on_edit_note(self, _event=None) -> None:
        selection = self.notes_tree.selection()
        if not selection:
            return
        item_id = selection[0]
        note_id = self._note_row_ids.get(item_id)
        if note_id is None:
            return
        current_text = self.notes_tree.item(item_id, "values")[1]
        new_text = simpledialog.askstring(
            "修改记录", "记录内容：", initialvalue=current_text, parent=self.root
        )
        if new_text is None:
            return
        new_text = new_text.strip()
        if not new_text:
            return
        try:
            self.storage.update_note(note_id, new_text)
        except Exception:
            logger.exception("failed to update manual note %s", note_id)
            return
        hhmmss = self.notes_tree.item(item_id, "values")[0]
        self.notes_tree.item(item_id, values=(hhmmss, new_text))

    # ---------- 专有名词 ----------

    def _refresh_terms(self) -> None:
        terms = self.storage.list_terms()
        self.terms_tree.delete(*self.terms_tree.get_children())
        self._term_row_ids.clear()
        for t in terms:
            label = _TERM_SOURCE_LABEL.get(t["source"], t["source"])
            item_id = self.terms_tree.insert("", "end", values=(t["term"], label))
            self._term_row_ids[item_id] = t["id"]

    def _on_add_term(self) -> None:
        text = self.term_entry.get().strip()
        if not text:
            return
        try:
            self.storage.add_term(text, source="manual")
        except Exception:
            logger.exception("failed to add term")
            return
        self.term_entry.delete(0, "end")
        self._refresh_terms()

    def _on_edit_term(self, _event=None) -> None:
        selection = self.terms_tree.selection()
        if not selection:
            return
        item_id = selection[0]
        term_id = self._term_row_ids.get(item_id)
        if term_id is None:
            return
        current = self.terms_tree.item(item_id, "values")[0]
        new_text = simpledialog.askstring("修改名词", "名词：", initialvalue=current, parent=self.root)
        if new_text is None:
            return
        new_text = new_text.strip()
        if not new_text:
            return
        try:
            self.storage.update_term(term_id, new_text)
        except Exception:
            logger.exception("failed to update term %s", term_id)
            return
        self._refresh_terms()

    def _on_delete_term(self) -> None:
        selection = self.terms_tree.selection()
        if not selection:
            return
        term_id = self._term_row_ids.get(selection[0])
        if term_id is None:
            return
        try:
            self.storage.delete_term(term_id)
        except Exception:
            logger.exception("failed to delete term %s", term_id)
            return
        self._refresh_terms()

    # ---------- 截图（摄像头 / 手机上传）----------

    def _detect_camera(self) -> None:
        cfg = self.config.get("vision", {})
        try:
            available = detect_camera(cfg.get("camera_index", 0))
        except Exception:
            logger.exception("camera detection failed")
            available = False
        self.ui_queue.put(("camera_detected", available))

    def _update_capture_controls_state(self) -> None:
        active = self.camera_available and self.pipeline is not None
        self.capture_btn.config(state="normal" if active else "disabled")

    def _on_capture_clicked(self) -> None:
        if not self.camera_available or self.pipeline is None:
            return
        self.capture_btn.config(state="disabled")
        threading.Thread(target=self._do_capture, daemon=True).start()

    def _do_capture(self) -> None:
        cfg = self.config.get("vision", {})
        frame = capture_frame(cfg.get("camera_index", 0))
        if frame is None:
            logger.warning("webcam capture returned no frame")
        else:
            try:
                self.capture_service.submit_image(frame, source="webcam")
            except Exception:
                logger.exception("failed to submit webcam capture")
        self.ui_queue.put(("capture_done",))

    def _on_phone_clicked(self) -> None:
        url = self.phone_server.url()
        win = tb.Toplevel(self.root)
        win.title("手机拍照")
        win.geometry("320x420+140+120")
        tb.Label(
            win, text="用手机扫码或访问下面的地址\n（需要和电脑在同一个 WiFi / 局域网）",
            style="Sub.TLabel", justify="center",
        ).pack(pady=(16, 10))
        try:
            qr_img = Image.open(io.BytesIO(make_qr_png_bytes(url)))
            self._qr_photo = ImageTk.PhotoImage(qr_img)
            tb.Label(win, image=self._qr_photo).pack(pady=6)
        except Exception:
            logger.exception("failed to render QR code")
            tb.Label(win, text="二维码生成失败，请直接输入下面的地址").pack(pady=6)
        url_entry = tb.Entry(win, font=(_FONT_FAMILY, 9), justify="center")
        url_entry.insert(0, url)
        url_entry.config(state="readonly")
        url_entry.pack(fill="x", padx=16, pady=(10, 4))
        tb.Label(
            win, text="网页里如果显示没有正在录音，请先在电脑端点「开始录音」",
            style="Sub.TLabel", wraplength=280, justify="center",
        ).pack(pady=(4, 16))

    def _on_capture_result(self, session_id: str, capture_id: int) -> None:
        self.ui_queue.put(("capture_result", session_id, capture_id))

    def _refresh_captures(self, session_id: str) -> None:
        caps = self.storage.get_captures(session_id)
        self.captures_tree.delete(*self.captures_tree.get_children())
        self._capture_row_ids.clear()
        for cap in caps:
            hhmmss = datetime.datetime.fromtimestamp(cap["ts"]).strftime("%H:%M:%S")
            status_label = _CAPTURE_STATUS_LABEL.get(cap["status"], cap["status"])
            desc = (cap["description"] or "")[:40]
            thumb = self._get_thumbnail(cap["id"], cap["image_path"])
            item_id = self.captures_tree.insert(
                "", "end", image=thumb, values=(hhmmss, status_label, desc)
            )
            self._capture_row_ids[item_id] = cap["id"]

    def _get_thumbnail(self, capture_id: int, image_path: str):
        if capture_id in self._capture_thumbnails:
            return self._capture_thumbnails[capture_id]
        try:
            img = Image.open(image_path)
            img.thumbnail(_THUMB_SIZE)
            photo = ImageTk.PhotoImage(img)
        except Exception:
            logger.exception("failed to load thumbnail for capture %s", capture_id)
            photo = None
        self._capture_thumbnails[capture_id] = photo
        return photo

    def _on_view_capture(self, _event=None) -> None:
        selection = self.captures_tree.selection()
        if not selection or self.displayed_session_id is None:
            return
        capture_id = self._capture_row_ids.get(selection[0])
        if capture_id is None:
            return
        cap = next(
            (c for c in self.storage.get_captures(self.displayed_session_id) if c["id"] == capture_id),
            None,
        )
        if cap is None:
            return
        win = tb.Toplevel(self.root)
        win.title("截图详情")
        try:
            img = Image.open(cap["image_path"])
            img.thumbnail((640, 480))
            photo = ImageTk.PhotoImage(img)
            label = tb.Label(win, image=photo)
            label.image = photo  # 防止被垃圾回收
            label.pack(padx=10, pady=10)
        except Exception:
            logger.exception("failed to open capture image %s", cap["image_path"])
            tb.Label(win, text="图片加载失败").pack(padx=10, pady=10)
        tb.Label(
            win, text=cap["description"] or "（还没有识别结果）", wraplength=600, justify="left",
        ).pack(padx=10, pady=(0, 10))

    def _set_transcript_text(self, _text: str) -> None:
        self.transcript_text.config(state="normal")
        self.transcript_text.delete("1.0", "end")
        self.transcript_text.config(state="disabled")
        self._transcript_ts.clear()

    def _append_transcript_line(self, segment_id: int, ts_start: float, text: str) -> None:
        # 用 Tkinter 的 mark（而不是算行号）记住这一行的起止位置：mark 会随着前后插入/删除自动跟着挪，
        # 不用自己算索引；ASR 回溯修正上一句时，靠这对 mark 原位重写那一行，不用整段刷新
        hhmmss = datetime.datetime.fromtimestamp(ts_start).strftime("%H:%M:%S")
        start_mark, end_mark = f"seg{segment_id}_a", f"seg{segment_id}_b"
        self.transcript_text.config(state="normal")
        self.transcript_text.mark_set(start_mark, "end-1c")
        self.transcript_text.mark_gravity(start_mark, "left")
        self.transcript_text.insert("end-1c", f"{hhmmss}  ", "ts")
        self.transcript_text.insert("end-1c", f"{text}\n", "body")
        self.transcript_text.mark_set(end_mark, "end-1c")
        self.transcript_text.mark_gravity(end_mark, "left")
        self._transcript_ts[segment_id] = hhmmss
        self.transcript_text.see("end")
        self.transcript_text.config(state="disabled")

    def _correct_transcript_line(self, segment_id: int, new_text: str) -> None:
        start_mark, end_mark = f"seg{segment_id}_a", f"seg{segment_id}_b"
        names = self.transcript_text.mark_names()
        if start_mark not in names or end_mark not in names:
            return  # 这一行不在当前显示的会话里（比如已经切换到别的会话），跳过，下次重新打开会自动是新内容
        hhmmss = self._transcript_ts.get(segment_id, "")
        self.transcript_text.config(state="normal")
        self.transcript_text.delete(start_mark, end_mark)
        # start_mark 是 gravity=left，插入内容不会把它推走，两次 insert 都会插到同一个位置——
        # 用一个 gravity=right 的临时"光标" mark 才能让第二段内容接在第一段后面而不是抢到它前面
        cursor_mark = f"{start_mark}_cursor"
        self.transcript_text.mark_set(cursor_mark, start_mark)
        self.transcript_text.mark_gravity(cursor_mark, "right")
        self.transcript_text.insert(cursor_mark, f"{hhmmss}  ", "ts")
        self.transcript_text.insert(cursor_mark, f"{new_text}  · 已修正\n", "corrected")
        self.transcript_text.mark_set(end_mark, cursor_mark)
        self.transcript_text.mark_unset(cursor_mark)
        self.transcript_text.config(state="disabled")

    def _set_notes_text(self) -> None:
        self.notes_tree.delete(*self.notes_tree.get_children())
        self._note_row_ids.clear()

    def _append_note_line(self, note_id: int, ts: float, text: str) -> None:
        hhmmss = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")
        item_id = self.notes_tree.insert("", "end", values=(hhmmss, text))
        self._note_row_ids[item_id] = note_id
        children = self.notes_tree.get_children()
        if children:
            self.notes_tree.see(children[-1])

    # ---------- 事件循环 ----------

    def _set_status(self, key: str, text: str | None = None) -> None:
        label, bootstyle = _STATUS_STYLE[key]
        self.status_var.set(text or label)
        self.status_label.config(bootstyle=bootstyle)

    def _update_queue_status(self) -> None:
        if self.pipeline is None:
            self.queue_status_var.set("")
            return
        sizes = self.pipeline.queue_sizes()
        self.queue_status_var.set(
            f"音频 {sizes['audio']} → 断句 {sizes['utterance']} → "
            f"转录 {sizes['raw']} → 清洗 {sizes['llm']} → 主题 {sizes['topic']}"
        )

    def _poll_ui_queue(self) -> None:
        try:
            while True:
                event = self.ui_queue.get_nowait()
                self._handle_event(event)
        except queue.Empty:
            pass
        self._update_queue_status()
        self._update_topic_usage()
        self.root.after(100, self._poll_ui_queue)

    def _handle_event(self, event: tuple) -> None:
        kind = event[0]
        if kind == "model_loaded":
            self.model = event[1]
            self._set_status("ready")
            self.start_btn.config(state="normal")
        elif kind == "model_load_failed":
            self._set_status("error", "模型加载失败，请查看日志（logs/voice_record.log）")
        elif kind == "started":
            self.pipeline = event[1]
            self.displayed_session_id = self.pipeline.session_id
            self._set_transcript_text("")
            self._set_notes_text()
            title = self.pipeline.title or self.pipeline.session_id
            self._set_status("recording", f"● 录音中（{title}）")
            self.stop_btn.config(state="normal", bootstyle="danger")
            self._refresh_sessions()
            self._update_note_input_state()
            self._update_capture_controls_state()
            self._update_topic_controls_state()
        elif kind == "start_failed":
            self._set_status("error", "启动失败，请查看日志（logs/voice_record.log）")
            self.start_btn.config(state="normal")
        elif kind == "stopped":
            self.pipeline = None
            self._set_status("ready")
            self.start_btn.config(state="normal")
            self.stop_btn.config(state="disabled", bootstyle="danger-outline")
            self._refresh_sessions()
            self._update_note_input_state()
            self._update_capture_controls_state()
            self._update_topic_controls_state()
        elif kind == "segment":
            _kind, session_id, seg_id, ts_start, text = event
            if session_id == self.displayed_session_id:
                self._append_transcript_line(seg_id, ts_start, text)
            if self.pipeline is not None and session_id == self.pipeline.session_id:
                self._refresh_sessions()
        elif kind == "correction":
            _kind, session_id, seg_id, text = event
            if session_id == self.displayed_session_id:
                self._correct_transcript_line(seg_id, text)
        elif kind == "topic":
            _kind, session_id = event
            if session_id == self.displayed_session_id:
                self._refresh_topics(session_id)
        elif kind == "camera_detected":
            self.camera_available = event[1]
            self._update_capture_controls_state()
        elif kind == "capture_done":
            self._update_capture_controls_state()
        elif kind == "capture_result":
            _kind, session_id, _capture_id = event
            if session_id == self.displayed_session_id:
                self._refresh_captures(session_id)
            self._refresh_terms()

    # ---------- 关闭 ----------

    def _on_close(self) -> None:
        if self.pipeline is not None:
            self._set_status("stopping", "正在停止录音并保存数据...")
            self.root.update()
            try:
                self.pipeline.stop()
            except Exception:
                logger.exception("failed to stop pipeline on close")
        self.storage.close()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="本地AI听记系统 GUI")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["logging"]["log_dir"], config["logging"]["level"])
    logger.info("starting voice_record GUI, config=%s", args.config)

    root = tb.Window(themename="sandstone-light")
    App(root, config)
    root.mainloop()


if __name__ == "__main__":
    main()
