"""转录结果的落盘：SQLite（WAL + FTS5 全文检索）+ 每日 Markdown。"""

import datetime
import logging
import os
import sqlite3
import threading

logger = logging.getLogger("voice_record.storage")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts_start REAL NOT NULL,
    ts_end REAL NOT NULL,
    raw_text TEXT NOT NULL,
    cleaned_text TEXT,
    created_at TEXT NOT NULL
);

-- tokenize='trigram' 而不是默认的 unicode61：中文没有空格分词，
-- unicode61 会把整句当成一个 token 导致子串搜索匹配不到，trigram 按三字符切分可以正常检索中文子串
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    raw_text, cleaned_text, content='segments', content_rowid='id', tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
    INSERT INTO segments_fts(rowid, raw_text, cleaned_text)
    VALUES (new.id, new.raw_text, new.cleaned_text);
END;

-- 注意：外部内容(external content) FTS5 表不能用 "UPDATE segments_fts SET ... WHERE rowid=?"
-- 直接改写（在本项目用到的 SQLite 版本上会导致 "database disk image is malformed"），
-- 必须按官方文档推荐用 BEFORE UPDATE 先删旧索引、AFTER UPDATE 再插入新索引
CREATE TRIGGER IF NOT EXISTS segments_bu BEFORE UPDATE ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, raw_text, cleaned_text)
    VALUES ('delete', old.id, old.raw_text, old.cleaned_text);
END;

CREATE TRIGGER IF NOT EXISTS segments_au AFTER UPDATE ON segments BEGIN
    INSERT INTO segments_fts(rowid, raw_text, cleaned_text)
    VALUES (new.id, new.raw_text, new.cleaned_text);
END;

CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
    DELETE FROM segments_fts WHERE rowid = old.id;
END;

CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts_start REAL NOT NULL,
    ts_end REAL NOT NULL,
    summary_text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    ended_at REAL,
    status TEXT NOT NULL DEFAULT 'recording',
    title TEXT
);

CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    ts_start REAL NOT NULL,
    ts_end REAL NOT NULL,
    topic_text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 人工记录的"真值"：跟 AI 转录（segments 表）完全独立的一份数据，只靠 session_id + ts
-- 关联，供用户自己拿去和 AI 转录做交叉比对/后处理分析
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    note_text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- 专有名词表：全局的，不挂在某一场会话下，累积起来长期给 ASR 的 hotwords 用，
-- 也长期给后面每一次录音服务，所以跟 sessions 无关
CREATE TABLE IF NOT EXISTS terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    term TEXT NOT NULL UNIQUE COLLATE NOCASE,
    source TEXT NOT NULL DEFAULT 'manual',
    created_at TEXT NOT NULL
);

-- 截图记录：摄像头/手机上传的图片，跟某一场会话绑定（用来当"关联线索"），
-- description 是视觉模型识别出的关键内容，status 记录识别是否成功，便于失败时 UI 提示重试
CREATE TABLE IF NOT EXISTS captures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    image_path TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'webcam',
    description TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL
);
"""

# sessions.title 是后加的列：老数据库里没有，CREATE TABLE IF NOT EXISTS 不会给已存在的表补列，
# 只能用 ALTER TABLE 迁移；已经有该列时 ALTER 会报错，用 try/except 吞掉即可（幂等）
_MIGRATIONS = [
    "ALTER TABLE sessions ADD COLUMN title TEXT",
]


class Storage:
    def __init__(self, db_path: str, transcripts_dir: str):
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        os.makedirs(transcripts_dir, exist_ok=True)
        self.transcripts_dir = transcripts_dir
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        # 迁移：旧版本 segments_au 触发器直接 UPDATE 外部内容 FTS5 表会导致数据库损坏，
        # 这里无条件重建该触发器为正确写法（DROP+CREATE 开销可忽略，每次启动执行一次）
        self._conn.execute("DROP TRIGGER IF EXISTS segments_au")
        self._conn.executescript(_SCHEMA)
        for stmt in _MIGRATIONS:
            try:
                self._conn.execute(stmt)
            except sqlite3.OperationalError:
                pass  # 列已存在，说明这个库之前迁移过，跳过
        self._conn.commit()
        logger.info("storage initialized (db=%s, transcripts_dir=%s)", db_path, transcripts_dir)

    def insert_segment(self, session_id: str, ts_start: float, ts_end: float, raw_text: str) -> int:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO segments (session_id, ts_start, ts_end, raw_text, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, ts_start, ts_end, raw_text, now),
            )
            self._conn.commit()
            segment_id = cur.lastrowid
        self._append_markdown(ts_start, raw_text)
        return segment_id

    def update_cleaned(self, segment_id: int, cleaned_text: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE segments SET cleaned_text = ? WHERE id = ?", (cleaned_text, segment_id)
            )
            self._conn.commit()

    def update_raw_text(self, segment_id: int, raw_text: str) -> None:
        # 回溯修正：ASR 拿到下一句音频后回头重新识别上一句，发现不一样就改这里；
        # segments_bu/segments_au 触发器已经按通用 UPDATE 语义处理 FTS 索引重建，不用额外处理
        with self._lock:
            self._conn.execute(
                "UPDATE segments SET raw_text = ? WHERE id = ?", (raw_text, segment_id)
            )
            self._conn.commit()

    def insert_summary(self, session_id: str, ts_start: float, ts_end: float, summary_text: str) -> int:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO summaries (session_id, ts_start, ts_end, summary_text, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, ts_start, ts_end, summary_text, now),
            )
            self._conn.commit()
            summary_id = cur.lastrowid
        self._append_markdown_summary(ts_start, ts_end, summary_text)
        return summary_id

    def _daily_path(self, ts: float) -> str:
        day = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        return os.path.join(self.transcripts_dir, f"{day}.md")

    def _append_markdown(self, ts: float, text: str) -> None:
        hhmmss = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")
        line = f"- **{hhmmss}** {text}\n"
        with self._lock:
            with open(self._daily_path(ts), "a", encoding="utf-8") as f:
                f.write(line)

    def _append_markdown_summary(self, ts_start: float, ts_end: float, summary_text: str) -> None:
        t0 = datetime.datetime.fromtimestamp(ts_start).strftime("%H:%M")
        t1 = datetime.datetime.fromtimestamp(ts_end).strftime("%H:%M")
        block = f"\n### 摘要 {t0}–{t1}\n{summary_text}\n\n"
        with self._lock:
            with open(self._daily_path(ts_start), "a", encoding="utf-8") as f:
                f.write(block)

    def create_session(self, session_id: str, started_at: float, title: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, started_at, status, title) "
                "VALUES (?, ?, 'recording', ?)",
                (session_id, started_at, title),
            )
            self._conn.commit()

    def rename_session(self, session_id: str, title: str | None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET title = ? WHERE session_id = ?", (title, session_id)
            )
            self._conn.commit()

    def end_session(self, session_id: str, ended_at: float) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at = ?, status = 'stopped' WHERE session_id = ?",
                (ended_at, session_id),
            )
            self._conn.commit()

    def list_sessions(self) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT s.session_id, s.started_at, s.ended_at, s.status, s.title,
                       COUNT(seg.id) AS segment_count,
                       (SELECT raw_text FROM segments WHERE session_id = s.session_id ORDER BY ts_start LIMIT 1)
                           AS preview
                FROM sessions s
                LEFT JOIN segments seg ON seg.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.started_at DESC
                """
            )
            return cur.fetchall()

    def get_segments(self, session_id: str) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM segments WHERE session_id = ? ORDER BY ts_start", (session_id,)
            )
            return cur.fetchall()

    def get_summaries(self, session_id: str) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM summaries WHERE session_id = ? ORDER BY ts_start", (session_id,)
            )
            return cur.fetchall()

    # ---------- 主题追踪（topics）----------
    # 同一场录音里，"最新一个话题"会随着新转录不断被重新总结（UPDATE 同一行），
    # 直到话题追踪器判断话题已经切换，才把它定型为 status='closed' 并开始新的一行。

    def create_topic(self, session_id: str, seq: int, ts_start: float, ts_end: float, topic_text: str) -> int:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO topics (session_id, seq, ts_start, ts_end, topic_text, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'open', ?, ?)",
                (session_id, seq, ts_start, ts_end, topic_text, now, now),
            )
            self._conn.commit()
            return cur.lastrowid

    def update_topic(self, topic_id: int, ts_end: float, topic_text: str) -> None:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute(
                "UPDATE topics SET ts_end = ?, topic_text = ?, updated_at = ? WHERE id = ?",
                (ts_end, topic_text, now, topic_id),
            )
            self._conn.commit()

    def close_topic(self, topic_id: int, ts_end: float, topic_text: str) -> None:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute(
                "UPDATE topics SET ts_end = ?, topic_text = ?, status = 'closed', updated_at = ? WHERE id = ?",
                (ts_end, topic_text, now, topic_id),
            )
            self._conn.commit()

    def list_topics(self, session_id: str) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM topics WHERE session_id = ? ORDER BY seq", (session_id,)
            )
            return cur.fetchall()

    def get_latest_open_topic_summary(self, session_id: str) -> str | None:
        # 给 ASR 的 initial_prompt 用：把"当前正在聊的话题"提示给转录模型，没有进行中的话题就返回 None
        with self._lock:
            row = self._conn.execute(
                "SELECT topic_text FROM topics WHERE session_id = ? AND status = 'open' "
                "ORDER BY seq DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            return row["topic_text"] if row else None

    # ---------- 人工真值记录（notes）----------

    def create_note(self, session_id: str, ts: float, note_text: str) -> int:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO notes (session_id, ts, note_text, created_at) VALUES (?, ?, ?, ?)",
                (session_id, ts, note_text, now),
            )
            self._conn.commit()
            note_id = cur.lastrowid
        self._append_markdown_note(ts, note_text)
        return note_id

    def get_notes(self, session_id: str) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM notes WHERE session_id = ? ORDER BY ts", (session_id,)
            )
            return cur.fetchall()

    def update_note(self, note_id: int, note_text: str) -> None:
        # 只改数据库这一份（下游用来做后处理分析的就是它），当天的 markdown 日志是追加型的原始记录，
        # 保留写入时的原文不回溯修改，跟 segments 表的 cleaned_text 更新方式是同一个惯例
        with self._lock:
            self._conn.execute("UPDATE notes SET note_text = ? WHERE id = ?", (note_text, note_id))
            self._conn.commit()

    def _append_markdown_note(self, ts: float, text: str) -> None:
        hhmmss = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")
        line = f"- **[人工记录 {hhmmss}]** {text}\n"
        with self._lock:
            with open(self._daily_path(ts), "a", encoding="utf-8") as f:
                f.write(line)

    # ---------- 专有名词表（terms）----------

    def add_term(self, term: str, source: str = "manual") -> int:
        # ON CONFLICT DO UPDATE 命中已存在词条时，sqlite3 的 cur.lastrowid 不会反映这次操作
        # （它只在真正发生 INSERT 时更新），所以统一改成 upsert 后再查一次 id，不依赖 lastrowid
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute(
                "INSERT INTO terms (term, source, created_at) VALUES (?, ?, ?) "
                "ON CONFLICT(term) DO UPDATE SET term = excluded.term",
                (term, source, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT id FROM terms WHERE term = ? COLLATE NOCASE", (term,)
            ).fetchone()
            return row["id"]

    def update_term(self, term_id: int, term: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE terms SET term = ? WHERE id = ?", (term, term_id))
            self._conn.commit()

    def delete_term(self, term_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM terms WHERE id = ?", (term_id,))
            self._conn.commit()

    def list_terms(self) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM terms ORDER BY term COLLATE NOCASE")
            return cur.fetchall()

    def get_hotwords_string(self) -> str:
        with self._lock:
            cur = self._conn.execute("SELECT term FROM terms ORDER BY id")
            return ", ".join(row["term"] for row in cur.fetchall())

    # ---------- 截图记录（captures）----------

    def create_capture(self, session_id: str, ts: float, image_path: str, source: str = "webcam") -> int:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO captures (session_id, ts, image_path, source, status, created_at) "
                "VALUES (?, ?, ?, ?, 'pending', ?)",
                (session_id, ts, image_path, source, now),
            )
            self._conn.commit()
            return cur.lastrowid

    def update_capture_result(self, capture_id: int, description: str | None, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE captures SET description = ?, status = ? WHERE id = ?",
                (description, status, capture_id),
            )
            self._conn.commit()

    def get_captures(self, session_id: str) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM captures WHERE session_id = ? ORDER BY ts", (session_id,)
            )
            return cur.fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
