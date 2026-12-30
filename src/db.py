from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional


class AuditDB:
    """Thread/async-safe SQLite checkpoint store using WAL mode."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS run_metadata (
                run_id TEXT PRIMARY KEY,
                target_url TEXT,
                started_at_utc TEXT,
                finished_at_utc TEXT,
                detector_name TEXT,
                min_words_threshold INTEGER,
                ai_score_threshold REAL,
                burst_window_seconds INTEGER,
                burst_min_comments INTEGER
            );

            CREATE TABLE IF NOT EXISTS posts (
                post_urn TEXT PRIMARY KEY,
                post_url TEXT,
                author_name TEXT,
                author_handle TEXT,
                author_url TEXT,
                text TEXT,
                word_count INTEGER,
                timestamp_utc TEXT,
                timestamp_raw TEXT,
                timestamp_source TEXT,
                timestamp_precision TEXT,
                scraped_at_utc TEXT,
                detector_name TEXT,
                detector_model_version TEXT,
                ai_probability REAL,
                classification TEXT,
                raw_detector_json TEXT,
                status TEXT DEFAULT 'pending',
                error_message TEXT
            );

            CREATE TABLE IF NOT EXISTS comments (
                comment_urn TEXT PRIMARY KEY,
                post_urn TEXT,
                parent_comment_urn TEXT,
                reply_depth INTEGER DEFAULT 0,
                author_name TEXT,
                author_handle TEXT,
                author_url TEXT,
                text TEXT,
                word_count INTEGER,
                timestamp_utc TEXT,
                timestamp_raw TEXT,
                timestamp_source TEXT,
                timestamp_precision TEXT,
                reply_latency_seconds REAL,
                scraped_at_utc TEXT,
                detector_name TEXT,
                detector_model_version TEXT,
                ai_probability REAL,
                classification TEXT,
                raw_detector_json TEXT,
                status TEXT DEFAULT 'pending',
                error_message TEXT,
                FOREIGN KEY (post_urn) REFERENCES posts(post_urn)
            );

            CREATE INDEX IF NOT EXISTS idx_comments_post_urn ON comments(post_urn);
            CREATE INDEX IF NOT EXISTS idx_comments_author ON comments(author_handle);
            CREATE INDEX IF NOT EXISTS idx_posts_status ON posts(status);
            CREATE INDEX IF NOT EXISTS idx_comments_status ON comments(status);
            """
        )
        self.conn.commit()

    def record_run_start(self, meta: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO run_metadata (
                run_id, target_url, started_at_utc, detector_name,
                min_words_threshold, ai_score_threshold,
                burst_window_seconds, burst_min_comments
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["run_id"],
                meta["target_url"],
                meta["started_at_utc"],
                meta["detector_name"],
                meta["min_words_threshold"],
                meta["ai_score_threshold"],
                meta["burst_window_seconds"],
                meta["burst_min_comments"],
            ),
        )
        self.conn.commit()

    def record_run_finish(self, run_id: str, finished_at_utc: str) -> None:
        self.conn.execute(
            "UPDATE run_metadata SET finished_at_utc = ? WHERE run_id = ?",
            (finished_at_utc, run_id),
        )
        self.conn.commit()

    def post_exists(self, post_urn: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM posts WHERE post_urn = ?", (post_urn,)
        ).fetchone()
        return row is not None

    def comment_exists(self, comment_urn: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM comments WHERE comment_urn = ?", (comment_urn,)
        ).fetchone()
        return row is not None

    def upsert_post(self, post: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO posts (
                post_urn, post_url, author_name, author_handle, author_url,
                text, word_count, timestamp_utc, timestamp_raw,
                timestamp_source, timestamp_precision, scraped_at_utc, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
            """,
            (
                post["post_urn"],
                post.get("post_url", ""),
                post.get("author_name", ""),
                post.get("author_handle", ""),
                post.get("author_url", ""),
                post.get("text", ""),
                post.get("word_count", 0),
                post.get("timestamp_utc"),
                post.get("timestamp_raw", ""),
                post.get("timestamp_source", "missing"),
                post.get("timestamp_precision", "missing"),
                post.get("scraped_at_utc", ""),
            ),
        )
        self.conn.commit()

    def upsert_comment(self, comment: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO comments (
                comment_urn, post_urn, parent_comment_urn, reply_depth,
                author_name, author_handle, author_url, text, word_count,
                timestamp_utc, timestamp_raw, timestamp_source, timestamp_precision,
                reply_latency_seconds, scraped_at_utc, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
            """,
            (
                comment["comment_urn"],
                comment["post_urn"],
                comment.get("parent_comment_urn"),
                comment.get("reply_depth", 0),
                comment.get("author_name", ""),
                comment.get("author_handle", ""),
                comment.get("author_url", ""),
                comment.get("text", ""),
                comment.get("word_count", 0),
                comment.get("timestamp_utc"),
                comment.get("timestamp_raw", ""),
                comment.get("timestamp_source", "missing"),
                comment.get("timestamp_precision", "missing"),
                comment.get("reply_latency_seconds"),
                comment.get("scraped_at_utc", ""),
            ),
        )
        self.conn.commit()

    def save_detection(
        self,
        table: str,
        pk_col: str,
        item_id: str,
        detector_name: str,
        model_version: str,
        ai_probability: Optional[float],
        classification: str,
        raw_json: dict[str, Any] | None,
        status: str = "done",
        error_message: Optional[str] = None,
    ) -> None:
        self.conn.execute(
            f"""
            UPDATE {table}
            SET detector_name = ?,
                detector_model_version = ?,
                ai_probability = ?,
                classification = ?,
                raw_detector_json = ?,
                status = ?,
                error_message = ?
            WHERE {pk_col} = ?
            """,
            (
                detector_name,
                model_version,
                ai_probability,
                classification,
                json.dumps(raw_json) if raw_json is not None else None,
                status,
                error_message,
                item_id,
            ),
        )
        self.conn.commit()

    def fetch_pending(self) -> list[tuple[str, str, str, int]]:
        """Returns list of (item_type, item_id, text, word_count) still pending."""
        rows: list[tuple[str, str, str, int]] = []
        for r in self.conn.execute(
            "SELECT post_urn, text, word_count FROM posts WHERE status = 'pending'"
        ).fetchall():
            rows.append(("post", r["post_urn"], r["text"], r["word_count"]))
        for r in self.conn.execute(
            "SELECT comment_urn, text, word_count FROM comments WHERE status = 'pending'"
        ).fetchall():
            rows.append(("comment", r["comment_urn"], r["text"], r["word_count"]))
        return rows

    def fetch_all_posts(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM posts ORDER BY timestamp_utc DESC").fetchall()]

    def fetch_all_comments(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM comments ORDER BY post_urn, timestamp_utc ASC").fetchall()]

    def fetch_latest_run(self) -> Optional[dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM run_metadata ORDER BY started_at_utc DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def close(self) -> None:
        self.conn.close()
