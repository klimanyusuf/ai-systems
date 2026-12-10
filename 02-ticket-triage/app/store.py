"""SQLite ticket store. Idempotency keys make retried POSTs safe."""
from __future__ import annotations

import sqlite3
import threading


class TicketStore:
    def __init__(self, path: str = "tickets.db") -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    text TEXT NOT NULL,
                    queue TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    source TEXT NOT NULL,
                    fallback INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            self._conn.commit()

    def get_by_key(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tickets WHERE idempotency_key = ?", (key,)).fetchone()
        return dict(row) if row else None

    def get(self, ticket_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return dict(row) if row else None

    def insert(self, key: str, text: str, result: dict) -> dict:
        with self._lock:
            self._conn.execute(
                """INSERT OR IGNORE INTO tickets
                   (idempotency_key, text, queue, priority, summary, source, fallback)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (key, text, result["queue"], result["priority"], result["summary"],
                 result["source"], int(result["fallback"])),
            )
            self._conn.commit()
        row = self.get_by_key(key)
        assert row is not None
        return row

    def stats(self) -> dict:
        with self._lock:
            by_queue = self._conn.execute("SELECT queue, COUNT(*) n FROM tickets GROUP BY queue").fetchall()
            by_source = self._conn.execute("SELECT source, COUNT(*) n FROM tickets GROUP BY source").fetchall()
            fallbacks = self._conn.execute("SELECT COUNT(*) n FROM tickets WHERE fallback = 1").fetchone()["n"]
        return {
            "by_queue": {r["queue"]: r["n"] for r in by_queue},
            "by_source": {r["source"]: r["n"] for r in by_source},
            "fallbacks": fallbacks,
        }
