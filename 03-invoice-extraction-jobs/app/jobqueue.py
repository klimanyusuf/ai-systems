"""Durable SQLite job queue with leases, retries with backoff, and a dead-letter state.

- Idempotency: a job's key is unique. Re-submitting returns the existing job.
- Leases: a worker that crashes mid-job loses its lease; the job is reclaimed later.
- Retries: transient failures re-queue with exponential backoff until max_attempts.
- Dead letter: jobs that exhaust retries or fail permanently stay visible for inspection.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from typing import Any

QUEUED, RUNNING, DONE, DEAD = "queued", "running", "done", "dead"


class JobQueue:
    def __init__(self, path: str = "jobs.db") -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL,
                    next_run_at REAL NOT NULL,
                    lease_until REAL NOT NULL DEFAULT 0,
                    result TEXT,
                    last_error TEXT
                )"""
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(status, next_run_at)")

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    def enqueue(self, key: str, payload: dict, *, now: float, max_attempts: int = 3) -> tuple[dict, bool]:
        with self._lock:
            cur = self._conn.execute(
                """INSERT OR IGNORE INTO jobs (idempotency_key, payload, status, max_attempts, next_run_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (key, json.dumps(payload), QUEUED, max_attempts, now),
            )
            created = cur.rowcount == 1
            row = self._conn.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (key,)).fetchone()
        return self._row(row), created  # type: ignore[return-value]

    def get(self, job_id: int) -> dict | None:
        with self._lock:
            return self._row(self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())

    def dead_letters(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM jobs WHERE status = ? ORDER BY id", (DEAD,)).fetchall()
        return [self._row(r) for r in rows]  # type: ignore[misc]

    def claim(self, *, now: float, lease_seconds: float = 30.0) -> dict | None:
        """Atomically take the next ready job. Expired leases count as ready (crash recovery)."""
        with self._lock:
            row = self._conn.execute(
                """UPDATE jobs SET status = ?, attempts = attempts + 1, lease_until = ?
                   WHERE id = (
                       SELECT id FROM jobs
                       WHERE (status = ? AND next_run_at <= ?) OR (status = ? AND lease_until < ?)
                       ORDER BY id LIMIT 1)
                   RETURNING *""",
                (RUNNING, now + lease_seconds, QUEUED, now, RUNNING, now),
            ).fetchone()
        return self._row(row)

    def complete(self, job_id: int, result: dict) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status = ?, result = ?, lease_until = 0 WHERE id = ?",
                (DONE, json.dumps(result), job_id),
            )

    def fail(self, job: dict, error: str, *, now: float, retryable: bool = True, base_backoff: float = 2.0) -> str:
        """Returns the new status: 'queued' (retry scheduled) or 'dead'."""
        exhausted = job["attempts"] >= job["max_attempts"]
        if not retryable or exhausted:
            status, next_run = DEAD, now
        else:
            status, next_run = QUEUED, now + base_backoff ** job["attempts"]
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status = ?, next_run_at = ?, lease_until = 0, last_error = ? WHERE id = ?",
                (status, next_run, error[:500], job["id"]),
            )
        return status
