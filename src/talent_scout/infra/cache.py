"""A tiny thread-safe SQLite key-value cache with TTL.

Used for jobs-API responses (saves the daily Adzuna quota during development and demos) and for
LLM extractions (re-running the same postings with the same prompt version costs nothing).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class SqliteKV:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS kv (ns TEXT, key TEXT, value TEXT, created REAL, "
                "PRIMARY KEY (ns, key))"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def get(self, ns: str, key: str, ttl_s: float | None = None) -> Any | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value, created FROM kv WHERE ns=? AND key=?", (ns, key)
            ).fetchone()
        if not row:
            return None
        value, created = row
        if ttl_s is not None and time.time() - created > ttl_s:
            return None
        return json.loads(value)

    def set(self, ns: str, key: str, value: Any) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO kv VALUES (?, ?, ?, ?)",
                (ns, key, json.dumps(value, default=str), time.time()),
            )


class NullCache:
    """Drop-in cache that stores nothing (tests, or when caching is disabled)."""

    def get(self, ns: str, key: str, ttl_s: float | None = None) -> Any | None:
        return None

    def set(self, ns: str, key: str, value: Any) -> None:
        return None
