"""Persistent search cache with TTLs, exact replay, and atomic cross-process updates."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import tempfile
import threading
import time
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
SIMILARITY_THRESHOLD = 0.60
_SQLITE_EXTENSIONS = {".sqlite", ".sqlite3", ".db"}


def normalize_query(query: str) -> str:
    """Fold case and whitespace while keeping operators, dates and language names distinct."""
    return " ".join(unicodedata.normalize("NFC", query).casefold().split())


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Return the ratio of shared terms to all distinct terms."""
    left, right = set(a), set(b)
    return len(left & right) / len(left | right) if left or right else 0.0


def _closest(key: str, candidates: Iterable[str]) -> str | None:
    terms = key.split()
    match, best = None, SIMILARITY_THRESHOLD
    for candidate in candidates:
        similarity = jaccard(terms, candidate.split())
        if similarity > best:
            match, best = candidate, similarity
    return match


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Serialize writers across processes. Use a stable sibling of the replaced file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            # Lock the range even on a new, empty file. Writing a sentinel before
            # acquiring the lock can collide with another process holding byte 0.
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


class SearchCache:
    """Store backend payloads by mode and query. Fuzzy lookup is explicitly opt-in."""

    def __init__(
        self,
        path: str = "./search_cache.json",
        ttl_hours: int = 48,
        *,
        allow_similar: bool = False,
    ) -> None:
        """Select SQLite for .sqlite, .sqlite3 and .db files, JSON otherwise."""
        self._path = Path(path).resolve()
        self._sqlite = self._path.suffix.casefold() in _SQLITE_EXTENSIONS
        self._lock_path = self._path.with_name(self._path.name + ".lock")
        self._ttl_seconds = ttl_hours * 3600
        self._allow_similar = allow_similar
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, dict[str, Any]]] = {}
        self._signature: tuple[int, int, int] | None = None

    def get(self, query: str, backend: str = "tavily") -> dict[str, Any] | None:
        """Return a detached copy of a fresh payload from this backend bucket."""
        key = normalize_query(query)
        if self._sqlite:
            try:
                return self._sqlite_get(key, backend)
            except (OSError, sqlite3.Error, ValueError) as exc:
                logger.warning("Search cache unavailable (%s)", type(exc).__name__)
                return None
        with self._lock:
            self._refresh()
            bucket = self._data.get(backend, {})
            now = time.time()
            entry = bucket.get(key)
            if not self._fresh(entry, now) and self._allow_similar:
                match = _closest(key, (k for k, v in bucket.items() if self._fresh(v, now)))
                entry = bucket.get(match) if match is not None else None
            if not self._fresh(entry, now):
                return None
            return {
                **deepcopy(
                    {name: value for name, value in entry.items() if name != "ts"}
                ),
                "_from_cache": True,
            }

    def put(self, query: str, payload: dict[str, Any], backend: str = "tavily") -> None:
        """Cache successful nonempty evidence, preserving the resolved backend and answer."""
        key = normalize_query(query)
        if (
            not key
            or not isinstance(payload, dict)
            or not isinstance(payload.get("results"), list)
        ):
            return
        if not payload["results"] or self._ttl_seconds <= 0:
            return

        try:
            entry = {
                k: payload[k]
                for k in ("results", "answer", "backend", "notices")
                if k in payload
            }
            if self._sqlite:
                self._sqlite_put(key, backend, entry)
                return
            with self._lock, _file_lock(self._lock_path):
                self._refresh(for_write=True)
                now = time.time()
                data = {
                    name: {k: e for k, e in entries.items() if self._fresh(e, now)}
                    for name, entries in self._data.items()
                }
                data = {name: entries for name, entries in data.items() if entries}
                data.setdefault(backend, {})[key] = {**deepcopy(entry), "ts": now}
                self._save(data)
        except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
            logger.warning("Search cache write skipped (%s)", type(exc).__name__)

    def clear(self) -> None:
        """Atomically remove entries from all buckets."""
        if self._sqlite:
            if self._path.is_file():
                with self._connection() as db:
                    db.execute("DELETE FROM search_cache")
            return
        with self._lock, _file_lock(self._lock_path):
            self._save({})

    @property
    def size(self) -> int:
        """Count usable entries across buckets."""
        if self._sqlite:
            try:
                if not self._path.is_file():
                    return 0
                with self._connection() as db:
                    now = time.time()
                    return db.execute(
                        "SELECT count(*) FROM search_cache WHERE ts > ? AND ts <= ?",
                        (now - self._ttl_seconds, now),
                    ).fetchone()[0]
            except (OSError, sqlite3.Error) as exc:
                logger.warning("Search cache unavailable (%s)", type(exc).__name__)
                return 0
        with self._lock:
            self._refresh()
            now = time.time()
            return sum(
                self._fresh(e, now)
                for bucket in self._data.values()
                for e in bucket.values()
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        # One transaction per operation. Connections never cross threads or survive
        # a benchmark snapshot. SQLite's default rollback journal keeps one file at rest.
        with closing(sqlite3.connect(self._path, timeout=2)) as db, db:
            yield db

    def _sqlite_get(self, key: str, backend: str) -> dict[str, Any] | None:
        if not self._path.is_file():
            return None
        with self._connection() as db:
            now = time.time()
            scope = (backend, now - self._ttl_seconds, now)
            lookup = (
                "SELECT payload FROM search_cache "
                "WHERE backend = ? AND ts > ? AND ts <= ? AND query = ?"
            )
            row = db.execute(lookup, (*scope, key)).fetchone()
            if row is None and self._allow_similar:
                keys = db.execute(
                    "SELECT query FROM search_cache "
                    "WHERE backend = ? AND ts > ? AND ts <= ? ORDER BY rowid",
                    scope,
                )
                match = _closest(key, (k for (k,) in keys))
                if match is not None:
                    row = db.execute(lookup, (*scope, match)).fetchone()
        if row is None:
            return None
        entry = json.loads(row[0])
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("results"), list)
            or not entry["results"]
        ):
            return None
        return {**entry, "_from_cache": True}

    def _sqlite_put(self, key: str, backend: str, entry: dict[str, Any]) -> None:
        data = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS search_cache ("
                "backend TEXT NOT NULL, query TEXT NOT NULL, ts REAL NOT NULL, "
                "payload TEXT NOT NULL, PRIMARY KEY (backend, query))"
            )
            db.execute("CREATE INDEX IF NOT EXISTS search_cache_ts ON search_cache(ts)")
            now = time.time()
            db.execute("DELETE FROM search_cache WHERE ts <= ?", (now - self._ttl_seconds,))
            db.execute(
                "INSERT INTO search_cache (backend, query, ts, payload) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(backend, query) DO UPDATE SET ts=excluded.ts, payload=excluded.payload",
                (backend, key, now, data),
            )

    def _fresh(self, entry: dict[str, Any] | None, now: float) -> bool:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("results"), list)
            or not entry["results"]
        ):
            return False
        ts = entry.get("ts")
        return (
            isinstance(ts, (float, int))
            and math.isfinite(ts)
            and 0 <= now - ts < self._ttl_seconds
        )

    def _refresh(self, *, for_write: bool = False) -> None:
        """Reload changed snapshots, including older JSON entries containing just results/ts."""
        try:
            stat = self._path.stat()
            signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if self._signature == signature:
                return
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._data = (
                {k: v for k, v in data.items() if isinstance(v, dict)}
                if isinstance(data, dict)
                else {}
            )
            self._signature = signature
        except FileNotFoundError:
            self._data, self._signature = {}, None
        except (OSError, ValueError) as exc:
            if for_write and isinstance(exc, OSError):
                # Never replace an unreadable snapshot with only the new entry.
                raise
            self._data, self._signature = {}, None
            logger.warning("Search cache unavailable (%s)", type(exc).__name__)

    def _save(self, data: dict[str, dict[str, dict[str, Any]]]) -> None:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self._path.parent, delete=False
            ) as handle:
                temp_path = Path(handle.name)
                json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
            # Windows readers can briefly prevent a rename. Keep the writer
            # lock across retries so another update cannot overtake this one.
            for attempt in range(5):
                try:
                    os.replace(temp_path, self._path)
                    break
                except PermissionError as exc:
                    if attempt == 4 or getattr(exc, "winerror", None) not in (5, 32, 33):
                        raise
                    time.sleep(0.005 * (2**attempt))
            self._data = data
            stat = self._path.stat()
            self._signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
