"""Persistent search cache with TTLs, exact replay, and atomic cross-process updates."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
SIMILARITY_THRESHOLD = 0.60


def normalize_query(query: str) -> str:
    """Fold case and whitespace while keeping operators, dates and language names distinct."""
    return " ".join(unicodedata.normalize("NFC", query).casefold().split())


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Return the ratio of shared terms to all distinct terms."""
    left, right = set(a), set(b)
    return len(left & right) / len(left | right) if left or right else 0.0


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Serialize writers across processes. Use a stable sibling of the replaced file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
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
        """Initialize a lazy cache reader for one snapshot file."""
        self._path = Path(path).resolve()
        self._lock_path = self._path.with_name(self._path.name + ".lock")
        self._ttl_seconds = ttl_hours * 3600
        self._allow_similar = allow_similar
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, dict[str, Any]]] = {}
        self._signature: tuple[int, int, int] | None = None

    def get(self, query: str, backend: str = "tavily") -> dict[str, Any] | None:
        """Return a detached copy of a fresh payload from this backend bucket."""
        key = normalize_query(query)
        with self._lock:
            self._refresh()
            bucket = self._data.get(backend, {})
            now = time.time()
            entry = bucket.get(key)
            if not self._fresh(entry, now) and self._allow_similar:
                terms = key.split()
                entry = None
                best = SIMILARITY_THRESHOLD
                for other_key, other in bucket.items():
                    if self._fresh(other, now):
                        similarity = jaccard(terms, other_key.split())
                        if similarity > best:
                            entry, best = other, similarity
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

        with self._lock:
            try:
                with _file_lock(self._lock_path):
                    self._refresh()
                    now = time.time()
                    data = {
                        name: {k: e for k, e in entries.items() if self._fresh(e, now)}
                        for name, entries in self._data.items()
                    }
                    data = {name: entries for name, entries in data.items() if entries}
                    entry = {
                        k: deepcopy(payload[k])
                        for k in ("results", "answer", "backend", "notices")
                        if k in payload
                    }
                    data.setdefault(backend, {})[key] = {**entry, "ts": now}
                    self._save(data)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Search cache write skipped (%s)", type(exc).__name__)

    def clear(self) -> None:
        """Atomically remove entries from all buckets."""
        with self._lock, _file_lock(self._lock_path):
            self._save({})

    @property
    def size(self) -> int:
        """Count usable entries across buckets."""
        with self._lock:
            self._refresh()
            now = time.time()
            return sum(
                self._fresh(e, now)
                for bucket in self._data.values()
                for e in bucket.values()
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

    def _refresh(self) -> None:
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
            os.replace(temp_path, self._path)
            self._data = data
            stat = self._path.stat()
            self._signature = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
