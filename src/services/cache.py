"""Persistent semantic search cache.

Avoids paying for / waiting on identical-or-near-identical repeated web searches:

* exact lookup on a normalised query (lowercase, punctuation stripped)
* fuzzy lookup using Jaccard similarity over token sets (threshold 0.60)
* per-backend buckets, TTL expiry, JSON persistence across runs (thread-safe)

The cache stores the *raw search payload* so results can be re-fed through the
same formatting path without any special-casing.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.60

_TOKEN_SPLIT = re.compile(r"[^0-9a-zA-Z一-鿿]+")


def normalize_query(query: str) -> str:
    """Normalise a query for cache-keying: strip punctuation, squeeze whitespace."""
    text = " ".join(str(query or "").lower().split())
    return _TOKEN_SPLIT.sub(" ", text).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in normalize_query(text).split() if t}


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Jaccard similarity between two token collections (0.0 - 1.0)."""
    set_a, set_b = set(a), set(b)
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union)


class SearchCache:
    """Thread-safe, TTL-aware, JSON-persisted cache for search payloads."""

    def __init__(self, path: str = "./search_cache.json", ttl_hours: int = 48) -> None:
        self._path = Path(path)
        self._ttl_seconds = ttl_hours * 3600
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get(self, query: str, backend: str = "tavily") -> Optional[Dict[str, Any]]:
        """Return a cached payload for ``query`` (exact or similar), else None.

        The returned dict contains the stored ``results`` plus ``_from_cache``.
        """
        with self._lock:
            bucket = self._data.get(backend, {})
            if not bucket:
                return None

            now = time.time()
            norm = normalize_query(query)
            exact = bucket.get(norm)
            if exact is not None and self._fresh(exact, now):
                return {"results": exact["results"], "_from_cache": True}

            candidate = self._best_similar(bucket, norm, now)
            if candidate is not None:
                return {"results": candidate["results"], "_from_cache": True}

        return None

    def put(self, query: str, payload: Dict[str, Any], backend: str = "tavily") -> None:
        """Store search results for ``query`` under the given backend bucket."""
        results = payload.get("results", []) if isinstance(payload, dict) else []
        with self._lock:
            bucket = self._data.setdefault(backend, {})
            bucket[normalize_query(query)] = {
                "results": results,
                "ts": time.time(),
            }
            self._prune(bucket)
            self._save()

    def clear(self) -> None:
        """Wipe all cached entries (used by the eval harness for before runs)."""
        with self._lock:
            self._data.clear()
            self._save()

    @property
    def size(self) -> int:
        with self._lock:
            return sum(len(bucket) for bucket in self._data.values())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _fresh(self, entry: Dict[str, Any], now: float) -> bool:
        return (now - float(entry.get("ts", 0.0))) < self._ttl_seconds

    def _best_similar(
        self, bucket: Dict[str, Dict[str, Any]], norm: str, now: float
    ) -> Optional[Dict[str, Any]]:
        """Find the freshest entry whose token overlap with the query passes threshold."""
        query_tokens = _tokens(norm)
        best: Optional[Dict[str, Any]] = None
        best_score = SIMILARITY_THRESHOLD
        for norm_key, entry in bucket.items():
            if not self._fresh(entry, now):
                continue
            if norm_key == norm:
                continue
            score = jaccard(query_tokens, _tokens(norm_key))
            if score > best_score:
                best_score = score
                best = entry
        return best

    def _prune(self, bucket: Dict[str, Dict[str, Any]]) -> None:
        now = time.time()
        expired = [key for key, entry in bucket.items() if not self._fresh(entry, now)]
        for key in expired:
            del bucket[key]
        if expired:
            logger.info("Search cache pruned %d expired entries", len(expired))

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            self._data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(self._data, dict):
                self._data = {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load search cache from %s: %s", self._path, exc)
            self._data = {}

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Failed to persist search cache to %s: %s", self._path, exc)