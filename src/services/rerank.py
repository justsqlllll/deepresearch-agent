"""Lexical relevance reranking for merged search results.

Zero-Latency pipeline stage: no extra LLM call. Each source is scored by token
overlap between the query/intent and the source title+snippet (titles weighted
heavily since snippets are already noisy). Entries with the same URL are first
de-duplicated (keeping the richest variant), then the top-k best are returned.

Heuristics are deliberately simple and deterministic so the stage can be unit
tested without any network or model dependency.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List

_TITLE_BONUS = 2.0
_SNIPPET_WEIGHT = 1.0
_MAX_SNIPPET_CHARS = 800

_TOKEN_RE = re.compile(r"[0-9a-zA-Z一-鿿]+")


def _tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "")]


def _overlap_score(tokens: List[str], reference_tokens: set[str]) -> float:
    """Weighted token overlap: shared unique tokens count, scaled by query size.

    Longer queries weight hits slightly more so a single weak overlap cannot
    dominate the ranking; each additional matching token still adds value.
    """
    if not reference_tokens:
        return 0.0
    matched = set(tokens) & reference_tokens
    return len(matched) * (1.0 + 0.05 * len(reference_tokens))


def score_source(source: Dict[str, Any], query: str, intent: str) -> float:
    """Compute a deterministic relevance score in [0, ~30] for one source."""
    title = str(source.get("title") or source.get("url") or "")
    content = str(source.get("content") or "")

    query_tokens = set(_tokenize(f"{query} {intent}"))
    title_score = _overlap_score(_tokenize(title), query_tokens)
    snippet_score = _overlap_score(_tokenize(content[:_MAX_SNIPPET_CHARS]), query_tokens)

    url = str(source.get("url") or "")
    position_bonus = 0.5 if url.split("/")[-2:-1] and re.match(r"^https?://", url) else 0.0

    return _TITLE_BONUS * title_score + _SNIPPET_WEIGHT * snippet_score + position_bonus


def rerank_results(
    results: Iterable[Dict[str, Any]],
    query: str,
    intent: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    """De-duplicate by URL, score, sort descending, keep top_k (best-variant merge).

    ``top_k <= 0`` returns the de-duplicated list in original order (rerank off).
    """

    deduped: Dict[str, Dict[str, Any]] = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "")
        if not url:
            continue
        existing = deduped.get(url)
        if existing is None:
            deduped[url] = item
            continue
        # keep the variant with the richest content
        if len(str(item.get("content") or "")) > len(str(existing.get("content") or "")):
            deduped[url] = item

    merged = list(deduped.values())
    if top_k is None or top_k <= 0:
        # rerank disabled: keep the deduplicated (original) order
        return merged

    # always order by relevance, then truncate — even when nothing gets dropped,
    # the downstream summarizer benefits from reading the most relevant sources first
    scored = [(score_source(item, query, intent), item) for item in merged]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    ranked = [item for _, item in scored]
    return ranked[:top_k]