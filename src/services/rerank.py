"""Deterministic bilingual lexical reranking and conservative web URL deduplication."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any
from urllib.parse import unquote_plus, urlsplit, urlunsplit

_TERM_RE = re.compile(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", re.UNICODE)
_MAX_SNIPPET_CHARS = 800
_TRACKING_PARAMS = {"gclid", "fbclid", "msclkid"}


def _terms(text: str) -> set[str]:
    """Use words for Latin text and overlapping bigrams for unsegmented Han text."""
    terms = set()
    for token in _TERM_RE.findall(unicodedata.normalize("NFKC", text).casefold()):
        if "\u3400" <= token[0] <= "\u9fff" and len(token) > 1:
            terms.update(token[i : i + 2] for i in range(len(token) - 1))
        else:
            terms.add(token)
    return terms


def canonical_url(url: str) -> str | None:
    """Group equivalent HTTP URLs while preserving case-sensitive paths and query order."""
    if any(ch.isspace() or ord(ch) < 32 for ch in url) or "\\" in url:
        return None
    try:
        parts = urlsplit(url)
        if (
            parts.scheme not in {"https", "http"}
            or not parts.hostname
            or parts.username is not None
        ):
            return None
        host = parts.hostname.lower()
        if ":" in host:  # IPv6 authority
            host = f"[{host}]"
        if parts.port is not None and (parts.scheme, parts.port) not in {
            ("https", 443),
            ("http", 80),
        }:
            host = f"{host}:{parts.port}"
    except ValueError:
        return None

    retained = []
    for field in parts.query.split("&"):
        name = unquote_plus(field.partition("=")[0]).casefold()
        if not (name.startswith("utm_") or name in _TRACKING_PARAMS):
            retained.append(field)
    return urlunsplit((parts.scheme, host, parts.path or "/", "&".join(retained), ""))


def _score(source: dict[str, Any], query_terms: set[str]) -> float:
    title = str(source.get("title") or "")
    snippet = str(source.get("content") or source.get("raw_content") or "")
    return 2 * len(_terms(title) & query_terms) + len(
        _terms(snippet[:_MAX_SNIPPET_CHARS]) & query_terms
    )


def score_source(source: dict[str, Any], query: str, intent: str) -> float:
    """Score title matches twice as highly as excerpt matches."""
    return _score(source, _terms(f"{query} {intent}"))


def rerank_results(
    results: Iterable[dict[str, Any]], query: str, intent: str, top_k: int
) -> list[dict[str, Any]]:
    """Keep the richest copy per URL. Ties preserve the order of the first appearance."""
    deduped: dict[str, dict[str, Any]] = {}
    for item in results:
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            continue
        key = canonical_url(item["url"].strip())
        if not key:
            continue
        previous = deduped.get(key)
        if previous is None or _content_size(item) > _content_size(previous):
            deduped[key] = item

    merged = list(deduped.values())
    if not top_k or top_k <= 0:
        return merged
    terms = _terms(f"{query} {intent}")
    return sorted(merged, key=lambda item: _score(item, terms), reverse=True)[:top_k]


def _content_size(item: dict[str, Any]) -> int:
    return max(len(str(item.get(field) or "")) for field in ("content", "raw_content"))
