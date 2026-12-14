"""Deterministic bilingual lexical reranking and conservative web URL deduplication."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import unquote_plus, urlsplit, urlunsplit

_TERM_RE = re.compile(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", re.UNICODE)
_MAX_SNIPPET_CHARS = 800
_TRACKING_PARAMS = {"gclid", "fbclid", "msclkid"}


def lexical_terms(text: str) -> set[str]:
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


def _score(
    source: dict[str, Any], query_terms: set[str], snippet: str | None = None
) -> float:
    title = str(source.get("title") or "")
    if snippet is None:
        snippet = str(source.get("content") or source.get("raw_content") or "")
    return 2 * len(lexical_terms(title) & query_terms) + len(
        lexical_terms(snippet[:_MAX_SNIPPET_CHARS]) & query_terms
    )


def score_source(source: dict[str, Any], query: str, intent: str) -> float:
    """Score title matches twice as highly as excerpt matches."""
    return _score(source, lexical_terms(f"{query} {intent}"))


def rerank_results(
    results: Iterable[dict[str, Any]],
    query: str,
    intent: str,
    top_k: int,
    *,
    excerpt: Callable[[dict[str, Any]], str] | None = None,
    allow_metadata: bool = False,
) -> list[dict[str, Any]]:
    """Rank by visible evidence when supplied. First appearance breaks ties.

    With an excerpt selector, discard unquotable results before URL deduplication.
    Metadata-only search can retain those rows, but a citable copy always wins.
    """
    deduped: dict[str, tuple[dict[str, Any], str | None, int]] = {}
    for item in results:
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            continue
        key = canonical_url(item["url"].strip())
        if not key:
            continue
        text = excerpt(item) if excerpt else None
        if text == "" and not allow_metadata:
            continue
        size = len(text) if text is not None else _content_size(item)
        previous = deduped.get(key)
        if previous is None or size > previous[2]:
            deduped[key] = item, text, size

    merged = list(deduped.values())
    if top_k > 0:
        terms = lexical_terms(f"{query} {intent}")
        merged.sort(key=lambda row: _score(row[0], terms, row[1]), reverse=True)
        merged = merged[:top_k]
    return [item for item, _, _ in merged]


def _content_size(item: dict[str, Any]) -> int:
    return max(len(str(item.get(field) or "")) for field in ("content", "raw_content"))
