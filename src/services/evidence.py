"""Build the source snapshots used by summarization, reporting and evaluation."""

from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import quote

from models import SourceEvidence
from services.rerank import canonical_url

MAX_EXCERPT_CHARS = 2400


def evidence_excerpt(item: dict[str, Any], full_page: bool) -> str:
    """Select the same bounded evidence text for review, snapshots and summaries."""
    snippet, raw = item.get("content"), item.get("raw_content")
    snippet = snippet.strip()[:MAX_EXCERPT_CHARS] if isinstance(snippet, str) else ""
    raw = raw.strip()[:MAX_EXCERPT_CHARS] if full_page and isinstance(raw, str) else ""
    if raw and raw != snippet:
        text = raw if raw.startswith(snippet) else f"{snippet}\n{raw}".strip()
    else:
        text = snippet
    return text[:MAX_EXCERPT_CHARS]


def collect_evidence(
    results: list[dict[str, Any]], task_id: int, full_page: bool
) -> list[SourceEvidence]:
    """Keep citable HTTP(S) documents with nonempty text in retrieval order."""
    evidence: list[SourceEvidence] = []
    seen: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        key = canonical_url(url)
        if not key or key in seen:
            continue
        text = evidence_excerpt(item, full_page)
        if not text:
            continue
        seen.add(key)
        evidence.append(
            {
                "id": f"T{task_id}-S{len(evidence) + 1}",
                "title": " ".join(str(item.get("title") or url).split())[:300],
                "url": url,
                "excerpt": text,
            }
        )
    return evidence


def markdown_text(text: str) -> str:
    """Render untrusted titles or model statements as one literal Markdown line."""
    literal = re.sub(
        r"([\\\[\]*_\x60<>|~#])",
        r"\\\1",
        html.escape(" ".join(text.split()), quote=False),
    )
    return re.sub(r"^(\d*)([.)+-])(?=\s)", r"\1\\\2", literal)


def source_line(source: SourceEvidence) -> str:
    """Render the link from the saved record, never from model output."""
    url = quote(source["url"], safe=":/?#@!$&'()*+,;=%~-._")
    return f"- [{source['id']}] [{markdown_text(source['title'])}](<{url}>)"
