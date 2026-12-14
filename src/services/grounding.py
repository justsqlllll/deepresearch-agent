"""Prepare provenance and bounded supporting quotes for one report prompt."""

from __future__ import annotations

from urllib.parse import urlsplit

from models import TodoItem
from services.citations import numeric_literals
from services.passages import summary_hints
from services.rerank import canonical_url

_WINDOW = 180


def _numeric_contexts(snapshot: str, excerpt: str, hint: str) -> list[str]:
    """Quote omitted values only from the same cited snapshot, never the summary."""
    if not hint or snapshot == excerpt:
        return []
    visible = (
        numeric_literals(snapshot, prefix_chars=len(excerpt))
        if snapshot.startswith(excerpt)
        else numeric_literals(excerpt)
    )
    missing = numeric_literals(hint) - visible
    if not missing:
        return []
    missing.intersection_update(numeric_literals(snapshot))
    if not missing:
        return []

    # Search overlapping windows for complementary values. Trim numeric runs
    # touching a cut edge so no partial version, percentage or date is quoted.
    candidates = []
    last = max(0, len(snapshot) - _WINDOW)
    for start in sorted({*range(0, last, _WINDOW // 3), last}):
        end = min(start + _WINDOW, len(snapshot))
        quote = snapshot[start:end]
        edges = "0123456789０１２３４５６７８９,.%，．％"
        if start:
            quote = quote.lstrip(edges)
        if end < len(snapshot):
            quote = quote.rstrip(edges)
        values = missing & numeric_literals(quote)
        if values:
            candidates.append((start, quote, values))
    chosen = []
    while candidates and missing and len(chosen) < 2:
        best = max(candidates, key=lambda row: len(row[2] & missing))
        if not best[2] & missing:
            break
        chosen.append(best)
        missing -= best[2]
        candidates = [row for row in candidates if abs(row[0] - best[0]) >= _WINDOW]
    return [quote for _, quote, _ in sorted(chosen)]


def ground_task(item: dict, task: TodoItem, pages: dict[str, str]) -> None:
    """Enrich only the writer's copy, tracking repeated URLs across tasks."""
    item["intent"] = task.intent[:800]
    hints = summary_hints(task.summary or "")
    for row, source in zip(item["sources"], task.sources, strict=True):
        key = source["id"]
        page = canonical_url(source["url"])
        if page:
            row["host"] = urlsplit(page).hostname
            first = pages.setdefault(page, key)
            if first != key:
                row["same_page_as"] = first
        quotes = _numeric_contexts(
            source["excerpt"], row["excerpt"], hints.get(key, "")
        )
        if quotes:
            row["numeric_contexts"] = quotes
