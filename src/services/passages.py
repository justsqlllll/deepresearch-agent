"""Select verbatim source passages under a fixed per-source character budget."""

from __future__ import annotations

import re
from collections import defaultdict

from models import SourceEvidence
from services.citations import REFERENCE, cited_statements, numeric_literals
from services.rerank import lexical_terms

_GAP = "\n[…]\n"
WRITER_LIMIT = 600


def summary_hints(summary: str) -> dict[str, str]:
    """Associate cited summary lines or table cells with their own IDs only."""
    hints = defaultdict(list)
    for cell in re.split(r"[\n|]", summary):
        for key in dict.fromkeys(REFERENCE.findall(cell)):
            hints[key].append(REFERENCE.sub("", cell))
    return {key: "\n".join(parts) for key, parts in hints.items()}


def report_hints(report: str) -> dict[str, str]:
    """Group the finished report's claims for the independent judging stage."""
    hints = defaultdict(list)
    for statement in cited_statements(report):
        for key in statement.source_ids:
            hints[key].append(statement.text)
    return {key: "\n".join(parts) for key, parts in hints.items()}


def writer_excerpts(
    sources: list[SourceEvidence],
    summary: str | None,
    mode: str,
    *,
    protect_numbers: bool = True,
) -> dict[str, str]:
    """Use only the task summary as a retrieval hint, never the final report."""
    hints = summary_hints(summary) if summary and mode == "focused" else {}
    result = {}
    for source in sources:
        key, text = source["id"], source["excerpt"]
        view = select_passage(text, hints.get(key, ""), WRITER_LIMIT)
        # The ranked windows already reject numeric cuts. The fallback prefix
        # can bisect a number even when all summary terms have been matched.
        if protect_numbers and mode == "focused" and view == text[:WRITER_LIMIT]:
            view = _intact_prefix(text, WRITER_LIMIT)
        result[key] = view
    return result


_VALUE = re.compile(r"\d+(?:[.,，．]\d+)*(?:[ \t]*[%％٪])?")


def _intact_prefix(text: str, limit: int) -> str:
    """Slide a clipped prefix to include the whole value, never splice its digits."""
    if len(text) <= limit:
        return text
    for match in _VALUE.finditer(text):
        if match.start() >= limit:
            break
        if match.end() <= limit:
            continue
        # Preserve a little context for units and qualifiers if it fits.
        if match.end() - match.start() >= limit:
            return text[: match.start()]
        end = min(len(text), match.end() + 12, match.start() + limit)
        while end > match.end() and _splits_value(text, end):
            end -= 1
        start = end - limit
        while start < match.start() and _splits_value(text, start):
            start += 1
        return text[start:end]
    return text[:limit]


def _features(text: str) -> set[str]:
    # Keep whole versions and percentages together instead of scoring their
    # components separately. Ignore isolated letters and list numbers.
    words = {t for t in lexical_terms(text) if len(t) > 1 and not t.isdecimal()}
    return words | {"#" + v for v in numeric_literals(text)}


def _weight(features: set[str]) -> int:
    return sum(4 if term.startswith("#") else 1 for term in features)


def _splits_value(text: str, offset: int) -> bool:
    if not 0 < offset < len(text):
        return False
    left, right = text[offset - 1], text[offset]
    return (left.isdecimal() and (right.isdecimal() or right in ".,，．%％")) or (
        left in ".,，．" and right.isdecimal()
    )


def select_passage(text: str, hint: str, limit: int) -> str:
    """Cover complementary cited terms with up to three ordered, disjoint windows.

    Keep the original prefix on ties. Every fragment is copied from the
    snapshot, and the gap markers count toward the same character limit.
    """
    if limit <= 0:
        return ""
    prefix = text[:limit]
    if len(text) <= limit or not hint or limit < 120:
        return prefix
    wanted = _features(hint)
    baseline = wanted & _features(prefix)
    if baseline == wanted:
        return prefix

    count = min(3, max(1, limit // 160))
    width = (limit - (count - 1) * len(_GAP)) // count
    last = len(text) - width
    starts = list(range(0, last, width // 4)) + [last]
    windows = {
        start: _features(text[start : start + width]) & wanted
        for start in starts
        if not _splits_value(text, start) and not _splits_value(text, start + width)
    }
    covered: set[str] = set()
    chosen: list[int] = []
    for _ in range(count):
        if not windows:
            return prefix
        # Reserve one window for concentrated data. Otherwise a long Chinese
        # table header can outweigh every version and measurement in a row.
        if not chosen:
            best = max(
                windows,
                key=lambda s: (
                    sum(t.startswith("#") for t in windows[s]),
                    _weight(windows[s]),
                ),
            )
        else:
            best = max(windows, key=lambda s: _weight(windows[s] - covered))
        chosen.append(best)
        covered.update(windows[best])
        windows = {s: terms for s, terms in windows.items() if abs(s - best) >= width}
    if _weight(covered) <= _weight(baseline):
        return prefix
    return _GAP.join(text[i : i + width] for i in sorted(chosen))
