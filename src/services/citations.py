"""Extract cited statements and flag numeric literals for human review."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

# The renderer appends one or more unescaped IDs to each accepted bullet.
REFERENCE = re.compile(r"(?<!\\)\[(T[0-9]+-S[0-9]+)\]")
_NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)*(?:[ \t]*%)?")


def numeric_literals(text: str, *, prefix_chars: int | None = None) -> set[str]:
    """Normalize grouping and width, keeping decimals, versions and % distinct.

    Ignore isolated single digits such as list numbers. These are unsigned
    literal matches only. No scale, sign, date or unit inference is attempted.
    For a prefix, match against the whole snapshot to exclude a cut-off value.
    """
    stop = None
    if prefix_chars is not None:
        stop = len(unicodedata.normalize("NFKC", text[:prefix_chars]))
    text = REFERENCE.sub(
        lambda m: " " * len(m.group()), unicodedata.normalize("NFKC", text)
    )
    values = set()
    for match in _NUMBER.finditer(text):
        if stop is not None and match.end() > stop:
            break
        value = "".join(match.group().replace(",", "").split())
        if len(value) >= 2:
            values.add(value)
    return values


@dataclass(frozen=True)
class Statement:
    """One body bullet with its one-based Markdown line and cited evidence IDs."""

    line: int
    text: str
    source_ids: tuple[str, ...]


def cited_statements(report: str) -> Iterator[Statement]:
    """Read only generated body bullets, excluding the heading and bibliography."""
    for line, raw in enumerate(report.split("\n"), 1):
        raw = raw.strip()
        if raw == "## 参考来源":
            break
        if raw.startswith("- "):
            ids = tuple(dict.fromkeys(REFERENCE.findall(raw)))
            if ids:
                yield Statement(line, REFERENCE.sub("", raw[2:]).strip(), ids)


def audit_citations(report: str, excerpts: Mapping[str, str]) -> dict:
    """Count distinct values per statement across the union of its cited excerpts."""
    index = {key: numeric_literals(value) for key, value in excerpts.items()}
    cited = numeric = checked = matched = 0
    unmatched = []
    for statement in cited_statements(report):
        cited += 1
        values = numeric_literals(statement.text)
        if not values:
            continue
        numeric += 1
        checked += len(values)
        missing = values.copy()
        for key in statement.source_ids:
            missing.difference_update(index.get(key, ()))
        matched += len(values) - len(missing)
        if missing:
            unmatched.append(
                {
                    "line": statement.line,
                    "values": sorted(missing),
                    "source_ids": list(statement.source_ids),
                }
            )
    return {
        "cited_statements": cited,
        "numeric_statements": numeric,
        "values_checked": checked,
        "values_matched": matched,
        "unmatched": unmatched,
    }
