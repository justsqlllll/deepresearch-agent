"""Build a task-local, extractive evidence view for the summarizer."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NamedTuple

from models import SourceEvidence
from services.citations import numeric_literals
from services.rerank import lexical_terms

SOURCE_LIMIT = 1150
_GAP = "\n[…]\n"
_NAV = re.compile(
    r"(?:首页|登录|注册|返回顶部|展开全文|阅读更多|相关推荐|上一篇|下一篇|"
    r"home|sign in|log in|sign up|read more|back to top|accept cookies|"
    r"privacy policy|skip to (?:main )?content|menu|share|subscribe|"
    r"!\[.*?\]\(.*?\)|https?://\S+|\S+\.(?:jpg|gif|png|webp)|[|:\s-]+)",
    re.I,
)
_BREAK = re.compile(r"\n+|(?<=[。！？])|(?<=[.!?])(?=[ \t]+)(?![ \t]*\|)")
_Span = tuple[int, int]


class MarkdownTable(NamedTuple):
    """Offsets into the verbatim snapshot, with the separator in the header."""

    header: _Span
    rows: list[_Span]
    end: int


def _cells(line: str) -> list[str]:
    # The provider sometimes appends its own omission marker after a row.
    row = line.strip().removesuffix("[...]").rstrip()
    return re.split(r"(?<!\\)\|", row.removeprefix("|").removesuffix("|"))


def markdown_tables(text: str) -> Iterator[MarkdownTable]:
    """Recognize pipe tables with aligned header and separator column counts."""
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def is_header(i: int) -> bool:
        if i + 1 >= len(lines) or "|" not in lines[i + 1]:
            return False
        cells = _cells(lines[i + 1])
        return (
            len(cells) >= 2
            and all(re.fullmatch(r":?-{3,}:?", s.strip()) for s in cells)
            and len(_cells(lines[i])) == len(cells)
        )

    i = 0
    while i < len(lines):
        if not is_header(i):
            i += 1
            continue
        header = (offsets[i], offsets[i + 2])
        width = len(_cells(lines[i]))
        closed = lines[i].rstrip().endswith("|")
        rows = []
        i += 2
        while i < len(lines) and "|" in lines[i] and not is_header(i):
            line = lines[i].strip().removesuffix("[...]").rstrip()
            # Discard incomplete rows at a truncated snapshot boundary.
            if len(_cells(line)) == width and (not closed or line.endswith("|")):
                rows.append((offsets[i], offsets[i + 1]))
            i += 1
        yield MarkdownTable(header, rows, offsets[i])


class _Part(NamedTuple):
    start: int
    end: int
    key: str
    terms: set[str]
    score: int
    header: _Span | None


def _parts(text: str) -> Iterator[tuple[int, int]]:
    """Split sentences and long runs without cutting a numeric literal in two."""
    start = 0
    for end in [*(m.start() for m in _BREAK.finditer(text)), len(text)]:
        while end - start > 360:
            cut = start + 320
            for i in range(cut, start + 160, -1):
                if text[i] in " \t，,；;" and not text[i - 1].isdecimal():
                    cut = i + 1
                    break
            if text[cut - 1].isdecimal() or text[cut - 1] in ".,，．":
                while cut < end and (text[cut].isdecimal() or text[cut] in ".,%％，．"):
                    cut += 1
            yield start, cut
            start = cut
        if start < end:
            yield start, end
        start = end


def _units(text: str, keep_headers: bool) -> Iterator[tuple[int, int, _Span | None]]:
    pos = 0
    if keep_headers:
        for table in markdown_tables(text):
            for a, b in _parts(text[pos : table.header[0]]):
                yield pos + a, pos + b, None
            for a, b in table.rows:
                yield a, b, table.header
            pos = table.end
    for a, b in _parts(text[pos:]):
        yield pos + a, pos + b, None


def _select(text: str, wanted: set[str], seen: set[str], keep_headers: bool) -> str:
    candidates = []
    local = set()
    for start, end, header in _units(text, keep_headers):
        part = text[start:end].strip()
        label = part.strip("#*- ")
        if not label or _NAV.fullmatch(label) or not any(c.isalnum() for c in label):
            continue
        # Preserve case, qualifiers, units and differing values. Suppress only
        # substantial literal repeats, never a shared heading or table label.
        key = " ".join(part.split())
        if header is None and len(key) >= 24 and not part.startswith(("#", "|")):
            if key in local or key in seen:
                continue
            local.add(key)
        terms = lexical_terms(part) & wanted
        if header:
            terms |= lexical_terms(text[slice(*header)]) & wanted
        score = 3 * len(terms) + min(3, len(numeric_literals(part)))
        candidates.append(_Part(start, end, key, terms, score, header))

    # Reward coverage of distinct parts of the task and retain nearby context.
    covered = set()
    chosen = []
    boundaries = set()
    remaining = SOURCE_LIMIT

    def priority(part: _Part) -> int:
        return (
            part.score
            + 3 * len(part.terms - covered)
            + 2 * (part.start in boundaries or part.end in boundaries)
        )

    while candidates and remaining > 0:
        best = max(candidates, key=priority)
        candidates.remove(best)
        start, end, key, terms, _, header = best
        cost = end - start + (len(_GAP) if chosen else 0)
        add_header = header is not None and header not in chosen
        if add_header:
            cost += header[1] - header[0] + len(_GAP)
        if cost > remaining:
            continue
        if add_header:
            chosen.append(header)
            boundaries.update(header)
        chosen.append((start, end))
        boundaries.update((start, end))
        covered.update(terms)
        seen.add(key)
        remaining -= cost
    fragments = []
    previous = None
    for start, end in sorted(chosen):
        if previous is not None and start != previous:
            fragments.append(_GAP)
        fragments.append(text[start:end])
        previous = end
    return "".join(fragments).strip()


def compact_sources(
    sources: list[SourceEvidence], goal: str, *, keep_headers: bool = False
) -> list[SourceEvidence]:
    """Select original text in source order, preserving IDs and input snapshots."""
    wanted = lexical_terms(goal)
    seen: set[str] = set()
    result = []
    for source in sources:
        excerpt = _select(source["excerpt"], wanted, seen, keep_headers)
        if excerpt:
            result.append({**source, "excerpt": excerpt})
    return result
