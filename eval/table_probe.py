"""Replay local search snapshots and count intact data rows with their column titles."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from services.passages import writer_excerpts
from services.summary_budget import SOURCE_LIMIT, compact_sources, markdown_tables


def measure(snapshot: dict) -> Counter:
    """Count distinct (header, complete row) pairs independently within each source."""
    counts = Counter()
    for task in snapshot["tasks"]:
        sources = task["sources"]
        goal = " ".join(task[k] for k in ("title", "intent", "query"))
        views = {
            name: {
                s["id"]: s["excerpt"]
                for s in compact_sources(sources, goal, keep_headers=keep)
            }
            for name, keep in (("old", False), ("new", True))
        }
        for source in sources:
            text = source["excerpt"]
            pairs = {
                (
                    text[slice(*table.header)].splitlines()[0].strip(),
                    text[slice(*row)].strip(),
                )
                for table in markdown_tables(text)
                for row in table.rows
            }
            counts.update(
                sources=1, tables_with_data_sources=int(bool(pairs)), rows=len(pairs)
            )
            for name, view in views.items():
                excerpt = view.get(source["id"], "")
                if len(excerpt) > SOURCE_LIMIT:
                    raise ValueError("exceeded per-source character budget")
                counts[name + "_chars"] += len(excerpt)
                lines = [s.strip() for s in excerpt.splitlines()]
                for header, row in pairs:
                    if row in lines:
                        counts[name + "_rows"] += 1
                        if header in lines[: lines.index(row)]:
                            counts[name + "_with_header"] += 1
    return counts


def writer_changes(snapshot: dict, batch: dict) -> list[str]:
    """Find the source IDs whose fallback prefixes were shifted to protect numbers."""
    affected = []
    for task, item in zip(snapshot["tasks"], batch["items"], strict=True):
        if task["id"] != item["id"]:
            raise ValueError("inconsistent task IDs")
        args = (task["sources"], item["summary"], "focused")
        old = writer_excerpts(*args, protect_numbers=False)
        new = writer_excerpts(*args, protect_numbers=True)
        affected.extend(key for key in old if old[key] != new[key])
    return affected


def main() -> None:
    """Run on ablation search archives without provider access."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    files = sorted(args.folder.glob("*.search.json"))
    if not files:
        parser.error("expected *.search.json snapshots")
    total = Counter()
    for path in files:
        snapshot = json.loads(path.read_bytes())
        counts = measure(snapshot)
        for level in ("long", "short"):
            batch = path.with_name(
                path.name.removesuffix("search.json") + level + ".json"
            )
            if batch.exists():
                changed = writer_changes(snapshot, json.loads(batch.read_bytes()))
                counts[level + "_shifted"] = len(changed)
                if changed:
                    sys.stdout.write(
                        f"{path.name} {level} shifted: {', '.join(changed)}\n"
                    )
        total.update(counts)
        sys.stdout.write(f"{path.name} {json.dumps(counts)}\n")
    sys.stdout.write(f"total {json.dumps(total)}\n")


if __name__ == "__main__":
    main()
