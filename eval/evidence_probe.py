"""Replay archived reports to measure numeric visibility under fixed excerpt limits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from eval.judge import evidence_text
from services.citations import cited_statements, numeric_literals
from services.passages import writer_excerpts


def _records(path: Path) -> list[dict]:
    """Load v2 benchmark, HTTP JSON or live_smoke event archives without network I/O."""
    with path.open(encoding="utf-8-sig") as handle:
        if path.suffix == ".jsonl":
            events = [json.loads(line) for line in handle if line.strip()]
            if not events or events[-1]["type"] != "done":
                raise ValueError("incomplete stream")
            plan = next(e for e in events if e["type"] == "todo_list")
            tasks = {
                e["task_id"]: e
                for e in events
                if e["type"] == "task_status" and e.get("status") == "completed"
            }
            final = next(e for e in events if e["type"] == "final_report")
            return [
                {
                    **final,
                    "research_mode": plan.get("research_mode"),
                    "planning_fallback": plan.get("planning_fallback"),
                    "todo_items": [tasks[t["id"]] for t in plan["tasks"]],
                }
            ]
        doc = json.load(handle)
    if "topics" in doc:
        if doc.get("schema_version") != 2 or not doc["topics"]:
            raise ValueError("expected v2 benchmarks with evidence snapshots")
        return doc["topics"]
    return [{**doc, "report": doc["report_markdown"]}]


def _targets(
    report: str, excerpts: dict[str, str], full: dict[str, str]
) -> set[tuple[int, str]]:
    numbers = {
        key: numeric_literals(full[key], prefix_chars=len(text))
        if len(text) < len(full[key]) and full[key].startswith(text)
        else numeric_literals(text)
        for key, text in excerpts.items()
    }
    found = set()
    for claim in cited_statements(report):
        values = numeric_literals(claim.text)
        for key in claim.source_ids:
            found.update((claim.line, value) for value in values & numbers[key])
    return found


def _views(tasks: list[dict], report: str, stage: str, mode: str) -> dict[str, str]:
    if stage == "judge":
        rows = json.loads(evidence_text(tasks, report, mode=mode))
        return {s["id"]: s["excerpt"] for s in rows}
    return {
        key: text
        for task in tasks
        for key, text in writer_excerpts(task["sources"], task["summary"], mode).items()
    }


def measure(row: dict) -> list[dict]:
    """Use only complete reports. Count distinct (statement, literal) pairs."""
    tasks, report = row.get("todo_items"), row.get("report")
    metrics = row.get("telemetry") or row.get("metrics") or {}
    if (
        row.get("research_status", "ok") != "ok"
        or row.get("planning_fallback")
        or row.get("report_fallback")
        or row.get("research_mode") == "brief"
        or metrics.get("research_mode") == "brief"
        or (metrics.get("search") or {}).get("failed_calls")
        or not tasks
        or not report
        or any(
            t["status"] != "completed" or not t.get("summary") or not t.get("sources")
            for t in tasks
        )
    ):
        raise ValueError("expected complete standard-mode tasks and report")
    sources = [s for t in tasks for s in t["sources"]]
    full = {s["id"]: s["excerpt"] for s in sources}
    claims = list(cited_statements(report))
    if (
        len(full) != len(sources)
        or not claims
        or not all(s["url"] and s["excerpt"] for s in sources)
        or any(key not in full for c in claims for key in c.source_ids)
    ):
        raise ValueError("missing or ambiguous citation evidence")
    eligible = _targets(report, full, full)
    rows = []
    for stage in ("writer", "judge"):
        before = _views(tasks, report, stage, "prefix")
        after = _views(tasks, report, stage, "focused")
        if any(len(after[key]) > len(before[key]) for key in full):
            raise ValueError("excerpt budget exceeded")
        # A clipped number at a window edge cannot introduce a new target.
        left = eligible & _targets(report, before, full)
        right = eligible & _targets(report, after, full)
        rows.append(
            {
                "stage": stage,
                "tasks": len(tasks),
                "sources": len(full),
                "statements": len(claims),
                "values": sum(len(numeric_literals(c.text)) for c in claims),
                "eligible": len(eligible),
                "prefix_hits": len(left),
                "focused_hits": len(right),
                "gained": len(right - left),
                "lost": len(left - right),
                "prefix_chars": sum(map(len, before.values())),
                "focused_chars": sum(map(len, after.values())),
            }
        )
    return rows


def main() -> None:
    """Print micro totals and save per-report counts without excerpts or prompts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows, seen = [], set()
    for path in args.archives:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for i, item in enumerate(_records(path), 1):
            if item.get("report") in seen:
                parser.error(f"duplicate report: {path.name} #{i}")
            seen.add(item.get("report"))
            for counts in measure(item):
                rows.append(
                    {
                        "archive": path.name,
                        "sha256": digest,
                        "record": i,
                        **counts,
                    }
                )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    for stage in ("writer", "judge"):
        batch = [r for r in rows if r["stage"] == stage]
        totals = {
            key: sum(r[key] for r in batch)
            for key in batch[0]
            if key not in {"archive", "sha256", "record", "stage"}
        }
        sys.stdout.write(f"{stage}: {len(batch)} reports, {json.dumps(totals)}\n")


if __name__ == "__main__":
    main()
