"""Validate and summarize paired online checkpoints without any network calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean, median

from eval.compare import _citation_summary
from eval.judge import DIMENSIONS, valid_scores

FIELDS = ("id", "title", "intent", "query")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _usage(item: dict) -> tuple[int, int] | None:
    if (
        not item.get("complete")
        or item.get("failed_calls") != 0
        or not (
            item["started_calls"]
            == item["completed_calls"]
            == item["covered_calls"]
            > 0
        )
        or not all(
            type(item[k]) is int and item[k] >= 0
            for k in ("input_tokens", "output_tokens")
        )
    ):
        return None
    return item["input_tokens"], item["output_tokens"]


def inspect_arm(topic: dict, arm: str, row: dict, plan: dict, digest: str) -> dict:
    """Check identities and query sequences before combining any metrics."""
    items = row["todo_items"]
    tasks, metrics = plan["tasks"], row["metrics"]
    if (
        row["topic_id"] != topic["id"]
        or not (row["topic"] == plan["topic"] == topic["topic"])
        or row["plan_sha256"] != digest
        or [[t[k] for k in FIELDS] for t in items]
        != [[t[k] for k in FIELDS] for t in tasks]
        or len({t["id"] for t in tasks}) != len(tasks)
        or plan["fallback"]
        or not 3 <= len(tasks) <= 5
    ):
        raise ValueError(f"plan mismatch: {topic['id']} {arm}")
    search = metrics["search"]
    queries = {r["task_id"]: r["queries_expanded"] for r in metrics["tasks"]}
    expected = {
        t["id"]: [t["query"]] if arm == "before" else t["planned_queries"]
        for t in tasks
    }
    seconds = round(plan["seconds"] + row["e2e_seconds"], 3)
    if seconds != row["seconds_with_plan"]:
        raise ValueError("inconsistent wall time")
    complete = row["research_status"] == "ok" and not row.get("report_fallback")
    partial = (
        row["research_status"] == "partial"
        and row.get("report_fallback") == "partial_report"
    )
    delivered = (
        (complete or partial)
        and bool(row["report"])
        and not row.get("planning_fallback")
        and all(t["status"] == "completed" for t in items)
        and metrics["llm_usage"]["started_calls"] == len(tasks) + 1
        and not search["cache_hits"]
        and not search["failed_calls"]
        and not search.get("skipped")
        and queries == expected
        and all(
            len(t["planned_queries"]) == 3 and t["planned_queries"][0] == t["query"]
            for t in tasks
        )
        and sum(map(len, queries.values()))
        == search["real_calls"] + search.get("coalesced", 0)
        and metrics["report_evidence_mode"]
        == ("prefix" if arm == "before" else "focused")
    )
    p, r, j = map(
        _usage, (plan["usage"], metrics["llm_usage"], row.get("judge_usage", {}))
    )
    scores = (row.get("judge") or {}).get("scores")
    if not valid_scores(scores):
        scores = {}
    return {
        "topic": topic["id"],
        "arm": arm,
        "plan_sha256": digest,
        "research_ok": delivered and complete,
        "delivered": delivered,
        "fallback": row.get("report_fallback"),
        "tasks": len(tasks),
        "plan_seconds": plan["seconds"],
        "run_seconds": row["e2e_seconds"],
        "e2e_seconds": seconds,
        "task_seconds": metrics["task_execution_seconds"],
        "report_seconds": metrics["report_seconds"],
        "sum_search_seconds": search["search_seconds"],
        "sum_summary_seconds": round(
            sum(t["summarize_seconds"] for t in metrics["tasks"]), 3
        ),
        "plan_calls": plan["usage"]["started_calls"],
        "run_calls": metrics["llm_usage"]["started_calls"],
        "plan_input": p[0] if p else None,
        "plan_output": p[1] if p else None,
        "run_input": r[0] if r else None,
        "run_output": r[1] if r else None,
        "input_tokens": p[0] + r[0] if p and r else None,
        "output_tokens": p[1] + r[1] if p and r else None,
        "tokens": sum(p) + sum(r) if p and r else None,
        "search_calls": search["real_calls"],
        "failed_searches": search["failed_calls"],
        "cache_hits": search["cache_hits"],
        "candidates": sum(t["results_before_rerank"] for t in metrics["tasks"]),
        "kept": sum(len(t["sources"]) for t in items),
        "judge_calls": row.get("judge_usage", {}).get("started_calls", 0),
        "judge_input": j[0] if j else None,
        "judge_output": j[1] if j else None,
        **{key: scores.get(key) for key in DIMENSIONS},
        "score": mean(scores[k] for k in DIMENSIONS) if scores else None,
    }


def summarize(
    folder: Path, *, include_partial: bool = False
) -> tuple[list[dict], dict]:
    """Report paired metrics and separate usage from all recorded requests."""
    design = _load(folder / "design.json")
    rows, raw = [], {}
    if not design["topics"] or len(set(t["id"] for t in design["topics"])) != len(
        design["topics"]
    ):
        raise ValueError("empty or duplicate topic list")
    arms = ("before", "after")
    complete, scored, metered = [], [], []
    for topic in design["topics"]:
        key = topic["id"]
        if sorted(design["orders"][key]) != sorted(arms):
            raise ValueError("wrong comparison order")
        path = folder / f"{key}.plan.json"
        plan = _load(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pair = []
        for arm in arms:
            original = folder / f"{key}.{arm}.json"
            doc = _load(original)
            review_path = folder / f"{key}.{arm}.review.json"
            if review_path.exists():
                review = _load(review_path)
                if (
                    doc.get("judge")
                    or doc.get("report_fallback") != "partial_report"
                    or review["source_sha256"]
                    != hashlib.sha256(original.read_bytes()).hexdigest()
                    or review["judge_model"] != design["judge_model"]
                    or review["judge_rubric"] != design["judge_rubric"]
                ):
                    raise ValueError("mismatched supplemental review")
                doc.update(judge=review["judge"], judge_usage=review["judge_usage"])
            raw[key, arm] = doc
            record = inspect_arm(topic, arm, doc, plan, digest)
            record["first"] = design["orders"][key][0] == arm
            pair.append(record)
        rows.extend(pair)
        if all(r["delivered" if include_partial else "research_ok"] for r in pair):
            complete.append(key)
            if all(r["score"] is not None for r in pair):
                scored.append(key)
            if all(r["tokens"] is not None for r in pair):
                metered.append(key)

    summary = {
        "requested": len(design["topics"]),
        "include_partial": include_partial,
        "included": complete,
        "scored": scored,
        "metered": metered,
    }
    for arm in arms:
        pairs = [r for r in rows if r["arm"] == arm and r["topic"] in complete]
        if not pairs:
            continue
        totals = {
            k: sum(r[k] for r in pairs)
            for k in ("tasks", "search_calls", "candidates", "kept")
        }
        cited = _citation_summary([raw[r["topic"], arm] for r in pairs])
        if cited:
            totals["cited_urls"] = cited[0]
        for k in (
            "plan_seconds",
            "run_seconds",
            "e2e_seconds",
            "task_seconds",
            "report_seconds",
        ):
            totals["mean_" + k] = mean(r[k] for r in pairs)
        totals["median_e2e_seconds"] = median(r["e2e_seconds"] for r in pairs)
        if metered:
            for k in (
                "input_tokens",
                "output_tokens",
                "tokens",
                "run_input",
                "run_output",
            ):
                totals[k] = sum(r[k] for r in pairs if r["topic"] in metered)
        if scored:
            for k in (*DIMENSIONS, "score"):
                totals[k] = mean(r[k] for r in pairs if r["topic"] in scored)
        summary[arm] = totals
    # Plans are in both comparisons but each was executed only once.
    for stage in ("plan", "run", "judge"):
        items = [r for r in rows if stage != "plan" or r["first"]]
        summary[stage + "_calls"] = sum(r[stage + "_calls"] for r in items)
        summary[stage + "_tokens"] = (
            sum(r[stage + "_input"] + r[stage + "_output"] for r in items)
            if all(r[stage + "_input"] is not None for r in items)
            else None
        )
    return rows, summary


def main() -> None:
    """Export only aggregate counts and per-topic metrics, never prompts or secrets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--include-partial",
        action="store_true",
        help="Include delivered partial reports, retaining their flags",
    )
    args = parser.parse_args()
    rows, summary = summarize(args.folder, include_partial=args.include_partial)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    if any(
        len(summary[k]) != summary["requested"]
        for k in ("included", "scored", "metered")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
