"""Verify all four arms, count shared work once and export paired effects offline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

from eval.ablation import FACTORS, digest, fingerprint, validate_retrieval
from eval.blind_review import read_packet, verify_report
from eval.compare import _citation_summary
from eval.judge import DIMENSIONS, RUBRICS, valid_scores
from eval.online_summary import _load, _usage
from services.citations import audit_citations

_SUM = (
    "input_tokens",
    "output_tokens",
    "tokens",
    "summary_tokens",
    "writer_tokens",
    "summary_chars",
    "cited_statements",
    "numeric_statements",
    "values_matched",
    "values_checked",
)
_MEAN = (
    "stage_seconds",
    "fixed_seconds",
    "search_seconds",
    "summary_seconds",
    "writer_seconds",
    *DIMENSIONS,
    "score",
)


def _check_usage(doc, calls=None):
    usage = doc["usage"]
    pair = _usage(usage)
    if not pair or (calls is not None and usage["started_calls"] != calls):
        raise ValueError("unexpected call count or incomplete usage")
    return pair


def _record(topic, arm, plan, snapshot, batch, draft, review):
    compact, grounded = FACTORS[arm]
    items = batch["items"]
    if (
        batch["compact"] != compact
        or (draft["compact"], draft["grounded"]) != (compact, grounded)
        or [i["id"] for i in items] != [t["id"] for t in plan["tasks"]]
        or not all(i["summary"].strip() for i in items)
        or not draft["report"]
        or draft["fallback"] not in (None, "partial_report")
        or not valid_scores(review["scores"])
        or not all(review["rationale"].get(k, "").strip() for k in DIMENSIONS)
    ):
        raise ValueError(f"incomplete or mismatched arm {topic} {arm}")
    sources = {s["id"]: s["excerpt"] for t in snapshot["tasks"] for s in t["sources"]}
    audit = audit_citations(draft["report"], sources)
    if audit != draft["audit"]:
        raise ValueError("citation audit mismatch")
    row = {"todo_items": snapshot["tasks"], "report": draft["report"]}
    cited = _citation_summary([row])
    if not cited:
        raise ValueError("invalid source IDs")
    p = _check_usage(plan, 1)
    s = _check_usage(batch, len(items))
    w = _check_usage(draft, 1)
    fixed = round(sum(doc["seconds"] for doc in (snapshot, batch, draft)), 3)
    scores = review["scores"]
    return {
        "topic": topic,
        "arm": arm,
        "compact_summary": compact,
        "grounded_report": grounded,
        "plan_sha256": snapshot["parent"],
        "search_sha256": batch["parent"],
        "summary_sha256": draft["parent"],
        "report_sha256": review["parent"],
        "fallback": draft["fallback"],
        "tasks": len(items),
        "search_calls": snapshot["search"]["real_calls"],
        "plan_seconds": plan["seconds"],
        "search_seconds": snapshot["seconds"],
        "summary_seconds": batch["seconds"],
        "writer_seconds": draft["seconds"],
        "fixed_seconds": fixed,
        "stage_seconds": round(fixed + plan["seconds"], 3),
        "plan_tokens": sum(p),
        "summary_tokens": sum(s),
        "writer_tokens": sum(w),
        "summary_input": s[0],
        "summary_output": s[1],
        "writer_input": w[0],
        "writer_output": w[1],
        "input_tokens": p[0] + s[0] + w[0],
        "output_tokens": p[1] + s[1] + w[1],
        "tokens": sum(p + s + w),
        "summary_chars": sum(len(i["summary"]) for i in items),
        "cited_urls": cited[0],
        "cited_statements": audit["cited_statements"],
        "numeric_statements": audit["numeric_statements"],
        "values_matched": cited[1],
        "values_checked": cited[2],
        **{k: scores[k] for k in DIMENSIONS},
        "score": mean(scores[k] for k in DIMENSIONS),
    }, row


def effects(arms):
    """Compute paired simple effects, marginal effects and difference of differences."""
    contrasts = {
        "compact_only": (-1, 1, 0, 0),
        "compact_given_grounded": (0, 0, -1, 1),
        "grounded_only": (-1, 0, 1, 0),
        "grounded_given_compact": (0, -1, 0, 1),
        "combined": (-1, 0, 0, 1),
        "interaction": (1, -1, -1, 1),
        "compact_main": (-0.5, 0.5, -0.5, 0.5),
        "grounded_main": (-0.5, -0.5, 0.5, 0.5),
    }
    fields = ["tokens", "stage_seconds", *DIMENSIONS, "score"]
    return {
        name: {
            k: round(
                sum(
                    arms[arm][k] * weight
                    for arm, weight in zip(
                        ("control", "compact", "grounded", "both"), weights, strict=True
                    )
                ),
                5,
            )
            for k in fields
        }
        for name, weights in contrasts.items()
    }


def summarize(folder: Path, *, blind: Path | None = None):
    """Require complete data, verify checkpoint lineage and report all delivered drafts."""
    design = _load(folder / "design.json")
    ids = [t["id"] for t in design["topics"]]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or set(ids) != set(design["plans"])
        or design["factors"] != {k: list(v) for k, v in FACTORS.items()}
        or design["judge_rubric"] != RUBRICS["full"]
    ):
        raise ValueError("unexpected experiment design")

    records, material = [], {}
    ledger = {"tavily_calls": 0, "model_calls": 0, "tokens": 0}
    for stage in ("summary", "writer", "judge"):
        for metric in ("calls", "input", "output"):
            ledger[f"{stage}_{metric}"] = 0

    def charge(stage, doc):
        a, b = _check_usage(doc)
        calls = doc["usage"]["started_calls"]
        ledger[f"{stage}_calls"] += calls
        ledger[f"{stage}_input"] += a
        ledger[f"{stage}_output"] += b
        ledger["tokens"] += a + b
        ledger["model_calls"] += calls

    for index, topic in enumerate(design["topics"], start=1):
        key = topic["id"]
        path = folder / f"{key}.plan.json"
        plan = _load(path)
        sha = digest(path.read_bytes())
        if (
            sha != design["plans"][key]
            or plan["topic"] != topic["topic"]
            or plan["fallback"]
            or sorted(design["orders"][key]) != sorted(FACTORS)
        ):
            raise ValueError(f"plan or order changed for {key}")

        def read(stage, parent):
            data = _load(folder / f"{key}.{stage}.json")
            if data["parent"] != parent or data["seconds"] < 0:
                raise ValueError(f"broken lineage or timing {key} {stage}")
            return data

        snapshot = read("search", sha)
        validate_retrieval(plan, snapshot)
        packet = read_packet(blind, index, topic, snapshot) if blind else None
        ledger["tavily_calls"] += snapshot["search"]["real_calls"]
        batches = {}
        for compact, name in ((False, "long"), (True, "short")):
            batches[compact] = read(name, fingerprint(snapshot))
            charge("summary", batches[compact])
        for arm, (compact, _) in FACTORS.items():
            batch = batches[compact]
            draft = read(arm, fingerprint(batch))
            charge("writer", draft)
            original = None
            if not packet or (folder / f"{key}.{arm}.judge.json").exists():
                original = read(f"{arm}.judge", fingerprint(draft))
                charge("judge", original)
            review = verify_report(packet, arm, draft) if packet else original
            result, material[key, arm] = _record(
                key, arm, plan, snapshot, batch, draft, review
            )
            result["review_set"] = "blind" if packet else design["judge_model"]
            result["provider_judge_tokens"] = (
                sum(_check_usage(original)) if original else None
            )
            records.append(result)

    def aggregate(keys):
        arms = {}
        for arm in FACTORS:
            rows = [r for r in records if r["topic"] in keys and r["arm"] == arm]
            cited = _citation_summary([material[key, arm] for key in keys])
            arms[arm] = {
                **{k: sum(r[k] for r in rows) for k in _SUM},
                **{k: round(mean(r[k] for r in rows), 6) for k in _MEAN},
                "cited_urls": cited[0],
                "median_seconds": median(r["stage_seconds"] for r in rows),
            }
        return {"topics": keys, "arms": arms, "effects": effects(arms)}

    partial = [r for r in records if r["fallback"]]
    complete = [key for key in ids if not any(r["topic"] == key for r in partial)]
    result = {
        "review_set": "blind" if blind else design["judge_model"],
        "actual": ledger,
        **aggregate(ids),
        "partial": [f"{r['topic']}.{r['arm']}" for r in partial],
    }
    if partial:
        result["complete"] = aggregate(complete) if complete else None
    return records, result


def main():
    """Write metrics without copying source material, prompts or credentials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--blind",
        type=Path,
        help="Replace all scores with a complete independent review set",
    )
    args = parser.parse_args()
    rows, stats = summarize(args.folder, blind=args.blind)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
