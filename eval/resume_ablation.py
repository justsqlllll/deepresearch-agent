"""Complete missing full-evidence reviews serially without running any research."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from config import Configuration
from eval import ablation as exp
from eval import run_bench as bench
from eval.judge import RUBRICS, valid_scores


def resume(folder: Path, config: Configuration) -> int:
    """Submit only missing judgments, with the same judge and verified input paths."""
    design = bench._read(folder / "design.json")
    if (
        design["judge_rubric"] != RUBRICS["full"]
        or design["judge_model"] != bench._init_judge(config)[0]
        or design["endpoint_id"] != bench._endpoint_id(config)
        or design["factors"] != {k: list(v) for k, v in exp.FACTORS.items()}
        or design.get("judge_sha256")
        not in (None, exp.digest((bench.EVAL_ROOT / "judge.py").read_bytes()))
    ):
        raise ValueError("incompatible judge")
    pending = []
    for topic in design["topics"]:
        key = topic["id"]
        if topic not in bench._read(bench.EVAL_ROOT / "topics.json")["topics"]:
            raise ValueError("unknown topic")
        plan_path = folder / f"{key}.plan.json"
        snapshot = bench._read(folder / f"{key}.search.json")
        if not (
            exp.digest(plan_path.read_bytes())
            == design["plans"][key]
            == snapshot["parent"]
        ):
            raise ValueError("plan changed")
        exp.validate_retrieval(bench._read(plan_path), snapshot)
        order = design["orders"][key]
        if sorted(order) != sorted(exp.FACTORS):
            raise ValueError("missing arm")
        for rank, arm in enumerate(reversed(order)):
            compact, grounded = exp.FACTORS[arm]
            level = "short" if compact else "long"
            batch = bench._read(folder / f"{key}.{level}.json")
            draft = bench._read(folder / f"{key}.{arm}.json")
            if (
                batch["parent"] != exp.fingerprint(snapshot)
                or batch["compact"] != compact
                or draft["parent"] != exp.fingerprint(batch)
                or (draft["compact"], draft["grounded"]) != (compact, grounded)
                or draft["fallback"] not in (None, "partial_report")
                or not draft["report"]
            ):
                raise ValueError(f"invalid input for {key} {arm}")
            file = folder / f"{key}.{arm}.judge.json"
            if file.exists():
                prior = bench._read(file)
                if prior["parent"] != exp.fingerprint(draft) or not valid_scores(
                    prior["scores"]
                ):
                    raise ValueError("changed input or invalid prior review")
            else:
                pending.append((rank, file, snapshot, draft))
    exp._log("pending reviews", len(pending))
    for _, file, snapshot, draft in sorted(pending, key=lambda entry: entry[0]):
        exp.checkpoint(
            file, exp.fingerprint(draft), lambda: exp.score(snapshot, draft, config)
        )
    return len(pending)


def main():
    """Stop on the first provider error and retain all prior reviews."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    logging.disable(logging.ERROR)
    try:
        resume(args.folder, Configuration.from_env())
    except Exception as exc:
        exp._log(
            type(exc).__name__,
            getattr(exc, "status_code", ""),
            getattr(exc, "code", ""),
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
