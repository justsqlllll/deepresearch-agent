"""Prepare unlabelled local review packets and verify them before unblinding."""

from __future__ import annotations

import argparse
import secrets
from pathlib import Path

from eval.ablation import FACTORS, fingerprint
from eval.judge import _RUBRIC
from eval.run_bench import _read, _save

LABELS = "ABCD"


def _evidence(snapshot):
    for task in snapshot["tasks"]:
        yield (
            f"evidence{task['id']}.txt",
            "\n\n".join(
                "\n".join([s["id"], s["title"], s["url"], s["excerpt"]])
                for s in task["sources"]
            ),
        )


def prepare_packets(folder: Path, output: Path) -> None:
    """Write only reports, their common evidence and the rubric into each subdirectory."""
    design = _read(folder / "design.json")
    output.mkdir(parents=True, exist_ok=False)
    mapping = {}
    for index, topic in enumerate(design["topics"], start=1):
        key = topic["id"]
        root = output / str(index)
        root.mkdir()
        snapshot = _read(folder / f"{key}.search.json")
        (root / "rubric.txt").write_text(
            _RUBRIC + "\n" + topic["topic"], encoding="utf-8"
        )
        for name, evidence in _evidence(snapshot):
            (root / name).write_text(evidence, encoding="utf-8")
        order = list(FACTORS)
        secrets.SystemRandom().shuffle(order)
        mapping[key] = dict(zip(LABELS, order, strict=True))
        for label, arm in mapping[key].items():
            text = _read(folder / f"{key}.{arm}.json")["report"]
            (root / f"{label}.md").write_text(text, encoding="utf-8")
    _save(output / "key.json", mapping)


def read_packet(root: Path, index: int, topic: dict, snapshot: dict) -> dict:
    """Reject incomplete or modified evidence, anonymous labels or review sets."""
    labels = _read(root / "key.json")[topic["id"]]
    packet = root / str(index)
    reviews = _read(packet / "reviews.json")
    if (
        set(labels) != set(LABELS)
        or set(reviews) != set(labels)
        or set(labels.values()) != set(FACTORS)
    ):
        raise ValueError("incomplete blind reviews")
    expected = [("rubric.txt", _RUBRIC + "\n" + topic["topic"]), *_evidence(snapshot)]
    for name, text in expected:
        if (packet / name).read_text(encoding="utf-8-sig") != text.replace(
            "\r\n", "\n"
        ).replace("\r", "\n"):
            raise ValueError("changed evidence or rubric")
    return {
        arm: (reviews[label], (packet / f"{label}.md").read_text(encoding="utf-8-sig"))
        for label, arm in labels.items()
    }


def verify_report(packet: dict, arm: str, draft: dict) -> dict:
    """Bind the review to the exact delivered text, allowing only line-ending changes."""
    item, text = packet[arm]
    if text != draft["report"].replace("\r\n", "\n"):
        raise ValueError("changed review text")
    return {
        "parent": fingerprint(draft),
        "scores": item["scores"],
        "rationale": item["rationale"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    prepare_packets(options.folder, options.out)
