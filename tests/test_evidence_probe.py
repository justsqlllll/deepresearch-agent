"""Reproduce the evidence replay through the same policy as the evaluation CLI."""

import csv
import json
import sys

import pytest

from eval import compare, evidence_probe, run_bench
from eval.judge import RUBRICS, evidence_text
from tests.test_citation_audit import TEXT
from tests.test_eval import doc, row


def _record():
    record = row("1")
    task = record["todo_items"][0]
    task["summary"] = "2024 年版本为 v1.68.0 [T1-S1]"
    task["sources"][0].update(id="T1-S1", excerpt=TEXT)
    record["report"] = "- 版本是 1.68.0，下载量 15,500，另有 999 条。 [T1-S1]"
    return record


def test_frozen_probe_counts_only_values_available_in_cited_snapshots():
    data = _record()
    for view in evidence_probe.measure(data):
        assert view["values"] == 3 and view["eligible"] == 2
        assert view["prefix_hits"] == 0 and view["focused_hits"] == 2
        assert view["gained"] == 2 and view["lost"] == 0
        assert view["focused_chars"] <= view["prefix_chars"]
    # An absent summary citation cannot be reconstructed using the final report.
    data["todo_items"][0]["summary"] = "no citations"
    writer, judge = evidence_probe.measure(data)
    assert writer["focused_hits"] == 0 and judge["focused_hits"] == 2


def test_matching_prefix_of_another_number_is_not_a_hit():
    data = _record()
    data["report"] = "- 123 件。 [T1-S1]"
    data["todo_items"][0]["sources"][0]["excerpt"] = (
        "甲" * 597 + "12345 件。实际为 123 件。"
    )
    writer, judge = evidence_probe.measure(data)
    assert writer["eligible"] == judge["prefix_hits"] == 1
    assert writer["prefix_hits"] == 0


def test_compare_deduplicates_cited_urls_and_scopes_ids_per_report():
    first, second = _record(), _record()
    second["todo_items"][0]["sources"][0].update(
        excerpt="v1.68.0", url="https://example.org/?utm_source=archive"
    )
    assert compare._citation_summary([first, second]) == (1, 3, 6)
    second["report"] = "- 123 [T1-S4]"
    assert compare._citation_summary([first, second]) is None


@pytest.mark.parametrize(
    "metrics", [{"research_mode": "brief"}, {"search": {"failed_calls": 1}}]
)
def test_skip_ineligible_v2_records(metrics):
    with pytest.raises(ValueError):
        evidence_probe.measure({**_record(), "metrics": metrics})


@pytest.mark.parametrize("reason", ["unknown", "duplicate", "fallback", "brief"])
def test_incomplete_inputs_are_rejected(reason):
    record = _record()
    if reason == "unknown":
        record["report"] = "- 2024 [T1-S9]"
    elif reason == "duplicate":
        record["todo_items"] *= 2
    elif reason == "fallback":
        record["report_fallback"] = "partial_report"
    else:
        record["telemetry"] = {"research_mode": "brief"}
    with pytest.raises(ValueError):
        evidence_probe.measure(record)


def test_archives_can_be_replayed_without_exporting_text_or_double_counting(
    tmp_path, monkeypatch
):
    a, b, c = [tmp_path / name for name in ("a.json", "b.json", "c.jsonl")]
    record = _record()
    a.write_text(json.dumps(doc("before", record)), encoding="utf-8")
    b.write_text(
        json.dumps(
            {
                "report_markdown": record["report"] + " b",
                "todo_items": record["todo_items"],
            }
        )
    )
    events = [
        {"type": "todo_list", "tasks": [{"id": 1}]},
        {"type": "task_status", "task_id": 1, **record["todo_items"][0]},
        {"type": "final_report", "report": record["report"] + " c"},
        {"type": "done"},
    ]
    c.write_text("\n".join(json.dumps(e) for e in events))
    out = tmp_path / "scores.csv"
    monkeypatch.setattr(
        sys, "argv", ["probe", str(a), str(b), str(c), "--out", str(out)]
    )
    evidence_probe.main()
    content = out.read_text(encoding="utf-8")
    assert len(list(csv.DictReader(content.splitlines()))) == 6
    assert "https" not in content and "1.68.0" not in content
    monkeypatch.setattr(sys, "argv", ["probe", str(a), str(a)])
    with pytest.raises(SystemExit):
        evidence_probe.main()


def test_judge_modes_and_rejudge_version_isolation(monkeypatch, tmp_path):
    record = _record()
    tasks, report = record["todo_items"], record["report"]
    for mode, expected in [("prefix", TEXT[:800]), ("full", TEXT)]:
        assert (
            json.loads(evidence_text(tasks, report, mode=mode))[0]["excerpt"]
            == expected
        )
    with pytest.raises(ValueError):
        evidence_text(tasks, report, mode="invalid")
    judged = []

    class Judge:
        def judge(self, topic, report, evidence):
            judged.append(json.loads(evidence)[0]["excerpt"])
            return record["judge"]

    monkeypatch.setattr(run_bench, "_init_judge", lambda cfg: ("test", Judge()))
    monkeypatch.setattr(run_bench, "_endpoint_id", lambda cfg: "test")
    outputs = []
    for mode, phase in [("prefix", "before"), ("focused", "after_nocache")]:
        path, out = tmp_path / "src.json", tmp_path / f"{mode}.json"
        run_bench._save(path, doc(phase, record))
        run_bench._rejudge(path, out, None, mode)
        snapshot = run_bench._read(out)
        assert snapshot["rubric_version"] == RUBRICS[mode]
        assert snapshot["judge_evidence"] == mode
        outputs.append(snapshot)
    assert judged[0] == TEXT[:800] and "15,500" in judged[1]
    assert "五维均分" not in compare.compare(*outputs)
