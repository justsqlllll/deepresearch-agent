"""Offline checks for independent, provenance-aware report writing."""

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from config import Configuration
from models import SummaryState, TodoItem
from services.grounding import _numeric_contexts
from services.reporter import SECTIONS, ReportingService


def _task(number, summary, excerpt):
    return TodoItem(
        id=number,
        title="比较样本",
        intent="核对统计年份和比例",
        query="样本",
        status="completed",
        summary=summary,
        sources=[
            {
                "id": f"T{number}-S1",
                "title": "调查",
                "url": f"https://example.org/a?utm_source={number}",
                "excerpt": excerpt,
            }
        ],
    )


def _write(tasks, config):
    state = SummaryState(research_topic="样本", todo_items=tasks)
    agent = Mock()
    agent.run.return_value = json.dumps(
        {key: [{"text": key, "source_ids": ["T1-S1"]}] for key in SECTIONS}
    )
    service = ReportingService(agent, config)
    report = service.generate_report(state)
    agent.run.assert_called_once()
    agent.clear_history.assert_called_once()
    assert state.report_fallback is None
    assert "[T1-S1]" in report and "[T2-S1]" not in report
    return json.loads(agent.run.call_args.args[0])["tasks"]


def test_writer_keeps_provenance_and_only_adds_matching_original_text():
    text = "开头" * 400 + "样本增幅为 15.2%。"
    tasks = [
        _task(1, "增长 15.2%，12345 户 [T1-S1]", text),
        _task(2, "增长 15.2% [T2-S1]", "同一链接的另一份快照"),
    ]
    original = deepcopy(tasks)
    first, second = _write(
        tasks, Configuration(grounded_report=True, report_evidence_mode="prefix")
    )
    assert tasks == original
    assert first["intent"] == tasks[0].intent
    a, b = first["sources"][0], second["sources"][0]
    assert a["excerpt"] == text[:600]
    assert a["host"] == "example.org"
    assert b["same_page_as"] == "T1-S1"
    assert "numeric_contexts" not in b
    (quote,) = a["numeric_contexts"]
    assert "15.2%" in quote and quote in text


@pytest.mark.parametrize("mode, enabled", [("brief", True), ("standard", False)])
def test_brief_and_legacy_prompts_unchanged(mode, enabled):
    task = _task(1, "2025 [T1-S1]", "一" * 800 + "2025")
    (item,) = _write([task], Configuration(research_mode=mode, grounded_report=enabled))
    assert "intent" not in item
    assert ("summary" in item) == (mode == "standard")
    assert set(item["sources"][0]) == {"title", "id", "excerpt"}


def test_numeric_contexts_have_bounds_and_distinguish_incomplete_numbers():
    text = "一" * 598 + "2025 年" + "二" * 500 + "10,000 户" + "三" * 500 + "v1.23"
    assert not _numeric_contexts(text, text[:600], "20 年，v1.2")
    quotes = _numeric_contexts(text, text[:600], "2025 年，10000 户，v1.23")
    assert len(quotes) == 2
    assert "2025" in quotes[0] and "10,000" in quotes[1]
    assert all(q in text and len(q) <= 180 for q in quotes)
    assert not _numeric_contexts(text, text[:700], "2025 年")
