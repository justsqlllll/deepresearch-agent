"""Check bounded summary prompts without invoking a model or provider."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from config import Configuration
from models import SummaryState, TodoItem
from services.summarizer import SummarizationService
from services.summary_budget import SOURCE_LIMIT, compact_sources


def _source(n, excerpt):
    return {
        "id": f"T4-S{n}",
        "title": f"Paper {n}",
        "url": f"https://paper.test/{n}",
        "excerpt": excerpt,
    }


@pytest.mark.parametrize(
    "goal,fact",
    [
        ("储能效率", "2026 年试验中，仅在低温下储能效率达 83.2%。"),
        ("battery efficiency", "Battery efficiency was 83.2% only below 20 C."),
    ],
)
def test_verbatim_tail_conditions_are_selected_under_budget(goal, fact):
    filler = "".join(f"Background information on topic {i}. " for i in range(60))
    original = "Home\n登录\n" + filler + fact
    rows = [_source(1, original)]
    result = compact_sources(rows, goal)
    excerpt = result[0]["excerpt"]
    assert len(excerpt) <= SOURCE_LIMIT and fact in excerpt
    assert "Home" not in excerpt and "登录" not in excerpt
    assert all(part in original for part in excerpt.split("\n[…]\n"))
    assert rows[0]["excerpt"] == original
    assert compact_sources(rows, goal) == result


def test_dedup_preserves_conflicting_evidence_and_original_ids():
    first = "The study reported an efficiency of 83.2%."
    other = "The study reported an efficiency of 87.2%."
    rows = [_source(1, first), _source(2, first), _source(3, f"{first}\n{other}")]
    before = deepcopy(rows)
    result = compact_sources(rows, "efficiency")
    assert result == [_source(1, first), _source(3, other)]
    assert rows == before


def test_both_entrypoints_send_the_same_condensed_prompt_and_keep_snapshots():
    prompts = []

    class Recorder:
        def run(self, prompt):
            prompts.append(prompt)
            return "Fact [T4-S1]"

        def stream_run(self, prompt):
            prompts.append(prompt)
            yield "Fact [T4-S1]"

        def clear_history(self):
            pass

    sources = [_source(1, "Subscribe\n" + "Notes " * 300 + "\nFact 15,500.")]
    task = TodoItem(id=4, title="test", query="Fact", intent="Fact", sources=sources)
    state = SummaryState(research_topic="topic")
    context = json.dumps(sources, ensure_ascii=False)
    service = SummarizationService(Recorder, Configuration(compact_summary=True))
    result = service.summarize_task(state, task, context)
    chunks, finish = service.stream_task_summary(state, task, context)
    assert "".join(chunks) == result == finish()
    assert len(prompts) == 2 and prompts[0] == prompts[1]
    # Both direct calls must accept a precomputed prompt without parsing again.
    assert service.summarize_task(state, task, "", prompt=prompts[0]) == result
    chunks, _ = service.stream_task_summary(state, task, "", prompt=prompts[0])
    assert "".join(chunks) == result and len(set(prompts)) == 1
    view = json.loads(prompts[0].split("检索证据（JSON）：\n")[1])
    assert "15,500" in view[0]["excerpt"] and len(view[0]["excerpt"]) <= SOURCE_LIMIT
    assert task.sources == json.loads(context)
    for config in [
        Configuration(compact_summary=False),
        Configuration(compact_summary=True, research_mode="brief"),
    ]:
        baseline = SummarizationService(Recorder, config)
        assert baseline.build_prompt(state, task, context).endswith(context)


def test_table_mode_keeps_distinct_headers_and_verbatim_rows_in_order():
    first = "| Model | Verified | Lite |\n| --- | --- | --- |"
    second = "年份 | 名称 | 增幅\n:---|:---:|---:"
    values = [
        "| Model A. Version 2.1 | 49.0% | ~52% |",
        "| Model B | 33.2% | ~36% |",
        "2024 | 增长。第一季 | 8.1%",
    ]
    text = "\n".join([first, *values[:2], "", second, values[-1]])
    source = _source(4, text)
    selected = compact_sources([source], "Model 增幅", keep_headers=True)[0]
    assert selected["excerpt"].replace("\n[…]\n", "\n") == text
    assert compact_sources([source], "Model 增幅") == compact_sources(
        [source], "Model 增幅", keep_headers=False
    )


def test_long_numeric_rows_are_indivisible_and_truncated_edges_are_excluded():
    heading = "| Product | Measured latency |\n|:---|---:|"
    valid = "| " + "a" * 312 + " | 123,456.789% |"
    too_wide = "| " + "b" * SOURCE_LIMIT + " | 78.91% |"
    clipped = "| unfinished | 12."
    text = "\n".join([heading, too_wide, valid, clipped])
    source = _source(4, text)
    excerpt = compact_sources([source], "latency", keep_headers=True)[0]["excerpt"]
    assert len(excerpt) <= SOURCE_LIMIT
    assert heading in excerpt and valid in excerpt
    assert "bbbb" not in excerpt and clipped not in excerpt


def test_budgeted_selection_and_prompt_preserve_the_correct_column_names():
    from eval.table_probe import measure

    header = "| Name | Metric |\n|---|---|"
    rows = [f"| Sample {i} | {i}.25% |" for i in range(80)]
    text = "\n".join([header, *rows])
    source = _source(2, text)
    task = TodoItem(
        id=4, title="Study", query="Sample 77", intent="result", sources=[source]
    )
    context = json.dumps(task.sources)
    state = SummaryState(research_topic="topic")
    service = SummarizationService(
        None, Configuration(compact_summary=True, summary_table_headers=True)
    )
    prompt = service.build_prompt(state, task, context)
    excerpt = json.loads(prompt.split("检索证据（JSON）：\n")[1])[0]["excerpt"]
    assert excerpt.startswith(header)
    assert len(excerpt) <= SOURCE_LIMIT
    assert rows[77] in excerpt
    assert all(
        line in rows for line in excerpt.splitlines()[2:] if line.startswith("|")
    )
    stats = measure({"tasks": [vars(task)]})
    assert stats["rows"] == len(rows)
    assert 0 < stats["new_rows"] == stats["new_with_header"] < len(rows)
