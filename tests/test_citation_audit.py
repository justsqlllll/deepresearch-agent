"""Check numeric provenance, prompt composition and both research entry points."""

import json

import pytest

from services.citations import audit_citations, cited_statements, numeric_literals
from services.passages import (
    report_hints,
    select_passage,
    summary_hints,
    writer_excerpts,
)
from tests.test_research_workflow import _agent, _plan, _report

TEXT = "目录。 " * 300 + "2024 年发布 v1.68.0，累计下载 15,500 次。" + "正文。 " * 120


def test_numbers_ignore_ids_and_keep_distinct_versions_and_percentages():
    assert numeric_literals(
        "１，２３４.５  1,234.5 [T12-S34] v1.2.0 1.2 ７ 7 ％ 12.1%"
    ) == {"1234.5", "1.2.0", "1.2", "7%", "12.1%"}


def test_cited_statements_use_body_lines_and_only_their_own_sources():
    report = (
        "# 2024 [T1-S1]\r\n\r\n"
        "- 2025 年增长 5% 和 5%，累计 15,500。 [T1-S1] [T1-S2] [T1-S2]\r\n"
        "- 2025 年增长 5%，达到 50%。 [T1-S1]\r\n"
        "- 没有数字。 [T1-S2]\r\n"
        "- 2026 年信息缺失。\r\n"
        "- 转义 \\[T1-S2\\]\r\n"
        "## 参考来源\r\n- [T1-S1] [2025](<https://example.org>)"
    )
    assert [c.line for c in cited_statements(report)] == [3, 4, 5]
    assert "https" not in report_hints(report)["T1-S1"]
    audit = audit_citations(
        report,
        {
            "T1-S1": "2025 年，50 人。",
            "T1-S2": "5% of 15500",
            "T2-S1": "50%",
        },
    )
    assert audit == {
        "cited_statements": 3,
        "numeric_statements": 2,
        "values_checked": 6,
        "values_matched": 4,
        "unmatched": [{"line": 4, "values": ["5%", "50%"], "source_ids": ["T1-S1"]}],
    }


def test_hints_use_only_the_cited_cell_and_never_rewrite_the_source():
    summary = "|新版本 1.68.0 [T1-S1]|不存在的金额 99999 [T1-S2]|\n备注"
    assert summary_hints(summary) == {
        "T1-S1": "新版本 1.68.0 ",
        "T1-S2": "不存在的金额 99999 ",
    }
    sources = [{"id": name, "excerpt": TEXT} for name in ("T1-S1", "T1-S2", "T1-S3")]
    result = writer_excerpts(sources, summary, "focused")
    assert "1.68.0" in result["T1-S1"]
    assert result["T1-S2"] == result["T1-S3"] == TEXT[:600]
    assert all(s["excerpt"] == TEXT for s in sources)
    assert all(len(v) <= 600 for v in result.values())
    assert writer_excerpts(sources, summary, "prefix")["T1-S1"] == TEXT[:600]


@pytest.mark.parametrize("limit", [0, 10, 120, 320, 600, 800, 2400])
def test_passages_are_ordered_verbatim_and_budget_includes_gaps(limit):
    text = "前 " * 130 + "样本量 32。" + "研究 " * 315 + "结论为 3.4%。" + "注 " * 450
    hint = "样本量 32，结论为 3.4%。"
    result = select_passage(text, hint, limit)
    assert result == select_passage(text, hint, limit)
    assert len(result) <= limit
    end = 0
    for part in result.split("\n[…]\n"):
        end = text.index(part, end) + len(part)
    if limit >= 600:
        assert "32" in result and "3.4%" in result
    assert select_passage(text, "", limit) == text[:limit]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["prefix", "focused"])
def test_report_prompt_and_audit_on_public_entrypoints(monkeypatch, stream, mode):
    agent = _agent(monkeypatch, [_plan(1), "版本 v1.68.0 [T1-S1]"])
    agent.config.report_evidence_mode = mode
    source = {"url": "https://example.org", "content": TEXT}
    monkeypatch.setattr(
        agent._pipeline,
        "run",
        lambda *a, **kw: ({"results": [source]}, [], None, "stub"),
    )
    prompts = []

    def draft(prompt):
        prompts.append(json.loads(prompt))
        return _report("T1-S1").replace(
            "A supported evidence statement.", "版本 v1.68.0，增长了 20%。"
        )

    monkeypatch.setattr(agent.report_agent, "run", draft)
    if stream:
        events = list(agent.run_stream("topic"))
        assert events[-2]["type"] == "final_report"
        telemetry, report = events[-2]["telemetry"], events[-2]["report"]
    else:
        result = agent.run("topic")
        telemetry, report = result.telemetry, result.report_markdown
    excerpt = prompts[0]["tasks"][0]["sources"][0]["excerpt"]
    assert ("1.68.0" in excerpt) == (mode == "focused")
    assert len(prompts) == 1
    assert telemetry["report_evidence_mode"] == mode
    check = telemetry["citation_audit"]
    # Even in prefix mode the review checks the full snapshot.
    assert (check["values_checked"], check["values_matched"]) == (2, 1)
    (warning,) = check["unmatched"]
    assert warning["values"] == ["20%"]
    assert "20%" in report.splitlines()[warning["line"] - 1]


def test_sync_and_sse_deliver_same_audit_across_sqlite_replay(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from agent import DeepResearchAgent
    from config import Configuration
    from main import create_app
    from tests.live_smoke import verify_events, verify_report
    from tests.test_runtime_agent import _llm

    prompt_clients = []

    def model(self):
        draft = _report("T1-S1").replace(
            "A supported evidence statement.", "Version 1.68.0 reached 99%."
        )
        client = _llm(_plan(1), "Version 1.68.0 [T1-S1]", draft)
        prompt_clients.append(client)
        return client

    searches = []

    def search(query, config, loop):
        searches.append(query)
        row = {"url": "https://example.org", "content": TEXT}
        return {"results": [row], "backend": "stub"}, [], None, "stub"

    monkeypatch.setattr(DeepResearchAgent, "_init_llm", model)
    monkeypatch.setattr("services.pipeline.dispatch_search", search)
    config = Configuration(
        query_expansion=False,
        enable_notes=False,
        cache_path=str(tmp_path / "db.sqlite"),
    )
    with TestClient(create_app(config)) as client:
        sync = client.post("/research", json={"topic": "versions"}).json()
        response = client.post("/research/stream", json={"topic": "versions"})
        events = [
            json.loads(line[6:])
            for line in response.iter_lines()
            if line.startswith("data: ")
        ]
    verify_report(sync["report_markdown"], sync["todo_items"])
    verify_events(events)
    assert searches == ["q1"]
    assert events[-2]["telemetry"]["search"]["cache_hits"] == 1
    assert events[-2]["report"] == sync["report_markdown"]
    audit = sync["telemetry"]["citation_audit"]
    assert events[-2]["telemetry"]["citation_audit"] == audit
    assert audit["unmatched"][0]["values"] == ["99%"]
    assert len(prompt_clients) == 2
    for llm in prompt_clients:
        prompt = json.loads(llm.calls[-1][-1].content)
        assert "1.68.0" in prompt["tasks"][0]["sources"][0]["excerpt"]
