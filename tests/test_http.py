import json
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event

import anyio
import pytest
from fastapi.testclient import TestClient

import main
from agent import DeepResearchAgent
from config import Configuration, SearchAPI
from services import pipeline
from services.research_loop import TaskResearch
from tests.live_smoke import verify_events, verify_report
from tests.test_runtime_agent import _llm


def _client(monkeypatch, agent):
    monkeypatch.setattr(main, "DeepResearchAgent", agent)
    return TestClient(main.create_app(Configuration(max_concurrent_runs=1, enable_notes=False)))


def test_http_contract_and_validation(monkeypatch):
    class Agent:
        def __init__(self, config):
            assert config.search_api == SearchAPI.TAVILY

        def run_stream(self, topic, *, cancel_event, summary_chunks, **options):
            assert topic == "水质监测"
            assert not summary_chunks
            yield {"type": "todo_list", "tasks": [{"id": 1, "title": topic, "query": topic, "intent": "综述"}]}
            yield {"type": "task_status", "task_id": 1, "status": "completed",
                   "sources": [{"id": "T1-S1", "title": "资料", "url": "https://example.org", "excerpt": "证据"}]}
            yield {"type": "final_report", "report": "报告"}
            yield {"type": "done"}

    with _client(monkeypatch, Agent) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        for route in ("/research", "/research/stream"):
            for topic in ["  ", "x" * 2001]:
                assert client.post(route, json={"topic": topic}).status_code == 422
        response = client.post("/research", json={"topic": " 水质监测 ", "search_api": "tavily"})
        assert response.status_code == 200
        assert response.json()["todo_items"][0]["sources"][0]["id"] == "T1-S1"
        assert response.json()["planning_fallback"] is False


@pytest.mark.parametrize("fail", [False, True])
def test_sse_wire_format_and_error_termination(monkeypatch, fail):
    class Agent:
        def __init__(self, config):
            pass

        def run_stream(self, topic, *, cancel_event, **options):
            yield {"type": "status", "message": "已开始"}
            if fail:
                raise ValueError("internal provider detail")
            yield {"type": "final_report", "report": "报告"}
            yield {"type": "done"}

    with _client(monkeypatch, Agent) as client:
        response = client.post("/research/stream", json={"topic": "topic"})
        assert response.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(frame.removeprefix("data: ")) for frame in response.text.strip().split("\n\n")]
        assert [e["type"] for e in events] == (["status", "error"] if fail else ["status", "final_report", "done"])
        assert "internal provider detail" not in response.text


def test_both_routes_share_capacity(monkeypatch):
    active, release = Event(), Event()

    class Agent:
        def __init__(self, config):
            pass

        def run_stream(self, topic, **options):
            active.set()
            assert release.wait(5)
            yield {"type": "final_report", "report": topic}
            yield {"type": "done"}

    with _client(monkeypatch, Agent) as client, ThreadPoolExecutor(1) as pool:
        first = pool.submit(client.post, "/research", json={"topic": "first"})
        try:
            assert active.wait(5)
            for path in ("/research/stream", "/research"):
                assert client.post(path, json={"topic": "busy"}).status_code == 429
        finally:
            release.set()
        assert first.result().status_code == 200
        assert client.post("/research", json={"topic": "next"}).status_code == 200


def test_disconnect_signals_producer_and_releases_capacity(monkeypatch):
    stopped = Event()

    class Agent:
        def __init__(self, config):
            pass

        def run_stream(self, topic, *, cancel_event, **options):
            yield {"type": "status"}
            if cancel_event.wait(3):
                stopped.set()

    async def simulate_disconnect():
        slots = BoundedSemaphore(1)
        response = main.ResearchStream(Configuration(), "topic", slots)

        async def receive():
            await anyio.sleep_forever()

        async def send(message):
            if message["type"] == "http.response.body":
                raise ConnectionResetError

        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        assert stopped.is_set()
        assert slots.acquire(blocking=False)

    monkeypatch.setattr(main, "DeepResearchAgent", Agent)
    anyio.run(simulate_disconnect)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("timeout", [False, True])
def test_interruption_preserves_checkpoint_and_explains_terminal_state(monkeypatch, stream, timeout):
    class Agent:
        def __init__(self, config):
            pass

        def run_stream(self, topic, *, cancel_event, **options):
            tasks = [{"id": i, "title": f"T{i}", "intent": "采样", "query": "q"} for i in (1, 2)]
            source = {"id": "T1-S1", "url": "https://example.org", "title": "原文", "excerpt": "样本 A"}
            yield {"type": "todo_list", "tasks": tasks}
            yield {"type": "sources", "task_id": 1, "sources": [source]}
            yield {"type": "task_status", "task_id": 1, "status": "completed", "summary": "完成"}
            if timeout:
                assert cancel_event.wait(4)
            else:
                raise RuntimeError("internal detail")

    monkeypatch.setattr(main, "DeepResearchAgent", Agent)
    with TestClient(main.create_app(Configuration(research_timeout_seconds=0.3))) as client:
        response = client.post("/research/stream" if stream else "/research", json={"topic": "测试"})
    if stream:
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert "done" not in [e["type"] for e in events]
        error = events[-1]
    else:
        assert response.status_code == (504 if timeout else 500)
        error = response.json()
    assert error["type"] == "error"
    assert error["code"] == ("deadline_exceeded" if timeout else "research_failed")
    assert "internal detail" not in response.text
    partial = error["partial"]
    assert "[T1-S1]" in partial["report_markdown"]
    first, second = partial["todo_items"]
    assert (first["status"], first["summary"], first["sources"][0]["excerpt"]) == ("completed", "完成", "样本 A")
    assert second["status"] == "interrupted" and second["stop_reason"] == error["code"]


def test_upstream_planning_timeout_gets_a_distinct_504(monkeypatch):
    class Agent:
        def __init__(self, config):
            pass

        def run_stream(self, topic, **options):
            yield {"type": "status", "stage": "planning"}
            raise TimeoutError("provider-specific details")

    with _client(monkeypatch, Agent) as client:
        response = client.post("/research", json={"topic": "test"})
    assert response.status_code == 504
    error = response.json()
    assert error["code"] == "upstream_timeout" and error["partial"]["todo_items"] == []
    assert "provider-specific details" not in response.text


@pytest.mark.parametrize("stream", [False, True])
def test_deadline_delivers_response_before_blocked_provider_releases_slot(monkeypatch, stream):
    release = Event()

    class Agent:
        def __init__(self, config):
            pass

        def run_stream(self, topic, **options):
            yield {"type": "status", "stage": "planning"}
            assert release.wait(4)

    async def exercise():
        slots = BoundedSemaphore(1)
        response = main.ResearchStream(Configuration(research_timeout_seconds=0.1), "t", slots, stream=stream)

        async def receive():
            await anyio.sleep_forever()

        received = False

        async def send(message):
            nonlocal received
            if b"deadline_exceeded" in message.get("body", b""):
                assert not slots.acquire(blocking=False)
                received = True
                release.set()

        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        assert received and slots.acquire(blocking=False)

    monkeypatch.setattr(main, "DeepResearchAgent", Agent)
    anyio.run(exercise)


@pytest.mark.parametrize("block_review", [True, False])
def test_deadline_returns_first_round_evidence_while_review_or_next_search_is_blocked(monkeypatch, block_review):
    plan = json.dumps({"tasks": [{"title": "用水", "intent": "样本", "query": "q"}]})
    monkeypatch.setattr(DeepResearchAgent, "_init_llm", lambda self: _llm(plan))
    source = {"title": "采样", "content": "first-round evidence", "url": "https://example.org/water"}
    started = Event()

    def search(self, query, intent, task_id, loop_count, **options):
        if loop_count == 1:
            started.set()
            assert options["cancelled"].wait(4)
        return {"results": [source]}, [], None, "test"

    def assess(self, *args):
        if block_review:
            started.set()
            assert self.llm.cancel_event.wait(4)
        return "continue", "缺口", "第二条查询"

    monkeypatch.setattr(pipeline.RetrievalPipeline, "run", search)
    monkeypatch.setattr(TaskResearch, "_assess", assess)
    config = Configuration(
        adaptive_research=True, enable_notes=False, query_expansion=False, research_timeout_seconds=0.5,
    )
    with TestClient(main.create_app(config)) as client:
        response = client.post("/research/stream", json={"topic": "试验"})
    assert started.is_set()
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert not {"sources", "evidence_checkpoint"}.intersection(e["type"] for e in events)
    error = events[-1]
    assert error["code"] == "deadline_exceeded"
    task = error["partial"]["todo_items"][0]
    assert task["status"] == "interrupted"
    assert task["sources"][0]["excerpt"] == "first-round evidence"
    assert "[T1-S1]" in error["partial"]["report_markdown"]


@pytest.mark.parametrize("stream", [False, True])
def test_http_runs_the_research_graph_through_to_a_cited_report(monkeypatch, tmp_path, stream):
    plan = json.dumps({"tasks": [{"title": "水质", "intent": "监测", "query": "水质指标"}]})
    report = json.dumps({
        section: [{"text": "监测记录来自样本 A。", "source_ids": ["T1-S1"]}]
        for section in ("background", "insights", "evidence", "risks")
    })
    monkeypatch.setattr(DeepResearchAgent, "_init_llm", lambda self: _llm(plan, "样本 A [T1-S1]", report))
    source = {"title": "记录", "content": "样本 A", "url": "https://example.org/water"}
    monkeypatch.setattr(pipeline, "dispatch_search", lambda *args: ({"results": [source]}, [], None, "test"))
    config = Configuration(query_expansion=False, semantic_cache=False, notes_workspace=str(tmp_path))
    with TestClient(main.create_app(config)) as client:
        response = client.post("/research/stream" if stream else "/research", json={"topic": "水质研究"})
    assert response.status_code == 200
    if stream:
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        verify_events(events)
        assert any(event["type"] == "tool_call" for event in events)
        telemetry = events[-2]["telemetry"]
    else:
        payload = response.json()
        verify_report(payload["report_markdown"], payload["todo_items"])
        telemetry = payload["telemetry"]
    assert telemetry["search"]["real_calls"] == 1
    assert telemetry["llm_usage"]["started_calls"] == 3


@pytest.mark.parametrize("stream", [False, True])
def test_brief_mode_limits_work_and_keeps_citations_and_notes(monkeypatch, tmp_path, stream):
    report = json.dumps({
        section: [{"text": "有来源的判断", "source_ids": ["T1-S1"]}]
        for section in ("background", "insights", "evidence", "risks")
    })
    monkeypatch.setattr(DeepResearchAgent, "_init_llm", lambda self: _llm(report))
    queries = []
    def search(query, config, loop):
        assert loop == 0
        queries.append(query)
        sources = [
            {"url": f"https://example.org/{i}", "title": f"实验 {i}", "content": "测量结果"}
            for i in range(5)
        ]
        return {"results": sources}, [], None, "test"

    monkeypatch.setattr(pipeline, "dispatch_search", search)
    config = Configuration(adaptive_research=True, expansion_queries=6, rerank_top_k=0,
                           semantic_cache=False, notes_workspace=str(tmp_path))
    topic = "水质测量"
    with TestClient(main.create_app(config)) as client:
        endpoint = "/research/stream" if stream else "/research"
        response = client.post(endpoint, json={"topic": topic, "research_mode": "brief"})
        assert client.post(endpoint, json={"topic": topic, "research_mode": "invalid"}).status_code == 422
    assert response.status_code == 200
    if stream:
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        verify_events(events)
        plan = next(e for e in events if e["type"] == "todo_list")
        assert plan["research_mode"] == "brief" and plan["planning_fallback"] is False
        assert any(e["type"] == "report_note" for e in events)
        result = events[-2]
        tasks = [e for e in events if e["type"] == "task_status" and e["status"] == "completed"]
    else:
        result = response.json()
        tasks = result["todo_items"]
        verify_report(result["report_markdown"], tasks)
        assert result["planning_fallback"] is False
    assert len(tasks) == 1 and tasks[0]["query"] == topic
    assert len(tasks[0]["sources"]) == 4 and tasks[0]["note_path"]
    assert "测量结果" in tasks[0]["summary"]
    assert len(queries) == 2 and topic in queries
    assert len(tasks[0]["research_rounds"]) == 1 and result["report_fallback"] is None
    assert result["telemetry"]["research_mode"] == "brief"
    assert result["telemetry"]["llm_usage"]["started_calls"] == 1
    assert config.research_mode == "standard" and config.adaptive_research
