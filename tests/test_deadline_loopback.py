"""Probe the actual HTTP wire while an uninterruptible provider still occupies a slot."""

import json
import socket
import time
from threading import Event, Thread

import pytest
import requests
import uvicorn

import main
from config import Configuration


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_deadline_on_the_wire_with_blocked_upstream(monkeypatch, stream):
    deadline, stall = 0.25, 2.0
    finished = Event()
    ended = []

    class StalledAgent:
        def __init__(self, config):
            pass

        def run_stream(self, topic, **options):
            yield {"type": "todo_list", "tasks": [{"id": 1, "title": "样本", "intent": "测试", "query": "q"}]}
            yield {"type": "sources", "task_id": 1, "sources": [
                {"id": "T1-S1", "title": "样本", "url": "https://example.org", "excerpt": "test source"},
            ]}
            time.sleep(stall)
            ended.append(time.monotonic())
            finished.set()

    monkeypatch.setattr(main, "DeepResearchAgent", StalledAgent)
    settings = Configuration(research_timeout_seconds=deadline, max_concurrent_runs=1)
    server = uvicorn.Server(uvicorn.Config(main.create_app(settings), log_level="warning", lifespan="off"))
    with socket.socket() as sock, requests.Session() as client:
        client.trust_env = False
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        address = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            # Establish readiness outside the measurement window.
            assert client.get(address + "/healthz", timeout=5).status_code == 200
            url = address + ("/research/stream" if stream else "/research")
            start = time.monotonic()
            with client.post(url, json={"topic": "test"}, timeout=5, stream=stream) as response:
                if stream:
                    assert response.status_code == 200
                    events = (json.loads(line[6:]) for line in response.iter_lines(chunk_size=1) if line.startswith(b"data: "))
                    error = next(event for event in events if event["type"] == "error")
                else:
                    assert response.status_code == 504
                    error = response.json()
                received = time.monotonic() - start
                assert error["code"] == "deadline_exceeded"
                assert error["partial"]["todo_items"][0]["sources"][0]["excerpt"] == "test source"
                # Windows timer boundaries can differ by one scheduler tick.
                assert deadline - 0.02 <= received < stall
                assert not finished.is_set()
            assert client.post(url, json={"topic": "busy"}, timeout=5).status_code == 429
            assert finished.wait(5)
            print(f"{url.rsplit('/', 1)[-1]} deadline={deadline:.3f}s received={received:.3f}s provider_finished={ended[0] - start:.3f}s")
        finally:
            server.should_exit = True
            thread.join(timeout=6)
            assert not thread.is_alive()
