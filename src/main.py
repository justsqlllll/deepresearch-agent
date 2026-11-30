"""FastAPI endpoints for synchronous research and server-sent events."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import closing
from dataclasses import fields
from threading import BoundedSemaphore, Event
from typing import Annotated, Any

import anyio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from agent import DeepResearchAgent
from config import Configuration, ResearchMode, SearchAPI
from models import TodoItem
from runtime.llm import MODEL_TIMEOUT_ERRORS
from services.evidence import markdown_text, source_line
from services.workspace import install_workspace

logger = logging.getLogger(__name__)
BUSY = "研究任务已达到并发上限，请稍后重试"
DEADLINE = "deadline_exceeded"
FAILURE = "research_failed"
UPSTREAM_TIMEOUT = "upstream_timeout"
ERROR_DETAILS = {
    DEADLINE: "研究达到总时限，已停止后续工作。",
    UPSTREAM_TIMEOUT: "模型服务响应超时。可以查看已获得的证据，稍后重试。",
    FAILURE: "研究中断，请查看已返回的任务与来源。",
}
TASK_FIELDS = {field.name for field in fields(TodoItem)}


class ResearchRequest(BaseModel):
    """User topic and optional search backend."""

    topic: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    search_api: SearchAPI | None = None
    research_mode: ResearchMode | None = None


class ResearchResponse(BaseModel):
    """Report, task outcomes and per-run measurements."""

    report_markdown: str
    todo_items: list[TodoItem]
    planning_fallback: bool = False
    report_fallback: str | None = None
    telemetry: dict[str, Any] | None = Field(default=None)


class ResearchError(BaseModel):
    """Terminal failure with the evidence available at delivery time."""

    type: str = "error"
    code: str
    detail: str
    partial: ResearchResponse


class RunSnapshot:
    """Collect published checkpoints while a worker may still be waiting on a provider."""

    def __init__(self, topic: str) -> None:
        """Keep one record per planned task, without retaining token or tool history."""
        self.topic = topic
        self.tasks: dict[int, TodoItem] = {}
        self.planning_fallback = False
        self.final: dict | None = None

    def observe(self, event: dict) -> None:
        """Apply a published update on the ASGI side of the worker channel."""
        kind = event["type"]
        if kind == "todo_list":
            self.tasks = {t["id"]: TodoItem(**t) for t in event["tasks"]}
            self.planning_fallback = event.get("planning_fallback", False)
        elif kind == "final_report":
            self.final = event
        else:
            task = self.tasks.get(event.get("task_id"))
            if task is None:
                return
            if kind in {"sources", "evidence_checkpoint"}:
                task.sources = event["sources"]
                task.sources_summary = event.get("latest_sources")
            elif kind == "task_status":
                for key in TASK_FIELDS.intersection(event):
                    setattr(task, key, event[key])
            elif kind == "research_round":
                task.research_rounds.append({k: v for k, v in event.items() if k not in {"type", "task_id", "step", "stream_token"}})

    def result(self) -> ResearchResponse:
        """Build the synchronous API response from the final published state."""
        if self.final is None:
            raise RuntimeError("研究流程未产生最终报告")
        return ResearchResponse(
            report_markdown=self.final["report"],
            todo_items=list(self.tasks.values()),
            planning_fallback=self.planning_fallback,
            report_fallback=self.final.get("report_fallback"),
            telemetry=self.final.get("telemetry"),
        )

    def error(self, code: str) -> dict:
        """Expose completed summaries and citable sources without a further model call."""
        if self.final:
            partial = self.result()
        else:
            blocks = []
            for task in self.tasks.values():
                if task.status in {"pending", "in_progress"}:
                    task.status = "interrupted"
                    task.stop_reason = code
                if task.sources:
                    first = task.sources[0]
                    blocks.append(f"## {markdown_text(task.title)}\n\n{markdown_text(first['excerpt'][:240])} [{first['id']}]")
            if blocks:
                blocks.insert(0, f"# {markdown_text(self.topic)} · 已获取的证据摘录")
                sources = (t.sources[0] for t in self.tasks.values() if t.sources)
                blocks.append("## 参考来源\n\n" + "\n".join(source_line(s) for s in sources))
            partial = ResearchResponse(
                report_markdown="\n\n".join(blocks), todo_items=list(self.tasks.values()),
                planning_fallback=self.planning_fallback, report_fallback=code,
            )
        return ResearchError(code=code, detail=ERROR_DETAILS[code], partial=partial).model_dump(mode="json")


class ResearchStream(StreamingResponse):
    """Bridge the synchronous agent to ASGI with backpressure and disconnect cleanup."""

    def __init__(self, config: Configuration, topic: str, slots: BoundedSemaphore, *, stream: bool = True) -> None:
        """Allocate this connection's bounded channel and cancellation signal."""
        self.config = config
        self.topic = topic
        self.slots = slots
        self.stream = stream
        self.snapshot = RunSnapshot(topic)
        self.stopped = Event()
        self.deadline = 0.0
        self.sender, self.receiver = anyio.create_memory_object_stream[dict](32)
        super().__init__(
            self._events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def _produce(self) -> None:
        try:
            if self.stopped.is_set():
                return
            agent = DeepResearchAgent(config=self.config)
            with closing(agent.run_stream(
                self.topic,
                cancel_event=self.stopped,
                summary_chunks=self.stream,
                include_checkpoints=True,
            )) as events:
                for event in events:
                    if self.stopped.is_set():
                        break
                    anyio.from_thread.run(self.sender.send, event)
        except (anyio.BrokenResourceError, anyio.ClosedResourceError):
            pass  # The HTTP connection closed.
        except Exception as exc:
            code = UPSTREAM_TIMEOUT if isinstance(exc, MODEL_TIMEOUT_ERRORS) else FAILURE
            logger.exception("Research request failed (%s)", code)
            if not self.stopped.is_set():
                try:
                    anyio.from_thread.run(self.sender.send, {"type": "error", "code": code})
                except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                    pass
        finally:
            anyio.from_thread.run_sync(self.sender.close)

    async def _watch_deadline(self, finished: anyio.Event) -> None:
        # A slow client can block ASGI send while the worker is still issuing requests.
        with anyio.CancelScope(deadline=self.deadline) as timer:
            await finished.wait()
        if timer.cancel_called:
            self.stopped.set()

    async def _messages(self) -> AsyncIterator[dict | None]:
        while True:
            remaining = self.deadline - anyio.current_time()
            if remaining <= 0:
                self.stopped.set()
                yield self.snapshot.error(DEADLINE)
                return
            try:
                with anyio.move_on_after(min(15, remaining)) as heartbeat:
                    event = await self.receiver.receive()
            except anyio.EndOfStream:
                code = DEADLINE if anyio.current_time() >= self.deadline else FAILURE
                yield self.snapshot.error(code)
                return
            if heartbeat.cancel_called:
                if anyio.current_time() < self.deadline:
                    yield None
                continue
            if event["type"] == "error" or (event["type"] == "done" and self.snapshot.final is None):
                yield self.snapshot.error(event.get("code", FAILURE))
                return
            self.snapshot.observe(event)
            if event["type"] == "evidence_checkpoint":
                continue
            yield event
            if event["type"] == "done":
                return

    async def _events(self) -> AsyncIterator[str]:
        async for event in self._messages():
            yield ": keep-alive\n\n" if event is None else f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    async def _json_response(self, scope: Scope, receive: Receive, send: Send) -> None:
        # A sync client may close while no response body is available to send yet.
        async with anyio.create_task_group() as client:
            async def watch_disconnect() -> None:
                while (await receive())["type"] != "http.disconnect":
                    pass
                client.cancel_scope.cancel()

            client.start_soon(watch_disconnect)
            async for event in self._messages():
                if event and event["type"] == "error":
                    status = 504 if event["code"] in {DEADLINE, UPSTREAM_TIMEOUT} else 500
                    await JSONResponse(event, status_code=status)(scope, receive, send)
                    break
                if event and event["type"] == "done":
                    await JSONResponse(self.snapshot.result().model_dump(mode="json"))(scope, receive, send)
                    break
            client.cancel_scope.cancel()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Hold a run slot until the agent's producer has finished."""
        if not self.slots.acquire(blocking=False):
            self.receiver.close()
            self.sender.close()
            response = JSONResponse({"detail": BUSY}, status_code=429, headers={"Retry-After": "5"})
            await response(scope, receive, send)
            return
        try:
            self.deadline = anyio.current_time() + self.config.research_timeout_seconds
            finished = anyio.Event()
            async with anyio.create_task_group() as group:
                group.start_soon(self._watch_deadline, finished)
                group.start_soon(anyio.to_thread.run_sync, self._produce)
                try:
                    if self.stream:
                        await super().__call__(scope, receive, send)
                    else:
                        await self._json_response(scope, receive, send)
                except ClientDisconnect:
                    pass
                finally:
                    finished.set()
                    self.stopped.set()
                    self.receiver.close()
        finally:
            self.slots.release()


def create_app(config: Configuration | None = None) -> FastAPI:
    """Create an app with one shared admission limit for both research endpoints."""
    settings = config or Configuration.from_env()
    slots = BoundedSemaphore(settings.max_concurrent_runs)
    app = FastAPI(title="Deep Research Agent")
    install_workspace(app)
    origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def run_config(payload: ResearchRequest) -> Configuration:
        overrides = payload.model_dump(include={"search_api", "research_mode"}, exclude_none=True)
        return settings.model_copy(update=overrides) if overrides else settings

    @app.get("/healthz")
    def health_check() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/research",
        response_model=ResearchResponse,
        responses={
            429: {"description": "并发名额已满，Retry-After 给出建议重试时间"},
            500: {"model": ResearchError, "description": "研究中断"},
            504: {"model": ResearchError, "description": "请求总时限或模型服务超时"},
        },
    )
    async def run_research(payload: ResearchRequest) -> ResearchStream:
        return ResearchStream(run_config(payload), payload.topic, slots, stream=False)

    @app.post("/research/stream", response_class=StreamingResponse)
    async def stream_research(payload: ResearchRequest) -> StreamingResponse:
        return ResearchStream(run_config(payload), payload.topic, slots)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    server = Configuration.from_env()
    logging.basicConfig(level=server.log_level.upper())
    uvicorn.run(app, host=server.host, port=server.port, log_level=server.log_level.lower())
