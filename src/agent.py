"""Coordinate planning, parallel research and evidence-grounded reporting."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock
from typing import Any
from uuid import uuid4

from config import Configuration
from metrics import ResearchTelemetry
from models import SummaryState, SummaryStateOutput, TodoItem
from prompts import (
    planner_note_instructions,
    report_writer_instructions,
    task_summarizer_instructions,
    todo_planner_system_prompt,
)
from runtime.agent import ResearchAgent
from runtime.llm import MODEL_TIMEOUT_ERRORS, ResearchLLM
from runtime.note_tool import NoteTool
from runtime.tools import ToolRegistry
from services.evidence import source_line
from services.pipeline import RetrievalPipeline
from services.planner import PlanningService
from services.reporter import GROUNDED_INSTRUCTIONS, ReportingService
from services.research_loop import TaskResearch
from services.summarizer import SummarizationService
from services.tool_events import ToolCallTracker

logger = logging.getLogger(__name__)


class DeepResearchAgent:
    """Execute one research run at a time, with separate notes for each run."""

    def __init__(self, config: Configuration | None = None) -> None:
        """Build the shared model client, retrieval pipeline and read-only research roles."""
        self.config = config or Configuration.from_env()
        if self.config.research_mode == "brief":
            self.config = self.config.model_copy(update={
                "adaptive_research": False, "max_web_research_loops": 1,
                "rerank_mode": "lexical", "rerank_top_k": min(self.config.rerank_top_k or 4, 4),
                "expansion_queries": min(self.config.expansion_queries, 2),
            })
        self.llm = self._init_llm()
        self._run_lock = Lock()
        self._note_lock = Lock()
        self._telemetry = ResearchTelemetry()
        self._pipeline = RetrievalPipeline(self.config, self.llm)
        self._research = TaskResearch(
            self.config, self.llm, self._pipeline, self._telemetry
        )
        self._tool_tracker = ToolCallTracker(None)
        self.note_tool: NoteTool | None = None

        # Roles that see external documents have no access to executable tools.
        instructions = report_writer_instructions.strip()
        if self.config.research_mode == "brief":
            instructions += "\n生成快速概览。每节至多一条简短判断，每条不超过两句话；直接回答主题，保留证据边界。"
        elif self.config.grounded_report:
            instructions += "\n" + GROUNDED_INSTRUCTIONS.strip()
        self.report_agent = ResearchAgent(
            name="报告撰写专家",
            system_prompt=instructions,
            llm=self.llm,
        )
        summary_agent = ResearchAgent(
            name="任务总结专家",
            system_prompt=task_summarizer_instructions.strip(),
            llm=self.llm,
        )
        self.summarizer = SummarizationService(lambda: summary_agent, self.config)
        self.reporting = ReportingService(self.report_agent, self.config)

    def _init_llm(self) -> ResearchLLM:
        provider = self.config.llm_provider.strip().lower()
        key = self.config.llm_api_key
        if provider == "ollama":
            base_url = self.config.sanitized_ollama_url()
            key = key or "ollama"
        elif provider == "lmstudio":
            base_url = self.config.lmstudio_base_url
            key = key or "lm-studio"
        else:
            base_url = self.config.llm_base_url
        return ResearchLLM(
            temperature=0.0,
            model=self.config.resolved_model(),
            base_url=base_url,
            api_key=key,
            stream_usage=self.config.llm_stream_usage,
        )

    @contextmanager
    def _run_scope(self, topic: str, cancel_event: Event | None = None) -> Iterator[SummaryState]:
        topic = topic.strip()
        if not topic:
            raise ValueError("研究主题不能为空")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("同一研究实例已有运行中的任务")
        try:
            self.llm.cancel_event = cancel_event
            workspace = (
                str(Path(self.config.notes_workspace) / uuid4().hex)
                if self.config.enable_notes
                else None
            )
            self.note_tool = NoteTool(workspace=workspace) if workspace else None
            self._tool_tracker = ToolCallTracker(workspace)
            registry = ToolRegistry()
            prompt = todo_planner_system_prompt
            if self.note_tool:
                registry.register(self.note_tool)
                prompt += planner_note_instructions
            self.todo_agent = ResearchAgent(
                name="研究规划专家",
                system_prompt=prompt.strip(),
                llm=self.llm,
                tools=registry,
                tool_call_listener=self._tool_tracker.record,
            )
            self.planner = PlanningService(self.todo_agent, self.config)
            self.llm.reset_usage()
            self._telemetry.begin(topic)
            yield SummaryState(research_topic=topic)
        finally:
            self.llm.cancel_event = None
            self._run_lock.release()

    def _plan(
        self, state: SummaryState, preplanned: list[TodoItem] | None = None
    ) -> list[dict]:
        started = time.monotonic()
        if self.config.research_mode == "brief":
            topic = state.research_topic
            queries = [topic]
            if self.config.query_expansion and self.config.expansion_queries > 1:
                # Preserve the original; the extra query prioritizes primary material without a model trip.
                qualifier = "一手资料 官方来源" if re.search(r"[\u3400-\u9fff]", topic) else "primary sources documentation"
                queries.append(f"{topic} {qualifier}")
            state.todo_items = [TodoItem(id=1, title="快速概览", intent=topic, query=topic, planned_queries=queries)]
        elif preplanned is None:
            state.todo_items = self.planner.plan_todo_list(state)
        else:
            if len({task.id for task in preplanned}) != len(preplanned):
                raise ValueError("重放计划包含重复的任务编号")
            # Replay inputs only. Status, summaries, evidence and note paths belong to the old run.
            state.todo_items = [
                TodoItem(id=t.id, title=t.title, intent=t.intent, query=t.query)
                for t in preplanned
            ]
        if not state.todo_items:
            state.planning_fallback = True
            state.todo_items = [self.planner.create_fallback_task(state)]
        events = self._tool_tracker.drain(state, step=0)
        self._telemetry.record_planning(time.monotonic() - started)
        return events

    def run(
        self,
        topic: str,
        preplanned: list[TodoItem] | None = None,
        *,
        preset_queries: dict[int, list[str]] | None = None,
    ) -> SummaryStateOutput:
        """Execute a research request; optionally replay only the given plan inputs."""
        with self._run_scope(topic) as state:
            if self.config.research_mode == "brief" and (preplanned is not None or preset_queries):
                raise ValueError("快速概览自动固定为单任务；自定义任务与查询回放请使用标准模式。")
            state.preset_queries = {
                i: list(queries) for i, queries in (preset_queries or {}).items()
            }
            self._plan(state, preplanned)
            for _ in self._run_tasks(state, stream=False, cancelled=Event()):
                pass
            report, _events = self._finish(state)
            return SummaryStateOutput(
                running_summary=report,
                report_markdown=report,
                todo_items=state.todo_items,
                telemetry=self._measurements(),
                planning_fallback=state.planning_fallback,
                report_fallback=state.report_fallback,
            )

    def run_stream(
        self,
        topic: str,
        *,
        cancel_event: Event | None = None,
        summary_chunks: bool = True,
        include_checkpoints: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield progress; cancel queued tasks and stop between upstream operations on disconnect."""
        cancelled = cancel_event if cancel_event is not None else Event()
        with self._run_scope(topic, cancelled) as state:
            yield {"type": "status", "stage": "planning", "message": "正在制定研究计划"}
            if cancelled.is_set():
                return
            yield from self._plan(state)
            if cancelled.is_set():
                return
            if summary_chunks:
                for task in state.todo_items:
                    task.stream_token = f"task_{task.id}"
            yield {
                "type": "todo_list",
                "tasks": [asdict(t) for t in state.todo_items],
                "planning_fallback": state.planning_fallback,
                "research_mode": self.config.research_mode,
                "step": 0,
            }
            if cancelled.is_set():
                return
            for event in self._run_tasks(state, stream=summary_chunks, cancelled=cancelled):
                if include_checkpoints or event["type"] != "evidence_checkpoint":
                    yield event
            if cancelled.is_set():
                return
            yield {"type": "status", "stage": "reporting", "message": "正在核对来源并撰写报告"}
            if cancelled.is_set():
                return
            report, events = self._finish(state, cancelled=cancelled)
            if cancelled.is_set():
                return
            yield from events
            yield {
                "type": "final_report",
                "report": report,
                "telemetry": self._measurements(),
                "note_id": state.report_note_id,
                "note_path": state.report_note_path,
                "report_fallback": state.report_fallback,
            }
            yield {"type": "done"}

    def _measurements(self) -> dict[str, Any]:
        return {
            **self._telemetry.summary(), "research_mode": self.config.research_mode,
            "llm_usage": self.llm.usage_summary(),
            "compact_summary": self.config.research_mode == "standard" and self.config.compact_summary,
            "summary_table_headers": (
                self.config.research_mode == "standard"
                and self.config.compact_summary and self.config.summary_table_headers
            ),
            "protect_writer_numbers": (
                self.config.research_mode == "standard" and self.config.report_evidence_mode == "focused"
                and self.config.protect_writer_numbers
            ),
            "grounded_report": self.config.research_mode == "standard" and self.config.grounded_report,
            "report_evidence_mode": (
                "prefix" if self.config.research_mode == "brief"
                else self.config.report_evidence_mode
            ),
            "citation_audit": self.reporting.citation_audit,
        }

    def _run_tasks(
        self,
        state: SummaryState,
        *,
        stream: bool,
        cancelled: Event,
    ) -> Iterator[dict[str, Any]]:
        workers = (
            min(len(state.todo_items), max(1, self.config.max_parallel_tasks))
            if self.config.parallel_tasks
            else 1
        )
        # Backpressure applies to summary tokens as well as task status events.
        queue: Queue[dict[str, Any] | None] = Queue(maxsize=64)

        def enqueue(event: dict[str, Any] | None) -> None:
            while not cancelled.is_set():
                try:
                    queue.put(event, timeout=0.1)
                    return
                except Full:
                    continue

        def work(task: TodoItem, step: int) -> None:
            try:
                if cancelled.is_set():
                    return
                self._telemetry.task_started(task.id, task.title)
                task.status = "in_progress"
                base = {
                    "step": step,
                    "task_id": task.id,
                    "stream_token": task.stream_token,
                }
                enqueue(
                    {
                        **base,
                        "type": "task_status",
                        "status": task.status,
                        "title": task.title,
                        "intent": task.intent,
                        "note_id": task.note_id,
                        "note_path": task.note_path,
                    }
                )
                try:
                    with closing(
                        self._execute_task(task, state, stream, cancelled)
                    ) as events:
                        for event in events:
                            if cancelled.is_set():
                                return
                            enqueue({**base, **event})
                except MODEL_TIMEOUT_ERRORS:
                    logger.warning("Task %d exceeded the model request timeout", task.id)
                    task.status = "failed"
                    task.notices.append("任务总结调用超时，已保留检索来源。")
                except Exception:
                    logger.exception("Research task %d failed", task.id)
                    task.status = "failed"
                    task.notices.append("任务执行失败，请查看服务端日志。")
                if cancelled.is_set():
                    return
                for event in self._save_task_note(state, task, step):
                    enqueue({**base, **event})
                enqueue({**base, "type": "task_status", **asdict(task)})
            finally:
                enqueue(None)

        pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="research-task"
        )
        futures = []
        remaining = len(state.todo_items)
        try:
            for step, task in enumerate(state.todo_items, 1):
                futures.append(pool.submit(work, task, step))
            while remaining and not cancelled.is_set():
                try:
                    event = queue.get(timeout=0.1)
                except Empty:
                    continue
                if event is None:
                    remaining -= 1
                else:
                    yield event
            if not cancelled.is_set():
                for future in futures:
                    future.result()
        finally:
            # Generator.close() reaches this block even while a producer is blocked on a full queue.
            if any(not f.done() for f in futures) and remaining:
                cancelled.set()
            pool.shutdown(wait=True, cancel_futures=True)

    def _execute_task(
        self,
        task: TodoItem,
        state: SummaryState,
        stream: bool,
        cancelled: Event,
    ) -> Iterator[dict[str, Any]]:
        backend = yield from self._research.search(
            task,
            state.preset_queries.get(task.id) or task.planned_queries or None,
            cancelled,
        )
        if cancelled.is_set():
            return
        if not task.sources:
            task.status = "failed" if task.stop_reason == "search_failed" else "skipped"
            return
        task.sources_summary = "\n".join(source_line(source) for source in task.sources)
        context = json.dumps(task.sources, ensure_ascii=False)
        yield {
            "type": "sources",
            "latest_sources": task.sources_summary,
            "sources": task.sources,
            "raw_context": context,
            "backend": backend,
            "note_id": task.note_id,
            "note_path": task.note_path,
        }
        if cancelled.is_set():
            return
        if self.config.research_mode == "brief":
            task.summary = "\n".join(
                f"[{s['id']}] {s['excerpt'][:240]}" for s in task.sources
            )
            task.status = "completed"
            if stream:
                yield {"type": "task_summary_chunk", "content": task.summary, "note_id": task.note_id}
            return
        started = time.monotonic()
        prompt = self.summarizer.build_prompt(state, task, context)
        try:
            if stream:
                chunks, get_summary = self.summarizer.stream_task_summary(
                    state, task, context, prompt=prompt
                )
                with closing(chunks) as summary_chunks:
                    for chunk in summary_chunks:
                        if cancelled.is_set():
                            return
                        yield {
                            "type": "task_summary_chunk",
                            "content": chunk,
                            "note_id": task.note_id,
                        }
                task.summary = get_summary()
            else:
                task.summary = self.summarizer.summarize_task(state, task, context, prompt=prompt)
        finally:
            self._telemetry.record_summarize(
                task.id,
                in_chars=len(prompt),
                out_chars=len(task.summary or ""),
                seconds=time.monotonic() - started,
            )
        if task.summary:
            task.status = "completed"
        else:
            task.status = "failed"
            task.notices.append("模型未返回可用的任务总结。")

    def _finish(
        self, state: SummaryState, cancelled: Event | None = None
    ) -> tuple[str, list[dict]]:
        started = time.monotonic()
        report = self.reporting.generate_report(state)
        self._telemetry.record_report(
            in_chars=self.reporting.input_chars,
            out_chars=self.reporting.output_chars,
            seconds=time.monotonic() - started,
        )
        state.structured_report = state.running_summary = report
        events = []
        if self.note_tool and not (cancelled and cancelled.is_set()):
            parameters = {
                "action": "create",
                "title": f"研究报告：{state.research_topic}",
                "note_type": "conclusion",
                "tags": ["deep_research", "report"],
                "content": report,
            }
            note_id, events = self._write_note(
                state, parameters, len(state.todo_items) + 1
            )
            if note_id:
                state.report_note_id = note_id
                state.report_note_path = str(self.note_tool.workspace / f"{note_id}.md")
                events.append(
                    {
                        "type": "report_note",
                        "note_id": note_id,
                        "note_path": state.report_note_path,
                        "title": parameters["title"],
                        "content": report,
                    }
                )
        self._telemetry.finish()
        return report, events

    def _save_task_note(
        self, state: SummaryState, task: TodoItem, step: int
    ) -> list[dict]:
        if self.note_tool is None:
            return []
        content = "\n\n".join(
            [
                task.intent,
                f"状态：{task.status}",
                task.summary or "暂无总结",
                task.sources_summary or "无可引用来源",
            ]
        )
        parameters = {
            "action": "update" if task.note_id else "create",
            "task_id": task.id,
            "title": f"任务 {task.id}: {task.title}",
            "note_type": "task_state",
            "tags": ["deep_research", f"task_{task.id}"],
            "content": content,
        }
        if task.note_id:
            parameters["note_id"] = task.note_id
        _note_id, events = self._write_note(state, parameters, step)
        return events

    def _write_note(
        self, state: SummaryState, parameters: dict, step: int
    ) -> tuple[str | None, list[dict]]:
        # Serialize record + drain so the worker that writes the note emits its own tool event.
        with self._note_lock:
            result = self.note_tool.run(parameters)
            self._tool_tracker.record(
                {
                    "agent_name": "研究协调器",
                    "tool_name": "note",
                    "parsed_parameters": parameters,
                    "result": result,
                }
            )
            events = self._tool_tracker.drain(state, step=step)
        if result.startswith("❌"):
            logger.warning("Could not persist %s note", parameters["note_type"])
            return None, events
        match = re.search(r"^ID:\s*(\S+)", result, flags=re.MULTILINE)
        return parameters.get("note_id") or (match.group(1) if match else None), events

    @property
    def _tool_call_events(self) -> list[dict[str, Any]]:
        return self._tool_tracker.as_dicts()


def run_deep_research(
    topic: str, config: Configuration | None = None
) -> SummaryStateOutput:
    """Run the research workflow using a fresh coordinator."""
    return DeepResearchAgent(config=config).run(topic)
