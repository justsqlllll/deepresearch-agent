"""Validate the planner's finite list of independent research tasks."""

from __future__ import annotations

import json
import logging

from config import Configuration
from models import SummaryState, TodoItem
from prompts import get_current_date, todo_planner_instructions
from runtime.agent import ResearchAgent
from services.cache import normalize_query
from services.text_processing import extract_json_payload
from utils import strip_thinking_tokens

logger = logging.getLogger(__name__)
MAX_PLANNED_TASKS = 5


class PlanningService:
    """Convert a model plan into a bounded, deduplicated task list."""

    def __init__(self, planner_agent: ResearchAgent, config: Configuration) -> None:
        """Bind a planner to this request's tool registry."""
        self._agent = planner_agent
        self._config = config

    def plan_todo_list(self, state: SummaryState) -> list[TodoItem]:
        """Keep valid tasks, preserving original IDs for planner-created notes."""
        prompt = todo_planner_instructions.format(
            current_date=get_current_date(),
            research_topic=state.research_topic,
        )
        count = self._config.expansion_queries if self._config.query_expansion else 1
        if count > 1:
            prompt += (
                f"每个任务另加 queries 字符串数组，共 {count} 条。第一条为 query，"
                "其余从原始资料、比较、数据或适用条件等不同角度切入；"
                "每条是精简的独立检索词，不要堆叠多个问题。"
            )
        try:
            response = self._agent.run(prompt)
        finally:
            self._agent.clear_history()
        if self._config.strip_thinking_tokens:
            response = strip_thinking_tokens(response)
        # A bare or fenced one-element array contains a valid inner object too.
        # Parse the whole JSON value first so its enclosing list is preserved.
        stripped = response.strip()
        if stripped.startswith("```"):
            stripped = stripped.partition("\n")[2].removesuffix("```").strip()
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = extract_json_payload(stripped)
        candidates = payload.get("tasks") if isinstance(payload, dict) else payload
        tasks: list[TodoItem] = []
        seen: set[str] = set()
        if isinstance(candidates, list):
            for index, candidate in enumerate(candidates, start=1):
                if not isinstance(candidate, dict):
                    continue
                values = [candidate.get(key) for key in ("title", "intent", "query")]
                if not all(
                    isinstance(value, str) and value.strip() for value in values
                ):
                    continue
                title, intent, query = (value.strip() for value in values)
                normalized = " ".join(query.casefold().split())
                if normalized in seen:
                    continue
                seen.add(normalized)
                tasks.append(
                    TodoItem(
                        id=index, title=title, intent=intent, query=query,
                        planned_queries=_validated_queries(query, candidate.get("queries"), count),
                    )
                )
                if len(tasks) == MAX_PLANNED_TASKS:
                    break
        logger.info("Accepted %d research tasks", len(tasks))
        state.todo_items = tasks
        return tasks

    @staticmethod
    def create_fallback_task(state: SummaryState) -> TodoItem:
        """Create a single research task when the plan contains no usable tasks."""
        return TodoItem(
            id=1,
            title="基础背景梳理",
            intent="收集主题的核心背景与最新动态",
            query=state.research_topic,
        )


def _validated_queries(original: str, candidates: object, count: int) -> list[str]:
    """Accept only a full distinct first-round batch; older plans use the expander."""
    if count <= 1 or not isinstance(candidates, list):
        return []
    queries = [original]
    seen = {normalize_query(original)}
    for item in candidates:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if not item or len(item) > 300 or not item.isprintable():
            continue
        key = normalize_query(item)
        if key not in seen:
            seen.add(key)
            queries.append(item)
            if len(queries) == count:
                return queries
    return []
