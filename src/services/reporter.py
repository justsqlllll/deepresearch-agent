"""Render grounded report sections and references from run-local evidence."""

from __future__ import annotations

import json
import logging
import re

from config import Configuration
from models import SummaryState
from runtime.agent import ResearchAgent
from runtime.llm import MODEL_TIMEOUT_ERRORS
from services.evidence import markdown_text, source_line
from services.text_processing import extract_json_payload
from utils import strip_thinking_tokens

logger = logging.getLogger(__name__)

SECTIONS = {
    "background": "背景概览",
    "insights": "核心洞见",
    "evidence": "证据与数据",
    "risks": "风险与挑战",
}
_INLINE_REFERENCE = re.compile(
    r"[a-z][a-z0-9+.-]*://|www\.|\bT\d+-S\d+\b|\]\s*\(|\[TOOL_CALL:", re.I
)
_SEARCH_LIMITATIONS = {
    "duplicate_query": "追问与已执行查询重复，保留已有证据",
    "search_failed": "补充检索失败，报告仅依据此前获得的证据",
    "review_error": "证据充分性判断调用失败，未继续检索",
    "invalid_review": "证据充分性判断格式无效，未继续检索",
    "no_new_evidence": "补充检索未增加可供总结的新证据",
    "round_limit": "已达检索轮次上限，未再判断证据充分性",
}


class ReportingService:
    """Validate citation membership and construct all reference links in code."""

    def __init__(self, report_agent: ResearchAgent, config: Configuration) -> None:
        """Bind the report role and its text normalization settings."""
        self._agent = report_agent
        self._config = config
        self.input_chars = 0
        self.output_chars = 0

    def generate_report(self, state: SummaryState) -> str:
        """Return a Markdown report, with extractive fallback for unusable model output."""
        # A summarizer timeout can leave useful, already retrieved evidence.
        researched = [task for task in state.todo_items if task.sources]
        catalog = {
            source["id"]: source for task in researched for source in task.sources
        }
        used: set[str] = set()
        sections: dict[str, list[str]] = {key: [] for key in SECTIONS}
        rejected = 0
        self.input_chars = 0
        self.output_chars = 0
        if catalog:
            tasks = [
                {
                    "task": task.title,
                    "status": task.status,
                    "summary": task.summary,
                    "sources": [
                        {
                            "id": s["id"],
                            "title": s["title"],
                            "excerpt": s["excerpt"][:600],
                        }
                        for s in task.sources
                    ],
                }
                for task in researched
            ]
            if self._config.research_mode == "brief":
                # The task summary is a deterministic extract of these same rows.
                for item in tasks:
                    item.pop("summary")
            prompt = json.dumps(
                {"topic": state.research_topic, "tasks": tasks}, ensure_ascii=False
            )
            self.input_chars = len(prompt)
            try:
                response = self._agent.run(prompt)
            except MODEL_TIMEOUT_ERRORS:
                logger.warning("Report model request timed out")
                state.report_fallback = "report_timeout"
                response = ""
            except Exception:
                logger.exception(
                    "Report generation failed; retaining retrieved evidence"
                )
                state.report_fallback = "report_error"
                response = ""
            finally:
                self._agent.clear_history()
            self.output_chars = len(response)
            if self._config.strip_thinking_tokens:
                response = strip_thinking_tokens(response)
            draft = extract_json_payload(response)
            if isinstance(draft, dict):
                for key, lines in sections.items():
                    statements = draft.get(key)
                    if not isinstance(statements, list):
                        continue
                    for item in statements:
                        if not isinstance(item, dict):
                            rejected += 1
                            continue
                        text = item.get("text")
                        ids = item.get("source_ids")
                        if (
                            not isinstance(text, str)
                            or not text.strip()
                            or _INLINE_REFERENCE.search(text)
                            or not isinstance(ids, list)
                            or not ids
                            or not all(isinstance(i, str) and i in catalog for i in ids)
                        ):
                            rejected += 1
                            continue
                        used.update(ids)
                        refs = " ".join(f"[{i}]" for i in dict.fromkeys(ids))
                        lines.append(f"- {markdown_text(text)} {refs}")

        if not catalog:
            state.report_fallback = "no_evidence"
            sections["risks"].append("- 本次没有获得可用于成文的任务证据。")
        elif not used:
            if state.report_fallback == "report_timeout":
                sections["risks"].append("- 报告模型调用超时，以下证据与数据仅展示检索原文摘录。")
            elif state.report_fallback == "report_error":
                sections["risks"].append(
                    "- 报告模型调用失败，以下证据与数据仅展示检索原文摘录。"
                )
            else:
                state.report_fallback = "invalid_report"
                sections["risks"].append(
                    "- 报告草稿缺少可核对的引用，以下证据与数据仅展示原文摘录。"
                )
            for task in researched:
                first = task.sources[0]
                excerpt = markdown_text(first["excerpt"][:240])
                sections["evidence"].append(
                    f"- {markdown_text(task.title)}摘录：“{excerpt}” [{first['id']}]"
                )
                used.add(first["id"])
        elif rejected or not all(sections.values()):
            state.report_fallback = "partial_report"
            missing = [title for key, title in SECTIONS.items() if not sections[key]]
            if missing:
                sections["risks"].append(
                    f"- 草稿在{'、'.join(missing)}部分缺少带有效引用的陈述。"
                )
            if rejected:
                sections["risks"].append(
                    f"- 有 {rejected} 条草稿陈述因格式或来源编号无效而省略。"
                )

        if state.planning_fallback:
            sections["risks"].append("- 规划结果未包含有效任务，本次仅执行了基础检索。")
        for task in state.todo_items:
            if task.status in {"failed", "skipped"}:
                status = "执行失败" if task.status == "failed" else "无可用检索证据"
                if task.status == "failed" and task.sources:
                    status = "任务总结失败，保留了检索原文"
                sections["risks"].append(
                    f"- 任务 {task.id}「{markdown_text(task.title)}」{status}。"
                )
            if task.sources and task.research_rounds:
                limitation = _SEARCH_LIMITATIONS.get(task.stop_reason)
                if limitation:
                    last = task.research_rounds[-1]
                    gap = last["proposed_gap"] or last["gap"]
                    detail = f"。本轮关注的问题为“{markdown_text(gap)}”" if gap else ""
                    sections["risks"].append(
                        f"- 任务 {task.id}：{limitation}{detail}。"
                    )

        blocks = [f"# {markdown_text(state.research_topic)}"]
        for key, title in SECTIONS.items():
            content = "\n".join(sections[key]) or "暂无可核实的信息。"
            blocks.append(f"## {title}\n\n{content}")
        references = "\n".join(
            source_line(source) for i, source in catalog.items() if i in used
        )
        blocks.append(f"## 参考来源\n\n{references or '无可引用来源。'}")
        return "\n\n".join(blocks)
