"""LangGraph agent replacing ``hello_agents.ToolAwareSimpleAgent``.

The public surface is the same three methods the services already call:

* ``run(prompt) -> str`` — one-shot completion with the tool loop
* ``stream_run(prompt) -> Iterator[str]`` — token stream with the tool loop
* ``clear_history()`` — no-op, kept for source compatibility

The agent is built as an explicit LangGraph ``StateGraph`` (``model`` node →
conditional edge → ``tools`` node → back to ``model``) rather than a black-box
helper, because the tool loop is the part this project actually cares about and
it needs to stay inspectable.

Two behavioural fixes over the HelloAgents original:

* ``stream_run`` executes tools too. The original's ``SimpleAgent.stream_run``
  only streamed the raw completion, so in streaming mode every ``[TOOL_CALL:...]``
  the model emitted was merely shown and then stripped — no note was ever
  persisted on that path.
* the agent is stateless per call. The original accumulated a ``_history`` list
  that every caller had to remember to ``clear_history()`` afterwards; here each
  invocation starts from the prompt alone.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from runtime.llm import ResearchLLM, content_to_text
from runtime.tools import ToolRegistry, parse_tool_arguments, parse_tool_calls

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 3

#: Prefix kept identical to HelloAgents so ``ToolCallTracker`` (which regexes the
#: note id out of the recorded result) keeps working unchanged.
TOOL_RESULT_TEMPLATE = "🔧 工具 {name} 执行结果：\n{result}"
TOOL_FOLLOW_UP = "工具执行结果：\n{results}\n\n请基于这些结果给出完整的回答。"

MODEL_NODE = "model"
TOOLS_NODE = "tools"


class AgentState(TypedDict):
    """Graph state: a message list plus a guard counter for the tool loop."""

    messages: Annotated[list[BaseMessage], add_messages]
    tool_iterations: int


class ResearchAgent:
    """A named agent with a system prompt, an LLM and optional tools."""

    def __init__(
        self,
        *,
        name: str,
        system_prompt: str,
        llm: ResearchLLM,
        tools: ToolRegistry | None = None,
        tool_call_listener: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Build the agent and compile its tool-loop graph."""
        self.name = name
        self.system_prompt = system_prompt
        self._llm = llm
        self.tools = tools if tools else None
        self._listener = tool_call_listener
        self._system_message = SystemMessage(content=self._build_system_prompt())
        self._graph = self._build_graph()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, prompt: str) -> str:
        """Execute ``prompt`` to completion and return the final assistant text."""
        state = self._graph.invoke(self._initial_state(prompt))
        return self._final_text(state["messages"])

    def stream_run(self, prompt: str) -> Iterator[str]:
        """Execute ``prompt`` yielding assistant text chunks as they arrive.

        Tool calls are executed as part of the loop. Only the model node's
        chunks are surfaced, but they are passed through *raw* — a turn that
        emits ``[TOOL_CALL:...]`` streams that protocol text too. Consumers
        already strip it (``services.summarizer.get_summary`` runs
        ``strip_tool_calls`` over the collected text), so the persisted summary
        is clean; only the live SSE text carries it, same as before.
        """
        for chunk, metadata in self._graph.stream(
            self._initial_state(prompt),
            stream_mode="messages",
        ):
            if metadata.get("langgraph_node") != MODEL_NODE:
                continue
            if not isinstance(chunk, AIMessageChunk):
                continue
            text = content_to_text(chunk.content)
            if text:
                yield text

    def clear_history(self) -> None:
        """No-op: each invocation runs from the prompt alone.

        Kept because ``services/`` calls it after every run; with no persistent
        history there is nothing to clear and no way to forget to.
        """

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------
    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node(MODEL_NODE, self._call_model)
        builder.add_node(TOOLS_NODE, self._run_tools)
        builder.add_edge(START, MODEL_NODE)
        builder.add_edge(TOOLS_NODE, MODEL_NODE)
        builder.add_conditional_edges(
            MODEL_NODE,
            self._next_step,
            {TOOLS_NODE: TOOLS_NODE, END: END},
        )
        return builder.compile()

    def _initial_state(self, prompt: str) -> AgentState:
        return {"messages": [HumanMessage(content=prompt)], "tool_iterations": 0}

    def _call_model(self, state: AgentState) -> dict[str, Any]:
        """Model node: stream the completion and keep the aggregated message.

        Streaming (rather than ``invoke``) is what lets LangGraph's
        ``stream_mode="messages"`` surface real tokens in ``stream_run``; ``run``
        reads the same path and simply waits for the aggregate.
        """
        messages = [self._system_message, *state["messages"]]
        parts = list(self._llm.stream(messages))
        return {"messages": [AIMessage(content="".join(parts))]}

    def _run_tools(self, state: AgentState) -> dict[str, Any]:
        """Tools node: execute every ``[TOOL_CALL:...]`` in the last model turn."""
        last = state["messages"][-1]
        text = content_to_text(getattr(last, "content", ""))
        calls = parse_tool_calls(text)

        executed: list[str] = []
        for call in calls:
            parameters = parse_tool_arguments(call.arguments)
            if not parameters and call.arguments.strip() not in {"", "{}"}:
                executed.append("❌ 工具参数无效，请提供完整的 JSON 对象")
                continue
            executed.append(self._execute_tool_call(call.name, call.arguments, parameters))

        if not executed:
            # Defensive: the conditional edge should not have routed us here.
            logger.warning("Tools node reached with no parsable tool call")
            return {"tool_iterations": state.get("tool_iterations", 0) + 1}

        return {
            "messages": [
                HumanMessage(content=TOOL_FOLLOW_UP.format(results="\n\n".join(executed)))
            ],
            "tool_iterations": state.get("tool_iterations", 0) + 1,
        }

    def _next_step(self, state: AgentState) -> str:
        """Route back to the tools node while the model keeps requesting tools."""
        if self.tools is None:
            return END
        if state.get("tool_iterations", 0) >= MAX_TOOL_ITERATIONS:
            logger.warning(
                "Agent %s hit the %d-iteration tool limit", self.name, MAX_TOOL_ITERATIONS
            )
            return END

        last = state["messages"][-1] if state["messages"] else None
        text = content_to_text(getattr(last, "content", "")) if last else ""
        return TOOLS_NODE if parse_tool_calls(text) else END

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------
    def _execute_tool_call(
        self, tool_name: str, raw_parameters: str, parameters: dict[str, Any]
    ) -> str:
        """Run one tool, notify the listener, and return the model-facing text."""
        result: str
        if self.tools is None:
            parameters = {}
            result = "❌ 错误：未配置工具注册表"
        else:
            tool = self.tools.get(tool_name)
            if tool is None:
                result = f"❌ 错误：未找到工具 '{tool_name}'"
            else:
                try:
                    result = tool.run(parameters)
                except Exception as exc:  # a failing tool must not kill the task
                    logger.exception("Tool %s failed", tool_name)
                    parameters = {}
                    result = f"❌ 工具调用失败：{exc}"

        formatted = TOOL_RESULT_TEMPLATE.format(name=tool_name, result=result)

        if self._listener is not None:
            try:
                self._listener(
                    {
                        "agent_name": self.name,
                        "tool_name": tool_name,
                        "raw_parameters": raw_parameters,
                        "parsed_parameters": parameters,
                        "result": formatted,
                    }
                )
            except Exception:  # pragma: no cover - defensive
                logger.exception("Tool call listener failed")

        return formatted

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _build_system_prompt(self) -> str:
        """Append the tool catalogue when tools are available."""
        base = self.system_prompt or "你是一个有用的AI助手。"
        if self.tools is None:
            return base

        catalogue = self.tools.describe()
        if not catalogue:
            return base

        return (
            f"{base}\n\n## 可用工具\n{catalogue}\n\n"
            "## 工具调用格式\n"
            "`[TOOL_CALL:{tool_name}:{JSON参数}]`，例如 "
            '`[TOOL_CALL:note:{"action":"read","note_id":"note_001"}]`\n'
            "工具结果会自动回注到对话中，然后请基于结果继续回答。"
        )

    @staticmethod
    def _final_text(messages: list[BaseMessage]) -> str:
        """Return the content of the last assistant message."""
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                return content_to_text(message.content)
        return ""


__all__ = ["ResearchAgent", "MAX_TOOL_ITERATIONS"]
