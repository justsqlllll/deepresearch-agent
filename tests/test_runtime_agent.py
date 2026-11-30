"""Tests for the LangGraph agent layer and the note tool.

Everything here is offline — no network, no API key, no model. The LLM is a
scripted ``BaseChatModel`` rather than a hand-rolled stub on purpose: LangGraph
only surfaces tokens in ``stream_mode="messages"`` for real LangChain runnables,
so a duck-typed fake would silently pass while the streaming path was broken.

The behaviours pinned here are the ones the services depend on:

* the tool loop actually executes ``[TOOL_CALL:...]`` and feeds results back
* ``stream_run`` runs tools too (the HelloAgents version silently did not)
* runs are independent (no history leaking between calls)
* the listener payload shape and the ``ID: <note_id>`` response format that
  ``services.tool_events.ToolCallTracker`` parses are preserved
"""

from __future__ import annotations

import re
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from runtime.agent import MAX_TOOL_ITERATIONS, ResearchAgent
from runtime.llm import ResearchLLM
from runtime.note_tool import NoteTool
from runtime.tools import AgentTool, ToolRegistry


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------
class ScriptedChat(BaseChatModel):
    """A real chat model that replays scripted responses, one per call."""

    responses: list[str] = Field(default_factory=list)
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _next(self) -> str:
        return self.responses.pop(0) if self.responses else ""

    def _generate(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> ChatResult:
        self.seen.append(list(messages))
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._next()))]
        )

    def _stream(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        self.seen.append(list(messages))
        # split in halves so callers exercise real chunk boundaries
        text = self._next()
        midpoint = len(text) // 2
        for piece in (text[:midpoint], text[midpoint:]):
            if not piece:
                continue
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager is not None:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


class ScriptedLLM(ResearchLLM):
    """Production facade shape, wired to the scripted model instead of ChatOpenAI."""

    def __init__(self, chat: ScriptedChat) -> None:
        super().__init__(model="scripted")
        self._chat = chat

    def _build_client(self, temperature: float) -> Any:
        return self._chat

    @property
    def calls(self) -> list[list[BaseMessage]]:
        return self._chat.seen


class EchoTool(AgentTool):
    name = "echo"
    description = "echoes its input back"

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    def run(self, parameters: dict[str, Any]) -> str:
        self.seen.append(parameters)
        return f"echoed {parameters.get('value')}"


def _llm(*responses: str) -> ScriptedLLM:
    return ScriptedLLM(ScriptedChat(responses=list(responses)))


def _registry_with(tool: AgentTool) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(tool)
    return registry


# ----------------------------------------------------------------------
# Tool call parsing / routing
# ----------------------------------------------------------------------
def test_run_without_tools_returns_model_text():
    llm = _llm("一段没有工具调用的回答")
    agent = ResearchAgent(name="t", system_prompt="sys", llm=llm)
    assert agent.run("hello") == "一段没有工具调用的回答"


def test_run_executes_tool_and_feeds_result_back():
    tool = EchoTool()
    llm = _llm(
        '先记录一下 [TOOL_CALL:echo:{"value":"abc"}]',
        "工具说 echoed abc，所以最终答案是 42",
    )
    agent = ResearchAgent(
        name="t", system_prompt="sys", llm=llm, tools=_registry_with(tool)
    )

    assert agent.run("do it") == "工具说 echoed abc，所以最终答案是 42"
    assert tool.seen == [{"value": "abc"}]
    # the tool result must have been injected as a follow-up user turn
    assert "echoed abc" in str(llm.calls[1][-1])


def test_tool_loop_stops_at_iteration_limit():
    tool = EchoTool()
    # model never stops asking for the tool
    llm = _llm(*['[TOOL_CALL:echo:{"value":"x"}]'] * (MAX_TOOL_ITERATIONS + 5))
    agent = ResearchAgent(
        name="t", system_prompt="sys", llm=llm, tools=_registry_with(tool)
    )
    agent.run("go")

    assert len(tool.seen) == MAX_TOOL_ITERATIONS


def test_stream_run_streams_chunks_and_runs_tools():
    tool = EchoTool()
    llm = _llm(
        'ok [TOOL_CALL:echo:{"value":"streamed"}]',
        "最终总结文本",
    )
    agent = ResearchAgent(
        name="t", system_prompt="sys", llm=llm, tools=_registry_with(tool)
    )

    chunks = list(agent.stream_run("go"))

    # the regression that matters: HelloAgents' stream_run never executed tools,
    # so no note was ever persisted on the streaming path
    assert tool.seen == [{"value": "streamed"}]
    # chunks arrive incrementally, and the final turn's prose is the tail
    assert len(chunks) > 1
    assert "".join(chunks).endswith("最终总结文本")


def test_stream_run_without_tools_yields_model_text():
    llm = _llm("纯文本回答")
    agent = ResearchAgent(name="t", system_prompt="sys", llm=llm)
    assert "".join(agent.stream_run("go")) == "纯文本回答"


def test_runs_are_independent():
    llm = _llm("第一次", "第二次")
    agent = ResearchAgent(name="t", system_prompt="sys", llm=llm)

    assert agent.run("a") == "第一次"
    agent.clear_history()
    assert agent.run("b") == "第二次"
    # second call must not carry the first exchange
    assert len(llm.calls[1]) == 2  # system + current prompt


def test_unknown_tool_is_reported_not_raised():
    llm = _llm('[TOOL_CALL:nope:{"a":1}]', "done")
    agent = ResearchAgent(
        name="t", system_prompt="sys", llm=llm, tools=_registry_with(EchoTool())
    )
    assert agent.run("go") == "done"
    assert "未找到工具" in str(llm.calls[1][-1])


def test_tool_call_listener_payload_shape():
    """The listener contract ``ToolCallTracker.record`` depends on."""
    captured: list[dict[str, Any]] = []
    llm = _llm('[TOOL_CALL:echo:{"value":"v"}]', "done")
    agent = ResearchAgent(
        name="研究员",
        system_prompt="sys",
        llm=llm,
        tools=_registry_with(EchoTool()),
        tool_call_listener=captured.append,
    )
    agent.run("go")

    assert len(captured) == 1
    event = captured[0]
    assert event["agent_name"] == "研究员"
    assert event["tool_name"] == "echo"
    assert event["parsed_parameters"] == {"value": "v"}
    # the prefix is required: ToolCallTracker regexes "ID: ..." out of `result`
    assert event["result"].startswith("🔧 工具 echo 执行结果：")


def test_non_json_tool_arguments_fall_back_to_kv():
    tool = EchoTool()
    llm = _llm("[TOOL_CALL:echo:value=plain]", "done")
    agent = ResearchAgent(
        name="t", system_prompt="sys", llm=llm, tools=_registry_with(tool)
    )
    agent.run("go")
    assert tool.seen == [{"value": "plain"}]


def test_incomplete_tool_call_never_executes():
    tool = EchoTool()
    llm = _llm('[TOOL_CALL:echo:{"value":"partial"}')
    agent = ResearchAgent(name="t", system_prompt="s", llm=llm, tools=_registry_with(tool))
    agent.run("go")
    assert not tool.seen


def test_failing_tool_is_reported_not_raised():
    class BoomTool(AgentTool):
        name = "boom"
        description = "always fails"

        def run(self, parameters: dict[str, Any]) -> str:
            raise RuntimeError("kaboom")

    llm = _llm('[TOOL_CALL:boom:{}]', "done anyway")
    agent = ResearchAgent(
        name="t", system_prompt="sys", llm=llm, tools=_registry_with(BoomTool())
    )
    assert agent.run("go") == "done anyway"
    assert "kaboom" in str(llm.calls[1][-1])


# ----------------------------------------------------------------------
# NoteTool
# ----------------------------------------------------------------------
def test_note_create_read_update_roundtrip():
    with tempfile.TemporaryDirectory() as workspace:
        notes = NoteTool(workspace=workspace)

        created = notes.run(
            {
                "action": "create",
                "title": "任务 1: 背景",
                "note_type": "task_state",
                "tags": ["deep_research", "task_1"],
                "content": "初始内容",
            }
        )
        assert created.startswith("✅ 笔记创建成功")

        note_id = re.search(r"ID:\s*([^\n]+)", created).group(1).strip()
        assert note_id.startswith("note_")
        assert (Path(workspace) / f"{note_id}.md").exists()

        assert "初始内容" in notes.run({"action": "read", "note_id": note_id})

        updated = notes.run(
            {"action": "update", "note_id": note_id, "content": "追加后的内容"}
        )
        assert updated.startswith("✅ 笔记更新成功")

        reread = notes.run({"action": "read", "note_id": note_id})
        assert "追加后的内容" in reread
        assert "初始内容" not in reread


def test_note_failures_are_prefixed_and_do_not_raise():
    with tempfile.TemporaryDirectory() as workspace:
        notes = NoteTool(workspace=workspace)
        assert notes.run({"action": "read", "note_id": "nope"}).startswith("❌")
        assert notes.run({"action": "create", "title": "x"}).startswith("❌")
        assert notes.run({"action": "bogus"}).startswith("❌")


def test_note_ids_do_not_collide_within_one_second():
    with tempfile.TemporaryDirectory() as workspace:
        notes = NoteTool(workspace=workspace)
        ids = {
            re.search(
                r"ID:\s*([^\n]+)",
                notes.run({"action": "create", "title": f"t{i}", "content": "c"}),
            )
            .group(1)
            .strip()
            for i in range(5)
        }
        assert len(ids) == 5


def test_note_index_reload_sees_previous_notes():
    with tempfile.TemporaryDirectory() as workspace:
        NoteTool(workspace=workspace).run(
            {"action": "create", "title": "t", "content": "c"}
        )
        assert NoteTool(workspace=workspace).run({"action": "list"}).startswith("共 1 条")


def test_note_id_requires_a_portable_note_name():
    with tempfile.TemporaryDirectory() as workspace:
        notes = NoteTool(workspace=workspace)
        for action in ("read", "update", "delete"):
            result = notes.run({"action": action, "note_id": "invalid note name"})
            assert result.startswith("❌")


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/src")
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} runtime tests passed")
