"""Agent runtime built on LangGraph + LangChain.

This package replaces the ``hello_agents`` dependency. It is the only place in
the project that knows about the agent framework; ``services/`` and ``eval/``
talk to it through the small facades exported here.

* :class:`ResearchLLM` — ``ChatOpenAI`` wrapper (replaces ``HelloAgentsLLM``)
* :class:`ResearchAgent` — LangGraph ``StateGraph`` agent with a tool loop
  (replaces ``ToolAwareSimpleAgent``)
* :class:`ToolRegistry` / :class:`AgentTool` — tool registration
* :class:`NoteTool` — markdown note storage (replaces the builtin ``NoteTool``)
* :class:`SearchTool` — multi-backend web search (replaces the builtin ``SearchTool``)
"""

from runtime.agent import ResearchAgent
from runtime.llm import ResearchLLM
from runtime.note_tool import NoteTool
from runtime.search import SearchTool
from runtime.tools import AgentTool, ToolCall, ToolRegistry

__all__ = [
    "AgentTool",
    "NoteTool",
    "ResearchAgent",
    "ResearchLLM",
    "SearchTool",
    "ToolCall",
    "ToolRegistry",
]
