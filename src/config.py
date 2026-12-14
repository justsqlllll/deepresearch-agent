"""Runtime configuration shared by the HTTP service and benchmark CLI."""

import os
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

ResearchMode = Literal["standard", "brief"]


class SearchAPI(Enum):
    """Supported search backends."""

    PERPLEXITY = "perplexity"
    TAVILY = "tavily"
    DUCKDUCKGO = "duckduckgo"
    SEARXNG = "searxng"
    ADVANCED = "advanced"


class Configuration(BaseModel):
    """Configuration options for the deep research assistant."""

    model_config = ConfigDict(hide_input_in_errors=True)

    research_mode: ResearchMode = "standard"
    report_evidence_mode: Literal["focused", "prefix"] = "focused"
    compact_summary: bool = True
    summary_table_headers: bool = True
    protect_writer_numbers: bool = True
    grounded_report: bool = False

    cors_origins: str = "http://localhost:5173,http://localhost:5174,http://localhost:3000"
    max_concurrent_runs: int = Field(default=4, ge=1, le=64)
    research_timeout_seconds: float = Field(default=600, gt=0, le=7200)
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "info"

    adaptive_research: bool = False
    llm_stream_usage: bool = False
    max_web_research_loops: int = Field(
        default=3,
        title="Research Depth",
        ge=1, le=3,
        description="Maximum retrieval rounds per task when adaptive research is enabled",
    )
    local_llm: str = Field(
        default="llama3.2",
        title="Local Model Name",
        description="Name of the locally hosted LLM (Ollama/LMStudio)",
    )
    llm_provider: str = Field(
        default="ollama",
        title="LLM Provider",
        description="Provider identifier (ollama, lmstudio, or custom)",
    )
    search_api: SearchAPI = Field(
        default=SearchAPI.DUCKDUCKGO,
        title="Search API",
        description="Web search API to use",
    )
    enable_notes: bool = Field(
        default=True,
        title="Enable Notes",
        description="Whether to store task progress in NoteTool",
    )
    notes_workspace: str = Field(
        default="./notes",
        title="Notes Workspace",
        description="Directory for NoteTool to persist task notes",
    )
    fetch_full_page: bool = Field(
        default=True,
        title="Fetch Full Page",
        description="Include the full page content in the search results",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        title="Ollama Base URL",
        description="Base URL for Ollama API (without /v1 suffix)",
    )
    lmstudio_base_url: str = Field(
        default="http://localhost:1234/v1",
        title="LMStudio Base URL",
        description="Base URL for LMStudio OpenAI-compatible API",
    )
    strip_thinking_tokens: bool = Field(
        default=True,
        title="Strip Thinking Tokens",
        description="Whether to strip <think> tokens from model responses",
    )
    use_tool_calling: bool = Field(
        default=False,
        title="Use Tool Calling",
        description="Legacy setting; agents use the bounded text-tool protocol",
    )
    llm_api_key: Optional[str] = Field(
        default=None,
        title="LLM API Key",
        description="Optional API key when using custom OpenAI-compatible services",
    )
    llm_base_url: Optional[str] = Field(
        default=None,
        title="LLM Base URL",
        description="Optional base URL when using custom OpenAI-compatible services",
    )
    llm_model_id: Optional[str] = Field(
        default=None,
        title="LLM Model ID",
        description="Optional model identifier for custom OpenAI-compatible services",
    )
    # ------------------------------------------------------------------
    # Performance / retrieval enhancements (P2: parallelism, P3: retrieval)
    # ------------------------------------------------------------------
    parallel_tasks: bool = Field(
        default=True,
        title="Parallel Task Execution",
        description="Execute independent research tasks concurrently",
    )
    max_parallel_tasks: int = Field(
        default=4,
        title="Max Parallel Tasks",
        ge=1, le=32,
        description="Upper bound on the number of concurrently executed research tasks",
    )
    query_expansion: bool = Field(
        default=True,
        title="Query Expansion",
        description="Expand each task query into multiple complementary sub-queries before searching",
    )
    parallel_subqueries: bool = Field(
        default=True,
        title="Parallel Sub-queries",
        description=(
            "Issue one task's expanded sub-queries concurrently instead of "
            "serially; bounded by max_parallel_tasks"
        ),
    )
    expansion_queries: int = Field(
        default=3,
        title="Expansion Query Count",
        ge=1, le=10,
        description="Total number of queries (including the original) to issue per task",
    )
    rerank_top_k: int = Field(
        default=6,
        title="Rerank Top-K",
        ge=0,
        description="Number of top results kept after relevance reranking (0 disables reranking)",
    )
    rerank_mode: str = Field(
        default="lexical",
        title="Rerank Mode",
        description="Reranking implementation: lexical (word-overlap scoring) or none",
    )
    semantic_cache: bool = Field(
        default=True,
        title="Semantic Cache",
        description="Cache search results per normalized query across runs",
    )
    cache_path: str = Field(
        default="./search_cache.json",
        title="Search Cache Path",
        description="Use .sqlite, .sqlite3 or .db for SQLite, otherwise JSON",
    )
    cache_ttl_hours: int = Field(
        default=48,
        title="Cache TTL Hours",
        ge=0,
        description="Search cache entries expire after this many hours",
    )

    @classmethod
    def from_env(cls, overrides: Optional[dict[str, Any]] = None) -> "Configuration":
        """Create a configuration object using environment variables and overrides."""
        if os.getenv("PYTHON_DOTENV_DISABLED", "").lower() not in {"1", "true", "yes"}:
            load_dotenv(Path.cwd() / ".env", override=False)
        raw_values: dict[str, Any] = {}

        # Load values from environment variables based on field names
        for field_name in cls.model_fields.keys():
            env_key = field_name.upper()
            if env_key in os.environ:
                raw_values[field_name] = os.environ[env_key]

        if overrides:
            for key, value in overrides.items():
                if value is not None:
                    raw_values[key] = value

        return cls(**raw_values)

    def sanitized_ollama_url(self) -> str:
        """Ensure Ollama base URL includes the /v1 suffix required by OpenAI clients."""
        base = self.ollama_base_url.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return base

    def resolved_model(self) -> Optional[str]:
        """Best-effort resolution of the model identifier to use."""
        return self.llm_model_id or self.local_llm
