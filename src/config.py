import os
from enum import Enum
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# 加载 backend 目录下的 .env 文件（若存在），使文档中的"编辑 .env 即可配置"生效
load_dotenv()


class SearchAPI(Enum):
    PERPLEXITY = "perplexity"
    TAVILY = "tavily"
    DUCKDUCKGO = "duckduckgo"
    SEARXNG = "searxng"
    ADVANCED = "advanced"


class Configuration(BaseModel):
    """Configuration options for the deep research assistant."""

    max_web_research_loops: int = Field(
        default=3,
        title="Research Depth",
        description="Number of research iterations to perform",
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
        description="Use tool calling instead of JSON mode for structured output",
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
        description="Execute independent research tasks concurrently in the non-streaming path",
    )
    max_parallel_tasks: int = Field(
        default=4,
        title="Max Parallel Tasks",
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
        description="Total number of queries (including the original) to issue per task",
    )
    rerank_top_k: int = Field(
        default=6,
        title="Rerank Top-K",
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
        description="Cache search results per normalized query across runs (JSON persisted)",
    )
    cache_path: str = Field(
        default="./search_cache.json",
        title="Search Cache Path",
        description="File where the search cache is persisted",
    )
    cache_ttl_hours: int = Field(
        default=48,
        title="Cache TTL Hours",
        description="Search cache entries expire after this many hours",
    )

    @classmethod
    def from_env(cls, overrides: Optional[dict[str, Any]] = None) -> "Configuration":
        """Create a configuration object using environment variables and overrides."""
        raw_values: dict[str, Any] = {}

        # Load values from environment variables based on field names
        for field_name in cls.model_fields.keys():
            env_key = field_name.upper()
            if env_key in os.environ:
                raw_values[field_name] = os.environ[env_key]

        # Additional mappings for explicit env names
        env_aliases = {
            "local_llm": os.getenv("LOCAL_LLM"),
            "llm_provider": os.getenv("LLM_PROVIDER"),
            "llm_api_key": os.getenv("LLM_API_KEY"),
            "llm_model_id": os.getenv("LLM_MODEL_ID"),
            "llm_base_url": os.getenv("LLM_BASE_URL"),
            "lmstudio_base_url": os.getenv("LMSTUDIO_BASE_URL"),
            "ollama_base_url": os.getenv("OLLAMA_BASE_URL"),
            "max_web_research_loops": os.getenv("MAX_WEB_RESEARCH_LOOPS"),
            "fetch_full_page": os.getenv("FETCH_FULL_PAGE"),
            "strip_thinking_tokens": os.getenv("STRIP_THINKING_TOKENS"),
            "use_tool_calling": os.getenv("USE_TOOL_CALLING"),
            "search_api": os.getenv("SEARCH_API"),
            "enable_notes": os.getenv("ENABLE_NOTES"),
            "notes_workspace": os.getenv("NOTES_WORKSPACE"),
            "parallel_tasks": os.getenv("PARALLEL_TASKS"),
            "max_parallel_tasks": os.getenv("MAX_PARALLEL_TASKS"),
            "query_expansion": os.getenv("QUERY_EXPANSION"),
            "parallel_subqueries": os.getenv("PARALLEL_SUBQUERIES"),
            "expansion_queries": os.getenv("EXPANSION_QUERIES"),
            "rerank_top_k": os.getenv("RERANK_TOP_K"),
            "rerank_mode": os.getenv("RERANK_MODE"),
            "semantic_cache": os.getenv("SEMANTIC_CACHE"),
            "cache_path": os.getenv("CACHE_PATH"),
            "cache_ttl_hours": os.getenv("CACHE_TTL_HOURS"),
        }

        for key, value in env_aliases.items():
            if value is not None:
                raw_values.setdefault(key, value)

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

