# Deep Research Agent (LangGraph 版)

基于 **LangGraph** 构建的自动化深度研究智能体。输入一个研究主题，系统自动完成
**规划 → 多轮检索 → 逐任务总结 → 生成结构化研究报告** 全流程，并通过 SSE 实时
向前端推送任务进度、来源、工具调用记录和最终报告。

本项目是 HelloAgents 版 `helloagents-deepresearch/backend` 的 **框架迁移版**：把原来基于
HelloAgents 的 Agent/LLM/工具层整体换成 LangGraph + LangChain，`services/`、`eval/`、
前端契约（SSE 事件格式、笔记落盘格式）保持不变。两个版本可以用同一套基准并排做 A/B 对比。

---

## 1. 运行原理（三阶段 + 三 Agent）

```
用户输入研究主题
      │
      ▼
┌─────────────────────┐
│ ① 规划阶段  TODO Planner  │  把主题拆成 3~5 个待办任务（title/intent/query）
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│ ② 执行阶段  SearchTool + Task Summarizer ── 并发执行每个任务：
│   检索(duckduckgo/tavily/...) → 总结 → 用 NoteTool 写笔记到 notes/
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│ ③ 报告阶段  Report Writer     │  整合所有任务总结/来源，生成 Markdown 报告
└─────────────────────┘
      │
      ▼
最终报告（页面右侧实时展示）+ 报告写入 notes/ 目录
```

三个 Agent（研究规划专家 / 任务总结专家 / 报告撰写专家）都是 `ResearchAgent`，
每次 `note` 工具调用都会被记录并推送前端。

## 2. 目录结构

```
deepresearch-agent/
├── .env                      # 本地配置（密钥，已 gitignore）
├── pyproject.toml            # 依赖（uv 管理）
├── uv.lock                   # 锁定版本
├── src/
│   ├── main.py               # FastAPI 入口（/research、/research/stream、/healthz）
│   ├── config.py             # 配置加载（.env → 环境变量）
│   ├── agent.py              # DeepResearchAgent 核心协调器（装配层，无框架细节）
│   ├── models.py             # TodoItem / SummaryState 等数据模型
│   ├── prompts.py            # 三个 Agent 的系统提示词
│   ├── runtime/              # ★ 框架层：唯一依赖 LangGraph/LangChain 的地方
│   │   ├── llm.py            #   ResearchLLM —— ChatOpenAI 门面（invoke/stream）
│   │   ├── agent.py          #   ResearchAgent —— LangGraph StateGraph 工具循环
│   │   ├── tools.py          #   AgentTool / ToolRegistry / [TOOL_CALL:...] 解析
│   │   ├── note_tool.py      #   NoteTool —— 笔记读写（落盘格式与原版一致）
│   │   └── search.py         #   SearchTool —— tavily / duckduckgo / searxng 等后端
│   └── services/             # 业务逻辑：planner / summarizer / reporter / 检索 / 缓存 / 重排
├── tests/                    # 单测（无网络依赖，无 pytest）
└── eval/                     # LLM-as-Judge 评测框架（见 eval/README.md）
```

## 3. 框架层做了什么（迁移要点）

原来 `src/agent.py` 直接 `from hello_agents import HelloAgentsLLM, ToolAwareSimpleAgent`，
框架细节散落在装配代码里。现在所有框架依赖被收敛到 `src/runtime/`，其余代码只认
`ResearchLLM` / `ResearchAgent` / `AgentTool` 三个接口。

| 原 (HelloAgents 0.2.9) | 现 (LangGraph 1.x + LangChain 1.x) |
| --- | --- |
| `HelloAgentsLLM.think()` | `ResearchLLM.stream()` / `.invoke()`，内部 `ChatOpenAI` |
| `ToolAwareSimpleAgent` | `ResearchAgent`，显式 `StateGraph`（model ⇄ tools 循环） |
| `ToolRegistry.register_tool` | `ToolRegistry.register`（`AgentTool` 基类） |
| `NoteTool` / `SearchTool` | 同名重实现，落盘/返回格式逐字保留 |
| `src/patches.py`（monkeypatch 空 choices 块） | **已删除** —— 设 `stream_usage=False` 从根上避免 |

**保留不变**：`[TOOL_CALL:<name>:<JSON>]` 文本工具协议（提示词与前端都依赖它）、
SSE 事件字段、笔记 frontmatter 与 `ID: <note_id>` 返回格式、`eval/` 全部命令。

**顺带修掉的两个真实缺陷**（原版存在）：

1. **流式路径不落笔记**：原 `SimpleAgent.stream_run()` 只转发 token，**从不执行工具**，
   于是流式模式下模型发出的 `[TOOL_CALL:note:...]` 只被展示后丢弃，任务笔记从未写入。
   新的 `ResearchAgent.stream_run()` 跑完整工具循环（`tests/test_runtime_agent.py`
   有回归用例）。对前端的效果是：任务状态里终于会出现 `note_id`。
2. **`_to_messages` 崩溃**：迁移过程中发现 Agent 把 LangChain `BaseMessage` 对象传给了
   只认 dict 的转换函数，真实调用会 `AttributeError`。已改为两者都接受。

### 3.1 为什么不用 `create_react_agent` / `bind_tools`

现有提示词（`prompts.py`、`services/notes.py`、`services/reporter.py`）都是围绕
`[TOOL_CALL:...]` 文本协议写的，前端也按这个协议渲染工具调用日志。若改成原生
function calling，模型可能**两种形式都发**，导致同一次调用被执行两遍。因此这一轮
保留文本协议，只把执行引擎换成 LangGraph；原生 function calling 留作后续演进项。

## 4. 优化特性（P2 并行 + P3 检索增强 + P1 评测基线）

这些优化在迁移中**原样保留**（`services/` 未改动业务逻辑），配套 LLM-as-Judge
评测框架（`eval/`）用数据证明收益：

| 特性 | 做法 | 实测数据（4 主题基准） |
| --- | --- | --- |
| **任务级并行** | 非流式路径用 `ThreadPoolExecutor` 并发执行全部任务 | 受控探针（同一 39 条真实查询、无 LLM）：检索耗时 **761.2s → 301.6s（2.52× / -60%）** |
| **子查询并行** | 同一任务的 3 个扩展查询并发发出，而非逐个串行 | 4 主题实跑（topic-01~03、12 个任务）：检索关键路径 **574.5s → 381.1s（1.51×）**，before 侧自洽为 1.00×；指标见 `tasks[].search_wall_seconds` |
| **查询扩展** | 每任务 1 个 query 扩为 3 个互补子查询检索后合并 | 候选检索结果 **86 → 185（+115%）** |
| **相关性重排** | URL 去重后按词面重叠打分排序，只保留 top-k | top-6/任务，候选 185 → 保留 78；估计输入 token **-4.2%** |
| **语义缓存** | 归一化 query 精确/Jaccard 相似匹配，跨运行 JSON 持久化 | 同一负载冷→热缓存：Tavily 调用 **27 → 0（-100%）**，平均端到端 **1068s → 138s（-87%）** |
| **评测基线** | 4 个标准主题 + 五维评分自动打分 | 同一 judge 模型跨阶段打分 |

**测量纪律**：端到端耗时被单次 thinking-LLM 调用延迟主导，因此 before↔after 的 e2e
不作为并行化证据（并行化见 `parallel_probe.py` 受控探针）；after↔after_warm 经
`--replay` 重放相同任务与查询，是唯一严格可控的缓存对照。

**关于 `search_seconds` vs `search_wall_seconds`**：前者是每个子查询延迟的**求和**，
并行之后它不会变小（总工作量没变），所以它**不能**用来说明并行收益；后者是一条任务
检索扇出的**关键路径**，才是并行度真正影响的数字。两者之差就是并行度：比值越接近 1
说明扇出越满。

> 子查询并行只改「何时发出请求」，不改「发出哪些请求」——查询列表、合并顺序、
> 去重与重排输入都逐字节不变，因此它是纯延迟优化，不影响报告质量。`tests/test_pipeline_parallel.py`
> 里有专门的用例锁住这一点（乱序完成仍按 query 顺序合并）。

### 4.1 `.env` 优化开关

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `PARALLEL_TASKS` | `true` | 任务级并行（P2） |
| `MAX_PARALLEL_TASKS` | `4` | 并发任务数上限，同时是单任务子查询扇出的上限 |
| `QUERY_EXPANSION` | `true` | 查询扩展（P3） |
| `PARALLEL_SUBQUERIES` | `true` | 单任务内子查询并发发出（P2 补完） |
| `EXPANSION_QUERIES` | `3` | 每任务总查询数（含原 query） |
| `RERANK_TOP_K` | `6` | 重排保留条数（`0` 关闭重排） |
| `RERANK_MODE` | `lexical` | 词面打分重排（预留 `none`） |
| `SEMANTIC_CACHE` | `true` | 语义缓存（P3） |
| `CACHE_PATH` | `./search_cache.json` | 缓存持久化文件 |
| `CACHE_TTL_HOURS` | `48` | 缓存有效期 |

### 4.2 跑量化对比基准

```bash
uv run python -m eval.run_bench --phase before        # 全关，基线
uv run python -m eval.run_bench --phase after_nocache # 全开但**关掉缓存**
uv run python -m eval.run_bench --phase after         # 全开，冷缓存
uv run python -m eval.run_bench --phase after_warm --replay eval/results/after_*.json
uv run python -m eval.parallel_probe --replay eval/results/after_*.json
uv run python -m eval.compare --before "eval/results/before_*.json" \
    --after "eval/results/after_*.json" --after-warm "eval/results/after_warm_*.json" \
    --parallel-probe "47.0,11.4" --out eval/results/comparison.md
```

**不想把收益记在缓存头上时用 `--phase after_nocache`**：它与 `after` 唯一差别是把
`semantic_cache` 钉死为 `False`，所以 before↔after_nocache 的差距只来自并行、查询扩展
和重排三项，缓存贡献为零。`compare.py` 的 `--after-warm` 是可选的，不做缓存对照时省掉即可。

详见 [`eval/README.md`](eval/README.md)。

## 5. 环境要求

- Python ≥ 3.10（本项目已在 Python 3.13 上验证）
- [uv](https://docs.astral.sh/uv/)

```bash
uv sync      # 安装依赖（含 dev 组的 ruff）
```

## 6. 快速开始

### 第 1 步：配置 LLM

后端从 `.env` 读取配置（`config.py` 里已 `load_dotenv()`，改完重启即可）。
思考型模型生成大报告实测需 50s+，建议在 `.env` 设 `LLM_TIMEOUT=300`。

```bash
nano .env
#   LLM_PROVIDER  = custom
#   LLM_MODEL_ID  = 你的模型名（如 qwen-plus / deepseek-chat / gpt-4o-mini）
#   LLM_API_KEY   = 你的 API Key
#   LLM_BASE_URL  = 兼容 OpenAI 的地址（如 https://api.deepseek.com/v1）
```

| 服务方 | LLM_MODEL_ID 示例 | LLM_BASE_URL |
|---|---|---|
| 阿里云 DashScope | `qwen-plus` | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| DeepSeek | `deepseek-chat` | `https://api.deepseek.com/v1` |
| OpenAI | `gpt-4o-mini` | `https://api.openai.com/v1` |
| Moonshot | `moonshot-v1-8k` | `https://api.moonshot.cn/v1` |

搜索后端在大陆网络下 **DuckDuckGo 不可达**，推荐 **Tavily**（免费 key 每月约
1000 次）：填 `TAVILY_API_KEY` 并设 `SEARCH_API=tavily`。

### 第 2 步：启动后端

```bash
uv run python src/main.py
# 看到 "Uvicorn running on http://0.0.0.0:8000" 即成功
curl http://localhost:8000/healthz   # {"status":"ok"}
```

> 依赖已装好（`.venv` 已存在）；改了 `pyproject.toml` 再跑 `uv sync`。

### 第 3 步：启动前端

本仓库只含后端。配套前端在 HelloAgents 版仓库的 `frontend/` 目录下：

```bash
cd frontend
npm run dev    # Local: http://localhost:5174/
```

前端指向 `http://localhost:8000`，接口契约与本仓库完全一致，**无需改动**。

### 第 4 步：使用

浏览器打开 http://localhost:5174 ，输入研究主题，点击 **开始研究**。

## 7. API 说明

- `POST /research` —— 非流式研究，返回 `{report_markdown, todo_items}`
- `POST /research/stream` —— SSE 流式研究，前端使用
- `GET /healthz` —— 健康检查

研究笔记保存在 `notes/`（任务笔记 + `final_report`）。

## 8. 测试与静态检查

```bash
PYTHONPATH=src uv run python tests/test_runtime_agent.py    # 14 项：工具循环 / 流式 / 笔记
PYTHONPATH=src uv run python tests/test_cache.py            #  8 项
PYTHONPATH=src uv run python tests/test_rerank.py           #  5 项
PYTHONPATH=src uv run python tests/test_extract.py          #  5 项
PYTHONPATH=src uv run python tests/test_pipeline_parallel.py #  6 项：子查询并发 / 顺序 / 失败隔离
uv run ruff check src/runtime/                             # 框架层：零告警
```

单测全部离线（`test_runtime_agent.py` 用脚本化的 `BaseChatModel`，不联网、不需要 key）。

> **打包注意**：`pyproject.toml` 里 `[tool.setuptools] packages = ["src"]` 只映射顶层
> 名字 `src`，因此 `import config` / `import runtime` 需要 `src/` 在 `sys.path` 上。
> 现有的调用方都已满足：`eval/run_bench.py` 脚本内插入路径、`tests/*` 在 `__main__`
> 里插入路径。用 `PYTHONPATH=src` 是最省事的写法。

## 9. 已知问题 / 后续可做

- **流式文本含工具协议**：`stream_run` 原样转发模型文本，因此某一轮若发出
  `[TOOL_CALL:...]`，实时 SSE 里会看到这段协议文本。落盘/最终摘要不受影响
  （`services/summarizer.get_summary()` 会 `strip_tool_calls`）。这是原版就有的行为，
  迁移未改；如需抹掉，要在流式层加缓冲过滤。
- **原生 function calling**：见 §3.1。
- **`services/` 与 `main.py` 的历史问题**（CORS `*` + credentials、`run_stream`
  未遵守 `MAX_PARALLEL_TASKS`、`.env` 中若干键从未被读取等）本轮未动，待第二轮。

## 10. 常见问题

- **`LLM调用失败: Request timed out`**：`.env` 设 `LLM_TIMEOUT=300` 后重启。
- **`Error code: 403` / `AllocationQuota.FreeTierOnly`**：该模型免费额度用完，需在
  控制台开通付费；同一 key 下不同模型的额度是分开的。
- **任务报错 `list index out of range`**：原版 HelloAgents 的空 `choices` 块 bug。
  **本版已从根上消除**（`stream_usage=False`），不再需要 `patches.py`。
- **研究一直失败**：先 `curl http://localhost:8000/healthz`，再看后端终端日志。
- **搜索没结果**：大陆网络下 DuckDuckGo/Google 不可达，改用 `SEARCH_API=tavily`。
