# Deep Research Agent

打开工作台，输入研究主题，即可按任务查看查询、来源和阶段总结。报告中的引用可直接打开对应的网页摘录，最终报告支持导出 Markdown。工作台、FastAPI 接口和 SSE 事件流由同一进程提供。

项目沿用 HelloAgents 深度研究后端的角色设计与文本工具协议。当前实现使用 LangGraph、LangChain 和兼容 OpenAI 的模型端点。

主要变更和实测数据见[更新日志](CHANGELOG.md)。

## 运行一次研究

使用 Python 3.10+ 和 uv，在项目根目录执行。首次复制配置后，填入模型端点、模型名和搜索凭据。在 Windows 上可用 `Copy-Item .env.example .env`，在 Linux 或 macOS 上可用 `cp .env.example .env`。已有本地配置时直接编辑。

```bash
uv sync --locked
uv run --locked python -m main
```

如果这份 Windows 工作区已配置 `.venv-win`，在项目根目录打开 PowerShell，直接使用该环境启动服务。服务在当前终端运行，按 `Ctrl+C` 停止。

```powershell
.\.venv-win\Scripts\python.exe -m main
```

默认在 [本机工作台](http://127.0.0.1:8000/) 提交研究。通过 API 调用时可在 `/docs` 打开 `POST /research`，发送如下请求。完整验收流程见 [测试与复验指南](TESTING.md)。

```json
{"topic": "城市污水回用的主要处理工艺与监测指标", "search_api": "tavily"}
```

| 模式 | 适合的问题 | 执行方式 |
| --- | --- | --- |
| 标准研究（`standard`） | 多角度比较、需要梳理证据缺口的研究 | 规划多个子任务、并行搜索、逐任务总结、综合写作 |
| 快速概览（`brief`） | 窄问题、需要先判断是否值得深挖的主题 | 围绕原题执行一轮检索，最多 2 条查询和 4 份证据，将摘录直接交给报告模型 |

两种 HTTP 入口均可在 JSON 中传入 `"research_mode":"brief"`。请求省略此字段时使用服务配置，默认 `standard`。

也可以通过已安装的 Python 包调用相同的工作流。

```python
from deep_research_agent import DeepResearchAgent

result = DeepResearchAgent().run("城市污水回用的主要处理工艺与监测指标")
print(result.report_markdown)
for task in result.todo_items:
    print(task.title, task.status, [source["id"] for source in task.sources])
```

## 执行路径

1. **研究规划。** 规划角色按主题生成目标为 3–5 项的任务清单。代码验证标题、意图和查询，过滤空值及重复查询，最多接收五项。无有效任务时，以原主题执行基础检索并记录 `planning_fallback`。
2. **并发检索。** 协调器通过线程池调度任务。首轮将原查询扩展为最多三条，按输入顺序合并结果，规范化 URL 去重，以中英文词面相关性排序，默认每任务保留六条。独立任务共享本次运行的搜索并发配额。Tavily 可返回提取的正文，DuckDuckGo 和 SearXNG 使用索引摘要。
3. **按缺口追问。** 默认执行一轮扩展检索。开启 `ADAPTIVE_RESEARCH` 后，模型根据已有证据判断是否需要补充资料，每个追加轮次只发一条新查询。系统限制每个任务的总轮数，最后合并各轮候选并重排。任务记录和 SSE 事件可用于检查追加查询与提前停止的原因。
4. **总结与引用。** 每条入选来源保存标题、URL、文本摘录和任务内编号，如 `T2-S3`。任务总结与报告撰写角色使用这些材料，均没有可执行工具。报告角色输出“陈述 + 来源编号”，程序校验编号、渲染四个正文小节及参考来源。缺资料、总结失败及写作降级会体现在任务状态、报告或降级字段中。
5. **工具与笔记。** LangGraph 的 `model → tools → model` 条件边执行规划角色的工具调用，每次调用独立维护对话状态，最多回到工具节点三轮。启用笔记时，协调器将任务与最终报告写入本次运行专属目录，SSE 按实际调用发出 `tool_call`。

正文引用编号可以追溯到本次检索时保存的摘录。判断一个来源能否支持具体论断，需要再对照摘录或原文。

## HTTP 接口

| 入口 | 可观察结果 |
| --- | --- |
| `GET /` | 研究工作台，支持流式进度、停止当前请求、引用溯源和报告导出 |
| `GET /healthz` | 进程存活时返回 `{"status":"ok"}` |
| `POST /research` | 返回 `report_markdown`、`todo_items`、`telemetry`、`planning_fallback` 和 `report_fallback` |
| `POST /research/stream` | 每条 SSE 消息的 `data` 是一个 JSON 对象。可用浏览器 `fetch` 或流式 HTTP 客户端读取 POST 响应 |

典型事件为 `status`、`todo_list`、`task_status`、`sources`、`task_summary_chunk`、`final_report`、`done`。开启对应功能时还会收到研究轮次、笔记及工具事件。客户端用 `task_id` 或 `stream_token` 归并交错的任务事件。连接空闲时服务会发送 SSE 注释心跳。连接中断时取消未开始的任务，在途供应商调用可能持续到返回或超时。

主题去除首尾空白后须为 1–2000 字符。两个研究端点共享进程内运行名额，满额返回 HTTP 429 及 `Retry-After`。已建立的流发生运行级错误时，以 `error` 事件终止。某项任务失败时仍可收到其他任务的成果，应同时查看每项 `status` 和降级字段。

达到研究总时限时，同步接口返回 HTTP 504，已建立的 SSE 返回终止事件 `error`。两种响应均包含 `code`、`detail` 和 `partial`，可从中恢复已收到的任务状态、证据与可用报告。服务在仍占用资源的上游调用退出后释放并发名额；页面上的“停止研究”会关闭当前连接。

## 主要配置

模型配置、搜索凭据和本机地址示例见 [.env.example](.env.example)。配置从当前工作目录的 `.env` 读取，同名进程环境变量优先。直接构造 `Configuration(...)` 可在 Python 中显式传参。

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `MAX_CONCURRENT_RUNS` | 4 | 每个服务进程同时接纳的研究请求上限 |
| `RESEARCH_TIMEOUT_SECONDS` | 600 | HTTP 研究请求总时限（秒），覆盖规划、检索、总结及成文 |
| `PARALLEL_TASKS` / `PARALLEL_SUBQUERIES` | true / true | 分别控制跨任务和首轮多查询并行 |
| `MAX_PARALLEL_TASKS` | 4 | 每次研究的任务线程上限、检索调度的同时在途上限 |
| `QUERY_EXPANSION` / `EXPANSION_QUERIES` | true / 3 | 启用首轮查询扩展，以及含原查询的目标条数 |
| `RERANK_MODE` / `RERANK_TOP_K` | lexical / 6 | 词面重排及截断，K 为 0 时仅去重 |
| `ADAPTIVE_RESEARCH` / `MAX_WEB_RESEARCH_LOOPS` | false / 3 | 是否追问证据缺口，以及含首轮在内的轮数上限（1–3） |
| `SEMANTIC_CACHE` / `CACHE_TTL_HOURS` | true / 48 | 开关沿用旧名称。运行时按规范化查询、搜索后端、正文模式精确命中，JSON 缓存通过文件锁和原子替换持久化 |
| `ENABLE_NOTES` / `NOTES_WORKSPACE` | true / ./notes | 保存每次运行的任务与报告笔记 |
| `LLM_STREAM_USAGE` | false | 兼容端点可请求流式用量。遥测记录供应商返回的 token 数及有计量的调用数，包含规划、扩展、研究、报告的模型调用 |

## 搜索与推理优化

- **合并规划与查询扩展。** 规划器随每个任务返回首轮查询。验证条数、长度和去重结果后直接执行，旧格式或不完整的计划自动走逐任务扩展。固定 4 个任务、每项 3 条相同查询的离线对照中，模型调用从 10 次降为 6 次，两组调用检索器的查询及顺序一致。[回归用例](tests/test_planned_queries.py)
- **合并在途查询。** 同一次运行内，相同后端、检索模式、轮次及规范化查询可以共享正在执行的请求。独立记录实际搜索调用、缓存命中、在途合并及取消跳过。4 个并发任务各含 2 条公共查询和 1 条独有查询，在关闭缓存、模拟每次检索等待 100 ms 的五轮配对测试中，每轮上游派发从 12 次降至 6 次，批次耗时中位数从 303.1 ms 降至 202.6 ms。收益随重复率变化。[探针及复验口径](eval/README.md)
- **减少流式更新开销。** 每个任务的首段摘要立即推送。连续到达的小块文本按累计字符数或到达时间合并，结束时补发尾段；来源、任务状态和终止事件独立传输。模型调用延迟及网络抖动应分别测量。

2026-11-30 在 Windows 本机使用 DeepSeek 和 Tavily 对同一个 Python venv 问题各运行一次，两次搜索缓存命中均为 0。标准研究完成 5 项任务，耗时 204.391 秒，发起 15 次搜索和 8 次模型调用，保留 30 条来源记录；快速概览完成 1 项任务，耗时 14.813 秒，发起 2 次搜索和 1 次模型调用，保留 4 条来源记录。两份报告均通过引用编号验收。这个样本展示模式之间的速度与范围取舍，跨主题平均延迟和质量分数需要独立的配对评测。

## 评测与历史数据

运行 `uv run --locked python -m pytest -q` 执行离线回归。在线实验支持固定规划、冷热缓存回放、独立搜索并发探针，以及对同一批报告重新评分。五维评审读取报告及来源摘录，比较器列出有效配对样本、降级与失败记录。实验配置和结果判读见 [评测说明](eval/README.md)。

仓库保留了 2026 年 9 月的旧测试摘要。39 条查询的历史探针记录了串行 761.193 秒、四线程 301.607 秒；四主题评审记录过 4.20 与 4.45 分，其中优化组有一个主题发生了规划兜底。新版已有单主题在线实测；跨主题延迟、费用及质量仍需配对评测。[原始探针文本](eval/results/probe_20260910_194926.txt) · [历史比较报告](eval/results/comparison.md)
