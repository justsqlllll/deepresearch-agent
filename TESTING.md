# 测试与复验指南

2026-12-13 本地回归通过 214 项测试和 7 项子测试，Ruff 检查通过。量化结果见[四组线上消融](eval/results/ablation_20261213.md)、[首轮线上配对](eval/results/online_20261213.md)与[离线机制对照](eval/results/experiments_20261213.md)。以下离线命令可在 Windows 工作区直接运行。通过 uv 安装时，可将下方 Python 路径换为 `uv run --locked python`。

```powershell
.\.venv-win\Scripts\python.exe -m pytest -q
.\.venv-win\Scripts\python.exe -m ruff check src tests eval
.\.venv-win\Scripts\python.exe -m pytest -q tests/test_ablation.py tests/test_ablation_summary.py tests/test_summary_budget.py tests/test_grounded_report.py tests/test_numeric_boundaries.py
.\.venv-win\Scripts\python.exe -m pytest -q tests/test_citation_audit.py tests/test_evidence_probe.py tests/test_evidence_selection.py tests/test_sqlite_cache.py
.\.venv-win\Scripts\python.exe -m eval.coalescing_probe --runs 10
.\.venv-win\Scripts\python.exe -m eval.cache_probe --runs 6 --sizes 16 256
```

浏览器回放还会检查数字提示能否跳到正确陈述、再次提交时能否清空旧提示，以及导出文件与服务端 Markdown 是否逐字一致。进行真实研究后，以 [证据回放命令](eval/README.md#离线复验摘录与缓存) 对比同一份数据。

离线回归检查工程行为。在线验收检查模型能否按格式规划、补查和引用。配对实验用于比较性能、用量和质量。三类检查可以分开执行。

## 一、准备测试机

1. 执行 `git clone https://github.com/justsqlllll/deepresearch-agent.git`，然后 `cd deepresearch-agent`。也可以解压 GitHub 提供的源码 ZIP 并进入包含 `pyproject.toml` 和 `uv.lock` 的目录。
2. 准备 Python 3.10+ 和 uv，从项目根目录执行以下命令。首次安装需要访问软件包仓库，之后的离线回归不需要搜索和模型账号。

```bash
uv sync --locked
uv run --locked python --version
uv run --locked python -c "from deep_research_agent import DeepResearchAgent; print(DeepResearchAgent.__name__)"
uv run --locked python -m pytest -q
uv run --locked ruff check src tests eval
```

预期为打印 Python 版本和 `DeepResearchAgent`，pytest 全部通过，Ruff 输出 `All checks passed!`。pytest 会跳过本地 dotenv 加载，模型流由脚本化聊天模型提供，检索由测试替身提供。测试使用临时目录建立笔记与缓存。

2026-11-19 在 Windows、Python 3.12.14 和锁定依赖上完成了本地复验。111 项测试及 7 个子测试通过。Starlette TestClient 输出了一条 AnyIO 别名弃用提醒。另验证了 wheel 构建与安装，并用真实 Uvicorn 服务和本机模拟供应商跑通了下文的两个 HTTP 验收命令。每种模式均完成 3 个任务、6 次搜索，最终报告的引用及模型用量覆盖检查通过。真实模型与检索质量需执行下列在线步骤。

| 重点 | 定向运行 | 验收内容 |
| --- | --- | --- |
| 查询与缓存 | `uv run python -m pytest -q tests/test_rerank.py tests/test_cache.py tests/test_search_backend.py` | 中文相关性、URL 归一化、缓存过期、错误结果、同文件多进程写入 |
| 并发与多轮 | `uv run python -m pytest -q tests/test_pipeline_parallel.py tests/test_adaptive_research.py` | 跨任务检索上限、乱序完成后的顺序、缺口追问、重复查询和停止条件 |
| 工作流 | `uv run python -m pytest -q tests/test_research_workflow.py tests/test_runtime_agent.py` | 两种入口的任务终态、真实 LangGraph 工具循环、引用过滤、报告降级、笔记隔离 |
| HTTP 与 SSE | `uv run python -m pytest -q tests/test_http.py` | 输入校验、SSE 帧、错误终止、两端共享限流、断连释放名额 |
| 评估 | `uv run python -m pytest -q tests/test_eval.py` | 无效打分、同主题配对、失败分母、候选与缓存回放 |

如果某项失败，保留完整 pytest 输出和第一段异常堆栈，可用 `uv run python -m pytest -x -vv` 停在首个失败用例。仅出现 HTTP 测试卡在 Windows 的 `asyncio` 初始化时，检查测试环境是否允许进程建立本机回环连接。

## 二、在线接口验收

浏览器可直接打开首页，选择研究模式，提交主题后依次检查任务状态、检索轮次和来源。完成后点击一个正文引用，检查能否展开相同编号的原文摘录，然后下载 Markdown。停止或超时时应能查看本次已经返回的数据。

从 [.env.example](.env.example) 新建测试机自己的 `.env`。填写 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL_ID`，设置 `SEARCH_API=tavily` 和 `TAVILY_API_KEY`。使用本地模型时按示例调整提供方和模型名。先设 `SEMANTIC_CACHE=false`、`ADAPTIVE_RESEARCH=false`，保留 `ENABLE_NOTES=true` 以检查笔记。在线请求会使用实际的模型和检索额度。

在第一个终端启动服务。

```bash
uv run --locked python -m main
```

在第二个终端进入同一项目根目录。下列两个研究请求会各自生成任务清单，任务顺序、文本和分数可能不同。每次复测选择新的输出文件名。

```bash
uv run --locked python -c "import requests; print(requests.get('http://127.0.0.1:8000/healthz', timeout=5).json())"
uv run --locked python -m tests.live_smoke --mode sync --out qa-output/sync.json
uv run --locked python -m tests.live_smoke --mode stream --out qa-output/stream.jsonl
```

使用同一主题比较模式时，再传 `--research-mode brief`，为新结果另取文件名。记录每个模式的任务数、搜索调用、模型调用、总耗时、引用数与证据覆盖；速览会主动缩小研究范围。

已有成功的 SSE 记录时，可在装有 Node.js、Playwright 和 Chromium 的验收环境运行下面的浏览器回归。服务需已启动，脚本在浏览器中回放归档事件，随后模拟 HTTP 429，验证手机布局、导出、引用跳转及重试状态。第二个参数可指定服务地址，环境变量 `BROWSER_EXE` 可指定本机 Edge。

```bash
node tests/workspace_browser.cjs qa-output/stream.jsonl http://127.0.0.1:8000
```

固定任务的规划对照用 `python -m pytest -q tests/test_planned_queries.py`。期限与部分结果用 `python -m pytest -q -s tests/test_deadline_loopback.py tests/test_http.py`。其中真实回环 HTTP 用例让上游阻塞约 2 秒，在 250 ms 总时限到达时检查客户端收到的摘录、错误码以及仍在生效的并发限制。

| 检查 | 操作与预期 |
| --- | --- |
| 同步报告 | `sync.json` 包含任务终态、每项证据和最终报告。验收脚本要求每项任务完成、正文出现引用、参考来源编号与正文及证据表一致。 |
| 流式交付 | `stream.jsonl` 每行一个按接收顺序保存的事件。按 `task_id` 查看各自的来源、增量摘要及终态。最后两个事件为 `final_report` 和 `done`。 |
| 降级 | 如果脚本返回非零，先看 `planning_fallback`、`report_fallback`、`status` 与 `notices`。例如 `partial_report` 表示部分草稿缺节或含无效陈述，`no_evidence` 表示缺少可用来源。原始响应会保留以便定位。 |
| 笔记 | 两次请求应使用不同的 `notes/<运行目录>/`。打开任务的 `note_path` 和流中 `report_note` 的路径，核对对应任务与最终报告。 |
| 引用含义 | 任选两条具体断言，按 `T任务号-S来源号` 找到保存的 `excerpt` 和 URL。区分“原文直接支持”“有条件支持”“不支持”，记录原句和判断理由。 |

若要复现参数错误，在 `/docs` 向任一研究端点提交 `{"topic":"   "}`，预期 HTTP 422。可通过离线 HTTP 定向用例验证限流及断连，避免为制造超载而消耗真实额度。

## 三、验收证据驱动的追加检索

将测试配置改为 `ADAPTIVE_RESEARCH=true`、`MAX_WEB_RESEARCH_LOOPS=2` 和 `SEMANTIC_CACHE=false`，重启服务后执行以下命令。

```bash
uv run --locked python -m tests.live_smoke --mode stream --topic "城市污水回用于灌溉时，工艺选择、监测标准和季节性风险分别有哪些证据" --out qa-output/adaptive.jsonl
```

查看各任务的 `research_round` 事件与最终的 `research_rounds`、`stop_reason`。若有第二轮，应能看到上一轮留下的证据缺口和一条新查询；每项最多两轮，最终入选来源默认最多六条。若首轮资料已经足够，提前结束也是有效观察。离线的 `test_adaptive_research.py` 用固定响应覆盖实际进入下一轮、到达预算和拒绝重复查询的路径。

## 四、复核性能与质量指标

按照 [评测实验步骤](eval/README.md) 先跑单主题冒烟，再跑四主题基线、同计划无缓存优化、配对比较。质量分数、独立检索批次耗时和缓存冷热实验分别留档。

- **耗时。** 记录查询数、有效轮次、线程数、两侧批次墙钟耗时及失败数。研究端到端耗时另报，注明是否包含规划及模型生成。
- **质量。** 报告总主题数、成功数、两侧有效评分的配对数、judge 模型、五维分数及逐主题差值。只对配对样本讨论变化，同时列出未计分原因。
- **成本。** 在支持流式 usage 的模型端点上开启 `LLM_STREAM_USAGE=true` 后重启。同步结果的 `telemetry.llm_usage`、流式 `final_report.telemetry.llm_usage` 和评测原始记录会标出计量覆盖范围。只有 `complete=true` 才能将供应商返回的 token 视为本次全部研究调用的用量，judge 和搜索费用单独记录。可与供应商账单核对。字符数除以四仅供粗估。

## 五、回传结果

优先提供操作系统与 Python 版本、研究模型与 judge 标识、搜索后端、pytest 最后一行，以及 `qa-output/sync.json`、`qa-output/stream.jsonl`。如果需要复核配对指标，再带上 `eval/results/before_v2.json`、`after_v2.json`、`paired_v2.md`，以及已运行的探针或缓存结果。若有失败，附首个错误、对应主题和已保存的部分输出。共享前检查研究内容及路径，凭据只保存在测试机。
