# 研究 Agent 实验与复验

从项目根目录运行以下命令。实验在同一份代码上切换配置；若目标是评价两次代码提交，请分别留存版本、原始结果与运行环境，另作分析。项目根目录的测试文档覆盖安装、接口与 SSE 验收。

## 1. 准备环境

在具备 Python 与 uv 的测试机执行 `uv sync --locked`。根据根目录 `.env.example` 新建本地 `.env`，设置实际可用的 LLM 兼容端点、研究模型和检索供应商。用 Tavily 时设置 `SEARCH_API=tavily` 和自己的 `TAVILY_API_KEY`。将 `JUDGE_MODEL_ID` 固定为该 LLM 端点支持的模型标识；省略时沿用研究模型，实际标识会写入 JSON。四组实验共用同一份配置与代码，关闭笔记以免历史笔记影响后续阶段。

先跑离线检查，再按预算选择在线实验。以下命令在 PowerShell 和 Bash 中通用，各输出路径应使用新的文件名。

```text
uv run python -m unittest -v tests.test_eval
uv run python -m eval.run_bench --help
uv run python -m eval.compare --help
```

离线回归验证异常判定、评审格式、分母、查询重放及探针计时资格。后续命令会消费真实搜索和模型额度。可先做单主题冒烟：

```text
uv run python -m eval.run_bench --phase after_nocache --topics 1 --out eval/results/smoke_v2.json
```

打开 JSON，确认 `research_status=ok`、`planning_fallback=false`、`report_fallback=null`，每个任务有检索语句、带 ID/URL/摘录的 `sources`，`judge.scores` 有五项 1–5 的整数，`judge.rationale` 有五项非空理由。人工抽查报告里两三处具体事实，将引用 ID 和断言与对应摘录对照。分数表示模型在提供材料范围内的判断。

## 2. 固定任务规划，对比无缓存检索配置

本基准在全部阶段显式设置 `adaptive_research=false`、`max_web_research_loops=1`，记录单轮内查询扩展、并发与重排的效果。评估按证据缺口追加检索时，在独立的 API 验收中启用 `ADAPTIVE_RESEARCH=true` 并设定 2 或 3 轮上限，分别检查同步响应的任务记录和 SSE 的轮次事件。具体操作见根目录测试文档。

```text
uv run python -m eval.run_bench --phase before --out eval/results/before_v2.json
uv run python -m eval.run_bench --phase after_nocache --plan-from eval/results/before_v2.json --out eval/results/after_v2.json
uv run python -m eval.compare --before eval/results/before_v2.json --after eval/results/after_v2.json --out eval/results/paired_v2.md
```

| 阶段 | 任务并发 / 子查询并发 | 查询扩展 | 词面重排 | 缓存 |
| --- | --- | --- | --- | --- |
| before | 关闭 / 关闭 | 每任务 1 条原查询 | 关闭（仍按 URL 去重） | 关闭 |
| after_nocache | 开启 / 开启 | 每任务目标 3 条，扩展失败可降级 | 每任务最多 6 条 | 关闭 |
| after | 开启 / 开启 | 同上 | 同上 | 从空缓存开始 |
| after_warm | 开启 / 开启 | 重放 after 的实际查询 | 同上 | 复用对应冷启动的缓存 |

`--plan-from` 复用任务 ID、标题、研究意图和原查询，每组仍执行各自的检索策略。这样可以观察同一任务清单的候选数、保留数和报告评分。两种配置同时改变多项因素，分差只能描述这组配置的合并效果。before 的端到端耗时包含规划，当前 after_nocache 命令跳过规划。需要连规划也纳入考察时，另开输出路径，省略 `--plan-from` 并注明两侧模型可能生成不同的任务数。

`topics.json` 包含 4 个主题。每个阶段逐主题原子落盘。只要出现降级、研究失败或 judge 异常，命令就返回非零退出码；检查已保存记录的 `research_status`、`status_reason` 和 `judge_error`。单任务规划兜底、报告降级、部分任务缺证据、子查询派发失败或实际扩展条数不足均会影响研究完成状态。降级和失败都保留在分母明细中，计时仅聚合两侧都成功的主题。若 before 中部分主题无可重放计划，先保留完整原始记录，再用 `--topics` 选取双方共有的成功主题继续实验，例如 `--topics 1-2,4`；对比表会显示其余 ID 的状态。相同原因适用于热缓存重放。

比较器核对研究模型、端点指纹、代码摘要和搜索后端，评分还要求 judge 模型、端点指纹、量表版本一致且两侧分数完整。结果显示配对主题数、逐主题入选状态及五维绝对分差。仅有四个主题时，先报告样本量与每个主题的分数；若要估计稳定收益，应扩充预先选定的主题并在不同时间重复配对。每次都保留全部结果，包括失败样本。

**Token 口径。** 对比表显示各侧“供应商返回用量的调用数 / 研究模型总调用数”。两侧入表主题的每次研究模型调用都成功，且都返回完整输入、输出 token 时，表中才汇总实际用量。任一侧有缺失时，两栏实际值均标为“缺失”，可分别查看覆盖率和原始 JSON 的 `metrics.llm_usage`。规划、查询扩展、总结、报告及工具循环中的模型调用按当轮实际发生情况计入。重放跳过的阶段没有对应调用。评审使用独立客户端，judge token 和搜索费用需另行核算。

研究角色在同步入口内部也使用流式模型响应。供应商支持返回流式用量时，可以在两阶段运行前均配置 `LLM_STREAM_USAGE=true`。该选项默认关闭。计数以应用发起的模型调用为单位，SDK 内部重试不会拆分计数。保留的字符估计行仅覆盖总结和报告的部分输入输出，最终扣费以供应商账单为准。

## 3. 只重评已有报告

```text
uv run python -m eval.run_bench --rejudge eval/results/before_v2.json --out eval/results/before_j2.json
uv run python -m eval.run_bench --rejudge eval/results/after_v2.json --out eval/results/after_j2.json
uv run python -m eval.compare --before eval/results/before_j2.json --after eval/results/after_j2.json --out eval/results/paired_j2.md
```

同一 judge 读取保存的报告、来源 ID、URL 和网页摘录。总摘录预算为 18,000 字符，均摊到所有来源，每条最多取前 800 字符。此次重评只调用 judge。若 judge 连续返回不合格的 JSON，保留研究记录并写入 `judge_error`；缺分不折算成 0 分或 1 分。若需先降低成本，生成研究记录时可加 `--skip-judge`。

## 4. 独立测量检索批次并发

```text
uv run python -m eval.parallel_probe --replay eval/results/after_v2.json --workers 4 --runs 2 --out eval/results/probe_v2.json
uv run python -m eval.compare --before eval/results/before_v2.json --after eval/results/after_v2.json --parallel-probe eval/results/probe_v2.json --out eval/results/paired_with_probe_v2.md
```

探针提取成功主题的实际查询、按首次出现顺序去重，单线程和多线程分别对同一清单直接调用搜索。轮次交替串行/并行的先后顺序，不调用 LLM 或本地检索缓存。若查询数为 Q，重复 R 轮，将派发 2 × Q × R 次搜索。使用固定后端（如 tavily）；使用会动态选后端的配置会影响归因。

查看 `rounds` 中各批次的 `wall_seconds`、失败查询序号、后端和结果数量。如果每个查询在每次测量中都返回了候选且后端一致，才输出成对加速比的中位数。缺结果、异常或后端变化将保留原始批次并返回非零。该探针衡量同一查询清单的批次墙钟时间；任务并发和端到端报告生成时间需要单独设计实验。

### 共享在途查询的独立测量

并发任务恰好发出相同查询时，检索管道会共享仍在进行的请求。可以用以下离线对照，独立测量该行为造成的派发次数与批次耗时变化。

```text
uv run python -m eval.coalescing_probe --runs 5
```

两组都关闭缓存、使用 4 个检索槽，4 个同时启动的任务各检索 2 条公共查询和 1 条专属查询。模拟后端为每次派发增加 100 毫秒等待；每对交替执行两种顺序，核对所有任务最终的有序证据相同，输出每轮实际派发数与墙钟时间。真实主题中的收益取决于相同查询是否同时在途。运行记录中的 `search.coalesced` 表示共享请求次数，`cache_hits` 表示持久缓存命中，`skipped` 表示取消后未派发的逻辑查询。

## 5. 冷缓存与热缓存

```text
uv run python -m eval.run_bench --phase after --plan-from eval/results/before_v2.json --out eval/results/cold_v2.json
uv run python -m eval.run_bench --phase after_warm --replay eval/results/cold_v2.json --out eval/results/warm_v2.json
uv run python -m eval.compare --before eval/results/before_v2.json --after eval/results/cold_v2.json --after-warm eval/results/warm_v2.json --out eval/results/cache_v2.md
```

冷启动默认使用输出文件旁的 `cold_v2.cache.json`，保持原样直到热启动完成，并在缓存 TTL 内运行。热启动核对缓存文件摘要，按照冷启动的实际任务和所有子查询依次交给同样的检索流程。也可两次都传同一个 `--cache-file`。比较 `metrics.search.real_calls`、`cache_hits` 与命中率。冷启动过程中同一查询仍可能命中本轮早先的结果，热启动也可能受 TTL 或不可缓存结果影响。热启动跳过规划与查询扩展，端到端耗时还包含总结和报告模型耗时。

## 6. 核对历史简历数字

2026-09-10 的比较报告和探针文本保存在 `eval/results`。公开仓库分发归档摘要；逐主题原始 JSON 属于本地评测产物。以下数值来自归档摘要。

| 旧说法 | 原记录的测量口径 |
| --- | --- |
| 平均检索耗时下降 60% | 39 条查询的独立批次探针，串行与 4 线程各两轮取最好值，761.193 秒与 301.607 秒，批次耗时下降 60.4%。旧探针未要求每条查询成功并记录成功数。 |
| 综合均分 4.20 → 4.45 | 4 个主题的旧量表结果，优化组第 4 个主题发生单任务兜底。旧分析中剔除该主题后为 3 对，均分 4.33 → 4.53。两阶段的其余任务规划也不完全相同。 |
| 引用、忠实度各提高 0.5 分 | 四主题总体分差为各 +0.50；三对样本的引用和忠实度分差分别为 +0.67 和 +0.33。旧评审只看到来源概览。 |
| 没有引入额外 token | 原统计按字符数 / 4 估算总结和报告的部分输入输出，未覆盖规划、LLM 查询扩展、工具回合和评审。需以供应商返回的全链路 usage、计费记录及检索调用成本核实。 |

返回复验结果时，附上 `before_v2.json`、`after_v2.json`、`paired_v2.md`，若做了并发或缓存实验再附相应 JSON。保留运行日期、Python 版本、模型标识、搜索后端和原始错误类别。配置中的密钥无需提供。
