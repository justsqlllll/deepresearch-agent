# 研究 Agent 实验与复验

## 离线复验摘录与缓存

安装项目后，下列探针在本地运行，无需搜索和模型凭据。最新数据及本机归档的完整复验命令见[机制对照实验](results/experiments_20261213.md)。

```bash
uv run python -m eval.evidence_probe qa-output/sync.json qa-output/stream.jsonl --out qa-output/replay.csv
uv run python -m eval.cache_probe --runs 6 --sizes 16 256 --out qa-output/cache.csv
uv run python -m eval.coalescing_probe --runs 10
```

- `evidence_probe` 接收下文 v2 评测 JSON 或 `tests.live_smoke` 保存的标准模式 JSON、JSONL 文件。请用实际归档路径。重复报告、降级、已记录的检索失败、缺失来源与不完整任务会阻止本次比较。只复验脚本逻辑时可直接运行 `python -m pytest -q tests/test_evidence_probe.py`。
- 每行正文中，同一数字在多个引用里命中只计一次。分母 `eligible` 是所引完整快照中能匹配的数字与版本号。分子 `prefix_hits` 和 `focused_hits` 分别表示截取开头、按引用选段后仍能匹配的数量。`gained` 和 `lost` 分别记录新增和丢失的匹配。汇总时分阶段分别累加分子和分母。
- 写作阶段只以任务总结为选段线索，完成的报告只用作离线比对目标。评审阶段使用报告正文作为线索。两阶段的预算和输入不同。该指标可以排查摘录截断，无法判定语义、事实、单位或因果关系。
- `cache_probe` 用临时副本配对比较 JSON 和 SQLite。每种规模分别测新实例初读、同实例复读及更新已有的 12 个键，更新后重开文件校验全部键。测试不清空项目已有缓存。

## 在线实验

### 固定来源的 2×2 消融

[本轮完整结果](results/ablation_20261213.md)采用 4 个独立的 Codex 评审会话，每个会话匿名评估同一主题的 4 份报告。DeepSeek 只完成 5 份评分，两套评分分开保留。消融入口显式关闭实验后增加的表头和数字保护，原配对入口固定使用历史的长摘要，避免新默认值影响历史复现。

用 [4 份既有规划](plans/20261213.json)测量摘要压缩与写作核对的独立作用。第一条命令检查主题、模型端点摘要、规划文件 SHA-256 和检索设置，在新目录保存设计与规划。第二条才会使用真实模型和 Tavily 额度。第三条在离线环境中校验各阶段并导出数据。

```bash
uv run python -m eval.ablation --source eval/plans/20261213.json --out qa-output/new-ablation --workers 4 --check
uv run python -m eval.ablation --source eval/plans/20261213.json --out qa-output/new-ablation --workers 4
uv run python -m eval.ablation_summary qa-output/new-ablation --csv qa-output/new-ablation.csv
```

也可以用 `--source qa-output/online-paired-20261213` 指定原始配对目录。沿用规划时不重新调用规划模型。计划内每任务的三条查询均会实际检索。每题的 4 份报告共用同一份新检索快照。每种摘要只生成一次，再分别交给两种写作策略。四组的先后顺序在主题间轮换，评审使用相反顺序。全部写作结束后再逐份评审，评审仅收主题、完整留存摘录和 Markdown 报告。

| 组名 | 压缩摘要 | 写作时核对来源、数字和结论 |
| --- | --- | --- |
| `control` | 关 | 关 |
| `compact` | 开 | 关 |
| `grounded` | 关 | 开 |
| `both` | 开 | 开 |

- 四组均沿用旧版并行三查询、词面 Top-6 和引用选段，关闭缓存、笔记、自适应补查。保持相同模型和评审输入策略。完成一轮预计 60 次搜索派发、40 次任务总结、16 次写作、16 次评审。异常重试可能增加实际请求。
- `fixed_seconds` 累加检索、并发总结和写作阶段各自的实测墙钟时间。`stage_seconds` 再加原规划耗时。各阶段有明确分界，和应用中交错执行检索及总结的端到端时间分开报告。`tokens` 包含原规划、该组摘要与写作。实际新增用量请看 `actual`，其中不计原规划，共享阶段只计一次。
- 汇总器按同题计算单项变化与组合变化。主效应是另一开关分别关闭和开启时的两个差值的平均。交互项为 `both − compact − grounded + control`，用于说明两者同时使用时的实际增量与单项增量之和有何差异。
- 跳过原规划失败、检索缺失或模型用量不全的机制会造成选择偏差，脚本遇到这类数据会报错。对有实际交付的 `partial_report` 按原文评审。主结果保留全部交付，另列仅含四组均完整的主题。使用相同参数、代码和目录再次运行会重用已完成的检查点。未成功落盘的调用可能需要重新计费。

#### 只补评审或使用独立盲评

如果所有报告均已保存，且希望在服务恢复后串行补齐同一模型的评审，运行 `python -m eval.resume_ablation qa-output/new-ablation`。该命令使用真实模型额度，先验证模型、端点、评审规则、规划与检查点，再跳过已完成的报告评分。遇到供应商错误立即停止。

独立评审时可运行 `python -m eval.blind_review qa-output/new-ablation --out qa-output/new-blind`。只把对应编号子目录交给评审，保留父目录的 `key.json`。每个子目录需另存 `reviews.json`，以 A–D 为键，每个值均含 `scores` 与 `rationale` 两个五维对象。评分规则见该子目录的 `rubric.txt`。运行 `python -m eval.ablation_summary qa-output/new-ablation --blind qa-output/new-blind` 时会逐份验证来源、报告及量表，四组全部使用独立评审结果，供应商实际用量仍单列。省略 `--blind` 时只接受完整的原模型评审。

### 一次规划，双组实测

需要比较端到端耗时、实际用量和五维评分时，优先使用配对入口。先按下方准备环境。第一条命令会消耗实际模型与 Tavily 额度，第二条命令只读取本地文件。每次新实验选择新的目录和 CSV 路径。

```bash
uv run python -m eval.online_pair --out qa-output/my-online-pair --workers 4
uv run python -m eval.online_summary qa-output/my-online-pair --csv qa-output/my-paired-results.csv
```

- 从 `topics.json` 取主题，可用 `--topics 1-2` 缩小范围。每题在线规划一次，固定任务 ID、标题、研究意图与主查询。规划器一并生成扩展查询。每个主题的两组依次执行，奇数位先跑基线，偶数位先跑优化。不同主题的并发上限由 `--workers` 指定，默认 1，最多 4。
- 基线使用串行单查询、URL 去重和固定开头摘录。优化组使用四线程任务与子查询并发、每任务三查询、词面 Top-6 和按引用选段。两组均关闭持久搜索缓存、笔记及追加检索，保留公共的有效证据过滤和引用校验。这是一次组合策略对照，无法把分差归给其中一项。
- `*.plan.json` 保存规划及其实际耗时和用量。`*.before.json` 与 `*.after.json` 内的 `e2e_seconds` 是固定计划执行到交付报告的实测时间，`seconds_with_plan` 将该时间与本题一次规划的测量值相加。为避免和原始记录混淆，汇总 CSV 分别命名为 `run_seconds` 与 `e2e_seconds`。统计整场实际用量时，每个主题的规划只计一次。
- 全部研究结束后，以相同量表、完整已保存摘录和独立会话逐份评分。评审不接收组名和耗时。省略 `JUDGE_MODEL_ID` 时沿用研究模型。评审的耗时和用量独立记录。比较两组时分别检查任务与查询一致性、研究成功、用量完整和五维评分有效性，缺测不折算为零。
- 规划和每份报告完成后即落盘。相同代码与参数在同目录重跑时复用已有规划和研究记录，只补缺失的阶段或未成功的评审。已有降级报告会保留。若要完全重新测量，请使用新目录。正常完成的四主题实验最多 80 条逻辑搜索，评审使用完整快照，需要支持长上下文的模型。

如果部分草稿因格式或来源 ID 校验失败而删去陈述，普通评审会跳过标为 `partial_report` 的报告，并以非零退出码提醒检查原始文件。仅在全部子任务都已完成且有实际报告时，可按相同评审设置单独评价这类交付。第一条命令会消耗评审模型额度，保留原始状态，在同目录另存绑定原始文件摘要的 `*.review.json`。第二条命令离线统计含这类报告的配对结果。

```bash
uv run python -m eval.online_pair --out qa-output/my-online-pair --review-partials
uv run python -m eval.online_summary qa-output/my-online-pair --include-partial
```

默认汇总只纳入两侧均完整的配对，任何主题缺失用量、评分或有效配对时都会返回非零。CSV 保留所有记录及原始状态。总用量按实际调用统计，按组对比只用相同分母。查看 [2026-12-13 线上实验](results/online_20261213.md) 和 [逐题指标](results/online_20261213.csv)。

### 分阶段实验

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

同一 judge 读取保存的报告、来源 ID、URL 和网页摘录。首次评测和重评都能传入 `--judge-evidence`。两侧必须使用相同的策略和量表版本。重评只调用 judge，无法重新生成报告或修正写作时遗漏的信息。

| 选项 | 提供给评审模型的原文 | 用途 |
| --- | --- | --- |
| `focused`（默认） | 按各来源被引用的陈述选择片段，每条上限为 800 与 18,000 除以来源数向下取整的较小值 | 检查长摘录中分散的论据 |
| `prefix` | 相同字符预算，固定截取开头 | 复验旧评审输入 |
| `full` | 全部已保存摘录，通常每条不超过 2,400 字符 | 复核争议项，需确认模型上下文长度及用量预算 |

若 judge 连续返回不合格的 JSON，保留研究记录并写入 `judge_error`。缺分不折算成 0 分或 1 分。若需先降低成本，生成研究记录时可加 `--skip-judge`。比较表中的正文数字匹配数始终依据所引完整快照计算，独立于 judge 的选段策略。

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

## 6. 核对历史评测数据

2026-09-10 的比较报告和探针文本保存在 `eval/results`。公开仓库分发归档摘要；逐主题原始 JSON 属于本地评测产物。以下数值来自归档摘要。

| 旧说法 | 原记录的测量口径 |
| --- | --- |
| 平均检索耗时下降 60% | 39 条查询的独立批次探针，串行与 4 线程各两轮取最好值，761.193 秒与 301.607 秒，批次耗时下降 60.4%。旧探针未要求每条查询成功并记录成功数。 |
| 综合均分 4.20 → 4.45 | 4 个主题的旧量表结果，优化组第 4 个主题发生单任务兜底。旧分析中剔除该主题后为 3 对，均分 4.33 → 4.53。两阶段的其余任务规划也不完全相同。 |
| 引用、忠实度各提高 0.5 分 | 四主题总体分差为各 +0.50；三对样本的引用和忠实度分差分别为 +0.67 和 +0.33。旧评审只看到来源概览。 |
| 没有引入额外 token | 原统计按字符数 / 4 估算总结和报告的部分输入输出，未覆盖规划、LLM 查询扩展、工具回合和评审。需以供应商返回的全链路 usage、计费记录及检索调用成本核实。 |

返回复验结果时，附上 `before_v2.json`、`after_v2.json`、`paired_v2.md`，若做了并发或缓存实验再附相应 JSON。保留运行日期、Python 版本、模型标识、搜索后端和原始错误类别。配置中的密钥无需提供。
