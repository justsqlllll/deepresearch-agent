# 评测框架（LLM-as-Judge 基准）

量化"优化前后"差异的测量装置。同一份代码通过 `Configuration` 开关跑两种模式，
保证 A/B 公平：**before** 全部关闭，**after** 全部开启。

## 完整流程（约 4 主题 × 3 次运行）

```bash
cd backend
# 0) 重要：所有阶段用同一个 judge 模型打分才公平（可和主研究模型不同）
export JUDGE_MODEL_ID=qwen3.8-flash     # 可选，不设则用主模型当 judge

# 1) 优化前基线（关闭并行/扩展/重排/缓存）
uv run python -m eval.run_bench --phase before

# 2) 优化后（全部开启，冷缓存）
uv run python -m eval.run_bench --phase after

# 3) 优化后二次运行：确定性重放 after 的任务清单 + 扩展查询（缓存已热 → 隔离缓存收益）
uv run python -m eval.run_bench --phase after_warm \
    --replay eval/results/after_XXX.json

# 3b) 受控并行化探针（排除 LLM 延迟噪声，同批查询串行 vs 4 线程）
uv run python -m eval.parallel_probe --replay eval/results/after_XXX.json

# 4) 生成对比报告 + 简历 bullet
uv run python -m eval.compare \
    --before "eval/results/before_*.json" \
    --after "eval/results/after_*.json" \
    --after-warm "eval/results/after_warm_*.json" \
    --parallel-probe "761.2,301.6" \
    --out eval/results/comparison.md
```

常用参数：`--topics 1-2`（子集）、`--max-topics N`、`--skip-judge`（省钱，只跑研究）、
`--cache-clear`（清空共享缓存，before 前务必清）。

**何时用 `--replay`**：after_warm 若重新规划，LLM 每次生成的任务/扩展查询都不同，跨运行缓存
命中率≈0，无法隔离缓存收益。用 `--replay after_XXX.json` 会把 after 的**任务清单与扩展查询逐条
重放**（跳过规划/扩展），使冷/热缓存对比落在**同一检索负载**上——这才是干净的缓存基准。

**模型兜底链**：DashScope 免费额度按模型独立（耗尽时报 403 `AllocationQuota.FreeTierOnly`）。
`run_bench` 启动会探测当前模型，中途遇 403 自动沿链切换：
`LLM_MODEL_ID → qwen3.7-flash-2026-07-15 → qwen3.8-flash`（用 `LLM_MODEL_FALLBACK_CHAIN` 覆盖）。
judge 打分失败不会丢掉研究报告，之后可用 `--rejudge` 补齐。

**中途换 judge 模型**：研究部分是昂贵开销、判分只是轻量重算，不必重新跑研究——
用 `uv run python -m eval.run_bench --rejudge eval/results/before_X.json` 即可用
当前 JUDGE_MODEL_ID 重打分（产出 `before_X_rejudged.json`）。

## 测量口径与已知混淆

- **端到端耗时被单次 LLM 调用延迟主导**（thinking 模型单条调用可在 2.8~25 分钟间波动），
  before↔after 的 e2e 对比**不**作为并行化证据；并行化请用 `parallel_probe.py` 的受控探针。
- before 阶段使用 qwen3.7-flash，after/after_warm 因配额耗尽切到 qwen3.7-flash-2026-07-15
  （同 key、同系列快照）；judge 全程 qwen3.8-flash。跨阶段质量对比含有该模型差异，报告需注明。
- after↔after_warm（replay）是唯一严格可控的对照：完全相同的研究负载，仅缓存冷热不同。

## 目录

- `topics.json` — 基准主题集（易/中/难/长尾）
- `run_bench.py` — 跑一个阶段（支持 `--replay`/`--rejudge`/模型兜底链）并落盘 JSON
- `judge.py` — 五维打分器
- `parallel_probe.py` — 串行 vs 并行检索延迟的受控探针（无 LLM）
- `compare.py` — 聚合对比，输出 Markdown + 简历 bullet
- `results/` — 输出目录（JSON 与对比报告）

## 指标口径

| 指标 | 含义 |
| --- | --- |
| 端到端耗时 | `run()` 全程 wall-clock（plan + 任务 + 报告） |
| 真实搜索调用 | 实际打到 Tavily 的次数（缓存命中不计） |
| 缓存命中率 | `命中 / (真实 + 命中)` |
| 估计输入/输出 token | 按 `字符数 / 4` 估算，仅用于**相对**对比 |
| 重排前后结果数 | 扩展合并去重后 vs 相关性截断后 |
| 检索关键路径 | `tasks[].search_wall_seconds`：一条任务检索扇出的 wall-clock |
| 五维评分(1-5) | LLM-as-Judge：覆盖度 / 忠实度 / 引用 / 结构 / 深度，temperature=0 |

> `search_seconds` 是各子查询延迟的**求和**，并行后不变，**不能**用来说明并行收益；
> 能说明的是 `search_wall_seconds`（关键路径）。两者之比即实际并行度，越接近 1 越满。
> 例：4 主题实跑中 after 的 12 个任务 wall 合计 381.1s、sum 合计 574.5s → **1.51×**，
> 同批 before 任务恒为 1.00×（单 query 串行，自洽性检验）。
>
> ⚠️ 失败的子查询不计入 `search_seconds`（其耗时仍进 wall），所以 `sum/wall` 是
> 实际并行度的**下界**；个别任务会因此出现 wall > sum（如 wall=93.8 / sum=55.2）。

## before 到底关了什么

| 开关 | before | after |
| --- | --- | --- |
| `parallel_tasks` | 关（串行） | 开 |
| `parallel_subqueries` | 关（子查询逐个发） | 开（并发扇出） |
| `query_expansion` | 关（单 query） | 开（3 个） |
| `rerank_top_k` | 0（不重排） | 6 |
| `semantic_cache` | 关 | 开（JSON 持久化） |

## 三个 after 变体怎么选

| 阶段 | 差异 | 用途 |
| --- | --- | --- |
| `after_nocache` | `semantic_cache=False`，其余全开 | **只验证检索优化**（并行+扩展+重排），收益不会被缓存冒领 |
| `after` | 全开，冷缓存 | 含缓存的完整 after |
| `after_warm` | 同 after + `--replay`，热缓存 | 唯一严格可控的缓存对照 |

`compare.py --after-warm` 可选；只做 before↔after_nocache 时省掉即可。
`--before/--after/--after-warm` 都接受 glob，注意同目录有多个 JSON 时会取
最新匹配的一个。

## 成本估算（量级，实际随网络波动）

LLM 调用：每主题 ≈ 规划 1 + 扩展 1 + 总结 N + 报告 1 + judge 1；
搜索：每主题优化前 N 次、优化后 ≤ 3N 次但可命中缓存。
4 主题 × 2 阶段约 150~250 次 API 调用、20~40 分钟。

## 目录

- `topics.json` — 基准主题集（易/中/难/长尾）
- `run_bench.py` — 跑一个阶段并落盘 JSON
- `compare.py` — 聚合对比，输出 Markdown + 简历 bullet
- `judge.py` — 五维打分器
- `results/` — 输出目录（JSON 与对比报告）