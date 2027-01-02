---
title: "方法论与协议"
description: "KGE-LANG 如何定义计时边界、正确性校验与可复现基准比较。"
---

# 方法论与协议

KGE-LANG 将 Host 编排成本与设备执行分开，并把正确性校验纳入基准协议。

## 一般用户 before/after 协议

主结果回答的是：**同一个场景下，普通用户在使用 KGE-LANG 前后实际快多少？**

- **Before**：普通 PyTorch + torch_npu 用户代码（Python 路由/分组/循环下发），与 after 使用相同权重/输入/路由/Trie/KV、dtype 和设备，完成相同语义工作；
- **After**：对应的 KGE-LANG runner（`relation_exec`、`kge_kv_runner` 或 `kge_beam_runner`）；
- 双端都对同一参考做全量输出校验，并如实记录实现方式；
- 不把自家 `grouped_packed` / `bucketed_padded` runner 或静态 CANN GE 图当主 before 基线，只放消融/参考附录；
- 分别报告 **Host 提交/CPU 工作** 与 **E2E**；E2E 包含双方各自的数据搬运与同步边界。明确说明 Host 口径（KGE 为 `plan + pack + launch`，baseline 为 Python enqueue）以及不计入 Host 的部分（H2D/D2H 计入 E2E）；
- `prepare_ms` 是一次性准备成本，与稳态指标分开报告；
- 原始数据与复现：`scripts/bench_before_after_npu.py`、`data/before_after_user_baselines/`、`reports/before_after_user_baseline_validation.md`。

## 计时边界

### Host pre-NPU

```text
plan_ms_total = select_ms + decision_ms + group_plan_ms（及相关规划）
pack_ms       = Host 行打包与回填簿记
host_pre_npu_ms = plan_ms_total + pack_ms
host_span_ms  = 完整 Host 编排窗口（规划 + 打包/分发）
```

缓存查询与准备成本单独报告：

- `plan_cache_lookup_ms`、`plan_cache_*` 计数器；
- `prepared_mode`、`prepare_ms`；
- `binding_*` guard/重建计数。

### 设备与搬运

```text
h2d_ms, launch_ms_total, sync_wait_ms, d2h_ms, e2e_ms
```

这些指标不是 Host planner 的优化目标，不应单独用来宣称 Host 改进。

## 正确性协议

- **全量 token/行校验**：`validation_ok == validation_total`。
- **Checksum**：基线/优化及重复迭代间保持一致。
- **计划等价**：`--reference-check=off|sampled|full` 构建独立串行参考计划，比较 groups、members、offsets、reads/writes、weights 与 KV inverse；不一致 fail-closed。
- **CPU 单元测试**：规划映射/损坏、决策合并/权重/KV/调度/故障注入、并行等价与计划缓存。
- **Sanitizer**：真机验证前在 CPU 测试上运行 ASan/UBSan（以及早前 TSan 检查）。

## 真机环境

- 硬件：`Ascend910_9362`，NPU 6，2 chip，每 chip 20 AICore@1650MHz，64GB HBM；CANN 9.2.0；编译架构 `dav-2201`。
- 负载由 `scripts/` 基于真实模型元数据/权重/路由/Trie/描述符生成。
- 每个 runner 按 repeat/iteration 输出 JSON；报告按各自说明汇总 p50/p95 或代表稳态值。
- 除非特别说明，稳态指标排除 warmup（如 `prepare_ms` 为一次性准备成本）。

## 策略比较协议

- 对比策略使用同一输入、路由、chunk、row limit 与线程池。
- 对采样噪声敏感的比较采用配对运行（同一迭代索引），报告 median 与置信区间。
- `--row-limit 0` 与有界 limit 作为不同场景；同时改变形状与 limit 会混淆归因。
- `auto` 门槛须按目标主机标定；未标定主机回退串行。
- JSON 记录 `planner_reason`、workers/tasks、relations/groups 与所有阶段计时。

## 编排收益归因协议

OpenFold GE 编排（OF-GE-Orch）使用三层归因，把策略收益、编排决策/等价性与 KGE Host 成本分开，避免把物理分组收益或 Host 成本写成 KGE 端到端加速（完整实验见[OpenFold GE 编排收益实验](../scenarios/openfold-ge-orchestration.md)与[报告](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)）：

| 层 | 比较 | 指标 | 归因边界 |
|---|---|---|---|
| ① 策略收益 | `ge_naive_individual` vs `ge_manual_<strategy>` | `strategy_gain = steady[naive] / steady[manual_<s>]` | 人工/物理分组即可获得，**不可归因 KGE** |
| ② 编排收益 | `kge_ge_manual_<s>` vs `ge_manual_<s>`；`kge_ge_auto` vs 当轮最优 direct manual | `same_strategy_parity = steady[direct] / steady[lowered]`；`decision_regret_ms = steady[auto] − min_s steady[direct_s]` | 可归因自动决策、合法性/指纹保证与 lowering 等价；**不声称 steady 加速** |
| ③ KGE 净 Host 成本 | `kge_ge_manual_<s>` vs `ge_manual_<s>` | `kge_host_extra_ms = host_prepare[kge] − host_prepare[direct]`（`disjoint_top_level_v2`） | 可归因 planner/plan_load/lowering/构图/Session 真实成本；需剥离 import/Session 销毁伪影 |
| ④ 自动决策成本 | `kge_ge_auto` vs `kge_ge_manual_<selected>` | `auto_plan_delta_ms = plan_ms[auto] − plan_ms[manual]`（含 `planner_ms`、`planner_cold_plan_ms`） | 可归因 CostModel 选择成本 |
| ⑤ 复用/overlap | 阶段二 | plan/graph/session cache 与异步 overlap | 未实现/未验证前不声明 |

- **ABBA 配对**：同一模块、同一 lengths、同一 `--warmup/--iters` 的 direct 与 lowered 变体相邻执行；每轮交替正序/逆序（如 round 1/4/5 forward、round 2/3 reverse），以抵消漂移。
- **round median 与低置信**：每轮先取 cell 的 `steady_median_ms_sum`，跨轮报告 `median/min/max/n`；`n<5` 或 `n_samples<20` 标注 `low_confidence=true`，不添加数据中不存在的 p 值/置信区间，不把 round-median p95 当作逐迭代样本，不把单轮/少轮差异当结论。
- **decision regret**：自动策略相对当轮最优人工 direct 的 `steady` 差值；接近 0 只表示在该轮噪声内选到最优，负值只表示该轮 auto 略快，不证明稳健加速。
- **缺失/超时**：任一侧为 `null` → 比值 `null` 并计入 `missing_pairs`；`timeout`、`rc≠0`、label gate 或 ledger gate 失败 → cell `status≠ok`、`ratio=null`、`failed_cells+1`、`summary.ok=false`；不插值、不剔除后当成功。
- **Host 与 steady 分离**：`host_prepare_ms` 只加互不嵌套的顶层顺序窗口（KGE：`planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`；direct：`graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`）；嵌套字段（`plan_ms`、`plan_batches_ms`、`lowering_ms`、`lowering_body_ms`、`descriptor_validate_ms`、`internal_load_plan_ms`、`internal_plan_batches_ms`、`ge_es_import_ms`、`session_teardown_ms_sum`、`adapter_e2e_ms`）不重复求和；Host prepare、cold、H2D/D2H、validation 不得与 steady 相加声称端到端加速。
- **import/Session 生命周期伪影**：惰性 `ge.es` import 必须从构图窗口剥离并单列 `ge_es_import_ms`；旧 `Session`（含 out/dev/stream）销毁必须出窗并单列 `session_teardown_ms_sum`；两条路径窗口语义对齐后再比较 `kge_host_extra_ms`。旧 T5 `kge_host_extra_ms` 在 O1a `disjoint_top_level_v2` 修正前不作为归因依据。

## Host 与 E2E 报告

- 证明 Host 优化时优先展示 Host pre-NPU/span 差值。
- 展示 E2E 时需同时给出设备/搬运背景并说明重叠效应。
- 异步重叠同时报告 Host span 与吞吐，并注明 buffer 数/stream 策略。
- 不应把静态图 Host submit 时间等同于动态关系规划成本；GE 基线一般不含动态规划且需图加载。
- OpenFold GE/编排报告必须剥离 import/Session 生命周期伪影：`ge_es_import_ms` 与 `session_teardown_ms_sum` 单列，不混入 `graph_construct_ms_sum`/`graph_build_ms_sum` 或 `kge_host_extra_ms`；`graph_build_ms_sum` 是 `Session(...)` 创建 + `add_graph`（含 GE runtime graph registration，不是纯 Python/CPU 时间）。

## 复现实验结果

参考命令见[快速上手](../getting-started.md)与 [Relation Exec](../guides/relation-exec.md)。完整报告：

- `reports/consolidated_results.md`
- `reports/relation_execution_npu_validation.md`
- `reports/relation_decision_validation.md`
- `reports/planner_agg_validation.md`
- `reports/moe_long_sequence_1m_validation.md`
- `reports/async_overlap_validation.md`
- `reports/multitower_async_validation.md`
- `reports/constrained_beam_relation_validation.md`
- `reports/final_supplement_validation.md`
- `reports/ge_baseline_validation.md`
