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

## Host 与 E2E 报告

- 证明 Host 优化时优先展示 Host pre-NPU/span 差值。
- 展示 E2E 时需同时给出设备/搬运背景并说明重叠效应。
- 异步重叠同时报告 Host span 与吞吐，并注明 buffer 数/stream 策略。
- 不应把静态图 Host submit 时间等同于动态关系规划成本；GE 基线一般不含动态规划且需图加载。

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
