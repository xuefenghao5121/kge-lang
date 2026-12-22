---
title: "KGE-LANG"
description: "面向动态异构推理的 Ascend NPU 关系中心 Host 编排框架。"
---

# KGE-LANG

**面向动态异构推理的 Ascend NPU 关系中心 Host 编排框架。**

KGE-LANG 是一个 Host 侧关系规划与聚合执行框架，面向运行时结构为动态关系图的负载：MoE 专家、多塔组件、约束 Beam 搜索以及稀疏 KV 读取。它在 CPU 上并行规划关系，按 op/weight/shape 分组，并对每组提交一次聚合 ACLNN Launch，而不是为每条关系构造独立 executor。

::: callout info "优化边界"
KGE-LANG 优化的是 **Host 侧编排开销**——规划、打包、workspace 复用、调度与校验，不追求压缩 NPU 设备算子执行时间。同构 dense decode 由 cost model 明确回退到 batching 或静态图。
:::

## 从这里开始

### 使用 KGE-LANG

1. [快速上手](getting-started.md)——编译 C++ runner 并在真机 NPU 上运行 MoE 负载。
2. [核心概念](concepts.md)——关系、Host 规划、聚合执行、决策计划、KV 策略与正确性契约。
3. [Relation Exec](guides/relation-exec.md)——使用 serial/parallel/auto/decision 四种 planner。
4. [KV Runner](guides/kv-runner.md)——通过 ACLNN 内核与 prepared device binding 执行 shared/tiled/direct KV 计划。

### 理解内部实现

1. [架构总览](internals/architecture.md)——关系规划层与聚合执行层。
2. [关系规划层](internals/relation-planning.md)——分片、稳定专家选择与覆盖校验。
3. [关系级决策层](internals/decision-layer.md)——合并、权重共享、KV 并集、调度与契约。
4. [基准测试](benchmarks/results.md)——真机 Host pre-NPU 与端到端实测结果及方法论。

## 一条关系长什么样

一条关系把一次动态操作的 shape/描述符与数据映射组合在一起：

```text
Relation {
  kind/stage/op, weight/view, shape,
  reads/writes (token 或 KV 行),
  TopK/KV descriptor, 约束 Trie, reducer
}
```

规划器在 worker 线程中不调用 ACL、不做设备分配，只生成 `ExecutionPlan` 供执行层消费：

```text
关系批次
   │
   ├─ Host 并行规划 / 校验 / 分组 / 偏移 / 覆盖检查
   │
   ▼
ExecutionPlan(groups, members, reads, writes, expert, reducer, mapping)
   │
   ├─ 无 padding 连续打包到复用 workspace
   ├─ 每组一次聚合 ACLNN 提交（可选异步/双缓冲）
   └─ 按 write 索引回填输出
```

## 目前可执行能力

| 能力 | Host 规划 | 真机 NPU 执行 | 说明 |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | 支持 | 支持 | 真实 ACLNN `gate → up → SiLU-mul → down`；serial/parallel/auto/decision |
| 共享权重专家合并 | 支持 | 支持 | `relation_exec --planner decision`；`weight_groups.txt`；4→1 组 |
| KV `auto/shared/tiled/direct` | 支持 | 支持 | `kge_kv_runner`；`aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax` |
| KV union/tiled 反向映射 | 支持 | 支持 | 全量前向与反向映射校验 |
| MoE 计划缓存 + prepared workspace | 支持 | 支持 | `--plan-cache`、`--prepared`、LRU entries/bytes |
| KV 与 MoE 设备预绑定 | 支持 | 支持 | `BindingGuard` + 显式失效重建 |
| Dense 自动 serial/parallel 策略 | 支持 | 支持 | `CostModel` 与标定参数 |
| ResourcePlan / 内存预算 | 支持 | fail-closed | `--memory-budget-bytes` 超限拒绝 |
| 分布式 halo / paged offload | 规划中 | 不支持 | 仅 Host 设计方向 |
| Autograd / VJP | 不支持 | 不支持 | 预留双向 `MappingContract` |

## 为什么采用关系中心编排？

动态异构推理在 Host 侧往往有两类隐性成本：每个请求重复做 shape/tiling/簿记，以及设备提交次数和 padding buffer 膨胀。KGE-LANG 分别处理这两类成本：

- **并行规划而非逐关系设备提交**：worker 只处理 Host 元数据，避免逐关系 executor 造成 CANN/ATen Host 锁竞争。
- **聚合无 padding 执行**：相同 op/weight/shape 的关系连续打包，每组一次聚合执行并复用 buffer/workspace。
- **先做语义决策再执行**：决策层合并相同执行 key、识别权重共享、对稀疏 KV 取并集、检查 reducer 结合律/确定性并校验映射。
- **带回退保护优化**：计划缓存、prepared binding、运行时参考计划比较和内存预算都会显式失效或拒绝不安全复用。

## 实测速览

以下结果在 `Ascend910_9362` + CANN 9.2.0 真机验证；Host 与设备指标分开报告：

| 场景 | 关键 Host 侧结果 |
|---|---|
| 真实 MoE，111 关系 | Host plan 2.50→0.38ms（6.55×）；Host span ~0.56ms vs grouped ~2.68ms |
| MoE 1M 长序列，2048 关系 | Host span 93.94→8.08ms（11.6×）；同 exact-packed device wait ~125.6ms |
| MoE 1M×4 batch 异步，8192 关系 | Host span 1499→114–121ms；p50 吞吐 2.58M→7.76–7.93M tok/s |
| 多塔 1M×4 batch | Host span 1123→84.6ms（13.3×）；e2e ~2.4× |
| 约束 Beam（真实 OneRec SID Trie，256 分支） | Host span 790→53.6ms（14.7×）；e2e 13.5×；logits max error 0 |
| 关系级决策（16384 / 65536 关系） | 16384 W1→W4 399.3→250.4µs（修复后 1.30×）；65536 W8 1653.5→663.0µs（2.49×） |
| 计划缓存（1M 长负载） | plan 4.943→0.0006ms；host_span 5.344→0.409ms |
| MoE prepared binding | 1M `host_pre_npu_ms` 963.7→940.7ms；1024 组负载 2.226→1.959ms（约 12%） |
| KV prepared binding | direct 策略 e2e 22.47→8.71ms（2.58×）；tiled 6.21→5.39ms |

完整表格见[实测结果](benchmarks/results.md)，测量边界见[方法论与协议](benchmarks/methodology.md)。

## 这个站点包含什么

本站使用 [docmd](https://docmd.io) 编译，除静态页面外还生成离线搜索、`llms.txt` / `llms-full.txt`、OKF 知识包以及可被本地 MCP 使用的文档缓存。完整设计文档、验证报告与代码位于 [GitHub 仓库](https://github.com/xuefenghao5121/kge-lang)。
