---
title: "核心概念"
description: "理解关系、Host 规划、聚合执行、决策计划、KV 策略与正确性契约。"
---

# 核心概念

KGE-LANG 的核心思想不多，但每个概念都强调显式与可验证。

## 1. 关系（Relation）

**关系**是批次中的一次动态操作：MoE 专家组、KV gather/reduce 项、多塔投影或约束 Beam 打分项。描述符包含：

- 操作 kind、stage、op、weight/view 身份与 shape；
- 读/写行索引（token 或 KV 行）；
- TopK/KV 描述符、偏移与可选约束 Trie；
- reducer 契约与依赖信息。

关系是**规划与等价校验**的单位，而不是设备提交的单位。

## 2. 两层执行模型

KGE-LANG 将**规划**与**聚合执行**分离：

```text
第一层：关系规划（CPU 并行）
  描述符校验 / InferShape / Tiling / MemPlan / 分组 / 打包偏移
  worker 不调用 ACL，不做设备分配
        │
        ▼
  ExecutionPlan / DecisionPlan / MappingContract
        │
第二层：聚合执行
  无 padding 打包到复用 buffer
  每组提交一次聚合 ACLNN 内核序列
  按 write 位置回填结果
```

这种拆分在 Ascend 上很重要：逐关系 executor/stream 会造成 CANN Host 锁竞争与提交爆炸。并行 Host 规划消除竞争，聚合执行降低 launch 数量与 buffer 抖动。

## 3. 关系级决策计划

`relation_exec --planner decision` 在物理执行前构建 `DecisionPlan`：

- **合并**相同 `(kind, stage, op, weight/view/shape)` 的关系为一个物理组；
- **识别权重共享**，共享同一权重快照的专家合并；
- **KV 策略选择**：根据重叠度、reducer 性质与内存预算选择 `auto/shared/tiled/direct`；
- **依赖调度**：在保持按读写语义确定性的前提下调度分组；
- **覆盖与映射校验**：检查关系、成员、权重与 KV 反向映射。

执行计划显式保留 `groups`、`members`、`reads`、`writes`、`mapping`、`resources`，便于与串行参考计划对比。

## 4. KV 策略

| 策略 | 行为 | 回退边界 |
|---|---|---|
| `direct` | 每条关系独立 gather/reduce | 无；始终有效 |
| `shared` | 组内 KV 行取并集，逆映射回成员 | 非结合/非确定 reducer、低重叠或预算不足 |
| `tiled` | 将关系分成 tile，tile 内 shared/direct | tile 级重叠/预算/代数回退 |
| `auto` | 基于重叠、代数与预算的贪心分桶选择 | 回退 `direct` 并给出原因 |

## 5. 正确性契约

KGE-LANG 把优化视为带保护的变换：

- **ReducerContract**：`sum` lowering 为 `aclnn.reducesum.segment`，`max` lowering 为 `aclnn.amax`；非结合 reducer 走 ordered，非确定 reducer 走 balanced-tree fallback。
- **MappingContract**：校验前向覆盖、反向 inverse 还原、union 行使用与 dense 关系覆盖。
- **ResourcePlan**：估算元数据字节与最大组行数；`--memory-budget-bytes` 超限时 fail-closed。
- **Reference check**：`--reference-check=off|sampled|full` 与独立串行参考计划逐项比较，不一致 fail-closed。
- **BindingGuard**：仅当 snapshot、指针、shape、op/config 指纹与计划元数据均匹配时复用预绑定；否则显式重建。

## 6. Cost model 与回退

Dense planner 根据关系工作量估算 serial/parallel 成本并选择策略（`auto_serial_cost`、`auto_parallel_cost` 或强制 serial/parallel）。小任务回退 serial。同构 dense decode 被标记为 batching/静态图边界，不作为关系编排优势场景。

## 7. 关键指标

由于目标是 Host 开销，报告将指标分开：

- Host 规划：`plan_ms_total`、`select_ms`、`decision_ms`、`group_plan_ms`；
- Host 打包：`pack_ms`、`host_pre_npu_ms`、`host_span_ms`；
- 设备/搬运：`h2d_ms`、`launch_ms_total`、`sync_wait_ms`、`d2h_ms`、`e2e_ms`；
- 复用：`plan_cache_*`、`prepared_mode`、`prepare_ms`、`binding_*`。

不要仅凭 E2E 判断 Host 侧优化，详见[方法论与协议](benchmarks/methodology.md)。
