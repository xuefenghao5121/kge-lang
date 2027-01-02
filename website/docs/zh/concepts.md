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

### 关系层级（L0–L3）与语义组 → 物理组

- **L0 `PrimitiveRelation`**：最小可组合的动态操作/视图/读写/依赖实例（`cpp/kge/core/progressive_relation.hpp`），含 op、role、shape/layout、reads/writes、reducer、deps、padding_equivalent、contract 等。
- **L1 `RelationGroup`（语义关系组）**：合法、可共享、可联合 lowering 的 primitive 集合；OpenFold 中对应 `ScenarioPlan.groups[]`。
- **L2 `RelationModuleTemplate` / `RelationModuleInstance`**：模板是可复用 primitive DAG、权重绑定与输入输出契约；实例绑定具体 `id`、权重存储、dtype/layout/shape 与 `write_ids`。
- **L3 `ScenarioPlan`**：`instances + primitives + groups + plan_contract`，是 KGE+GE lowered 路径唯一计划来源，带 `content_fingerprint`、`verified`/`progressive_plan_verified` 门禁。

**语义组到物理执行组的映射**：语义组由 planner 按 role/策略表达（合法关系集合）；物理执行组（GE batch）由 KGE 的 `plan_batches()`（Union-Find 合并同组实例）或 legacy direct adapter 的 `legacy_groups()` 推导，对应一次 GE Graph/Session/run。固定六实例 fixture 下：`individual` 每实例一组（6 个物理组）、`grouped_by_length` 每组 2 实例（3 个物理组）、`padded_batch` 每组 6 实例（1 个物理组，`padding_elements=7268`）。语义组不是 batch/执行组，不得混称。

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

### 编排与 Host 诊断指标（OpenFold GE / OF-GE-Orch）

- `planner_ms`：planner 子进程墙钟（含进程创建）；`plan_load_ms`：Python `load_scenario_plan`（解析/指纹/结构校验）；`plan_batches_ms`：`plan_batches()` 从语义组推导物理组；`lowering_ms`：lowering 主体；`lowering_total_ms`：一次完整 lowering 顶层墙钟（含内部 load/analyze/lower/validate，当前含一次防御性重新加载/分析）；`descriptor_validate_ms`：descriptor 校验；
- `ge_es_import_ms`：首次惰性 `from ge.es import ...`（一次性，从构图窗口剥离）；`graph_construct_ms_sum`：GraphBuilder 构图（不含 import）；`graph_build_ms_sum`：`Session(...)` 创建 + `add_graph`（含 GE runtime graph registration，不是纯 Python/CPU 时间）；`session_teardown_ms_sum`：旧 Session/out/dev/stream 销毁（出窗单列）；
- `input_h2d_ms_sum` / `d2h_ms_sum`：输入/权重 H2D 与输出回读 D2H；`validation_ms_sum`：与 CPU 参考比较；`max_abs_err`：观测最大误差（`0.05` 是宽松门禁而非实测精度）；`npz_write_ms_sum`：NPZ 写盘；
- `host_prepare_ms`：`disjoint_top_level_v2` 顶层互不嵌套窗口之和（KGE：`planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`；direct：`graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`），嵌套字段不重复求和，Host prepare 不得与 steady 相加；
- `kge_host_extra_ms`：同策略 KGE 与 direct 的 `host_prepare_ms` 之差；正值是 KGE 额外 Host 成本；旧 T5 公式在 O1a 修正前不作为归因依据；
- `adapter_e2e_ms`：adapter 内部粗粒度 sanity window（跨 direct/KGE 不可严格直接比较）；`e2e_ms_sum` 遗留键当前等于 steady。

不要仅凭 E2E 判断 Host 侧优化，详见[方法论与协议](benchmarks/methodology.md)。
