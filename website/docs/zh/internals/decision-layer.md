---
title: "关系级决策层"
description: "relation_decision.hpp 中的关系合并、权重共享、KV 策略选择、依赖调度与契约。"
---

# 关系级决策层

决策层（`cpp/qwen_host_orch/relation_decision.hpp`）位于原始关系与物理执行之间，回答几个问题：哪些关系可以合并？哪些权重可以共享？KV 策略是否安全且有收益？分组之间如何依赖？

## 流程

```text
relations
  → validate / canonicalize
  → classify (dense / weight / kv)
  → weight sharing merge
  → KV union / tiling decision
  → schedule by dependency / load
  → physical group + mapping plan
  → coverage / mapping verification
  → diagnostics & ResourcePlan
```

`--explain-json` 暴露 8 个诊断 pass：validate、canonicalize、classify、weight、kv、schedule、physical、verify。关闭诊断时热路径保持 fused 实现。

## 合并规则

具有相同 `(kind, stage, op, weight/view/shape)` 执行 key 的关系合并为一个物理组，同时保留成员的读写映射，因此合并不改变数据搬运语义。权重快照相同的专家可合并为一个组（`weight_groups.txt`）。

**物理分组解耦**：关系级合并与物理执行分组分离；`physical_group_rows` / CostModel `shared_group_rows`（默认 256）可将合并后的组切成物理执行组，不改变关系语义、缓存 key 与 reference-check 结果。

## KV 策略

| 策略 | 选择 | 回退 |
|---|---|---|
| `auto` | 基于重叠、代数、最小行与预算的贪心分桶 | 回退 `direct` 并记录原因 |
| `shared` | 显式并集共享；忽略 min-rows 但保留安全检查 | 非结合/非确定/低重叠/预算时回退 direct |
| `tiled` | 按 `kv_tile_relations`/`kv_tile_rows` 分块，tile 内 shared/direct | tile 级回退 direct |
| `direct` | 逐关系执行 | 无 |

统计输出 `kv_shared_groups`、`kv_tiled_groups`、`kv_direct_groups`、`kv_strategy_reason` 以及 fallback 计数器（`fallback_small`、`fallback_budget`、`fallback_low_overlap`、`fallback_non_associative`、`fallback_non_deterministic`）。

## 契约与资源规划

- **ReducerContract**：结合/交换/确定性标记决定 lowering。`sum` → `aclnn.reducesum.segment`，`max` → `aclnn.amax`；不安全情况使用 ordered 或 balanced 归约。
- **MappingContract**：检查 forward 覆盖、adjoint/inverse 还原、union 行使用与 dense 关系覆盖；`verify_plan()` 强制校验。
- **ResourcePlan**：统计元数据字节、最大组行数与预算状态；`--memory-budget-bytes` 在执行前拒绝超预算计划。
- **CostModel**：估算 serial/parallel 成本并附带原因与成本细分。

## 性能注意事项

- 默认关闭诊断，避免每次调用执行全部 pass 造成 Host 延迟回退。
- 修复 dense 路径 reducer 扫描回退后，关系级并行决策重新验证：16384 W4 250.4µs，65536 W8 663.0µs。
- KV 策略选择以安全优先；`auto` 宁可回退 direct，也不冒险重排不支持的归约。

## 测试

`cpp/qwen_host_orch/test_relation_decision.cpp` 覆盖关系合并、权重共享、KV union、tiling/fallback、依赖调度、映射损坏拒绝、并行等价与计划缓存行为。
