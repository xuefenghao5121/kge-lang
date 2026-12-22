---
title: "缓存与预绑定"
description: "基于快照的计划缓存与 MoE/KV 设备预绑定及其失效保护机制。"
---

# 缓存与预绑定

缓存与设备预绑定能把重复规划与 tensor 创建成本移出稳态调用，但前提是 key 仍准确描述当前负载。KGE-LANG 将两者都做成显式、可审计机制。

## 计划缓存

`--plan-cache` 的 key 包含：

- route、weight、KV **snapshot 版本**；
- 负载 shape/配置哈希（mode、row limit、策略/cost/KV 选项）；
- 可选 LRU 容量限制：`--plan-cache-entries`、`--plan-cache-bytes`。

缓存为多条目 LRU，支持字节预算与 oversized 处理，输出：

```text
plan_cache_entries, plan_cache_bytes,
plan_cache_hits, plan_cache_misses, plan_cache_invalidations,
plan_cache_evictions, plan_cache_oversized,
plan_cache_max_entries, plan_cache_max_bytes,
plan_cache_total_hits/misses/invalidations,
plan_cache_lookup_ms
```

任何 snapshot/version/配置变化都会显式失效并重建。缓存命中复用 `ExecutionPlan` / `DecisionPlan`，但不会绕过校验与预绑定 guard。

## `--prepared`

`--prepared` 开启计划缓存并在测量循环前完成准备：

1. 构建计划；
2. 准备/复用 Host `ExecutionWorkspace`（output/packed/result）；
3. MoE 构建 `MoEDeviceBinding`，为每个分组预创建 device tensor 视图；
4. KV 构建 KV/index/inverse/output tensor 的 device 绑定。

准备成本单独输出为 `prepare_ms`，不混入稳态规划或 host pre-NPU 计时。

## MoE 设备预绑定

`MoEDeviceBinding` 为每个 `ExecutionPlan` 分组预创建指向 expert 共享 device buffer 的 `aclTensor`：

```text
x, gate, up, silu, act, out
```

执行时通过 `submit_expert_with_tensors` 直接使用这些视图，避免每次调用重建 tensor 描述符；分组不匹配时仍保留旧路径（`bind_rows + submit_expert`）安全回退。

`BindingGuard` 校验的 key 包含 route/weight/kv snapshot 版本、输入指针/bytes、rows/cols、mode、row limit 以及计划分组（expert、rows）指纹。输出字段：

```text
binding_enabled, binding_checks, binding_hits, binding_invalidations,
binding_binds, binding_rebuilds, binding_rebuild_ms, binding_groups
```

`--invalidate-binding-at N` 在第 N 个测量迭代模拟失效，runner 必须重建/重新绑定，同时保持输出校验与 checksum 不变。

### MoE 实测结果

| 负载 | 模式 | binding_groups | host_pre_npu_ms | 校验 |
|---|---|---:|---:|---|
| 短负载（1024 tokens） | regular | 0 | 2.289 | 通过，checksum 稳定 |
| 短负载（1024 tokens） | prepared | 4 | 2.183 | 同上 |
| 1M 长负载 | regular | 0 | 963.725 | 3145728/3145728，checksum 稳定 |
| 1M 长负载 | prepared | 4 | **940.706** | 同上 |
| 短负载 `--row-limit 1` | regular | 0 | 2.226 | 5120/5120，checksum 稳定 |
| 短负载 `--row-limit 1` | prepared | 1024 | **1.959** | 同上 |

短负载 prepared 准备约 1.0–1.1ms；收益随分组数增长（1024 组场景约 12%）。Guard 失效测试：`checks=6, hits=5, invalidations=1, binds=2, rebuilds=1`，校验/checksum 不变。

## KV 设备绑定

`kge_kv_runner --binding-mode prepared|regular` 只绑定一次 KV/index/inverse/output tensor，并用 KV snapshot/version、指针/bytes、shape、op 与策略/计划指纹作为 key。direct 策略下 prepared 将稳态 e2e 从 22.47ms 降至 8.71ms（约 2.58×）；tiled 6.21→5.39ms。Guard 失效会显式重建，校验/checksum 一致。

## 何时使用 prepared

- **重复推理且负载 shape/snapshot 稳定时使用**。
- **分别测量一次性与稳态成本**；prepared 有前置准备成本。
- **不要绕过 guard**；snapshot、指针、shape 或计划可能变化时保留校验并观察 rebuild 计数。
- **先校验再信任**：新绑定路径先运行 `--reference-check` 或 CPU 参考校验。
