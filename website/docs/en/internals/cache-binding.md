---
title: "Cache & Prepared Binding"
description: "Snapshot-based plan caching and guarded device prepared bindings for MoE and KV runners."
---

# Cache & Prepared Binding

Caching and device binding remove repeated planning and tensor setup costs from steady-state calls, but only when their keys still describe the current workload. KGE-LANG makes both explicit and auditable.

## Plan cache

`--plan-cache` caches a plan keyed by:

- route, weight, and KV **snapshot versions**;
- workload shape/configuration hash (mode, row limit, strategy/cost/KV options);
- optional LRU capacity limits: `--plan-cache-entries`, `--plan-cache-bytes`.

The cache is a multi-entry LRU with byte budgeting and oversized-entry handling. It reports:

```text
plan_cache_entries, plan_cache_bytes,
plan_cache_hits, plan_cache_misses, plan_cache_invalidations,
plan_cache_evictions, plan_cache_oversized,
plan_cache_max_entries, plan_cache_max_bytes,
plan_cache_total_hits/misses/invalidations,
plan_cache_lookup_ms
```

Any snapshot/version/config change invalidates and rebuilds explicitly. Cache hits reuse `ExecutionPlan` / `DecisionPlan` but never bypass validation or prepared binding guards.

## `--prepared`

`--prepared` enables plan cache and performs setup before the measured loop:

1. builds the plan;
2. prepares/reuses the Host `ExecutionWorkspace` (output/packed/result buffers);
3. for MoE, builds `MoEDeviceBinding` with per-group device tensor views;
4. for KV, builds the device binding for KV/index/inverse/output tensors.

Setup cost is reported separately as `prepare_ms`; it is not mixed into steady-state planning or host pre-NPU timing.

## MoE device prepared binding

`MoEDeviceBinding` creates, for each `ExecutionPlan` group, prebound `aclTensor` views over the expert's shared device buffers:

```text
x, gate, up, silu, act, out
```

Execution uses `submit_expert_with_tensors` with those views instead of recreating tensor descriptors per call. The old path (`bind_rows + submit_expert`) remains as a safe fallback when a group does not match.

`BindingGuard` validates a binding key containing route/weight/kv snapshot versions, input pointer and bytes, rows/cols, mode, row limit, and a hash of plan groups (expert, row count). Output fields:

```text
binding_enabled, binding_checks, binding_hits, binding_invalidations,
binding_binds, binding_rebuilds, binding_rebuild_ms, binding_groups
```

`--invalidate-binding-at N` simulates invalidation on measured iteration N; the runner must rebuild/rebind and preserve output validation and checksum.

### MoE measured results

| Workload | Mode | binding_groups | host_pre_npu_ms | Validation |
|---|---|---:|---:|---|
| Short (1024 tokens) | regular | 0 | 2.289 | pass, checksum stable |
| Short (1024 tokens) | prepared | 4 | 2.183 | same |
| 1M long | regular | 0 | 963.725 | 3145728/3145728, checksum stable |
| 1M long | prepared | 4 | **940.706** | same |
| Short, `--row-limit 1` | regular | 0 | 2.226 | 5120/5120, checksum stable |
| Short, `--row-limit 1` | prepared | 1024 | **1.959** | same |

Prepared setup takes ~1.0–1.1 ms on the short workload. The gain grows with group count (about 12% on the 1024-group case). Guard invalidation test: `checks=6, hits=5, invalidations=1, binds=2, rebuilds=1`, validation/checksum unchanged.

## KV device binding

`kge_kv_runner --binding-mode prepared|regular` binds KV/index/inverse/output tensors once and guards reuse with a key over KV snapshot/version, pointer/bytes, shape, op, and strategy/plan fingerprint. On the direct strategy, prepared binding reduced steady-state e2e from 22.47 ms to 8.71 ms (~2.58×); tiled improved 6.21→5.39 ms. Guard invalidation rebuilds explicitly with identical validation/checksum.

## When to use prepared mode

- **Use** for repeated inference with stable workload shapes/snapshots.
- **Measure separately** one-shot vs steady-state cost; prepared setup has upfront cost.
- **Do not bypass guards**; if snapshots, pointers, shapes, or plans can change, keep validation enabled and inspect rebuild counters.
- **Always validate** with `--reference-check` or CPU reference checks before trusting a new binding path.
