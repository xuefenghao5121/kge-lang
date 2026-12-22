---
title: "KGE-LANG"
description: "Relation-centric Host orchestration for dynamic heterogeneous inference on Ascend NPU."
---

# KGE-LANG

**Relation-centric Host orchestration for dynamic heterogeneous inference on Ascend NPU.**

KGE-LANG is a Host-side planning and aggregate execution framework for workloads whose runtime structure is a dynamic graph of independent relations: MoE experts, multi-tower components, constrained beam search, and sparse KV reads. It plans relations on CPU in parallel, groups them by op/weight/shape, and submits one aggregate ACLNN launch per group instead of building an executor per relation.

::: callout info "Optimization scope"
KGE-LANG optimizes **Host-side orchestration overhead** — planning, packing, workspace reuse, dispatch, and validation. It does not claim to compress NPU kernel execution time. Homogeneous dense decode is explicitly routed back to batching or static graphs by the cost model.
:::

## Choose a path

### Use KGE-LANG

1. [Quick Start](getting-started.md) — build the C++ runners and execute a real MoE workload.
2. [Core Concepts](concepts.md) — relations, Host planning, aggregate execution, decision plans, KV strategies, and correctness contracts.
3. [Relation Exec](guides/relation-exec.md) — run `kge_moe_runner` with serial/parallel/auto/decision planners.
4. [KV Runner](guides/kv-runner.md) — execute shared/tiled/direct KV plans with ACLNN kernels and prepared device bindings.

### Understand the system

1. [Architecture Overview](internals/architecture.md) — the relation planning layer and aggregate execution layer.
2. [Relation Planning](internals/relation-planning.md) — chunk sharding, stable expert selection, coverage checks.
3. [Decision Layer](internals/decision-layer.md) — merging, weight sharing, KV unions, scheduling, and contracts.
4. [Benchmarks](benchmarks/results.md) — measured Host pre-NPU and end-to-end results with methodology.

## What a relation looks like

A relation combines the shape and descriptor of one dynamic operation with its data mapping:

```text
Relation {
  kind/stage/op, weight/view, shape,
  reads/writes (token or KV rows),
  TopK/KV descriptor, constraint trie, reducer
}
```

The planner never calls ACL in worker threads and performs no device allocation. The execution layer consumes the resulting `ExecutionPlan`:

```text
relation batch
   │
   ├─ parallel Host planning / validation / grouping / offsets / coverage
   │
   ▼
ExecutionPlan(groups, members, reads, writes, expert, reducer, mapping)
   │
   ├─ pack rows without padding into reused workspaces
   ├─ one aggregate ACLNN submission per group (optionally async/double-buffered)
   └─ scatter outputs back by write index
```

## What is executable today

| Capability | Host planning | Real NPU execution | Notes |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | Supported | Supported | Real ACLNN `gate → up → SiLU-mul → down`; serial/parallel/auto/decision planners |
| Shared-weight expert merge | Supported | Supported | `relation_exec --planner decision`; `weight_groups.txt`; 4→1 groups |
| KV `auto/shared/tiled/direct` | Supported | Supported | `kge_kv_runner`; `aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax` |
| KV union/tiled inverse mapping | Supported | Supported | Full forward and reverse mapping validation |
| MoE plan cache + prepared workspace | Supported | Supported | `--plan-cache`, `--prepared`, LRU entries/bytes |
| KV & MoE device prepared binding | Supported | Supported | `BindingGuard` plus explicit invalidation/rebuild |
| Dense auto serial/parallel policy | Supported | Supported | `CostModel` and calibration flags |
| ResourcePlan / memory budget | Supported | Fail-closed | `--memory-budget-bytes` rejects over-budget metadata |
| Distributed halo / paged offload | Planned | Not supported | Host design direction only |
| Autograd / VJP | Not supported | Not supported | Bidirectional `MappingContract` reserved |

## Why relation-centric?

Dynamic heterogeneous inference usually pays two hidden costs on the Host: repeating shape/tiling/bookkeeping work per request, and inflating the number of device submissions and padded buffers. KGE-LANG separates those concerns:

- **Parallel planning instead of per-relation device submission.** Worker threads only touch Host metadata; CANN/ATen Host locks are not contended by per-relation executors.
- **Aggregate, unpadded execution.** Relations sharing op/weight/shape are packed contiguously and executed as one group with reused buffers and workspace.
- **Semantic decisions before execution.** The decision layer merges identical execution keys, detects weight sharing, unions sparse KV reads, checks reducer associativity/determinism, and validates mappings.
- **Fail-closed optimization.** Plan caches, prepared bindings, runtime reference comparisons, and memory budgets explicitly invalidate or reject unsafe reuse.

## Measured at a glance

Direct before/after comparison on `Ascend910_9362` + CANN 9.2.0: a typical PyTorch/torch_npu user implementation (before) vs KGE-LANG (after), same workload/dtype/validation:

| Scenario | Typical user (before) | KGE-LANG (after) | E2E speedup |
|---|---|---|---:|
| KV identical, sum (512 relations) | 33.581 ms | **1.018 ms** | **32.99×** |
| KV disjoint, sum | 35.259 ms | **1.794 ms** | **19.66×** |
| KV identical, max | 33.927 ms | **0.779 ms** | **43.54×** |
| MoE 1024 tokens (111 relations) | 2.321 ms | **1.232 ms** | **1.88×** |
| Shared-weight MoE 1024 tokens | 2.525 ms | **1.285 ms** | **1.96×** |
| MoE 1M tokens (2048 relations) | 1892.127 ms | **1747.485 ms** | **1.08×** |
| Multi-tower 1M tokens | 1888.426 ms | **1825.076 ms** | **1.03×** |
| Constrained Beam (256 branches) | 2.598 ms | 2.665 ms | 0.97× |

KV wins strongly (Host 28–56× faster too). After parallel Host pack/scatter, sparse Trie planning, and plan-level async submission, short MoE wins 1.88× E2E, large MoE/multi-tower win 1.08×/1.03×, Beam is basically tied (0.97×), and shared-weight MoE wins 1.96× E2E after CostModel physical grouping. See [Results](benchmarks/results.md) for details and remaining bottlenecks.

## What is inside this site

This site is compiled with [docmd](https://docmd.io) and includes offline search, `llms.txt` / `llms-full.txt`, an OKF knowledge bundle, and a local MCP-ready documentation cache alongside the static pages. The full design notes, validation reports, and code live in the [GitHub repository](https://github.com/xuefenghao5121/kge-lang).
