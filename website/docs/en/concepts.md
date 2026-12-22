---
title: "Core Concepts"
description: "Understand relations, Host planning, aggregate execution, decision plans, KV strategies, and correctness contracts."
---

# Core Concepts

KGE-LANG is organized around a small set of ideas that keep Host orchestration explicit and verifiable.

## 1. Relations

A **relation** is one dynamic operation in a batch: a MoE expert matmul group, a KV gather/reduce item, a tower projection, or a beam-constrained scoring item. Descriptors carry:

- operation kind, stage, op, weight/view identity and shape;
- read and write row indices (tokens or KV rows);
- TopK/KV descriptors, offsets, and optional constraint trie;
- reducer contract and dependency information.

Relations are the unit of planning and equivalence checking, not the unit of device submission.

## 2. Two-layer execution model

KGE-LANG separates **planning** from **aggregate execution**:

```text
Layer 1: Relation Planning (CPU, parallel)
  validate descriptors / infer shape / tile / plan memory / group / pack offsets
  no ACL calls, no device allocation in workers
        │
        ▼
  ExecutionPlan / DecisionPlan / MappingContract
        │
Layer 2: Aggregate Execution
  pack relation rows without padding into reused buffers
  submit one grouped ACLNN kernel sequence per group
  scatter results back to write positions
```

Why this split matters on Ascend: per-relation executors/streams contend on CANN Host locks and inflate submissions. Parallel Host planning removes that contention; aggregate execution reduces launch count and buffer churn.

## 3. Relation-level decision plans

`relation_exec --planner decision` builds a `DecisionPlan` before physical execution:

- **Merge** relations sharing `(kind, stage, op, weight/view/shape)` into one physical group.
- **Detect weight sharing** and merge experts using the same weight snapshot.
- **KV strategy selection**: `auto`, `shared`, `tiled`, or `direct`, using overlap, reducer properties, and memory budget.
- **Dependency scheduling** across groups while preserving deterministic read/write semantics.
- **Coverage and mapping validation** for relations, members, weights, and KV inverses.

The execution plan keeps explicit `groups`, `members`, `reads`, `writes`, `mapping`, and `resources` so optimized plans can be compared with a serial reference plan.

## 4. KV strategies

| Strategy | Behavior | Fallback boundary |
|---|---|---|
| `direct` | One gather/reduce per relation | None; always valid |
| `shared` | Union identical/shared KV rows within a group, inverse-map to members | Non-associative/non-deterministic reducer, low overlap, or budget |
| `tiled` | Partition relations into tiles, apply shared/direct per tile | Tile-level overlap/budget/algebraic fallback |
| `auto` | Greedy bucket selection with overlap, algebraic, and budget checks | Falls back to `direct` with an explicit reason |

## 5. Correctness contracts

KGE-LANG treats optimization as a guarded transformation:

- **ReducerContract**: `sum` lowers to `aclnn.reducesum.segment`, `max` to `aclnn.amax`; non-associative reducers use ordered reduction, non-deterministic reducers use balanced-tree fallback.
- **MappingContract**: forward coverage, inverse restoration, union-row usage, and dense relation coverage are checked both ways.
- **ResourcePlan**: metadata bytes and group sizes are estimated; `--memory-budget-bytes` fails closed when exceeded.
- **Reference check**: `--reference-check=off|sampled|full` compares the optimized/cached plan against an independent serial reference; mismatch fails closed.
- **BindingGuard**: prepared device bindings are reused only when snapshots, pointers, shapes, op/config fingerprints and plan metadata match; otherwise they rebuild explicitly.

## 6. Cost model and fallback

The dense planner estimates serial versus parallel cost from relation work and selects a strategy (`auto_serial_cost`, `auto_parallel_cost`, or forced serial/parallel). Small jobs fall back to serial. Homogeneous dense decode is treated as a batching/static-graph boundary rather than a claim of relation-orchestration superiority.

## 7. Metrics that matter

Because the goal is Host overhead, reports separate:

- Host planning: `plan_ms_total`, `select_ms`, `decision_ms`, `group_plan_ms`;
- Host packing: `pack_ms`, `host_pre_npu_ms`, `host_span_ms`;
- Device/transport: `h2d_ms`, `launch_ms_total`, `sync_wait_ms`, `d2h_ms`, `e2e_ms`;
- Reuse: `plan_cache_*`, `prepared_mode`, `prepare_ms`, `binding_*`.

Never use E2E alone to judge Host-only improvements; see [Methodology](benchmarks/methodology.md).
