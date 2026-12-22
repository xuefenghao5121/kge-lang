---
title: "Architecture Overview"
description: "Understand the two-layer relation-centric architecture and how planning, decisions, execution, and validation fit together."
---

# Architecture Overview

KGE-LANG is a two-layer Host orchestration framework with a decision layer and an explicit correctness/validation boundary.

```text
┌──────────────────────────────────────────────┐
│ Dynamic workload (MoE / KV / towers / beam)  │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ Relation Planning Layer (CPU, parallel)      │
│  validate • classify • weight/KV merge       │
│  shape/tiling • memory plan • coverage       │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ Decision & Contracts Layer                   │
│  DecisionPlan / ExecutionPlan                │
│  PlanCache • BindingGuard • CostModel        │
│  ReducerContract • MappingContract • Budget  │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ Aggregate Execution Layer                    │
│  unpacked-by-relation? no: pack groups       │
│  reuse buffers/workspace • aggregate ACLNN   │
│  sync/D2H/scatter • optional double buffer   │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ NPU Backend (ACLNN / aclrt)                  │
│  Matmul • Silu • Mul • IndexSelect • Reduce  │
└──────────────────────────────────────────────┘
```

## Layer responsibilities

### Relation planning layer

- Inputs: a batch of independent relations with descriptors and data mappings.
- Work: validate descriptors, infer shapes/tiling, compute memory plans/offsets, group by execution key, derive read/write mappings, verify coverage.
- Constraint: **no ACL calls and no device allocation in worker threads**. Parallelism stays purely on Host metadata to avoid CANN/ATen global lock contention.

### Decision and contracts layer

- `DecisionWorkload` / `DecisionPlan`: merges relations, detects shared weights, chooses KV strategy, schedules groups by dependency, collects nested diagnostics.
- `ExecutionPlan`: physical groups, members, offsets, reads/writes, mapping, resource metadata.
- `PlanCache`: snapshot-versioned LRU reuse of `DecisionWorkload/DecisionPlan/ExecutionPlan`.
- `BindingGuard`: validates prepared device bindings against snapshots, pointers, shapes, op, and configuration fingerprints.
- `ReducerContract` / `MappingContract` / `ResourcePlan`: semantic safety and fail-closed resource checks.

### Aggregate execution layer

- Packs all rows of a group contiguously (no per-relation padding), reusing preallocated input/result buffers.
- Submits one aggregate ACLNN kernel sequence per group.
- Supports sequential or double-buffered async execution with overlap.
- Scatters result rows back by explicit write indices.

### NPU backend

- Real Ascend ACL/ACLNN runtime (`Ascend910_9362`, CANN 9.2.0, `dav-2201`).
- MoE MLP: `aclnnMatmul` (gate/up/down), `aclnnSilu`, `aclnnMul`.
- KV: `aclnnIndexSelect`, `aclnnReduceSum`, `aclnnAmax`.
- Beam/tower: ACLNN LM-head/projection matmul with async buffers.

## Key design boundaries

- Do **not** use one worker/executor/stream per relation for device submission; it increases Host lock contention and often reverses scaling.
- Planning parallelizes metadata work; execution aggregates and reuses device work.
- Homogeneous dense decode falls back to batching/static graphs.
- Optimization is guarded: cache/binding reuse, reference comparison, memory budget, reducer/mapping contracts are all explicit and auditable.

## Design documents

- `docs/relation_centric_orchestration.md`
- `docs/relation_execution.md`
- `reports/consolidated_results.md`
