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

### Relation hierarchy (L0–L3) and semantic-to-physical groups

- **L0 `PrimitiveRelation`**: the smallest composable dynamic operation/view/read-write/dependency instance (`cpp/kge/core/progressive_relation.hpp`), carrying op, role, shape/layout, reads/writes, reducer, deps, padding_equivalent, contract, and so on.
- **L1 `RelationGroup` (semantic relation group)**: a legal, shareable, jointly lowerable primitive set; in OpenFold it corresponds to `ScenarioPlan.groups[]`.
- **L2 `RelationModuleTemplate` / `RelationModuleInstance`**: a template is a reusable primitive DAG with weight bindings and input/output contracts; an instance binds concrete `id`, weight storage, dtype/layout/shape, and `write_ids`.
- **L3 `ScenarioPlan`**: `instances + primitives + groups + plan_contract`, the sole plan source for the KGE+GE lowered path, with `content_fingerprint` and `verified`/`progressive_plan_verified` gates.

**Semantic-to-physical group mapping**: semantic groups are expressed by the planner by role/strategy (legal relation sets); physical execution groups (GE batches) are derived by KGE's `plan_batches()` (Union-Find over instances sharing a group) or the legacy direct adapters' `legacy_groups()`, corresponding to one GE Graph/Session/run. On the fixed six-instance fixture: `individual` has one group per instance (6 physical groups), `grouped_by_length` has 2 instances per group (3 physical groups), and `padded_batch` has 6 instances per group (1 physical group, `padding_elements=7268`). A semantic group is not a batch/execution group and must not be called one.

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

### Orchestration and Host diagnostic metrics (OpenFold GE / OF-GE-Orch)

- `planner_ms`: planner subprocess wall time (including process creation); `plan_load_ms`: Python `load_scenario_plan` (parse/fingerprint/structure validation); `plan_batches_ms`: `plan_batches()` derives physical groups from semantic groups; `lowering_ms`: lowering body; `lowering_total_ms`: top-level wall time of one full lowering call (including internal load/analyze/lower/validate, currently one defensive reload/analysis); `descriptor_validate_ms`: descriptor validation;
- `ge_es_import_ms`: first lazy `from ge.es import ...` (one-time, stripped from the construction window); `graph_construct_ms_sum`: GraphBuilder construction (excluding import); `graph_build_ms_sum`: `Session(...)` creation + `add_graph` (including GE runtime graph registration, not pure Python/CPU time); `session_teardown_ms_sum`: old Session/out/dev/stream destruction (excluded from the window and reported separately);
- `input_h2d_ms_sum` / `d2h_ms_sum`: input/weight H2D and output readback D2H; `validation_ms_sum`: comparison against the CPU reference; `max_abs_err`: observed maximum error (`0.05` is a loose gate, not measured precision); `npz_write_ms_sum`: NPZ writing;
- `host_prepare_ms`: sum of disjoint top-level `disjoint_top_level_v2` windows (KGE: `planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`; direct: `graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`); nested fields are not summed again, and Host prepare must not be added to steady;
- `kge_host_extra_ms`: same-strategy KGE minus direct `host_prepare_ms`; a positive value is KGE's extra Host cost; the old T5 formula is not an attribution basis before O1a's correction;
- `adapter_e2e_ms`: coarse adapter-internal sanity window (not strictly comparable across direct/KGE); the legacy `e2e_ms_sum` currently equals steady.

Never use E2E alone to judge Host-only improvements; see [Methodology](benchmarks/methodology.md).
