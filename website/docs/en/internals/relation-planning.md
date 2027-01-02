---
title: "Relation Planning"
description: "How the Host planner builds chunked, parallel, validated execution plans without touching device APIs."
---

# Relation Planning

The Host planner transforms dynamic routing/descriptors into an `ExecutionPlan` using only CPU memory and metadata.

## Input and output

Input:

- request lengths and per-token/expert routing;
- expert/weight groups and shape metadata;
- optional top-k/KV descriptors, offsets, and trie constraints;
- limits: experts, chunk size, row limit, planner threads, minimum tokens.

Output:

```text
ExecutionPlan {
  tokens, relations,
  groups[]: {
    expert, op/weight identity,
    reads[], writes[],
    weight/group metadata
  },
  mapping, resources, stats
}
```

## serial vs parallel

- **Serial**: stable linear scan over chunks/relations, building expert groups and member/offset arrays.
- **Parallel**: partition token ranges across workers; each worker builds local stable expert selections; the coordinator merges counts in deterministic request/chunk/expert order, allocates relation IDs, slices groups, fills mappings in parallel, and verifies boundaries, ordering, routing, and coverage.

Parallel workers never call ACL or allocate device memory. The thread pool and temporary vectors are reused across planning calls; results are not cached unless plan cache is explicitly enabled.

## Failure behavior

- Worker exceptions are propagated after all tasks finish; no partial plan is submitted.
- Validation failures (out-of-range token, duplicate/missing rows, wrong offsets, member coverage, routing mismatch) throw before execution.
- `--row-limit` chunks large expert groups into bounded submissions.

## Planner selection

| Planner | Behavior |
|---|---|
| `serial` | Always serial, deterministic reference path |
| `parallel` | Force parallel planning with `--planner-threads` |
| `auto` | Built-in conservative threshold; falls back serial on uncalibrated/ARM hosts |
| `decision` | Relation decision layer + `ExecutionPlan` conversion |

For `auto`, `--planner-min-tokens N` overrides the built-in threshold for a calibrated target host. `planner_reason` records `single_worker`, `uncalibrated`, `below_threshold`, `above_threshold`, or forced mode.

## Validation and reference comparison

Plans are checked internally for:

- all reads/writes in range and matching group sizes;
- complete and unique token coverage;
- stable expert ordering and member bounds;
- weight groups and KV inverse mapping where present.

`--reference-check=off|sampled|full` additionally builds an independent serial reference plan and compares groups/members/offsets/reads/writes/weights/KV inverse. Any mismatch fails closed.

## OpenFold ScenarioPlan → GE physical groups

On the OpenFold GE lowered path, `scripts/kge_ge_lowering.py` derives physical execution groups (GE batches) from `ScenarioPlan.groups[]` (semantic relation groups) via `plan_batches()` (core `_analyze_plan_batches`). Design background (Chinese-only): [docs/design/of_ge_orchestration_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/docs/design/of_ge_orchestration_benefit.md); experiment: [OpenFold GE Orchestration Benefit](../scenarios/openfold-ge-orchestration.md).

1. **Union-Find / equivalence constraints**: build a union-find over instances, merging instances whose primitives share a semantic group, and order components by their minimum instance index. Strategy gates: `individual` allows only single-instance groups; `grouped` requires equal shape/length; `padded` requires `padding_equivalent=true` and aligns to `N=max(lengths)`. Planner names `individual`/`grouped`/`padded` map uniquely to display names `individual`/`grouped_by_length`/`padded_batch`.
2. **padded degeneration and checks**: `grouped` can degenerate to individual when lengths are all unique; padded groups must satisfy `N==max(lengths)` and record valid elements and padding overhead. Validation requires unique `N` within a batch, equal shape for non-padded groups, exactly one semantic group covering each `(batch, layer)` with matching members, and inferred strategy structure matching `plan.strategy`; any failure raises `LoweringGroupError` and fails closed. This is layered on top of `verify_scenario_plan` (C++: non-empty, known primitive references, pairwise legality, complete coverage, dependencies) and `load_scenario_plan` (Python: schema/fingerprint/verified/structure).
3. **Fingerprint and verified gates**: `content_fingerprint` is an FNV-1a 64 of canonical JSON covering `schema_version/kind/module/strategy/module_params/template/requests/instances/primitives/groups/plan_contract/verify`, excluding `source/fingerprints/timing_ms/progressive_plan_verified` and similar; `legacy_fingerprint` is for comparison with C++ only, not a gate. L1 (Python, always run) requires `progressive_plan_verified==1`, `verify.ok`, matching recomputed fingerprint, and structural re-validation; L2 (C++ `--plan-json` re-verification) requires `verified==1` and matching `content_fingerprint`; in `--auto`/`--manual-strategy` mode the plan is exported by the same planner subprocess and `c_reverify="n/a"`.
4. **plan / descriptor / ledger evidence**: adapter `--plan-out`/`--descriptor-out` persist plans and descriptors; ledgers record `plan_identity` (plan path/sha256/fingerprint/verified/strategy/planner) and `lowering_map` (all layers of every batch and all member `primitive_ids`). The O3 evidence tree persisted 80 `plans/`, 80 `descriptors/`, and 140 `ledgers/` (80 KGE `ledger_source=kge_scenario_plan`, 60 legacy `observational_legacy_ge`); legacy ledgers have `plan_identity=null` and `progressive_plan_verified=0` and never fake `verified=1`.
5. **Semantic vs physical groups**: `ScenarioPlan.groups[]` are semantic groups; `execution_groups[]` are physical groups derived by `plan_batches`/legacy adapters and must not be conflated. On the fixed six-instance fixture, each module has 6 physical groups for `individual`, 3 for `grouped_by_length`, and 1 for `padded_batch`/`auto`; padded/auto have `padding_elements=7268` (`valid_elements=13618`, `padding_ratio≈0.348`).

## Unit tests

`cpp/kge/core/tests/test_relation_plan.cpp` covers mapping, corruption, CPU expert numerical outputs, invalid routes, missing/duplicate rows, wrong member offsets, and cross-shard/group cases. Run it as shown in [Quick Start](../getting-started.md).
