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

## Unit tests

`cpp/kge/core/tests/test_relation_plan.cpp` covers mapping, corruption, CPU expert numerical outputs, invalid routes, missing/duplicate rows, wrong member offsets, and cross-shard/group cases. Run it as shown in [Quick Start](../getting-started.md).
