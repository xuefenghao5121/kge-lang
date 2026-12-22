---
title: "Decision Layer"
description: "Relation merging, weight sharing, KV strategy selection, dependency scheduling, and contracts in relation_decision.hpp."
---

# Decision Layer

The decision layer (`cpp/qwen_host_orch/relation_decision.hpp`) sits between raw relations and physical execution. It answers: what can be merged, what must be shared, which KV strategy is safe/profitable, and how groups depend on each other?

## Pipeline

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

`--explain-json` exposes the eight diagnostic passes: validate, canonicalize, classify, weight, kv, schedule, physical, verify. The hot path remains fused when diagnostics are disabled.

## Merging rules

Relations with the same `(kind, stage, op, weight/view/shape)` execution key are merged into one physical group. Members retain their read/write mappings, so merging reduces submissions without changing data movement semantics. Shared weight snapshots allow experts with identical weights to merge into one group (`weight_groups.txt`).

**Decoupled physical grouping**: relation-level merging is separate from physical kernel grouping. `physical_group_rows` / CostModel `shared_group_rows` (default 256) can tile a merged group into physical execution groups without changing relation semantics, cache keys, or reference-check results.

## KV strategies

| Strategy | Selection | Fallback |
|---|---|---|
| `auto` | Greedy bucket with overlap, algebra, min-rows, and budget checks | `direct` with explicit reason |
| `shared` | Explicit union sharing; ignores min-rows but keeps safety checks | `direct` on non-associative/non-deterministic/low-overlap/budget |
| `tiled` | Splits by `kv_tile_relations`/`kv_tile_rows`, applies shared/direct per tile | tile-level fallback to direct |
| `direct` | One relation at a time | none |

Plan statistics emit `kv_shared_groups`, `kv_tiled_groups`, `kv_direct_groups`, `kv_strategy_reason`, and fallback counters (`fallback_small`, `fallback_budget`, `fallback_low_overlap`, `fallback_non_associative`, `fallback_non_deterministic`).

## Contracts and resource planning

- **ReducerContract**: associative/commutative/deterministic flags determine lowering. `sum` → `aclnn.reducesum.segment`, `max` → `aclnn.amax`; unsafe cases use ordered or balanced reduction.
- **MappingContract**: checks forward coverage, adjoint/inverse restoration, union-row use, and dense relation coverage; `verify_plan()` enforces it.
- **ResourcePlan**: computes metadata bytes, max group rows, and budget status. `--memory-budget-bytes` rejects plans over budget before execution.
- **CostModel**: estimates serial vs parallel cost and selects strategy with a reason and cost breakdown.

## Performance notes

- Keep diagnostics disabled by default; computing full passes on every call regresses Host latency.
- Parallel decision scaling was verified after fixing a dense-path reducer scan regression: 16384 W4 250.4 µs, 65536 W8 663.0 µs.
- KV strategy choice is safety-first; `auto` may fall back to direct rather than risk unsupported reduction reordering.

## Tests

`cpp/qwen_host_orch/test_relation_decision.cpp` covers relation merge, weight sharing, KV union, tiling/fallback, dependency scheduling, mapping corruption rejection, parallel equivalence, and plan cache behavior.
