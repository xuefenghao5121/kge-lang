---
title: "Diagnostics & Tuning"
description: "Use explain output, reference checks, memory budgets, and binding invalidation to diagnose and tune plans."
---

# Diagnostics & Tuning

KGE-LANG keeps diagnostics off the default hot path and exposes them explicitly when you need to understand a decision, validate an optimization, or tune thresholds.

## Decision explanation

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner decision --explain \
  --repeat 1 --iters 5
```

`--explain` prints the selected strategy, relation/group counts, weight/KV merge results, fallback reasons, estimated work/cost, and per-group reasons.

For machine-readable diagnostics:

```bash
--explain-json /tmp/explain.json
```

The JSON contains:

- `resources`: metadata bytes, max group rows, budget and `within_budget`;
- `mapping`: forward/adjoint rows, inverse entries, shared/direct counts, `verified`;
- `schedule`: workers, tasks, load imbalance, strategy reason;
- `findings`: typed entries such as `PARALLEL_SERIAL_SELECTED`, `KV_TILED_CHOSEN`, `MERGED_BY_EXECUTION_KEY`, and KV fallback reasons.

Diagnostics collection is disabled unless `--explain`, `--explain-json`, or a memory budget is requested.

## Runtime reference check

`--reference-check=off|sampled|full` compares the optimized/cached plan with an independent serial reference planner before executing or accepting results.

```bash
--reference-check full
```

On success the output has `plan_equivalent=1` and `reference_failures=0`. Any mismatch fails closed with a non-zero exit. Reference time is tracked separately as `reference_check_ms` and is not included in `plan_ms_total` or `host_span_ms`.

## Memory budget (fail-closed)

```bash
--memory-budget-bytes 1000000
```

The planner computes `ResourcePlan` metadata bytes (groups, members, offsets, inverse mapping, weight/index descriptors) and rejects plans above the budget. Example: default workload metadata is 8288 bytes, so 1 MB passes and `--memory-budget-bytes 1` fails with exit code 1.

## Cost model and strategy control

Dense planning selects serial vs parallel using `CostModel`:

```bash
--decision-strategy auto|serial|parallel
--cost-serial-ns <ns>
--cost-parallel-fixed-us <us>
--cost-parallel-serial-fraction <ratio>
--cost-parallel-gain-margin <ratio>
```

Observed behavior on the verified host: 4096 relations auto-selects serial (`auto_serial_cost`); 16384 and 65536 relations auto-select parallel (`auto_parallel_cost`). Always calibrate on the target machine before enabling aggressive auto thresholds.

## Cache and prepared binding diagnostics

| Field group | What to inspect |
|---|---|
| `plan_cache_*` | entries, bytes, hits, misses, invalidations, evictions, oversized |
| `prepared_mode`, `prepare_ms` | Cost moved out of the measured loop |
| `binding_checks/hits/invalidations/binds/rebuilds/rebuild_ms` | Guard behavior and explicit rebuild cost |
| `binding_groups` | Number of prebound plan groups |
| `reference_check` | `off` / `sampled` / `full` and `plan_equivalent` |

Simulate a binding guard invalidation with `--invalidate-binding-at N` (MoE) or in `kge_kv_runner`. The runner must rebuild and rebind, increment invalidation/rebuild counters, and keep validation/checksum unchanged.

## Common findings and actions

| Symptom | Likely cause | Action |
|---|---|---|
| `auto` stays serial | Uncalibrated host, small workload, or ARM default | Calibrate `--planner-min-tokens` / cost model on target |
| Binding always rebuilds | Snapshot/pointer/shape/config mismatch every call | Check workload reload path or plan cache key inputs |
| KV falls back to direct | Low overlap, non-associative reducer, or budget exceeded | Inspect `kv_strategy_reason`; try `shared`/`tiled` with larger tiles or budget |
| Validation fails | Kernel/plan mismatch or unsupported reducer | Run `--reference-check full`, inspect `mapping.verified` and logs |
| Metadata budget rejected | Too many groups/rows for configured limit | Raise budget or reduce `--row-limit`/relations |

## Reproduce verification artifacts

Full reports live in the repository:

- `reports/consolidated_results.md`
- `reports/relation_decision_validation.md`
- `reports/relation_execution_npu_validation.md`
- `reports/final_supplement_validation.md`
- `reports/en/` (English collection where available)

Each report lists hardware, commands, metrics, correctness checks, and known boundaries.
