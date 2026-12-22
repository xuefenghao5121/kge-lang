---
title: "Methodology & Protocol"
description: "How KGE-LANG defines timing boundaries, correctness checks, and reproducible benchmark comparisons."
---

# Methodology & Protocol

KGE-LANG separates Host orchestration cost from device execution and makes correctness checks part of the benchmark protocol.

## Before/after typical-user protocol

The primary benchmark answer is: **how much faster is a typical user workload with KGE-LANG compared with the same user code without it?**

- **Before**: straightforward PyTorch + torch_npu user code (Python routing/grouping/dispatch loop). It must perform the same semantic work on the same weights/inputs/routing/Trie/KV, dtype, and device.
- **After**: the matching KGE-LANG runner (`relation_exec`, `kge_kv_runner`, or `kge_beam_runner`).
- Both sides run full output validation against the same reference and report the actual implementation.
- Do not use our own `grouped_packed` / `bucketed_padded` runners or a static CANN GE graph as the primary before baseline. Keep them in an ablation/reference appendix.
- Report **Host dispatch/CPU work** and **E2E** separately; E2E includes each side's data transfer and synchronization boundary. State exactly what is in Host (KGE `plan + pack + launch`; baseline Python enqueue) and what is excluded (H2D/D2H counted in E2E).
- `prepare_ms` is one-time setup and reported separately from steady-state metrics.
- Raw results and reproduction: `scripts/bench_before_after_npu.py`, `data/before_after_user_baselines/`, `reports/before_after_user_baseline_validation.md`.

## Timing boundaries

### Host pre-NPU

```text
plan_ms_total = select_ms + decision_ms + group_plan_ms (+ related planning)
pack_ms       = Host row packing and scatter bookkeeping
host_pre_npu_ms = plan_ms_total + pack_ms
host_span_ms  = full Host orchestration window (planner + pack/dispatch)
```

Cache lookup and prepared setup are reported separately:

- `plan_cache_lookup_ms`, `plan_cache_*` counters;
- `prepared_mode`, `prepare_ms`;
- `binding_*` guard/rebuild counters.

### Device and transport

```text
h2d_ms, launch_ms_total, sync_wait_ms, d2h_ms, e2e_ms
```

These are not optimization targets of the Host planner and should not be used alone to claim Host improvements.

## Correctness protocol

- **Full token/row validation** against CPU reference or deterministic expected outputs: `validation_ok == validation_total`.
- **Checksum** stability across baseline/optimized runs and repeated iterations.
- **Plan equivalence**: `--reference-check=off|sampled|full` builds an independent serial reference plan and compares groups, members, offsets, reads/writes, weights, and KV inverse. On mismatch the runner fails closed.
- **CPU unit tests**: planner mapping/corruption, decision merge/weight/KV/scheduling/fault injection, parallel equivalence, and plan cache.
- **Sanitizers**: ASan/UBSan (and earlier TSan checks) are run on CPU tests before real-NPU validation.

## Real-NPU setup

- Hardware: `Ascend910_9362`, NPU 6, 2 chips, 20 AICore per chip @1650 MHz, 64 GB HBM; CANN 9.2.0; compilation architecture `dav-2201`.
- Workloads are generated from real model metadata/weights/routing/Trie/descriptors via scripts in `scripts/`.
- Each runner prints a JSON object per repeat/iteration; reports aggregate p50/p95 or representative steady-state values as specified in the relevant report.
- Warmup iterations are excluded from steady-state metrics unless explicitly noted (e.g., `prepare_ms` is a one-time setup cost).

## Strategy comparison protocol

For planner/cost sweeps:

- Use the same input, routing, chunk, row limit, and worker pool across compared strategies.
- Compare paired runs (same iteration index) and report median plus confidence intervals when sampling noise matters.
- Use `--row-limit 0` vs bounded limits as separate scenarios; changing both shape and limit confounds attribution.
- Keep `auto` thresholds calibrated per target host; uncalibrated hosts fall back serial.
- Record `planner_reason`, workers/tasks, relations/groups, and all phase timings in JSON.

## Host vs E2E reporting

- Prefer Host pre-NPU/span deltas to demonstrate Host optimization.
- Show E2E only with device/transport context and note overlap effects.
- For async overlap, report both Host span and throughput, and state buffer count/stream policy.
- Never present static-graph Host submit time as equivalent to dynamic relation planning cost; GE baseline reports generally exclude dynamic planning and graph loading.

## Reproducing results

Reference commands are documented in [Quick Start](../getting-started.md) and [Relation Exec](../guides/relation-exec.md). Full report files:

- `reports/consolidated_results.md`
- `reports/relation_execution_npu_validation.md`
- `reports/relation_decision_validation.md`
- `reports/planner_agg_validation.md`
- `reports/moe_long_sequence_1m_validation.md`
- `reports/async_overlap_validation.md`
- `reports/multitower_async_validation.md`
- `reports/constrained_beam_relation_validation.md`
- `reports/final_supplement_validation.md`
- `reports/ge_baseline_validation.md`
