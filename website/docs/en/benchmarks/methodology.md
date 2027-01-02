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

## Orchestration benefit attribution protocol

OpenFold GE orchestration (OF-GE-Orch) uses three-layer attribution that separates strategy gain, orchestration decision/equivalence, and KGE Host cost, so physical grouping gains or Host costs are never written up as a KGE end-to-end speedup (full experiment: [OpenFold GE Orchestration Benefit](../scenarios/openfold-ge-orchestration.md) and [report](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md)):

| Layer | Comparison | Metric | Attribution boundary |
|---|---|---|---|
| ① Strategy gain | `ge_naive_individual` vs `ge_manual_<strategy>` | `strategy_gain = steady[naive] / steady[manual_<s>]` | equally available with manual/physical grouping, **not KGE-attributable** |
| ② Orchestration benefit | `kge_ge_manual_<s>` vs `ge_manual_<s>`; `kge_ge_auto` vs best direct manual that round | `same_strategy_parity = steady[direct] / steady[lowered]`; `decision_regret_ms = steady[auto] − min_s steady[direct_s]` | attributable to automatic decision, legality/fingerprint guarantees, and lowering equivalence; **no steady speedup claimed** |
| ③ KGE net Host cost | `kge_ge_manual_<s>` vs `ge_manual_<s>` | `kge_host_extra_ms = host_prepare[kge] − host_prepare[direct]` (`disjoint_top_level_v2`) | attributable planner/plan_load/lowering/graph/Session real cost; import/Session teardown artifacts must be stripped |
| ④ Auto-decision cost | `kge_ge_auto` vs `kge_ge_manual_<selected>` | `auto_plan_delta_ms = plan_ms[auto] − plan_ms[manual]` (including `planner_ms`, `planner_cold_plan_ms`) | attributable CostModel selection cost |
| ⑤ Reuse/overlap | stage two | plan/graph/session cache and async overlap | no claim before implementation/validation |

- **ABBA pairing**: direct and lowered variants of the same module, lengths, and `--warmup/--iters` run adjacent; round order alternates forward/reverse (e.g. rounds 1/4/5 forward, rounds 2/3 reverse) to cancel drift.
- **Round median and low confidence**: per round take the cell's `steady_median_ms_sum`, then report `median/min/max/n` across rounds; mark `low_confidence=true` when `n<5` or `n_samples<20`; do not add p-values/confidence intervals absent from the data, do not treat round-median p95 as an iteration sample, and do not draw conclusions from single/few-round differences.
- **decision regret**: the automatic strategy's `steady` delta against the best manual direct strategy that round; near zero only means it picked the optimum within that round's noise, and a negative value only means auto was slightly faster that round — not a robust speedup.
- **Missing/timeout**: if either side is `null`, the ratio is `null` and counted in `missing_pairs`; `timeout`, `rc≠0`, label-gate or ledger-gate failure makes the cell `status≠ok`, `ratio=null`, `failed_cells+1`, `summary.ok=false`; no interpolation and no dropping failures as success.
- **Host vs steady separation**: `host_prepare_ms` sums only disjoint top-level sequential windows (KGE: `planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`; direct: `graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`); nested fields (`plan_ms`, `plan_batches_ms`, `lowering_ms`, `lowering_body_ms`, `descriptor_validate_ms`, `internal_load_plan_ms`, `internal_plan_batches_ms`, `ge_es_import_ms`, `session_teardown_ms_sum`, `adapter_e2e_ms`) are not summed again; Host prepare, cold, H2D/D2H, and validation must not be added to steady to claim end-to-end speedup.
- **import/Session lifecycle artifacts**: lazy `ge.es` import must be stripped from the construction window and reported separately as `ge_es_import_ms`; old `Session` (with out/dev/stream) destruction must leave the window and be reported separately as `session_teardown_ms_sum`; align window semantics across both paths before comparing `kge_host_extra_ms`. The old T5 `kge_host_extra_ms` is not an attribution basis before O1a's `disjoint_top_level_v2` correction.

## Host vs E2E reporting

- Prefer Host pre-NPU/span deltas to demonstrate Host optimization.
- Show E2E only with device/transport context and note overlap effects.
- For async overlap, report both Host span and throughput, and state buffer count/stream policy.
- Never present static-graph Host submit time as equivalent to dynamic relation planning cost; GE baseline reports generally exclude dynamic planning and graph loading.
- OpenFold GE/orchestration reports must strip import/Session lifecycle artifacts: `ge_es_import_ms` and `session_teardown_ms_sum` are reported separately and never mixed into `graph_construct_ms_sum`/`graph_build_ms_sum` or `kge_host_extra_ms`; `graph_build_ms_sum` is `Session(...)` creation + `add_graph` (including GE runtime graph registration, not pure Python/CPU time).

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
