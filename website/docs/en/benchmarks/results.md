---
title: "Results"
description: "Measured Host pre-NPU, device, and end-to-end results on Ascend910_9362 with CANN 9.2.0."
---

# Benchmark Results

All numbers below are from real NPU reports in the repository (`reports/`). Host optimization results are reported separately from device/transport time.

## Scenario summary

| # | Scenario | Baseline vs KGE-LANG | Key conclusion |
|---:|---|---|---|
| 1 | Homogeneous dense decode (Qwen/OneRec) | Two-level 286.9 tok/s vs batching 283.4; equal-length B8 299.3 vs 310.7 | Known boundary; falls back to batching |
| 2 | OneRec-1.7B E2E | Python batching B8 213.5; Python multiprocess W8 95.3; C++ batching B8 310.7; two-level variable-length 286.9 tok/s | Matches strong batching; 3.01× vs Python W8, 2.06× vs Python batching |
| 3 | 15 dynamic scenarios (two-level packed vs padded batching) | 14/15 wins, 1.04–4.28×; dense decode falls back batching | Large gains for heterogeneous/padding-heavy workloads |
| 4 | Heterogeneous 3 weight groups (48 relations) | Packed 0.575 ms vs padded 3.133 ms (5.45×) | Grouping + no padding works |
| 5 | Real MoE component (111 relations) | Host span 0.56 ms vs grouped 2.68 / bucketed 2.70 ms (~4.8×); GE static graph Host submit 0.430 ms | Relation Host beats grouped/bucketed; GE has lower static submit but no dynamic planning |
| 6 | Real MoE 1M long sequence (2048 relations) | Host span 8.08 ms vs grouped 93.94 / bucketed 94.18 ms (11.6×); device wait ~125.6 ms | Host gain independent of device work |
| 7 | MoE 1M×4 async (8192 relations) | Host span 114–121 ms vs 1499/1509 ms (~12.4×); E2E 528.6 vs 1625/1707 ms; p50 throughput 7.76–7.93M vs 2.58/2.46M tok/s | Async hides Host work |
| 8 | Multi-tower 1M×4 async (6144 relations) | Host span 84.6 ms vs 1123.5/1122.7 ms (13.3×); E2E 526.7 vs 1250.5/1295.5 ms (2.37–2.46×) | Towers benefit similarly |
| 9 | Constrained Beam (OneRec SID Trie) | Host span 53.6 ms vs 790.4 ms (14.7×); E2E 58.7 vs 794.5 ms (13.5×); logits max error 0 | Real constrained beam on NPU |

## Relation decision and Host planning

| Scenario | Result |
|---|---|
| `relation_exec` 1M long workload parallel | W1→W8 plan 6.053→2.420 ms (2.50×), host_span 6.453→2.821 ms; checksum identical |
| Shared-weight 4 experts (`--planner decision`) | groups 4→1; launch 0.808–0.862→0.264–0.274 ms; Host span 0.858–0.918→0.329–0.350 ms (~2.6×) |
| Decision parallel sweep (fixed regression) | 4096 auto-serial 87.7µs; 16384 W4 250.4µs (1.30× vs pre-fix); 65536 W8 663.0µs (2.49×) |
| Plan cache 1024 tokens | plan 0.084–0.104→0.0024–0.0031 ms |
| Plan cache 1M long | plan 4.943→0.0006 ms; host_span 5.344→0.409 ms |
| Online planner cache 1M | plan 7.112→~0 ms; host_span 7.548→0.383 ms |
| Runtime reference check | `plan_equivalent=1` on optimized/cached plans, fail-closed on mismatch |

## KV device execution and binding

| Metric | Result |
|---|---|
| KV decision parallel (512×256 identical TiledUnion) | W1→W8 642.8→265.0 µs (2.43×); disjoint falls back direct |
| KV identical shared vs direct | shared launch 3.0 vs direct 6.2 ms; E2E 5.2 vs 9.0 ms |
| KV prepared binding direct | E2E 22.47→8.71 ms (2.58×) |
| KV prepared binding tiled | E2E 6.21→5.39 ms (~15%) |
| KV prepared binding shared | E2E 5.47→5.13 ms (~6%) |
| Guard invalidation | explicit rebuild, validation/checksum unchanged |

## MoE prepared binding

| Workload | Mode | binding_groups | `host_pre_npu_ms` | Validation |
|---|---|---:|---:|---|
| Short (1024 tokens) | regular | 0 | 2.289 | 10240/10240, checksum stable |
| Short (1024 tokens) | prepared | 4 | 2.183 | same |
| Short decision | prepared | 4 | 2.353 | 10240/10240, checksum stable |
| 1M long | regular | 0 | 963.725 | 3145728/3145728, checksum stable |
| 1M long | prepared | 4 | **940.706** | same |
| Short `--row-limit 1` | regular | 0 | 2.226 | 5120/5120, checksum stable |
| Short `--row-limit 1` | prepared | 1024 | **1.959** | same |

## ResourcePlan and correctness

- Default workload metadata: 8288 bytes; budget 1 MB passes, budget 1 byte fails closed (exit 1).
- Mapping verified=true; bidirectional validation enabled.
- Full token checks pass across all reported workloads.
- Unit tests (`test_relation_plan`, `test_relation_decision`) pass; ASan/UBSan sweeps reported pass.

## Boundaries

- Results apply to the specified hardware/software (`Ascend910_9362`, CANN 9.2.0) and workloads; always re-measure on your target.
- Host planning optimizations are not claims about NPU kernel execution time.
- Homogeneous dense decode is explicitly excluded from relation-orchestration advantage claims.
- See individual reports in `reports/` for complete protocols, logs, and per-case details.
