---
title: "MoE / KV / Beam Strict Results"
description: "Strict FP32 dual-protocol results for MoE, multi-tower, KV, Beam and GE lowering."
---

# MoE / KV / Beam Strict Results

## Protocol

- all FP32;
- Cold includes input H2D; Steady keeps input resident with aligned output D2H;
- Host submit = pack + H2D + launch; plan_ms and GE load_ms separate;
- validation outside timing.

## E2E main table (FP32, ms/iter)

| Scenario | ACLNN baseline Cold | ACLNN baseline Steady | KGE+ACLNN Steady | KGE Host submit | GE baseline | KGE+GE |
|---|---:|---:|---:|---:|---:|---:|
| short MoE | 4.070 | 2.563 | **1.804** | 0.135 | 7.694 | 7.349 (1 stream) / 6.131 (2 streams) |
| shared-weight MoE | 3.959 | 2.370 | **2.128** | 0.040 | 7.619 | **4.499** (v3) |
| shared-weight multi-tower | 4.021 | 2.528 | **2.288** | 0.039 | 7.612 | **4.554** (v3) |
| MoE 1M | 4107.673 | 2224.009 | **2170.060** | — | untested | untested |
| multi-tower 1M | 3718.661 | 2349.386 | **2222.020** | — | untested | untested |
| Beam | 19.888 | 19.888 | **19.907** | 0.200 | 107.854 | 113.631 |
| KV identical sum | 33.397 | 33.397 | **1.043** | — | 0.209 | 0.162 exec + 0.988 plan (amortized 0.198) |
| KV disjoint sum | 32.703 | 32.703 | **1.746** | — | 0.206 | 0.223 exec + 1.400 plan |
| KV identical max | 31.970 | 31.970 | **0.640** | — | 0.206 | 0.161 exec + 0.975 plan |

## Key records

- Host submit speedups: short MoE 3.6x, shared MoE ~13x, shared multi-tower ~12.8x;
- 1M multi-tower 512 rows over 0.05 tolerance is FP32-vs-BF16-reference boundary, present in baseline too;
- GE 1M large-MatMul throughput is not an acceptance target, remains untested;
- rewrite/schedule/incremental cache Host capabilities documented in architecture/reports.


## 40. Full performance table after progressive refactor (current runtime, FP32)

Commit-level bisect confirmed: `fac73f1 -> 45e4ed2 -> 61fc8b0 -> 1141d5d -> eac2b26 -> current` all reproduce `sync_wait≈3.5ms / E2E≈4.9ms` on the current runtime; unmodified PyTorch baseline also moved from historical 2.56ms to ~5.0ms; `simple_add` remains 40.1us, confirming progressive/Host changes are not the cause and the slowdown concentrates in ACLNN/PyTorch FP32 MatMul execution. Table below is the complete current-runtime tracking table (historical stable table retained for comparison).

| Scenario | baseline cold | baseline steady | KGE E2E | KGE host submit | plan_ms | launch_ms | sync_wait_ms | d2h_ms | scatter_ms | validation | progressive verified/groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| moe | 4.726 | 5.008 | 4.825 | 0.144 | 0.092 | 0.143 | 3.247 | 1.022 | 0.412 | 1024/1024 | 1/14 |
| moe_shared | 5.594 | 5.015 | 4.873 | 0.050 | 0.099 | 0.050 | 3.030 | 1.533 | 0.259 | 1024/1024 | 1/5 |
| multitower_shared | 7.193 | 5.196 | 4.878 | 0.051 | 0.094 | 0.050 | 2.831 | 1.569 | 0.427 | 1024/1024 | 1/5 |
| moe_long (1M) | 4041.548 | 2289.450 | 2245.700 | 29.177 | 67.990 | 29.177 | 358.429 | 1432.620 | 425.473 | 1048576/1048576 | 1/14 |
| multitower (1M) | 3904.601 | 2301.739 | 2316.690 | 0.798 | 67.957 | 0.798 | 366.820 | 1520.880 | 428.190 | 1047552/1048576* | 1/11 |
| beam | 20.374 | — | 21.819 | — | — | — | — | — | — | 705536/705536 | 1/1 |
| kv_identical_sum | 33.168 | — | 4.097 | — | 1.020 | 3.155 | 5.011 | 0.029 | — | 512/512 | 1/2 |
| kv_disjoint_sum | 32.738 | — | 5.702 | — | 1.351 | 6.356 | 5.018 | 0.030 | — | 512/512 | 1/2 |
| kv_identical_max | 32.760 | — | 2.131 | — | 1.032 | 2.931 | 1.302 | 0.028 | — | 512/512 | 1/2 |

* 1M multi-tower 512 rows remain FP32-vs-BF16-reference tolerance boundary, also present in baseline.
Note: beam/KV baseline steady fields were not populated by the script this run (inputs resident; cold corresponds to steady boundary); all KGE scenarios have `progressive_plan_verified=1`.
