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
