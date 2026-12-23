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


## 41. Complete 2x2 current-runtime comparison (FP32, CPU Host + NPU)

Completed GE baseline and KGE+GE under the formal 2x2 principle (same NPU run, FP32; GE/KV plan boundaries separated):

| Scenario | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE | validation / notes |
|---|---:|---:|---:|---:|---|
| Short MoE | 5.008 steady / 4.726 cold | 4.825 | 10.552 | **8.817** | 1024/1024; GE baseline/GE KGE pass |
| Shared-weight MoE | 5.015 / 5.594 | 4.873 | 9.340 | **4.786** | 1024/1024; GE v3 shared plan fusion |
| Shared-weight multi-tower | 5.196 / 7.193 | 4.878 | 9.161 | **4.821** | 1024/1024; GE v3 shared plan fusion |
| MoE 1M | 2289.450 / 4041.548 | **2245.700** | untested | untested | 1048576/1048576 |
| Multi-tower 1M | 2301.739 / 3904.601 | **2316.690** | untested | untested | 1047552/1048576* |
| Beam | 20.374 cold | 21.819 | 117.567 | **111.968** | 705536/705536; GE single MatMul, no structural gain |
| KV identical sum | 33.168 cold | 4.097 | 0.838 exec | 0.950 exec (+ KV plan 1.02) | 512/512; KGE+GE plan separate |
| KV disjoint sum | 32.738 cold | 5.702 | not current | not current | 512/512 (historical retained) |
| KV identical max | 32.760 cold | 2.131 | not current | not current | 512/512 (historical retained) |

Notes:
- ACLNN/GE baselines and KGE measured on the current runtime; historical stable tables retained;
- GE baseline via real GE baseline script; KGE+GE via plan-driven adapter; KV GE exec and KGE plan reported separately;
- current GE baseline for short/shared MoE ~9-10.5ms; KGE+GE 4.8-8.8ms;
- GE 1M untested by established boundary; Beam GE remains single MatMul without structural gain;
- prior stable 2x2 numbers remain in earlier sections/report; this table is the same-runtime post-refactor comparison.


## 42. Fill missing 2x2 KV scenarios and AI4S scenario table

### KV current runtime completion (FP32, GE exec and KGE plan separate)
| Scenario | ACLNN baseline cold | KGE+ACLNN | GE baseline exec | KGE+GE exec | validation |
|---|---:|---:|---:|---:|---|
| KV identical sum | 33.168 | 4.097 | 0.838 | 0.950 (+ plan ~1.02) | 512/512 |
| KV disjoint sum | 32.738 | 5.702 | 0.922 | 0.934 (KGE plan separate) | 512/512 |
| KV identical max | 32.760 | 2.131 | 0.860 | 0.925 (KGE plan separate) | 512/512 |

### AI4S scenario table (strict strong baseline, not weak fallback)
| Scenario | Path / baseline | KGE+ACLNN | validation / status |
|---|---|---:|---|
| NeuralOperator GNO 128/64 hidden16 | vectorized strong baseline cold/steady **0.657 / 0.550ms** | KGE C++ cold/steady **0.138 / 0.128ms** (4.8x / 4.3x) | max_err=0.0, ok |
| NeuralOperator GNO 512/256 hidden32 | vectorized strong baseline **1.408 / 1.296ms** | KGE C++ **0.677 / 0.438ms** (2.1x / 3.0x) | max_err=0.0, ok |
| NeuralOperator FNO NPU | torch_npu FFT path | KGE not integrated | operator boundary: `torch.fft.fftshift` internal assert, no fabricated result |
| OpenFold TriangleMultiplicationOutgoing fixture | CPU/NPU real module baseline: host/e2e 1.042/1.322ms | formal primitive KGE plan not integrated | CPU-vs-NPU max_err=0.0, ok |
| OpenFold PairTransition fixture | CPU/NPU real module baseline: host/e2e 0.922/0.933ms | formal primitive KGE plan not integrated | CPU-vs-NPU max_err=0.0, ok |
| OpenFold multi-protein [59,59,48,48,32,32] | individual 4.087ms / padded batch 1.290ms / grouped_by_length_prototype 2.650ms (triangle); pair individual 2.105ms fastest | ablation only, not formal KGE plan | validation ok; negative/boundary evidence |
| MoE/Multi 1M GE | — | — | **untested**: GE 1M large-MatMul out of acceptance boundary (not an omission) |

Note: AI4S currently has no GE backend comparison; GNO/OpenFold KGE paths are ACLNN/C++ prototypes; OpenFold formal primitive RelationModule -> ScenarioPlan execution integration is not complete, so grouped KGE results are not fabricated.


## 43. Scenario completion: OpenFold multi-protein full table and KV plan_ms

### OpenFold multi-protein variable-length full table (real fixture, NPU, FP32)
Lengths `[59,59,48,48,32,32]` (6 proteins, 3 length groups, max59):

| Module | individual | padded_batch | grouped_by_length_prototype | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | ok |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | ok |

Note: `grouped_by_length_prototype` remains an ablation, not a formal KGE plan; optimal strategy differs by module (triangle prefers padded batch, pair prefers individual), requiring CostModel selection over formal PairModuleTemplate instance groups.

### KV GE current-runtime plan_ms (separate)
| Scenario | GE baseline exec | KGE+GE exec | KGE plan_ms |
|---|---:|---:|---:|
| KV identical sum | 0.838ms | 0.950ms | 1.020ms |
| KV disjoint sum | 0.922ms | 0.934ms | 1.367ms |
| KV identical max | 0.860ms | 0.925ms | 1.016ms |

### Scenarios still explicitly marked as boundaries
- MoE 1M / multi-tower 1M GE: untested by established boundary (not an acceptance metric, not an omission);
- NeuralOperator FNO NPU: real `torch.fft.fftshift` operator boundary failure;
- OpenFold full AF2 pipeline: database/JAX/weight dependency boundary; only real module/fixture benchmarks;
- OpenFold formal KGE primitive ScenarioPlan execution: not integrated yet; no fabricated grouped KGE gains.


## 44. KV scenario: GE baseline itself is a strong path

Current-runtime KV comparison:

| Scenario | ACLNN baseline | KGE+ACLNN | GE baseline exec | KGE+GE exec | KGE plan |
|---|---:|---:|---:|---:|---:|
| identical sum | 33.168 | 4.097 | **0.838** | 0.950 | 1.020 |
| disjoint sum | 32.738 | 5.702 | **0.922** | 0.934 | 1.367 |
| identical max | 32.760 | 2.131 | **0.860** | 0.925 | 1.016 |

Conclusions:
- GE baseline is already a batched `Gather + Reduce` single-graph path; device execution is near optimal; KGE+GE exec is slightly slower/tied, and KGE plan (1.0-1.37ms) is separate, so total accounting is clearly worse than GE baseline;
- ACLNN baseline is slow because of the PyTorch per-relation loop; it must not be used to judge backend superiority vs GE;
- for KGE to add KV value, the relation plan must be amortizable (stable snapshot, plan cache hit) AND shared union must actually reduce device work; otherwise direct GE baseline is better;
- therefore KV is currently classified as "GE strong baseline leads"; do not overstate KGE+GE gains.
