---
title: "NeuralOperator GNO Real Scenario"
description: "Strong-baseline experiments, Cold/Steady results, attribution and boundaries for real NeuralOperator GNO on Ascend NPU."
---

# NeuralOperator GNO Real Scenario

## Subject

- Real library: `neuraloperator/neuraloperator` `GNOBlock`;
- Config: `transform_type=nonlinear`, `pos_embedding_type=None`, `channel_mlp_non_linearity=F.silu`, `use_open3d_neighbor_search=False`, `use_torch_scatter_reduce=False`;
- Real path: CPU input -> H2D -> NPU forward -> sync -> D2H;
- Relation mapping: Host precomputes neighbor relation plan (`neighbors_index/row_splits`, query groups, shared channel_mlp weight binding); KGE C++/ACLNN executes shared MLP and Host segment sum.

## Strong baselines

1. `baseline_native`: real GNOBlock per-call neighbor_search + neuralop native `segment_csr` (Python per-query loop);
2. `baseline_cached_nbr`: cached CPU neighbor plan + same integral_transform, isolating neighbor-cache gain;
3. `baseline_vectorized`: cached neighbor plan + PyTorch vectorized gather/channel_mlp/`index_add_`, removing Python per-query loop; **final strong baseline**.

## Strict results (real NPU, FP32)

### Cold / Steady (optimized KGE vs vectorized strong baseline, aligned)

| Config | baseline cold / steady | KGE cold / steady | Cold speedup | Steady speedup | validation |
|---|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 0.657 / 0.550ms | **0.138 / 0.128ms** | **4.8x** | **4.3x** | max_err=0.0, ok |
| 512/256 hidden32 | 1.408 / 1.296ms | **0.677 / 0.438ms** | **2.1x** | **3.0x** | max_err=0.0, ok |

### Weak baseline and attribution (historical, not final claim)

- native baseline 128/64: 123.68ms; 512/256: 485.61ms;
- cached-neighbor baseline: 121.72 / 483.70ms (neighbor cache gain small);
- stage profiling: `neighbor_search` ~2.85ms, `integral_transform` with cached neighbors ~484.99ms;
- main bottleneck is neuralop native `segment_csr` Python per-query loop/small-op dispatch, not neighbor search or H2D;
- early 81x/7x numbers were vs weak native fallback and are **corrected**; final claims use vectorized strong baseline only.

## KGE optimization history

- v1: Host pack + ACLNN MLP + Host roundtrips, validated but slower than strong baseline;
- fixed small-shape workspace=0 async race (explicit sync before Host D2H), validation consistent;
- v2: device-side ACLNN `Cat` appends ones column, removing hidden Host roundtrips;
- single-stream async MatMul/Silu/Cat submission, one final sync;
- result: beats vectorized baseline in both Cold and Steady.

## Boundaries / tracking items

- Host segment sum still C++ Host reduction (thread-parallel attempt regressed due thread overhead and was reverted);
- dynamic topology (coordinate/neighbor changes) incremental relation plan validation pending;
- larger scale and multi-relation-group scheduling to continue.

## Reproduce

```bash
python3 scripts/bench_ai4s_gno_cpp.py \
  --neuralop-source /tmp/no_deps \
  --device npu \
  --points 512 --queries 256 --channels 3 --hidden 32 \
  --warmup 1 --iters 3 --out-json /tmp/gno.json
```


## Closure addendum: dynamic topology, scale and component breakdown (real NPU, FP32)

### Dynamic topology (recompute neighbor relation plan per snapshot)
`scripts/bench_ai4s_gno_dynamic.py`, 128/64 hidden16:
- 2 snapshots: `avg_plan_ms=2.788ms` (snapshot1 0.866ms), KGE cold/steady ~0.951/0.948ms, `avg_kge_total_cold=3.739ms`; baseline vectorized E2E ~1.015ms;
- validation max_err=7.15e-7, ok;
- conclusion: with dynamic topology Host neighbor-plan recompute dominates; KGE total is slower than strong baseline here, so static-reuse gains cannot be extrapolated to dynamic topology; incremental relation-plan update is the next step.

### Scale-up (1024/512 hidden32)
| Path | cold | steady | validation |
|---|---:|---:|---|
| vectorized baseline | 6.127ms | 4.937ms | ok |
| KGE C++ | 8.812ms | **4.814ms** | max_err=0.0, ok |

- steady KGE is slightly faster (~1.03x), cold is slower due to Host pack/H2D; Host cold data preparation needs optimization at larger scale.

### Component breakdown (128/64, single KGE run)
- `device_ms~0.90ms` (ACLNN MLP/Cat/Silu);
- `d2h_ms~0.015ms`;
- `reduce_ms~0.010ms` (Host segment sum only ~1%);
- conclusion: Host segment sum is not the bottleneck; device op execution dominates, and dynamic-scenario extra cost is Host relation-plan recomputation.


## Weak vs strong baseline comparison differences (must be distinguished)

The three baselines have different implementation boundaries and must not be mixed:

| Baseline | Per-call neighbor_search | Reduction | Nature |
|---|---|---|---|
| `baseline_native` (weak) | yes (NPU) | neuralop native `segment_csr`: Python per-query `einsum` loop | real default implementation with heavy Python-fallback overhead |
| `baseline_cached_nbr` (medium) | no (cached CPU neighbors) | still Python per-query `segment_csr` | isolates neighbor-cache gain only |
| `baseline_vectorized` (strong, final acceptance) | no (cached CPU neighbors) | PyTorch vectorized gather + MLP + `index_add_` | removes Python per-query loop; final strong baseline |

### Same-config numeric comparison (real NPU, FP32)

| Config | `native` weak | `cached_nbr` medium | `vectorized` strong | KGE C++ | weak -> strong gap | KGE vs strong |
|---|---:|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 123.68ms | 121.72ms | **0.657ms cold / 0.550ms steady** | **0.138 / 0.128ms** | ~**188x** | **4.8x / 4.3x** |
| 512/256 hidden32 | 485.61ms | 483.70ms | **1.408ms cold / 1.296ms steady** | **0.677 / 0.438ms** | ~**345x** | **2.1x / 3.0x** |
| 1024/512 hidden32 | — | — | **6.127ms cold / 4.937ms steady** | **8.812 / 4.814ms** | — | Cold **0.70x (slower)**; Steady **1.03x (limited)** |

### Conclusions

- `cached_nbr` only saves a small neighbor-search amount (~1-2ms) vs `native`; not the main difference;
- the ~188-345x weak-to-strong gap comes mainly from eliminating the neuralop Python per-query `segment_csr` loop / many small-op dispatches;
- therefore early 81x/7x numbers against the weak baseline are not KGE Host orchestration claims; final results only use the aligned `baseline_vectorized` strong baseline;
- at 1024/512 scale and dynamic topology, KGE steady gain narrows to ~1.03x and Cold is slower; this applicability boundary is recorded honestly.
