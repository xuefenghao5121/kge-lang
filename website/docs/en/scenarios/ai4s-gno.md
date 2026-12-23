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
