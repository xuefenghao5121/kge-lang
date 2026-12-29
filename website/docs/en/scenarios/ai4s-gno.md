---
title: "NeuralOperator GNO scenario"
description: "Real NeuralOperator GNO on Ascend NPU: strong baseline, Cold/Steady results and boundaries."
---

# NeuralOperator GNO scenario

## Scope

- Real library: `neuraloperator/neuraloperator` `GNOBlock`;
- Config: `transform_type=nonlinear`, `pos_embedding_type=None`, `channel_mlp_non_linearity=F.silu`, `use_open3d_neighbor_search=False`, `use_torch_scatter_reduce=False`;
- Path: CPU input → H2D → NPU forward → sync → D2H;
- Relation mapping: host precomputed neighbor plan (`neighbors_index/row_splits`, query grouping, shared channel_mlp weight binding); KGE C++/ACLNN executes shared MLP and host segment sum.

## Baseline definitions

- `baseline_vectorized`: neighbor plan reuse + PyTorch vectorized gather/channel_mlp/`index_add_`; **final strong baseline**;
- `baseline_native` / `baseline_cached_nbr`: attribution only, not used for gain claims (the gap is mainly neuralop's per-query `segment_csr` fallback).

## Real-device results (FP32)

### Cold / Steady

| Config | baseline cold / steady | KGE cold / steady | Cold speedup | Steady speedup | validation |
|---|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 0.657 / 0.550ms | **0.138 / 0.128ms** | **4.8×** | **4.3×** | max_err=0.0, ok |
| 512/256 hidden32 | 1.408 / 1.296ms | **0.677 / 0.438ms** | **2.1×** | **3.0×** | max_err=0.0, ok |
| 1024/512 hidden32 | 6.127 / 4.937ms | 8.812 / 4.814ms | <1× | ≈1.03× | max_err=0.0, ok |

### Dynamic topology (recompute neighbor plan per snapshot)

- 2 snapshots: total cold 3.739ms (plan 2.788ms), slower than the strong baseline; incremental plan is not yet complete.
- Conclusion: static topology has clear gains; dynamic topology needs incremental/cached relation planning before evaluation.

## Boundaries and follow-ups

- Host segment sum is still a C++ host reduction; thread-parallel attempt regressed due to thread overhead and was not committed;
- GNO GE coverage and dynamic-topology incremental relation plan remain pending;
- FNO NPU hits the `torch.fft.fftshift` operator boundary; no fabricated result;
- Reproduction: `scripts/bench_ai4s_gno_cpp.py`, `scripts/profile_ai4s_gno.py`, `scripts/bench_before_after_npu.py`.
