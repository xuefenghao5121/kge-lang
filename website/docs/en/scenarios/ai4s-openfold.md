---
title: "OpenFold / AlphaFold real-module scenario"
description: "Real OpenFold modules on Ascend NPU: execution, numerical validation and same-backend performance."
---

# OpenFold / AlphaFold real-module scenario

## Scope and implementation

- Real source: `aqlaboratory/openfold`; test input: `tests/test_data/features.pkl` (59 residues).
- Validated modules:
  - `PairTransition`
  - `TriangleMultiplicationOutgoing`
  - `TriangleAttention`
  - `EvoformerSmallStack` (simplified pair-attention/MLP stack with 21 primitives; not full `EvoformerBlock/Stack`)
- Execution paths:
  - **KGE+ACLNN**: `ModuleTemplate` → `ScenarioPlan` → `PrimitiveInterpreter` + handlers → ACLNN;
  - **KGE+GE**: GE ES GraphBuilder adapters (standalone GE graph path, not shared GE lowering/interpreter);
  - All results: FP32, real Ascend NPU; CPU reference validation is outside timing.
- Boundary: full AlphaFold/OpenFold end-to-end inference requires databases, weights and the full JAX/PyTorch stack and is out of scope.

## Validation and timing protocol

- **Steady**: post-warmup median/min in the same process; timing covers only `execute + stream sync` (GE: graph execution + sync). Weight/input preparation, graph build, cleanup, output copy and validation are outside timing.
- **Cold**: fresh-process first execution. ACLNN cold is split into `cold_execute_ms` / `cold_sync_ms`; about 500ms is first-time ACLNN operator initialization/loading, not pure model compute. Multi-protein `cold_ms_sum` is dominated by per-group subprocess initialization and is not a pure model-compute cold metric.
- **Same backend**: ACLNN direct baseline vs KGE+ACLNN; GE individual baseline vs KGE+GE grouped/padded. Cross-backend numbers are coverage references only.

## PairTransition / TriangleMultiplicationOutgoing

Real OpenFold modules (N=59), multi-protein `[59,59,48,48,32,32]`, formal ScenarioPlan + ACLNN batch/mask execution; all validations pass (max_err≤1e-8). Current-runtime multi-protein table (FP32, ms/iter, sum of per-group steady):

| Module | Strategy | PyTorch/torch_npu baseline | KGE+PyTorch | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE |
|---|---|---:|---:|---:|---:|---:|---:|
| PairTransition | individual | 2.116 | 2.116 | 3.797 | 3.797 | 2.502 | - |
| PairTransition | grouped_by_length | 2.116 | 1.609 | 3.797 | 4.062 | 2.502 | 2.319 |
| PairTransition | padded_batch | 2.116 | **0.873** | 3.797 | **0.711** | 2.502 | **0.944** |
| TriangleMultiplicationOutgoing | individual | 4.326 | 4.326 | 9.950 | 9.950 | 2.562 | - |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326 | 2.759 | 9.950 | 7.016 | 2.562 | 1.860 |
| TriangleMultiplicationOutgoing | padded_batch | 4.326 | **1.326** | 9.950 | **4.815** | 2.562 | **1.099** |

Notes: GE multi-protein validation max_err≈1e-6; PyTorch/ACLNN/GE are different backend implementations, so compare performance only within the same backend.

## TriangleAttention

Real OpenFold `TriangleAttention` (`c_in=16, c_hidden=4, no_heads=4`, 28 primitives; template/HandlerRegistry/ScenarioPlan/ACLNN/GE integrated). Single protein `N=59`, FP32, `warmup=3, iters=10`:

| Path | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 511.69 | 8.99 | 8.44 | max_err=1.49e-8, ok |
| ACLNN direct baseline | 515.30 | 8.58 | 8.53 | max_err=1.49e-8, ok |
| GE adapter (single) | - | ~0.97–1.02 | - | max_err=5.07e-7, ok |

Multi-protein `[59,59,48,48,32,32]`, ACLNN same backend (FP32, `warmup=2, iters=5`; `cold_ms_sum` includes per-group fresh-process ACLNN init):

| Path/strategy | groups | steady median sum | steady min sum | cold sum | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline (individual) | 6 | 43.72ms | 39.95ms | 3074.51ms | 1.49e-8, ok |
| KGE+ACLNN individual | 6 | 45.39ms | 41.73ms | 3076.97ms | 1.49e-8, ok |
| KGE+ACLNN grouped_by_length | 3 | 35.98ms | 35.90ms | 1549.22ms | 1.49e-8, ok |
| KGE+ACLNN padded_batch | 1 | **33.20ms** | **33.11ms** | **537.94ms** | 1.49e-8, ok |

GE multi-protein same backend (`iters=5`; `cold` is first graph run after graph build; `graph_build` reported separately):

| Strategy | groups | steady median sum | steady min sum | cold sum | graph build sum | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.562ms | 4.678ms | 1897.96ms | 98.15ms | 5.07e-7, ok |
| KGE+GE grouped_by_length | 3 | 2.784ms | 2.399ms | 611.78ms | 9.17ms | 5.07e-7, ok |
| KGE+GE padded_batch | 1 | **0.932ms** | **0.926ms** | **222.76ms** | **2.73ms** | 5.07e-7, ok |

## EvoformerSmallStack

Simplified 21-primitive pair-attention + MLP stack built from OpenFold `LayerNorm`/`Linear` primitives (not full EvoformerBlock). `N=59, B=1, C=16, Ch=8`, FP32, `warmup=3, iters=10`:

| Path | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 503.03 | 4.47 | 4.46 | max_err=3.81e-6, ok |
| ACLNN direct baseline | 514.69 | 4.48 | 4.47 | max_err=3.81e-6, ok |
| GE adapter (single) | - | ~0.93 | - | max_err=3.81e-6, ok |

Multi-protein ACLNN same backend (`warmup=2, iters=5`):

| Path/strategy | groups | steady median sum | steady min sum | cold sum | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline (individual) | 6 | 22.36ms | 22.30ms | 3033.14ms | 3.81e-6, ok |
| KGE+ACLNN individual | 6 | 22.41ms | 22.33ms | 3038.05ms | 3.81e-6, ok |
| KGE+ACLNN grouped_by_length | 3 | 17.43ms | 16.48ms | 1514.39ms | 3.81e-6, ok |
| KGE+ACLNN padded_batch | 1 | **9.97ms** | **9.93ms** | **530.68ms** | 3.81e-6, ok |

GE multi-protein same backend (`iters=5`):

| Strategy | groups | steady median sum | steady min sum | cold sum | graph build sum | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.553ms | 4.841ms | 2284.11ms | 234.03ms | 3.81e-6, ok |
| KGE+GE grouped_by_length | 3 | 2.785ms | 2.409ms | 528.80ms | 9.61ms | 3.81e-6, ok |
| KGE+GE padded_batch | 1 | **0.930ms** | **0.782ms** | **179.22ms** | **2.73ms** | 3.81e-6, ok |

## Conclusions and boundaries

- For single-protein dense modules, PrimitiveInterpreter/HandlerRegistry overhead is ≈0.3%; no significant single-protein orchestration gain.
- Multi-protein same-backend steady gains vs ACLNN direct individual: TriangleAttention ≈1.21×/1.32×, EvoformerSmallStack ≈1.28×/2.24×; GE grouped/padded vs individual ≈2×/6×.
- These gains come from relation grouping/batching and fewer execution groups/graph builds, not faster backend kernels; cross-backend numbers must not be attributed to orchestration gains.
- EvoformerSmallStack is a simplified validation module; full OpenFold EvoformerBlock/Stack and full AF2 pipeline are not covered.

## Key files

- Templates/plans: `cpp/adapters/ai4s/ai4s_templates.hpp`, `openfold_attention_plan.hpp`
- ACLNN handlers/runners: `openfold_handlers.hpp`, `openfold_attention_*`, `openfold_evoformer_small_*`, `kge_openfold_runner.cpp`, `kge_openfold_attention_real_runner.cpp`, `kge_evoformer_small_runner.cpp`
- GE adapters: `scripts/ge_openfold_adapter.py`, `scripts/ge_openfold_attention_adapter.py`, `scripts/ge_openfold_evoformer_small_adapter.py`
- Validation/performance scripts: `scripts/bench_ai4s_openfold_*.py`
