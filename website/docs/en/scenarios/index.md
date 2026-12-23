---
title: "Scenario Experiment Tracking"
description: "Strict experiment archive by real scenario: strong baselines, validation protocol, status and boundaries."
---

# Scenario Experiment Tracking

This chapter archives strict experiments by real application scenario as a tracking entry. All claims use **FP32**, **CPU Host + NPU execution**, **Cold/Steady dual protocol**, validation outside timing, and explicit marking of unmeasured items.

## Scenario status overview

| Scenario | Status | Strong baseline | Current conclusion | Record |
|---|---|---|---|---|
| NeuralOperator GNO (AI4S) | **Closed loop / extending** | native / cached-nbr / vectorized | KGE C++ vs vectorized baseline Cold 4.8x/2.1x, Steady 4.3x/3.0x | [GNO scenario](ai4s-gno.md) |
| OpenFold / AlphaFold module (AI4S) | **Module validated / full AF2 not run** | PyTorch/torch_npu module | real Evoformer module NPU and CPU validation pass; full pipeline limited by databases/JAX | [OpenFold scenario](ai4s-openfold.md) |
| MoE / multi-tower (incl. 1M) | **Validated** | ACLNN eager / GE baseline | Host submit 3.6-13x; steady E2E 1.1-1.4x; 1M 1.02-1.06x | [MoE/KV/Beam scenario](moe-kv-beam.md) |
| KV (shared/direct/max) | **Validated** | eager baseline / GE | significant KV Host/E2E gains; plan cache amortized 0.198ms | [MoE/KV/Beam scenario](moe-kv-beam.md) |
| Constrained Beam | **Validated (negative control)** | eager baseline / GE | Host roughly tied; GE single MatMul has no structural gain | [MoE/KV/Beam scenario](moe-kv-beam.md) |
| FNO (AI4S) | **Operator boundary** | torch_npu | FNO NPU hits `torch.fft.fftshift` internal assert; recorded as operator boundary | [GNO scenario](ai4s-gno.md) |

## Unified protocol

- precision: all input/weight/op/output FP32;
- real path: CPU Host orchestration + NPU execution;
- Cold: input pack/H2D + execute + sync + output D2H;
- Steady: resident input/weight/plan, output D2H remains; plan_ms separate;
- strong baseline first: never claim speedup only vs weak fallback;
- validation outside timing, record max_err and validation_ok;
- every experiment records commit, config, result JSON fields and boundaries/failures.


## Weak / strong baseline labeling

- **GNO**: records `native` (weak), `cached_nbr` (medium), and `vectorized` (strong). Final claims use only the `vectorized` strong baseline; the weak-to-strong gap mainly comes from eliminating neuralop Python per-query `segment_csr` fallback and is not equivalent to KGE Host orchestration gain. See [GNO scenario](ai4s-gno.md).
- **MoE / KV / Beam**: ACLNN eager / GE baseline are used as strong baselines; weak fallback numbers are not used as final conclusions. See [MoE/KV/Beam scenario](moe-kv-beam.md).
