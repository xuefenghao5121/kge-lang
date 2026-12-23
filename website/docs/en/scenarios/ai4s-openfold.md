---
title: "OpenFold / AlphaFold Real Module Scenario"
description: "Real OpenFold Evoformer module forward on Ascend NPU, numerical validation and full-pipeline boundaries."
---

# OpenFold / AlphaFold Real Module Scenario

## Subject

- Real source: `aqlaboratory/openfold`;
- Modules: `TriangleMultiplicationOutgoing` (Evoformer triangle multiplicative update), `PairTransition` (pair transition MLP);
- Missing optional CUDA extension `attn_core_inplace_cuda` stubbed; FP32.

## Results

| Module / config | Device | Host | E2E | validation |
|---|---|---:|---:|---|
| TriangleMultiplicationOutgoing (c_z16,c_hidden8,nres32) | CPU | 1.80ms | 1.81ms | output finite |
| TriangleMultiplicationOutgoing (c_z8,c_hidden4,nres16) | NPU | 0.640ms | 0.677ms | CPU-vs-NPU max_err=0.0, ok |
| PairTransition | CPU/NPU | pending | pending | pending |

## Conclusions and boundaries

- real OpenFold module NPU forward runs and passes same-weight/same-input CPU reference comparison;
- full AlphaFold/OpenFold end-to-end requires multi-TB databases, weights and full JAX/PyTorch stack, not run as a reproducible benchmark here;
- Evoformer modules are dense pair/attention dominated with limited relation-centric space, tracked as a potential negative-result scenario.

## Key files

- `scripts/bench_ai4s_openfold.py`
- reports: `reports/backend_contract_validation.md` / `reports/en/backend_contract_validation.md`
