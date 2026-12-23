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


## OpenFold test fixture (real features.pkl) real-device results

Added `scripts/bench_ai4s_openfold_fixture.py`, loading OpenFold `tests/test_data/features.pkl` real fixture to build pair input and run real OpenFold Evoformer modules (NPU, FP32, strict CPU-vs-NPU validation):

Fixture: 59 residues, 8 templates, 7435 MSA rows.

| Module | Host | E2E | CPU-vs-NPU max_err | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing (c_z16,c_hidden8) | 1.042ms | 1.322ms | 0.0 | ok |
| PairTransition (c_z16,n=2) | 0.922ms | 0.933ms | 0.0 | ok |

- Note: fixture-derived pair input from real OpenFold test data, not full AF2 database/pipeline;
- PairTransition NPU strict result now added;
- Next: use fixture for multi-protein/dynamic-residue scenarios to evaluate relation grouping/shared-weight opportunities; record negative result if dense-dominated.


## Multi-protein / variable residue-length scenario (OpenFold fixture)

Added `scripts/bench_ai4s_openfold_multi.py`: derives 6 variable-length proteins from real OpenFold feature fixture (`lengths=[59,59,48,48,32,32]`, 3 length relation groups, max=59):
- `baseline_individual`: one call per protein (6 launches, no padding);
- `padded_batch`: pad to 59 and run one batch (1 launch, padding waste);
- `kge_grouped`: group by exact residue length, shared weights, one batch call per group (3 launches, no padding).

Real NPU results (FP32, all validations pass):
| Module | individual | padded_batch | kge_grouped | Conclusion |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | padded batch fastest; KGE grouped second; launch consolidation beats small padding waste |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | individual fastest; lightweight module makes grouping/batching Host overhead dominate |

Conclusion (relation-centric boundary):
- for variable-length proteins, do not hardcode grouping or padding batch;
- CostModel must choose individual / padded / grouped ExecutionPlan using `launch cost vs padding compute waste vs group count`;
- recorded as honest OpenFold negative/boundary evidence, not fabricated universal gain; next integrate this cost-based strategy selection into KGE Host orchestration.
