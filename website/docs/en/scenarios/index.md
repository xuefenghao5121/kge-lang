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


## AI4S relation schema / contracts (formal definition)

Added `cpp/adapters/ai4s/ai4s_relation.hpp` and `test_ai4s_relation.cpp`, formally defining two AI4S relation contracts:

### GraphNeighborRelation (GNO)
- fields: relation id, op, weight_storage/K/N/dtype/layout, points/queries/feature_dim/batch, neighbors_index, row_splits, reducer(sum/mean), padding_equivalent;
- validity: monotonic row_splits, end matches edge count, neighbor indices in range, valid weight/reducer/layout;
- fusion legality: same op, weight contract, feature_dim/reducer; scripts may not invent grouping by length/arbitrary rules.

### PairModuleRelation (OpenFold/AlphaFold)
- fields: relation id, module(triangle_multiplicative_update/pair_transition), weight_storage, c_z/c_hidden/nres/batch, dtype/layout, write_ids, padding_equivalent;
- validity: module/shape/weight/write ids non-conflicting;
- fusion legality: same module/weight/shape; different nres allowed only under explicit `padding_equivalent` contract.

### Current experiment classification
- GNO C++/ACLNN neighbor plan satisfies GraphNeighborRelation fields/index/weight contract, but execution remains a prototype;
- OpenFold `grouped_by_length_prototype` and multi-protein scripts remain fixture/ablation experiments, not formal KGE plans; formal grouped experiments must use the contract + rewrite/verifier + ExecutionPlan;
- unit test `test_ai4s_relation` passes contract validation, legal fusion, and illegal fusion checks (weight mismatch, different nres without padding contract).


## Progressive relation hierarchy refactor (POP-inspired, started)

Added `cpp/kge/core/progressive_relation.hpp` and `test_progressive_relation.cpp`, implementing L0-L3 relation hierarchy:

| Level | Structure | Contract/responsibility |
|---|---|---|
| L0 | `PrimitiveRelation` | minimal operation instance: op/weight/view/shape/reads/writes/reducer/deps/contract |
| L1 | `RelationGroup` | legality-checked grouping of compatible primitives: same op/weight/dtype/layout/reducer, no write conflict |
| L2 | `RelationModuleTemplate` / `RelationModuleInstance` | scenario module template/instance: primitive DAG + weight bindings + shapes/writes; expands to primitives |
| L3 | `ScenarioPlan` | module instances -> expanded primitives -> groups -> backend lowering contract |

Built-in templates: `MoEExpertMLP`, `KVUnionReduce`, `GNOBlock`, `PairModule`, `BeamLMHead`.
`expand_module_instance` expands GNOBlock to 7 primitive relations and PairModule to 5; `verify_scenario_plan` validates dependencies/groups/writes.
Unit test passes: GNO primitives=7, Pair primitives=5, scenario_verified=1.

Note: `GraphNeighborRelation/PairModuleRelation` in the legacy `ai4s_relation.hpp` are coarse module-level definitions and will migrate to this hierarchy; scenario scripts must reference module templates, not invent "relations".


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


## Evaluation principle: same-backend proves gains, cross-backend proves coverage

- **Same-backend comparison (gain validation)**: `PyTorch/torch_npu baseline vs KGE-LANG + PyTorch/torch_npu`, `ACLNN baseline vs KGE-LANG + ACLNN`, `GE baseline vs KGE-LANG + GE` (plus MoE/KV/Beam ACLNN baseline vs KGE+ACLNN and GE baseline vs KGE+GE). Only same-backend, same-precision, same-protocol deltas validate Host gains of the progressive relation-centric orchestration framework.
- **Cross-backend comparison (scenario coverage)**: the same scenario can execute on ACLNN and GE with the same ScenarioPlan/validation, demonstrating scenario coverage and backend substitutability; cross-backend performance differences must not be attributed directly to relation orchestration gains and must note implementation/precision/boundary differences.

All future scenario tables are split into two: same-backend gain table and cross-backend scenario coverage/backend matrix.
