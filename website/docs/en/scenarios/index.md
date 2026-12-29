---
title: "Scenarios"
description: "KGE-LANG scenario status, unified experimental protocol and relation contracts."
---

# Scenarios

## Status overview

| Scenario | Validation scope | Current conclusion | Page |
|---|---|---|---|
| MoE / multitower / KV / Beam | ACLNN/GE 2×2, Host orchestration, separate KV plan | Same-backend gains and negative results recorded under one protocol; KV GE baseline is the strong path | [MoE / KV / Beam](moe-kv-beam.md) |
| NeuralOperator GNO | Vectorized strong baseline, ACLNN, dynamic topology, scale | Clear steady gains at 128/64 and 512/256; dynamic topology/GE still pending | [GNO](ai4s-gno.md) |
| OpenFold / AlphaFold | PairTransition, Triangle, TriangleAttention, EvoformerSmallStack | Real-module ACLNN/GE validation and same-backend multi-protein results recorded | [OpenFold](ai4s-openfold.md) |

## Unified protocol

- FP32; Cold / Steady dual metrics; validation outside timing.
- Steady times only model/graph execution and synchronization; weight/input setup, graph build, cleanup, output copy and validation are excluded.
- Cold is fresh-process first execution. ACLNN cold is split into `cold_execute_ms`/`cold_sync_ms`; about 500ms is first-time ACLNN operator initialization, not pure model compute. Multi-protein `cold_ms_sum` is affected by number of groups/processes.
- Same-backend comparisons validate gains: ACLNN direct baseline vs KGE+ACLNN, GE individual baseline vs KGE+GE, PyTorch baseline vs KGE+PyTorch.
- Cross-backend comparisons validate coverage/replaceability only and must not attribute backend performance differences to orchestration.

## Strong / weak baselines

- GNO conclusions use only the `vectorized` strong baseline; `native`/`cached_nbr` are for attribution only.
- MoE / KV / Beam use ACLNN eager / GE baseline as strong baselines.
- OpenFold uses real OpenFold modules (CPU/NPU) and same-backend direct/GE baselines; no fabricated single-protein dense speedups.

## Relation contracts

- Relation types/fields are predefined by schema (op, weight/view, shape/layout, reads/writes, reducer, dependencies, mapping contract).
- Grouping/merging must be checked by template/rewrite + legality verifier (same op/weight/shape, no write conflict, padding-equivalent contract); scripts must not invent new relations.
- Main contracts/implementation: `cpp/adapters/ai4s/ai4s_relation.hpp`, `cpp/kge/core/progressive_relation.hpp`.
- Progressive hierarchy: `PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)` → `PrimitiveInterpreter` + `HandlerRegistry` → ACLNN/GE.

## Known boundaries

- MoE/multitower 1M GE: intentionally untested, not an acceptance target.
- NeuralOperator FNO NPU: `torch.fft.fftshift` operator boundary.
- Full OpenFold AF2 pipeline: database/JAX/weight boundary; only real modules/fixtures are validated.
- GNO dynamic-topology incremental planning and GE coverage remain pending.
