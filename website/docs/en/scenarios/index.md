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
| OpenFold / AlphaFold | PairTransition, Triangle, TriangleAttention, EvoformerSmallStack; ACLNN/GE strict 2×2 | T5 strict OF-GE-2x2: 28/28 passed with all direct-vs-lowered NPZ diffs 0.0 (CANN 9.3.0); real-module ACLNN/GE and historical multi-protein results recorded | [OpenFold](ai4s-openfold.md) |
| OpenFold GE Orchestration (OF-GE-Orch) | 4 modules × 7 variants × 5 ABBA rounds = 140 cells, 80 differentials, 140 relation ledgers and three-layer attribution | Output differentials 80/80 all `0.0`, same-strategy steady parity; the ~2×/6× physical grouping gain is not KGE-attributable; KGE auto selected `padded_batch` 20/20 with regret near zero (n=5 low-confidence); Host prepare is positive and reported separately (CANN 9.3.0) | [OpenFold GE Orchestration Benefit](openfold-ge-orchestration.md) |

## Unified protocol

- FP32; Cold / Steady dual metrics; validation outside timing.
- Steady times only model/graph execution and synchronization; weight/input setup, graph build, cleanup, output copy and validation are excluded.
- Cold is fresh-process first execution. ACLNN cold is split into `cold_execute_ms`/`cold_sync_ms`; about 500ms is first-time ACLNN operator initialization, not pure model compute. Multi-protein `cold_ms_sum` is affected by number of groups/processes.
- Same-backend comparisons validate gains: ACLNN direct baseline vs KGE+ACLNN, GE direct (`ge_direct_baseline`, legacy adapters) vs KGE+GE lowered (`kge_ge_lowered`, shared ScenarioPlan→GE lowering), PyTorch baseline vs KGE+PyTorch; in the T5 strict 2×2 the two GE paths are steady-parity with all NPZ diffs 0.0.
- Cross-backend comparisons validate coverage/replaceability only and must not attribute backend performance differences to orchestration.
- Orchestration benefit attribution separates strategy gain (manual/physical grouping), orchestration benefit (automatic decision/legality/fingerprints and same-strategy parity), and KGE net Host cost; OF-GE-Orch uses 5 ABBA paired rounds and reports round median/min/max with n (all n=5 marked low-confidence), keeping Host prepare separate from steady and never adding them.

## Strong / weak baselines

- GNO conclusions use only the `vectorized` strong baseline; `native`/`cached_nbr` are for attribution only.
- MoE / KV / Beam use ACLNN eager / GE baseline as strong baselines.
- OpenFold uses real OpenFold modules (CPU/NPU) and same-backend GE direct/lowered two-path baselines; no fabricated single-protein dense speedups.
- For OpenFold GE Orchestration (OF-GE-Orch), `ge_naive_individual` is the primary before baseline; `ge_manual_grouped_by_length` is a strategy ablation; `ge_manual_padded_batch` is a manual physical-strategy upper-bound ablation, **not the product baseline**, and cannot be used to claim KGE-only orchestration benefit.

## Relation contracts

- Relation types/fields are predefined by schema (op, weight/view, shape/layout, reads/writes, reducer, dependencies, mapping contract).
- Grouping/merging must be checked by template/rewrite + legality verifier (same op/weight/shape, no write conflict, padding-equivalent contract); scripts must not invent new relations.
- Main contracts/implementation: `cpp/adapters/ai4s/ai4s_relation.hpp`, `cpp/kge/core/progressive_relation.hpp`.
- Progressive hierarchy: `PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)` → `PrimitiveInterpreter` + `HandlerRegistry` → ACLNN/GE.
- OpenFold GE orchestration must distinguish **semantic relation groups** (`ScenarioPlan.groups[]`, the planning unit) from **physical execution groups** (derived by `plan_batches()` or legacy `legacy_groups()`, corresponding to one GE Graph/Session/run batch); semantic groups must not be called execution groups directly.
- Relation ledgers have two `ledger_source` values bound to paths: `kge_scenario_plan` (`path=kge_ge_lowered`, `progressive_plan_verified=1`, with plan/descriptor/lowering_map/plan_identity) and `observational_legacy_ge` (`path=ge_direct_baseline`, `progressive_plan_verified=0`, no primitive/semantic details, only execution groups/members/graph nodes/source_refs).

## Known boundaries

- MoE/multitower 1M GE: intentionally untested, not an acceptance target.
- NeuralOperator FNO NPU: `torch.fft.fftshift` operator boundary.
- Full OpenFold AF2 pipeline: database/JAX/weight boundary; only real modules/fixtures are validated.
- GNO dynamic-topology incremental planning and GE coverage remain pending.
