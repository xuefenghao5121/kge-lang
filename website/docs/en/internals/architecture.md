---
title: "Architecture overview"
description: "KGE-LANG relation-centric layers, progressive plans, backend contracts and extension points."
---

# Architecture overview

## 1. Positioning

KGE-LANG is a **relation-centric host orchestration framework**. Model execution is decomposed into verifiable relations/primitives; host-side planning, grouping, rewriting and execution plans orchestrate them before lowering to ACLNN/GE. The core framework is separate from model adapters.

- Core: relation representation, legality/fusion rules, template instantiation, ScenarioPlan, PrimitiveInterpreter, HandlerRegistry, backend contracts.
- Adapters: templates, weight bindings, strategies and IO for OpenFold, GNO, MoE/KV/Beam.
- Backends: ACLNN and GE; execute kernels/graphs only and do not carry model semantics.

## 2. Layer structure

```text
Scenario / Model Adapter
        ↓  ModuleTemplate / ModuleInstance / weights / IO
Relation Representation (L0 PrimitiveRelation)
        ↓  legality / grouping / rewrite
Relation Group (L1) → ModuleTemplate/Instance (L2) → ScenarioPlan (L3)
        ↓
PrimitiveInterpreter + HandlerRegistry
        ↓
Backend Contract (ACLNN / GE)
```

Source layout:

- `cpp/kge/core/`: relation schema, template registry, ScenarioPlan, interpreter, handler registry, decision/cost/cache foundations;
- `cpp/kge/backends/aclnn/`: shared ACLNN backend (`Eng`/`MTensor`/`Lin` + handlers);
- `cpp/adapters/ai4s/`: OpenFold/GNO templates, handlers, runners;
- `cpp/adapters/qwen/`: MoE/KV/Beam templates, runners;
- `cpp/kge/core/tests/`: relation contract, template/interpreter, handler and plan tests.

## 3. Progressive relation hierarchy

| Level | Structure | Responsibility |
|---|---|---|
| L0 | `PrimitiveRelation` | Minimal operation instance: op, role, weight/view, shape/layout, reads/writes, reducer, deps, contract |
| L1 | `RelationGroup` | Legal grouping of compatible primitives: same op/weight/dtype/layout/reducer, no write conflict, etc. |
| L2 | `RelationModuleTemplate` / `RelationModuleInstance` | Scenario module template/instance: primitive DAG, weight bindings, shapes/writes; expands to primitives |
| L3 | `ScenarioPlan` | module instances → expanded primitives → groups → backend lowering contract |

Principles:

- Relations are predefined contracts; scripts must not invent them;
- Grouping/fusion must pass rules and verifier (op/weight/shape, no write conflict, padding-equivalent contract);
- Template definitions live in adapters, not core; core provides schema/registry/interpreter only.

## 4. Execution model

- `ModuleTemplateRegistry` registers templates; `expand_module_instance` expands instances into primitives;
- `verify_scenario_plan` checks primitive/group/dependency/write legality and fails closed;
- `PrimitiveInterpreter` executes the DAG in topological order;
- `HandlerRegistry` dispatches by `OpKind:role`; `missing_for()` checks missing handlers before execution;
- Handlers can use the shared ACLNN backend or adapter-specific implementations (GE graph building);
- Execution results include outputs, per-primitive timing and errors; `e.collect()` recycles ACLNN executors/workspaces after stream sync.

## 5. Current AI4S scenarios

- **OpenFold**: PairTransition, TriangleMultiplicationOutgoing, TriangleAttention (28 primitives), EvoformerSmallStack (21 primitives, simplified stack); ACLNN interpreter plus two GE paths — the legacy GE GraphBuilder direct baseline (`ge_direct_baseline`) and the ScenarioPlan JSON → Python GE lowering → lowered scenario adapter (`kge_ge_lowered`, with `--auto`); real `features.pkl` fixture CPU-vs-NPU validation; multi-protein individual/grouped/padded. The T5 strict OF-GE-2x2 (CANN 9.3.0, commit `2c3032d`) passed 28/28 with all direct-vs-lowered NPZ diffs 0.0; the OF-GE-Orch five ABBA rounds (CANN 9.3.0, base `a4d78aee` plus a dirty snapshot, run `orch-full-20270101T0632Z-a4d78ae`) produced 140 cells, 80 differentials and 480 direct-vs-lowered NPZ pairs all at `0.0`, 80/80 `structure_ok=true`, and an O5 PASS verdict: same-strategy steady parity; the ~2x/6x physical grouping gain is equally available with manual direct strategies and is not KGE-attributable; median KGE Host prepare is positive (about +9 to +77ms). Plan/graph/session cache and H2D/run/D2H async overlap (`kge_ge_cached_async`) are **not implemented or validated**; the fixed six-instance fixture and four small modules do not extrapolate to full OpenFold/AF2 end-to-end, and no KGE-specific E2E speedup is claimed.
- **GNO**: host neighbor relation plan, shared channel_mlp, ACLNN execution; vectorized strong baseline comparison.
- Full OpenFold EvoformerBlock/Stack and AF2 pipeline are out of current scope.

## 6. Performance validation protocol

- FP32; Cold/Steady dual metrics; validation outside timing;
- Steady times execution and sync only; weight/input setup, graph build, cleanup and output copy excluded;
- ACLNN cold is split into `cold_execute_ms`/`cold_sync_ms`; about 500ms is first-time ACLNN operator initialization, not pure model compute;
- Same-backend validates gains (ACLNN direct vs KGE+ACLNN; GE direct `ge_direct_baseline` vs KGE+GE lowered `kge_ge_lowered`; PyTorch vs KGE+PyTorch); cross-backend validates coverage only;
- GE timing separates steady (graph execution + sync) from one-time prepare: `graph_construct_ms` (GraphBuilder build/reset), `graph_build_ms` (Session + `add_graph`), `lowering_ms` and H2D/D2H are outside steady and must not be counted as a steady regression. **O1a correction**: the first T5 lowered batch's `graph_construct_ms` (~363–397ms) included the lazy `ge.es` import and was not pure GraphBuilder cost (O1a split out `ge_es_import_ms`); the old T5 individual `graph_build_ms` window may include old Session destruction (O1a split out `session_teardown_ms_sum`); the old T5 `kge_host_extra_ms` estimate is not an attribution basis before O1a's `disjoint_top_level_v2` correction, and the new protocol differences only disjoint top-level `host_prepare_ms` windows;
- Weak baselines are not used for gain claims; strong baselines are required.

## 7. Principles and boundaries

- Do not attribute backend performance differences to host orchestration;
- Do not fabricate untested scenarios/results; record operator/data boundaries explicitly;
- Do not duplicate adapter planning/templates in core;
- Do not fork an independent framework per scenario; new scenarios use templates + handlers + runner;
- Performance claims compare same backend, precision and timing boundary; negative results are kept.

## 8. Source index

- Relations/plans: `cpp/kge/core/progressive_relation.hpp`, `progressive_executor.hpp`, `progressive_handler_registry.hpp`, `module_template_registry.hpp`
- ScenarioPlan JSON / GE lowering: `cpp/kge/core/scenario_plan_json.hpp`, `cpp/adapters/ai4s/openfold_kge_planner_cli.cpp`, `scripts/kge_ge_lowering.py`, `scripts/ge_openfold_scenario_adapter.py`, `scripts/bench_ai4s_openfold_ge_2x2.py`, the OF-GE-Orch five-round paired driver `scripts/bench_ai4s_openfold_ge_orch.py`, and the KGE-bound E2E driver `scripts/bench_ai4s_openfold_kge_bound_e2e.py` (the GE direct baseline is the legacy adapters `scripts/ge_openfold_*_adapter.py`)
- Templates: `cpp/adapters/ai4s/ai4s_templates.hpp`, `cpp/adapters/qwen/qwen_templates.hpp`
- ACLNN backend/handlers: `cpp/kge/backends/aclnn/`, `cpp/adapters/ai4s/openfold_*`, `cpp/adapters/ai4s/openfold_evoformer_small_*`
- Tests: `cpp/kge/core/tests/` (including `test_scenario_plan_json.cpp`), `cpp/adapters/ai4s/test_openfold_kge_planner.cpp`, `scripts/test_openfold_ge_lowering.py`, `scripts/test_openfold_ge_build.py`, `scripts/test_openfold_ge_2x2_matrix.py`, the permanent OF-GE-Orch tests `scripts/test_openfold_ge_orch.py` and the ledger test `scripts/test_of_ge_orch_ledger.py`
