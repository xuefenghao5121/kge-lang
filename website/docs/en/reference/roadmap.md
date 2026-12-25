---
title: "Roadmap"
description: "Current status, productization directions, and explicit non-goals for KGE-LANG."
---

# Roadmap

## Supported today

- C++ relation planning and aggregate execution runners for MoE, multi-tower, constrained beam, and KV workloads.
- Real Ascend NPU execution with ACLNN kernels and full validation.
- Relation decision layer: merging, weight sharing, KV strategies, dependency scheduling, mapping/coverage checks.
- Multi-entry LRU plan cache with snapshot keys and prepared workspace.
- Device prepared binding with `BindingGuard` for KV and MoE.
- Runtime reference checking, typed diagnostics, ResourcePlan/budget, ReducerContract/MappingContract.
- Unit tests and real-NPU validation reports.

## Productization directions

1. **Stable C++ SDK**: expose `Relation/HostPlanner/AggregateExecutor/Backend` interfaces, memory pools/workspaces, multi-device/multi-stream support, metrics/timeline.
2. **Python binding/plugin**: integrate with existing inference frameworks and models (OneRec/HSTU and similar dynamic recommendation models).
3. **Unified constrained-beam path**: move the validated Python/C++ beam experiments into the common relation planning/execution framework.
4. **Operator coverage**: broaden generic op/ACLNN coverage, error handling, and diagnostics.
5. **Packaging and CI**: CMake/wheel packages, automated regression sweeps, and reproducible benchmark artifacts.

## Planned capabilities

- Distributed halo / paged offload (Host design direction; not yet implemented).
- Custom reducer lowering/contracts beyond `sum`/`max`.
- More flexible async scheduling and multi-stream overlap policies.

## Explicit non-goals / boundaries

- Autograd / VJP support is not implemented; MappingContract reserves bidirectional semantics only.
- Homogeneous dense decode is not positioned as a relation-orchestration win; it falls back to batching/static graphs.
- KGE-LANG does not claim device kernel speedups; optimization scope is Host orchestration.

## How to contribute

- Run CPU unit tests before real-NPU experiments.
- Use `--reference-check` and full validation for every optimization.
- Record Host/device metrics separately and update both Chinese and English docs/reports.
- See the repository README and `reports/` for validation conventions.

## TIGA-inspired Development Plan (relation-centric Host orchestration track)

This section is the formal next-stage development plan. All work must strengthen the relation-centric Host orchestration framework; Host-side gains are the primary acceptance target, not GE/ACLNN backend kernels or GE 1M large-MatMul throughput.

### Completed foundation

- Relation IR, grouping, read/write mapping, shared-weight/KV merging;
- Explicit rewrite pass pipeline (canonicalize / fuse_same_expert) and legality verifier;
- Backend-agnostic expert batch fusion in shared ExecutionPlan;
- Snapshot PlanCache / BindingGuard / ArtifactCache;
- `IncrementalGroupCache` foundation API;
- `BackendCostModel` measured prepare/launch calibration API and runner flags;
- `PlanSchedule` slot/workspace/event/join metadata and legality checks.

### P0: prioritize

1. **Land incremental snapshot request loop**
   - wire `IncrementalGroupCache` into multi-snapshot / continuous decode request loops;
   - recompute only affected relations/groups on snapshot change and reuse unchanged groups/bindings;
   - emit `incremental_reused_groups / replanned_groups / plan_ms_amortized`;
   - acceptance: group reuse rate, plan_ms amortization, full validation.

2. **Make event-driven schedule drive Host execution**
   - use `PlanSchedule` `slot_reuse / stream_order / join_events / workspace_slots` to drive ACLNN Host execution;
   - explicit event record/wait, overlap pack/H2D/launch/D2H/scatter and slot reuse;
   - emit `schedule_verified / schedule_compliance / event_wait_ms`;
   - acceptance: schedule compliance, correct workspace reuse, lower Host submit/sync_wait.

3. **Relation-level memory planning and cost-closed-loop plan search**
   - liveness / alias / view analysis for group buffers, I/O, KV slices, shared weights; copy elimination;
   - enumerate shared_group_rows, KV union/tile, streams, waves, slot/workspace plans; select with measured calibrated cost;
   - produce reusable policy profiles instead of hardcoded constants;
   - acceptance: fewer copies/allocs, lower Host pre-NPU, explainable plan selection.

### P1: next

4. **Relation algebra rewrite expansion**
   - selection/projection pushdown, duplicate relation elimination, CSE, shared view normalization, prefix/KV merging;
   - each rewrite has legality + cost guard integrated into verifier.

5. **Multi-request / multi-tower relation batching**
   - merge same-weight/KV/expert relations across requests/towers; relation-level batching and shared scheduling.

6. **KV relation lifecycle management**
   - refcount, snapshot delta, inverse mapping, cross-request prefix sharing and invalidation.

7. **Beam relation-pruning compilation**
   - compile Trie/branch constraints into active branch/row/vocab relation subsets on Host before backend.

8. **Unified relation-level artifact invalidation**
   - unify plan/graph/binding artifact keys on relation/group fingerprints for partial invalidation and local rebuild.

9. **Layout/view planning**
   - record weight/KV/output layout and alignment in the relation layer; unify view/slice/reshape planning.

### P2: engineering and explainability

10. **Plan Diff, Pass Trace, Host attribution**
    - snapshot plan diff, rewrite pass traces, cache hit/miss, Host stage bottleneck attribution and timeline.

11. **Property tests and random relation generator**
    - randomly generate MoE/shared-weight/KV/multi-tower relations; validate rewrite equivalence, schedule legality, ACLNN/GE plan parity.

12. **Lowering consistency verifier**
    - validate plan fingerprint, groups, reads/writes, schedule events/workspace before ACLNN/GE lowering; forbid backend semantic drift.

13. **Offline autotuning and policy artifacts**
    - search group/tile/stream/slot parameters from real stage data; output policy profiles and regression baselines.

### Unified acceptance protocol

- FP32 precision; Cold / Steady dual metrics;
- primary metrics: Host submit, plan_ms, cache hits, group/launch count, copy/alloc count, schedule compliance;
- E2E/device execution are user-facing results, not a substitute for Host attribution;
- all validation must pass; unmeasured items explicitly marked, never fabricated;
- every feature requires implementation, unit/real-NPU validation, performance comparison, and bilingual report + docmd sync.

### Explicit non-goals

- GE/ACLNN kernel, TBE, graph compiler tuning;
- GE 1M large-MatMul throughput tuning;
- one worker/stream per relation;
- duplicating relation planning/decisions in adapters.


## 52. Current progress and roadmap (2026-12-25)

### Completed
- Progressive relation hierarchy: PrimitiveRelation / RelationGroup / RelationModuleTemplate / ModuleInstance / ScenarioPlan;
- Generic PrimitiveInterpreter + HandlerRegistry + ModuleTemplateRegistry;
- Core/adapter layering: `cpp/kge/core/`, `cpp/kge/backends/aclnn/`, `cpp/adapters/{qwen,ai4s}/`;
- Template definitions moved out of core: `ai4s_templates.hpp` (GNO/Pair/PairTransition/Triangle/TriangleAttention/EvoformerSmallStack), `qwen_templates.hpp` (MoE/KV/Beam);
- OpenFold:
  - PairTransition (4 primitives) / Triangle (18 primitives) formal templates;
  - C++/ACLNN batch+mask execution;
  - GE adapter (Pair/Triangle) fixed and validated;
  - multi-protein individual / grouped_by_length / padded_batch same-backend and cross-backend coverage;
  - TriangleAttention real-module baseline (NPU E2E~0.886ms, max_err=1.49e-8);
  - TriangleAttention 16-primitive / EvoformerSmallStack 14-primitive templates + DAG interpreter tests;
- ACLNN attention primitives started: shared backend wraps real aclnnSoftmax / aclnnAdd;
- MoE/KV/Beam/GNO ACLNN/GE scenarios, strong/weak baseline separation, same-backend gain vs cross-backend coverage tables archived.

### Remaining
- OpenFold TriangleAttention real ACLNN/GE handlers (MaskedSoftmax/BatchMatMul/Reshape/Transpose/Add/LayerNorm/Linear) and validation;
- EvoformerSmallStack real execution and comparison;
- GNO/MoE/KV/Beam migration to shared HandlerRegistry + PrimitiveInterpreter;
- GNO GE coverage and dynamic incremental relation plan;
- SchNetPack/PaiNN + QM9, MeshGraphNets/GraphCast, MACE/NequIP, real PDE data, TFNO/DeepONet negative controls;
- current-runtime FP32 `sync_wait` anomaly root cause / stable final re-measurement.

### Next roadmap (priority)
1. Complete minimal real attention handlers for OpenFold TriangleAttention/Evoformer validation;
2. Migrate GNO/KV/Beam/MoE to ScenarioPlan + interpreter + shared registry (runners only load plan/weights/IO);
3. Complete GNO GE coverage and dynamic incremental plan;
4. Add real AI4S scenarios (SchNet/PaiNN+QM9, MeshGraph/GraphCast, MACE/NequIP);
5. Continue CostModel/cache/schedule and same-backend performance validation;
6. Update docmd scenarios and bilingual reports; never fabricate unmeasured/operator boundaries.
