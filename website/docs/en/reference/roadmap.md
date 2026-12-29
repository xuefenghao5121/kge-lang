---
title: "Roadmap and remaining tasks"
description: "KGE-LANG capabilities, ongoing experiments, remaining tasks, non-goals and acceptance criteria."
---

# Roadmap and remaining tasks

## Currently supported

- Progressive relation hierarchy: `PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)`;
- `PrimitiveInterpreter` + `HandlerRegistry` + `ModuleTemplateRegistry`;
- Core/adapter separation: `cpp/kge/core/`, `cpp/kge/backends/aclnn/`, `cpp/adapters/{qwen,ai4s}/`;
- ACLNN/GE paths, ScenarioPlan/template verification, fail-closed handler checks;
- Scenarios:
  - MoE/multitower/KV/Beam: ACLNN/GE 2×2, same-backend protocol, KV plan/GE baseline boundaries;
  - GNO: strong vectorized baseline, ACLNN, dynamic-topology experiment;
  - OpenFold: PairTransition, Triangle, TriangleAttention (28 primitives), EvoformerSmallStack (21 primitives, simplified stack); ACLNN/GE real-module validation and multi-protein same-backend Cold/Steady tables;
- FP32 Cold/Steady protocol: warmup/iters, direct baseline, split cold execute/sync, separate GE graph build; validation outside timing.

## OpenFold KGE-bound current progress (completed)

- KGE-bound planner: callers pass only `module + lengths`; it builds/verifies formal ScenarioPlans for individual/grouped/padded, selects via CostModel and caches:
  - fixture `[59,59,48,48,32,32]` selects padded;
  - `[59,59,8,8,8,8]` switches to grouped_by_length (not hardcoded);
  - first planning/verification ~0.7–1.4ms, cache hit ~0.001ms;
- Auto-planned ACLNN/GE execution (`--auto`) forms the "pass only lengths, auto-select and execute" chain;
- Same-strategy manual baseline (`--manual-strategy`):
  - same-strategy KGE execution is flat vs manual; no independent runtime speedup;
  - KGE-bound net cost is first-time planning/verifier (~0.7–1.3ms), plan cache hit ~0.001ms;
  - supported value is automatic strategy selection, legality verification, cache reuse and removing hardcoded strategies; not same-strategy performance gain;
- Dynamic-input/plan-cache amortized end-to-end table recorded (`bench_ai4s_openfold_kge_bound_e2e.py`);
- docmd reorganized with OpenFold code walkthrough, KGE-bound/auto/same-strategy baseline/e2e tables and boundaries.

## Ongoing / remaining tasks

### 1. Tighten the KGE-bound chain
- **Shared GE lowering/interpreter**: GE is currently a standalone ES GraphBuilder adapter; no shared ScenarioPlan→GE path yet. Add an independent GE baseline and KGE+GE individual for a strict 2×2;
- **CostModel generalization/calibration**: current profile constants are adapter-calibrated; calibrate on more length distributions/protein sets and expose selection confidence/fallback;
- **Dynamic incremental relation plans**: current cache hits on exact lengths key; add partial reuse, segmented/incremental replan, cross-session persistent cache and amortization;
- **Full manual baseline coverage**: extend same-strategy manual baselines to all strategies/more inputs/both backends and report verifier/planning/cache metrics separately;
- **KGE-bound end-to-end execution**: current e2e table combines a planner sequence with warmed-runner steady times; later add same-process sequence execution with real request cold/H2D end-to-end.

### 2. Shared HandlerRegistry migration
- Migrate GNO/KV/Beam/MoE runners to `ScenarioPlan + PrimitiveInterpreter + shared HandlerRegistry`;
- Runners keep only plan/weights/IO; preserve validation and performance.

### 3. GNO completion
- GNO GE coverage;
- Dynamic-topology incremental relation plans/caching.

### 4. New AI4S scenarios
- SchNetPack/PaiNN + QM9;
- MeshGraphNets/GraphCast;
- MACE/NequIP;
- Real PDE data, TFNO/DeepONet negative controls.

### 5. Runtime/performance closure
- Locate the current FP32 ACLNN/PyTorch MatMul `sync_wait` anomaly;
- Re-run stable final tables and sync reports/docmd.

### 6. OpenFold extensions (optional)
- TriangleAttentionEndingNode / TriangleMultiplicationIncoming;
- Selected real EvoformerBlock/Stack submodules (still not full AF2 pipeline).

## Explicit non-goals/boundaries

- ACLNN/GE internal operator/kernel optimization is not the core contribution;
- No independent framework fork per model; new scenarios use templates/handlers/runner;
- No fabricated untested scenarios or cross-backend gains;
- Full AlphaFold/OpenFold pipeline and multi-TB databases/JAX are out of scope;
- 1M GE large MatMul, FNO NPU FFT and similar boundaries are explicitly marked untested/operator boundaries.

## Unified acceptance criteria

- Per scenario: implementation + compile + real-device validation + performance record;
- Same-strategy comparisons separate strategy gains from KGE orchestration value; same-backend direct/auto comparisons verify overhead/mechanism value;
- Cross-backend only coverage/replaceability;
- Strong/weak baselines separated; FP32; Cold/Steady dual metrics; validation outside timing;
- Negative results and boundaries recorded without exaggerating gains.
