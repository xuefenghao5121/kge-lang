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
  - OpenFold: PairTransition, Triangle, TriangleAttention (28 primitives), EvoformerSmallStack (21 primitives, simplified stack); ACLNN/GE real-module validation and multi-protein same-backend Cold/Steady tables; GE now has an independent direct baseline (`ge_direct_baseline`) and a ScenarioPlan→GE lowered path (`kge_ge_lowered`);
- FP32 Cold/Steady protocol: warmup/iters, direct baseline, split cold execute/sync, separate GE graph construct/build/lowering and H2D/D2H; validation outside timing.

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

## OF-GE-2x2 strict matrix (T5, completed)

- Completed the strict OF-GE-2x2 matrix at commit `2c3032d763c8e37dba46c3368fde4cdebfcac11c` on CANN 9.3.0 (inner `V100R001C13B066`, `/dev/davinci12,13`, Ascend910), schema `of_ge_2x2_matrix_v1`:
  - 4 modules (`pair`/`triangle`/`attention`/`evoformer_small`) × 3 strategies (`individual`/`grouped_by_length`/`padded_batch`) × direct/lowered = 24 manual cells plus 4 lowered auto cells; **28/28 passed, failed=0**, all rc=0 and validation=1;
  - Direct cells carry `ge_direct_baseline`/`progressive_plan_verified=0`/`kge_bound=0`; lowered cells carry `kge_ge_lowered`/`progressive_plan_verified=1`/`kge_bound=1`;
  - The 12 manual and 4 auto differential groups each compared 6 NPZ instances with direct-vs-lowered `max_abs_diff=0.0` (gate `1e-5`); all manual group-structure comparisons pass;
  - Added the formal ScenarioPlan JSON (`scenario_plan_json.hpp`), planner `--dump-plan-json`, Python shared lowering (`kge_ge_lowering.py`), the lowered scenario adapter (`ge_openfold_scenario_adapter.py`) and the matrix driver (`bench_ai4s_openfold_ge_2x2.py`), with permanent host tests.
- Conclusion: same-strategy GE direct/lowered steady parity; grouped/padded gains come from the strategy grouping, not lowering runtime; `graph_construct_ms` (lowered about 363–397ms), `graph_build_ms` (Session+`add_graph`, individual about 700–721ms), `lowering_ms` and H2D/D2H are one-time/data-movement costs outside steady.
- Scope: fixed fixture lengths `59,59,48,48,32,32`, warmup=2/iters=5; A13 boundaries (`N=1`, `[59,8]`, all-unique-length e2e) and arbitrary-length generalization are not covered. The T5 adversarial review verdict was SHIP (blocker=0/major=0, minor=5/nit=5 tracked as follow-up hardening).

## Ongoing / remaining tasks

### 1. Tighten the KGE-bound chain
- **Shared GE lowering (main body completed in T5)**: the OpenFold ScenarioPlan JSON → `kge_ge_lowering` → GE descriptor shared lowering now exists, and the independent GE direct baseline (legacy adapters' `build_graph`) plus the KGE+GE lowered path (scenario adapter) pass the strict 2×2. "Shared" here means the OpenFold-specific Python lowering layer, not a universal GE interpreter. Remaining work is hardening/closure: M1 semantic-tag/shape-propagation defense in depth, M3 real-subprocess end-to-end negative tests, M4 pair/triangle adapter exit-code alignment on validation failure, M5 group-structure comparison for auto differentials, and N1–N5 schema/dtype/SHA/test-label cleanup;
- **Pair/Triangle ACLNN direct baseline still missing**: strict manual baseline coverage has no independent ACLNN direct 2×2 cell for Pair/Triangle; the old multi-protein table's "ACLNN baseline" is a same-runner-family legacy-harness number and cannot close that gap; add it under the same T5 matrix protocol;
- **CostModel generalization/calibration**: current profile constants are adapter-calibrated; calibrate on more length distributions/protein sets and expose selection confidence/fallback;
- **Dynamic incremental relation plans**: current cache hits on exact lengths key; add partial reuse, segmented/incremental replan, cross-session persistent cache and amortization;
- **Full manual baseline coverage**: extend same-strategy manual baselines to all strategies/more inputs/both backends and report verifier/planning/cache metrics separately;
- **KGE-bound end-to-end execution**: current e2e table combines a planner sequence with warmed-runner steady times (the GE route now uses `run_planner` + `ge_openfold_scenario_adapter.py --plan-json`); later add same-process sequence execution with real request cold/H2D end-to-end. The T5 matrix schema already reserves additive per-request fields (`request_idx/cache_hit/plan_ms/load_ms/h2d_ms/exec_cold_ms/steady_median_ms/strategy/content_fingerprint`) and `requests[]` for this future work (no same-process sequence runner yet); the latent M2 e2e `mapped_strategy`/`strategy_inferred` key-mapping issue should be fixed and tested on all-unique-length vectors.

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
