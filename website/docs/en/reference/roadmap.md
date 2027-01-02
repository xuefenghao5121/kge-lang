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
  - OpenFold GE Orchestration (OF-GE-Orch): ScenarioPlan relation ledgers, 5 ABBA paired rounds, three-layer attribution and boundaries (O3 real-device experiment, O4 documentation and O5 final review complete: O5 verdict PASS with open 0/0/0 after O5-F1; see below);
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
- Conclusion: same-strategy GE direct/lowered steady parity; grouped/padded gains come from the strategy grouping, not lowering runtime; `graph_construct_ms`, `graph_build_ms` (Session+`add_graph`), `lowering_ms` and H2D/D2H are one-time/data-movement costs outside steady. **Host protocol correction**: T5 lowered `graph_construct_ms` (~363–397ms) included the lazy `ge.es` import on the first batch (not pure GraphBuilder cost), and T5 lowered `graph_build_ms` (~700–721ms for individual) may include old Session destruction; O1a separated them into `ge_es_import_ms` and `session_teardown_ms_sum`; see the OF-GE-Orch section below.
- Scope: fixed fixture lengths `59,59,48,48,32,32`, warmup=2/iters=5; A13 boundaries (`N=1`, `[59,8]`, all-unique-length e2e) and arbitrary-length generalization are not covered. The T5 adversarial review verdict was SHIP (blocker=0/major=0, minor=5/nit=5 tracked as follow-up hardening).

## OF-GE-Orch (O3 real-device experiment / O4 documentation / O5 final review complete; O5 verdict PASS, open 0/0/0)

- **Status**: O1a (ledger generation + timing-window correction), O1b (ABBA paired driver), O2 (pre-NPU adversarial review), O2-F1 (O2 blocker/major remediation), O3 (CANN 9.3.0 real-device 5-round experiment), and O4 documentation (the companion docmd pages and bilingual reports) are complete; the O5 final review and O5-F1 targeted re-check are complete, with final verdict **PASS** and open blocker/major/minor = **0/0/0** after O5-F1. MNR-01 was withdrawn by O5-F1 (a review citation error); MNR-02 is a non-blocking follow-up suggestion. See the [O5 final review report (Chinese-only)](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/orca_of_ge_orch_o5_final_review.md); an English summary is available on the [OpenFold GE Orchestration Benefit](../scenarios/openfold-ge-orchestration.md) page and the [English report](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md).
- **Evidence identity**: base commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` plus 18 dirty worktree entries in a release snapshot (`SNAPSHOT.txt` lists 17 entries; the difference is the run-time `fusion_result.json`; see report Section 8.4); evidence root (outside the repository, read-only) `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae` (140 cells, 80 differentials, 480 direct↔lowered NPZ file pairs (corresponding to 3,360 array-level numeric comparisons), 140 ledgers, 1,708 manifest lines; `orch.exit=0`, `matrix.exit=0`); smoke+ root `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae`.
- **O3 results**: 80/80 differentials pass, direct-vs-lowered `max_abs_diff=0.0`; global maximum observed CPU reference error `3.814697265625e-06` (`0.05` is a gate, not measured precision); same-strategy lowering vs direct is at steady parity; KGE auto selected `padded_batch` in 20/20 auto cells with round-median decision regret near zero, but all n=5 are low-confidence and do not prove a robust speedup; the ~2×/6× grouped/padded gain is a physical grouping strategy gain, not KGE-attributable; no end-to-end KGE speedup can currently be claimed.
- **Host protocol correction**: the old T5 `kge_host_extra_ms` (365–415ms estimate, formula `lowering_ms + lowered graph_construct_ms − direct graph_construct_ms`) is not an attribution basis before O1a's `disjoint_top_level_v2` correction. The new `host_prepare_ms` sums only disjoint top-level windows (KGE: `planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`; direct: `graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`); nested fields are not summed again; current `kge_host_extra_ms` medians are positive (about +9 to +77ms), and Host prepare/cold/D2H/validation are separate from steady and must never be added.
- **Page/reports**: [OpenFold GE Orchestration Benefit](../scenarios/openfold-ge-orchestration.md); [English report `reports/en/openfold_ge_orch_benefit.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md), [Chinese report `reports/openfold_ge_orch_benefit.md` (中文)](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md).
- **Stage two**: `kge_ge_cached_async` (plan/graph/session cache and H2D/run/D2H async overlap; not implemented/validated in this run); Host deduplicated loading (split the defensive reload/analysis inside `lowering_total_ms`); larger scale/more length vectors/real end-to-end and independent GE CostModel calibration.

## Ongoing / remaining tasks

### 1. Tighten the KGE-bound chain
- **Shared GE lowering (main body completed in T5)**: the OpenFold ScenarioPlan JSON → `kge_ge_lowering` → GE descriptor shared lowering now exists, and the independent GE direct baseline (legacy adapters' `build_graph`) plus the KGE+GE lowered path (scenario adapter) pass the strict 2×2. "Shared" here means the OpenFold-specific Python lowering layer, not a universal GE interpreter. Remaining work is hardening/closure: M1 semantic-tag/shape-propagation defense in depth, M3 real-subprocess end-to-end negative tests, and N1–N5 schema/dtype/SHA/test-label cleanup. **M4 follow-up status (fixed; T5 historical context preserved)**: in the T5 `2c3032d` historical snapshot, M4 covered only the shared pair/triangle `scripts/ge_openfold_adapter.py`, which could write failure JSON and return rc=0 after a validation failure; the attention and evoformer_small adapters already exited 1 based on `validation_ok` at that snapshot. The later O2-M3/O2-F1 work unified `_validation_exit()` across all three direct adapters in `scripts/ge_openfold_adapter.py`, `scripts/ge_openfold_attention_adapter.py`, and `scripts/ge_openfold_evoformer_small_adapter.py`, so an explicitly failed validation (top-level `validation_ok` explicitly false/0) exits rc=1 after JSON output; H16 (`test_direct_adapter_validation_exit`) covers this contract. **M5 must be distinguished by driver**: the T5 matrix driver (`bench_ai4s_openfold_ge_2x2.py`) auto differential remains mainly NPZ comparison without added group-structure comparison, and that T5 M5 follow-up remains open — T5 matrix auto must not be described as structurally compared; the OF-GE-Orch driver (`bench_ai4s_openfold_ge_orch.py`) runs group-structure comparison for both manual and auto differentials through `build_differential_entry()`, and the formal OF-GE-Orch evidence is 80/80 `structure_ok=true`; this 80/80 must not be misattributed to the T5 matrix;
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
