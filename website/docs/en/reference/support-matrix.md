---
title: "Support Matrix"
description: "Supported capabilities, strategy fallbacks, and benchmark protocols in KGE-LANG."
---

# Support Matrix

## 1. Relation types and execution support

| Capability | Host planning | Real NPU execution | Notes / boundaries |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | Supported | Supported | Real ACLNN expert MLP; `--planner serial/parallel/auto/decision` |
| Shared-weight dense merge (MoE/multi-tower) | Supported (`relation_exec --planner decision`) | Supported | `weight_groups.txt`; relation merge + CostModel physical grouping; not applicable to KV/Beam |
| KV `auto/shared/tiled/direct` | Supported | Supported | `kge_kv_runner`: `aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax` |
| KV reducers `sum` / `max` | Supported | Supported | Other reducers / custom contract lowering are planning extensions |
| KV union/tiled inverse | Supported | Supported | Full forward and reverse mapping validation |
| KV device prepared binding | Supported | Supported | `BindingGuard`: snapshot/pointer/bytes/shape/op/config |
| MoE Host plan cache / prepared workspace | Supported | Supported | `--plan-cache`, `--prepared` |
| MoE device prepared binding | Supported | Supported | `--prepared`; `BindingGuard`: snapshot/pointer/rows/cols/mode/row_limit/plan fingerprint; `--invalidate-binding-at` |
| Runtime reference check | Supported | Supported | `--reference-check=off\|sampled\|full`, fail-closed |
| ResourcePlan / memory budget | Supported | Fail-closed | `--memory-budget-bytes` rejects over-budget metadata |
| ReducerContract / MappingContract | Supported | Supported | Lowering + bidirectional mapping validation |
| Backend contract / GE adapter / artifact cache | Supported | Supported (GE FP32 plan adapter) | `backend.hpp` capability/fallback, ArtifactCache, differential check, `--backend`, `--dump-plan`; OpenFold additionally has a ScenarioPlan JSON→GE shared lowering (`scripts/kge_ge_lowering.py` + `scripts/ge_openfold_scenario_adapter.py`); the T5 strict direct (`ge_direct_baseline`)/lowered (`kge_ge_lowered`) 2×2 passed 28/28 with NPZ `max_abs_diff=0.0`. This lowering path is independent of ArtifactCache and does not imply ArtifactCache landed on that path |
| Distributed halo / paged offload | Planned | Not supported | Host design direction only |
| Autograd / VJP | Not supported | Not supported | Bidirectional MappingContract reserved |

## 2. Strategies and fallbacks

| Strategy | Selection condition | Fallback |
|---|---|---|
| Dense serial/parallel | `CostModel` estimate; `--decision-strategy auto/serial/parallel` | Small tasks auto serial |
| KV `auto` | Greedy bucket + associative/deterministic + overlap/budget/min_rows | Direct + fallback reason |
| KV `shared` | Explicit; ignores min_rows, keeps algebra/overlap/budget | Direct on non-associative/non-deterministic/low_overlap/budget |
| KV `tiled` | Consecutive tiles by `tile_relations`/`tile_rows`, shared/direct inside tile | Tile fallback direct |
| KV `direct` | Force per-relation direct | None |
| Plan cache | Snapshot/version/config match | Invalidate/recompute; count invalidations/evictions |
| Prepared binding | Guard validation passes | Explicit rebuild/rebind |

## 3. Benchmark protocol

- **Primary comparison**: ordinary PyTorch/torch_npu user implementation without KGE-LANG (before) vs KGE-LANG runner (after); identical workload/dtype/full validation; Host and E2E reported separately; internal grouped/bucketed and CANN GE are ablation/reference only;
- **Host pre-NPU**: `plan_ms_total`, `select_ms`, `decision_ms`, `group_plan_ms`, `pack_ms`, `host_pre_npu_ms`;
- **Execution segments**: `launch_ms_total`, `sync_wait_ms`, `d2h_ms`, `e2e_ms` reported separately;
- **KV device**: `plan_ms`, `h2d_kv_ms`, `prepare_ms`, `binding_ms`, `launch_ms`, `sync_wait_ms`, `e2e_ms`;
- **Correctness**: full token validation, checksum, `plan_equivalent`, KV CPU reference;
- **Cache/binding scope**: `plan_cache_*`, `prepared_mode/prepare_ms`, `binding_*` are independent counters; cache hits/prepare time are not mixed into planning time;
- **Host-only vs E2E separation**: E2E does not replace Host pre-NPU conclusions; declarations must state measurement boundary, workers, sample count, repeats.
- **OpenFold GE timing fields (from T5, additive only)**: `steady_median_ms_sum`/`steady_min_ms_sum` cover graph execution + sync only; `graph_construct_ms_sum` is the one-time Python `GraphBuilder.build_and_reset` construction/reset cost (T5 lowered about 363–397ms, direct about 1.46–19.96ms); `graph_build_ms_sum` is `Session(...)` + `add_graph` (**not** GraphBuilder construction; lowered individual about 700–721ms); `lowering_ms` is planning/batching/lowering host cost; `input_h2d_ms_sum`/`d2h_ms_sum` are H2D/D2H data movement; `kge_host_extra_ms` is the extra one-time host cost of lowered vs direct. Construct/build/lowering/H2D/D2H are all outside steady timing and must not be counted as a steady regression. **O1a correction**: the first T5 lowered batch's `graph_construct_ms_sum` (~363–397ms) included the lazy `ge.es` import and was not pure GraphBuilder cost (O1a split it into `ge_es_import_ms`); the old T5 individual `graph_build_ms_sum` window may include old `Session` destruction (O1a split it into `session_teardown_ms_sum`); the old T5 `kge_host_extra_ms` estimate (365–415ms, formula `(lowering_ms + graph_construct_ms)_lowered − graph_construct_ms_direct`) **is not an attribution basis** before O1a's `disjoint_top_level_v2` correction. O3/O4 instead use the difference of disjoint top-level `host_prepare_ms` windows (KGE: `planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`; direct: `graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`); nested diagnostic fields are not summed again, and Host prepare must not be added to steady.
- **OpenFold precision gates distinguished**: the adapter's loose internal fail threshold is `max_abs_err <= 0.05`; `0.05` is **not** the measured precision. T5 observed maximum errors vs the CPU reference are about `5.05e-07`–`3.81e-06`. The strict-matrix direct-vs-lowered differential gate is `1e-5`; all 12 manual and 4 auto groups (6 NPZ instances each) measured `max_abs_diff=0.0`.

## 4. Hardware/runtime verified

- Ascend NPU `Ascend910_9362` (2 chips, 20 AICore/chip @1650 MHz, 64 GB HBM, `dav-2201`).
- CANN 9.2.0 on Linux aarch64; real ACLNN kernels for MoE/KV/beam. **CANN 9.2.0 is the pre-T5 historical reporting environment**; older GE/ACLNN tables from it must stay labeled historical and must not be mixed with T5 numbers.
- **T5 strict OF-GE-2x2 real-device environment (2026-12-31)**: CANN 9.3.0, inner `V100R001C13B066` (`/home/developer/Ascend/cann-9.3.0`), devices `/dev/davinci12` and `/dev/davinci13`, `npu-smi 25.5.5` / Ascend910, Python 3.12.9, numpy 2.5.5, torch 2.10.0+cpu, torch_npu 2.10.0.post7; commit `2c3032d763c8e37dba46c3368fde4cdebfcac11c`, schema `of_ge_2x2_matrix_v1`, 28/28 passed.
- **OF-GE-Orch O3 real-device environment and identity (formal five rounds, evidence run `orch-full-20270101T0632Z-a4d78ae`)**: base commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` plus a dirty-worktree snapshot — `summary.json` records `git_dirty_files=18` while `SNAPSHOT.txt` lists 17 entries; the difference is the run-time generated `fusion_result.json` (report Section 8.4). CANN 9.3.0 (inner `V100R001C13B066`), Ascend910, with `/dev/davinci4` and `/dev/davinci5` used by the evidence; Python 3.12.9, numpy 2.5.5, torch 2.10.0+cpu, torch_npu 2.10.0.post7, `npu-smi 25.5.5`. Scale/results: 4 modules × 7 variants × 5 ABBA rounds = **140 cells**, **80 differentials**, **480 direct-vs-lowered NPZ file pairs** (3,360 array-level comparisons), direct-vs-lowered `max_abs_diff=0.0`, **80/80 `structure_ok=true`**; O5 final review verdict **PASS** (open blocker/major/minor = 0/0/0). **Boundaries**: a fixed six-instance fixture (lengths `59,59,48,48,32,32`) and four small real modules; no extrapolation to full OpenFold/AF2 end-to-end or production throughput, and no KGE-specific E2E speedup claim; plan/graph/session cache and async overlap were not implemented or validated in this run.
- CPU-only unit tests and Python prototypes for host-side planning/validation.
