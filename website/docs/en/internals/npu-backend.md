---
title: "NPU backend"
description: "ACLNN/GE execution layers, memory/workspace lifetime, compilation and timing protocol."
---

# NPU backend

## 1. Runtime layers

- Adapter/runner: prepares weights, inputs, outputs and model dimensions; calls ACLNN via `Eng`/`Lin`/handlers or builds GE graphs with GE ES GraphBuilder.
- ACLNN backend: wraps `aclTensor` creation (`Eng::mk`), workspace/executor management and MatMul/Cat/Permute/LayerNorm/Softmax/Add/Mul/Sigmoid/Relu operations.
- Runtime: Ascend CANN; asynchronous stream execution + explicit sync; real-device validation enters the NPU container via `remote_tool.sh`.

## 2. Memory and ownership

- Inputs/weights/intermediates are created and uploaded via `alloc_t`/`upload`;
- `Eng::mk` keeps shape/stride metadata alive to avoid stale metadata on repeated execution;
- `Eng::ws_keep` keeps workspaces and `Eng::ex_keep` keeps executors; `Eng::collect()` destroys executors and frees workspaces after stream sync;
- `Eng::cat` keeps the reused tone tensor valid (the tensor list is not destroyed in a way that invalidates it on repeated execution);
- In benchmarks `e.collect()` is outside the timed region.

## 3. Compilation and execution

- The historical live-report environment is Ascend910 (`dav-2201`) with CANN 9.2.0; the T5 strict OF-GE-2x2 rerun used CANN 9.3.0 (inner `V100R001C13B066`) on `/dev/davinci12` and `/dev/davinci13` (`npu-smi 25.5.5`, Ascend910). CANN 9.2.0 historical tables and CANN 9.3.0/T5 tables are labeled separately and never mixed;
- Missing optional CUDA extensions use a stub only so the real OpenFold model can be imported (FP32);
- Operations use streams; async submissions are followed by `aclrtSynchronizeStream`;
- Failures return explicit errors; no silent fallback to another backend.

## 4. GE backend

- OpenFold GE now has two independent paths: the **GE direct baseline** builds static graphs through the legacy ES GraphBuilder adapters (`build_graph` in `ge_openfold_adapter.py`/`ge_openfold_attention_adapter.py`/`ge_openfold_evoformer_small_adapter.py`), labeled `ge_direct_baseline` with `progressive_plan_verified=0`; **KGE+GE lowered** lowers a ScenarioPlan JSON into GE descriptors via `scripts/kge_ge_lowering.py` and then builds/runs through `scripts/ge_openfold_scenario_adapter.py`, labeled `kge_ge_lowered` with `progressive_plan_verified=1`, exposing `--auto`/`--manual-strategy`/`--plan-json` modes;
- The "shared GE lowering" is the **shared Python lowering layer from OpenFold ScenarioPlan to GE graph descriptors** (together with the JSON schema/fingerprint/gates in `cpp/kge/core/scenario_plan_json.hpp`); it is **not** a universal GE interpreter and does not replace the ACLNN `PrimitiveInterpreter`. Direct and lowered graph construction remain independent;
- GE shares model weights/inputs/fixtures and CPU-reference validation with ACLNN runners; the T5 strict 2×2 (commit `2c3032d`, CANN 9.3.0) passed 28/28 with direct-vs-lowered NPZ `max_abs_diff=0.0`;
- KV GE plan and exec are timed separately; KV GE baseline is the strong path.

## 5. Timing protocol

- FP32; Cold/Steady dual metrics; validation outside timing;
- Steady times model/graph execution + sync only; weight/input setup, graph build, cleanup and output copy excluded;
- ACLNN cold is split into `cold_execute_ms` / `cold_sync_ms`: about 500ms is first-time ACLNN operator initialization/loading, not pure model compute; multi-protein cold sum depends on group/process count;
- GE reports `steady_median_ms`/`steady_min_ms` (graph execution + sync only) and `cold_ms` (first graph run after graph build), and separates one-time prepare costs: `graph_construct_ms_sum` (Python `GraphBuilder.build_and_reset`; T5 lowered about 363–397ms, direct about 1.46–19.96ms), `graph_build_ms_sum` (`Session(...)` + `add_graph`, not GraphBuilder construction; lowered individual about 700–721ms), `lowering_ms` (planning/batching/lowering host cost) and `input_h2d_ms_sum`/`d2h_ms_sum`. These construct/build/lowering/H2D/D2H items are all outside steady timing and must not be counted as a steady regression. **O1a timing correction (the 363–397ms range must not be called pure GraphBuilder cost)**: the first T5 lowered batch's `graph_construct_ms_sum` (~363–397ms) included the lazy `ge.es` import; O1a split the import into `ge_es_import_ms` (OF-GE-Orch O3 median ~360.4ms, range 355.3–1856.2ms), while O3 `graph_construct_ms_sum` is only 1.31–24.26ms. The old T5 lowered individual `graph_build_ms_sum` window (~700–721ms) may include destruction of the previous `Session` (with out/dev/stream); O1a split that into `session_teardown_ms_sum` (O3 median ~427.0ms). The old T5 `kge_host_extra_ms` estimate (365–415ms) is not an attribution basis before O1a's `disjoint_top_level_v2` correction; O3/O4 use the difference of disjoint top-level `host_prepare_ms` windows instead;
- Same backend validates gains; cross backend only coverage.

## 6. Boundaries

- Full AF2 pipeline and 1M GE large graphs remain out of scope;
- The current FP32 MatMul `sync_wait` anomaly is still under investigation; current-runtime tables are marked provisional;
- Historical stable tables and profiling: `reports/backend_contract_validation*.md`.
