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

- Device: Ascend910 (`dav-2201`), CANN 9.2.0;
- Missing optional CUDA extensions use a stub only so the real OpenFold model can be imported (FP32);
- Operations use streams; async submissions are followed by `aclrtSynchronizeStream`;
- Failures return explicit errors; no silent fallback to another backend.

## 4. GE backend

- GE builds and runs static graphs via ES GraphBuilder (OpenFold Pair/Triangle/TriangleAttention/EvoformerSmallStack adapters);
- GE shares weights/inputs/fixtures and validation with ACLNN runners, but graph construction is independent;
- GE is currently a standalone adapter graph path, not yet a shared GE interpreter automatically lowered from ScenarioPlan;
- KV GE plan and exec are timed separately; KV GE baseline is the strong path.

## 5. Timing protocol

- FP32; Cold/Steady dual metrics; validation outside timing;
- Steady times model/graph execution + sync only; weight/input setup, graph build, cleanup and output copy excluded;
- ACLNN cold is split into `cold_execute_ms` / `cold_sync_ms`: about 500ms is first-time ACLNN operator initialization/loading, not pure model compute; multi-protein cold sum depends on group/process count;
- GE reports `graph_build_ms`, `cold_ms` (first graph run after graph build) and `steady_median_ms`/`steady_min_ms`;
- Same backend validates gains; cross backend only coverage.

## 6. Boundaries

- Full AF2 pipeline and 1M GE large graphs remain out of scope;
- The current FP32 MatMul `sync_wait` anomaly is still under investigation; current-runtime tables are marked provisional;
- Historical stable tables and profiling: `reports/backend_contract_validation*.md`.
