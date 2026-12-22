---
title: "NPU Backend"
description: "ACLNN kernel integration and synchronization model for MoE, KV, beam, and tower workloads on Ascend NPU."
---

# NPU Backend

KGE-LANG targets real Ascend NPU execution through ACL / ACLNN. Verified hardware in the reports is `Ascend910_9362` with CANN 9.2.0 and `dav-2201` compilation.

## Runtime layers

- **ACL runtime**: device/stream management, H2D/D2H copies, buffer allocation/free, event timing.
- **ACLNN**: op workspace query and execution for matmul, activation, elementwise, gather, and reduction.
- **Runner**: owns Host workloads, device buffers, tensor descriptors, workspaces, and validation/scatter logic.

## Kernel mapping

| Workload | ACLNN sequence |
|---|---|
| MoE expert MLP | `aclnnMatmul` (gate) → `aclnnMatmul` (up) → `aclnnSilu` → `aclnnMul` → `aclnnMatmul` (down) |
| KV sum | `aclnnIndexSelect` (gather) → `aclnnReduceSum` |
| KV max | `aclnnIndexSelect` (gather) → `aclnnAmax` |
| Beam / towers | ACLNN projection/LM-head matmul with shared buffers and async streams |

## Buffer and workspace ownership

- Device buffers for hidden states, weights, intermediate activations, and outputs are allocated once per expert/plan group and reused.
- ACLNN workspaces are obtained via `GetWorkspaceSize` and grown only when a larger size is required.
- Host `ExecutionWorkspace` reuses output/packed/result vectors to avoid large allocations every iteration.
- Prepared bindings precreate tensor views that reference these buffers; guard invalidation rebuilds the views without changing data ownership semantics.

## Execution and synchronization model

- Planning and validation run on CPU; ACL submissions occur from the coordinating thread with the active stream.
- After each group callback, the current implementation synchronizes before reusing the same device input/output buffers for the next group unless an async double-buffer slot is used.
- Async pipelines use two buffer sets and wait on the prior submission before reusing a slot, overlapping Host packing/launch with device execution.
- Timing uses host `clock_gettime` around phases and ACL events where appropriate; reported `launch_ms_total`, `sync_wait_ms`, `h2d_ms`, `d2h_ms`, and `e2e_ms` are separate from Host pre-NPU metrics.

## Validation

Every runner performs full token/row validation against a CPU reference or deterministic expected value and emits validation counters and a checksum. Prepared/cache paths additionally support `--reference-check` to compare the optimized plan against an independent serial plan.

## Build requirements

Build scripts source CANN headers/libraries:

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh
bash cpp/qwen_host_orch/build_kv_runner.sh
```

For custom AscendC kernels in the repository, use `--npu-arch=dav-2201`; see the repository README and `cpp/minimal_npu_op/` for a minimal standalone example.

## Backend contract, GE adapter, and artifact cache

- `backend.hpp` defines `BackendCapabilities`, `Registry::select()` capability/fallback checks with typed reasons, a versioned `ArtifactCache` (LRU entries/bytes, snapshot/plan/config key), and differential comparison for float/BF16 outputs.
- ACLNN is registered with BF16/FP32 matmul/silu/mul/index_select/reduce; GE is registered with FP32 matmul/swish/mul. Unsupported requests fail closed or fall back explicitly (e.g., GE BF16 falls back to ACLNN with a typed reason).
- `kge_moe_runner --dump-plan PATH` exports the relation-centric `ExecutionPlan` plus schedule/fingerprint (JSON or DOT). `scripts/ge_backend_adapter.py` consumes that plan JSON and executes the planned groups through CANN GE ES GraphBuilder/Session, validating all rows against the same reference.
- `execution_schedule.hpp` builds plan-level buffer-slot schedules (`schedule_slots/peak_rows/peak_bytes/fingerprint`) and JSON/DOT plan dumps for diagnostics and golden fixtures.
- `--dump-output PATH` exports ACLNN output for per-token ACLNN-vs-GE differential validation in `scripts/ge_backend_adapter.py --aclnn-output PATH` (short MoE: `differential_ok=1`, max abs diff 0.009891).

### Backend roadmap status and impact

| Point | Approach | Impact | Status |
|---|---|---|---|
| Backend-aware CostModel | estimate ACLNN vs GE prepare/launch/reuse/warm-cache cost | avoid unprofitable GE cold start | header + tests |
| Persistent artifact cache | In-process LRU `ArtifactCache` wired into MoE prepared binding, KV DeviceBinding, Beam BackendPlan; `DiskArtifactCache` caches lowered backend plan | unified artifact reuse across all three runners | MoE/KV/Beam validations pass; Disk hit 0→1 |
| BackendPlan IR | `lower_backend_plan`, JSON/DOT, `--dump-backend-plan` | explicit planner→backend boundary | implemented |
| Buffer slots / async | schedule slots; distinct-expert and same-expert multi-group async with one sync; ExtraSlot per duplicate expert (≤4/expert, ≤512MB, sync fallback) | remove per-group sync | Implemented; shared-weight full reference check 3072/3072 passes |
| Multi-stream/event | schedule assigns group→stream; `--execution-streams N` creates aux streams and joins all | foundation for more Host/Device overlap | stream assignment/join implemented; reused-slot event dependencies pending |
| KV/Beam contract | KV/Beam capability/backend plan/dump/artifact cache/budget; GE KV/Beam execution adapters added | backend pluggability all workloads | Contract + GE KV/Beam adapters implemented and validated |
| Shape specialization cache | fingerprint cache of lowered backend plan and GE AIR graph | avoid repeated graph build/specialization | AIR graph cache implemented (hit 0→1, build 43→34 ms); persistent session compile/load cache pending (load ~10 s) |
| Artifact budget | metadata+artifact bytes fail-closed | bounded backend memory | `--backend-budget-bytes` validated |
| Diagnostics/golden | plan/backend JSON/DOT/fingerprint tests | regression/debug visibility | implemented |
| Offline policy profile | `policy_profile.hpp` + `--policy-profile PATH` for planner/cost/physical tile/KV/backend/cache/budget defaults | no hard-coded thresholds; per-target/backend policy | Implemented; NPU shared workload verified `physical_group_rows=128` |

- See `reports/backend_contract_validation.md` and `test_backend.cpp`.

## Boundaries

- `kge_moe_runner` and `kge_kv_runner` require a real NPU; CPU-only containers cannot run ACL device kernels.
- Validation of numerical outputs depends on the workload's reference data and tolerance; always inspect `validation_ok`, `max_abs_err`, and checksums.


## 14. KGE+ACLNN FP32 Host Orchestration Optimization and Remaining GE Space (unified FP32)

### 14.1 FP32 ACLNN Host optimizations
`kge_moe_runner --precision fp32 --backend aclnn` now uses a relation-centric prepared path:
- prepared binding: pack/H2D plan groups once and keep device x/output/intermediate buffers resident; steady-state pack=0;
- resident per-group buffers/tensors eliminate per-iteration alloc/free;
- two async output slots when total output <=512MB, ordered on one stream;
- all groups launch before a single sync instead of per-group syncs;
- D2H/scatter reuse resident host buffers; reports both `e2e_ms` (total) and `e2e_ms_per_iter`.

Real-NPU FP32 comparison (same benchmark run, per-iter ms):
- short MoE: ACLNN baseline 3.923 -> KGE+ACLNN **1.970** (~1.99x);
- shared MoE: 3.957 -> **3.869** (variance; direct prepared run ~2.18);
- shared multi-tower: 3.941 -> **2.358** (~1.67x);
- MoE 1M: 3664.113 -> **2170.06** (~1.69x; d2h 1394ms + scatter 410ms);
- multi-tower 1M: 3640.982 -> **2222.02** (~1.64x; validation 1047552/1048576, same 512 rows over tolerance as FP32 baseline);
- Beam FP32: 19.888 -> **19.907** (single MatMul, host plan not bottleneck).

### 14.2 Remaining KGE+GE optimization space (relation-centric)
- **Merge groups sharing an expert**: Lowering v2 shares weight inputs but still emits one MatMul chain per group; concat rows of plan groups sharing the same expert into one batch MatMul then split by group row boundaries, reducing GE nodes/launches (shared MoE 4 groups -> 1 MatMul chain).
- **Lower plan scheduling**: map ExecutionPlan slots/streams/events/workspace to GE multi-stream/event dependencies and resident inputs/outputs.
- **Amortize KV plan**: GE execution gain is ~0.05ms while KGE plan is 0.98-1.40ms; cache whole KV plan+GE graph via Prepared Binding/ArtifactCache and invalidate on relation snapshot changes.
- **Calibrated CostModel**: feed measured GE/ACLNN plan/launch/sync/graph-build costs back into shared_group_rows and KV union decisions.

### 14.3 Beam and 1M large-graph analysis
- **Beam**: GE graph is a single static MatMulV2; branch/Trie planning does not change matrix dimensions, so KGE+GE has no structural gain (107.854 vs 113.631ms is variance). Relation-centric gains require trimming active branch rows/output vocab or turning trie constraints into dynamic-shape/sparse selection; current 256 branches are all active and lm_head is dense.
- **1M MoE GE**: one 1M FP32 graph is not feasible for compilation/memory; relation-centric path is to split by plan group/expert boundaries and memory budget into persistent per-expert/per-tile GE subgraphs with cached weights, resident shared-weight bindings, streaming slot/stream I/O, and separate graph-build vs steady-state metrics.


## 15. KGE→GE Lowering v3: relation groups sharing an expert batch-fused

Following the relation plan, groups sharing one expert are concatenated by plan row ranges into a single expert batch, computed by one GE MatMul chain, then split back using original group row_offsets. `ge_backend_adapter.py` consumes v3 lowering:

| Scenario | GE baseline | v2 (shared weight input) | v3 (expert batch fusion) | v3 vs GE baseline |
|---|---:|---:|---:|---:|
| short MoE | 7.694 | 7.321 | 7.349 | ~4.5% faster |
| shared-weight MoE | 7.619 | 7.174 | **4.545** | ~**40.3%** faster |
| shared-weight multi-tower | 7.612 | 7.177 | **4.554** | ~**40.2%** faster |

- shared MoE/multi-tower: `lowering_expert_batches=1`, groups `e0=[0,1,2,3]` fused into one expert batch;
- validation 1024/1024; short MoE has 4 distinct experts (no fusion, node count unchanged).


## 16. KV GE Plan/Graph Artifact Cache

`ge_kv_adapter.py` now caches KV lowering JSON and GE `.air` graph keyed by lowering + plan fingerprint (`--artifact-cache-dir`), reusing the graph on repeated runs.

- real-NPU identical sum 512 relations: first `kv_plan_cache_hit=0, kv_graph_cache_hit=0, graph_build=1.567 ms`; second `hit=1/1, graph_build=0.513 ms`;
- execution E2E 0.159/0.162 ms, validation 512/512; KGE plan cost still needs runner-side plan cache amortization (next step).


## 17. KV runner-side KGE Plan Cache amortization

`kge_kv_runner` now wires `kge::cache::PlanCache<DecisionPlan>` keyed by relations/kv snapshot/config fingerprint, adding `--plan-repeat N` and fields `plan_cache_enabled/plan_cache_hits/plan_repeat/plan_ms_amortized`.

- real-NPU 512-relation identical sum, `--plan-repeat 5`: `plan_cache_hits=4`, first `plan_ms=0.988 ms`, amortized **0.198 ms**;
- validation 512/512;
- KV+GE steady-state accounting drops from `0.159 ms exec + 0.988 ms plan` to `0.159 ms exec + 0.198 ms plan` for repeated relation snapshots.


## 18. ExecutionPlan schedule lowering metadata to GE

`kge_ge_lowering.py` adds `lower_moe_plan_streams`: consumes ExecutionPlan `schedule` (fingerprint/stream_count/slots/waves/group stream assignment), keeping fused v3 expert batches for single stream and partitioning per-stream lowering by group stream for multiple streams. `ge_backend_adapter.py` now emits `lowering_schedule_fingerprint/stream_count/slots/workspace_slots` and uses slots as resident I/O/workspace mapping metadata.

- real-NPU shared MoE (stream_count=1, 4 slots): validation 1024/1024, e2e 5.519 ms;
- per-stream GE graph/session concurrent launch and event join remains the next execution-layer implementation.


## 19. Multi-stream GE schedule execution

`ge_backend_adapter.py` now runs per-stream GE graphs/sessions: groups are partitioned by ExecutionPlan stream assignment, each stream builds its own graph/Session with resident inputs, launches on its own `torch.npu.Stream`, and joins at the end.

- real-NPU short MoE with `--execution-streams 2`: `lowering_stream_count=2`, `execution_streams_used=2`, `nodes_per_stream=[2,2]`, validation 1024/1024, e2e **6.131 ms** (vs 7.349 ms single stream, ~16.6% faster);
- shared MoE single stream (expert batch fusion) remains 4.524 ms, validation 1024/1024;
- workspace/slot metadata is propagated from ExecutionPlan; stream-level join is currently used as the event-equivalent barrier.


## 20. 1M MoE tiled persistent GE subgraph experiment

Added `lower_moe_plan_tiled` and `ge_backend_adapter.py --tile-rows`:
- splits 1M rows into fixed tiles along ExecutionPlan group/expert boundaries;
- builds one fixed-shape persistent GE subgraph per expert with weights resident on device;
- streams tile H2D -> GE run -> D2H and vectorized validation by plan token mapping;
- separates graph build/load from steady state.

Real-NPU 1M FP32 test: `--tile-rows 32768/131072` timed out after 240s, so no trustworthy performance number is reported. The bottleneck is the current Python GE adapter's `Tensor(data=list)` host input construction/serialization (converting billions of floats to Python lists per tile), not relation planning or GE graph capability; 1M GE performance must not be fabricated and requires direct C++/shared-memory buffer binding before measurement.


## 21. FP32 dual-protocol measurement (Cold / Steady-state)

`bench_before_after_npu.py` now reports baseline steady-state: x pre-uploaded outside timing, compute + output D2H + sync inside; KGE prepared keeps input/weights/bindings resident and times launch+sync+D2H+scatter. Validation stays outside timing, all FP32.

### Steady-state E2E (per-iter ms, FP32, aligned boundary)
| Scenario | ACLNN baseline steady | KGE+ACLNN steady | KGE+GE steady | baseline -> KGE ACLNN |
|---|---:|---:|---:|---:|
| short MoE | 2.563 | **1.804** | 7.321 | 1.42x |
| shared-weight MoE | 2.370 | **2.136** | **4.545** (v3) | 1.11x |
| shared-weight multi-tower | 2.528 | **2.288** | **4.554** (v3) | 1.10x |
| MoE 1M | 2224.009 | **2170.060** | not measured (GE adapter host serialization bottleneck) | 1.02x |
| multi-tower 1M | 2349.386 | **2222.020** | not measured | 1.06x |
| Beam | 19.888 | 19.907 | 113.631 | ~1.00x |
| KV identical sum | — (FP32 eager 33.397 cold) | 1.043 | 0.162 exec + 0.198 amortized plan | — |

### Cold / first-call E2E (FP32)
- Baseline cold includes per-iteration input H2D + compute + output D2H: short MoE 4.070, shared MoE 3.959, shared multi-tower 4.021, MoE 1M 4107.673, multi-tower 1M 3718.661;
- KGE without `--prepared` includes pack/H2D in the loop; cold-start comparison must report plan_ms/prepare_ms separately;
- Conclusion: comparing KGE prepared steady against baseline cold overstates Host gain; aligned steady-state shows ~1.42x for short MoE, ~1.10-1.11x for shared cases, ~1.02-1.06x at 1M.


## 22. GE adapter host tensor binding optimization

Added `scripts/ge_host_tensor.py`: bypasses GE Python `Tensor(data=list)` and builds host tensors directly from contiguous NumPy buffers via ctypes `EsCreateEsCTensor` then `to_device()`; used by MoE/KV/Beam adapters.

- real-NPU shared MoE: `load_ms` drops to ~**35.2 ms** (from ~2.7-10.2 s list path), e2e 4.569 ms, validation 1024/1024;
- 1M tiled GE still times out at 180 s, but Python list serialization is ruled out; remaining bottleneck is 1M FP32 GE graph build/large MatMul compute and multi-tile execution, requiring per-tile profiling (no fabricated numbers).


## 23. 1M tiled GE stage profiling

After removing Python host-tensor serialization, added stage timings to the 1M MoE tiled path:

- lowering + weight loading: **0.08 s**;
- per-expert fixed-shape subgraph build/Session load: **0.17 s** (4 experts);
- bottleneck is the GE FP32 large-batch MatMul execution in the first `run_tiles`: `--tile-rows 131072` does not finish warmup (8 tiles) within 60 s, so 1M FP32 large-matrix execution is now the dominant cost, not graph build/weights/host binding;
- no fabricated 1M GE E2E number; next need single-tile/single-MatMul shape profiling, relation-plan tile_rows/granularity selection, and GE FP32 large-batch throughput boundary analysis.


## 24. Back to the core: relation-centric Host orchestration validation

Purpose recalibration: KGE-LANG's core value is Host-side relation orchestration acceleration; GE/ACLNN are execution layers. GE KGE batch fusion only validates that relation-plan lowering produces real structural gains; GE backend 1M FP32 large-MatMul tuning is explicitly out of scope.

Host-side steady-state metrics (FP32, short/shared/multi, prepared input, per-iter ms):

| Scenario | baseline Host submit | KGE Host submit (pack+h2d+launch) | Host enqueue speedup | KGE plan_ms (separate) | steady E2E speedup |
|---|---:|---:|---:|---:|---:|
| short MoE | 0.491 | **0.135** | **3.6x** | 0.035 | 1.42x |
| shared MoE | 0.518 | **0.045** | **11.5x** | 0.034 | 1.11x |
| shared multi-tower | 0.499 | **0.039** | **12.7x** | 0.031 | 1.10x |

All Host gains come from relation-centric orchestration:
- ExecutionPlan groups/read-write lowering + prepared binding eliminate per-iteration Python routing/planning and input pack/H2D (pack~0, h2d~0);
- resident per-group buffers and plan-precomputed launch sequence remove repeated allocation and host dispatch;
- shared-weight relation merging reduces group/launch count (shared MoE/multi Host submit drops another ~3x);
- steady E2E gains are limited by device execution/D2H, so Host speedups are clearer than E2E speedups (3.6-12.7x vs 1.1-1.4x).

Next work stays on the Host orchestration track: relation planning/decision cost, group/launch merging, cache/binding hits, KV plan amortization, Beam active-relation pruning; GE 1M backend throughput is not an acceptance metric.
