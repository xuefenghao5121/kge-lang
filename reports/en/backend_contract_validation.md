# Backend Contract, GE Adapter, Artifact Cache, and Plan Schedule Validation

Measured on 2026-12-22 on real NPU `Ascend910_9362` with CANN 9.2.0.

## 1. Implemented

- **Backend Contract / Registry (`cpp/adapters/qwen/backend.hpp`)**
  - `BackendCapabilities` declares ops, dtypes, async, graph_cache, max_group_rows;
  - `Registry::select()` selects the preferred backend by capability, falls back with typed reasons (`fallback_aclnn:unsupported dtype bf16`, `no_capable_backend:...`);
  - registers ACLNN (matmul/silu/mul/index_select/reduce_sum/amax, bf16/fp32) and GE (matmul/swish/mul, fp32) capabilities.
- **Artifact Cache (`backend.hpp`)**
  - multi-entry/byte-budget LRU keyed by backend, route/weight/kv snapshots, plan/config hash, pointer/bytes, rows/cols;
  - reports hits/misses/invalidations/evictions/oversized for backend artifacts (GE graphs, bindings, etc.).
- **Differential Verification (`backend.hpp` + tests + GE adapter)**
  - full tolerance comparison and checksums over float/BF16 outputs; mismatch fails closed;
  - unit tests cover mismatch detection; `kge_moe_runner --dump-output PATH` exports ACLNN output and GE adapter `--aclnn-output PATH` performs per-token ACLNN-vs-GE differential validation.
- **GE backend adapter (`scripts/ge_backend_adapter.py` + runner `--dump-plan`)**
  - C++ runner dumps the relation-centric `ExecutionPlan` (groups/reads/writes + schedule/fingerprint) to JSON or DOT;
  - adapter consumes the plan JSON as the sole grouping source, builds a CANN GE ES GraphBuilder graph (FP32 `MatMulV2`/`Swish`/`Mul`), executes it, and validates all rows against the workload reference by token mapping;
  - relation-centric boundary preserved: GE is only an execution backend.
- **Plan-level Schedule / Buffer Lifecycle (`cpp/adapters/qwen/execution_schedule.hpp`)**
  - `build_schedule()` assigns buffer slots to groups, reports peak_rows/peak_bytes/double_buffered_groups, and computes a deterministic plan fingerprint;
  - `plan_to_json()` / `plan_to_dot()` emit execution plans/schedules for golden fixtures and debugging;
  - MoE runner JSON emits `backend/backend_reason/schedule_slots/schedule_peak_rows/schedule_peak_bytes/schedule_fingerprint`.

## 2. Unit tests

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/kge/core/tests/test_backend.cpp -o /tmp/kge-test-backend && /tmp/kge-test-backend
```

Output:

```text
PASS: backend capability, artifact cache, differential check, schedule, plan dump
```

Covers: GE BF16 capability fallback to ACLNN, GE FP32 selection, no-capable-backend fail, LRU entries/bytes/oversized/invalidation, float/BF16 differential mismatch detection, schedule slot/peak accounting, deterministic fingerprint, DOT/JSON emission.

## 3. Real-NPU validation (short MoE, 1024 tokens, 111 relations)

### Backend capability

```bash
./cpp/adapters/qwen/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner decision --prepared --repeat 1 --iters 2 \
  --backend auto --dump-plan /tmp/moe_plan.json
```

Output:

```text
backend=aclnn
backend_reason=fallback_aclnn:unsupported dtype bf16
schedule_slots=4
schedule_peak_rows=402
schedule_peak_bytes=3145728
schedule_fingerprint=8185461634376695654
validation_ok=2048/2048
```

Explicit `--backend ge` on the BF16 workload fails closed according to the capability contract (no silent precision switch).

### GE backend executes the relation plan

```bash
python3 scripts/ge_backend_adapter.py \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --plan-json /tmp/moe_plan.json --out-json /tmp/ge_result.json --iters 3
```

Result:

```text
backend=ge, plan_fingerprint=8185461634376695654, groups=4, rows=1024
load_ms=10157.23 (one-time graph load)
host_submit_ms_median=0.235, sync_wait_ms_median=7.136, e2e_ms_median=7.355
validation_total=1024, validation_ok=1024, max_abs_err=0.009891, valid=1
```

ACLNN vs GE differential (`--dump-output` + `--aclnn-output`):

```text
differential_total=1024
differential_ok=1
differential_max_abs_err=0.009891
differential_bad_rows=0
```

GE uses FP32 (`MatMulV2`/`Swish`/`Mul`); plan/groups/row mapping match the BF16 ACLNN plan, output validates fully against the same reference, and graph load is reported separately from steady-state execution.

## 4. Notes and boundaries

- The current GE adapter is an out-of-process Python adapter consuming the C++ relation plan JSON; the plan, grouping, and row mapping come from KGE-LANG, while GE is only the executor.
- ACLNN remains the default/auto backend for the current runner; GE BF16 support can be added by extending capabilities (currently FP32-only to avoid silent precision switching).
- GE internal compiler/kernel optimization belongs to the GE team; we own plan lowering, backend contract, artifact cache, adapter, and differential verification.
## 5. Technical Points, Impact, and Current Implementation Status

| # | Point | Concrete approach | Impact | Status / validation |
|---:|---|---|---|---|
| 1 | Backend-aware CostModel | `BackendCostModel` / `choose_backend` estimate ACLNN vs GE prepare/launch/reuse/warm-cache cost | Avoids unprofitable GE cold start/load; emits cost reason | Header + unit tests (BF16 fallback, FP32 GE selection, cost switch); runner auto still uses capability fallback first |
| 2 | Persistent Artifact Cache | In-process LRU `ArtifactCache` wired into MoE prepared binding, KV DeviceBinding, and Beam BackendPlan (key: snapshot/plan/config/backend); `DiskArtifactCache` caches lowered backend plan | Unified artifact management across all three runners; cross-process backend plan hit | Implemented and validated on NPU: MoE entries=1/bytes=704, KV 512/512 (entries=1/bytes=160), Beam entries=1/bytes=16400; Disk hit 0→1; all validations pass |
| 3 | BackendPlan lowering IR | `lower_backend_plan` lowers ExecutionPlan+Schedule to version=1 BackendPlan commands; JSON/DOT output | Clarifies planner→backend boundary for cache/diagnostics/adapters | Implemented; MoE/KV/Beam `--dump-backend-plan` validated on NPU; KV/Beam GE adapters execute BackendPlan and pass validation |
| 4 | Buffer slot lifecycle / same-expert async | `execution_schedule.hpp` emits slots/peak; both distinct-expert and same-expert multi-group plans use `execute_with_workspace_async` with one sync | Removes per-group sync; shortens MoE/multi-tower E2E | Implemented: duplicate-expert groups allocate independent ExtraSlot (≤4 groups/expert, ≤512MB extra buffers), otherwise sync fallback; shared-weight `--reference-check full` passes (3072/3072, plan_equivalent=1) |
| 5 | Plan-level multi-stream/event scheduling | `execution_schedule.hpp` assigns group→stream; runner `--execution-streams N` creates aux streams, submits per group stream, and joins all streams | Enables plan-level multi-stream submission and safe join; foundation for event dependencies/overlap | Implemented stream assignment/join (default 1, opt-in multi-stream); short MoE/shared 2-stream full reference-check passes (5120/5120); event dependencies for reused slots pending |
| 6 | Unified KV/Beam backend contract | Extend capability/backend plan/dump/artifact cache/budget to KV and Beam | Backend pluggability across all scenarios | Implemented KV/Beam `--backend auto|aclnn|ge`, `--dump-backend-plan`, `--artifact-cache-dir`, `--backend-budget-bytes`; KV/Beam capability falls back for GE (KV unsupported op reduce_sum, Beam unsupported dtype bf16); KV/Beam GE execution adapter pending |
| 7 | Shape/specialization cache | Cache lowered plan and GE AIR graph by plan/schedule/shape/backend fingerprint; separate cold/warm graph cache | Reduces repeated graph build/specialization cost | Implemented: disk backend-plan cache (hit 0→1) and GE AIR graph cache (hit 0→1, graph_build 43→34 ms); persistent GE session compile/load cache pending (session load still ~10 s) |
| 8 | Backend artifact resource budget | `check_backend_budget` includes metadata + artifact bytes; `--backend-budget-bytes` | Prevents GE graph/binding/cache over-budget; fail-closed | Implemented and validated on NPU: normal pass, budget=1 raises `backend artifact budget exceeded` |
| 9 | Diagnostics / visualization / golden IR | `--explain-json`, `--dump-plan`, `--dump-backend-plan`, DOT, deterministic fingerprints, async/golden tests | Reduces debugging and plan/schedule/backend regression risk | Implemented; plan/backend JSON/DOT and deterministic schedule tests pass |
|10 | Offline Host Policy Profile | `policy_profile.hpp` parses `key=value` profiles for planner/cost/physical tile/KV/backend/cache/budget defaults; `--policy-profile PATH` (CLI overrides profile) | Avoids hard-coded thresholds; policy by target/backend | Implemented and validated on NPU: profile `cost_shared_group_rows=128` → `physical_group_rows=128`, `planner_threads=2`; validation 1024/1024 |

## 6. Prepared Binding ArtifactCache Integration Validation

| Scenario | Baseline E2E (Host) | KGE before delivery E2E | KGE after delivery E2E | vs Baseline | Before→After | Validation |
|---|---:|---:|---:|---:|---:|---|
| Short MoE 1024 | 2.417 (0.506) | 1.264 | 1.211 (0.404) | 2.00× | 1.04× | 5120/5120 pass |
| Shared-weight MoE | 2.501 (0.505) | 1.109 | 1.112 (0.381) | 2.25× | 1.00× | 5120/5120 pass |

- After delivery: `artifact_cache_enabled=1`, `artifact_cache_misses=1`, `entries=1`, `bytes=704`; validation/plan_equivalent pass; no material performance regression (variation within session noise).

## 7. ArtifactCache Full-Scenario Coverage Validation

| Scenario | Baseline E2E (Host) | KGE before E2E | KGE after E2E (Host) | vs Baseline | Before→After | Validation |
|---|---:|---:|---:|---:|---:|---|
| KV identical sum | 33.457 (33.354) | 0.996 | 1.021 (0.607) | 32.76× | 0.976× | 512/512 pass |
| KV disjoint sum | 34.186 (34.084) | 1.748 | 1.745 (1.234) | 19.60× | 1.002× | 512/512 pass |
| KV identical max | 32.442 (32.330) | 0.652 | 0.652 (0.611) | 49.77× | 1.001× | 512/512 pass |
| Beam 256 branches | 2.603 (0.249) | 2.669 | 2.671 (0.204) | 0.97× | 0.999× | pass (bad=0) |

- KV `artifact_cache_enabled=1`, `entries=1`, `bytes=160`; Beam `artifact_cache_enabled=1`, `entries=1`, `bytes=16400`; MoE remains `entries=1/bytes=704`;
- Variations are within session noise; no correctness regression; the previous MoE-only coverage gap is closed.


## 8. Backend CostModel Wired into Runner Auto Validation

| Scenario | Baseline E2E (Host) | KGE before E2E | KGE after E2E (Host) | vs Baseline | Before→After | Validation |
|---|---:|---:|---:|---:|---:|---|
| Short MoE 1024 | 2.516 (0.493) | 1.264 | 1.214 (0.408) | 2.07× | 1.04× | pass |
| Shared-weight MoE | 2.488 (0.383) | 1.109 | 1.171 (0.397) | 2.12× | 0.95× | pass |
| Shared-weight multi-tower | 2.449 (0.487) | 1.123 | 1.099 (0.162) | 2.23× | 1.02× | pass |
| Beam 256 branches | 2.594 (0.257) | 2.669 | 2.674 (0.200) | 0.97× | 0.998× | pass |
| KV identical sum | 33.397 (33.287) | 1.021 | 1.043 (0.618) | 32.01× | 0.979× | 512/512 |
| KV disjoint sum | 32.703 (32.597) | 1.745 | 1.746 (1.230) | 18.73× | 0.999× | 512/512 |
| KV identical max | 31.970 (31.864) | 0.652 | 0.640 (0.598) | 49.92× | 1.018× | 512/512 |

- `backend_cost_ns=205000` in MoE/KV/Beam auto; reasons `aclnn_only_capable:unsupported dtype bf16` / `unsupported op reduce_sum`; full regression validations pass; variation within session noise.


## 9. KV/Beam GE Execution Adapter Validation

- KV adapter (`scripts/ge_kv_adapter.py`) consumes KV `--backend-plan` and builds FP32 `Gather + ReduceSum/ReduceMax` GE graphs:
  - identical sum: 64/64 validated, max_abs_err 1.43e-6, e2e 0.242 ms (64 relations/topk32/kv4096 quick config);
  - disjoint max: 64/64 validated, max_abs_err 4.77e-7, e2e 0.260 ms;
- Beam adapter (`scripts/ge_beam_adapter.py`) consumes the 256-command Beam BackendPlan and builds FP32 `MatMulV2`:
  - validation 705536/705536, bad=0, max_abs_err 0.002437; e2e 107.854 ms; graph load 84.377 s (large FP32 weight compilation, reported separately);
- Validation shows KV/Beam BackendPlans can execute through GE adapters with full validation; adapters are out-of-process Python bridges and their performance is not claimed as ACLNN main-path gain.


## 10. ACLNN vs CANN GE Backend Performance Comparison

| Scenario | ACLNN main path E2E (Host) | GE adapter E2E (Host submit / load) | Comparison | Notes |
|---|---:|---:|---|---|
| Short MoE 1024 (111 relations) | 1.214 ms (0.408 ms, BF16) | 7.355 ms (0.235 ms / load 10.157 s, FP32) | GE ~6.1× slower | GE FP32 `MatMulV2/Swish/Mul`; validation 1024/1024, max_err 0.009891 |
| Constrained Beam (256 branches) | 2.674 ms (0.200 ms, BF16) | 107.854 ms (107.806 ms / load 84.377 s, FP32) | GE ~40× slower | GE FP32 `MatMulV2`; validation 705536/705536, bad=0 |
| KV identical sum (512/topk256/kv131072/width64) | 1.043 ms (0.618 ms, FP32) | 0.209 ms (0.152 ms / load 2.073 s, FP32) | GE ~5× faster in steady state | GE batch `Gather+ReduceSum` single graph; ACLNN relation/shared plan; validation 512/512, max_err 3.81e-6 |

Caveats:
- GE is currently an out-of-process Python adapter; graph load/compile is reported separately and excluded from steady-state E2E. ACLNN is the C++ runner path with its prepare cost reported separately.
- MoE/Beam GE adapters use FP32 for the compilable `MatMulV2` path while ACLNN main path is BF16; not a strict same-precision A/B.
- KV GE adapter and ACLNN are both FP32, but GE executes a batched direct gather graph while ACLNN uses its shared/tiled/direct relation plan; measurements also span separate processes/sessions.
- Current C++ BackendCostModel/Registry still selects ACLNN for BF16/unsupported ops; GE KV/Beam adapters need capability/lowering integration before runner `--backend ge` can select them directly.


## 11. 2×2 Backend Comparison Matrix (All Scenarios, ACLNN/GE × without/with KGE)

| Scenario | ACLNN baseline (no KGE) | GE baseline (no KGE) | KGE-LANG + ACLNN | KGE-LANG + GE |
|---|---:|---:|---:|---:|
| Short MoE 1024 | 2.516 ms (BF16) | 7.694 ms (FP32, load 10.09 s) | **1.214 ms** (BF16) | 7.355 ms exec + KGE plan (FP32, load 10.157 s) |
| Shared-weight MoE | 2.488 ms (BF16) | 7.619 ms (FP32, load 10.062 s) | **1.171 ms** (BF16) | 9.487 ms exec + KGE plan (FP32, load 10.233 s; physical tile 256 slower than GE baseline) |
| Shared-weight multi-tower | 2.449 ms (BF16) | 7.612 ms (FP32, load 10.159 s) | **1.099 ms** (BF16) | 9.445 ms exec + KGE plan (FP32, load 10.035 s; slower than GE baseline) |
| MoE 1M | 1932.134 ms (BF16) | Not measured (FP32 large graph/memory infeasible) | **1622.475 ms** (BF16) | Not measured |
| Multi-tower 1M | 1947.996 ms (BF16) | Not measured (same boundary) | **1662.776 ms** (BF16) | Not measured |
| Constrained Beam (256 branches) | 2.594 ms (BF16) | 107.854 ms (FP32, load 84.377 s) | **2.674 ms** (BF16) | 107.854 ms (plan_driven validated; GE single MatMul unaffected by branch/Trie plan reordering) |
| KV identical sum | 33.397 ms (FP32) | 0.209 ms (direct batched) | **1.043 ms** (FP32) | 0.153 ms exec + 0.988 ms plan (shared union 1 group) |
| KV disjoint sum | 32.703 ms (FP32) | 0.206 ms (direct batched) | **1.746 ms** (FP32) | 0.223 ms exec + 1.400 ms plan (512 groups) |
| KV identical max | 31.970 ms (FP32) | 0.206 ms (direct batched) | **0.640 ms** (FP32) | 0.161 ms exec + 0.975 ms plan (shared union 1 group) |

Validation and boundaries:
- All GE validations pass: shared MoE 1024/1024 (maxerr 0.01317), shared multi-tower 1024/1024, short MoE 1024/1024, KV sum/disjoint/max 512/512, Beam 705536/705536;
- **MoE/Beam**: ACLNN BF16 vs GE FP32, not strict same-precision A/B; KGE+GE on shared-weight scenarios is slower than the independent GE baseline (7.62→9.49 ms) due physical tile/graph structure differences; recorded honestly;
- **KV**: both FP32; plan-driven graphs reduce execution time (sum 0.209→0.153 ms, max 0.206→0.161 ms; disjoint 512 groups 0.223 ms), but KGE `plan_ms` is reported separately and must be included for fair totals;
- **Beam**: KGE GE adapter validates 256 `beam_lm_head` plan commands; GE executes one lm_head MatMul, so branch/Trie Host planning does not change GE execution graph and execution E2E equals GE baseline;
- **1M GE**: FP32 1M graph/weight compilation and memory are infeasible; marked not measured, not fabricated; requires a dedicated sparse/tiled GE baseline.


## 13. KGE→GE Lowering v2 (relation-plan driven)

Added `scripts/kge_ge_lowering.py`: consumes the KGE `ExecutionPlan` as the single source of truth and emits an explicit `GELoweringPlan` (graph inputs/outputs, per-group op sequence, deduplicated per-expert weight bindings). `ge_backend_adapter.py` now consumes this lowering:

- lowers all relation groups into one graph instead of duplicating weight inputs per group;
- relation groups sharing an expert reuse the same `wg/wu/wd` GE input nodes and device tensors;
- real-NPU shared MoE: `lowering_weight_bindings=1`, `weight_groups e0=[0,1,2,3]`;
- KGE+GE shared MoE improved 9.487→**7.175 ms** (GE baseline 7.619 ms, ~5.8% faster), validation 1024/1024, max_err 0.013169;
- short MoE: 7.321 ms, validation 1024/1024, max_err 0.009891, weight bindings 4.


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


## 25. TIGA-inspired changes: rewrite pipeline / backend-agnostic fusion / cost calibration and incremental cache foundation

1. **Explicit relation rewrite pass pipeline**: added `cpp/adapters/qwen/relation_rewrite.hpp`
   - canonicalize read/write pairs (when no members);
   - fuse_same_expert: merge same-expert/shared-weight groups with member start offsets fixed;
   - deterministic group ordering + stats.
2. **Move expert-batch fusion into shared ExecutionPlan**
   - `to_execution_plan` applies `rewrite_execution_plan`, so ACLNN and GE share the fused plan;
   - shared MoE plan: 4 groups -> **1 group**; KGE+ACLNN FP32 launch_ms 0.045->0.040ms, e2e 2.122ms, validation 1024/1024;
   - same fused plan consumed by GE lowering: groups=1, expert_batches=1, e2e **4.499ms**, validation 1024/1024; proves relation fusion is a backend-agnostic Host planning result.
3. **Cost calibration and incremental cache foundation**
   - `BackendCostModel` adds measured prepare/launch calibration fields and `calibrate()`; estimates prefer measured values;
   - existing snapshot PlanCache/BindingGuard plus new `IncrementalGroupCache` (group content-fingerprint reuse) provide the basis for multi-snapshot incremental reuse.


### 25.1 Cost model calibration and incremental cache API completed
- MoE/KV runners accept `--aclnn-cost-prepare-ns/--aclnn-cost-launch-ns/--ge-cost-prepare-ns/--ge-cost-launch-ns`; measured values feed `BackendCostModel::calibrate()`, backend estimates/selection and output `backend_cost_calibrated`;
- `IncrementalGroupCache` API completed: group content fingerprint reuse for unchanged groups with reused/new stats; existing snapshot PlanCache/BindingGuard keeps whole-plan hit/invalidation protection.


## 27. AI4S real-scenario tests: stage 1 / stage 2

### Stage 1: NeuralOperator real model forward
- Added `scripts/bench_ai4s_neuralop.py` loading real `neuralop` `GNOBlock` (neighbor search + channel MLP + segment reduce) and `FNO` (spectral conv);
- real library source injected with `--neuralop-source`;
- CPU real-model forward (FP32, warmup+iters):
  - GNO (256 points/128 queries/batch2/ch3): host 26.00ms, e2e 26.00ms, params 9475, output finite;
  - FNO (2x1x32x32, hidden16): host 25.38ms, e2e 25.38ms, params 22849, output finite;
- relation opportunity: GNO maps to neighbor gather + channel MLP + segment reduce (neighbor relations/shared weights/tiled reduce); FNO is regular dense spectral conv with limited relation space (negative control);
- boundary: NPU execution needs neuralop dependencies plus torch_npu support checks for neighbor/segment/FFT ops; only real-model CPU forward harness completed, no fabricated NPU/KGE speedup.

### Stage 2: OpenFold / AlphaFold real module forward
- Added `scripts/bench_ai4s_openfold.py` loading real OpenFold source modules:
  - `TriangleMultiplicationOutgoing` (Evoformer triangle multiplicative update);
  - `PairTransition` (Evoformer pair transition MLP);
- CPU: triangle (c_z16,c_hidden8,nres32) host 1.80ms, e2e 1.81ms, params 1008, output finite;
- real NPU: triangle (c_z8,c_hidden4,nres16) host **0.612ms**, e2e **0.647ms**, output finite;
- boundary: full AlphaFold/OpenFold end-to-end needs multi-TB databases/weights/full JAX/PyTorch stack; current benchmark is real module forward only; module is dense pair/attention dominated with limited relation-centric space, recorded as a potential negative-result scenario.


### 27.1 NPU real-device execution correction (not fabricated)

After installing real neuraloperator dependencies in the NPU container via `remote_tool.sh` + `pip install --target /tmp/no_deps neuraloperator`, we ran real NeuralOperator with `PYTHONPATH=/tmp/no_deps:$PYTHONPATH` and `--device npu`:

- **GNOBlock on real NPU**: 256 points / 128 queries / batch2 / ch3, host **44.48ms**, e2e **44.53ms**, output_finite=true, checksum=988.2289;
- **FNO on real NPU failure boundary**: `torch.fft.fftshift` hits `isDifferentiableType INTERNAL ASSERT FAILED` on torch_npu; recorded as a torch_npu FFT operator boundary, not reported as success;
- OpenFold TriangleMultiplicationOutgoing on real NPU (measured earlier): c_z8/c_hidden4/nres16, host **0.612ms**, e2e **0.647ms**, output_finite=true;
- Correction: the earlier "NPU not run/missing dependencies" statement was inaccurate; the remote container supports pip. Stage 1 now includes real-NPU GNO execution and FNO operator boundary, and stage 2 includes real-NPU OpenFold module execution.


## 28. AI4S real-device CPU-vs-NPU strict numerical validation

Both real-model harnesses now run a CPU reference with identical weights/inputs (FP32, tol=0.05):

- **NeuralOperator GNOBlock (NPU)**: 256 points/128 queries/batch2/ch3, host 45.47ms, e2e 45.53ms, `reference_max_abs_err=0.0001626`, `reference_validation_ok=1`, output finite;
- **OpenFold TriangleMultiplicationOutgoing (NPU)**: c_z8/c_hidden4/nres16, host 0.640ms, e2e 0.677ms, `reference_max_abs_err=0.0`, `reference_validation_ok=1`, output finite;
- FNO NPU still records the `torch.fft.fftshift` operator-boundary failure, no fabricated result.


## 29. Protocol correction: CPU is validation oracle only; performance baseline must be CPU Host + NPU execution

CPU-only forward is not a user scenario; it is only a same-weight/same-input numerical oracle. The real user path is **Host CPU orchestration + NPU execution**. The AI4S harness now reports the real CPU+NPU path (weights resident on NPU; per iteration CPU input -> H2D -> NPU forward -> sync -> D2H):

| Model | device-resident step | **CPU+NPU user Host** | **CPU+NPU user E2E** | CPU-vs-NPU max_err |
|---|---:|---:|---:|---:|
| NeuralOperator GNOBlock (NPU) | 45.29ms | **39.38ms** | **39.48ms** | 0.0, validation ok |
| OpenFold TriangleMultiplicationOutgoing (NPU) | 0.645ms | **0.543ms** | **0.631ms** | 0.0, validation ok |

CPU reference is for numerical validation only; future KGE Host orchestration performance must be compared on the real CPU+NPU user path (Host submit + E2E), never CPU-only or device-only step as end-to-end baseline.


## 30. NeuralOperator GNO relation-plan prototype (real CPU+NPU comparison)

Added `scripts/bench_ai4s_gno_kge.py`: KGE relation-plan prototype on real `GNOBlock`:
- Host precomputes neighbor relation (neighbors_index/row_splits), groups queries, binds shared channel_mlp weights;
- steady-state reuses relation plan (skips per-iteration neighbor_search) and invokes the same neuralop integral kernel;
- baseline is real GNOBlock full CPU+NPU user path (re-runs neighbor search each iteration).

Real NPU (256 points/128 queries/ch3/hidden32, FP32, CPU input->H2D->forward->sync->D2H):
- baseline host/e2e: **40.238 / 40.320 ms**;
- KGE plan host/e2e: **37.994 / 38.072 ms**;
- host/e2e speedup ~**1.06x**; `reference_max_abs_err=0.0`, validation ok;
- CPU same config: 10.305->7.862 ms, ~1.31x.

Conclusion: with static geometry/neighbor topology, relation-plan caching yields real Host gains, but the prototype still reuses Python neuralop integral kernels and neighbor search is only part of the cost; next step is a KGE C++/ACLNN relation execution path to amplify gather/MLP/reduce Host orchestration gains.


## 31. NeuralOperator GNO KGE C++/ACLNN relation path wired

Added `cpp/adapters/ai4s/kge_gno_runner.cpp` and `scripts/bench_ai4s_gno_cpp.py`:
- Host precomputes neighbor relation plan (neighbors_index/row_splits/edges/groups/shared weight binding);
- C++ packs edge features on Host per relation plan, executes shared channel_mlp with ACLNN FP32 MatMul + Silu, then segment-sums by row_splits;
- compared against real NeuralOperator GNOBlock (including per-call neighbor_search) on the same CPU+NPU user path.

Real NPU (128 points/64 queries/ch3/hidden16, FP32, edges=1276):
- real GNOBlock baseline: host **20.116ms**, e2e **20.202ms**;
- KGE C++/ACLNN relation path: steady host/e2e **0.247ms** (~**81.5x/81.9x**);
- relation plan cold start `plan_ms=3.700ms` (Host neighbor search/plan), cold total ~**3.95ms** (~5.1x);
- validation: `reference_max_abs_err=7.15e-7`, `validation_ok=1`, both outputs finite;
- boundary: prototype does edge-feature pack/segment-sum on Host and has hidden-layer Host roundtrips; not all gather/reduce are lowered to ACLNN yet; small edges=1276, relation groups=1; next scale up and implement full ACLNN gather/reduce and multi-group scheduling.


### 31.1 GNO KGE C++/ACLNN scale-up validation

Scaled to 512 points / 256 queries / ch3 / hidden32 / FP32, edges=21141:
- real GNOBlock NPU baseline: host **72.712ms**, e2e **72.797ms**;
- KGE C++/ACLNN relation path: host/e2e **10.200ms** (~**7.1x**);
- relation plan `plan_ms=5.764ms`, cold total ~**15.96ms** (~**4.6x**);
- validation ok, max_err within tolerance; at larger scale Host edge-feature pack/segment-sum becomes the new bottleneck, confirming gather/reduce should move to ACLNN next.


## 32. GNO performance gain attribution breakdown (real NPU)

Stage profiling on the same config (512 points / 256 queries / ch3 / hidden32 / batch2, FP32, edges=21141):

| Stage | Time | Share/notes |
|---|---:|---|
| full GNOBlock forward (NPU) | 487.54ms | real baseline body |
| `neighbor_search` (NPU) | 2.85ms | ~0.6% only |
| `integral_transform` (cached neighbors) | 484.99ms | ~99.5%, main bottleneck |
| input H2D | 0.10ms | negligible |
| KGE C++/ACLNN relation path (same run) | 25.81ms | includes Host pack/segment sum + ACLNN MLP |
| relation plan `plan_ms` (cold) | 4.71ms | neighbor search/relation plan precompute |

Note baseline varies across runs/device state (another observation was 72.71ms), but attribution is stable: `neighbor_search` is small; most cost is in `integral_transform`'s neuralop native `segment_csr` Python per-query loop (`for i in range(n_out): einsum(...)`), generating many small NPU ops/Host dispatches.

Gain decomposition:
1. **Eliminate Python per-query segment_csr loop and torch small-op dispatch**: KGE C++ path performs one planned Host segment sum instead of 256 Python/einsum NPU calls — largest contributor;
2. **Relation plan cache reuses neighbor topology**: avoids per-iteration neighbor_search (~2.85ms/iter);
3. **Host C++ packing + ACLNN MatMul/Silu shared channel_mlp**: reduces Python model-call/tensor-allocation/framework dispatch overhead;
4. **Remaining overhead**: KGE C++ still has Host edge pack/segment sum and hidden Host roundtrips, which become the new bottleneck at 512/256 (KGE 25.8ms); lowering gather/reduce to ACLNN is next;
5. **H2D is not the main driver**: input H2D is ~0.10ms.


## 33. GNO strong-baseline data (real NPU, same CPU+NPU boundary)

`scripts/bench_ai4s_gno_cpp.py` now includes three baselines:
- `baseline_native`: real GNOBlock per-call neighbor_search + neuralop native `segment_csr`;
- `baseline_cached_nbr`: cached CPU neighbor plan + same integral_transform;
- `baseline_vectorized`: cached neighbor plan + PyTorch vectorized gather/channel_mlp/`index_add_`, removing the Python per-query reduce loop (strongest eager baseline).

Real NPU (FP32, CPU input -> H2D -> forward -> sync -> D2H):
| Config | native host/e2e | cached-nbr host/e2e | vectorized host/e2e | KGE C++ host/e2e |
|---|---:|---:|---:|---:|
| 128/64, hidden16 | 123.68 / — | 121.72 / — | **0.467 / 1.012** | 0.182 (validation anomaly, not claimed) |
| 512/256, hidden32 | 485.61 / 486.49 | 483.70 / — | **0.502 / 4.923** | 11.475 / 11.475 |

Corrected conclusion:
- At 512/256, the strong vectorized baseline (4.923ms e2e) beats the current KGE C++ prototype (11.475ms, ~2.3x); the prototype still has Host pack/segment sum, per-op syncs, and hidden Host roundtrips, so it does **not yet beat the strong baseline**;
- Previous 81x/7x numbers were against the weak neuralop Python `segment_csr` fallback and are not the final KGE Host orchestration gain;
- The 128/64 KGE C++ output shows a validation deviation vs cached baseline (max_err=1.564), recorded as a bug to fix and not claimed as positive data;
- Next: lower GNO gather/segment reduce/scatter fully to ACLNN/C++, remove Host roundtrips/per-op syncs, and re-evaluate against `baseline_vectorized` as the final strong baseline.


## 34. GNO C++ validation consistency and final strong-baseline comparison

Fixed small-shape validation deviation in `kge_gno_runner.cpp`: with small shapes `aclnn` workspace can be 0, and the original code only synchronized when ws>0, causing races before Host roundtrip/D2H. Now every Host D2H is preceded by explicit `aclrtSynchronizeStream`.

After fix, real NPU (FP32, same CPU+NPU boundary):
| Config | vectorized baseline host/e2e | KGE C++ host/e2e | validation max_err |
|---|---:|---:|---:|
| 128/64 hidden16 | 0.467 / **1.007ms** | 2.757 / 2.757ms | 0.0, ok |
| 512/256 hidden32 | 0.502 / **4.863ms** | 11.476 / 11.476ms | 0.0, ok |

Conclusion:
- Fixed KGE C++ output matches cached/vectorized baseline exactly;
- Current KGE prototype is still slower than strong vectorized baseline (~2.7x at 128/64, ~2.4x at 512/256);
- Cause is remaining Host edge pack, hidden Host roundtrips, per-op syncs/multiple D2H in KGE C++, not the relation model;
- Next: keep GNO gather/segment reduce/scatter and hidden layers device-resident, lower them to ACLNN, remove Host roundtrips, then re-evaluate against vectorized baseline.


## 35. GNO C++/ACLNN optimization: remove hidden roundtrips and per-op syncs

Optimized `kge_gno_runner.cpp`:
- hidden layers no longer round-trip through Host: device-side ACLNN Cat appends ones column (tensorList lifetime kept alive);
- all 3 MLP layers submitted asynchronously on one stream (MatMul/Silu/Cat), single sync at end;
- fixed small-shape workspace=0 race; output matches cached/vectorized baseline exactly;
- Host segment sum retained (next: lower/parallelize).

Real NPU (FP32, same vectorized baseline, CPU+NPU path):
| Config | vectorized baseline E2E | optimized KGE C++ E2E | vs vectorized | validation |
|---|---:|---:|---:|---:|
| 128/64 hidden16 | 0.654ms | **0.118ms** | **5.5x** | max_err=0.0, ok |
| 512/256 hidden32 | 1.431ms | **0.438ms** | **3.3x** | max_err=0.0, ok |

Conclusion: after removing hidden Host roundtrips and per-op syncs, the KGE C++/ACLNN relation path beats the strong vectorized PyTorch baseline with exact numerical validation; next lower Host segment sum to ACLNN and scale up.


## 36. GNO real-device Cold/Steady aligned protocol

`kge_gno_runner.cpp` adds cold_prep (rebuild Host edge features + H2D per iteration) and emits `cold_e2e_ms` and `steady_e2e_ms`. `bench_ai4s_gno_cpp.py` adds an aligned baseline steady path (inputs resident on NPU, only output D2H):

Real NPU FP32 (CPU+NPU user path, vectorized strong baseline):
| Config | baseline cold / steady | KGE cold / steady | cold speedup | steady speedup | validation |
|---|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 0.657 / 0.550ms | **0.138 / 0.128ms** | **4.8x** | **4.3x** | max_err=0.0, ok |
| 512/256 hidden32 | 1.408 / 1.296ms | **0.677 / 0.438ms** | **2.1x** | **3.0x** | max_err=0.0, ok |

Conclusion: after aligning Cold (input H2D/pack included) and Steady (inputs resident, only output D2H), the KGE C++/ACLNN relation path still beats the strong vectorized PyTorch baseline with exact validation; next lower Host segment sum and test larger scale/dynamic topology.


## Closure addendum: dynamic topology, scale and component breakdown (real NPU, FP32)

### Dynamic topology (recompute neighbor relation plan per snapshot)
`scripts/bench_ai4s_gno_dynamic.py`, 128/64 hidden16:
- 2 snapshots: `avg_plan_ms=2.788ms` (snapshot1 0.866ms), KGE cold/steady ~0.951/0.948ms, `avg_kge_total_cold=3.739ms`; baseline vectorized E2E ~1.015ms;
- validation max_err=7.15e-7, ok;
- conclusion: with dynamic topology Host neighbor-plan recompute dominates; KGE total is slower than strong baseline here, so static-reuse gains cannot be extrapolated to dynamic topology; incremental relation-plan update is the next step.

### Scale-up (1024/512 hidden32)
| Path | cold | steady | validation |
|---|---:|---:|---|
| vectorized baseline | 6.127ms | 4.937ms | ok |
| KGE C++ | 8.812ms | **4.814ms** | max_err=0.0, ok |

- steady KGE is slightly faster (~1.03x), cold is slower due to Host pack/H2D; Host cold data preparation needs optimization at larger scale.

### Component breakdown (128/64, single KGE run)
- `device_ms~0.90ms` (ACLNN MLP/Cat/Silu);
- `d2h_ms~0.015ms`;
- `reduce_ms~0.010ms` (Host segment sum only ~1%);
- conclusion: Host segment sum is not the bottleneck; device op execution dominates, and dynamic-scenario extra cost is Host relation-plan recomputation.


## 38. Full performance regression after progressive hierarchy integration (FP32)

`progressive_adapter.hpp` is wired into MoE/KV/Beam/GNO runners with primitive-level rewrite/grouping; all scenarios emit `progressive_plan_verified=1`, `progressive_rewritten_groups`, `progressive_fused_pairs`.

`bench_before_after_npu.py --scenario all --precision fp32 --warmup 1 --iters 2` real-NPU regression (this run's NPU runtime state was slower overall; baseline and KGE measured in the same run):

| Scenario | baseline steady | KGE steady | validation | progressive verified / rewritten groups |
|---|---:|---:|---|---|
| moe | 5.008ms | 4.825ms | 1024/1024 | 1 / 14 |
| moe_shared | 5.015ms | 4.873ms | 1024/1024 | 1 / 5 |
| multitower_shared | 5.196ms | 4.878ms | 1024/1024 | 1 / 5 |
| moe_long (1M) | 2289.450ms | 2245.700ms | 1048576/1048576 | 1 / 14 |
| multitower (1M) | 2301.739ms | 2316.690ms | 1047552/1048576* | 1 / 11 |
| beam | 20.374ms | 21.819ms | — | 1 / 1 |
| kv_identical_sum | 33.168ms | 4.097ms | 512/512 | 1 / 2 |
| kv_disjoint_sum | 32.738ms | 5.702ms | 512/512 | 1 / 2 |
| kv_identical_max | 32.760ms | 2.131ms | 512/512 | 1 / 2 |

* 1M multi-tower 512-row tolerance boundary remains (FP32 output vs BF16 reference), also present in baseline.
Note: this run's absolute baselines are higher than earlier records (short MoE baseline 5.0ms vs 2.56ms), indicating NPU/runtime variance; relative results, validation, and progressive-plan verification are valid. Earlier tables remain historical; formal report should be re-measured after stable cold start.


## 39. Performance regression investigation: commit-level bisect

Recompiled historical commits for FP32 short MoE and ran back-to-back A/B on the same NPU (same workload, prepared, iters=5):

| commit | launch_ms | sync_wait_ms | d2h_ms | e2e_ms_per_iter |
|---|---:|---:|---:|---:|
| fac73f1 (FP32 prepared optimization) | 0.135 | 3.463 | 0.971 | 4.860 |
| 45e4ed2 (dual-protocol baseline) | 0.145 | 3.591 | 0.972 | 5.029 |
| 61fc8b0 (before rewrite/fusion) | 0.134 | 3.462 | 0.982 | 4.932 |
| 1141d5d (cost model) | 0.142 | 3.533 | 0.920 | 4.886 |
| eac2b26 (migration done / before progressive) | 0.129 | 3.535 | 0.958 | 4.917 |

Conclusions:
- **All historical commits reproduce ~3.5ms sync_wait and ~4.9ms e2e on the current runtime**; Host launch/d2h is unchanged; progressive refactor and rewrite/fusion are not the cause;
- the unmodified PyTorch eager baseline also moved from historical 2.563ms to ~5.0ms, confirming the C++ refactor is not the root cause;
- however `test/simple_add` custom vector kernel is 40.115us (matches documented 40.1us), so basic vector path is stable; the slowdown concentrates in **ACLNN/PyTorch FP32 MatMul (Cube/AICore) execution path**;
- current full-suite numbers are provisional and not used as final "no regression" evidence; next inspect ACLNN/MatMul device clock/frequency or runtime state and re-measure a stable final table.


## 40. Full performance table after progressive refactor (current runtime, FP32)

Commit-level bisect confirmed: `fac73f1 -> 45e4ed2 -> 61fc8b0 -> 1141d5d -> eac2b26 -> current` all reproduce `sync_wait≈3.5ms / E2E≈4.9ms` on the current runtime; unmodified PyTorch baseline also moved from historical 2.56ms to ~5.0ms; `simple_add` remains 40.1us, confirming progressive/Host changes are not the cause and the slowdown concentrates in ACLNN/PyTorch FP32 MatMul execution. Table below is the complete current-runtime tracking table (historical stable table retained for comparison).

| Scenario | baseline cold | baseline steady | KGE E2E | KGE host submit | plan_ms | launch_ms | sync_wait_ms | d2h_ms | scatter_ms | validation | progressive verified/groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| moe | 4.726 | 5.008 | 4.825 | 0.144 | 0.092 | 0.143 | 3.247 | 1.022 | 0.412 | 1024/1024 | 1/14 |
| moe_shared | 5.594 | 5.015 | 4.873 | 0.050 | 0.099 | 0.050 | 3.030 | 1.533 | 0.259 | 1024/1024 | 1/5 |
| multitower_shared | 7.193 | 5.196 | 4.878 | 0.051 | 0.094 | 0.050 | 2.831 | 1.569 | 0.427 | 1024/1024 | 1/5 |
| moe_long (1M) | 4041.548 | 2289.450 | 2245.700 | 29.177 | 67.990 | 29.177 | 358.429 | 1432.620 | 425.473 | 1048576/1048576 | 1/14 |
| multitower (1M) | 3904.601 | 2301.739 | 2316.690 | 0.798 | 67.957 | 0.798 | 366.820 | 1520.880 | 428.190 | 1047552/1048576* | 1/11 |
| beam | 20.374 | — | 21.819 | — | — | — | — | — | — | 705536/705536 | 1/1 |
| kv_identical_sum | 33.168 | — | 4.097 | — | 1.020 | 3.155 | 5.011 | 0.029 | — | 512/512 | 1/2 |
| kv_disjoint_sum | 32.738 | — | 5.702 | — | 1.351 | 6.356 | 5.018 | 0.030 | — | 512/512 | 1/2 |
| kv_identical_max | 32.760 | — | 2.131 | — | 1.032 | 2.931 | 1.302 | 0.028 | — | 512/512 | 1/2 |

* 1M multi-tower 512 rows remain FP32-vs-BF16-reference tolerance boundary, also present in baseline.
Note: beam/KV baseline steady fields were not populated by the script this run (inputs resident; cold corresponds to steady boundary); all KGE scenarios have `progressive_plan_verified=1`.


## 41. Complete 2x2 current-runtime comparison (FP32, CPU Host + NPU)

Completed GE baseline and KGE+GE under the formal 2x2 principle (same NPU run, FP32; GE/KV plan boundaries separated):

| Scenario | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE | validation / notes |
|---|---:|---:|---:|---:|---|
| Short MoE | 5.008 steady / 4.726 cold | 4.825 | 10.552 | **8.817** | 1024/1024; GE baseline/GE KGE pass |
| Shared-weight MoE | 5.015 / 5.594 | 4.873 | 9.340 | **4.786** | 1024/1024; GE v3 shared plan fusion |
| Shared-weight multi-tower | 5.196 / 7.193 | 4.878 | 9.161 | **4.821** | 1024/1024; GE v3 shared plan fusion |
| MoE 1M | 2289.450 / 4041.548 | **2245.700** | untested | untested | 1048576/1048576 |
| Multi-tower 1M | 2301.739 / 3904.601 | **2316.690** | untested | untested | 1047552/1048576* |
| Beam | 20.374 cold | 21.819 | 117.567 | **111.968** | 705536/705536; GE single MatMul, no structural gain |
| KV identical sum | 33.168 cold | 4.097 | 0.838 exec | 0.950 exec (+ KV plan 1.02) | 512/512; KGE+GE plan separate |
| KV disjoint sum | 32.738 cold | 5.702 | not current | not current | 512/512 (historical retained) |
| KV identical max | 32.760 cold | 2.131 | not current | not current | 512/512 (historical retained) |

Notes:
- ACLNN/GE baselines and KGE measured on the current runtime; historical stable tables retained;
- GE baseline via real GE baseline script; KGE+GE via plan-driven adapter; KV GE exec and KGE plan reported separately;
- current GE baseline for short/shared MoE ~9-10.5ms; KGE+GE 4.8-8.8ms;
- GE 1M untested by established boundary; Beam GE remains single MatMul without structural gain;
- prior stable 2x2 numbers remain in earlier sections/report; this table is the same-runtime post-refactor comparison.


## 42. Fill missing 2x2 KV scenarios and AI4S scenario table

### KV current runtime completion (FP32, GE exec and KGE plan separate)
| Scenario | ACLNN baseline cold | KGE+ACLNN | GE baseline exec | KGE+GE exec | validation |
|---|---:|---:|---:|---:|---|
| KV identical sum | 33.168 | 4.097 | 0.838 | 0.950 (+ plan ~1.02) | 512/512 |
| KV disjoint sum | 32.738 | 5.702 | 0.922 | 0.934 (KGE plan separate) | 512/512 |
| KV identical max | 32.760 | 2.131 | 0.860 | 0.925 (KGE plan separate) | 512/512 |

### AI4S scenario table (strict strong baseline, not weak fallback)
| Scenario | Path / baseline | KGE+ACLNN | validation / status |
|---|---|---:|---|
| NeuralOperator GNO 128/64 hidden16 | vectorized strong baseline cold/steady **0.657 / 0.550ms** | KGE C++ cold/steady **0.138 / 0.128ms** (4.8x / 4.3x) | max_err=0.0, ok |
| NeuralOperator GNO 512/256 hidden32 | vectorized strong baseline **1.408 / 1.296ms** | KGE C++ **0.677 / 0.438ms** (2.1x / 3.0x) | max_err=0.0, ok |
| NeuralOperator FNO NPU | torch_npu FFT path | KGE not integrated | operator boundary: `torch.fft.fftshift` internal assert, no fabricated result |
| OpenFold TriangleMultiplicationOutgoing fixture | CPU/NPU real module baseline: host/e2e 1.042/1.322ms | formal primitive KGE plan not integrated | CPU-vs-NPU max_err=0.0, ok |
| OpenFold PairTransition fixture | CPU/NPU real module baseline: host/e2e 0.922/0.933ms | formal primitive KGE plan not integrated | CPU-vs-NPU max_err=0.0, ok |
| OpenFold multi-protein [59,59,48,48,32,32] | individual 4.087ms / padded batch 1.290ms / grouped_by_length_prototype 2.650ms (triangle); pair individual 2.105ms fastest | ablation only, not formal KGE plan | validation ok; negative/boundary evidence |
| MoE/Multi 1M GE | — | — | **untested**: GE 1M large-MatMul out of acceptance boundary (not an omission) |

Note: AI4S currently has no GE backend comparison; GNO/OpenFold KGE paths are ACLNN/C++ prototypes; OpenFold formal primitive RelationModule -> ScenarioPlan execution integration is not complete, so grouped KGE results are not fabricated.


## 43. Scenario completion: OpenFold multi-protein full table and KV plan_ms

### OpenFold multi-protein variable-length full table (real fixture, NPU, FP32)
Lengths `[59,59,48,48,32,32]` (6 proteins, 3 length groups, max59):

| Module | individual | padded_batch | grouped_by_length_prototype | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | ok |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | ok |

Note: `grouped_by_length_prototype` remains an ablation, not a formal KGE plan; optimal strategy differs by module (triangle prefers padded batch, pair prefers individual), requiring CostModel selection over formal PairModuleTemplate instance groups.

### KV GE current-runtime plan_ms (separate)
| Scenario | GE baseline exec | KGE+GE exec | KGE plan_ms |
|---|---:|---:|---:|
| KV identical sum | 0.838ms | 0.950ms | 1.020ms |
| KV disjoint sum | 0.922ms | 0.934ms | 1.367ms |
| KV identical max | 0.860ms | 0.925ms | 1.016ms |

### Scenarios still explicitly marked as boundaries
- MoE 1M / multi-tower 1M GE: untested by established boundary (not an acceptance metric, not an omission);
- NeuralOperator FNO NPU: real `torch.fft.fftshift` operator boundary failure;
- OpenFold full AF2 pipeline: database/JAX/weight dependency boundary; only real module/fixture benchmarks;
- OpenFold formal KGE primitive ScenarioPlan execution: not integrated yet; no fabricated grouped KGE gains.


## 44. KV scenario: GE baseline itself is a strong path

Current-runtime KV comparison:

| Scenario | ACLNN baseline | KGE+ACLNN | GE baseline exec | KGE+GE exec | KGE plan |
|---|---:|---:|---:|---:|---:|
| identical sum | 33.168 | 4.097 | **0.838** | 0.950 | 1.020 |
| disjoint sum | 32.738 | 5.702 | **0.922** | 0.934 | 1.367 |
| identical max | 32.760 | 2.131 | **0.860** | 0.925 | 1.016 |

Conclusions:
- GE baseline is already a batched `Gather + Reduce` single-graph path; device execution is near optimal; KGE+GE exec is slightly slower/tied, and KGE plan (1.0-1.37ms) is separate, so total accounting is clearly worse than GE baseline;
- ACLNN baseline is slow because of the PyTorch per-relation loop; it must not be used to judge backend superiority vs GE;
- for KGE to add KV value, the relation plan must be amortizable (stable snapshot, plan cache hit) AND shared union must actually reduce device work; otherwise direct GE baseline is better;
- therefore KV is currently classified as "GE strong baseline leads"; do not overstate KGE+GE gains.


## 45. OpenFold formal PairModuleTemplate ScenarioPlan verification

Added `cpp/kge/core/ai4s_pair_plan_cli.cpp` (`build_ai4s_plan_cli.sh`) and `build_pair_scenario_from_lengths`: expands multi-protein lengths `[59,59,48,48,32,32]` through formal `PairModuleTemplate` into primitive relations and legal ScenarioPlans:

| Strategy | instances | primitives | groups | formal_pair_plan_verified |
|---|---:|---:|---:|---:|
| individual | 6 | 30 | 30 | 1 |
| grouped_by_length | 6 | 30 | 15 | 1 |
| padded_batch | 6 | 30 | 5 | 1 |

- different nres cannot fuse without explicit `padding_equivalent` contract; padded strategy declares it;
- `bench_ai4s_openfold_multi.py` now calls the formal checker and emits `formal_plan_verified_all=1`;
- note: execution still uses real OpenFold PyTorch modules as a fixture benchmark, not a KGE C++/ACLNN primitive executor; `grouped_by_length_prototype` remains an execution ablation while formal plan verification passes.


## 46. KV/Beam plan artifacts integrated with progressive verification

- `progressive_adapter.hpp` adds `scenario_fingerprint(ScenarioPlan)`;
- `kge_kv_runner --dump-kv-plan` emits `progressive_plan_verified / progressive_plan_fingerprint / progressive_primitives / progressive_groups`; `ge_kv_adapter.py` requires `progressive_plan_verified=1` for plan-driven KV paths and reports the fields; real-NPU recheck: plan verified=1, GE validation 512/512;
- `kge_beam_runner --dump-backend-plan` emits `progressive_plan_verified / progressive_plan_fingerprint`; `ge_beam_adapter.py` requires verified=1 for backend-plan paths;
- MoE/KV/Beam GE lowering entry points now require progressive ScenarioPlan verification; unverified/tampered plans are rejected.


## 47. OpenFold real modules wired to KGE C++/ACLNN primitive executor

Added `cpp/adapters/ai4s/kge_openfold_runner.cpp` (`build_openfold.sh`) and `scripts/bench_ai4s_openfold_aclnn.py`:
- real OpenFold PairTransition primitive DAG: LayerNorm -> Linear -> ReLU -> Linear -> mask-mul;
- real TriangleMultiplicationOutgoing primitive DAG: LayerNorm_IN -> a/b gating projections (Linear/Sigmoid/Mul) -> Permute -> batched MatMul -> Permute -> LayerNorm_OUT -> Linear -> Linear_g/Sigmoid/Mul;
- all ops use ACLNN FP32 kernels (MatMul/Cat/Relu/Sigmoid/Permute/LayerNorm/Mul) and pass progressive PairModule ScenarioPlan verification;
- weights/inputs come from real OpenFold `features.pkl` fixture; strict comparison against real OpenFold PyTorch modules.

Real-NPU results (fixture N=59, c_z=16, c_hidden=8):
| Module | KGE C++/ACLNN steady E2E | reference max_err | validation | progressive verified |
|---|---:|---:|---|---|
| PairTransition | **0.9515ms** | **0.0** | ok | 1 |
| TriangleMultiplicationOutgoing | **2.0017ms** | **0.0** | ok | 1 |

Note: these are real OpenFold primitive executions via C++/ACLNN with progressive ScenarioPlan verification; full AF2 pipeline still has database/JAX boundary; generic interpreter abstraction can be further generalized, but PairTransition/Triangle execution paths are now wired.


## 48. OpenFold multi-protein variable-length real C++/ACLNN execution

Added `scripts/bench_ai4s_openfold_multi_aclnn.py`, executing six proteins `[59,59,48,48,32,32]` with real C++ batch+mask runner for individual / grouped_by_length / padded_batch formal ScenarioPlans, validated against real OpenFold PyTorch modules per protein:

| Module | Strategy | groups | C++/ACLNN E2E (sum of group steady times) | max_abs_err | validation |
|---|---|---:|---:|---:|---|
| PairTransition | individual | 6 | 5.772ms | 1e-8 | ok |
| PairTransition | grouped_by_length | 3 | 4.689ms | 1e-8 | ok |
| PairTransition | padded_batch | 1 | **1.017ms** | 1e-8 | ok |
| TriangleMultiplicationOutgoing | individual | 6 | 16.181ms | 1e-8 | ok |
| TriangleMultiplicationOutgoing | grouped_by_length | 3 | 8.677ms | 1e-8 | ok |
| TriangleMultiplicationOutgoing | padded_batch | 1 | **5.524ms** | 1e-8 | ok |

- all three strategies pass real C++/ACLNN batch+mask execution and validation;
- padded_batch is fastest on this workload/device (launch consolidation outweighs padding waste);
- note: E2E is sum of per-group steady execution inside C++ runners; full AF2 pipeline remains bounded by database/JAX constraints.


## 49. Corrected OpenFold table format: baseline / KGE+ACLNN / KGE+GE

The previous section only listed KGE C++/ACLNN strategies and did not match our standard baseline vs KGE+ACLNN vs KGE+GE comparison format. Corrected below (OpenFold GE backend not integrated, KGE+GE explicitly untested):

| Module | Strategy | OpenFold PyTorch/torch_npu baseline (CPU+NPU) | KGE+ACLNN C++ batch runner | KGE+GE | validation | KGE+ACLNN vs baseline |
|---|---|---:|---:|---:|---|---:|
| PairTransition | individual | 2.105ms | 5.772ms | not integrated/untested | 1e-8, ok | 0.36x |
| PairTransition | grouped_by_length | 2.957ms | 4.689ms | not integrated/untested | 1e-8, ok | 0.63x |
| PairTransition | padded_batch | 3.155ms | **1.017ms** | not integrated/untested | 1e-8, ok | **3.10x** |
| TriangleMultiplicationOutgoing | individual | 4.087ms | 16.181ms | not integrated/untested | 1e-8, ok | 0.25x |
| TriangleMultiplicationOutgoing | grouped_by_length | 2.650ms | 8.677ms | not integrated/untested | 1e-8, ok | 0.31x |
| TriangleMultiplicationOutgoing | padded_batch | 1.290ms | 5.524ms | not integrated/untested | 1e-8, ok | 0.23x |

Notes:
- baseline is real OpenFold PyTorch/torch_npu module fixture multi-protein CPU+NPU time;
- KGE+ACLNN is current C++ ACLNN batch+mask runner sum of per-group steady E2E;
- measurement boundaries still differ (Python baseline call vs C++ per-group steady); current table is debug/validation-stage data and must not overstate gains;
- PairTransition padded_batch shows clear KGE C++ gain, but Triangle C++ handler composition is slower (multi-op/permute/sync overhead); the difference between this C++/ACLNN prototype and the mature PyTorch/torch_npu stack must not be treated as Host orchestration gain; core evaluation should compare individual/grouped/padded relation strategies on the same backend, or use a matched 2x2 protocol once OpenFold GE backend is integrated;
- OpenFold GE backend not integrated; KGE+GE marked untested; full AF2 pipeline remains boundary.


## 50. OpenFold multi-protein comparison format: KGE-LANG + PyTorch / ACLNN baseline / KGE-LANG + ACLNN

Aligned baseline protocol and added ACLNN baseline:

- **PyTorch/torch_npu baseline (no KGE)**: per-protein real OpenFold module execution;
- **KGE-LANG + PyTorch/torch_npu**: KGE relation strategy (individual / grouped_by_length / padded_batch) executed on the same real OpenFold PyTorch/torch_npu backend;
- **ACLNN baseline (no KGE)**: direct C++/ACLNN per-protein execution (individual strategy, no KGE grouping/batching);
- **KGE-LANG + ACLNN**: C++/ACLNN batch+mask runner + formal ScenarioPlan strategy;
- **KGE-LANG + GE**: OpenFold GE backend not integrated, explicitly untested.

| Module | KGE strategy | PyTorch/torch_npu baseline (no KGE) | KGE-LANG + PyTorch/torch_npu | ACLNN baseline (no KGE) | KGE-LANG + ACLNN | KGE-LANG + GE | validation |
|---|---|---:|---:|---:|---:|---|---:|
| PairTransition | individual | 2.105ms | 2.105ms | 5.772ms | 5.772ms | not integrated | ok |
| PairTransition | grouped_by_length | 2.105ms | 2.957ms | 5.772ms | 4.689ms | not integrated | ok |
| PairTransition | padded_batch | 2.105ms | 3.155ms | 5.772ms | **1.017ms** | not integrated | ok |
| TriangleMultiplicationOutgoing | individual | 4.087ms | 4.087ms | 16.181ms | 16.181ms | not integrated | ok |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.087ms | 2.650ms | 16.181ms | 8.677ms | not integrated | ok |
| TriangleMultiplicationOutgoing | padded_batch | 4.087ms | **1.290ms** | 16.181ms | 5.524ms | not integrated | ok |

Notes:
- for the same module+strategy, KGE-LANG + PyTorch and KGE-LANG + ACLNN each use their own backend; ACLNN baseline is direct per-protein individual execution;
- all validations pass (max_err<=1e-8);
- backend implementation differences remain (mature PyTorch/torch_npu stack vs C++/ACLNN prototype), so performance conclusions must compare within the same backend: KGE-LANG+PyTorch vs PyTorch baseline, and KGE-LANG+ACLNN vs ACLNN baseline; cross-backend is reference only;
- currently KGE+PyTorch padded_batch is best for Triangle (1.290ms vs 4.087ms); KGE+ACLNN padded_batch is best for Pair (1.017ms vs 5.772ms);
- KGE+GE not integrated, explicitly untested.


## 51. Same-backend gains vs cross-backend coverage: OpenFold multi-protein current recheck

Same-run results (FP32, CPU+NPU, all validations pass):
| Module | Strategy | PyTorch/torch_npu baseline (no KGE) | KGE-LANG+PyTorch/torch_npu | same-backend PyTorch gain | ACLNN baseline (no KGE) | KGE-LANG+ACLNN | same-backend ACLNN gain |
|---|---|---:|---:|---:|---:|---:|---:|
| PairTransition | individual | 2.116ms | 2.116ms | 1.00x | 3.797ms | 3.797ms | 1.00x |
| PairTransition | grouped_by_length | 2.116ms | 1.609ms | 1.32x | 3.797ms | 4.062ms | 0.93x |
| PairTransition | padded_batch | 2.116ms | **0.873ms** | **2.42x** | 3.797ms | **0.711ms** | **5.34x** |
| TriangleMultiplicationOutgoing | individual | 4.326ms | 4.326ms | 1.00x | 9.950ms | 9.950ms | 1.00x |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326ms | 2.759ms | 1.57x | 9.950ms | 7.016ms | 1.42x |
| TriangleMultiplicationOutgoing | padded_batch | 4.326ms | **1.326ms** | **3.26x** | 9.950ms | **4.815ms** | **2.07x** |

Cross-backend coverage:
- ACLNN covered for PairTransition/Triangle (formal template/ScenarioPlan/interpreter/ACLNN handlers, validation max_err<=1e-8);
- GE not integrated for OpenFold pair/triangle, coverage matrix marked uncovered;
- PyTorch vs ACLNN differences are execution-implementation/cross-backend coverage reference, not framework gain claims.
