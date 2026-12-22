# Relation-Centric Host Orchestration — Design Overview (EN)

> See `reports/en/before_after_user_baseline_validation.md` for the latest typical-user before/after comparison; internal grouped/bucketed/GE numbers here are ablations/references.

## 1. Positioning

Target workload: **dynamic heterogeneous inference** (generative recommendation, sparse attention,
MoE, multi-tower, constrained beam search). Optimization target: **Host-side orchestration cost**,
not NPU device execution time.

Core two-level design:

1. **Relation Planning Layer**: input a batch of independent relations (op/weight, shape,
   TopK/KV descriptors, constraint trie, reducer). Each CPU thread performs pure Host work:
   descriptor validation, InferShape/Tiling, MemPlan (workspace/gather/scatter/offset/alignment),
   heterogeneous grouping/packing plans, constraint mask construction. Planning never calls
   ACL/CANN device APIs or allocates device memory, avoiding CANN/ATen global Host lock contention.
2. **Aggregate Execution Layer**: group relations by `(op, weight, shape/tower/expert)`, pack rows
   without padding, reuse preallocated input/output/workspace buffers, issue one aggregate ACLNN
   launch per group, and overlap Host planning/submission with device execution via double-buffered
   async pipelines. Homogeneous dense decode falls back to batching/static graph through the cost model.

Validated boundaries:
- The old "one worker/executor/stream per relation" model was disproved on real NPU (CANN/ATen Host
  lock contention degrades as W grows); parallelize planning, not device submission.
- Homogeneous dense decode (e.g., OneRec main path) shows no incremental advantage from relation
  orchestration; it is marked as a batching fallback.

## 2. Software Framework & Key Code

| Path | Role |
|---|---|
| `cpp/qwen_host_orch/kge_planner_agg_runner.cpp` | Two-level prototype: parallel relation planning + grouped packed execution + preallocated buffers; 15 dynamic scenarios / heterogeneous groups |
| `cpp/qwen_host_orch/kge_moe_runner.cpp` | Real MoE expert MLP component: real router/weights/ACLNN `gate→up→SiLU-mul→down`; online `relation_exec/grouped_exec`, `--planner decision`, 1M long sequence, TopK descriptor planning, double-buffered async pipeline |
| `cpp/qwen_host_orch/relation_plan.hpp`, `parallel_plan.hpp` | Relation execution plan, serial/parallel planning, flat token mapping, member coverage checks |
| `cpp/qwen_host_orch/relation_decision.hpp`, `kge_decision_bench.cpp` | Relation decision prototype: relation merge, weight sharing, KV union/dedup, dependency scheduling, coverage checks, and real-NPU benchmark |
| `cpp/qwen_host_orch/kge_beam_runner.cpp` | Constrained Beam component: real OneRec SID Trie planning + ACLNN lm_head aggregate scoring + async pipeline |
| `cpp/qwen_host_orch/kge_qwen_runner.cpp` | Qwen single-layer gate_proj validation: serial/relation parallel/pooled MemPlan/double buffer |
| `cpp/onerec_kge/onerec_kge.cpp`, `test_ext.cpp` | OneRec-1.7B C++ Host offload: GIL-free, shared weights, Qwen3 forward + batched execution |
| `cpp/qwen_host_orch/build_*.sh` | Build scripts for runners |
| `scripts/prepare_*.py` | Workload constructors (real Qwen/OneRec weights, hidden states, routing, Trie, descriptors) |
| `scripts/*benchmark*.py`, `cpp/qwen_host_orch/*runner*` | Real-NPU execution and baseline comparison scripts |
| `proto/`, `ge/` | Legacy x86 prototype and GE simulation source (retained as source) |

## 3. Key Reports (English versions in `reports/en/`)

| Report | Content |
|---|---|
| `consolidated_results.md` | Consolidated real-NPU scenario results (main entry) |
| `planner_agg_validation.md` | Two-level structure, heterogeneous groups, 15-scenario packed vs padded batching |
| `moe_hetero_component_validation.md` | Real MoE component with real TopK descriptors |
| `moe_long_sequence_1m_validation.md` | 1M long sequence Host-isolated metrics (plan/launch/sync separated) |
| `async_overlap_validation.md` | Real Host-Device async overlap, 4-batch pipeline |
| `multitower_async_validation.md` | Multi-tower component async overlap |
| `constrained_beam_relation_validation.md` | Constrained Beam integrated into relation planner + async pipeline |
| `ge_baseline_validation.md` | CANN GE graph baseline and async Host-submit metric |
| `final_supplement_validation.md` | Fair baseline, ablation, heterogeneous trace, async server pressure test |
| `relation_execution_npu_validation.md` | Online `relation_exec/grouped_exec` packing, execution and scatter validation |
| `relation_decision_validation.md` | Relation decision integration, `relation_exec` Host optimization, and shared-weight real-NPU validation |

## 4. Key Real-NPU Host Results

- 111-relation MoE: Host plan serial 2.502ms → parallel 0.382ms (6.55×); relation Host span ≈0.56ms vs grouped/bucketed ≈2.68/2.70ms.
- 1M long-sequence MoE (2048 relations, Host-isolated): relation Host span 8.08ms vs grouped 93.94ms (11.6×); exact-packed device wait both 125.6ms.
- 1M×4-batch async pipeline (8192 relations): Host span 121.4ms vs 1499.4/1509.3ms (12.35×); e2e 528.6 vs 1625.1/1707.2ms; throughput 2.58M→7.93M tok/s.
- Multi-tower 1M×4-batch (6144 relations): Host span 84.6ms vs 1123.5/1122.7ms (13.3×); e2e 526.7 vs 1250.5/1295.5ms.
- Constrained Beam (256 branches, real OneRec SID Trie, 4-batch async): Host span 53.6ms vs 790.4ms (14.7×); e2e 58.7 vs 794.5ms; logits max_abs_err=0.
- CANN GE async Host submit (111-relation MoE): median 0.430ms (static precompiled graph, no dynamic relation planning; graph load ~10.4s).
- Optimized `relation_exec` Host path: 1M long workload plan 8.293ms vs grouped 8.309ms; shared-weight 4 experts merged to 1 group via `relation_exec --planner decision`, reducing Host span 0.858–0.918→0.329–0.350ms (~2.6×).
- `relation_exec --planner parallel` (1M long workload): W1→W8 plan 6.053→2.420ms (2.50×), host_span 6.453→2.821ms; unified `select_ms/decision_ms/group_plan_ms/host_pre_npu_ms` output, identical checksum.
- Relation-parallel decision (after TIGA regression fix): 16384 relations W1→W4 399.3→253.8 us (1.57×); 65536 relations W1→W8 2294.1→627.8 us (3.65×); `--explain` reports group reasons/fallbacks/pass timings.
- Snapshot tokens + plan cache: `--plan-cache` reuses `DecisionWorkload/DecisionPlan/ExecutionPlan` keyed by route/weight/kv snapshots and config hash; 1M plan 4.943→0.0006 ms, host_span 5.344→0.409 ms; snapshot changes invalidate and rebuild explicitly.
- Online planner cache and workspace reuse: `relation_exec/grouped_exec --plan-cache` reuses `ExecutionPlan + PlanStats`, 1M plan 7.112→0.0000 ms, host_span 7.548→0.383 ms; `ExecutionWorkspace` reuses output/packed/result across iterations; `KVKey` carries snapshot id/version to isolate KV snapshots.
- Runtime differential check: `--reference-check=off|sampled|full` compares optimized/cached plans against an independent serial reference planner over groups/members/offsets/reads/writes/weights/KV inverse; mismatch fails closed, reference cost is emitted separately as `reference_check_ms`.
- Explicit pass diagnostics: `diagnose_decision()` exposes validate/canonicalize/classify/weight/kv/schedule/physical/verify passes; `--explain-json` emits per-pass timing/counters and per-group reasons while the hot path stays fused.
- Cost model and auto strategy: `CostModel` estimates serial/parallel cost from relation work and selects a strategy with `strategy_reason/cost_*`; supports `--decision-strategy` and cost calibration flags; 4096 falls back serial, 16384 W4 234.6 us, 65536 W8 710 us.
- Multi-entry LRU cache and prepared mode: `--plan-cache-entries/bytes` provide LRU eviction and byte budgets; `--prepared` prebuilds plans and preallocates workspace; 1M prepared `prepare_ms=221.7ms`, measured `host_span=0.397ms`, identical validation/checksum.
- KV decision parallelization and strategy matrix: `--kv-strategy auto|shared|tiled|direct`, `--kv-tile-relations/rows`; parallel tile/shared/direct group construction and union fast paths (ordered disjoint concat, dense seen); 512×256 identical TiledUnion W1→W8 642.8→265.0 us (2.43×), disjoint falls back direct.
- KV device kernel integration: `kge_kv_runner` executes shared/tiled/direct plans via `aclnnIndexSelect` gather + `aclnnReduceSum/aclnnAmax` reduce; identical shared launch 3.0 vs direct 6.2 ms, e2e 5.2 vs 9.0 ms, full validation passes.
- Device Prepared Binding: `kge_kv_runner --binding-mode prepared|regular` plus `BindingGuard` over KV snapshot/data pointer/shape/op/config; prepared prebinds device KV/index/inverse/output tensors and workspace; direct strategy prepared e2e 8.7 vs regular 22.5 ms (2.58×), tiled 5.39 vs 6.21 ms; guard invalidation rebuilds explicitly with identical validation/checksum.
- MoE Device Prepared Binding: `kge_moe_runner --prepared` prebuilds `MoEDeviceBinding`, creating per-group x/gate/up/silu/act/out device tensors over expert shared buffers and executing through `submit_expert_with_tensors`; `BindingGuard` validates route/weight/kv snapshots, input pointer/bytes, rows/cols, mode/row_limit, and plan group fingerprint; emits `binding_enabled/checks/hits/invalidations/binds/rebuilds/rebuild_ms/groups`; `--invalidate-binding-at N` simulates invalidation/rebuild, and group mismatch falls back to the regular path; supported for `relation_exec --planner serial|decision`. 1M `host_pre_npu_ms` 963.7→940.7 ms; row-limit=1 (1024 groups) 2.226→1.959 ms (~12%); identical validation/checksum.
- ResourcePlan/budget/ReducerContract/MappingContract/typed diagnostics: `--memory-budget-bytes` fails closed when exceeded; sum/max lower to aclnn.reducesum/amax with ordered/balanced fallbacks; bidirectional mapping validation; `--explain-json` emits resources/mapping/schedule/findings; support matrix in `docs/support_matrix_EN.md`.
- Hot-path diagnostics isolation: `collect_diagnostics` is off by default and enabled only by `--explain`/`--explain-json`.

## 5. Build & Run

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_planner_agg.sh
bash cpp/qwen_host_orch/build_moe.sh
# Shared-weight MoE and relation-decision validation
python3 scripts/prepare_shared_weight_workload.py
./cpp/qwen_host_orch/kge_moe_runner --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 --repeat 2 --iters 5

# Beam runner
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/qwen_host_orch/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase -o cpp/qwen_host_orch/kge_beam_runner
```

## 6. Productization Direction

- Extract a stable C++ SDK (`Relation/HostPlanner/AggregateExecutor/Backend`, memory pool/workspace, multi-device/streams, metrics/timeline);
- Python bindings/plugins for serving frameworks and OneRec/HSTU;
- Port constrained-beam Python verification path into unified C++ planner/executor;
- Complete generic operator coverage, error handling, CMake/wheel packaging and regression tests.
