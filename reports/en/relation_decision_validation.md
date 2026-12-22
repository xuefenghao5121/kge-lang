# Relation-Level Decisions and `relation_exec` Host Path Validation

Date: 2026-12-21  
Environment: Ascend910_9362, CANN 9.2.0  
Code version: working tree after `62e094f`

## 1. Scope

1. Relation-level decision prototype: `relation_decision.hpp`, `kge_decision_bench.cpp`;
2. Main `relation_exec` Host planning optimization: `relation_plan.hpp`;
3. Relation-level weight sharing/merging integrated into `relation_exec --planner decision`,
   validated on a real-NPU shared-weight MoE workload.

The optimization target remains Host orchestration overhead; E2E and device operator time are not acceptance metrics.

## 2. Relation-Level Decision Prototype

### 2.1 Decision Capabilities

- Dense relations merge by `(kind, stage, op, weight/view/shape/dtype/layout)`;
- Exact `WeightKey` views share `WeightResource`; the same storage with different views shares storage only and is not merged incorrectly;
- KV relations group by `KVKey`; overlap ratio, total rows, budget and reducer associativity decide shared-union vs direct reads;
- Dependency DAG is scheduled by stage; coverage verification checks relation members, output uniqueness, dependency order and weight-resource consistency;
- Production hot path runs only `decide()`; `verify_plan()` is kept for tests/sampling audits.

### 2.2 Host Planning Results (rows=4, p50 us)

| Relations | row_limit | relation_decision | grouped_full_plan | grouped_by_weight (classification only) | verify (diagnostic) |
|---:|---:|---:|---:|---:|---:|
| 64 | 0 | **2.32** | 2.51 | 0.95 | 2.73 |
| 256 | 0 | 6.49 | 6.29 | 2.40 | 10.45 |
| 1024 | 0 | 21.76 | 19.10 | 8.57 | 44.80 |
| 4096 | 0 | 111.53 | 95.38 | 32.66 | 284.61 |
| 64 | 128 | **2.51** | 2.92 | 0.93 | 2.73 |
| 256 | 128 | **7.33** | 7.99 | 2.38 | 10.45 |
| 1024 | 128 | **25.27** | 28.25 | 8.05 | 44.80 |
| 4096 | 128 | **101.02** | 110.58 | 30.90 | 284.61 |

- For `row_limit=128`, precomputing per-class total rows and group count, preallocating group/member capacities once, and filling members/offsets/relation indices in one pass reduced 4096 relations from 126.47 us to 101.02 us;
- Results are roughly on par with or faster than the full grouped-plan baseline. The classification-only baseline does not build a complete execution plan or member mapping and is not an apples-to-apples baseline.

### 2.3 KV Decision (NPU Host)

| Scenario | Relations | Groups | Read rows | Output rows | plan p50 |
|---|---:|---:|---:|---:|---:|
| Identical indices | 512 | 1 | **256** | 131072 | 0.63 ms |
| Disjoint indices | 512 | 512 | 131072 | 131072 | 1.19 ms |

- Before optimization, `kv_identical` / `kv_disjoint` plans were about 2.97 ms / 9.60 ms;
- This validates Host decision and row-count reduction only; a real NPU KV gather/reduce kernel is not integrated yet.

## 3. Main `relation_exec` Optimization

### 3.1 Changes

- `select()` / `plan_relations()` use flat relation-token storage: per-chunk counting, prefix offsets, single-array fill, removing per-relation token-vector allocations;
- Group construction precomputes per-expert total rows and group counts, and reserves groups/reads/members exactly;
- `check_members` supports the flat relation structure while keeping full coverage checks;
- Public API compatibility for `select()` / `check_members(plan, vector<Relation>)` is preserved.

### 3.2 1024-token Short Workload (serial, p50 ms)

`row_limit=0`:

| Mode | plan | host_span |
|---|---:|---:|
| `relation_exec` optimized | **0.056–0.064** (before: 0.10–0.19) | **0.832–0.855** |
| `grouped_exec` | 0.050–0.056 | 0.865–0.902 |

`row_limit=128`:

| Mode | plan | host_span |
|---|---:|---:|
| `relation_exec` optimized | **0.058–0.071** (before: 0.10–0.21) | **2.116–2.174** |
| `grouped_exec` | 0.052–0.058 | 2.046–2.079 |

### 3.3 1M-token Long Workload

| Mode | plan (ms) | local (ms) | fill (ms) | members (ms) | host_span (ms) |
|---|---:|---:|---:|---:|---:|
| `relation_exec` optimized | **8.293** (before: 10.102) | 3.327 | 2.634 | 0.810 | **8.701** |
| `grouped_exec` | 8.309 | 3.575 | 3.209 | 0 | 8.729 |

- Full validation `1048576/1048576`; checksum matches: `1896061428968061850`;
- Short-workload checksum matches grouped/relation, and numerical validation passes.

## 4. Relation-Level Merge/Sharing in `relation_exec`

### 4.1 Integration

- New optional planner: `--mode relation_exec --planner decision`;
- A workload may provide `weight_groups.txt` to declare a leader weight per logical expert;
- `build_decision_workload()` generates `WeightKey` using the leader weight group;
- Relations sharing the same weight key merge into one physical group;
- `init_ctx()` allocates leader-expert buffer capacity from the total token count of the weight group;
- Execution still runs real ACLNN `gate/up/SiLU-mul/down`, scatters outputs in original token order, and validates all tokens.

### 4.2 Shared-Weight 4-Expert Workload

`scripts/prepare_shared_weight_workload.py` generates `qwen_moe_shared_workload` on NPU: all four logical experts share expert_0's real weights, and per-expert `ref.bin` files are regenerated (expert_0 `maxerr=0.001953125`).

`row_limit=0`:

| Mode | Groups per iter | plan p50 (ms) | launch p50 (ms) | host_span p50 (ms) | Validation |
|---|---:|---:|---:|---:|---|
| `grouped_exec serial` | 4 | 0.050–0.056 | 0.808–0.862 | 0.858–0.918 | 5120/5120, maxerr=0 |
| `relation_exec serial` | 4 | 0.057–0.068 | 0.801–0.804 | 0.858–0.872 | 5120/5120, maxerr=0 |
| `relation_exec decision` | **1** | 0.065–0.076 | **0.264–0.274** | **0.329–0.350** | 5120/5120, maxerr=0.00195 |

- Relation sharing/merging reduces submission groups **4→1**;
- Host launch improves about **3.0×** and Host span about **2.6×**;
- Merged Matmul batch shapes introduce BF16 rounding differences (maxerr=0.00195), validation passes; `grouped_exec` and `relation_exec serial` share the same checksum, while `decision` differs due to rounding.

`row_limit=512`:

| Mode | Groups | launch p50 (ms) | host_span p50 (ms) |
|---|---:|---:|---:|
| `grouped_exec serial` | 4 | 0.856–0.934 | 0.910–0.994 |
| `relation_exec decision` | **2** | 0.469–0.476 | 0.536–0.558 |

- Relation sharing/merging reduces groups **4→2** and Host span by about **1.7×**.

## 5. Host Pre-NPU Timing Chain and Relation-Parallel Scaling

### 5.1 Unified Timing Segments

Runner JSON now reports unified Host segments:

```text
select_ms          // request/route/chunk -> relation/group input scanning
decision_ms        // relation-level decisions (merge/weight share/KV union/scheduling)
group_plan_ms      // member/offset/physical group mapping and conversion
pack_ms            // Host-side group packing
host_pre_npu_ms    // plan_ms_total + pack_ms, Host cost before NPU processing
launch_ms_total    // ACLNN submission
host_span_ms       // plan_ms_total + launch_ms_total
```

`relation_exec/grouped_exec/relation_exec --planner decision` all emit
`select_ms/decision_ms/group_plan_ms/host_pre_npu_ms`; the decision path also reports
`planner_workers_max/planner_tasks`. Example (1024 tokens, 5 iters aggregate/average):

| Mode | plan p50 (ms) | select | decision | group_plan | host_pre_npu | host_span |
|---|---:|---:|---:|---:|---:|---:|
| `grouped_exec serial` | 0.0478 | 0.0307 | 0 | 0.0089 | 1.4196 | 0.9492 |
| `relation_exec serial` | 0.0569 | 0.0226 | 0 | 0.0203 | 1.4541 | 0.9327 |
| `relation_exec decision` | 0.0805 | 0.0281 | 0.0363 | 0.0161 | 1.4915 | 0.8944 |

### 5.2 Relation-Level Parallel Decision Scaling

`relation_decision` now has a Dense relation-parallel path: contiguous relation sharding,
parallel validation/classification, ordered coordinator merge, and class-level parallel member
generation. Parallel plans match the serial reference item-by-item (`test_relation_decision`
covers 8192 relations, W=2/4, row_limit=0/128). Relation counts below 8192 fall back to serial
to avoid thread-pool wake-up overhead.

NPU Host sweep (rows=4, row_limit=0, p50 us, after regression fix):

| Relations | workers=1 | workers=2 | workers=4 | workers=8 | Best speedup |
|---:|---:|---:|---:|---:|---:|
| 4096 | 85.6 | 84.8 | 85.1 | 84.7 | serial fallback |
| 16384 | 399.3 | 289.3 | **253.8** | 272.2 | 1.57× |
| 65536 | 2294.1 | 1009.0 | 764.7 | **627.8** | 3.65× |

> The first TIGA-inspired landing added an O(n) coordinator cost-prefix pass for
> load-balanced sharding, which caused parallel-decision regressions at 16384/65536
> relations (e.g. 65536 W4 1667→1839 us). Fix: restore O(1) equal sharding, move
> work_cost accounting into parallel workers, and fold
> `rel_class/class_relations/weight relation_ids/member` construction into a parallel pass
> (`row_limit=0`), removing multiple serial O(n) coordinator traversals. After the fix:
> 16384 W4 325.2→253.8 us, 65536 W4 1667.0→764.7 us, and 65536 W8 1653.5→627.8 us.

### 5.3 `relation_exec` Relation-Parallel Host Pre-Processing (1M Long Workload)

`relation_exec --planner parallel`, `row_limit=0`, validated on real NPU:

| workers | plan_ms_total | select_ms | group_plan_ms | launch_ms_total | host_span_ms | Validation |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 6.053 | 2.741 | 0.808 | 0.400 | 6.453 | 1048576/1048576 |
| 2 | 4.134 | 1.555 | 1.169 | 0.410 | 4.544 | 1048576/1048576 |
| 4 | 2.766 | 0.773 | 1.229 | 0.424 | 3.190 | 1048576/1048576 |
| 8 | **2.420** | **0.476** | 1.421 | 0.401 | **2.821** | 1048576/1048576 |

- W1→W8: plan 2.50× and host_span 2.29×; `select_ms` 2.741→0.476 ms (5.76×),
  `mapping_ms` 2.415→0.375 ms (6.44×);
- checksum matches across worker counts: `1896061428968061850`;
- fair baseline `grouped_exec --planner parallel`: W1 6.548 ms→W8 2.123 ms (3.08×); at W8,
  relation adds about 0.30 ms of member/coverage/relation semantics cost on top of grouped,
  while parallel scanning still greatly accelerates overall Host pre-processing.

### 5.4 Decision Explanation and Algebra Contract

The runner supports `--explain`, reporting per-group merge/fallback reasons, pass timing, workers/tasks, load imbalance and KV fallback counters:

```text
decision relations=111 groups=4 dense_groups=4 workers=0 tasks=0 load_imbalance=0
weights views=4 storages=4 reuses=107 merged_groups=4 kv_shared=0 kv_direct=0
fallbacks small=0 budget=0 low_overlap=0 non_associative=0 non_deterministic=0
timing classify_us=7.27 group_us=4.88 total_us=12.15
group[0] kind=dense op=0 expert=0 rows=55 read_rows=55 members=23 reason=merged
...
```

- KV reducer contracts now require `deterministic`; `associative=false` or `deterministic=false` explicitly falls back from shared union to direct and increments `fallback_non_associative/fallback_non_deterministic`;
- `DecisionStats` reports `classify_ns/group_ns/merged_groups/fallback_*/load_imbalance`, and runner JSON emits corresponding `decision_classify_ms/decision_group_ms/decision_merged_groups/decision_kv_*_groups/decision_fallback_*/decision_load_imbalance`;
- Dense parallel sharding partitions contiguous ranges by an estimated cost `1 + rows/8`, preserving relation order and determinism.

### 5.5 Snapshot Tokens and Plan Cache Reuse

Added `plan_cache.hpp` and runner `--plan-cache`:

- Build `RouteSnapshot/WeightSnapshot/KvSnapshot` (id/version plus route/shape/weight-group fingerprints);
- `PlanCacheKey = (route/weight/kv snapshots, row_limit, config_hash)`;
- Cache value is `DecisionWorkload + DecisionPlan + ExecutionPlan`; a hit skips select/decide/group_plan;
- Snapshot version/metadata/fingerprint changes explicitly invalidate and rebuild; hits/misses/invalidations are reported separately;
- Output fields: `plan_cache_enabled/hits/misses/invalidations/total_*/lookup_ms` and snapshot versions.

Real-NPU results (1024 tokens, accumulated/average over 5 iters × 2 reps):

| row_limit | Mode | plan p50 (ms) | host_span (ms) | cache hits/misses (total) | Validation |
|---:|---|---:|---:|---|---|
| 0 | no cache | 0.084–0.095 | 0.862–0.885 | - | 5120/5120 |
| 0 | `--plan-cache` | **0.0024–0.0030** | **0.779** | 5/1 (total 10/1) | 5120/5120 |
| 128 | no cache | 0.102–0.104 | 2.076–2.320 | - | 5120/5120 |
| 128 | `--plan-cache` | **0.0025–0.0031** | **1.908–1.918** | 5/1 (total 10/1) | 5120/5120 |

1M long workload (single sample): no-cache plan **4.943 ms**, cache-hit plan **0.0006 ms**; host_span **5.344→0.409 ms**; `host_pre_npu_ms` 526.88→524.78 ms (pack dominates); validation `1048576/1048576`, identical checksum `1896061428968061850`.

Snapshot invalidation semantics are covered by `test_relation_decision.cpp`: changing route/weight/kv version or metadata triggers `invalidated` and rebuild; `PlanCache` tracks hits/misses/invalidations.

### 5.6 Online Planner Plan Cache, KV Snapshot, and Workspace Buffer Reuse

- `--plan-cache` now covers `relation_exec/grouped_exec` online planner paths: it caches
  `ExecutionPlan + PlanStats` keyed by route/weight/kv snapshots, mode, experts, chunk and row_limit;
  a hit skips `Planner::build()`, and phase timings are accumulated only on rebuild;
- `KVKey` now carries `snapshot_id/snapshot_version`; identical KV indices under different snapshot
  versions are isolated into different union classes;
- `relation_plan.hpp` adds `ExecutionWorkspace<T>` / `execute_with_workspace()` so `output/packed/result`
  buffers are reused across iterations/repetitions; the old `execute()` API remains compatible.

Real-NPU results (1024 tokens, 2 reps × 5 iters):

| Mode | row_limit | no-cache plan (ms) | cached plan (ms) | no-cache host_pre_npu (ms) | cached host_pre_npu (ms) | Validation |
|---|---:|---:|---:|---:|---:|---|
| `relation_exec` | 0 | 0.0584 | **0.0002** | 1.2109 | **1.0913** | 5120/5120 |
| `relation_exec` | 128 | 0.0656 | **0.0001** | 1.1672 | **1.0510** | 5120/5120 |
| `grouped_exec` | 0 | 0.0501 | **0.0002** | 1.2401 | **1.1116** | 5120/5120 |
| `grouped_exec` | 128 | 0.0521 | **0.0001** | 1.1450 | 1.1432 | 5120/5120 |
| `relation_exec --planner decision` | 0 | 0.0805 | **0.0017** | 1.4915 | **1.1679** | 5120/5120 |

(Cache runs report total `hits=10, misses=1`, with the miss from warmup; checksums match no-cache runs.)

1M long workload `relation_exec` (single sample):

| Metric | No cache | `--plan-cache` |
|---|---:|---:|
| plan_ms_total | 7.1121 | **0.0000** |
| pack_ms | 315.47 | 318.01 |
| host_pre_npu_ms | 322.58 | **318.01** |
| host_span_ms | 7.548 | **0.383** |
| Validation / checksum | 1048576/1048576, `1896061428968061850` | identical |

With workspace buffer reuse, long-workload packing no longer reallocates large `packed/result` buffers per group; current `pack_ms` is about 315–318 ms, so after a plan-cache hit `host_pre_npu_ms` is dominated by data movement.

### 5.7 Runtime Differential Validation and Fail-Closed Reference Path

The runner adds `--reference-check=off|sampled|full`:

- `off`: disabled (default);
- `sampled`: check every 4th iteration (including warmup);
- `full`: check every iteration;
- The reference plan is regenerated by an independent serial reference planner:
  - decision path: serial `decide()` (workers=1, no cache) -> compare `DecisionPlan` and `ExecutionPlan`;
  - online path: serial `Planner` rebuild -> compare `ExecutionPlan`;
- Comparison covers group key/expert/rows/members/offset/reads/writes, weight resources, relation_first/last, KV union/inverse, and merged/fallback stats;
- Reference work is timed separately outside `plan_ms_total` / `host_span_ms` / `e2e_ms` and emitted as `reference_check_ms`;
- On mismatch the runner prints `REFERENCE MISMATCH` and exits non-zero (fail closed) without emitting a success row; success emits `plan_equivalent=1`, `reference_checks`, `reference_failures=0`.

Real-NPU validation (1024 tokens, 2 reps × 5 iters):

| Mode | Check mode | reference_checks/rep | reference_check_ms/rep | plan_equivalent | Validation |
|---|---|---:|---:|---:|---|
| `relation_exec serial --plan-cache` | full | 5 | 0.073–0.081 | 1 | 5120/5120 |
| `grouped_exec serial --plan-cache` | full | 5 | 0.063–0.066 | 1 | 5120/5120 |
| `relation_exec --planner decision --plan-cache` | full | 5 | 0.118–0.120 | 1 | 5120/5120 |
| `relation_exec --planner parallel` (4 threads) | sampled | 1 | 0.019–0.020 | 1 | 5120/5120 |

1M long workload `relation_exec serial --plan-cache --reference-check full`:

- `reference_checks=1` (measured iteration after warmup miss);
- `reference_check_ms=7.52ms` is recorded separately and excluded from `plan_ms_total` (0.00002ms) and `host_span_ms` (0.395ms);
- `plan_equivalent=1`, full validation `1048576/1048576`, checksum `1896061428968061850`.

Unit tests also mutate plans to verify `decision_plan_equivalent` / `execution_plan_equivalent` reject group rows/reads mismatches.

### 5.8 Explicit Pass Split and `--explain-json`

Added `PassDiagnostic/GroupDiagnostic/DecisionDiagnostics` and `diagnose_decision()`, exposing 8 explicit passes:

```text
validate_relations
canonicalize_execution_keys
classify_and_merge
plan_weight_resources
plan_kv
schedule
build_physical_plan
verify_coverage
```

- The default hot path remains the fused implementation; diagnostic logic is outside `decide()`;
- The runner adds `--explain-json <path>` emitting structured JSON with:
  - per-pass timing, relation/class/group/member/rows counts, merged/fallback/worker/task data;
  - per-group kind/expert/op/rows/read_rows/members/reason;
  - `groups_omitted` to cap large-group output;
- Real-NPU example (111 relations, `relation_exec --planner decision --plan-cache`):
  - `classes=4`, `groups=4`, `merged_groups=4`;
  - independent ns timing for validate/canonicalize/classify/weight/kv/schedule/physical/verify passes;
  - `verify_coverage verified=true`;
  - `plan_equivalent=1`, validation `1024/1024`, checksum `2282858104718064917`.

### 5.9 Cost Model, Automatic Strategy Selection, and Hot-Path Stats Isolation

Added `Strategy(Auto/Serial/Parallel)` and `CostModel`:

```text
serial_ns_per_relation      = 30 ns   (default)
parallel_fixed_ns           = 100 us  (default)
parallel_serial_fraction    = 0.20
parallel_gain_margin        = 0.95
sample_relations            = 64
```

- On Dense relations, `decide()` samples work units from relation count and `row_limit` splits:
  - `serial_ns = work_units * serial_ns_per_relation`;
  - `parallel_ns = fixed + serial_ns * (1/workers + serial_fraction)`;
  - chooses parallel when `parallel_ns <= serial_ns * margin`, otherwise serial;
- Strategy reason and estimates are exposed in `DecisionStats` / JSON / `--explain`:
  - `strategy_reason`: `single_worker/auto_serial_cost/auto_parallel_cost/forced_serial/forced_parallel/serial_general`;
  - `estimated_work_units`, `cost_serial_ns`, `cost_parallel_ns`;
- Runner CLI:
  - `--decision-strategy auto|serial|parallel`;
  - `--cost-serial-ns`, `--cost-parallel-fixed-us`, `--cost-parallel-serial-fraction`, `--cost-parallel-gain-margin`;
- Hot-path stats isolation: `Options.collect_diagnostics` defaults to false and is enabled only by `--explain`/`--explain-json`; when false, merged/fallback/load_imbalance/reason accounting is skipped (`decision_diagnostics_enabled=0`, `decision_merged_groups=0`) while validation/checksum stay identical.

Real-NPU automatic strategy sweep (rows=4, row_limit=0, p50 us):

| Relations | workers | strategy reason | cost_serial | cost_parallel | decide p50 |
|---:|---:|---|---:|---:|---:|
| 4096 | 2/4/8 | auto_serial_cost | 122.9 | 139.9–186.0 | 113.0–114.4 |
| 16384 | 2 | auto_parallel_cost | 491.5 | 444.1 | 280.1 |
| 16384 | 4 | auto_parallel_cost | 491.5 | 321.2 | **234.6** |
| 16384 | 8 | auto_parallel_cost | 491.5 | 259.7 | 251.1 |
| 65536 | 4 | auto_parallel_cost | 1966.1 | 984.7 | 799.4 |
| 65536 | 8 | auto_parallel_cost | 1966.1 | 739.0 | **710.0** |

- 4096-relation tasks automatically fall back to serial, eliminating the earlier forced-W8 parallel regression;
- 16384 W4 is ~2.36× faster than W1; 65536 W8 is ~3.17× faster than W1;
- Calibration check: 111 relations with `--decision-strategy auto --cost-parallel-fixed-us 0 --cost-parallel-serial-fraction 0` estimates `serial=3330ns > parallel=832.5ns` and selects `auto_parallel_cost`, with validation `1024/1024` and identical checksum.

### 5.10 Multi-Entry LRU Plan Cache and Prepared/Regular Semantics

`PlanCache` is extended from a single entry to a multi-entry LRU:

- `--plan-cache-entries N` (entry cap) and `--plan-cache-bytes N` (byte cap);
- Entries are maintained in LRU order; overflow evicts LRU entries and counts `evictions`;
- An entry larger than the byte cap returns a valid transient reference without caching and counts `oversized`;
- Reports `entries/bytes/evictions/oversized/max_entries/max_bytes`;
- Snapshot version/fingerprint changes prune stale entries of the same snapshot identity and count `invalidations`;
- Unit tests cover entry LRU eviction, byte-budget eviction, oversized entries, snapshot invalidation, and disabled semantics.

Added `--prepared` (prepared/regular):

- Prepared mode explicitly builds a plan cache entry plus `ExecutionWorkspace::prepare()` to preallocate output/packed/result; preparation time is reported separately as `prepare_ms`;
- The measured loop performs only cache lookup + execution and excludes preparation;
- Regular mode allocates on demand during execution; `--plan-cache` independently controls caching;
- Output fields: `prepared_mode`, `prepare_ms`, `plan_cache_entries/bytes/max_entries/max_bytes`.

Real-NPU results:

| Mode | Workload | prepare_ms | plan_ms_total | host_span_ms | cache entries/bytes | Validation/checksum |
|---|---|---:|---:|---:|---|---|
| `relation_exec --plan-cache` | 1024 tokens | 0 | 0.0002 | 0.755 | 1 / 19,472 B | 5120/5120, identical |
| `relation_exec --prepared` | 1024 tokens | 1.10 | 0.0001 | 0.774–0.788 | 1 / 19,472 B | 5120/5120, identical |
| `relation_exec --planner decision --prepared` | 1024 tokens | 0.766 | 0.0045–0.0064 | 0.761–0.824 | 1 / 53,176 B | 5120/5120, identical |
| `relation_exec --prepared` | 1M tokens | 221.70 | 0.0000 | 0.397 | 1 / 16,826,792 B | 1048576/1048576, `1896061428968061850` |

For 1M prepared, `prepare_ms=221.7ms` covers plan construction and workspace preallocation of the large output/packed/result buffers; the measured loop no longer pays that cost, and `host_pre_npu_ms=312.54ms` is dominated by packing.

### 5.11 KV Decision Parallelization and Strategy Matrix

Added a KV strategy matrix:

- `--kv-strategy auto|shared|tiled|direct`
  - `auto`: keep the original greedy bucketing with thresholds/budget/algebra checks;
  - `shared`: explicit SharedUnion, ignores `min_kv_rows` but still enforces `associative && deterministic`, overlap, and budget;
  - `tiled`: contiguous relation tiling by `--kv-tile-relations` / `--kv-tile-rows`, each tile independently shared/direct;
  - `direct`: force per-relation direct;
- Reports `kv_tiled_groups` and `kv_strategy_reason` (`kv_auto/kv_shared_union/kv_tiled_union/kv_direct`);
- Parallelization:
  - Tiles build union/inverse/members in parallel;
  - SharedUnion/Direct union/inverse/member work is split into contiguous worker chunks (avoiding per-relation task overhead);
  - Union fast paths: ordered disjoint ranges concatenate directly; large KV with enough index work uses a dense seen array; only sparse overlapping large-index cases use parallel merge;
- `GroupReason` adds `kv_tiled_union` and `kv_direct_forced`.

Real-NPU KV scan (512 relations × 256 indices, p50 us):

| Scenario | Strategy | W1 | W4 | W8 | Groups | Read rows | Note |
|---|---|---:|---:|---:|---:|---:|---|
| identical | auto | 414.3 | 389.7 | 421.1 | 1 | 256 | keeps shared |
| identical | shared_union | 288.8 | 284.3 | 303.4 | 1 | 256 | explicit shared |
| identical | tiled_union | 642.8 | 286.9 | **265.0** | 16 | 4096 | 16 tiles, W8 2.43× |
| identical | direct | 294.8 | **263.9** | 266.6 | 512 | 131072 | forced direct |
| disjoint | auto | 1012.7 | 980.0 | 996.6 | 512 | 131072 | keeps fallback |
| disjoint | shared_union | 336.5 | 283.7 | 293.1 | 512 | 131072 | low-overlap falls back direct |
| disjoint | tiled_union | 314.2 | 281.2 | 276.2 | 512 | 131072 | tile low-overlap falls back direct |
| disjoint | direct | 293.4 | 262.0 | 266.9 | 512 | 131072 | forced direct |

- Identical TiledUnion W1→W8: **642.8→265.0us (2.43×)**; read rows grow 256→4096 (trade-off: extra groups/reads for parallelism and lower per-group inverse peak);
- Disjoint scenarios correctly fall back to direct without erroneous sharing;
- `--kv-strategy/--kv-tile-*` are wired into the runner decision path with strategy reason and tiled group count; dense handlers without KV relations also report the configured KV strategy reason.

### 5.12 KV Device Kernel Integration (Real NPU)

Added `kge_kv_runner.cpp` + `build_kv_runner.sh` to execute KV DecisionPlan shared/tiled/direct groups on NPU:

- `shared_union/tiled_union` groups:
  - `aclnnIndexSelect` gathers union rows from the KV table;
  - if a member's inverse is identity and length equals union length, reduction reads the union result directly;
  - otherwise `aclnnIndexSelect` uses the member inverse slice;
  - `aclnnReduceSum` (sum) or `aclnnAmax` (max) reduces along dim=0 with `keepDims=true` to `[1, F]`;
- `direct` groups:
  - `aclnnIndexSelect` gathers a relation's indices directly from the KV table, then reduces;
- CLI supports `--pattern identical|disjoint`, `--strategy auto|shared|tiled|direct`, `--workers`, `--tile-relations`, `--op sum|max`;
- Emits `plan_ms/h2d_kv_ms/prepare_ms/launch_ms/sync_wait_ms/d2h_ms/e2e_ms` and `read_rows/output_rows/validation/max_abs_err/checksum`;
- CPU reference independently reduces per relation indices and validates all outputs.

Real-NPU results (512 relations × 256 indices, F=64, KV=131072×64 float32, `op=sum`, 3 iters average):

| Scenario | Strategy | workers | Groups | Read rows | plan_ms | launch_ms | sync_ms | e2e_ms | Validation / maxerr | checksum |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| identical | auto | 1 | 1 | 256 | 0.747 | 3.061 | 2.133 | 5.220 | 512/512, 1.1e-5 | `11419267396123556739` |
| identical | shared | 1 | 1 | 256 | 0.538 | 3.045 | 2.138 | 5.210 | 512/512, 1.1e-5 | same |
| identical | tiled | 4 | 16 | 4096 | 0.511 | 3.120 | 2.133 | 5.280 | 512/512, 1.1e-5 | same |
| identical | direct | 1 | 512 | 131072 | 0.426 | 6.275 | 2.655 | 8.958 | 512/512, 1.1e-5 | same |
| disjoint | auto | 1 | 512 | 131072 | 1.355 | 6.246 | 2.440 | 8.714 | 512/512, 2.7e-5 | `1696381891955490053` |
| disjoint | shared | 1 | 512 | 131072 | 0.617 | 6.352 | 2.602 | 8.982 | 512/512, 2.7e-5 | same |
| disjoint | tiled | 1 | 512 | 131072 | 0.451 | 6.253 | 2.428 | 8.709 | 512/512, 2.7e-5 | same |
| disjoint | direct | 1 | 512 | 131072 | 0.432 | 6.268 | 2.413 | 8.709 | 512/512, 2.7e-5 | same |

`op=max` small workload (8 relations ×32 indices, F=16, KV=4096): 1 shared group, 8/8 validated, `max_abs_err=0`.

- Identical scenario: shared/tiled read far fewer rows (256/4096 vs 131072); launch 3.0 vs 6.2 ms (~2×) and e2e 5.0–5.3 vs 9.0 ms (~1.7×);
- Tiled matches shared device time with 16 groups/4096 read rows while its host plan is faster at W4, showing the strategy trade-off;
- Disjoint scenarios correctly fall back to direct with identical checksums and no erroneous sharing;
- KV device execution is now wired end-to-end with host decision plans.

### 5.13 Device Prepared Binding

Added `DeviceBindingKey` and `BindingGuard` in `plan_cache.hpp`, and the following runner options in `kge_kv_runner`:

```text
--binding-mode prepared|regular   // default prepared
--invalidate-binding-at N         // simulate guard invalidation on measured iteration N
```

- `DeviceBinding` manages/prebinds:
  - KV table/index/gathered/inverse/member-rows device buffers;
  - ACLNN index/output tensors;
  - output device buffer and ACLNN workspace arena;
- prepared:
  - once before startup builds binding and binds guard;
  - each call checks `guard.validate(binding_key)` over KV snapshot/data pointer/bytes/shape/op/config;
  - on hit executes only ACLNN launches + sync + D2H;
  - on guard invalidation destroys/rebuilds binding and counts `binding_rebuilds/binding_invalidations`;
  - `prepare_ms` reported separately, `binding_ms` is amortized rebuild cost;
- regular:
  - rebuilds index/tensor/buffer binding every call; `binding_ms` is included in `e2e_ms`;
- Guard key includes KV snapshot id/version, host data pointer/bytes, kv_len/width/op, plan scale/strategy/tile/workers config hash;
- Unit tests cover `BindingGuard` metadata comparison, mismatch invalidation, explicit invalidate, and rebind.

Real-NPU results (512 relations × 256 indices, F=64, KV=131072×64 float32, op=sum, 3 iters average):

| Scenario/strategy | binding_mode | prepare_ms | binding_ms/iter | invalidations/rebuilds | launch_ms | e2e_ms | Validation/checksum |
|---|---|---:|---:|---|---:|---:|---|
| identical shared | prepared | 1.008 | 0 | 0 / 0 | 3.028 | **5.127** | 512/512, chk 11419267396123556739 |
| identical shared | regular | 0 | 0.329 | 0 / 0 | 3.050 | 5.465 | same |
| identical tiled | prepared | 1.966 | 0 | 0 / 0 | 3.135 | **5.387** | same |
| identical tiled | regular | 0 | 0.809 | 0 / 0 | 3.240 | 6.214 | same |
| identical direct | prepared | 19.686 | 0 | 0 / 0 | 6.593 | **8.709** | same |
| identical direct | regular | 0 | 13.327 | 0 / 0 | 6.498 | 22.470 | same |
| disjoint direct | prepared | 19.527 | 0 | 0 / 0 | 6.356 | **8.701** | 512/512, chk 1696381891955490053 |
| disjoint direct | regular | 0 | 13.187 | 0 / 0 | 6.405 | 22.103 | same |
| identical shared, `--invalidate-binding-at 1` | prepared | 1.022 | 0.161 | **1 / 1** | 3.109 | 5.293 | 512/512, same chk |

- Prepared shifts binding creation cost to `prepare_ms`, leaving no binding rebuild cost in the steady loop;
- Direct strategy has 512 groups; regular rebuilds 512 sets of tensors/buffers per call averaging 13.2ms; prepared steady e2e **8.7ms vs 22.5ms (~2.58×)**;
- Tiled prepared 5.39 vs regular 6.21ms (~15%); shared prepared 5.13 vs 5.47ms (~6%);
- Simulated guard invalidation: `checks=4, hits=3, invalidations=1, rebuilds=1`, rebuild 0.482ms, validation/checksum unchanged; invalid binding is explicitly rebuilt and rebound;
- All prepared/regular modes pass validation with identical checksums.

### 5.14 ResourcePlan, Budget Planning, ReducerContract, MappingContract, and Typed Diagnostics

The remaining TIGA-style semantics/diagnostics are now covered:

- **ReducerContract**:
  - Added `ReducerKind`/`ReducerContract`: `identity/associative/commutative/deterministic/combine/finalize/lowering`;
  - `sum` → `aclnn.reducesum.segment`, `max` → `aclnn.amax`;
  - `associative=false` → `explicit_ordered_reduce`; `deterministic=false` → `balanced_tree_reduce`;
  - `DecisionStats.reducer_lowering` emitted in JSON/`--explain-json`;
  - Unit tests cover sum/max/non-associative/non-deterministic.
- **MappingContract**:
  - Added `MappingContract` with forward_rows/adjoint_rows/inverse_entries/shared/direct/verified;
  - `verify_mapping_contract()` checks forward index coverage, inverse restoration, union-row use, and dense relation coverage;
  - `verify_plan()` now enforces bidirectional mapping validation; `--explain-json` emits mapping result;
  - Unit test covers inverse mutation rejection.
- **ResourcePlan and fail-closed budget**:
  - Computes group/member/KV rows/inverse/weight/index metadata bytes, max_group_rows, budget/within_budget/reason;
  - `--memory-budget-bytes N` fails closed (throws `decision metadata memory budget exceeded`, runner exits non-zero);
  - Diagnostic/runner JSON emits `resources`/`decision_metadata_peak_bytes/decision_within_budget`;
  - NPU default workload: metadata=8288 B, budget=1MB passes; budget=1 fails with exit 1; max_group_rows=402; mapping verified=true.
- **Typed Diagnostics / Schedule / Findings**:
  - `--explain-json` now includes `resources/mapping/schedule/findings`;
  - Findings include `PARALLEL_SERIAL_SELECTED`, `KV_TILED_CHOSEN`, `KV_SHARED_UNION_CHOSEN`, `KV_FALLBACK_SMALL/BUDGET/LOW_OVERLAP/NON_ASSOCIATIVE/NON_DETERMINISTIC`, `MERGED_BY_EXECUTION_KEY`;
  - `schedule` reports workers/tasks/load_imbalance/strategy_reason;
- **Skew scheduling note**: load_imbalance/cost model and tile/class parallelism are kept; the workers×4 dynamic-chunk experiment caused a parallel-decision regression and was reverted to the validated equal sharding + cost selection;
- **Support Matrix**: added `docs/support_matrix.md` / `docs/support_matrix_EN.md` with supported/planned capabilities and benchmark protocol.

Note: detailed ResourcePlan/mapping statistics are computed only with diagnostics or budget enabled to avoid default hot-path overhead.

Performance regression fix and re-test: the initial `finalize_resources` scanned all relations for the KV reducer even on Dense paths, slowing 16384/65536 parallel decisions; fixed to scan only when `kv_relations > 0`. Post-fix NPU sweep:

| Relations | W1 | W2 | W4 | W8 | Auto strategy |
|---:|---:|---:|---:|---:|---|
| 4096 | 87.7 | 86.8 | 87.9 | 88.5 | auto_serial_cost |
| 16384 | 391.3 | 296.2 | **250.4** | 261.5 | auto_parallel_cost |
| 65536 | 1619.1 | 996.5 | 743.2 | **663.0** | auto_parallel_cost |

Versus pre-TIGA (`831aae3`): 16384 W4 325.2→250.4 us (~1.30×), 65536 W8 1653.5→663.0 us (~2.49×); 4096 automatically falls back serial with no regression.

### 5.15 MoE Device Prepared Binding

`kge_moe_runner --prepared` now adds MoE device binding on top of the existing plan cache and Host `ExecutionWorkspace`:

- Added `MoEDeviceBinding`: creates per-group `x/gate/up/silu/act/out` `aclTensor` views over expert shared device buffers in `ExecutionPlan.groups` order;
- Refactored `submit_expert` into `submit_expert_with_tensors`, preserving the legacy `out_slot` double-buffer/regular path;
- `BindingGuard` key covers route/weight/kv snapshot versions, input pointer/bytes, rows/cols, mode/row_limit, and plan group fingerprint (expert/rows); on hit it executes with prebound tensors, and falls back to `bind_rows + submit_expert` when the group mismatches or binding was not prepared;
- Both `relation_exec --planner serial` and `relation_exec --planner decision` support `--prepared`;
- Output fields: `binding_enabled/checks/hits/invalidations/binds/rebuilds/rebuild_ms/groups`; `--invalidate-binding-at N` simulates guard invalidation/rebuild on the measured iteration.

Real NPU results (short workload, `--reference-check full`):

| Case | prepared | prepare_ms | binding (checks/hits/inv/rebuild/groups) | host_pre_npu_ms | e2e_ms | Validation |
|---|---:|---:|---|---:|---:|---|
| relation_exec serial regular | 0 | 0 | 0/0/0/0/0 | 2.289 | 14.196 | 10240/10240, chk 2282858104718064917 |
| relation_exec serial prepared | 1 | 1.055 | 11/11/0/0/4 | 2.183 | 13.832 | same |
| relation_exec decision prepared | 1 | 1.130 | 11/11/0/0/4 | 2.353 | 14.265 | 10240/10240, same chk |
| relation_exec serial prepared, `--invalidate-binding-at 3` | 1 | 1.073 | 6/5/1/1/4 | 1.125 | 7.129 | 5120/5120, same chk |

Long workload and many-group cases:

| Workload | Mode | binding_groups | host_pre_npu_ms | e2e_ms | Validation |
|---|---|---:|---:|---:|---|
| 1M long workload | regular | 0 | 963.725 | 5985.891 | 3145728/3145728, chk 1896061428968061850 |
| 1M long workload | prepared | 4 | 940.706 | 6027.063 | same |
| short `--row-limit 1` | regular | 0 | 2.226 | 418.966 | 5120/5120, chk 116816717835312425 |
| short `--row-limit 1` | prepared | 1024 | 1.959 | 419.334 | same |

- Prepared shifts binding creation to `prepare_ms` (~1.0–1.1 ms on short workload); the steady loop only checks the guard;
- Long workload host pre-NPU 963.7→940.7 ms (~2.4%, mainly from plan cache/binding reuse; e2e is dominated by H2D/D2H/sync and differences are within noise);
- `--row-limit 1` creates 1024 groups; binding reuse reduces host pre-NPU 2.226→1.959 ms (~12%);
- Simulated guard invalidation: `checks=6, hits=5, invalidations=1, binds=2, rebuilds=1, rebuild_ms=0.033`, validation/checksum unchanged;
- Unit tests `test_relation_plan` and `test_relation_decision` pass.

Reproduction commands:

```bash
./cpp/qwen_host_orch/kge_moe_runner --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --repeat 1 --iters 10 --reference-check full --prepared
./cpp/qwen_host_orch/kge_moe_runner --mode relation_exec --planner decision \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --repeat 1 --iters 10 --reference-check full --prepared
./cpp/qwen_host_orch/kge_moe_runner --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --row-limit 1 --repeat 1 --iters 5 --reference-check sampled --prepared
```

## 6. Regression and Tests

- `test_relation_plan`: mapping, corruption, and CPU expert output checks pass;
- `test_relation_decision`: merge, weight sharing, KV union, dependency scheduling, and fault injection pass;
- ASan/UBSan pass;
- Full token validation passes on real NPU short, long, and shared-weight workloads.

## 7. Reproduction Commands

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan && /tmp/kge-test-plan
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_decision.cpp -o /tmp/kge-test-decision && /tmp/kge-test-decision
bash cpp/qwen_host_orch/build_moe.sh
python3 scripts/prepare_shared_weight_workload.py

for spec in "grouped_exec serial 0" "relation_exec serial 0" "relation_exec decision 0" \
            "grouped_exec serial 512" "relation_exec decision 512"; do
  set -- $spec
  ./cpp/qwen_host_orch/kge_moe_runner \
    --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
    --mode "$1" --planner "$2" --row-limit "$3" --repeat 2 --iters 5
done
```
