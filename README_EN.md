# kge-lang: Relation-Centric Host Orchestration (Real-NPU Implementation)

A **Host-side relation planning and aggregate execution framework** for dynamic heterogeneous
inference (generative recommendation, MoE, multi-tower, constrained beam search, etc.).
The optimization target is **Host orchestration overhead**, not NPU device operator latency.
Homogeneous dense decode is explicitly marked as a batching fallback.

## Core Idea

1. **Relation Planning Layer**: for a batch of independent relations (shape, TopK/KV descriptors,
   Trie constraints, op/weight/group), parallel pure-CPU Host planning performs validation,
   InferShape/block statistics, Tiling, MemPlan, mask/grouping/packing offsets—without device
   calls or device allocations.
2. **Aggregate Execution Layer**: group relations by op/weight, pack rows without padding,
   preallocate/reuse buffers, issue one aggregate ACLNN launch per group, and overlap Host
   planning/submission with device execution via double-buffered async pipelines. Homogeneous
   dense decode falls back to batching via the cost model.
3. **Relation Decision Layer**: merge relations by `(kind, stage, op, weight/view/shape)`,
   detect weight sharing, compute KV row union/dedup, schedule dependency DAGs, and verify
   relation/member coverage; integrated into the main path via `relation_exec --planner decision`.

## Typical-User Before/After (Current Primary Table)

Ordinary PyTorch/torch_npu implementation without KGE-LANG (before) vs KGE-LANG (after), identical workload/dtype/full validation (`Ascend910_9362` + CANN 9.2.0):

| Scenario | Before (Host / E2E ms) | After (Host / E2E ms) | E2E speedup |
|---|---|---:|---:|
| KV identical sum (512 relations) | 33.466 / 33.581 | 0.624 / **1.018** | **32.99×** |
| KV disjoint sum | 35.157 / 35.259 | 1.244 / **1.794** | **19.66×** |
| KV identical max | 33.823 / 33.927 | 0.608 / **0.779** | **43.54×** |
| MoE 1024 tokens (111 relations) | 0.517 / 2.321 | 0.413 / 1.232 | **1.88×** |
| Shared-weight MoE 1024 tokens | 0.517 / 2.525 | 0.404 / 1.285 | **1.96×** |
| MoE 1M tokens (2048 relations) | 0.550 / 1892.127 | 200.884 / 1747.485 | **1.08×** |
| Multi-tower 1M tokens (3 towers) | 0.455 / 1888.426 | 214.579 / 1825.076 | **1.03×** |
| Constrained Beam (256 branches) | 0.242 / 2.598 | 0.197 / 2.665 | 0.97× |

Takeaways: KV wins 20–44× E2E; after parallel Host pack/scatter and plan-level async submission, short MoE wins 1.88× and large MoE/multi-tower win 1.08×/1.03× E2E; sparse Trie planning makes Beam basically tied (0.97×); shared-weight MoE wins 1.96× E2E (Host 1.28×) after CostModel physical-group decoupling. Full protocol/raw data/reproduction: [reports/en/before_after_user_baseline_validation.md](reports/en/before_after_user_baseline_validation.md); script `scripts/bench_before_after_npu.py`, raw results `data/before_after_user_baselines/`.

## Internal Baselines/Ablations and Historical Real-NPU Results (Ascend910_9362, CANN 9.2.0)

| Scenario | Key Host-side results |
|---|---|
| Real MoE (111 relations, real TopK descriptors) | Host plan 2.50→0.38 ms (6.55×); Host span ~0.56 ms vs grouped/bucketed ~2.68/2.70 ms |
| Real MoE 1M long sequence (2048 relations, Host-isolated) | Host span 93.94→8.08 ms (11.6×); identical exact-packed device wait 125.6 ms |
| MoE 1M×4-batch async pipeline (8192 relations) | Host span 1499→114 ms; throughput 2.58M→7.76M tok/s (p50); maxerr=0 |
| Multi-tower 1M×4-batch async (6144 relations) | Host span 1123→84.6 ms (13.3×); e2e 2.37× |
| Constrained Beam (real OneRec SID Trie, 256 branches) | Host span 790→53.6 ms (14.7×); e2e 13.5×; logits maxerr=0 |
| Fair baseline (parallel-plan grouped_packed) | 111 relations Host span p50 0.646 ms, close to relation ~0.56 ms; gains come from relation planning + grouped packing, not threading alone |
| CANN GE graph baseline (async Host submit) | 0.430 ms (static precompiled graph, excludes dynamic relation planning; graph load ~10.4 s) |

See [reports/en/consolidated_results.md](reports/en/consolidated_results.md) and
[reports/en/final_supplement_validation.md](reports/en/final_supplement_validation.md) for the full summary and scope boundaries.

## Internal Ablations: Relation-Decision and `relation_exec` Host Results

| Scenario | Key Host-side results |
|---|---|
| Optimized `relation_exec` (1024 tokens) | `row_limit=0` plan 0.056–0.064 ms vs grouped 0.050–0.056 ms; `row_limit=128` plan 0.058–0.071 ms vs 0.052–0.058 ms |
| `relation_exec` 1M long workload | plan 8.293 ms vs grouped 8.309 ms; Host span 8.701 ms vs 8.729 ms |
| Shared-weight 4 experts (`relation_exec --planner decision`, `row_limit=0`) | Physical groups 4→1; launch 0.808–0.862→0.242–0.274 ms; Host span 0.858–0.918→0.329–0.350 ms (~2.6×) |
| Shared-weight 4 experts (`row_limit=512`) | Physical groups 4→2; Host span 0.910–0.994→0.536–0.558 ms (~1.7×) |
| Relation decision planner (rows=4, p50) | 64 relations `row_limit=0` decide 2.32 us vs full grouped plan 2.51 us; 4096 relations `row_limit=128` decide 101.02 us vs 110.58 us |
| KV decision (NPU Host) | 512 identical relations read rows 131072→256, plan 0.63 ms; disjoint falls back to direct, plan 1.19 ms |
| Relation-parallel `relation_exec` (1M tokens) | W1→W8: plan 6.053→2.420 ms (2.50×), host_span 6.453→2.821 ms; checksum matches; grouped parallel W8 2.123 ms |
| Relation-parallel decision (16384/65536 relations) | 16384 relations W1 399.3→W4 253.8 us (1.57×); 65536 relations W1 2294.1→W8 627.8 us (3.65×) |
| Snapshot tokens + plan cache (`--plan-cache`) | 1024-token plan 0.084–0.104→0.0024–0.0031 ms; 1M plan 4.943→0.0006 ms, host_span 5.344→0.409 ms; same validation/checksum |
| Online planner plan cache (`relation_exec/grouped_exec`) | 1024-token plan 0.050–0.066→0.0001–0.0002 ms; 1M plan 7.112→0.0000 ms, host_span 7.548→0.383 ms; identical checksum |
| Host workspace buffer reuse | `ExecutionWorkspace` reuses output/packed/result across iterations; long-workload pack ~315–318 ms, no repeated large buffer allocation after warmup |
| Runtime differential check (`--reference-check`) | `off/sampled/full` serial reference plan comparison; success `plan_equivalent=1`, mismatch fails closed; reference time tracked separately as `reference_check_ms` without polluting `plan_ms_total`/`host_span_ms` |
| Explicit pass split + `--explain-json` | 8 diagnostic passes (validate→…→verify_coverage) reporting per-pass timing/counters and per-group reason; hot path stays fused |
| Cost model + auto strategy/calibration | Dense auto selection serial/parallel: 4096 falls back serial; 16384 W4 234.6 us (2.36×); 65536 W8 710 us (3.17×); `--decision-strategy` and cost calibration flags |
| Hot-path diagnostics isolation | `collect_diagnostics` off by default; reason/fallback/load_imbalance only with `--explain`/`--explain-json`; validation/checksum unchanged |
| Multi-entry LRU cache + prepared/regular | `--plan-cache-entries/bytes` enable LRU eviction/byte budget/oversized handling; `--prepared` prebuilds plan and preallocates workspace with separate `prepare_ms`; 1M prepared prepare 221.7 ms, measured host_span 0.397 ms |
| KV decision parallelization + strategy matrix | `auto/shared/tiled/direct` plus tile options; 512×256 identical indices TiledUnion W1→W8 642.8→265.0 us (2.43×); disjoint correctly falls back direct; emits `kv_tiled_groups/kv_strategy_reason` |
| KV device kernel integration | `kge_kv_runner` executes shared/tiled/direct plans with `aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax`; identical: shared launch 3.0 vs direct 6.2 ms, e2e 5.2 vs 9.0 ms; full validation passes |
| Device Prepared Binding (KV) | `--binding-mode prepared/regular` + `BindingGuard` over snapshot/pointer/shape/op/config; direct prepared e2e 8.7 vs regular 22.5 ms (2.58×), tiled 5.39 vs 6.21 ms; guard invalidation triggers rebuild with identical validation/checksum |
| Device Prepared Binding (MoE) | `kge_moe_runner --prepared` prebuilds `MoEDeviceBinding` (per-group x/gate/up/silu/act/out tensors over expert shared buffers) + `BindingGuard` over snapshot/pointer/rows/cols/mode/row_limit/plan fingerprint; emits `binding_*` stats and `--invalidate-binding-at` triggers rebuild; 1M host_pre_npu 963.7→940.7 ms, 1024-group case 2.226→1.959 ms (~12%), identical validation/checksum |
| ResourcePlan/budget/ReducerContract/MappingContract | `--memory-budget-bytes` fails closed when exceeded; emits resources/mapping/schedule/findings; sum/max structural lowering and bidirectional mapping validation; diagnostics off by default to avoid hot-path overhead |
| Support matrix & protocol | Added `docs/support_matrix.md` / `docs/support_matrix_EN.md` |

Full details: [reports/en/relation_decision_validation.md](reports/en/relation_decision_validation.md)
(Chinese version: [reports/relation_decision_validation.md](reports/relation_decision_validation.md)).

## Design & Reports

- Typical-user before/after report: [reports/en/before_after_user_baseline_validation.md](reports/en/before_after_user_baseline_validation.md)
- Backend contract / GE adapter / artifact cache / schedule report: [reports/en/backend_contract_validation.md](reports/en/backend_contract_validation.md)
- Design overview and code/report index: [docs/relation_centric_orchestration_EN.md](docs/relation_centric_orchestration_EN.md)
- Consolidated results: [reports/en/consolidated_results.md](reports/en/consolidated_results.md)
- Detailed real-NPU reports (English):
  - [reports/en/relation_decision_validation.md](reports/en/relation_decision_validation.md)
  - [reports/en/relation_execution_npu_validation.md](reports/en/relation_execution_npu_validation.md)
  - [reports/en/planner_agg_validation.md](reports/en/planner_agg_validation.md)
  - [reports/en/moe_hetero_component_validation.md](reports/en/moe_hetero_component_validation.md)
  - [reports/en/moe_long_sequence_1m_validation.md](reports/en/moe_long_sequence_1m_validation.md)
  - [reports/en/async_overlap_validation.md](reports/en/async_overlap_validation.md)
  - [reports/en/multitower_async_validation.md](reports/en/multitower_async_validation.md)
  - [reports/en/constrained_beam_relation_validation.md](reports/en/constrained_beam_relation_validation.md)
  - [reports/en/ge_baseline_validation.md](reports/en/ge_baseline_validation.md)
  - [reports/en/final_supplement_validation.md](reports/en/final_supplement_validation.md)

English versions are maintained under `reports/en/` and `docs/relation_centric_orchestration_EN.md`;
Chinese originals live in `reports/` and `docs/relation_centric_orchestration.md`.

## Documentation Site

A bilingual documentation site built with [docmd](https://docmd.io) lives in [`website/`](website/) and covers overview, quick start, core concepts, user guides, examples, architecture, benchmarks, and reference:

- Chinese entry: https://xuefenghao5121.github.io/kge-lang/zh/
- English entry: https://xuefenghao5121.github.io/kge-lang/
- Local preview: `cd website && npm install && npm run dev`; build: `npm run build` (outputs `website/site/`); validate: `npm run validate`
- docmd also emits offline search, `llms.txt` / `llms-full.txt`, an OKF knowledge bundle, and an MCP-ready documentation cache; English and Chinese locales have independent navigation.

## Directory

| Path | Contents |
|---|---|
| `cpp/qwen_host_orch/` | Two-level structure, MoE/multi-tower/constrained-beam C++ real-NPU runners, relation decision layer, and build scripts |
| `cpp/onerec_kge/` | OneRec-1.7B C++ Host offload (shared weights, GIL-free, real ACLNN) |
| `cpp/cann_backend/`, `cpp/minimal_npu_op/` | CANN ACLNN reference backend and minimal custom operator validation |
| `scripts/` | Workload construction (real weights/routing/Trie/descriptors) and real-NPU benchmark scripts |
| `data/` | Real-NPU validation artifacts (JSON/log) |
| `reports/` | Final real-NPU validation reports (`reports/en/` for English) |
| `docs/` | Framework design overview |
| `website/` | Bilingual docmd documentation site source (`cd website && npm run dev/build`) |
| `proto/`, `ge/` | Legacy x86 prototype and GE simulation source code (retained as source only) |

## Build & Run

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_planner_agg.sh
bash cpp/qwen_host_orch/build_moe.sh
bash cpp/qwen_host_orch/build_decision_bench.sh

# Relation decision unit tests
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan && /tmp/kge-test-plan
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_decision.cpp -o /tmp/kge-test-decision && /tmp/kge-test-decision

# Shared-weight MoE validation
python3 scripts/prepare_shared_weight_workload.py
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 --repeat 2 --iters 5
```
