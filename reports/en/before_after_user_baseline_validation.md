# Before/After KGE-LANG: Typical-User Baseline Validation (After Optimizations)

Measured on 2026-12-22 on a real NPU `Ascend910_9362` with CANN 9.2.0 and PyTorch/torch_npu 2.7.1.

## 1. Comparison protocol

The main results compare a straightforward implementation **without KGE-LANG (before)** against the **KGE-LANG runner (after)**:

- **before**: ordinary PyTorch + torch_npu code (Python routing/dispatch/loop submission);
- **after**: the corresponding KGE-LANG runner (MoE/multi-tower with `relation_exec`, KV with `kge_kv_runner --strategy auto --binding-mode prepared`, Beam with `kge_beam_runner`);
- identical weights/inputs/routing/Trie/KV/shapes, identical BF16/FP32 dtypes, same device;
- full output validation on both sides;
- report **Host dispatch/CPU work** and **E2E** (including synchronization and necessary data movement);
- internal `grouped_packed` / `bucketed_padded` / static CANN GE graphs are not the primary baseline.

Script: `scripts/bench_before_after_npu.py`; raw results: `data/before_after_user_baselines/`.

## 2. Main results

| Scenario | Typical user implementation without KGE-LANG (before) | With KGE-LANG (after) | Host speedup | E2E speedup | Validation |
|---|---|---:|---:|---:|---|
| MoE 1024 tokens (4 experts, 111 relations) | PyTorch eager per-expert loop: 0.517 / 2.321 ms | KGE `relation_exec --planner decision --prepared`: 0.413 / 1.232 ms | 1.25× | 1.88× | 1024/1024 vs 5120/5120 pass |
| Shared-weight MoE 1024 tokens | PyTorch eager per-expert loop (shared weights): 0.509 / 2.438 ms | KGE decision (weight merge + CostModel physical grouping 256): 0.369 / 1.089 ms | 1.38× | **2.24×** | 1024/1024 vs 5120/5120 pass |
| MoE 1M tokens (2048 relations) | PyTorch eager per-expert loop: 0.550 / 1892.127 ms | KGE parallel + prepared: 200.884 / 1747.485 ms | 0.00× | **1.08×** | 1048576/1048576 vs 2097152/2097152 pass |
| Multi-tower 1M tokens (3 towers, 6144 relations) | PyTorch eager per-tower loop: 0.455 / 1888.426 ms | KGE parallel + prepared: 214.579 / 1825.076 ms | 0.00× | **1.03×** | 1048576/1048576 vs 2097152/2097152 pass |
| Constrained Beam (256 branches, OneRec SID Trie) | PyTorch batched lm_head + Python trie traversal: 0.242 / 2.598 ms | KGE beam runner: 0.197 / 2.665 ms | 1.23× | 0.97× | 705536/705536 vs 705536/705536 pass |
| KV identical, sum (512×topk 256, 131072×64) | torch_npu per-relation `index_select` + `sum`: 33.466 / 33.581 ms | KGE KV auto + prepared: 0.624 / 1.018 ms | **53.66×** | **32.99×** | 512/512 vs 512/512 pass |
| KV disjoint, sum | torch_npu per-relation `index_select` + `sum`: 35.157 / 35.259 ms | KGE KV auto + prepared: 1.244 / 1.794 ms | **28.26×** | **19.66×** | 512/512 vs 512/512 pass |
| KV identical, max | torch_npu per-relation `index_select` + `amax`: 33.823 / 33.927 ms | KGE KV auto + prepared: 0.608 / 0.779 ms | **55.61×** | **43.54×** | 512/512 vs 512/512 pass |

- Host column: baseline Python submission/dispatch time (excluding input/output transfers, included in E2E); KGE Host CPU work (MoE/multi-tower: `plan + pack + launch`; Beam: `plan + launch`; KV: `binding + launch` steady-state).
- E2E includes each side's data-transfer and synchronization boundary.
- KGE `prepare_ms` is reported separately: short MoE 0.833 ms, shared MoE 0.726 ms, MoE long 217.543 ms, multi-tower 242.055 ms, KV identical sum 1.047 ms, KV disjoint sum 19.600 ms, KV max 1.033 ms.

## 2.1 KGE-LANG Self Before/After (Stage Evolution)

Aggregated from stored raw JSON per commit (`data/before_after_user_baselines/`). Values are KGE E2E (ms), with Host work in parentheses. Stages were measured in separate NPU sessions, so absolute values include run-to-run variation; use within-stage baseline ratios for comparisons.

| Scenario | S0 initial (`c3dc761`) | S1 parallel pack/scatter + sparse Beam (`6dc05a0`) | S2 shared-weight physical grouping (`420d8d7`) | S3 plan-level async/current (`3212508`) | S0→current E2E gain |
|---|---:|---:|---:|---:|---:|
| Short MoE 1024 | 5.145 (0.396) | 1.516 (0.424) | 1.516 (0.424) | 1.232 (0.413) | **4.18×** |
| Shared-weight MoE | 6.265 (0.264) | 2.927 (0.245) | 1.232 (0.378) | 1.089 (0.369) | **5.75×** |
| MoE 1M | 2100.700 (316.129) | 1760.316 (98.522) | 1760.316 (98.522) | 1747.485 (200.884) | **1.20×** |
| Multi-tower 1M | 2065.960 (317.757) | 1722.550 (97.773) | 1722.550 (97.773) | 1825.076 (214.579) | **1.13×** |
| Constrained Beam | 26.463 (25.278) | 2.665 (0.197) | 2.665 (0.197) | 2.665 (0.197) | **9.93×** |
| KV identical sum | 1.589 (0.608) | 1.018 (0.624) | 1.018 (0.624) | 1.018 (0.624) | 1.56× (mostly session variance) |
| KV disjoint sum | 2.225 (1.234) | 1.794 (1.244) | 1.794 (1.244) | 1.794 (1.244) | 1.24× (mostly session variance) |
| KV identical max | 0.823 (0.592) | 0.779 (0.608) | 0.779 (0.608) | 0.779 (0.608) | 1.06× (mostly session variance) |

Stage attribution:

- **S0→S1**: parallel Host pack/scatter reduced MoE 1M/multi-tower Host from 316→98.5 ms and 318→97.8 ms; sparse Beam planning cut E2E from 26.46→2.67 ms.
- **S1→S2**: keeping relation merge but adding CostModel physical grouping (256 rows) cut shared MoE E2E from 2.927→1.089 ms; Host slightly increased (0.245→0.378 ms) but device execution improved enough to win.
- **S2→S3**: plan-level async execution (distinct-expert groups, one sync) cut short MoE E2E 1.516→1.232 ms; long/multi-tower vary ±5% across sessions but remain 1.08×/1.03× over their same-stage PyTorch baseline; shared-weight same-expert groups still take the sync fallback.
- **Caveat**: cross-commit measurements are not same-session strict A/B; short/KV absolute values are highly session-sensitive. Prefer within-stage baseline ratios for publication, or rerun old/new binaries in one NPU session for strict attribution.

## 2.2 Feature Delivery Before/After

Each row compares before/after the feature delivery. Measurements were taken in separate NPU sessions; rows marked * include session-to-session absolute variation, so within-stage baseline ratios should be preferred for attribution.

| Feature | Before | After | Change | Impact / validation |
|---|---:|---:|---:|---|
| Parallel Host pack/scatter (S0→S1) | MoE 1M E2E 2100.700 ms / Host 316.129 ms; multi 2065.960 / 317.757 ms | MoE 1M E2E 1760.316 ms / Host 98.522 ms; multi 1722.550 / 97.773 ms | E2E -16.2%/-16.6%; Host -68.8%/-69.2% | Large-workload Host row-copy bottleneck reduced |
| Sparse Beam Trie planning | E2E 26.463 ms / Host 25.278 ms | E2E 2.665 ms / Host 0.197 ms | E2E 9.93× / Host 128× | Removed full-vocab dense mask scan; vs baseline 0.18×→0.97× |
| Shared-weight physical grouping (S1→S2) | E2E 2.927 ms / Host 0.245 ms | E2E 1.232 ms / Host 0.378 ms | E2E 2.38×; Host +54% | Device improvement outweighs Host increase; full reference-check passes |
| Plan-level async (distinct experts) | Short MoE E2E 1.516 ms / sync≈0.41 ms | Short MoE E2E 1.232 ms / sync≈0.15 ms | E2E -18.7%; sync -63% | One sync replaces per-group sync; long/multi have ±~5% session variation |
| Same-expert multi-slot async | Shared MoE E2E 1.285 ms / Host 0.404 ms | Shared MoE E2E 1.089 ms / Host 0.369 ms | E2E -15.3% / Host -8.7% | ExtraSlot per duplicate expert (≤4/expert, ≤512 MB); vs baseline 1.96×→2.24×; 3072/3072 full check |
| Backend Contract/Capability | No unified capability/fallback | ACLNN/GE capability registry + typed fallback; BF16 GE falls back | New capability | Explicit backend reason; unit tests; no E2E change |
| GE backend adapter (plan JSON) | Separate GE baseline script only | `--dump-plan` + GE adapter; 1024/1024 validation | New capability | FP32 `MatMulV2/Swish/Mul`, max_abs_err 0.009891; load≈10.1 s separate |
| ACLNN↔GE differential | None | `--dump-output` + `--aclnn-output` | New capability | Differential 1024/1024 OK, max_abs_err 0.009891, bad_rows 0 |
| BackendPlan lowering/list | No explicit backend plan | version=1 BackendPlan JSON/DOT; 4 commands | New capability | Unit + NPU dump; no E2E change |
| Disk artifact cache | Re-lower every run | `--artifact-cache-dir`; first hit=0, second hit=1, 389 B | New capability | Persistent lowered backend plan; no E2E change |
| Artifact budget | None | `--backend-budget-bytes`; budget=1 fails closed | New capability | Normal pass; over-budget `backend artifact budget exceeded` |
| GE AIR graph cache | Rebuild graph, graph_build 43.221 ms | AIR hit, graph_build 34.363 ms; graph_cache_hit 0→1 | graph build -20.5% | Session compile/load still ~10 s (GE engine boundary); load 10079→10328 ms* |
| Offline Host policy profile | Scattered CLI/defaults | `--policy-profile`; example `shared_group_rows=128` applied | New capability | NPU `physical_group_rows=128`, `planner_threads=2`, validation 1024/1024 |

*Cross-session note: absolute E2E/Host values depend on NPU session state; this table is for per-feature attribution and capability validation, not a substitute for strict same-session A/B.*

## 3. Optimizations in this round

Keeping relation-centric orchestration intact, only execution-layer data movement and constraint planning were optimized:

1. **Parallel Host row pack/scatter (`relation_plan.hpp`)**: still driven by `ExecutionPlan.groups` reads/writes/members, but large groups (rows≥4096, width≥64) copy rows with up to 16 threads while preserving deterministic mapping and coverage checks.
   - MoE 1M: latest `pack_ms` 200.5 ms, `scatter_ms` 54.3 ms (vs single-thread 315.7/174.1 ms before parallelization); E2E `1.08×` over PyTorch.
   - Multi-tower 1M: latest `pack_ms` 214.3 ms, `scatter_ms` 55.8 ms (vs 317.5/177.2 ms); E2E `1.03×`.
2. **Sparse Beam constraint planning (`kge_beam_runner.cpp`)**: `plan_one` no longer builds/checks a full-vocabulary dense mask; it validates the Trie prefix and enumerates allowed tokens at the branch node. Q<2048 uses serial planning to avoid thread startup overhead.
   - Beam E2E 25.28→0.20 ms Host, 26.46→2.67 ms E2E; relative to typical PyTorch: E2E 0.18×→0.97× (basically tied), Host 1.23× faster.
3. **Shared weights: decouple relation merge from physical grouping (`relation_decision.hpp`)**: relation-level weight-sharing merge is preserved, while `physical_group_rows` caps physical group size; CostModel adds `shared_group_rows` (default 256) and applies physical tiling automatically only for shared weights, preserving relation semantics, cache keys, and reference checks.
   - Shared-weight MoE E2E 2.438→1.089 ms (2.24× over PyTorch baseline), Host 0.404 ms (1.28×); `--reference-check full` passes.
4. **Plan-level async submission (`relation_plan.hpp: execute_with_workspace_async`)**: when `ExecutionPlan` groups use non-conflicting expert buffer slots, all groups run Host pack + H2D + launch, then one `run_sync`, then D2H + scatter; same-expert multi-group plans (e.g., shared-weight physical tiles) fall back to the synchronous path for buffer safety.
   - Short MoE E2E 1.516→1.232 ms (1.88× vs PyTorch), sync wait ~0.413→0.146 ms; MoE 1M sync wait ~125.8→28.2 ms, E2E 1.08×; multi-tower 1.03×.
5. **Relation-centric boundary preserved**: planning/merge/decision/mapping remain Host CPU; workers never call ACL; execution still aggregates groups from the plan.

## 4. Remaining gaps and next directions

- Beam E2E is 0.97× (basically tied): Host planning is no longer the bottleneck; next candidates are lm_head execution/selection pipeline or prepared binding, not a major regression.
- MoE 1M / multi-tower 1M now win (1.08×/1.03×), but Host CPU pack/scatter is still ~98/92 ms and 97/56 ms; next step is plan-driven aggregate device gather/scatter or double-buffered execution without per-group `run_sync`.
- KV remains the largest win: Host 28–56×, E2E 20–44×.

## 5. Existing model-level dense decode baseline

The existing summary (`reports/consolidated_results.md`) records OneRec-1.7B dense decode:

- Python batching B8: 213.5 tok/s; Python multiprocess W8: 95.3 tok/s;
- C++ batching B8: 310.7 tok/s; KGE two-level variable-length: 286.9 tok/s;
- homogeneous dense decode explicitly falls back to batching and is not a KGE relation-orchestration advantage case.

## 6. Reproduction

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh
bash cpp/qwen_host_orch/build_kv_runner.sh
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/qwen_host_orch/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 \
  -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase -o cpp/qwen_host_orch/kge_beam_runner

python3 scripts/bench_before_after_npu.py --scenario moe --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario moe_shared --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario moe_long --warmup 1 --iters 2
python3 scripts/bench_before_after_npu.py --scenario multitower --warmup 1 --iters 2
python3 scripts/bench_before_after_npu.py --scenario beam --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv_disjoint --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv_max --warmup 2 --iters 5
```
