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
| MoE 1024 tokens (4 experts, 111 relations) | PyTorch eager per-expert loop: 0.578 / 2.490 ms | KGE `relation_exec --planner decision --prepared`: 0.424 / 1.516 ms | 1.36× | 1.64× | 1024/1024 vs 5120/5120 pass |
| Shared-weight MoE 1024 tokens | PyTorch eager per-expert loop (shared weights): 0.533 / 2.432 ms | KGE decision (weight merge + CostModel physical grouping 256): 0.378 / 1.232 ms | 1.41× | **1.97×** | 1024/1024 vs 5120/5120 pass |
| MoE 1M tokens (2048 relations) | PyTorch eager per-expert loop: 0.580 / 1944.719 ms | KGE parallel + prepared: 98.522 / 1760.316 ms | 0.01× | **1.10×** | 1048576/1048576 vs 2097152/2097152 pass |
| Multi-tower 1M tokens (3 towers, 6144 relations) | PyTorch eager per-tower loop: 0.457 / 1921.690 ms | KGE parallel + prepared: 97.773 / 1722.550 ms | 0.00× | **1.12×** | 1048576/1048576 vs 2097152/2097152 pass |
| Constrained Beam (256 branches, OneRec SID Trie) | PyTorch batched lm_head + Python trie traversal: 0.242 / 2.598 ms | KGE beam runner: 0.197 / 2.665 ms | 1.23× | 0.97× | 705536/705536 vs 705536/705536 pass |
| KV identical, sum (512×topk 256, 131072×64) | torch_npu per-relation `index_select` + `sum`: 33.466 / 33.581 ms | KGE KV auto + prepared: 0.624 / 1.018 ms | **53.66×** | **32.99×** | 512/512 vs 512/512 pass |
| KV disjoint, sum | torch_npu per-relation `index_select` + `sum`: 35.157 / 35.259 ms | KGE KV auto + prepared: 1.244 / 1.794 ms | **28.26×** | **19.66×** | 512/512 vs 512/512 pass |
| KV identical, max | torch_npu per-relation `index_select` + `amax`: 33.823 / 33.927 ms | KGE KV auto + prepared: 0.608 / 0.779 ms | **55.61×** | **43.54×** | 512/512 vs 512/512 pass |

- Host column: baseline Python submission/dispatch time (excluding input/output transfers, included in E2E); KGE Host CPU work (MoE/multi-tower: `plan + pack + launch`; Beam: `plan + launch`; KV: `binding + launch` steady-state).
- E2E includes each side's data-transfer and synchronization boundary.
- KGE `prepare_ms` is reported separately: short MoE 0.867 ms, shared MoE 0.995 ms, MoE long 215.650 ms, multi-tower 231.632 ms, KV identical sum 1.047 ms, KV disjoint sum 19.600 ms, KV max 1.033 ms.

## 3. Optimizations in this round

Keeping relation-centric orchestration intact, only execution-layer data movement and constraint planning were optimized:

1. **Parallel Host row pack/scatter (`relation_plan.hpp`)**: still driven by `ExecutionPlan.groups` reads/writes/members, but large groups (rows≥4096, width≥64) copy rows with up to 16 threads while preserving deterministic mapping and coverage checks.
   - MoE 1M: `pack_ms` 315.7→98.1 ms (per-sample, cumulative-normalized), `scatter_ms` 174.1→92.4 ms; E2E flipped from `0.90×` to `1.10×` over PyTorch.
   - Multi-tower 1M: `pack_ms` 317.5→97.5 ms, `scatter_ms` 177.2→56.2 ms; E2E 0.91×→1.12×.
2. **Sparse Beam constraint planning (`kge_beam_runner.cpp`)**: `plan_one` no longer builds/checks a full-vocabulary dense mask; it validates the Trie prefix and enumerates allowed tokens at the branch node. Q<2048 uses serial planning to avoid thread startup overhead.
   - Beam E2E 25.28→0.20 ms Host, 26.46→2.67 ms E2E; relative to typical PyTorch: E2E 0.18×→0.97× (basically tied), Host 1.23× faster.
3. **Shared weights: decouple relation merge from physical grouping (`relation_decision.hpp`)**: relation-level weight-sharing merge is preserved, while `physical_group_rows` caps physical group size; CostModel adds `shared_group_rows` (default 256) and applies physical tiling automatically only for shared weights, preserving relation semantics, cache keys, and reference checks.
   - Shared-weight MoE E2E 2.927→1.232 ms (1.97× over PyTorch baseline), Host 0.378 ms (1.41×); `--reference-check full` passes.
4. **Relation-centric boundary preserved**: planning/merge/decision/mapping remain Host CPU; workers never call ACL; execution still aggregates groups from the plan.

## 4. Remaining gaps and next directions

- Beam E2E is 0.97× (basically tied): Host planning is no longer the bottleneck; next candidates are lm_head execution/selection pipeline or prepared binding, not a major regression.
- MoE 1M / multi-tower 1M now win (1.10×/1.12×), but Host CPU pack/scatter is still ~98/92 ms and 97/56 ms; next step is plan-driven aggregate device gather/scatter or double-buffered execution without per-group `run_sync`.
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
