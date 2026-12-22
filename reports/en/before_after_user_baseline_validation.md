# Before/After KGE-LANG: Typical-User Baseline Validation

Measured on 2026-12-22 on a real NPU `Ascend910_9362` with CANN 9.2.0 and PyTorch/torch_npu 2.7.1.

## 1. Comparison protocol

The main results compare a straightforward implementation **without KGE-LANG (before)** against the **KGE-LANG runner (after)**:

- **before**: ordinary PyTorch + torch_npu code (Python routing/dispatch/loop submission);
- **after**: the corresponding KGE-LANG runner (MoE/multi-tower with `relation_exec --planner decision` or `parallel`, KV with `kge_kv_runner --strategy auto --binding-mode prepared`, Beam with `kge_beam_runner`);
- identical weights/inputs/routing/Trie/KV/shapes, identical BF16/FP32 dtypes, same device;
- full output validation on both sides;
- report **Host dispatch** (Python/C++ submission-side work) and **E2E** (including synchronization and necessary data movement);
- internal `grouped_packed` / `bucketed_padded` / static CANN GE graphs are no longer used as the primary baseline.

Script: `scripts/bench_before_after_npu.py`; raw results: `data/before_after_user_baselines/`.

## 2. Main results

| Scenario | Typical user implementation without KGE-LANG (before) | With KGE-LANG (after) | Host speedup | E2E speedup | Validation |
|---|---|---:|---:|---:|---|
| MoE 1024 tokens (4 experts, 111 relations) | PyTorch eager per-expert loop: Host 0.513 ms / E2E 4.968 ms | KGE `relation_exec --planner decision --prepared`: Host 0.396 ms / E2E 5.145 ms | 1.29× | 0.97× | 1024/1024 vs 5120/5120 pass |
| Shared-weight MoE 1024 tokens | PyTorch eager per-expert loop (shared weights): 0.513 / 4.997 ms | KGE decision (weight merge): 0.264 / 6.265 ms | 1.94× | 0.80× | 1024/1024 vs 5120/5120 pass |
| MoE 1M tokens (2048 relations) | PyTorch eager per-expert loop: 0.567 / 1891.031 ms | KGE parallel + prepared: 316.129 / 2100.700 ms | 0.00× | 0.90× | 1048576/1048576 vs 2097152/2097152 pass |
| Multi-tower 1M tokens (3 towers, 6144 relations) | PyTorch eager per-tower loop: 0.454 / 1877.449 ms | KGE parallel + prepared: 317.757 / 2065.960 ms | 0.00× | 0.91× | 1048576/1048576 vs 2097152/2097152 pass |
| Constrained Beam (256 branches, OneRec SID Trie) | PyTorch batched lm_head + Python trie traversal: 0.245 / 4.815 ms | KGE beam runner: 25.278 / 26.463 ms | 0.01× | 0.18× | 705536/705536 vs 705536/705536 pass |
| KV identical, sum (512×topk 256, 131072×64) | torch_npu per-relation `index_select` + `sum`: 32.860 / 33.144 ms | KGE KV auto + prepared: 0.608 / 1.589 ms | 54.03× | 20.86× | 512/512 vs 512/512 pass |
| KV disjoint, sum | torch_npu per-relation `index_select` + `sum`: 32.737 / 33.138 ms | KGE KV auto + prepared: 1.234 / 2.225 ms | 26.52× | 14.89× | 512/512 vs 512/512 pass |
| KV identical, max | torch_npu per-relation `index_select` + `amax`: 32.660 / 33.112 ms | KGE KV auto + prepared: 0.592 / 0.823 ms | 55.21× | 40.21× | 512/512 vs 512/512 pass |

- Host column: baseline is Python submission/dispatch time (excluding input/output transfers, which are included in E2E); KGE is the runner's Host CPU work (MoE/multi-tower: `plan + pack + launch`; Beam: `plan + launch`; KV steady-state: `binding + launch`).
- E2E includes each side's input/output transfer and synchronization boundary; it is the direct user-visible before/after comparison.
- KGE `prepare_ms` is reported separately and excluded from steady-state Host/E2E: MoE 1024 0.885 ms, MoE shared 1.533 ms, MoE long 214.860 ms, multi-tower 274.476 ms, KV identical sum 1.023 ms, KV disjoint sum 20.335 ms; KV max is in the raw JSON.

## 3. Key observations

1. **KV has the largest and most consistent gain**: replacing the per-relation Python `index_select + reduce` loop with KGE planning/sharing/prepared binding improves Host by 26–55× and E2E by 15–40×.
2. **Short MoE**: KGE Host submission is 1.3–1.9× faster, but device compute (~4 ms) dominates E2E, so E2E is roughly tied (0.80–0.97×). With shared weights KGE merges to one group, yet the current single large-group scheduling is still ~20% slower in E2E.
3. **MoE 1M / multi-tower 1M**: PyTorch eager Python submission is asynchronous and cheap (0.45–0.57 ms), while the current KGE Host CPU side spends ~316–318 ms packing rows (`pack_ms`). Thus Host is worse and E2E is ~9–10% slower. This is a real current bottleneck; old claims of universal 1M Host leadership are no longer valid.
4. **Constrained Beam**: PyTorch batched lm_head + sparse Python trie traversal takes 4.8 ms E2E; the current KGE beam runner's `plan_one` scans the full vocabulary per branch to build a dense mask/checksum (~25 ms Host), making E2E ~5.5× slower. Constraint planning must be changed to sparse allowed-token planning before it can show a gain.
5. **Old internal grouped/bucketed and GE comparisons** remain useful as mechanism ablations and static-graph references, but cannot replace the typical-user before/after comparison.

## 4. Existing model-level dense decode baseline

The existing summary (`reports/consolidated_results.md`) records OneRec-1.7B dense decode:

- Python batching B8: 213.5 tok/s; Python multiprocess W8: 95.3 tok/s;
- C++ batching B8: 310.7 tok/s; KGE two-level variable-length: 286.9 tok/s;
- homogeneous dense decode explicitly falls back to batching and is not a KGE relation-orchestration advantage case.

## 5. Reproduction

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
