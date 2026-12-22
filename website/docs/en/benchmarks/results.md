---
title: "Results"
description: "Before/after typical-user comparisons on Ascend910_9362 with CANN 9.2.0."
---

# Benchmark Results

The primary table compares **a typical user implementation without KGE-LANG (before)** against **the KGE-LANG runner (after)** on the same real-NPU workload, dtype, and validation data.

- **Before**: straightforward PyTorch + torch_npu code (Python routing/dispatch/loop submission).
- **After**: the corresponding KGE-LANG runner (MoE/multi-tower with `relation_exec`; KV with `kge_kv_runner` prepared binding; constrained beam with `kge_beam_runner`).
- Host = Host dispatch/CPU work; E2E includes each side's data-transfer and synchronization boundary.
- Internal `grouped_packed` / `bucketed_padded` and static CANN GE numbers are no longer the primary baseline; they remain in the appendix as mechanism/static-graph references.

Full protocol, raw data, and reproduction commands: `reports/before_after_user_baseline_validation.md` and `data/before_after_user_baselines/`.

## Typical-user before/after

| Scenario | Typical user without KGE-LANG (before) | With KGE-LANG (after) | Host speedup | E2E speedup | Validation |
|---|---|---:|---:|---:|---|
| MoE 1024 tokens (4 experts, 111 relations) | PyTorch eager per-expert loop: Host 0.513 ms / E2E 4.968 ms | KGE `relation_exec --planner decision --prepared`: 0.396 / 5.145 ms | 1.29× | 0.97× | 1024/1024 vs 5120/5120 pass |
| Shared-weight MoE 1024 tokens | PyTorch eager per-expert loop (shared weights): 0.513 / 4.997 ms | KGE decision (weight merge): 0.264 / 6.265 ms | 1.94× | 0.80× | 1024/1024 vs 5120/5120 pass |
| MoE 1M tokens (2048 relations) | PyTorch eager per-expert loop: 0.567 / 1891.031 ms | KGE parallel + prepared: 316.129 / 2100.700 ms | 0.00× | 0.90× | 1048576/1048576 vs 2097152/2097152 pass |
| Multi-tower 1M tokens (3 towers, 6144 relations) | PyTorch eager per-tower loop: 0.454 / 1877.449 ms | KGE parallel + prepared: 317.757 / 2065.960 ms | 0.00× | 0.91× | 1048576/1048576 vs 2097152/2097152 pass |
| Constrained Beam (256 branches, OneRec SID Trie) | PyTorch batched lm_head + Python trie traversal: 0.245 / 4.815 ms | KGE beam runner: 25.278 / 26.463 ms | 0.01× | 0.18× | 705536/705536 vs 705536/705536 pass |
| KV identical, sum (512×topk 256, 131072×64) | torch_npu per-relation `index_select` + `sum`: 32.860 / 33.144 ms | KGE KV auto + prepared: 0.608 / 1.589 ms | **54.03×** | **20.86×** | 512/512 vs 512/512 pass |
| KV disjoint, sum | torch_npu per-relation `index_select` + `sum`: 32.737 / 33.138 ms | KGE KV auto + prepared: 1.234 / 2.225 ms | **26.52×** | **14.89×** | 512/512 vs 512/512 pass |
| KV identical, max | torch_npu per-relation `index_select` + `amax`: 32.660 / 33.112 ms | KGE KV auto + prepared: 0.592 / 0.823 ms | **55.21×** | **40.21×** | 512/512 vs 512/512 pass |

KGE `prepare_ms` is separate from steady-state metrics: short MoE 0.885 ms, shared-weight MoE 1.533 ms, long MoE 214.860 ms, multi-tower 274.476 ms, KV identical sum 1.023 ms, KV disjoint sum 20.335 ms.

## What the direct comparison shows

1. **KV is a clear win.** Replacing the per-relation Python `index_select + reduce` loop with KGE planning/sharing/prepared binding improves Host 26–55× and E2E 15–40×.
2. **Short MoE is Host-faster but E2E-tied.** Host submission is 1.3–1.9× faster; device compute (~4 ms) dominates E2E. Shared-weight merging reduces Host work but the current single-group E2E result is ~20% slower.
3. **Large MoE / multi-tower currently regress in Host CPU work.** PyTorch enqueues work asynchronously in 0.45–0.57 ms, while the current KGE Host path spends ~316–318 ms in Host row packing (`pack_ms`). E2E is ~9–10% slower. This is a real current bottleneck, not a favorable baseline artifact.
4. **Beam currently regresses due to dense mask planning.** PyTorch batched lm_head + sparse trie traversal runs in 4.8 ms E2E; the KGE beam runner's `plan_one` scans the full vocabulary per branch to build a dense mask/checksum (~25 ms Host), making E2E ~5.5× slower. It needs sparse allowed-token planning to become competitive.
5. **Old internal grouped/bucketed and CANN GE results** are retained as ablations/references, but are not evidence against a typical user baseline.

## Existing model-level dense decode baseline

From `reports/consolidated_results.md` (existing OneRec-1.7B measurement):

- Python batching B8: 213.5 tok/s; Python multiprocess W8: 95.3 tok/s;
- C++ batching B8: 310.7 tok/s; KGE two-level variable-length: 286.9 tok/s;
- homogeneous dense decode explicitly falls back to batching; it is not a KGE relation-orchestration advantage case.

## Appendix: internal ablations / static references

These numbers are not primary before/after results:

- internal grouped/bucketed C++ baselines on the same ACLNN backend were used to isolate planning/packing mechanisms (e.g., 111-relation MoE Host plan serial 2.50 ms → parallel 0.38 ms; grouped/bucketed E2E 3.08/3.11 ms vs KGE relation 0.97 ms in that internal configuration);
- plan cache: 1M plan 4.943 → 0.0006 ms; prepared KV binding direct E2E 22.47 → 8.71 ms;
- static CANN GE graph reference (`reports/ge_baseline_validation.md`): FP32 MatMulV2, graph-resident inputs/weights, ~10.3 s load excluded; GE graph execution 9.253 ms and Host submit 0.430 ms. This is a static-vs-dynamic reference, not a typical-user before/after baseline.

See `reports/` for all historical protocols and per-scenario logs.
