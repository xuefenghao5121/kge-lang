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
| MoE 1024 tokens (4 experts, 111 relations) | PyTorch eager per-expert loop: Host 0.517 ms / E2E 2.321 ms | KGE `relation_exec --planner decision --prepared`: 0.413 / 1.232 ms | 1.25× | **1.88×** | 1024/1024 vs 5120/5120 pass |
| Shared-weight MoE 1024 tokens | PyTorch eager per-expert loop (shared weights): 0.509 / 2.438 ms | KGE decision (weight merge + CostModel physical grouping 256): 0.369 / 1.089 ms | 1.38× | **2.24×** | 1024/1024 vs 5120/5120 pass |
| MoE 1M tokens (2048 relations) | PyTorch eager per-expert loop: 0.550 / 1892.127 ms | KGE parallel + prepared: 200.884 / 1747.485 ms | 0.00× | **1.08×** | 1048576/1048576 vs 2097152/2097152 pass |
| Multi-tower 1M tokens (3 towers, 6144 relations) | PyTorch eager per-tower loop: 0.455 / 1888.426 ms | KGE parallel + prepared: 214.579 / 1825.076 ms | 0.00× | **1.03×** | 1048576/1048576 vs 2097152/2097152 pass |
| Constrained Beam (256 branches, OneRec SID Trie) | PyTorch batched lm_head + Python trie traversal: 0.242 / 2.598 ms | KGE beam runner: 0.197 / 2.665 ms | 1.23× | 0.97× | 705536/705536 vs 705536/705536 pass |
| KV identical, sum (512×topk 256, 131072×64) | torch_npu per-relation `index_select` + `sum`: 33.466 / 33.581 ms | KGE KV auto + prepared: 0.624 / 1.018 ms | **53.66×** | **32.99×** | 512/512 vs 512/512 pass |
| KV disjoint, sum | torch_npu per-relation `index_select` + `sum`: 35.157 / 35.259 ms | KGE KV auto + prepared: 1.244 / 1.794 ms | **28.26×** | **19.66×** | 512/512 vs 512/512 pass |
| KV identical, max | torch_npu per-relation `index_select` + `amax`: 33.823 / 33.927 ms | KGE KV auto + prepared: 0.608 / 0.779 ms | **55.61×** | **43.54×** | 512/512 vs 512/512 pass |

KGE `prepare_ms` is separate from steady-state metrics: short MoE 0.867 ms, shared-weight MoE 0.995 ms, long MoE 215.650 ms, multi-tower 231.632 ms, KV identical sum 1.047 ms, KV disjoint sum 19.600 ms, KV max 1.033 ms.

## KGE-LANG self before/after (stage evolution)

From stored per-commit raw results (separate NPU sessions; absolute values include run variance):

| Scenario | S0 initial | S1 pack/Beam | S2 shared tile | S3 async/current | S0→current |
|---|---:|---:|---:|---:|---:|
| Short MoE 1024 | 5.145 | 1.516 | 1.516 | 1.232 | 4.18× |
| Shared-weight MoE | 6.265 | 2.927 | 1.232 | 1.089 | 5.75× |
| MoE 1M | 2100.700 | 1760.316 | 1760.316 | 1747.485 | 1.20× |
| Multi-tower 1M | 2065.960 | 1722.550 | 1722.550 | 1825.076 | 1.13× |
| Constrained Beam | 26.463 | 2.665 | 2.665 | 2.665 | 9.93× |
| KV identical sum | 1.589 | 1.018 | 1.018 | 1.018 | 1.56× (session variance) |

Stages: S0 `c3dc761`; S1 `6dc05a0` parallel Host pack/scatter + sparse Beam; S2 `420d8d7` shared-weight physical grouping; S3 `3212508` plan-level async execution.

## Latest delivered feature: same-expert multi-slot async

| Scenario | Baseline E2E | KGE before | KGE after | vs Baseline | Before→After |
|---|---:|---:|---:|---:|---:|
| Short MoE 1024 | 2.321 ms | 1.232 ms | 1.232 ms | 1.88× | 1.00× |
| Shared-weight MoE | 2.438 ms | 1.285 ms | **1.089 ms** | **2.24×** | **1.18×** |
| MoE 1M | 1892.127 ms | 1747.485 ms | 1747.485 ms | 1.08× | 1.00× |
| Multi-tower 1M | 1888.426 ms | 1825.076 ms | 1825.076 ms | 1.03× | 1.00× |
| Constrained Beam | 2.598 ms | 2.665 ms | 2.665 ms | 0.97× | 1.00× |
| KV identical sum | 33.581 ms | 1.018 ms | 1.018 ms | 32.99× | 1.00× |

Shared-weight before→after E2E 1.285→1.089 ms (1.18×), Host 0.404→0.369 ms (1.10×); full reference-check 3072/3072 passes. Other scenarios do not use the duplicate-expert path and remain unchanged.

## What the direct comparison shows

1. **KV is a clear win.** Replacing the per-relation Python `index_select + reduce` loop with KGE planning/sharing/prepared binding improves Host 28–56× and E2E 20–44×.
2. **Short MoE now wins E2E 1.88×** (Host 1.25×), and **large MoE / multi-tower now win E2E 1.08× / 1.03×** after parallel Host pack/scatter. Host CPU pack/scatter is still significant (~98/92 ms and 97/56 ms), but no longer overwhelms the saved Python/device orchestration.
3. **Shared-weight MoE now wins 2.24× E2E** (Host 1.38×) after keeping relation-level weight-sharing merge but adding CostModel physical grouping (`shared_group_rows=256`).
4. **Beam is now basically tied (0.97× E2E, 1.23× faster Host)** after replacing full-vocab dense mask planning with sparse Trie allowed-token planning; E2E is device-dominated.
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
