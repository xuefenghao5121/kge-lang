# Final Supplemental Validation (Fair Baseline / Ablation / Trace / Async Server Pressure)

Hardware: real NPU Ascend910_9362, CANN 9.2.0.

## 1. Fair baseline & ablation
- Fair baseline: `grouped_packed` with parallel planning (16 threads), preallocated buffers and exact
  packing on 111-relation MoE (repeat=3): Host span p50 **0.646 ms** (p95 0.686), e2e p50 0.970 ms,
  validation 4/4 ok; close to relation Host span ~0.56 ms. Gains come from relation planning + grouped
  packing combination, not threading alone; still ~4× faster than serial-Host grouped/bucketed
  (Host span 2.68/2.70 ms).
- Ablation: parallel planning 2.502→0.382 ms (6.55×); packed vs padded 5.45×; preallocation/pooling
  1.42→1.49×; async overlap Host span 12.35×.

## 2. Real heterogeneous trace coverage
Real Qwen/OneRec weights, hidden states, router, OneRec SID tokenizer Trie across MoE (1M tokens),
multi-tower (1M tokens), constrained beam (256 branches). Caveat: descriptors/long sequence are
extended/constructed from real patterns; production customer trace still pending.

## 3. Async server pressure (5 rounds × 4 batches, 1M tokens/chunk512)
| Mode | Host span p50/p95 | e2e p50/p95 | Throughput p50 |
|---|---:|---:|---:|
| relation | **114.13 / 144.78 ms** | **540.84 / 541.18 ms** | **7.76M tok/s** |
| grouped_packed | 1498.48 / 1498.70 ms | 1624.38 / 1624.44 ms | 2.58M tok/s |
| bucketed_padded | 1499.38 / 1500.07 ms | 1697.41 / 1697.88 ms | 2.47M tok/s |

Validation 4/4 ok, max_abs_err=0. Data: `data/final_supplement_validation/`.
