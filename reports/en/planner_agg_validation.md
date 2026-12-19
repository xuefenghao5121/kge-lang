# Two-Level Structure Validation (Planner + Aggregate Execution)

Hardware: real NPU Ascend910_9362, CANN 9.2.0.

- **Relation planning layer**: parallel pure-CPU planning of shape/Tiling/MemPlan/grouping/packing offsets.
- **Aggregate execution layer**: group by `(op, weight)`, pack rows without padding, preallocated
  input/output/weight/workspace, one aggregate ACLNN MatMul per group, single stream submission.

## Heterogeneous 3-group workload (Qwen real weights, 48 relations, 1024 tokens)

| Mode | e2e | exec | plan serial/parallel | Validation |
|---|---:|---:|---:|---|
| Packed planner+aggregate | **0.575 ms** | 0.349 ms | 0.0045 / 0.219 ms | 48/48 ok |
| Grouped padded batching | 3.133 ms | 2.899 ms | — | 48/48 ok |

Speedup: **5.45×**; padded rows 2.25×.

## 15 dynamic scenarios (packed vs padded batching, steady-state median)

| Scenario | Padding | Padded e2e | Packed e2e | Speedup |
|---|---:|---:|---:|---:|
| DSA TopK | 5.25× | 5.238 ms | 1.770 ms | 2.96× |
| MoE routing | 6.44× | 6.096 ms | 2.245 ms | 2.72× |
| Continuous Batching | 3.97× | 3.973 ms | 1.383 ms | 2.87× |
| Speculative/Beam | 1.81× | 2.449 ms | 1.520 ms | 1.61× |
| Multimodal var-res | 3.45× | 3.787 ms | 2.025 ms | 1.87× |
| RAG/Rerank | 2.00× | 7.704 ms* | 1.474 ms | 5.22×* |
| Multi-Agent/CFG | 1.97× | 2.626 ms | 1.445 ms | 1.82× |
| Diffusion/DiT | 1.72× | 2.059 ms | 1.979 ms | 1.04× |
| Recsys/multi-task | 2.06× | 2.612 ms | 2.210 ms | 1.18× |
| GNN/ASR | 1.97× | 2.778 ms | 1.655 ms | 1.68× |
| GenRec user-history | 7.25× | 6.510 ms | 1.521 ms | 4.28× |
| GenRec semantic-ID beam | 1.69× | 2.646 ms | 1.552 ms | 1.71× |
| GenRec sparse recall | 4.12× | 3.983 ms | 1.546 ms | 2.58× |
| GenRec multi-task | 2.16× | 3.007 ms | 2.148 ms | 1.40× |
| GenRec dense decode | 1.25× | 1.900 ms | 2.210 ms | 0.86× |

*RAG padded had host jitter; packed stable ~1.5 ms. Dense decode low-padding case falls back to batching.
Data: `data/qwen_planner_agg_validation/`.
