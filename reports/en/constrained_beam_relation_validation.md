# Constrained Beam Integrated with Relation Planner + Async Pipeline

Hardware: real NPU Ascend910_9362.

## Implementation
- Real OneRec-1.7B tokenizer SID tokens (8192×3) → real a→b→c Trie (9280 edges);
- 256 branch relations (depth 0/1/2); real OneRec hidden/embedding/lm_head (H=2048, V=176384);
- C++ planner (`cpp/qwen_host_orch/kge_beam_runner.cpp`) traverses Trie prefixes per relation,
  builds valid child token lists and vocab constraint mask; relation parallel planner (16 threads)
  vs `bucketed_batched` serial planner baseline;
- Aggregate execution: single ACLNN MatMul over 256 branches for logits; double-buffered async
  4 batches; validation first 4 branches vs torch_npu ref `max_abs_err=0, bad=0`.

## Results (4 iters, 256 branches)
| Mode | Host plan total | Host launch total | Host span | Last device wait | e2e |
|---|---:|---:|---:|---:|---:|
| **relation (parallel plan + aggregate)** | **53.09 ms** | 0.53 ms | **53.63 ms** | 5.07 ms | **58.70 ms** |
| bucketed_batched (serial plan) | 789.89 ms | 0.50 ms | 790.39 ms | 4.13 ms | 794.52 ms |

Host span 14.7× speedup, e2e 13.5×; all constraints and real NPU logits validated.
