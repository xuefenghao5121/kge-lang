# Real MoE Heterogeneous Component Validation

Hardware: real NPU Ascend910_9362. Component: MoE dynamic routed expert MLP (4 experts, real Qwen2.5
layer0 MLP weights split into experts, real hidden states, real q_proj router, full
`gate→up→SiLU(gate)*up→down` ACLNN chain).

## Workload v2 (realistic Host planning: real TopK descriptors)
32 requests (1024 tokens), 4 experts, 111 `(request, expert)` relations; topk=2048, kv_len=8192;
Host planning includes descriptor validation, block histogram, 20-core balanced Tiling, MemPlan.
All 4/4 experts validate; max_abs_err≈0.00195; checksum consistent.

| Mode | Relations | Plan | Exec | e2e | Throughput |
|---|---:|---:|---:|---:|---:|
| relation planner+aggregate (parallel planning) | 111 | **0.382 ms** | 0.590 ms | **0.969 ms** | 1.056M tok/s |
| serial relation planning (diagnostic) | 111 | 2.502 ms | — | — | — |
| grouped_packed (serial Host planning) | 111 | 2.498 ms | 0.575 ms | 3.083 ms | 0.332M tok/s |
| bucketed_padded (serial Host planning) | 111 | 2.489 ms | 0.606 ms | 3.105 ms | 0.330M tok/s |

Relation vs grouped/bucketed: 3.18–3.20×; planning parallel speedup 6.55×.
