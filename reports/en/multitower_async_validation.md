# Multi-Tower Component Async Host-Device Overlap Validation

Hardware: real NPU. 3 towers with real Qwen2.5 layer0/1/2 MLP weight slices; 1M tokens,
real q_proj routing top-1 counts `[87040,473088,488448]`, padding waste 1.397×;
6144 `(chunk, tower)` relations, topk=2048/kv_len=1M; 4-batch async pipeline.

| Mode | Host span total | Last device wait | e2e total | Throughput | vs relation |
|---|---:|---:|---:|---:|---:|
| **relation (parallel plan + aggregate)** | **84.64 ms** | 441.80 ms | **526.71 ms** | **7.96M tok/s** | 1.00× |
| grouped_packed (serial plan) | 1123.51 ms | 126.94 ms | 1250.45 ms | 3.35M tok/s | 2.37× slower |
| bucketed_padded (serial plan) | 1122.73 ms | 172.74 ms | 1295.47 ms | 3.24M tok/s | 2.46× slower |

Host span 13.3× compression; validation 3/3 towers, max_abs_err=0.000122, checksum consistent.
