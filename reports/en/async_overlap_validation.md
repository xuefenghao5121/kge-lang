# Async Host-Device Overlap Validation (1M MoE, 4-batch pipeline)

Hardware: real NPU. 1M tokens, 4 experts, 8192 relations (chunk=512, topk=2048/kv_len=1M),
4 consecutive batches, double-buffered output, Host plans/submits next batch while device executes.

| Mode | Host span total | Last device wait | e2e total | Throughput | vs relation |
|---|---:|---:|---:|---:|---:|
| **relation (parallel plan + aggregate)** | **121.35 ms** | 406.81 ms | **528.65 ms** | **7.93M tok/s** | 1.00× |
| grouped_packed (serial plan) | 1499.41 ms | 125.71 ms | 1625.12 ms | 2.58M tok/s | 3.07× slower |
| bucketed_padded (serial plan) | 1509.34 ms | 197.84 ms | 1707.18 ms | 2.46M tok/s | 3.23× slower |

Host planning 1499→121 ms (12.35×) is hidden behind device execution; grouped/bucketed become Host-bound.
Validation 4/4 experts, max_abs_err=0, checksum consistent.
