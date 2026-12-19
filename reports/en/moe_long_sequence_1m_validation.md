# 1M Long-Sequence MoE Host Planning Validation

Hardware: real NPU Ascend910_9362, CANN 9.2.0, 40 CPU cores.

## Workload
- 1,048,576 tokens long sequence; real Qwen2.5 layer0 weights/hidden/router;
- expert token counts `[56320,411648,347136,233472]`, capacity 411648, padding waste 1.57×;
- 512-token chunks, relation = `(chunk, expert)`, 8192 relations with topk=2048/kv_len=1M descriptors;
- Planning: validation, block stats, 20-core balanced Tiling, MemPlan; 4 experts × 5 ACLNN ops.

## Host-isolated results (v2, device-resident input)
| Mode | Plan | Host launch | **Host span** | Device sync wait | e2e |
|---|---:|---:|---:|---:|---:|
| relation W=8 | 12.50 ms | 0.192 ms | **12.70 ms** | 125.64 ms | 138.33 ms |
| relation W=16 | 7.90 ms | 0.181 ms | **8.08 ms** | 125.61 ms | 133.69 ms |
| grouped_packed (serial plan) | 93.77 ms | 0.171 ms | 93.94 ms | 125.69 ms | 219.63 ms |
| bucketed_padded (serial plan) | 93.99 ms | 0.192 ms | 94.18 ms | 197.67 ms | 291.85 ms |

Host span compression 11.6×; identical exact-packed device wait proves Host-side gain;
e2e difference 85.9 ms exactly matches Host span saving.
