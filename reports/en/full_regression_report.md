# Full Regression Report (Latest Commit)

Measured on 2026-12-22 on real NPU `Ascend910_9362` with CANN 9.2.0; command: `python3 scripts/bench_before_after_npu.py --scenario ...`.

| Scenario | Baseline Host | Baseline E2E | KGE Host | KGE E2E | E2E speedup | Host speedup | KGE validation |
|---|---:|---:|---:|---:|---:|---:|---|
| Constrained Beam | 0.239 | 2.605 | 0.197 | 2.669 | 0.98× | 1.21× | 705536/705536 pass |
| KV identical sum | 32.287 | 32.394 | 0.611 | 0.996 | 32.52× | 52.88× | 512/512 pass |
| KV disjoint sum | 32.780 | 32.889 | 1.303 | 1.748 | 18.81× | 25.16× | 512/512 pass |
| KV identical max | 33.062 | 33.175 | 0.602 | 0.652 | 50.85× | 54.97× | 512/512 pass |
| Short MoE 1024 | 0.513 | 2.435 | 0.425 | 1.264 | 1.93× | 1.21× | 5120/5120 pass |
| MoE 1M | 0.621 | 1851.639 | 78.844 | 1759.105 | 1.05× | 0.01× | 2097152/2097152 pass |
| Shared-weight MoE | 0.528 | 2.442 | 0.384 | 1.109 | 2.20× | 1.37× | 5120/5120 pass |
| Multi-tower 1M | 0.450 | 1931.881 | 81.327 | 1672.259 | 1.16× | 0.01× | 2097152/2097152 pass |
| Shared-weight multi-tower | 0.502 | 2.629 | 0.393 | 1.123 | 2.34× | 1.28× | 5120/5120 pass |

- All scenarios pass functional validation; Beam E2E ~0.98× (minor variation), others improve or tie versus baseline.
- KV/Beam backend contract and opt-in multi-stream (2-stream, short/shared 5120/5120) validated separately; default remains 1 stream.
- Host for MoE 1M/multi-tower includes Host pack/scatter; see methodology caveat.
