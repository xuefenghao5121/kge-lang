# Full Regression Report (Latest Commit)

Measured on 2026-12-22 on real NPU `Ascend910_9362` with CANN 9.2.0; command: `python3 scripts/bench_before_after_npu.py --scenario ...`.

| Scenario | Baseline Host | Baseline E2E | KGE Host | KGE E2E | E2E speedup | Host speedup | KGE validation |
|---|---:|---:|---:|---:|---:|---:|---|
| Constrained Beam | 0.257 | 2.594 | 0.200 | 2.674 | 0.97× | 1.28× | 705536/705536 pass |
| KV identical sum | 33.287 | 33.397 | 0.618 | 1.043 | 32.01× | 53.83× | 512/512 pass |
| KV disjoint sum | 32.597 | 32.703 | 1.230 | 1.746 | 18.73× | 26.49× | 512/512 pass |
| KV identical max | 31.864 | 31.970 | 0.598 | 0.640 | 49.92× | 53.32× | 512/512 pass |
| Short MoE 1024 | 0.493 | 2.516 | 0.408 | 1.214 | 2.07× | 1.21× | 5120/5120 pass |
| MoE 1M | 0.564 | 1932.134 | 79.625 | 1622.475 | 1.19× | 0.01× | 2097152/2097152 pass |
| Shared-weight MoE | 0.383 | 2.488 | 0.397 | 1.171 | 2.12× | 0.96× | 5120/5120 pass |
| Multi-tower 1M | 0.448 | 1947.996 | 82.775 | 1662.776 | 1.17× | 0.01× | 2097152/2097152 pass |
| Shared-weight multi-tower | 0.487 | 2.449 | 0.373 | 1.099 | 2.23× | 1.3× | 5120/5120 pass |

- All scenarios pass functional validation; Beam E2E ~0.97× (Host 1.28×), others improve or tie versus baseline.
- GE KV/Beam adapters validated separately: KV 64/64 (identical sum / disjoint max), Beam 705536/705536 full validation; GE adapter is out-of-process and not mixed into ACLNN main performance table.
- Multi-stream opt-in 2-stream short/shared passes 5120/5120; default remains 1 stream.
- Host for MoE 1M/multi-tower includes Host pack/scatter; see methodology caveat.
