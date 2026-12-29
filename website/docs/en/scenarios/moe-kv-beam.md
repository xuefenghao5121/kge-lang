---
title: "MoE / KV / Beam scenarios"
description: "FP32 dual-metric MoE, multitower, KV, Beam and GE results."
---

# MoE / KV / Beam scenarios

## Protocol

- FP32; Cold includes input H2D, Steady keeps input resident with aligned output D2H boundary;
- Host submit = pack + H2D + launch; `plan_ms` and GE `load_ms` are reported separately;
- Validation is outside timing; same-backend comparison validates gains, cross-backend only coverage.

## Current-runtime 2×2 results (FP32)

The current runtime has an FP32 MatMul `sync_wait` anomaly (commit bisect showed it is not caused by progressive refactoring; historical stable tables are in reports). Current same-runtime table (ms/iter):

| Scenario | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE | validation / note |
|---|---:|---:|---:|---:|---|
| Short MoE | 5.008 steady / 4.726 cold | 4.825 | 10.552 | **8.817** | 1024/1024 |
| Shared-weight MoE | 5.015 / 5.594 | 4.873 | 9.340 | **4.786** | 1024/1024 |
| Shared-weight multitower | 5.196 / 7.193 | 4.878 | 9.161 | **4.821** | 1024/1024 |
| MoE 1M | 2289.450 / 4041.548 | **2245.700** | untested | untested | 1048576/1048576 |
| Multitower 1M | 2301.739 / 3904.601 | **2316.690** | untested | untested | 1047552/1048576* |
| Beam | 20.374 cold | 21.819 | 117.567 | **111.968** | 705536/705536 |
| KV identical sum | 33.168 cold | 4.097 | 0.838 exec | 0.950 exec (plan 1.02) | 512/512 |
| KV disjoint sum | 32.738 cold | 5.702 | 0.922 exec | 0.934 exec (plan 1.367) | 512/512 |
| KV identical max | 32.760 cold | 2.131 | 0.860 exec | 0.925 exec (plan 1.016) | 512/512 |

\* The 512-row difference for multitower 1M is an FP32-vs-BF16 reference tolerance boundary; the baseline has the same boundary.

## KV conclusion

- GE baseline is already a batched `Gather + Reduce` single-graph path and is close to optimal;
- Current KGE+GE exec is slightly slower or flat, and KGE plan (about 1.0–1.37ms) is separate, so total is worse than GE baseline;
- ACLNN baseline is slow because of PyTorch per-relation loops; do not use it to judge GE backend quality;
- KV is therefore classified as "GE strong baseline leads"; KGE+GE gains do not hold unless plan cache amortization and real device-work reduction apply.

## Boundaries

- MoE/multitower 1M GE intentionally untested, not an acceptance target;
- Beam GE is a single-MatMul path with no relation-structure gain;
- Historical stable tables and full profiling: `reports/backend_contract_validation*.md`;
- Reproduction scripts: `scripts/bench_before_after_npu.py`, `scripts/bench_ge_backends.py`, etc.
