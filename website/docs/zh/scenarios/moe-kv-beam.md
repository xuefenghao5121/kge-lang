---
title: "MoE / KV / Beam 场景"
description: "FP32 双口径下的 MoE、多塔、KV、Beam 与 GE 结果。"
---

# MoE / KV / Beam 场景

## 口径

- FP32；Cold 含输入 H2D，Steady 输入常驻，输出 D2H 边界对齐；
- Host submit = pack + H2D + launch；`plan_ms`、GE `load_ms` 单列；
- validation 在计时外；同后端比较用于收益结论，跨后端仅用于覆盖。

## 当前运行时 2×2 结果（FP32）

当前运行时 FP32 MatMul 路径存在 `sync_wait` 异常（commit bisect 表明非渐进式重构引起；历史稳定表见报告）。以下为同一运行时下的当前表（ms/iter）：

| 场景 | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE | validation / 说明 |
|---|---:|---:|---:|---:|---|
| 短 MoE | 5.008 steady / 4.726 cold | 4.825 | 10.552 | **8.817** | 1024/1024 |
| 共享权重 MoE | 5.015 / 5.594 | 4.873 | 9.340 | **4.786** | 1024/1024 |
| 共享权重多塔 | 5.196 / 7.193 | 4.878 | 9.161 | **4.821** | 1024/1024 |
| MoE 1M | 2289.450 / 4041.548 | **2245.700** | 未测 | 未测 | 1048576/1048576 |
| 多塔 1M | 2301.739 / 3904.601 | **2316.690** | 未测 | 未测 | 1047552/1048576* |
| Beam | 20.374 cold | 21.819 | 117.567 | **111.968** | 705536/705536 |
| KV identical sum | 33.168 cold | 4.097 | 0.838 exec | 0.950 exec（plan 1.02） | 512/512 |
| KV disjoint sum | 32.738 cold | 5.702 | 0.922 exec | 0.934 exec（plan 1.367） | 512/512 |
| KV identical max | 32.760 cold | 2.131 | 0.860 exec | 0.925 exec（plan 1.016） | 512/512 |

\* 多塔 1M 的 512 行为 FP32 vs BF16 reference 容差边界，baseline 同样存在。

## KV 场景结论

- GE baseline 本身是 batched `Gather + Reduce` 单图路径，设备执行已接近最优；
- KGE+GE 当前 exec 略慢/持平，且 KGE plan（约 1.0–1.37ms）单独存在，总账不如直接 GE baseline；
- ACLNN baseline 慢是因为 PyTorch 逐 relation 循环，不能用它判断 GE 后端优劣；
- 因此 KV 当前归类为“GE 强 baseline 领先”，KGE+GE 收益不成立；需 plan cache 摊销与真正减少设备工作量才有价值。

## 边界

- MoE/多塔 1M GE 按既定边界未测，不作为验收项；
- Beam GE 为单 MatMul 路径，无关系结构收益；
- 历史稳定表与完整 profiling 见 `reports/backend_contract_validation*.md`；
- 复现入口：一般用户前后对比使用 `scripts/bench_before_after_npu.py`；GE 后端契约/适配使用 `scripts/ge_backend_adapter.py`（消费 `kge_moe_runner --dump-plan` 导出的计划 JSON）。当前 `origin/main`（commit `4742a94`）**不存在** `scripts/bench_ge_backends.py`，不要使用该名字；权威复现命令与输出见 [`reports/backend_contract_validation.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/backend_contract_validation.md) 与 [`reports/before_after_user_baseline_validation.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/before_after_user_baseline_validation.md)。
