---
title: "MoE / KV / Beam 严格结果"
description: "FP32 双口径下的 MoE、多塔、KV、Beam 与 GE lowering 严格实验结果。"
---

# MoE / KV / Beam 严格结果

## 口径

- 全部 FP32；
- Cold：含输入 H2D；Steady：输入常驻，输出 D2H 边界对齐；
- Host submit = pack + H2D + launch；plan_ms、GE load_ms 单列；
- validation 在计时外。

## E2E 主表（FP32，ms/iter）

| 场景 | ACLNN 基线 Cold | ACLNN 基线 Steady | KGE+ACLNN Steady | KGE Host submit | GE 基线 | KGE+GE |
|---|---:|---:|---:|---:|---:|---:|
| 短 MoE | 4.070 | 2.563 | **1.804** | 0.135 | 7.694 | 7.349（1 stream）/ 6.131（2 stream） |
| 共享权重 MoE | 3.959 | 2.370 | **2.128** | 0.040 | 7.619 | **4.499**（v3） |
| 共享权重多塔 | 4.021 | 2.528 | **2.288** | 0.039 | 7.612 | **4.554**（v3） |
| MoE 1M | 4107.673 | 2224.009 | **2170.060** | — | 未测 | 未测 |
| 多塔 1M | 3718.661 | 2349.386 | **2222.020** | — | 未测 | 未测 |
| Beam | 19.888 | 19.888 | **19.907** | 0.200 | 107.854 | 113.631 |
| KV identical sum | 33.397 | 33.397 | **1.043** | — | 0.209 | 0.162 exec + 0.988 plan（摊销 0.198） |
| KV disjoint sum | 32.703 | 32.703 | **1.746** | — | 0.206 | 0.223 exec + 1.400 plan |
| KV identical max | 31.970 | 31.970 | **0.640** | — | 0.206 | 0.161 exec + 0.975 plan |

## 关键记录

- Host submit 加速：短 MoE 3.6×，共享 MoE 约 13×，共享多塔约 12.8×；
- 多塔 1M 的 512 行超 0.05 容差为 FP32 输出与 BF16 reference 的数值边界，baseline 同样存在；
- GE 1M 大 MatMul 吞吐不作为验收目标，保持“未测”；
- Rewrite/schedule/incremental cache 等 Host 编排能力详见架构与报告。
