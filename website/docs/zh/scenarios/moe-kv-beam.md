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


## 40. 渐进式重构后全量性能测试表（当前运行时，FP32）

已通过 commit 级 bisect 确认：`fac73f1 → 45e4ed2 → 61fc8b0 → 1141d5d → eac2b26 → 当前` 在当前运行时均复现相同 `sync_wait≈3.5ms / E2E≈4.9ms`；未修改的 PyTorch baseline 同样从历史 2.56ms 变为约 5.0ms；`simple_add` 稳定在 40.1us，说明不是渐进式重构/Host 修改导致，变慢集中在 ACLNN/PyTorch FP32 MatMul 执行路径。以下为当前运行时完整表（供追踪，历史稳定表保留作对比）。

| 场景 | baseline cold | baseline steady | KGE E2E | KGE host submit | plan_ms | launch_ms | sync_wait_ms | d2h_ms | scatter_ms | validation | progressive verified/groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| moe | 4.726 | 5.008 | 4.825 | 0.144 | 0.092 | 0.143 | 3.247 | 1.022 | 0.412 | 1024/1024 | 1/14 |
| moe_shared | 5.594 | 5.015 | 4.873 | 0.050 | 0.099 | 0.050 | 3.030 | 1.533 | 0.259 | 1024/1024 | 1/5 |
| multitower_shared | 7.193 | 5.196 | 4.878 | 0.051 | 0.094 | 0.050 | 2.831 | 1.569 | 0.427 | 1024/1024 | 1/5 |
| moe_long (1M) | 4041.548 | 2289.450 | 2245.700 | 29.177 | 67.990 | 29.177 | 358.429 | 1432.620 | 425.473 | 1048576/1048576 | 1/14 |
| multitower (1M) | 3904.601 | 2301.739 | 2316.690 | 0.798 | 67.957 | 0.798 | 366.820 | 1520.880 | 428.190 | 1047552/1048576* | 1/11 |
| beam | 20.374 | — | 21.819 | — | — | — | — | — | — | 705536/705536 | 1/1 |
| kv_identical_sum | 33.168 | — | 4.097 | — | 1.020 | 3.155 | 5.011 | 0.029 | — | 512/512 | 1/2 |
| kv_disjoint_sum | 32.738 | — | 5.702 | — | 1.351 | 6.356 | 5.018 | 0.030 | — | 512/512 | 1/2 |
| kv_identical_max | 32.760 | — | 2.131 | — | 1.032 | 2.931 | 1.302 | 0.028 | — | 512/512 | 1/2 |

\* 多塔 1M 的 512 行为 FP32 vs BF16 reference 容差边界，baseline 同样存在。
说明：beam/KV 的 baseline steady 字段本次脚本未填充（beam 输入常驻、KV baseline 输入常驻，cold 即对应其常驻口径）；所有 KGE 场景 `progressive_plan_verified=1`。


## 41. 完整 2×2 当前运行时对比表（FP32，CPU Host + NPU）

按正式 2×2 原则补齐 GE baseline 与 KGE+GE（同轮 NPU，FP32；GE/KV plan 边界单列）：

| 场景 | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE | validation / 说明 |
|---|---:|---:|---:|---:|---|
| 短 MoE | 5.008 stable / 4.726 cold | 4.825 | 10.552 | **8.817** | 1024/1024；GE baseline/GE KGE 均通过 |
| 共享权重 MoE | 5.015 / 5.594 | 4.873 | 9.340 | **4.786** | 1024/1024；GE v3 共享计划融合 |
| 共享权重多塔 | 5.196 / 7.193 | 4.878 | 9.161 | **4.821** | 1024/1024；GE v3 共享计划融合 |
| MoE 1M | 2289.450 / 4041.548 | **2245.700** | 未测 | 未测 | 1048576/1048576 |
| 多塔 1M | 2301.739 / 3904.601 | **2316.690** | 未测 | 未测 | 1047552/1048576* |
| Beam | 20.374 cold | 21.819 | 117.567 | **111.968** | 705536/705536；GE 单 MatMul，无关系结构收益 |
| KV identical sum | 33.168 cold | 4.097 | 0.838 exec | 0.950 exec（另 KV plan 1.02） | 512/512；KGE+GE plan 单列 |
| KV disjoint sum | 32.738 cold | 5.702 | 未测当前 | 未测当前 | 512/512（历史数据保留） |
| KV identical max | 32.760 cold | 2.131 | 未测当前 | 未测当前 | 512/512（历史数据保留） |

说明：
- ACLNN/GE baseline、KGE 均在当前运行时测量；历史稳定表保留对比；
- GE baseline 使用真实 GE baseline script；KGE+GE 使用 plan-driven adapter；KV 的 GE 执行与 KGE plan 分开；
- 共享/短 MoE 当前运行时 GE baseline 约 9–10.5ms；KGE+GE 4.8–8.8ms；
- GE 1M 按既定边界未测；Beam GE 仍为单 MatMul 无结构收益；
- 此前 2×2 历史稳定数值仍见前文/报告，当前表用于渐进式重构后同一运行时对照。


## 42. 补齐 2×2 未测 KV 场景与 AI4S 场景表

### KV 当前运行时补齐（FP32，GE exec 与 KGE plan 单列）
| 场景 | ACLNN baseline cold | KGE+ACLNN | GE baseline exec | KGE+GE exec | validation |
|---|---:|---:|---:|---:|---|
| KV identical sum | 33.168 | 4.097 | 0.838 | 0.950（另 plan≈1.02） | 512/512 |
| KV disjoint sum | 32.738 | 5.702 | 0.922 | 0.934（KGE plan 单列） | 512/512 |
| KV identical max | 32.760 | 2.131 | 0.860 | 0.925（KGE plan 单列） | 512/512 |

### AI4S 场景表（严格强 baseline，非弱 fallback）
| 场景 | 路径 / baseline | KGE+ACLNN | validation / 状态 |
|---|---|---:|---|
| NeuralOperator GNO 128/64 hidden16 | vectorized strong baseline cold/steady **0.657 / 0.550ms** | KGE C++ cold/steady **0.138 / 0.128ms**（4.8× / 4.3×） | max_err=0.0，ok |
| NeuralOperator GNO 512/256 hidden32 | vectorized strong baseline **1.408 / 1.296ms** | KGE C++ **0.677 / 0.438ms**（2.1× / 3.0×） | max_err=0.0，ok |
| NeuralOperator FNO NPU | torch_npu FFT path | 未接入 KGE | 算子边界：`torch.fft.fftshift` internal assert，未伪造结果 |
| OpenFold TriangleMultiplicationOutgoing fixture | CPU/NPU real module baseline：host/e2e 1.042/1.322ms | 未接入正式 primitive KGE plan | CPU-vs-NPU max_err=0.0，ok |
| OpenFold PairTransition fixture | CPU/NPU real module baseline：host/e2e 0.922/0.933ms | 未接入正式 primitive KGE plan | CPU-vs-NPU max_err=0.0，ok |
| OpenFold multi-protein [59,59,48,48,32,32] | individual 4.087ms / padded batch 1.290ms / grouped_by_length_prototype 2.650ms（triangle）；pair individual 2.105ms 最快 | 仅消融，不是正式 KGE plan | validation ok；负/边界证据 |
| MoE/Multi 1M GE | — | — | **未测**：GE 1M 大 MatMul 按既定边界不作为验收项（非遗漏） |

说明：AI4S 当前没有 GE 后端对照；GNO/OpenFold 的 KGE 路径是 ACLNN/C++ prototype；OpenFold 尚未完成正式 primitive RelationModule → ScenarioPlan 执行接入，因此不伪造 KGE grouped 结果。


## 43. 场景补齐：OpenFold 多蛋白完整表与 KV plan_ms

### OpenFold 多蛋白 variable-length 完整表（真实 fixture，NPU，FP32）
长度 `[59,59,48,48,32,32]`（6 proteins，3 length groups，max59）：

| 模块 | individual | padded_batch | grouped_by_length_prototype | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | ok |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | ok |

说明：`grouped_by_length_prototype` 仍为消融，不是正式 KGE plan；两模块最优策略不同（triangle padded batch 最优，pair individual 最优），需要 CostModel 在 formal PairModuleTemplate 实例组间选择。

### KV GE 当前运行时 plan_ms（单独列）
| 场景 | GE baseline exec | KGE+GE exec | KGE plan_ms |
|---|---:|---:|---:|
| KV identical sum | 0.838ms | 0.950ms | 1.020ms |
| KV disjoint sum | 0.922ms | 0.934ms | 1.367ms |
| KV identical max | 0.860ms | 0.925ms | 1.016ms |

### 当前仍明确标记边界的场景
- MoE 1M / 多塔 1M GE：按既定边界未测（不作为验收项，非遗漏）；
- NeuralOperator FNO NPU：真实记录 `torch.fft.fftshift` 算子边界失败；
- OpenFold 完整 AF2 pipeline：数据库/JAX/权重依赖边界，当前只做真实模块/fixture；
- OpenFold 正式 KGE primitive ScenarioPlan 执行接入：尚未完成，不伪造 grouped KGE 收益。


## 44. KV 场景：GE baseline 本身就是强路径

当前运行时 KV 对比：

| 场景 | ACLNN baseline | KGE+ACLNN | GE baseline exec | KGE+GE exec | KGE plan |
|---|---:|---:|---:|---:|---:|
| identical sum | 33.168 | 4.097 | **0.838** | 0.950 | 1.020 |
| disjoint sum | 32.738 | 5.702 | **0.922** | 0.934 | 1.367 |
| identical max | 32.760 | 2.131 | **0.860** | 0.925 | 1.016 |

结论：
- GE baseline 本身就是 batched `Gather + Reduce` 单图路径，设备执行已接近最优；KGE+GE 当前 exec 略慢/持平，且 KGE plan（1.0–1.37ms）单独存在，总账明显不如 GE baseline；
- ACLNN baseline 慢是因为 PyTorch 逐 relation 循环；不能用它对 GE baseline 判断后端优劣；
- KV 场景要体现 KGE 价值，必须同时满足：关系计划可摊销（snapshot 稳定、plan cache 命中）且 shared union 真正减少设备工作量；否则直接走 GE baseline 更优；
- 因此 KV 当前应归类为“GE 强 baseline 领先”，KGE+GE 收益不成立，不夸大。
