---
title: "OpenFold / AlphaFold 真实模块场景"
description: "真实 OpenFold 模块在 Ascend NPU 上的执行、数值校验与同后端性能结果。"
---

# OpenFold / AlphaFold 真实模块场景

## 范围与实现

- 真实源码：`aqlaboratory/openfold`；测试输入来自 `tests/test_data/features.pkl`（59 residues）。
- 已验证模块：
  - `PairTransition`
  - `TriangleMultiplicationOutgoing`
  - `TriangleAttention`
  - `EvoformerSmallStack`（简化 pair-attention/MLP stack，21 primitives；不等同于完整 `EvoformerBlock/Stack`）
- 执行路径：
  - **KGE+ACLNN**：`ModuleTemplate` → `ScenarioPlan` → `PrimitiveInterpreter` + handlers → ACLNN；
  - **KGE+GE**：GE ES GraphBuilder adapter（独立 GE 图路径，不是共享 GE lowering/interpreter）；
  - 所有结果为 FP32，真机 Ascend NPU，CPU reference 校验在计时外。
- 边界：完整 AlphaFold/OpenFold 端到端推理依赖数据库、权重与 JAX/PyTorch 完整环境，不在本场景范围内。

## 验证与性能口径

- **Steady**：同进程 warmup 后多次执行的中位数/最小值，计时仅包含 `execute + stream sync`（GE 为图执行 + sync）；权重/输入准备、graph build、cleanup、输出拷贝和 validation 在计时外。
- **Cold**：fresh process 首次执行时间。ACLNN cold 已拆分 `cold_execute_ms` / `cold_sync_ms`，确认约 500ms 来自首次 ACLNN 算子初始化/加载，不是纯模型计算；multi-protein `cold_ms_sum` 受分组/进程数影响，不能当作模型计算冷启动加速。
- **同后端**：ACLNN direct baseline vs KGE+ACLNN；GE individual baseline vs KGE+GE grouped/padded。跨后端数值仅用于覆盖参考，不直接归因框架收益。

## PairTransition / TriangleMultiplicationOutgoing

真实 OpenFold 模块（N=59）、多蛋白 `[59,59,48,48,32,32]`、formal ScenarioPlan + ACLNN batch/mask 执行，全部 validation 通过（max_err≤1e-8）。当前运行时多蛋白对比（FP32，ms/iter，各 group steady 之和）：

| 模块 | 策略 | PyTorch/torch_npu baseline | KGE+PyTorch | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE |
|---|---|---:|---:|---:|---:|---:|---:|
| PairTransition | individual | 2.116 | 2.116 | 3.797 | 3.797 | 2.502 | - |
| PairTransition | grouped_by_length | 2.116 | 1.609 | 3.797 | 4.062 | 2.502 | 2.319 |
| PairTransition | padded_batch | 2.116 | **0.873** | 3.797 | **0.711** | 2.502 | **0.944** |
| TriangleMultiplicationOutgoing | individual | 4.326 | 4.326 | 9.950 | 9.950 | 2.562 | - |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326 | 2.759 | 9.950 | 7.016 | 2.562 | 1.860 |
| TriangleMultiplicationOutgoing | padded_batch | 4.326 | **1.326** | 9.950 | **4.815** | 2.562 | **1.099** |

说明：Pair/Triangle 的 GE 多蛋白 validation max_err≈1e-6；PyTorch/ACLNN/GE 为不同后端实现，性能只按同后端列比较。

## TriangleAttention

真实 OpenFold `TriangleAttention`（`c_in=16, c_hidden=4, no_heads=4`，28 primitives；模板/HandlerRegistry/ScenarioPlan/ACLNN/GE 完整接入）。单蛋白 `N=59`，FP32，`warmup=3, iters=10`：

| 路径 | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 511.69 | 8.99 | 8.44 | max_err=1.49e-8，ok |
| ACLNN direct baseline | 515.30 | 8.58 | 8.53 | max_err=1.49e-8，ok |
| GE adapter（单蛋白） | - | ~0.97–1.02 | - | max_err=5.07e-7，ok |

多蛋白 `[59,59,48,48,32,32]`，ACLNN 同后端（FP32，`warmup=2, iters=5`；`cold_ms_sum` 含各 `group` fresh-process 首次 ACLNN 初始化）：

| 路径/策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline（individual） | 6 | 43.72ms | 39.95ms | 3074.51ms | 1.49e-8，ok |
| KGE+ACLNN individual | 6 | 45.39ms | 41.73ms | 3076.97ms | 1.49e-8，ok |
| KGE+ACLNN grouped_by_length | 3 | 35.98ms | 35.90ms | 1549.22ms | 1.49e-8，ok |
| KGE+ACLNN padded_batch | 1 | **33.20ms** | **33.11ms** | **537.94ms** | 1.49e-8，ok |

GE 多蛋白同后端（`iters=5`；`cold` 为图构建后首次图执行，`graph_build` 单列）：

| 策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | graph build 合计 | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.562ms | 4.678ms | 1897.96ms | 98.15ms | 5.07e-7，ok |
| KGE+GE grouped_by_length | 3 | 2.784ms | 2.399ms | 611.78ms | 9.17ms | 5.07e-7，ok |
| KGE+GE padded_batch | 1 | **0.932ms** | **0.926ms** | **222.76ms** | **2.73ms** | 5.07e-7，ok |

## EvoformerSmallStack

真实 OpenFold `LayerNorm`/`Linear` primitives 构造的简化 21-primitive pair attention + MLP stack（非完整 EvoformerBlock）。`N=59, B=1, C=16, Ch=8`，FP32，`warmup=3, iters=10`：

| 路径 | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 503.03 | 4.47 | 4.46 | max_err=3.81e-6，ok |
| ACLNN direct baseline | 514.69 | 4.48 | 4.47 | max_err=3.81e-6，ok |
| GE adapter（单蛋白） | - | ~0.93 | - | max_err=3.81e-6，ok |

多蛋白 ACLNN 同后端（`warmup=2, iters=5`）：

| 路径/策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline（individual） | 6 | 22.36ms | 22.30ms | 3033.14ms | 3.81e-6，ok |
| KGE+ACLNN individual | 6 | 22.41ms | 22.33ms | 3038.05ms | 3.81e-6，ok |
| KGE+ACLNN grouped_by_length | 3 | 17.43ms | 16.48ms | 1514.39ms | 3.81e-6，ok |
| KGE+ACLNN padded_batch | 1 | **9.97ms** | **9.93ms** | **530.68ms** | 3.81e-6，ok |

GE 多蛋白同后端（`iters=5`）：

| 策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | graph build 合计 | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.553ms | 4.841ms | 2284.11ms | 234.03ms | 3.81e-6，ok |
| KGE+GE grouped_by_length | 3 | 2.785ms | 2.409ms | 528.80ms | 9.61ms | 3.81e-6，ok |
| KGE+GE padded_batch | 1 | **0.930ms** | **0.782ms** | **179.22ms** | **2.73ms** | 3.81e-6，ok |

## 结论与边界

- 单蛋白 dense 场景中 PrimitiveInterpreter/HandlerRegistry 开销约 0.3%，没有显著单蛋白编排收益；
- 多蛋白同后端下，ACLNN grouped/padded 相对 direct individual：TriangleAttention ≈1.21×/1.32×，EvoformerSmallStack ≈1.28×/2.24×；GE grouped/padded 相对 individual 约 2×/6×；
- 这些收益来自关系分组/批处理与减少执行组/图构建次数，不是后端算子变快；跨后端性能不可直接归因框架收益。
- EvoformerSmallStack 为简化验证模块；完整 OpenFold EvoformerBlock/Stack 与完整 AF2 pipeline 未覆盖。

## 关键文件

- 模板/计划：`cpp/adapters/ai4s/ai4s_templates.hpp`、`openfold_attention_plan.hpp`
- ACLNN handlers/runner：`openfold_handlers.hpp`、`openfold_attention_*`、`openfold_evoformer_small_*`、`kge_openfold_runner.cpp`、`kge_openfold_attention_real_runner.cpp`、`kge_evoformer_small_runner.cpp`
- GE adapter：`scripts/ge_openfold_adapter.py`、`scripts/ge_openfold_attention_adapter.py`、`scripts/ge_openfold_evoformer_small_adapter.py`
- 验证/性能脚本：`scripts/bench_ai4s_openfold_*.py`
