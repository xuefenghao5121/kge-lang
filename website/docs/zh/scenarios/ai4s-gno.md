---
title: "NeuralOperator GNO 场景"
description: "真实 NeuralOperator GNO 在 Ascend NPU 上的强基线、Cold/Steady 结果与边界。"
---

# NeuralOperator GNO 场景

## 范围

- 真实库：`neuraloperator/neuraloperator` 的 `GNOBlock`；
- 配置：`transform_type=nonlinear`、`pos_embedding_type=None`、`channel_mlp_non_linearity=F.silu`、`use_open3d_neighbor_search=False`、`use_torch_scatter_reduce=False`；
- 路径：CPU 输入 → H2D → NPU forward → sync → D2H；
- 关系映射：Host 预计算邻居关系计划（`neighbors_index/row_splits`、query 分组、共享 channel_mlp 权重绑定）；KGE C++/ACLNN 执行共享 MLP 与 Host segment sum。

## Baseline 定义

- `baseline_vectorized`：复用邻居计划 + PyTorch 向量化 gather/channel_mlp/`index_add_`；**最终强 baseline**；
- `baseline_native` / `baseline_cached_nbr`：仅用于归因，不作为收益结论（主要差距来自 neuralop 原生逐 query `segment_csr` fallback）。

## 真机结果（FP32）

### Cold / Steady

| 配置 | baseline cold / steady | KGE cold / steady | Cold 加速 | Steady 加速 | validation |
|---|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 0.657 / 0.550ms | **0.138 / 0.128ms** | **4.8×** | **4.3×** | max_err=0.0，ok |
| 512/256 hidden32 | 1.408 / 1.296ms | **0.677 / 0.438ms** | **2.1×** | **3.0×** | max_err=0.0，ok |
| 1024/512 hidden32 | 6.127 / 4.937ms | 8.812 / 4.814ms | <1× | ≈1.03× | max_err=0.0，ok |

### 动态 topology（每 snapshot 重算邻居关系计划）

- 2 snapshots：total cold 3.739ms（其中 plan 2.788ms），慢于强 baseline；动态增量 plan 尚未完成。
- 当前结论：静态 topology 收益明确；动态 topology 需要增量/缓存关系计划后再评估。

## 边界与待办

- Host segment sum 仍为 C++ Host 归约；线程并行尝试因线程开销回退，未提交退化版本；
- GNO GE 覆盖、动态 topology 增量 relation plan 尚未完成；
- FNO NPU `torch.fft.fftshift` 算子边界，未伪造结果；
- 复现：`scripts/bench_ai4s_gno_cpp.py`、`scripts/profile_ai4s_gno.py`、`scripts/bench_before_after_npu.py`。
