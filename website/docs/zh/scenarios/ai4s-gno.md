---
title: "NeuralOperator GNO 真实场景"
description: "真实 NeuralOperator GNO 模型在 Ascend NPU 上的强基线实验、Cold/Steady 结果、性能归因与边界。"
---

# NeuralOperator GNO 真实场景

## 实验对象

- 真实库：`neuraloperator/neuraloperator` 的 `GNOBlock`；
- 配置：`transform_type=nonlinear`、`pos_embedding_type=None`、`channel_mlp_non_linearity=F.silu`、`use_open3d_neighbor_search=False`、`use_torch_scatter_reduce=False`；
- 真实路径：CPU 输入 → H2D → NPU forward → sync → D2H；
- 关系映射：Host 预计算邻居关系计划（`neighbors_index/row_splits`、query 分组、共享 channel_mlp 权重绑定），KGE C++/ACLNN 执行共享 MLP 与 Host segment sum。

## 强 Baseline 定义

1. `baseline_native`：真实 GNOBlock，每轮 neighbor_search + neuralop 原生 `segment_csr`（Python 逐 query 循环）；
2. `baseline_cached_nbr`：复用 CPU 邻居计划 + 同 integral_transform，用于隔离“缓存邻居”收益；
3. `baseline_vectorized`：复用邻居计划 + PyTorch 向量化 gather/channel_mlp/`index_add_`，消除 Python 逐 query 循环；**最终强 baseline**。

## 严格结果（真机 NPU，FP32）

### Cold / Steady（KGE 优化后，与 vectorized baseline 同边界）

| 配置 | baseline cold / steady | KGE cold / steady | Cold 加速 | Steady 加速 | validation |
|---|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 0.657 / 0.550ms | **0.138 / 0.128ms** | **4.8×** | **4.3×** | max_err=0.0，ok |
| 512/256 hidden32 | 1.408 / 1.296ms | **0.677 / 0.438ms** | **2.1×** | **3.0×** | max_err=0.0，ok |

### 弱 Baseline 与归因（历史记录，不能作为最终收益）

- native baseline 128/64：123.68ms；512/256：485.61ms；
- cached-neighbor baseline：121.72 / 483.70ms（仅缓存邻居收益很小）；
- 阶段 profiling：`neighbor_search` 约 2.85ms，`integral_transform`（缓存邻居）约 484.99ms；
- 主要瓶颈是 neuralop 原生 `segment_csr` 的 Python 逐 query 循环/大量小算子 dispatch，而非 neighbor search 或 H2D；
- 因此早期 81×/7× 是相对弱 native baseline 的结果，**已更正**；最终结论只使用 vectorized strong baseline。

## KGE 优化历史与关键字

- v1：Host pack + ACLNN MLP + Host roundtrip，验证通过但慢于强 baseline；
- 修复 small-shape workspace=0 异步竞态（Host D2H 前显式 sync），validation 恢复一致；
- v2：设备端 ACLNN `Cat` 拼接 ones 列，消除 hidden Host roundtrip；
- 单 stream 异步提交全部 MatMul/Silu/Cat，最后只 sync 一次；
- 结果：相对 vectorized baseline Cold/Steady 全面领先。

## 当前边界与待追踪项

- Host segment sum 仍为 C++ Host 归约（线程并行尝试因线程开销回退，未提交退化版本）；
- 动态 topology（坐标/邻接变化）尚未完成增量关系计划验证；
- 更大规模与多 relation group 调度待继续测量。

## 复现命令

```bash
# 强 baseline + KGE C++ GNO 对照（NPU 容器）
python3 scripts/bench_ai4s_gno_cpp.py \
  --neuralop-source /tmp/no_deps \
  --device npu \
  --points 512 --queries 256 --channels 3 --hidden 32 \
  --warmup 1 --iters 3 --out-json /tmp/gno.json
```


## 收尾补充：动态 topology、规模与组件分解（真机 NPU，FP32）

### 动态 topology（每 snapshot 重新计算邻居关系计划）
`scripts/bench_ai4s_gno_dynamic.py`，128/64 hidden16：
- 2 snapshots：`avg_plan_ms=2.788ms`（snapshot1 0.866ms），KGE cold/steady ≈0.951/0.948ms，`avg_kge_total_cold=3.739ms`；baseline vectorized E2E≈1.015ms；
- validation max_err=7.15e-7，ok；
- 结论：动态拓扑下 Host 邻居关系计划重算成本占主导，KGE 总账慢于强 baseline；静态复用场景的收益不能外推到动态拓扑，后续需增量关系计划更新。

### 规模扩展（1024/512 hidden32）
| 路径 | cold | steady | validation |
|---|---:|---:|---|
| vectorized baseline | 6.127ms | 4.937ms | ok |
| KGE C++ | 8.812ms | **4.814ms** | max_err=0.0，ok |

- 稳态 KGE 略快（约1.03×），冷启动因 Host pack/H2D 更慢；规模增大后 Host 冷启动数据准备仍需优化。

### 组件分解（128/64，单次 KGE run）
- `device_ms≈0.90ms`（ACLNN MLP/Cat/Silu）；
- `d2h_ms≈0.015ms`；
- `reduce_ms≈0.010ms`（Host segment sum 仅约1%）；
- 结论：Host segment sum 不是瓶颈，当前主要成本是设备算子执行；动态场景额外成本是 Host 关系计划重算。


## 强 / 弱 Baseline 对比差异（必须区分）

三种 baseline 的实现边界不同，不能混用：

| Baseline | 每轮 neighbor_search | 归约实现 | 性质 |
|---|---|---|---|
| `baseline_native`（弱） | 是（NPU） | neuralop 原生 `segment_csr`：Python 逐 query `einsum` 循环 | 真实默认实现，但存在明显 Python fallback 开销 |
| `baseline_cached_nbr`（中） | 否（缓存 CPU 邻居） | 仍为 Python 逐 query `segment_csr` | 用于隔离“缓存邻居”本身的收益 |
| `baseline_vectorized`（强，最终验收） | 否（缓存 CPU 邻居） | PyTorch 向量化 gather + MLP + `index_add_` | 消除了 Python per-query 循环，作为最终强基线 |

### 同配置数值对比（真机 NPU，FP32）

| 配置 | `native` 弱 baseline | `cached_nbr` 中 baseline | `vectorized` 强 baseline | KGE C++ | 弱→强 baseline 差距 | KGE vs 强 baseline |
|---|---:|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 123.68ms | 121.72ms | **0.657ms cold / 0.550ms steady** | **0.138 / 0.128ms** | 约 **188×** | **4.8× / 4.3×** |
| 512/256 hidden32 | 485.61ms | 483.70ms | **1.408ms cold / 1.296ms steady** | **0.677 / 0.438ms** | 约 **345×** | **2.1× / 3.0×** |
| 1024/512 hidden32 | — | — | **6.127ms cold / 4.937ms steady** | **8.812 / 4.814ms** | — | Cold **0.70×（更慢）**；Steady **1.03×（收益有限）** |

### 差异结论

- `cached_nbr` 相对 `native` 只省少量 neighbor search 时间（约 1–2ms），不是主要差异；
- 弱→强 baseline 约 188–345× 的差距，主要来自 **消除 neuralop Python 逐 query `segment_csr` 循环/大量小算子 dispatch**；
- 因此：**早期相对弱 baseline 的 81×/7× 不能作为 KGE Host 编排结论；最终只采用 `baseline_vectorized` 强 baseline 的同口径结果**；
- 在 1024/512 大规模和动态 topology 场景，强 baseline 下 KGE 稳态收益收窄到约 1.03×，Cold 更慢；这是明确的适用边界，已如实归档。
