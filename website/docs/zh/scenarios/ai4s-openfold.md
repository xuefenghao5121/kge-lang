---
title: "OpenFold / AlphaFold 真实模块场景"
description: "真实 OpenFold Evoformer 模块在 Ascend NPU 上的 forward 实验、数值校验与完整 pipeline 边界。"
---

# OpenFold / AlphaFold 真实模块场景

## 实验对象

- 真实源码：`aqlaboratory/openfold`；
- 模块：
  - `TriangleMultiplicationOutgoing`（Evoformer triangle multiplicative update）；
  - `PairTransition`（Evoformer pair transition MLP）；
- 处理：缺失的 `attn_core_inplace_cuda` 可选 CUDA 扩展使用 stub；FP32。

## 结果

| 模块 / 配置 | 设备 | Host | E2E | validation |
|---|---|---:|---:|---|
| TriangleMultiplicationOutgoing（c_z16,c_hidden8,nres32） | CPU | 1.80ms | 1.81ms | output finite |
| TriangleMultiplicationOutgoing（c_z8,c_hidden4,nres16） | NPU | 0.640ms | 0.677ms | CPU-vs-NPU max_err=0.0，ok |
| PairTransition | CPU/NPU | 待补充 | 待补充 | 待补充 |

## 结论与边界

- 真实 OpenFold 模块 NPU forward 已跑通并通过同权重/同输入 CPU reference 对比；
- 完整 AlphaFold/OpenFold 端到端推理依赖多 TB 数据库、权重和 JAX/PyTorch 完整环境，当前不作为可复现 benchmark 执行；
- Evoformer 模块以 dense pair/attention 为主，关系中心编排空间有限，作为潜在负结果场景持续记录。

## 关键文件

- `scripts/bench_ai4s_openfold.py`
- 报告：`reports/backend_contract_validation.md` / `reports/en/backend_contract_validation.md`
