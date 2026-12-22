---
title: "对比与定位"
description: "KGE-LANG 相对 batching、grouped 执行、静态图引擎以及 TIGA-lang 等编译器项目的定位。"
---

# 对比与定位

KGE-LANG 的定位非常明确：聚焦**动态异构 Host 编排**，并主动排除已有更优解的边界场景。

## 执行方式对比

| 方式 | 优势 | 局限 | KGE-LANG 定位 |
|---|---|---|---|
| 同构 batching | 等 shape decode 简单、吞吐高 | 异构 shape/权重/约束低效；padding 开销 | 同构 dense decode 回退 batching/静态图 |
| 逐关系 executor/stream | 看起来并行 | CANN/ATen Host 锁竞争与提交爆炸 | 明确不采用；改为并行 Host 元数据规划 |
| Grouped/bucketed Host 执行 | 比逐关系更会打包 | 重复 shape/描述符工作；合并/共享/决策语义有限 | 关系中心规划 + 分组 + 决策在异构负载上更优 |
| 静态图引擎（如 CANN GE） | 预编译图 Host submit 极低 | 不做动态关系规划；图加载成本；shape/控制流受限 | 静态 submit 实测更低（0.430ms vs 关系 Host span ~0.56ms），但关系规划支持动态描述符与合并 |
| 编译器/JIT 项目（如 TIGA-lang） | 完整编程模型、IR、pass 与图消息传递自动微分 | 抽象与目标路径不同 | KGE-LANG 借鉴关系/规划/契约思想，聚焦 Ascend Host 编排 |

## 与 TIGA-lang 的关系

公开的 [TIGA-lang](https://walkerchi.github.io/TIGA-lang/zh) 是面向图消息传递、支持 PyTorch 的可微 JIT 编译器，具有 Python 编程模型与自动微分。KGE-LANG 从中借鉴了若干设计思路：

- 先显式表达关系/语义，再进入物理执行；
- 用 pass/流水线思维组织决策与诊断；
- 缓存/预绑定复用必须由显式不变量保护；
- 契约式正确性检查（reducer/mapping/resource）。

KGE-LANG **不是**通用自动微分 JIT 编译器：它是面向真实 Ascend ACLNN 执行的 C++ Host 编排框架，服务动态异构推理。Autograd/VJP、分布式 halo/paged offload 仍是未来/规划方向。

## 边界场景

- **Dense decode**：不宣称优势；保留 batching/静态图。
- **小负载**：规划开销可能占主导；cost model/auto 阈值回退 serial。
- **设备主导负载**：Host 收益可能被设备时间隐藏；需分别观察 Host pre-NPU 与 E2E。

## 证据

完整公平基线、消融与边界测量（含 grouped/bucketed 基线与 CANN GE 静态图基线）见[实测结果](../benchmarks/results.md)与 `reports/consolidated_results.md`。
