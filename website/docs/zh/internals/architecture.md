---
title: "架构总览"
description: "理解两层关系中心架构，以及规划、决策、执行与校验如何协作。"
---

# 架构总览

KGE-LANG 采用两层 Host 编排架构，中间包含决策层与显式的正确性/校验边界。

```text
┌──────────────────────────────────────────────┐
│ 动态负载（MoE / KV / 多塔 / Beam）            │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ 关系规划层（CPU 并行）                        │
│  校验 • 分类 • 权重/KV 合并                   │
│  shape/tiling • MemPlan • 覆盖检查            │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ 决策与契约层                                  │
│  DecisionPlan / ExecutionPlan                 │
│  PlanCache • BindingGuard • CostModel         │
│  ReducerContract • MappingContract • Budget   │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ 聚合执行层                                    │
│  按组无 padding 打包                           │
│  复用 buffer/workspace • 聚合 ACLNN           │
│  sync/D2H/scatter • 可选双缓冲                │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ NPU 后端（ACLNN / aclrt）                     │
│  Matmul • Silu • Mul • IndexSelect • Reduce   │
└──────────────────────────────────────────────┘
```

## 分层职责

### 关系规划层

- 输入：一组带描述符与数据映射的独立关系。
- 工作：校验描述符、推导 shape/tiling、计算内存计划/偏移、按执行 key 分组、生成读写映射、验证覆盖。
- 约束：**worker 线程不调用 ACL、不做设备分配**。并行只发生在 Host 元数据上，避免 CANN/ATen 全局锁竞争。

### 决策与契约层

- `DecisionWorkload` / `DecisionPlan`：合并关系、识别权重共享、选择 KV 策略、按依赖调度、采集嵌套诊断。
- `ExecutionPlan`：物理分组、成员、偏移、读写映射与资源元数据。
- `PlanCache`：基于 snapshot 版本的 LRU 计划缓存。
- `BindingGuard`：基于 snapshot、指针、shape、op 与配置指纹校验预绑定。
- `ReducerContract` / `MappingContract` / `ResourcePlan`：语义安全与 fail-closed 资源检查。

### 聚合执行层

- 将同组所有行连续打包（无逐关系 padding），复用预分配输入/结果 buffer。
- 每组提交一次聚合 ACLNN 内核序列。
- 支持顺序或双缓冲异步执行并重叠。
- 按显式 write 索引回填结果行。

### NPU 后端

- 真实 Ascend ACL/ACLNN runtime（`Ascend910_9362`，CANN 9.2.0，`dav-2201`）。
- MoE MLP：`aclnnMatmul`（gate/up/down）、`aclnnSilu`、`aclnnMul`。
- KV：`aclnnIndexSelect`、`aclnnReduceSum`、`aclnnAmax`。
- Beam/多塔：带异步 buffer 的 ACLNN LM-head/投影 matmul。

## 关键设计边界

- **不要**为每条关系分配独立 worker/executor/stream 提交设备任务：会加剧 Host 锁竞争并导致扩展性反转。
- 规划层并行元数据；执行层聚合与复用设备工作。
- 同构 dense decode 回退 batching/静态图。
- 优化全部带保护：缓存/预绑定复用、参考计划比较、内存预算、reducer/mapping 契约均显式可审计。

## 设计文档

- `docs/relation_centric_orchestration.md`
- `docs/relation_execution.md`
- `reports/consolidated_results.md`
