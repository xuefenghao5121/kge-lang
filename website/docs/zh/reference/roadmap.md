---
title: "路线图"
description: "KGE-LANG 当前能力、规划能力、非目标与里程碑。"
---

# 路线图

## 当前已支持

- 渐进式关系层级：`PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)`；
- `PrimitiveInterpreter` + `HandlerRegistry` + `ModuleTemplateRegistry`；
- 核心与 adapter 分层：`cpp/kge/core/`、`cpp/kge/backends/aclnn/`、`cpp/adapters/{qwen,ai4s}/`；
- ACLNN/GE 后端路径、ScenarioPlan/模板校验、handler 缺失 fail-closed；
- 场景：
  - MoE / 多塔 / KV / Beam：ACLNN/GE 2×2、同后端验证、KV plan/GE baseline 边界；
  - GNO：强 vectorized baseline、ACLNN、动态 topology 实验；
  - OpenFold：PairTransition、Triangle、TriangleAttention（28 primitives）、EvoformerSmallStack（21 primitives，简化 stack）；ACLNN/GE 真实模块验证与多蛋白同后端 Cold/Steady 表；
- FP32 Cold/Steady 性能协议：warmup/iters、direct baseline、拆分 cold execute/sync、GE graph build 单列；validation 在计时外。

## 规划中的能力

1. **共享 HandlerRegistry 迁移**
   - GNO / KV / Beam / MoE runner 迁移到 `ScenarioPlan + PrimitiveInterpreter + shared HandlerRegistry`；
   - runner 只保留 plan / weights / IO；
   - 保持已有验证和性能结果不回归。
2. **GNO 补完**
   - GNO GE 覆盖；
   - 动态 topology 增量 relation plan / 计划缓存。
3. **新 AI4S 场景**
   - SchNetPack/PaiNN + QM9；
   - MeshGraphNets/GraphCast；
   - MACE/NequIP；
   - 真实 PDE 数据、TFNO/DeepONet 负对照。
4. **运行时与性能收尾**
   - 定位当前 FP32 ACLNN/PyTorch MatMul `sync_wait` 异常；
   - 重测稳定终表并同步报告/docmd。
5. **OpenFold 扩展（可选）**
   - TriangleAttentionEndingNode / TriangleMultiplicationIncoming；
   - 真实 EvoformerBlock/Stack 选定子模块（仍不追求完整 AF2 pipeline）。
6. **工程化**
   - CostModel / 缓存 / 调度完善；
   - ScenarioPlan 到 GE 的共享 lowering/interpreter；
   - 统一文档与报告口径。

## 明确的非目标/边界

- 不把 ACLNN/GE 内部算子/kernel 优化当作核心贡献；
- 不为单个模型复制独立框架；新场景通过 templates/handlers/runner 接入；
- 不伪造未测场景或跨后端收益；
- 完整 AlphaFold/OpenFold pipeline、多 TB 数据库/JAX 环境不在当前范围；
- 1M GE 大 MatMul、FNO NPU FFT 等边界明确标记未测或算子边界。

## 统一验收口径

- 每个场景：实现 + 编译 + 真机 validation + 性能记录；
- 同后端收益验证：ACLNN direct baseline vs KGE+ACLNN、GE individual vs KGE+GE、PyTorch vs KGE+PyTorch；
- 跨后端只验证覆盖/可替换性；
- 强弱 baseline 区分；FP32；Cold/Steady 双口径；validation 在计时外；
- 负结果与边界同样记录，不夸大收益。
