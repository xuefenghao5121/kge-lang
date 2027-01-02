---
title: "场景实验"
description: "KGE-LANG 的场景状态、统一实验口径与关系契约索引。"
---

# 场景实验

## 场景状态总览

| 场景 | 验证内容 | 当前结论 | 页面 |
|---|---|---|---|
| MoE / 多塔 / KV / Beam | ACLNN/GE 2×2、Host 编排、KV plan 单列 | 同后端收益与负结果均按口径记录；KV GE baseline 是强路径 | [MoE / KV / Beam](moe-kv-beam.md) |
| NeuralOperator GNO | 强 vectorized baseline、ACLNN、动态 topology、规模扩展 | 128/64 与 512/256 稳态收益明确；动态 topology/GE 仍待补 | [GNO](ai4s-gno.md) |
| OpenFold / AlphaFold | PairTransition、Triangle、TriangleAttention、EvoformerSmallStack；ACLNN/GE 严格 2×2 | T5 严格 OF-GE-2x2 共 28/28 通过、direct-vs-lowered NPZ 差分全 0.0（CANN 9.3.0）；ACLNN/GE 真实模块与历史多蛋白结果已归档 | [OpenFold](ai4s-openfold.md) |
| OpenFold GE 编排（OF-GE-Orch） | 4 模块 × 7 变体 × 5 轮 ABBA = 140 cells、80 differentials、140 份关系账本与三层归因 | 输出差分 80/80 全 `0.0`、同策略 steady 平价；物理分组约 2×/6× 收益不可归因 KGE；KGE auto 20/20 选 `padded_batch`、regret 接近 0（n=5 低置信）；Host prepare 单列为正（CANN 9.3.0） | [OpenFold GE 编排收益实验](openfold-ge-orchestration.md) |

## 统一实验口径

- FP32；Cold / Steady 双口径；validation 在计时外。
- steady 只计模型/图执行与同步；权重/输入准备、graph build、cleanup、输出拷贝、validation 不计时。
- Cold 是 fresh-process 首次执行；ACLNN cold 已拆分 `cold_execute_ms`/`cold_sync_ms`，约 500ms 来自首次 ACLNN 算子初始化，不是纯模型计算；多蛋白 `cold_ms_sum` 受分组/进程数影响。
- 同后端对比用于验证收益：ACLNN direct baseline vs KGE+ACLNN、GE direct（`ge_direct_baseline`，legacy adapter）vs KGE+GE lowered（`kge_ge_lowered`，ScenarioPlan→GE 共享 lowering）、PyTorch baseline vs KGE+PyTorch；T5 严格 2×2 中 GE 双路径 steady 平价、NPZ 差分全 0.0。
- 跨后端对比只用于覆盖/可替换性验证，不把后端性能差异归因于框架编排收益。
- 编排收益归因把策略收益（人工/物理分组）、编排收益（自动决策/合法性/指纹与同策略平价）与 KGE 净 Host 成本分开报告；OF-GE-Orch 使用 ABBA 配对 5 轮、报告 round median/min/max 与 n（n=5 全部标低置信），Host prepare 与 steady 分开、不相加。

## 强 / 弱 Baseline

- GNO 最终结论只使用 `vectorized` 强 baseline；`native`/`cached_nbr` 弱 baseline 仅用于归因，不作为收益结论。
- MoE / KV / Beam 使用 ACLNN eager / GE baseline 作为强 baseline。
- OpenFold 使用真实 OpenFold 模块（CPU/NPU）与同后端 GE direct/lowered 双路径 baseline；不为单蛋白 dense 场景伪造提速。
- OpenFold GE 编排（OF-GE-Orch）以 `ge_naive_individual` 为主 before 基线；`ge_manual_grouped_by_length` 为策略消融；`ge_manual_padded_batch` 是人工物理策略上限消融，**不是产品主基线**，也不能用来声称 KGE 独有编排收益。

## 关系契约

- 关系类型/字段由正式 schema 预定义（op、weight/view、shape/layout、reads/writes、reducer、依赖、mapping contract）。
- 关系分组/合并必须由模板/rewrite + legality verifier 判断（同 op/权重/shape、无写冲突、padding 语义等价），不能由脚本临时造“新关系”。
- 主要契约与实现：`cpp/adapters/ai4s/ai4s_relation.hpp`、`cpp/kge/core/progressive_relation.hpp`。
- 渐进式层级：`PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)` → `PrimitiveInterpreter` + `HandlerRegistry` → ACLNN/GE。
- OpenFold GE 编排必须区分**语义关系组**（`ScenarioPlan.groups[]`，规划单位）与**物理执行组**（`plan_batches()` 或 legacy `legacy_groups()` 推导，对应一次 GE Graph/Session/run 的 batch）；不得把语义组直接称为执行组。
- 关系账本有两种 `ledger_source` 且与路径绑定：`kge_scenario_plan`（`path=kge_ge_lowered`，`progressive_plan_verified=1`，含 plan/descriptor/lowering_map/plan_identity）与 `observational_legacy_ge`（`path=ge_direct_baseline`，`progressive_plan_verified=0`，无 primitive/semantic 明细，仅含 execution groups/members/graph nodes/source_refs）。

## 已知边界

- MoE/多塔 1M GE：按既定边界未测，不作为验收项。
- NeuralOperator FNO NPU：`torch.fft.fftshift` 算子边界。
- OpenFold 完整 AF2 pipeline：数据库/JAX/权重边界；当前只验证真实模块/fixture。
- GNO 动态 topology 增量计划与 GE 覆盖仍待补。
