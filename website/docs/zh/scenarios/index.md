---
title: "场景实验追踪"
description: "按真实场景归档 KGE-LANG 的严格实验结果、强基线对照、验证口径与状态。"
---

# 场景实验追踪

本章节按真实应用场景记录严格实验，作为持续追踪入口。所有性能结论统一使用 **FP32**、**CPU Host + NPU 执行**、**Cold / Steady 双口径**，validation 在计时外，所有未测项明确标注。

## 场景状态总览

| 场景 | 状态 | 强基线 | 当前结论 | 记录 |
|---|---|---|---|---|
| NeuralOperator GNO（AI4S） | **已闭环 / 持续扩展** | native / cached-nbr / vectorized | KGE C++ 相对 vectorized baseline Cold 4.8×/2.1×，Steady 4.3×/3.0× | [GNO 场景](ai4s-gno.md) |
| OpenFold / AlphaFold 模块（AI4S） | **模块级已验证 / 完整 AF2 未跑** | PyTorch/torch_npu module | 真实 Evoformer 模块 NPU 与 CPU 校验通过；完整 pipeline 受数据库/JAX 边界限制 | [OpenFold 场景](ai4s-openfold.md) |
| MoE / 多塔（含 1M） | **已验证** | ACLNN eager / GE baseline | Host submit 加速 3.6–13×；Steady E2E 1.1–1.4×；1M 1.02–1.06× | [MoE/KV/Beam 场景](moe-kv-beam.md) |
| KV（shared/direct/max） | **已验证** | eager baseline / GE | KV Host/E2E 收益显著；KV plan cache amortized 0.198ms | [MoE/KV/Beam 场景](moe-kv-beam.md) |
| 约束 Beam | **已验证（负对照）** | eager baseline / GE | Host 基本持平；GE 单 MatMul 无结构收益 | [MoE/KV/Beam 场景](moe-kv-beam.md) |
| FNO（AI4S） | **算子边界记录** | torch_npu | FNO NPU 触发 `torch.fft.fftshift` internal assert，如实记录为算子边界 | [GNO 场景](ai4s-gno.md) |

## 统一实验口径

- 精度：输入/权重/算子/输出全部 FP32；
- 真实路径：CPU Host 编排 + NPU 执行；
- Cold：含输入 pack/H2D、执行、sync、输出 D2H；
- Steady：输入/权重/计划常驻，仍包含输出 D2H；plan_ms 单列；
- 强基线优先：不允许只对弱 fallback baseline 报加速比；
- validation 在计时外，必须记录 max_err 与 validation_ok；
- 每次实验记录 commit、配置、结果 JSON 字段和边界/失败记录。


## 强 / 弱 Baseline 标记说明

- **GNO**：同时记录 `native`（弱）、`cached_nbr`（中）、`vectorized`（强）。最终结论只使用 `vectorized` 强 baseline；弱 baseline 与强 baseline 的差距主要来自 neuralop Python 逐 query `segment_csr` fallback，不等同于 KGE Host 编排收益。详见 [GNO 场景](ai4s-gno.md)。
- **MoE / KV / Beam**：使用 ACLNN eager / GE baseline 作为强 baseline；未采用弱 fallback 数字作为结论。详见 [MoE/KV/Beam 场景](moe-kv-beam.md)。


## AI4S 关系 Schema / 契约（正式定义）

已新增 `cpp/adapters/ai4s/ai4s_relation.hpp` 与 `test_ai4s_relation.cpp`，正式定义两类 AI4S 关系契约：

### GraphNeighborRelation（GNO）
- 字段：relation id、op、weight_storage/K/N/dtype/layout、points/queries/feature_dim/batch、neighbors_index、row_splits、reducer(sum/mean)、padding_equivalent；
- 合法性：row_splits 单调、ends 与边数一致、邻居索引在合法范围、weight/reducer/layout 合法；
- 融合合法性：必须同 op、同 weight contract、同 feature_dim/reducer；不能由脚本临时按长度/分组发明。

### PairModuleRelation（OpenFold/AlphaFold）
- 字段：relation id、module(triangle_multiplicative_update/pair_transition)、weight_storage、c_z/c_hidden/nres/batch、dtype/layout、write_ids、padding_equivalent；
- 合法性：module/shape/weight/write ids 无冲突；
- 融合合法性：同 module/weight/shape；不同 nres 只有在显式 `padding_equivalent` 契约下才允许融合。

### 当前实验归类
- GNO C++/ACLNN prototype 的 neighbor plan 满足 GraphNeighborRelation 字段/索引/权重契约，但执行路径仍是 prototype；
- OpenFold `grouped_by_length_prototype` 和多蛋白脚本仍是 fixture/ablation，不是正式 KGE plan；正式 grouped 实验必须使用上述契约 + rewrite/verifier + ExecutionPlan 后重新生成；
- 单测 `test_ai4s_relation`：通过契约校验、合法融合、非法融合（weight 不匹配、不同 nres 无 padding 契约）检查。


## 渐进式关系层级重构（POP 启发，已开始）

新增 `cpp/kge/core/progressive_relation.hpp` 与 `test_progressive_relation.cpp`，正式落地 L0–L3 关系层级：

| 层级 | 结构 | 契约/职责 |
|---|---|---|
| L0 | `PrimitiveRelation` | 最小操作实例：op/weight/view/shape/reads/writes/reducer/deps/contract |
| L1 | `RelationGroup` | 兼容 primitives 的合法性分组：同 op/weight/dtype/layout/reducer、无写冲突 |
| L2 | `RelationModuleTemplate` / `RelationModuleInstance` | 场景模块模板与实例：primitive DAG + weight bindings + shapes/writes；展开为 primitives |
| L3 | `ScenarioPlan` | module instances → expanded primitives → groups → backend lowering contract |

内置模板示例：`MoEExpertMLP`、`KVUnionReduce`、`GNOBlock`、`PairModule`、`BeamLMHead`。
`expand_module_instance` 将 GNOBlock 展开为 7 条 primitive relations、PairModule 展开为 5 条；`verify_scenario_plan` 校验 dependency/group/write 合法性。
单元测试通过：GNO primitives=7、Pair primitives=5、scenario_verified=1。

说明：此前 `ai4s_relation.hpp` 中的 `GraphNeighborRelation/PairModuleRelation` 属于粗粒度 module-level 旧定义，后续逐步迁移到 progressive hierarchy；场景脚本必须引用 module template，不能临时造“关系”。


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


## 评测原则：同后端验收益，跨后端验覆盖

- **同后端对比（收益验证）**：`PyTorch/torch_npu baseline vs KGE-LANG + PyTorch/torch_npu`、`ACLNN baseline vs KGE-LANG + ACLNN`、`GE baseline vs KGE-LANG + GE`（以及 MoE/KV/Beam 的 ACLNN baseline vs KGE+ACLNN、GE baseline vs KGE+GE）。只有同一后端下、同精度/同口径的差值才用于验证渐进式关系中心编排框架的 Host 收益。
- **跨后端对比（场景覆盖）**：同一场景能在 ACLNN 与 GE 上执行、对同一 ScenarioPlan/validation 通过，说明场景覆盖范围与后端可替换性；不同后端性能不直接归因于关系编排框架，需注明实现差异、精度和边界。

后续所有场景表分成两张：同后端收益表和跨后端起场景覆盖/后端矩阵，避免把后端性能差异误读为 KGE 框架收益。
