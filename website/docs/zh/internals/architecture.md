---
title: "架构总览"
description: "KGE-LANG 的关系中心分层、渐进式执行计划、后端契约与扩展点。"
---

# 架构总览

## 1. 定位

KGE-LANG 是一个**关系中心 Host 编排框架**：把模型执行拆成可验证的 relation/primitive，通过规划、分组、重写和执行计划在 Host 侧编排，再 lower 到 ACLNN/GE 等后端执行。核心框架与具体模型 adapter 分离。

- 核心：关系表示、合法性/融合规则、模板实例化、ScenarioPlan、PrimitiveInterpreter、HandlerRegistry、后端契约。
- Adapter：OpenFold、GNO、MoE/KV/Beam 等模型/场景的模板、权重绑定、策略与 IO。
- 后端：ACLNN 与 GE；只负责算子/graph 执行，不承载模型语义。

## 2. 分层结构

```text
Scenario / Model Adapter
        ↓  ModuleTemplate / ModuleInstance / weights / IO
Relation Representation (L0 PrimitiveRelation)
        ↓  legality / grouping / rewrite
Relation Group (L1) → ModuleTemplate/Instance (L2) → ScenarioPlan (L3)
        ↓
PrimitiveInterpreter + HandlerRegistry
        ↓
Backend Contract (ACLNN / GE)
```

源码目录：

- `cpp/kge/core/`：关系 schema、模板注册、ScenarioPlan、interpreter、handler registry、decision/cost/cache 基础；
- `cpp/kge/backends/aclnn/`：共享 ACLNN backend（`Eng`/`MTensor`/`Lin` + handlers）；
- `cpp/adapters/ai4s/`：OpenFold/GNO 等 AI4S 模板、handlers、runner；
- `cpp/adapters/qwen/`：MoE/KV/Beam 模板、runner；
- `cpp/kge/core/tests/`：关系契约、模板/interpreter、handler、plan 校验测试。

## 3. 渐进式关系层级

| 层级 | 结构 | 职责 |
|---|---|---|
| L0 | `PrimitiveRelation` | 最小操作实例：op、role、weight/view、shape/layout、reads/writes、reducer、deps、contract |
| L1 | `RelationGroup` | 兼容 primitives 的合法性分组：同 op/weight/dtype/layout/reducer、无写冲突等 |
| L2 | `RelationModuleTemplate` / `RelationModuleInstance` | 场景模块模板与实例：primitive DAG、weight bindings、shapes/writes；展开为 primitive relations |
| L3 | `ScenarioPlan` | module instances → expanded primitives → groups → backend lowering contract |

原则：

- 关系是预定义契约，不能由 benchmark 脚本临时发明；
- 融合/分组必须经过规则与 verifier（同 op/权重/shape、无写冲突、padding 语义等价）；
- 模板定义位于 adapter，不放在 core；core 只提供 schema/registry/interpreter。

## 4. 执行模型

- `ModuleTemplateRegistry` 注册模板；`expand_module_instance` 将实例展开为 primitives；
- `verify_scenario_plan` 校验 primitive/group/dependency/write 合法性，失败即 fail closed；
- `PrimitiveInterpreter` 按拓扑序执行 DAG；
- `HandlerRegistry` 按 `OpKind:role` 分发 handler；`missing_for()` 在运行前检查缺失 handler；
- handlers 可注册共享 backend 实现（ACLNN）或 adapter 专用实现（GE 图构建等）；
- 执行结果带 outputs、per-primitive timing、错误信息；`e.collect()` 在 stream sync 后回收 ACLNN executor/workspace。

## 5. 当前 AI4S 场景

- **OpenFold**：PairTransition、TriangleMultiplicationOutgoing、TriangleAttention（28 primitives）、EvoformerSmallStack（21 primitives，简化 stack）；ACLNN interpreter + GE GraphBuilder adapter；真实 `features.pkl` fixture CPU-vs-NPU 校验；多蛋白 individual/grouped/padded。
- **GNO**：Host 邻居关系计划、共享 channel_mlp、ACLNN 执行；强 vectorized baseline 对照。
- OpenFold 完整 EvoformerBlock/Stack 与 AF2 pipeline 不在当前范围。

## 6. 性能验证协议

- FP32；Cold / Steady 双口径；validation 在计时外；
- steady 仅计执行与同步；权重/输入准备、graph build、cleanup、输出拷贝不计时；
- ACLNN cold 拆分 `cold_execute_ms`/`cold_sync_ms`；约 500ms 为首次 ACLNN 算子初始化，不是纯模型计算；
- 同后端验证收益（ACLNN direct vs KGE+ACLNN；GE individual vs KGE+GE；PyTorch vs KGE+PyTorch）；跨后端仅验证覆盖；
- 弱 baseline 不作为收益结论，必须使用强 baseline。

## 7. 指导原则与边界

- 不把后端性能差异当作 Host 编排收益；
- 不伪造未测场景/结果，算子边界与数据边界明确记录；
- 不在 core 中复制 adapter 规划/模板逻辑；
- 不为单个场景复制独立框架；新场景通过 templates + handlers + runner 接入；
- 性能结论按同后端、同精度、同计时边界比较；负面结果同样保留。

## 8. 源码索引

- 关系/计划：`cpp/kge/core/progressive_relation.hpp`、`progressive_executor.hpp`、`progressive_handler_registry.hpp`、`module_template_registry.hpp`
- 模板：`cpp/adapters/ai4s/ai4s_templates.hpp`、`cpp/adapters/qwen/qwen_templates.hpp`
- ACLNN backend/handlers：`cpp/kge/backends/aclnn/`、`cpp/adapters/ai4s/openfold_*`、`cpp/adapters/ai4s/openfold_evoformer_small_*`
- 测试：`cpp/kge/core/tests/`
