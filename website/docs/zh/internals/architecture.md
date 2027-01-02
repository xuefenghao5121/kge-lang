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

- **OpenFold**：PairTransition、TriangleMultiplicationOutgoing、TriangleAttention（28 primitives）、EvoformerSmallStack（21 primitives，简化 stack）；ACLNN interpreter + 两条 GE 路径——legacy GE GraphBuilder direct baseline（`ge_direct_baseline`）与 ScenarioPlan JSON→Python GE lowering→lowered scenario adapter（`kge_ge_lowered`，支持 `--auto`）；真实 `features.pkl` fixture CPU-vs-NPU 校验；多蛋白 individual/grouped/padded。T5 严格 OF-GE-2x2（CANN 9.3.0，commit `2c3032d`）28/28 通过，direct-vs-lowered NPZ 差分全 0.0；OF-GE-Orch 五轮 ABBA（CANN 9.3.0，基线 `a4d78aee` 加 dirty 快照，run `orch-full-20270101T0632Z-a4d78ae`）为 140 cells、80 differentials、480 对 direct↔lowered NPZ 差分全 `0.0`、80/80 `structure_ok=true`、O5 终审 PASS：同策略 steady 平价，约 2×/6× 的物理分组收益人工 direct 也可获得、不可归因 KGE，Host prepare 中位数为正（约 +9 至 +77ms）。当前 plan/graph/session cache 与 H2D/run/D2H 异步 overlap（`kge_ge_cached_async`）**未实现/未验证**，固定六实例 fixture 与四个小模块不外推完整 OpenFold/AF2 E2E，不声称 KGE 专属端到端加速。
- **GNO**：Host 邻居关系计划、共享 channel_mlp、ACLNN 执行；强 vectorized baseline 对照。
- OpenFold 完整 EvoformerBlock/Stack 与 AF2 pipeline 不在当前范围。

## 6. 性能验证协议

- FP32；Cold / Steady 双口径；validation 在计时外；
- steady 仅计执行与同步；权重/输入准备、graph build、cleanup、输出拷贝不计时；
- ACLNN cold 拆分 `cold_execute_ms`/`cold_sync_ms`；约 500ms 为首次 ACLNN 算子初始化，不是纯模型计算；
- 同后端验证收益（ACLNN direct vs KGE+ACLNN；GE direct `ge_direct_baseline` vs KGE+GE lowered `kge_ge_lowered`；PyTorch vs KGE+PyTorch）；跨后端仅验证覆盖；
- GE 计时区分 steady（图执行 + sync）与一次性 prepare：`graph_construct_ms`（GraphBuilder build/reset）、`graph_build_ms`（Session + `add_graph`）、`lowering_ms`、H2D/D2H 均在 steady 外，不得记为稳态回归。**O1a 口径更正**：T5 lowered `graph_construct_ms` 约 363–397ms 的首批次含惰性 `ge.es` import，不是纯 GraphBuilder 成本（O1a 拆出 `ge_es_import_ms`）；旧 T5 individual `graph_build_ms` 窗口可能含旧 Session 销毁（O1a 拆出 `session_teardown_ms_sum`）；旧 T5 `kge_host_extra_ms` 估算在 O1a `disjoint_top_level_v2` 修正前不作为归因依据，新口径只对互不嵌套的顶层 `host_prepare_ms` 窗口求差；
- 弱 baseline 不作为收益结论，必须使用强 baseline。

## 7. 指导原则与边界

- 不把后端性能差异当作 Host 编排收益；
- 不伪造未测场景/结果，算子边界与数据边界明确记录；
- 不在 core 中复制 adapter 规划/模板逻辑；
- 不为单个场景复制独立框架；新场景通过 templates + handlers + runner 接入；
- 性能结论按同后端、同精度、同计时边界比较；负面结果同样保留。

## 8. 源码索引

- 关系/计划：`cpp/kge/core/progressive_relation.hpp`、`progressive_executor.hpp`、`progressive_handler_registry.hpp`、`module_template_registry.hpp`
- ScenarioPlan JSON / GE lowering：`cpp/kge/core/scenario_plan_json.hpp`、`cpp/adapters/ai4s/openfold_kge_planner_cli.cpp`、`scripts/kge_ge_lowering.py`、`scripts/ge_openfold_scenario_adapter.py`、`scripts/bench_ai4s_openfold_ge_2x2.py`、OF-GE-Orch 五轮配对驱动 `scripts/bench_ai4s_openfold_ge_orch.py`、KGE-bound E2E 驱动 `scripts/bench_ai4s_openfold_kge_bound_e2e.py`（GE direct baseline 为 `scripts/ge_openfold_*_adapter.py` legacy 适配器）
- 模板：`cpp/adapters/ai4s/ai4s_templates.hpp`、`cpp/adapters/qwen/qwen_templates.hpp`
- ACLNN backend/handlers：`cpp/kge/backends/aclnn/`、`cpp/adapters/ai4s/openfold_*`、`cpp/adapters/ai4s/openfold_evoformer_small_*`
- 测试：`cpp/kge/core/tests/`（含 `test_scenario_plan_json.cpp`）、`cpp/adapters/ai4s/test_openfold_kge_planner.cpp`、`scripts/test_openfold_ge_lowering.py`、`scripts/test_openfold_ge_build.py`、`scripts/test_openfold_ge_2x2_matrix.py`、OF-GE-Orch 永久测试 `scripts/test_openfold_ge_orch.py` 与账本测试 `scripts/test_of_ge_orch_ledger.py`
