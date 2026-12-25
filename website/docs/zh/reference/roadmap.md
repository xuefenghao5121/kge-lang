---
title: "路线图"
description: "KGE-LANG 当前状态、产品化方向与明确的非目标。"
---

# 路线图

## 当前已支持

- 面向 MoE、多塔、约束 Beam 与 KV 负载的 C++ 关系规划/聚合执行 runner。
- 真实 Ascend NPU ACLNN 内核执行与全量校验。
- 关系级决策层：合并、权重共享、KV 策略、依赖调度、映射/覆盖检查。
- 多条目 LRU 计划缓存（snapshot key）与 prepared workspace。
- KV 与 MoE 的设备预绑定及 `BindingGuard`。
- 运行时参考校验、typed diagnostics、ResourcePlan/预算、ReducerContract/MappingContract。
- 单元测试与真机验证报告。

## 产品化方向

1. **稳定 C++ SDK**：抽出 `Relation/HostPlanner/AggregateExecutor/Backend` 接口、内存池/workspace、多设备/多 stream、metrics/timeline。
2. **Python binding/插件**：接入现有推理框架与模型（OneRec/HSTU 等动态推荐模型）。
3. **约束 Beam 统一路径**：将已验证的 Python/C++ Beam 实验产品化到统一关系规划/执行框架。
4. **算子覆盖**：补齐通用 op/ACLNN 覆盖、错误处理与诊断。
5. **打包与 CI**：CMake/wheel 安装包、自动化回归 sweep 与可复现基准产物。

## 规划中的能力

- 分布式 halo / paged offload（Host 设计方向，尚未实现）。
- `sum`/`max` 之外的自定义 reducer lowering/契约。
- 更灵活的异步调度与多 stream 重叠策略。

## 明确的非目标/边界

- 尚未实现 Autograd/VJP；MappingContract 仅预留双向语义。
- 同构 dense decode 不作为关系编排优势场景，回退 batching/静态图。
- KGE-LANG 不宣称设备内核加速；优化范围是 Host 编排。

## 参与贡献

- 真机实验前先跑 CPU 单元测试。
- 每次优化都使用 `--reference-check` 与全量校验。
- Host/设备指标分开记录，并同步更新中英文文档/报告。
- 验证约定见仓库 README 与 `reports/`。

## TIGA 借鉴开发计划（关系中心 Host 编排主线）

本节是下一阶段的正式开发计划。所有工作必须服务于关系中心 Host 编排框架，优先验证 Host 侧收益，不以 GE/ACLNN 后端内核或 GE 1M 大 MatMul 吞吐为验收目标。

### 已完成基础

- 关系 IR、分组、读写映射、共享权重/KV 合并；
- 显式 rewrite pass pipeline（canonicalize / fuse_same_expert）与合法性验证器；
- 后端无关 expert batch 融合进入共享 ExecutionPlan；
- snapshot PlanCache / BindingGuard / ArtifactCache；
- `IncrementalGroupCache` 基础 API；
- `BackendCostModel` 实测 prepare/launch 校准 API 与 runner 参数；
- `PlanSchedule` 的 slot/workspace/event/join 元数据与合法性校验。

### P0：优先实现

1. **增量 Snapshot 请求循环落地**
   - 将 `IncrementalGroupCache` 接入多 snapshot / 连续 decode 请求循环；
   - snapshot 变化时只重算受影响 relation/group，复用未变化 group 计划与绑定；
   - 输出 `incremental_reused_groups / replanned_groups / plan_ms_amortized`；
   - 验收：计划缓存失效后 group 复用率、plan_ms 摊销、全量 validation。

2. **事件驱动调度真正驱动 Host 执行**
   - 用 `PlanSchedule` 的 `slot_reuse / stream_order / join_events / workspace_slots` 驱动 ACLNN Host 执行；
   - 显式 event record/wait，支持 pack/H2D/launch/D2H/scatter 与 slot 复用重叠；
   - 输出 `schedule_verified / schedule_compliance / event_wait_ms`；
   - 验收：schedule 合规、workspace 复用正确、Host submit 与 sync_wait 下降。

3. **关系级内存规划与成本闭环计划搜索**
   - 增加 liveness / alias / view 分析，支持 group buffer、输入输出、KV slice、共享权重的生命周期复用与 copy elimination；
   - 枚举 shared_group_rows、KV union/tile、streams、waves、slot/workspace 计划，以实测校准成本选择计划；
   - 生成可复用 policy profile，替代固定常量；
   - 验收：copy/alloc 次数下降、Host pre-NPU 下降、计划选择可解释。

### P1：随后实现

4. **关系代数重写扩展**
   - selection / 投影下推、重复关系消除、公共子表达式消除、共享视图归一化、prefix/KV 合并；
   - 每条 rewrite 带 legality + cost guard，纳入现有 verifier。

5. **多请求 / 多塔关系批处理**
   - 跨请求/跨塔合并同权重、同 KV、同 expert 关系，关系级 batching 与共享调度。

6. **KV 关系生命周期管理**
   - 共享 KV union 引用计数、snapshot delta、inverse 映射、跨请求 prefix 共享与失效。

7. **Beam 关系裁剪编译**
   - 将 Trie/branch 约束编译为活跃 branch/行/词表关系子集，Host 裁剪后交给后端。

8. **统一关系级 Artifact 失效**
   - plan/graph/binding artifact key 统一到 relation/group fingerprint，支持细粒度部分失效与局部重建。

9. **布局 / 视图规划**
   - 在关系层显式记录 weight/KV/output layout 与对齐，统一 view/slice/reshape 规划。

### P2：工程化与可解释性

10. **Plan Diff、Pass Trace 与 Host 归因**
    - 输出 snapshot 间 plan diff、rewrite pass 轨迹、cache hit/miss、Host stage 瓶颈归因和时间线。

11. **属性测试与随机关系生成器**
    - 随机生成 MoE/共享权重/KV/多塔关系，验证 rewrite 等价、schedule 合法、ACLNN/GE plan 一致。

12. **Lowering 一致性验证器**
    - ACLNN/GE lowering 前校验 plan fingerprint、groups、reads/writes、schedule events/workspace，禁止后端篡改关系语义。

13. **离线自动调参与策略产物**
    - 用真实 stage 数据搜索 group/tile/stream/slot 参数，产出 policy profile 与回归基线。

### 统一验收口径

- 精度统一 FP32；主表使用 Cold / Steady 双口径；
- Host submit、plan_ms、cache hits、group/launch 数、copy/alloc 数与 schedule 合规作为主指标；
- E2E 与设备执行结果作为用户结果，不替代 Host 归因；
- validation 全部通过；所有未测项明确标注，不填伪造数字；
- 每个特性必须完成实现、单元测试/真机验证、性能对比，并同步中英文报告与 docmd。

### 明确非目标

- GE/ACLNN 内部 kernel、TBE、图编译器调优；
- GE 1M 大 MatMul 吞吐调优；
- 每个 relation 独立 worker/stream；
- 在 adapter 层复制关系规划或关系决策。


## 52. 当前进展与后续规划（2026-12-25）

### 已完成
- Progressive 关系层级：PrimitiveRelation / RelationGroup / RelationModuleTemplate / ModuleInstance / ScenarioPlan；
- 通用 PrimitiveInterpreter + HandlerRegistry + ModuleTemplateRegistry；
- core/adapter 分层：`cpp/kge/core/`、`cpp/kge/backends/aclnn/`、`cpp/adapters/{qwen,ai4s}/`；
- 模板定义迁出 core：`ai4s_templates.hpp`（GNO/Pair/PairTransition/Triangle/TriangleAttention/EvoformerSmallStack）、`qwen_templates.hpp`（MoE/KV/Beam）；
- OpenFold：
  - PairTransition（4 primitives）/ Triangle（18 primitives）正式模板；
  - C++/ACLNN batch+mask 执行；
  - GE adapter（Pair/Triangle）修复与验证；
  - 多蛋白 individual / grouped_by_length / padded_batch 同后端与跨后端覆盖；
  - TriangleAttention 真实模块 baseline（NPU E2E≈0.886ms，max_err=1.49e-8）；
  - TriangleAttention 16 primitives / EvoformerSmallStack 14 primitives 模板 + DAG interpreter 测试；
- ACLNN attention 原语已开始：共享 backend 封装真实 aclnnSoftmax / aclnnAdd；
- MoE/KV/Beam/GNO 既有 ACLNN/GE 场景与性能表、强/弱 baseline 区分、同后端收益/跨后端覆盖原则已归档。

### 当前未完成
- OpenFold TriangleAttention 真实 ACLNN/GE handlers（MaskedSoftmax/BatchMatMul/Reshape/Transpose/Add/LayerNorm/Linear）与 validation；
- EvoformerSmallStack 真实执行与对比；
- GNO/MoE/KV/Beam runner 迁移到共享 HandlerRegistry + PrimitiveInterpreter；
- GNO GE 覆盖、动态 topology 增量 relation plan；
- SchNetPack/PaiNN + QM9、MeshGraphNets/GraphCast、MACE/NequIP、真实 PDE 数据、TFNO/DeepONet 负对照；
- 当前运行时 FP32 `sync_wait` 异常定位/稳定终表重测。

### 未来规划（按优先级）
1. 用最小真实 attention handlers 打通 OpenFold TriangleAttention/Evoformer 验证；
2. 迁移 GNO/KV/Beam/MoE 到 ScenarioPlan + interpreter + shared handler registry（runner 只保留 plan/weights/IO）；
3. 完成 GNO GE 覆盖与动态增量 plan；
4. 新增真实 AI4S 场景（SchNet/PaiNN+QM9、MeshGraph/GraphCast、MACE/NequIP）；
5. 持续完善 CostModel/缓存/调度与同后端性能验证；
6. 所有场景更新 docmd scenarios 章节与中英文报告，未测/算子边界不伪造。
