---
title: "架构总览"
description: "KGE-LANG 完整技术架构与指导原则：一套关系中心 Host 编排模型，两个后端 lowering/执行层。"
---

# 架构总览与技术指导

> 本文是 KGE-LANG 的技术架构指导文档。核心原则：**KGE-LANG 是一套关系中心 Host 前端编排框架，ACLNN 与 GE 是同一套关系计划下的两个执行后端，不是两套技术模型。**

## 1. 定位与核心目的

KGE-LANG 最初定位为 Host 前端编排框架：接收 MoE、多塔、共享权重、KV、Beam 等工作负载，在 Host CPU 上完成关系建模、关系合并、共享权重/KV 决策、执行计划与调度，再把计划低层化（lowering）到后端执行。

核心验收目标是 **关系中心 Host 编排加速**，而不是替代 ACLNN、GE 或做后端 kernel/引擎优化：

- 同一后端下对比：无 KGE baseline vs KGE+该后端；
- Host 指标：Host submit（pack/H2D/launch）、plan_ms、cache/binding 命中；
- 后端指标只作为关系计划 lowering 是否产生真实结构收益的验证；
- GE 1M 大 MatMul 吞吐不作为项目验收项。

## 2. 总体架构

```text
Workload / API 入口
(MoE、多塔、共享权重、KV、Beam)
          │
          ▼
关系表示层
- Dense/MLP relation：WeightKey / WeightStorage / shape / group
- SparseKV relation：KVKey / indices / reducer / snapshot
- Beam：branch / Trie / BackendPlan commands
          │
          ▼
统一关系决策层（Host CPU）
- DecisionPlan
- CostModel / 关系合并 / 共享权重 physical grouping
- KV union / shared / direct / tiled 决策
- ResourcePlan / MappingContract / ReducerContract / verify_plan
- PlanCache / ArtifactCache / BindingGuard
          │
          ▼
统一执行计划与调度层（Host CPU）
- ExecutionPlan：groups / reads / writes / expert
- ExecutionSchedule：slots / waves / streams / fingerprint
- Prepared Binding / 常驻 buffer / 异步 slot / multi-stream
- BackendPlan / capability / precision / budget / differential
          │
          ├──────────────────────────────┐
          ▼                              ▼
   ACLNN backend                     GE backend
   C++ runner 内置执行                GELoweringPlan v2–v5
   aclnnMatmul / Silu / Mul           GE GraphBuilder / Session
   KV Gather / Reduce                  Python adapter + fast host binding
   Beam Matmul                         KV plan/graph artifact cache
```

## 3. 一套模型，两个后端

ACLNN 和 GE 共享全部 Host 关系编排资产：

- 关系 IR：`Relation`、`DecisionWorkload`、`WeightKey`、`KVKey`；
- 决策：`DecisionPlan`、`CostModel`、共享权重合并、KV union/shared/direct/tiled、`verify_plan`；
- 计划：`ExecutionPlan` 的 groups/reads/writes；
- 调度：`ExecutionSchedule` 的 slots/waves/streams/fingerprint；
- 缓存与绑定：PlanCache、ArtifactCache、prepared binding、BindingGuard；
- 后端合同：`BackendCapabilities/Registry/BackendPlan`、fallback、precision、budget、differential。

| 维度 | KGE+ACLNN | KGE+GE |
|---|---|---|
| 共享关系模型 | 是 | 是 |
| 共享 DecisionPlan/ExecutionPlan | 是 | 是 |
| 共享 CostModel/关系决策 | 是 | 是 |
| 后端执行机制 | C++ 直接调 ACLNN kernel | GE GraphBuilder/Session 图执行 |
| 调度下沉 | prepared / resident / async slot / multi-stream | per-stream graph、schedule 元数据、部分并发 |
| 集成位置 | C++ runner 进程内 | Python GE adapter + GE runtime |
| 当前定位 | 当前场景主要执行后端 | 验证关系计划 lowering 结构收益的后端 |

## 4. 各层职责

### 4.1 关系表示层

- Dense/MLP：`WeightKey.storage`、`WeightKey.shape`、权重分组、tokens/reads/writes；
- SparseKV：`KVKey`（storage/rows/width/dtype/reducer/snapshot）、`indices`、`output_id`；
- 共享权重：同一个 `WeightKey.storage` 可被多个 relation/group 引用；
- 所有后续规划都只依赖这些关系描述符与 plan，不依赖后端具体实现。

### 4.2 关系规划与决策层

- `DecisionPlan`：合并关系、识别权重共享、选择 KV 策略、按依赖/成本分组、采集嵌套诊断；
- `CostModel`：共享分组行数/tile、KV union/shared/direct/tiled、后端成本估计；
- 关系合并：
  - 同 expert/同权重关系可合并为 group；
  - 共享权重按 `WeightKey.storage` 归并；
  - KV 相同关系 union 为一个 shared group，独立关系走 direct 或 tiled；
- `ResourcePlan` / `MappingContract` / `ReducerContract`：资源/映射/归约语义检查，fail-closed；
- `verify_plan`：验证分组、覆盖、映射与关系一致性；
- `PlanCache`：按 relations/KV/weight snapshot + config fingerprint 缓存计划；
- 约束：worker 线程只处理 Host 元数据，不调用 ACL、不做设备分配。

### 4.3 执行计划与调度层

- `ExecutionPlan`：物理 groups、members、offsets、reads/writes、资源元数据；
- `ExecutionSchedule`：slots、waves、streams、fingerprint、plan DOT/JSON；
- Prepared Binding：按 plan 一次性 pack/H2D，快照变化时通过 BindingGuard 失效；
- 常驻 per-group buffer/tensor；
- 异步 slot 与 multi-stream；
- Host 优化目标：消除每轮 Python/路由/计划开销，减少分配/拷贝/launch 次数。

### 4.4 后端合同层

- `BackendCapabilities/Registry`：能力、dtype、约束、fallback；
- `BackendPlan`：后端执行命令（group/slot/op/rows）；
- precision：性能主表统一 FP32；
- `ArtifactCache` / disk cache：plan/graph/binding 产物缓存；
- differential/reference validation：正确性检查与输出对比；
- 预算与降级失败显式可审计。

### 4.5 ACLNN 后端

- 位置：`cpp/adapters/qwen/kge_moe_runner.cpp`、`kge_kv_runner.cpp`、`kge_beam_runner.cpp`；
- MoE/Multi：按 ExecutionPlan groups 调 `aclnnMatmul`、`aclnnSilu`、`aclnnMul`，FP32 路径支持 prepared binding、常驻 buffer、2 个输出 slot（≤512MB）、全部 group 先 launch 再单次 sync；
- KV：ACLNN Gather + ReduceSum/ReduceMax，支持 plan cache 摊销与 KV plan dump；
- Beam：Host Trie/branch 命令校验 + ACLNN MatMul；
- 输出指标：plan_ms、pack_ms、h2d_ms、launch_ms、sync_wait_ms、d2h_ms、scatter_ms、e2e_ms_per_iter。

### 4.6 GE 后端

- 位置：`scripts/kge_ge_lowering.py`、`scripts/ge_backend_adapter.py`、`ge_kv_adapter.py`、`ge_beam_adapter.py`、`ge_host_tensor.py`；
- 唯一输入：KGE `ExecutionPlan/BackendPlan`；
- Lowering 演进：
  - v2：共享 weight input 去重（同 expert/groups 复用 GE 权重输入）；
  - v3：同 expert 关系 group batch 融合（共享 MoE/多塔 groups `[0,1,2,3]` → 1 个 expert batch）；
  - v4：按 ExecutionPlan schedule 拆分 per-stream lowering，多 stream 独立 graph/session/stream 并发；
  - v5：1M 行 tile 持久化 per-expert 子图实验（后端吞吐不作为验收项）；
- KV：plan-driven shared union/direct lowering + plan/graph artifact cache；
- Beam：BackendPlan commands 绑定 + 单 MatMulV2 lowering；
- host tensor：NumPy buffer + ctypes 直接 `EsCreateEsCTensor`，避免 Python list 序列化；
- 原则：GE adapter 只消费 plan，不在 adapter 内复制关系规划逻辑。

## 5. 端到端执行流程

1. 读取 workload（BF16 原始数据，执行/验证统一转 FP32）；
2. 构建 Relation/DecisionWorkload；
3. CostModel + 关系决策生成 DecisionPlan；
4. 生成 ExecutionPlan/ExecutionSchedule + BackendPlan；
5. 选择后端与实际执行路径：
   - ACLNN：prepared binding / 常驻 buffer / 异步 slot / launch；
   - GE：GELoweringPlan → graph/session → stream/event/slot；
6. 输出/回填/校验（计时外）；
7. 报告 Host 与 E2E 指标，plan/prepare/load 单列。

## 6. 正确性与安全边界

- 所有优化必须关系计划驱动、可审计、可降级；
- 参考结果校验、differential、budget、mapping/reducer 契约必须显式；
- 不伪造未测数据（例如 GE 1M 后端吞吐）；
- FP32 主口径；BF16 仅作为历史/附录；
- 多塔 1M 的少量行超过 BF16 reference 容差是数值边界，需用 FP32 reference 或显式注明；
- Host worker 不做设备调用；执行层聚合而非每关系一个 stream。

## 7. 性能验证协议

- **Cold**：包含 plan/prepare、输入 H2D、launch、sync、输出 D2H、scatter；
- **Steady**：输入/权重/绑定常驻；baseline 与 KGE 边界对齐；
- Host submit = pack + H2D + launch；plan_ms 单列；
- GE load_ms / graph build 单列；validation 在计时外；
- 计时 warmup 后 ≥5 次取 median/波动；
- 主表拆成 Host 编排收益表与后端 E2E 表，避免混淆。

当前验证结论（FP32）：

- Host enqueue 加速：短 MoE 3.6×，共享 MoE 11.5×，共享多塔 12.7×；
- 稳态 E2E 加速：短 MoE 1.42×，共享场景 1.10–1.11×；
- KGE+GE lowering 结构收益：shared MoE 7.619→4.545ms，shared 多塔 7.612→4.554ms；
- KV plan cache：repeat=5 摊销后 0.198ms。

## 8. 指导原则与边界

1. 关系规划、合并、共享、成本模型、调度计划只在统一 Host 层；
2. 后端只做 lowering/执行，不得反推或复制另一套关系决策；
3. 不把 GE 1M 后端大 MatMul 吞吐作为项目验收；
4. 继续沿 Host 编排主线：plan/decision cost、group/launch 合并、cache/binding、KV plan 摊销、Beam 活跃关系裁剪；
5. 任何后端扩展必须先通过 BackendCapabilities/BackendPlan 合同，并保持同精度对比口径；
6. 文档/报告与代码行为必须一致，变更同步中英文 docmd。

## 9. 源码索引

- 关系与决策：`cpp/adapters/qwen/relation_decision.hpp`、`relation_plan.hpp`、`execution_schedule.hpp`
- 缓存/绑定：`cpp/adapters/qwen/plan_cache.hpp`、`backend.hpp`
- 后端 runner：`kge_moe_runner.cpp`、`kge_kv_runner.cpp`、`kge_beam_runner.cpp`
- GE lowering/adapter：`scripts/kge_ge_lowering.py`、`ge_backend_adapter.py`、`ge_kv_adapter.py`、`ge_beam_adapter.py`、`ge_host_tensor.py`
- 性能脚本与报告：`scripts/bench_before_after_npu.py`、`reports/backend_contract_validation*.md`


## 25. TIGA 借鉴改造落地：关系重写管线 / 后端无关融合 / 成本校准与增量缓存基础

1. **显式关系重写 Pass Pipeline**：新增 `cpp/adapters/qwen/relation_rewrite.hpp`
   - canonicalize：按 read/write 对排序（无 member 时）；
   - fuse_same_expert：同 expert/共享权重 groups 合并（members start 偏移修正）；
   - deterministic group order + stats（groups_before/after/fused/canonicalized）。
2. **将 expert batch 融合上移到共享 ExecutionPlan**
   - `to_execution_plan` 末尾统一执行 `rewrite_execution_plan`，ACLNN 与 GE 共享融合后计划；
   - shared MoE 计划从 4 groups → **1 group**，KGE+ACLNN FP32 launch_ms 0.045→0.040ms，e2e 2.122ms，validation 1024/1024；
   - 融合后的同一 plan 交给 GE lowering：groups=1、expert_batches=1、e2e **4.499ms**、validation 1024/1024；证明关系融合是后端无关的 Host 规划结果。
3. **成本模型校准与增量缓存基础**
   - `BackendCostModel` 增加 measured prepare/launch 校准字段与 `calibrate()`，estimate 优先使用实测值；
   - `plan_cache.hpp` 现有 snapshot PlanCache/BindingGuard + 新增 `IncrementalGroupCache`（按 group 内容 fingerprint 复用未变化 group），为后续多 snapshot 请求循环提供增量复用基础。


### 25.1 成本模型校准与增量缓存 API 完成
- MoE/KV runner 增加 `--aclnn-cost-prepare-ns/--aclnn-cost-launch-ns/--ge-cost-prepare-ns/--ge-cost-launch-ns`，实测值经 `BackendCostModel::calibrate()` 参与 `estimate_backend_ns` 与后端选择，结果输出 `backend_cost_calibrated`；
- `IncrementalGroupCache` API 完成：group 内容 fingerprint 匹配复用未变 group，并输出 reused/new 统计；现有 snapshot PlanCache/BindingGuard 保持整计划命中与失效保护。


## 27. AI4S 真实场景测试：阶段 1 / 阶段 2

### 阶段 1：NeuralOperator 真实模型 forward
- 新增 `scripts/bench_ai4s_neuralop.py`，加载真实 `neuralop` 的 `GNOBlock`（neighbor search + channel MLP + segment reduce）与 `FNO`（spectral conv）；
- 真实库源码路径通过 `--neuralop-source` 注入，避免自造模型；
- CPU 真模型 forward（FP32，warmup+iters）：
  - GNO（256 points/128 queries/batch2/ch3）：host 26.00ms、e2e 26.00ms、params 9475、output finite；
  - FNO（2×1×32×32，hidden16）：host 25.38ms、e2e 25.38ms、params 22849、output finite；
- 关系机会：GNO 对应 neighbor gather + channel MLP + segment reduce，可抽象为邻居关系/共享权重/分块 reduce；FNO 是规则 dense spectral conv，关系编排空间有限（负对照）；
- 边界：NPU 执行需额外安装 neuralop 依赖并验证 torch_npu 对 neighbor/segment/FFT 算子支持；当前完成真实模型 CPU forward harness，未伪造 NPU/KGE 加速数字。

### 阶段 2：OpenFold / AlphaFold 真实模块 forward
- 新增 `scripts/bench_ai4s_openfold.py`，加载真实 OpenFold 源码模块：
  - `TriangleMultiplicationOutgoing`（Evoformer triangle multiplicative update）；
  - `PairTransition`（Evoformer pair transition MLP）；
- CPU：triangle（c_z16,c_hidden8,nres32）host 1.80ms、e2e 1.81ms、params 1008、output finite；
- 真机 NPU：triangle（c_z8,c_hidden4,nres16）host **0.612ms**、e2e **0.647ms**、output finite；
- 边界：完整 AlphaFold/OpenFold 端到端推理依赖多 TB 数据库、权重和 JAX/PyTorch 完整环境，当前仅完成真实模块 forward benchmark；模块以 dense pair/attention 为主，关系中心编排机会有限，作为潜在负结果场景记录。


### 27.1 NPU 真机执行更正（非伪造）

通过 `remote_tool.sh` 在 NPU 容器执行 `pip install --target /tmp/no_deps neuraloperator` 安装真实依赖后，使用 `PYTHONPATH=/tmp/no_deps:$PYTHONPATH` 与 `--device npu` 已实际运行 NeuralOperator：

- **GNOBlock NPU 真机**：256 points / 128 queries / batch2 / ch3，host **44.48ms**，e2e **44.53ms**，output_finite=true，checksum=988.2289；
- **FNO NPU 真机失败边界**：`torch.fft.fftshift` 在 torch_npu 触发 `isDifferentiableType INTERNAL ASSERT FAILED`，记录为 torch_npu FFT 算子边界，不伪造成功结果；
- OpenFold TriangleMultiplicationOutgoing NPU 真机（此前已测）：c_z8/c_hidden4/nres16，host **0.612ms**，e2e **0.647ms**，output_finite=true；
- 更正：此前“NPU 未测/缺依赖”不准确，remote 容器 pip 可用；现在阶段 1 已补充真实 NPU GNO 执行与 FNO 算子边界记录，阶段 2 已补充真实 NPU OpenFold 模块执行。


## 28. AI4S 真机 CPU-vs-NPU 严格数值校验

已为两个真实模型 harness 增加同权重/同输入 CPU reference 对比（FP32，tol=0.05）：

- **NeuralOperator GNOBlock (NPU)**：256 points/128 queries/batch2/ch3，host 45.47ms，e2e 45.53ms，`reference_max_abs_err=0.0001626`，`reference_validation_ok=1`，output finite；
- **OpenFold TriangleMultiplicationOutgoing (NPU)**：c_z8/c_hidden4/nres16，host 0.640ms，e2e 0.677ms，`reference_max_abs_err=0.0`，`reference_validation_ok=1`，output finite；
- FNO NPU 仍记录 `torch.fft.fftshift` 算子边界失败，不伪造结果。


## 29. 口径更正：CPU 仅作校验 oracle，性能基线必须是 CPU Host + NPU 执行

CPU-only forward 不是用户场景，仅用于同权重/同输入数值正确性对比；真实用户路径是 **Host CPU 编排 + NPU 执行**。AI4S harness 已补充真实 CPU+NPU 路径（权重常驻 NPU；每轮 CPU 输入 → H2D → NPU forward → sync → D2H）：

| 模型 | 驻留 device step | **CPU+NPU 用户 Host** | **CPU+NPU 用户 E2E** | CPU-vs-NPU max_err |
|---|---:|---:|---:|---:|
| NeuralOperator GNOBlock (NPU) | 45.29ms | **39.38ms** | **39.48ms** | 0.0，validation ok |
| OpenFold TriangleMultiplicationOutgoing (NPU) | 0.645ms | **0.543ms** | **0.631ms** | 0.0，validation ok |

说明：CPU reference 仅做数值 oracle；后续 KGE Host 编排性能必须对比真实 CPU+NPU 用户路径（Host submit + E2E），不能把 CPU-only 或 device-only step 当作端到端基线。


## 30. NeuralOperator GNO 关系计划原型（真实 CPU+NPU 对比）

新增 `scripts/bench_ai4s_gno_kge.py`：在真实 `GNOBlock` 上构建 KGE 关系计划原型：
- Host 预计算邻居关系（neighbors_index/row_splits），按 query 分 group，绑定共享 channel_mlp 权重；
- steady-state 复用关系计划（跳过每轮 neighbor_search），调用同一 neuralop integral kernel；
- baseline 为真实 GNOBlock 完整 CPU+NPU 用户路径（每轮重新 neighbor search）。

真机 NPU（256 points/128 queries/ch3/hidden32，FP32，CPU 输入→H2D→forward→sync→D2H）：
- baseline host/e2e：**40.238 / 40.320ms**；
- KGE plan host/e2e：**37.994 / 38.072ms**；
- host/e2e 加速约 **1.06×**；`reference_max_abs_err=0.0`，validation ok；
- CPU 同配置：10.305→7.862ms，约 1.31×。

结论：静态几何/邻居拓扑下，关系计划缓存带来真实 Host 收益，但当前原型仍复用 Python neuralop integral kernel，且 neighbor search 只占部分开销；后续需接入 KGE C++/ACLNN 关系执行以放大 gather/MLP/reduce 的 Host 编排收益。


## 31. NeuralOperator GNO 的 KGE C++/ACLNN 关系路径打通

新增 `cpp/adapters/ai4s/kge_gno_runner.cpp` 与 `scripts/bench_ai4s_gno_cpp.py`：
- Host 预计算邻居关系计划（neighbors_index/row_splits/edges/groups/共享权重绑定）；
- C++ 按 relation plan 在 Host 打包边特征，使用 ACLNN FP32 MatMul + Silu 执行共享 channel_mlp，再按 row_splits 做 segment sum 写回；
- 与真实 NeuralOperator GNOBlock（含每轮 neighbor_search）在同一 CPU+NPU 用户路径对比。

真机 NPU（128 points/64 queries/ch3/hidden16，FP32，edges=1276）：
- 真实 GNOBlock baseline：host **20.116ms**，e2e **20.202ms**；
- KGE C++/ACLNN relation path：steady host/e2e **0.247ms**（约 **81.5×/81.9×**）；
- 关系计划冷启动 `plan_ms=3.700ms`（含 Host neighbor search/plan），冷启动总账约 **3.95ms**（仍约 5.1×）；
- 输出校验：`reference_max_abs_err=7.15e-7`，`validation_ok=1`，双方 output finite；
- 边界：当前 prototype 在 Host 做边特征 pack/segment sum，hidden 层有 Host roundtrip，尚未把全部 gather/reduce 下沉 ACLNN；小规模 edges=1276，relation groups=1，后续需扩大规模并做全 ACLNN gather/reduce 与多 group 调度。


### 31.1 GNO KGE C++/ACLNN 规模扩展验证

扩大到 512 points / 256 queries / ch3 / hidden32 / FP32，edges=21141：
- 真实 GNOBlock NPU baseline：host **72.712ms**，e2e **72.797ms**；
- KGE C++/ACLNN relation path：host/e2e **10.200ms**（约 **7.1×**）；
- relation plan `plan_ms=5.764ms`，冷启动总账约 **15.96ms**（约 **4.6×**）；
- validation ok，max_err 低于容差；规模扩大后 Host 边特征 pack/segment sum 成为新瓶颈，进一步说明后续需把 gather/reduce 下沉 ACLNN。


## 32. GNO 性能提升归因分解（真实 NPU）

在同一配置（512 points / 256 queries / ch3 / hidden32 / batch2，FP32，edges=21141）下加入阶段 profiling：

| 阶段 | 耗时 | 占比/说明 |
|---|---:|---|
| full GNOBlock forward (NPU) | 487.54ms | 真实 baseline 主体 |
| `neighbor_search` (NPU) | 2.85ms | 仅约 0.6% |
| `integral_transform`（使用缓存邻居） | 484.99ms | 约 99.5%，主要瓶颈 |
| 输入 H2D | 0.10ms | 可忽略 |
| KGE C++/ACLNN relation path（同轮运行） | 25.81ms | 包含 Host pack/segment sum 与 ACLNN MLP |
| 关系计划 `plan_ms`（冷启动） | 4.71ms | 邻居搜索/关系计划预计算 |

注意 baseline 不同轮存在明显设备/运行时波动（另一次观测为 72.71ms），但归因比例稳定：`neighbor_search` 只占很小一部分，主要耗时在 `integral_transform` 中 neuralop 原生 `segment_csr` 的 Python 逐 query 循环（`for i in range(n_out): einsum(...)`，在 NPU 上产生大量小算子与 Host dispatch）。

因此 GNO 加速来源分解为：
1. **消除 Python per-query segment_csr 循环与 torch 小算子 dispatch**：KGE C++ 路径在 Host 用预规划关系一次性做 segment sum，而不是 256 次 Python/einsum NPU 调用——这是最大归因；
2. **关系计划缓存复用 neighbor topology**：稳定拓扑下不再每轮重新 neighbor_search（约 2.85ms/轮，占比小但仍有价值）；
3. **Host C++ 打包 + ACLNN MatMul/Silu 执行共享 channel_mlp**：减少 Python 模型调用/张量分配与框架 dispatch；
4. **仍保留的开销**：KGE C++ 路径仍有 Host edge pack/segment sum 与 hidden Host roundtrip，规模增大后成为新瓶颈（512/256 配置 KGE 25.8ms），后续下沉 gather/reduce 后可进一步降低；
5. **不是 H2D 优化主导**：输入 H2D 实测仅约 0.10ms，不是主要收益来源。


## 33. GNO 强 Baseline 数据补足（真实 NPU，CPU+NPU 同边界）

`scripts/bench_ai4s_gno_cpp.py` 增加三种 baseline：
- `baseline_native`：真实 GNOBlock 每轮 neighbor_search + neuralop 原生 `segment_csr`；
- `baseline_cached_nbr`：复用 CPU 邻居计划 + 同 integral_transform；
- `baseline_vectorized`：复用邻居计划 + PyTorch 向量化 gather/channel_mlp/`index_add_`，消除 Python 逐 query reduce 循环（最强 eager baseline）。

真机 NPU（FP32，CPU 输入→H2D→forward→sync→D2H）：
| 配置 | native host/e2e | cached-nbr host/e2e | vectorized host/e2e | KGE C++ host/e2e |
|---|---:|---:|---:|---:|
| 128/64, hidden16 | 123.68 / — | 121.72 / — | **0.467 / 1.012** | 0.182（validation 异常，不作结论） |
| 512/256, hidden32 | 485.61 / 486.49 | 483.70 / — | **0.502 / 4.923** | 11.475 / 11.475 |

结论更正：
- 512/256 配置下，强 vectorized baseline（4.923ms e2e）快于当前 KGE C++ prototype（11.475ms，约 2.3×）；KGE prototype 当前仍有 Host pack/segment sum、逐算子 sync、hidden Host roundtrip，**尚未击败强 baseline**；
- 之前 81×/7× 是相对 neuralop 原生 Python `segment_csr` 弱 baseline 的结果，不能作为 KGE Host 编排最终收益；
- 128/64 KGE C++ 输出与 cached baseline 出现 validation 偏差（max_err=1.564），已标记为待修问题，不把该点作为正向数据；
- 下一步必须将 GNO gather/segment reduce/scatter 全下沉 ACLNN/C++、消除 Host roundtrip 与逐算子同步，并以 `baseline_vectorized` 作为最终强基线重新验收。


## 34. GNO C++ 验证一致性与强 Baseline 最终对照

排查并修复 `kge_gno_runner.cpp` 小规模验证偏差：`aclnn` 小 shape 下 workspace 可能为 0，原代码仅在 ws>0 时 sync，导致 Host roundtrip/D2H 发生竞态。现在在每次 Host D2H 前显式 `aclrtSynchronizeStream`。

修复后真机 NPU（FP32，CPU+NPU 同边界）：
| 配置 | vectorized baseline host/e2e | KGE C++ host/e2e | validation max_err |
|---|---:|---:|---:|
| 128/64 hidden16 | 0.467 / **1.007ms** | 2.757 / 2.757ms | 0.0，ok |
| 512/256 hidden32 | 0.502 / **4.863ms** | 11.476 / 11.476ms | 0.0，ok |

结论：
- 修复后 KGE C++ 输出与 cached/vectorized baseline 完全一致；
- 但当前 KGE prototype 仍慢于强 vectorized baseline（128/64 约 2.7×，512/256 约 2.4×）；
- 原因：KGE C++ 仍有 Host edge pack、hidden Host roundtrip、逐层同步/多次 D2H，而不是问题在关系模型；
- 下一步必须把 GNO gather/segment reduce/scatter 与 hidden 层全部设备常驻化并下沉 ACLNN，消除 Host roundtrip，再以 vectorized baseline 验收。


## 35. GNO C++/ACLNN 优化：消除 hidden roundtrip 与逐算子同步

`kge_gno_runner.cpp` 已优化：
- hidden 层不再 Host roundtrip：使用设备端 ACLNN Cat 拼接 ones 列（保留 tensorList 生命周期）；
- 3 层 MLP 全部在单 stream 异步提交（MatMul/Silu/Cat），最后仅 sync 一次；
- 修复小 shape workspace=0 竞态，输出与 cached/vectorized baseline 严格一致；
- Host segment sum 保留（下一步继续下沉/并行化）。

真机 NPU（FP32，同一 vectorized baseline，CPU+NPU 路径）：
| 配置 | vectorized baseline E2E | 优化后 KGE C++ E2E | 相对 vectorized | validation |
|---|---:|---:|---:|---:|
| 128/64 hidden16 | 0.654ms | **0.118ms** | **5.5×** | max_err=0.0，ok |
| 512/256 hidden32 | 1.431ms | **0.438ms** | **3.3×** | max_err=0.0，ok |

结论：消除 hidden Host roundtrip 和逐算子同步后，KGE C++/ACLNN relation path 在同口径下显著快于强 vectorized PyTorch baseline，且数值完全一致；后续可继续将 Host segment sum 下沉 ACLNN 并扩大规模测试。


## 36. GNO 真机 Cold/Steady 双口径对齐

`kge_gno_runner.cpp` 新增 cold_prep：每轮重建 Host edge features + H2D；输出 `cold_e2e_ms` 与 `steady_e2e_ms`。`bench_ai4s_gno_cpp.py` 同步增加 baseline steady 口径（输入常驻 NPU，仅输出 D2H），实现严格对齐：

真机 NPU FP32（CPU+NPU 用户路径，vectorized strong baseline）：
| 配置 | baseline cold / steady | KGE cold / steady | cold 加速 | steady 加速 | validation |
|---|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 0.657 / 0.550ms | **0.138 / 0.128ms** | **4.8×** | **4.3×** | max_err=0.0，ok |
| 512/256 hidden32 | 1.408 / 1.296ms | **0.677 / 0.438ms** | **2.1×** | **3.0×** | max_err=0.0，ok |

结论：在对齐 Cold（含输入 H2D/pack）与 Steady（输入常驻、仅输出 D2H）口径后，KGE C++/ACLNN relation path 仍显著快于强 vectorized PyTorch baseline，且数值严格一致；下一步继续下沉 Host segment sum 并扩大规模和动态 topology 验证。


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


## 目录分层原则：核心框架与模型 adapter 解耦

`qwen_host_orch` 是早期 Qwen/MoE 场景的 legacy runner 目录，不应承载模型无关的关系核心。新的关系中心编排框架按模型无关层与模型 adapter 分层：

```text
cpp/kge/core/              # 模型无关核心：progressive relation IR、decision/rewrite/verifier、schedule、cache、backend contract
cpp/backends/              # ACLNN / GE lowering 与执行适配
cpp/adapters/qwen/         # Qwen MoE / 多塔 / KV / Beam 场景 adapter（从 qwen_host_orch 逐步迁移）
cpp/adapters/ai4s/         # AI4S（GNO / OpenFold 等）关系 schema 与 adapter
scripts/adapters/          # 真实场景 benchmark / workload 导出脚本
```

迁移已完成：模型无关头文件全部位于 `cpp/kge/core/`，Qwen/MoE/KV/Beam runner 位于 `cpp/adapters/qwen/`，GNO runner 位于 `cpp/adapters/ai4s/`，核心测试位于 `cpp/kge/core/tests/`；`qwen_host_orch` 目录已移除，后续新代码不得再引用该旧路径。

## 渐进式层级接入现有 planner/runner（兼容层）

新增 `cpp/kge/core/progressive_adapter.hpp`：在不破坏旧执行路径的前提下，将现有粗粒度 relation/decision 映射为 `RelationModuleInstance -> PrimitiveRelation -> ScenarioPlan`：

- MoE：每个 ExecutionPlan group 映射为 `MoEExpertMLP` 实例（5 个 primitive relations）；
- KV：DecisionPlan groups 映射为 `KVUnionReduce` 实例（Gather + SegmentReduce primitives）；
- Beam：branches 映射为 `BeamLMHead` 实例；
- GNO：runner 构造 `GNOBlock` 模板实例并展开 7 个 primitives；
- 输出 `progressive_plan_verified / progressive_primitives / progressive_groups`；
- 旧 runner 仍执行兼容路径，后续逐步切到 canonical progressive plan。


## 38. 渐进式关系层级接入后全量性能回归（FP32）

`progressive_adapter.hpp` 已接入 MoE/KV/Beam/GNO runner 并新增 primitive-level rewrite/grouping；所有场景输出 `progressive_plan_verified=1`、`progressive_rewritten_groups`、`progressive_fused_pairs`。

`bench_before_after_npu.py --scenario all --precision fp32 --warmup 1 --iters 2` 真机回归（本次 NPU 运行时状态整体偏慢，baseline 与 KGE 同轮测量）：

| 场景 | baseline steady | KGE steady | validation | progressive verified / rewritten groups |
|---|---:|---:|---|---|
| moe | 5.008ms | 4.825ms | 1024/1024 | 1 / 14 |
| moe_shared | 5.015ms | 4.873ms | 1024/1024 | 1 / 5 |
| multitower_shared | 5.196ms | 4.878ms | 1024/1024 | 1 / 5 |
| moe_long (1M) | 2289.450ms | 2245.700ms | 1048576/1048576 | 1 / 14 |
| multitower (1M) | 2301.739ms | 2316.690ms | 1047552/1048576* | 1 / 11 |
| beam | 20.374ms | 21.819ms | — | 1 / 1 |
| kv_identical_sum | 33.168ms | 4.097ms | 512/512 | 1 / 2 |
| kv_disjoint_sum | 32.738ms | 5.702ms | 512/512 | 1 / 2 |
| kv_identical_max | 32.760ms | 2.131ms | 512/512 | 1 / 2 |

* 多塔 1M 的 512 行仍为 FP32-vs-BF16 reference 容差边界；baseline 同样存在。
说明：本轮基线整体耗时高于此前记录（如短 MoE baseline 5.0ms vs 2.56ms），属于 NPU/运行时状态波动；同轮相对结果、validation 和 progressive plan 校验均有效。此前性能表仍作为历史口径保留，正式报告需在稳定环境冷启动后复测。

## 渐进式 ScenarioPlan 接到执行与 GE lowering（MoE 已打通）

`to_execution_plan` 现在以 progressive canonical plan 为源：legacy groups → `moe_scenario_from_execution` → primitive grouping rewrite → verify → `moe_execution_from_scenario` 生成 canonical ExecutionPlan，ACLNN 执行与 `--dump-plan` 输出均来自该 canonical plan。GE `ge_backend_adapter` 消费该 plan JSON 并输出 `progressive_plan_verified`（来自 plan `rewrite_verified`）；shared MoE 真机复测：progressive_plan_verified=1、canonical groups=1、ACLNN validation 1024/1024、GE validation 1024/1024。

KV/Beam runner 仍输出 progressive plan 校验字段，但 GE KV/Beam adapter 目前仍消费 legacy KV/Beam plan JSON；后续需把 progressive fingerprint 写入 KV/Beam plan artifact 并让 adapter 强校验。


## 46. KV/Beam plan artifact 接入 progressive verification

- `progressive_adapter.hpp` 新增 `scenario_fingerprint(ScenarioPlan)`；
- `kge_kv_runner --dump-kv-plan` 现在写入 `progressive_plan_verified / progressive_plan_fingerprint / progressive_primitives / progressive_groups`；`ge_kv_adapter.py` 对带 plan 的 KV 路径强制要求 `progressive_plan_verified=1` 并回传字段；真机复测：plan verified=1，GE validation 512/512；
- `kge_beam_runner --dump-backend-plan` 现在写入 `progressive_plan_verified / progressive_plan_fingerprint`；`ge_beam_adapter.py` 对带 backend plan 路径强制要求 verified=1；
- 至此 MoE/KV/Beam 的 GE lowering 入口均要求 progressive ScenarioPlan 校验，未验证/篡改 plan 会被拒绝。

## 通用 progressive primitive interpreter 抽象

新增 `cpp/kge/core/progressive_executor.hpp` 与 `test_progressive_interpreter.cpp`：

- `PrimitiveInterpreter::execute(ScenarioPlan)` 先 `verify_scenario_plan`；
- 按 PrimitiveRelation `deps` 做拓扑排序（检测缺失依赖/环，fail-closed）；
- 通过 `register_handler("op:role", handler)` 或 `register_op_handler(op, handler)` 注册后端 kernel；
- 自动按依赖收集输入 `ExecValue`、分发 primitive、存储输出；
- 缺少 handler/输出为空时 fail-closed；
- 单测：GNOBlock 7 个 primitives 全部按 DAG 执行，missing-handler 场景拒绝。

后续 ACLNN/GE backend 只需注册 op handlers；OpenFold/GNO/MoE 不再各自手写完整调度循环，而是由 ScenarioPlan + interpreter 驱动。

### Interpreter 泛化补充
- 支持 `op:role` → `op:*` wildcard → `op` fallback 的 handler 解析；
- `ExecStats` 增加 `per_primitive_ms` 计时；
- 单测覆盖 GNOBlock 7 primitives 执行、missing-handler fail-closed、wildcard handler、invalid dependency fail-closed。

## ACLNN handler 接入 progressive interpreter（PairTransition 已接入）

`kge_openfold_runner.cpp` 的 PairTransition 路径已改为构造真实 primitive DAG（LayerNorm → MatMul/Linear → ReLU → MatMul/Linear），注册 ACLNN handler 到 `PrimitiveInterpreter` 并由 interpreter 拓扑执行；A/B 真机验证：`kge_cpp_e2e=0.949ms`、`reference_max_abs_err=1.49e-8`、validation ok、`interpreter_ok=1`、`interpreter_primitives=4`。TriangleMultiplicativeUpdate 仍走原 C++/ACLNN helper 路径；下一步统一注册 handlers。

## TriangleMultiplicationUpdate 接入 progressive interpreter

`kge_openfold_runner.cpp` 的 TriangleMultiplicationOutgoing 已注册 18 个 ACLNN primitive handlers（LayerNorm_IN、a/b gating Linear/Sigmoid/Mul、Permute、batch MatMul、Permute、LayerNorm_OUT、Linear_z、Linear_g/Sigmoid、Mul），由 `PrimitiveInterpreter` 按 DAG 执行；真机 NPU 验证：`kge_cpp_e2e=2.02ms`、`reference_max_abs_err=0.0`、`validation_ok=1`、`interpreter_ok=1`、`interpreter_primitives=18`。

### Primitive schema 泛化：attrs / input_roles

`PrimitiveTemplateOp` 与 `PrimitiveRelation` 新增 `attrs`（如 `axis`、`eps`、`dims`）和 `input_roles` 显式输入绑定；`expand_module_instance` 自动传播到 primitive。这样通用 interpreter/ACLNN handler 不再只能依赖 role 或 runner 手写捕获，而可以按声明的 attrs/输入角色泛化分发（为 GNO gather/reduce 与 MoE/Beam 迁移做基础）。

当前 OpenFold PairTransition/Triangle 已统一走 `PrimitiveInterpreter` + ACLNN handlers；GNO/MoE runner 的后续迁移将使用这些 attrs/input_roles 与通用 handler registry。

## 正式 OpenFold 模板驱动 interpreter 执行

`progressive_relation.hpp` 新增正式模板 `PairTransitionTemplate`（4 primitives）与 `TriangleMultiplicativeUpdateTemplate`（18 primitives，含 attrs/deps），`kge_openfold_runner.cpp` 改为通过 `template_plan()` 从正式模板展开 ScenarioPlan 并由 `PrimitiveInterpreter` 执行（不再在 runner 内手写 primitive/group 列表）。

真机 NPU 复测：
- PairTransition：`interpreter_ok=1`、`interpreter_primitives=4`、E2E≈0.952ms、max_err=0.0、validation ok；
- TriangleMultiplicationOutgoing：`interpreter_ok=1`、`interpreter_primitives=18`、E2E≈2.047ms、max_err=0.0、validation ok。

### 共享 HandlerRegistry 抽象

新增 `cpp/kge/core/progressive_handler_registry.hpp` 与 `test_handler_registry.cpp`：后端可按 `op+role` / `op` / `op:*` 一次性注册 handler 组，`install()` 到 `PrimitiveInterpreter`，`missing_for(ScenarioPlan)` 在执行前做 capability 检查；单测验证 7 个 GNO primitives 全部可安装执行、缺失 handler 全部可报告。后续 ACLNN/GE/OpenFold/GNO/MoE 共用同一 registry，而不是各自手写 key 字符串。

OpenFold PairTransition/Triangle 已改为使用共享 `HandlerRegistry`（按 `op:role` 返回 key 注册、`missing_for` capability 检查、`install()` 到 `PrimitiveInterpreter`）。GNO/MoE/KV/Beam 仍存在 legacy 手写 ACLNN runner，尚未完成迁移到共享 registry；后续应逐个迁移，runner 只保留 ScenarioPlan/weights/输入输出加载。

## 共享 ACLNN backend 目录建立

新增 `cpp/kge/backends/aclnn/`：
- `aclnn_primitive_backend.hpp`：共享 tensor/workspace/stream 与 ACLNN 原语（MatMul/Cat/Relu/Sigmoid/Mul/Permute/LayerNorm/Linear）；
- `aclnn_handler_registry.hpp`：统一导出 `HandlerRegistry` / `PrimitiveInterpreter` / `Handler`，后端按 `op:role` 注册；
- OpenFold PairTransition/Triangle runner 已改为包含该共享 backend，不再重复包含/定义 ACLNN tensor/op plumbing。

后续 GNO/MoE/KV/Beam 迁移时将把其 ACLNN op logic 注册进该共享 registry，runner 仅保留 ScenarioPlan/weights/IO 加载。

## OpenFold handler 注册完全抽离 runner

新增 `cpp/adapters/ai4s/openfold_handlers.hpp`：`bind_openfold_pair_handlers` / `bind_openfold_triangle_handlers` 统一负责所有 `op:role` handler 注册与 ACLNN lambda 实现；`kge_openfold_runner.cpp` 只准备 context（Eng/输入/权重 Lin/输出 pool）并调用 bind 函数，不再在 runner 中写任何 handler lambda 或 key 字符串。真机 PairTransition 复测：E2E≈0.983ms、max_err=1.49e-8、validation ok、interpreter_ok=1。

## OpenFold C++/ACLNN batch + mask 支持

- 二进制 workload 增加 batch 维 B 和显式 mask `[B,N,N]`；
- `OpenFoldModuleContext` / handlers 支持 `[B,N,N,C]`、Triangle permute dims 带 batch、batched combine MatMul `[B*Ch,N,N]`；
- PairTransition/Triangle handler 应用 mask（Pair 输出 mask-mul；Triangle sigmoid gate 后 mask-mul），支持 padded/多蛋白 batch 语义；
- 真机 B=1 复测：Pair E2E≈0.969ms、max_err=1.49e-8；Triangle E2E≈2.059ms、max_err=7.45e-9，validation ok、interpreter_ok=1。


## 评测原则：同后端验收益，跨后端验覆盖

- **同后端对比（收益验证）**：`PyTorch/torch_npu baseline vs KGE-LANG + PyTorch/torch_npu`、`ACLNN baseline vs KGE-LANG + ACLNN`、`GE baseline vs KGE-LANG + GE`（以及 MoE/KV/Beam 的 ACLNN baseline vs KGE+ACLNN、GE baseline vs KGE+GE）。只有同一后端下、同精度/同口径的差值才用于验证渐进式关系中心编排框架的 Host 收益。
- **跨后端对比（场景覆盖）**：同一场景能在 ACLNN 与 GE 上执行、对同一 ScenarioPlan/validation 通过，说明场景覆盖范围与后端可替换性；不同后端性能不直接归因于关系编排框架，需注明实现差异、精度和边界。

后续所有场景表分成两张：同后端收益表和跨后端起场景覆盖/后端矩阵，避免把后端性能差异误读为 KGE 框架收益。

## 边界纠正：变长蛋白分组/策略属于 OpenFold adapter，不属于核心

`grouped_by_length` / `padded_batch` 是 OpenFold 变长蛋白模块的**场景策略**，不是 KGE 核心通用概念。已将 `build_pair_scenario_from_lengths` / `PairPlanBuildResult` 从 `cpp/kge/core/progressive_adapter.hpp` 迁到 `cpp/adapters/ai4s/openfold_planner.hpp`，CLI 也迁到 `cpp/adapters/ai4s/ai4s_pair_plan_cli.cpp`。

核心只保留通用机制：PrimitiveRelation/ModuleTemplate/Instance/ScenarioPlan、通用 rewrite/group legality（shape/padding contract）、PrimitiveInterpreter、HandlerRegistry；具体场景策略（OpenFold 按长度分组/padding、MoE expert/shared、KV union/tile 等）由各自 adapter 定义并通过通用 contract 表达。

## 模块模板注册表抽象

新增 `cpp/kge/core/module_template_registry.hpp` 与 `test_module_template_registry.cpp`：核心提供模型无关 `ModuleTemplateRegistry`（register/contains/get/types）；场景 adapter 负责注册自己的模板，planner/interpreter 按 template type 获取，核心不再通过硬编码分支认识具体场景模型。单测通过：PairTransition 模板登记/查询/未知模板 fail-closed。下一步将 `builtin_template` 中 AI4S/MoE/KV/Beam 模板迁入各自 adapter 并注册到该 registry。

## 场景 adapter 模板注册入口

新增 `cpp/adapters/ai4s/ai4s_templates.hpp` 与 `cpp/adapters/qwen/qwen_templates.hpp`，各 adapter 通过 `register_ai4s_templates` / `register_qwen_templates` 将模板登记到核心 `ModuleTemplateRegistry`；实际模板定义暂由 `builtin_template` 兼容桥接，后续再彻底移除 core 内场景分支。

## 模板定义迁移完成

`builtin_template` 已从 `cpp/kge/core/progressive_relation.hpp` 移除：
- AI4S 模板定义迁入 `cpp/adapters/ai4s/ai4s_templates.hpp`（`GNOBlock`/`PairModule`/`PairTransition`/`TriangleMultiplicativeUpdate`）；
- Qwen/MoE 模板定义迁入 `cpp/adapters/qwen/qwen_templates.hpp`（`MoEExpertMLP`/`KVUnionReduce`/`BeamLMHead`）；
- 各 runner/adapter/测试改为从对应 adapter 模板函数获取，并可通过 `ModuleTemplateRegistry` 注册；
- core 只保留通用 schema/validator/registry。

## Primitive schema 扩展：Attention ops / attrs 校验

`OpKind` 新增 `Softmax`、`MaskedSoftmax`、`Add`、`Reshape`、`Transpose`、`BatchMatMul`；`validate_primitive_relation` 增加 attrs 契约（softmax axis、masked softmax mask_fill、reshape shape、transpose dims、layernorm normalized_shape）；`can_group_primitives` 要求 attrs/input_roles 一致。单测 `test_primitive_schema_attention` 通过。

## ACLNN attention 原语开始接入：Softmax / MaskedSoftmax

共享 ACLNN backend 已加入真实 `aclnnSoftmax` 封装（及 `aclnnAdd` 供 mask/残差使用）；下一步在 attention handler 中实现 `MaskedSoftmax`（mask 与 `-1e30`/mask_fill 结合后 softmax）并接入 TriangleAttention 模板执行。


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
