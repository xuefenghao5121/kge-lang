---
title: "KGE-LANG"
description: "面向动态异构推理的 Ascend NPU 关系中心 Host 编排框架。"
---

# KGE-LANG

**一句话：KGE-LANG 是 NPU 前面的关系中心 Host 编排层——它把一次推理中大量动态、零散的操作整理成关系，在 CPU 上完成合并、规划和调度，再交给 ACLNN 或 GE 真正执行。**

它不替代 ACLNN/GE 后端，也不做 NPU kernel 优化；核心价值是降低 Host 侧的规划、打包、分配、提交与重复计算开销。

## 它解决什么问题（从一个 MoE 例子开始）

假设一次推理有 1024 个 token，router 把它们分给 4 个 expert：

```text
tokens:  0 1 2 3 4 5 6 7 ... 1023
route:   0 1 0 2 1 3 0 2 ...
```

朴素写法通常会在 Host 上做这些事：

- 遍历 token，按 expert 筛出索引；
- 对每个 expert/chunk 重复做 shape 计算、buffer 分配、H2D、launch、D2H；
- 共享权重被多个 chunk 重复准备；
- 每个请求重新规划；ACLNN 和 GE 两套后端各做一遍类似决策；
- 大量小操作导致 Host 调度开销、padding 和重复 launch 占比高。

KGE-LANG 的做法是：先把这些动态操作抽象成“关系”，再统一编排：

```text
             动态 workload（MoE / 多塔 / KV / Beam）
                              │
                              ▼
                    构建一批 Relation（关系）
                              │
                              ▼
          Host 关系规划与决策（CPU）
   合并同权重/同 expert 关系 · KV union/tile 决策 · 成本模型
                              │
                              ▼
                   ExecutionPlan + Schedule
       groups / reads / writes / slots / streams / workspace / events
                              │
                 ┌────────────┴────────────┐
                 ▼                         ▼
          ACLNN 后端执行              GE lowering 后执行
          （C++ runner）             （GELoweringPlan → GE Graph/Session）
                 │                         │
                 └────────────┬────────────┘
                              ▼
                    输出回填 + 全量校验
```

## 到底什么是“一条关系”？

**一条关系 = 本次动态执行中的一个操作实例：对哪一批输入行、用哪个权重/KV 视图、执行什么操作、结果写回哪些行。**

它不是图论里两个节点之间的边，也不是一个权重本身。更准确地说，它是一条“任务边”：

```text
输入行集合  ──[操作 + 权重/KV 视图]──▶  输出行集合
```

### 例子 1：MoE 的一个 expert 关系

```text
Relation {
  kind      = Dense MLP
  expert    = 0
  op        = gate → up → SiLU-mul → down
  weight    = expert0 的 gate/up/down（WeightKey.storage=1）
  rows      = [0, 3, 6, 7, ...]   // 路由到 expert0 的 token
  reads     = [0, 3, 6, 7, ...]   // 从输入张量读这些行
  writes    = [0, 3, 6, 7, ...]   // 结果写回这些行
  shape     = {K=1536, NE=2240}
}
```

含义只有一句：**“把输入里路由给 expert0 的这些 token 行，用 expert0 的 MLP 权重算一遍，再写回原位置。”**

### 例子 2：KV 的一条关系

```text
Relation {
  kind      = SparseKV
  op        = sum / max
  kv_view   = KV[0..131071, 0..63]
  indices   = [0, 8, 16, ...]     // 这次要读的 KV 行
  rows      = 256
  writes    = output_id=0
}
```

含义是：**“从同一份 KV 里读出这 256 行，做 sum/max，写回第 0 个输出行。”**

当多条关系共享同一个 expert 权重或同一组 KV 索引时，Host 决策层可以把它们合并成一个 group，一次聚合执行；这就是后面“关系中心编排”的来源。

### 代码逻辑（简化版）

```cpp
// 概念上的核心数据流（实际实现头文件见文末）
struct Relation {
  Kind kind;              // Dense / SparseKV / Beam...
  int expert;             // MoE expert / tower
  WeightKey weight;       // 共享权重 key（storage + shape + view）
  std::vector<size_t> reads;   // 输入行（token 或 KV 行）
  std::vector<size_t> writes;  // 输出写回行
  // KV: indices / reducer；Beam: branch/trie commands
};

// 1) 关系 → 决策计划（Host CPU）
DecisionPlan dp = decide(relations, options);

// 2) 决策计划 → 执行计划/调度
ExecutionPlan ep = to_execution_plan(dp, workload); // 含 rewrite/融合/校验
PlanSchedule sched = build_schedule(ep, width, elem_bytes, double_buffer, streams);

// 3) 后端执行
// ACLNN: prepared binding + 聚合 launch + 回填
// GE:    GELoweringPlan -> GE Graph/Session -> 执行
```

## 什么叫“可执行能力”？

这里的“可执行能力”不是“能画出计划图”，而是：

> **从 Relation 输入开始，经过 Host 规划/决策/lowering/binding，能够在真实 NPU 上执行，并能通过全量结果校验的端到端能力。**

一条能力只有同时满足下面四点，才算“可执行”：

1. **Host 侧能规划**：能生成合法的 DecisionPlan / ExecutionPlan / Schedule；
2. **后端能 lowering/绑定**：ACLNN 能直接提交，GE 能生成 GE 执行图；
3. **真机能执行**：在实际 Ascend NPU 上跑通；
4. **结果能校验**：输出与 reference 对比通过，且映射/预算/契约 fail-closed。

### 当前端到端可执行能力

| 能力 | Host 规划 | 真机 NPU 执行 | 说明 |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | 支持 | 支持 | ACLNN `gate → up → SiLU-mul → down`；serial/parallel/auto/decision |
| 共享权重 expert 合并 | 支持 | 支持 | 同 `WeightKey.storage` 合并；共享 MoE 4 groups → 1 group |
| 关系 rewrite / 合法性验证 | 支持 | 支持 | canonicalize / fuse_same_expert / verify，`rewrite_verified=1` |
| KV `auto/shared/tiled/direct` | 支持 | 支持 | `kge_kv_runner`；ACLNN IndexSelect + ReduceSum/ReduceMax |
| MoE/KV/Beam 后端对照 | 支持 | 支持（ACLNN/GE） | 同一 ExecutionPlan 可 lower 到 ACLNN 与 GE |
| 计划缓存 / prepared binding | 支持 | 支持 | PlanCache / ArtifactCache / BindingGuard |
| 调度/事件/workspace 计划 | 支持 | 支持（计划与校验） | slot/workspace/events/join，`schedule.verified=true` |
| 增量 group 复用 | 支持 | 校验通过 | IncrementalGroupCache 复用未变化 group |
| ResourcePlan / 内存预算 | 支持 | fail-closed | 超预算拒绝 |
| 分布式 halo / paged offload | 规划中 | 不支持 | Host 设计方向 |
| Autograd / VJP | 不支持 | 不支持 | 预留双向 MappingContract |

## 为什么采用关系中心编排？（逻辑链）

1. **场景问题**：动态推理的“哪些 token 去哪个 expert、哪些 KV 行被重复读取”每个请求都在变，写死静态 shape 不现实；而逐 token/逐关系直接调用后端又会产生大量 Host 开销。
2. **为什么不能只靠后端**：ACLNN 和 GE 只负责执行；它们不知道哪些关系共享权重、哪些 KV 可以 union、哪些 group 可以融合。把这些决策留给后端会导致两套后端各自重复实现。
3. **抽象成关系**：把“输入行 → 操作/权重/KV → 输出行”抽成 Relation，Host 才能在一个统一层面看清共享、合并、复用和调度机会。
4. **在 Host 做规划与决策**：关系合并、共享权重、KV union/tile、成本模型、内存/调度计划都在 CPU 上完成；worker 不调用 ACL，不做设备分配。
5. **聚合执行与计划复用**：同一 group 连续打包、复用 buffer/workspace、减少 launch；prepared binding / plan cache / incremental group cache 复用上次结果。
6. **后端只做 lowering/执行**：ACLNN 与 GE 消费同一份融合后计划；关系融合、重写和验证是后端无关的 Host 能力。
7. **可验证的收益**：用 Host submit、plan_ms、cache hit、group/launch 数、workspace/event 合规来衡量；E2E 作为最终结果但不是唯一指标。

## 实测速览（FP32，双口径）

| 场景 | baseline Host submit | KGE Host submit | Host 加速 | Steady E2E baseline | Steady E2E KGE | E2E 加速 |
|---|---:|---:|---:|---:|---:|---:|
| 短 MoE 1024 | 0.491 ms | **0.135 ms** | **3.6×** | 2.563 ms | **1.804 ms** | 1.42× |
| 共享权重 MoE | 0.518 ms | **0.040 ms** | **约 13.0×** | 2.370 ms | **2.128 ms** | 约 1.11× |
| 共享权重多塔 | 0.499 ms | **0.039 ms** | **约 12.8×** | 2.528 ms | **2.288 ms** | 约 1.11× |
| MoE 1M | — | — | — | 2224.009 ms | **2170.060 ms** | 1.02× |
| 多塔 1M | — | — | — | 2349.386 ms | **2222.020 ms** | 1.06× |
| KV identical sum | — | — | — | 33.397 ms | **1.043 ms** | 约 32× |

GE 侧结构收益（同一关系计划 lowering）：共享权重 MoE 7.619 → **4.525 ms**，共享多塔 7.612 → **4.554 ms**。完整表与边界见[实测结果](benchmarks/results.md)。

## 从这里开始

### 使用 KGE-LANG

1. [快速上手](getting-started.md)——编译 C++ runner 并在真机 NPU 上运行 MoE 负载。
2. [核心概念](concepts.md)——关系、Host 规划、聚合执行、决策计划、KV 策略与正确性契约。
3. [Relation Exec](guides/relation-exec.md)——使用 serial/parallel/auto/decision planner。
4. [KV Runner](guides/kv-runner.md)——通过 ACLNN 内核与 prepared binding 执行 shared/tiled/direct KV 计划。

### 理解内部实现

1. [架构总览](internals/architecture.md)——完整技术架构与指导原则。
2. [关系规划层](internals/relation-planning.md)——分片、分组与覆盖校验。
3. [关系级决策层](internals/decision-layer.md)——合并、共享权重、KV 并集、调度与契约。
4. [NPU 后端](internals/npu-backend.md)——ACLNN/GE lowering、缓存与性能口径。
5. [路线图](reference/roadmap.md)——后续关系中心 Host 开发计划。
