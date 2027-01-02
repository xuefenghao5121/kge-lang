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

## 实测速览（按实验口径分列，可溯源）

> 首页只保留少量结论；完整数据表、口径与复现命令以[实测结果](benchmarks/results.md)和已提交报告为准。下列数字均来自 `origin/main`（commit `4742a94`）中的报告与 `data/` 原始 JSON，不同实验口径分行列出，不混合成一张大表。

### A. 一般用户 before/after：PyTorch/torch_npu eager vs KGE runner

来源：[`reports/before_after_user_baseline_validation.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/before_after_user_baseline_validation.md)（验证时间 2026-12-22，真机 `Ascend910_9362`，CANN 9.2.0，PyTorch/torch_npu 2.7.1，FP32；复现脚本 `scripts/bench_before_after_npu.py`，原始结果 `data/before_after_user_baselines/`）；同表镜像于[实测结果](benchmarks/results.md)。Host 为提交/CPU 工作，E2E 含双方各自搬运与同步边界，validation 不计入计时。

| 场景 | Host before → after | Host 加速 | E2E before → after | E2E 加速 |
|---|---|---:|---|---:|
| 短 MoE 1024（4 experts，111 关系） | 0.517 → 0.413 ms | 1.25× | 2.321 → 1.232 ms | **1.88×** |
| 共享权重 MoE 1024 | 0.509 → 0.369 ms | 1.38× | 2.438 → 1.089 ms | **2.24×** |
| MoE 1M（2048 关系） | 0.550 → 200.884 ms（口径不同，见注） | 不列加速 | 1892.127 → 1747.485 ms | **1.08×** |
| KV identical sum（512×topk 256，131072×64） | 33.466 → 0.624 ms | **53.66×** | 33.581 → 1.018 ms | **32.99×** |

注：MoE 1M 的 KGE Host `200.884 ms` 是 parallel pack 路径的完整 CPU 工作（含打包/scatter），与短表的稳态 Host 提交窗口不是同一口径，不能据此宣称 Host 加速；长负载结论以 E2E 1.08× 与报告边界为准。

### B. Host submit 微基准与同后端契约验证（独立口径，勿与 A 相加）

来源：[`reports/backend_contract_validation.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/backend_contract_validation.md) §21/§24/§25（2026-12-22，同机 CANN 9.2.0，FP32，prepared 稳态）。

- **Host 入队微基准**（pack + H2D + launch 的 per-iter 窗口，不是 E2E 指标）：短 MoE 0.491 → **0.135 ms**（3.6×）、共享权重 MoE 0.518 → **0.045 ms**（11.5×）、共享权重多塔 0.499 → **0.039 ms**（12.7×）。更窄的 FP32 `launch_ms` 窗口为 0.045 → 0.040 ms（§25），不能与 submit 窗口混用，也不能与 E2E 数字相加。
- **同后端 steady E2E（§21 对齐边界）**：短 MoE 2.563 → **1.804 ms**（1.42×）、共享权重 MoE 2.370 → **2.136 ms**（1.11×）、共享权重多塔 2.528 → **2.288 ms**（1.10×）、MoE 1M 2224.009 → **2170.060 ms**（1.02×）、多塔 1M 2349.386 → **2222.020 ms**（1.06×）。KGE+GE 是另一后端口径（共享 MoE/多塔 steady 约 4.545/4.554 ms，GE direct 基线约 7.619 ms，详见报告 §18–21），**不应写成“7.619 → 4.525 ms”**。

### C. OpenFold GE 编排（OF-GE-Orch，CANN 9.3.0 真机，GE 同后端 direct vs KGE-lowered）

来源：[OpenFold GE 编排收益实验](scenarios/openfold-ge-orchestration.md) 与报告 [`reports/openfold_ge_orch_benefit.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)（[English report](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md)）。环境与证据身份：CANN 9.3.0、Ascend910、`/dev/davinci4,5`；基线 commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` 加 dirty worktree 快照，正式五轮证据 run `orch-full-20270101T0632Z-a4d78ae`。

- **140 cells、80 个 differential、480 对 direct↔lowered NPZ**，direct-vs-lowered `max_abs_diff = 0.0`，80/80 `structure_ok=true`，O5 终审 **PASS**（open blocker/major/minor = 0/0/0）。
- 同策略 lowering vs direct **steady 平价**；约 2×/6× 的 grouped/padded 下降来自执行组数减少的**物理分组策略收益**，人工 direct 策略同样可获得，**不可归因于 KGE 编排**。
- KGE Host prepare 中位数为正（约 **+9 至 +77 ms**），是真实成本而非收益；Host prepare、cold、H2D/D2H、validation 均不得与 steady 相加。
- 边界：固定六实例 fixture（lengths `59,59,48,48,32,32`）加四个小型真实模块；**不外推为完整 OpenFold/AlphaFold 端到端，不声称 KGE 专属 E2E 加速**；plan/graph/session cache 与异步 overlap 本轮未实现/未验证。
- 前置 T5 严格 OF-GE-2x2 矩阵 **28/28 通过**（CANN 9.3.0，`/dev/davinci12,13`），见 [OpenFold / AlphaFold 真实模块场景](scenarios/ai4s-openfold.md)。

## 从这里开始

### 使用 KGE-LANG

1. [快速上手](getting-started.md)——编译 C++ runner 并在真机 NPU 上运行 MoE 负载。
2. [核心概念](concepts.md)——关系、Host 规划、聚合执行、决策计划、KV 策略与正确性契约。
3. [Relation Exec](guides/relation-exec.md)——使用 serial/parallel/auto/decision planner。
4. [KV Runner](guides/kv-runner.md)——通过 ACLNN 内核与 prepared binding 执行 shared/tiled/direct KV 计划。

### 场景实验与 OpenFold GE 验证

1. [OpenFold GE 编排收益实验](scenarios/openfold-ge-orchestration.md)——OF-GE-Orch 三层归因、关系账本、140 cells/80 differentials 与 Host 计时口径（CANN 9.3.0）。
2. [OpenFold / AlphaFold 真实模块](scenarios/ai4s-openfold.md)——T5 严格 OF-GE-2x2 28/28、ACLNN/GE 历史证据与计时口径更正。
3. [场景实验总览](scenarios/index.md)——MoE/KV/Beam、GNO、OpenFold 的统一实验协议与边界。
4. 权威报告（GitHub pinned 到 commit `4742a94`）：[OF-GE-Orch 中文报告](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)、[English report](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md)、[一般用户前后对比](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/before_after_user_baseline_validation.md)、[后端契约验证](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/backend_contract_validation.md)。

### 理解内部实现

1. [架构总览](internals/architecture.md)——完整技术架构与指导原则。
2. [关系规划层](internals/relation-planning.md)——分片、分组与覆盖校验。
3. [关系级决策层](internals/decision-layer.md)——合并、共享权重、KV 并集、调度与契约。
4. [NPU 后端](internals/npu-backend.md)——ACLNN/GE lowering、缓存与性能口径。
5. [路线图](reference/roadmap.md)——后续关系中心 Host 开发计划。
