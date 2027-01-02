---
title: "路线图与遗留任务"
description: "KGE-LANG 当前能力、进行中的实验、遗留任务、非目标与统一验收口径。"
---

# 路线图与遗留任务

## 当前已支持

- 渐进式关系层级：`PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)`；
- `PrimitiveInterpreter` + `HandlerRegistry` + `ModuleTemplateRegistry`；
- 核心/adapter 分层：`cpp/kge/core/`、`cpp/kge/backends/aclnn/`、`cpp/adapters/{qwen,ai4s}/`；
- ACLNN/GE 路径、ScenarioPlan/模板校验、缺失 handler fail-closed；
- 场景：
  - MoE / 多塔 / KV / Beam：ACLNN/GE 2×2、同后端口径、KV plan/GE baseline 边界；
  - GNO：强 vectorized baseline、ACLNN、动态 topology 实验；
  - OpenFold：PairTransition、Triangle、TriangleAttention（28 primitives）、EvoformerSmallStack（21 primitives，简化 stack）；ACLNN/GE 真实模块验证与多蛋白同后端 Cold/Steady 表；GE 已具备独立 direct baseline（`ge_direct_baseline`）与 ScenarioPlan→GE lowered 路径（`kge_ge_lowered`）；
  - OpenFold GE 编排（OF-GE-Orch）：ScenarioPlan 关系账本、5 轮 ABBA 配对、三层归因与边界（O3 真机实验、O4 文档与 O5 终审均已完成：O5 结论 PASS、O5-F1 后 open 0/0/0，见下）；
- FP32 Cold/Steady 性能协议：warmup/iters、direct baseline、cold execute/sync 拆分、GE graph construct/build/lowering 与 H2D/D2H 单列；validation 在计时外。

## OpenFold KGE-bound 当前实验状态（已完成）

- KGE-bound planner：调用方只传 `module + lengths`，自动构建/校验 individual、grouped、padded 三个正式 ScenarioPlan，CostModel 选择，plan cache 复用；
  - fixture `[59,59,48,48,32,32]` 自动选择 padded；
  - `[59,59,8,8,8,8]` 自动切换 grouped_by_length（非硬编码）；
  - 首次规划/校验约 0.7–1.4ms，cache hit 约 0.001ms；
- 自动规划驱动 ACLNN/GE 执行（`--auto`），形成“只传 lengths 自动选计划并执行”的链路；
- 同策略 manual baseline 对比（`--manual-strategy`）：
  - 同策略 KGE 执行与 manual 基本持平，没有独立运行时加速；
  - KGE-bound 净成本为新输入 planning/verifier（约 0.7–1.3ms），plan cache 命中约 0.001ms；
  - 当前可支持的结论是自动策略选择、合法性校验、缓存复用和去掉脚本硬编码；不是同策略性能收益；
- 动态输入/plan cache 摊销端到端表（`bench_ai4s_openfold_kge_bound_e2e.py`）已记录；
- docmd 已重构，新增 OpenFold 代码导读、KGE-bound/自动执行/同策略 baseline/e2e 表和边界说明。

## OF-GE-2x2 严格矩阵（T5，已完成）

- 在 commit `2c3032d763c8e37dba46c3368fde4cdebfcac11c`、CANN 9.3.0（inner `V100R001C13B066`，`/dev/davinci12,13`，Ascend910）上完成严格 OF-GE-2x2 矩阵，schema `of_ge_2x2_matrix_v1`：
  - 4 模块（`pair`/`triangle`/`attention`/`evoformer_small`）× 3 策略（`individual`/`grouped_by_length`/`padded_batch`）× direct/lowered = 24 个手动 cell，加 4 个 lowered auto cell，**28/28 通过、failed=0**，全部 rc=0、validation=1；
  - direct cell 标签 `ge_direct_baseline`/`progressive_plan_verified=0`/`kge_bound=0`，lowered cell 标签 `kge_ge_lowered`/`progressive_plan_verified=1`/`kge_bound=1`；
  - 12 个手动差分组合 + 4 个 auto 差分组合各比较 6 个 NPZ 实例，direct-vs-lowered `max_abs_diff=0.0`（门禁 `1e-5`），手动组结构比较全部通过；
  - 新增正式 ScenarioPlan JSON（`scenario_plan_json.hpp`）、planner `--dump-plan-json`、Python 共享 lowering（`kge_ge_lowering.py`）、lowered scenario adapter（`ge_openfold_scenario_adapter.py`）与矩阵驱动（`bench_ai4s_openfold_ge_2x2.py`），并配套 Host 永久测试。
- 结论：同策略 GE direct/lowered steady 平价；grouped/padded 收益来自策略分组而非 lowering 运行时；`graph_construct_ms`、`graph_build_ms`（Session+`add_graph`）、`lowering_ms`、H2D/D2H 均为 steady 外一次性/数据移动成本。**Host 口径更正**：T5 lowered `graph_construct_ms` 约 363–397ms 首批次含惰性 `ge.es` import（不是纯 GraphBuilder 成本），T5 lowered `graph_build_ms` 约 700–721ms 的 individual 窗口可能含旧 Session 销毁；O1a 已把它们分别剥离为 `ge_es_import_ms` 与 `session_teardown_ms_sum`，详见下方 OF-GE-Orch 一节。
- 范围：固定 fixture lengths `59,59,48,48,32,32`、warmup=2/iters=5；A13 边界（`N=1`、`[59,8]`、全唯一长度 e2e）与任意长度泛化未覆盖。T5 对抗复验结论 SHIP（blocker=0/major=0，minor=5/nit=5，作为后续加固项）。

## OF-GE-Orch（O3 真机实验 / O4 文档 / O5 终审均已完成；O5 结论 PASS，open 0/0/0）

- **状态**：O1a（账本生成 + 计时窗口修正）、O1b（ABBA 配对 driver）、O2（预 NPU 对抗审查）、O2-F1（O2 blocker/major 修复）、O3（CANN 9.3.0 真机 5 轮实验）、O4 文档（本页/配套 docmd 页面与中英文报告）均已完成；O5 终审已完成并经 O5-F1 定向复核，最终结论 **PASS**，O5-F1 后 open blocker/major/minor = **0/0/0**；MNR-01 经 O5-F1 撤回（审查引用错误），MNR-02 为非阻断后续建议。详见 [O5 终审报告](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/orca_of_ge_orch_o5_final_review.md)。
- **证据身份**：基线 commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` + 18 个 dirty worktree 条目的发布快照（`SNAPSHOT.txt` 列 17 项，差异为运行期 `fusion_result.json`，见报告 §8.4）；证据根（仓库外，只读）`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae`（140 cells、80 differentials、480 对 direct↔lowered NPZ 文件（对应 3,360 次数组级数值比较）、140 份 ledger、1,708 行 manifest；`orch.exit=0`、`matrix.exit=0`）；smoke+ 根 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae`。
- **O3 结果**：80/80 差分通过、direct-vs-lowered `max_abs_diff=0.0`；全局 CPU 参考最大观测误差 `3.814697265625e-06`（`0.05` 是门禁而非实测精度）；同策略 lowering vs direct steady 平价；KGE auto 在 20/20 auto cell 选择 `padded_batch`、round-median decision regret 接近 0，但 n=5 全部低置信、不证明稳健加速；grouped/padded 约 2×/6× 收益是物理分组策略收益，不可归因 KGE；当前不能声称端到端 KGE 加速。
- **Host 口径更正**：旧 T5 `kge_host_extra_ms`（365–415ms 估算，公式 `lowering_ms + lowered graph_construct_ms − direct graph_construct_ms`）在 O1a `disjoint_top_level_v2` 修正前不作为归因依据。新 `host_prepare_ms` 只加互不嵌套的顶层窗口（KGE：`planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`；direct：`graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`），嵌套字段不重复求和；当前 `kge_host_extra_ms` 中位数为正（约 +9 至 +77ms），Host prepare/cold/D2H/validation 与 steady 分开、不得相加。
- **页面/报告**：[OpenFold GE 编排收益实验](../scenarios/openfold-ge-orchestration.md)；[reports/openfold_ge_orch_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)、[reports/en/openfold_ge_orch_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md)。
- **阶段二**：`kge_ge_cached_async`（plan/graph/session cache 与 H2D/run/D2H 异步 overlap，本轮未实现/未验证）；Host 去重加载（拆分 `lowering_total_ms` 内部防御性重新加载/分析）；更大规模/更多长度向量/真实端到端与独立 GE CostModel 标定。

## 进行中 / 遗留任务

### 1. KGE-bound 链路继续收紧
- **GE 共享 lowering（T5 已完成主体）**：OpenFold ScenarioPlan JSON → `kge_ge_lowering` → GE descriptor 的共享 lowering 已落地，独立 GE direct baseline（legacy adapter `build_graph`）与 KGE+GE lowered（scenario adapter）双路径已通过严格 2×2；这里的“共享”是 OpenFold 专用 Python lowering 层，不是通用 GE 解释器。剩余为加固/收尾：M1 语义 tag/形状传播防御纵深、M3 真实子进程端到端负例测试、N1–N5 schema/dtype/SHA/测试标签清理。**M4 后续状态（已修复，保留 T5 历史语境）**：T5 `2c3032d` 历史快照中，M4 仅涉及 pair/triangle 共用的 `scripts/ge_openfold_adapter.py`：它在 validation 失败写出 JSON 后仍可能 rc=0；当时 attention/evoformer_small 两个 adapter 尾部已按 `validation_ok` 退出 1。后续 O2-M3/O2-F1 已在 `scripts/ge_openfold_adapter.py`、`scripts/ge_openfold_attention_adapter.py`、`scripts/ge_openfold_evoformer_small_adapter.py` 三个 direct adapter 统一 `_validation_exit()`，validation 明确失败（顶层 `validation_ok` 为 false/0）时在写出 JSON 后以 rc=1 退出，H16（`test_direct_adapter_validation_exit`）覆盖该契约。**M5 需按驱动区分**：T5 matrix 驱动（`bench_ai4s_openfold_ge_2x2.py`）的 auto 差分仍主要是 NPZ compare、未补 group-structure 比较，该 T5 M5 后续项保留，不得声称 T5 matrix auto 已补结构比较；OF-GE-Orch 驱动（`bench_ai4s_openfold_ge_orch.py`）的 manual/auto differential 均经 `build_differential_entry()` 做 group-structure 比较，正式 OF-GE-Orch 证据为 80/80 `structure_ok=true`，该 80/80 不得错挂到 T5 矩阵；
- **Pair/Triangle ACLNN direct 基线仍缺**：严格手动基线覆盖中 Pair/Triangle 尚无独立 ACLNN direct 2×2 cell；旧多蛋白表的“ACLNN baseline”是同 runner 族旧 harness 数字，不能替代该缺口，需要按 T5 矩阵同口径补齐；
- **CostModel 泛化与校准**：当前 profile 常量为 adapter 校准值；需要更多长度分布/多蛋白集合标定，输出选择置信度/fallback；
- **动态增量 relation plan**：当前 plan cache 以完整 lengths key 命中；需要部分复用、分段/增量 replan、跨会话持久 cache 与成本摊销；
- **manual baseline 全覆盖**：将同策略 manual baseline 扩展到所有策略、更多输入与双后端，单独输出 verifier/planning/cache 指标；
- **KGE-bound 端到端执行**：当前 e2e 表为 planner 序列 + warmed runner steady 组合（GE 已切到 `run_planner` + `ge_openfold_scenario_adapter.py --plan-json`）；后续可做同进程 sequence execution 与真实请求 cold/H2D 端到端。T5 矩阵 schema 已为每请求 `request_idx/cache_hit/plan_ms/load_ms/h2d_ms/exec_cold_ms/steady_median_ms/strategy/content_fingerprint` 与 `requests[]` 预留加法字段（当前未实现同进程 sequence runner）；M2 的 e2e `mapped_strategy`/`strategy_inferred` 键映射潜在问题需在全唯一长度向量上修复并补测。

### 2. 共享 HandlerRegistry 迁移
- GNO / KV / Beam / MoE runner 迁移到 `ScenarioPlan + PrimitiveInterpreter + shared HandlerRegistry`；
- runner 只保留 plan / weights / IO；保持已有验证与性能不回归。

### 3. GNO 补完
- GNO GE 覆盖；
- 动态 topology 增量 relation plan / 计划缓存。

### 4. 新 AI4S 场景
- SchNetPack/PaiNN + QM9；
- MeshGraphNets/GraphCast；
- MACE/NequIP；
- 真实 PDE 数据、TFNO/DeepONet 负对照。

### 5. 运行时与性能收尾
- 定位当前 FP32 ACLNN/PyTorch MatMul `sync_wait` 异常；
- 重测稳定终表并同步报告/docmd。

### 6. OpenFold 扩展（可选）
- TriangleAttentionEndingNode / TriangleMultiplicationIncoming；
- 真实 EvoformerBlock/Stack 选定子模块（仍不追求完整 AF2 pipeline）。

## 明确的非目标/边界

- 不把 ACLNN/GE 内部算子/kernel 优化当作核心贡献；
- 不为单个模型复制独立框架；新场景通过 templates/handlers/runner 接入；
- 不伪造未测场景或跨后端收益；
- 完整 AlphaFold/OpenFold pipeline、多 TB 数据库/JAX 环境不在当前范围；
- 1M GE 大 MatMul、FNO NPU FFT 等边界明确标记未测或算子边界。

## 统一验收口径

- 每个场景：实现 + 编译 + 真机 validation + 性能记录；
- 同策略对比分离策略收益与 KGE 编排价值；同后端 direct/auto 对比验证开销与机制价值；
- 跨后端只验证覆盖/可替换性；
- 强弱 baseline 区分；FP32；Cold/Steady 双口径；validation 在计时外；
- 负结果与边界同样记录，不夸大收益。
