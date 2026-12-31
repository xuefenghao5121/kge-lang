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
- 结论：同策略 GE direct/lowered steady 平价；grouped/padded 收益来自策略分组而非 lowering 运行时；`graph_construct_ms`（lowered 约 363–397ms）、`graph_build_ms`（Session+`add_graph`，individual 约 700–721ms）、`lowering_ms`、H2D/D2H 均为 steady 外一次性/数据移动成本。
- 范围：固定 fixture lengths `59,59,48,48,32,32`、warmup=2/iters=5；A13 边界（`N=1`、`[59,8]`、全唯一长度 e2e）与任意长度泛化未覆盖。T5 对抗复验结论 SHIP（blocker=0/major=0，minor=5/nit=5，作为后续加固项）。

## 进行中 / 遗留任务

### 1. KGE-bound 链路继续收紧
- **GE 共享 lowering（T5 已完成主体）**：OpenFold ScenarioPlan JSON → `kge_ge_lowering` → GE descriptor 的共享 lowering 已落地，独立 GE direct baseline（legacy adapter `build_graph`）与 KGE+GE lowered（scenario adapter）双路径已通过严格 2×2；这里的“共享”是 OpenFold 专用 Python lowering 层，不是通用 GE 解释器。剩余为加固/收尾：M1 语义 tag/形状传播防御纵深、M3 真实子进程端到端负例测试、M4 pair/triangle adapter validation 失败退出码对齐、M5 auto 差分补 group structure 比较、N1–N5 schema/dtype/SHA/测试标签清理；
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
