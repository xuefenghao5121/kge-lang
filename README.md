# kge-lang：关系中心 Host 编排

KGE-LANG 是一个**渐进式、面向关系中心的 Host 编排框架**：把模型执行表达为可校验的 relation/primitive，通过模板、ScenarioPlan、合法性校验、规划/缓存与 HandlerRegistry 编排，再 lower 到 ACLNN/GE 执行。

目标不是把后端内部算子/kernel 变快，而是让 **必须依赖 KGE 的关系编排策略**（自动规划、合法性验证、复用、调度、跨后端计划）可表达、可验证、可复现。通用 grouped/padded 只是策略 baseline，不作为框架收益。

## 当前能力

- 渐进式关系层级：`PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)`；
- `PrimitiveInterpreter` + `HandlerRegistry` + `ModuleTemplateRegistry`；
- 核心与 adapter 分离：
  - `cpp/kge/core/`：关系 schema、规划、模板注册、interpreter、handler registry、缓存/成本基础；
  - `cpp/kge/backends/aclnn/`：共享 ACLNN backend；
  - `cpp/adapters/ai4s/`：OpenFold/GNO 等 AI4S；
  - `cpp/adapters/qwen/`：MoE/KV/Beam；
- ACLNN/GE 执行路径、ScenarioPlan/模板校验、缺失 handler fail-closed；
- FP32 Cold/Steady 性能协议：warmup/iters、direct baseline、cold execute/sync 拆分、GE graph build 单列、validation 在计时外。

## 当前进展（OpenFold KGE-bound）

已完成：

- 真实 OpenFold 模块 ACLNN/GE 验证：
  - `PairTransition`、`TriangleMultiplicationOutgoing`；
  - `TriangleAttention`（28 primitives）；
  - `EvoformerSmallStack`（21 primitives，简化 stack，非完整 EvoformerBlock）；
- `features.pkl` fixture 真机 validation，`max_err` 在 1e-8–1e-6 量级；
- KGE-bound 自动策略规划器（`openfold_kge_planner.hpp`）：
  - 只传 `module + lengths`，自动生成并验证 individual/grouped/padded 三候选 ScenarioPlan；
  - CostModel 选策略，plan cache 命中约 0.001ms；首次规划/校验约 0.7–1.4ms；
  - fixture 自动选择 padded；`[59,59,8,8,8,8]` 自动切换 grouped，证明非硬编码；
- 自动规划驱动 ACLNN/GE 执行（`--auto`）与动态输入/plan cache 摊销端到端表；
- 同策略 manual baseline 对比：同策略 KGE 执行与 manual 基本持平，没有独立运行时加速；KGE-bound 净价值是自动选择、验证、缓存复用，而非同策略提速；
- OF-GE-2x2 严格矩阵已在 `2c3032d` 完成并通过独立复验：4 模块 × 3 策略 × direct/lowered 共 24 格，另加 4 个 auto 格，28/28 成功；12 组 manual 与 4 组 auto 的 NPZ 差分均为 0.0（CANN 9.3.0），详见 [OF-GE-2x2 验证报告](reports/openfold_ge_2x2_validation.md)；
- **OF-GE-Orch（OpenFold GE 编排收益归因，CANN 9.3.0 五轮 ABBA，证据 run `orch-full-20270101T0632Z-a4d78ae`）**：4 模块 × 7 变体 × 5 轮 = **140 cells**、**80 differentials**、**480 对 direct↔lowered NPZ**（direct/lowered 差分 **0.0**，80/80 `structure_ok=true`），O5 终审 **PASS**（O5-F1 后 open blocker/major/minor = 0/0/0）；同策略 **steady 平价**，约 2×/6× 的 grouped/padded 下降是人工 direct 也能获得的物理分组策略收益、**不可归因 KGE 编排**，KGE Host prepare 中位数为正（约 +9 至 +77ms，是成本而非收益）。负载为固定六实例 fixture（lengths `59,59,48,48,32,32`）加四个小型真实模块，**不能外推完整 OpenFold/AlphaFold 端到端，也不能声称 KGE 专属 E2E 加速**；plan/graph/session cache 与异步 overlap（`kge_ge_cached_async`）本轮未实现/未验证。详见 Pages 场景页 <https://xuefenghao5121.github.io/kge-lang/zh/scenarios/openfold-ge-orchestration/>、[中文报告](reports/openfold_ge_orch_benefit.md)、[English report](reports/en/openfold_ge_orch_benefit.md) 与 [O5 终审报告（仅中文）](reports/orca_of_ge_orch_o5_final_review.md)；
- 中英文 docmd 已重构并新增代码导读、结果与边界说明；`website/scripts/check-doc-links.mjs` 提供源树链接/zh-en parity 与构建产物链接两道零依赖门禁。

当前边界/待办：

- GE 已形成两条可复核路径：legacy GE direct baseline（`ge_direct_baseline`）与 ScenarioPlan JSON→共享 lowering→KGE+GE lowered adapter（`kge_ge_lowered`，含 individual）；后续仍需补 A13 边界长度、全独特长度 e2e 与 auto group-structure 比较；
- CostModel 为 adapter 校准参数；动态增量 relation plan（部分复用/跨会话持久 cache）尚未完成；
- 固定六长度 fixture 上的三策略 strict 2×2 矩阵已完成；仍需扩展到 A13 边界长度、更多输入/全独特长度，并继续单独量化 verifier/planning/cache 指标；
- GNO/MoE/KV/Beam runner 迁移到共享 HandlerRegistry 与 PrimitiveInterpreter 尚未完成；
- GNO GE 覆盖与动态 topology 增量 plan 尚未完成；
- 完整 OpenFold EvoformerBlock/Stack、完整 AF2 pipeline 不在当前范围；
- 当前运行时存在 FP32 ACLNN/PyTorch MatMul `sync_wait` 异常，当前运行时表标注 provisional。

## 文档站点（docmd）

- 中文入口：https://xuefenghao5121.github.io/kge-lang/zh/
- 英文入口：https://xuefenghao5121.github.io/kge-lang/
- 本地校验/预览：
```bash
cd website
npm ci
npm run check:docs   # 源树 Markdown 链接 + zh/en 路由/导航 parity
npm run validate
npm run dev          # 本地预览
npm run build        # 输出 website/site/
npm run check:site   # 构建产物 HTML 本地链接门禁
```
重点页面：

- 场景总览：[website/docs/zh/scenarios/index.md](website/docs/zh/scenarios/index.md)
- OpenFold GE 编排收益（OF-GE-Orch：140 cells / 80 differentials / O5 PASS）：[website/docs/zh/scenarios/openfold-ge-orchestration.md](website/docs/zh/scenarios/openfold-ge-orchestration.md)（[Pages](https://xuefenghao5121.github.io/kge-lang/zh/scenarios/openfold-ge-orchestration/)）
- OpenFold 场景（含代码导读与 KGE-bound 结果）：[website/docs/zh/scenarios/ai4s-openfold.md](website/docs/zh/scenarios/ai4s-openfold.md)
- GNO / MoE/KV/Beam 场景：[website/docs/zh/scenarios/ai4s-gno.md](website/docs/zh/scenarios/ai4s-gno.md)、[website/docs/zh/scenarios/moe-kv-beam.md](website/docs/zh/scenarios/moe-kv-beam.md)
- 架构：[website/docs/zh/internals/architecture.md](website/docs/zh/internals/architecture.md)
- NPU 后端：[website/docs/zh/internals/npu-backend.md](website/docs/zh/internals/npu-backend.md)
- 路线图与遗留任务：[website/docs/zh/reference/roadmap.md](website/docs/zh/reference/roadmap.md)

## 目录

| 路径 | 内容 |
|---|---|
| `cpp/kge/core/` | 关系 schema、规划/模板/interpreter/handler registry/缓存基础与单测 |
| `cpp/kge/backends/aclnn/` | 共享 ACLNN backend 与 handlers |
| `cpp/adapters/ai4s/` | OpenFold/GNO 模板、handlers、runner、KGE-bound planner |
| `cpp/adapters/qwen/` | MoE/KV/Beam 模板与 runner |
| `scripts/` | 真机验证、性能、KGE-bound planner/e2e 脚本 |
| `website/` | docmd 中英文文档站点源码 |
| `reports/`、`data/` | 历史报告与原始结果 |
| `docs/` | 设计补充文档 |

## 快速验证

```bash
# 关系模板/interpreter mock 测试
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters/ai4s \
  cpp/kge/core/tests/test_attention_template_interpreter.cpp -o /tmp/test_attn \
  && /tmp/test_attn

# ScenarioPlan JSON 契约与 OpenFold planner 主机测试
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/kge/core/tests/test_scenario_plan_json.cpp -o /tmp/kge-test-plan-json \
  && /tmp/kge-test-plan-json
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/test_openfold_kge_planner.cpp -o /tmp/kge-test-of-planner \
  && /tmp/kge-test-of-planner

# 编译 OpenFold planner 到 /tmp，并运行 T2/T3/T5 Host 测试
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli
source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_build.py --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/openfold_kge_planner_cli

# OpenFold KGE-bound planner 时延/缓存
bash cpp/adapters/ai4s/build_openfold_kge_planner.sh
python3 scripts/bench_ai4s_openfold_kge_bound.py --repeat 1000

# 文档站校验（源链接/parity + docmd validate + 构建产物链接）
cd website && npm run check:docs && npm run validate && npm run build && npm run check:site
```

真机 OpenFold 验证/性能命令见 docmd OpenFold 页面与 `scripts/bench_ai4s_openfold_*.py`。
