# OF-GE-Orch O2 预 NPU 对抗审查报告

- Verdict: **O2_BLOCK**
- Run: `run_bc93e9d22544`
- Worktree: `/home/developer/orca/workspaces/kge-lang/of-ge-2x2`
- 审查对象: O0 设计 `docs/design/of_ge_orchestration_benefit.md` + O1a/O1b 未提交工作区改动（见 `git status --short`）
- 审查方式: 只读代码审查 + Host 测试/CLI/dry-run/build-only；未修改实现代码/测试/文档（除本报告），未运行 NPU matrix，未 commit/push，未触碰 T5 证据与 4 个保护文件。

## 1. 审查命令与结果

| 命令 | rc | 结果 / 关键输出 |
|---|---:|---|
| `git status --short` | 0 | `M scripts/ge_openfold_adapter.py` `M scripts/ge_openfold_attention_adapter.py` `M scripts/ge_openfold_evoformer_small_adapter.py` `M scripts/ge_openfold_scenario_adapter.py` `M scripts/kge_ge_lowering.py`；新增 `?? docs/design/of_ge_orchestration_benefit.md` `?? scripts/bench_ai4s_openfold_ge_orch.py` `?? scripts/ge_openfold_timing.py` `?? scripts/of_ge_orch_ledger.py` `?? scripts/test_of_ge_orch_ledger.py` `?? scripts/test_openfold_ge_orch.py`；保护文件仍为未跟踪 `?? docs/runbooks/` `?? reports/orca_of_ge_2x2_retrospective.md` `?? scripts/orca_workflow_status.py` `?? scripts/test_orca_workflow_status.py`（未纳入问题来源） |
| `git diff --check` | 0 | PASS（无空白错误） |
| `git diff --stat -- <5 modified files>` | 0 | 5 files changed, 625 insertions(+), 79 deletions(-)（范围限于 adapter/lowering） |
| `python3 -m py_compile scripts/of_ge_orch_ledger.py scripts/test_of_ge_orch_ledger.py scripts/ge_openfold_timing.py scripts/bench_ai4s_openfold_ge_orch.py scripts/test_openfold_ge_orch.py scripts/ge_openfold_scenario_adapter.py scripts/ge_openfold_adapter.py scripts/ge_openfold_attention_adapter.py scripts/ge_openfold_evoformer_small_adapter.py scripts/kge_ge_lowering.py` | 0 | `PY_COMPILE_OK` |
| `python3 scripts/test_of_ge_orch_ledger.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS ... modules=4 strategies=3 kge_ledgers=12 ... legacy_ledgers=2 ... negatives=lg1_lg2_lg3_lg4_lg5_lg6_lg7_ok=1` |
| `python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS ... modules=4 strategies=3 plans=12 ...`（P1-P8 全过） |
| `python3 scripts/test_openfold_ge_build.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS openfold ge build ... lowered_graphs=32 ... adapter_modes=1 legacy_cli_args=1` |
| `python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS openfold ge 2x2 matrix ... plan=1 dry_run=1 label_gates=1 ...` |
| `python3 scripts/test_openfold_ge_orch.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS openfold ge orch bench: H1=1 H2=1 H3=1 H4=1 H5=1 H6=1 H7=1 H8=1 H9=1 H10=1 H11=1 H12=1 H13=1` |
| `for f in scripts/ge_openfold_adapter.py scripts/ge_openfold_attention_adapter.py scripts/ge_openfold_evoformer_small_adapter.py scripts/ge_openfold_scenario_adapter.py scripts/bench_ai4s_openfold_ge_orch.py; do python3 $f --help ...; done` | 0 | 5/5 `--help` 成功（前三个 legacy adapter 有 CANN/GE 插件 stdout 警告 `[W101 ... FunctionLoader.cpp:48] Warning: LD_PRELOAD...`，但 exit=0；scenario/driver 无此现象） |
| `rm -rf /tmp/of-ge-orch-o2-dryrun && python3 scripts/bench_ai4s_openfold_ge_orch.py --dry-run --rounds 1 --out-dir /tmp/of-ge-orch-o2-dryrun --out-json /tmp/of-ge-orch-o2-dryrun/summary.json` | 0 | `{"ok": true, "dry_run": true, "planned_commands_count": 28, "cells_count": 0, "failed_cells": 0, "differentials_count": 0, "failures_count": 0}` |
| `python3 scripts/ge_openfold_scenario_adapter.py --module pair --manual-strategy individual --planner /tmp/openfold_kge_planner_cli --build-only --plan-out /tmp/o2-plan.json --descriptor-out /tmp/o2-desc.json --out-json /tmp/o2-build-only.json` | 0 | build-only 生成 plan/descriptor/json；`ge_es_import_ms=363.2742`，`adapter_e2e_ms=21.0069`，`validation_ok=0`（build-only 预期）；未创建 Session/未跑 device validation。 |

补充核对（只读）：`/tmp/of-ge-orch-o2-dryrun/planned_commands.json` 含 28 条命令；顺序与 ABBA/同策略相邻设计一致（round=1 forward）；direct 用 `ge_openfold_adapter.py`（pair/triangle `--module ... --manual-strategy ...`）/`ge_openfold_attention_adapter.py`/`ge_openfold_evoformer_small_adapter.py`；KGE 用 `ge_openfold_scenario_adapter.py --module ... --manual-strategy/--auto ... --plan-out ... --descriptor-out ...`；无 `--mode direct`。

## 2. Findings

| ID | 级别 | 文件:行 | 问题 | 影响 | 最小修复建议 | 负责 |
|---|---|---|---|---|---|---|
| O2-B1 | blocker | `scripts/bench_ai4s_openfold_ge_orch.py:150-159,2074-2093,2632-2665`；`scripts/ge_openfold_scenario_adapter.py:1149-1215,1248-1270`；`scripts/kge_ge_lowering.py:1629-1713` | `host_prepare_ms` 对 KGE 路径重复计时 `plan_load`/`plan_batches`。driver 定义 `KGE_HOST_EXTRA_FIELDS=["plan_load_ms","plan_batches_ms","lowering_ms", graph_construct/build/input_h2d]`，而 `lowering_ms` 取自 descriptor 的 `lowering_ms`（`lower_openfold_scenario` 内部已包含 `load_plan_ms` + `plan_batches_ms(analyze)` + `lower_batches_ms`，见 `kge_ge_lowering.py:1631-1703`）。adapter 侧又单独计了 acquire `plan_load_ms` 与显式 `plan_batches_ms`（`ge_openfold_scenario_adapter.py:1154-1186`），driver 将三者相加。 | `kge_host_extra_ms`、`kge_host_extra` 归因会系统性高估（高估量≈adapter `plan_load_ms + plan_batches_ms`，与 descriptor 内部重复的同类工作重叠）；O3 报告会把 Python 重复加载/分析误报为“KGE Host 额外成本”。该字段是 O1/O3 归因核心，当前公式不可作为发布数字。 | 统一 host_prepare 公式：建议用 `plan_load_ms(adapter acquire) + plan_batches_ms(adapter) + lowering_body_ms(descriptor.timing_ms.lower_ms) + descriptor_validate_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`（不再加包含重复 load/analyze 的 `descriptor.lowering_ms`）；或改为 `lowering_total_ms` 并删除 adapter 侧重复项。同步修正 `INTERPRETATION_BOUNDARIES["kge_host_extra"]` 文案与测试 H3/H8 期望。 | O1b（公式/测试）+ O1a（字段语义确认） |
| O2-M1 | major | `scripts/bench_ai4s_openfold_ge_orch.py:743-787,3600-3616,3953-3985` | dry-run 复用已有 dry-run 目录时不做 planner/fixture/openfold-source 预检；真实 run 也只在非 dry-run 路径做 `preflight_resources`，且不检查 CANN `set_env.sh`/Python 版本/`npu-smi`（除 `--require-npu`）。默认 planner 路径是仓库相对路径 `cpp/adapters/ai4s/openfold_kge_planner_cli`（当前不存在）。 | O3 若忘传 `--planner` 或未 source CANN/未用 Python3.12，会在第一个 KGE cell 才失败，浪费 NPU 窗口并留下半成品证据目录风险（虽有 out_dir 非空保护，但失败后的排障成本高）。dry-run OK 不能证明 real-run 可执行。 | real-run 在构建 planned commands 前执行资源预检：planner 存在且可执行（当 baselines 含 KGE）、fixture 存在、openfold-source 存在；可选检查 `ASCEND_TOOLKIT_HOME`/`npu-smi`。dry-run 至少在包含 KGE 变体时 warning 缺失 planner（不强制失败也可，但要显式）。O3 命令必须显式传 evidence planner 绝对路径。 | O1b/O3 |
| O2-M2 | major | `scripts/bench_ai4s_openfold_ge_orch.py:2074-2093,1150-1205`；`scripts/ge_openfold_scenario_adapter.py:1210-1270,1410-1492` | `host_prepare_ms` 缺少 `descriptor_validate_ms`（driver 可提取但未纳入公式）且 KGE 侧把 `graph_build_ms_sum` 纳入 host prepare，但 O1a 仍将 `graph_build_ms` 定义为 `Session + add_graph`（非纯 host），并把 `session_teardown_ms` 单列。direct 侧同样把 `graph_build_ms_sum` 纳入。设计允许 graph_build 进入 host_prepare，但需在报告中明确其包含 GE runtime add_graph 成本，不能表述为纯 Python/Host。 | 若报告把 `kge_host_extra_ms` 解释为“Host 准备/CPU 开销”，会混入 GE runtime graph registration 成本；与 §5.1 “graph_build_ms ... Session+add_graph”口径不一致。当前数值方向不一定错，但解释边界不清。 | 在 summary/report 渲染中固定口径说明：`graph_build_ms`=Session+add_graph（含 GE runtime），`graph_construct_ms`=GraphBuilder 构图；host_prepare 不是纯 CPU。考虑把 `descriptor_validate_ms` 纳入 KGE host prepare 或在 gaps 中声明。 | O1b/O4 |
| O2-M3 | major | `scripts/ge_openfold_adapter.py:469-479`；`scripts/ge_openfold_attention_adapter.py:445-458`；`scripts/ge_openfold_evoformer_small_adapter.py:455-469` | direct adapter 在 JSON 中写 `validation_ok`，但 pair/triangle adapter（`ge_openfold_adapter.py`）正常结束不按 validation 失败退出；attention/evoformer_small 则 `sys.exit(0 if res['validation_ok'] else 1)`。行为不一致。 | driver label gate/result gate 会检查 `validation_ok==1`，因此矩阵不会误判为通过；但单独手工跑 pair/triangle adapter 时可能 rc=0 却 validation fail（与设计 X15 历史问题同类）。O3 smoke 若手工复现会困惑。 | 统一三套 direct adapter：validation 失败时 exit 非 0（或至少在 stdout/JSON 外给明确 stderr）；保持 JSON 仍写出。至少在 runbook 写明“以 JSON validation_ok 为准”。 | O1a |
| O2-N1 | minor | `scripts/ge_openfold_adapter.py:190-199`（及 attention/evoformer_small 同模式） | legacy adapter 每组先完整构建 reference/参数/输入后才开始计时/构图；这对 direct 基线公平性是可接受的（KGE 也在 device 路径里先构建 refs）。但 direct `adapter_e2e_ms` 从 strategy_start 开始，包含每组 graph 构建/运行/校验/npz 写入，不含 ref/fixture/model 准备；KGE adapter_e2e 从 adapter_start 开始并减去 runtime_prepare/ge_es_import。两边口径接近但不完全对称。 | adapter_e2e 只能做粗 sanity，不能做 direct/KGE 细粒度归因。设计已要求分段求和可核对，但未要求 adapter_e2e 跨路径严格可比。 | 在 summary/report 中标注 adapter_e2e 为“粗粒度 sanity window，跨路径不可直接比”；归因以分段字段为准。 | O4 |
| O2-N2 | minor | `scripts/bench_ai4s_openfold_ge_orch.py:481-520`（planned command） | dry-run/real-run 命令不包含 CANN `source /home/developer/Ascend/cann-9.3.0/set_env.sh`，也不包含 flock 包装；fixture/openfold-source 默认指向 `/mnt/workspace/.ai4s_deps/...`。 | 按 planned_commands.json 原样执行在裸 shell 中可能缺 CANN/GE Python 包。设计 §7 已说明锁与环境，但执行者若复制 planned command 会漏。 | O3 runbook/summary 明确“planned_commands.json 不含 shell 环境初始化；实际执行需先 source CANN 并在 flock 下运行 driver”。 | O3/O4 |
| O2-N3 | minor | `scripts/of_ge_orch_ledger.py:1420-1515`（LG2） | LG2 在 plan JSON 文件不存在时会报错，但若 `plan_identity` 为空则直接报缺失并返回 None（不再尝试加载 plan）。这是合理的 fail-closed；但 KGE ledger 构建依赖调用方传入正确 plan/descriptor/cell 路径，driver 在 JSON load 失败时会把 ledger_gate 标失败并记录 errors。 | 负例被测覆盖（H7），行为可接受。无伪造通过风险。 | 无需代码改动；保留。 | — |
| O2-N4 | minor | `scripts/test_openfold_ge_orch.py`（H8） | H8 的合成数字未覆盖“lowering_ms 含内部 load/plan_batches 导致 host_prepare 重复计时”的现实结构（它直接构造 plan_load_ms/plan_batches_ms/lowering_ms 三个独立小数并断言求和）。因此测试通过不代表 O2-B1 不存在。 | 给 O2-B1 提供了虚假绿灯。 | 修复 O2-B1 后，H8/H3 应构造带 `internal_load_plan_ms/internal_plan_batches_ms/lowering_total_ms` 的现实样例，并断言 host_prepare 不重复。 | O1b |

## 3. “host_prepare 是否重复计时”专门结论

**结论：是，存在重复计时（blocker，O2-B1）。**

证据（代码行号）：

1. `scripts/bench_ai4s_openfold_ge_orch.py:150-159` 定义：
   - `CORE_HOST_FIELDS = ["graph_construct_ms_sum","graph_build_ms_sum","input_h2d_ms_sum"]`
   - `KGE_HOST_EXTRA_FIELDS = ["plan_load_ms","plan_batches_ms","lowering_ms"] + CORE_HOST_FIELDS`
2. `scripts/bench_ai4s_openfold_ge_orch.py:2074-2093` `host_prepare_ms()` 对 KGE 路径求 `sum(plan_load_ms + plan_batches_ms + lowering_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum)`。
3. `scripts/bench_ai4s_openfold_ge_orch.py:1127-1158` 提取指标时：`plan_load_ms = plan.plan_load_ms`（adapter acquire 阶段），`plan_batches_ms = lowering.plan_batches_ms`（adapter 显式 plan_batches 阶段），`lowering_ms = lowering.ms`（descriptor lowering_ms）。
4. `scripts/ge_openfold_scenario_adapter.py:1154-1187` adapter 先 `plan_load_ms`（acquire）→ `plan_batches_ms`（显式 `lowering.plan_batches(plan)`）→ 再调用 `lowering.lower_openfold_scenario(plan)` 得到 descriptor.lowering_ms。
5. `scripts/kge_ge_lowering.py:1629-1713` `lower_openfold_scenario()` 内部再次执行 `load_scenario_plan()`（计入 `load_plan_ms`）和 `_analyze_plan_batches()`（计入 `plan_batches_ms/analyze_ms`），并将 `descriptor["lowering_ms"] = lowering_ms`（包含 load+analyze+lower，validate 前）。同时把内部拆分写入 `descriptor.timing_ms`（`load_plan_ms/plan_batches_ms/lower_ms/descriptor_validate_ms/total_ms`）。

因此：

```text
host_prepare_ms(KGE) = plan_load_ms(adapter acquire)
                     + plan_batches_ms(adapter explicit)
                     + lowering_ms(descriptor, already includes internal load_plan_ms + internal plan_batches_ms + lower_ms)
                     + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum
```

重叠项：`plan_load_ms(adapter acquire)` 与 `internal_load_plan_ms`；`plan_batches_ms(adapter explicit)` 与 `internal_plan_batches_ms`。`descriptor_validate_ms` 反而未纳入（descriptor.lowering_ms 是 validate 前值）。这会高估 KGE host prepare，并使 `kge_host_extra_ms = host_prepare_ms(KGE) - host_prepare_ms(direct)` 偏大。

## 4. “KGE 唯一计划来源”专门结论

**结论：通过（当前实现满足“唯一计划来源”要求）。**

证据：

- KGE adapter 计划获取唯一入口是 `_acquire_plan()`：`scripts/ge_openfold_scenario_adapter.py:309-376`。它只接受 `--plan-json`（加载现有 plan）或 planner 子进程（`lowering.run_planner`）产出 plan；随后 `load_scenario_plan` 校验并（plan-json 模式）做 L2 reverify。
- 分组进入执行的唯一入口是 plan -> `lowering.plan_batches(plan)` / `lowering.lower_openfold_scenario(plan)` -> descriptor batches：`scripts/ge_openfold_scenario_adapter.py:1171-1197`，`scripts/kge_ge_lowering.py:1015-1029,1671-1713`。`_analyze_plan_batches` 从 plan groups/instances/primitives 推导物理组（Union-Find，`kge_ge_lowering.py:845-1012`），不是策略决策器。
- adapter/driver 无 Python 自动分组决策：driver `build_cell_plan()` 仅生成命令（`scripts/bench_ai4s_openfold_ge_orch.py:507-707`），按 variant 映射到 `--manual-strategy/--auto`；不导入 adapter 图构建函数。AST 检查测试 H9 通过（`test_openfold_ge_orch.py` 报告 `forbidden_defs=0 forbidden_calls=0 adapter_imports=0`）。
- legacy 手写分组仅在 direct baseline adapters：`scripts/ge_openfold_adapter.py:313`、`scripts/ge_openfold_attention_adapter.py:280`、`scripts/ge_openfold_evoformer_small_adapter.py:288` 的 `legacy_groups()`，这是观测基线来源且被账本 source_refs/ledger 来源标签约束。
- 非 plan 来源已披露且受限：权重名映射 `PARAM_MAP`/`_param_map()`（`ge_openfold_scenario_adapter.py:397-474`）和 feed 构造 `_feed_for_batch()`（`:702-802`）属于 adapter 绑定/数据搬运，不决定语义分组；plan/descriptor/ledger 有指纹与 gate。

残余风险（非 blocker）：adapter 调用 `plan_batches()` 后又让 `lower_openfold_scenario()` 内部再分析一次（O2-B1 相关重复），虽不改变分组结果，但造成计时/口径混乱。

## 5. O3 smoke 建议

**建议：O2_BLOCK，暂不进入 O3 smoke。** 先修复 O2-B1（host_prepare 重复计时）并更新对应测试/文案；至少同步确认 O2-M1/O2-M2 的口径与 runbook。

若 O2-B1 修复后进入 smoke，推荐第一条命令（需在 NPU host、Python 3.12.9、已清理设备后执行；本次未执行）：

```bash
mkdir -p /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs
source /home/developer/Ascend/cann-9.3.0/set_env.sh
flock -n /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke-<utc>-a4d78ae.lock \
  python3 scripts/bench_ai4s_openfold_ge_orch.py \
    --modules pair \
    --rounds 1 \
    --baselines ge_naive_individual,kge_ge_auto \
    --warmup 2 --iters 5 \
    --lengths 59,59,48,48,32,32 \
    --planner /tmp/openfold_kge_planner_cli \
    --openfold-source /mnt/workspace/.ai4s_deps \
    --fixture /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl \
    --out-dir /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke-<utc>-a4d78ae \
    --out-json /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke-<utc>-a4d78ae/summary.json \
    --require-npu
```

Smoke 前必须满足：`npu-smi info` Health=OK/无残留进程；`/tmp/openfold_kge_planner_cli`（或 evidence 二进制）存在且与源码 commit 对应；确认 `scripts/bench_ai4s_openfold_ge_orch.py` preflight 能看到 planner/fixture/openfold-source；输出目录不存在或为空且不在 T5 root 下。

## 6. O4 docmd 限制

- 可引用的 T5 数字：仅 `reports/openfold_ge_2x2_validation.md` 与 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean/summary.json` 已发布的正确性/身份/差分/稳态原始观测（28/28 pass、16 组 NPZ diff 全 0.0、同策略 steady 平价、strategy gain 原始值）。引用时必须保留“单轮 iters=5、T5 2c3032d 快照”上下文。
- 必须写入的 O1a/O1b 修正说明：`graph_construct_ms` 首批次含首次 `ge.es` 惰性 import（已由 O1a 用 `ge_es_import_ms` 剥离）；`graph_build_ms` 历史口径含旧 Session 析构污染风险（O1a 用 `session_teardown_ms` 分离）；`d2h/validation/input_h2d` direct 侧历史缺失；`kge_host_extra_ms` 在 O2-B1 修复前不可作为发布归因数字。
- 必须等 O3 的新数字：任何多轮 ABBA 配对结论、`decision_regret_ms`、`kge_host_extra_ms`、`same_strategy_parity` 跨轮统计、auto-vs-manual 实机选择分布、smoke/full 真机时延与失败率。无 O3 证据不得发布新性能结论。

## 7. 声明

- 未运行 NPU matrix（未执行 bench 真实 cell、未启动 device 侧性能测试）。
- 未修改实现代码/测试/文档（除新建本报告 `reports/orca_of_ge_orch_o2_pre_npu_review.md`）。
- 未执行 `git add/commit/push`，未删除/格式化文件。
- 未触碰 T5 证据目录 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean`。
- 未将 4 个保护文件（`scripts/orca_workflow_status.py`、`scripts/test_orca_workflow_status.py`、`reports/orca_of_ge_2x2_retrospective.md`、`docs/runbooks/orca-long-task.md`）作为问题来源或修改对象。

## 8. O2-F1 复核

- 复核结论：**O2_PASS**（O2-B1/O2-M1/O2-M2/O2-M3 均已关闭；未发现新增 blocker/major）。
- 复核依据：读取 `reports/orca_of_ge_orch_o2_f1_remediation.md`、复核当前 worktree 代码（`scripts/bench_ai4s_openfold_ge_orch.py`、`scripts/ge_openfold_scenario_adapter.py`、`scripts/ge_openfold_adapter.py`、`scripts/ge_openfold_attention_adapter.py`、`scripts/ge_openfold_evoformer_small_adapter.py`、`scripts/test_openfold_ge_orch.py`），并采信协调者已复跑结果：`python3 scripts/test_openfold_ge_orch.py --planner /tmp/openfold_kge_planner_cli`（H1-H16 PASS）、`python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/openfold_kge_planner_cli` PASS、`python3 scripts/test_of_ge_orch_ledger.py --planner /tmp/openfold_kge_planner_cli` PASS、`git diff --check` PASS。本次未运行 NPU matrix、未修改代码。

| O2 项 | 复核结果 | 证据 |
|---|---|---|
| O2-B1 host_prepare 重复计时 | PASS | driver 采用 `HOST_PREPARE_FORMULA="disjoint_top_level_v2"`；KGE 仅求和 `KGE_HOST_PREPARE_FIELDS=["planner_ms","plan_load_ms","lowering_total_ms","graph_construct_ms_sum","graph_build_ms_sum","input_h2d_ms_sum"]`，direct 仅求和 `CORE_HOST_FIELDS`（`scripts/bench_ai4s_openfold_ge_orch.py:150-163`）。`host_prepare_ms()` 只对顶层字段求和，返回 `formula/formula_expression/components/ignored_nested_fields/missing`，缺失顶层字段返回 `None` 且不回退到嵌套字段（`:2322-2358`）。嵌套/诊断字段 `plan_ms,plan_batches_ms,lowering_ms,lowering_body_ms,descriptor_validate_ms,internal_load_plan_ms,internal_plan_batches_ms,ge_es_import_ms,session_teardown_ms_sum,adapter_e2e_ms` 被显式忽略（`:164-176`, `:2931-2945`）。adapter 热路径已删除额外 `lowering.plan_batches(plan)`，仅调用一次 `lower_openfold_scenario(plan)` 获取 descriptor/`lowering_total_ms`，并从 `descriptor.timing_ms.plan_batches_ms/internal_*` 记录诊断值；防御性 `validate_lowered_descriptor()` 在 `lowering_total_ms` 窗口外（`scripts/ge_openfold_scenario_adapter.py:1165-1268`）。H14/H3/H8 回归覆盖了错误嵌套求和守卫。 |
| O2-M1 preflight/dry-run warning | PASS | `collect_resource_preflight()` 统一检查 planner/fixture/openfold-source/CANN/npu/python 版本，产出 required/path/exists/ok/warning（`scripts/bench_ai4s_openfold_ge_orch.py:805-1055`）。真实 run 在 `main()` 中先做 safety 检查，再在创建 out_dir/锁前执行 `preflight_resources()`，缺 planner/fixture/openfold-source（或 `--require-npu` 下 NPU/CANN 不满足）时 stderr 报错并 rc=2（`:4375-4383`）。dry-run 不做 subprocess 探测，但会将 `missing_planner` 等 warning 写入 `summary.warnings`/`resource_preflight` 并打印 stderr，rc 保持 0（`:4049-4105`, `:4360-4372`）。 |
| O2-M2 graph_build/adapter_e2e 边界 | PASS | `kge_host_extra` 边界文案明确：disjoint_top_level_v2 顶层顺序窗口、嵌套子阶段不重复求和、`lowering_total_ms` 含内部 load/analyze/lower/descriptor validate（当前防御性重载/分析为真实当前成本，阶段二可优化）、`graph_build_ms_sum`=Session+add_graph（含 GE runtime graph registration，非纯 Python/CPU）、`adapter_e2e_ms`=粗粒度 sanity window 不可跨路径严格比较、不得与 steady 相加称加速比（`scripts/bench_ai4s_openfold_ge_orch.py:198-220`, `:3520-3564`, `:3780-3849`）。 |
| O2-M3 direct adapter validation exit | PASS | 三个 direct adapter（`ge_openfold_adapter.py`、`ge_openfold_attention_adapter.py`、`ge_openfold_evoformer_small_adapter.py`）统一 `_validation_failed()`/`_validation_exit()`：仅当 `validation_ok` 明确为 false/0 时，在 JSON/stdout 输出和 `GeApi.ge_finalize()` 后 stderr 报错并返回 rc=1；缺失/None/true 不误判。`main()` 返回码并由 `sys.exit(main())` 退出（pair/triangle: `:50-84,513-520`；attention: `:50-84,478-485`；evoformer_small: `:50-84,487-494`）。H16 覆盖该契约。 |
| 新增 blocker/major 检查 | PASS | 未发现新 blocker/major。残余 minor：`lowering_total_ms` 仍包含 lower_openfold_scenario 内部防御性重载/分析（已披露为真实当前成本）；dry-run 不做 NPU subprocess 探测；planned_commands 不含 shell CANN 初始化（O3 runbook 需显式 source/flock/planner 路径）；adapter_e2e 仍为粗粒度窗口（已禁止跨路径归因）。 |

O3 smoke 准入结论：**允许协调者进入 O3 smoke**（在清理后的 NPU host 上，先 source CANN、确认 Python 3.12.x、显式传 evidence planner 绝对路径、fixture/openfold-source 可用、`npu-smi` 无残留进程后执行）。建议仍按 O2 原推荐命令先跑 pair/smoke（`--modules pair --rounds 1 --baselines ge_naive_individual,kge_ge_auto --require-npu`），smoke 通过后再扩展。发布口径仍须遵守：`kge_host_extra_ms` 仅按 disjoint_top_level_v2 解释；不把 graph_build/adapter_e2e 当纯 CPU 或跨路径可比加速证据；无 O3 真机证据不发布新性能数字。
