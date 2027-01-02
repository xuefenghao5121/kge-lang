# OF-GE-Orch O2-F1 修复报告（O2-B1 / O2-M1 / O2-M2 / O2-M3）

- 审查输入：`reports/orca_of_ge_orch_o2_pre_npu_review.md`（`O2_BLOCK`）
- Worktree：`/home/developer/orca/workspaces/kge-lang/of-ge-2x2`
- 状态：`O2_F1_SHIP`
- 范围：仅 Host 代码/测试/报告修复；**未运行 NPU matrix**；**未执行 git add/commit/push**；未触碰 T5 证据目录与 4 个协调者保护文件。

## 1. 逐项修复对应关系（commit-less）

| O2 finding | 修复文件:行号 | 实现说明 |
|---|---|---|
| **O2-B1（blocker）** 重复计时/嵌套求和 | `scripts/ge_openfold_scenario_adapter.py:1165-1268` | 删除热路径中额外执行的 `lowering.plan_batches(plan)` 及仅基于 `len(batches_meta)` 的检查；物理组统一由 `lower_openfold_scenario()` 内部分析并产出 descriptor。保留 descriptor 自身 `batches` 非空校验（`:1168-1172`）并再次执行幂等 `validate_lowered_descriptor`（`:1175`，在 `lowering_total_ms` 窗口外）。`lowering_block.plan_batches_ms` 改取 `descriptor["timing_ms"]["plan_batches_ms"]`（`:1242-1245`），并输出 `plan_batches_ms` / `internal_plan_batches_ms` / `internal_load_plan_ms` / `descriptor_validate_ms` / `lowering_before_validate_ms` / `ms` / `lowering_ms` / `lowering_body_ms` / `total_ms`（`:1234-1268`）。plan 获取、fingerprint/L2 校验、lowering 结果与 descriptor JSON 结构未改（除计时值来源更准确）。 |
| **O2-B1（blocker）** driver 顶层窗口公式 | `scripts/bench_ai4s_openfold_ge_orch.py:155-206,2322-2356,2880-2945` | 新增 `HOST_PREPARE_FORMULA="disjoint_top_level_v2"`、`KGE_HOST_PREPARE_FIELDS=["planner_ms","plan_load_ms","lowering_total_ms"]+CORE_HOST_FIELDS`、`NESTED_HOST_PREPARE_FIELDS`。旧 `KGE_HOST_EXTRA_FIELDS` 仅作为 `KGE_HOST_PREPARE_FIELDS` 的兼容别名（`:161-162`），不参与求和。`host_prepare_ms(metrics,is_kge)`（`:2322`）只加顶层互不嵌套窗口，返回 `(value, details)`，details 固定含 `formula`、`formula_expression`、`components`、`ignored_nested_fields`、`missing`；缺失顶层字段返回 `None` 并进入 gaps（`:2801-2840`），不用嵌套字段兜底。KGE host prepare 逐轮详情写入 `formula`、`ignored_nested_fields`、`direct/kge_components`、`direct/kge_details`；attribution block 带 `formula` 与 `host_prepare_formula="disjoint_top_level_v2"`（`:2880-2945`）。`_timing_window_warnings` 必填字段更新为 `planner_ms/plan_load_ms/lowering_total_ms/descriptor_validate_ms/ge_es_import_ms/session_teardown_ms_sum`（`:4005-4022`）。 |
| **O2-M1（major）** 真实运行资源预检 / dry-run warning | `scripts/bench_ai4s_openfold_ge_orch.py:805-1052,4049-4105,4134-4165,4375-4383` | 新增 `collect_resource_preflight()`，按 planner/fixture/openfold_source/cann/npu 输出 `required/path/exists/ok/warning`，并记录 `python_version/python_version_ok`。真实运行在 **创建 out_dir/锁/启动 cell 前** 调用 `preflight_resources(config)`（`main():4375-4383`）：KGE 规划缺 planner/不可执行、fixture 缺失、openfold-source 非空但缺失均 exit 2 且不创建证据目录；`--require-npu` 时加强 `npu-smi info`、`/dev/davinci*` 与 `'No running processes found'` 检查并 exit 2。Python 非 3.12.x 在真实运行写 warning 并在 environment 记录 `python_version_ok`（`:1022-1027,4134-4165`）。dry-run 不做 subprocess 探测（避免破坏 H2 无子进程不变量），缺 planner/fixture/openfold-source 时 rc 仍为 0，把带明确代码（如 `missing_planner`）的 warning 写入 summary `warnings[]` 且打印到 stderr（`:4049-4105,4360-4372`）；summary 保留 `resource_preflight` 块（dry-run/real 均有）。 |
| **O2-M2（major）** graph_build / adapter_e2e 解释边界 | `scripts/bench_ai4s_openfold_ge_orch.py:198-220,2931-2945,3486-3564,3780-3795` | `INTERPRETATION_BOUNDARIES["kge_host_extra"]` 与 `summary.md` Attribution/Boundaries 文案更新为 `disjoint_top_level_v2`：明确顺序顶层窗口相加、嵌套子阶段不重复求和、`lowering_total_ms` 含内部 load/analyze/lower/validate（当前存在一次防御性重新加载/分析，属真实当前成本，阶段二可优化）、`graph_build_ms_sum` 是 `Session + add_graph`（含 GE runtime graph registration，不是纯 Python/CPU 时间）、`adapter_e2e_ms` 是粗粒度 sanity window 不可跨路径严格比较且归因以分段字段为准、不得与 steady 相加称加速比。Markdown 增加 Host prepare 公式/caveat/components 区块。所有 attribution block 的 `interpretation_boundary` 自动携带该口径。 |
| **O2-M3（major）** direct adapter validation 失败退出码不一致 | `scripts/ge_openfold_adapter.py:50-84,513-520`；`scripts/ge_openfold_attention_adapter.py:50-84,478-485`；`scripts/ge_openfold_evoformer_small_adapter.py:50-84,487-494` | 三个 direct adapter 统一增加 `_validation_failed()` / `_validation_exit()`：仅当顶层 `validation_ok` 字段存在且明确为 false/0 时，在 JSON 写出、stdout 打印与 `GeApi.ge_finalize()` 完成后向 stderr 打印一行 `validation failed: module=... validation_ok=...` 并以 rc=1 退出；`validation_ok` 缺失/`None`/true 不误判为失败。数值计算、NPZ 写入、JSON schema 均未改。入口统一 `sys.exit(main())`。 |

### host_prepare 最终公式与嵌套字段处理

```text
KGE host_prepare_ms (disjoint_top_level_v2) =
    planner_ms
  + plan_load_ms
  + lowering_total_ms
  + graph_construct_ms_sum
  + graph_build_ms_sum
  + input_h2d_ms_sum

direct host_prepare_ms =
    graph_construct_ms_sum
  + graph_build_ms_sum
  + input_h2d_ms_sum
```

- `planner_ms` + `plan_load_ms` 为 `_acquire_plan()` 的顺序阶段；
- `lowering_total_ms` 为一次 `lower_openfold_scenario()` 完整调用顶层墙钟（内部含 load/校验、analyze、lower、descriptor validate）；
- 被忽略、仅作诊断的嵌套/重叠字段：`plan_ms`、`plan_batches_ms`、`lowering_ms`、`lowering_body_ms`、`descriptor_validate_ms`、`internal_load_plan_ms`、`internal_plan_batches_ms`、`ge_es_import_ms`、`session_teardown_ms_sum`、`adapter_e2e_ms`；
- 缺失任一必需顶层字段时 `host_prepare_ms` 返回 `(None, details)`，对应 pair round 进入 gaps，不插值、不填 0、不用嵌套字段凑数。

### 测试名

- 更新：`H2 test_dry_run`（dry-run `resource_preflight` 字段与 `missing_planner/missing_fixture/missing_openfold_source` warnings/stderr 断言）；`H3 test_fake_adapter`（现实嵌套 timing 合成数据、`host_prepare` 数值 23.9/14.7、嵌套字段忽略与 attribution detail `formula`/`ignored_nested_fields`）；`H8 test_attribution_formulas`（现实嵌套结构、host_extra=17.4、误加嵌套字段必须失败、detail 断言）。
- 新增：`H14 test_host_prepare_nested_regression`（`disjoint_top_level_v2`、嵌套字段被忽略、错误相加 `lowering_total_ms + plan_batches_ms + lowering_ms + descriptor_validate_ms` 的回归守卫、缺 `lowering_total_ms` 保持 null）；`H15 test_resource_preflight`（真实缺 planner/fixture/openfold-source rc=2 且不创建 out_dir；dry-run 缺 planner rc=0 且 warnings/stderr 含 `missing_planner`；direct-only 过滤不要求 planner）；`H16 test_direct_adapter_validation_exit`（AST+exec 测试三个 direct adapter 的 validation 失败 rc=1/stderr 与未执行不误判）。
- 既有测试未发现“pair/triangle validation fail 但 rc=0”断言，因此无需改写旧测试；新增 H16 覆盖新一致性契约。

## 2. 验收命令与结果

| 命令 | rc | 关键 PASS 行 |
|---|---:|---|
| `python3 -m py_compile ...`（8 个脚本，见验收清单） | 0 | `PY_COMPILE_OK` |
| `python3 scripts/test_of_ge_orch_ledger.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS of_ge_orch_ledger: modules=4 strategies=3 kge_ledgers=12 ... negatives=lg1_lg2_lg3_lg4_lg5_lg6_lg7_ok=1 ...` |
| `python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS openfold ge lowering: modules=4 strategies=3 plans=12 p1_p8_ok=1 ...` |
| `python3 scripts/test_openfold_ge_build.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS openfold ge build: modules=4 bn_pairs=8 lowered_graphs=32 ... adapter_modes=1 legacy_cli_args=1 independence=1` |
| `python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS openfold ge 2x2 matrix: plan=1 dry_run=1 label_gates=1 ... metrics=1 summary=1 e2e_helpers=1`（T5 matrix host gate 仍以 JSON `validation_ok` 与 rc 共同工作） |
| `python3 scripts/test_openfold_ge_orch.py --planner /tmp/openfold_kge_planner_cli` | 0 | `PASS openfold ge orch bench: H1=1 H2=1 H3=1 H4=1 H5=1 H6=1 H7=1 H8=1 H9=1 H10=1 H11=1 H12=1 H13=1 H14=1 H15=1 H16=1` |
| `rm -rf /tmp/of-ge-orch-f1-dryrun && python3 scripts/bench_ai4s_openfold_ge_orch.py --dry-run --rounds 2 --out-dir /tmp/of-ge-orch-f1-dryrun --out-json /tmp/of-ge-orch-f1-dryrun/summary.json` | 0 | stdout JSON `planned_commands_count: 56`, `ok: true`, `failed_cells: 0`；stderr `WARNING: missing_planner: ...`（未显式传 `--planner`，默认 repo 相对 planner 缺失，按 F2 设计仅 warning） |
| `python3 - <<'PY' ... assert summary schema & planned_commands==56 ... PY` | 0 | `PASS f1 dryrun 56 False`（第三个值为 `resource_preflight.planner.ok`；默认 planner 不存在故 False，与 dry-run warning 一致） |
| `git diff --check` | 0 | 无空白错误（无输出） |
| `git status --short` | 0 | 仅见既有未提交工作区修复文件及本报告；未新增保护文件/T5 改动，未 commit/add |

## 3. 仍未解决的问题 / 边界

- **未运行真实 NPU matrix / O3 smoke**：本次仅完成 Host 修复与回归；真实 NPU smoke/full 需在清理后的 NPU host、Python 3.12.x、CANN 已初始化环境执行，且必须显式传 evidence planner 绝对路径（默认 `cpp/adapters/ai4s/openfold_kge_planner_cli` 当前不存在，dry-run 会给出 `missing_planner` warning）。
- `lowering_total_ms` 仍包含一次防御性重新加载/分析（当前真实成本），已按裁定保留并在公式解释中披露，后续阶段二可优化；不作为本次 blocker。
- O2-N1/N2/N3/N4 非本次必修项：N4 已由 H3/H8/H14 覆盖；N1/N2 的 runbook/渲染口径已在 Markdown caveat 中明确，未改 NPU 执行计划；N3 保持 fail-closed 无需改动。
- 4 个保护文件（`scripts/orca_workflow_status.py`、`scripts/test_orca_workflow_status.py`、`reports/orca_of_ge_2x2_retrospective.md`、`docs/runbooks/orca-long-task.md`）未修改；T5 证据目录 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean` 未触碰；未执行 `git add/commit/push`。
