---
title: "CLI 参考"
description: "KGE-LANG runner、planner、缓存、预绑定、诊断与校验的命令行参数。"
---

# CLI 参考

所有 runner 编译为 `cpp/adapters/qwen/` 下的原生 C++ 二进制，运行前需 source CANN 环境：

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
```

## 构建脚本

| 脚本 | 产物 |
|---|---|
| `build_planner_agg.sh` | 两级规划/聚合原型 |
| `build_moe.sh` | `kge_moe_runner` |
| `build_kv_runner.sh` | `kge_kv_runner` |
| `build_decision_bench.sh` | 决策基准 |
| `build.sh` | Qwen 单层 runner |

## `kge_moe_runner`

```bash
./cpp/adapters/qwen/kge_moe_runner \
  --workload-dir PATH --mode relation_exec --planner decision ...
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--mode` | 必填 | `grouped_exec` 或 `relation_exec` |
| `--workload-dir` | — | 包含 requests/route/input/weights 的负载目录 |
| `--planner` | `serial` | `serial`、`parallel`、`auto`、`decision` |
| `--planner-threads` | `8` | 并行规划 worker 上限 |
| `--planner-min-tokens` | `0` | 覆盖 auto 门槛（仅 `--planner auto`） |
| `--row-limit` | `0` | 每组提交最大行数（0=不限） |
| `--physical-group-rows N` | `0` | 决策合并后的物理分组行上限（0=自动/不额外拆分） |
| `--backend auto\|aclnn\|ge` | `auto` | 后端能力选择（GE BF16 按契约 fail-closed/回退 ACLNN） |
| `--dump-plan PATH` | — | 导出 ExecutionPlan/schedule JSON 或 DOT |
| `--dump-output PATH` | — | 导出最终 ACLNN BF16 输出用于 backend differential 校验 |
| `--dump-backend-plan PATH` | — | 导出 lowered BackendPlan JSON/DOT |
| `--artifact-cache-dir DIR` | — | 持久化 backend plan 缓存目录 |
| `--backend-budget-bytes N` | `0` | metadata+artifact 超预算 fail-closed |
| `--policy-profile PATH` | — | 加载 Host policy profile 默认值（`key=value`）；CLI 参数覆盖 |
| `--execution-streams N` | `1` | 异步 group 的计划级 stream 数（可选多 stream） |
| `--cost-shared-group-rows N` | `256` | CostModel 对共享权重 dense 组的物理 tile 大小 |
| `--experts` | `4` | 专家数 |
| `--repeat` | `1` | 重复次数（每次含 warmup） |
| `--iters` | `5` | 每次重复的测量迭代数 |
| `--tol` | 浮点 | 校验容差 |
| `--validate-rows` | `0` | 可选行校验数量 |
| `--parallel-plan` | flag | 强制旧并行计划路径 |
| `--json-out PATH` | — | 写出结果 JSON 数组 |
| `--explain` | flag | 人类可读决策解释 |
| `--explain-json PATH` | — | 写出 typed diagnostic JSON |
| `--plan-cache` | flag | 开启 snapshot-keyed 计划缓存 |
| `--plan-cache-entries N` | `8` | LRU 条目上限 |
| `--plan-cache-bytes N` | `0` | LRU 字节预算（0=不限） |
| `--prepared` | flag | 预建计划/workspace/MoE binding |
| `--invalidate-binding-at N` | `-1` | 模拟 binding guard 失效 |
| `--reference-check MODE` | `off` | `off`、`sampled`、`full` |
| `--decision-strategy MODE` | `auto` | `auto`、`serial`、`parallel` |
| `--cost-serial-ns N` | 内置 | Cost model 标定 |
| `--cost-parallel-fixed-us N` | 内置 | Cost model 标定 |
| `--cost-parallel-serial-fraction R` | 内置 | Cost model 标定 |
| `--cost-parallel-gain-margin R` | 内置 | Cost model 标定 |
| `--kv-strategy S` | `auto` | `auto`、`shared`、`tiled`、`direct` |
| `--kv-tile-relations N` | 内置 | Tiled KV 每 tile 关系数 |
| `--kv-tile-rows N` | 内置 | Tiled KV 行上限 |
| `--memory-budget-bytes N` | `0` | fail-closed 元数据预算 |

### 主要输出字段

`plan_ms_total`、`select_ms`、`decision_ms`、`group_plan_ms`、`pack_ms`、`host_pre_npu_ms`、`host_span_ms`、`h2d_ms`、`launch_ms_total`、`sync_wait_ms`、`d2h_ms`、`e2e_ms`、`group_submissions`、`gather_rows`、`peak_row_bytes`、`validation_total`、`validation_ok`、`max_abs_err`、`checksum`、`plan_equivalent`、`plan_cache_*`、`binding_*`、`reference_check*`、`decision_*`。

## `kge_kv_runner`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--pattern` | `identical` | `identical` 或 `disjoint` |
| `--strategy` | `auto` | `auto`、`shared`、`tiled`、`direct` |
| `--op` | `sum` | `sum` 或 `max` |
| `--binding-mode` | `prepared` | `prepared` 或 `regular` |
| `--workers` | `1` | 规划 worker 数 |
| `--tile-relations` | `32` | 每 tile 关系数 |
| `--relations` | `512` | 关系数量 |
| `--topk` | `256` | 每条关系读取行数 |
| `--kv-len` | `131072` | 源 KV 行数 |
| `--width` | `64` | 特征宽度 |
| `--iters` | `3` | 测量迭代次数 |
| `--seed` | `123` | 索引种子 |
| `--invalidate-binding-at N` | `-1` | 模拟 binding 失效 |
| `--json-out PATH` | — | 写出 JSON 结果 |

## `kge_beam_runner`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--workload-dir` | 内置路径 | Beam 负载（hidden/weight/trie/branches/ref） |
| `--mode` | `relation` | 规划模式 |
| `--iters` | `4` | 测量迭代次数 |
| `--planner-threads` | `8` | worker 线程数 |
| `--repeat` | `1` | 重复次数 |
| `--json-out PATH` | — | 写出 JSON 结果 |

## Host 规划单元测试

以下 C++ 命令已在纯 CPU 环境核对通过；头文件位于 `cpp/kge/core`，必须显式加 `-Icpp/kge/core`：

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror -Icpp/kge/core \
  cpp/kge/core/tests/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan

g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror -Icpp/kge/core \
  cpp/kge/core/tests/test_relation_decision.cpp -o /tmp/kge-test-decision
/tmp/kge-test-decision
```

OF-GE-Orch 的 Python Host-only 永久测试同样无需 NPU/CANN（已核对 rc=0）：`python3 scripts/test_openfold_ge_orch.py`（H1–H16）与 `python3 scripts/test_of_ge_orch_ledger.py`（O1a L1–L5）；需要 planner 二进制的集成子测试在 `/tmp/openfold_kge_planner_cli` 缺失时显式 SKIP，planner 编译见下一节。

## OpenFold ScenarioPlan / GE lowering 测试（T1–T5）

以下命令均在仓库根目录执行。C++ 测试是独立 `main`，按 `docs/design/of_ge_2x2_lowering.md` §6.1 手工 g++ 方式编译到 `/tmp`（ai4s 头在 `-Wextra` 下有未使用参数告警，故这里不加 `-Wall -Wextra -Werror`）；三个 Python 测试脚本的 `--planner` 均为必填参数，缺失时以 exit 2 退出（不静默跳过）；其中 lowering/build 测试还会打印 g++ 编译命令。

```bash
# 1) ScenarioPlan JSON 序列化/指纹/篡改门禁（纯 Host）
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/kge/core/tests/test_scenario_plan_json.cpp -o /tmp/kge-test-plan-json \
  && /tmp/kge-test-plan-json

# 2) OpenFold KGE planner 单测（四模块 × 三策略、select/cache、--strategy）
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/test_openfold_kge_planner.cpp -o /tmp/kge-test-of-planner \
  && /tmp/kge-test-of-planner

# 3) planner CLI（含 --dump-plan-json），编译到 /tmp 供 Python 测试/矩阵使用
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli

# 4) Python 共享 lowering 测试（纯 Python，无需 torch/CANN 设备）
python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli

# 5) lowered GE 构图测试（需要可 import ge 的 CANN 环境，无需设备；先 source set_env.sh）
source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
python3 scripts/test_openfold_ge_build.py --planner /tmp/openfold_kge_planner_cli

# 6) 严格 2x2 矩阵永久 Host 测试（plan/dry-run/label/NPZ/summary/e2e helper）
python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/openfold_kge_planner_cli
```

真机严格矩阵驱动（非测试）为 `scripts/bench_ai4s_openfold_ge_2x2.py`，常用参数 `--openfold-source`、`--fixture`（必填）、`--planner`、`--lengths`、`--modules`、`--strategies`、`--paths`、`--include-auto/--no-auto`、`--warmup`、`--iters`、`--differential-threshold`、`--cell-timeout-seconds`、`--out-dir`、`--out-json`（必填）、`--dry-run`；无 `/dev/davinci*` 的 Host 上非 dry-run 真机执行会 preflight 退出（exit 2）。lowered 单格适配器 `scripts/ge_openfold_scenario_adapter.py` 要求 `--auto`、`--manual-strategy`、`--plan-json` 三选一。

## OpenFold GE 编排（OF-GE-Orch）驱动与测试

以下脚本均在仓库根目录执行；参数以各脚本 `--help` 与 argparse 定义为准。方法学、三层归因、账本与边界见 [OpenFold GE 编排收益实验](../scenarios/openfold-ge-orchestration.md) 与报告 [`reports/openfold_ge_orch_benefit.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)（[English](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md)）。

| 脚本 | 类型 | 用途 | 常用参数/入口 |
|---|---|---|---|
| `scripts/bench_ai4s_openfold_ge_orch.py` | 真机配对基准驱动（Host 编排器，本身不 import GE/NPU） | OF-GE-Orch：4 模块 × 7 变体 × 5 轮 ABBA，产出每格 JSON、关系 ledger、NPZ 差分与汇总 `summary.json` | `--modules pair,triangle,attention,evoformer_small`、`--lengths 59,59,48,48,32,32`、`--rounds 5 --warmup 2 --iters 5`、`--planner /tmp/openfold_kge_planner_cli`、`--openfold-source "$OF"`、`--fixture "$OF/tests/test_data/features.pkl"`、`--out-dir DIR --out-json PATH`、`--cell-timeout-seconds 1800 --differential-threshold 1e-5`、`--baselines`（默认全部 7 变体）、`--enable-npz/--no-npz`、`--lock/--no-lock`、`--dry-run`、`--require-npu` |
| `scripts/bench_ai4s_openfold_kge_bound_e2e.py` | 真机 E2E 驱动 | 动态输入 KGE-bound 端到端延迟：planner 序列缓存 + 实测 runner steady 执行 | `--fixture PATH`（必填）、`--openfold-source DIR`、`--planner PATH`（有内置默认）、`--warmup 2 --iters 5`、`--backends aclnn,ge`（默认 `aclnn,ge`）、`--out-json PATH` |
| `scripts/test_openfold_ge_orch.py` | Host-only 永久测试（脚本输出 H1–H16） | 驱动/统计/NPZ 差分/manifest/Host prepare 嵌套回归/资源 preflight/适配器退出码；无需 NPU/CANN，需要 planner 二进制的集成子测试在缺失时显式 SKIP | `python3 scripts/test_openfold_ge_orch.py [--planner /tmp/openfold_kge_planner_cli]` |
| `scripts/test_of_ge_orch_ledger.py` | Host-only 账本测试（O1a L1–L5） | OF-GE-Orch 关系账本 schema、负例与 CLI 的 KGE/legacy 两条 ledger 路径 | `python3 scripts/test_of_ge_orch_ledger.py [--planner /tmp/openfold_kge_planner_cli]` |

正式五轮复现命令（含 planner 编译、CANN 环境与证据目录边界）见场景页“边界与复现”一节；正式证据身份为 run `orch-full-20270101T0632Z-a4d78ae`、CANN 9.3.0、`/dev/davinci4,5`、基线 commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` 加 dirty 快照。

## 文档站命令

在 `website/` 下（Node.js 20+）：

```bash
npm ci            # 按 package-lock.json 安装（CI 同款）
npm run dev       # 开发服务器
npm run check:docs  # 源树 Markdown 链接 + zh/en 路由/导航 parity 门禁
npm run validate  # docmd 链接/元数据校验
npm run build     # 静态产物 website/site/
npm run check:site  # 构建产物 HTML 本地链接门禁（需先 build）
```
