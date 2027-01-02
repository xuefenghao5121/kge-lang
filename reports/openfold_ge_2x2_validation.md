# OF-GE-2x2 严格 OpenFold GE 2×2 矩阵验证报告

- 报告日期：2026-12-31
- 仓库分支：`xuefenghao5121/of-ge-2x2`
- 验证 Commit：`2c3032d763c8e37dba46c3368fde4cdebfcac11c`
- 结果 Schema：`of_ge_2x2_matrix_v1`
- 证据生成时间（UTC）：`2026-12-31T08:03:21.001638+00:00`
- 最终判定：**SHIP**
- 独立对抗复验：`/tmp/cursor-of-ge-t5/report.md`（blocker=0，major=0，minor=5，nit=5；报告 sha256 `8c23046ff66dd6bd5b7c53500505b0bf3d02e44376435b3ae8f0b445ae90e46e`）
- 正式证据根（仓库外）：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean`

英文完整报告见 [en/openfold_ge_2x2_validation.md](en/openfold_ge_2x2_validation.md)。设计验收口径见 [../docs/design/of_ge_2x2_lowering.md](../docs/design/of_ge_2x2_lowering.md) §6.4 与 §8。

## 1. 执行摘要

本次验证在 CANN 9.3.0 真机环境中，用同一个矩阵驱动进程组运行 OpenFold GE 严格 2×2 对比：4 个模块（pair、triangle、attention、evoformer_small）× 3 种策略（individual、grouped_by_length、padded_batch）× direct/lowered 两条 GE 路径，共 24 个手工矩阵格；另加 4 个 lowered `--auto` 格，总计 **28/28 通过，failed_cells=0**。

顶层结果为：

```text
ok=true
plan_ok=true
strict_2x2_ok=true
case_ok=true
differential_ok=true
auto_differential_ok=true
expected_cells=28
passed_cells=28
failed_cells=0
```

关键结论：

1. **身份正确**：12 个 direct 格均为 `path=ge_direct_baseline`、`progressive_plan_verified=0`、`kge_bound=0`；16 个 lowered 格（12 个手工策略格 + 4 个 auto 格）均为 `path=kge_ge_lowered`、`progressive_plan_verified=1`、`kge_bound=1`。
2. **差分通过**：12 组 manual differential 与 4 组 auto differential 均比较 6 个实例，`max_abs_diff=0.0`，阈值为 `1e-5`。
3. **产物完整**：独立复核得到 28 份 cell JSON、28 份 stdout、28 份 stderr、28 份 `index.json`、168 个 NPZ、28 条 planned command；所有进程 `rc=0`、`validation_ok=1`，未发生 stdout JSON fallback。
4. **Host 复验通过**：Cursor 在独立 `/tmp` 目录重跑 lowering、build、matrix、dry-run、help 与 `git diff --check`，相关 rc 全部为 0。
5. **性能口径需分离**：lowered 路径约 363–397 ms 的 `graph_construct_ms_sum` 是一次性 GraphBuilder 构图成本；Python lowering 耗时在 `lowering_ms` 中单列。稳态计时仍为亚毫秒至约 2 ms 量级，不能把构图开销表述为 steady-state 回归。
6. **结论有明确边界**：真机只覆盖固定六长度 fixture、`warmup=2`、`iters=5`、单组 CANN/设备环境；A13 边界长度、全独特长度 e2e、跨 CANN 版本均不在本轮 28 格范围内。

## 2. 证据身份、来源与完整性

### 2.1 来源快照与哈希

正式运行的工作目录不是开发 worktree，而是与 commit 对应的发布快照：

| 项 | 值 |
|---|---|
| 运行 root / `summary.root` | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/src` |
| Planner | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/openfold_kge_planner_cli` |
| 版本文件 | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/RELEASE.txt` |
| `RELEASE.txt` 内容 | `2c3032d763c8e37dba46c3368fde4cdebfcac11c` |
| Fixture | `/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl` |
| OpenFold source | `/mnt/workspace/.ai4s_deps` |
| 输出目录 | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean` |

独立复验重算的摘要产物哈希如下：

| 文件 | 大小（bytes） | sha256 |
|---|---:|---|
| `summary.json` | 280660 | `82efbe473741426de87ec25910157210fb636a24a2279aee0e09f545136da620` |
| `summary.md` | 6597 | `c68a0701e3c46799758ed18cc574a8301f6550226b875e8ee14016490ab0fcc4` |
| `/tmp/cursor-of-ge-t5/report.md` | 17346 | `8c23046ff66dd6bd5b7c53500505b0bf3d02e44376435b3ae8f0b445ae90e46e` |

`summary.json` 没有单独的 git SHA 字段（Cursor N5）。本轮身份链由发布快照路径、`RELEASE.txt`、开发 worktree 与快照中 T5 脚本哈希一致、以及上述摘要哈希共同证明；报告显式记录完整 commit，避免只依赖运行目录名。

### 2.2 隔离的重复启动目录

事故期间一个中断的 dual-launch 目录已隔离到 `/tmp/opencode/t5-verify/quarantine/t5-full-2c3032d-aborted-dual-20261231-155621/`。该目录缺少 `summary.json` 与 `matrix.exit`，只有部分 pair 格，**不是通过证据**。本报告所有结论只采用 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean` 下的 clean locked run。

### 2.3 28 格与产物计数

| 类别 | 数量 | 身份 |
|---|---:|---|
| manual direct | 12 | 4 模块 × 3 策略；`ge_direct_baseline` / `progressive_plan_verified=0` / `kge_bound=0` |
| manual lowered | 12 | 4 模块 × 3 策略；`kge_ge_lowered` / `progressive_plan_verified=1` / `kge_bound=1` |
| auto lowered | 4 | 每模块 1 格；均选择 `padded_batch`，`kge_ge_lowered` / `progressive_plan_verified=1` / `kge_bound=1` |
| 合计 | **28** | `expected_cells=28`，`passed_cells=28`，`failed_cells=0` |

独立文件计数为：28 份 `json/` cell JSON、28 份 stdout 日志、28 份 stderr 日志、28 份 NPZ `index.json`、168 个 NPZ 文件、28 条 planned commands。planned cell id 集合与 `json/`、`summary.cells[]` 完全一致；28 条命令的 `--out-json`、`--out-npz`、stdout、stderr 路径均唯一。

28 格均满足 `rc=0`、`validation_ok=1`、`stdout_json_fallback=false`。28 个 stderr 文件均为 160 bytes，内容仅为同一条 `LD_PRELOAD` Warning（时间戳不同）；独立扫描未发现 `Traceback`、`RuntimeError`、`AssertionError`、`ERROR` 或 `FAIL`。28 个 stdout 无 timeout、skip、fallback 或 Exception。

## 3. 环境与运行参数

| 项 | 值 |
|---|---|
| CANN | 9.3.0；inner version `V100R001C13B066` |
| CANN 路径 | `/home/developer/Ascend/cann-9.3.0` |
| 设备节点 | `/dev/davinci12`、`/dev/davinci13` |
| `npu-smi` | 25.5.5，Ascend910；`npu-smi info` rc=0 |
| Python | 3.12.9 |
| numpy | 2.5.5 |
| torch | 2.10.0+cpu |
| torch_npu | 2.10.0.post7 |
| 固定 lengths | `59,59,48,48,32,32` |
| warmup / iters | `2` / `5` |
| differential 阈值 | `1e-5` |
| 单格超时 | `1800` 秒 |

CANN 9.3.0 与历史报告中的 CANN 9.2.0 结果不混表；本轮所有 direct/lowered/auto 数据来自同一 clean run 与同一环境。

## 4. 权威运行命令

以下命令与 `summary.md` 第 8 行及 `summary.json.command` 完全一致。其工作目录为发布快照 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/src`：

```bash
scripts/bench_ai4s_openfold_ge_2x2.py --openfold-source /mnt/workspace/.ai4s_deps --fixture /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl --planner /mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/openfold_kge_planner_cli --warmup 2 --iters 5 --differential-threshold 1e-5 --cell-timeout-seconds 1800 --out-dir /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean --out-json /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean/summary.json
```

该命令是正式证据的审计记录；不要直接复用相同 `--out-dir/--out-json` 覆盖已接受证据。本地复现应使用后文复现章节中的 `/tmp` 输出路径。

## 5. 数值验证与 NPZ 独立复核

### 5.1 对 OpenFold CPU 参考的最大误差

direct 与 lowered 格对同一 OpenFold CPU reference 报告相同的观测误差：

| 模块 | CPU reference `max_abs_err` |
|---|---:|
| pair | `5.085021257400513e-07` |
| triangle | `5.047768354415894e-07` |
| attention | `5.066394805908203e-07` |
| evoformer_small | `3.814697265625e-06` |

这些值均低于矩阵 differential 阈值 `1e-5`。Adapter 内部的宽松 validation fail 线是 `0.05`；`0.05` 是门禁阈值，不是本轮实测精度声明，不能与上述观测误差混写。

### 5.2 direct vs lowered 差分

| 差分类别 | 组数 | 每组 compared 实例 | `max_abs_diff` | 阈值 | 结果 |
|---|---:|---:|---:|---:|---|
| manual differential | 12 | 6 | `0.0` | `1e-5` | 全部 `ok=true` |
| auto differential | 4 | 6 | `0.0` | `1e-5` | 全部 `ok=true` |

4 个 auto 格选择的策略均为 `padded_batch`，且 `planner.mapped_strategy` 与 cell 中记录的选择一致。manual differential 同时比较 group structure；auto differential 当前主要执行 NPZ 比较，没有额外的 group-structure 比较（Cursor M5，见第 9 节）。**【S1-DOC 口径说明（2027-01，后续状态，不改动 T5 `2c3032d` 历史记录）】** 此限定仅适用于 T5 matrix 驱动（`bench_ai4s_openfold_ge_2x2.py`）：其 auto 差分的 group-structure 比较后续项（M5）仍保留，不得声称 T5 matrix auto 已补结构比较。后续 OF-GE-Orch 驱动（`bench_ai4s_openfold_ge_orch.py`）的 manual/auto differential 均经 `build_differential_entry()` 做 group-structure 比较，正式 OF-GE-Orch 证据为 80/80 `structure_ok=true`；该 80/80 属于另一驱动/另一轮证据，不得错挂到本 T5 矩阵。

### 5.3 NPZ reload 方法

Cursor 审查没有只读取 `summary.md` 表格，而是用 numpy 重载全部 12 个 manual differential 组和 4 个 auto-vs-selected-direct 比较：

- NPZ key 为 `(strategy, instance_id, length)`，每组覆盖 6 个实例；
- `output` 与 `reference` 均为 `float32`；
- 四模块 L=59 样本的 output shape 均为 `(59, 59, 16)`；
- 全部 `max|direct.output - lowered.output| = 0.0`；
- missing file、extra key 等负例能使 comparator 返回 `ok=false`；未入 index 的 leftover 文件会被忽略且不影响比较，符合矩阵设计。

## 6. 完整计时表与口径

下列 12 行手工矩阵数值来自正式 `summary.md`（列顺序与小数格式按本表归一化）。时间单位均为 ms；`steady`、`graph_construct`、`lowering` 与 `kge_host_extra` 是对应 cell 的汇总值。

| module | strategy | rc D/L | validation D/L | CPU maxerr | direct steady | lowered steady | direct graph_construct | lowered graph_construct | lowered lowering.ms | NPZ compared | max diff | kge_host_extra_ms | status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pair | individual | 0/0 | 1/1 | 5.085021257400513e-07 | 0.9714 | 0.9734 | 6.5453 | 380.6191 | 3.525687 | 6 | 0.0 | 377.599487 | ok |
| pair | grouped_by_length | 0/0 | 1/1 | 5.085021257400513e-07 | 0.4837 | 0.4994 | 3.4946 | 396.8711 | 2.810309 | 6 | 0.0 | 396.18680900000004 | ok |
| pair | padded_batch | 0/0 | 1/1 | 5.085021257400513e-07 | 0.1859 | 0.1808 | 1.4604 | 364.539 | 2.351871 | 6 | 0.0 | 365.430471 | ok |
| triangle | individual | 0/0 | 1/1 | 5.047768354415894e-07 | 1.3936 | 1.4059 | 17.3628 | 380.1174 | 14.993822 | 6 | 0.0 | 377.748422 | ok |
| triangle | grouped_by_length | 0/0 | 1/1 | 5.047768354415894e-07 | 0.701 | 0.6768 | 9.2519 | 368.4769 | 42.833641 | 6 | 0.0 | 402.058641 | ok |
| triangle | padded_batch | 0/0 | 1/1 | 5.047768354415894e-07 | 0.2621 | 0.2667 | 3.2127 | 363.2909 | 10.06166 | 6 | 0.0 | 370.13986000000006 | ok |
| attention | individual | 0/0 | 1/1 | 5.066394805908203e-07 | 1.9352 | 1.8791 | 19.9603 | 391.1224 | 43.486416 | 6 | 0.0 | 414.64851600000003 | ok |
| attention | grouped_by_length | 0/0 | 1/1 | 5.066394805908203e-07 | 1.1417 | 1.1172 | 9.7434 | 367.2118 | 17.218798 | 6 | 0.0 | 374.68719799999997 | ok |
| attention | padded_batch | 0/0 | 1/1 | 5.066394805908203e-07 | 0.8841 | 0.8478 | 3.4854 | 365.5313 | 12.940172 | 6 | 0.0 | 374.986072 | ok |
| evoformer_small | individual | 0/0 | 1/1 | 3.814697265625e-06 | 1.4373 | 1.3853 | 16.1889 | 378.1374 | 17.195508 | 6 | 0.0 | 379.14400800000004 | ok |
| evoformer_small | grouped_by_length | 0/0 | 1/1 | 3.814697265625e-06 | 0.7841 | 0.7328 | 8.2487 | 370.2343 | 12.447652 | 6 | 0.0 | 374.43325200000004 | ok |
| evoformer_small | padded_batch | 0/0 | 1/1 | 3.814697265625e-06 | 0.3557 | 0.3461 | 3.4159 | 362.5986 | 10.087661 | 6 | 0.0 | 369.270361 | ok |

### Auto 表

| module | selected strategy | rc | validation | CPU maxerr | steady ms | auto differential | max diff | status |
|---|---|---:|---:|---:|---:|---|---:|---|
| pair | padded_batch | 0 | 1 | 5.085021257400513e-07 | 0.1846 | true | 0.0 | ok |
| triangle | padded_batch | 0 | 1 | 5.047768354415894e-07 | 0.2659 | true | 0.0 | ok |
| attention | padded_batch | 0 | 1 | 5.066394805908203e-07 | 0.8498 | true | 0.0 | ok |
| evoformer_small | padded_batch | 0 | 1 | 3.814697265625e-06 | 0.3432 | true | 0.0 | ok |

### 6.1 计时语义

- `steady`：每个 group 在 2 次 warmup 后测量 5 次 `run_graph_with_stream_async + stream.synchronize()`，取中位数；cell 表中的 `steady_median_ms_sum` 再对该策略的 groups 求和。它是稳态执行口径，不包含 validation、NPZ 写盘或输出转换。
- `graph_construct`：构造 Python/GE graph 对象的时间。direct 走 legacy `build_graph`；lowered 走 ScenarioPlan descriptor 到 `build_lowered_graph`。该值按 group/batch 求和，属于一次性构图成本。
- `graph_build`：`Session(...)` 创建与 `Session.add_graph(...)` 的时间，和 `graph_construct` 分开记录。正式 cell JSON 中 direct 12 格的 `graph_build_ms_sum` 范围为 4.0383–22.9315 ms，lowered 12 格为 4.181–720.5915 ms；例如 pair/individual 样本的 `graph_build_ms` 约 700.2792 ms。它不能并入 steady ms。
- `lowering.ms`：Python 侧 ScenarioPlan JSON 解析、校验、batch 规划与 lower 成 GE descriptor 的耗时，仅 lowered 路径有值。
- `input_h2d_ms` / `d2h_ms`：lowered adapter 分段记录的输入 tensor 准备/上传和输出 `to_host`、`np.asarray`、reshape 耗时；direct legacy adapter 对应汇总字段为 null。它们位于稳态计时循环之外，不应与 steady 相加后称为稳态性能。
- `kge_host_extra_ms`：矩阵驱动按 `lowering_ms + lowered graph_construct_ms_sum - direct graph_construct_ms_sum` 计算的 Host 构图额外开销估计，用于解释一次性 Host 成本，不是同策略 steady-state 加速比。

因此，约 363–397 ms 的 lowered construct 与最高数百 ms 的 Session/add_graph 成本均应按冷启动/一次性构图口径阅读；本轮 steady 数据没有显示同策略 lowered 相对 direct 的显著回归，但本报告也不据此声称运行时加速。

## 7. 独立 Host 复验

Cursor 审查在 `/tmp/cursor-of-ge-t5/` 独立编译 planner，并设置 `PYTHONDONTWRITEBYTECODE=1`、`PYTHONPYCACHEPREFIX=/tmp/cursor-of-ge-t5/pycache`。`/tmp/cursor-of-ge-t5/host-rcs.txt` 记录：

```text
lowering_rc=0
build_rc=0
matrix_rc=0
dryrun_rc=0
e2e_help_rc=0
matrix_help_rc=0
git_diff_check_rc=0
git_status_rc=0
```

关键 Host 命令与日志：

| 命令 | rc | 日志/证据 |
|---|---:|---|
| `python3 scripts/test_openfold_ge_lowering.py --planner /tmp/cursor-of-ge-t5/openfold_kge_planner_cli` | 0 | `/tmp/cursor-of-ge-t5/lowering.log` |
| `python3 scripts/test_openfold_ge_build.py --planner /tmp/cursor-of-ge-t5/openfold_kge_planner_cli` | 0 | `/tmp/cursor-of-ge-t5/build.log` |
| `python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/cursor-of-ge-t5/openfold_kge_planner_cli` | 0 | `/tmp/cursor-of-ge-t5/matrix.log` |
| `python3 scripts/bench_ai4s_openfold_ge_2x2.py --dry-run ... --out-json /tmp/cursor-of-ge-t5/dryrun-summary.json` | 0 | `/tmp/cursor-of-ge-t5/dryrun-summary.json` |
| `python3 scripts/bench_ai4s_openfold_kge_bound_e2e.py --help` | 0 | `/tmp/cursor-of-ge-t5/e2e-help.log` |
| `python3 scripts/bench_ai4s_openfold_ge_2x2.py --help` | 0 | `/tmp/cursor-of-ge-t5/matrix-help.log` |

Matrix 测试的关键 PASS 为 `cells=28 manual=24 auto=4`，并覆盖 `label_gates`、`json_fallback`、`npz_comparator`、`structure`、`metrics`、`summary` 与 `e2e_helpers`。dry-run 结果为 `dry_run=true`、`ok=true`、`expected_cells=28`、`planned_commands=28`、`cells=[]`，且不创建 `json/` 或 `npz/`，可与真机结果明确区分。

## 8. 复现方法

以下命令从仓库根目录运行。Host 测试不需要 NPU；完整矩阵需要可见 `/dev/davinci*`，否则驱动 preflight 返回 2。所有新产物均写入 `/tmp`，不要写入正式证据根或源码树。

### 8.1 编译 planner 并运行 Host 测试

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp \
  -o /tmp/openfold_kge_planner_cli

source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"

python3 scripts/test_openfold_ge_lowering.py \
  --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_build.py \
  --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_2x2_matrix.py \
  --planner /tmp/openfold_kge_planner_cli
```

无设备时可先运行 dry-run 规划检查：

```bash
python3 scripts/bench_ai4s_openfold_ge_2x2.py \
  --openfold-source /mnt/workspace/.ai4s_deps \
  --fixture /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl \
  --planner /tmp/openfold_kge_planner_cli \
  --dry-run \
  --out-json /tmp/of_ge_2x2_dryrun.json
```

### 8.2 真机矩阵（输出到 `/tmp`）

```bash
source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
export OF=/mnt/workspace/.ai4s_deps
export FX="$OF/tests/test_data/features.pkl"
mkdir -p /tmp/of-ge-2x2-repro

python3 scripts/bench_ai4s_openfold_ge_2x2.py \
  --openfold-source "$OF" \
  --fixture "$FX" \
  --planner /tmp/openfold_kge_planner_cli \
  --warmup 2 \
  --iters 5 \
  --differential-threshold 1e-5 \
  --cell-timeout-seconds 1800 \
  --out-dir /tmp/of-ge-2x2-repro \
  --out-json /tmp/of-ge-2x2-repro/summary.json
```

若使用其他 CANN、fixture 或设备，请在报告中另行记录环境，不能与本轮 CANN 9.3.0 结果混表。正式证据根中的 release planner 与 summary 哈希只用于审计，复现实验不应覆盖该目录。

## 9. 边界、已知非阻塞项与 T6 影响

### 9.1 验证边界

- 输入固定为 `features.pkl` 的六长度 `59,59,48,48,32,32`，计时固定为 `warmup=2`、`iters=5`；不能外推为任意长度、任意 warmup/iters 下的通用性能结论。
- 真机只覆盖 CANN 9.3.0 与 `/dev/davinci12`、`/dev/davinci13` 所在环境；未在 CANN 9.2.0 或其他 Ascend 型号上重跑。
- A13 的 `N=1`、`N=8`、`N=59`、`[59,8]`、`[8,8,8]` 等 mask/shape 边界不在本轮 28 格内。
- e2e 的全独特长度退化场景（grouped 退化为 individual）未被本轮固定重复长度 fixture 覆盖。
- `summary.json` 无显式 git SHA 字段；身份依赖 release 快照、`RELEASE.txt` 与脚本哈希。
- 本轮没有复制原始 `summary.json`、NPZ 或日志进入 git；仓库只保存本报告与摘要级数字。

### 9.2 Cursor 记录的 Minor 后续项

- **M1**：若 `validation_semantic` tag 被剥离，且同时篡改 unflatten target 与 primitive shape，Host 门禁仍有 residual hole；生产 lowering 会打 tag，当前真实 descriptor 全部通过。后续应传播输出形状、拒绝未知 semantic 并补充反例。
- **M2**：e2e 使用 `mapped_strategy` 索引 `results`，adapter 使用 `strategy_inferred` 作为 key；全独特长度导致 grouped 退化时可能触发 key 不一致。当前重复长度 fixture 未触发。
- **M3**：矩阵负例主要覆盖 helper 与 monkeypatch，尚缺少用真实子进程验证 timeout、缺 cell JSON、rc!=0 的端到端缩小矩阵测试。
- **M4**：pair/triangle direct adapter 在 validation 失败时仍可能返回 rc=0；矩阵驱动独立检查 JSON `validation_ok`，本轮未触发。后续应与 attention/evo adapter 的失败 exit 1 对齐。
- **M5**：auto differential 只做 NPZ compare，不执行 manual 路径中的额外 group-structure compare；本轮 4 个 auto 的 NPZ/JSON 结构一致。

> **后续状态注记（S1-DOC 文档勘误，2027-01；保留 T5 `2c3032d` 历史快照与上述原始 M4/M5 条目原文，不删除、不重写）**
>
> - **M4 已在 T5 之后修复（O2-M3/O2-F1）**：T5 `2c3032d` 历史快照中，上文 M4 的范围仅指 pair/triangle 共用的 `scripts/ge_openfold_adapter.py`：它在 validation 失败写出 JSON 后仍可能 rc=0；当时 `scripts/ge_openfold_attention_adapter.py` 与 `scripts/ge_openfold_evoformer_small_adapter.py` 尾部已按 `validation_ok` 执行 `sys.exit(0 if res['validation_ok'] else 1)`。因此上文 M4 是该时点范围准确的真实记录，不应改写为“三个 adapter 当时均有相同 rc=0 缺陷”，也不应改写为“T5 时已统一修复”。后续 O2-M3/O2-F1 已在三个 direct adapter 统一 `_validation_exit()`：仅当顶层 `validation_ok` 字段明确为 false/0 时，在 JSON 写出、stdout 打印与 `GeApi.ge_finalize()` 完成后向 stderr 输出 `validation failed: ...` 并以 rc=1 退出；`validation_ok` 缺失/`None`/true 不误判。O2-F1 新增 H16（`test_direct_adapter_validation_exit`，以 AST+exec 覆盖三个 direct adapter 的 validation 失败 rc=1/stderr 与未执行不误判），该契约由后续 S1 Host 复验覆盖。
> - **M5 必须区分驱动**：上文 M5 针对 T5 matrix 驱动（`bench_ai4s_openfold_ge_2x2.py`），其 auto 差分仍主要是 NPZ compare，该 T5 后续项继续保留。后续 OF-GE-Orch 驱动（`bench_ai4s_openfold_ge_orch.py`）的 manual/auto differential 都通过 `build_differential_entry()` 执行 group-structure 比较；OF-GE-Orch 正式证据为 80 个 differential、80/80 `structure_ok=true`（见 [OF-GE-Orch 中文报告](openfold_ge_orch_benefit.md) 与 [English report](en/openfold_ge_orch_benefit.md)），不得把该 80/80 倒灌为本 T5 矩阵（T5 为 12 manual + 4 auto 共 16 个差分组）已完成 auto 结构比较。

### 9.3 Nit 后续项

- **N1**：`summary.json` 的 `cells[].path` 使用短标签 `direct`/`lowered`，完整 path 保存在 cell JSON。
- **N2**：`plan_ok` 当前在计划非法时会提前抛错，成功摘要中恒为 `true`，不能单独表示计划被复核。
- **N3**：NPZ comparator 比较 key、shape 与数值，但不比较 dtype；本轮全部为 `float32`。
- **N4**：matrix 测试的 PASS 字符串无条件包含 `preflight_exit2=1`；无设备环境会实际执行该分支，有设备环境需注意文案含义。
- **N5**：summary 缺少显式 git SHA，已在本报告用完整 commit、release 快照与哈希补齐审计链。

### 9.4 T6 文档影响

- 新增本中文报告与 [英文完整翻译](en/openfold_ge_2x2_validation.md)，并在 [英文报告索引](en/README.md) 增加入口。
- 根目录 `README.md` 与 `README_EN.md` 更新 OF-GE-2x2 完成状态、报告链接与 T2/T3/T5 Host 测试命令。
- `.gitignore` 精确忽略 `cpp/adapters/ai4s/openfold_kge_planner_cli` 本地构建产物；不移除任何已跟踪二进制。
- 同一 T6 变更集已更新 `website/docs/` 下 14 个中英文页面；不提交生成的 `website/site/` 与 `website/node_modules/`。

## 10. 最终判定与发布建议

独立 Host 复验 rc=0，正式 NPU 证据的哈希、计数、身份、日志、NPZ reload 与差分结果一致；28/28 格成功，manual/auto differential 均为 `0.0`。Cursor 报告给出的 blocker=0、major=0、minor=5、nit=5 不阻塞 T6 文档同步。

**最终建议：SHIP。** 可将本报告作为 OF-GE-2x2 strict OpenFold GE 2×2 矩阵的正式验证记录随 T6 文档发布；M1–M5、N1–N5 与 A13/全独特长度覆盖应作为后续加固和扩展项跟踪，不应在文档中表述为已完成的通用边界验证或 steady-state 加速结论。
