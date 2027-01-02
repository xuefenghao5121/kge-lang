# OF-GE-Orch：OpenFold GE 编排收益归因报告（CANN 9.3.0 真机，5 轮 ABBA 配对）

- 报告日期：2027-01-01
- 仓库分支：`xuefenghao5121/of-ge-2x2`
- 基线 Commit：`a4d78aee9d646b091ff0edc8c923fea952c441a8`（dirty worktree snapshot，见 §2.2）
- 结果 Schema：`of_ge_orch_benefit_v1`；账本 Schema：`of_ge_orch_relation_ledger_v1`
- 证据生成时间（UTC）：`2027-01-01T06:31:21.884619+00:00`
- 正式证据根（仓库外，只读）：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae`
- 7 变体单轮 smoke+ 门禁（仓库外，只读，不作正式统计来源）：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae`
- 设计口径：[docs/design/of_ge_orchestration_benefit.md](../docs/design/of_ge_orchestration_benefit.md)（下称 O0 设计）；前置 T5 证据与报告：[reports/openfold_ge_2x2_validation.md](openfold_ge_2x2_validation.md)、[reports/en/openfold_ge_2x2_validation.md](en/openfold_ge_2x2_validation.md)
- 英文对应报告：[reports/en/openfold_ge_orch_benefit.md](en/openfold_ge_orch_benefit.md)

> **一句话结论**：140 格 ABBA 配对实验证明 KGE+GE lowered 与 legacy GE direct 在输出上逐位等价（80/80 差分、480 对 direct↔lowered NPZ 文件（80 组 × 6 实例，对应 3,360 次数组级数值比较）的 direct-vs-lowered 最大绝对差为 `0.0`）、在 steady 时间上平价（12 组同策略 parity 中位数 0.99871–1.00940）；KGE auto 在 20/20 auto 格选择 `padded_batch`，round-median decision regret 接近 0（四个模块中位数 −0.0077 至 +0.0005 ms），但全部 paired series 为 n=5 低置信；物理分组带来的约 2×/6× steady 收益同样可由人工 direct 策略取得，**不可归因于 KGE 编排**，当前不能声称端到端 KGE 加速。

## 1. 执行摘要

本轮在 CANN 9.3.0 真机、固定六实例 fixture 上运行 `scripts/bench_ai4s_openfold_ge_orch.py`（schema `of_ge_orch_benefit_v1`）：4 个模块（`pair`、`triangle`、`attention`、`evoformer_small`）× 7 个变体 × 5 轮 ABBA = **140 个 cell**（每模块每轮 7 格），以及 80 个 differential（60 个同策略 manual + 20 个 auto-vs-selected-direct）。顶层结果为 `ok=true`、`expected_cells=140`、`passed_cells=140`、`failed_cells=0`、`timeout_cells=0`、`label_gate_failed_cells=0`、`ledger_gate_failed_cells=0`、`failures=[]`，`orch.exit=0`、`matrix.exit=0`。

诚实的核心结论如下：

1. **输出等价**：80/80 差分全部通过，480 对 direct↔lowered NPZ 文件（80 组 × 6 实例；每对含 7 个数值数组，合计 3,360 次数组级数值比较，另有 1 个字符串数组不纳入数值比较）的 `max_abs_diff=0.0`，key/shape 全部匹配；manual 与 auto 差分都做了 group-structure 比较且全部通过。对 OpenFold CPU 参考的全局最大观测绝对误差为 `3.814697265625e-06`（evoformer_small），其余模块为 `5.047768354415894e-07`–`5.085021257400513e-07`；adapter 宽松失败阈值 `0.05` 是门禁而非实测精度。
2. **稳态平价，不是 KGE 加速**：同策略 direct vs KGE+GE lowered 的 `same_strategy_parity` 中位数为 0.99871–1.00940（n=5），各轮离散已覆盖点估计偏差；同策略 lowering 没有带来有意义的 steady 增益或回退。`ge_naive_individual` → `grouped_by_length` → `padded_batch` 的约 2×/6× steady 下降在 legacy direct 路径同样存在（`strategy_gain` 中位数 2.0003–2.0017 与 5.9427–6.0093），属于**物理分组/批处理策略收益，不可归因于 KGE 编排**。
3. **自动决策近零遗憾，但低置信**：KGE auto 在 20/20 auto cell 都选择 `padded_batch`，与三个人工 direct 变体中的当轮最优一致；`decision_regret_ms`（auto − 当轮最优 direct manual）中位数为 pair `+0.0004`、triangle `−0.0006`、attention `−0.0077`、evoformer_small `+0.0005` ms。这些差异相对约 0.92 ms 的 padded steady 量级极小，且 60 个 paired series 全部 `low_confidence=true`（`n=5`、`n_samples=5`），负值只表示该配对轮 auto 略快，**不证明稳健加速**。planner CostModel 常数按 ACLNN 标定，在 GE 上的选择质量属于借用。
4. **Host 额外成本为正且被单列**：按 `disjoint_top_level_v2` 口径，KGE 同策略相对 direct 的 `kge_host_extra_ms` 中位数为 pair `+9.281`–`+13.021`、triangle `+26.486`–`+36.613`、attention `+36.853`–`+77.138`、evoformer_small `+26.856`–`+45.959` ms。两个负值极值（evoformer grouped round 3 `−493.7909 ms`、evoformer individual round 5 `−38.3276 ms`）由 direct 侧一次性 `graph_build_ms_sum` 异常尖峰主导，是 Host 计时噪声，**不能据此声称 KGE 节省 Host 成本**。
5. **窗口纪律**：Host prepare、cold、H2D/D2H、validation、adapter_e2e 都位于 steady 计时之外，**不得与 steady 相加后声称端到端加速**。本轮没有实现或验证 `kge_ge_cached_async`（plan/graph/session cache 与异步 overlap），也未测试更大规模/真实端到端 OpenFold；阶段二工作见 §9.3。

## 2. 证据身份与复现命令

### 2.1 身份与完整性

| 项 | 值 |
|---|---|
| 记录 commit | `a4d78aee9d646b091ff0edc8c923fea952c441a8` |
| dirty 标记 | `git_dirty=true`；driver 记录 `git_dirty_files` 长度 18（列表见 §2.2） |
| 发布快照 | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae`（CPU 侧同步视图为 `SNAPSHOT.txt` 与 `src/`；NPU 运行主机同一路径还包含编译产物 `openfold_kge_planner_cli`，见 §2.3） |
| 证据根 | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae` |
| 驱动 | `scripts/bench_ai4s_openfold_ge_orch.py`；schema `of_ge_orch_benefit_v1` |
| 锁与退出码 | `orch.lock`（0 bytes，单实例 flock）；`orch.exit=0`；`matrix.exit=0`；`console.log` 记录 `ok=true`、140 cells、0 failed、80 differentials |
| 摘要哈希与大小 | `summary.json` 3,484,527 bytes，sha256 `c1c6117633aa0f71cd09f2babbed9f237146db3cb79a54be1d8a38d387234e2a`；`summary.md` 146,870 bytes，sha256 `652894750c12bb1bba4c6b6f3e1c78c0f53149229a799aae62318715e91a6dde`；`sha256-manifest.txt` 1,708 行，sha256 `5acd5d01d482744239a89bfc2086925feed54d19770ae4b797c8391c11bde766` |
| 产物计数 | `json/` 140、`logs/` 280（140×2）、`plans/` 80、`descriptors/` 80、`ledgers/` 140、NPZ 840 个 + 140 个 `index.json`（NPZ 目录共 980 个文件）、manifest 1,708 行 |
| 运行身份核对 | 发布快照 `src/` 下 8 个关键脚本（driver、ledger、timing、scenario adapter、三个 legacy adapter、lowering）与当前 worktree 的 sha256 逐一相同 |

### 2.2 dirty snapshot 披露

本次运行**不是 clean tagged release**：commit `a4d78ae` 被 18 个 dirty worktree 条目覆盖后打成发布快照。`summary.json -> git_dirty_files` 的 18 项为：

```text
 M scripts/ge_openfold_adapter.py
 M scripts/ge_openfold_attention_adapter.py
 M scripts/ge_openfold_evoformer_small_adapter.py
 M scripts/ge_openfold_scenario_adapter.py
 M scripts/kge_ge_lowering.py
?? docs/design/of_ge_orchestration_benefit.md
?? docs/runbooks/
?? fusion_result.json
?? reports/orca_of_ge_2x2_retrospective.md
?? reports/orca_of_ge_orch_o2_f1_remediation.md
?? reports/orca_of_ge_orch_o2_pre_npu_review.md
?? scripts/bench_ai4s_openfold_ge_orch.py
?? scripts/ge_openfold_timing.py
?? scripts/of_ge_orch_ledger.py
?? scripts/orca_workflow_status.py
?? scripts/test_of_ge_orch_ledger.py
?? scripts/test_openfold_ge_orch.py
?? scripts/test_orca_workflow_status.py
```

`SNAPSHOT.txt` 的 `git status --short` 段落记录了其中 17 项（不含运行期间出现的未跟踪 `fusion_result.json`）；`fusion_result.json` 当前也不在 worktree 中。报告以 `summary.json` 的 18 项记录为准并保留该差异披露（另见 §8.4）。

### 2.3 环境

| 项 | 值 |
|---|---|
| CANN | 9.3.0，inner version `V100R001C13B066`；`/home/developer/Ascend/cann-9.3.0` |
| Python | `/opt/buildtools/python-3.12.9/bin/python3`，3.12.9 |
| 依赖 | numpy 2.5.5、torch 2.10.0+cpu、torch_npu 2.10.0.post7 |
| NPU | `npu-smi 25.5.5`，Ascend910，设备 `/dev/davinci4`、`/dev/davinci5` |
| Preflight | planner/fixture/openfold-source/cann/npu 全部 `exists=true`、`ok=true`；`python_version_ok=true` |
| fixture / source | `/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl`；`/mnt/workspace/.ai4s_deps` |

**证据身份与 CPU/NPU 文件系统边界披露**：运行记录（`environment.json`、`summary.json.config.argv`、`resource_preflight`）把 planner 指向 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae/openfold_kge_planner_cli`，运行时 preflight 记录该路径 `exists=true`、`executable=true`，与运行证据一致。CPU Pod 与 NPU Pod 的 `/mnt/workspace` 目录树**并不共享**：部署通过选择性 `rsync` 将证据与源码同步到 NPU 主机，planner 在 NPU 侧 release 根下编译；本轮协调者只拉取了证据 `--pull-dir`，未拉取编译产物，因此本地 CPU worktree 视角下该 release 根只看到 `SNAPSHOT.txt` 与 `src/`。协调者在 NPU 主机用 `/usr/local/bin/remote_tool.sh exec --no-sync` 复核：`$REL/openfold_kge_planner_cli` 仍存在（`-rwxrwxr-x`，383,112 bytes），sha256 为 `8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c`，与已知快照 planner 哈希一致。**这不是 missing-artifact 证据异常，不列为 O5 未解决问题。** 复现时仍应在执行 benchmark 的机器上从源码把 planner 编译到 `/tmp`（见 §2.4）。

### 2.4 权威运行命令与复现

运行记录（`summary.json.command`，工作目录为发布快照 `src/`）为：

```bash
scripts/bench_ai4s_openfold_ge_orch.py \
  --modules pair,triangle,attention,evoformer_small \
  --rounds 5 --warmup 2 --iters 5 \
  --lengths 59,59,48,48,32,32 \
  --cell-timeout-seconds 1800 \
  --differential-threshold 1e-5 \
  --planner /mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae/openfold_kge_planner_cli \
  --openfold-source /mnt/workspace/.ai4s_deps \
  --fixture /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl \
  --out-dir /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae \
  --out-json /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae/summary.json \
  --require-npu
```

该命令是正式证据的审计记录；**不要复用相同 `--out-dir/--out-json` 覆盖已接受证据**。复现时请写入新的 `/tmp` 目录，并先从当前源码在 `/tmp` 编译 planner。编译与 Python 复现命令应在包含 `cpp/` 与 `scripts/` 的源码根目录下执行：当前 worktree 根目录，或使用远端发布快照时 `$REL/src`（`$REL=/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae`）。发布外层根目录 `$REL` 包含 `SNAPSHOT.txt`、`src/` 与编译好的 planner，但它本身不是 `cpp/...` 路径的源码根目录；新编译的二进制写入 `/tmp`，不要覆盖发布二进制或正式证据。

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli

source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
export OF=${OF:-/mnt/workspace/.ai4s_deps}
mkdir -p /tmp/of-ge-orch-repro

python3 scripts/bench_ai4s_openfold_ge_orch.py \
  --modules pair,triangle,attention,evoformer_small \
  --rounds 5 --warmup 2 --iters 5 \
  --lengths 59,59,48,48,32,32 \
  --cell-timeout-seconds 1800 --differential-threshold 1e-5 \
  --planner /tmp/openfold_kge_planner_cli \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --out-dir /tmp/of-ge-orch-repro \
  --out-json /tmp/of-ge-orch-repro/summary.json \
  --require-npu
```

### 2.5 smoke+ 冒烟门禁

`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae` 为 `pair` 模块 7 变体、1 轮、warmup=2/iters=5 的 smoke+ 运行：`ok=true`、7/7 cells 通过、0 failed/timeout/label/ledger gate 失败、4 个差分（3 manual + 1 auto）`max_abs_diff=0.0`、7 份 ledger、4 份 plan/descriptor、42 个 NPZ + 7 个 `index.json`、93 行 manifest；15 个 paired series 全部 `low_confidence=true`（n=1）。它用于验证 7 变体链路、差分与配对统计可用，**不作为正式 5 轮统计来源**。

## 3. 实验设计与七变体 / ABBA / 140 cells / 80 differentials

### 3.1 七变体与公平配对

| 变体 id | 代码路径 | 策略来源 | 分组来源 | 角色 | 可归因 KGE |
|---|---|---|---|---|---|
| `ge_naive_individual` | legacy adapter + `--manual-strategy individual` | 人工（最朴素） | Python `legacy_groups()` | **主 before 基线** | 否 |
| `ge_manual_grouped_by_length` | legacy adapter + `--manual-strategy grouped_by_length` | 人工 | Python `legacy_groups()` | 策略消融 | 否 |
| `ge_manual_padded_batch` | legacy adapter + `--manual-strategy padded_batch` | 人工 | Python `legacy_groups()` | **人工物理策略上限消融**，不是产品主基线 | 否 |
| `kge_ge_manual_individual` | scenario adapter + `--manual-strategy individual` | planner `--strategy` 强制 | `ScenarioPlan.groups` → `plan_batches` | 隔离计划/lowering/构图成本与等价性 | 仅 Host 准备段 |
| `kge_ge_manual_grouped_by_length` | scenario adapter + `--manual-strategy grouped_by_length` | planner `--strategy` 强制 | 同上 | 同上 | 仅 Host 准备段 |
| `kge_ge_manual_padded_batch` | scenario adapter + `--manual-strategy padded_batch` | planner `--strategy` 强制 | 同上 | 同上 | 仅 Host 准备段 |
| `kge_ge_auto` | scenario adapter + `--auto` | planner CostModel 自动 | 同上 | **KGE 编排方案** | 自动决策 + 合法性/指纹保证 |

`ge_naive_individual` 被选作主 before 基线，符合仓库既有方法学（不把人工 padded/grouped runner 当主 before 基线）；`ge_manual_padded_batch` 只是人工物理策略上限消融，不能用来声称 KGE 独有收益。三条 legacy adapter 默认的不带 `--manual-strategy` 的三策略扫描模式（`mode="direct"`）不被 driver 接受；本实验所有 direct 格都显式指定单一策略。

### 3.2 ABBA 与规模

- 4 模块 × 7 变体 × 5 轮 = **140 cells**，每格一个独立 subprocess；`--warmup 2 --iters 5`、lengths `59,59,48,48,32,32`、cell timeout 1800 s、differential threshold `1e-5`、`--require-npu`、`--enable-npz`（默认开启）、单实例 flock。
- 模块内变体顺序固定为同策略 direct/lowered 相邻：`ge_naive_individual`, `kge_ge_manual_individual`, `ge_manual_grouped_by_length`, `kge_ge_manual_grouped_by_length`, `ge_manual_padded_batch`, `kge_ge_manual_padded_batch`, `kge_ge_auto`。
- 5 轮的实际顺序为 **forward, reverse, reverse, forward, forward**（`summary.rounds`），即按设计 `r % 4 ∈ {0,1}` 正序、`∈ {2,3}` 逆序的 ABBA 轮换（变体序列与模块序列同时反转）。
- 每格立即运行 label gate 与 ledger gate：140/140 cell `label_gate.ok=true`、`ledger_gate.ok=true`；140/140 `rc=0`、`timed_out=false`、`status=ok`、`validation_ok=1`、`top_validation_ok=1`。
- **80 differentials** = 60 个 `manual_same_strategy`（4 模块 × 3 策略 × 5 轮）+ 20 个 `auto_vs_selected_direct`（4 模块 × 5 轮）；每组比较 6 个实例 → 共 **480 对 direct↔lowered NPZ 文件**（配对比较数，不是 960 个不同 NPZ 文件；正式 run 的 `npz/` 实有 840 个 `.npz`，部分 direct 输出在 manual/auto 中复用）。每个 NPZ 含 7 个数值数组，因此 480 对对应 **3,360 次数组级数值比较**；另有 1 个字符串数组（`strategy`）不纳入数值 max-abs-diff。manual 与 auto 差分都包含 group-structure 比较（`ignored_order=true`），全部 `structure_ok=true`。

## 4. 关系账本摘要

### 4.1 两种账本来源与计数

全部 140 份 ledger 的 `schema` 均为 `of_ge_orch_relation_ledger_v1`。注意：每份 ledger 文件（`ledgers/*.ledger.json`）顶层并**不**自带 `gate_ok` 字段；140/140 的 gate 结果位于聚合摘要 `summary.json -> ledgers[].gate_ok` 与 `summary.json -> cells[].ledger_gate.ok`（两处均为 140/140 `true`）：

- `kge_scenario_plan`（80 份，`path=kge_ge_lowered`，`progressive_plan_verified=1`）：包含 plan JSON、descriptor、primitive/semantic/execution 计数、完整 `lowering_map` 与 `plan_identity`；
- `observational_legacy_ge`（60 份，`path=ge_direct_baseline`，`progressive_plan_verified=0`）：不含 KGE IR，`primitive_relations_summary=null`、`semantic_groups_summary=null`、`plan_identity=null`、`lowering_map=null`，但包含 execution groups、members、graph nodes 与 `source_refs`（运行时 AST 解析 `legacy_groups`/`run_group`/`build_graph` 行号）。legacy 账本中 primitive/semantic 为 0 是**预期的 schema/source 差异，不是 KGE 关系提取失败**。

每模块每轮（同一模块/变体的 5 轮计数完全一致）**每 cell** 计数如下；`members` 在所有格均为 6：

| module | L0 primitives | semantic groups（ind / group / pad；auto 同 pad） | execution groups（ind / group / pad；auto 同 pad） | padding_elements（ind / group / pad） | graph nodes direct（ind / group / pad） | graph nodes KGE（ind / group / pad） |
|---|---:|---|---|---|---|---|
| pair | 24 | 24 / 12 / 4 | 6 / 3 / 1 | 0 / 0 / 7268 | 54 / 27 / 9 | 54 / 27 / 9 |
| triangle | 108 | 108 / 54 / 18 | 6 / 3 / 1 | 0 / 0 / 7268 | 210 / 105 / 35 | 210 / 105 / 35 |
| attention | 168 | 168 / 84 / 28 | 6 / 3 / 1 | 0 / 0 / 7268 | 270 / 135 / 45 | 288 / 144 / 48 |
| evoformer_small | 126 | 126 / 63 / 21 | 6 / 3 / 1 | 0 / 0 / 7268 | 192 / 96 / 32 | 228 / 114 / 38 |

- L0 每实例 primitive 数：pair 4、triangle 18、attention 28、evoformer_small 21（合计 24/108/168/126，对应六实例）。
- **语义关系组 vs 物理执行组必须区分**：semantic groups 来自 `ScenarioPlan.groups[]`（按 role/策略聚合的合法关系集合）；execution/physical groups 来自 `plan_batches()`（KGE）或 legacy 的 `legacy_groups()`（direct），对应一次 GE Graph/Session/run 的 batch。不得把每个 semantic group 称为 batch/执行组。
- 140 份 ledger 的 gate 计数求和为：primitive_relations 8,520、semantic_groups 3,905、execution_groups 420、members 840、graph_nodes 13,200、padding_elements 436,080。其中每个 padded/auto cell 的 `padding_elements=7268`；跨 60 个 padded/auto cell 合计 436,080（其中 KGE padded+auto 40 cell 合计 290,720）。**注**：协调者证据摘要中「5 轮 padded/auto padding 合计 36,340」无法由 140 份 ledger 复算；36,340 恰等于单个模块单一 padded 变体 5 轮之和（5 × 7,268），本报告以原始 ledger 复算值为准（另见 §8.4）。

### 4.2 padding、图节点与 plan/descriptor 证据

- `padding_elements` 按 `N²` 空间元素计（`unit=space_elements`，不含 batch 维与 `c_z` 通道）：T5 同向量下 `valid_elements = 2·59² + 2·48² + 2·32² = 13,618`；padded 组 `N=59, B=6`，`padding_elements = 6·59² − 13,618 = 7,268`，`padding_ratio = 7,268 / 20,886 = 0.34798429570046924`；grouped/individual 的 `padding_elements=0`。
- **图节点不是提交数**：adapter 可观测的最小下发单位是每个执行组每次迭代一次 `Session.run_graph_with_stream_async`；GE 内部 kernel launch 数不可观测、不声明。KGE lowering 会在 attention/evoformer_small 插入通用 rank 对齐的 `Reshape` 视图节点：attention padded 48 vs direct 45、evoformer_small padded 38 vs direct 32，差值全部是 `Reshape`（48 vs 45、38 vs 32）；pair padded 9 = 9、triangle padded 35 = 35。尽管视图节点数不同，全部 80 组差分仍为 `0.0`。
- **计划与描述符已持久化**：80 份 `plans/`、80 份 `descriptors/`、80 份 KGE ledger 形成可回溯链。以 `pair` padded 为例，`plan_identity.content_fingerprint=15724832207615420054`、`legacy_fingerprint=11947875261119924313`、`verified=1`、`progressive_plan_verified=1`、`strategy=padded`、`mapped_strategy=padded_batch`、`cxx_reverify="n/a"`（`--auto`/`--manual-strategy` 模式下 plan 由同一 planner 子进程导出，不做额外 `--plan-json` 复核）；`lowering_map` 4 条覆盖 4 个 layer，每条 `primitive_ids` 含全部 6 个成员。
- 建模边界：OpenFold primitive 的 `reads` 恒为空（`primitive_relations_summary.reads_nonempty=0`），读写冲突检测只覆盖 `writes`；不得声称做了读写冲突检测。

## 5. 计时表（窗口边界）

### 5.1 窗口定义

- **steady（`steady_median_ms_sum`）**：同进程 `--warmup 2` 后每次 `run_graph_with_stream_async + synchronize` 重复 `--iters 5` 取中位数，再按执行组求和。只含**图执行 + stream sync**；权重/输入准备、plan/lowering、GraphBuilder 构图、Session/`add_graph`、Session 销毁、H2D/D2H、输出转换、validation、NPZ 写盘均在计时外。本报告的「轮中位数」＝5 轮各自该 cell 的 `steady_median_ms_sum` 取中位数，范围＝5 轮 min/max。
- **cold（`cold_ms_sum`）**：图构建后首次 `run + synchronize`，不含 H2D；包含首次执行/runtime/进程行为，不能当作模型计算加速。
- **Host prepare（`disjoint_top_level_v2`）**：只加互不嵌套的顶层顺序窗口——KGE = `planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`；direct = `graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`。嵌套/重叠字段（`plan_ms`、`plan_batches_ms`、`lowering_ms`、`lowering_body_ms`、`descriptor_validate_ms`、`internal_load_plan_ms`、`internal_plan_batches_ms`、`ge_es_import_ms`、`session_teardown_ms_sum`、`adapter_e2e_ms`）仅作诊断，**不重复求和**。
- **单独一次性/诊断窗口**：`ge_es_import_ms`（首次 `from ge.es` 惰性 import，n=80，中位数 360.4094、范围 355.2835–1856.1801 ms）、`session_teardown_ms_sum`（旧 Session/out/dev/stream 销毁，n=140，中位数 427.0167、范围 138.6027–1133.2114 ms）、`graph_construct_ms_sum`（GraphBuilder 构图，1.3147–24.2613、中位数 5.4405）、`graph_build_ms_sum`（`Session(...)` 创建 + `add_graph`，含 GE runtime graph registration，不是纯 Python/CPU 时间；中位数 10.6910、范围 4.3463–538.7184，最大值来自 outlier）、`npz_write_ms_sum`（6.0570–9.1349）、`adapter_e2e_ms`（粗粒度 sanity window，1,327.3738–5,211.1559、中位数 2,234.0272；跨 direct/KGE 不能严格直接比较，归因以分段字段为准）。
- **遗留键**：`e2e_ms_sum` 在当前 schema 中仍等于 `steady_median_ms_sum`（例如 pair KGE padded r1 两者均为 0.9243），不是真正端到端时间。

> 与 T5 口径的差异：T5 lowered 的 `graph_construct_ms_sum` 约 363–397 ms 包含首批次惰性 `ge.es` import（不是纯 GraphBuilder 成本），且 lowered 的 `graph_build_ms_sum` 窗口可能包含旧 Session 销毁；O1a 已把两者分别剥离到 `ge_es_import_ms` 与 `session_teardown_ms_sum`，因此本轮 `graph_construct_ms_sum` 降至 1.3–24.3 ms 量级，而导入/销毁作为单独诊断字段披露。

### 5.2 steady 五轮中位数与范围（ms）

每格为「5 轮中位数 [min, max]」，n=5；全部 series 为 `round_medians` 且低置信。

| module | ge_naive_individual | kge_ge_manual_individual | ge_manual_grouped | kge_ge_manual_grouped | ge_manual_padded | kge_ge_manual_padded | kge_ge_auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| pair | 5.5620 [5.5580, 5.5652] | 5.5635 [5.5630, 5.5690] | 2.7812 [2.7740, 2.7844] | 2.7803 [2.7787, 2.7837] | 0.9262 [0.9240, 0.9406] | 0.9269 [0.9243, 0.9274] | 0.9276 [0.9256, 0.9284] |
| triangle | 5.5646 [5.5606, 5.5792] | 5.5582 [5.5543, 5.5605] | 2.7817 [2.7794, 2.7947] | 2.7790 [2.7779, 2.7817] | 0.9260 [0.9210, 0.9350] | 0.9241 [0.9209, 0.9248] | 0.9267 [0.9194, 0.9283] |
| attention | 5.5523 [5.5499, 5.5693] | 5.5577 [5.5521, 5.5615] | 2.7753 [2.7734, 2.7788] | 2.7689 [2.7653, 2.8435] | 0.9339 [0.9266, 0.9522] | 0.9314 [0.9243, 0.9372] | 0.9262 [0.9237, 0.9278] |
| evoformer_small | 5.5563 [5.5505, 5.5727] | 5.5535 [5.5510, 5.5640] | 2.7733 [2.7696, 2.7811] | 2.7762 [2.7724, 2.7788] | 0.9263 [0.9257, 0.9282] | 0.9275 [0.9252, 0.9311] | 0.9274 [0.9223, 0.9292] |

观察：四个小模块的 steady 量级几乎一致（individual 约 5.55–5.57 ms、grouped 约 2.77–2.78 ms、padded/auto 约 0.92–0.93 ms），看起来主要由这些极小 shape 下重复的 GE 执行/sync 下限主导；不能把模块间的近似平台期外推为完整 OpenFold/AlphaFold 或生产吞吐性能。

### 5.3 cold（`cold_ms_sum`，五轮中位数，ms）

| module | ge_naive_individual | kge_ge_manual_individual | ge_manual_grouped | kge_ge_manual_grouped | ge_manual_padded | kge_ge_manual_padded | kge_ge_auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| pair | 1177.18 | 1165.70 | 783.20 | 764.39 | 511.72 | 500.99 | 497.88 |
| triangle | 1728.48 | 1671.80 | 1101.85 | 1028.21 | 612.50 | 583.45 | 579.93 |
| attention | 1942.67 | 1826.62 | 1127.57 | 1088.19 | 649.80 | 614.70 | 626.70 |
| evoformer_small | 1819.84 | 1655.17 | 1023.41 | 1009.66 | 583.59 | 563.82 | 565.04 |

140 格总体范围 482.1143–2795.3895 ms。cold 主要反映 fresh process 首次图执行/运行时初始化，不同策略间执行组数不同，不能解读为模型计算速度。

### 5.4 Host prepare 分段（`disjoint_top_level_v2`，中位数 ms）

Direct 路径（无 planner/lowering 字段，不在 gaps 中补 0）：

| module | strategy | graph_construct_ms_sum | graph_build_ms_sum | input_h2d_ms_sum | host_prepare_ms [min, max] |
|---|---|---:|---:|---:|---:|
| pair | ge_naive_individual | 6.5782 | 18.1637 | 3.2881 | 28.0818 [27.3784, 30.8481] |
| pair | ge_manual_grouped | 3.6066 | 10.2412 | 1.8301 | 15.5886 [15.5043, 16.6311] |
| pair | ge_manual_padded | 1.3954 | 4.4574 | 1.7521 | 7.6357 [7.4070, 8.0828] |
| triangle | ge_naive_individual | 16.5350 | 18.9580 | 6.0546 | 41.8649 [41.3416, 83.4646] |
| triangle | ge_manual_grouped | 8.4618 | 10.6951 | 3.3938 | 22.4754 [22.3905, 32.5290] |
| triangle | ge_manual_padded | 3.2752 | 4.5972 | 2.3345 | 10.3751 [9.9051, 10.4478] |
| attention | ge_naive_individual | 19.3664 | 19.0270 | 5.0189 | 43.5724 [42.1642, 45.2360] |
| attention | ge_manual_grouped | 10.0517 | 11.0993 | 2.5979 | 23.6213 [23.3517, 24.4948] |
| attention | ge_manual_padded | 3.7059 | 4.5763 | 1.3192 | 9.5921 [9.3339, 10.5984] |
| evoformer_small | ge_naive_individual | 16.2405 | 18.9695 | 5.7887 | 41.7228 [40.5989, 133.4873] |
| evoformer_small | ge_manual_grouped | 8.1611 | 10.7400 | 3.8907 | 22.9793 [22.0944, 550.6858] |
| evoformer_small | ge_manual_padded | 3.0813 | 4.7199 | 4.7386 | 12.5737 [11.7543, 17.3136] |

KGE 路径（含 planner/plan_load/lowering_total 顶层窗口）：

| module | strategy | planner_ms | plan_load_ms | lowering_total_ms | graph_construct_ms_sum | graph_build_ms_sum | input_h2d_ms_sum | host_prepare_ms [min, max] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pair | kge_ge_manual_individual | 4.2949 | 2.5057 | 3.9540 | 6.3125 | 20.0436 | 3.4586 | 40.8808 [39.9487, 44.6879] |
| pair | kge_ge_manual_grouped | 5.1172 | 2.1122 | 3.2675 | 3.3880 | 10.9805 | 2.0239 | 28.4214 [26.8227, 43.8198] |
| pair | kge_ge_manual_padded | 4.6898 | 1.8846 | 2.5817 | 1.3466 | 5.0725 | 1.7366 | 17.3640 [15.9927, 50.0307] |
| pair | kge_ge_auto | 4.1222 | 1.9053 | 2.5571 | 1.3374 | 4.8873 | 1.7326 | 16.5836 [15.7552, 51.5572] |
| triangle | kge_ge_manual_individual | 6.2105 | 10.0083 | 17.1482 | 18.1110 | 21.0713 | 5.8494 | 80.3775 [77.9545, 93.4317] |
| triangle | kge_ge_manual_grouped | 6.2184 | 8.0710 | 11.7185 | 9.3595 | 12.1434 | 3.1088 | 50.5211 [48.8084, 70.4988] |
| triangle | kge_ge_manual_padded | 6.5587 | 6.8719 | 9.2870 | 3.3556 | 5.1209 | 2.1209 | 39.8882 [32.3391, 44.9211] |
| triangle | kge_ge_auto | 6.2542 | 6.8934 | 9.3797 | 3.3666 | 5.3288 | 2.1663 | 37.0467 [33.8226, 53.0497] |
| attention | kge_ge_manual_individual | 9.0243 | 34.6739 | 25.3543 | 23.9951 | 23.6314 | 4.5623 | 122.3742 [100.0048, 125.5193] |
| attention | kge_ge_manual_grouped | 11.8711 | 26.3924 | 18.5750 | 12.3159 | 12.9306 | 2.4855 | 88.9149 [81.5981, 95.5251] |
| attention | kge_ge_manual_padded | 6.4521 | 10.3045 | 13.9668 | 4.5039 | 5.3494 | 1.3019 | 46.8251 [41.0538, 65.4597] |
| attention | kge_ge_auto | 8.9832 | 10.1835 | 13.8878 | 4.5370 | 5.8138 | 1.2840 | 44.9583 [43.5606, 76.1326] |
| evoformer_small | kge_ge_manual_individual | 9.0654 | 11.3537 | 18.8371 | 20.2617 | 23.3436 | 5.8534 | 91.4282 [85.0740, 107.0980] |
| evoformer_small | kge_ge_manual_grouped | 6.9191 | 9.0411 | 13.2594 | 10.4521 | 13.4773 | 4.0503 | 57.9044 [55.1122, 87.4693] |
| evoformer_small | kge_ge_manual_padded | 6.4421 | 7.6709 | 10.3250 | 3.7106 | 5.4560 | 5.1825 | 38.9801 [36.6443, 43.0805] |
| evoformer_small | kge_ge_auto | 8.3148 | 7.7229 | 10.5504 | 3.7149 | 5.2061 | 5.6959 | 43.1866 [40.5130, 57.2226] |

（注：`host_prepare_ms` 是先按每轮分项求和、再对 5 轮取中位数，因此与「各分项中位数之和」可能有小差异；归因计算以 `summary.json` 的逐轮 `host_prepare_ms` 为准。）

修正后的 Host 结论：O1a 之后，KGE 相对 direct 的额外 Host 准备成本已不再由 360 ms 级惰性 import 主导，而是由 `planner_ms`（约 4–12 ms）、`plan_load_ms`（约 2–35 ms，individual/grouped 更高）、`lowering_total_ms`（约 3–25 ms，含一次防御性重新加载/分析，是当前真实成本）以及 Session/add_graph 的差异构成；这些都是每次新进程的 prepare 成本，**不得与 steady 相加称加速比**，也不得与旧 T5 `kge_host_extra_ms`（O1a 窗口修正前，不作为归因依据）混用。

### 5.5 数据移动、validation 与误差（五轮中位数）

| module | variant | input_h2d_ms | d2h_ms | validation_ms | CPU 参考 max_abs_err |
|---|---|---:|---:|---:|---:|
| pair | ge_naive_individual | 3.2881 | 308.3555 | 1.1356 | 5.085021257400513e-07 |
| pair | kge_ge_manual_individual | 3.4586 | 306.4024 | 0.4349 | 5.085021257400513e-07 |
| pair | ge_manual_grouped | 1.8301 | 312.3869 | 0.9751 | 5.085021257400513e-07 |
| pair | kge_ge_manual_grouped | 2.0239 | 314.8813 | 0.3509 | 5.085021257400513e-07 |
| pair | ge_manual_padded | 1.7521 | 633.9309 | 0.8465 | 5.085021257400513e-07 |
| pair | kge_ge_manual_padded | 1.7366 | 629.4786 | 0.3364 | 5.085021257400513e-07 |
| pair | kge_ge_auto | 1.7326 | 636.5149 | 0.3357 | 5.085021257400513e-07 |
| triangle | ge_naive_individual | 6.0546 | 299.9102 | 1.1720 | 5.047768354415894e-07 |
| triangle | kge_ge_manual_individual | 5.8494 | 299.8555 | 0.4421 | 5.047768354415894e-07 |
| triangle | ge_manual_grouped | 3.3938 | 307.3611 | 1.0259 | 5.047768354415894e-07 |
| triangle | kge_ge_manual_grouped | 3.1088 | 308.1468 | 0.3471 | 5.047768354415894e-07 |
| triangle | ge_manual_padded | 2.3345 | 616.1870 | 0.9719 | 5.047768354415894e-07 |
| triangle | kge_ge_manual_padded | 2.1209 | 622.4588 | 0.3350 | 5.047768354415894e-07 |
| triangle | kge_ge_auto | 2.1663 | 630.8500 | 0.3301 | 5.047768354415894e-07 |
| attention | ge_naive_individual | 5.0189 | 302.2630 | 1.0331 | 5.066394805908203e-07 |
| attention | kge_ge_manual_individual | 4.5623 | 303.7789 | 0.4370 | 5.066394805908203e-07 |
| attention | ge_manual_grouped | 2.5979 | 307.2543 | 0.8473 | 5.066394805908203e-07 |
| attention | kge_ge_manual_grouped | 2.4855 | 312.0718 | 0.3454 | 5.066394805908203e-07 |
| attention | ge_manual_padded | 1.3192 | 618.9307 | 0.6745 | 5.066394805908203e-07 |
| attention | kge_ge_manual_padded | 1.3019 | 627.2670 | 0.3321 | 5.066394805908203e-07 |
| attention | kge_ge_auto | 1.2840 | 629.4344 | 0.3401 | 5.066394805908203e-07 |
| evoformer_small | ge_naive_individual | 5.7887 | 336.5260 | 1.9085 | 3.814697265625e-06 |
| evoformer_small | kge_ge_manual_individual | 5.8534 | 332.1288 | 0.4392 | 3.814697265625e-06 |
| evoformer_small | ge_manual_grouped | 3.8907 | 343.3584 | 1.2631 | 3.814697265625e-06 |
| evoformer_small | kge_ge_manual_grouped | 4.0503 | 343.2480 | 0.3522 | 3.814697265625e-06 |
| evoformer_small | ge_manual_padded | 4.7386 | 663.9480 | 0.9297 | 3.814697265625e-06 |
| evoformer_small | kge_ge_manual_padded | 5.1825 | 662.2521 | 0.3250 | 3.814697265625e-06 |
| evoformer_small | kge_ge_auto | 5.6959 | 659.4685 | 0.3218 | 3.814697265625e-06 |

全局范围（140 格）：`input_h2d_ms_sum` 1.2623–9.1059、`d2h_ms_sum` 298.4908–673.0418、`validation_ms_sum` 0.3177–2.0071 ms。D2H 在 steady 之外且量级很大（每 cell 合计约 0.30–0.67 s，随 padded 增大），必须与 steady 分开报告，不能并入任何 steady 加速比。`validation_ok=1` 与 `top_validation_ok=1` 在 140/140 cell 成立；全局最大观测 CPU 参考误差为 `3.814697265625e-06`，适配器宽松阈值 `0.05` 只是门禁，不是实测精度声明。

## 6. 三层 / 五类归因

### 6.1 归因框架

| 层 | 类 | 比较/公式 | 可归因性 |
|---|---|---|---|
| ① 策略收益 | `strategy_gain[s]` | `steady[ge_naive_individual] / steady[ge_manual_<s>]` | **不可归因 KGE**：人工 direct 策略同样可得 |
| ② 编排收益 | `decision_regret_ms` | `steady[kge_ge_auto] − min_s steady[ge_manual_s]`（每轮） | 可归因 KGE 的是自动决策/合法性/指纹保证；**不声称 steady 加速** |
| ② 编排收益 | `same_strategy_parity` | `steady[direct_<s>] / steady[kge_ge_manual_<s>]` | 证明 lowering 输出等价且 steady 平价 |
| ③ KGE 净 Host 成本 | `kge_host_extra_ms` | `host_prepare[kge_ge_manual_<s>] − host_prepare[ge_manual_<s>]`（`disjoint_top_level_v2`） | 可归因：planner/plan_load/lowering/构图/Session 的真实当前成本 |
| ④ 自动决策成本 | `auto_plan_delta_ms` | `plan_ms[auto] − plan_ms[manual_<selected>]`（及 `planner_ms`、`planner_cold_plan_ms`） | 可归因 KGE 的 CostModel 三候选选择成本 |
| ⑤ 复用/overlap | `kge_ge_cached_async` | plan/graph/session cache 与异步 overlap | 阶段二，**本轮未实现/未验证，不声明** |

明确不可归因：GE kernel 性能、H2D/D2H 带宽、人工分组策略本身、GE/ACLNN/PyTorch 跨后端差异、GE 编译器视图折叠、Session 生命周期差异（已剥离）。另外，planner CostModel 常数按 **ACLNN** 标定（`launch_ms=2.58/1.643`、`compute_unit=40.5e-6/17.94e-6`、`eff(b)=1/(1+0.2(b−1))`），GE 上的自动选择质量属于借用。

### 6.2 ① `strategy_gain`（ratio，n=5，全部 low_confidence）

| module | grouped_by_length median [min, max] | padded_batch median [min, max] | n |
|---|---|---|---:|
| pair | 2.0010 [1.9961, 2.0057] | 6.0009 [5.9166, 6.0173] | 5 |
| triangle | 2.0003 [1.9911, 2.0057] | 6.0093 [5.9509, 6.0569] | 5 |
| attention | 2.0017 [1.9993, 2.0042] | 5.9427 [5.8396, 6.0105] | 5 |
| evoformer_small | 2.0014 [1.9978, 2.0121] | 6.0014 [5.9844, 6.0161] | 5 |

**解释边界**：这是物理/人工分组（减少执行组数）的收益，legacy direct 路径同样获得；不得写成 KGE 独有收益。

### 6.3 ② `same_strategy_parity`（ratio，n=5，全部 low_confidence）

公式为 direct / KGE-lowered；>1 表示该轮 KGE-lowered 更快，<1 表示 direct 更快，均为噪声范围内的平价。

| module | individual median [min, max] | grouped_by_length median [min, max] | padded_batch median [min, max] | n |
|---|---|---|---|---:|
| pair | 0.99973 [0.99802, 1.00014] | 1.00032 [0.99652, 1.00079] | 0.99871 [0.99687, 1.01763] | 5 |
| triangle | 1.00176 [1.00011, 1.00409] | 1.00104 [0.99917, 1.00605] | 1.00443 [0.99589, 1.01223] | 5 |
| attention | 1.00004 [0.99791, 1.00209] | 1.00184 [0.97542, 1.00427] | 1.00940 [0.98953, 1.02250] | 5 |
| evoformer_small | 1.00058 [0.99858, 1.00391] | 0.99968 [0.99762, 1.00245] | 0.99978 [0.99613, 1.00065] | 5 |

**解释边界**：结合 80/80 输出差分 0.0，可声称「共享 lowering 输出等价且 steady 时间平价」；不能声称 steady 加速。attention grouped 的单轮最小值 0.97542（round 4，KGE grouped 2.8435 ms）与 padded 单轮最大值 1.02250 均属轮间离散。

### 6.4 ② `decision_regret_ms`（auto − 当轮最优 direct manual，ms，n=5）

| module | median | min | max | n |
|---|---:|---:|---:|---:|
| pair | +0.0004 | −0.0129 | +0.0016 | 5 |
| triangle | −0.0006 | −0.0095 | +0.0057 | 5 |
| attention | −0.0077 | −0.0285 | −0.0026 | 5 |
| evoformer_small | +0.0005 | −0.0034 | +0.0034 | 5 |

- KGE auto 在 20/20 auto cell 全部选择 `padded_batch`（`auto_selected_strategy` 一致），与人工最优一致；**决策遗憾接近 0**。
- 负值表示该配对轮 auto 略快，不是稳健加速；相对约 0.92 ms padded steady 量级，这些差异 <0.03 ms，且低置信（n=5）。CostModel 借用 ACLNN 标定、仅覆盖单一长度向量，不能证明在其他长度分布上稳健最优。

### 6.5 ③ `kge_host_extra_ms`（`disjoint_top_level_v2`，ms，n=5）

| module | individual median [min, max] | grouped_by_length median [min, max] | padded_batch median [min, max] | n |
|---|---|---|---|---:|
| pair | +13.021 [+11.867, +13.840] | +11.790 [+11.234, +27.982] | +9.281 [+8.357, +42.481] | 5 |
| triangle | +36.613 [+9.967, +42.262] | +26.486 [+17.062, +48.108] | +29.686 [+22.434, +34.473] | 5 |
| attention | +77.138 [+57.841, +81.947] | +65.296 [+57.244, +71.904] | +36.853 [+31.342, +55.868] | 5 |
| evoformer_small | +45.959 [−38.328, +66.499] | +33.018 [−493.791, +57.027] | +26.856 [+19.331, +30.904] | 5 |

**解释边界**：中位数为正，表示 KGE 路径每新进程多付约 9–77 ms 的 Host prepare（在当前窗口口径下）；这是真实成本而非收益。两个负值极值来自 direct 侧异常尖峰（见 §8.3），不可当作 KGE 节省。Host prepare 含 Session/add_graph 等一次性成本，不能与 steady 相加。

### 6.6 ④ `auto_plan_delta_ms`（auto − 同 module 的 manual padded，ms，n=5）

| module | metric | median | min | max | n |
|---|---|---:|---:|---:|---:|
| pair | plan_ms | −1.1837 | −5.1922 | +34.9225 | 5 |
| pair | planner_ms | −1.1627 | −5.2030 | +34.8727 | 5 |
| pair | planner_cold_plan_ms | +0.0959 | +0.0897 | +0.1219 | 5 |
| triangle | plan_ms | +0.2566 | −7.8337 | +2.2783 | 5 |
| triangle | planner_ms | +0.2643 | −12.2596 | +2.3450 | 5 |
| triangle | planner_cold_plan_ms | +0.4061 | +0.3490 | +0.4282 | 5 |
| attention | plan_ms | +2.2119 | −19.0067 | +10.2958 | 5 |
| attention | planner_ms | +2.5853 | −19.4874 | +34.3853 | 5 |
| attention | planner_cold_plan_ms | +0.6236 | −23.4539 | +0.6304 | 5 |
| evoformer_small | plan_ms | +3.9734 | −2.2278 | +18.5407 | 5 |
| evoformer_small | planner_ms | +2.2586 | −2.3029 | +18.5335 | 5 |
| evoformer_small | planner_cold_plan_ms | +0.4302 | +0.4252 | +0.4988 | 5 |

`plan_ms`/`planner_ms` 包含 planner 子进程创建与 Python 加载，受进程级噪声影响，min/max 离散大；进程内 `planner_cold_plan_ms`（3 候选 build+verify+select vs 1 候选）从 pair 的 +0.096 ms 到 attention 的 +0.624 ms（剔除 attention 单点 −23.45 噪声后其余为正）。自动决策本身带来可测但很小的进程内选择成本；由于 `plan_ms` 噪声大且所有 series 低置信，不据此声称稳健的端到端规划时延优势。

## 7. 数值差分与独立复核

### 7.1 driver 差分

| 类别 | 组数 | 每组实例 | 配对 NPZ 文件对（组×实例） | `max_abs_diff` | 阈值 | 结果 |
|---|---:|---:|---:|---:|---:|---|
| manual same-strategy（individual / grouped / padded） | 60 | 6 | 360 | 0.0 | `1e-5` | 全部 `ok=true`、`passed=true` |
| auto vs selected direct（均 `padded_batch`） | 20 | 6 | 120 | 0.0 | `1e-5` | 全部 `ok=true`、`passed=true` |
| 合计 | 80 | 6 | **480** | **0.0** | `1e-5` | 80/80 通过 |

> **480 / 3,360 口径（S1-DOC 勘误）**：表中 360/120/**480** 均为 direct↔lowered 的 **NPZ 文件对**数（差分组数 × 每组 6 实例），不是不同 NPZ 文件数，也不是数值数组个数。正式 run 的 `npz/` 目录实有 840 个 `.npz`（部分 direct 输出在 manual/auto 差分间复用，因此不是 960 个不同文件）；每个 NPZ 含 7 个数值数组（`output`、`reference`、`abs_err`、`max_abs_err`、`instance_id`、`length`、`batch_index`），480 对对应 **3,360 次数组级数值比较**，另有 1 个字符串数组（`strategy`）不纳入数值 max-abs-diff。机器字段 `npz_files_compared=480` 语义即文件对数，保持不变。

- 80/80 differential 的 key/shape 匹配、`npz_ok=true`、`structure_ok=true`（`ignored_order=true`）、`missing_direct=[]`、`shape_mismatch=[]`、`over_threshold=[]`、`errors=[]`。
- 分组结构比较覆盖 manual 同策略与 auto-vs-selected-direct（本轮 auto 差分也做了 group-structure 比较）。
- 对 OpenFold CPU 参考的观测误差：pair `5.085021257400513e-07`、triangle `5.047768354415894e-07`、attention `5.066394805908203e-07`、evoformer_small `3.814697265625e-06`（所有 35 个同模块 cell 一致）；全局最大值 `3.814697265625e-06`。适配器宽松 fail 线 `max_abs_err <= 0.05` 是门禁，不是实测精度。

### 7.2 独立 verifier 与 manifest

- 独立 verifier 结果 `/tmp/opencode/of-ge-orch/independent-verify-full.json`：`ok=true`、`cells=140`、`diffs=80`、`npz_files_compared=480`、`independent_max_abs_diff=0.0`、`manifest_entries_checked=1708`、`error_count=0`。其脚本位于 `/tmp/opencode/of-ge-orch/independent_verify_full.py`（只读复核，不写入证据目录）。
- `sha256-manifest.txt` 共 1,708 行，构成为：`plans` 80、`descriptors` 80、`ledgers` 140、`json` 140、`logs` 280、`npz` 980（840 `.npz` + 140 `index.json`）、根级文件 `summary.json`/`summary.md`/`environment.json`/`environment.txt`/`planned_commands.json`/`console.log`/`orch.exit`/`matrix.exit` 共 8 行；合计 1,708。独立复核记录了全部 1,708 条 manifest 哈希与 cell gate 中的 ledger 哈希一致；cell ledger 记录同时包含 `ledger_sha256` 与 `ledger_file_sha256`。

## 8. gaps、噪声/负例、Host outlier、低置信警告、未覆盖范围

### 8.1 `summary.json -> gaps`（12 条，原样保留，不插值不填 0）

| gap metric | cells_affected | reason | 说明 |
|---|---:|---|---|
| `auto_selected_strategy` | 120 | `not_applicable_manual_path` | 非 auto 格无该字段 |
| `planner_ms`、`plan_ms`、`plan_load_ms`、`plan_batches_ms`、`internal_plan_batches_ms`、`lowering_ms`、`descriptor_validate_ms`、`ge_es_import_ms`、`plan_content_fingerprint`、`plan_legacy_fingerprint` | 各 60 | `not_applicable_direct_path` | direct 路径无 KGE plan/lowering 字段；10 项 × 60 = 600 个 cell-metric 缺失 |
| `plan_verified` | 140 | `mixed` | 60 个 direct 格为 `not_applicable_direct_path`，80 个 KGE 格为 `field_absent`（验证信息在 `plan.gate`/ledger `plan_identity` 而非该扁平字段） |

`failures=[]`、`timeout_cells=0`、`label_gate_failed_cells=0`、`ledger_gate_failed_cells=0`、`failed_cells=0`；无负例失败需要隐藏。缺失字段未被用于求和或补齐。

### 8.2 噪声、低置信与统计纪律

- 全部 **60 个 paired series**（15 个 series 定义 × 4 模块；每个 series 含 strategy_gain、parity、decision_regret、kge_host_extra、auto_plan_delta 等）均标记 `sample_type="round_medians"`、`n=5`、`n_samples=5`、`low_confidence=true`。
- `warnings`（1 条）：`60 paired series are low_confidence (n<5 or n_samples<20); round-median p95 is not an iteration sample; single/few-round differences are not conclusive`。
- 本报告不添加数据中不存在的 p 值/置信区间，也不把 5 轮称为普适性能规律。轮间 min/max 已在各表给出；单轮数字不单独成结论。

### 8.3 Host outlier 与一次性噪声

| 位置 | 现象 | 归因边界 |
|---|---|---|
| `r03__o05__evoformer_small__ge_manual_grouped_by_length` vs `r03__o04__...kge_ge_manual_grouped_by_length` | direct host_prepare 550.6858 ms vs KGE 56.8949 ms → `kge_host_extra_ms = −493.7909 ms`；直接原因是 direct `graph_build_ms_sum=538.7184 ms`（`graph_construct=8.0425`、`h2d=3.9249`） | 一次性 Session/add_graph Host 计时尖峰；不是 KGE Host 节省 |
| `r05__o22__evoformer_small__ge_naive_individual` vs `r05__o23__...kge_ge_manual_individual` | direct host_prepare 133.4873 ms vs KGE 95.1597 ms → `kge_host_extra_ms = −38.3276 ms`；direct `graph_build_ms_sum=111.6873 ms` | 同上；一次一次性 Host 噪声 |
| 其他一次性尖峰（仅诊断，不进入求和） | `ge_es_import_ms` 最大 1856.1801 ms（pair KGE individual 某轮）；`cold_ms_sum` 最大 2795.3895 ms（attention KGE individual 某轮）；`graph_build_ms_sum` 其他尖峰（triangle direct individual 最大 61.1331、evo direct individual 最大 111.6873） | import/first-run/runtime 行为，不是模型计算或编排收益 |

本报告在 `kge_host_extra_ms` 表中保留这些 min 值，但同时明确它们是 Host 计时噪声；中位数为正。任何“KGE 节省 Host 成本”的表述都不成立。

### 8.4 证据/摘要差异与审计披露（不静默改数）

1. **padding 合计**：协调者证据摘要写「5 轮 padded/auto padding_elements 合计 36,340」，但原始 140 份 ledger 复算为：每 cell 7,268；全部 padded/auto（60 cells）合计 436,080；KGE padded+auto（40 cells）合计 290,720；36,340 等于单个模块单一 padded 变体 5 轮之和（5 × 7,268）。本报告采用原始 ledger 复算值。
2. **dirty files 数量**：`summary.json` 记录 18 项，其中包含运行期间出现的未跟踪 `fusion_result.json`；`SNAPSHOT.txt` 的 `git status --short` 段仅列 17 项（不含 `fusion_result.json`）。两者其余 17 项一致。
3. **planner 二进制在本地不可见是 CPU/NPU 文件系统边界，不是缺失异常**：如 §2.3 所述，CPU Pod 与 NPU Pod 的 `/mnt/workspace` 不共享，部署用选择性 `rsync`，协调者只拉取证据 `--pull-dir` 未拉取 release 二进制；运行时 preflight `exists=true`/`executable=true` 一致，NPU 主机复核该二进制存在（383,112 bytes）且 sha256 `8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c` 与已知快照哈希一致。该项不列为 O5 未解决问题；复现仍从源码编译 planner 到 `/tmp`。
4. 除上述披露项外，抽查的 `summary.json` 关键数字（140 cells、80 differentials、480 对 NPZ 文件 / 3,360 次数组级数值比较、max diff 0.0、全局 max_abs_err、各 attribution 中位数/min/max/n、账本计数）均可由原始 cell JSON、ledger、`summary.json` 自身复算一致。

### 8.5 未覆盖范围

- **单一固定负载**：一个固定六实例合成打包 fixture（lengths `59,59,48,48,32,32`，首样本 59 residues）与四个小型真实 OpenFold 模块；未测试第二长度向量（如使 padded 非显然最优的分布）、更多蛋白数、真实蛋白尺度序列/全长 OpenFold、分布式推理或生产吞吐。
- **模块间近似平台期**：四模块 steady 数值高度接近，主要由这些极小 shape 下重复的 GE 执行/sync 下限主导；不可外推为完整 AlphaFold/OpenFold 端到端或生产吞吐。
- **未覆盖阶段二能力**：未实现/未验证 `kge_ge_cached_async`（plan cache、graph/session cache、H2D/run/D2H overlap）；`--artifact-cache-dir` 仍报 not supported yet。
- **无端到端/无异步**：唯一有意义的跨路径比较是分段 Host 与 steady；adapter_e2e 粗粒度且跨路径不可严格直接比较；D2H 未与计算重叠；没有真实请求级 e2e。
- **统计与标定**：n=5 全部低置信，无显著性检验；CostModel 常数按 ACLNN 标定（GE 借用）；OpenFold primitive 的 `reads` 恒为空，未做读写冲突检测。
- **环境**：仅一个 CANN 9.3.0（inner `V100R001C13B066`）/Ascend910（`/dev/davinci4,5`）环境，未跨 CANN 版本或硬件。

## 9. 结论、可声称/不可声称清单、阶段二工作

### 9.1 可声称

1. 在本轮固定负载与环境下，KGE+GE lowered 与 legacy GE direct 对全部 80 组、480 对 direct↔lowered NPZ 输出文件（对应 3,360 次数组级数值比较）**逐位等价**（`max_abs_diff=0.0`，阈值 `1e-5`），manual 与 auto 差分均通过 group-structure 比较。
2. 对 OpenFold CPU 参考，全局最大观测绝对误差为 `3.814697265625e-06`（`validation_ok=1`，140/140）；`0.05` 仅为宽松门禁。
3. 同策略 lowered vs direct **steady 平价**（12 组 parity 中位数 0.99871–1.00940，轮间离散覆盖点估计），没有有意义的 steady 加速或回退。
4. 在 20/20 auto cell 中 planner 自动选择 `padded_batch`，round-median decision regret 接近 0（−0.0077 至 +0.0005 ms），且决策来自 C++ planner + ScenarioPlan，不依赖 driver/adapter Python 分组逻辑；关系账本、指纹与 gate 可回溯（80 份 plan/descriptor、140 份 ledger、1,708 条 manifest）。
5. KGE 路径当前 Host prepare 额外成本为正（中位数 +9.281 至 +77.138 ms，`disjoint_top_level_v2`），并已把惰性 import（`ge_es_import_ms`）与 Session 销毁（`session_teardown_ms_sum`）从构图窗口剥离、单列披露。
6. 物理/人工分组（`ge_naive_individual` → grouped / padded）显著减少 execution groups 与 steady 时间（约 2× / 6×，人工 direct 路径同样可得），并记录了 padding（每 padded cell 7,268 elements，ratio 0.347984）与图节点变化。

### 9.2 不可声称

1. 不能把物理 grouped/padded 的约 2×/6× steady 下降写成 KGE 独有编排收益或端到端加速。
2. 不能声称 KGE 在 steady 上比 direct 快；parity 与 regret 均低置信，且负 regret 不是稳健加速。
3. 不能声称统计显著、普适最优或对其它长度分布/完整 OpenFold/AlphaFold/生产吞吐的泛化——仅一个固定六实例 fixture、n=5、单一 CANN/硬件环境。
4. 不能把 `max_abs_err <= 0.05` 写成实测精度（实测全局最大 `3.814697265625e-06`）。
5. 不能把 Host prepare、cold、D2H、validation 与 steady 相加后声称端到端加速；也不能把 `adapter_e2e_ms` 跨路径严格比较。
6. 不能把 `kge_host_extra_ms` 的两个负值极值（−493.7909 / −38.3276 ms）当作 KGE Host 节省；它们是 direct 侧一次性 graph_build 尖峰。
7. 不能声称已实现/验证 `kge_ge_cached_async` 的缓存复用或异步 overlap。
8. 不能声称 CostModel 为 GE 标定（其为 ACLNN 标定，GE 决策质量属于借用）；不能声称做了读取冲突检测（`reads` 为空）。

### 9.3 阶段二工作

- **cached / async**：实现并验证 `kge_ge_cached_async`——跨进程 plan cache（`--plan-json` 消费模式单列 `load_ms`）、`(module, strategy, lengths, content_fp)` graph/session cache、H2D/run/D2H 跨 batch pipeline overlap；验收要求 NPZ 差分不劣化且 ledger `execution_groups` 一致，失败 fail-closed。
- **Host 去重加载**：`lowering_total_ms` 目前包含一次防御性重新加载/plan analysis（当前真实成本），阶段二拆分/去重加载与分析；减少重复 `load_scenario_plan` 与 `plan_batches`，并把 `plan_load_ms`/`lowering_total_ms` 的固定成本降下来后再单独评估 Host 准备收益。
- **更大规模 / 真实端到端**：覆盖更多长度向量（含使 padded 非最优的分布以检验自动决策多样性）、更大蛋白数/真实蛋白尺度、真实 OpenFold/AlphaFold 端到端链路、异步 overlap 与吞吐；在独立标定 GE CostModel 后重新评估决策遗憾，并提高轮数/样本量以摆脱低置信。
- **O5 最终审查（已完成，结论 PASS）**：O1a/O1b/O2/O2-F1/O3/O4 已完成；O5 终审已完成并经 O5-F1 定向复核，最终结论 **PASS**，O5-F1 后 open blocker/major/minor = **0/0/0**；初审记录的 MNR-01 经 O5-F1 独立复核确认为审查引用错误并撤回，MNR-02 保留为非阻断的后续 schema/ergonomics 建议（不计为交付缺陷）。见 [O5 终审报告](orca_of_ge_orch_o5_final_review.md)（§4 Findings、§10 O5-F1 复核）。

## 10. 附录：证据文件地图与复现/审计命令

### 10.1 证据文件地图（均在仓库外，只读）

```text
/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae/
  summary.json  summary.md  orch.lock  orch.exit  matrix.exit  console.log
  environment.json  environment.txt  planned_commands.json
  plans/        80 份 ScenarioPlan JSON
  descriptors/  80 份 lowered descriptor JSON
  ledgers/      140 份 of_ge_orch_relation_ledger_v1 JSON
  json/         140 份 cell JSON
  logs/         280 份 stdout/stderr 日志
  npz/          840 个 .npz + 140 个 index.json
  sha256-manifest.txt   1,708 行
```

- smoke+：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae/`（7 cells、4 differentials、42 NPZ + 7 index）。
- 早期 smoke 与隔离目录的证据边界（均在仓库外、只读，**不是**正式 140-cell 证据，不得改写其通过/失败状态）：
  - `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke-20270101T0627Z-a4d78ae/`：早期 2-cell smoke，`summary.json` 记录 `ok=true`、2/2 passed、`orch.exit=0`，但**无 `matrix.exit`**，不是正式五轮 140-cell 证据；
  - `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/quarantine/orch-smoke-20270101T062437Z-a4d78ae-wrapper-console/`：wrapper/覆盖保护事故隔离目录，仅有 `console.log` 与 `orch.exit=2`，**无 `summary.json`/`matrix.exit`**，不是通过证据；
  - 上一条 smoke+ 目录 `orch-smoke7-20270101T0631Z-a4d78ae/` 是 **7/7 PASS** 的 smoke+ 门禁（`orch.exit=0`、`matrix.exit=0`），但不是正式五轮统计来源；不得将其改为失败。
- 发布快照：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae/`（CPU 侧同步视图为 `SNAPSHOT.txt`、`src/`；NPU 主机另有 planner 二进制，见 §2.3）。
- 独立 verifier：`/tmp/opencode/of-ge-orch/independent-verify-full.json` 与 `/tmp/opencode/of-ge-orch/independent_verify_full.py`。
- T5 历史证据（只读参考，未覆盖）：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean/`。

复现/审计命令（只读，不写入证据目录）：

```bash
python3 -I - <<'PY'
import json
root = '/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae'
s = json.load(open(root + '/summary.json'))
print(s['ok'], s['expected_cells'], s['passed_cells'], len(s['differentials']), len(s['pairs']))
print('max_diff', max(r['direct_vs_lowered_max_abs_diff']
      for d in s['differentials'] for r in d['rows']))
print('attr keys', sorted(s['attribution']))
print('gaps', [(g['metric'], g.get('n_cells'), g['reason']) for g in s['gaps']])
PY
# 独立复核（只读；如脚本/环境仍在）
python3 -I /tmp/opencode/of-ge-orch/independent_verify_full.py 2>/dev/null || true
```

关键相关链接：

- O0 设计：[docs/design/of_ge_orchestration_benefit.md](../docs/design/of_ge_orchestration_benefit.md)
- 英文报告：[reports/en/openfold_ge_orch_benefit.md](en/openfold_ge_orch_benefit.md)
- 中英文 docmd 页面：[website/docs/zh/scenarios/openfold-ge-orchestration.md](../website/docs/zh/scenarios/openfold-ge-orchestration.md)、[website/docs/en/scenarios/openfold-ge-orchestration.md](../website/docs/en/scenarios/openfold-ge-orchestration.md)
- T5 报告：[reports/openfold_ge_2x2_validation.md](openfold_ge_2x2_validation.md)
