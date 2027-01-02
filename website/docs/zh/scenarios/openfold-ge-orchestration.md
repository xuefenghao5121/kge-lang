---
title: "OpenFold GE 编排收益实验"
description: "OF-GE-Orch：ScenarioPlan 关系账本、ABBA 配对、三层归因与边界。"
---

# OpenFold GE 编排收益实验

本页记录 OF-GE-Orch（OpenFold GE 编排收益归因）方法学、关系账本与 CANN 9.3.0 真机结果。完整报告见[中文报告](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)与 [English report](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md)，方法学设计见[O0 设计](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/docs/design/of_ge_orchestration_benefit.md)，前置正确性/差分证据见 [T5 验证报告](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_2x2_validation.md)。英文页面见 [OpenFold GE Orchestration Benefit](https://xuefenghao5121.github.io/kge-lang/scenarios/openfold-ge-orchestration/)。

## 关系模块（L2）

OF-GE-Orch 复用四个 OpenFold 真实小型模块的 L2 模板（`cpp/adapters/ai4s/ai4s_templates.hpp`）：

| module_key | C++ `template_type` | 每实例 primitives | `weight_bindings` | 模板 inputs | 说明 |
|---|---|---:|---|---|---|
| `pair` | `PairTransition` | 4（`ln, lin1, relu, lin2`） | `pair_weights` | `pair_tensor, mask` | 真实 PairTransition 模块 |
| `triangle` | `TriangleMultiplicativeUpdate` | 18 | `triangle_weights` | `pair_tensor, mask` | Triangle multiplication outgoing |
| `attention` | `OpenFoldTriangleAttention` | 28 | `attention_weights` | `pair_tensor, mask` | Triangle attention |
| `evoformer_small` | `EvoformerSmallStack` | 21 | `evoformer_weights` | `pair_tensor, mask` | 简化 pair-attention/MLP stack，**不是**完整 AF2/Evoformer |

- 同一模块的多个实例共享同一组权重（`weight_storage=1`、模块级 `weight_bindings`）；这是权重复用的来源。
- `ScenarioPlan` 中每个模块实例的 `shape` 为 `[1,L,L,c_z]`（padded 时 `L=max_len`）。
- 建模边界：OpenFold primitive 的 `reads` 恒为空，冲突检测只覆盖 `writes`；不得声称做了读写冲突检测。

## 细粒度关系（L0）

L0 是一条 `PrimitiveRelation`（`cpp/kge/core/progressive_relation.hpp`），字段包括 `id, module_instance_id, template_type, layer, op(OpKind), role, weight_storage, weight_binding, dtype, layout, shape, reads, writes, reducer, deps, padding_equivalent, contract, input_roles, attrs, output`。

**一条 L0 primitive ≠ 一个 GE kernel ≠ 一次 launch。** lowering 后一条 primitive 可展开为多个 GE sub-op。例如 `PairTransition.lin1`（`MatMul`）lowering 为 `Reshape(normed → [B*N*N, C])` → `MatMulV2(x2, W:lin1, b:lin1)` → `Reshape(y → [B,N,N,Ch])`。adapter 可观测的最小下发单位是每个执行组每次迭代一次 `Session.run_graph_with_stream_async`；GE 内部 kernel launch 数不可观测、不声明，只用 `ge_nodes` 与 `node_types` 作结构代理。

六个实例下每个 cell 的 L0 primitive 总数为：pair `24`、triangle `108`、attention `168`、evoformer_small `126`（即每实例 4/18/28/21）。KGE lowering 会在 attention/evoformer_small 插入额外的 `Reshape` 视图节点（padded 时 attention 48 vs direct 45、evoformer_small 38 vs direct 32；pair 9=9、triangle 35=35），但输出差分仍为 `0.0`。

## 关系组：语义组 vs 物理组

| 维度 | 语义关系组（Semantic RelationGroup） | 物理执行组 / GE batch |
|---|---|---|
| 来源 | `ScenarioPlan.groups[]`（C++ planner） | KGE 的 `plan_batches()`（`scripts/kge_ge_lowering.py`）或 legacy adapter 的 `legacy_groups()` |
| 表达 | 合法、可共享、可联合 lowering 的 primitive 集合 | 一次 GE Graph/Session/run 聚合执行 |
| 构造 | 按 `role`、`template_type`、策略（`individual`/`grouped`/`padded`）与 `can_group_primitives` 贪心生成 | 对实例做 Union-Find 合并，按分量内最小实例索引排序 |
| 校验 | `verify_scenario_plan`：非空、引用已知 primitive、两两合法、完整覆盖 | batch 内外 shape/N 一致性、成员完整覆盖、策略结构推断与 `plan.strategy` 匹配；任一失败 fail-closed |

**语义关系组不是 batch/执行组**；不得把 `groups[]` 直接称为执行组。`individual` 每个实例一组（6 个物理组）、`grouped_by_length` 每组 2 实例（3 个物理组）、`padded_batch` 每组 6 实例（1 个物理组）；planner 名称为 `individual`/`grouped`/`padded`，显示名为 `individual`/`grouped_by_length`/`padded_batch`。

### 关系账本表（每 cell 计数，5 轮一致）

全部 140 份账本 schema 为 `of_ge_orch_relation_ledger_v1`。两种 `ledger_source` 与路径绑定：

- `kge_scenario_plan`（80 份，`path=kge_ge_lowered`，`progressive_plan_verified=1`）：含 plan JSON、descriptor、完整 `lowering_map` 与 `plan_identity`；
- `observational_legacy_ge`（60 份，`path=ge_direct_baseline`，`progressive_plan_verified=0`）：观察性外部账本，`primitive_relations_summary=null`、`semantic_groups_summary=null`、`plan_identity=null`，但含 execution groups、members、graph nodes 与 `source_refs`。legacy 账本 primitive/semantic 为 0 是预期差异，**不是 KGE 关系提取失败**。

| module | L0 primitives | semantic groups（ind / group / pad） | execution groups（ind / group / pad） | members | padding_elements（ind / group / pad） | graph nodes direct（ind / group / pad） | graph nodes KGE（ind / group / pad） |
|---|---:|---|---|---:|---|---|---|
| pair | 24 | 24 / 12 / 4 | 6 / 3 / 1 | 6 | 0 / 0 / 7268 | 54 / 27 / 9 | 54 / 27 / 9 |
| triangle | 108 | 108 / 54 / 18 | 6 / 3 / 1 | 6 | 0 / 0 / 7268 | 210 / 105 / 35 | 210 / 105 / 35 |
| attention | 168 | 168 / 84 / 28 | 6 / 3 / 1 | 6 | 0 / 0 / 7268 | 270 / 135 / 45 | 288 / 144 / 48 |
| evoformer_small | 126 | 126 / 63 / 21 | 6 / 3 / 1 | 6 | 0 / 0 / 7268 | 192 / 96 / 32 | 228 / 114 / 38 |

`auto` 的语义组/物理组计数与 `padded` 相同（KGE auto 在 20/20 auto cell 都选择 `padded_batch`）。padding 按 `N²` 空间元素计（`unit=space_elements`）：`valid_elements = 2·59² + 2·48² + 2·32² = 13,618`，`padding_elements = 6·59² − 13,618 = 7,268`，`padding_ratio = 0.34798429570046924`；grouped/individual 为 0。140 份账本 gate 计数求和为 primitive 8,520、semantic 3,905、execution 420、members 840、graph_nodes 13,200、padding_elements 436,080。

## ScenarioPlan、指纹与门禁

KGE 路径的唯一计划链路（唯一分组决策在 C++ planner + `plan_batches`，driver/lowered adapter 无第二套 Python 分组）：

```text
C++ planner (openfold_kge_planner_cli.cpp)
  -> ScenarioPlan JSON（--dump-plan-json，scenario_plan_json.hpp）
  -> content_fingerprint / legacy_fingerprint / progressive_plan_verified
  -> Python load_scenario_plan 校验 schema/fingerprint/verified/结构
  -> plan_batches 推导物理组（Union-Find）
  -> lower_openfold_scenario 生成 GE descriptors
  -> build_lowered_graph -> GE Session/run
```

- **指纹**：`content_fingerprint` 为规范 JSON 的 FNV-1a 64，哈希核心包含 `schema_version/kind/module/strategy/module_params/template/requests/instances/primitives/groups/plan_contract/verify`，排除 `source/fingerprints/timing_ms/progressive_plan_verified` 等。`legacy_fingerprint` 仅用于与 C++ 对照，不作门禁。
- **两级门禁**：L1（Python，总是执行）要求 `progressive_plan_verified==1`、`verify.ok`、指纹重算一致、结构重校验；L2（C++ `--plan-json` 复核）要求 planner 返回 `verified==1` 且 `content_fingerprint` 一致。`--auto`/`--manual-strategy` 模式下 plan 由同一 planner 子进程导出，`c_reverify="n/a"`。篡改字段、版本不符、指纹不一致、成员覆盖/依赖/shape/padding 等价/策略结构不匹配均 fail-closed。
- **证据链**：本轮 80 份 plan JSON、80 份 descriptor JSON、80 份 KGE ledger 全部持久化并可回溯；例如 pair padded 的 `content_fingerprint=15724832207615420054`、`legacy_fingerprint=11947875261119924313`、`verified=1`、`progressive_plan_verified=1`、`strategy=padded`、`mapped_strategy=padded_batch`。`lowering_map` 覆盖每个 batch 的全部 layer，`primitive_ids` 含全部成员。
- **CostModel 披露**：planner CostModel 常数按 **ACLNN** 多蛋白运行标定（`launch_ms=2.58/1.643`、`compute_unit=40.5e-6/17.94e-6`、`eff(b)=1/(1+0.2(b−1))`），并非 GE 标定；GE 上的自动选择质量属于借用。

## 性能归因（三层）

### 七变体定义与公平配对

| 变体 | 路径/策略来源 | 分组来源 | 角色 | 可归因 KGE |
|---|---|---|---|---|
| `ge_naive_individual` | legacy + `--manual-strategy individual` | `legacy_groups()` | **主 before 基线** | 否 |
| `ge_manual_grouped_by_length` | legacy + `--manual-strategy grouped_by_length` | `legacy_groups()` | 策略消融 | 否 |
| `ge_manual_padded_batch` | legacy + `--manual-strategy padded_batch` | `legacy_groups()` | **人工物理策略上限消融**，不是产品基线 | 否 |
| `kge_ge_manual_individual` | scenario + `--manual-strategy individual` | `ScenarioPlan.groups` → `plan_batches` | 隔离 Host 准备与等价性 | 仅 Host 准备段 |
| `kge_ge_manual_grouped_by_length` | scenario + `--manual-strategy grouped_by_length` | 同上 | 同上 | 仅 Host 准备段 |
| `kge_ge_manual_padded_batch` | scenario + `--manual-strategy padded_batch` | 同上 | 同上 | 仅 Host 准备段 |
| `kge_ge_auto` | scenario + `--auto` | 同上 | **KGE 编排方案** | 自动决策 + 合法性/指纹保证 |

配对协议：4 模块 × 7 变体 × 5 轮 ABBA = **140 cells**（每格独立 subprocess；round 顺序 forward/reverse/reverse/forward/forward，变体与模块序列同时反转）；`warmup=2`、`iters=5`、lengths `59,59,48,48,32,32`、cell timeout 1800 s、differential 阈值 `1e-5`。每变体同模块、同长度、同 warmup/iters 配对；`ge_naive_individual` 为主 before 基线，`ge_manual_padded_batch` 只作为人工策略上限消融。80 个差分 = 60 个同策略 manual + 20 个 auto-vs-selected-direct，每组比较 6 个实例 → 480 对 direct↔lowered NPZ 文件（配对比较数，不是 960 个不同 NPZ 文件；正式 run 的 `npz/` 有 840 个 `.npz`，部分 direct 输出在 manual/auto 中复用）；每个 NPZ 含 7 个数值数组，即 **3,360 次数组级数值比较**，另有 1 个字符串数组不纳入数值比较。

### 核心结果（五轮中位数，n=5，全部 low_confidence）

Steady `steady_median_ms_sum`（只含图执行 + stream sync）：

| module | ge_naive | kge_ind | ge_grouped | kge_grouped | ge_padded | kge_padded | kge_auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| pair | 5.5620 | 5.5635 | 2.7812 | 2.7803 | 0.9262 | 0.9269 | 0.9276 |
| triangle | 5.5646 | 5.5582 | 2.7817 | 2.7790 | 0.9260 | 0.9241 | 0.9267 |
| attention | 5.5523 | 5.5577 | 2.7753 | 2.7689 | 0.9339 | 0.9314 | 0.9262 |
| evoformer_small | 5.5563 | 5.5535 | 2.7733 | 2.7762 | 0.9263 | 0.9275 | 0.9274 |

> **物理分组收益 ≠ KGE 编排收益。** 从 `individual` 到 `grouped_by_length` 约 2×、到 `padded_batch` 约 6× 的 steady 下降，在 legacy direct 路径用人工 `--manual-strategy` 同样能获得（`strategy_gain` 中位数 grouped 2.0003–2.0017、padded 5.9427–6.0093）；它是减少执行组数的策略收益，**不可归因于 KGE 编排**。

| module | strategy gain: grouped | strategy gain: padded | parity: individual | parity: grouped | parity: padded | decision regret (ms) | host extra: ind / grp / pad (ms) |
|---|---:|---:|---:|---:|---:|---:|---|
| pair | 2.0010 | 6.0009 | 0.99973 | 1.00032 | 0.99871 | +0.0004 | +13.021 / +11.790 / +9.281 |
| triangle | 2.0003 | 6.0093 | 1.00176 | 1.00104 | 1.00443 | −0.0006 | +36.613 / +26.486 / +29.686 |
| attention | 2.0017 | 5.9427 | 1.00004 | 1.00184 | 1.00940 | −0.0077 | +77.138 / +65.296 / +36.853 |
| evoformer_small | 2.0014 | 6.0014 | 1.00058 | 0.99968 | 0.99978 | +0.0005 | +45.959 / +33.018 / +26.856 |

- **strategy gain**：`steady(ge_naive_individual) / steady(ge_manual_<s>)`，不可归因 KGE。
- **same-strategy parity**：`steady(direct_<s>) / steady(kge_ge_manual_<s>)`，与 80/80 输出差分 `0.0` 一起支持「输出等价 + steady 平价」；没有有意义的 steady 加速或回退。
- **decision regret**：`steady(kge_ge_auto) − min_s steady(ge_direct_manual_s)`，每轮计算后取 5 轮中位数；range 见报告（pair [−0.0129, +0.0016]、triangle [−0.0095, +0.0057]、attention [−0.0285, −0.0026]、evoformer_small [−0.0034, +0.0034]）。**KGE auto 在 20/20 auto cells 选择 `padded_batch`，decision regret 接近 0，但低置信且不证明稳健加速**：这些差异 <0.03 ms，且 60 个 paired series 全部 `n=5`、`n_samples=5`、`low_confidence=true`，负值只表示该轮 auto 略快。
- **host extra**：KGE 同策略相对 direct 的 Host prepare 额外成本中位数为正（约 +9 至 +77 ms），是真实成本而非收益；`kge_host_extra_ms` 与 steady 不得相加。

### Host `disjoint_top_level_v2` 口径

```text
KGE host_prepare_ms =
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

kge_host_extra_ms = host_prepare_ms(kge_ge_manual_<s>) - host_prepare_ms(ge_manual_<s>)
```

嵌套/重叠字段不重复求和（仅作诊断）：`plan_ms`、`plan_batches_ms`、`lowering_ms`、`lowering_body_ms`、`descriptor_validate_ms`、`internal_load_plan_ms`、`internal_plan_batches_ms`、`ge_es_import_ms`、`session_teardown_ms_sum`、`adapter_e2e_ms`。`lowering_total_ms` 包含内部 load/analyze/lower/validate（当前含一次防御性重新加载/分析，是真实当前成本）；`graph_build_ms_sum` 是 `Session(...)` 创建 + `add_graph`（含 GE runtime graph registration，不是纯 Python/CPU 时间）；`adapter_e2e_ms` 是粗粒度 sanity window，跨 direct/KGE 不能严格直接比较。**Host prepare、cold、H2D/D2H、validation 均不与 steady 相加来声称端到端加速**；`e2e_ms_sum` 遗留键仍等于 steady。

**Host outlier 与噪声披露**：`kge_host_extra_ms` 存在两个负值极值——`evoformer_small` grouped round 3（direct host_prepare `550.6858 ms` vs KGE `56.8949 ms`，delta `−493.7909 ms`，直接原因 direct `graph_build_ms_sum=538.7184 ms`）与 `evoformer_small` individual round 5（direct `133.4873 ms` vs KGE `95.1597 ms`，delta `−38.3276 ms`，direct `graph_build_ms_sum=111.6873 ms`）。它们是一次性 Host 计时尖峰/噪声，**不能据此声称 KGE 节省 Host 成本**。同时修正 T5 窗口口径：T5 lowered `graph_construct_ms_sum`（约 363–397 ms）首批次含惰性 `ge.es` import，不是纯 GraphBuilder 成本；T5 lowered `graph_build_ms_sum` 窗口可能含旧 Session 销毁；O1a 已把它们分别剥离为 `ge_es_import_ms` 与 `session_teardown_ms_sum`，旧 `kge_host_extra_ms` 在 O1a 修正前不作为归因依据。

### 数值差分与误差

- 80/80 driver differential 通过：60 个 manual same-strategy + 20 个 auto-vs-selected-direct，80 组 × 6 实例 = **480 对 direct↔lowered NPZ 文件**（文件对比较数，不是 960 个不同 NPZ 文件；正式 run 的 `npz/` 实有 840 个 `.npz`，部分 direct 输出在 manual/auto 间复用）；每个 NPZ 含 7 个数值数组，对应 **3,360 次数组级数值比较**，另有 1 个字符串数组（`strategy`）不纳入数值 max-abs-diff；direct-vs-lowered `max_abs_diff = 0.0`（阈值 `1e-5`），key/shape 全部匹配，manual 与 auto 的 group-structure 比较全部通过（80/80 `structure_ok=true`）。
- 对 OpenFold CPU 参考：pair `5.085021257400513e-07`、triangle `5.047768354415894e-07`、attention `5.066394805908203e-07`、evoformer_small `3.814697265625e-06`；**全局最大观测误差 `3.814697265625e-06`**，140/140 `validation_ok=1`。**阈值 `0.05` 是 adapter 宽松失败门禁，不是实测精度声明。**
- 独立 verifier：`ok=true`、`cells=140`、`diffs=80`、`npz_files_compared=480`、`independent_max_abs_diff=0.0`、`manifest_entries_checked=1708`、`error_count=0`（`/tmp/opencode/of-ge-orch/independent-verify-full.json`）；`sha256-manifest.txt` 共 1,708 行（80 plans + 80 descriptors + 140 ledgers + 140 json + 280 logs + 980 NPZ 目录文件 + 8 根级文件）。

## 边界与复现

### 边界与不可声称项

- **固定负载**：一个固定六实例 fixture（`features.pkl`，lengths `59,59,48,48,32,32`）与四个小型真实模块。四个模块的 steady 数值几乎一致（模块间近似平台期），主要由这些极小 shape 下重复的 GE 执行/sync 下限主导；**不能外推为完整 OpenFold/AlphaFold 端到端推理、蛋白尺度序列、分布式推理或生产吞吐**。
- **统计边界**：全部 60 个 paired series 为 round-median `n=5`、`n_samples=5`、`low_confidence=true`；本页不添加 p 值/置信区间，也不声称统计显著或普适最优。
- **Host/端到端**：不能把 Host prepare、cold、D2H、validation 与 steady 相加；本轮未实现/未验证 `kge_ge_cached_async`（plan/graph/session cache 与异步 overlap）；未做真实请求级端到端测试。
- **其他**：不能声称 CostModel 为 GE 标定（其为 ACLNN 标定）；不能声称做了读取冲突检测（`reads` 为空）；`ge_manual_padded_batch` 只是人工物理策略上限消融，不是产品主基线。
- **未覆盖**：第二长度向量/更多蛋白数/更大规模、跨 CANN 版本或硬件环境、完整 EvoformerBlock/Stack 与完整 AF2 pipeline。

### 证据身份与复现

- 基线 commit `a4d78aee9d646b091ff0edc8c923fea952c441a8`；dirty worktree snapshot（`git_dirty=true`，`summary.json` 记录 `git_dirty_files=18`；`SNAPSHOT.txt` 列 17 项，差异为运行期出现的 `fusion_result.json`，另见报告 §8.4）。
- 正式证据根（仓库外，只读）：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae`；发布快照：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae`（CPU 侧同步视图为 `SNAPSHOT.txt` 与 `src/`，NPU 主机另有 planner 二进制，见下）；smoke+ 门禁：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae`（7 变体单轮，7/7 通过、4 差分，不作正式统计来源）。
- 早期 smoke/隔离目录边界（仓库外只读；它们不是正式五轮 140-cell 统计来源，通过状态按目录区分）：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke-20270101T0627Z-a4d78ae/` 为早期 2-cell smoke，2/2 passed、`orch.exit=0` 但无 `matrix.exit`；`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/quarantine/orch-smoke-20270101T062437Z-a4d78ae-wrapper-console/` 为 wrapper/覆盖保护事故隔离目录，仅有 `console.log` 与 `orch.exit=2`，无 `summary.json`/`matrix.exit`，**不是通过证据**；`orch-smoke7-20270101T0631Z-a4d78ae/` 是 7/7 PASS 的 smoke+ 门禁（`orch.exit=0`、`matrix.exit=0`），但不是正式五轮统计来源，不应改为失败。
- 锁/退出码：`orch.lock`（0 bytes）、`orch.exit=0`、`matrix.exit=0`；产物：140 json、280 logs、80 plans、80 descriptors、140 ledgers、840 NPZ + 140 `index.json`、manifest 1,708 行；`summary.json` 3,484,527 bytes sha256 `c1c6117633aa0f71cd09f2babbed9f237146db3cb79a54be1d8a38d387234e2a`。
- 环境：CANN 9.3.0（inner `V100R001C13B066`）、Python 3.12.9、numpy 2.5.5、torch 2.10.0+cpu、torch_npu 2.10.0.post7、`npu-smi 25.5.5`、Ascend910（`/dev/davinci4`、`/dev/davinci5`）。
- 审计披露（CPU/NPU 文件系统边界）：运行记录中的 release-root planner 路径在 preflight 为 `exists=true`/`executable=true`，与证据一致。CPU Pod 与 NPU Pod 的 `/mnt/workspace` 不共享，部署采用选择性 `rsync`；planner 在 NPU 侧 release 根编译，协调者只拉取证据 `--pull-dir` 未拉取编译产物，因此本地 CPU 视角的 release 根仅见 `SNAPSHOT.txt` 与 `src/`。协调者在 NPU 主机通过 `/usr/local/bin/remote_tool.sh exec --no-sync` 复核：`openfold_kge_planner_cli` 仍存在（383,112 bytes），sha256 `8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c` 与已知快照一致；这不是 missing-artifact 异常，不列为 O5 未解决问题。复现时仍应在执行 benchmark 的机器上从源码编译 planner 到 `/tmp`（见下方复现命令）。协调者摘要中「5 轮 padded/auto padding 合计 36,340」与原始 ledger 不符（逐 cell 7,268；padded/auto 60 cell 合计 436,080），本页与报告以原始 ledger 复算为准。

复现（从包含 `cpp/` 与 `scripts/` 的源码根目录执行：当前 worktree 根目录，或使用远端发布快照时的 `$REL/src`，其中 `$REL=/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae`；发布外层根目录 `$REL` 含 `SNAPSHOT.txt`、`src/` 与编译好的 planner，但它本身不是 `cpp/...` 路径的源码根目录。新输出与重新编译的二进制写入 `/tmp`，不要覆盖发布二进制或正式证据目录）：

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

### 相关页面

- 中文报告：[reports/openfold_ge_orch_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)；英文报告：[reports/en/openfold_ge_orch_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md)
- 设计文档：[docs/design/of_ge_orchestration_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/docs/design/of_ge_orchestration_benefit.md)
- 前置 T5 报告：[reports/openfold_ge_2x2_validation.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_2x2_validation.md)
- 现有 OpenFold 场景页：[OpenFold / AlphaFold 真实模块场景](ai4s-openfold.md)
- 方法论：[方法论与协议](../benchmarks/methodology.md)
- 关系规划：[关系规划层](../internals/relation-planning.md)
- 路线图：[路线图与遗留任务](../reference/roadmap.md)
- 英文页面：[OpenFold GE Orchestration Benefit](https://xuefenghao5121.github.io/kge-lang/scenarios/openfold-ge-orchestration/)
