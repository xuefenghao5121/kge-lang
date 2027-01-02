---
title: "支持矩阵"
description: "KGE-LANG 支持能力、策略回退与基准协议。"
---

# 支持矩阵

## 1. 关系类型与执行支持

| 能力 | Host 规划 | 真机 NPU 执行 | 说明/边界 |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | 支持 | 支持 | 真实 ACLNN expert MLP；`--planner serial/parallel/auto/decision` |
| 共享权重 dense 合并（MoE/多塔） | 支持（`relation_exec --planner decision`） | 支持 | `weight_groups.txt`；关系合并 + CostModel 物理分组；KV/Beam 不适用 |
| KV `auto/shared/tiled/direct` 策略 | 支持 | 支持 | `kge_kv_runner`：`aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax` |
| KV reducer `sum` / `max` | 支持 | 支持 | 其它 reducer / 自定义 lowering 仍为规划扩展 |
| KV union/tiled inverse | 支持 | 支持 | 全量前向与反向映射校验 |
| KV 设备 prepared binding | 支持 | 支持 | `BindingGuard`：snapshot/指针/bytes/shape/op/config |
| MoE Host 计划缓存 / workspace | 支持 | 支持 | `--plan-cache`、`--prepared` |
| MoE 设备 prepared binding | 支持 | 支持 | `--prepared`；`BindingGuard`：snapshot/指针/rows/cols/mode/row_limit/plan 指纹；`--invalidate-binding-at` |
| 运行时 reference check | 支持 | 支持 | `--reference-check=off\|sampled\|full`，fail-closed |
| ResourcePlan / 内存预算 | 支持 | Fail-closed | `--memory-budget-bytes` 超限拒绝 |
| ReducerContract / MappingContract | 支持 | 支持 | lowering + 双向映射校验 |
| Backend 契约 / GE 适配 / Artifact Cache | 支持 | 支持（GE FP32 plan adapter） | `backend.hpp` 能力/回退、ArtifactCache、differential check、`--backend`、`--dump-plan`；OpenFold 另有 ScenarioPlan JSON→GE 共享 lowering（`scripts/kge_ge_lowering.py` + `scripts/ge_openfold_scenario_adapter.py`），T5 严格 direct（`ge_direct_baseline`）/lowered（`kge_ge_lowered`）2×2 共 28/28 通过、NPZ `max_abs_diff=0.0`；该 lowering 路径与 ArtifactCache 相互独立，不代表 ArtifactCache 已在此路径落地 |
| 分布式 halo / paged offload | 规划中 | 不支持 | 仅 Host 设计方向 |
| Autograd / VJP | 不支持 | 不支持 | 预留双向 MappingContract |

## 2. 策略与回退

| 策略 | 选择条件 | 回退 |
|---|---|---|
| Dense serial/parallel | `CostModel` 估算；`--decision-strategy auto/serial/parallel` | 小任务自动 serial |
| KV `auto` | greedy bucket + 结合/确定性 + overlap/budget/min_rows | direct + fallback reason |
| KV `shared` | 显式；忽略 min_rows，保留代数/overlap/budget | non-associative/non-deterministic/low_overlap/budget 回退 direct |
| KV `tiled` | 按 `tile_relations`/`tile_rows` 连续分块，tile 内 shared/direct | tile 低重叠/预算/代数回退 direct |
| KV `direct` | 强制逐关系 direct | 无 |
| Plan cache | snapshot/version/config 匹配 | 失效重算，记录 invalidations/evictions |
| Prepared binding | guard 校验通过 | guard 失效显式重建/重新绑定 |

## 3. 基准协议

- **主对比口径**：一般用户未使用 KGE-LANG 的常规 PyTorch/torch_npu 实现（before） vs 使用 KGE-LANG runner（after）；相同负载/dtype/全量校验；Host 与 E2E 分开报告；内部 grouped/bucketed 与 CANN GE 仅作消融/参考；
- **Host pre-NPU**：`plan_ms_total`、`select_ms`、`decision_ms`、`group_plan_ms`、`pack_ms`、`host_pre_npu_ms`；
- **执行分段**：`launch_ms_total`、`sync_wait_ms`、`d2h_ms`、`e2e_ms` 单独报告；
- **KV device**：`plan_ms`、`h2d_kv_ms`、`prepare_ms`、`binding_ms`、`launch_ms`、`sync_wait_ms`、`e2e_ms`；
- **正确性**：全量 token 校验、checksum、`plan_equivalent`、KV CPU reference；
- **缓存/绑定口径**：`plan_cache_*`、`prepared_mode/prepare_ms`、`binding_*` 独立统计，不把缓存命中或 prepare 时间混入规划时间；
- **Host-only 与 E2E 分离**：不以 E2E 替代 Host pre-NPU 结论；性能声明需注明测量边界、worker 数、样本数与重复次数。
- **OpenFold GE 计时字段（T5 起，只增不改）**：`steady_median_ms_sum`/`steady_min_ms_sum` 仅含图执行 + sync；`graph_construct_ms_sum` 为 Python `GraphBuilder.build_and_reset` 一次性构图/reset 成本（T5 lowered 约 363–397ms，direct 约 1.46–19.96ms）；`graph_build_ms_sum` 为 `Session(...)` + `add_graph`（**不是** GraphBuilder 构造，lowered individual 约 700–721ms）；`lowering_ms` 为规划/分批/lowering host 成本；`input_h2d_ms_sum`/`d2h_ms_sum` 为 H2D/D2H 数据移动；`kge_host_extra_ms` 为 lowered 相对 direct 的额外一次性 host 成本。construct/build/lowering/H2D/D2H 均在 steady 计时外，不得记为稳态回归。**O1a 口径更正**：T5 lowered `graph_construct_ms_sum` 约 363–397ms 的首批次含惰性 `ge.es` import，不是纯 GraphBuilder 成本（O1a 拆为 `ge_es_import_ms`）；旧 T5 individual `graph_build_ms_sum` 窗口可能含旧 `Session` 销毁（O1a 拆为 `session_teardown_ms_sum`）；旧 T5 `kge_host_extra_ms` 估算（365–415ms，公式 `(lowering_ms + graph_construct_ms)_lowered − graph_construct_ms_direct`）在 O1a `disjoint_top_level_v2` 修正前**不作为归因依据**；O3/O4 改用顶层互不嵌套的 `host_prepare_ms` 窗口之差（KGE：`planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`；direct：`graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`），嵌套诊断字段不重复求和，Host prepare 不得与 steady 相加。
- **OpenFold 精度门禁区分**：adapter 内部宽松 fail 阈值为 `max_abs_err <= 0.05`，`0.05` **不是**实测精度；T5 对 CPU 参考的观测最大误差约 `5.05e-07`–`3.81e-06`。严格矩阵的 direct-vs-lowered differential 门禁为 `1e-5`，实测 12 个手动组 + 4 个 auto 组（每组 6 个 NPZ 实例）全部 `max_abs_diff=0.0`。

## 4. 已验证硬件/运行时

- Ascend NPU `Ascend910_9362`（2 chip，每 chip 20 AICore@1650MHz，64GB HBM，`dav-2201`）。
- Linux aarch64，CANN 9.2.0；MoE/KV/Beam 为真实 ACLNN 内核。**CANN 9.2.0 对应 T5 之前的历史报告环境**，该环境下的旧 GE/ACLNN 表必须保留“历史”标注，不得与 T5 数字混表。
- **T5 严格 OF-GE-2x2 真机环境（2026-12-31）**：CANN 9.3.0，inner `V100R001C13B066`（`/home/developer/Ascend/cann-9.3.0`），设备 `/dev/davinci12`、`/dev/davinci13`，`npu-smi 25.5.5` / Ascend910，Python 3.12.9、numpy 2.5.5、torch 2.10.0+cpu、torch_npu 2.10.0.post7；commit `2c3032d763c8e37dba46c3368fde4cdebfcac11c`，schema `of_ge_2x2_matrix_v1`，28/28 通过。
- **OF-GE-Orch O3 真机环境与身份（正式五轮，证据 run `orch-full-20270101T0632Z-a4d78ae`）**：基线 commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` 加 dirty worktree 快照——`summary.json` 记录 `git_dirty_files=18`，`SNAPSHOT.txt` 列 17 项，差异为运行期生成的 `fusion_result.json`（报告 §8.4）；CANN 9.3.0（inner `V100R001C13B066`）、Ascend910，证据使用 `/dev/davinci4`、`/dev/davinci5`，Python 3.12.9、numpy 2.5.5、torch 2.10.0+cpu、torch_npu 2.10.0.post7、`npu-smi 25.5.5`。规模与结论：4 模块 × 7 变体 × 5 轮 ABBA = **140 cells**、**80 differentials**、**480 对 direct↔lowered NPZ**（3,360 次数组级比较），direct-vs-lowered `max_abs_diff=0.0`、**80/80 `structure_ok=true`**，O5 终审 **PASS**（open blocker/major/minor = 0/0/0）。**边界**：固定六实例 fixture（lengths `59,59,48,48,32,32`）与四个小型真实模块，不外推完整 OpenFold/AF2 端到端或生产吞吐，不声称 KGE 专属 E2E 加速；plan/graph/session cache 与异步 overlap 本轮未实现/未验证。
- CPU 单元测试与 Python 原型用于 Host 规划/校验。
