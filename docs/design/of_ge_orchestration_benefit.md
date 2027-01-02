# OF-GE-Orch 设计：渐进式关系建模、编排收益归因方法学与 T5 证据审计

| 项 | 值 |
|---|---|
| 状态 | 设计稿（只做关系建模、归因方法学、只读证据审计与文档落地；**不含 benchmark driver 实现、不跑真机、不做 docmd 构建**） |
| 基线 | 分支 `xuefenghao5121/of-ge-2x2`，`HEAD` = `a4d78aee9d646b091ff0edc8c923fea952c441a8` |
| 日期 | 2027-01-01 |
| 前置设计 | [of_ge_2x2_lowering.md](of_ge_2x2_lowering.md)（ScenarioPlan JSON、GE 共享 lowering、严格 2×2） |
| 前置证据 | T5 严格 2×2：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean/`，报告 [reports/openfold_ge_2x2_validation.md](../../reports/openfold_ge_2x2_validation.md) |
| 术语 | **direct baseline** = 三个 legacy `scripts/ge_openfold_*_adapter.py` 的原生 `build_graph` 路径；**KGE+GE lowered** = ScenarioPlan JSON → `kge_ge_lowering.py` → `ge_openfold_scenario_adapter.py`；**语义关系组** = `ScenarioPlan.groups[]`；**物理执行组** = `plan_batches()` 推导出的一次 GE Graph/Session/run 对应的 batch |

**验证声明**：本文所有「已核实」结论来自两类只读操作：读码（引用 `路径:行号`，行号以 `a4d78ae` 为准；T5 真机实际运行的是 `2c3032d` 发布快照，见 §10.1）与对 T5 证据目录的只读 JSON 解析（`python3 -I`，未写入任何字节）。本文**没有**任何新的设备侧时延或精度数字；所有标「待 O3」的阈值、轮数、cell 数都是方案，不是结果。

---

## 0. 结论先行

- **T5 证明的是正确性与身份，不是编排收益。** 28/28 通过、16 组 NPZ 差分全 `0.0`，说明 lowered 路径与 direct 路径在 GE 上逐位等价；同策略 steady 平价（direct vs lowered 差异在 −6.5%…+3.2% 之间，单轮 `iters=5`）。`grouped_by_length/padded_batch` 相对 `individual` 的 steady 下降（direct：pair 2.01×/5.23×，triangle 1.99×/5.32×，attention 1.70×/2.19×，evo 1.83×/4.04×）在 legacy direct 路径用 `--manual-strategy` 同样能拿到，**是策略收益，不是 KGE 独有编排收益**。
- **T5 的 Host 侧数字目前不可用于归因。** 读码发现两处计时窗口伪影：(a) lowered 的 `graph_construct_ms` 首批次包含 `build_lowered_graph` 内部的惰性 `from ge.es import ...`（T5 首批次 359–395 ms，后续批次仅 0.9–4.2 ms），T5 报告与 docmd 把它写成「GraphBuilder build/reset 成本」；(b) lowered 在同一循环内每个 batch 新建 `Session`，旧 `Session`（含 `out/dev/stream`）在 `graph_build_ms` 窗口内销毁，而 direct 的 `run_group` 是函数作用域、销毁在窗口外，于是 lowered 每多一个 batch 多付约 140 ms。T5 的 `kge_host_extra_ms`（365–415 ms）主要由 (a) 构成，**不是 KGE planning/lowering 成本**。
- **direct 路径没有 H2D/D2H/validation/submit/sync 分段计时**（T5 12 个 direct cell 这些字段全为 `null`），两条路径的 Host 侧 E2E 无法比较；lowered 的 `d2h_ms`（每 batch 22–657 ms，按实例随 N² 增长、约 0.021–0.031 ms·N²）量级可疑且未复核。
- **T5 没有持久化 plan JSON 与 lowering descriptor**（adapter 写入临时目录后删除），KGE 格的关系账本无法从 T5 证据重建，只剩 `instances/primitives/groups` 计数与指纹。
- **KGE 路径的唯一分组决策确实在 C++ planner + `plan_batches`**：矩阵驱动只传 `--manual-strategy`，lowered adapter 不含 Python 分组；手工分组逻辑只存在于三个 legacy adapter 的 `legacy_groups()`，这是 baseline 的合法来源，必须进账本并标注文件行号。
- OF-GE-Orch 的可归因价值不在 steady 加速，而在：**自动决策（零人工）、关系合法性校验与计划指纹、可审计的关系账本、Host 准备成本的透明化**；这些必须用「决策遗憾 + 分层归因 + 配对多轮」来证明，并用关系账本让 O2 能逐条回溯到 plan JSON。

---

## 1. 目标与非目标

### 1.1 目标

1. **证明或证伪** KGE-LANG 渐进式关系中心编排框架（[cpp/kge/core/progressive_relation.hpp](../../cpp/kge/core/progressive_relation.hpp)）在 CPU+NPU / GE 后端上的可归因价值，按 §5.4 的三层归因把「策略收益」「KGE 编排收益」「不可归因项」分开报告。
2. **建立关系账本**（§4）：对每条执行路径（KGE 与 legacy GE direct）产出可机器校验的关系账本，使 O2 能从任一性能数字回溯到模块实例 → primitive → 关系组 → GE 子图 → 输出切片。
3. **建立可复现的配对实验**（§6、§7）：多轮交替 A/B、同模块/同长度/同环境配对、缺失值与超时诚实记录。
4. **给出 docmd 同步方案**（§8）：新增中英文 Orchestration 页面并修正 T5 文档中关于 `graph_construct_ms` 的错误归因。

### 1.2 非目标

- 不重跑 T5 28 格作为「新证据」；T5 仍是正确性/身份/差分的权威证据，OF-GE-Orch 只在其上叠加多轮配对与账本。
- 不声称覆盖完整 AF2/Evoformer：`EvoformerSmallStack` 是简化验证模块（21 primitives，[ai4s_templates.hpp:117-141](../../cpp/adapters/ai4s/ai4s_templates.hpp)）。
- 不把本轮同步 adapter 的结果表述为「已验证异步 overlap」；`kge_ge_cached_async` 只定义接口与验收（§3.4），不在 O1/O3 实现。
- 不修改 T5 的 schema（`of_ge_2x2_matrix_v1`）、证据目录或报告原文；T5 文档中的错误归因在 O4 以「更正说明」方式补充，不改写历史数字。
- 不把 GE kernel 性能、H2D/D2H、跨后端（GE/ACLNN/PyTorch）差异、人工分组策略本身的收益归因成 KGE 编排收益。
- 不在 benchmark driver 中实现第二套 Python 自动分组决策。

---

## 2. 术语与四层 IR 映射

### 2.1 四层定义（以 C++ 为唯一权威）

| 层级 | C++ 结构体 | 定义 | 代码 |
|---|---|---|---|
| **L0 PrimitiveRelation** | `PrimitiveRelation` | 最小可组合的动态操作/视图/读写/依赖实例 | `progressive_relation.hpp:94-115` |
| **L1 RelationGroup** | `RelationGroup` | 合法、可共享、可联合 lowering 的 primitive 集合 | `:117-122`；合法性 `can_group_primitives` `:211-239` |
| **L2 RelationModuleTemplate** | `RelationModuleTemplate` | 可复用 primitive DAG、权重绑定、输入输出契约 | `:72-80`；模板算子 `PrimitiveTemplateOp` `:61-70` |
| **L2 RelationModuleInstance** | `RelationModuleInstance` | 模板绑定具体 `id`、权重存储、dtype/layout/shape/write_ids | `:82-92`；校验 `validate_module_instance` `:131-149` |
| **L3 ScenarioPlan** | `ScenarioPlan` | `instances + primitives + groups + plan_contract` | `:124-129`；整体校验 `verify_scenario_plan` `:241-270` |

每层都带显式 `ContractDescriptor{contract, observation, impact, verified}`（`:21-26`）。

`PrimitiveRelation` 的全部字段（`:94-115`）：`id, module_instance_id, template_type, layer, op(OpKind), role, weight_storage, weight_binding, dtype, layout, shape, reads, writes, reducer, deps, padding_equivalent, contract, input_roles, attrs, output`。`OpKind` 共 15 个枚举值（`:33-38`）；OpenFold 四模板只用其中 `LayerNorm, MatMul, BatchMatMul, Softmax, Add, Mul, Elementwise, Reshape, Transpose`。

### 2.2 L2：模板 → 实例 → primitive 的字段映射

`expand_module_instance`（`progressive_relation.hpp:151-182`）把 `RelationModuleTemplate` + `RelationModuleInstance` 展开为 L0：

| `PrimitiveRelation` 字段 | 来源 | 规则 | 行 |
|---|---|---|---|
| `id` | 实例 + 模板序号 | `(in.id << 16) \| (i+1)` | `:160` |
| `module_instance_id` | 实例 `id` | 直接拷贝 | `:161` |
| `template_type` | 模板 `type` | 直接拷贝 | `:162` |
| `layer` | 模板序号 | `i` | `:163` |
| `op / role / weight_binding / input_roles / attrs / output` | 模板算子 | `PrimitiveTemplateOp` 的同名字段 | `:164,:169-171` |
| `weight_storage` | 实例（仅当算子有 `weight_binding`） | 否则 0 | `:165` |
| `dtype / layout / shape` | 实例 | 直接拷贝（OpenFold 下所有 primitive 的 `shape` 都是实例 shape） | `:166` |
| `reducer` | 算子 `reducer`，否则实例 `reducer`（默认 `"sum"`） | OpenFold 模板两者皆空 | `:167` |
| `padding_equivalent` | 实例 | 直接拷贝 | `:168` |
| `deps` | 模板 `deps`（模板内 0 基索引） | 编码为 `(in.id<<16)\|(d+1)` | `:172` |
| `writes` | 实例 `write_ids` | 每个 primitive 都写全部 `write_ids` | `:173-174` |
| `reads` | **未赋值** | OpenFold 下恒为空 | — |
| `contract` | 固定描述 | `op=<op>,role=<role>`，`verified=true` | `:175-178` |

`RelationModuleInstance` 字段语义（`:82-92`）：`id`（非 0，`write_ids` 与 primitive id 的高 16 位）、`template_type`（必须等于模板 `type`）、`weight_storage`（模板有绑定则必须非 0）、`dtype`（仅 FP32=1）、`layout`（仅 0）、`shape`（全正；planner 产出 `[1,L,L,c_z]`，padded 时 `L=max_len`）、`write_ids`（非空且唯一）、`reducer`、`padding_equivalent`。OpenFold 四模板各有一个模块级 `weight_bindings`（`ai4s_templates.hpp:34,:43,:86,:118`），因此实例 `weight_storage=1`，同模块所有实例共享同一组权重——这是 §5.4「权重复用」归因的根据。

### 2.3 L2：四个 OpenFold 业务模块

| module_key | C++ `template_type` | 模板 primitives | `weight_bindings` | 模板 `inputs` | 说明 |
|---|---|---:|---|---|---|
| `pair` | `PairTransition` | 4（`ln, lin1, relu, lin2`） | `pair_weights` | `pair_tensor, mask` | [ai4s_templates.hpp:33-40](../../cpp/adapters/ai4s/ai4s_templates.hpp) |
| `triangle` | `TriangleMultiplicativeUpdate` | 18 | `triangle_weights` | `pair_tensor, mask` | `:43-63`；Triangle multiplication outgoing |
| `attention` | `OpenFoldTriangleAttention` | 28 | `attention_weights` | `pair_tensor, mask` | `:85-116`；Triangle attention |
| `evoformer_small` | `EvoformerSmallStack` | 21 | `evoformer_weights` | `pair_tensor, mask` | `:117-141`；简化 stack，**不是**完整 AF2/Evoformer |

module_key → template_type 的唯一映射表是 `OPENFOLD_TEMPLATE_KEYS`（[kge_ge_lowering.py:356](../../scripts/kge_ge_lowering.py)）。

### 2.4 L0：一条 PrimitiveRelation ≠ 一个 GE kernel ≠ 一次 launch

模板里的每个算子展开成**一条** L0 关系（LayerNorm、MatMul/Linear、BatchMatMul、Softmax、Add、Mul、Relu/Sigmoid、Reshape、Transpose…）。lowering 后，一条 primitive 可能展开为**多个 GE sub-op**。以 `PairTransition.lin1`（`MatMul`，`out_dim=Ch, bias=1`）为例：

```text
PrimitiveRelation id=65538 role=lin1 op=MatMul
  -> GE sub-op 1: Reshape(normed, [B*N*N, C])      # 视图
  -> GE sub-op 2: MatMulV2(x2, W:lin1, b:lin1)     # 计算节点
  -> GE sub-op 3: Reshape(y, [B,N,N,Ch])           # 视图
```

`PairTransition` 整模块：4 primitives → 9 个 GE 计算节点（T5 `ge_nodes=9`，`node_types={LayerNorm:1, Reshape:4, MatMulV2:2, Relu:1, Mul:1}`）。注意 `lin2` 的模板 `inputs` 含 `mask`（`ai4s_templates.hpp:40`），lowering 据此追加 `Mul(y, mask_c)` 子图——这是模板里的**乘法 mask 约定**，不是新的 primitive。

因此需要 **lowering map**：`primitive_id/role → GE sub-op/tensor/output`。现状：lowered descriptor 的 `ops[]` 已含 `{seq, prim, op_kind, role, output, shape, ge[{op, inputs, outputs, attrs}]}`（`kge_ge_lowering.py:1554-1562`），但 `prim` 只记录批内**第一个成员**的 primitive 索引（`:1575`），其余成员索引需从 `(instance, layer)` 反推；且 descriptor 没有持久化（§10.1 第 8 条）。账本 schema（§4）要求 lowering map 显式列出全部成员 `primitive_ids[]`。

「launch」口径：adapter 可观测的最小下发单位是一次 `Session.run_graph_with_stream_async`（每个执行组每次迭代 1 次）；GE 内部 kernel launch 数**不可观测、不声明**，只用 `ge_nodes` 与 `node_types` 作结构代理。

### 2.5 L1：语义关系组 vs 物理执行组（必须严格区分）

| 维度 | 语义关系组 Semantic RelationGroup | 物理执行组 / GE batch（Physical Execution Group / Batch Descriptor） |
|---|---|---|
| 来源 | `ScenarioPlan.groups[]`（C++ planner） | Python `plan_batches()`（`kge_ge_lowering.py:1015-1029`，核心 `_analyze_plan_batches` `:845-1012`）与 lowered descriptor `batches[]`（`:1614-1626`） |
| 字段 | `id, primitive_ids[], group_key, contract` | `batch_id, instance_ids[], lengths[], B, N, padded, strategy, graph_inputs[], graph_outputs[{name, shape, instance_slices[]}], ops[], weight_bindings[]` |
| 表达 | 合法关系集合、同类契约、按 role 聚合/联合 lowering 的可能性 | 一次 GE Graph/Session/run 聚合执行 |
| 构造规则 | 贪心 O(P²)：同 `role`、不同实例、策略门控（`individual` 单元素；`grouped` 同 shape；`padded` 需 `padding_equivalent`）、逐对 `can_group_primitives`（[openfold_kge_planner.hpp:69-93](../../cpp/adapters/ai4s/openfold_kge_planner.hpp)） | 对实例做 Union-Find：同组 primitive 的实例合并（`:899-915`），按分量内最小实例索引排序（`:921-923`） |
| `group_key` | `template_type:role:strategy`（`:90`） | 无 group_key；用 `(batch_id, strategy_inferred)` |
| 数量关系（T5 向量 `[59,59,48,48,32,32]`） | individual：每 primitive 一组；grouped：每组 2 实例；padded：每组 6 实例 | individual 6、grouped 3、padded 1 |
| 校验 | `verify_scenario_plan`：非空、引用已知 primitive、两两合法、**完整覆盖**（`:241-270`） | 批内 N 唯一（`:930-934`）、padded `N==max(lengths)`（`:937-941`）、非 padded 同 shape（`:942-945`）、每个 `(batch, layer)` 恰被一个语义组覆盖且成员完全一致（`:957-976`）、策略结构推断与 `plan.strategy` 匹配（`:978-1003`）；任一失败抛 `LoweringGroupError`，fail-closed |

三种策略都是**物理关系组构造/聚合策略**，由 planner 以语义组的形式表达、由 `plan_batches` 转成物理组：

- `individual`：每个 protein/module instance 一个执行组，`B=1`；
- `grouped_by_length`：按长度（shape）、权重绑定与执行键聚合；planner 名 `grouped`；
- `padded_batch`：在 `padding_equivalent=true` 时更大聚合；必须同时记录有效元素、padding 元素与 padding 开销（§4.4 `padding` 块）；planner 名 `padded`。

planner 名 ↔ 显示名的唯一映射是 `PLANNER_TO_DISPLAY`/`DISPLAY_TO_PLANNER`（`kge_ge_lowering.py:349-354`）。

所有组必须通过：成员完整覆盖、依赖顺序、shape/dtype/layout、权重绑定、mask/padding 等价、lowering 算子与输出形状校验；不满足则 fail-closed。现状落实点：C++ `verify_scenario_plan`（覆盖/合法/依赖）、`validate_primitive_relation`（`:184-209`，含 LayerNorm `normalized_shape`、Softmax `axis`、Reshape `shape`、Transpose `dims`）、Python `load_scenario_plan`（schema/指纹/索引/环/覆盖，`:460-`）、`validate_lowered_batch/descriptor`（`:1736-`, `:1954-`）。

**已核实的建模边界（必须披露）**：OpenFold primitive 的 `reads` 恒为空（§2.2），`can_group_primitives` 的冲突检测只覆盖 `writes`（`:227-237`）；「读依赖」只通过 `deps` 表达。账本与文档不得声称做了读写冲突检测。

### 2.6 L3：ScenarioPlan 是 KGE 路径唯一计划来源

KGE+GE auto/manual 的唯一计划链路：

```text
C++ planner (openfold_kge_planner_cli.cpp)
  -> ScenarioPlan JSON（--dump-plan-json；scenario_plan_to_json，scenario_plan_json.hpp:1037）
  -> content_fingerprint / legacy_fingerprint / progressive_plan_verified（:1053-1055）
  -> Python load_scenario_plan 校验 schema/fingerprint/verified/结构（kge_ge_lowering.py:460）
  -> plan_batches 推导物理组（:1015）
  -> lower_openfold_scenario 生成 GE descriptors（:1629）
  -> build_lowered_graph（ge_openfold_scenario_adapter.py:118）
  -> GE Session/run（:855-891）
```

- 指纹：`legacy_scenario` 仅用于与 C++ 对照，不作门禁（已知盲区 F2）；`content` = 规范 JSON 的 FNV-1a 64，进哈希核心的是 `schema_version/kind/module/strategy/module_params/template/requests/instances/primitives/groups/plan_contract/verify`，`source/fingerprints/timing_ms/progressive_plan_verified` 除外（`_HASH_CORE_EXCLUDED`，`kge_ge_lowering.py:385`）。
- 门禁两级：L1（Python，总是执行）：`progressive_plan_verified==1`、`verify.ok`、指纹重算一致、结构重校验；L2（C++ `--plan-json` 复核，仅 `--plan-json` 模式）：adapter 调 `planner --plan-json PATH`，要求 `verified==1` 且 `content_fingerprint` 一致（`ge_openfold_scenario_adapter.py:274-297`）。`--auto/--manual-strategy` 模式下 plan 刚由同一 planner 子进程导出，`plan.gate.c_reverify="n/a"`。
- **现状核实**：矩阵驱动 `bench_ai4s_openfold_ge_2x2.py` 只传 `--manual-strategy`/`--auto`（`:255-271`），不含任何分组逻辑；lowered adapter 不含 Python 分组；`_analyze_plan_batches` 是「从语义组推导物理组」，不是第二套决策。唯一的 Python 侧手写分组是三个 legacy adapter 的 `legacy_groups()`：`ge_openfold_adapter.py:253-261`、`ge_openfold_attention_adapter.py:220-228`、`ge_openfold_evoformer_small_adapter.py:228`。**结论：现有代码没有「driver 实现第二套 Python 自动分组」的风险；O1b 的审查项是保持这一点（§6.6 H9）。**
- 需要进 O1 审查的三个 Python 侧「非 plan 来源」：(i) 权重输入名 → OpenFold 参数名的映射表 `PARAM_MAP`（`ge_openfold_scenario_adapter.py:394-448`），plan 的 `weight_bindings` 只给绑定名、不给 state_dict 映射；(ii) padding/mask 的 host 构造在 `_feed_for_batch`（`:698-798`），依据 descriptor 的 `padded/lengths`，语义正确但属于 adapter 而非 plan；(iii) `plan_batches` 在 adapter 与 `lower_openfold_scenario` 内各调用一次（`:1085`、`:1671`），结果一致但计时重复计入 `lowering_ms`。

### 2.7 GE direct baseline 的观测关系账本

GE direct baseline 不经过 KGE IR，**不能伪造 `progressive_plan_verified=1`**（T5 direct cell 恒为 0，`ge_openfold_adapter.py:352`）。为了公平比较同一业务 workload，为 baseline 建立外部 **observational relation ledger**，可恢复的信息：

| 账本条目 | 来源 |
|---|---|
| 模块实例、长度、protein/instance id | adapter `--lengths`、cell JSON `residue_lengths`、`results[s].group_details[].instance_ids/lengths` |
| 执行组、`instance_ids/lengths/B/N` | `group_details[]`（direct 与 lowered 字段同构；direct 多一个 `strategy`，lowered 多 `graph_input_names/graph_output_names/node_types`） |
| 每组 graph node 数 | `group_details[].ge_nodes`；`node_types` 仅 lowered 有（O1a 补 direct） |
| 输出/NPZ key | `npz/<module>/<path>/<strategy>/index.json`：`strategy, group_id, batch_id, instance_id, length, file, max_abs_err, validation_ok`（`openfold_npz_artifacts.py:110-117`） |
| 是否人工选择策略 | cell JSON `mode`（`manual_strategy` / `direct` / `auto` / `plan_json`）、`manual_strategy`、`auto_selected_strategy` |
| 手写分组/聚合逻辑的来源 | §2.6 的 `legacy_groups()` 三处行号 + `run_group()` 的 padding 构造（`ge_openfold_adapter.py:201-211`） |

账本来源标签只有两种，且与路径标签绑定：

```text
ledger_source=kge_scenario_plan       # path=kge_ge_lowered，必须有 plan JSON + descriptor
ledger_source=observational_legacy_ge # path=ge_direct_baseline，progressive_plan_verified 恒为 0
```

### 2.8 与 T5 现有标签的对应

| 本文 taxonomy | T5 cell | adapter | CLI | cell JSON `path` |
|---|---|---|---|---|
| `ge_naive_individual` | `<m>__direct__individual` | legacy | `--manual-strategy individual` | `ge_direct_baseline` |
| `ge_manual_grouped_by_length` | `<m>__direct__grouped_by_length` | legacy | `--manual-strategy grouped_by_length` | `ge_direct_baseline` |
| `ge_manual_padded_batch` | `<m>__direct__padded_batch` | legacy | `--manual-strategy padded_batch` | `ge_direct_baseline` |
| `kge_ge_manual_<strategy>` | `<m>__lowered__<strategy>` | scenario | `--manual-strategy <strategy>` | `kge_ge_lowered` |
| `kge_ge_auto` | `<m>__lowered__auto` | scenario | `--auto` | `kge_ge_lowered` |

---

## 3. OF-GE-Orch 基线矩阵

### 3.1 变体 taxonomy

| 变体 id | 代码路径 | 策略来源 | 分组来源 | 角色 | 可归因 KGE |
|---|---|---|---|---|---|
| `ge_naive_individual` | legacy adapter + `--manual-strategy individual` | 人工（最朴素：每实例一组） | Python `legacy_groups()` | **主基线**（无跨样本编排） | 否 |
| `ge_manual_grouped_by_length` | legacy adapter + `--manual-strategy grouped_by_length` | 人工 | Python `legacy_groups()` | 策略消融 | 否 |
| `ge_manual_padded_batch` | legacy adapter + `--manual-strategy padded_batch` | 人工 | Python `legacy_groups()` | **策略上限消融**，不是产品基线 | 否 |
| `kge_ge_manual_<strategy>` | scenario adapter + `--manual-strategy <strategy>` | planner `--strategy` 强制 | `ScenarioPlan.groups` → `plan_batches` | 隔离计划/lowering/构图成本与等价性 | 仅 Host 准备段 |
| `kge_ge_auto` | scenario adapter + `--auto` | planner CostModel 自动 | 同上 | **KGE 编排方案** | 自动决策 + 保证 |
| `kge_ge_cached_async`（阶段二，仅接口） | 未实现 | planner + plan/graph/session cache + overlap | 同上 | 后续扩展 | 缓存复用 / Host span 压缩 / overlap |

主基线选择的依据是仓库既有方法学：[website/docs/zh/benchmarks/methodology.md](../../website/docs/zh/benchmarks/methodology.md) 第 17 行明确「不把自家 `grouped_packed`/`bucketed_padded` runner 或静态 CANN GE 图当主 before 基线，只放消融/参考附录」。因此 `ge_manual_padded_batch` 只能作为「人工策略上限」参与归因，不得作为 before 主基线。

### 3.2 legacy adapter 默认三策略扫描是基准模式，不是运行时调度器

三个 legacy adapter 在不带 `--manual-strategy` 时固定循环 `individual → grouped_by_length → padded_batch`（`ge_openfold_adapter.py:263-265`、`ge_openfold_attention_adapter.py:125-127`、`ge_openfold_evoformer_small_adapter.py:136`），cell JSON `mode="direct"`。这是**基准扫描模式**：它在一次进程内依次跑三种策略，不是根据输入做决策的运行时调度器，**不能单独作为「GE-native 产品基线」**。OF-GE-Orch 的所有 direct 变体必须显式 `--manual-strategy`，一格一策略；`mode="direct"` 的 JSON 被 driver 的 label gate 拒绝（§6.6 H6）。

### 3.3 默认矩阵与可选扩展

- 默认：4 模块 × 7 变体（3 direct + 3 lowered manual + 1 lowered auto）× R 轮。R=1 时与 T5 的 28 格一一对应。
- 可选 `--baselines`：只跑子集（smoke 时用 `ge_naive_individual,kge_ge_auto`）。
- 可选第二长度向量（如 `[59,8,8,8,8]`，使 `padded` 不再是显然最优）用于检验自动决策多样性；**默认不开启**，列入 O3 可选项，真机前由协调者确认。

### 3.4 `kge_ge_cached_async`（阶段二）接口与验收占位

| 接口 | 语义 | 验收（阶段二） |
|---|---|---|
| plan cache | 跨进程复用 `plans/<content_fp>.json`；planner `--plan-json` 消费模式返回 `load_ms`（`openfold_kge_planner_cli.cpp:131-166`） | `plan_cache_hit=1` 且 `load_ms` 单列；`plan_ms` 不混入 |
| graph/session cache | 同 `(module, strategy, lengths, content_fp)` 复用已 `add_graph` 的 Session | `graph_build_ms` 仅首次；缓存命中率与失效原因记录 |
| overlap | H2D/run/D2H 跨 batch 流水 | 同时报告 Host span 与吞吐，注明 stream/buffer 策略（methodology「异步重叠」条款） |
| 不变量 | 与同步路径 NPZ 差分 ≤ 阈值；ledger `execution_groups` 一致 | 任一不满足 → fail-closed |

本轮（O1/O3）**不实现**上述任一项；现有 `--artifact-cache-dir` 给出即报错「not supported yet」（`ge_openfold_scenario_adapter.py:1045-1046`）。

---

## 4. 关系账本 schema（`of_ge_orch_relation_ledger_v1`）

### 4.1 原则

1. **可回溯**：账本中每个执行组、每条 lowering map 都能指回 plan JSON 的 `primitives[i]`/`groups[i]`（KGE 路径）或 adapter 源码行号 + cell JSON 字段（legacy 路径）。
2. **两层存储**：完整 primitive 列表可能很大（T5 向量下 attention padded 为 168 primitives，更大 workload 会更长），因此定义「完整 JSON artifact + summary 计数/哈希」：`ledgers/<cell_id>.ledger.json` 存完整账本；`summary.json.ledgers[]` 只存计数与 `ledger_sha256`。
3. **不伪造**：legacy 账本的 `plan_identity` 必须为 `null`，且带 `progressive_plan_verified: 0`；KGE 账本必须给出 plan JSON 路径与 sha256。
4. **纯派生**：账本由 O1a 的 `scripts/of_ge_orch_ledger.py` 从已有 artifact 只读生成，不重新做分组决策。

### 4.2 top-level

```jsonc
{
  "schema": "of_ge_orch_relation_ledger_v1",
  "generated_at_utc": "...",
  "git_commit": "<HEAD sha>",
  "evidence_root": "<out_dir>",
  "cell_id": "pair__lowered__padded_batch__r03",
  "ledger_source": "kge_scenario_plan" | "observational_legacy_ge",
  "path": "kge_ge_lowered" | "ge_direct_baseline",
  "progressive_plan_verified": 1 | 0,           // legacy 恒 0
  "variant": "kge_ge_manual_padded_batch" | "ge_manual_padded_batch" | ...,
  "fixture": { "path": "...", "sha256": "...", "first_sample_residues": 59 },
  "lengths": [59, 59, 48, 48, 32, 32],
  "environment": { "cann_version": "9.3.0", "device_nodes": ["/dev/davinci12", "/dev/davinci13"],
                   "npu_smi_summary": "...", "python": "...", "numpy": "...", "torch": "..." },
  "modules": [ ... ], "primitive_relations_summary": { ... }, "semantic_groups_summary": { ... },
  "execution_groups": [ ... ], "lowering_map": [ ... ] | null,
  "plan_identity": { ... } | null,
  "metrics_ref": { ... },
  "source_refs": [ ... ]
}
```

### 4.3 `modules[]`、`primitive_relations_summary`、`semantic_groups_summary`

| 块 | 字段 | 来源 |
|---|---|---|
| `modules[]` | `module_key, template_type, module_version, instance_count, weight_binding, weight_storage_shared: true, template_inputs[], template_outputs[], primitive_count_per_instance` | plan JSON `template/instances`；legacy 由 `module_key` + `ai4s_templates.hpp` 计数推导并标 `derived_from_template_header` |
| `primitive_relations_summary` | `total, per_op_kind{}, per_role{}, instance_span:[min_id,max_id], reads_nonempty: 0, full_artifact:"plans/<cell>.scenario_plan.json", artifact_sha256` | plan JSON `primitives[]`；legacy：`null` 并注明「不经过 IR」 |
| `semantic_groups_summary` | `total, size_histogram{1:n,2:n,...}, group_keys[], coverage_complete: true, cxx_verified: 1` | plan JSON `groups[]/verify`；legacy：`null` |

完整 primitive 列表不在账本内重复，而是引用持久化的 plan JSON（O1a 新增 `--plan-out`）。每条 primitive 可回溯的字段即 §2.2 全表（`id, module_instance_id(JSON 为 instance 索引), template_type, layer, op, role, weight_storage, weight_binding, dtype, layout, shape, reads, writes, reducer, deps, padding_equivalent, contract, input_roles, attrs, output`）。

### 4.4 `execution_groups[]`（物理执行组）

```jsonc
{
  "path": "kge_ge_lowered",
  "strategy": "padded_batch",            // 显示名；KGE 另记 planner_strategy:"padded"
  "batch_id": 0,
  "instance_ids": [1,2,3,4,5,6],
  "lengths": [59,59,48,48,32,32],
  "B": 6, "N": 59,
  "padding": { "padded": true, "valid_elements": 13618, "padding_elements": 7268,
               "padding_ratio": 0.35,           // padding / (valid + padding)，按 N² 空间元素计
               "mask_semantics": "zero-fill + multiplicative mask_c (lin2)" },
  "semantic_group_ids": [1,2,3,4],       // 覆盖本组各 layer 的 groups[] 索引
  "graph": { "ge_nodes": 9, "node_types": {...}, "graph_input_names": [...], "graph_output_names": [...] },
  "npz_keys": [ { "instance_id": 1, "length": 59, "file": "..." } ],
  "launches_per_iteration": 1,
  "timing_ref": "metrics_ref.group_details[0]"
}
```

`valid_elements = Σ lengths_j²`，`padding_elements = B·N² − valid_elements`（均按 `N²` 空间元素计，不含 batch 维与 `c_z` 通道；账本在 `padding.unit="space_elements"` 注明）。T5 向量 padded：`valid = 2·59²+2·48²+2·32² = 13618`，`padding = 6·59² − 13618 = 7268`，`ratio = 7268/20886 ≈ 0.35`。grouped/individual：`padding_elements=0`。

### 4.5 `lowering_map[]`（仅 KGE 路径）

```jsonc
{ "batch_id": 0, "seq": 1, "layer": 1, "role": "lin1", "op_kind": "MatMul",
  "primitive_ids": [65538, 131074, ...],        // 批内全部成员，按 instance 顺序
  "ge": [ { "op": "Reshape", "inputs": ["normed"], "outputs": ["lin1_flat0"] },
          { "op": "MatMulV2", "inputs": ["lin1_flat0","W:lin1","b:lin1"], "outputs": ["lin1_mm"] },
          { "op": "Reshape", "inputs": ["lin1_mm"], "outputs": ["hidden"] } ],
  "compute_nodes": 1, "view_nodes": 2, "output": "hidden", "shape": [6,59,59,32] }
```

来源：持久化的 lowered descriptor `batches[].ops[]`（O1a 新增 `--descriptor-out`）。`primitive_ids` 由 `(instance, layer)` 从 plan JSON 反查，修正 descriptor `ops[].prim` 只记首成员的不足。`compute_nodes/view_nodes` 区分计算节点与 `Reshape/Permute/BroadcastTo` 视图。

### 4.6 `plan_identity`（仅 KGE 路径；legacy 为 `null`）

```jsonc
{ "plan_json_path": "plans/pair__lowered__padded_batch__r03.scenario_plan.json",
  "sha256": "...", "schema_version": 1,
  "content_fingerprint": "15724832207615420054", "legacy_fingerprint": "11947875261119924313",
  "verified": 1, "progressive_plan_verified": 1,
  "cxx_reverify": "n/a" | "ok",                 // 与 cell JSON plan.gate.c_reverify 一致
  "strategy": "padded", "mapped_strategy": "padded_batch", "strategy_inferred": "padded_batch",
  "strategy_degenerate": false,
  "planner": { "cold_plan_ms": ..., "build_ms_by_strategy": {...}, "verify_ms_by_strategy": {...},
               "select_ms": ..., "estimated_by_strategy": {...}, "forced": 1|0 } }
```

（示例中的两个指纹是 T5 `pair__lowered__padded_batch` 的真实值，用于说明格式；其余字段以 O3 产物为准。）

### 4.7 `metrics_ref` 与 `source_refs`

- `metrics_ref`：`{ "cell_json": "json/<cell_id>.json", "summary_json": "summary.json", "summary_cell_pointer": "/cells/<idx>", "fields": ["results.<strategy>.steady_median_ms_sum", "results.<strategy>.group_details", "plan", "lowering", "planner"] }`。
- `source_refs[]`（legacy 必填）：`[{"what":"grouping","file":"scripts/ge_openfold_adapter.py","lines":"253-261","symbol":"legacy_groups"}, {"what":"padding","file":"scripts/ge_openfold_adapter.py","lines":"201-211","symbol":"run_group"}, {"what":"graph","file":"...","lines":"56-86","symbol":"build_graph"}]`。行号由 O1a 的账本生成器在运行时用 `inspect`/`ast` 解析当前 adapter 源码得到并写入，避免手抄漂移。

### 4.8 账本校验（fail-closed）

| # | 检查 | 失败处理 |
|---|---|---|
| LG1 | `ledger_source` 与 `path` 匹配（§2.7 两种组合） | 拒绝 cell |
| LG2 | KGE：`plan_identity.verified==1`、`content_fingerprint` 与 cell JSON `plan.content_fingerprint`、planner 摘要、descriptor 三处一致 | 拒绝 |
| LG3 | KGE：`execution_groups` 的 `instance_ids` 并集 = `1..n`，两两不相交；每个 `(batch, layer)` 的 `semantic_group_ids` 恰一个 | 拒绝 |
| LG4 | KGE：`lowering_map` 覆盖每个 batch 的全部 `layer ∈ [0, L)`，`primitive_ids` 数 == B | 拒绝 |
| LG5 | 两路径：`Σ valid_elements` 相同（同 workload）；padded 组 `N==max(lengths)` | 拒绝 |
| LG6 | legacy：`progressive_plan_verified==0`、`plan_identity==null`、`source_refs` 非空且行号可解析 | 拒绝 |
| LG7 | 配对差分：direct 与 KGE 同策略账本的 `execution_groups` 在 `(instance_ids, lengths)` 多重集上一致（忽略顺序；grouped 的组顺序两路径不同，见 §10.1 第 11 条） | 标记 `structure_mismatch`，`ok=false` |

---

## 5. 性能指标树与归因公式

### 5.1 指标树（O1a 后的目标口径；标「T5 现状」者为已有）

| 类别 | 指标 | 定义 / 窗口 | T5 现状 |
|---|---|---|---|
| 设备稳态 | `steady_median_ms_sum`、`steady_min_ms_sum` | 每 group：`warmup` 后 `iters` 次 `run_graph_with_stream_async + synchronize` 的中位数/最小值，再按 group 求和 | ✓ 两路径 |
| | `group_steady_median[]` | 每组 median（不求和），用于按 `(B,N)` 配对 | ✓ `group_details[].steady_median_ms` |
| 冷启动 | `cold_ms_sum` | 图构建后首次 `run + synchronize`，不含 H2D | ✓ 两路径 |
| | `wall_ms`（subprocess） | driver 用 `perf_counter` 包住整个子进程 | ✓（10.4–15.8 s，被 import/模型/CPU 参考主导） |
| KGE Host | `planner_ms` | `run_planner` 子进程墙钟（含进程创建） | 并入 `plan_ms`，未单列 |
| | `plan_ms`（adapter） | `_acquire_plan` 全窗口：planner 子进程 + `load_scenario_plan` | ✓ 6.0–61.4 ms |
| | `planner.cold_plan_ms` | 进程内 3 候选 build + verify + select | ✓ 0.07–1.14 ms |
| | `verify_ms` | `planner.verify_ms_by_strategy` / 单独 `verify_scenario_plan` | ✓ |
| | `plan_load_ms` | Python `load_scenario_plan`（解析 + 指纹重算 + 结构） | ✗ 未单列 |
| | `plan_batches_ms` | `plan_batches(plan)` | ✗ 未单列（且被调用两次） |
| | `lowering_ms` | `lower_openfold_scenario`：**含第二次 `load_scenario_plan` 与 `_analyze_plan_batches`** | ✓ 2.35–43.5 ms |
| GE 准备 | `graph_construct_ms` | `GraphBuilder` 构图（`build_graph` / `build_lowered_graph`） | ✓ 但 lowered 首批次含惰性 `ge.es` import（§10.1 第 5 条） |
| | `ge_es_import_ms` | 首次 `from ge.es import ...`（一次性；从 construct 窗口剥离） | ✗ |
| | `graph_build_ms` | **`Session(...)` + `add_graph`**，沿用 legacy 语义 | ✓ 但 lowered 窗口含旧 Session 销毁（§10.1 第 6 条） |
| | `session_teardown_ms` | 旧 Session/输出/stream 销毁（显式 `del` + 窗口） | ✗ |
| 数据移动 | `input_h2d_ms` | `host_tensor_fast` 对全部 feed | lowered ✓（0.6–7.1 ms）；direct ✗ `null` |
| | `d2h_ms` | `to_host()` + `np.asarray` + reshape | lowered ✓（每批 22–657 ms）；direct ✗ `null` |
| 校验/IO | `validation_ms` | 与 OpenFold CPU 参考逐实例比较 | lowered ✓（0.04–0.44 ms）；direct ✗ `null` |
| | `npz_write_ms` | `save_instance_npz` 写盘 | ✗ 两路径均未计时 |
| | `host_submit_ms` / `sync_wait_ms` | 每次 steady 迭代拆成提交与同步等待 | ✗ 两路径均 `null`（键存在） |
| 端到端 | `adapter_e2e_ms` | adapter 内部：plan 获取开始 → 最后一个 validation 结束；**不含** import、fixture/模型加载、CPU 参考生成；分段求和可核对 | ✗（现有 `e2e_ms_sum` 恒等于 `steady_median_ms_sum`，`ge_openfold_scenario_adapter.py:1210-1211`） |
| 关系规模 | `modules`、`primitive_relations`、`semantic_groups`、`execution_groups`、`members`、`padding_elements`、`graph_nodes`、`launches_per_iteration` | 来自账本 | 部分可从 cell JSON 推导；`padding_elements`、`launches` 未记录 |

语义约束：`graph_construct_ms` 与 `graph_build_ms` **不得混算**；`steady` 与 `wall/cold/Host/H2D/D2H` **不得相加**称为任何「加速比」；`adapter_e2e_ms` 与 `wall_ms` 分列。

### 5.2 配对比值

```text
ratio(variant_base, variant_kge, metric) = metric[base] / metric[kge]
```

- 配对键：`(module, lengths, round, environment_hash)`；同一轮内 base 与 kge 的 cell 必须同模块、同长度、同 `--warmup/--iters`。
- 每轮 metric 取该 cell 的 `steady_median_ms_sum`；跨 R 轮报告 `median`、`min`、`max` 与 `n`；`p95` 从合并的逐迭代样本（R × iters）计算并附 `n_samples`；`n < 20` 时标注「低置信」。
- 缺失处理：任一侧为 `null` → `ratio=null`，计入 `missing_pairs`，**不插值、不剔除后当成功**；`timeout`/`rc≠0`/label 或 ledger gate 失败 → cell `status≠ok`，`ratio=null`，`failed_cells+1`，`summary.ok=false`。
- 报告 `delta_pct = (kge − base) / base × 100` 时同时给出两轮内的离散度（min/max），单轮数字不得单独成结论。

### 5.3 可比较的 Host 准备段

```text
host_prepare_ms = plan_load_ms + plan_batches_ms + lowering_ms          (KGE only)
                + graph_construct_ms + graph_build_ms + input_h2d_ms      (两路径，窗口语义对齐后)
kge_host_extra_ms = host_prepare_ms[kge] − host_prepare_ms[ge_manual_<s>]
```

只有在 O1a 完成 §6.5 列出的窗口修正（惰性 import 剥离、Session 销毁出窗、direct 补 H2D）之后，`kge_host_extra_ms` 才有意义；T5 的 `compute_host_overhead`（`bench_ai4s_openfold_ge_2x2.py:689-701`）定义保留但不作为归因依据。

### 5.4 三层归因：哪些可归因 KGE，哪些不可

| 层 | 比较 | 公式 | 归因 |
|---|---|---|---|
| ① 策略收益 | `ge_naive_individual` vs `ge_manual_<s>` | `strategy_gain[s] = steady[naive] / steady[manual_s]` | **不可归因 KGE**（人工分组即可获得；T5 观测值见 §0） |
| ② 编排收益 | `kge_ge_auto` vs 三个人工 direct 变体 | `decision_regret_ms = steady[kge_auto] − min_s steady[ge_manual_s]`（每轮，≤ 噪声即为「自动选到最优」）；`steady[ge_manual_<s>] / steady[kge_ge_manual_<s>]`（同策略平价，证明 lowering 不劣化） | **可归因 KGE**：自动决策（零人工）、合法性校验、计划指纹、关系分组/聚合的正确性；**不声称 steady 加速** |
| ③ KGE 净 Host 成本 | `kge_ge_manual_<s>` vs `ge_manual_<s>` | §5.3 `kge_host_extra_ms`，按分段展开 | 可归因：planner/lowering/构图/Session 成本；**剥离 import 与 Session 销毁伪影** |
| ④ 自动决策成本 | `kge_ge_auto` vs `kge_ge_manual_<s>` | `Δplan_ms = plan_ms[auto] − plan_ms[manual]`；`planner.estimated_by_strategy` 三候选 vs 一候选 | 可归因 KGE（CostModel 选择成本） |
| ⑤ 复用/overlap（阶段二） | `kge_ge_cached_async` vs `kge_ge_auto` | `plan_cache_hit`、`graph_build_ms` 首次 vs 命中、Host span 压缩 | 可归因 KGE；本轮**不实现、不声明** |

明确**不可归因**：GE kernel 性能、H2D/D2H 带宽、人工策略本身、GE/ACLNN/PyTorch 跨后端差异、GE 编译器对视图节点的折叠、`Session` 生命周期差异（O1a 修正前）。

额外披露：planner 的 CostModel 常数是从 **ACLNN** 多蛋白运行标定的（[openfold_kge_planner.hpp:115-119](../../cpp/adapters/ai4s/openfold_kge_planner.hpp)，`launch_ms=2.58/1.643`，`compute_unit=40.5e-6/17.94e-6`，`eff(b)=1/(1+0.2(b−1))`），并非 GE 标定；`kge_ge_auto` 在 GE 上的决策质量是「借用的」，文档须写明。T5 中 4 个模块 auto 均选 `padded_batch`，与人工最优一致，但只覆盖一个长度向量。

### 5.5 噪声与样本量

T5 的 steady 量级为 0.18–1.94 ms（6/3/1 个 group 之和），单进程 `iters=5`、单轮；同策略 direct vs lowered 的相对差最大 6.5%（evo grouped 0.7841 vs 0.7328）。在这个量级上，任何单轮 <10% 的差异都不能成结论，因此：多轮、交替顺序、报告 min/max、pooled p95，并把 `decision_regret` 与「同策略平价」都按「是否超出轮间离散度」判定，而不是按点估计判定。

---

## 6. 配对 benchmark driver 设计（给 O1b 实现）

### 6.1 文件与 schema

| 项 | 值 |
|---|---|
| driver | `scripts/bench_ai4s_openfold_ge_orch.py`（新增） |
| host 测试 | `scripts/test_openfold_ge_orch.py`（新增，独立 main，`assert` + 末行 `PASS ...`，失败 exit 1；沿用 `test_openfold_ge_2x2_matrix.py` 风格） |
| 账本生成 | `scripts/of_ge_orch_ledger.py`（O1a，纯 Python，无 torch/CANN 依赖）+ `scripts/test_of_ge_orch_ledger.py` |
| summary schema | `of_ge_orch_benefit_v1` |
| ledger schema | `of_ge_orch_relation_ledger_v1` |
| 复用 | `openfold_npz_artifacts.py`（NPZ/index）、`compare_npz_artifacts` 语义（T5 `bench_ai4s_openfold_ge_2x2.py:914-`）；**不 import** 任何 adapter 的 `build_graph`/`legacy_groups` |

### 6.2 CLI 草案

```text
--openfold-source PATH          默认 /mnt/workspace/.ai4s_deps
--fixture PATH                  默认 $OF/tests/test_data/features.pkl
--planner PATH                  默认 cpp/adapters/ai4s/openfold_kge_planner_cli（O3 用 release 二进制）
--out-dir DIR                   默认 /tmp/of-ge-orch-<utc>；正式目录由协调者指定（§7.1）
--out-json PATH                 默认 <out-dir>/summary.json
--modules pair,triangle,attention,evoformer_small
--lengths 59,59,48,48,32,32     与 T5 同向量，保证可比
--rounds N                      默认 5（§10.4）
--warmup 2  --iters 5           与 T5 一致
--cell-timeout-seconds 1800
--differential-threshold 1e-5
--baselines LIST                变体过滤；默认全部 7 个
--enable-npz / --no-npz         默认开启（差分需要）
--dry-run                       只生成计划与命令，不启动任何子进程、不触碰设备
--lock / --no-lock              真机默认 flock 单实例；dry-run/host 测试关闭
```

### 6.3 执行模型

- 每个 cell 一个独立 subprocess（沿用 T5：隔离 + 证据完整）；进程复用模式留到阶段二（`kge_ge_cached_async`），不在第一版混入。
- **多轮交替 A/B**：每轮对每个模块按固定变体序列生成 cell；第 r 轮的执行顺序按 ABBA 轮换：`r % 4 ∈ {0,1}` 正序，`∈ {2,3}` 逆序（变体序列与模块序列同时反转）。每个 cell 记录 `round, order_position, started_at_utc, ended_at_utc, wall_ms`。
- 同一模块内变体序列：`ge_naive_individual, kge_ge_manual_individual, ge_manual_grouped_by_length, kge_ge_manual_grouped_by_length, ge_manual_padded_batch, kge_ge_manual_padded_batch, kge_ge_auto`——同策略 direct/lowered 相邻，便于配对且 ABBA 抵消漂移。
- 每 cell 完成后立即运行 label gate（§6.6 H6）与 ledger gate（§4.8）；失败不中止矩阵，但 `ok=false`。
- 全部 cell 完成后：差分（manual 同策略 + auto vs 所选策略的 direct）、配对统计（§5.2）、三层归因（§5.4）、`summary.md` 渲染、`sha256-manifest.txt`。

### 6.4 输出目录与 summary 结构

```text
<out-dir>/
  summary.json  summary.md  orch.lock  orch.exit  environment.json  environment.txt
  planned_commands.json
  plans/<cell_id>.scenario_plan.json        # KGE cells（--plan-out）
  descriptors/<cell_id>.descriptor.json     # KGE cells（--descriptor-out）
  ledgers/<cell_id>.ledger.json
  json/<cell_id>.json   logs/<cell_id>.{stdout,stderr}.log
  npz/<module>/<variant>/<round>/...
  sha256-manifest.txt
```

```jsonc
{
  "schema": "of_ge_orch_benefit_v1", "generated_at_utc": "...",
  "git_commit": "<sha>", "git_dirty": true|false, "git_dirty_files": [...],   // 补 T5 N5
  "evidence_root": "...", "dry_run": false, "ok": false,
  "config": {...}, "environment": {...},
  "rounds": [ { "round": 1, "order": "forward", "cells": ["...", "..."] } ],
  "cells": [ { "cell_id", "round", "order_position", "module", "variant", "path", "strategy",
               "cmd", "rc", "timed_out", "wall_ms", "started_at_utc", "ended_at_utc",
               "label_gate": {...}, "ledger_gate": {...}, "metrics": {...}, "status" } ],
  "ledgers": [ { "cell_id", "ledger_source", "ledger_path", "ledger_sha256",
                 "counts": { "modules", "primitive_relations", "semantic_groups",
                             "execution_groups", "members", "padding_elements", "graph_nodes" } } ],
  "differentials": [ ... ],      // manual 同策略 + auto-vs-selected-direct，含 structure 比对
  "pairs": [ { "module", "strategy", "metric", "ratios_by_round": [...], "median", "min", "max",
               "p95", "n", "n_samples", "missing": 0 } ],
  "attribution": { "strategy_gain": {...}, "decision_regret_ms": {...}, "same_strategy_parity": {...},
                   "kge_host_extra_ms": {...}, "auto_plan_delta_ms": {...} },
  "gaps": [ { "metric", "cells_affected", "reason" } ],   // 缺失字段清单，不隐藏
  "failures": [ ... ]
}
```

### 6.5 O1 实现审查项（读码发现，必须在 O1a 处理或显式标注）

| # | 发现 | 证据 | 处理 |
|---|---|---|---|
| X1 | lowered `graph_construct_ms` 首批次含惰性 `from ge.es import`：`build_lowered_graph` 每次调用 `_load_ge_api()`，首次触发插件加载 | `ge_openfold_scenario_adapter.py:90-96,:125`；窗口 `:1137-1141`；T5 首批次 359–395 ms、后续 0.9–4.2 ms | 在计时前显式调用一次 `_load_ge_api()` 并单列 `ge_es_import_ms`；或从 construct 窗口剥离 |
| X2 | lowered `graph_build_ms` 含旧 Session 销毁：循环内 `sess = Session(...)` 重绑定时旧对象（含 `out/dev/stream`）在窗口内析构；direct 的 `run_group` 是函数作用域，析构在窗口外 | `ge_openfold_scenario_adapter.py:854-860` vs `ge_openfold_adapter.py:188-251`；T5 lowered 第 2+ 个 batch `graph_build_ms` ≈ 138–145 ms，direct ≈ 2.5–9.8 ms | 在下一 batch 开始前显式 `del out, dev, stream, sess` 并单列 `session_teardown_ms`；两条路径同法 |
| X3 | direct 无 `input_h2d_ms/d2h_ms/validation_ms` 窗口 | `ge_openfold_adapter.py:213-225,:240-246`；T5 direct cell 三字段 `null` | 三个 legacy adapter 补同样窗口（不改 `build_graph`、不改数值路径） |
| X4 | `host_submit_ms/sync_wait_ms` 两路径均未实现（恒 `None`） | `ge_openfold_scenario_adapter.py:1175-1176,:1227-1228` | 在 steady 迭代内拆分提交/同步，或删除键并在 `gaps` 中声明 |
| X5 | `e2e_ms_sum` 恒等于 `steady_median_ms_sum` | `:1210-1211`，`ge_openfold_adapter.py:322-323` | 保留旧键兼容，新增 `adapter_e2e_ms` |
| X6 | plan JSON 与 descriptor 未持久化 | `:301,:347-348`（tmpdir 删除） | 新增 `--plan-out/--descriptor-out` |
| X7 | `lowering_ms` 含第二次 `load_scenario_plan` 与 `_analyze_plan_batches`；`plan_batches` 调用两次 | `kge_ge_lowering.py:1632,:1671`；adapter `:1085-1086` | 拆 `plan_load_ms/plan_batches_ms/lowering_ms/descriptor_validate_ms` |
| X8 | `plan_ms` 混合 planner 子进程创建与 Python 加载 | `:312-345` | 单列 `planner_ms`（子进程墙钟）与 `plan_load_ms` |
| X9 | grouped 执行顺序两路径不同：direct 按长度升序（32,48,59），lowered 按最小实例索引（59,48,32） | `ge_openfold_attention_adapter.py:226-227` vs `kge_ge_lowering.py:921-923` | 账本 LG7 忽略顺序；报告披露；不改代码（改会扰动 T5 基线） |
| X10 | 权重输入名 → OpenFold 参数名映射在 Python `PARAM_MAP`，不在 plan | `:394-448` | 账本 `source_refs` 记录；O2 检查映射与 `weight_bindings` 一致 |
| X11 | padding 元素与 launches 未记录 | cell JSON 无字段 | 账本 §4.4 计算 |
| X12 | NPZ 写盘未计时 | `:947-961` 在 `validation_ms` 之后 | 新增 `npz_write_ms` |
| X13 | legacy 默认三策略扫描模式易被误当「GE-native 调度器」 | `ge_openfold_adapter.py:263-265` | driver label gate 拒绝 `mode="direct"` |
| X14 | CostModel 为 ACLNN 标定 | `openfold_kge_planner.hpp:115-119` | 文档披露；不修正常数 |
| X15 | pair/triangle adapter 在 validation 失败时仍可能 rc=0（T5 M4） | `ge_openfold_adapter.py:360-365` | driver 以 JSON `validation_ok` 为门禁，不以 rc |

### 6.6 Host 测试用例清单（`scripts/test_openfold_ge_orch.py`，不依赖设备）

| # | 用例 | 断言 |
|---|---|---|
| H1 | 计划生成：4 模块 × 7 变体 × R 轮 | cell 数 = 28·R；`cell_id`、`json_path`、`npz_dir`、日志路径唯一；`rounds[r].order` 符合 ABBA |
| H2 | `--dry-run` | monkeypatch `subprocess.run` 抛异常；rc=0；输出 `dry_run=true`、`planned_commands`；不创建 `json/ npz/ ledgers/` |
| H3 | 假 adapter：按 `--out-json` 写预设 JSON（含 KGE 的 `plan/lowering` 块与 legacy 的 `null` 块） | 指标抽取、label/ledger gate、配对与比值正确；`null` 保持 `null` |
| H4 | 超时：假 adapter `sleep` 超过 `--cell-timeout-seconds 1` | cell `status=timeout`、`timed_out=true`、`ratio=null`、`failed_cells=1`、rc=1 |
| H5 | rc≠0 / 缺 cell JSON / stdout JSON fallback | 与 T5 矩阵测试同语义；`stdout_json_fallback=true` 时 ledger gate 仍需 plan 文件存在，否则拒绝 |
| H6 | label gate：direct 必须 `path=ge_direct_baseline, kge_bound=0, progressive_plan_verified=0, mode=manual_strategy`；lowered 必须 `path=kge_ge_lowered, kge_bound=1, progressive_plan_verified=1`；`mode=direct`/`plan_json` 视变体拒绝 | 负例各至少 1 |
| H7 | ledger gate：KGE cell 需 `plans/` 与 `descriptors/` 文件存在且 `content_fingerprint` 三处一致；legacy cell `plan_identity=null`、`source_refs` 可解析 | 负例：缺 plan 文件、指纹不一致、legacy 伪造 `verified=1` |
| H8 | 归因：合成数字验证 `strategy_gain`、`decision_regret_ms`、`same_strategy_parity`、`kge_host_extra_ms`、`auto_plan_delta_ms` 公式；一侧缺失 → `null` 且计入 `gaps` | 精确值 |
| H9 | 无第二套分组：AST 扫描 driver 源码，不得定义 `legacy_groups`/`plan_batches` 或按长度聚合的函数；策略名只允许作为 CLI 枚举值出现 | 通过 |
| H10 | 输出目录安全：`out_dir` 位于 T5 证据根内、已存在且非空、或等于源码树 → rc=2 且不创建文件；lock 文件存在 → rc=2 | 负例 |
| H11 | 统计：median/min/max/p95、`n`、`n_samples`、低置信标注 | 合成样本精确值 |
| H12 | 差分：复用 T5 comparator 语义（key/shape/数值；dtype 比较为已知缺口 N3） | 正负例 |
| H13 | `sha256-manifest.txt` 覆盖 `summary.json/plans/descriptors/ledgers/json/logs`，不含 NPZ 之外的临时文件 | 计数一致 |

账本测试（`scripts/test_of_ge_orch_ledger.py`）：用 `/tmp` 编译的 planner 为四模块 × 三策略导出 plan JSON，经 `lower_openfold_scenario` 得 descriptor，对每份：(L1) KGE 账本通过 LG1–LG5；(L2) 计数 = `len(groups)/L` 个执行组、`primitive_ids` 数 == B；(L3) `padding_elements` 在 `[59,59,48,48,32,32]` padded 为 7268、grouped/individual 为 0；(L4) legacy 账本由 T5 风格 cell JSON + `index.json` 构造，通过 LG1/LG5/LG6；(L5) 篡改负例：`verified=0`、指纹错、缺 layer、实例重叠、legacy 伪造 `plan_identity` → 拒绝。

---

## 7. NPU 真机安全与证据协议（给 O3）

### 7.1 目录与锁

- 正式目录：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-<utc>-a4d78ae`（协调者指定；`<utc>` 为启动时刻 UTC）。默认 `/tmp`，driver 必须拒绝任何位于 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean` 之内或相等的 `out_dir`。
- 单实例：`flock -n "$OUT/orch.lock" python3 scripts/bench_ai4s_openfold_ge_orch.py ...`；driver 自身也以 `fcntl.flock(LOCK_EX|LOCK_NB)` 复核，占用则 exit 2。
- `out_dir` 必须不存在或为空；已存在且含 `summary.json` → 拒绝（禁止覆盖）。

### 7.2 启动前检查（driver preflight + 协调者手工）

1. `npu-smi info`：Health=OK、AICore 0%、`No running processes found`；否则停止。
2. 残留进程：`pgrep -af "ge_openfold|bench_ai4s|openfold_kge_planner"` 为空；`/dev/davinci*` 仅由本任务使用。
3. 锁：`ls "$OUT"/*.lock` 无残留；T5 的 `matrix.lock` 不动。
4. 版本：`git rev-parse HEAD` == `a4d78ae`（或协调者指定）；planner 二进制与源码同 commit（`RELEASE.txt`）；`git status` 只允许本设计的 4 个未跟踪保护文件 + 设计文档。
5. 环境：`source /home/developer/Ascend/cann-9.3.0/set_env.sh`；Python 3.12.9；记录 `environment.json/txt`（沿用 T5 的 `collect_environment`）。

### 7.3 顺序：先 smoke，再 full

| 阶段 | 命令要点 | cell 数 | 目的 |
|---|---|---|---|
| smoke | `--modules pair --rounds 1 --baselines ge_naive_individual,kge_ge_auto` | 2 | 验证 driver/adapter/账本/锁/超时链路 |
| smoke+ | `--modules pair --rounds 1`（7 变体） | 7 | 验证差分与配对统计 |
| full | `--modules pair,triangle,attention,evoformer_small --rounds 5` | 140 | 正式证据 |

任一 smoke 阶段 `ok=false` → 修复后重跑 smoke，不进入 full；失败目录整体移入 `/tmp/orch-quarantine/<ts>/`，不得留在 `runs/` 下冒充证据。

### 7.4 证据结构与完整性

`summary.json / summary.md / orch.lock / orch.exit / environment.{json,txt} / planned_commands.json / plans/ / descriptors/ / ledgers/ / json/ / logs/ / npz/ / sha256-manifest.txt`。每个 cell 记录：timeout、rc、stdout/stderr 路径、JSON fallback 标志、label/ledger gate 结果；`orch.exit` 写 driver rc。`sha256-manifest.txt` 覆盖全部非 NPZ 产物与 NPZ 文件；`summary.json` 含 `git_commit/git_dirty`。

### 7.5 禁止事项

- 禁止覆盖、改写或「补齐」T5 证据目录；禁止在 T5 目录旁创建同名子目录。
- 禁止双启动（dual-launch）：T5 曾因此产生隔离目录（报告 §2.2）。
- 禁止在没有 `plans/`、`descriptors/`、`ledgers/` 的 run 上发布任何归因数字。
- 每个 cell 的 `rc`、`timed_out`、`validation_ok`、差分 `max_abs_diff` 必须原样进入 `summary.md`，包括失败与缺失。

---

## 8. docmd 同步刷新方案（O4 执行）

### 8.1 新增页面

- `website/docs/zh/scenarios/openfold-ge-orchestration.md`（中文 H1：「OpenFold GE 编排收益实验」）
- `website/docs/en/scenarios/openfold-ge-orchestration.md`（H1：「OpenFold GE Orchestration Benefit」）

页面结构统一按：**关系模块（L2）→ 细粒度关系（L0）→ 关系组（语义 vs 物理）→ ScenarioPlan（指纹/门禁）→ 性能归因（三层）→ 边界**。两页均链接到 `docs/design/of_ge_orchestration_benefit.md`、T5 报告与 O3 证据路径；**在 O3 证据到位前，页面只写方法学与 T5 已有数字，不写任何新性能数字**。

### 8.2 导航

- [website/docmd.config.json](../../website/docmd.config.json) 的 `navigation[]` → 「Scenario Experiments」（`:187`）`children` 中，在 `OpenFold / AlphaFold`（`:202`，`/scenarios/ai4s-openfold/`）之后加入 `{ "title": "OpenFold GE Orchestration", "path": "/scenarios/openfold-ge-orchestration/", "icon": "git-merge" }`。
- 站点 i18n 方式：`docmd.config.json` 只有单一英文 title；中文导航来自 [website/docs/zh/navigation.json](../../website/docs/zh/navigation.json) 的同名结构（`OpenFold / AlphaFold` 在 `:133`），需同步加入 `{ "title": "OpenFold GE 编排", "path": "/scenarios/openfold-ge-orchestration/", "icon": "git-merge" }`。英文 title 保持清晰即可，中文 H1 由页面 frontmatter 提供。

### 8.3 同步更新

| 文件 | 更新内容 |
|---|---|
| `website/docs/{zh,en}/scenarios/ai4s-openfold.md` | §「验证与性能口径」中 `graph_construct_ms_sum` 的「Python GraphBuilder build/reset 一次性成本，T5 lowered 约 363–397ms」改为更正说明：该值含首次 `ge.es` 惰性 import，非 GraphBuilder 成本；`graph_build_ms_sum` 注明 lowered 窗口含旧 Session 销毁；`kge_host_extra_ms` 标注「O1a 窗口修正前不作为归因依据」；加「编排收益实验」小节链接新页面 |
| `website/docs/{zh,en}/scenarios/index.md` | 场景状态总览新增「OpenFold GE Orchestration」行（状态：方法学就绪、待 O3）；「强 / 弱 Baseline」补 `ge_naive_individual` 为主基线、`ge_manual_padded_batch` 为上限消融；「关系契约」补语义组 vs 物理组、账本 `ledger_source` 两种标签 |
| `website/docs/{zh,en}/benchmarks/methodology.md` | 新增「编排收益归因协议」小节：三层归因、配对多轮 ABBA、`decision_regret`、缺失/超时处理；「Host 与 E2E 报告」补「import/Session 生命周期伪影必须剥离」 |
| `website/docs/{zh,en}/concepts.md` | §2「两层执行模型」补 L0–L3 四层与「语义组 → 物理组」；§7「关键指标」补 `plan_load_ms/plan_batches_ms/lowering_ms/ge_es_import_ms/session_teardown_ms/adapter_e2e_ms` |
| `website/docs/{zh,en}/internals/relation-planning.md` | 新增「OpenFold ScenarioPlan → GE 物理组」小节：`plan_batches` 的 Union-Find 推导、fail-closed 条件、`plan_identity` 与指纹门禁 |
| `website/docs/{zh,en}/reference/roadmap.md` | 「OF-GE-2x2 严格矩阵（已完成）」后新增「OF-GE-Orch（进行中）」：O1a/O1b/O3/O4 状态；更正 `graph_construct_ms` 的口径说明；`kge_ge_cached_async` 列为阶段二 |

### 8.4 docmd 验证命令（O4 记录）

```bash
source ~/.nvm/nvm.sh && nvm use 20.20.2          # 本机 nvm 已有 v20.20.2（另有 v18.19.1、v24.22.3）
cd website && npm ci && npm run validate && npm run build
git status --short                               # node_modules/ 与 site/ 不提交
```

备注：`.github/workflows/docs.yml` 的 CI 使用 Node 22；本地按任务要求用 v20.20.2 验证，两者都应通过。`website/docmd.config.json` 的 `markdown.headingIds` 为 `github`，新页锚点与 zh/en 必须一致以便互链。

### 8.5 中英同步与链接门禁

- zh/en 页面一一对应、小节顺序一致、数字一致；`npm run validate` 通过；新页面在 `navigation.json`（zh）与 `docmd.config.json`（en/默认）各出现一次。
- 所有相对链接在 `docs/design/of_ge_orchestration_benefit.md`、新页面、以及被改页面的「相关页面」处双向存在。
- O2 复核清单第 8 项（§9）在此执行。

---

## 9. O2 对抗审查清单

| # | 审查项 | 通过标准 | 证据来源 |
|---|---|---|---|
| 1 | 关系建模是否真实来自代码/plan JSON | 文档中每个 L0/L1/L2/L3 字段都能指到 `progressive_relation.hpp` 行号或 `plans/*.scenario_plan.json` 的 JSON 路径；账本计数与 plan JSON `len()` 相等 | §2、§4；LG2–LG4 |
| 2 | 语义组/物理组是否混淆 | 全文不得出现把 `groups[]` 直接称为「batch/执行组」的句子；`execution_groups` 必须有 `plan_batches`/`legacy_groups` 来源 | §2.5 表 |
| 3 | KGE 路径是否唯一由 ScenarioPlan 决策 | driver 与 lowered adapter 中不存在按长度/shape 分组的 Python 逻辑；`PARAM_MAP`/`_feed_for_batch` 已作为「非 plan 来源」披露 | H9、X10 |
| 4 | baseline 是否公平且未被弱化 | direct 变体使用 T5 已验证的 `build_graph` 原样；`--warmup/--iters` 与 KGE 相同；direct 补齐 H2D/D2H/validation 窗口而非删除 KGE 的 | X3 |
| 5 | 人工分组收益是否与 KGE 编排收益分离 | 报告只以 `strategy_gain`（①）描述 grouped/padded 收益并标「不可归因」；`decision_regret`（②）与 `kge_host_extra`（③）分列 | §5.4 |
| 6 | steady/wall/cold/Host/H2D/D2H 是否混算 | 任一「加速比」只能由同类指标相除；`adapter_e2e_ms` 分段求和可核对；import/Session 伪影已剥离或标注 | §5.1、X1/X2 |
| 7 | 样本数、噪声、缺失字段、负例和 timeout 是否诚实 | `pairs[].n/n_samples` 与低置信标注；`gaps[]` 列出全部 `null` 字段；`timeout/rc≠0` 原样进入 `summary.md`；单轮数字不成结论 | §5.2、H4/H8 |
| 8 | docmd 中英同步、链接和构建门禁是否完整 | zh/en 小节与数字一致；`npm run validate && npm run build` 通过；导航两处均有；T5 错误归因已以更正说明补充 | §8 |

附加审查：CostModel 的 ACLNN 标定来源是否披露（X14）；`reads` 为空的建模边界是否披露（§2.5）；grouped 顺序差异是否披露（X9）；T5 的 `2c3032d` 与本文 `a4d78ae` 的版本关系是否写明（§10.1）。

---

## 10. 验收标准与报告格式

### 10.1 从 T5 证据只读提取：指标可用性 / 缺口表

来源：`summary.json`（`cells[28]`，schema `of_ge_2x2_matrix_v1`，`generated_at_utc=2026-12-31T08:03:21`）、`json/*.json`（28 份）、`environment.txt`、`npz/**/index.json`。T5 运行根是 `2c3032d` 发布快照（`summary.root=/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/src`），不是 `a4d78ae`；`a4d78ae` 是在其上追加的文档提交（`git log`：`a4d78ae docs(kge): record OF-GE-2x2 validation`）。

| 指标 | direct（12 格） | lowered（16 格） | 可直接用？ | 需 O1 新增 / 修正 |
|---|---|---|---|---|---|
| `steady_median_ms_sum` / `steady_min_ms_sum` | ✓ 0.186–1.935 | ✓ 0.181–1.879 | **可用**（稳态） | — |
| `cold_ms_sum` | ✓ 504–1836 | ✓ 484–1808 | 可用（首次 run+sync） | — |
| `graph_construct_ms_sum` | ✓ 1.46–19.96 | ✓ 360.4–396.9（首批次 359–395，后续 0.9–4.2） | **不可比** | X1 剥离 import |
| `graph_build_ms_sum` | ✓ 4.04–22.93（每组 2.5–9.8） | ✓ 4.18–720.6（第 2+ 批 138–146） | **不可比** | X2 销毁出窗 |
| `input_h2d_ms_sum` | `null` | ✓ 1.31–7.10 | 仅 KGE | X3 direct 补窗口 |
| `d2h_ms_sum` | `null` | ✓ 297–657（每批 22–657） | 仅 KGE，量级待复核 | X3 + 复核 `to_host` 语义 |
| `validation_ms_sum` | `null` | ✓ 0.31–0.44 | 仅 KGE | X3 |
| `host_submit_ms_median_sum` / `sync_wait_ms_median_sum` | `null` | `null` | 不可用 | X4 |
| `lowering_ms` | n/a | ✓ 2.35–43.49 | 粗粒度可用 | X7 拆分 |
| `plan_ms` | n/a | ✓ 6.00–61.42 | 粗粒度可用 | X8 拆 `planner_ms/plan_load_ms` |
| `planner.cold_plan_ms / build / verify / select` | n/a | ✓ 0.07–1.14 等 | 可用（进程内） | — |
| `planner.cache_hit_median_ms` | n/a | 0.0008 | 仅 CLI `--repeat` 进程内缓存，非跨进程 | 不作收益依据 |
| `wall_ms`（子进程） | ✓ 10.4–15.8 s | ✓ 10.8–13.0 s | 可用但被 import/模型/CPU 参考主导 | 新增 `adapter_e2e_ms`（X5） |
| `ge_nodes` | ✓ | ✓（attention 48 vs direct 45） | 可用 | direct 补 `node_types` |
| `node_types`、`graph_input/output_names` | `null` | ✓ | 仅 KGE | direct 补齐 |
| plan JSON / descriptor 持久化 | n/a | **无**（tmpdir 删除） | 不可回溯 | X6 |
| `padding_elements`、`launches` | 无 | 无 | 不可用 | 账本计算（X11） |
| `npz_write_ms` | 无 | 无 | 不可用 | X12 |
| `git_commit` in summary | 无 | 无 | 缺（T5 N5） | 新 schema 必填 |
| 差分 `max_abs_diff` | 12 组 manual + 4 组 auto，72+24 实例，全 `0.0` | | **可用**（正确性） | auto 补结构比较（T5 M5） |

T5 关键事实（供报告与 O2 引用）：

1. 28/28 `rc=0`、`validation_ok=1`，无 timeout、无 JSON fallback；`ok/strict_2x2_ok/case_ok/differential_ok/auto_differential_ok` 全 true。
2. 身份：12 direct `path=ge_direct_baseline, progressive_plan_verified=0, kge_bound=0`；16 lowered `path=kge_ge_lowered, …=1, kge_bound=1`。
3. 同策略 steady：direct vs lowered 相对差 −6.5%（evo grouped）… +3.2%（pair grouped），单轮 `iters=5`，在噪声内，只能称「平价」。
4. 策略收益（direct，individual→grouped→padded）：pair 0.9714→0.4837→0.1859 ms；triangle 1.3936→0.7010→0.2621；attention 1.9352→1.1417→0.8841；evo 1.4373→0.7841→0.3557。人工可得。
5. auto 4/4 选 `padded_batch`，与人工最优一致（单向量）；CostModel 为 ACLNN 标定。
6. `kge_host_extra_ms` 365.4–414.6 ms ≈ lowered 首批次 `graph_construct_ms`（惰性 import）+ lowering − direct construct；不是 KGE planning 成本。T5 报告第 38 行与 docmd `ai4s-openfold.md:214,:270` 将其归为 GraphBuilder 成本，需更正。
7. `graph_build_ms`：lowered 第 2+ 个 batch ≈ 138–145 ms，direct 全部 ≈ 2.5–9.8 ms；读码差异为 Session 作用域（X2），待 O1a 实测确认。
8. direct 无 H2D/D2H/validation 分段；lowered `d2h_ms` 每批 22–657 ms，按实例随 N² 增长（约 0.021–0.031 ms·N²），未复核。
9. 28 格顺序执行、固定顺序（模块→路径→策略），总墙钟 336.3 s；无交替、无多轮。
10. `summary.json` 无 git SHA；身份链为 release 快照 + `RELEASE.txt` + 哈希。
11. grouped 执行组顺序：direct 按长度升序，lowered 按最小实例索引；差分按 `(instance_id, length)` 对齐，未受影响。
12. lowered 图的计算节点数：attention 48 vs direct 45（`Reshape` 26 vs 23）、evo 38 vs 32（`Reshape` 22 vs 16）、pair 9 = 9、triangle 35 = 35；其余计算节点类型计数一致，差异全部是 `Reshape` 视图节点（通用 lowering 的 rank 对齐插入），NPZ 差分仍 `0.0`。具体由哪些 primitive 插入，待 O1a 用 lowering map 逐 op 核对。

### 10.2 O1a / O1b 任务拆分与验收命令

**O1a：账本生成 + adapter 计时窗口修正（不改变任何数值路径）**

| 文件 | 改动 |
|---|---|
| 新 `scripts/of_ge_orch_ledger.py` | `build_kge_ledger(plan_json_path, descriptor_path, cell_json, npz_index, source_refs) -> dict`；`build_legacy_ledger(cell_json, npz_index, adapter_py_path) -> dict`（用 `ast` 解析 `legacy_groups/run_group/build_graph` 行号）；`summarize(ledger) -> counts`；`verify_ledger(ledger, side) -> list[str]`（LG1–LG7）；`write_ledger(path, ledger)`；纯 Python，只 import 标准库 + `json` |
| 新 `scripts/test_of_ge_orch_ledger.py` | §6.6 L1–L5 |
| 改 `scripts/ge_openfold_scenario_adapter.py` | `--plan-out/--descriptor-out`；`_load_ge_api()` 提前到计时外并记 `ge_es_import_ms`；显式 `del` 旧 Session 并记 `session_teardown_ms`；拆 `planner_ms/plan_load_ms/plan_batches_ms/lowering_ms/descriptor_validate_ms`；`npz_write_ms`；`adapter_e2e_ms`；`host_submit_ms/sync_wait_ms` 或删键；`padding_elements` |
| 改三个 legacy adapter | 补 `input_h2d_ms/d2h_ms/validation_ms/npz_write_ms/session_teardown_ms` 窗口与 lowered 同语义；补 `node_types/graph_input_names/graph_output_names/padding_elements/adapter_e2e_ms`；**不改** `build_graph`、`legacy_groups`、mask/权重准备 |
| 可选新 `scripts/ge_openfold_timing.py` | 两路径共用的小型窗口 helper（保证语义一致）；若不建模块则在两处复制并加 AST 测试比对 |

验收命令（Host，无设备）：

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli
python3 -m py_compile scripts/of_ge_orch_ledger.py scripts/test_of_ge_orch_ledger.py \
  scripts/ge_openfold_scenario_adapter.py scripts/ge_openfold_adapter.py \
  scripts/ge_openfold_attention_adapter.py scripts/ge_openfold_evoformer_small_adapter.py
python3 scripts/test_of_ge_orch_ledger.py --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_build.py      --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/openfold_kge_planner_cli   # 回归：28 格计划/门禁不变
python3 scripts/ge_openfold_scenario_adapter.py --module pair --manual-strategy individual \
  --plan-out /tmp/p.json --descriptor-out /tmp/d.json --build-only   # 两文件生成且可被账本读取
```

**O1b：配对 driver**

| 文件 | 改动 |
|---|---|
| 新 `scripts/bench_ai4s_openfold_ge_orch.py` | `build_cell_plan(config)`（ABBA）、`run_planned_cell`、`validate_label_gate`、`validate_ledger_gate`、`extract_metrics`（含新键）、`build_pairs`、`attribute`（§5.4）、`render_summary_md`、`write_manifest`、`preflight`（含 T5 根保护与设备检查）、`main` |
| 新 `scripts/test_openfold_ge_orch.py` | §6.6 H1–H13 |

验收命令（Host）：

```bash
python3 -m py_compile scripts/bench_ai4s_openfold_ge_orch.py scripts/test_openfold_ge_orch.py
python3 scripts/test_openfold_ge_orch.py --planner /tmp/openfold_kge_planner_cli
python3 scripts/bench_ai4s_openfold_ge_orch.py --dry-run --rounds 2 \
  --out-dir /tmp/of-ge-orch-dryrun --out-json /tmp/of-ge-orch-dryrun/summary.json   # rc=0, cells=[], planned=56
git diff --check
```

### 10.3 本设计文档的验收

- 文件存在：`docs/design/of_ge_orchestration_benefit.md`；§1–§10 十个章节齐全；相对链接全部可解析（§附录 A 复核）。
- 所有关键结论引用仓库 `路径:行号`（`a4d78ae`）或 T5 权威证据路径。
- 无任何新的性能数字；§0/§5/§10.1 引用的均为 T5 已发布观测值。

### 10.4 O3 推荐参数（真机前由协调者最终确认）

| 项 | 推荐值 | 备注 |
|---|---|---|
| smoke | `--modules pair --rounds 1 --baselines ge_naive_individual,kge_ge_auto` → 2 cell；再 `--rounds 1` 全 7 变体 → 7 cell | 约 0.5 + 1.5 min |
| full | `--modules pair,triangle,attention,evoformer_small --rounds 5 --warmup 2 --iters 5 --lengths 59,59,48,48,32,32` → **140 cell** | 按 T5 每格 10–16 s 估算约 25–40 min |
| 可选 | `--rounds 10`（280 cell，约 1 h）或第二长度向量 | 提高 `n` / 检验决策多样性 |
| 超时 / 阈值 | `--cell-timeout-seconds 1800`、`--differential-threshold 1e-5` | 与 T5 一致 |
| 输出 | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-<utc>-a4d78ae` | `flock -n` 单实例 |
| 统计口径 | 每配对 `n=R=5`，pooled `n_samples=25`（p95 低置信标注） | §5.2 |

**以上轮数、cell 数与时长均为方案估计，最终由协调者在真机前确认。**

### 10.5 报告格式（O3 之后）

`reports/openfold_ge_orch_benefit.md` + `reports/en/…`：执行摘要 → 证据身份（commit、哈希、锁、环境）→ 关系账本摘要（每模块 L0/L1/L2 计数、物理组、padding）→ 计时表（分层：steady / cold / Host 分段 / 数据移动 / E2E）→ 三层归因表（`strategy_gain`、`decision_regret`、`same_strategy_parity`、`kge_host_extra_ms`、`auto_plan_delta_ms`，含 `n/min/max`）→ 差分 → 缺口与负例（`gaps[]`、timeout、失败）→ 边界与未解决问题。无 O3 证据不创建报告。

---

## 附录 A 相对链接复核清单

| 链接 | 目标 |
|---|---|
| `of_ge_2x2_lowering.md` | `docs/design/of_ge_2x2_lowering.md` |
| `../../reports/openfold_ge_2x2_validation.md` | T5 中文报告 |
| `../../cpp/kge/core/progressive_relation.hpp`、`../../cpp/kge/core/scenario_plan_json.hpp` | L0–L3 与 JSON schema |
| `../../cpp/adapters/ai4s/ai4s_templates.hpp`、`openfold_kge_planner.hpp`、`openfold_kge_planner_cli.cpp` | 模板 / planner |
| `../../scripts/kge_ge_lowering.py`、`ge_openfold_scenario_adapter.py`、`ge_openfold_adapter.py`、`ge_openfold_attention_adapter.py`、`ge_openfold_evoformer_small_adapter.py`、`bench_ai4s_openfold_ge_2x2.py`、`openfold_npz_artifacts.py` | Python 路径 |
| `../../website/docs/zh/benchmarks/methodology.md`、`../../website/docmd.config.json`、`../../website/docs/zh/navigation.json` | docmd |

## 附录 B 已读文件

**C++**：`cpp/kge/core/progressive_relation.hpp`（全文）、`cpp/kge/core/scenario_plan_json.hpp`（结构/锚点）、`cpp/adapters/ai4s/openfold_kge_planner_cli.cpp`（全文）、`cpp/adapters/ai4s/openfold_kge_planner.hpp:40-139`、`cpp/adapters/ai4s/ai4s_templates.hpp`（四模板）。

**Python**：`scripts/kge_ge_lowering.py`（`:346-400,:451,:762-1030,:1548-1697`）、`scripts/ge_openfold_scenario_adapter.py`（全文）、`scripts/ge_openfold_adapter.py`（全文）、`scripts/ge_openfold_attention_adapter.py:68-237`、`scripts/ge_openfold_evoformer_small_adapter.py`（grep）、`scripts/bench_ai4s_openfold_ge_2x2.py:240-372,:654-701,:1900-2020`、`scripts/openfold_npz_artifacts.py`（grep）、`scripts/test_openfold_ge_2x2_matrix.py`（grep）、`scripts/ge_host_tensor.py:1-30`；CANN 只读参考 `ge/session/session.py:72-229`。

**T5 证据（只读）**：`summary.md`、`summary.json`、`environment.txt`、`planned_commands.json`、`json/*.json`（28）、`npz/**/index.json`。

**文档**：`docs/design/of_ge_2x2_lowering.md`（全文）、`reports/openfold_ge_2x2_validation.md`（全文）、`reports/en/openfold_ge_2x2_validation.md`（存在性/行数）、`website/docs/zh/scenarios/ai4s-openfold.md`（关键节）、`website/docs/zh/scenarios/index.md`、`website/docs/zh/concepts.md`、`website/docs/zh/internals/relation-planning.md`（标题）、`website/docs/zh/reference/roadmap.md`（关键节）、`website/docs/zh/benchmarks/methodology.md`（全文）、`website/docmd.config.json`、`website/docs/zh/navigation.json`、`website/package.json`、`.github/workflows/docs.yml`。

未读取、未修改：`scripts/orca_workflow_status.py`、`scripts/test_orca_workflow_status.py`、`reports/orca_of_ge_2x2_retrospective.md`、`docs/runbooks/orca-long-task.md`。
