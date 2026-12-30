# OF-GE-2x2 设计：OpenFold ScenarioPlan → GE 共享 lowering 与严格 2×2 基线

| 项 | 值 |
|---|---|
| 状态 | 设计稿（只做需求分解 / 现状核实 / 接口设计 / 实施计划，**不含任何实现**） |
| 基线 | 分支 `xuefenghao5121/of-ge-2x2`，`origin/main` = `bf94c75` |
| 日期 | 2026-12-30 |
| 对应路线图 | `website/docs/zh/reference/roadmap.md:37`（W1 第 1 项「GE 共享 lowering/interpreter」），并为 `:40`（manual baseline 全覆盖）、`:41`（OF-E2E）预留接口 |
| 术语 | **direct baseline** = 不经过 ScenarioPlan、直接调用后端原生算子序列；**KGE+X** = ScenarioPlan 经 interpreter（ACLNN）或 lowering（GE）驱动后端；**legacy adapter** = 现有三个 `scripts/ge_openfold_*_adapter.py` |

**验证声明**：本文所有「已核实」结论来自两类只读操作，除本文外未修改任何仓库文件、未使用 NPU：

1. 读码（引用 `路径:行号`，行号均以 `bf94c75` 为准）；
2. 主机验证，产物全部在 `/tmp/of_ge_2x2_design/`（planner CLI 与 probe 程序用 g++ 编译到 /tmp；GE ES 仅 import 与 `GraphBuilder` 构图，不创建 `Session`、不触碰设备）。原始输出摘要见附录 B。

本文**没有**任何设备侧时延或精度数字；所有带「待真机」标记的阈值/步骤都是验收方案，不是结果。

---

## 0. 结论先行

- 严格 2×2 在 GE 侧缺两格：**GE direct baseline** 与 **KGE+GE individual**。当前 docmd 的「GE individual baseline」和「KGE+GE individual」是同一代码路径（`scripts/ge_openfold_attention_adapter.py:148-154` 的 Python 侧硬编码分组），不能复制成两行（`website/docs/zh/scenarios/ai4s-openfold.md:227`）。
- 补齐方式：**legacy adapter 的 `build_graph` 原样保留并正名为 GE direct baseline**；新增 **`scripts/ge_openfold_scenario_adapter.py`** 消费 planner 导出的 ScenarioPlan JSON，经 `scripts/kge_ge_lowering.py` 中新增的 `lower_openfold_scenario` 得到 GE 图描述符后构图执行。两条路径不共享任何构图函数。
- ScenarioPlan 目前没有 JSON 序列化（现有 `plan_to_json`/`backend_plan_to_json` 都是 MoE/KV/Beam 层，`cpp/kge/core/execution_schedule.hpp:205`、`cpp/kge/core/backend.hpp:403`）。本文给出 schema v1、C++ 落点（新建 `cpp/kge/core/scenario_plan_json.hpp`）与 planner CLI 契约。
- **读码发现一个阻断性既有缺陷**：`bf9d951`（2026-12-24）给 `validate_primitive_relation` 加了 LayerNorm 必须带 `normalized_shape` 的校验（`cpp/kge/core/progressive_relation.hpp:199-200`），但 `PairTransition`（`ai4s_templates.hpp:37`）与 `TriangleMultiplicativeUpdate`（`:46,:59`）模板没有该属性。结果：planner 对这两个模块直接报错（附录 B.1 已复现）；`kge_openfold_runner.cpp` 用同一模板、同一 `verify_scenario_plan`（`:21`，调用于 `:44`/`:69`），按代码路径必然抛「template plan invalid」——该 runner 二进制本身未在本机运行（需要设备）。这必须作为 T0 单独修复，否则 pair/triangle 的任何 GE 路径都无法 `--auto`。
- `scenario_fingerprint`（`cpp/kge/core/progressive_adapter.hpp:175-192`）**不哈希 attrs / role / template_type / primitive shape / padding_equivalent / group_key**，无法发现 JSON 篡改；本文新增 `content_fingerprint`（FNV-1a 64 over canonical JSON），不改旧指纹。
- planner 产出的 plan 是「实例级形状」（所有 primitive 的 `shape` 都是 `[1,L,L,c_z]`，`openfold_kge_planner.hpp:44`），且 padded 策略丢失真实长度、`PrimitiveRelation` 丢失输出名。JSON 需要补 `module_params`、`requests[].residue_length` 与 `output`，并在模板里补齐 §2.11 列出的语义属性/输入，这些补充对 ACLNN 路径不可见（已逐条核实：ACLNN handlers 只读 `attrs["dims"]`）。

---

## 1. 问题定义与现状证据

### 1.1 严格 2×2 的定义

本项目报告中的「2×2」（`reports/backend_contract_validation.md:629`）指 **后端 ∈ {ACLNN, GE} × 路径 ∈ {direct baseline, KGE+}**，全部 FP32、同后端列内比较。OpenFold 场景再叠加策略维 `individual / grouped_by_length / padded_batch`。一个单元格只有在**存在独立代码路径且被独立测量**时才算「已有」；同一路径换标签算「同路径重复」。

### 1.2 当前矩阵真实状态

| 模块 | 后端路径 | individual | grouped_by_length | padded_batch | 证据 |
|---|---|---|---|---|---|
| PairTransition | ACLNN direct | **缺失**（同路径重复） | 缺失 | 缺失 | `kge_openfold_runner.cpp` 无 `--direct`（`:26` 只解析 `--bin/--out`）；`bench_ai4s_openfold_multi_aclnn.py` 无 `--direct/--auto/--manual-strategy`；docmd `:160-162` 的「ACLNN baseline 3.797」与「KGE+ACLNN 3.797」是同一次 interpreter 运行 |
| PairTransition | KGE+ACLNN | 已有（历史真机）/**HEAD 源码回归** | 同左 | 同左 | interpreter 路径 `kge_openfold_runner.cpp:39-57`；HEAD 上 `verify_scenario_plan` 因 LayerNorm 属性缺失失败（附录 B.1） |
| PairTransition | GE direct | **同路径重复**（被标为「GE baseline」） | 同路径重复 | 同路径重复 | `ge_openfold_adapter.py:126-139` 固定循环三种策略，Python 侧分组 `:127-132` |
| PairTransition | KGE+GE | **缺失** | 已有（策略来自调用方，分组 Python 硬编码，不消费 plan） | 同左 | `ge_openfold_adapter.py:71-76` 无 `--auto/--manual-strategy`，planner 对该模块报错 |
| TriangleMultiplicationOutgoing | 四条路径 | 与 PairTransition 完全相同 | | | 同上；模板 18 primitives |
| OpenFoldTriangleAttention | ACLNN direct | 已有 | 已有 | 已有 | `openfold_triangle_attention_direct.hpp:7`，runner `--direct` `kge_openfold_attention_real_runner.cpp:19,59` |
| OpenFoldTriangleAttention | KGE+ACLNN | 已有 | 已有 | 已有 | interpreter `:54-66`；`--auto` `bench_ai4s_openfold_attention_multi_aclnn.py:54-56` |
| OpenFoldTriangleAttention | GE direct | **缺失**（同路径重复） | 缺失 | 缺失 | docmd `:192`「GE individual baseline」即 adapter individual 策略 |
| OpenFoldTriangleAttention | KGE+GE | **缺失**（同路径重复） | 已有（`--auto` 时策略来自 planner，分组仍 Python 硬编码） | 同左 | `ge_openfold_attention_adapter.py:68-72,93-94,148-154` |
| EvoformerSmallStack | 四条路径 | 与 OpenFoldTriangleAttention 相同 | | | `openfold_evoformer_small_direct.hpp:7`；`ge_openfold_evoformer_small_adapter.py:50-54,122-128` |

说明：

- 「KGE+GE grouped/padded 已有」是宽松口径：策略名可以由 planner 给出，但分组、padding、mask 全部在 Python 脚本里按策略名硬编码，GE 图是模块原生 `build_graph`，ScenarioPlan 没有参与执行。docmd `:18` 自己也写明「不是共享 GE lowering/interpreter」。
- PairTransition / TriangleMultiplicationOutgoing 的 **ACLNN direct 缺失**不属于 OF-GE-2x2，归 W1 第 4 项（manual baseline 全覆盖）；本文只在 §7 T0 修复其阻断性回归，不改 ACLNN runner。

### 1.3 现状证据（按主题）

**planner / cache / CostModel**

- `OpenFoldPlanChoice` 字段：`openfold_kge_planner.hpp:17-30`，无 confidence / fallback / 逐候选 verify 计时。
- `build_openfold_strategy_plan(module, lengths, strategy, c_z=16, c_hidden=4)`：`:32-84`。`c_hidden` 在函数体内**未被使用**，只进入 cache key（`:120`）。实例 `shape={1,L,L,c_z}`（`:44`），padded 时 `L=max_len` 且 `padding_equivalent=true`（`:43,:46`）；真实长度在 padded 下**不进入 plan**。
- 分组：O(P²) 贪心，`:55-79`；group_key = `template_type:role:strategy`（`:76`）。
- CostModel：两个硬编码 profile（`:91-92`），`eff(b)=1/(1+0.2(b-1))`（`:93`）。
- `select_openfold_kge_plan`：进程内 `static unordered_map` cache（`:118`），key 含完整长度串（`:119-121`）；miss 时构建并验证 3 个候选（`:132-144`），只有胜出者写入 `groups/primitives/verified`。CLI 每次被 Python 以子进程调用 → 子进程内永远 cold，`cache_hit` 只在同一进程的 `--sequence` 模式下出现。
- CLI `openfold_kge_planner_cli.cpp`：`--strategy` 被解析（`:13`）但从未使用（附录 B.1 实测 `--strategy individual` 仍输出 `grouped`）；单请求模式输出不含 `lengths`（`:58-71`）。
- planner 无任何单测；`cpp/kge/core/tests/` 10 个测试中没有任何一个引用 `openfold_kge_planner`。

**ScenarioPlan / 模板**

- `OpKind` 共 15 个枚举值：`progressive_relation.hpp:33-38`；`op_name` `:40-59`。
- `PrimitiveRelation` 字段 `:94-114`；`RelationGroup` `:116-121`；`ScenarioPlan` `:123-128`。
- primitive id = `(instance_id<<16)|(template_index+1)`，deps 同编码（`:159,:170`）。
- `verify_scenario_plan`（`:239-269`）检查：唯一 id、依赖存在、group 引用合法、两两 `can_group_primitives`、覆盖完整；**不检查环**（环由 interpreter 拓扑排序发现，`progressive_executor.hpp:67-82`）。
- 四个 OpenFold 模板的 primitive 数：PairTransition 4（`ai4s_templates.hpp:36-40`）、TriangleMultiplicativeUpdate 18（`:45-63`）、OpenFoldTriangleAttention 28（`:88-116`）、EvoformerSmallStack 21（`:120-141`）。
- 模板 `t.inputs` 只被赋值、从未被 C++ 消费（全仓 grep 仅 `ai4s_templates.hpp` 内赋值）。

**GE 现状**

- `scripts/kge_ge_lowering.py` 只有 `lower_moe_plan`（`:12`）、`lower_kv_plan`（`:130`）、`lower_beam_plan`（`:204`）、`lower_moe_plan_streams`（`:237`）、`lower_moe_plan_tiled`（`:277`），产物是 JSON 可序列化的描述字典，模块本身只 import `json`。
- 门禁先例：`ge_kv_adapter.py:47-48` 与 `ge_beam_adapter.py:34-35` 对 `progressive_plan_verified != 1` 直接 `RuntimeError`；输出回显 `progressive_plan_verified / progressive_plan_fingerprint`（`ge_kv_adapter.py:187-188`）。
- Artifact cache 先例：`ge_kv_adapter.py:62-81`（lowered plan JSON 与 `.air` 按 sha1 key 缓存）、`ge_backend_adapter.py:215-232`。
- 三个 legacy adapter 的 `build_graph`：`ge_openfold_adapter.py:22-52`、`ge_openfold_attention_adapter.py:25-66`、`ge_openfold_evoformer_small_adapter.py:22-48`；均为模块原生硬编码图，无 plan 输入。
- legacy `graph_build_ms` 的真实语义：计时窗口只包住 `Session(...)` + `add_graph`（`ge_openfold_attention_adapter.py:117-118`、evo `:97`），**`build_graph` 本身在窗口之外**；pair/triangle adapter 完全没有 build/cold/min 计时（`:99-124`）。
- legacy GE steady 口径：cold（首次 run+sync）后立即计 `--iters`（默认 2）次，无独立 warmup（attention `:133-138`）。

**e2e 脚本**

- `bench_ai4s_openfold_kge_bound_e2e.py:25-31` 用一个 planner 进程跑 `--sequence`；`:33-48` 对每个唯一长度向量**新起 Python 子进程**跑 adapter `--auto`，而该子进程内部又会**再调用一次 cold planner**（`choose_auto_strategy`）。同一输入被两个进程各规划一次，表中 `plan_ms` 取自 sequence 进程，adapter 自己的 planner 耗时既不在计时内也不在表内。

### 1.4 读码新发现的既有缺陷（设计必须处理）

| # | 发现 | 证据 | 影响 | 处理 |
|---|---|---|---|---|
| F1 | PairTransition / TriangleMultiplicativeUpdate 模板缺少 LayerNorm `normalized_shape`，`verify_scenario_plan` 失败 | `ai4s_templates.hpp:37,46,59` vs `progressive_relation.hpp:199-200`；`git log -S` 显示校验由 `bf9d951` 引入，晚于 runner 最后一次真机验证提交 `239eb97`；附录 B.1 实测 planner 报错、B.2 实测模板 verify 失败 | planner 对两模块报错；`kge_openfold_runner.cpp:21` 按同一代码路径必抛「template plan invalid」（二进制未在本机运行） | **T0 修复**（补属性） |
| F2 | `scenario_fingerprint` 不覆盖 attrs/role/template_type/primitive shape/padding_equivalent/group_key；`grouped(59,59)` 与 `padded(59,59)` 指纹相同 | 附录 B.2 逐项实测 | 不能作为 plan JSON 的完整性门禁 | 新增 `content_fingerprint`（§2.7） |
| F3 | `kge_openfold_runner.cpp:88-106` 输出的 `progressive_plan_verified` 来自临时另建的 `PairModule` plan，而不是实际执行的 `pt/tp` | 代码 | 字段不能证明执行过的 plan | 文档纠正；GE 侧门禁必须绑定被消费的 plan（§4.2） |
| F4 | `ge_openfold_adapter.py` pair 模块默认 `--c_hidden 8`，但 OpenFold `PairTransition(c_z=16,n=2)` 的 hidden = 32；图输入声明 `[16,8]` 而喂入 `[16,32]` | `:74-75,100`；`/mnt/workspace/.ai4s_deps/openfold/model/pair_transition.py`（`Linear(c_z, n*c_z)`）；ACLNN 侧用 `model.linear_1.weight.shape[0]` 取 32（`bench_ai4s_openfold_multi_aclnn.py:56`） | 不显式传 `--c_hidden 32` 时 pair GE 运行必失败 | T4 改为从模型推导 |
| F5 | planner `--strategy` 无效；`c_hidden` 未使用 | `openfold_kge_planner_cli.cpp:13`；`openfold_kge_planner.hpp:34` | lowered 路径需要「指定策略导出 plan」 | T1 实现 `--strategy` 为强制策略 |
| F6 | 模板对执行语义欠刻画（对 lowering 是阻断性的） | 见 §2.11 表 | 仅凭 plan 无法构造与 direct 等价的 GE 图 | T0 补语义属性（ACLNN 不可见） |
| F7 | docmd 复现命令的 fixture 路径不存在：`.ai4s_deps/test_data/features.pkl`；实际为 `/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl`（已 `ls` 确认，3837835 字节） | `ai4s-openfold.md:137-138,143-144`（en 同行号） | 干净 worktree 不可复制 | T6 纠正 |
| F8 | ACLNN handler 对 `Elementwise:sigmoid_g` 额外乘 mask（`openfold_handlers.hpp:81`），模板、OpenFold 参考（`triangular_multiplicative_update.py:526-556`，最终 `x = x * g`）与 GE direct（`ge_openfold_adapter.py:50`）都不 mask | 三方对照 | 仅影响 padded 位置，validation 区域内数值一致 | 记录为 ACLNN 侧偏差，本任务不改 ACLNN；lowered 路径遵循模板/参考 |
| F9 | `reports/backend_contract_validation.md:354` 把 `IncrementalGroupCache` 标在 `plan_cache.hpp`；实际在 `cpp/kge/core/relation_rewrite.hpp:45-79`（`kge::moe`，服务 MoE `ExecutionPlan`），与 Progressive ScenarioPlan 不同层 | 读码 | 引用误导 | 本文档纠正；报告修订归 T6 可选 |
| F10 | `cpp/adapters/ai4s/openfold_kge_planner_cli` 不在 `.gitignore`；运行 `build_openfold_kge_planner.sh` 会在源码目录留下未跟踪二进制（仓库目前还跟踪了 `kge_openfold_runner`、`ai4s_pair_plan_cli`、`kge_gno_runner` 三个二进制） | `.gitignore`；`git ls-files` | 干净 worktree 被污染 | T6 增补 ignore；不在本任务处理已跟踪二进制 |
| F11 | `PrimitiveRelation` 没有输出名字段：模板的 `PrimitiveTemplateOp.output`（`progressive_relation.hpp:68`）在 `expand_module_instance` 中被丢弃（`:158-177` 只拷贝 `inputs`/`attrs`） | 读码 | plan 无法自描述值的名字，只能靠消费者 `input_roles` 反推 | T0 给 `PrimitiveRelation` 追加 `std::string output`（加法字段；全仓无位置化初始化，已 grep 核实） |

### 1.5 本任务补齐范围与后续边界

OF-GE-2x2 完成后补齐：四个模块的 **GE direct baseline × 三策略**（legacy adapter 正名 + 参数/指标对齐）与 **KGE+GE × 三策略**（lowered 路径，individual 由 plan 的 individual 分组驱动，首次拥有独立测量路径）。

仍属后续任务：

- ACLNN pair/triangle direct baseline（W1 第 4 项）；
- 真实 `EvoformerBlock/Stack`、`TriangleAttentionEndingNode`、`TriangleMultiplicationIncoming`（roadmap §6）：它们需要新模板，lowering 本身是场景无关的，但门禁只放行登记过的模板；
- 同进程 sequence runner 与真实请求 cold/H2D 端到端（W1 第 5 项 OF-E2E）；
- 跨进程持久 plan/graph cache（W1 第 3 项）——本文只保证 schema 可承载；
- GNO 的 GE 覆盖（roadmap §3）：`SegmentReduce/ScatterAdd` 在 GE ES 没有直接对应（§3.1）。

---

## 2. ScenarioPlan JSON 契约

### 2.1 设计原则

1. **忠实**：`instances / primitives / groups / plan_contract` 与 C++ 结构体一一对应，不丢失字段。
2. **自描述**：补充 plan 之外但 lowering 必需的元信息（`module_params`、`requests[].residue_length`、`template.inputs`），使 JSON 单独足以构造 GE 图。
3. **可校验**：携带 `verify` 结果、旧指纹与新增 `content_fingerprint`；消费方重算并比对，不一致 fail-closed。
4. **版本化**：`schema_version` 整数；兼容规则见 §2.6。
5. **无浮点进入哈希核心**：attrs 全部为字符串，`timing_ms` 放在哈希核心之外，避免 C++/Python 浮点格式差异。

### 2.2 顶层结构

```text
{
  "schema_version": 1,
  "kind": "kge.scenario_plan",
  "source":        { "tool", "tool_version", "git_commit" },        # 信息性，不进哈希
  "module":        "<template type>",                               # v1 仅支持单模板 plan
  "strategy":      "individual" | "grouped" | "padded",             # planner 原名
  "module_params": { "c_z": 16, "heads": 4, "head_dim": 4, "c_hidden": ... },
  "template":      { "type", "version", "inputs", "outputs", "weight_bindings" },
  "requests":      [ { "instance_id", "residue_length" } ],         # 与 instances 对齐
  "instances":     [ <RelationModuleInstance> ],
  "primitives":    [ <PrimitiveRelation> ],
  "groups":        [ <RelationGroup> ],
  "plan_contract": { "contract", "observation", "impact", "verified" },
  "verify":        { "ok", "reason" },
  "progressive_plan_verified": 0|1,                                 # 与 ge_kv_adapter.py:47 门禁同名
  "fingerprints":  { "legacy_scenario": <uint64>, "content": "<decimal string>" },
  "timing_ms":     { ... }                                          # 信息性，不进哈希
}
```

哈希核心 = 除 `source / fingerprints / timing_ms / progressive_plan_verified` 之外的全部顶层字段（`progressive_plan_verified` 由 `verify.ok` 派生，不重复哈希）。

### 2.3 字段级 schema

**instances[]**（对应 `RelationModuleInstance`，`progressive_relation.hpp:82-92`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | int | 实例 id，primitive id 的高 16 位 |
| `template_type` | string | 必须等于 `module` |
| `weight_storage` | int | 0 = 无共享权重；OpenFold 模板均为 1 |
| `dtype` / `layout` | int | FP32=1 / 0；其它值 lowering 拒绝 |
| `shape` | int[] | padded 策略下为 `[1,max_len,max_len,c_z]`，**不是**真实长度 |
| `write_ids` | int[] | 输出行 id |
| `reducer` | string | OpenFold 模板为空 |
| `padding_equivalent` | bool | padded 策略为 true |

**primitives[]**（对应 `PrimitiveRelation`，`:94-114`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | int | 原始 uint64；OpenFold 下 `(instance_id<<16)\|(layer+1)`，远小于 2^53 |
| `instance` | int | **指向 `instances[]` 的 0 基索引**（JSON 新增，替代 `module_instance_id`） |
| `layer` | int | 模板内序号 |
| `op` | string | `op_name(OpKind)`；合法值恰为 15 个：`MatMul, Silu, Mul, Cat, Gather, SegmentReduce, ScatterAdd, LayerNorm, Elementwise, Softmax, MaskedSoftmax, Add, Reshape, Transpose, BatchMatMul`（`progressive_relation.hpp:33-38`） |
| `role` | string | handler / lowering 的分派键之一 |
| `output` | string | 输出名（T0 新增字段，见 §2.11 末行；来自模板 `PrimitiveTemplateOp.output`）。lowering 用它命名描述符中的值，并校验消费者 `inputs[i] == 生产者.output` |
| `weight_binding` | string | 空 = 无权重；OpenFold 模板为模块级单绑定名 |
| `weight_storage` | int | 继承自实例 |
| `dtype` / `layout` | int | 同实例 |
| `shape` | int[] | 忠实保留 C++ 值（planner plan 中即实例 shape） |
| `writes` | int[] | 继承自实例 |
| `deps` | int[] | **指向 `primitives[]` 的 0 基索引**（见 §2.5） |
| `padding_equivalent` | bool | 继承自实例 |
| `inputs` | string[] | 操作数命名列表，长度 ≥ `deps` 长度；多出的名字引用 `template.inputs` |
| `attrs` | {string: string} | 全部字符串；必需键由 `validate_primitive_relation` 与 §2.11 决定 |

**groups[]**（对应 `RelationGroup`，`:116-121`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | int | 组 id |
| `primitives` | int[] | **指向 `primitives[]` 的 0 基索引**，顺序与 C++ 一致 |
| `group_key` | string | `template_type:role:strategy` |
| `contract` | object | 原 `ContractDescriptor` 四字段 |

**module_params**（按模板）

| 模板 | 必需键 | 符号 | 来源 |
|---|---|---|---|
| OpenFoldTriangleAttention | `c_z, heads, head_dim` | `C, H, D`（`H*D` 即 OpenFold 的 `c_hidden`） | adapter 的 `C,H,D=16,4,4`（`ge_openfold_attention_adapter.py:86`） |
| EvoformerSmallStack | `c_z, c_hidden` | `C, Ch` | `C,Ch=16,8`（evo adapter `:72`） |
| PairTransition | `c_z, c_hidden` | `C, Ch`；`c_hidden = n*c_z`（n=2 → 32） | 模型 `linear_1.weight.shape[0]` |
| TriangleMultiplicativeUpdate | `c_z, c_hidden` | `C, Ch`（8） | 模型 `c_hidden` |

planner 今天只有 `c_z`/`c_hidden` 形参（`openfold_kge_planner.hpp:34`），**没有 heads / head_dim**；T1 给 CLI 增加 `--c-z/--c-hidden/--heads/--head-dim`（默认 `16/4/4/4`，仅 attention 使用 heads/head_dim），CostModel 不变。

### 2.4 完整示例：OpenFoldTriangleAttention（individual，N=59）

以下 primitive 数据（id / role / deps / input_roles / attrs）来自附录 B.1 的 probe 实际 dump；`attrs` 中的 `out_dim / bias / fn / mask_shape` 与 `output` 字段为 §2.11 T0 新增，其余为现状。`timing_ms` 与 `content` 的具体数值为占位（`0.0` / `"<...>"`），**不是测量结果**；真实文件由 T1 的 planner 生成，不手写。

```jsonc
{
  "schema_version": 1,
  "kind": "kge.scenario_plan",
  "source": {"tool": "openfold_kge_planner_cli", "tool_version": 1, "git_commit": "bf94c75"},
  "module": "OpenFoldTriangleAttention",
  "strategy": "individual",
  "module_params": {"c_z": 16, "heads": 4, "head_dim": 4},
  "template": {"type": "OpenFoldTriangleAttention", "version": "1",
               "inputs": ["pair_tensor", "mask"], "outputs": ["pair_tensor_out"],
               "weight_bindings": ["attention_weights"]},
  "requests": [{"instance_id": 1, "residue_length": 59}],
  "instances": [
    {"id": 1, "template_type": "OpenFoldTriangleAttention", "weight_storage": 1, "dtype": 1, "layout": 0,
     "shape": [1, 59, 59, 16], "write_ids": [1], "reducer": "", "padding_equivalent": false}
  ],
  "primitives": [
    {"id": 65537, "instance": 0, "layer": 0,  "op": "LayerNorm",    "role": "ln",            "output": "x_norm",        "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [],       "padding_equivalent": false, "inputs": ["pair_tensor"],            "attrs": {"normalized_shape": "C"}},
    {"id": 65538, "instance": 0, "layer": 1,  "op": "MatMul",       "role": "tri",           "output": "tri",           "weight_binding": "attention_weights", "weight_storage": 1, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [0],      "padding_equivalent": false, "inputs": ["x_norm"],                 "attrs": {"out_dim": "H", "bias": "0"}},
    {"id": 65539, "instance": 0, "layer": 2,  "op": "MatMul",       "role": "q",             "output": "q",             "weight_binding": "attention_weights", "weight_storage": 1, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [0],      "padding_equivalent": false, "inputs": ["x_norm"],                 "attrs": {"out_dim": "H*D", "bias": "0"}},
    {"id": 65540, "instance": 0, "layer": 3,  "op": "MatMul",       "role": "k",             "output": "k",             "weight_binding": "attention_weights", "weight_storage": 1, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [0],      "padding_equivalent": false, "inputs": ["x_norm"],                 "attrs": {"out_dim": "H*D", "bias": "0"}},
    {"id": 65541, "instance": 0, "layer": 4,  "op": "MatMul",       "role": "v",             "output": "v",             "weight_binding": "attention_weights", "weight_storage": 1, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [0],      "padding_equivalent": false, "inputs": ["x_norm"],                 "attrs": {"out_dim": "H*D", "bias": "0"}},
    {"id": 65542, "instance": 0, "layer": 5,  "op": "MatMul",       "role": "g",             "output": "g",             "weight_binding": "attention_weights", "weight_storage": 1, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [0],      "padding_equivalent": false, "inputs": ["x_norm"],                 "attrs": {"out_dim": "H*D", "bias": "1"}},
    {"id": 65543, "instance": 0, "layer": 6,  "op": "Reshape",      "role": "q_heads",       "output": "q_h",           "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [2],      "padding_equivalent": false, "inputs": ["q"],                      "attrs": {"shape": "B,N,N,H,D"}},
    {"id": 65544, "instance": 0, "layer": 7,  "op": "Reshape",      "role": "k_heads",       "output": "k_h",           "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [3],      "padding_equivalent": false, "inputs": ["k"],                      "attrs": {"shape": "B,N,N,H,D"}},
    {"id": 65545, "instance": 0, "layer": 8,  "op": "Reshape",      "role": "v_heads",       "output": "v_h",           "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [4],      "padding_equivalent": false, "inputs": ["v"],                      "attrs": {"shape": "B,N,N,H,D"}},
    {"id": 65546, "instance": 0, "layer": 9,  "op": "Transpose",    "role": "q_t",           "output": "q_t",           "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [6],      "padding_equivalent": false, "inputs": ["q_h"],                    "attrs": {"dims": "0,1,3,2,4"}},
    {"id": 65547, "instance": 0, "layer": 10, "op": "Transpose",    "role": "k_t",           "output": "k_t",           "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [7],      "padding_equivalent": false, "inputs": ["k_h"],                    "attrs": {"dims": "0,1,3,2,4"}},
    {"id": 65548, "instance": 0, "layer": 11, "op": "Transpose",    "role": "k_tt",          "output": "k_tt",          "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [10],     "padding_equivalent": false, "inputs": ["k_t"],                    "attrs": {"dims": "0,1,2,4,3"}},
    {"id": 65549, "instance": 0, "layer": 12, "op": "BatchMatMul",  "role": "qk",            "output": "scores",        "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [9, 11],  "padding_equivalent": false, "inputs": ["q_t", "k_tt"],           "attrs": {}},
    {"id": 65550, "instance": 0, "layer": 13, "op": "Transpose",    "role": "tri_bias",      "output": "tri_bias",      "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [1],      "padding_equivalent": false, "inputs": ["tri"],                   "attrs": {"dims": "0,3,1,2"}},
    {"id": 65551, "instance": 0, "layer": 14, "op": "Reshape",      "role": "tri_bias_view", "output": "tri_bias_v",    "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [13],     "padding_equivalent": false, "inputs": ["tri_bias"],              "attrs": {"shape": "B,1,H,N,N"}},
    {"id": 65552, "instance": 0, "layer": 15, "op": "Elementwise",  "role": "mask_input",    "output": "mask_bias",     "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [],       "padding_equivalent": false, "inputs": ["mask"],                   "attrs": {"mask_fill": "1e9", "mask_shape": "B,N,1,1,N"}},
    {"id": 65553, "instance": 0, "layer": 16, "op": "Add",          "role": "mask_add",      "output": "scores_mask",   "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [12, 15],  "padding_equivalent": false, "inputs": ["scores", "mask_bias"],    "attrs": {}},
    {"id": 65554, "instance": 0, "layer": 17, "op": "Add",          "role": "tri_add",       "output": "scores_bias",   "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [16, 14],  "padding_equivalent": false, "inputs": ["scores_mask", "tri_bias_v"], "attrs": {}},
    {"id": 65555, "instance": 0, "layer": 18, "op": "Softmax",      "role": "softmax",       "output": "attn",          "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [17],     "padding_equivalent": false, "inputs": ["scores_bias"],            "attrs": {"axis": "-1"}},
    {"id": 65556, "instance": 0, "layer": 19, "op": "Transpose",    "role": "v_t",           "output": "v_t",           "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [8],      "padding_equivalent": false, "inputs": ["v_h"],                    "attrs": {"dims": "0,1,3,2,4"}},
    {"id": 65557, "instance": 0, "layer": 20, "op": "BatchMatMul",  "role": "av",            "output": "ctx",          "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [18, 19],  "padding_equivalent": false, "inputs": ["attn", "v_t"],            "attrs": {}},
    {"id": 65558, "instance": 0, "layer": 21, "op": "Transpose",    "role": "out_t",         "output": "ctx_t",         "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [20],     "padding_equivalent": false, "inputs": ["ctx"],                   "attrs": {"dims": "0,1,3,2,4"}},
    {"id": 65559, "instance": 0, "layer": 22, "op": "Reshape",      "role": "out_flat",      "output": "ctx_flat",      "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [21],     "padding_equivalent": false, "inputs": ["ctx_t"],                  "attrs": {"shape": "B,N,N,H*D"}},
    {"id": 65560, "instance": 0, "layer": 23, "op": "Reshape",      "role": "g_heads",       "output": "g_h",           "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [5],      "padding_equivalent": false, "inputs": ["g"],                      "attrs": {"shape": "B,N,N,H,D"}},
    {"id": 65561, "instance": 0, "layer": 24, "op": "Elementwise",  "role": "sigmoid_g",     "output": "g_sig",         "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [23],     "padding_equivalent": false, "inputs": ["g_h"],                    "attrs": {"fn": "sigmoid"}},
    {"id": 65562, "instance": 0, "layer": 25, "op": "Mul",          "role": "gate",          "output": "gated",         "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [22, 24],  "padding_equivalent": false, "inputs": ["ctx_flat", "g_sig"],      "attrs": {}},
    {"id": 65563, "instance": 0, "layer": 26, "op": "Reshape",      "role": "gated_flat",    "output": "gated_flat",    "weight_binding": "",                  "weight_storage": 0, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [25],     "padding_equivalent": false, "inputs": ["gated"],                  "attrs": {"shape": "B,N,N,H*D"}},
    {"id": 65564, "instance": 0, "layer": 27, "op": "MatMul",       "role": "out",           "output": "out",           "weight_binding": "attention_weights", "weight_storage": 1, "dtype": 1, "layout": 0, "shape": [1, 59, 59, 16], "writes": [1], "deps": [26],     "padding_equivalent": false, "inputs": ["gated_flat"],             "attrs": {"out_dim": "C", "bias": "1"}}
  ],
  "groups": [
    {"id": 1, "primitives": [0], "group_key": "OpenFoldTriangleAttention:ln:individual",
     "contract": {"contract": "OpenFold legal grouping", "observation": "primitives=1", "impact": "individual", "verified": true}},
    {"id": 2, "primitives": [1], "group_key": "OpenFoldTriangleAttention:tri:individual",
     "contract": {"contract": "OpenFold legal grouping", "observation": "primitives=1", "impact": "individual", "verified": true}}
    // … id 3..28 依次为 primitives [2]..[27]，每个 group 恰含一个 primitive；此处省略（jsonc 注释，真实文件无注释）
  ],
  "plan_contract": {"contract": "OpenFold KGE strategy plan", "observation": "individual",
                    "impact": "formal template -> primitives -> groups", "verified": true},
  "verify": {"ok": true, "reason": "scenario_plan_valid"},
  "progressive_plan_verified": 1,
  "fingerprints": {"legacy_scenario": 0, "content": "<fnv1a64 decimal string>"},
  "timing_ms": {"cold_plan": 0.0, "build": {"individual": 0.0, "grouped": 0.0, "padded": 0.0},
                "verify": {"individual": 0.0, "grouped": 0.0, "padded": 0.0}, "select": 0.0}
}
```

`fingerprints` 与 `timing_ms` 的数值为占位（真实 `legacy_scenario` 为非零 uint64，其取值见附录 B.2 的 `[59,48]` 用例）。真实文件是**单行**规范 JSON，键名按字节序排列（§2.7）；此处为便于阅读手工换行并按逻辑顺序排列键。

**padded 多实例的 group 结构**（`lengths=[59,48]`，probe 实测 56 primitives / 28 groups，每个 group 含两个实例的同 role primitive；primitive 索引 0–27 属实例 1，28–55 属实例 2；`strategy` 为 `padded`，两个实例 `shape` 均为 `[1,59,59,16]`、`padding_equivalent` 为 `true`，真实长度只在 `requests` 中）：

```jsonc
"requests": [{"instance_id": 1, "residue_length": 59}, {"instance_id": 2, "residue_length": 48}],
"groups": [
  {"id": 1,  "primitives": [0, 28],  "group_key": "OpenFoldTriangleAttention:ln:padded",
   "contract": {"contract": "OpenFold legal grouping", "observation": "primitives=2", "impact": "padded", "verified": true}},
  {"id": 2,  "primitives": [1, 29],  "group_key": "OpenFoldTriangleAttention:tri:padded",  "contract": {"...": "..."}},
  // …
  {"id": 28, "primitives": [27, 55], "group_key": "OpenFoldTriangleAttention:out:padded",  "contract": {"...": "..."}}
]
```

### 2.5 依赖索引与 id 编码

- `deps` 与 `groups[].primitives` 使用 **0 基数组索引**，而不是原始 uint64 id：Python 侧不需要处理 `(id>>16)` 编码，反序列化时经 `primitives[idx].id` 还原为 C++ 的 `deps`/`primitive_ids`，往返无损。
- `id` 仍以十进制整数输出，便于与 ACLNN runner 的 `out_id=(1ULL<<16)|(i+1)`（`kge_openfold_attention_real_runner.cpp:53`）对照。
- 反序列化必须检查：索引在范围内、`deps` 无重复、id 唯一、无环（DFS，与 `progressive_executor.hpp:67-82` 同算法）。

### 2.6 版本与向后兼容策略

| 变化 | `schema_version` | 消费方行为 |
|---|---|---|
| 新增可选字段（如 `module_params` 新键、primitive 新 attrs） | 不变（minor，由 `source.tool_version` 体现） | 忽略未知键；但 **attrs 进入哈希核心**，内容变化即 `content_fingerprint` 变化 → 旧缓存自然失效 |
| 新增 `OpKind` | 不变 | 旧消费方加载时对不认识的 op 名抛 `PlanJsonError`；新消费方若 lowering 不支持则 `LoweringUnsupportedError`；都不会误执行 |
| 字段重命名 / 删除 / 语义变化 / 索引编码变化 | +1（major） | `major > 支持版本` → `PlanJsonError`；`major < 1` 不存在 |
| 新模板类型 | 不变 | lowering 的模板登记表（§3.7）未登记 → fail-closed |

兼容原则：**只允许加法**；任何加法都不改变既有字段的含义。

### 2.7 指纹与内容哈希

- `legacy_scenario`：原样输出 `scenario_fingerprint(sp)`，仅用于与 C++ 侧对照，**不作门禁**（F2）。
- `content`：`fnv1a64(utf8(canonical_core_text))` 的十进制字符串。`canonical_core_text` = 哈希核心对象的规范 JSON：键按字节序排序、无空白、字符串 ASCII 转义（非 ASCII 用 `\uXXXX`）、仅含 int / string / bool / array / object。
  - Python：`hashlib` 不需要；用 10 行实现 FNV-1a 64（offset basis `1469598103934665603`，prime `1099511628211`），与 `kge::cache::fnv1a64`（`cpp/kge/core/plan_cache.hpp:9-18`）逐字节一致；规范文本由 `json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)` 产生。
  - C++：`scenario_plan_to_json` **直接输出规范文本**（单行、键有序、无空白），因此文件本身就是被哈希的文本，无需二次规范化。
- 为什么选 FNV-1a 64 而不是 SHA-256：目的是发现意外损坏与跨进程不一致，不是对抗性防伪；FNV 在仓库已有先例、C++ 侧零依赖、两语言 10 行内可实现且结果可比。若未来需要抗恶意篡改，再在 `source` 旁加 sha256 字段（加法兼容）。

### 2.8 C++ 落点与函数签名

**方案比较**

| 方案 | 优点 | 缺点 |
|---|---|---|
| A. 新建 `cpp/kge/core/scenario_plan_json.hpp` | 只依赖 `progressive_relation.hpp` + `plan_cache.hpp`（fnv1a64）；不把 Qwen adapter 拉进 includer；核心类型头保持精简；测试只需 `-Icpp/kge/core`（用 planner 时再加 ai4s include） | 多一个文件 |
| B. 在 `progressive_adapter.hpp` 扩展 | 不新增文件 | 该头 `#include "../../adapters/qwen/qwen_templates.hpp"`（`:8`），任何 includer 都会引入 Qwen 模板；且该头定位是「legacy 兼容层」（`:1-5`），放序列化职责不清 |

**推荐 A**。命名与现有 writer 风格一致（`plan_to_json` / `backend_plan_to_json`），但反向解析是新增能力。

```cpp
// cpp/kge/core/scenario_plan_json.hpp   (header-only, C++17, 无第三方依赖)
#pragma once
#include "progressive_relation.hpp"
#include "plan_cache.hpp"            // kge::cache::fnv1a64
#include <map>
#include <string>
#include <vector>

namespace kge::progressive::plan_json {

constexpr int kSchemaVersion = 1;

// planner / 构建器附带、但不属于 ScenarioPlan 本体的元信息。
struct PlanJsonMeta {
  std::string module;                                  // 单模板 plan 的 template type
  std::string strategy;                                // individual|grouped|padded；未知则空
  std::map<std::string, int64_t> module_params;        // c_z / c_hidden / heads / head_dim
  std::vector<int64_t> residue_lengths;                // 与 sp.instances 对齐
  std::string source_tool;                             // "openfold_kge_planner_cli"
  int source_tool_version = 1;
  std::map<std::string, double> timing_ms;             // 信息性，不进哈希
};

struct PlanJsonLoadResult {
  ScenarioPlan plan;
  PlanJsonMeta meta;
  uint64_t legacy_fingerprint = 0;                     // 文件中记录的值
  std::string content_fingerprint;                     // 文件中记录的值（已重算比对）
  bool verified = false;                               // 加载后 verify_scenario_plan 的结果
};

// 15 个 OpKind 的字符串名与解析；未知名字返回 false（不抛）。
const char* op_to_name(OpKind k);                      // 与 op_name 一致，但 "Unknown" 不可序列化
bool op_from_name(const std::string& s, OpKind* out);

// 规范 JSON 文本 = 被哈希的文本；meta.timing_ms / source / fingerprints 不在核心内。
std::string scenario_plan_to_json(const ScenarioPlan& sp, const PlanJsonMeta& meta,
                                  const ContractResult& verify);
std::string content_fingerprint(const ScenarioPlan& sp, const PlanJsonMeta& meta,
                                const ContractResult& verify);   // fnv1a64 十进制字符串

// 任何错误抛 std::invalid_argument，消息带 JSON 路径，例如 "primitives[12].deps[1]: out of range"。
// 检查项：schema_version==1、必需字段、op 合法、索引/重复/环、content_fingerprint 重算一致、
// instances[i].template_type==module、verify 后 verified 与文件一致。
PlanJsonLoadResult scenario_plan_from_json(const std::string& text);

}  // namespace kge::progressive::plan_json
```

实现要点：

- writer 用 `std::ostringstream` 手写；所有对象的键必须按字节序输出（`std::map` 天然有序，结构体的固定字段按字母序写死），这样才与 Python `json.dumps(..., sort_keys=True)` 一致。字符串转义规则与 Python `ensure_ascii=True` 完全相同：短转义只用于 `\" \\ \b \f \n \r \t`，其余控制字符与非 ASCII 用 `\uXXXX`（BMP 外用代理对），`/` 不转义。需在 C++ 测试里对含中文/引号/反斜杠的 attrs 做往返 + 与 Python 产出的哈希互比（§6.1 用例 J6/J8）。
- parser 为约 250 行的递归下降实现（object / array / string / number / true / false / null），拒绝尾随逗号、注释、NaN/Infinity、重复键；数字只接受整数（核心内不允许浮点）。
- 不修改任何既有头文件的行为（T0 对 `progressive_relation.hpp` 的加法改动——`PrimitiveRelation::output`——在 T0 内完成并单独验证；本头文件只读 `ScenarioPlan`）。

### 2.9 planner CLI 契约：`--dump-plan-json` / `--plan-json` / `--strategy`

对 `cpp/adapters/ai4s/openfold_kge_planner_cli.cpp`（74 行）的改动：

| flag | 语义 | 备注 |
|---|---|---|
| `--dump-plan-json PATH` | 单请求模式下，把**被选中**的 plan 以规范 JSON 写入 `PATH` | 依赖 cache 中保存胜出 plan（见下）；与 stdout 摘要同一进程、同一次规划，避免 e2e 脚本的「双 planner」问题 |
| `--plan-json PATH` | **消费模式**：从 JSON 加载 plan（解析 + 重算指纹 + `verify_scenario_plan`），不构建、不选策略；输出加载摘要 | 用于 §4.2 的 L2 门禁、host 往返测试、未来跨进程 cache |
| `--strategy S` | **强制策略**：只构建 `S` 的候选并导出，不做 CostModel 选择；摘要带 `"forced":1` | 修复 F5；lowered 路径的 `--manual-strategy` 依赖它 |
| `--c-z / --c-hidden / --heads / --head-dim` | 写入 `module_params`；默认 `16 / 4 / 4 / 4` | 透传给 `select_openfold_kge_plan` 与 meta |
| `--dump-plan-dir DIR`（仅 `--sequence` 模式） | 每个唯一长度向量写 `DIR/<module>_<content_fp>.json` | 为 OF-E2E（W1 第 5 项）预留，T1 可只实现单请求版 |

对 `openfold_kge_planner.hpp` 的加法改动：

```cpp
struct OpenFoldPlanChoice {
  // 既有字段不变（:17-30）
  std::map<std::string, double> build_ms_by_strategy;    // 新增：逐候选 build 计时
  std::map<std::string, double> verify_ms_by_strategy;   // 新增：逐候选 verify 计时
  double select_ms = 0.0;                                // 新增：CostModel 比较耗时
  bool forced = false;                                   // 新增：--strategy 强制
  std::shared_ptr<const ScenarioPlan> plan;              // 新增：胜出（或强制）plan，供 dump
};
```

- cache 条目同时保存 `plan`：`--dump-plan-json` 不需要二次构建，dump 出的就是参与选择的那个 plan。`build_openfold_strategy_plan` 需要拆出一个返回 `(ScenarioPlan, build_ms, verify_ms)` 的内部函数，公开签名保持兼容（默认参数不变）。
- 单请求摘要 JSON 新增键：`lengths`、`forced`、`content_fingerprint`、`legacy_fingerprint`、`plan_json_path`、`build_ms_by_strategy`、`verify_ms_by_strategy`、`select_ms`、`loaded_from_json`（消费模式为 1）、`load_ms`。既有键全部保留，`choose_auto_strategy` 的解析（`splitlines()[-1]`）不受影响。

### 2.10 runner 是否需要 `--dump-plan`

**结论：本任务不给 ACLNN runner 加 `--dump-plan`**，理由：

- lowered 路径的 plan 来自 planner（多实例、策略分组），runner 构造的是单实例、按 role 特化形状的 plan（`openfold_attention_plan.hpp:56-96`），两者用途不同；
- runner 的改动只能真机验证（依赖 CANN 头与设备），会把一个 host 可完成的需求变成设备阻塞项；
- 形状推导的 oracle 可以由 host 测试直接产生：`test_scenario_plan_json.cpp` 调用 `build_openfold_triangle_attention_scenario(1,4,59,4,16)` 后序列化到 `/tmp`，其 primitive `shape` 就是 Python 形状推导的参考答案。

可选的后续（归 W1 第 4 项）：给两个 runner 加 `--dump-plan PATH` 并把 `progressive_plan_verified` 绑定到实际执行的 plan，顺带纠正 F3。

### 2.11 模板语义补全（T0，对 ACLNN 不可见）

仅凭当前模板无法构造与 direct 等价的图，缺 8 类信息。下表每一项都已核实「C++ 既有消费者不读该属性 / 不受该加法影响」：ACLNN handlers 只读 `attrs["dims"]`（`openfold_triangle_attention_real_handlers.hpp:120,135`、`openfold_evoformer_small_handlers.hpp:59`，均为 `Transpose` role，且其值不变），`can_group_primitives` 只比较 attrs 相等（`progressive_relation.hpp:217`），指纹不哈希 attrs，primitive 数量与 handler key 均不变。

| 缺失信息 | 现状 | 补全方式（模板 attrs / inputs） | 证据 |
|---|---|---|---|
| LayerNorm 归一化维度 | Pair/Triangle 无 `normalized_shape` → verify 失败 | `ln`/`ln_in`=`"C"`，`ln_out`=`"Ch"` | F1 |
| `Elementwise` 的真实函数 | 由 role 名暗示（`relu`、`sigmoid_*`） | 加 `fn`=`relu`/`sigmoid` | `ai4s_templates.hpp:39,48,53,62,113,139` |
| permute 被编码为 `Elementwise` | `perm_a/b/p` 带 `dims` 但为 3D 相对形式（`"2,0,1"`），handler 硬编码 4D `{0,3,1,2}` | 改为显式 4D：`0,3,1,2` / `0,3,2,1` / `0,2,3,1`（等价于 OpenFold `permute_final_dims`，`triangular_multiplicative_update.py:133-137,155`） | `ai4s_templates.hpp:51,56,58`；`openfold_handlers.hpp:125-127` |
| `MatMul` 实为批乘 | `combine_matmul` 有 2 个 dep | 加 `bmm`=`"1"` | `ai4s_templates.hpp:57`；handler `:128-137` |
| 线性层输出宽度与 bias | plan 只有模块级 `weight_binding`，无法得知 W 形状 | 加 `out_dim`（符号表达式如 `H*D`）与 `bias`=`0/1`；bias 取值与 OpenFold 定义一致（`Linear` 默认 `bias=True`，`primitives.py:151`；TriangleAttention `linear`/`linear_q/k/v` 为 `bias=False`） | adapters 的 `params`（如 `ge_openfold_attention_adapter.py:107-112`） |
| mask 的作用方式 | 隐藏在 handler 与 GE direct 中 | **乘法约定**：primitive 的 `inputs` 含模板输入 `mask` 而无对应 dep → 输出乘（广播的）mask。给 Pair `lin2`、Triangle `sigmoid_a/sigmoid_b` 的 `inputs` 追加 `"mask"`；两个模板的 `t.inputs` 追加 `"mask"`。**加法偏置约定**：`mask_input` role 加 `mask_shape`（attention `"B,N,1,1,N"`，evo `"B*N,N,N"`），配合既有 `mask_fill` | handler `openfold_handlers.hpp:57,81`；GE direct `ge_openfold_adapter.py:35,41`；OpenFold `pair_transition.py`（`z = z * mask`） |
| 残差源不是 dep | `Add:res1` 只有 1 个 dep，handler 直接用 `c.pair_input`（`openfold_evoformer_small_handlers.hpp:86-88`） | `res1` 的 `inputs` 改为 `["a_out","pair_tensor"]`；通用操作数规则：第 i 个操作数 = `deps[i]` 的值（若 i < len(deps)），否则 = 名为 `inputs[i]` 的模板输入 | `ai4s_templates.hpp:136` |
| 输出名丢失（F11） | `PrimitiveRelation` 无 `output`；模板里有 | `progressive_relation.hpp` 的 `PrimitiveRelation` 末尾追加 `std::string output;`，`expand_module_instance` 中 `r.output = p.output;`；JSON 的 primitive 增加 `output` | `progressive_relation.hpp:68,94-114,158-177`；无位置化初始化 |

补全后，Python lowering **不需要任何按 role 分派的表**：只看 `op + attrs + inputs + module_params`。这正是「模板是唯一事实来源」的落地；ACLNN handlers 与 GE direct 中硬编码的形状/权重知识可以随后续任务逐步迁回模板。`output` 字段进入哈希核心（它是 primitive 的完整语义的一部分），不进入 `legacy_scenario`（与 F2 的其它盲区一致，保持旧指纹不变）。

**非破坏性证明清单**（T0 的验收）：`test_attention_template_interpreter`（17/21）、`test_primitive_schema_attention`、`test_progressive_interpreter` 全部通过；planner 对 attention/evo 的 `strategy / groups / primitives / estimated_ms / estimated_by_strategy` 与附录 B.1 完全一致；`legacy_scenario` 指纹不变；真机 ACLNN `max_err` 维持 `1.49e-8 / 3.81e-6 / ≤1e-8`。

若协调者倾向零模板改动，退路是 S1：把这些约定放在 Python 侧的 `ROLE_SEMANTICS` 表，并用 host 测试比对表与 plan 的 (template, role) 集合完全一致。缺点是 JSON 不再自描述、同一知识在 C++ handler 与 Python 表两处漂移，见 §9 D4。

---

## 3. GE lowering 设计

### 3.1 `OpKind` → `ge.es` 映射表

GE ES 算子可用性来自附录 B.3 在本机 CANN 9.3.0 上的实际 import（`es_nn` 1748 个名字、`es_math` 857 个）。`direct` 使用的算子已在 legacy adapter 中真机验证过；标注「未真机」的算子只确认了 host 可 import，不在本任务的四个模块路径上。

| `OpKind` | GE ES lowering（子图展开） | 形状推导 | 状态 |
|---|---|---|---|
| `MatMul`（线性，1 dep） | `Reshape(x,[prod(leading),in])` → `es_nn.MatMulV2(x2,W[,b])` → `Reshape(y, leading+[out])`；W=`[in,out]`，b=`[out]`（`bias=1` 时） | `in` = 输入末维，必须等于 W 的 in；`out` = eval(`attrs.out_dim`) | direct 已真机 |
| `MatMul`（`bmm=1`，2 dep） | 同 `BatchMatMul` | 同 `BatchMatMul` | direct 已真机（`combine_matmul`） |
| `BatchMatMul` | `Reshape(a,[prod(batch),M,K])` → `es_nn.BatchMatMulV2(a3,b3)` → `Reshape(y, batch+[M,N])` | 逻辑 rank ≥ 3，batch 维逐维相等 | direct 已真机（legacy 均展平到 3D：`ge_openfold_attention_adapter.py:50-52`） |
| `LayerNorm` | `es_nn.LayerNorm(x,g,b, begin_norm_axis=-1, begin_params_axis=-1, epsilon=1e-5).y` | 输出 = 输入形状；g/b = `[eval(attrs.normalized_shape)]`；eps 固定 1e-5（与 direct 一致，OpenFold 默认亦为 1e-5） | direct 已真机 |
| `Softmax` | `es_nn.SoftmaxV2(x, axes=[-1])` | 仅接受 `attrs.axis=="-1"`，其它值 fail-closed | direct 已真机 |
| `MaskedSoftmax` | `Add(x, mask_bias)` + `SoftmaxV2` | `mask_fill` 由 host 侧 bias 预处理使用 | **未真机**（不在四个 OpenFold 模板路径上； TriangleAttention 旧模板用） |
| `Add` / `Mul` | 操作数形状不同时先 `es_math.BroadcastTo(小, 大)`，再 `es_math.Add` / `es_math.Mul` | NumPy 风格广播；rank 不同但元素数相同 → 先 `Reshape` 到高 rank 形状（`Mul:gate` 是 4D×5D，见 §3.3） | direct 已真机 |
| `Elementwise`（`fn=relu`） | `es_nn.Relu(x)` | 输入形状 | direct 已真机 |
| `Elementwise`（`fn=sigmoid`） | `es_nn.Sigmoid(x)`；若 `inputs` 含 `mask` → 追加 `Mul(y, mask_x)`（`mask_x` 与 `y` 同形，§3.2） | 输入形状 | direct 已真机 |
| `Elementwise`（role `mask_input`） | **无图内算子**：声明图输入 `mask_bias`，形状 = eval(`attrs.mask_shape`)；host 侧按 `fill*(m-1)` 预计算 | — | direct 已真机（同法） |
| `Elementwise`（其它） | — | — | fail-closed `LoweringUnsupportedError` |
| `Reshape` | `es_math.Reshape(x, eval(attrs.shape))` | 元素数必须相等，否则 `LoweringShapeError` | direct 已真机 |
| `Transpose` | `es_math.Permute(x, order=eval(attrs.dims))` | `len(dims)` 必须等于输入 rank；输出 = 按 dims 重排 | direct 已真机 |
| `Silu` | `es_nn.Swish(x)`（`x*sigmoid(x)`，与 SiLU 同式） | 输入形状 | **未真机**（GNOBlock 用；GE ES 无 `Silu`） |
| `Cat` | `es_math.ConcatV2(..., axis)` | — | **未真机** |
| `Gather` | `es_nn.GatherV2` | — | **未真机** |
| `SegmentReduce` / `ScatterAdd` | GE ES 无直接对应（`es_math`/`es_nn` 均无 Segment*/ScatterAdd*） | — | fail-closed；GNO GE 覆盖需单独设计子图 |

### 3.2 操作数解析与 mask 约定

通用规则（无 role 表）：

1. 对 primitive `p` 的第 i 个操作数：`i < len(p.deps)` → 取 `deps[i]` 的输出，并**校验** `p.inputs[i] == primitives[deps[i]].output`（不一致 → `PlanStructureError`）；否则 → 取名为 `p.inputs[i]` 的模板输入（`pair_tensor` / `mask` / `mask_bias`）。
2. 模板输入 `pair_tensor`：图输入 `z`，形状 `[B,N,N,C]`。
3. 模板输入 `mask` 的两种用法：
   - **乘法**：primitive 的 `inputs` 含 `mask` → 该 primitive 输出后追加 `Mul(y, mask_x)`。图输入按消费者的输出形状去重声明并命名（pair：`mask_c` `[B,N,N,C]`；triangle：`mask_ch` `[B,N,N,Ch]`），与 direct 的 `mcz/mch` 同形同数（`ge_openfold_adapter.py:27`），因此不需要 `BroadcastTo`，host 侧广播预处理与 direct 相同、在计时外。不需要额外的 `mask_shape` 属性。
   - **加法偏置**：`role=mask_input` 的 primitive 声明图输入 `mask_bias`，host 侧计算 `mask_fill*(m-1)`（attention `[B,N,1,1,N]`，evo `[B*N,N,N]`），与 direct 及 ACLNN（`make_openfold_mask_bias`，`openfold_triangle_attention_real_handlers.hpp:204-212`）一致。v1 不在图内做 `Sub/Muls`，以保持与 direct 的算子多重集相同；图内化记为后续优化。

### 3.3 形状推导与权重规格

- 符号表：`B`（批内实例数）、`N`（批内统一长度）、`C=c_z`、`H=heads`、`D=head_dim`、`Ch=c_hidden`。`eval_expr` 只接受标识符与 `*`（如 `B*N*N`、`H*D`），其它字符 fail-closed。
- 每个 primitive 的逻辑输出形状由 §3.1 的规则推出，写入描述符 `ops[i].shape`；推导失败（维度不匹配、元素数不等、rank 不符）→ `LoweringShapeError`，消息带 primitive 索引与 role。
- 权重输入按 role 命名：`W:<role>`（`[in,out]`）、`b:<role>`（`[out]`，`bias=1` 时）、`g:<role>` / `beta:<role>`（LayerNorm）。同一 `weight_storage` 的实例共享同一组权重输入（OpenFold 模板只有一个绑定），描述符的 `weight_bindings` 记录共享关系。喂入时 OpenFold `state_dict` → role 名的映射属于数据准备，放在 adapter（§4.1）。
- `Mul:gate`：`out_flat` 为 `[B,N,N,H*D]`（4D），`g_sig` 为 `[B,N,N,H,D]`（5D）；元素数相等 → lowering 对低 rank 操作数插入 `Reshape` 到高 rank 形状。direct 的做法是先 `Mul(ctx_t, gs)` 再展平（`ge_openfold_attention_adapter.py:62-63`），算子语义相同、`Reshape` 数量相差 2（视图节点）。

### 3.4 group / strategy → 批次划分

**不**按策略名在 Python 侧重新分组；批次划分完全由 plan 的 `groups` 推导：

```text
plan_batches(plan):
  uf = UnionFind(len(instances))
  for g in plan.groups:
    insts = {primitives[i].instance for i in g.primitives}
    for x in insts[1:]: uf.union(insts[0], x)
  batches = 按 uf 分量分组实例（以分量内最小 instance 索引为序）
  # 一致性检查（任一失败 → LoweringGroupError，fail-closed）
  L = 模板 primitive 数（= len(primitives) / len(instances)）
  for batch in batches:
    for layer in 0..L-1:                      # 模板内每个 (template_type, layer)
      members = {(inst, layer) for inst in batch}
      covering = {g for g in groups if g 覆盖任一 (inst, layer) 成员}
      require len(covering)==1 and covering[0] 的成员集合 == members   # 否则「group 映射歧义」
    N = unique(instances[i].shape[1] for i in batch)                     # 批内必须唯一
    batch.B, batch.N = len(batch), N
    batch.lengths = [requests[i].residue_length for i in batch]
    batch.padded = all(instances[i].padding_equivalent for i in batch)
    if batch.padded: require N == max(batch.lengths)
  strategy_inferred:
    所有分量 B==1 且 所有实例非 padded       → "individual"
    所有实例 padding_equivalent               → "padded_batch"
    所有实例非 padding 且批内 shape 相同      → "grouped_by_length"
    其它（混合）                              → LoweringGroupError
  # 允许的 (plan.strategy, strategy_inferred) 组合：
  #   (individual, individual) / (grouped, grouped_by_length) / (padded, padded_batch)
  #   (grouped, individual)   ← grouped 在长度两两不同时退化为 individual（附录 B.2：[59,48] 两者结构、指纹均相同）
  # 其它组合 → LoweringGroupError("strategy/structure mismatch")
```

- 退化情形 `(grouped, individual)` 不算错误：planner 确实被要求建 grouped 计划，只是没有可合并的实例。描述符记录 `strategy: "grouped"`、`strategy_inferred: "individual"`、`strategy_degenerate: true`，输出 JSON 同样回显，避免表格把它当成独立的 grouped 行。
- 与 `--manual-strategy padded_batch` 的对应：调用方把显示名映射回 planner 名 `padded`（§4.4），planner 以 `--strategy padded` 导出 plan；lowering 再从结构反推并比对，不在允许组合内即拒绝。
- padded 批的 `N = shape[1] = max(residue_length)`；每个实例的真实长度来自 `requests[].residue_length`，host 侧据此构造零填充输入与 mask，并按 `[:L,:L,:]` 切片做 validation。
- individual 的每个批次 B=1，图与 direct individual 完全同形；这正是 KGE+GE individual 的独立测量路径。

### 3.5 Python API

```python
# scripts/kge_ge_lowering.py —— 追加（模块保持只 import json；不 import torch/acl/ge）
SCENARIO_PLAN_SCHEMA_VERSION = 1
OPENFOLD_LOWERING_VERSION = 1
PLANNER_TO_DISPLAY = {"individual": "individual", "grouped": "grouped_by_length", "padded": "padded_batch"}
DISPLAY_TO_PLANNER = {v: k for k, v in PLANNER_TO_DISPLAY.items()}
OPENFOLD_TEMPLATE_KEYS = {   # CLI 短名 → 模板类型；未登记的模板 fail-closed
    "pair": "PairTransition", "triangle": "TriangleMultiplicativeUpdate",
    "attention": "OpenFoldTriangleAttention", "evoformer_small": "EvoformerSmallStack",
}

class PlanJsonError(ValueError):            # 格式 / 版本 / 指纹 / verified 门禁
class PlanStructureError(PlanJsonError):     # Python 侧重校验：索引、重复、环、覆盖
class LoweringUnsupportedError(ValueError):  # 未知 op / fn / attr / 模板
class LoweringShapeError(ValueError):        # 形状推导失败
class LoweringGroupError(ValueError):        # group 映射歧义 / 策略与结构不一致

def load_scenario_plan(src) -> dict:
    """src: 路径或 dict。校验 schema_version、kind、progressive_plan_verified==1、verify.ok、
    content_fingerprint 重算一致、deps/groups 索引、无环、group 覆盖完整。返回规范化 dict。"""

def fnv1a64_text(s: str) -> str:
    """与 kge::cache::fnv1a64 一致的 FNV-1a 64，返回十进制字符串。"""

def run_planner(planner_path, module, lengths, *, strategy=None, dump_plan_json=None,
                module_params=None, timeout=30.0) -> dict:
    """唯一的 planner 子进程入口：组装命令行、检查 returncode、解析 stdout 末行 JSON、
    校验必需键、补 mapped_strategy；dump_plan_json 非空时同一次调用导出 plan。"""

def plan_batches(plan: dict) -> list[dict]:
    """§3.4：由 groups 推导批次与策略，返回 [{batch_id, instance_ids, B, N, lengths,
    padded, strategy}]。"""

def lower_openfold_scenario(plan: dict) -> dict:
    """ScenarioPlan JSON → GE 图描述符（JSON 可序列化）。结构：
    {version, backend:"ge", precision:"fp32", source:"kge_scenario_plan", module, strategy,
     module_params, content_fingerprint,
     batches: [{batch_id, B, N, lengths, instance_ids, padded,
                graph_inputs:[{name, role, shape, dtype}],     # z / mask_bias 或 mask_c / W:<role> / b:<role> / g:<role> / beta:<role>
                graph_outputs:[{name, shape, instance_slices}], # out_<role>
                ops:[{seq, prim, op_kind, role, shape, ge:[{op, inputs, output, attrs}]}],
                weight_bindings:[...]}],
     lowering_ms}"""
```

`build_lowered_graph(batch_descriptor) -> (Graph, list[(name, shape)])` 放在新 adapter `scripts/ge_openfold_scenario_adapter.py`（§3.6），内部 `from ge.es import ...`（模块顶层 import，与 legacy adapter 一致）。

### 3.6 落点比较与推荐

| 方案 | 优点 | 缺点 |
|---|---|---|
| A. lowering 函数放 `scripts/kge_ge_lowering.py`，构图放新 adapter | 与 `ge_backend_adapter.py:27` / `ge_kv_adapter.py:10` / `ge_beam_adapter.py:10` 的「描述符在 lowering 模块、`ge.es` 在 adapter」分工一致；描述符可在无 CANN 的机器上做纯 Python 单测；不改动 legacy adapter | `kge_ge_lowering.py` 从 332 行增长约 350 行 |
| B. 全部放 `scripts/ge_openfold_scenario_adapter.py` | 单文件 | 单测必须 import 带 `torch_npu/acl/ge` 顶层 import 的模块（本机可行，纯 Host CI 不可行）；与现有分层相反 |

**推荐 A**。adapter 只做：参数解析 → planner/文件取得 plan → 门禁 → `lower_openfold_scenario` → `build_lowered_graph` → `Session` → 计时/validation → 输出 JSON。

### 3.7 fail-closed 行为

| 情形 | 异常 | 发生层 |
|---|---|---|
| `schema_version != 1`、`kind` 不符、缺必需字段、JSON 语法错误 | `PlanJsonError` | `load_scenario_plan` |
| `progressive_plan_verified != 1` 或 `verify.ok != true` | `PlanJsonError`（消息含 `reason`） | 同上（对齐 `ge_kv_adapter.py:47-48`） |
| `content_fingerprint` 重算不一致 | `PlanJsonError("content fingerprint mismatch: file=… recomputed=…")` | 同上 |
| deps 越界 / 重复、id 重复、环、group 未覆盖或引用未知 primitive | `PlanStructureError` | 同上 |
| 未知 op、`Elementwise` 无 `fn` 且 role 非 `mask_input`、`Softmax.axis != -1`、模板未登记 | `LoweringUnsupportedError` | `lower_openfold_scenario` |
| 形状推导失败、`Transpose.dims` rank 不符 | `LoweringShapeError` | 同上 |
| group 映射歧义、策略与结构不一致、批内 N 不一致 | `LoweringGroupError` | `plan_batches` |
| planner 子进程失败 / stdout 末行非 JSON / 缺 `strategy` 键 | `RuntimeError`（消息含 returncode 与 stderr 尾部） | `run_planner` |

所有异常在 adapter `main()` 中直接终止进程（exit 1，stderr 打印异常类型与消息），**不回退**到 direct 路径——回退会让 KGE+GE 行混入 direct 数字。

---

## 4. 双 GE 路径与 CLI 契约

### 4.1 代码边界

| 路径 | 文件 | 构图函数 | plan | 策略来源 | 分组来源 | 门禁 | 输出 `path` |
|---|---|---|---|---|---|---|---|
| **GE direct baseline** | `scripts/ge_openfold_adapter.py`、`ge_openfold_attention_adapter.py`、`ge_openfold_evoformer_small_adapter.py`（legacy，`build_graph` 原样保留） | `build_graph(...)` | 无 | `--manual-strategy`（显式）或默认循环三种 | Python 侧（现有代码） | 无，`progressive_plan_verified: 0` | `ge_direct_baseline` |
| **KGE+GE lowered** | `scripts/ge_openfold_scenario_adapter.py`（新）+ `scripts/kge_ge_lowering.py` | `build_lowered_graph(batch)` | ScenarioPlan JSON | `--auto`（planner 选择）或 `--manual-strategy`（planner `--strategy`）或 `--plan-json` | plan 的 groups（`plan_batches`） | `progressive_plan_verified==1` + 指纹 + 结构重校验 | `kge_ge_lowered` |

允许共享的只有**非构图**部分：`scripts/ge_host_tensor.py` 的 `host_tensor_fast`、fixture 切片、OpenFold 模型权重提取、CPU 参考、validation 与计时工具。本任务**不**把 legacy adapter 的数据准备抽成公共模块（会触碰三个已在真机验证过的文件）；新 adapter 自带 `stub()` / `fixture_base()` 副本——这两个 8 行函数在仓库里本来就被 6 个以上脚本各自复制（如 `bench_ai4s_openfold_attention_multi_aclnn.py:9-21`），复制是现有风格。

### 4.2 禁止事项与「独立性」证明

禁止：

1. 同一构图函数换名充当两条路径（例如 lowered adapter import legacy 的 `build_graph`，或 direct 调用 `build_lowered_graph`）。
2. legacy adapter 在 `--auto` 下继续输出 `kge_bound: 1` 的「KGE+GE」结果（这是当前同路径重复的根源）。
3. lowered adapter 在 Python 侧按策略名自行分组或 padding。
4. 用 F3 式「另建一个 plan 的 verified」充当门禁；门禁必须绑定**被消费**的那份 JSON 的 `content_fingerprint`。

独立性证明（可机械化，纳入 T3/T4 的 host 测试）：

- AST 扫描：`ge_openfold_scenario_adapter.py` 不得出现名字 `build_graph`，不得 import 任何 `ge_openfold_*_adapter`；三个 legacy adapter 不得 import `kge_ge_lowering`。
- 同一输入下两条路径各自输出 `path` 标签与 `progressive_plan_verified`（direct 恒为 0，lowered 恒为 1），矩阵驱动脚本拒绝把标签不匹配的行写进表格。
- 代码评审清单：构图入口不同、分组来源不同、plan 参与与否不同、门禁不同（四条逐项勾选）。

门禁两级：

- **L1（Python，总是执行）**：§3.7 的全部检查。
- **L2（C++，仅当 plan 来自 `--plan-json PATH`）**：adapter 先调用 `planner --plan-json PATH`，要求返回 `verified:1` 且 `content_fingerprint` 与 Python 重算值一致；这是权威的 `verify_scenario_plan` 复核。`--auto/--manual-strategy` 模式下 plan 刚由同一 planner 子进程导出（L2 已隐含），不再二次调用。

### 4.3 CLI 契约

**新 adapter：`scripts/ge_openfold_scenario_adapter.py`**

```text
--module {pair,triangle,attention,evoformer_small}   必填；映射到模板类型（OPENFOLD_TEMPLATE_KEYS）
--openfold-source PATH        OpenFold checkout（如 /mnt/workspace/.ai4s_deps）
--fixture PATH                features.pkl（如 /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl）
--lengths 59,59,48,48,32,32   residue 长度列表
--c-z 16  --c-hidden INT      c_hidden 缺省从模型推导（pair = n*c_z = 32；triangle/evo = 8；attention = heads*head_dim）
--heads 4  --head-dim 4       仅 attention
--auto | --manual-strategy {individual,grouped_by_length,padded_batch} | --plan-json PATH
                              三者互斥，且必须恰好给出一个（缺失/并存 → RuntimeError，exit 2）
--planner PATH                默认 cpp/adapters/ai4s/openfold_kge_planner_cli
--warmup 2  --iters 5         warmup 不计入 steady（与 ACLNN runner 的 --warmup/--iters 对齐）
--artifact-cache-dir DIR      预留（W1 第 3 项），T3 不实现，给了则报错「not supported yet」
--out-json PATH
退出码：0 = validation_ok；1 = validation 失败或运行异常；2 = 参数错误
```

**legacy adapter（GE direct baseline）**，三个文件对齐为同一组 flag：

| flag | 现状 | 目标 |
|---|---|---|
| `--manual-strategy` | attention/evo 有（`ge_openfold_attention_adapter.py:81`）；pair/triangle 无 | 三者都有；语义改为「手工固定策略（Python 侧分组）」，输出 `path: ge_direct_baseline`、`kge_bound: 0`、`manual_baseline: 1` |
| `--auto` / `--planner` | attention/evo 有 | **移除**（§9 D6）；需要自动策略的调用方改用新 adapter |
| `--warmup` | 无 | 新增，默认 **0**，保持历史数字口径不变；矩阵驱动统一传 `--warmup 2 --iters 5` |
| `--c-hidden` | pair 默认 8（F4） | 改为从模型推导；显式给出时与模型不一致 → 报错 |
| 计时字段 | pair/triangle 只有 median（`:124`） | 三者统一输出 §4.5 的 per-group 字段 |
| `--out-json` | 有 | 不变 |

### 4.4 planner 子进程契约与策略名映射

- 唯一入口 `kge_ge_lowering.run_planner(...)`（§3.5），新 adapter 与 `bench_ai4s_openfold_kge_bound_e2e.py` 都通过它调用；不再各自实现 `choose_auto_strategy`（当前在 4 个脚本中重复：attention GE `:68-72`、evo GE `:50-54`、attention ACLNN `:26-33`、evo ACLNN `:16-21`）。ACLNN 两个脚本的重复留待 W1 第 4 项处理，本任务不改。
- 子进程契约：planner stdout **末行**是单行 JSON 摘要；`returncode != 0` → `RuntimeError`；摘要必需键 `module, strategy, verified, content_fingerprint`；缺键 → `RuntimeError`。
- 策略名：planner 名 `{individual, grouped, padded}` 只在 `PLANNER_TO_DISPLAY` 一处映射为 `{individual, grouped_by_length, padded_batch}`；`DISPLAY_TO_PLANNER` 用于 `--manual-strategy` → `--strategy`。未知策略名 → `KeyError` 包装为 `RuntimeError`。
- `--auto` 与 `--dump-plan-json` 在**同一次** planner 调用中完成，导出的 plan 就是选中的策略；e2e 脚本改为复用该文件，消除 §1.3 指出的双 planner。

### 4.5 输出 JSON schema（新 adapter；legacy 对齐子集）

```json
{
  "backend": "ge", "path": "kge_ge_lowered", "module": "OpenFoldTriangleAttention", "module_key": "attention",
  "precision": "fp32", "library": "openfold/alphafold fixture",
  "residue_lengths": [59, 59, 48, 48, 32, 32],
  "module_params": {"c_z": 16, "heads": 4, "head_dim": 4, "c_hidden": 4},
  "mode": "auto", "kge_bound": 1, "manual_baseline": 0, "manual_strategy": null, "auto_selected_strategy": "padded_batch",
  "planner": {"module": "…", "strategy": "padded", "mapped_strategy": "padded_batch", "verified": 1,
              "cold_plan_ms": 0.0, "cache_hit_median_ms": 0.0, "estimated_ms": 0.0,
              "content_fingerprint": "…", "legacy_fingerprint": "…", "build_ms_by_strategy": {}, "verify_ms_by_strategy": {}, "select_ms": 0.0},
  "plan": {"source": "planner", "schema_version": 1, "progressive_plan_verified": 1,
           "content_fingerprint": "…", "legacy_fingerprint": "…", "instances": 6, "primitives": 168, "groups": 28,
           "plan_ms": 0.0, "gate": {"schema_ok": 1, "fingerprint_ok": 1, "structure_ok": 1, "c_reverify": "n/a"}},
  "lowering": {"version": 1, "ms": 0.0, "strategy_inferred": "padded_batch", "batches": 1,
               "ops_per_batch": [45], "unsupported": []},
  "results": {
    "padded_batch": {
      "groups": 1, "e2e_ms_sum": 0.0, "steady_median_ms_sum": 0.0, "steady_min_ms_sum": 0.0,
      "cold_ms_sum": 0.0, "graph_build_ms_sum": 0.0, "max_abs_err": 0.0, "validation_ok": 1,
      "host_submit_ms_median_sum": 0.0, "sync_wait_ms_median_sum": 0.0, "lowering_ms_sum": 0.0,
      "graph_construct_ms_sum": 0.0, "input_h2d_ms_sum": 0.0, "d2h_ms_sum": 0.0, "validation_ms_sum": 0.0,
      "group_details": [
        {"batch_id": 0, "N": 59, "B": 6, "instance_ids": [1, 2, 3, 4, 5, 6], "lengths": [59, 59, 48, 48, 32, 32],
         "lowering_ms": 0.0, "graph_construct_ms": 0.0, "graph_build_ms": 0.0, "input_h2d_ms": 0.0,
         "cold_ms": 0.0, "steady_median_ms": 0.0, "steady_min_ms": 0.0,
         "host_submit_ms_median": 0.0, "sync_wait_ms_median": 0.0, "d2h_ms": 0.0, "validation_ms": 0.0,
         "max_abs_err": 0.0, "ge_nodes": 45}
      ]
    }
  },
  "plan_plus_steady_ms": 0.0, "validation_ok": 1,
  "timing_scope": "input/weight prep, lowering, graph construct, graph build, H2D, D2H and validation are outside steady; steady = run_graph_with_stream_async + synchronize"
}
```

（所有数值为占位 `0.0`，仅表示字段类型。）

兼容性：保留 legacy 的 `results[strategy].{groups, e2e_ms_sum, steady_median_ms_sum, steady_min_ms_sum, cold_ms_sum, graph_build_ms_sum, max_abs_err, validation_ok}` 键名，`bench_ai4s_openfold_kge_bound_e2e.py:73-79` 的读取无需改动；`group_details` 在 ACLNN multi 脚本中已存在（`bench_ai4s_openfold_attention_multi_aclnn.py:111,118`），GE 侧沿用。legacy adapter 输出同一子集，`path` 为 `ge_direct_baseline`，`plan`/`lowering` 块为 `null`。

### 4.6 `ge_openfold_adapter.py`（pair / triangle）改造方案

1. argparse：`--manual-strategy`、`--warmup`；`--c-hidden` 改为可选、默认从模型推导（pair：`model.linear_1.weight.shape[0]`；triangle：`model.c_hidden`），显式值不一致时报错。
2. 输出：`path: "ge_direct_baseline"`、`kge_bound: 0`、`manual_baseline`、`manual_strategy`；`run_group` 返回 cold / graph_build / min（对齐 attention adapter `:114-146`），`results` 加 §4.5 的求和字段与 `group_details`。
3. 不改 `build_graph`、不改 `fixture_base`、不改 mask/权重准备。
4. 同样的字段补齐施于 `ge_openfold_attention_adapter.py` / `ge_openfold_evoformer_small_adapter.py`，并移除二者的 `--auto/--planner`、`choose_auto_strategy`、`subprocess`/`pathlib` import。
5. pair/triangle 的 planner 可用性依赖 T0（F1）；在 T0 合入前，新 adapter 对 `--module pair/triangle` 会在 `run_planner` 处失败（planner 非零退出），这是预期的 fail-closed。

---

## 5. 指标与计时口径

### 5.1 字段定义

| 字段 | 产生处 | 定义 | 是否在某个「计时内」 |
|---|---|---|---|
| `build_ms_by_strategy[s]` | planner | `build_openfold_strategy_plan(s)` 的构建（含其内部 verify）耗时 | 属于 `cold_plan_ms` |
| `verify_ms_by_strategy[s]` | planner | 单独一次 `verify_scenario_plan` 耗时 | 属于 `cold_plan_ms` |
| `select_ms` | planner | CostModel 比较与选择 | 属于 `cold_plan_ms` |
| `planning_cold_ms`（= 既有 `cold_plan_ms`） | planner | 3 候选 build + verify + select | — |
| `cache_hit_ms`（= 既有 `cache_hit_median_ms`） | planner | 同输入重复查询 | — |
| `load_ms` | planner（`--plan-json`） | 解析 + 指纹重算 + verify | — |
| `lowering_ms` | adapter | `plan_batches` + `lower_openfold_scenario` | 计时外（prepare） |
| `graph_construct_ms` | adapter | Python `GraphBuilder.build_and_reset` | 计时外（prepare）；direct 路径同样测量 |
| `graph_build_ms` | adapter | `Session(...)` + `add_graph`，**沿用 legacy 语义**（§1.3） | 计时外（prepare） |
| `input_h2d_ms` | adapter | `host_tensor_fast` 把输入/权重搬到设备 | 计时外；legacy 未报告 |
| `exec_cold_ms`（= legacy `cold_ms`） | adapter | 图构建后**首次** `run_graph_with_stream_async + synchronize`，不含 H2D | 单列 |
| `steady_median_ms` / `steady_min_ms` | adapter | `--warmup` 之后 `--iters` 次 `run + synchronize` 的中位数/最小值 | **唯一的稳态计时** |
| `host_submit_ms_median` / `sync_wait_ms_median` | adapter | 把每次 steady 迭代拆成提交与同步等待（`ge_backend_adapter.py:319-328` 的做法） | 稳态的组成部分 |
| `d2h_ms` | adapter | `to_host()` 输出回读 | 计时外 |
| `validation_ms` / `validation_max_err`（= `max_abs_err`） | adapter | 与 OpenFold CPU 参考比较 | 计时外 |
| `plan_plus_steady_ms` | adapter | `planner.cold_plan_ms + steady_median_ms_sum`（既有键，保留） | 派生 |

### 5.2 与 docmd 性能协议的关系

- `website/docs/zh/scenarios/ai4s-openfold.md:150-152` 的 Steady/Cold 口径不变：steady 仅含图执行 + sync；权重/输入准备、graph build、D2H、validation 在计时外。新 adapter 完全遵循，只是把这些「计时外」步骤**各自单列**而不是丢弃。
- `website/docs/zh/reference/support-matrix.md:39-47`（§3 基准协议）要求 `plan_ms_total`、`sync_wait_ms`、`d2h_ms`、`e2e_ms` 分开报告，缓存口径 `plan_cache_*` 不混入规划时间。映射：`plan_ms_total` ← `planning_cold_ms`（cold）或 `cache_hit_ms`（hit）；`sync_wait_ms` ← `sync_wait_ms_median`；`d2h_ms` ← `d2h_ms`；`e2e_ms` ← `steady_median_ms`（沿用 legacy `e2e_ms_sum` 键名以兼容）。`launch_ms_total` 在 GE 静态图下对应 `host_submit_ms_median`，文档需说明「静态图 submit ≠ 动态规划成本」（`methodology.md:75` 已有此原则）。
- `methodology.md:34-37` 的 `plan_cache_lookup_ms` 对应 `cache_hit_ms`。

### 5.3 迁移方式

- legacy 键名全部保留，新键只增不改；`graph_build_ms` 的语义（Session + add_graph）在 docmd 中明确写出，避免读者误以为包含 GraphBuilder 时间。
- KGE lowering 的净开销定义为 `(lowering_ms + graph_construct_ms)_lowered − graph_construct_ms_direct`，由矩阵驱动脚本在同输入下计算并单列；这是「同策略下 KGE+GE 比 GE direct 多付多少 host 时间」的诚实度量。
- `--warmup`：legacy 默认 0 保持历史数字可复现；2×2 表格统一用 `--warmup 2 --iters 5`。

### 5.4 为 OF-E2E（W1 第 5 项）预留的字段

本任务**不**实现同进程 sequence runner，但 schema 已能承载：每请求 `request_idx / cache_hit / plan_ms / load_ms / h2d_ms / exec_cold_ms / steady_median_ms / strategy / content_fingerprint`；`planner --sequence --dump-plan-dir` 提供逐请求 plan 文件；`requests[]` 与 `group_details[].lengths/instance_ids` 提供输入切片信息。新增的只允许是加法字段（如 `sequence_idx`、`same_process: true`）。

范围边界：OF-E2E 需要同一进程内复用 `Session`/graph 并处理真实请求 cold/H2D，涉及 stream/内存生命周期，不在 T1–T6 内。

---

## 6. 测试与对抗验收方案

仓库没有 CMake/CTest/pytest（`find` 无 `CMakeLists.txt`/`pytest.ini`/`conftest.py`/`pyproject.toml`）；C++ 测试是独立 main，按 `website/docs/zh/reference/cli.md:109-117` 与 `README.md:84-86` 的手工 g++ 方式运行；Python 只有脚本式 `scripts/test_onerec_kge_ext.py`。以下方案完全遵循这一现状，不引入构建系统或第三方依赖。

### 6.1 Host 层 C++

**新增 `cpp/kge/core/tests/test_scenario_plan_json.cpp`**（T1）

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/kge/core/tests/test_scenario_plan_json.cpp -o /tmp/kge-test-plan-json && /tmp/kge-test-plan-json
```

（ai4s 头在 `-Wextra` 下有未使用参数告警，故与 `README.md:84-86` 一致不加 `-Wall -Wextra -Werror`。）

用例：

| # | 用例 | 断言 |
|---|---|---|
| J1 | 四个模板各构建 `individual/grouped/padded` plan（经 `build_openfold_strategy_plan`）→ 序列化 → 反序列化 | 往返后 `instances/primitives/groups` 逐字段相等；`scenario_fingerprint` 相等；`content_fingerprint` 相等 |
| J2 | 同一输入重复构建 | 两次序列化文本逐字节相同（确定性：map 有序、无指针地址） |
| J3 | 单实例 builder 的 plan：`build_openfold_triangle_attention_scenario(1,4,59,4,16)`、`build_evoformer_small_stack_scenario(1,59,16,8)` 序列化到 `/tmp/kge_oracle_attn.json`、`/tmp/kge_oracle_evo.json` | 文件可被 §6.2 的 Python 测试读取，其 primitive `shape` 作为形状推导 oracle |
| J4 | 篡改后加载：缺字段、错版本（0/2）、未知 op 名、deps 越界、重复 id、环、group 引用未知 primitive、`content_fingerprint` 不符、`verify.ok` 与实际不符 | 每种都抛 `std::invalid_argument`，消息含字段路径 |
| J5 | 篡改探测：对 J1 文本的 attrs / role / strategy / padding_equivalent / module_params 任一处改动 | 重算 `content_fingerprint` 必须不同（对照 F2：`legacy_scenario` 不变） |
| J6 | 规范文本一致性：对含 `"`、`\`、中文、控制字符的 attrs 序列化 | 输出为合法 JSON（由 Python 测试用 `json.loads` 复核），非 ASCII 为 `\uXXXX` |
| J7 | primitive 计数：Pair 4 / Triangle 18 / Attention 28 / Evo 21；padded `[59,48]` attention 为 56 primitives / 28 groups | 与附录 B.1 一致 |
| J8 | 跨语言指纹：把 J1 文件与 C++ 算出的 `content` 写入 `/tmp/kge_plan_fp.txt` | §6.2 Python 重算相等 |

**新增 `cpp/adapters/ai4s/test_openfold_kge_planner.cpp`**（T1；planner 的首个单测）

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/test_openfold_kge_planner.cpp -o /tmp/kge-test-of-planner && /tmp/kge-test-of-planner
```

用例：四模块 × 三策略的 `groups/primitives` 等于附录 B.1 的数值（如 attention `[59,59,48,48,32,32]` padded 168/28、grouped 168/56）；`select` 的自动选择与 B.1 一致（fixture → padded，varied → grouped）；第二次 `select` 返回 `cache_hit=true` 且 `plan` 指针非空；`estimate_openfold_strategy_ms` 对 `individual` 随实例数线性、对未知策略抛异常；`--strategy` 强制路径 `forced=true`；**Pair/Triangle 的 plan 在 T0 后 verify 通过**。

### 6.2 Host 层 Python

**新增 `scripts/test_openfold_ge_lowering.py`**（T2；纯 Python，无 torch/CANN 依赖）

```bash
# 先有 planner 二进制（编到 /tmp，避免污染 worktree）
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli
```

独立 main，`assert` + 末行 `PASS ...`，失败 exit 1；`--planner` 不存在时打印上述编译命令并 exit 2（不静默跳过）。运行时用 planner 为四模块 × 三策略 × 若干长度向量生成 plan JSON（`--strategy s --dump-plan-json`），再对每份 plan 做：

| # | 用例 |
|---|---|
| P1 | `load_scenario_plan` 通过；`fnv1a64_text(canonical core)` 等于文件 `content`（J8 交叉） |
| P2 | `plan_batches` 推导的策略与 plan.strategy 一致；批次数 = `len(groups)/L`（L 为模板 primitive 数） |
| P3 | `lower_openfold_scenario` 对四模板全部成功；每批次 `ops` 数 = L；`unsupported` 为空 |
| P4 | 形状：attention/evo 用 J3 oracle 的 primitive `shape` 逐 role 比对；pair/triangle 用手写期望（`lin1→[B,N,N,Ch]`、`combine_matmul→[B,Ch,N,N]` 等） |
| P5 | 依赖：`ops` 拓扑序合法（每个 op 的输入已定义）；`res1` 第二操作数解析为 `pair_tensor`；`ln0` 解析为 `pair_tensor` |
| P6 | 策略映射：`[59,59,48,48,32,32]` padded → 1 批 B=6 N=59 lengths 完整；grouped → 3 批；individual → 6 批；`[59]` 三策略均 1 批；`[59,48]` grouped → 2 批（退化）、`strategy_degenerate=true`；`[59,48]` padded → 1 批 N=59、`lengths=[59,48]` |
| P7 | `run_planner` 用假 planner（shell 脚本：非零退出 / 末行非 JSON / 缺 `strategy` 键）→ `RuntimeError` |
| P8 | AST 独立性：`ge_openfold_scenario_adapter.py` 不含 `build_graph` 名、不 import legacy adapter；legacy adapter 不 import `kge_ge_lowering`（T3/T4 后生效，T2 阶段对尚不存在的文件跳过并打印 `SKIP(T3)`，**但 exit 码仍为 0 且输出行可被 grep**） |

**新增 `scripts/test_openfold_ge_build.py`**（T3；需要 CANN `ge` 可 import，本机已验证可行；不需要设备）

```bash
python3 scripts/test_openfold_ge_build.py --planner /tmp/openfold_kge_planner_cli
```

| # | 用例 |
|---|---|
| G1 | 对四模块 × `(B,N) ∈ {(1,59),(2,59),(6,59)}`：由 plan 构造 lowered graph，`graph.get_all_nodes()` 的计算节点类型多重集等于 legacy direct `build_graph` 的多重集（排除 `Data/Const/NetOutput`；**排除 `Reshape/Permute`**，其数量差只打印不断言，见 §3.3）。参考多重集（附录 B.4）：attention `LayerNorm×1, MatMulV2×6, BatchMatMulV2×2, Add×2, SoftmaxV2×1, Sigmoid×1, Mul×1, BroadcastTo×2`；evo、pair、triangle 同法记录 |
| G2 | lowered 图的输入名集合 = 描述符 `graph_inputs` 名集合（顺序一致） |
| G3 | 不创建 `Session`；若 `import ge` 失败 → 打印原因并 exit 2（不静默） |

### 6.3 cursor 对抗测试用例清单

| # | 类别 | 构造 | 期望 |
|---|---|---|---|
| A1 | JSON 缺字段 | 删除 `primitives[3].role` / `instances` / `verify` | `PlanJsonError`，消息含路径 |
| A2 | 错版本 | `schema_version: 0 / 2 / "1"` | `PlanJsonError` |
| A3 | 指纹篡改 | 改 `strategy`、`attrs.axis`、`padding_equivalent`、`module_params.heads`、`timing_ms` | 前四者指纹不一致 → 拒绝；`timing_ms` 在核心外 → 允许 |
| A4 | verified 篡改 | `progressive_plan_verified: 0` 或 `verify.ok: false` | 拒绝（对齐 `ge_kv_adapter.py:47-48`） |
| A5 | 重复 / 环形依赖 | `deps` 重复；构造 0→1→0 | `PlanStructureError` |
| A6 | 未知 OpKind | `op: "ScatterAdd"` / `"Foo"` | `LoweringUnsupportedError` |
| A7 | `Elementwise` 语义缺失 | 删除 `attrs.fn` | `LoweringUnsupportedError` |
| A8 | 策略参数互斥 | `--auto --manual-strategy grouped_by_length`；三者都不给；`--plan-json` 与 `--auto` 并存 | exit 2，stderr 指明冲突 |
| A9 | planner 缺失 / 输出损坏 | `--planner /nonexistent`；假脚本输出空 / 多行垃圾 / 末行非 JSON / returncode 1 | `RuntimeError`，含 stderr 尾部 |
| A10 | group 映射歧义 | 手工 JSON：layer 0 的 group 合并实例 {1,2}，layer 1 的 group 合并 {1,3} | `LoweringGroupError` |
| A11 | 策略与结构不符 | `strategy: "padded"` 但 `padding_equivalent: false`；`"individual"` 但存在 B=2 的批 | `LoweringGroupError` |
| A12 | 策略名映射 | `--manual-strategy grouped`（planner 名） | `argparse` choices 拒绝（只接受显示名） |
| A13 | mask 边界 | `N=1`、`N=8`、`N=59`（非 8 的倍数、奇数）、`[59,8]`（padding 比 7×）、`[8,8,8]` | host：描述符形状正确；真机：validation 通过或**记录为边界**，不得静默 |
| A14 | 数值容差 | 见 §6.4 | — |
| A15 | 文档命令可复制性 | 干净 worktree 按 docmd 命令执行：fixture 路径、`CANN=` 覆盖、planner 二进制路径、`git status` 无新二进制 | F7/F10 修复后全部通过 |
| A16 | 文件被截断 / 非 UTF-8 | 半截 JSON、`\xff` 字节 | `PlanJsonError`，不崩溃 |
| A17 | 指纹算法漂移 | C++ 与 Python 对同一核心文本的 FNV 结果不等（J8/P1） | 测试失败（防止两实现各自改动） |

### 6.4 设备层（真卡 Ascend910_9362）

现网报告环境为 CANN 9.2.0（`support-matrix.md:52`）；本机为 9.3.0 且无设备。设备验收必须记录 `CANN` 版本与 `npu-smi info`，9.2 与 9.3 的结果不可混表。

```bash
# 0) 环境（真机）
export CANN=/home/developer/Ascend/cann-9.3.0     # 或 cann-9.2.0；构建脚本默认值 9.2.0 在本机不存在
export OF=/mnt/workspace/.ai4s_deps
export FX=/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl

# 1) Host 侧全部测试（无需设备）
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s cpp/kge/core/tests/test_scenario_plan_json.cpp -o /tmp/kge-test-plan-json && /tmp/kge-test-plan-json
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s cpp/adapters/ai4s/test_openfold_kge_planner.cpp -o /tmp/kge-test-of-planner && /tmp/kge-test-of-planner
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_build.py      --planner /tmp/openfold_kge_planner_cli

# 2) ACLNN runner（回归：T0 模板属性改动不得改变 ACLNN 数值）
CANN=$CANN bash cpp/adapters/ai4s/build_openfold_attention_real.sh
CANN=$CANN bash cpp/adapters/ai4s/build_evoformer_small.sh
CANN=$CANN bash cpp/adapters/ai4s/build_openfold.sh
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py --openfold-source $OF --fixture $FX --warmup 3 --iters 10
python3 scripts/bench_ai4s_openfold_evoformer_small_aclnn.py  --openfold-source $OF --fixture $FX --warmup 3 --iters 10
python3 scripts/bench_ai4s_openfold_multi_aclnn.py --openfold-source $OF --fixture $FX --runner cpp/adapters/ai4s/kge_openfold_runner --module pair
python3 scripts/bench_ai4s_openfold_multi_aclnn.py --openfold-source $OF --fixture $FX --runner cpp/adapters/ai4s/kge_openfold_runner --module triangle

# 3) 严格 2×2（GE）：矩阵驱动一次跑完 direct 与 lowered
python3 scripts/bench_ai4s_openfold_ge_2x2.py --openfold-source $OF --fixture $FX \
  --planner /tmp/openfold_kge_planner_cli --warmup 2 --iters 5 --out-json /tmp/of_ge_2x2.json

# 4) e2e 表（T5 之后：改用 run_planner + lowered adapter + 单 planner 导出 plan）
python3 scripts/bench_ai4s_openfold_kge_bound_e2e.py --openfold-source $OF --fixture $FX \
  --planner /tmp/openfold_kge_planner_cli --backends ge,aclnn --warmup 2 --iters 5
```

通过标准：

| 项 | 标准 |
|---|---|
| 数值（对 OpenFold CPU 参考） | 沿用各脚本现有阈值 `max_abs_err <= 0.05`（`ge_openfold_attention_adapter.py:161` 等三处）。docmd 报告的是**观测值**（attention `5.07e-7`、evo `3.81e-6`、pair/triangle ≈`1e-6`；ACLNN `1.49e-8 / 3.81e-6 / ≤1e-8`），`0.05` 只是脚本内的宽松 fail 线。2×2 表继续报告观测值，不把 `0.05` 当作精度声明 |
| 数值（同后端 differential，新增） | 同输入、同策略下 direct 与 lowered 的输出 `max_abs_err` ≤ `1e-5`（同为 FP32、同算子集；**待真机**确认，若 GE 编译器重排导致差异则记录实际值并说明）。differential 由矩阵驱动脚本把 direct 的 `--out-npz` 与 lowered 的 `--out-npz` 比较（新 adapter 与 legacy 都新增 `--out-npz`，输出按实例切片保存） |
| 结构 | 每策略 direct 与 lowered 的 `groups` 数、每组 `B/N` 一致；lowered 的 `plan.gate` 四项全为 1/ok |
| 标签 | direct 行 `path=ge_direct_baseline, progressive_plan_verified=0`；lowered 行 `path=kge_ge_lowered, progressive_plan_verified=1` |
| 回归 | T0 后 ACLNN 三组 `max_err` 与 docmd `:175-177, 202-204, 156, 167` 同量级；attention/evo planner 摘要与 B.1 一致 |
| A13 边界 | `N=1`、`[59,8]` 等要么 validation 通过，要么在报告中作为「边界/负结果」记录，不得省略 |

camodel 仿真是**否**可作为功能预检：本容器 `torch.npu.device_count()==0`，`Session.run` 需要设备，任务背景已说明 camodel 下 ACLNN 整栈不可用；GE 是否可用未验证，本文不执行。若后续在 camodel 上尝试，接受标准是：能完成 `Session.add_graph + run` 且对 OpenFold 参考的 `max_err` 与真机同量级——只可作为「功能跑通」的证据，**不得**用于任何时延数字。

---

## 7. 实施拆分（给 dsh 的任务 DAG）

```text
T0 模板/planner 阻断修复 ──┬──> T1 ScenarioPlan JSON + CLI + C++ 测试 ──> T2 Python lowering + 纯 host 测试 ──> T3 KGE+GE lowered adapter + 门禁 + GE build 测试 ──┐
                          └──> T4 GE direct baseline 对齐（legacy adapters） ────────────────────────────────────────────────────────────────────────┴──> T5 矩阵驱动 + 指标 schema 收敛 + e2e 脚本 ──> T6 中英 docmd / roadmap / support-matrix / 报告
```

并行性：T1 ∥ T4（T4 的 pair/triangle 部分依赖 T0；attention/evo 部分只依赖 T0 的 F4 无关项，可先行）；T2 ∥ T4；T3 ∥ T4；T5 必须在 T3 与 T4 之后；T6 最后。

| 任务 | 改动文件 | 前置 | Host 验收 | 设备验收 | 回滚点 |
|---|---|---|---|---|---|
| **T0 模板语义补全 + 回归修复** | `cpp/adapters/ai4s/ai4s_templates.hpp`（§2.11 全部模板项；F1）；`cpp/kge/core/progressive_relation.hpp`（仅追加 `PrimitiveRelation::output` 与 `expand_module_instance` 的一行赋值，F11） | — | 既有 10 个 `cpp/kge/core/tests` 全部通过（含 `test_relation_decision.cpp`、`test_relation_plan.cpp`，确认核心加法字段无副作用）；附录 B.1 的 planner 数值不变；`Pair/Triangle` plan verify 通过（可并入 T1 的测试文件先临时验证） | ACLNN 三组 `max_err` 不变；pair/triangle runner 恢复可用 | 单 PR revert |
| **T1 ScenarioPlan JSON** | 新 `cpp/kge/core/scenario_plan_json.hpp`；`cpp/adapters/ai4s/openfold_kge_planner.hpp`（加法字段、cache 保存 plan、`--strategy`、`c_z/heads/head_dim`）；`openfold_kge_planner_cli.cpp`（新 flag、新输出键）；新 `cpp/kge/core/tests/test_scenario_plan_json.cpp`；新 `cpp/adapters/ai4s/test_openfold_kge_planner.cpp`；`README.md`/`README_EN.md` 快速验证段加两条 g++ 命令 | T0 | §6.1 J1–J8 全过；`/tmp` 编译的 planner 对四模块输出含 `content_fingerprint` | 无（纯 host） | 整个 PR revert；planner 旧 flag 行为不变 |
| **T2 Python lowering** | `scripts/kge_ge_lowering.py`（追加 §3.5 的异常类、常量、`load_scenario_plan`、`fnv1a64_text`、`run_planner`、`plan_batches`、`lower_openfold_scenario`）；新 `scripts/test_openfold_ge_lowering.py` | T1 | §6.2 P1–P8（P8 的 T3/T4 部分跳过） | 无 | 单 PR revert；legacy adapter 未动 |
| **T3 KGE+GE lowered adapter** | 新 `scripts/ge_openfold_scenario_adapter.py`；新 `scripts/test_openfold_ge_build.py`；`scripts/test_openfold_ge_lowering.py` 的 P8 生效 | T2 | G1–G3；AST 独立性检查通过 | `--auto`/`--manual-strategy`/`--plan-json` 三模式 × 四模块 validation 通过；§4.5 输出字段齐全 | 单 PR revert |
| **T4 GE direct baseline 对齐** | `scripts/ge_openfold_adapter.py`、`ge_openfold_attention_adapter.py`、`ge_openfold_evoformer_small_adapter.py`（§4.3 表、§4.6 步骤、`--out-npz`） | T0（pair/triangle） | `python3 -m py_compile` 三文件；`--help` 显示统一 flag；AST 检查 | 三模块 × 三策略 direct 行 validation 通过；`path` 标签正确 | 单 PR revert（`build_graph` 未改，数值不变） |
| **T5 矩阵驱动与指标收敛** | 新 `scripts/bench_ai4s_openfold_ge_2x2.py`；`scripts/bench_ai4s_openfold_kge_bound_e2e.py`（改用 `run_planner` + lowered adapter，去掉 legacy `--auto` 调用） | T3, T4 | 矩阵脚本在无设备时以「dry-run」只做参数/互斥检查并 exit 2 | 生成严格 2×2 表（4 模块 × 3 策略 × 2 路径 + auto 行）；differential ≤ `1e-5` 或记录 | 单 PR revert |
| **T6 文档同步** | §8 全部 | T5 的真机数据 | 链接/命令可复制（A15） | — | 单 PR revert |

每个 PR 的共同约束：不提交二进制（planner 编到 /tmp；`build_*.sh` 产物不 `git add`）；不更新 `website/site`；commit 前在干净 worktree 重跑对应 Host 验收命令。

---

## 8. 文档同步清单

实现完成（T5 真机数据到位）后需要更新的文件与小节：

| 文件 | 位置 | 更新内容 |
|---|---|---|
| `website/docs/zh/scenarios/ai4s-openfold.md` | `:10` | 保持 `tests/test_data/features.pkl` 表述，补一句「本仓库 checkout 位于 `/mnt/workspace/.ai4s_deps`」 |
| 同上 | `:18` | 「KGE+GE：GE ES GraphBuilder adapter（独立 GE 图路径，不是共享 GE lowering/interpreter）」→ 改为两条路径：GE direct baseline（legacy `build_graph`）与 KGE+GE lowered（ScenarioPlan JSON → `lower_openfold_scenario`） |
| 同上 | `:26`、`:95-116` | 代码导读加入「plan JSON 导出 / 门禁 / lowering」一节；§4.5 输出示例 |
| 同上 | `:120-127` 表 | 新增「GE direct / KGE+GE lowered」两行文件映射（`kge_ge_lowering.py`、`ge_openfold_scenario_adapter.py`、`scenario_plan_json.hpp`） |
| 同上 | `:131-146` | 命令改用 `CANN=${CANN:-/home/developer/Ascend/cann-9.3.0}`（或注明 9.2.0）与 `$OF/tests/test_data/features.pkl`（F7）；新增 planner 编译到 /tmp 与 `--dump-plan-json` 示例 |
| 同上 | `:148-152` | 计时口径补 `lowering_ms / graph_construct_ms / graph_build_ms(Session+add_graph) / input_h2d_ms / d2h_ms`；说明 `--warmup` |
| 同上 | `:158-165`、`:181-194`、`:208-221` | 重做为严格 2×2 表：GE direct（三策略）与 KGE+GE lowered（三策略）各列；pair/triangle ACLNN 两列明确标注「同路径（W1 第 4 项补 direct）」 |
| 同上 | `:223-227` | 「关于 individual 与 GE baseline 的口径」改写：GE direct baseline 与 KGE+GE individual 已各有独立路径；删除「不能把同一个数字复制成两行」的告警或改为历史说明 |
| 同上 | `:250`、`:252-265`、`:269-283`、`:285-300` | 复现命令与 `--auto` 调用改为新 adapter；e2e 表注明「单 planner 导出 plan」 |
| 同上 | `:309-314` | 关键文件补三行 |
| `website/docs/en/scenarios/ai4s-openfold.md` | 与 zh 同行号（`:10,18,120-127,131-146,148-152,158-165,181-194,208-221,223-227,250-300,309-314`） | 同步翻译，口径一致 |
| `website/docs/zh/reference/roadmap.md` | `:37` | W1 第 1 项改为「已完成（OF-GE-2x2）：ScenarioPlan JSON、GE 共享 lowering、独立 GE direct、KGE+GE individual」；`:40` 注明 pair/triangle 的 ACLNN direct 仍待补；`:41` 注明 schema 已预留字段 |
| `website/docs/en/reference/roadmap.md` | `:37,40,41` | 同步 |
| `website/docs/zh/reference/support-matrix.md` | `:23`（Backend 契约 / GE 适配行） | 「GE FP32 plan adapter」扩展为含 OpenFold ScenarioPlan→GE lowering；`:39-47` 基准协议补 `lowering_ms / graph_construct_ms / input_h2d_ms` 的定义；`:52` 硬件行区分 9.2.0（历史数据）与 9.3.0（如真机重测） |
| `website/docs/en/reference/support-matrix.md` | §1 表末行、§3、§4 | 同步 |
| `website/docs/zh/reference/cli.md` | `:109-117`「Host 规划单元测试」 | 追加 §6.1 的两条 g++ 命令与 §6.2 的两条 python 命令 |
| `README.md` / `README_EN.md` | `:84-90`（快速验证） | 追加 JSON/lowering 测试命令；`:19-43` 进展段一句「GE 严格 2×2 已补齐」 |
| `website/docs/{zh,en}/scenarios/index.md` | `:14`、`:28` | OpenFold 行说明更新为「ACLNN/GE 严格 2×2」 |
| `reports/` | 新报告（建议 `reports/openfold_ge_2x2_validation.md` + `reports/en/` 对应英文版） | 仅在 T5 真机数据存在时创建；结构沿用 `backend_contract_validation.md` 的「命令 → 原始 JSON 摘要 → 表格 → 边界」风格；明确写出 CANN 版本、设备、A13 边界结果与 differential 值；**无设备数据时不创建** |
| `reports/backend_contract_validation.md` | `:354`（F9） | 可选：修正 `IncrementalGroupCache` 的文件引用为 `relation_rewrite.hpp`；并在文末追加一节记录 F1 回归与修复 |

---

## 9. 风险、非目标与待决策点

### 9.1 风险

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | GE ES 对 `LayerNorm`/`SoftmaxV2`/5D `BatchMatMulV2` 的属性支持 | direct 已在真机验证同一算子集（legacy adapter），风险集中在 lowered 子图与 direct 的细微差异（如 `Mul:gate` 的 Reshape 插入） | §6.2 G1 多重集比对 + §6.4 同后端 differential；任何差异记录而非掩盖 |
| R2 | CANN 9.2.0（现网报告）vs 9.3.0（本机） | 结果不可混表；9.3 上的 GE 行为可能不同 | 每张表标注 CANN 版本；T5 在同一台机器一次跑完 direct 与 lowered |
| R3 | 本容器无设备，设备验收只能排期 | T3–T6 的真机部分阻塞 | 把全部可 host 验证的部分（T0–T3 的 host 测试、构图等价）先合入；真机验收作为独立 checklist（§6.4） |
| R4 | T0 修改模板可能影响未读到的消费者 | ACLNN 数值变化 | 已核实 attrs 只被 Transpose handler 读取；非破坏性证明清单（§2.11）；T0 独立 PR 便于 revert |
| R5 | JSON 解析器/规范文本在 C++ 与 Python 间出现字节级差异（转义、排序） | 指纹不一致 → 门禁误拒 | J6/J8/P1/A17 三重交叉测试；规范文本只含 int/string/bool |
| R6 | `N=1` 等边界在 GE 上可能不支持（BMM 最小维度、softmax 单键） | padded/grouped 边界失败 | A13 作为显式边界用例；失败则记录为边界，不掩盖 |
| R7 | legacy adapter 移除 `--auto` 影响其他调用方 | 脚本断裂 | T5 同步修改 e2e 脚本；grep 确认仓库内无其它调用（当前仅 `bench_ai4s_openfold_kge_bound_e2e.py:41-44`） |
| R8 | 同进程 sequence（OF-E2E）与跨进程 cache（W1 第 3 项）复用本 schema 时提出不兼容需求 | schema 升级 | §2.6 只允许加法；`requests[]`、`timing_ms`、`source` 已为两者预留 |

### 9.2 非目标

- 不实现 ScenarioPlan → GE 的 *interpreter*（逐 primitive 下发、类似 ACLNN `PrimitiveInterpreter` 的运行时）；本设计是 **静态 lowering**：一个批次一张 GE 图。interpreter 形态留待有动态 shape 需求时评估。
- 不改 ACLNN handlers/runner（F3/F8 只记录）；不补 ACLNN pair/triangle direct baseline（W1 第 4 项）。
- 不合并三个 legacy adapter、不重构其数据准备；不改 `scenario_fingerprint` 语义。
- 不实现跨进程 plan/graph cache、同进程 sequence runner、图内 mask bias 计算。
- 不支持多模板混合 plan（v1 单模板）、不新增 OpKind、不覆盖 GNO GE。
- 不在任何无设备数据的情况下更新性能表。

### 9.3 待决策点（供协调者 / 用户拍板）

| # | 决策点 | 推荐 | 理由 | 备选 |
|---|---|---|---|---|
| D1 | JSON 序列化落点 | **新建 `cpp/kge/core/scenario_plan_json.hpp`** | 不经 `progressive_adapter.hpp:8` 引入 Qwen 模板；职责单一；测试 include 最少 | 扩展 `progressive_adapter.hpp` |
| D2 | `deps`/`groups[].primitives` 编码 | **0 基数组索引**（同时保留 `id`） | Python 免解 `(id>>16)`；往返无损；与「depends-on 索引」的任务表述一致 | 原始 uint64 id |
| D3 | 完整性门禁的哈希 | **保留 `legacy_scenario` + 新增 `content_fingerprint`（FNV-1a 64 over canonical JSON）** | F2 证明旧指纹有盲区；改旧指纹会波及 MoE/KV/Beam；FNV 有仓库先例、两语言零依赖可比 | SHA-256（C++ 需 ~100 行实现）；扩展 `scenario_fingerprint`（破坏性） |
| D4 | 模板欠刻画信息的归属 | **S2：补模板 attrs/inputs（T0，ACLNN 不可见）** | JSON 自描述；lowering 完全场景无关；消除 C++ handler 与 Python 表的双处漂移；已核实对 ACLNN 无影响 | S1：Python `ROLE_SEMANTICS` 表（零模板改动，但 JSON 不自描述） |
| D5 | T0 是否独立 PR | **独立（T0）并先行合入 main** | F1 是 HEAD 上的回归，影响 planner 与 pair/triangle ACLNN runner，与设计其余部分无关，便于 cherry-pick/revert | 并入 T1 |
| D6 | legacy adapter 的 `--auto/--planner` | **移除**（T4） | 保留会让「planner 选策略 + Python 硬编码分组」的旧路径继续产出 `kge_bound:1` 数字，同路径重复无法根除；仓库内唯一调用方在 T5 同步修改 | 保留一个版本并打 `ge_legacy_auto_adapter` 标签 |
| D7 | lowering 代码落点 | **描述符放 `kge_ge_lowering.py`，构图放新 adapter** | 与 `ge_backend_adapter.py`/`ge_kv_adapter.py` 分层一致；纯 host 单测不需要 CANN | 全部放新 adapter |
| D8 | lowered 图的 `Reshape` 与 direct 不同（`Mul:gate`） | **接受，G1 只断言非视图算子多重集** | 语义等价；GE 编译期折叠视图；真机 differential 兜底 | 在模板里为 `gate` 增加 `Reshape` primitive（改变 primitive 数，牵动 ACLNN） |
| D9 | legacy `--warmup` 默认值 | **0** | 历史数字（`iters=5`，cold 后直接计）可复现；2×2 表由矩阵驱动统一传 `--warmup 2` | 默认 2（历史数字不可比） |
| D10 | runner 是否加 `--dump-plan` | **本任务不加** | host 测试可产出 oracle；runner 改动只能真机验证；归 W1 第 4 项 | T1 顺带加 |
| D11 | JSON 是否即跨进程 cache 格式（W1 第 3 项） | **设计上兼容、本任务不实现 cache** | schema 已含 `schema_version/content_fingerprint/source`；cache 目录、`.air` 复用、失效策略单独设计 | T3 顺带实现 `--artifact-cache-dir` |
| D12 | 同后端 differential 阈值 | **`1e-5`（待真机确认）** | 同 FP32 同算子集，预期接近逐位一致；留出编译器重排余量 | 逐位一致（过严） |
| D13 | mask 乘法约定放模板 `inputs`（D4 的一部分）还是 `attrs.mask` | **`inputs` 追加 `"mask"`** | 复用「操作数 i = deps[i] 或模板输入 inputs[i]」的通用规则，与 `res1` 残差同法 | `attrs.mask="after"` |
| D14 | `graph_build_ms` 语义 | **沿用 legacy（Session + add_graph），新增 `graph_construct_ms`** | docmd 历史数字可比；不改既有键含义 | 改为包含 GraphBuilder（历史数字失义） |
| D15 | pair/triangle ACLNN direct baseline 缺失 | **移出 OF-GE-2x2，归 W1 第 4 项** | 本任务边界是 GE；但 T0 顺带修复其阻断性回归 | 并入 T4 |
| D16 | 输出名归属 | **T0 给 `PrimitiveRelation` 追加 `output` 字段（加法）** | plan 自描述值的名字；lowering 可校验生产者/消费者命名一致；全仓无位置化初始化，风险极低；不进旧指纹 | JSON 不带 `output`，lowering 从消费者 `inputs` 反推（脆弱） |
| D17 | grouped 退化为 individual（长度两两不同） | **允许，标记 `strategy_degenerate`** | 结构上确为 individual；拒绝会让 `[59,48]` 这类合法输入无法走 grouped | planner 在退化时直接返回 individual（改变 planner 语义） |

---

## 附录 A 已读关键文件

**C++ 核心**：`cpp/kge/core/relation_plan.hpp`、`progressive_relation.hpp`、`progressive_adapter.hpp`、`progressive_executor.hpp`、`progressive_handler_registry.hpp`、`module_template_registry.hpp`、`relation_rewrite.hpp:30-80`、`plan_cache.hpp:1-60`、`execution_schedule.hpp:195-226`、`backend.hpp:395-472`。

**C++ ai4s adapter**：`ai4s_templates.hpp`、`openfold_attention_plan.hpp`、`openfold_kge_planner.hpp`、`openfold_kge_planner_cli.cpp`、`openfold_planner.hpp:1-40`、`openfold_handlers.hpp`、`openfold_triangle_attention_real_handlers.hpp`、`openfold_triangle_attention_direct.hpp`、`openfold_attention_matmul_handlers.hpp`、`openfold_attention_shape_handlers.hpp:16-20`、`openfold_evoformer_small_handlers.hpp`、`openfold_evoformer_small_direct.hpp:1-12`、`kge_openfold_attention_real_runner.cpp`、`kge_evoformer_small_runner.cpp`、`kge_openfold_runner.cpp`、`build_openfold_kge_planner.sh`、`build_openfold_attention_real.sh`、`build_evoformer_small.sh`、`build_openfold.sh`、`build_triangle_attention.sh`、`cpp/kge/backends/aclnn/aclnn_primitive_backend.hpp`（grep）。

**C++ 测试**：`test_attention_template_interpreter.cpp`、`test_rewrite_schedule.cpp`、`test_primitive_schema_attention.cpp`、`test_backend.cpp:55-75`、`test_progressive_interpreter.cpp:1-30`；`ls cpp/kge/core/tests/`。

**Python**：`kge_ge_lowering.py`、`ge_backend_adapter.py`、`ge_kv_adapter.py`、`ge_beam_adapter.py`、`ge_host_tensor.py`、`ge_openfold_adapter.py`、`ge_openfold_attention_adapter.py`、`ge_openfold_evoformer_small_adapter.py`、`bench_ai4s_openfold_kge_bound.py`、`bench_ai4s_openfold_kge_bound_e2e.py`、`bench_ai4s_openfold_attention_multi_aclnn.py`、`bench_ai4s_openfold_multi_aclnn.py`、`bench_ai4s_openfold_evoformer_small_multi_aclnn.py`（grep）、`bench_ai4s_openfold_attention_real_aclnn.py`（grep）、`bench_ai4s_openfold_evoformer_small_aclnn.py`（grep）、`test_onerec_kge_ext.py:1-30`。

**文档**：`website/docs/zh/scenarios/ai4s-openfold.md`（全文）、`website/docs/en/scenarios/ai4s-openfold.md`（grep 对照）、`website/docs/{zh,en}/reference/roadmap.md`、`website/docs/{zh,en}/reference/support-matrix.md`、`website/docs/{zh,en}/benchmarks/methodology.md`、`website/docs/zh/reference/cli.md:100-125`、`README.md:78-96`、`README_EN.md`（grep）、`website/docs/{zh,en}/scenarios/index.md`（grep）、`reports/backend_contract_validation.md`（grep：`:354,373-408,666-671,740-837`）、`.github/workflows/docs.yml`、`.gitignore`、`docs/relation_execution.md:1-25`（风格参考）。

**仓库外**：`/mnt/workspace/.ai4s_deps/openfold/model/pair_transition.py`、`triangular_multiplicative_update.py`、`triangular_attention.py`、`primitives.py`（`Linear` 定义）；`ls /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl`。

## 附录 B 主机验证记录（2026-12-30，本容器，CANN 9.3.0，无 NPU）

产物目录 `/tmp/of_ge_2x2_design/`（不在 worktree 内）。

**B.1 planner CLI 编译与运行**（`g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/of_ge_2x2_design/openfold_kge_planner_cli`，无告警；worktree 保持 clean）

| 模块 / 长度 | 结果 |
|---|---|
| OpenFoldTriangleAttention `[59,59,48,48,32,32]` | `padded`，168 primitives / 28 groups，cold 1.352ms，hit 0.00068ms，est `{grouped 31.28, individual 43.73, padded 27.53}` |
| OpenFoldTriangleAttention `[59,59,8,8,8,8]` | `grouped`，168 / 56，cold 1.288ms |
| OpenFoldTriangleAttention `[48,48,32,32]` | `padded`，112 / 28，cold 0.792ms |
| OpenFoldTriangleAttention `[59]` | `individual`（三者 est 相同，取首个），28 / 28 |
| EvoformerSmallStack 三组 | `padded` 126/21、`grouped` 126/42、`padded` 84/21；与 docmd `:237-242` 一致 |
| **PairTransition / TriangleMultiplicativeUpdate（任意长度）** | **`ERROR: openfold strategy plan invalid: layernorm requires normalized_shape attr`，rc=1** |
| `--strategy individual`（evo `[59,59,8,8,8,8]`） | 仍输出 `grouped` → flag 未生效（F5） |
| `--sequence "…;…;…" --epochs 2` | 6 请求 4 次 cache hit，hit 0.00085–0.00148ms |

**B.2 plan probe**（`/tmp/of_ge_2x2_design/probe_plan.cpp`，含 `progressive_adapter.hpp` 的 `scenario_fingerprint`）

- 模板 verify：PairTransition（4 primitives）`verify_ok=0 reason=layernorm requires normalized_shape attr`；TriangleMultiplicativeUpdate（18）同；OpenFoldTriangleAttention（28）`scenario_plan_valid`；EvoformerSmallStack（21）`scenario_plan_valid`。
- `[59,48]` attention：individual 与 grouped 均 56 primitives / 56 groups，**指纹相同** `246724889803814382`；padded 56 / 28，指纹 `15082488105704544115`，两实例 `shape=[1,59,59,16]`、`padding_equivalent=1`；primitive id 65537…65564 / 131073…131100；所有 primitive `shape=[1,59,59,16]`、`reads=[]`、`writes=[实例 write_id]`。
- evo `[59,59]` grouped 与 padded 指纹相同 `7304261193451684414`（21 groups；padded `padding_equivalent=1`）。
- 指纹敏感性（base `246724889803814382`）：改 softmax `axis`、改 role、改 `template_type`、改 primitive `shape`、改 `group_key`、改 `padding_equivalent`、改 transpose `dims` → **全部不变**；改实例 `shape` → `5575806840471108014`；长度顺序 `[48,59]` → `990340057550933008`。
- §2.4 的 28 个 primitive 的 id / role / deps / input_roles / attrs 即来自此 dump。

**B.3 GE ES 可用性**（`/tmp/of_ge_2x2_design/probe_ge.py`）

- `ge` 来自 `/home/developer/Ascend/cann-9.3.0/python/site-packages/ge/__init__.py`；插件 `es_math/es_nn/es_transformer/es_cv/es_hccl` 加载；`import numpy 2.5.5 / torch 2.10.0+cpu / torch_npu 2.10.0.post7 / acl` 均 OK；`torch.npu.device_count()==0`。
- `es_nn` 含 `LayerNorm, SoftmaxV2, BatchMatMul, BatchMatMulV2, BatchMatMulV3, MatMul, MatMulV2, Sigmoid, Relu, ReluV2, Swish, Gelu, GatherV2, LayerNormGrad`；不含 `Silu, Transpose, ConcatV2, ConcatD, Split, Pad, Slice`。
- `es_math` 含 `Permute, Reshape, BroadcastTo, Add, AddV2, Mul, Sub, Div, Adds, Muls, Transpose, ExpandDims, Squeeze, Unsqueeze, Concat, ConcatD, ConcatV2, Slice, StridedSlice, Pad, Fill, Cast, ReduceSum, Select` 等；**不含** `Gather*, Segment*, ScatterAdd*, Where, Sigmoid, Softmax*`。
- `LayerNorm(z,g,b,begin_norm_axis=3,begin_params_axis=3,epsilon=1e-5)` 返回对象有 `.y`；`b.build_and_reset([ln.y])` 在无设备时成功，返回 `Graph`；`Graph` 有 `get_all_nodes / save_to_air / load_from_air / dump_to_file`。

**B.4 legacy direct 图的主机构图**（`/tmp/of_ge_2x2_design/probe_build.py`，import 三个 legacy adapter 并调用其 `build_graph`，不创建 `Session`）

| 图 | 输入数 | 节点总数 | 计算节点（排除 Data/Const/NetOutput） | 计算节点类型序列 |
|---|---|---|---|---|
| attn `(B=1,N=59,C=16,H=4,D=4)` | 14 | 85 | 45 | `LayerNorm R M R Permute R (R M R)×3 R R R Permute×4 R R BatchMatMulV2 R BroadcastTo×2 Add Add SoftmaxV2 R R BatchMatMulV2 R Permute R M R R Sigmoid Mul R M R`（R=Reshape, M=MatMulV2） |
| evo `(1,59,16,8)` | 16 | 65 | 32 | `LayerNorm (R M R)×3 R R R Permute BatchMatMulV2 Add SoftmaxV2 BatchMatMulV2 R R M R Add LayerNorm R M R Relu R M R Add` |
| pair `(typ=0,1,59,16,32)` | 8 | 22 | 9 | `LayerNorm R M R Relu R M R Mul` |
| triangle `(typ=1,1,59,16,8)` | 19 | 70 | 35 | `LayerNorm R M R Sigmoid Mul R M R Mul Permute R M R Sigmoid Mul R M R Mul Permute R R BatchMatMulV2 R Permute LayerNorm R M R R M R Sigmoid Mul` |

attention 多重集：`LayerNorm×1, MatMulV2×6, BatchMatMulV2×2, Add×2, SoftmaxV2×1, Sigmoid×1, Mul×1, BroadcastTo×2, Permute×6, Reshape×23`。这证实 §6.2 G1 的 host 构图等价测试在本机可行，也证实 legacy `graph_build_ms` 不含 `build_graph` 时间（§1.3）。

**B.5 既有核心测试基线**（`g++ -std=c++17 -O2 -pthread -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s cpp/kge/core/tests/test_*.cpp -o /tmp/...`，10 个文件逐一编译运行）

全部 10 个测试在 `bf94c75` 上编译通过、运行 rc=0（`test_attention_template_interpreter` 输出 `TriangleAttention=17 EvoformerSmallStack=21`，`test_module_template_registry` 输出 `PairTransition_primitives=4`，`test_rewrite_schedule` 输出 `rewrite_verified=1 incremental_reused=1 schedule_verified=1`）。这是 T0「非破坏性证明清单」的起点：T0 之后这 10 个必须仍为 rc=0 且 PASS 行文本不变。注意 `cli.md:111-116` 记载的命令不带 `-I`，本次验证使用了显式 include 路径；T6 更新 cli.md 时应给出可直接复制的完整命令。
