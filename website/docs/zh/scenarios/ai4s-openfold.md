---
title: "OpenFold / AlphaFold 真实模块场景"
description: "真实 OpenFold 模块在 Ascend NPU 上的执行、数值校验与同后端性能结果。"
---

# OpenFold / AlphaFold 真实模块场景

## 范围与实现

- 真实源码：`aqlaboratory/openfold`；仓库内概念相对路径的测试输入为 `tests/test_data/features.pkl`（fixture 首个样本为 59 residues）。本文真机命令统一使用环境变量 `OF`：`OF=${OF:-/mnt/workspace/.ai4s_deps}`，规范 fixture 为 `"$OF/tests/test_data/features.pkl"`；在其它机器上把 `OF` 指向本机 OpenFold checkout 即可。
- 已验证模块：
  - `PairTransition`
  - `TriangleMultiplicationOutgoing`（planner/JSON 中模块名为 `TriangleMultiplicativeUpdate`）
  - `TriangleAttention`（planner/JSON 中为 `OpenFoldTriangleAttention`）
  - `EvoformerSmallStack`（简化 pair-attention/MLP stack，21 primitives；不等同于完整 `EvoformerBlock/Stack`）
- 执行路径：
  - **KGE+ACLNN**：`ModuleTemplate` → `ScenarioPlan` → `PrimitiveInterpreter` + handlers → ACLNN；
  - **GE direct baseline（独立直连基线）**：三个 legacy GE adapter（`ge_openfold_adapter.py` 的 pair/triangle、`ge_openfold_attention_adapter.py`、`ge_openfold_evoformer_small_adapter.py`）直接调用各自的 `build_graph`/GraphBuilder 构图；cell JSON 标签 `path=ge_direct_baseline`、`progressive_plan_verified=0`、`kge_bound=0`；
  - **KGE+GE lowered（共享 ScenarioPlan→GE lowering）**：planner 导出的 ScenarioPlan JSON（`--dump-plan-json`）经 `scripts/kge_ge_lowering.py` 的 `load_scenario_plan` / `plan_batches` / `lower_openfold_scenario`  lower 成 GE 描述符，再由 `scripts/ge_openfold_scenario_adapter.py --plan-json/--auto/--manual-strategy` 构图执行；cell JSON 标签 `path=kge_ge_lowered`、`progressive_plan_verified=1`、`kge_bound=1`。
  - 这里的“共享 GE lowering”特指 **OpenFold ScenarioPlan 到 GE 图描述符的 Python 共享 lowering 层**（`kge_ge_lowering.py` + `scenario_plan_json.hpp` 的 JSON schema/指纹），**不是**一个通用的 GE 解释器，也不替代 ACLNN `PrimitiveInterpreter`；direct 与 lowered 是两条独立 GE 代码路径。
  - 所有结果为 FP32，真机 Ascend NPU，CPU reference 校验在计时外。
- 边界：完整 AlphaFold/OpenFold 端到端推理依赖数据库、权重与 JAX/PyTorch 完整环境，不在本场景范围内。T5 严格矩阵只覆盖一组固定 fixture 长度 `59,59,48,48,32,32`，不是任意长度/通用覆盖。

## 代码示例：一个改造模块如何落地

以真实 `OpenFoldTriangleAttention` 为例，ACLNN 解释器链路是：

**模板（adapter）→ ScenarioPlan → HandlerRegistry → PrimitiveInterpreter → ACLNN**。

GE lowered 链路则在 ScenarioPlan 处分流：**ScenarioPlan JSON → Python lowering → GE 描述符 → GE Session/图执行**（见第 5 小节）。

### 1）模板：把模块拆成预定义 primitives

`cpp/adapters/ai4s/ai4s_templates.hpp` 中定义 `OpenFoldTriangleAttention`（28 primitives），每个 primitive 有 `OpKind`、role、依赖、权重绑定和输出：

```cpp
// 摘录：模板 DAG 的关键部分（完整定义见 ai4s_templates.hpp）
} else if (type == "OpenFoldTriangleAttention") {
  t.weight_bindings = {"attention_weights"};
  t.inputs = {"pair_tensor", "mask"};
  t.outputs = {"pair_tensor_out"};
  t.primitives = {
    {OpKind::LayerNorm, "ln",  "", "", {},     {"pair_tensor"}, "x_norm", {{"normalized_shape","C"}}},
    {OpKind::MatMul, "tri", "attention_weights", "", {0}, {"x_norm"}, "tri", {}},
    {OpKind::MatMul, "q",   "attention_weights", "", {0}, {"x_norm"}, "q",   {}},
    {OpKind::MatMul, "k",   "attention_weights", "", {0}, {"x_norm"}, "k",   {}},
    {OpKind::MatMul, "v",   "attention_weights", "", {0}, {"x_norm"}, "v",   {}},
    {OpKind::BatchMatMul, "qk", "", "", {9,11}, {"q_t","k_tt"}, "scores", {}},
    {OpKind::Add, "mask_add", "", "", {12,15}, {"scores","mask_bias"}, "scores_mask", {}},
    {OpKind::Add, "tri_add",  "", "", {16,14}, {"scores_mask","tri_bias_v"}, "scores_bias", {}},
    {OpKind::Softmax, "softmax", "", "", {17}, {"scores_bias"}, "attn", {{"axis","-1"}}},
    // ... v_t / av / out_t / gating / out linear（共 28 个 primitive）
  };
}
```

### 2）计划：展开模板并生成可校验的 ScenarioPlan

`cpp/adapters/ai4s/openfold_attention_plan.hpp` 负责把模板参数化为具体 `B/H/N/D/C` 形状：

```cpp
auto tmpl = ai4s_template("OpenFoldTriangleAttention");
RelationModuleInstance in;
in.template_type = "OpenFoldTriangleAttention";
in.shape = {B, N, N, C};
in.write_ids = {1};

auto prims = expand_module_instance(tmpl, in);
for (auto& p : prims) {
  // 按 role 特化 shape，例如 q_heads -> {B,N,N,H,D}, qk -> {B,N,H,N,N}
}
ScenarioPlan sp;
sp.instances.push_back(in);
for (auto& p : prims) sp.primitives.push_back(std::move(p));
auto vr = verify_scenario_plan(sp);
if (!vr.ok) throw std::invalid_argument("plan invalid: " + vr.reason);
```

### 3）handlers：把 primitive 绑定到真实后端算子

`cpp/adapters/ai4s/openfold_triangle_attention_real_handlers.hpp` 注册 `HandlerRegistry`，例如 LayerNorm、Linear、BatchMatMul 和 bias Add：

```cpp
reg.register_key("LayerNorm:ln", [&c, hold](
    const PrimitiveRelation&, const std::vector<ExecValue>&, ExecContext&) {
  MTensor o = alloc_t(c.e, {c.B, c.N, c.N, c.C});
  c.e.layernorm(c.pair_input.t, c.ln_gamma.t, c.ln_beta.t, c.C, o.t);
  ExecValue v; v.data = hold(std::move(o)); return v;
});

reg_lin("MatMul:q", &c.q_lin, {c.B, c.N, c.N, c.H * c.D});
reg_lin("MatMul:k", &c.k_lin, {c.B, c.N, c.N, c.H * c.D});
reg_lin("MatMul:v", &c.v_lin, {c.B, c.N, c.N, c.H * c.D});

AttentionMatmulContext mc{c.e, 1.0f, c.pool};
bind_attention_matmul_handlers(reg, mc);   // BatchMatMul:qk / av
```

### 4）runner：装配上下文并交给 PrimitiveInterpreter 执行

`cpp/adapters/ai4s/kge_openfold_attention_real_runner.cpp` 只做权重/IO、上下文和 handler 装配，执行交给统一 interpreter：

```cpp
RealTriangleAttentionContext ctx{
  e, zin, lg, lb, &mask_bias, tri, q, k, v, g, o, B, H, N, D, C, pool
};
bind_real_triangle_attention_handlers(reg, ctx);

auto sp = build_openfold_triangle_attention_scenario(B, H, N, D, C);
auto miss = reg.missing_for(sp);
if (!miss.empty()) throw std::runtime_error("missing handler: " + miss[0]);

PrimitiveInterpreter interp;
reg.install(interp);
auto ir = interp.execute(sp);
if (!ir.ok) throw std::runtime_error("interpreter failed: " + ir.error);
chk(aclrtSynchronizeStream(e.st), "sync");
```

同一 runner 还支持 `--direct`，跳过 planner/interpreter，直接调用相同 ACLNN 算子序列作为同后端 direct baseline。注意这是 **ACLNN direct**；GE direct 基线由第 6 小节的 legacy GE adapter 提供。

### 5）ScenarioPlan JSON、指纹与 GE lowering 链路

T1–T5 新增了跨 C++/Python 的正式计划 JSON 与共享 GE lowering：

1. **JSON schema/指纹**：`cpp/kge/core/scenario_plan_json.hpp` 负责 ScenarioPlan 的规范化序列化、反序列化、`content_fingerprint`（FNV-1a 64）重算与 `verify`/`progressive_plan_verified` 门禁；篡改任一字段、版本不符或指纹不一致都会 fail-closed。
2. **planner CLI 导出**：`cpp/adapters/ai4s/openfold_kge_planner_cli.cpp` 的 `--dump-plan-json PATH` 在单次请求模式下把选中的正式计划写成 JSON；planner 模块名用 C++ 模板名（如 `OpenFoldTriangleAttention`、`PairTransition`、`TriangleMultiplicativeUpdate`、`EvoformerSmallStack`），策略名用 `individual`/`grouped`/`padded`（或 `auto`）。
3. **Python lowering**：`scripts/kge_ge_lowering.py` 的 `load_scenario_plan` 校验 schema/指纹/verified，`plan_batches` 推导批次与策略（含 `grouped` 退化、padded 等价检查），`lower_openfold_scenario` 把每个 primitive lower 成 GE 描述符并做形状/语义校验（例如 Linear flatten 带 `validation_semantic=linear_flatten` 标记，防止 reshape 维被悄悄交换）。
4. **lowered adapter 消费**：`scripts/ge_openfold_scenario_adapter.py` 要求 `--auto`、`--manual-strategy`、`--plan-json` 三选一；`--plan-json` 模式会先用 planner 对 JSON 做一次 C++ 复核（`c_reverify`），再 lowering、构图、执行、校验并写出 cell JSON/NPZ。adapter 的 `--module` 用短键 `pair`/`triangle`/`attention`/`evoformer_small`（与 planner CLI 的 C++ 模板名不同）。

先把 planner 编译到 `/tmp`（不污染源码树），再导出一份 plan JSON：

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli

/tmp/openfold_kge_planner_cli \
  --module OpenFoldTriangleAttention \
  --lengths 59,59,48,48,32,32 \
  --strategy padded \
  --dump-plan-json /tmp/openfold_attention_plan.json
```

随后 lowered adapter 可直接消费该 JSON（真机；`--build-only` 可在无设备时只做 host lowering 与 GE 构图、不创建 Session）：

```bash
export OF=${OF:-/mnt/workspace/.ai4s_deps}
python3 scripts/ge_openfold_scenario_adapter.py \
  --module attention \
  --plan-json /tmp/openfold_attention_plan.json \
  --planner /tmp/openfold_kge_planner_cli \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --warmup 2 --iters 5 \
  --out-json /tmp/attention_lowered.json
```

### 6）对应代码地图

| 层次 | TriangleAttention | EvoformerSmallStack |
|---|---|---|
| 模板 | `cpp/adapters/ai4s/ai4s_templates.hpp`（`OpenFoldTriangleAttention`） | `ai4s_templates.hpp`（`EvoformerSmallStack`） |
| ScenarioPlan（C++ 构建） | `openfold_attention_plan.hpp`（`build_openfold_triangle_attention_scenario`） | `openfold_attention_plan.hpp`（`build_evoformer_small_stack_scenario`） |
| ScenarioPlan JSON / 指纹 | `cpp/kge/core/scenario_plan_json.hpp`；`cpp/adapters/ai4s/openfold_kge_planner_cli.cpp`（`--dump-plan-json`） | 同左（planner 覆盖四模块） |
| Python 共享 GE lowering | `scripts/kge_ge_lowering.py`（`load_scenario_plan`/`plan_batches`/`lower_openfold_scenario`/`run_planner`） | 同左 |
| handlers（ACLNN） | `openfold_attention_*_handlers.hpp` | `openfold_evoformer_small_handlers.hpp` |
| ACLNN runner | `kge_openfold_attention_real_runner.cpp` | `kge_evoformer_small_runner.cpp` |
| GE direct baseline adapter | `scripts/ge_openfold_attention_adapter.py`（legacy `build_graph`，标签 `ge_direct_baseline`） | `scripts/ge_openfold_evoformer_small_adapter.py` |
| GE direct pair/triangle | `scripts/ge_openfold_adapter.py --module pair\|triangle` | — |
| GE lowered adapter | `scripts/ge_openfold_scenario_adapter.py`（`--plan-json/--auto/--manual-strategy`，标签 `kge_ge_lowered`） | 同左 |
| 严格 2×2 矩阵驱动 | `scripts/bench_ai4s_openfold_ge_2x2.py`（24 manual + 4 auto） | 同左 |
| 真机验证/性能（ACLNN） | `scripts/bench_ai4s_openfold_attention_real_aclnn.py` | `scripts/bench_ai4s_openfold_evoformer_small_aclnn.py` |

### 7）构建与运行示例

```bash
export OF=${OF:-/mnt/workspace/.ai4s_deps}
export CANN=${CANN:-/home/developer/Ascend/cann-9.3.0}
source "$CANN/set_env.sh"

# 构建 ACLNN runner
bash cpp/adapters/ai4s/build_openfold_attention_real.sh

# 真机验证 + 稳态性能测试
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --warmup 3 --iters 10

# 同后端 ACLNN direct baseline
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --warmup 3 --iters 10 --direct

# GE 严格 2x2（先按第 5 小节把 planner 编到 /tmp）
python3 scripts/bench_ai4s_openfold_ge_2x2.py \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --planner /tmp/openfold_kge_planner_cli \
  --warmup 2 --iters 5 --differential-threshold 1e-5 \
  --cell-timeout-seconds 1800 \
  --out-json /tmp/of_ge_2x2_summary.json
```

矩阵驱动会在 `--out-json` 同级创建 `<stem>_artifacts/`（或用 `--out-dir` 指定），其下分 `json/`（每格完整 cell JSON）、`npz/`（逐实例 NPZ 与 `index.json`）、`logs/`（stdout/stderr）。

## 验证与性能口径

- **Steady（稳态中位数合计）**：同进程 warmup 后多次执行的 `steady_median_ms_sum`/`steady_min_ms_sum`，计时仅包含**图执行 + stream sync**（GE 为 `run_graph_with_stream_async` + `synchronize`）；权重/输入准备、GraphBuilder 构图、Session/`add_graph`、cleanup、H2D/D2H、输出拷贝和 validation 均在计时外。
- **Cold**：fresh process 首次执行时间。ACLNN cold 已拆分 `cold_execute_ms` / `cold_sync_ms`，确认约 500ms 来自首次 ACLNN 算子初始化/加载，不是纯模型计算；multi-protein `cold_ms_sum` 受分组/进程数影响，不能当作模型计算冷启动加速。GE 的 `cold_ms_sum` 是图构建后首次图执行（不含离线构图）。
- **OpenFold GE 新增/单列指标**（T5 schema 只增不改）：
  - `lowering_ms`：Python 侧 `plan_batches` + `lower_openfold_scenario` 的规划/分批/lowering host 耗时（prepare，计时外）；
  - `graph_construct_ms_sum`：Python `GraphBuilder.build_and_reset` 构图/reset 的一次性成本，direct 与 lowered 都测量。**更正说明（O1a/O3）**：T5 lowered 的约 363–397ms 首批次包含惰性 `ge.es` import，**不是纯 GraphBuilder 成本**；O1a 已把 import 单独剥离为 `ge_es_import_ms`（O3 中位数约 360.4ms、范围 355.3–1856.2ms），O3 的 `graph_construct_ms_sum` 为 1.31–24.26ms，direct/lowered 均如此。T5 报告中的旧数字保留为历史观测，但其归因以本条更正为准；
  - `graph_build_ms_sum`：**`Session(...)` 创建 + `add_graph`** 的成本，**不是** GraphBuilder 构造时间；**T5 lowered 窗口可能包含旧 `Session`（含 out/dev/stream）销毁**（T5 lowered individual 约 700.28–720.59ms 的高值主要受此影响），O1a 已将销毁单独剥离为 `session_teardown_ms_sum`（O3 中位数约 427.0ms）。因此 `graph_build_ms_sum` 需与 `graph_construct_ms_sum`、`session_teardown_ms_sum` 分列；
  - `input_h2d_ms_sum` / `d2h_ms_sum`：输入/权重 H2D 与输出回读 D2H 的数据移动耗时，在 steady 计时外；
  - `validation_ms` / `max_abs_err`：与 OpenFold CPU 参考的校验耗时与观测最大误差；adapter 内部宽松 fail 线仍是 `max_abs_err <= 0.05`，**`0.05` 是阈值而非实测精度**；矩阵 differential 门禁是 direct-vs-lowered `1e-5`；
  - `kge_host_extra_ms`：**旧 T5 公式** `(lowering_ms + graph_construct_ms)_lowered − graph_construct_ms_direct`（365–415ms）是在 O1a `disjoint_top_level_v2` 修正前计算的，**不作为归因依据**。O3/O4 起改为 `host_prepare_ms` 顶层互不嵌套窗口之差（KGE：`planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`；direct：`graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`），嵌套诊断字段不重复求和，且 Host prepare 不得与 steady 相加；详见[编排收益实验](openfold-ge-orchestration.md)与[OF-GE-Orch 报告](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)。
- **同后端对比**：ACLNN direct baseline vs KGE+ACLNN；GE **direct（`ge_direct_baseline`）vs KGE+GE lowered（`kge_ge_lowered`）**，二者现在是独立代码路径。跨后端数值仅用于覆盖参考，不直接归因框架收益。
- **复现参数**：严格 2×2 统一 `--warmup 2 --iters 5`、cell 超时 1800s；历史表单蛋白数据多为 `warmup=3, iters=10`，引用时注意口径差异。

## 严格 OF-GE-2x2 矩阵（T5 权威结果，CANN 9.3.0）

本节为当前权威 GE 结果，取代下文所有未标注历史的旧 GE 表。

- 证据 schema：`of_ge_2x2_matrix_v1`；`generated_at_utc=2026-12-31T08:03:21.001638+00:00`；严格矩阵 `ok=true`、`strict_2x2_ok=true`、`case_ok=true`、`differential_ok=true`、`auto_differential_ok=true`，`expected_cells=28`、`passed_cells=28`、`failed_cells=0`。
- 代码版本：commit `2c3032d763c8e37dba46c3368fde4cdebfcac11c`（完整 SHA；summary JSON 本身没有独立 git SHA 字段，身份由发布快照路径、快照内 `RELEASE.txt` 的完整 SHA 以及 worktree/快照脚本哈希一致共同证明）。
- 运行环境：CANN 9.3.0，inner version `V100R001C13B066`（`/home/developer/Ascend/cann-9.3.0`）；设备 `/dev/davinci12`、`/dev/davinci13`，`npu-smi 25.5.5` 显示 Ascend910；Python 3.12.9、numpy 2.5.5、torch 2.10.0+cpu、torch_npu 2.10.0.post7。
- 固定负载：fixture `/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl`（仓库相对路径 `tests/test_data/features.pkl`），lengths `59,59,48,48,32,32`，warmup=2、iters=5、differential 阈值 `1e-5`、cell timeout 1800s。
- 规范源码/证据根：真机运行根为 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/src`，planner 为同级 `releases/2c3032d/openfold_kge_planner_cli`；原始 JSON/NPZ/日志证据在 git 之外的 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean/`（`json/`=28、`npz/`=168、`logs/`=28×2）。
- 摘要哈希：`summary.json`（280660 bytes）sha256 `82efbe473741426de87ec25910157210fb636a24a2279aee0e09f545136da620`；`summary.md`（6597 bytes）sha256 `c68a0701e3c46799758ed18cc574a8301f6550226b875e8ee14016490ab0fcc4`。正式双语验证报告见仓库 `reports/openfold_ge_2x2_validation.md` 与 `reports/en/openfold_ge_2x2_validation.md`。

覆盖结构：4 模块（`pair`、`triangle`、`attention`、`evoformer_small`）× 3 策略（`individual`、`grouped_by_length`、`padded_batch`）× direct/lowered = **24 个手动 cell**，外加 **4 个 lowered auto cell**，合计 **28/28 通过**；28 格 `rc=0`、`validation_ok=1`，无 timeout、无 stdout-JSON fallback。12 个 direct cell JSON 为 `path=ge_direct_baseline`、`progressive_plan_verified=0`、`kge_bound=0`；16 个 lowered cell（12 manual + 4 auto）为 `path=kge_ge_lowered`、`progressive_plan_verified=1`、`kge_bound=1`。注意 summary 顶层 `cells[].path` 只用短标签 `direct`/`lowered`，完整 path 标签在每格 `json/<cell>.json` 内。

### 24 个手动 cell：direct vs lowered

所有行 `rc=0`、`validation_ok=1`；`diff` 为同策略 direct-vs-lowered 的逐实例 NPZ `max_abs_diff`（12 个手动差分组各比较 6 个 NPZ 实例，阈值 `1e-5`，且 group structure 比较全部通过）。计时单位均为 ms，steady/construct 为各 group 合计。

| 模块 | 策略 | direct steady | direct construct | lowered steady | lowered construct | lowering | direct↔lowered diff |
|---|---|---:|---:|---:|---:|---:|---:|
| pair | individual | 0.9714 | 6.5453 | 0.9734 | 380.6191 | 3.525687 | 0.0 |
| pair | grouped_by_length | 0.4837 | 3.4946 | 0.4994 | 396.8711 | 2.810309 | 0.0 |
| pair | padded_batch | 0.1859 | 1.4604 | 0.1808 | 364.5390 | 2.351871 | 0.0 |
| triangle | individual | 1.3936 | 17.3628 | 1.4059 | 380.1174 | 14.993822 | 0.0 |
| triangle | grouped_by_length | 0.7010 | 9.2519 | 0.6768 | 368.4769 | 42.833641 | 0.0 |
| triangle | padded_batch | 0.2621 | 3.2127 | 0.2667 | 363.2909 | 10.061660 | 0.0 |
| attention | individual | 1.9352 | 19.9603 | 1.8791 | 391.1224 | 43.486416 | 0.0 |
| attention | grouped_by_length | 1.1417 | 9.7434 | 1.1172 | 367.2118 | 17.218798 | 0.0 |
| attention | padded_batch | 0.8841 | 3.4854 | 0.8478 | 365.5313 | 12.940172 | 0.0 |
| evoformer_small | individual | 1.4373 | 16.1889 | 1.3853 | 378.1374 | 17.195508 | 0.0 |
| evoformer_small | grouped_by_length | 0.7841 | 8.2487 | 0.7328 | 370.2343 | 12.447652 | 0.0 |
| evoformer_small | padded_batch | 0.3557 | 3.4159 | 0.3461 | 362.5986 | 10.087661 | 0.0 |

### 4 个 lowered auto cell

`--auto` 由 lowered scenario adapter 调用 planner 自动选策略；本轮 4 个模块均选择 `padded_batch`，与 `planner.mapped_strategy` 一致。每个 auto 差分组同样比较 6 个 NPZ 实例（**限定：这是 T5 matrix 驱动在 `2c3032d` 历史快照的口径**——auto 目前不额外做 group structure 比较，见“已知遗留项”M5，该 T5 后续项保留；后续 OF-GE-Orch 驱动的 manual 与 auto differential 均通过 `build_differential_entry()` 做 group-structure 比较；正式 OF-GE-Orch 证据总计 80/80 `structure_ok=true`（60 manual + 20 auto，其中 auto 为 20/20），但那属于 OF-GE-Orch 证据，不得倒灌为 T5 matrix auto 已补结构比较）。

| 模块 | 自动选择策略 | steady | validation | CPU 参考 max error | auto direct↔lowered diff |
|---|---|---:|---:|---:|---:|
| pair | padded_batch | 0.1846 | 1 | 5.085021257400513e-07 | 0.0 |
| triangle | padded_batch | 0.2659 | 1 | 5.047768354415894e-07 | 0.0 |
| attention | padded_batch | 0.8498 | 1 | 5.066394805908203e-07 | 0.0 |
| evoformer_small | padded_batch | 0.3432 | 1 | 3.814697265625e-06 | 0.0 |

### 差分、精度与计时解读

- **direct↔lowered 差分**：12 个手动差分组合计 72 个实例对比、4 个 auto 差分组合计 24 个实例对比，全部 `max_abs_diff=0.0`（FP32、同算子集），阈值 `1e-5`；手动组的 group 数与每组 B/N/instance 结构比较全部通过。
- **对 CPU 参考的观测最大误差**：pair `5.085021257400513e-07`、triangle `5.047768354415894e-07`、attention `5.066394805908203e-07`、evoformer_small `3.814697265625e-06`，均远低于 differential 门禁 `1e-5`，也低于 adapter 内部宽松 fail 线 `0.05`；`0.05` 不是实测精度声明。
- **steady 平价**：同模块同策略下 direct 与 lowered 的 steady 中位数合计一致（差异在测量波动内），说明共享 lowering 没有带来稳态运行时增益或回退。grouped/padded 相对 individual 的 steady 下降（如 pair `0.97→0.48→0.19ms`、attention `1.94→1.14→0.88ms`）是**关系分组/批处理策略本身减少执行组数**带来的策略收益，不是 lowering 运行时收益。
- **一次性 host 成本（更正说明）**：T5 lowered 的 `graph_construct_ms_sum` 约 363–397ms 首批次含惰性 `ge.es` import，**不是纯 GraphBuilder build/reset 成本**；individual 的 `graph_build_ms_sum`（Session+`add_graph`）约 700.28–720.59ms 的 lowered 窗口可能含旧 Session 销毁。二者都是每进程一次性 prepare 成本，**不能解读为 steady-state 性能回退**；O1a 已将 `ge_es_import_ms` 与 `session_teardown_ms_sum` 单列，旧 `kge_host_extra_ms` 在 O1a `disjoint_top_level_v2` 修正前不作为归因依据。`lowering_ms` 约 2.35–43.49ms，`input_h2d_ms_sum`/`d2h_ms_sum` 为数据移动，同样在 steady 之外。
- **范围限制**：真机只覆盖固定 lengths `59,59,48,48,32,32` 与 `warmup=2, iters=5`，不能外推为任意长度/任意 warmup 的通用结论；A13 边界（`N=1`、`[59,8]`、全唯一长度 e2e 等）不在 T5 28 格范围内。

### 编排收益实验（OF-GE-Orch，O3 真机 / O4 文档）

- 新页面：[OpenFold GE 编排收益实验](openfold-ge-orchestration.md)；中英文报告：[reports/openfold_ge_orch_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)、[reports/en/openfold_ge_orch_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md)；设计：[docs/design/of_ge_orchestration_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/docs/design/of_ge_orchestration_benefit.md)。
- 在 CANN 9.3.0（`/dev/davinci4,5`）上完成 4 模块 × 7 变体 × 5 轮 ABBA = 140 cells、80 differentials（480 对 direct↔lowered NPZ 文件 / 3,360 次数组级数值比较，direct-vs-lowered `max_abs_diff=0.0`）。结论：同策略 lowering vs direct 输出等价且 steady 平价；KGE auto 在 20/20 auto cell 选 `padded_batch`、round-median decision regret 接近 0，但 n=5 低置信且不证明稳健加速；grouped/padded 约 2×/6× 物理分组收益同样可由人工 direct 策略获得，**不可归因 KGE 编排**；Host prepare、cold、H2D/D2H、validation 均不得与 steady 相加。
- 口径更正：T5 `graph_construct_ms_sum` 约 363–397ms 含首批次惰性 `ge.es` import，不是纯 GraphBuilder 成本；T5 lowered `graph_build_ms_sum` 窗口可能含旧 Session 销毁；旧 `kge_host_extra_ms`（T5 365–415ms 估算）在 O1a `disjoint_top_level_v2` 修正前不作为归因依据。

## 历史 pre-T5 模块观测（非严格 2×2）

> 本节表格来自 T5 之前的 harness/schema（早期 CANN 9.2.0 现网报告环境与旧 adapter 计时字段），**不是** T5 严格 direct/lowered 2×2；GE 相关旧数字已在下方“历史 pre-T5 GE 观测”中统一加标注，当前权威 GE 结论以上一节 T5 表为准。ACLNN/PyTorch/CPU 表作为历史 ACLNN 证据保留，引用时不得与 T5 CANN 9.3.0 数字混表。

### PairTransition / TriangleMultiplicationOutgoing（历史多后端表）

真实 OpenFold 模块（N=59）、多蛋白 `[59,59,48,48,32,32]`、formal ScenarioPlan + ACLNN batch/mask 执行，全部 validation 通过（max_err≤1e-8）。下表为 T5 前运行时多蛋白对比（FP32，ms/iter，各 group steady 之和），**GE 两列已移至“历史 pre-T5 GE 观测”**：

| 模块 | 策略 | PyTorch/torch_npu baseline | KGE+PyTorch | ACLNN baseline（旧 harness） | KGE+ACLNN |
|---|---|---:|---:|---:|---:|
| PairTransition | individual | 2.116 | 2.116 | 3.797 | 3.797 |
| PairTransition | grouped_by_length | 2.116 | 1.609 | 3.797 | 4.062 |
| PairTransition | padded_batch | 2.116 | **0.873** | 3.797 | **0.711** |
| TriangleMultiplicationOutgoing | individual | 4.326 | 4.326 | 9.950 | 9.950 |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326 | 2.759 | 9.950 | 7.016 |
| TriangleMultiplicationOutgoing | padded_batch | 4.326 | **1.326** | 9.950 | **4.815** |

说明（口径限制）：

- 上表“ACLNN baseline”与“KGE+ACLNN”是旧多蛋白 harness 下的同 runner 族对比；**Pair/Triangle 独立的 ACLNN direct 手动基线在严格矩阵覆盖中仍缺失（待补）**，不能把这两列描述成已完成的独立 ACLNN direct 2×2。
- Pair/Triangle 的 GE 多蛋白 validation max_err≈1e-6（旧观测）；PyTorch/ACLNN/GE 为不同后端实现，性能只按同后端列比较。

### TriangleAttention（历史 ACLNN 证据）

真实 OpenFold `TriangleAttention`（`c_in=16, c_hidden=4, no_heads=4`，28 primitives；模板/HandlerRegistry/ScenarioPlan/ACLNN/GE 完整接入）。单蛋白 `N=59`，FP32，`warmup=3, iters=10`（T5 前）：

| 路径 | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 511.69 | 8.99 | 8.44 | max_err=1.49e-8，ok |
| ACLNN direct baseline | 515.30 | 8.58 | 8.53 | max_err=1.49e-8，ok |

多蛋白 `[59,59,48,48,32,32]`，ACLNN 同后端（FP32，`warmup=2, iters=5`；`cold_ms_sum` 含各 `group` fresh-process 首次 ACLNN 初始化；T5 前）：

| 路径/策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline（individual） | 6 | 43.72ms | 39.95ms | 3074.51ms | 1.49e-8，ok |
| KGE+ACLNN individual | 6 | 45.39ms | 41.73ms | 3076.97ms | 1.49e-8，ok |
| KGE+ACLNN grouped_by_length | 3 | 35.98ms | 35.90ms | 1549.22ms | 1.49e-8，ok |
| KGE+ACLNN padded_batch | 1 | **33.20ms** | **33.11ms** | **537.94ms** | 1.49e-8，ok |

### EvoformerSmallStack（历史 ACLNN 证据）

真实 OpenFold `LayerNorm`/`Linear` primitives 构造的简化 21-primitive pair attention + MLP stack（非完整 EvoformerBlock）。`N=59, B=1, C=16, Ch=8`，FP32，`warmup=3, iters=10`（T5 前）：

| 路径 | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 503.03 | 4.47 | 4.46 | max_err=3.81e-6，ok |
| ACLNN direct baseline | 514.69 | 4.48 | 4.47 | max_err=3.81e-6，ok |

多蛋白 ACLNN 同后端（`warmup=2, iters=5`，T5 前）：

| 路径/策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline（individual） | 6 | 22.36ms | 22.30ms | 3033.14ms | 3.81e-6，ok |
| KGE+ACLNN individual | 6 | 22.41ms | 22.33ms | 3038.05ms | 3.81e-6，ok |
| KGE+ACLNN grouped_by_length | 3 | 17.43ms | 16.48ms | 1514.39ms | 3.81e-6，ok |
| KGE+ACLNN padded_batch | 1 | **9.97ms** | **9.93ms** | **530.68ms** | 3.81e-6，ok |

### 历史 pre-T5 GE 观测（旧 harness/schema，非严格 2×2）

以下数字来自 T5 之前的独立 GE ES GraphBuilder adapter，计时字段与矩阵 schema 与 T5 不同；当时 **GE 尚无从 ScenarioPlan 自动 lowering 的共享路径，也没有独立 GE direct 与 lowered 的双路径差分**，因此这些“GE baseline / KGE+GE”列不能当作严格 2×2 结果，仅作历史趋势留存。当前权威 GE 数据见 T5 一节。

Pair/Triangle 旧 GE 多蛋白列（对应上节历史多后端表；`-` 表示当时无独立 KGE+GE individual 测量）：

| 模块 | 策略 | 旧 GE baseline steady | 旧“KGE+GE” steady |
|---|---|---:|---:|
| PairTransition | individual | 2.502 | - |
| PairTransition | grouped_by_length | 2.502 | 2.319 |
| PairTransition | padded_batch | 2.502 | **0.944** |
| TriangleMultiplicationOutgoing | individual | 2.562 | - |
| TriangleMultiplicationOutgoing | grouped_by_length | 2.562 | 1.860 |
| TriangleMultiplicationOutgoing | padded_batch | 2.562 | **1.099** |

TriangleAttention 旧 GE 多蛋白（`iters=5`；`cold` 为图构建后首次图执行，`graph_build` 单列）：

| 策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | graph build 合计 | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.562ms | 4.678ms | 1897.96ms | 98.15ms | 5.07e-7，ok |
| KGE+GE grouped_by_length | 3 | 2.784ms | 2.399ms | 611.78ms | 9.17ms | 5.07e-7，ok |
| KGE+GE padded_batch | 1 | **0.932ms** | **0.926ms** | **222.76ms** | **2.73ms** | 5.07e-7，ok |

EvoformerSmallStack 旧 GE 多蛋白（`iters=5`）：

| 策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | graph build 合计 | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.553ms | 4.841ms | 2284.11ms | 234.03ms | 3.81e-6，ok |
| KGE+GE grouped_by_length | 3 | 2.785ms | 2.409ms | 528.80ms | 9.61ms | 3.81e-6，ok |
| KGE+GE padded_batch | 1 | **0.930ms** | **0.782ms** | **179.22ms** | **2.73ms** | 3.81e-6，ok |

另有 T5 前单蛋白 GE adapter 观测：TriangleAttention steady 约 `0.97–1.02ms`（max_err=5.07e-7），EvoformerSmallStack steady 约 `0.93ms`（max_err=3.81e-6）；同样属于旧单路径数据。

### 关于 individual 与 GE baseline 的口径

- **ACLNN direct baseline（individual）**：不经过 ScenarioPlan/PrimitiveInterpreter，逐蛋白直接调用 ACLNN op 序列；
- **KGE+ACLNN individual**：同一个逐蛋白 individual 分组，但经过 ScenarioPlan → PrimitiveInterpreter → HandlerRegistry。因为没有发生分组/批处理/融合，它和 direct baseline 接近是预期结果（实测差异约 0.2%–3.8%，属于 interpreter 小开销与测量波动，不是编排收益）；grouped/padded 才是关系策略收益；
- **GE（T5 起）**：独立 **GE direct baseline**（legacy adapter `build_graph`，`ge_direct_baseline`）与 **KGE+GE lowered**（ScenarioPlan JSON → `lower_openfold_scenario` → scenario adapter，`kge_ge_lowered`）已分别存在，并在严格矩阵中逐策略差分通过；T5 之前“GE individual 与所谓 KGE+GE individual 走同一代码路径、不能把同一数字复制成两行”的告警仅作为**历史说明**保留，不再适用于当前双路径。
- **仍待补**：Pair/Triangle 的独立 **ACLNN direct** 手动基线尚未进入严格 2×2 覆盖；旧表中的 “ACLNN baseline” 不能替代该缺口。

## KGE-bound 策略规划时延：自动规划 + 校验 + 缓存

KGE-bound planner（`cpp/adapters/ai4s/openfold_kge_planner.hpp` / `openfold_kge_planner_cli.cpp`）：调用方只传 `module + lengths`，不指定 individual/grouped/padded；planner 基于模板生成三种候选正式 ScenarioPlan，逐项 verify，用 adapter CostModel 选择，并命中进程内 plan cache。同一 CLI 还可用 `--dump-plan-json` 导出选中计划供 GE lowering（见第 5 小节）。

结果（Host CPU planner，`repeat=1000`；cold 为首次构建/校验 3 个候选计划并选择，cache hit 为同输入重复查询中位数；T5 前 Host 数据）：

| 模块 / 输入 | 自动选择 | 候选验证 | primitives / groups | cold plan_ms | cache hit median_ms |
|---|---|---:|---:|---:|---:|
| TriangleAttention fixture `[59,59,48,48,32,32]` | padded | 3/3 verified | 168 / 28 | 1.361 | 0.00067 |
| TriangleAttention changed `[48,48,32,32]` | padded | 3/3 verified | 112 / 28 | 0.798 | 0.00058 |
| TriangleAttention varied `[59,59,8,8,8,8]` | grouped | 3/3 verified | 168 / 56 | 1.291 | 0.00068 |
| EvoformerSmallStack fixture `[59,59,48,48,32,32]` | padded | 3/3 verified | 126 / 21 | 0.994 | 0.00066 |
| EvoformerSmallStack changed `[48,48,32,32]` | padded | 3/3 verified | 84 / 21 | 0.585 | 0.00059 |
| EvoformerSmallStack varied `[59,59,8,8,8,8]` | grouped | 3/3 verified | 126 / 42 | 0.910 | 0.00067 |

说明：

- 这是 **KGE-bound 规划时延**：输入只含模板/长度，策略来自 KGE planner + verifier + CostModel + cache；调用脚本没有 strategy 参数；
- fixture 的 cold plan 约 1.0–1.4ms（相对执行 33ms/10ms 量级）；plan cache 命中约 0.6–0.7µs，摊销后可忽略；
- CostModel 为 adapter 侧校准参数，estimated_ms 是估算而非实测；该实验证明自动规划/缓存开销很小且策略不硬编码，不单独证明所有长度分布上的最优性。

复现（二选一）：

```bash
# 旧基准脚本（封装 build + bench）
bash cpp/adapters/ai4s/build_openfold_kge_planner.sh && \
  python3 scripts/bench_ai4s_openfold_kge_bound.py --repeat 1000

# 或直接用 /tmp 下编译的 planner CLI
/tmp/openfold_kge_planner_cli --module OpenFoldTriangleAttention \
  --lengths 59,59,48,48,32,32 --repeat 1000
```

### 自动规划驱动 ACLNN / GE 执行（只传 lengths）

ACLNN multi runner（`bench_ai4s_openfold_attention_multi_aclnn.py` / `bench_ai4s_openfold_evoformer_small_multi_aclnn.py`）支持 `--auto`：脚本调用 KGE planner 获取策略（脚本不传 strategy），再用该策略自动分组执行。**当前 GE 的 `--auto` 由 lowered `ge_openfold_scenario_adapter.py --auto` 提供**（内部 `run_planner` 导出 plan JSON → lowering → 构图）；三个 legacy GE adapter 是 direct 基线，**没有** `--auto` 开关，严格矩阵中 direct 侧用固定 `--manual-strategy` 驱动。

下列自动执行真机表为 T5 前结果（fixture `[59,59,48,48,32,32]`，FP32，ACLNN `warmup=2, iters=5`，GE 旧 adapter `iters=5`；**GE 行来自旧单路径 harness，未在 T5 重跑**，当前 GE auto 权威结果为 T5 的 4 个 auto cell）：

| 后端 / 模块 | planner 自动选择 | steady 合计 | plan 冷启动 + steady | validation | kge_bound |
|---|---|---:|---:|---:|---:|
| ACLNN / TriangleAttention | padded_batch | 35.904ms | 37.215ms | max_err=1.49e-8，ok | 1 |
| ACLNN / EvoformerSmallStack | padded_batch | 9.805ms | 10.745ms | max_err=3.81e-6，ok | 1 |
| GE（旧 harness）/ TriangleAttention | padded_batch | 0.855ms | 2.166ms | max_err=5.07e-7，ok | 1 |
| GE（旧 harness）/ EvoformerSmallStack | padded_batch | 0.350ms | 1.285ms | max_err=3.81e-6，ok | 1 |

动态输入验证（ACLNN TriangleAttention，`[59,59,8,8,8,8]`）：planner 自动切换为 `grouped_by_length`，执行 groups=2、steady 19.655ms、validation ok；说明策略选择确实来自 KGE planner，而不是脚本硬编码。

当前 GE `--auto` 的可复制单格命令：

```bash
python3 scripts/ge_openfold_scenario_adapter.py \
  --module attention --auto \
  --planner /tmp/openfold_kge_planner_cli \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --warmup 2 --iters 5
```

### 同策略 manual baseline 与 KGE planning/cache/verifier 净价值（历史 pre-T5）

下表为 T5 前旧 harness 结果（fixture `[59,59,48,48,32,32]`，FP32；ACLNN 用 `--direct`，GE 用同一旧 adapter 的固定策略；**GE 行不是 T5 direct/lowered 双路径**）：

| 后端/模块 | 手动同策略 steady | KGE auto 执行 steady | KGE plan cold | KGE plan cache hit | KGE auto cold e2e（plan+exec） | KGE auto cache-hit e2e |
|---|---:|---:|---:|---:|---:|---:|
| ACLNN TriangleAttention / padded_batch | 35.351ms | 34.938ms | 1.294ms | 0.0015ms | 36.232ms | 34.939ms |
| ACLNN EvoformerSmallStack / padded_batch | 9.604ms | 9.850ms | 0.940ms | 0.0014ms | 10.790ms | 9.851ms |
| GE TriangleAttention / padded_batch（旧） | 0.873ms | 0.868ms | 1.294ms | 0.0015ms | 2.161ms | 0.869ms |
| GE EvoformerSmallStack / padded_batch（旧） | 0.344ms | 0.348ms | 0.940ms | 0.0014ms | 1.288ms | 0.349ms |

结论（净价值分离，仍成立）：

- 同策略下 KGE 执行与 manual baseline 基本持平（差异在测量波动/解释器小开销范围内），**没有独立的运行时加速**；grouped/padded 加速来自策略本身；T5 严格 direct/lowered 差分进一步在 GE 双独立路径上确认了 steady 平价（diff 全 0.0）；
- KGE-bound 的净成本是 **新输入首次 planning/verifier 约 0.7–1.3ms**，plan cache 命中后约 **0.001ms**，可摊销；在 T5 lowered 路径上，另需一次性 host 成本（见性能口径；T5 口径已由 O1a 更正：首批次 construct 含惰性 `ge.es` import，旧 `kge_host_extra_ms` 在 `disjoint_top_level_v2` 修正前不作归因），同样不属于 steady；O3 的 OF-GE-Orch 实验显示当前 `kge_host_extra_ms` 中位数为正（约 +9 至 +77ms）；
- KGE-bound 的价值不在“同策略更快”，而在**自动选择合法策略、3 候选 ScenarioPlan 校验、缓存复用、正式 plan JSON 指纹门禁和无需场景脚本硬编码策略**；这是当前数据能支持的结论，不能夸大为同策略性能收益。

### 动态输入 / plan cache 摊销端到端时延表（历史 pre-T5）

`scripts/bench_ai4s_openfold_kge_bound_e2e.py` 用单个 planner 进程处理动态长度序列 `[fixture, fixture, varied, varied, changed, changed]`（3 次 cache hit、3 次新 plan），执行时延取各唯一输入 warmed runner 的 steady median 之和；`e2e_ms = plan_ms + exec_steady_ms`（不含 ACLNN cold 初始化/H2D 等）。下表为 T5 前结果，**GE 数值未在 T5 重跑**；当前 GE e2e 路由已改为 `kge_ge_lowering.run_planner(... dump_plan_json=...)` 导出 plan，再调用 `ge_openfold_scenario_adapter.py --plan-json --planner`，文件中不再使用 legacy GE attention/evo adapter 或旧 GE `--auto`。

| 后端/模块 | 请求数 | cache hits | plan 合计 | exec 合计 | e2e 合计 | 平均 e2e/请求 | validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACLNN TriangleAttention | 6 | 3 | 3.098ms | 152.512ms | 155.609ms | 25.935ms | ok |
| GE TriangleAttention（旧 harness） | 6 | 3 | 3.098ms | 4.215ms | 7.313ms | 1.219ms | ok |
| ACLNN EvoformerSmallStack | 6 | 3 | 2.243ms | 49.043ms | 51.287ms | 8.548ms | ok |
| GE EvoformerSmallStack（旧 harness） | 6 | 3 | 2.243ms | 2.287ms | 4.530ms | 0.755ms | ok |

关键观察（以 ACLNN TriangleAttention 为例）：

- fixture 首次请求：plan 1.294ms + exec 34.938ms = e2e 36.232ms；相同输入再次请求 cache hit：plan 0.0015ms + exec 34.938ms = e2e 34.939ms；
- 切换到 varied `[59,59,8,8,8,8]` 时 planner 自动选 grouped_by_length：冷 plan 1.133ms，exec 18.629ms（两次请求第二次 plan 0.0013ms）；
- 切换到 `[48,48,32,32]` 自动选 padded_batch：冷 plan 0.667ms，exec 22.689ms；
- 所有请求 validation ok；plan cache 将重复输入 planning 成本降到约 0.001ms 量级。

当前 e2e 复现命令（planner 先按第 5 小节编译到 `/tmp`）：

```bash
python3 scripts/bench_ai4s_openfold_kge_bound_e2e.py \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --planner /tmp/openfold_kge_planner_cli \
  --backends ge,aclnn --warmup 2 --iters 5
```

## 结论与边界

- **T5 严格 OF-GE-2x2（当前权威）**：4 模块 × 3 策略 × direct/lowered 共 24 个手动 cell + 4 个 lowered auto cell，**28/28 通过、failed=0**，全部 rc=0、validation=1；12 个手动差分组合与 4 个 auto 差分组（每组 6 个 NPZ 实例）的 direct-vs-lowered `max_abs_diff=0.0`（门禁 `1e-5`），手动组结构比较全部通过。
- **steady 平价**：同策略 GE direct（`ge_direct_baseline`）与 KGE+GE lowered（`kge_ge_lowered`）steady 一致；grouped/padded 的 steady 下降是关系分组/批处理的**策略收益**，不是 lowering 运行时加速。
- **一次性成本单列（含 T5 口径更正）**：T5 lowered `graph_construct_ms` 约 363–397ms 首批次含惰性 `ge.es` import（不是纯 GraphBuilder 成本）；individual lowered `graph_build_ms`（Session+`add_graph`，约 700–721ms）窗口可能含旧 Session 销毁；二者与 `lowering_ms`、H2D/D2H 都在 steady 计时外，不得解读为稳态回归。O1a 已将 import 与 Session 销毁单列，旧 `kge_host_extra_ms` 在 `disjoint_top_level_v2` 修正前不作为归因依据；详见[编排收益实验](openfold-ge-orchestration.md)。
- 单蛋白 dense ACLNN 场景中 PrimitiveInterpreter/HandlerRegistry 开销约 0.3%，没有显著单蛋白编排收益；历史多蛋白 ACLNN grouped/padded 相对 direct individual 的收益（TriangleAttention ≈1.21×/1.32×，EvoformerSmallStack ≈1.28×/2.24×）来自分组/批处理与减少执行组，不是后端算子变快；跨后端性能不可直接归因框架收益。
- **覆盖边界**：T5 为固定 fixture lengths `59,59,48,48,32,32`、`warmup=2, iters=5`、CANN 9.3.0/`Ascend910`（`/dev/davinci12,13`）；A13 边界（`N=1`、`[59,8]`、全唯一长度 e2e）、任意长度泛化、同进程 sequence e2e/cold/H2D 仍未覆盖；Pair/Triangle 独立 ACLNN direct 手动基线仍待补。
- EvoformerSmallStack 为简化验证模块；完整 OpenFold EvoformerBlock/Stack 与完整 AF2 pipeline 未覆盖。

## 已知遗留项与文档口径（T5 对抗复验）

T5 独立对抗复验结论为 SHIP（blocker=0、major=0、minor=5、nit=5）；下列为非阻塞遗留/后续清理项，不影响 28 格真机结果，使用本文数字时需知晓：

- **M1 防御纵深**：F2 reshape/linear-flatten 的语义 tag 与形状传播仍可加固（MatMul/LayerNorm 输出形状传播、未知 semantic 直接拒绝、补 tag-strip/unflatten 反例）；生产 lowering 始终打 tag，当前真实 descriptor 全部通过。
- **M2 e2e 结果键映射潜在问题**：`bench_ai4s_openfold_kge_bound_e2e.py` 用 planner `mapped_strategy` 索引 `results`，而 adapter 结果以实际 `strategy_inferred` 为键；当长度全不同导致 grouped 退化时可能触发。当前 fixture 每条序列都有重复长度，默认 e2e 不触发；后续优先读 `lowering.strategy_inferred` 并补全唯一长度向量测试。
- **M3 负例测试层次**：矩阵负例目前主要在 helper/monkeypatch 层，尚未用真实 `run_matrix` + 假 adapter 覆盖挂起子进程超时/缺 cell JSON 的端到端 exit 1；驱动本身已 fail-closed。
- **M4 pair/triangle adapter 退出码**：`ge_openfold_adapter.py` 在 validation 失败时写 JSON 后仍可能 rc=0（attention/evo adapter 已按 `validation_ok` 返回 1）；严格矩阵独立检查 JSON `validation_ok==1`，本轮未触发；后续对齐退出码。**【后续状态注记（S1-DOC 勘误，不改写 T5 历史记录）】** 上述为 T5 `2c3032d` 快照的历史问题；后续 O2-M3/O2-F1 已在三个 direct adapter（`ge_openfold_adapter.py`、`ge_openfold_attention_adapter.py`、`ge_openfold_evoformer_small_adapter.py`）统一 `_validation_exit()`：顶层 `validation_ok` 明确为 false/0 时，在 JSON 写出后向 stderr 打印 `validation failed: ...` 并以 rc=1 退出；H16（`test_direct_adapter_validation_exit`）覆盖该契约。
- **M5 auto 结构比较缺失**：手动差分调用 `compare_group_structure`，auto 差分目前只做 NPZ compare，不额外比较 group 结构；本轮 4 个 auto 的 NPZ/JSON 结构一致，后续让 auto 复用结构比较。**【后续状态注记（按驱动区分）】** 本条限定于 T5 matrix 驱动（`bench_ai4s_openfold_ge_2x2.py`），其 auto 结构比较后续项仍保留，不得声称 T5 matrix auto 已补结构比较；在后续 OF-GE-Orch 驱动（`bench_ai4s_openfold_ge_orch.py`）中，manual/auto differential 均经 `build_differential_entry()` 执行 group-structure 比较，正式 OF-GE-Orch 证据为 80/80 `structure_ok=true`（见 [OpenFold GE 编排收益实验](openfold-ge-orchestration.md)），该结果不属于 T5 矩阵。
- **N1 短标签**：summary 顶层 `cells[].path` 为 `direct`/`lowered`，完整标签 `ge_direct_baseline`/`kge_ge_lowered` 在 cell JSON；引用时两者都应说明。
- **N2 `plan_ok` 恒为 true**：计划非法会在 `run_matrix` 阶段直接抛错，该字段不能单独证明计划被复核；真正门禁是 cell label/`plan.gate`/指纹校验。
- **N3 NPZ comparator 不比较 dtype**：只比 key/shape/数值；本轮全部为 float32，后续可加 dtype 门禁。
- **N4 测试 PASS 字符串**：`test_openfold_ge_2x2_matrix.py` 的 `preflight_exit2=1` 文案为无条件打印；无 `/dev/davinci*` 的 Host 上该分支才真实执行（复验环境已实际执行）。
- **N5 summary 无显式 SHA**：`summary.json` 不含 git SHA；本文与正式报告显式写出完整 commit `2c3032d763c8e37dba46c3368fde4cdebfcac11c`，原始证据保留在 git 仓库之外。

## 关键文件

- 模板/计划：`cpp/adapters/ai4s/ai4s_templates.hpp`、`openfold_attention_plan.hpp`
- ScenarioPlan JSON / planner：`cpp/kge/core/scenario_plan_json.hpp`、`cpp/adapters/ai4s/openfold_kge_planner.hpp`、`cpp/adapters/ai4s/openfold_kge_planner_cli.cpp`、`cpp/adapters/ai4s/test_openfold_kge_planner.cpp`、`cpp/kge/core/tests/test_scenario_plan_json.cpp`
- Python GE lowering 与 lowered adapter：`scripts/kge_ge_lowering.py`、`scripts/ge_openfold_scenario_adapter.py`、`scripts/test_openfold_ge_lowering.py`、`scripts/test_openfold_ge_build.py`
- GE direct baseline adapter：`scripts/ge_openfold_adapter.py`（pair/triangle）、`scripts/ge_openfold_attention_adapter.py`、`scripts/ge_openfold_evoformer_small_adapter.py`
- 严格矩阵/e2e 驱动与测试：`scripts/bench_ai4s_openfold_ge_2x2.py`、`scripts/test_openfold_ge_2x2_matrix.py`、`scripts/bench_ai4s_openfold_kge_bound_e2e.py`
- ACLNN handlers/runner：`openfold_handlers.hpp`、`openfold_attention_*`、`openfold_evoformer_small_*`、`kge_openfold_runner.cpp`、`kge_openfold_attention_real_runner.cpp`、`kge_evoformer_small_runner.cpp`
- 验证/性能脚本：`scripts/bench_ai4s_openfold_*.py`
