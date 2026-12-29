---
title: "OpenFold / AlphaFold 真实模块场景"
description: "真实 OpenFold 模块在 Ascend NPU 上的执行、数值校验与同后端性能结果。"
---

# OpenFold / AlphaFold 真实模块场景

## 范围与实现

- 真实源码：`aqlaboratory/openfold`；测试输入来自 `tests/test_data/features.pkl`（59 residues）。
- 已验证模块：
  - `PairTransition`
  - `TriangleMultiplicationOutgoing`
  - `TriangleAttention`
  - `EvoformerSmallStack`（简化 pair-attention/MLP stack，21 primitives；不等同于完整 `EvoformerBlock/Stack`）
- 执行路径：
  - **KGE+ACLNN**：`ModuleTemplate` → `ScenarioPlan` → `PrimitiveInterpreter` + handlers → ACLNN；
  - **KGE+GE**：GE ES GraphBuilder adapter（独立 GE 图路径，不是共享 GE lowering/interpreter）；
  - 所有结果为 FP32，真机 Ascend NPU，CPU reference 校验在计时外。
- 边界：完整 AlphaFold/OpenFold 端到端推理依赖数据库、权重与 JAX/PyTorch 完整环境，不在本场景范围内。

## 代码示例：一个改造模块如何落地

以真实 `OpenFoldTriangleAttention` 为例，完整链路是：

**模板（adapter）→ ScenarioPlan → HandlerRegistry → PrimitiveInterpreter → ACLNN/GE**。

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

同一 runner 还支持 `--direct`，跳过 planner/interpreter，直接调用相同 ACLNN 算子序列作为同后端 direct baseline。

### 5）对应代码地图

| 层次 | TriangleAttention | EvoformerSmallStack |
|---|---|---|
| 模板 | `ai4s_templates.hpp`（`OpenFoldTriangleAttention`） | `ai4s_templates.hpp`（`EvoformerSmallStack`） |
| ScenarioPlan | `openfold_attention_plan.hpp`（`build_openfold_triangle_attention_scenario`） | `openfold_attention_plan.hpp`（`build_evoformer_small_stack_scenario`） |
| handlers | `openfold_attention_*_handlers.hpp` | `openfold_evoformer_small_handlers.hpp` |
| ACLNN runner | `kge_openfold_attention_real_runner.cpp` | `kge_evoformer_small_runner.cpp` |
| GE adapter | `scripts/ge_openfold_attention_adapter.py` | `scripts/ge_openfold_evoformer_small_adapter.py` |
| 真机验证/性能 | `scripts/bench_ai4s_openfold_attention_real_aclnn.py` | `scripts/bench_ai4s_openfold_evoformer_small_aclnn.py` |

### 6）构建与运行示例

```bash
# 构建 ACLNN runner
bash cpp/adapters/ai4s/build_openfold_attention_real.sh

# 真机验证 + 稳态性能测试
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py \
  --openfold-source .ai4s_deps \
  --fixture .ai4s_deps/test_data/features.pkl \
  --warmup 3 --iters 10

# 同后端 ACLNN direct baseline
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py \
  --openfold-source .ai4s_deps \
  --fixture .ai4s_deps/test_data/features.pkl \
  --warmup 3 --iters 10 --direct
```

## 验证与性能口径

- **Steady**：同进程 warmup 后多次执行的中位数/最小值，计时仅包含 `execute + stream sync`（GE 为图执行 + sync）；权重/输入准备、graph build、cleanup、输出拷贝和 validation 在计时外。
- **Cold**：fresh process 首次执行时间。ACLNN cold 已拆分 `cold_execute_ms` / `cold_sync_ms`，确认约 500ms 来自首次 ACLNN 算子初始化/加载，不是纯模型计算；multi-protein `cold_ms_sum` 受分组/进程数影响，不能当作模型计算冷启动加速。
- **同后端**：ACLNN direct baseline vs KGE+ACLNN；GE individual baseline vs KGE+GE grouped/padded。跨后端数值仅用于覆盖参考，不直接归因框架收益。

## PairTransition / TriangleMultiplicationOutgoing

真实 OpenFold 模块（N=59）、多蛋白 `[59,59,48,48,32,32]`、formal ScenarioPlan + ACLNN batch/mask 执行，全部 validation 通过（max_err≤1e-8）。当前运行时多蛋白对比（FP32，ms/iter，各 group steady 之和）：

| 模块 | 策略 | PyTorch/torch_npu baseline | KGE+PyTorch | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE |
|---|---|---:|---:|---:|---:|---:|---:|
| PairTransition | individual | 2.116 | 2.116 | 3.797 | 3.797 | 2.502 | - |
| PairTransition | grouped_by_length | 2.116 | 1.609 | 3.797 | 4.062 | 2.502 | 2.319 |
| PairTransition | padded_batch | 2.116 | **0.873** | 3.797 | **0.711** | 2.502 | **0.944** |
| TriangleMultiplicationOutgoing | individual | 4.326 | 4.326 | 9.950 | 9.950 | 2.562 | - |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326 | 2.759 | 9.950 | 7.016 | 2.562 | 1.860 |
| TriangleMultiplicationOutgoing | padded_batch | 4.326 | **1.326** | 9.950 | **4.815** | 2.562 | **1.099** |

说明：Pair/Triangle 的 GE 多蛋白 validation max_err≈1e-6；PyTorch/ACLNN/GE 为不同后端实现，性能只按同后端列比较。

## TriangleAttention

真实 OpenFold `TriangleAttention`（`c_in=16, c_hidden=4, no_heads=4`，28 primitives；模板/HandlerRegistry/ScenarioPlan/ACLNN/GE 完整接入）。单蛋白 `N=59`，FP32，`warmup=3, iters=10`：

| 路径 | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 511.69 | 8.99 | 8.44 | max_err=1.49e-8，ok |
| ACLNN direct baseline | 515.30 | 8.58 | 8.53 | max_err=1.49e-8，ok |
| GE adapter（单蛋白） | - | ~0.97–1.02 | - | max_err=5.07e-7，ok |

多蛋白 `[59,59,48,48,32,32]`，ACLNN 同后端（FP32，`warmup=2, iters=5`；`cold_ms_sum` 含各 `group` fresh-process 首次 ACLNN 初始化）：

| 路径/策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline（individual） | 6 | 43.72ms | 39.95ms | 3074.51ms | 1.49e-8，ok |
| KGE+ACLNN individual | 6 | 45.39ms | 41.73ms | 3076.97ms | 1.49e-8，ok |
| KGE+ACLNN grouped_by_length | 3 | 35.98ms | 35.90ms | 1549.22ms | 1.49e-8，ok |
| KGE+ACLNN padded_batch | 1 | **33.20ms** | **33.11ms** | **537.94ms** | 1.49e-8，ok |

GE 多蛋白同后端（`iters=5`；`cold` 为图构建后首次图执行，`graph_build` 单列）：

| 策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | graph build 合计 | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.562ms | 4.678ms | 1897.96ms | 98.15ms | 5.07e-7，ok |
| KGE+GE grouped_by_length | 3 | 2.784ms | 2.399ms | 611.78ms | 9.17ms | 5.07e-7，ok |
| KGE+GE padded_batch | 1 | **0.932ms** | **0.926ms** | **222.76ms** | **2.73ms** | 5.07e-7，ok |

## EvoformerSmallStack

真实 OpenFold `LayerNorm`/`Linear` primitives 构造的简化 21-primitive pair attention + MLP stack（非完整 EvoformerBlock）。`N=59, B=1, C=16, Ch=8`，FP32，`warmup=3, iters=10`：

| 路径 | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 503.03 | 4.47 | 4.46 | max_err=3.81e-6，ok |
| ACLNN direct baseline | 514.69 | 4.48 | 4.47 | max_err=3.81e-6，ok |
| GE adapter（单蛋白） | - | ~0.93 | - | max_err=3.81e-6，ok |

多蛋白 ACLNN 同后端（`warmup=2, iters=5`）：

| 路径/策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline（individual） | 6 | 22.36ms | 22.30ms | 3033.14ms | 3.81e-6，ok |
| KGE+ACLNN individual | 6 | 22.41ms | 22.33ms | 3038.05ms | 3.81e-6，ok |
| KGE+ACLNN grouped_by_length | 3 | 17.43ms | 16.48ms | 1514.39ms | 3.81e-6，ok |
| KGE+ACLNN padded_batch | 1 | **9.97ms** | **9.93ms** | **530.68ms** | 3.81e-6，ok |

GE 多蛋白同后端（`iters=5`）：

| 策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | graph build 合计 | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.553ms | 4.841ms | 2284.11ms | 234.03ms | 3.81e-6，ok |
| KGE+GE grouped_by_length | 3 | 2.785ms | 2.409ms | 528.80ms | 9.61ms | 3.81e-6，ok |
| KGE+GE padded_batch | 1 | **0.930ms** | **0.782ms** | **179.22ms** | **2.73ms** | 3.81e-6，ok |

### 关于 individual 与 GE baseline 的口径

- **ACLNN direct baseline（individual）**：不经过 ScenarioPlan/PrimitiveInterpreter，逐蛋白直接调用 ACLNN op 序列；
- **KGE+ACLNN individual**：同一个逐蛋白 individual 分组，但经过 ScenarioPlan → PrimitiveInterpreter → HandlerRegistry。因为没有发生分组/批处理/融合，它和 direct baseline 接近是预期结果（实测差异约 0.2%–3.8%，属于 interpreter 小开销与测量波动，不是编排收益）；grouped/padded 才是关系策略收益；
- **GE individual**：当前表里的数值来自 GE ES GraphBuilder adapter 的 individual 策略，当前还没有独立的 GE direct baseline，也没有从 ScenarioPlan 自动 lowering 的 GE interpreter；因此 **KGE+GE individual 没有独立测量路径**，它与 GE adapter individual 走同一代码路径；不能把同一个数字复制成“独立的 KGE+GE individual”当成新实验。需要先实现独立 GE baseline 或共享 GE lowering 后才能补齐严格 2×2 的 KGE+GE individual 行。

## KGE-bound 策略规划时延：自动规划 + 校验 + 缓存

新增 KGE-bound planner（`cpp/adapters/ai4s/openfold_kge_planner.hpp` / `openfold_kge_planner_cli.cpp`）：调用方只传 `module + lengths`，不指定 individual/grouped/padded；planner 基于模板生成三种候选正式 ScenarioPlan，逐项 verify，用 adapter CostModel 选择，并命中进程内 plan cache。

结果（Host CPU planner，`repeat=1000`；cold 为首次构建/校验 3 个候选计划并选择，cache hit 为同输入重复查询中位数）：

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

复现：`bash cpp/adapters/ai4s/build_openfold_kge_planner.sh && python3 scripts/bench_ai4s_openfold_kge_bound.py --repeat 1000`。

### 自动规划驱动 ACLNN / GE 执行（只传 lengths）

ACLNN multi runner 与 GE adapter 现支持 `--auto`：调用方只传 `--lengths/--module`，脚本调用 KGE planner 获取策略（脚本不传 strategy），再用该策略自动选择分组并执行。

真机结果（fixture `[59,59,48,48,32,32]`，FP32，ACLNN `warmup=2, iters=5`，GE `iters=5`）：

| 后端 / 模块 | planner 自动选择 | steady 合计 | plan 冷启动 + steady | validation | kge_bound |
|---|---|---:|---:|---:|---:|
| ACLNN / TriangleAttention | padded_batch | 35.904ms | 37.215ms | max_err=1.49e-8，ok | 1 |
| ACLNN / EvoformerSmallStack | padded_batch | 9.805ms | 10.745ms | max_err=3.81e-6，ok | 1 |
| GE / TriangleAttention | padded_batch | 0.855ms | 2.166ms | max_err=5.07e-7，ok | 1 |
| GE / EvoformerSmallStack | padded_batch | 0.350ms | 1.285ms | max_err=3.81e-6，ok | 1 |

动态输入验证（ACLNN TriangleAttention，`[59,59,8,8,8,8]`）：planner 自动切换为 `grouped_by_length`，执行 groups=2、steady 19.655ms、validation ok；说明策略选择确实来自 KGE planner，而不是脚本硬编码。



### 同策略 manual baseline 与 KGE planning/cache/verifier 净价值

`--manual-strategy` 固定策略并绕过 KGE planner/interpreter（ACLNN 用 `--direct`，GE 用同一 adapter 的固定策略），与 `--auto` 自动规划路径做同策略对比（fixture `[59,59,48,48,32,32]`，FP32；手工执行计时口径与 KGE 执行一致；validation 全部 ok）：

| 后端/模块 | 手动同策略 steady | KGE auto 执行 steady | KGE plan cold | KGE plan cache hit | KGE auto cold e2e（plan+exec） | KGE auto cache-hit e2e |
|---|---:|---:|---:|---:|---:|---:|
| ACLNN TriangleAttention / padded_batch | 35.351ms | 34.938ms | 1.294ms | 0.0015ms | 36.232ms | 34.939ms |
| ACLNN EvoformerSmallStack / padded_batch | 9.604ms | 9.850ms | 0.940ms | 0.0014ms | 10.790ms | 9.851ms |
| GE TriangleAttention / padded_batch | 0.873ms | 0.868ms | 1.294ms | 0.0015ms | 2.161ms | 0.869ms |
| GE EvoformerSmallStack / padded_batch | 0.344ms | 0.348ms | 0.940ms | 0.0014ms | 1.288ms | 0.349ms |

结论（净价值分离）：
- 同策略下 KGE 执行与 manual baseline 基本持平（差异在测量波动/解释器小开销范围内），**没有独立的运行时加速**；之前的 grouped/padded 加速来自策略本身；
- KGE-bound 的净成本是 **新输入首次 planning/verifier 约 0.7–1.3ms**，plan cache 命中后约 **0.001ms**，可摊销；
- KGE-bound 的价值不在“同策略更快”，而在**自动选择合法策略、3 候选 ScenarioPlan 校验、缓存复用和无需场景脚本硬编码策略**；这是当前数据能支持的结论，不能夸大为同策略性能收益。

### 动态输入 / plan cache 摊销端到端时延表

新增 `scripts/bench_ai4s_openfold_kge_bound_e2e.py`：单个 planner 进程处理动态长度序列 `[fixture, fixture, varied, varied, changed, changed]`（3 次 cache hit、3 次新 plan），执行时延取各唯一输入 warmed runner 的 steady median 之和；`e2e_ms = plan_ms + exec_steady_ms`（不含 ACLNN cold 初始化/H2D 等）。

| 后端/模块 | 请求数 | cache hits | plan 合计 | exec 合计 | e2e 合计 | 平均 e2e/请求 | validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACLNN TriangleAttention | 6 | 3 | 3.098ms | 152.512ms | 155.609ms | 25.935ms | ok |
| GE TriangleAttention | 6 | 3 | 3.098ms | 4.215ms | 7.313ms | 1.219ms | ok |
| ACLNN EvoformerSmallStack | 6 | 3 | 2.243ms | 49.043ms | 51.287ms | 8.548ms | ok |
| GE EvoformerSmallStack | 6 | 3 | 2.243ms | 2.287ms | 4.530ms | 0.755ms | ok |

关键观察（以 ACLNN TriangleAttention 为例）：
- fixture 首次请求：plan 1.294ms + exec 34.938ms = e2e 36.232ms；相同输入再次请求 cache hit：plan 0.0015ms + exec 34.938ms = e2e 34.939ms；
- 切换到 varied `[59,59,8,8,8,8]` 时 planner 自动选 grouped_by_length：冷 plan 1.133ms，exec 18.629ms（两次请求第二次 plan 0.0013ms）；
- 切换到 `[48,48,32,32]` 自动选 padded_batch：冷 plan 0.667ms，exec 22.689ms；
- 所有请求 validation ok；plan cache 将重复输入 planning 成本降到约 0.001ms 量级。

## 结论与边界

- 单蛋白 dense 场景中 PrimitiveInterpreter/HandlerRegistry 开销约 0.3%，没有显著单蛋白编排收益；
- 多蛋白同后端下，ACLNN grouped/padded 相对 direct individual：TriangleAttention ≈1.21×/1.32×，EvoformerSmallStack ≈1.28×/2.24×；GE grouped/padded 相对 individual 约 2×/6×；
- 这些收益来自关系分组/批处理与减少执行组/图构建次数，不是后端算子变快；跨后端性能不可直接归因框架收益。
- EvoformerSmallStack 为简化验证模块；完整 OpenFold EvoformerBlock/Stack 与完整 AF2 pipeline 未覆盖。

## 关键文件

- 模板/计划：`cpp/adapters/ai4s/ai4s_templates.hpp`、`openfold_attention_plan.hpp`
- ACLNN handlers/runner：`openfold_handlers.hpp`、`openfold_attention_*`、`openfold_evoformer_small_*`、`kge_openfold_runner.cpp`、`kge_openfold_attention_real_runner.cpp`、`kge_evoformer_small_runner.cpp`
- GE adapter：`scripts/ge_openfold_adapter.py`、`scripts/ge_openfold_attention_adapter.py`、`scripts/ge_openfold_evoformer_small_adapter.py`
- 验证/性能脚本：`scripts/bench_ai4s_openfold_*.py`
