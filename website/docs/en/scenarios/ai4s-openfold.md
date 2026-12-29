---
title: "OpenFold / AlphaFold real-module scenario"
description: "Real OpenFold modules on Ascend NPU: execution, numerical validation and same-backend performance."
---

# OpenFold / AlphaFold real-module scenario

## Scope and implementation

- Real source: `aqlaboratory/openfold`; test input: `tests/test_data/features.pkl` (59 residues).
- Validated modules:
  - `PairTransition`
  - `TriangleMultiplicationOutgoing`
  - `TriangleAttention`
  - `EvoformerSmallStack` (simplified pair-attention/MLP stack with 21 primitives; not full `EvoformerBlock/Stack`)
- Execution paths:
  - **KGE+ACLNN**: `ModuleTemplate` → `ScenarioPlan` → `PrimitiveInterpreter` + handlers → ACLNN;
  - **KGE+GE**: GE ES GraphBuilder adapters (standalone GE graph path, not shared GE lowering/interpreter);
  - All results: FP32, real Ascend NPU; CPU reference validation is outside timing.
- Boundary: full AlphaFold/OpenFold end-to-end inference requires databases, weights and the full JAX/PyTorch stack and is out of scope.

## Code walkthrough: how a rewritten module is wired

Using the real `OpenFoldTriangleAttention` as an example, the path is:

**template (adapter) → ScenarioPlan → HandlerRegistry → PrimitiveInterpreter → ACLNN/GE**.

### 1) Template: decompose the module into predefined primitives

`cpp/adapters/ai4s/ai4s_templates.hpp` defines `OpenFoldTriangleAttention` (28 primitives). Each primitive carries `OpKind`, role, dependencies, weight binding and output:

```cpp
// Excerpt of the template DAG (full definition in ai4s_templates.hpp)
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
    // ... v_t / av / out_t / gating / out linear (28 primitives in total)
  };
}
```

### 2) Plan: expand the template into a verified ScenarioPlan

`cpp/adapters/ai4s/openfold_attention_plan.hpp` specializes shapes for concrete `B/H/N/D/C`:

```cpp
auto tmpl = ai4s_template("OpenFoldTriangleAttention");
RelationModuleInstance in;
in.template_type = "OpenFoldTriangleAttention";
in.shape = {B, N, N, C};
in.write_ids = {1};

auto prims = expand_module_instance(tmpl, in);
for (auto& p : prims) {
  // specialize shape by role, e.g. q_heads -> {B,N,N,H,D}, qk -> {B,N,H,N,N}
}
ScenarioPlan sp;
sp.instances.push_back(in);
for (auto& p : prims) sp.primitives.push_back(std::move(p));
auto vr = verify_scenario_plan(sp);
if (!vr.ok) throw std::invalid_argument("plan invalid: " + vr.reason);
```

### 3) Handlers: bind primitives to real backend operations

`cpp/adapters/ai4s/openfold_triangle_attention_real_handlers.hpp` registers `HandlerRegistry` entries for LayerNorm, Linear, BatchMatMul and bias Add:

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

### 4) Runner: assemble contexts and execute through PrimitiveInterpreter

`cpp/adapters/ai4s/kge_openfold_attention_real_runner.cpp` keeps only weights/IO, context and handler assembly; execution goes through the shared interpreter:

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

The same runner also supports `--direct`, skipping planner/interpreter and calling the same ACLNN op sequence directly as a same-backend baseline.

### 5) Code map

| Layer | TriangleAttention | EvoformerSmallStack |
|---|---|---|
| Template | `ai4s_templates.hpp` (`OpenFoldTriangleAttention`) | `ai4s_templates.hpp` (`EvoformerSmallStack`) |
| ScenarioPlan | `openfold_attention_plan.hpp` (`build_openfold_triangle_attention_scenario`) | `openfold_attention_plan.hpp` (`build_evoformer_small_stack_scenario`) |
| Handlers | `openfold_attention_*_handlers.hpp` | `openfold_evoformer_small_handlers.hpp` |
| ACLNN runner | `kge_openfold_attention_real_runner.cpp` | `kge_evoformer_small_runner.cpp` |
| GE adapter | `scripts/ge_openfold_attention_adapter.py` | `scripts/ge_openfold_evoformer_small_adapter.py` |
| Validation/perf | `scripts/bench_ai4s_openfold_attention_real_aclnn.py` | `scripts/bench_ai4s_openfold_evoformer_small_aclnn.py` |

### 6) Build and run

```bash
# Build the ACLNN runner
bash cpp/adapters/ai4s/build_openfold_attention_real.sh

# Real-device validation + steady performance
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py \
  --openfold-source .ai4s_deps \
  --fixture .ai4s_deps/test_data/features.pkl \
  --warmup 3 --iters 10

# Same-backend ACLNN direct baseline
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py \
  --openfold-source .ai4s_deps \
  --fixture .ai4s_deps/test_data/features.pkl \
  --warmup 3 --iters 10 --direct
```

## Validation and timing protocol

- **Steady**: post-warmup median/min in the same process; timing covers only `execute + stream sync` (GE: graph execution + sync). Weight/input preparation, graph build, cleanup, output copy and validation are outside timing.
- **Cold**: fresh-process first execution. ACLNN cold is split into `cold_execute_ms` / `cold_sync_ms`; about 500ms is first-time ACLNN operator initialization/loading, not pure model compute. Multi-protein `cold_ms_sum` is dominated by per-group subprocess initialization and is not a pure model-compute cold metric.
- **Same backend**: ACLNN direct baseline vs KGE+ACLNN; GE individual baseline vs KGE+GE grouped/padded. Cross-backend numbers are coverage references only.

## PairTransition / TriangleMultiplicationOutgoing

Real OpenFold modules (N=59), multi-protein `[59,59,48,48,32,32]`, formal ScenarioPlan + ACLNN batch/mask execution; all validations pass (max_err≤1e-8). Current-runtime multi-protein table (FP32, ms/iter, sum of per-group steady):

| Module | Strategy | PyTorch/torch_npu baseline | KGE+PyTorch | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE |
|---|---|---:|---:|---:|---:|---:|---:|
| PairTransition | individual | 2.116 | 2.116 | 3.797 | 3.797 | 2.502 | - |
| PairTransition | grouped_by_length | 2.116 | 1.609 | 3.797 | 4.062 | 2.502 | 2.319 |
| PairTransition | padded_batch | 2.116 | **0.873** | 3.797 | **0.711** | 2.502 | **0.944** |
| TriangleMultiplicationOutgoing | individual | 4.326 | 4.326 | 9.950 | 9.950 | 2.562 | - |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326 | 2.759 | 9.950 | 7.016 | 2.562 | 1.860 |
| TriangleMultiplicationOutgoing | padded_batch | 4.326 | **1.326** | 9.950 | **4.815** | 2.562 | **1.099** |

Notes: GE multi-protein validation max_err≈1e-6; PyTorch/ACLNN/GE are different backend implementations, so compare performance only within the same backend.

## TriangleAttention

Real OpenFold `TriangleAttention` (`c_in=16, c_hidden=4, no_heads=4`, 28 primitives; template/HandlerRegistry/ScenarioPlan/ACLNN/GE integrated). Single protein `N=59`, FP32, `warmup=3, iters=10`:

| Path | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 511.69 | 8.99 | 8.44 | max_err=1.49e-8, ok |
| ACLNN direct baseline | 515.30 | 8.58 | 8.53 | max_err=1.49e-8, ok |
| GE adapter (single) | - | ~0.97–1.02 | - | max_err=5.07e-7, ok |

Multi-protein `[59,59,48,48,32,32]`, ACLNN same backend (FP32, `warmup=2, iters=5`; `cold_ms_sum` includes per-group fresh-process ACLNN init):

| Path/strategy | groups | steady median sum | steady min sum | cold sum | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline (individual) | 6 | 43.72ms | 39.95ms | 3074.51ms | 1.49e-8, ok |
| KGE+ACLNN individual | 6 | 45.39ms | 41.73ms | 3076.97ms | 1.49e-8, ok |
| KGE+ACLNN grouped_by_length | 3 | 35.98ms | 35.90ms | 1549.22ms | 1.49e-8, ok |
| KGE+ACLNN padded_batch | 1 | **33.20ms** | **33.11ms** | **537.94ms** | 1.49e-8, ok |

GE multi-protein same backend (`iters=5`; `cold` is first graph run after graph build; `graph_build` reported separately):

| Strategy | groups | steady median sum | steady min sum | cold sum | graph build sum | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.562ms | 4.678ms | 1897.96ms | 98.15ms | 5.07e-7, ok |
| KGE+GE grouped_by_length | 3 | 2.784ms | 2.399ms | 611.78ms | 9.17ms | 5.07e-7, ok |
| KGE+GE padded_batch | 1 | **0.932ms** | **0.926ms** | **222.76ms** | **2.73ms** | 5.07e-7, ok |

## EvoformerSmallStack

Simplified 21-primitive pair-attention + MLP stack built from OpenFold `LayerNorm`/`Linear` primitives (not full EvoformerBlock). `N=59, B=1, C=16, Ch=8`, FP32, `warmup=3, iters=10`:

| Path | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 503.03 | 4.47 | 4.46 | max_err=3.81e-6, ok |
| ACLNN direct baseline | 514.69 | 4.48 | 4.47 | max_err=3.81e-6, ok |
| GE adapter (single) | - | ~0.93 | - | max_err=3.81e-6, ok |

Multi-protein ACLNN same backend (`warmup=2, iters=5`):

| Path/strategy | groups | steady median sum | steady min sum | cold sum | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline (individual) | 6 | 22.36ms | 22.30ms | 3033.14ms | 3.81e-6, ok |
| KGE+ACLNN individual | 6 | 22.41ms | 22.33ms | 3038.05ms | 3.81e-6, ok |
| KGE+ACLNN grouped_by_length | 3 | 17.43ms | 16.48ms | 1514.39ms | 3.81e-6, ok |
| KGE+ACLNN padded_batch | 1 | **9.97ms** | **9.93ms** | **530.68ms** | 3.81e-6, ok |

GE multi-protein same backend (`iters=5`):

| Strategy | groups | steady median sum | steady min sum | cold sum | graph build sum | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.553ms | 4.841ms | 2284.11ms | 234.03ms | 3.81e-6, ok |
| KGE+GE grouped_by_length | 3 | 2.785ms | 2.409ms | 528.80ms | 9.61ms | 3.81e-6, ok |
| KGE+GE padded_batch | 1 | **0.930ms** | **0.782ms** | **179.22ms** | **2.73ms** | 3.81e-6, ok |

### Note on individual and GE baseline definitions

- **ACLNN direct baseline (individual)**: bypasses ScenarioPlan/PrimitiveInterpreter and directly calls the ACLNN op sequence per protein.
- **KGE+ACLNN individual**: the same per-protein individual grouping, but through ScenarioPlan → PrimitiveInterpreter → HandlerRegistry. Because no grouping/batching/fusion occurs, being close to the direct baseline is expected (measured difference ≈0.2%–3.8%, due to small interpreter overhead and measurement noise; this is not an orchestration gain). Grouped/padded are the strategy gains.
- **GE individual**: current table values come from the GE ES GraphBuilder adapter's individual strategy. There is currently no independent GE direct baseline and no shared GE interpreter automatically lowered from ScenarioPlan; therefore **KGE+GE individual has no separately measured path** — it uses the same code path as GE adapter individual. Do not duplicate the same number as a separate "independent KGE+GE individual" experiment. A strict 2×2 KGE+GE individual row requires an independent GE baseline or shared GE lowering first.

## KGE-bound strategy planning latency: auto planning + verification + cache

Added a KGE-bound planner (`cpp/adapters/ai4s/openfold_kge_planner.hpp` / `openfold_kge_planner_cli.cpp`): callers pass only `module + lengths`, never individual/grouped/padded. The planner builds formal ScenarioPlans for all three candidates from templates, verifies each, selects via an adapter CostModel, and uses an in-process plan cache.

Results (host CPU planner, `repeat=1000`; cold = first build/verify of 3 candidates + selection; cache hit = median repeated query on the same input):

| Module / input | Auto-selected | Verified candidates | primitives / groups | cold plan_ms | cache hit median_ms |
|---|---|---:|---:|---:|---:|
| TriangleAttention fixture `[59,59,48,48,32,32]` | padded | 3/3 verified | 168 / 28 | 1.361 | 0.00067 |
| TriangleAttention changed `[48,48,32,32]` | padded | 3/3 verified | 112 / 28 | 0.798 | 0.00058 |
| TriangleAttention varied `[59,59,8,8,8,8]` | grouped | 3/3 verified | 168 / 56 | 1.291 | 0.00068 |
| EvoformerSmallStack fixture `[59,59,48,48,32,32]` | padded | 3/3 verified | 126 / 21 | 0.994 | 0.00066 |
| EvoformerSmallStack changed `[48,48,32,32]` | padded | 3/3 verified | 84 / 21 | 0.585 | 0.00059 |
| EvoformerSmallStack varied `[59,59,8,8,8,8]` | grouped | 3/3 verified | 126 / 42 | 0.910 | 0.00067 |


Notes:
- This is **KGE-bound planning latency**: input contains only template/lengths; strategy comes from the KGE planner + verifier + CostModel + cache; no strategy argument is passed by the benchmark script;
- fixture cold planning is about 1.0–1.4ms (relative to 33ms/10ms execution); plan cache hit is about 0.6–0.7µs, negligible when amortized;
- CostModel constants are adapter-calibrated; `estimated_ms` is an estimate, not measured execution. This experiment shows automatic planning/cache overhead is small and strategy is not hardcoded, not universal optimality over all length distributions.

Reproduction: `bash cpp/adapters/ai4s/build_openfold_kge_planner.sh && python3 scripts/bench_ai4s_openfold_kge_bound.py --repeat 1000`.

### Auto-planned ACLNN / GE execution (pass only lengths)

The ACLNN multi runners and GE adapters now support `--auto`: callers pass only `--lengths/--module`; the script asks the KGE planner for the strategy (no strategy argument is passed by the script) and executes the selected grouping.

Real-device results (fixture `[59,59,48,48,32,32]`, FP32, ACLNN `warmup=2, iters=5`, GE `iters=5`):

| Backend / module | Planner auto-selection | Steady sum | plan cold + steady | validation | kge_bound |
|---|---|---:|---:|---:|---:|
| ACLNN / TriangleAttention | padded_batch | 35.904ms | 37.215ms | max_err=1.49e-8, ok | 1 |
| ACLNN / EvoformerSmallStack | padded_batch | 9.805ms | 10.745ms | max_err=3.81e-6, ok | 1 |
| GE / TriangleAttention | padded_batch | 0.855ms | 2.166ms | max_err=5.07e-7, ok | 1 |
| GE / EvoformerSmallStack | padded_batch | 0.350ms | 1.285ms | max_err=3.81e-6, ok | 1 |

Dynamic input check (ACLNN TriangleAttention, `[59,59,8,8,8,8]`): the planner automatically switches to `grouped_by_length`; execution runs groups=2, steady 19.655ms, validation ok. This confirms strategy selection comes from the KGE planner rather than a hardcoded script.



### Same-strategy manual baseline and KGE planning/cache/verifier net value

`--manual-strategy` fixes a strategy and bypasses the KGE planner/interpreter (ACLNN uses `--direct`; GE uses the same adapter with a fixed strategy). It is compared with `--auto` on the fixture `[59,59,48,48,32,32]` in FP32; execution timing uses the same boundary; all validations pass:

| Backend/module | Manual same-strategy steady | KGE auto exec steady | KGE plan cold | KGE plan cache hit | KGE auto cold e2e (plan+exec) | KGE auto cache-hit e2e |
|---|---:|---:|---:|---:|---:|---:|
| ACLNN TriangleAttention / padded_batch | 35.351ms | 34.938ms | 1.294ms | 0.0015ms | 36.232ms | 34.939ms |
| ACLNN EvoformerSmallStack / padded_batch | 9.604ms | 9.850ms | 0.940ms | 0.0014ms | 10.790ms | 9.851ms |
| GE TriangleAttention / padded_batch | 0.873ms | 0.868ms | 1.294ms | 0.0015ms | 2.161ms | 0.869ms |
| GE EvoformerSmallStack / padded_batch | 0.344ms | 0.348ms | 0.940ms | 0.0014ms | 1.288ms | 0.349ms |

Conclusion (net value separation):
- For the same strategy, KGE execution is flat vs the manual baseline (within measurement noise/small interpreter overhead). There is **no independent runtime speedup**; the earlier grouped/padded speedup comes from the strategy itself.
- The KGE-bound net cost is **about 0.7–1.3ms for first-time planning/verifier on a new input**; after a plan-cache hit it is about **0.001ms** and amortizes.
- KGE-bound value is not "faster at the same strategy" but **automatic strategy selection, 3-candidate ScenarioPlan verification, cache reuse and no hardcoded strategy in scenario scripts**. This is what the data supports; it must not be overstated as same-strategy runtime gain.

### Dynamic-input / plan-cache amortized end-to-end latency table

Added `scripts/bench_ai4s_openfold_kge_bound_e2e.py`: one planner process handles the dynamic length sequence `[fixture, fixture, varied, varied, changed, changed]` (3 cache hits, 3 new plans); execution latency is the warmed runner steady median per unique input; `e2e_ms = plan_ms + exec_steady_ms` (excluding ACLNN cold initialization/H2D etc.).

| Backend/module | Requests | cache hits | plan total | exec total | e2e total | avg e2e/request | validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACLNN TriangleAttention | 6 | 3 | 3.098ms | 152.512ms | 155.609ms | 25.935ms | ok |
| GE TriangleAttention | 6 | 3 | 3.098ms | 4.215ms | 7.313ms | 1.219ms | ok |
| ACLNN EvoformerSmallStack | 6 | 3 | 2.243ms | 49.043ms | 51.287ms | 8.548ms | ok |
| GE EvoformerSmallStack | 6 | 3 | 2.243ms | 2.287ms | 4.530ms | 0.755ms | ok |

Key observations (ACLNN TriangleAttention):
- Fixture first request: plan 1.294ms + exec 34.938ms = e2e 36.232ms; repeat with cache hit: plan 0.0015ms + exec 34.938ms = e2e 34.939ms.
- Switch to varied `[59,59,8,8,8,8]`: planner automatically selects grouped_by_length; cold plan 1.133ms, exec 18.629ms (second request plan 0.0013ms).
- Switch to `[48,48,32,32]`: automatically selects padded_batch; cold plan 0.667ms, exec 22.689ms.
- All requests pass validation; plan cache reduces repeated-input planning cost to about 0.001ms.

## Conclusions and boundaries

- For single-protein dense modules, PrimitiveInterpreter/HandlerRegistry overhead is ≈0.3%; no significant single-protein orchestration gain.
- Multi-protein same-backend steady gains vs ACLNN direct individual: TriangleAttention ≈1.21×/1.32×, EvoformerSmallStack ≈1.28×/2.24×; GE grouped/padded vs individual ≈2×/6×.
- These gains come from relation grouping/batching and fewer execution groups/graph builds, not faster backend kernels; cross-backend numbers must not be attributed to orchestration gains.
- EvoformerSmallStack is a simplified validation module; full OpenFold EvoformerBlock/Stack and full AF2 pipeline are not covered.

## Key files

- Templates/plans: `cpp/adapters/ai4s/ai4s_templates.hpp`, `openfold_attention_plan.hpp`
- ACLNN handlers/runners: `openfold_handlers.hpp`, `openfold_attention_*`, `openfold_evoformer_small_*`, `kge_openfold_runner.cpp`, `kge_openfold_attention_real_runner.cpp`, `kge_evoformer_small_runner.cpp`
- GE adapters: `scripts/ge_openfold_adapter.py`, `scripts/ge_openfold_attention_adapter.py`, `scripts/ge_openfold_evoformer_small_adapter.py`
- Validation/performance scripts: `scripts/bench_ai4s_openfold_*.py`
