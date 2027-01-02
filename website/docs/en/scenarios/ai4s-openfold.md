---
title: "OpenFold / AlphaFold real-module scenario"
description: "Real OpenFold modules on Ascend NPU: execution, numerical validation and same-backend performance."
---

# OpenFold / AlphaFold real-module scenario

## Scope and implementation

- Real source: `aqlaboratory/openfold`; the repo-relative conceptual test input is `tests/test_data/features.pkl` (the first fixture sample has 59 residues). Commands on this page use the `OF` environment variable: `OF=${OF:-/mnt/workspace/.ai4s_deps}`, so the canonical fixture is `"$OF/tests/test_data/features.pkl"`. On another machine point `OF` at a local OpenFold checkout.
- Validated modules:
  - `PairTransition`
  - `TriangleMultiplicationOutgoing` (module name in the planner/JSON: `TriangleMultiplicativeUpdate`)
  - `TriangleAttention` (in the planner/JSON: `OpenFoldTriangleAttention`)
  - `EvoformerSmallStack` (simplified pair-attention/MLP stack with 21 primitives; not full `EvoformerBlock/Stack`)
- Execution paths:
  - **KGE+ACLNN**: `ModuleTemplate` → `ScenarioPlan` → `PrimitiveInterpreter` + handlers → ACLNN;
  - **GE direct baseline (independent direct path)**: three legacy GE adapters (`ge_openfold_adapter.py` for pair/triangle, `ge_openfold_attention_adapter.py`, `ge_openfold_evoformer_small_adapter.py`) build graphs directly through their own `build_graph`/GraphBuilder; cell JSON labels are `path=ge_direct_baseline`, `progressive_plan_verified=0`, `kge_bound=0`;
  - **KGE+GE lowered (shared ScenarioPlan→GE lowering)**: a ScenarioPlan JSON exported by the planner (`--dump-plan-json`) is lowered by `scripts/kge_ge_lowering.py` (`load_scenario_plan` / `plan_batches` / `lower_openfold_scenario`) into GE descriptors, then built and executed by `scripts/ge_openfold_scenario_adapter.py --plan-json/--auto/--manual-strategy`; cell JSON labels are `path=kge_ge_lowered`, `progressive_plan_verified=1`, `kge_bound=1`.
  - The "shared GE lowering" here means specifically the **shared Python lowering layer from OpenFold ScenarioPlan to GE graph descriptors** (`kge_ge_lowering.py` plus the JSON schema/fingerprint in `scenario_plan_json.hpp`). It is **not** a universal GE interpreter and does not replace the ACLNN `PrimitiveInterpreter`; direct and lowered are two independent GE code paths.
  - All results: FP32, real Ascend NPU; CPU reference validation is outside timing.
- Boundary: full AlphaFold/OpenFold end-to-end inference requires databases, weights and the full JAX/PyTorch stack and is out of scope. The T5 strict matrix covers only one fixed fixture length vector, `59,59,48,48,32,32`; it is not arbitrary-length/general coverage.

## Code walkthrough: how a rewritten module is wired

Using the real `OpenFoldTriangleAttention` as an example, the ACLNN interpreter path is:

**template (adapter) → ScenarioPlan → HandlerRegistry → PrimitiveInterpreter → ACLNN**.

The GE lowered path branches at the ScenarioPlan: **ScenarioPlan JSON → Python lowering → GE descriptors → GE Session/graph execution** (see subsection 5).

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

The same runner also supports `--direct`, skipping planner/interpreter and calling the same ACLNN op sequence directly as a same-backend baseline. Note this is the **ACLNN direct** path; the GE direct baseline is provided by the legacy GE adapters in subsection 6.

### 5) ScenarioPlan JSON, fingerprints and the GE lowering path

T1–T5 added a cross C++/Python formal plan JSON and a shared GE lowering:

1. **JSON schema/fingerprint**: `cpp/kge/core/scenario_plan_json.hpp` handles canonical ScenarioPlan serialization/deserialization, `content_fingerprint` recomputation (FNV-1a 64) and the `verify`/`progressive_plan_verified` gate; any field tampering, wrong version or fingerprint mismatch fails closed.
2. **Planner CLI export**: `cpp/adapters/ai4s/openfold_kge_planner_cli.cpp` `--dump-plan-json PATH` writes the selected formal plan as JSON in single-request mode. Planner module names are C++ template names (e.g. `OpenFoldTriangleAttention`, `PairTransition`, `TriangleMultiplicativeUpdate`, `EvoformerSmallStack`); strategy names are `individual`/`grouped`/`padded` (or `auto`).
3. **Python lowering**: `scripts/kge_ge_lowering.py` `load_scenario_plan` validates schema/fingerprint/verified, `plan_batches` derives batches and strategy (including `grouped` degeneration and padded-equivalence checks), and `lower_openfold_scenario` lowers each primitive into GE descriptors with shape/semantic validation (e.g. a Linear flatten carries the `validation_semantic=linear_flatten` tag so reshape dimensions cannot be silently swapped).
4. **Lowered adapter consumption**: `scripts/ge_openfold_scenario_adapter.py` requires exactly one of `--auto`, `--manual-strategy`, `--plan-json`. In `--plan-json` mode it first asks the planner to re-verify the JSON in C++ (`c_reverify`), then lowers, builds, executes, validates and writes the cell JSON/NPZ. The adapter `--module` uses short keys `pair`/`triangle`/`attention`/`evoformer_small` (different from the planner CLI C++ template names).

First compile the planner to `/tmp` (keeping the source tree clean) and export a plan JSON:

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli

/tmp/openfold_kge_planner_cli \
  --module OpenFoldTriangleAttention \
  --lengths 59,59,48,48,32,32 \
  --strategy padded \
  --dump-plan-json /tmp/openfold_attention_plan.json
```

The lowered adapter can then consume that JSON directly (real device; `--build-only` performs host-only lowering and GE graph construction without creating a Session or running device validation):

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

### 6) Code map

| Layer | TriangleAttention | EvoformerSmallStack |
|---|---|---|
| Template | `cpp/adapters/ai4s/ai4s_templates.hpp` (`OpenFoldTriangleAttention`) | `ai4s_templates.hpp` (`EvoformerSmallStack`) |
| ScenarioPlan (C++ build) | `openfold_attention_plan.hpp` (`build_openfold_triangle_attention_scenario`) | `openfold_attention_plan.hpp` (`build_evoformer_small_stack_scenario`) |
| ScenarioPlan JSON / fingerprint | `cpp/kge/core/scenario_plan_json.hpp`; `cpp/adapters/ai4s/openfold_kge_planner_cli.cpp` (`--dump-plan-json`) | Same (planner covers all four modules) |
| Python shared GE lowering | `scripts/kge_ge_lowering.py` (`load_scenario_plan`/`plan_batches`/`lower_openfold_scenario`/`run_planner`) | Same |
| Handlers (ACLNN) | `openfold_attention_*_handlers.hpp` | `openfold_evoformer_small_handlers.hpp` |
| ACLNN runner | `kge_openfold_attention_real_runner.cpp` | `kge_evoformer_small_runner.cpp` |
| GE direct baseline adapter | `scripts/ge_openfold_attention_adapter.py` (legacy `build_graph`, label `ge_direct_baseline`) | `scripts/ge_openfold_evoformer_small_adapter.py` |
| GE direct pair/triangle | `scripts/ge_openfold_adapter.py --module pair\|triangle` | — |
| GE lowered adapter | `scripts/ge_openfold_scenario_adapter.py` (`--plan-json/--auto/--manual-strategy`, label `kge_ge_lowered`) | Same |
| Strict 2x2 matrix driver | `scripts/bench_ai4s_openfold_ge_2x2.py` (24 manual + 4 auto) | Same |
| Validation/perf (ACLNN) | `scripts/bench_ai4s_openfold_attention_real_aclnn.py` | `scripts/bench_ai4s_openfold_evoformer_small_aclnn.py` |

### 7) Build and run examples

```bash
export OF=${OF:-/mnt/workspace/.ai4s_deps}
export CANN=${CANN:-/home/developer/Ascend/cann-9.3.0}
source "$CANN/set_env.sh"

# Build the ACLNN runner
bash cpp/adapters/ai4s/build_openfold_attention_real.sh

# Real-device validation + steady performance
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --warmup 3 --iters 10

# Same-backend ACLNN direct baseline
python3 scripts/bench_ai4s_openfold_attention_real_aclnn.py \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --warmup 3 --iters 10 --direct

# Strict GE 2x2 (first compile the planner to /tmp as in subsection 5)
python3 scripts/bench_ai4s_openfold_ge_2x2.py \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --planner /tmp/openfold_kge_planner_cli \
  --warmup 2 --iters 5 --differential-threshold 1e-5 \
  --cell-timeout-seconds 1800 \
  --out-json /tmp/of_ge_2x2_summary.json
```

The matrix driver creates `<stem>_artifacts/` next to `--out-json` (or use `--out-dir`), containing `json/` (one full cell JSON per cell), `npz/` (per-instance NPZ plus `index.json`) and `logs/` (stdout/stderr).

## Validation and timing protocol

- **Steady (sum of medians)**: post-warmup `steady_median_ms_sum`/`steady_min_ms_sum` in the same process; timing covers **graph execution + stream sync only** (GE: `run_graph_with_stream_async` + `synchronize`). Weight/input setup, GraphBuilder construction, Session/`add_graph`, cleanup, H2D/D2H, output copy and validation are outside timing.
- **Cold**: fresh-process first execution. ACLNN cold is split into `cold_execute_ms` / `cold_sync_ms`; about 500ms is first-time ACLNN operator initialization/loading, not pure model compute. Multi-protein `cold_ms_sum` is dominated by per-group subprocess initialization and is not a pure model-compute cold metric. GE `cold_ms_sum` is the first graph run after graph construction (offline construction excluded).
- **OpenFold GE new/separate metrics** (T5 schema is additive only):
  - `lowering_ms`: Python-side `plan_batches` + `lower_openfold_scenario` planning/batching/lowering host cost (prepare, outside timing);
  - `graph_construct_ms_sum`: one-time Python `GraphBuilder.build_and_reset` construction/reset cost, measured on both direct and lowered. **Correction (O1a/O3)**: T5 lowered's ~363–397ms included the lazy `ge.es` import on the first batch and was **not pure GraphBuilder cost**; O1a separated the import into `ge_es_import_ms` (O3 median ~360.4ms, range 355.3–1856.2ms), and O3 `graph_construct_ms_sum` is 1.31–24.26ms for both direct and lowered. The old T5 numbers remain as historical observations, but this correction governs attribution;
  - `graph_build_ms_sum`: **`Session(...)` creation + `add_graph`** cost, **not** GraphBuilder construction time; **the T5 lowered window may include old `Session` (with out/dev/stream) destruction** (the high T5 lowered individual value of ~700.28–720.59ms is largely affected by this), and O1a separated teardown into `session_teardown_ms_sum` (O3 median ~427.0ms). `graph_build_ms_sum` must therefore be reported separately from `graph_construct_ms_sum` and `session_teardown_ms_sum`;
  - `input_h2d_ms_sum` / `d2h_ms_sum`: input/weight H2D and output readback D2H data movement, outside steady timing;
  - `validation_ms` / `max_abs_err`: validation time and observed maximum error against the OpenFold CPU reference; the adapter's loose internal fail line remains `max_abs_err <= 0.05`; **`0.05` is a threshold, not the measured precision**; the matrix differential gate is direct-vs-lowered `1e-5`;
  - `kge_host_extra_ms`: the **old T5 formula** `(lowering_ms + graph_construct_ms)_lowered − graph_construct_ms_direct` (365–415ms) was computed before O1a's `disjoint_top_level_v2` correction and **is not an attribution basis**. Starting with O3/O4 it is the difference of top-level disjoint `host_prepare_ms` windows (KGE: `planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`; direct: `graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`); nested diagnostics are not summed again, and Host prepare must not be added to steady. See [OpenFold GE Orchestration Benefit](openfold-ge-orchestration.md) and the [OF-GE-Orch report (English)](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md).
- **Same-backend comparison**: ACLNN direct baseline vs KGE+ACLNN; GE **direct (`ge_direct_baseline`) vs KGE+GE lowered (`kge_ge_lowered`)**, now two independent code paths. Cross-backend numbers are coverage references only and must not be attributed to framework gains.
- **Reproduction parameters**: the strict 2x2 uniformly uses `--warmup 2 --iters 5` and a 1800s cell timeout; older single-protein tables mostly used `warmup=3, iters=10`; note the protocol difference when citing them.

## Strict OF-GE-2x2 matrix (T5 authoritative results, CANN 9.3.0)

This section is the current authoritative GE result and supersedes all older unlabeled GE tables below.

- Evidence schema: `of_ge_2x2_matrix_v1`; `generated_at_utc=2026-12-31T08:03:21.001638+00:00`; strict matrix `ok=true`, `strict_2x2_ok=true`, `case_ok=true`, `differential_ok=true`, `auto_differential_ok=true`, with `expected_cells=28`, `passed_cells=28`, `failed_cells=0`.
- Code revision: commit `2c3032d763c8e37dba46c3368fde4cdebfcac11c` (full SHA; summary JSON itself has no explicit git SHA field — identity is jointly established by the release snapshot path, the full SHA in the snapshot's `RELEASE.txt`, and matching worktree/snapshot script hashes).
- Environment: CANN 9.3.0, inner version `V100R001C13B066` (`/home/developer/Ascend/cann-9.3.0`); devices `/dev/davinci12`, `/dev/davinci13`; `npu-smi 25.5.5` reports Ascend910; Python 3.12.9, numpy 2.5.5, torch 2.10.0+cpu, torch_npu 2.10.0.post7.
- Fixed workload: fixture `/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl` (repo-relative `tests/test_data/features.pkl`), lengths `59,59,48,48,32,32`, warmup=2, iters=5, differential threshold `1e-5`, cell timeout 1800s.
- Canonical source/evidence root: the real-device run root is `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/src`, with the planner at the sibling `releases/2c3032d/openfold_kge_planner_cli`; raw JSON/NPZ/log evidence lives outside git under `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean/` (`json/`=28, `npz/`=168, `logs/`=28×2).
- Summary hashes: `summary.json` (280660 bytes) sha256 `82efbe473741426de87ec25910157210fb636a24a2279aee0e09f545136da620`; `summary.md` (6597 bytes) sha256 `c68a0701e3c46799758ed18cc574a8301f6550226b875e8ee14016490ab0fcc4`. The formal bilingual validation reports are `reports/openfold_ge_2x2_validation.md` and `reports/en/openfold_ge_2x2_validation.md` in the repository.

Coverage: 4 modules (`pair`, `triangle`, `attention`, `evoformer_small`) × 3 strategies (`individual`, `grouped_by_length`, `padded_batch`) × direct/lowered = **24 manual cells**, plus **4 lowered auto cells**, for **28/28 passed**. All 28 cells have `rc=0` and `validation_ok=1`, with no timeout and no stdout-JSON fallback. The 12 direct cell JSONs carry `path=ge_direct_baseline`, `progressive_plan_verified=0`, `kge_bound=0`; the 16 lowered cells (12 manual + 4 auto) carry `path=kge_ge_lowered`, `progressive_plan_verified=1`, `kge_bound=1`. Note that top-level summary `cells[].path` uses the short labels `direct`/`lowered`; the full path labels live inside each `json/<cell>.json`.

### 24 manual cells: direct vs lowered

Every row has `rc=0` and `validation_ok=1`. `diff` is the per-instance NPZ `max_abs_diff` for same-strategy direct-vs-lowered (the 12 manual differential groups each compare 6 NPZ instances with threshold `1e-5`, and all group-structure comparisons pass). Timing units are ms; steady/construct are sums across groups.

| Module | Strategy | direct steady | direct construct | lowered steady | lowered construct | lowering | direct↔lowered diff |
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

### 4 lowered auto cells

For `--auto`, the lowered scenario adapter calls the planner to select the strategy; all four modules selected `padded_batch` in this run, consistent with `planner.mapped_strategy`. Each auto differential group also compares 6 NPZ instances (**qualifier: this is the T5 matrix driver behavior at the `2c3032d` historical snapshot** — auto currently does not run an extra group-structure comparison; see "Known residual items" M5, and that T5 follow-up remains open. The later OF-GE-Orch driver runs group-structure comparison for both manual and auto differentials through `build_differential_entry()`; the formal OF-GE-Orch evidence is 80/80 `structure_ok=true` across all 80 differentials (60 manual + 20 auto; auto is 20/20), but that belongs to OF-GE-Orch evidence and must not be read back as T5 matrix auto having gained structure comparison).

| Module | Auto-selected strategy | steady | validation | CPU reference max error | auto direct↔lowered diff |
|---|---|---:|---:|---:|---:|
| pair | padded_batch | 0.1846 | 1 | 5.085021257400513e-07 | 0.0 |
| triangle | padded_batch | 0.2659 | 1 | 5.047768354415894e-07 | 0.0 |
| attention | padded_batch | 0.8498 | 1 | 5.066394805908203e-07 | 0.0 |
| evoformer_small | padded_batch | 0.3432 | 1 | 3.814697265625e-06 | 0.0 |

### Differential, precision and timing interpretation

- **Direct↔lowered differential**: the 12 manual differential groups cover 72 instance comparisons in total and the 4 auto groups cover 24, all with `max_abs_diff=0.0` (FP32, same operator set) against threshold `1e-5`; the manual groups additionally pass all group-count and per-group B/N/instance structure comparisons.
- **Observed error vs the CPU reference**: pair `5.085021257400513e-07`, triangle `5.047768354415894e-07`, attention `5.066394805908203e-07`, evoformer_small `3.814697265625e-06`, all far below the differential gate `1e-5` and below the adapter's loose internal fail line `0.05`; `0.05` is not a precision claim.
- **Steady parity**: for the same module/strategy, direct and lowered steady median sums agree (differences within measurement noise), showing the shared lowering adds no steady-state runtime gain or regression. The steady decrease from individual to grouped/padded (e.g. pair `0.97→0.48→0.19ms`, attention `1.94→1.14→0.88ms`) is a **strategy gain from relation grouping/batching reducing the number of execution groups**, not a lowering runtime gain.
- **One-time host cost (correction)**: T5 lowered `graph_construct_ms_sum` (~363–397ms) included the lazy `ge.es` import on the first batch and was **not pure GraphBuilder build/reset cost**; the lowered window for individual `graph_build_ms_sum` (Session + `add_graph`, ~700.28–720.59ms) may include old Session destruction. Both are per-process one-time prepare costs and **must not be read as a steady-state performance regression**; O1a reports `ge_es_import_ms` and `session_teardown_ms_sum` separately, and the old `kge_host_extra_ms` is not an attribution basis before O1a's `disjoint_top_level_v2` correction. `lowering_ms` is about 2.35–43.49ms and `input_h2d_ms_sum`/`d2h_ms_sum` are data movement, also outside steady.
- **Coverage limits**: the real-device run covers only the fixed lengths `59,59,48,48,32,32` with `warmup=2, iters=5`; it cannot be extrapolated to arbitrary lengths or warmup settings. A13 boundaries (`N=1`, `[59,8]`, all-unique-length e2e, etc.) are outside the T5 28 cells.

### Orchestration benefit experiment (OF-GE-Orch, O3 real device / O4 documentation)

- New page: [OpenFold GE Orchestration Benefit](openfold-ge-orchestration.md); reports: [English report `reports/en/openfold_ge_orch_benefit.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md), [Chinese report `reports/openfold_ge_orch_benefit.md` (中文)](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md); design protocol (Chinese-only): [`docs/design/of_ge_orchestration_benefit.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/docs/design/of_ge_orchestration_benefit.md).
- On CANN 9.3.0 (`/dev/davinci4,5`), the run completed 4 modules × 7 variants × 5 ABBA rounds = 140 cells and 80 differentials (480 direct↔lowered NPZ file pairs / 3,360 array-level numeric comparisons, direct-vs-lowered `max_abs_diff=0.0`). Findings: same-strategy lowering vs direct is output-equivalent and at steady parity; KGE auto selected `padded_batch` in 20/20 auto cells with round-median decision regret near zero, but n=5 is low-confidence and does not prove a robust speedup; the ~2×/6× grouped/padded physical grouping gain is equally available with manual direct strategies and **must not be attributed to KGE orchestration**; Host prepare, cold, H2D/D2H, and validation must not be added to steady.
- Clarifications: T5 `graph_construct_ms_sum` (~363–397ms) included the lazy `ge.es` import on the first batch and was not pure GraphBuilder cost; the T5 lowered `graph_build_ms_sum` window may include old Session destruction; the old `kge_host_extra_ms` (T5 365–415ms estimate) is not an attribution basis before O1a's `disjoint_top_level_v2` correction.

## Historical pre-T5 module observations (not strict 2x2)

> The tables in this section predate T5 and use the earlier harness/schema (the earlier CANN 9.2.0 live-report environment and legacy adapter timing fields). They are **not** the T5 strict direct/lowered 2x2. The legacy GE numbers are uniformly relabeled under "Historical pre-T5 GE observations" below; the authoritative current GE result is the T5 section above. ACLNN/PyTorch/CPU tables are retained as historical ACLNN evidence and must not be mixed with T5 CANN 9.3.0 numbers.

### PairTransition / TriangleMultiplicationOutgoing (historical multi-backend table)

Real OpenFold modules (N=59), multi-protein `[59,59,48,48,32,32]`, formal ScenarioPlan + ACLNN batch/mask execution; all validations pass (max_err≤1e-8). The table below is the pre-T5 runtime multi-protein comparison (FP32, ms/iter, sum of per-group steady); **the two GE columns were moved to "Historical pre-T5 GE observations"**:

| Module | Strategy | PyTorch/torch_npu baseline | KGE+PyTorch | ACLNN baseline (old harness) | KGE+ACLNN |
|---|---|---:|---:|---:|---:|
| PairTransition | individual | 2.116 | 2.116 | 3.797 | 3.797 |
| PairTransition | grouped_by_length | 2.116 | 1.609 | 3.797 | 4.062 |
| PairTransition | padded_batch | 2.116 | **0.873** | 3.797 | **0.711** |
| TriangleMultiplicationOutgoing | individual | 4.326 | 4.326 | 9.950 | 9.950 |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326 | 2.759 | 9.950 | 7.016 |
| TriangleMultiplicationOutgoing | padded_batch | 4.326 | **1.326** | 9.950 | **4.815** |

Notes (scope caveats):

- The "ACLNN baseline" and "KGE+ACLNN" columns above are same-runner-family comparisons under the old multi-protein harness; **the independent ACLNN direct manual baseline for Pair/Triangle is still missing from strict matrix coverage (pending)**. These columns must not be described as a completed independent ACLNN direct 2x2.
- Historical GE multi-protein validation for Pair/Triangle was max_err≈1e-6 (old observation); PyTorch/ACLNN/GE are different backend implementations, so compare performance only within the same backend column.

### TriangleAttention (historical ACLNN evidence)

Real OpenFold `TriangleAttention` (`c_in=16, c_hidden=4, no_heads=4`, 28 primitives; template/HandlerRegistry/ScenarioPlan/ACLNN/GE integrated). Single protein `N=59`, FP32, `warmup=3, iters=10` (pre-T5):

| Path | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 511.69 | 8.99 | 8.44 | max_err=1.49e-8, ok |
| ACLNN direct baseline | 515.30 | 8.58 | 8.53 | max_err=1.49e-8, ok |

Multi-protein `[59,59,48,48,32,32]`, ACLNN same backend (FP32, `warmup=2, iters=5`; `cold_ms_sum` includes per-group fresh-process ACLNN init; pre-T5):

| Path/strategy | groups | steady median sum | steady min sum | cold sum | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline (individual) | 6 | 43.72ms | 39.95ms | 3074.51ms | 1.49e-8, ok |
| KGE+ACLNN individual | 6 | 45.39ms | 41.73ms | 3076.97ms | 1.49e-8, ok |
| KGE+ACLNN grouped_by_length | 3 | 35.98ms | 35.90ms | 1549.22ms | 1.49e-8, ok |
| KGE+ACLNN padded_batch | 1 | **33.20ms** | **33.11ms** | **537.94ms** | 1.49e-8, ok |

### EvoformerSmallStack (historical ACLNN evidence)

Simplified 21-primitive pair-attention + MLP stack built from OpenFold `LayerNorm`/`Linear` primitives (not full EvoformerBlock). `N=59, B=1, C=16, Ch=8`, FP32, `warmup=3, iters=10` (pre-T5):

| Path | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| ACLNN interpreter | 503.03 | 4.47 | 4.46 | max_err=3.81e-6, ok |
| ACLNN direct baseline | 514.69 | 4.48 | 4.47 | max_err=3.81e-6, ok |

Multi-protein ACLNN same backend (`warmup=2, iters=5`, pre-T5):

| Path/strategy | groups | steady median sum | steady min sum | cold sum | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline (individual) | 6 | 22.36ms | 22.30ms | 3033.14ms | 3.81e-6, ok |
| KGE+ACLNN individual | 6 | 22.41ms | 22.33ms | 3038.05ms | 3.81e-6, ok |
| KGE+ACLNN grouped_by_length | 3 | 17.43ms | 16.48ms | 1514.39ms | 3.81e-6, ok |
| KGE+ACLNN padded_batch | 1 | **9.97ms** | **9.93ms** | **530.68ms** | 3.81e-6, ok |

### Historical pre-T5 GE observations (legacy harness/schema, not strict 2x2)

The numbers below come from the pre-T5 standalone GE ES GraphBuilder adapters, whose timing fields and matrix schema differ from T5. At that time **there was no shared GE lowering automatically generated from ScenarioPlan, and no independent direct-vs-lowered two-path differential**, so these "GE baseline / KGE+GE" columns cannot be treated as strict 2x2 results; they are retained only as historical trends. The authoritative current GE data is the T5 section.

Pair/Triangle legacy GE multi-protein columns (from the historical multi-backend table above; `-` means no independently measured KGE+GE individual existed then):

| Module | Strategy | Legacy GE baseline steady | Legacy "KGE+GE" steady |
|---|---|---:|---:|
| PairTransition | individual | 2.502 | - |
| PairTransition | grouped_by_length | 2.502 | 2.319 |
| PairTransition | padded_batch | 2.502 | **0.944** |
| TriangleMultiplicationOutgoing | individual | 2.562 | - |
| TriangleMultiplicationOutgoing | grouped_by_length | 2.562 | 1.860 |
| TriangleMultiplicationOutgoing | padded_batch | 2.562 | **1.099** |

TriangleAttention legacy GE multi-protein (`iters=5`; `cold` is first graph run after graph build; `graph_build` reported separately):

| Strategy | groups | steady median sum | steady min sum | cold sum | graph build sum | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.562ms | 4.678ms | 1897.96ms | 98.15ms | 5.07e-7, ok |
| KGE+GE grouped_by_length | 3 | 2.784ms | 2.399ms | 611.78ms | 9.17ms | 5.07e-7, ok |
| KGE+GE padded_batch | 1 | **0.932ms** | **0.926ms** | **222.76ms** | **2.73ms** | 5.07e-7, ok |

EvoformerSmallStack legacy GE multi-protein (`iters=5`):

| Strategy | groups | steady median sum | steady min sum | cold sum | graph build sum | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.553ms | 4.841ms | 2284.11ms | 234.03ms | 3.81e-6, ok |
| KGE+GE grouped_by_length | 3 | 2.785ms | 2.409ms | 528.80ms | 9.61ms | 3.81e-6, ok |
| KGE+GE padded_batch | 1 | **0.930ms** | **0.782ms** | **179.22ms** | **2.73ms** | 3.81e-6, ok |

There are also pre-T5 single-protein GE adapter observations: TriangleAttention steady about `0.97–1.02ms` (max_err=5.07e-7) and EvoformerSmallStack steady about `0.93ms` (max_err=3.81e-6); these are likewise legacy single-path data.

### Note on individual and GE baseline definitions

- **ACLNN direct baseline (individual)**: bypasses ScenarioPlan/PrimitiveInterpreter and directly calls the ACLNN op sequence per protein.
- **KGE+ACLNN individual**: the same per-protein individual grouping, but through ScenarioPlan → PrimitiveInterpreter → HandlerRegistry. Because no grouping/batching/fusion occurs, being close to the direct baseline is expected (measured difference ≈0.2%–3.8%, due to small interpreter overhead and measurement noise; this is not an orchestration gain). Grouped/padded are the strategy gains.
- **GE (from T5 onward)**: an independent **GE direct baseline** (legacy adapters `build_graph`, `ge_direct_baseline`) and **KGE+GE lowered** (ScenarioPlan JSON → `lower_openfold_scenario` → scenario adapter, `kge_ge_lowered`) now both exist and pass per-strategy differential in the strict matrix. The old warning that "pre-T5 GE individual and the supposed KGE+GE individual used the same code path and the same number must not be duplicated as two rows" is retained only as a **historical note** and no longer applies to the current two paths.
- **Still pending**: the independent **ACLNN direct** manual baseline for Pair/Triangle is not yet in strict 2x2 coverage; the old "ACLNN baseline" column does not close that gap.

## KGE-bound strategy planning latency: auto planning + verification + cache

The KGE-bound planner (`cpp/adapters/ai4s/openfold_kge_planner.hpp` / `openfold_kge_planner_cli.cpp`): callers pass only `module + lengths`, never individual/grouped/padded. The planner builds formal ScenarioPlans for all three candidates from templates, verifies each, selects via an adapter CostModel, and uses an in-process plan cache. The same CLI can export the selected plan via `--dump-plan-json` for GE lowering (see subsection 5).

Results (host CPU planner, `repeat=1000`; cold = first build/verify of 3 candidates + selection; cache hit = median repeated query on the same input; pre-T5 host data):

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
- Fixture cold planning is about 1.0–1.4ms (relative to 33ms/10ms execution); plan cache hit is about 0.6–0.7µs, negligible when amortized;
- CostModel constants are adapter-calibrated; `estimated_ms` is an estimate, not measured execution. This experiment shows automatic planning/cache overhead is small and strategy is not hardcoded, not universal optimality over all length distributions.

Reproduction (either option):

```bash
# Legacy benchmark script (wraps build + bench)
bash cpp/adapters/ai4s/build_openfold_kge_planner.sh && \
  python3 scripts/bench_ai4s_openfold_kge_bound.py --repeat 1000

# Or use the planner CLI compiled under /tmp directly
/tmp/openfold_kge_planner_cli --module OpenFoldTriangleAttention \
  --lengths 59,59,48,48,32,32 --repeat 1000
```

### Auto-planned ACLNN / GE execution (pass only lengths)

The ACLNN multi runners (`bench_ai4s_openfold_attention_multi_aclnn.py` / `bench_ai4s_openfold_evoformer_small_multi_aclnn.py`) support `--auto`: the script asks the KGE planner for the strategy (no strategy argument is passed by the script) and executes the selected grouping. **Current GE `--auto` is provided by the lowered `ge_openfold_scenario_adapter.py --auto`** (internally `run_planner` exports plan JSON → lowering → graph build). The three legacy GE adapters are the direct baseline and have **no** `--auto` flag; in the strict matrix the direct side is driven with a fixed `--manual-strategy`.

The auto-execution table below is a pre-T5 result (fixture `[59,59,48,48,32,32]`, FP32, ACLNN `warmup=2, iters=5`, legacy GE adapter `iters=5`; **the GE rows come from the old single-path harness and were not rerun in T5**; the authoritative current GE auto results are the 4 T5 auto cells):

| Backend / module | Planner auto-selection | Steady sum | plan cold + steady | validation | kge_bound |
|---|---|---:|---:|---:|---:|
| ACLNN / TriangleAttention | padded_batch | 35.904ms | 37.215ms | max_err=1.49e-8, ok | 1 |
| ACLNN / EvoformerSmallStack | padded_batch | 9.805ms | 10.745ms | max_err=3.81e-6, ok | 1 |
| GE (legacy harness) / TriangleAttention | padded_batch | 0.855ms | 2.166ms | max_err=5.07e-7, ok | 1 |
| GE (legacy harness) / EvoformerSmallStack | padded_batch | 0.350ms | 1.285ms | max_err=3.81e-6, ok | 1 |

Dynamic input check (ACLNN TriangleAttention, `[59,59,8,8,8,8]`): the planner automatically switches to `grouped_by_length`; execution runs groups=2, steady 19.655ms, validation ok. This confirms strategy selection comes from the KGE planner rather than a hardcoded script.

A copyable single-cell command for current GE `--auto`:

```bash
python3 scripts/ge_openfold_scenario_adapter.py \
  --module attention --auto \
  --planner /tmp/openfold_kge_planner_cli \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --warmup 2 --iters 5
```

### Same-strategy manual baseline and KGE planning/cache/verifier net value (pre-T5 historical)

The table below is a pre-T5 legacy-harness result (fixture `[59,59,48,48,32,32]`, FP32; ACLNN uses `--direct`, GE uses the same legacy adapter with a fixed strategy; **the GE rows are not the T5 direct/lowered two paths**):

| Backend/module | Manual same-strategy steady | KGE auto exec steady | KGE plan cold | KGE plan cache hit | KGE auto cold e2e (plan+exec) | KGE auto cache-hit e2e |
|---|---:|---:|---:|---:|---:|---:|
| ACLNN TriangleAttention / padded_batch | 35.351ms | 34.938ms | 1.294ms | 0.0015ms | 36.232ms | 34.939ms |
| ACLNN EvoformerSmallStack / padded_batch | 9.604ms | 9.850ms | 0.940ms | 0.0014ms | 10.790ms | 9.851ms |
| GE TriangleAttention / padded_batch (legacy) | 0.873ms | 0.868ms | 1.294ms | 0.0015ms | 2.161ms | 0.869ms |
| GE EvoformerSmallStack / padded_batch (legacy) | 0.344ms | 0.348ms | 0.940ms | 0.0014ms | 1.288ms | 0.349ms |

Conclusions (net-value separation, still valid):

- For the same strategy, KGE execution is flat vs the manual baseline (within measurement noise/small interpreter overhead); there is **no independent runtime speedup**. The grouped/padded speedup comes from the strategy itself. The T5 strict direct/lowered differential further confirms steady parity on two independent GE paths (all diffs 0.0).
- The KGE-bound net cost is **about 0.7–1.3ms for first-time planning/verifier on a new input**; after a plan-cache hit it is about **0.001ms** and amortizes. On the T5 lowered path there are also one-time host costs (see the timing protocol; T5 attribution was corrected by O1a: the first-batch construct included the lazy `ge.es` import, and the old `kge_host_extra_ms` is not an attribution basis before `disjoint_top_level_v2`), likewise outside steady; the O3 OF-GE-Orch experiment shows current `kge_host_extra_ms` medians are positive (about +9 to +77ms).
- KGE-bound value is not "faster at the same strategy" but **automatic legal-strategy selection, 3-candidate ScenarioPlan verification, cache reuse, formal plan-JSON fingerprint gating and removing hardcoded strategies from scenario scripts**. This is what the data supports; it must not be overstated as a same-strategy runtime gain.

### Dynamic-input / plan-cache amortized end-to-end latency table (pre-T5 historical)

`scripts/bench_ai4s_openfold_kge_bound_e2e.py` uses one planner process for the dynamic length sequence `[fixture, fixture, varied, varied, changed, changed]` (3 cache hits, 3 new plans); execution latency is the warmed runner steady median sum per unique input; `e2e_ms = plan_ms + exec_steady_ms` (excluding ACLNN cold initialization/H2D etc.). The table below is pre-T5 and **the GE numbers were not rerun in T5**. The current GE e2e route exports a plan via `kge_ge_lowering.run_planner(... dump_plan_json=...)` and then calls `ge_openfold_scenario_adapter.py --plan-json --planner`; the file no longer uses the legacy GE attention/evo adapters or the old GE `--auto`.

| Backend/module | Requests | cache hits | plan total | exec total | e2e total | avg e2e/request | validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACLNN TriangleAttention | 6 | 3 | 3.098ms | 152.512ms | 155.609ms | 25.935ms | ok |
| GE TriangleAttention (legacy harness) | 6 | 3 | 3.098ms | 4.215ms | 7.313ms | 1.219ms | ok |
| ACLNN EvoformerSmallStack | 6 | 3 | 2.243ms | 49.043ms | 51.287ms | 8.548ms | ok |
| GE EvoformerSmallStack (legacy harness) | 6 | 3 | 2.243ms | 2.287ms | 4.530ms | 0.755ms | ok |

Key observations (ACLNN TriangleAttention):

- Fixture first request: plan 1.294ms + exec 34.938ms = e2e 36.232ms; repeat with cache hit: plan 0.0015ms + exec 34.938ms = e2e 34.939ms.
- Switch to varied `[59,59,8,8,8,8]`: planner automatically selects grouped_by_length; cold plan 1.133ms, exec 18.629ms (second request plan 0.0013ms).
- Switch to `[48,48,32,32]`: automatically selects padded_batch; cold plan 0.667ms, exec 22.689ms.
- All requests pass validation; plan cache reduces repeated-input planning cost to about 0.001ms.

Current e2e reproduction command (first compile the planner to `/tmp` as in subsection 5):

```bash
python3 scripts/bench_ai4s_openfold_kge_bound_e2e.py \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --planner /tmp/openfold_kge_planner_cli \
  --backends ge,aclnn --warmup 2 --iters 5
```

## Conclusions and boundaries

- **T5 strict OF-GE-2x2 (current authoritative result)**: 4 modules × 3 strategies × direct/lowered = 24 manual cells plus 4 lowered auto cells, **28/28 passed, failed=0**, all rc=0 and validation=1. The 12 manual differential groups and 4 auto differential groups (6 NPZ instances each) have direct-vs-lowered `max_abs_diff=0.0` (gate `1e-5`), and all manual structure comparisons pass.
- **Steady parity**: same-strategy GE direct (`ge_direct_baseline`) and KGE+GE lowered (`kge_ge_lowered`) steady times agree; the grouped/padded steady decrease is a **strategy gain** from relation grouping/batching, not a lowering runtime speedup.
- **One-time costs reported separately (with T5 correction)**: T5 lowered `graph_construct_ms` (~363–397ms) included the lazy `ge.es` import on the first batch (not pure GraphBuilder cost); the lowered individual `graph_build_ms` (Session + `add_graph`, ~700–721ms) window may include old Session destruction; both, together with `lowering_ms` and H2D/D2H, are outside steady timing and must not be read as a steady regression. O1a reports import and Session teardown separately, and the old `kge_host_extra_ms` is not an attribution basis before `disjoint_top_level_v2`; see [OpenFold GE Orchestration Benefit](openfold-ge-orchestration.md).
- For single-protein dense ACLNN modules, PrimitiveInterpreter/HandlerRegistry overhead is ≈0.3%; no significant single-protein orchestration gain. Historical multi-protein ACLNN grouped/padded gains vs direct individual (TriangleAttention ≈1.21×/1.32×, EvoformerSmallStack ≈1.28×/2.24×) come from grouping/batching and fewer execution groups, not faster backend kernels; cross-backend numbers must not be attributed to orchestration gains.
- **Coverage boundaries**: T5 used the fixed fixture lengths `59,59,48,48,32,32`, `warmup=2, iters=5`, CANN 9.3.0/Ascend910 (`/dev/davinci12,13`). A13 boundaries (`N=1`, `[59,8]`, all-unique-length e2e), arbitrary-length generalization, and same-process sequence e2e/cold/H2D remain uncovered; the independent Pair/Triangle ACLNN direct manual baseline is still pending.
- EvoformerSmallStack is a simplified validation module; full OpenFold EvoformerBlock/Stack and the full AF2 pipeline are not covered.

## Known residual items and documentation caveats (T5 adversarial review)

The independent T5 adversarial review verdict was SHIP (blocker=0, major=0, minor=5, nit=5). The following are non-blocking residuals/follow-ups; they do not affect the 28 real-device cells and should be known when citing the numbers:

- **M1 defense in depth**: F2 reshape/linear-flatten semantic tags and shape propagation can be hardened (propagate MatMul/LayerNorm output shapes, reject unknown semantics directly, add tag-strip/unflatten counterexamples). Production lowering always emits the tag and all current real descriptors pass.
- **M2 latent e2e result-key mapping**: `bench_ai4s_openfold_kge_bound_e2e.py` indexes `results` by the planner `mapped_strategy`, while the adapter keys results by the actual `strategy_inferred`; this can trigger when grouped degenerates to individual under all-unique lengths. The default e2e fixture has repeated lengths per sequence, so it does not trigger now; the follow-up is to prefer `lowering.strategy_inferred` and add unique-length vector tests.
- **M3 negative-test depth**: matrix negative cases currently live mainly at helper/monkeypatch level; a real `run_matrix` with a fake adapter covering hung-subprocess timeout/missing cell JSON end-to-end exit 1 is still missing. The driver itself fails closed.
- **M4 pair/triangle adapter exit code**: `ge_openfold_adapter.py` may still return rc=0 after writing JSON when validation fails (the attention/evo adapters already exit 1 based on `validation_ok`). The strict matrix independently checks JSON `validation_ok==1` and this was not triggered in the run; align the exit code later. **[Follow-up status note (S1-DOC erratum; the T5 historical record is not rewritten)]** The above is the historical issue at the T5 `2c3032d` snapshot. The later O2-M3/O2-F1 work unified `_validation_exit()` in all three direct adapters (`ge_openfold_adapter.py`, `ge_openfold_attention_adapter.py`, `ge_openfold_evoformer_small_adapter.py`): when the top-level `validation_ok` is explicitly false/0, they print `validation failed: ...` to stderr after writing JSON and exit rc=1; H16 (`test_direct_adapter_validation_exit`) covers this contract.
- **M5 no auto structure comparison**: the manual differential calls `compare_group_structure`, while the auto differential currently does only NPZ comparison and no extra group-structure comparison. The 4 auto NPZ/JSON structures are consistent this run; auto should reuse the structure comparison later. **[Follow-up status note (distinguish by driver)]** This item is specific to the T5 matrix driver (`bench_ai4s_openfold_ge_2x2.py`); its auto-structure follow-up remains open, and T5 matrix auto must not be described as structurally compared. In the later OF-GE-Orch driver (`bench_ai4s_openfold_ge_orch.py`), both manual and auto differentials run group-structure comparison through `build_differential_entry()`, and the formal OF-GE-Orch evidence is 80/80 `structure_ok=true` (see [OpenFold GE Orchestration Benefit](openfold-ge-orchestration.md)); that result is not part of the T5 matrix.
- **N1 short labels**: top-level summary `cells[].path` is `direct`/`lowered`; the full labels `ge_direct_baseline`/`kge_ge_lowered` are in the cell JSON. Both should be stated when citing.
- **N2 `plan_ok` is always true**: an illegal plan raises during `run_matrix`; this field alone cannot prove plan re-verification. The real gates are cell labels/`plan.gate`/fingerprint checks.
- **N3 NPZ comparator ignores dtype**: it compares only keys/shapes/values; everything is float32 this run. A dtype gate can be added later.
- **N4 unconditional PASS string**: the `preflight_exit2=1` PASS text in `test_openfold_ge_2x2_matrix.py` is printed unconditionally; that branch actually runs only on hosts without `/dev/davinci*` (it did run in the review environment).
- **N5 no explicit SHA in summary**: `summary.json` carries no git SHA; this page and the formal report state the full commit `2c3032d763c8e37dba46c3368fde4cdebfcac11c` explicitly, and raw evidence remains outside the git repository.

## Key files

- Templates/plans: `cpp/adapters/ai4s/ai4s_templates.hpp`, `openfold_attention_plan.hpp`
- ScenarioPlan JSON / planner: `cpp/kge/core/scenario_plan_json.hpp`, `cpp/adapters/ai4s/openfold_kge_planner.hpp`, `cpp/adapters/ai4s/openfold_kge_planner_cli.cpp`, `cpp/adapters/ai4s/test_openfold_kge_planner.cpp`, `cpp/kge/core/tests/test_scenario_plan_json.cpp`
- Python GE lowering and lowered adapter: `scripts/kge_ge_lowering.py`, `scripts/ge_openfold_scenario_adapter.py`, `scripts/test_openfold_ge_lowering.py`, `scripts/test_openfold_ge_build.py`
- GE direct baseline adapters: `scripts/ge_openfold_adapter.py` (pair/triangle), `scripts/ge_openfold_attention_adapter.py`, `scripts/ge_openfold_evoformer_small_adapter.py`
- Strict matrix/e2e drivers and tests: `scripts/bench_ai4s_openfold_ge_2x2.py`, `scripts/test_openfold_ge_2x2_matrix.py`, `scripts/bench_ai4s_openfold_kge_bound_e2e.py`
- ACLNN handlers/runners: `openfold_handlers.hpp`, `openfold_attention_*`, `openfold_evoformer_small_*`, `kge_openfold_runner.cpp`, `kge_openfold_attention_real_runner.cpp`, `kge_evoformer_small_runner.cpp`
- Validation/performance scripts: `scripts/bench_ai4s_openfold_*.py`
