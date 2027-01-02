# kge-lang: Relation-Centric Host Orchestration

KGE-LANG is a **progressive, relation-centric host orchestration framework**: model execution is expressed as verifiable relations/primitives, then planned, validated, verified, cached and dispatched through templates, ScenarioPlans and HandlerRegistry before lowering to ACLNN/GE.

The goal is not faster backend kernels, but making **KGE-bound relation orchestration strategies** (auto planning, legality verification, reuse, scheduling, cross-backend plans) expressible, verifiable and reproducible. Generic grouped/padded batching is a strategy baseline, not framework gain.

## Current capabilities

- Progressive hierarchy: `PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)`;
- `PrimitiveInterpreter` + `HandlerRegistry` + `ModuleTemplateRegistry`;
- Core/adapter separation:
  - `cpp/kge/core/`: relation schema, planning, template registry, interpreter, handler registry, cache/cost foundations;
  - `cpp/kge/backends/aclnn/`: shared ACLNN backend;
  - `cpp/adapters/ai4s/`: OpenFold/GNO AI4S adapters;
  - `cpp/adapters/qwen/`: MoE/KV/Beam;
- ACLNN/GE paths, ScenarioPlan/template verification, fail-closed missing-handler checks;
- FP32 Cold/Steady protocol: warmup/iters, direct baseline, split cold execute/sync, separate GE graph build, validation outside timing.

## Current progress (OpenFold KGE-bound)

Completed:

- Real OpenFold modules validated on ACLNN/GE:
  - `PairTransition`, `TriangleMultiplicationOutgoing`;
  - `TriangleAttention` (28 primitives);
  - `EvoformerSmallStack` (21 primitives, simplified stack; not full EvoformerBlock);
- `features.pkl` real-device validation, `max_err` around 1e-8–1e-6;
- KGE-bound planner (`openfold_kge_planner.hpp`):
  - callers pass only `module + lengths`; planner builds/verifies individual/grouped/padded candidate ScenarioPlans;
  - CostModel selects strategy, plan cache hit about 0.001ms; first planning/verification about 0.7–1.4ms;
  - fixture selects padded; `[59,59,8,8,8,8]` switches to grouped, proving it is not hardcoded;
- Auto-planned execution (`--auto`) drives ACLNN/GE; dynamic-input/plan-cache amortized e2e table recorded;
- Same-strategy manual baseline comparison: same-strategy KGE execution is flat vs manual; no independent runtime speedup. KGE-bound net value is automatic selection, verification and cache reuse, not same-strategy speedup;
- The OF-GE-2x2 strict matrix is complete at `2c3032d` and passed independent review: 4 modules × 3 strategies × direct/lowered = 24 cells, plus 4 auto cells; 28/28 passed, and both the 12 manual and 4 auto NPZ differentials were 0.0 on CANN 9.3.0. See the [OF-GE-2x2 validation report](reports/en/openfold_ge_2x2_validation.md);
- **OF-GE-Orch (OpenFold GE orchestration benefit attribution, CANN 9.3.0, five ABBA rounds; evidence run `orch-full-20270101T0632Z-a4d78ae`)**: 4 modules × 7 variants × 5 rounds = **140 cells**, **80 differentials**, **480 direct-vs-lowered NPZ file pairs** (direct/lowered diff **0.0**, 80/80 `structure_ok=true`); the O5 final review verdict is **PASS** (open blocker/major/minor = 0/0/0 after O5-F1). Same-strategy **steady parity** holds; the ~2x/6x grouped/padded decrease is a physical grouping strategy gain equally available with manual direct strategies and is **not KGE-attributable**, while median KGE Host prepare is positive (about +9 to +77ms, a cost, not a gain). The workload is a fixed six-instance fixture (lengths `59,59,48,48,32,32`) plus four small real modules; it **cannot be extrapolated to full OpenFold/AlphaFold end-to-end and no KGE-specific E2E speedup is claimed**; plan/graph/session cache and async overlap (`kge_ge_cached_async`) were not implemented or validated in this run. See the Pages scenario page <https://xuefenghao5121.github.io/kge-lang/scenarios/openfold-ge-orchestration/>, the [English report](reports/en/openfold_ge_orch_benefit.md), the [Chinese report (中文)](reports/openfold_ge_orch_benefit.md), and the [O5 final review (Chinese-only)](reports/orca_of_ge_orch_o5_final_review.md);
- Chinese/English docmd reorganized with code walkthroughs, results and boundaries; `website/scripts/check-doc-links.mjs` adds zero-dependency gates for source-tree links/zh-en parity and built-site links.

Boundaries / pending:

- GE now has two reviewable paths: the legacy GE direct baseline (`ge_direct_baseline`) and ScenarioPlan JSON → shared lowering → KGE+GE lowered adapter (`kge_ge_lowered`, including individual). Remaining work includes A13 boundary lengths, all-unique-length e2e coverage, and auto group-structure comparison;
- CostModel constants are adapter-calibrated; dynamic incremental relation plans (partial reuse/persistent cache) are pending;
- The strict 2×2 matrix now covers all three strategies on the fixed six-length fixture; coverage still needs A13 boundary lengths, more/all-unique inputs, and isolated verifier/planning/cache metrics;
- GNO/MoE/KV/Beam shared HandlerRegistry + PrimitiveInterpreter migration is pending;
- GNO GE coverage and dynamic-topology incremental plan are pending;
- Full OpenFold EvoformerBlock/Stack and full AF2 pipeline are out of scope;
- Current runtime has an FP32 ACLNN/PyTorch MatMul `sync_wait` anomaly; current-runtime tables are provisional.

## Documentation site (docmd)

- English: https://xuefenghao5121.github.io/kge-lang/
- Chinese: https://xuefenghao5121.github.io/kge-lang/zh/
- Local validate/preview:
```bash
cd website
npm ci
npm run check:docs   # source-tree Markdown links + zh/en route/navigation parity
npm run validate
npm run dev
npm run build        # outputs website/site/
npm run check:site   # built-HTML local-link gate
```
Key pages:

- Scenarios: [website/docs/en/scenarios/index.md](website/docs/en/scenarios/index.md)
- OpenFold GE Orchestration Benefit (OF-GE-Orch: 140 cells / 80 differentials / O5 PASS): [website/docs/en/scenarios/openfold-ge-orchestration.md](website/docs/en/scenarios/openfold-ge-orchestration.md) ([Pages](https://xuefenghao5121.github.io/kge-lang/scenarios/openfold-ge-orchestration/))
- OpenFold (code walkthrough + KGE-bound results): [website/docs/en/scenarios/ai4s-openfold.md](website/docs/en/scenarios/ai4s-openfold.md)
- GNO / MoE/KV/Beam: [website/docs/en/scenarios/ai4s-gno.md](website/docs/en/scenarios/ai4s-gno.md), [website/docs/en/scenarios/moe-kv-beam.md](website/docs/en/scenarios/moe-kv-beam.md)
- Architecture: [website/docs/en/internals/architecture.md](website/docs/en/internals/architecture.md)
- NPU backend: [website/docs/en/internals/npu-backend.md](website/docs/en/internals/npu-backend.md)
- Roadmap and remaining tasks: [website/docs/en/reference/roadmap.md](website/docs/en/reference/roadmap.md)

## Layout

| Path | Content |
|---|---|
| `cpp/kge/core/` | relation schema, planning/templates/interpreter/handler registry/cache foundations and tests |
| `cpp/kge/backends/aclnn/` | shared ACLNN backend and handlers |
| `cpp/adapters/ai4s/` | OpenFold/GNO templates, handlers, runners, KGE-bound planner |
| `cpp/adapters/qwen/` | MoE/KV/Beam templates and runners |
| `scripts/` | real-device validation, performance and KGE-bound planner/e2e scripts |
| `website/` | bilingual docmd documentation site sources |
| `reports/`, `data/` | historical reports and raw results |
| `docs/` | design supplements |

## Quick validation

```bash
# relation template/interpreter mock test
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters/ai4s \
  cpp/kge/core/tests/test_attention_template_interpreter.cpp -o /tmp/test_attn \
  && /tmp/test_attn

# ScenarioPlan JSON contract and OpenFold planner host tests
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/kge/core/tests/test_scenario_plan_json.cpp -o /tmp/kge-test-plan-json \
  && /tmp/kge-test-plan-json
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/test_openfold_kge_planner.cpp -o /tmp/kge-test-of-planner \
  && /tmp/kge-test-of-planner

# Build the OpenFold planner into /tmp and run T2/T3/T5 host tests
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli
source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_build.py --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/openfold_kge_planner_cli

# OpenFold KGE-bound planner latency/cache
bash cpp/adapters/ai4s/build_openfold_kge_planner.sh
python3 scripts/bench_ai4s_openfold_kge_bound.py --repeat 1000

# Documentation checks (source links/parity + docmd validate + built-site links)
cd website && npm run check:docs && npm run validate && npm run build && npm run check:site
```

See the docmd OpenFold page and `scripts/bench_ai4s_openfold_*.py` for real-device commands.
