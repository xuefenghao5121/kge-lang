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
- Chinese/English docmd reorganized with code walkthroughs, results and boundaries.

Boundaries / pending:

- GE is still a standalone ES GraphBuilder adapter; no shared ScenarioPlan→GE lowering/interpreter, so there is no independent KGE+GE individual baseline;
- CostModel constants are adapter-calibrated; dynamic incremental relation plans (partial reuse/persistent cache) are pending;
- Same-strategy manual baseline should be extended to all strategies/inputs, with verifier/planning/cache metrics isolated;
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
npm install
npm run validate
npm run dev
npm run build        # outputs website/site/
```
Key pages:

- Scenarios: [website/docs/en/scenarios/index.md](website/docs/en/scenarios/index.md)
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

# OpenFold KGE-bound planner latency/cache
bash cpp/adapters/ai4s/build_openfold_kge_planner.sh
python3 scripts/bench_ai4s_openfold_kge_bound.py --repeat 1000

# docmd validation
cd website && npm run validate
```

See the docmd OpenFold page and `scripts/bench_ai4s_openfold_*.py` for real-device commands.
