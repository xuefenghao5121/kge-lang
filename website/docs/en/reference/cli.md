---
title: "CLI Reference"
description: "Command-line options for KGE-LANG runners, planners, caches, bindings, diagnostics, and validation."
---

# CLI Reference

All runners are built as native C++ binaries under `cpp/adapters/qwen/` and require a sourced CANN environment:

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
```

## Build scripts

| Script | Output |
|---|---|
| `build_planner_agg.sh` | Two-level planner/aggregate prototype |
| `build_moe.sh` | `kge_moe_runner` |
| `build_kv_runner.sh` | `kge_kv_runner` |
| `build_decision_bench.sh` | Decision benchmark |
| `build.sh` | Qwen single-layer runner |

## `kge_moe_runner`

```bash
./cpp/adapters/qwen/kge_moe_runner \
  --workload-dir PATH --mode relation_exec --planner decision ...
```

| Option | Default | Description |
|---|---|---|
| `--mode` | required | `grouped_exec` or `relation_exec` |
| `--workload-dir` | — | Workload directory with requests/route/input/weights |
| `--planner` | `serial` | `serial`, `parallel`, `auto`, `decision` |
| `--planner-threads` | `8` | Worker cap for parallel planning |
| `--planner-min-tokens` | `0` | Override auto threshold (only with `--planner auto`) |
| `--row-limit` | `0` | Max rows per submitted group (0 = unlimited) |
| `--physical-group-rows N` | `0` | Physical group row cap after decision merge (0 = auto/no extra cap) |
| `--backend auto\|aclnn\|ge` | `auto` | Backend capability selection (GE BF16 fails closed to ACLNN) |
| `--dump-plan PATH` | — | Dump ExecutionPlan/schedule JSON or DOT |
| `--dump-output PATH` | — | Dump final ACLNN BF16 output for backend differential check |
| `--dump-backend-plan PATH` | — | Dump lowered BackendPlan JSON or DOT |
| `--artifact-cache-dir DIR` | — | Persistent lowered backend-plan cache directory |
| `--backend-budget-bytes N` | `0` | Fail-closed metadata+artifact budget |
| `--policy-profile PATH` | — | Load host policy profile defaults (`key=value`); CLI flags override |
| `--execution-streams N` | `1` | Plan-level stream count for async groups (opt-in multi-stream) |
| `--cost-shared-group-rows N` | `256` | CostModel physical tile for shared-weight dense groups |
| `--experts` | `4` | Expert count |
| `--repeat` | `1` | Repetitions (each includes warmup) |
| `--iters` | `5` | Measured iterations per repetition |
| `--tol` | float | Validation tolerance |
| `--validate-rows` | `0` | Optional row sample/validation count |
| `--parallel-plan` | flag | Force legacy parallel plan path |
| `--json-out PATH` | — | Write result JSON array |
| `--explain` | flag | Human-readable decision explanation |
| `--explain-json PATH` | — | Write typed diagnostic JSON |
| `--plan-cache` | flag | Enable snapshot-keyed plan cache |
| `--plan-cache-entries N` | `8` | LRU entries limit |
| `--plan-cache-bytes N` | `0` | LRU byte budget (0 = unlimited) |
| `--prepared` | flag | Prebuild plan/workspace/MoE binding |
| `--invalidate-binding-at N` | `-1` | Simulate binding guard invalidation |
| `--reference-check MODE` | `off` | `off`, `sampled`, `full` |
| `--decision-strategy MODE` | `auto` | `auto`, `serial`, `parallel` |
| `--cost-serial-ns N` | built-in | Cost model calibration |
| `--cost-parallel-fixed-us N` | built-in | Cost model calibration |
| `--cost-parallel-serial-fraction R` | built-in | Cost model calibration |
| `--cost-parallel-gain-margin R` | built-in | Cost model calibration |
| `--kv-strategy S` | `auto` | `auto`, `shared`, `tiled`, `direct` |
| `--kv-tile-relations N` | built-in | Tiled KV relations per tile |
| `--kv-tile-rows N` | built-in | Tiled KV row limit |
| `--memory-budget-bytes N` | `0` | Fail-closed metadata budget |

### Important output fields

`plan_ms_total`, `select_ms`, `decision_ms`, `group_plan_ms`, `pack_ms`, `host_pre_npu_ms`, `host_span_ms`, `h2d_ms`, `launch_ms_total`, `sync_wait_ms`, `d2h_ms`, `e2e_ms`, `group_submissions`, `gather_rows`, `peak_row_bytes`, `validation_total`, `validation_ok`, `max_abs_err`, `checksum`, `plan_equivalent`, `plan_cache_*`, `binding_*`, `reference_check*`, `decision_*`.

## `kge_kv_runner`

| Option | Default | Description |
|---|---|---|
| `--pattern` | `identical` | `identical` or `disjoint` |
| `--strategy` | `auto` | `auto`, `shared`, `tiled`, `direct` |
| `--op` | `sum` | `sum` or `max` |
| `--binding-mode` | `prepared` | `prepared` or `regular` |
| `--workers` | `1` | Planner workers |
| `--tile-relations` | `32` | Relations per tile |
| `--relations` | `512` | Relation count |
| `--topk` | `256` | Rows per relation |
| `--kv-len` | `131072` | Source KV rows |
| `--width` | `64` | Feature width |
| `--iters` | `3` | Measured iterations |
| `--seed` | `123` | Pattern seed |
| `--invalidate-binding-at N` | `-1` | Simulate binding invalidation |
| `--json-out PATH` | — | Write JSON result |

## `kge_beam_runner`

| Option | Default | Description |
|---|---|---|
| `--workload-dir` | built-in path | Beam workload (hidden/weight/trie/branches/ref) |
| `--mode` | `relation` | Planner mode |
| `--iters` | `4` | Measured iterations |
| `--planner-threads` | `8` | Worker threads |
| `--repeat` | `1` | Repetitions |
| `--json-out PATH` | — | Write JSON result |

## Host planning unit tests

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/kge/core/tests/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan

g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/kge/core/tests/test_relation_decision.cpp -o /tmp/kge-test-decision
/tmp/kge-test-decision
```

## OpenFold ScenarioPlan / GE lowering tests (T1–T5)

Run the following from the repository root. The C++ tests are standalone `main` binaries compiled manually with g++ into `/tmp` as in `docs/design/of_ge_2x2_lowering.md` §6.1 (the ai4s headers emit unused-parameter warnings under `-Wextra`, so `-Wall -Wextra -Werror` is intentionally not used here). `--planner` is required by all three Python test scripts; if it is missing they exit 2 rather than silently skipping, and the lowering/build tests also print the g++ build command.

```bash
# 1) ScenarioPlan JSON serialization/fingerprint/tamper gates (host only)
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/kge/core/tests/test_scenario_plan_json.cpp -o /tmp/kge-test-plan-json \
  && /tmp/kge-test-plan-json

# 2) OpenFold KGE planner unit test (4 modules x 3 strategies, select/cache, --strategy)
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/test_openfold_kge_planner.cpp -o /tmp/kge-test-of-planner \
  && /tmp/kge-test-of-planner

# 3) Planner CLI (includes --dump-plan-json), built to /tmp for Python tests/matrix
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli

# 4) Python shared lowering tests (pure Python; no torch/CANN device needed)
python3 scripts/test_openfold_ge_lowering.py --planner /tmp/openfold_kge_planner_cli

# 5) Lowered GE graph-build tests (needs a CANN environment where ge imports, no device)
source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
python3 scripts/test_openfold_ge_build.py --planner /tmp/openfold_kge_planner_cli

# 6) Permanent host test for the strict 2x2 matrix (plan/dry-run/label/NPZ/summary/e2e helpers)
python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/openfold_kge_planner_cli
```

The real-device strict matrix driver (not a test) is `scripts/bench_ai4s_openfold_ge_2x2.py`; its main options are `--openfold-source`, `--fixture` (required), `--planner`, `--lengths`, `--modules`, `--strategies`, `--paths`, `--include-auto/--no-auto`, `--warmup`, `--iters`, `--differential-threshold`, `--cell-timeout-seconds`, `--out-dir`, `--out-json` (required) and `--dry-run`. On a host without `/dev/davinci*`, a non-dry-run real-device invocation exits at preflight (exit 2). The lowered single-cell adapter `scripts/ge_openfold_scenario_adapter.py` requires exactly one of `--auto`, `--manual-strategy`, `--plan-json`.

## Documentation site commands

From `website/` (Node.js 20+):

```bash
npm install
npm run dev       # development server
npm run build     # static output in website/site/
npm run validate  # link/metadata validation
```
