---
title: "Quick Start"
description: "Build KGE-LANG runners and execute a shared-weight MoE workload on a real Ascend NPU."
---

# Quick Start

This guide gets you from a clean checkout to a validated real-NPU MoE run.

## Prerequisites

The repository documentation covers two separate validated environments from different dates and workloads; confirm the environment before quoting numbers or reproducing results, and do not mix their tables:

1. **Historical Qwen MoE / KV / Beam real-device environment (the runner walkthrough below)**: CANN 9.2.0 on `Ascend910_9362` (`dav-2201`, 2 chips, 20 AICore per chip @1650MHz, 64GB HBM), PyTorch/torch_npu 2.7.1, validated 2026-12-22.
2. **Current OpenFold / T5 / OF-GE-Orch environment**: CANN 9.3.0 (inner `V100R001C13B066`) on Ascend910; the T5 strict OF-GE-2x2 matrix used `/dev/davinci12` and `/dev/davinci13` (commit `2c3032d`, 2026-12-31, 28/28 passed), and the OF-GE-Orch five-round run used `/dev/davinci4` and `/dev/davinci5` (baseline commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` plus a dirty worktree snapshot, evidence run `orch-full-20270101T0632Z-a4d78ae`, 2027-01-01, 140 cells / 80 differentials / O5 PASS).

General requirements:

- Linux aarch64 host with `g++` supporting C++17 and `pthread`; Python 3 for workload preparation and driver scripts.
- Source the `set_env.sh` of the matching CANN version so `acl.h` / ACLNN headers and libraries are visible; OpenFold GE graph-building scripts also need a CANN Python environment that can import GE.

```bash
# Qwen MoE historical walkthrough environment
source /home/developer/Ascend/cann-9.2.0/set_env.sh
# OpenFold / T5 / OF-GE-Orch environment
source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
```

Note: `/home/developer/Ascend/...` and `/mnt/workspace/models/...` are **machine-specific paths on the validation host**, not default CANN/model paths for every user; substitute the actual CANN install, workload, and fixture paths on your own machine.

::: callout warning "What requires a real NPU"
Actual ACLNN/GE execution (`kge_moe_runner`, `kge_kv_runner`, `kge_beam_runner`, and non-dry-run invocations of `scripts/bench_ai4s_openfold_*.py`) must run on a machine with an Ascend device and CANN runtime configured. CPU-runnable Host-only tests are listed under “Run CPU unit tests” below.
:::

## Build the runners

```bash
# Two-level planner/aggregate prototype
bash cpp/adapters/qwen/build_planner_agg.sh

# Real MoE / multi-tower runner (also builds the relation planner)
bash cpp/adapters/qwen/build_moe.sh

# KV device runner
bash cpp/adapters/qwen/build_kv_runner.sh

# Decision benchmark
bash cpp/adapters/qwen/build_decision_bench.sh
```

Optional constrained-beam runner:

```bash
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/adapters/qwen/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 \
  -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase \
  -o cpp/adapters/qwen/kge_beam_runner
```

## Run CPU unit tests (no NPU required)

The following commands were verified on a CPU-only environment. The C++ tests need an explicit `-Icpp/kge/core` because the headers do not live in the test directory:

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror -Icpp/kge/core \
  cpp/kge/core/tests/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan

g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror -Icpp/kge/core \
  cpp/kge/core/tests/test_relation_decision.cpp -o /tmp/kge-test-decision
/tmp/kge-test-decision
```

Expected output includes `PASS: mapping, corruption, CPU expert outputs` and `PASS: relation merge, weight sharing, kv union, scheduling, coverage, parallel, plan cache`.

The OF-GE-Orch Python Host-only permanent tests also need no NPU/CANN (verified rc=0):

```bash
python3 scripts/test_openfold_ge_orch.py    # H1–H16: driver/stats/NPZ diff/manifest/nested-timing regressions
python3 scripts/test_of_ge_orch_ledger.py   # O1a L1–L5: relation ledger schema/negative cases/CLI paths
```

Integration subtests that require the planner binary print an explicit SKIP when `/tmp/openfold_kge_planner_cli` is missing; see the “OpenFold GE orchestration (OF-GE-Orch) drivers and tests” section of the [CLI reference](reference/cli.md) for planner build instructions and the full flags.

## Run a real shared-weight MoE workload

Prepare the shared-weight workload, then compare grouped execution against the decision planner:

```bash
python3 scripts/prepare_shared_weight_workload.py

./cpp/adapters/qwen/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 \
  --repeat 2 --iters 5 --explain --json-out /tmp/shared.json
```

Useful fields in the JSON output:

| Field | Meaning |
|---|---|
| `plan_ms_total`, `select_ms`, `decision_ms`, `group_plan_ms` | Host planning segments |
| `pack_ms`, `host_pre_npu_ms` | Host packing and total Host pre-NPU window |
| `h2d_ms`, `launch_ms_total`, `sync_wait_ms`, `d2h_ms`, `e2e_ms` | Device and transport segments |
| `group_submissions`, `gather_rows` | Physical group count and rows moved |
| `validation_total`, `validation_ok`, `checksum` | Full token validation result |
| `plan_equivalent` | Runtime reference comparison result (`--reference-check`) |

## Enable caching and prepared binding

```bash
./cpp/adapters/qwen/kge_moe_runner \
  --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --repeat 1 --iters 10 --reference-check full \
  --plan-cache --prepared --json-out /tmp/moe-prepared.json
```

`--prepared` builds the plan, Host `ExecutionWorkspace`, and `MoEDeviceBinding` ahead of the measured loop. Inspect `prepare_ms`, `binding_checks`, `binding_hits`, `binding_groups`, and `binding_rebuilds`.

## Preview this documentation site

The site is built with docmd from `website/`:

```bash
cd website
npm ci
npm run check:docs  # source-tree Markdown links + zh/en route/navigation parity
npm run dev         # local preview
npm run build       # production output in website/site/
npm run validate    # check links and metadata
npm run check:site  # built-HTML local-link gate (run after build)
```

Node.js 20+ is required by docmd (CI uses Node 22). The production build is a static directory that can be hosted on GitHub Pages or any static server.

## Next steps

- Understand the model in [Core Concepts](concepts.md).
- Explore planner and cache flags in [Relation Exec](guides/relation-exec.md).
- Run KV device execution in [KV Runner](guides/kv-runner.md).
- See measured results in [Benchmarks](benchmarks/results.md) (general-user before/after, CANN 9.2.0).
- [OpenFold / AlphaFold real modules](scenarios/ai4s-openfold.md): T5 strict OF-GE-2x2 matrix (CANN 9.3.0, 28/28) and historical evidence.
- [OpenFold GE orchestration benefit experiment](scenarios/openfold-ge-orchestration.md): OF-GE-Orch 140 cells / 80 differentials / O5 PASS, three-layer attribution and Host-timing caveats (CANN 9.3.0).
