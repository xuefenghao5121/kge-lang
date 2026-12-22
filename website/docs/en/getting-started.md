---
title: "Quick Start"
description: "Build KGE-LANG runners and execute a shared-weight MoE workload on a real Ascend NPU."
---

# Quick Start

This guide gets you from a clean checkout to a validated real-NPU MoE run.

## Prerequisites

- Ascend NPU environment with CANN 9.2.0, tested on `Ascend910_9362` with `dav-2201`.
- Linux aarch64 host with `g++` supporting C++17 and `pthread`.
- Python 3 for workload preparation scripts.
- `acl.h` / ACLNN headers and libraries from CANN available after sourcing the environment.

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
```

::: callout warning "Real NPU required"
The Host planning unit tests are CPU-only. Actual execution uses ACLNN device kernels, so `kge_moe_runner`, `kge_kv_runner`, and `kge_beam_runner` must run on a machine with an Ascend device and CANN runtime configured.
:::

## Build the runners

```bash
# Two-level planner/aggregate prototype
bash cpp/qwen_host_orch/build_planner_agg.sh

# Real MoE / multi-tower runner (also builds the relation planner)
bash cpp/qwen_host_orch/build_moe.sh

# KV device runner
bash cpp/qwen_host_orch/build_kv_runner.sh

# Decision benchmark
bash cpp/qwen_host_orch/build_decision_bench.sh
```

Optional constrained-beam runner:

```bash
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/qwen_host_orch/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 \
  -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase \
  -o cpp/qwen_host_orch/kge_beam_runner
```

## Run CPU unit tests

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan

g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_decision.cpp -o /tmp/kge-test-decision
/tmp/kge-test-decision
```

Expected output includes `PASS: mapping, corruption, CPU expert outputs` and `PASS: relation merge, weight sharing, kv union, scheduling, coverage, parallel, plan cache`.

## Run a real shared-weight MoE workload

Prepare the shared-weight workload, then compare grouped execution against the decision planner:

```bash
python3 scripts/prepare_shared_weight_workload.py

./cpp/qwen_host_orch/kge_moe_runner \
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
./cpp/qwen_host_orch/kge_moe_runner \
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
npm install
npm run dev      # local preview
npm run build    # production output in website/site/
npm run validate # check links and metadata
```

Node.js 20+ is required by docmd. The production build is a static directory that can be hosted on GitHub Pages or any static server.

## Next steps

- Understand the model in [Core Concepts](concepts.md).
- Explore planner and cache flags in [Relation Exec](guides/relation-exec.md).
- Run KV device execution in [KV Runner](guides/kv-runner.md).
- See measured results in [Benchmarks](benchmarks/results.md).
