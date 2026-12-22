---
title: "Relation Exec"
description: "Run kge_moe_runner with grouped_exec/relation_exec and serial/parallel/auto/decision planners."
---

# Relation Exec

`kge_moe_runner` is the main real-NPU MoE runner. It executes an expert MLP (`gate → up → SiLU-mul → down`) through ACLNN while exposing Host planning, packing, cache, binding, and diagnostics.

## Modes and planners

| Option | Values | Purpose |
|---|---|---|
| `--mode` | `grouped_exec`, `relation_exec` | Physical execution path: grouped planner vs relation-centered planner |
| `--planner` | `serial`, `parallel`, `auto`, `decision` | Host planning strategy |
| `--planner-threads` | integer | Worker cap for parallel planning |
| `--planner-min-tokens` | integer | Override auto threshold (only with `--planner auto`) |
| `--row-limit` | integer | Cap rows per submitted group |
| `--workload-dir` | path | Directory with requests, route, input, weights, optional descriptors |
| `--experts` | integer | Expert count when synthesizing/overriding workload metadata |
| `--repeat` | integer | Warmup/measured repetitions |
| `--iters` | integer | Iterations per repetition |
| `--tol` | float | Validation tolerance |

### Serial / parallel / auto

`relation_exec` builds chunked relations and member mappings; `grouped_exec` builds the simpler expert-grouped plan. Both share execution and validation. Parallel planning runs only on Host metadata and never calls ACL in workers.

`auto` uses a conservative built-in threshold on x86_64 for small worker counts and falls back to serial otherwise; on ARM and other uncalibrated configurations it stays serial. Use `--planner-min-tokens` after measuring on the target host.

### Decision planner

`--planner decision` invokes the relation-level decision layer: merging, weight sharing, KV strategy decisions, dependency scheduling, coverage/mapping checks, and CostModel selection. It is the preferred path for heterogeneous and shared-weight workloads.

## Caching, workspace, and binding

| Flag | Behavior |
|---|---|
| `--plan-cache` | Cache plans keyed by route/weight/kv snapshots and config hash |
| `--plan-cache-entries` | Maximum LRU entries (default 8) |
| `--plan-cache-bytes` | Optional byte budget for cached metadata |
| `--prepared` | Prebuild plan + Host workspace + `MoEDeviceBinding` before measurement |
| `--invalidate-binding-at N` | Simulate binding guard invalidation on measured iteration N |

`--prepared` emits binding statistics:

```text
binding_enabled, binding_checks, binding_hits, binding_invalidations,
binding_binds, binding_rebuilds, binding_rebuild_ms, binding_groups
```

If a group's expert/rows does not match the bound descriptor, execution falls back to the regular `bind_rows + submit_expert` path.

## Diagnostics and budgets

| Flag | Behavior |
|---|---|
| `--explain` | Human-readable decision explanation and per-group reasons |
| `--explain-json PATH` | Pass timings, resources, mapping, schedule, findings |
| `--reference-check off\|sampled\|full` | Independent serial reference plan comparison |
| `--decision-strategy auto\|serial\|parallel` | Override dense strategy selection |
| `--cost-serial-ns`, `--cost-parallel-fixed-us`, `--cost-parallel-serial-fraction`, `--cost-parallel-gain-margin` | Cost model calibration |
| `--kv-strategy auto\|shared\|tiled\|direct` | KV strategy for decision workloads |
| `--kv-tile-relations`, `--kv-tile-rows` | Tiled KV parameters |
| `--memory-budget-bytes N` | Fail closed when metadata exceeds budget |

## Example runs

Shared-weight MoE (4 experts merged into 1 physical group):

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 \
  --repeat 2 --iters 5 --reference-check full \
  --json-out /tmp/shared.json
```

Parallel planning on a 1M-token long workload:

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_long_workload \
  --mode relation_exec --planner parallel --planner-threads 8 \
  --repeat 1 --iters 5 --reference-check sampled \
  --json-out /tmp/long-w8.json
```

Prepared MoE binding with invalidation test:

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --repeat 1 --iters 5 --prepared --invalidate-binding-at 3 \
  --json-out /tmp/binding-inv.json
```

## Reading the output

- `plan_ms_total` and its `select_ms` / `decision_ms` / `group_plan_ms` breakdown measure Host planning.
- `pack_ms` measures Host row packing; `host_pre_npu_ms = plan + pack`.
- `launch_ms_total`, `sync_wait_ms`, `h2d_ms`, `d2h_ms` are device/transport segments and are not Host optimization targets.
- `validation_total == validation_ok` and `plan_equivalent == 1` indicate correctness for the configured checks.
- `plan_cache_*` and `binding_*` are independent counters; prepare time is reported as `prepare_ms`, not mixed into steady-state planning.
