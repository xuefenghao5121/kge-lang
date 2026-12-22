---
title: "MoE Serving"
description: "Run real MoE expert MLP components through relation planning, aggregate ACLNN execution, and async pipelines."
---

# MoE Serving Example

The MoE runner executes a real expert MLP component:

```text
x  ──► gate_proj ──► SiLU ──┐
     └► up_proj ─────────────┴─► elementwise mul ──► down_proj ──► out
```

Each expert group uses shared device buffers and one aggregate ACLNN launch sequence per plan group.

## Workload directory

A workload directory contains routing and request metadata plus optional top-k descriptors:

```text
requests.txt      # request lengths / batch metadata
route.bin         # token → expert routing
input.bin         # hidden states
expert_*/         # weight matrices (or shared weights)
ref.bin           # optional reference output
desc_meta.txt     # optional chunk/descriptor metadata
```

Preparation scripts generate real-model-shaped workloads:

```bash
python3 scripts/prepare_qwen_moe_workload.py
python3 scripts/prepare_qwen_moe_long_workload.py
python3 scripts/prepare_qwen_moe_long_chunk512.py
python3 scripts/prepare_shared_weight_workload.py
```

## Host planning comparison

```bash
# Baseline grouped path
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode grouped_exec --planner serial --repeat 2 --iters 10 \
  --json-out /tmp/grouped.json

# Relation-centered path
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner serial --repeat 2 --iters 10 \
  --json-out /tmp/relation.json

# Parallel relation planning
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner parallel --planner-threads 4 \
  --repeat 2 --iters 20 --json-out /tmp/relation-w4.json
```

Real workload result (111 relations, 1024 tokens):

- Host plan serial 2.50 ms → parallel 0.382 ms (6.55×);
- Host span ≈0.56 ms vs grouped ≈2.68 ms and bucketed ≈2.70 ms;
- full token validation passes and checksum is stable.

## Shared-weight experts

With `weight_groups.txt`, the decision planner merges experts sharing weights:

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 \
  --repeat 2 --iters 5 --explain
```

Observed: 4 physical groups → 1; launch 0.808–0.862 → 0.264–0.274 ms; Host span 0.858–0.918 → 0.329–0.350 ms (~2.6×).

## 1M long sequence and async batching

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_long_workload \
  --mode relation_exec --planner parallel --planner-threads 8 \
  --repeat 1 --iters 3 --json-out /tmp/long.json
```

Host-isolated result (2048 relations):

- Host span 93.94 ms → 8.08 ms (11.6×);
- Exact-packed device wait is equal (~125.6 ms), confirming the gain is Host-side.

For 1M×4-batch asynchronous service-style pipelines (8192 relations), Host span drops from 1499 ms to 114–121 ms and p50 throughput rises from 2.58M to 7.76–7.93M tok/s with zero validation error. See `reports/async_overlap_validation.md` for the full protocol.

## Prepared binding and plan cache

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --plan-cache --prepared --reference-check full \
  --repeat 1 --iters 10 --json-out /tmp/prepared.json
```

On the 1M long workload, `--plan-cache` reduces `plan_ms_total` from 4.943 ms to 0.0006 ms and `host_span_ms` from 5.344 ms to 0.409 ms. `--prepared` additionally creates per-group device tensor views (`MoEDeviceBinding`) guarded by snapshot/pointer/shape/config/plan fingerprints; a 1024-group workload shows ~12% lower `host_pre_npu_ms`.

## Boundaries

- MoE router top-1 proxy workloads validate execution paths; they are not a claim about full model accuracy.
- Homogeneous dense decode is a known batching/static-graph boundary, not a relation-orchestration advantage case.
- `--prepared` moves setup cost into `prepare_ms`; evaluate steady-state and one-shot cost separately.
