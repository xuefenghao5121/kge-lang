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

## Typical-user before/after measurement

`scripts/bench_before_after_npu.py` compares a straightforward PyTorch/torch_npu per-expert loop against KGE-LANG on the same workload (same BF16 ops, full validation):

| Scenario | Typical user before (Host / E2E) | KGE-LANG after (Host / E2E) | E2E speedup |
|---|---|---:|---:|
| MoE 1024 tokens (111 relations) | 0.513 / 4.968 ms | 0.396 / 5.145 ms | 0.97× |
| Shared-weight MoE 1024 tokens | 0.513 / 4.997 ms | 0.264 / 6.265 ms | 0.80× |
| MoE 1M tokens (2048 relations) | 0.567 / 1891.031 ms | 316.129 / 2100.700 ms | 0.90× |

Current findings: short MoE improves Host submission but is near-tied in E2E because device compute dominates; shared-weight merging reduces Host but the single-group E2E is slower; large MoE is currently limited by ~316 ms of Host row packing (`pack_ms`) in the KGE runner. See [Results](../benchmarks/results.md) and `reports/before_after_user_baseline_validation.md`.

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
