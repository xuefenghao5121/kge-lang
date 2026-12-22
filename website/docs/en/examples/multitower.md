---
title: "Multi-Tower & Async"
description: "Run heterogeneous multi-tower projections and Host-device async pipelines with reused buffers."
---

# Multi-Tower & Async

Dynamic recommendation and hybrid models often combine several towers/projections with different shapes and weights, then batch them across requests. KGE-LANG treats each tower projection as a relation, groups by execution key, and overlaps Host planning/packing with device work.

## Workload preparation

```bash
python3 scripts/prepare_qwen_multitower_workload.py
```

The workload encodes multiple tower projections with different shapes/weights. The runner packs rows per tower/weight group and submits aggregate launches.

## Run multi-tower component

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_multitower_workload \
  --mode relation_exec --planner parallel --planner-threads 8 \
  --repeat 1 --iters 5 --json-out /tmp/multitower.json
```

For asynchronous 1M×4-batch pipelines, use the validation workload/scripts referenced in `reports/multitower_async_validation.md` and `scripts/prepare_qwen_multitower_workload.py`.

## Typical-user before/after result

On real `Ascend910_9362` (1M tokens, 3 towers):

| Implementation | Host | E2E |
|---|---:|---:|
| PyTorch/torch_npu eager per-tower loop (typical user) | 0.454 ms | 1877.449 ms |
| KGE-LANG parallel + prepared | 317.757 ms | 2065.960 ms |

KGE currently spends ~317 ms in Host row packing (`pack_ms`), making E2E ~9% slower than the typical PyTorch implementation on this large workload; the older 13.3× grouped/bucketed comparison was an internal ablation, not a typical-user baseline. See [Results](../benchmarks/results.md).

## How async double buffering works

```text
batch 0: pack → submit → device execute ─┐
batch 1: pack → submit → device execute ─┼─ overlap
batch 2: pack → submit → device execute ─┤
batch 3: pack → submit → device execute ─┘
          │
          └─ completion wait only before reusing a buffer
```

Key rules:

- Each buffer slot is reused only after its prior submission is synchronized.
- Input/result workspaces are preallocated and reused across iterations.
- Relation planning remains Host-only in worker threads; ACL submissions happen on the coordinating thread/stream.

## Related reports

- `reports/multitower_async_validation.md`
- `reports/async_overlap_validation.md`
- `reports/consolidated_results.md`

## Notes

- Use `--reference-check` on smaller batches to validate plan equivalence before running large async sweeps.
- Host metrics and device/transport metrics must be read separately; async execution hides Host work under device time, so E2E is not the only indicator.
