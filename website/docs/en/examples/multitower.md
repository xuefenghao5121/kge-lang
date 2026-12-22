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

## Measured result

On real `Ascend910_9362` (1M tokens × 4 batches, 6144 relations):

| Metric | Baseline | Relation-centric | Improvement |
|---|---:|---:|---:|
| Host span | 1123.5 ms | **84.6 ms** | **13.3×** |
| E2E | ~1250–1295 ms | ~526.7 ms | ~2.37–2.46× |
| Throughput | 3.35M tok/s | **7.96M tok/s** | ~2.4× |

The gain comes from parallel Host planning plus aggregate packing; double-buffered submission overlaps Host preparation with device execution.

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
