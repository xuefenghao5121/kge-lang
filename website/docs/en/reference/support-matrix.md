---
title: "Support Matrix"
description: "Supported capabilities, strategy fallbacks, and benchmark protocols in KGE-LANG."
---

# Support Matrix

## 1. Relation types and execution support

| Capability | Host planning | Real NPU execution | Notes / boundaries |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | Supported | Supported | Real ACLNN expert MLP; `--planner serial/parallel/auto/decision` |
| Shared-weight dense merge (MoE/multi-tower) | Supported (`relation_exec --planner decision`) | Supported | `weight_groups.txt`; relation merge + CostModel physical grouping; not applicable to KV/Beam |
| KV `auto/shared/tiled/direct` | Supported | Supported | `kge_kv_runner`: `aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax` |
| KV reducers `sum` / `max` | Supported | Supported | Other reducers / custom contract lowering are planning extensions |
| KV union/tiled inverse | Supported | Supported | Full forward and reverse mapping validation |
| KV device prepared binding | Supported | Supported | `BindingGuard`: snapshot/pointer/bytes/shape/op/config |
| MoE Host plan cache / prepared workspace | Supported | Supported | `--plan-cache`, `--prepared` |
| MoE device prepared binding | Supported | Supported | `--prepared`; `BindingGuard`: snapshot/pointer/rows/cols/mode/row_limit/plan fingerprint; `--invalidate-binding-at` |
| Runtime reference check | Supported | Supported | `--reference-check=off\|sampled\|full`, fail-closed |
| ResourcePlan / memory budget | Supported | Fail-closed | `--memory-budget-bytes` rejects over-budget metadata |
| ReducerContract / MappingContract | Supported | Supported | Lowering + bidirectional mapping validation |
| Backend contract / GE adapter / artifact cache | Supported | Supported (GE FP32 plan adapter) | `backend.hpp` capability/fallback, ArtifactCache, differential check, `--backend`, `--dump-plan` |
| Distributed halo / paged offload | Planned | Not supported | Host design direction only |
| Autograd / VJP | Not supported | Not supported | Bidirectional MappingContract reserved |

## 2. Strategies and fallbacks

| Strategy | Selection condition | Fallback |
|---|---|---|
| Dense serial/parallel | `CostModel` estimate; `--decision-strategy auto/serial/parallel` | Small tasks auto serial |
| KV `auto` | Greedy bucket + associative/deterministic + overlap/budget/min_rows | Direct + fallback reason |
| KV `shared` | Explicit; ignores min_rows, keeps algebra/overlap/budget | Direct on non-associative/non-deterministic/low_overlap/budget |
| KV `tiled` | Consecutive tiles by `tile_relations`/`tile_rows`, shared/direct inside tile | Tile fallback direct |
| KV `direct` | Force per-relation direct | None |
| Plan cache | Snapshot/version/config match | Invalidate/recompute; count invalidations/evictions |
| Prepared binding | Guard validation passes | Explicit rebuild/rebind |

## 3. Benchmark protocol

- **Primary comparison**: ordinary PyTorch/torch_npu user implementation without KGE-LANG (before) vs KGE-LANG runner (after); identical workload/dtype/full validation; Host and E2E reported separately; internal grouped/bucketed and CANN GE are ablation/reference only;
- **Host pre-NPU**: `plan_ms_total`, `select_ms`, `decision_ms`, `group_plan_ms`, `pack_ms`, `host_pre_npu_ms`;
- **Execution segments**: `launch_ms_total`, `sync_wait_ms`, `d2h_ms`, `e2e_ms` reported separately;
- **KV device**: `plan_ms`, `h2d_kv_ms`, `prepare_ms`, `binding_ms`, `launch_ms`, `sync_wait_ms`, `e2e_ms`;
- **Correctness**: full token validation, checksum, `plan_equivalent`, KV CPU reference;
- **Cache/binding scope**: `plan_cache_*`, `prepared_mode/prepare_ms`, `binding_*` are independent counters; cache hits/prepare time are not mixed into planning time;
- **Host-only vs E2E separation**: E2E does not replace Host pre-NPU conclusions; declarations must state measurement boundary, workers, sample count, repeats.

## 4. Hardware/runtime verified

- Ascend NPU `Ascend910_9362` (2 chips, 20 AICore/chip @1650 MHz, 64 GB HBM, `dav-2201`).
- CANN 9.2.0 on Linux aarch64; real ACLNN kernels for MoE/KV/beam.
- CPU-only unit tests and Python prototypes for host-side planning/validation.
