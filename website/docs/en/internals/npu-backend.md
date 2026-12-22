---
title: "NPU Backend"
description: "ACLNN kernel integration and synchronization model for MoE, KV, beam, and tower workloads on Ascend NPU."
---

# NPU Backend

KGE-LANG targets real Ascend NPU execution through ACL / ACLNN. Verified hardware in the reports is `Ascend910_9362` with CANN 9.2.0 and `dav-2201` compilation.

## Runtime layers

- **ACL runtime**: device/stream management, H2D/D2H copies, buffer allocation/free, event timing.
- **ACLNN**: op workspace query and execution for matmul, activation, elementwise, gather, and reduction.
- **Runner**: owns Host workloads, device buffers, tensor descriptors, workspaces, and validation/scatter logic.

## Kernel mapping

| Workload | ACLNN sequence |
|---|---|
| MoE expert MLP | `aclnnMatmul` (gate) → `aclnnMatmul` (up) → `aclnnSilu` → `aclnnMul` → `aclnnMatmul` (down) |
| KV sum | `aclnnIndexSelect` (gather) → `aclnnReduceSum` |
| KV max | `aclnnIndexSelect` (gather) → `aclnnAmax` |
| Beam / towers | ACLNN projection/LM-head matmul with shared buffers and async streams |

## Buffer and workspace ownership

- Device buffers for hidden states, weights, intermediate activations, and outputs are allocated once per expert/plan group and reused.
- ACLNN workspaces are obtained via `GetWorkspaceSize` and grown only when a larger size is required.
- Host `ExecutionWorkspace` reuses output/packed/result vectors to avoid large allocations every iteration.
- Prepared bindings precreate tensor views that reference these buffers; guard invalidation rebuilds the views without changing data ownership semantics.

## Execution and synchronization model

- Planning and validation run on CPU; ACL submissions occur from the coordinating thread with the active stream.
- After each group callback, the current implementation synchronizes before reusing the same device input/output buffers for the next group unless an async double-buffer slot is used.
- Async pipelines use two buffer sets and wait on the prior submission before reusing a slot, overlapping Host packing/launch with device execution.
- Timing uses host `clock_gettime` around phases and ACL events where appropriate; reported `launch_ms_total`, `sync_wait_ms`, `h2d_ms`, `d2h_ms`, and `e2e_ms` are separate from Host pre-NPU metrics.

## Validation

Every runner performs full token/row validation against a CPU reference or deterministic expected value and emits validation counters and a checksum. Prepared/cache paths additionally support `--reference-check` to compare the optimized plan against an independent serial plan.

## Build requirements

Build scripts source CANN headers/libraries:

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh
bash cpp/qwen_host_orch/build_kv_runner.sh
```

For custom AscendC kernels in the repository, use `--npu-arch=dav-2201`; see the repository README and `cpp/minimal_npu_op/` for a minimal standalone example.

## Backend contract, GE adapter, and artifact cache

- `backend.hpp` defines `BackendCapabilities`, `Registry::select()` capability/fallback checks with typed reasons, a versioned `ArtifactCache` (LRU entries/bytes, snapshot/plan/config key), and differential comparison for float/BF16 outputs.
- ACLNN is registered with BF16/FP32 matmul/silu/mul/index_select/reduce; GE is registered with FP32 matmul/swish/mul. Unsupported requests fail closed or fall back explicitly (e.g., GE BF16 falls back to ACLNN with a typed reason).
- `kge_moe_runner --dump-plan PATH` exports the relation-centric `ExecutionPlan` plus schedule/fingerprint (JSON or DOT). `scripts/ge_backend_adapter.py` consumes that plan JSON and executes the planned groups through CANN GE ES GraphBuilder/Session, validating all rows against the same reference.
- `execution_schedule.hpp` builds plan-level buffer-slot schedules (`schedule_slots/peak_rows/peak_bytes/fingerprint`) and JSON/DOT plan dumps for diagnostics and golden fixtures.
- `--dump-output PATH` exports ACLNN output for per-token ACLNN-vs-GE differential validation in `scripts/ge_backend_adapter.py --aclnn-output PATH` (short MoE: `differential_ok=1`, max abs diff 0.009891).

### Backend roadmap status and impact

| Point | Approach | Impact | Status |
|---|---|---|---|
| Backend-aware CostModel | estimate ACLNN vs GE prepare/launch/reuse/warm-cache cost | avoid unprofitable GE cold start | header + tests |
| Persistent artifact cache | In-process LRU `ArtifactCache` wired into MoE prepared binding, KV DeviceBinding, Beam BackendPlan; `DiskArtifactCache` caches lowered backend plan | unified artifact reuse across all three runners | MoE/KV/Beam validations pass; Disk hit 0→1 |
| BackendPlan IR | `lower_backend_plan`, JSON/DOT, `--dump-backend-plan` | explicit planner→backend boundary | implemented |
| Buffer slots / async | schedule slots; distinct-expert and same-expert multi-group async with one sync; ExtraSlot per duplicate expert (≤4/expert, ≤512MB, sync fallback) | remove per-group sync | Implemented; shared-weight full reference check 3072/3072 passes |
| Multi-stream/event | schedule assigns group→stream; `--execution-streams N` creates aux streams and joins all | foundation for more Host/Device overlap | stream assignment/join implemented; reused-slot event dependencies pending |
| KV/Beam contract | KV/Beam capability/backend plan/dump/artifact cache/budget; GE KV/Beam execution adapters added | backend pluggability all workloads | Contract + GE KV/Beam adapters implemented and validated |
| Shape specialization cache | fingerprint cache of lowered backend plan and GE AIR graph | avoid repeated graph build/specialization | AIR graph cache implemented (hit 0→1, build 43→34 ms); persistent session compile/load cache pending (load ~10 s) |
| Artifact budget | metadata+artifact bytes fail-closed | bounded backend memory | `--backend-budget-bytes` validated |
| Diagnostics/golden | plan/backend JSON/DOT/fingerprint tests | regression/debug visibility | implemented |
| Offline policy profile | `policy_profile.hpp` + `--policy-profile PATH` for planner/cost/physical tile/KV/backend/cache/budget defaults | no hard-coded thresholds; per-target/backend policy | Implemented; NPU shared workload verified `physical_group_rows=128` |

- See `reports/backend_contract_validation.md` and `test_backend.cpp`.

## Boundaries

- `kge_moe_runner` and `kge_kv_runner` require a real NPU; CPU-only containers cannot run ACL device kernels.
- Validation of numerical outputs depends on the workload's reference data and tolerance; always inspect `validation_ok`, `max_abs_err`, and checksums.
