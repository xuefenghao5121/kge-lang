---
title: "KV Runner"
description: "Execute shared/tiled/direct KV plans with ACLNN kernels and prepared device bindings."
---

# KV Runner

`kge_kv_runner` executes sparse KV gather-and-reduce plans on the NPU using `aclnnIndexSelect` for gather and `aclnnReduceSum` / `aclnnAmax` for reduction.

## Usage

```bash
./cpp/qwen_host_orch/kge_kv_runner \
  --pattern identical \
  --strategy auto \
  --op sum \
  --relations 512 --topk 256 --kv-len 131072 --width 64 \
  --workers 8 --iters 3 --binding-mode prepared \
  --json-out /tmp/kv.json
```

| Option | Values / default | Meaning |
|---|---|---|
| `--pattern` | `identical` (default), `disjoint` | Index selection pattern used to synthesize/load relations |
| `--strategy` | `auto` (default), `shared`, `tiled`, `direct` | KV plan strategy |
| `--op` | `sum` (default), `max` | Reducer operation |
| `--binding-mode` | `prepared` (default), `regular` | Device prepared binding vs per-call binding |
| `--workers` | int, default 1 | Planner worker count |
| `--tile-relations` | size, default 32 | Relations per tile for tiled strategy |
| `--relations` | size, default 512 | Number of relations |
| `--topk` | int, default 256 | KV rows read per relation |
| `--kv-len` | int, default 131072 | Source KV row count |
| `--width` | int, default 64 | KV feature width (float32) |
| `--iters` | int, default 3 | Measured iterations |
| `--seed` | int, default 123 | Pattern generation seed |
| `--invalidate-binding-at N` | int | Force guard invalidation on iteration N |
| `--json-out` | path | Write a JSON result object |

## Strategies

- **`shared`**: reads the union of KV rows needed by relations in a group and inverse-maps reduced values back to each relation output. Eliminates duplicate source reads.
- **`tiled`**: splits relations into tiles and applies shared/direct per tile, bounding temporary memory and read amplification.
- **`direct`**: executes every relation independently; used when sharing is unsafe or unprofitable.
- **`auto`**: selects shared/tiled/direct based on overlap, associative/deterministic reducer properties, minimum row thresholds, and memory budget.

Reasons are emitted via `kv_strategy_reason` and fallback counters (`kv_shared_groups`, `kv_tiled_groups`, `kv_direct_groups`).

## Device Prepared Binding

In `prepared` mode the runner allocates and binds device KV, index, inverse, and output tensors once, then guards reuse with `BindingGuard`:

- guard key covers KV snapshot/version, data pointer and bytes, shape, op, strategy/plan fingerprint;
- guard checks run before each measured execution;
- invalidation (or `--invalidate-binding-at N`) triggers an explicit rebuild and rebind;
- output reports `binding_checks`, `binding_hits`, `binding_invalidations`, `binding_binds`, `binding_rebuilds`, `binding_rebuild_ms`.

Measured effect on real NPU (`identical`, 512 relations × top-k 256):

| Strategy | Binding mode | `prepare_ms` | `binding_ms` | E2E ms | Validation |
|---|---|---:|---:|---:|---|
| shared | prepared | 1.966 | 0 | 5.13 | pass, checksum stable |
| shared | regular | 0 | 0.329 | 5.47 | same |
| tiled | prepared | 1.966 | 0 | **5.39** | same |
| tiled | regular | 0 | 0.809 | 6.21 | same |
| direct | prepared | 19.686 | 0 | **8.71** | same |
| direct | regular | 0 | 13.327 | 22.47 | same |
| disjoint direct | prepared | 19.527 | 0 | **8.70** | 512/512, checksum stable |
| disjoint direct | regular | 0 | 13.187 | 22.10 | same |
| shared + `--invalidate-binding-at 1` | prepared | 1.022 | 0.161 | 5.29 | checks=4, hits=3, inv=1, rebuild=1 |

Prepared binding shifts creation cost into `prepare_ms` and removes per-call tensor setup from the steady loop. The direct strategy benefits most because 512 groups are bound once instead of rebuilt per call.

## Output fields

| Field | Description |
|---|---|
| `strategy`, `kv_strategy_reason` | Requested strategy and planner rationale |
| `groups`, `shared_groups`, `tiled_groups`, `direct_groups` | Physical/strategy group counts |
| `read_rows`, `output_rows` | KV rows gathered vs logical output rows |
| `plan_ms`, `h2d_kv_ms` | Host planning and KV upload time |
| `prepare_ms`, `binding_*` | Binding preparation, guard stats, and rebuild statistics |
| `launch_ms`, `sync_wait_ms`, `d2h_ms`, `e2e_ms` | Device execution segments (per iteration) |
| `validation_ok`, `validation_total`, `max_abs_err`, `checksum`, `valid` | CPU reference comparison result |

## Notes and boundaries

- KV inputs are read-only during a plan; do not mutate aliases while a plan executes.
- `sum` follows the platform accumulation semantics; non-associative or non-deterministic reducers are not re-associated by shared/tiled plans.
- `max` uses `aclnnAmax`; all other reducers remain planning extensions.
- `--strategy auto` is not a performance guarantee for arbitrary patterns; explicit `shared` or `tiled` is useful after inspecting overlap and budget triggers.
