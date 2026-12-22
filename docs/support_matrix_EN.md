# kge-lang Support Matrix and Benchmark Protocol

## 1. Relation Types and Execution Support

| Capability | Host planning | Real NPU execution | Notes / boundaries |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | Supported | Supported | Real ACLNN expert MLP; `--planner serial/parallel/auto/decision` |
| Shared-weight expert merge | Supported (`relation_exec --planner decision`) | Supported | `weight_groups.txt`; 4→1 groups |
| KV `auto/shared/tiled/direct` strategies | Supported | Supported | `kge_kv_runner`: `aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax` |
| KV reducers `sum` / `max` | Supported | Supported | Other reducers / custom contract lowering remain planning extensions |
| KV union/tiled inverse | Supported | Supported | Full forward and reverse mapping validation |
| KV device prepared binding | Supported | Supported | `BindingGuard`: snapshot/pointer/bytes/shape/op/config |
| MoE Host plan cache / prepared workspace | Supported | Supported | `--plan-cache`, `--prepared` |
| MoE device prepared binding | Supported | Supported | `kge_moe_runner --prepared`; `BindingGuard` over snapshot/pointer/rows/cols/mode/row_limit/plan fingerprint; `--invalidate-binding-at` |
| Backend contract / GE adapter / artifact cache | Supported | Supported (MoE GE FP32 plan adapter; KV/Beam capability contract) | `backend.hpp` capability/fallback, ArtifactCache, differential check, `--backend`, `--dump-plan`, KV/Beam backend plan/dump/cache/budget |
| Distributed halo / paged offload | Planned | Not supported | Host design direction only |
| Autograd/VJP | Not supported | Not supported | Bidirectional MappingContract reserved |

## 2. Strategy and Fallback

| Strategy | Selection condition | Fallback |
|---|---|---|
| Dense serial/parallel | `CostModel` estimate; `--decision-strategy auto/serial/parallel` | Small tasks fall back serial |
| KV `auto` | Greedy bucket + associative/deterministic + overlap/budget/min_rows | Direct plus fallback reason |
| KV `shared` | Explicit; ignores min_rows, keeps algebra/overlap/budget | Direct (non-associative/non-deterministic/low_overlap/budget) |
| KV `tiled` | Contiguous tiles by `tile_relations`/`tile_rows`, shared/direct per tile | Tile low-overlap/budget/algebra falls back direct |
| KV `direct` | Force per-relation direct | None |
| Plan cache | Snapshot/version/config match | Rebuild and record invalidations/evictions |
| Prepared binding | Guard validation passes | Guard invalidation rebuilds binding |

## 3. Benchmark Protocol

- **Primary comparison**: ordinary PyTorch/torch_npu user implementation without KGE-LANG (before) vs KGE-LANG runner (after); identical workload/dtype/full validation; Host and E2E reported separately; internal grouped/bucketed and CANN GE are ablation/reference only;
- **Host pre-NPU**: `plan_ms_total`, `select_ms`, `decision_ms`, `group_plan_ms`, `pack_ms`, `host_pre_npu_ms`;
- **Execution segments**: report `launch_ms_total`, `sync_wait_ms`, `d2h_ms`, `e2e_ms` separately;
- **KV device**: `plan_ms/h2d_kv_ms/prepare_ms/binding_ms/launch_ms/sync_wait_ms/e2e_ms`;
- **Correctness**: full token validation, checksum, `plan_equivalent`, KV CPU reference;
- **Cache/binding scope**: `plan_cache_*`, `prepared_mode/prepare_ms`, `binding_*` are reported separately; cache hits and prepare time are not mixed into planning time;
- **Host-only vs E2E**: E2E never substitutes for Host pre-NPU conclusions; every performance claim states boundary, workers, sample count and repetitions.
