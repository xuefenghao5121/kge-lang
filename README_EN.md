# kge-lang: Relation-Centric Host Orchestration (Real-NPU Implementation)

A **Host-side relation planning and aggregate execution framework** for dynamic heterogeneous
inference (generative recommendation, MoE, multi-tower, constrained beam search, etc.).
The optimization target is **Host orchestration overhead**, not NPU device operator latency.
Homogeneous dense decode is explicitly marked as a batching fallback.

## Core Idea

1. **Relation Planning Layer**: for a batch of independent relations (shape, TopK/KV descriptors,
   Trie constraints, op/weight/group), parallel pure-CPU Host planning performs validation,
   InferShape/block statistics, Tiling, MemPlan, mask/grouping/packing offsets—without device
   calls or device allocations.
2. **Aggregate Execution Layer**: group relations by op/weight, pack rows without padding,
   preallocate/reuse buffers, issue one aggregate ACLNN launch per group, and overlap Host
   planning/submission with device execution via double-buffered async pipelines. Homogeneous
   dense decode falls back to batching via the cost model.

## Real-NPU Results (Ascend910_9362, CANN 9.2.0)

| Scenario | Key Host-side results |
|---|---|
| Real MoE (111 relations, real TopK descriptors) | Host plan 2.50→0.38 ms (6.55×); Host span ~0.56 ms vs grouped/bucketed ~2.68/2.70 ms |
| Real MoE 1M long sequence (2048 relations, Host-isolated) | Host span 93.94→8.08 ms (11.6×); identical exact-packed device wait 125.6 ms |
| MoE 1M×4-batch async pipeline (8192 relations) | Host span 1499→114 ms; throughput 2.58M→7.76M tok/s (p50); maxerr=0 |
| Multi-tower 1M×4-batch async (6144 relations) | Host span 1123→84.6 ms (13.3×); e2e 2.37× |
| Constrained Beam (real OneRec SID Trie, 256 branches) | Host span 790→53.6 ms (14.7×); e2e 13.5×; logits maxerr=0 |
| Fair baseline (parallel-plan grouped_packed) | 111 relations Host span p50 0.646 ms, close to relation ~0.56 ms; gains come from relation planning + grouped packing, not threading alone |
| CANN GE graph baseline (async Host submit) | 0.430 ms (static precompiled graph, excludes dynamic relation planning; graph load ~10.4 s) |

See [reports/consolidated_results.md](reports/consolidated_results.md) and
[reports/final_supplement_validation.md](reports/final_supplement_validation.md) for the full summary and scope boundaries.

## Design & Reports

- Design overview and code/report index: [docs/relation_centric_orchestration.md](docs/relation_centric_orchestration.md)
- Consolidated results: [reports/consolidated_results.md](reports/consolidated_results.md)
- Detailed real-NPU reports:
  - [reports/planner_agg_validation.md](reports/planner_agg_validation.md)
  - [reports/moe_hetero_component_validation.md](reports/moe_hetero_component_validation.md)
  - [reports/moe_long_sequence_1m_validation.md](reports/moe_long_sequence_1m_validation.md)
  - [reports/async_overlap_validation.md](reports/async_overlap_validation.md)
  - [reports/multitower_async_validation.md](reports/multitower_async_validation.md)
  - [reports/constrained_beam_relation_validation.md](reports/constrained_beam_relation_validation.md)
  - [reports/ge_baseline_validation.md](reports/ge_baseline_validation.md)
  - [reports/final_supplement_validation.md](reports/final_supplement_validation.md)

English versions are available under `reports/en/` and `docs/relation_centric_orchestration_EN.md`.

## Directory

| Path | Contents |
|---|---|
| `cpp/qwen_host_orch/` | Two-level structure, MoE/multi-tower/constrained-beam C++ real-NPU runners and build scripts |
| `cpp/onerec_kge/` | OneRec-1.7B C++ Host offload (shared weights, GIL-free, real ACLNN) |
| `cpp/cann_backend/`, `cpp/minimal_npu_op/` | CANN ACLNN reference backend and minimal custom operator validation |
| `scripts/` | Workload construction (real weights/routing/Trie/descriptors) and real-NPU benchmark scripts |
| `data/` | Real-NPU validation artifacts (JSON/log) |
| `reports/` | Final real-NPU validation reports (`reports/en/` for English) |
| `docs/` | Framework design overview |
| `proto/`, `ge/` | Legacy x86 prototype and GE simulation source code (retained as source only) |

## Build & Run

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_planner_agg.sh
bash cpp/qwen_host_orch/build_moe.sh
```
