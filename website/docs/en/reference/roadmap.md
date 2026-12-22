---
title: "Roadmap"
description: "Current status, productization directions, and explicit non-goals for KGE-LANG."
---

# Roadmap

## Supported today

- C++ relation planning and aggregate execution runners for MoE, multi-tower, constrained beam, and KV workloads.
- Real Ascend NPU execution with ACLNN kernels and full validation.
- Relation decision layer: merging, weight sharing, KV strategies, dependency scheduling, mapping/coverage checks.
- Multi-entry LRU plan cache with snapshot keys and prepared workspace.
- Device prepared binding with `BindingGuard` for KV and MoE.
- Runtime reference checking, typed diagnostics, ResourcePlan/budget, ReducerContract/MappingContract.
- Unit tests and real-NPU validation reports.

## Productization directions

1. **Stable C++ SDK**: expose `Relation/HostPlanner/AggregateExecutor/Backend` interfaces, memory pools/workspaces, multi-device/multi-stream support, metrics/timeline.
2. **Python binding/plugin**: integrate with existing inference frameworks and models (OneRec/HSTU and similar dynamic recommendation models).
3. **Unified constrained-beam path**: move the validated Python/C++ beam experiments into the common relation planning/execution framework.
4. **Operator coverage**: broaden generic op/ACLNN coverage, error handling, and diagnostics.
5. **Packaging and CI**: CMake/wheel packages, automated regression sweeps, and reproducible benchmark artifacts.

## Planned capabilities

- Distributed halo / paged offload (Host design direction; not yet implemented).
- Custom reducer lowering/contracts beyond `sum`/`max`.
- More flexible async scheduling and multi-stream overlap policies.

## Explicit non-goals / boundaries

- Autograd / VJP support is not implemented; MappingContract reserves bidirectional semantics only.
- Homogeneous dense decode is not positioned as a relation-orchestration win; it falls back to batching/static graphs.
- KGE-LANG does not claim device kernel speedups; optimization scope is Host orchestration.

## How to contribute

- Run CPU unit tests before real-NPU experiments.
- Use `--reference-check` and full validation for every optimization.
- Record Host/device metrics separately and update both Chinese and English docs/reports.
- See the repository README and `reports/` for validation conventions.
