---
title: "Comparison"
description: "Where KGE-LANG fits relative to batching, grouped execution, static graph engines, and compiler projects like TIGA-lang."
---

# Comparison & Positioning

KGE-LANG is deliberately scoped: it targets **dynamic heterogeneous Host orchestration** and excludes cases where simpler execution models are already strong.

## Execution approaches

| Approach | Strength | Limitation | KGE-LANG position |
|---|---|---|---|
| Homogeneous batching | Simple, high throughput for equal-shape decode | Poor for heterogeneous shapes/weights/constraints; padding overhead | Falls back to batching/static graphs for homogeneous dense decode |
| Per-relation executor/stream | Naively parallel | CANN/ATen Host lock contention and submission explosion | Rejected; parallelize Host metadata planning instead |
| Grouped/bucketed Host execution | Better packing than per-relation | Repeated shape/descriptor work; limited merge/share/decision semantics | Relation-centric planning + grouping + decisions outperform it on heterogeneous workloads |
| Static graph engine (e.g., CANN GE) | Very low Host submit for precompiled graphs | Does not dynamically plan relations; graph load cost; shape/control-flow rigidity | Lower static submit measured (0.430 ms vs ~0.56 ms relation Host span), but relation planning handles dynamic descriptors and merging |
| Compiler/JIT projects (e.g., TIGA-lang) | Rich programming model, IR, passes, autograd for graph message passing | Different abstraction and target path | KGE-LANG borrows relation/planning/contract ideas while focusing on Ascend Host orchestration for inference workloads |

## TIGA-lang relationship

The public [TIGA-lang](https://walkerchi.github.io/TIGA-lang/zh) project is a JIT compiler for graph message passing with a Python programming model and automatic differentiation. It inspired several design ideas visible in KGE-LANG:

- explicit relation/semantics before physical execution;
- pass/pipeline thinking and decision diagnostics;
- caching/prepared reuse guarded by explicit invariants;
- contract-based correctness checks (reducer/mapping/resource).

KGE-LANG is **not** a general autograd JIT compiler: it is a C++ Host orchestration framework targeting real Ascend ACLNN execution for dynamic heterogeneous inference. Autograd/VJP and distributed halo/paged offload remain future/planned directions.

## Boundary cases

- **Dense decode**: no claimed advantage; batching/static graph is retained.
- **Small workloads**: planning overhead can dominate; cost model/auto thresholds fall back serial.
- **Device-heavy workloads**: Host gains may be hidden by device time; evaluate Host pre-NPU and E2E separately.

## Evidence

See [Results](../benchmarks/results.md) and `reports/consolidated_results.md` for the fair baselines, ablations, and boundary measurements (including grouped/bucketed baselines and CANN GE static graph baseline).
