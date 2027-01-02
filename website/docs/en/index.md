---
title: "KGE-LANG"
description: "Relation-centric Host orchestration for dynamic heterogeneous inference on Ascend NPU."
---

# KGE-LANG

**In one sentence: KGE-LANG is a relation-centric Host orchestration layer in front of the NPU. It turns the many dynamic, scattered operations of an inference step into relations, performs merging/planning/scheduling on CPU, then hands the result to ACLNN or GE for real execution.**

It does not replace ACLNN/GE and does not tune NPU kernels. Its core value is reducing Host-side planning, packing, allocation, dispatch, and repeated computation overhead.

## What problem it solves (start from an MoE example)

Suppose one inference step has 1024 tokens and the router assigns them to 4 experts:

```text
tokens:  0 1 2 3 4 5 6 7 ... 1023
route:   0 1 0 2 1 3 0 2 ...
```

A naive Host implementation typically does this:

- scan tokens and build per-expert index lists;
- repeat shape calculation, buffer allocation, H2D, launch, D2H per expert/chunk;
- prepare shared weights repeatedly for multiple chunks;
- replan for every request; ACLNN and GE each duplicate similar decisions;
- many small operations inflate Host dispatch, padding, and launch count.

KGE-LANG abstracts these dynamic operations into relations first, then orchestrates them uniformly:

```text
             dynamic workload (MoE / multi-tower / KV / Beam)
                              │
                              ▼
                    build a batch of Relations
                              │
                              ▼
          Host relation planning & decisions (CPU)
   merge same-weight/same-expert relations · KV union/tile · cost model
                              │
                              ▼
                   ExecutionPlan + Schedule
       groups / reads / writes / slots / streams / workspace / events
                              │
                 ┌────────────┴────────────┐
                 ▼                         ▼
          ACLNN backend execution       GE lowered execution
          (C++ runner)                 (GELoweringPlan -> GE Graph/Session)
                 │                         │
                 └────────────┬────────────┘
                              ▼
                  output scatter + full validation
```

## What exactly is "a relation"?

**A relation is one dynamic operation instance: which input rows, which weight/KV view, which operation, and which output rows to write back.**

It is not an edge between two graph nodes and not a weight by itself. More precisely, it is a task edge:

```text
input row set  ──[operation + weight/KV view]──▶  output row set
```

### Example 1: one MoE expert relation

```text
Relation {
  kind      = Dense MLP
  expert    = 0
  op        = gate -> up -> SiLU-mul -> down
  weight    = expert0 gate/up/down (WeightKey.storage=1)
  rows      = [0, 3, 6, 7, ...]   // tokens routed to expert0
  reads     = [0, 3, 6, 7, ...]   // read these rows from input
  writes    = [0, 3, 6, 7, ...]   // write result back to these rows
  shape     = {K=1536, NE=2240}
}
```

In plain words: **"take the input token rows routed to expert0, run them through expert0's MLP weights, and write results back in place."**

### Example 2: one KV relation

```text
Relation {
  kind      = SparseKV
  op        = sum / max
  kv_view   = KV[0..131071, 0..63]
  indices   = [0, 8, 16, ...]     // KV rows read by this relation
  rows      = 256
  writes    = output_id=0
}
```

Meaning: **"read these 256 rows from the shared KV, reduce by sum/max, write to output row 0."**

When multiple relations share the same expert weight or the same KV index set, Host decisions merge them into one group and execute once; that is the origin of relation-centric orchestration.

### Code logic (simplified)

```cpp
// Conceptual core data flow (source headers linked at the bottom)
struct Relation {
  Kind kind;              // Dense / SparseKV / Beam...
  int expert;             // MoE expert / tower
  WeightKey weight;       // shared weight key (storage + shape + view)
  std::vector<size_t> reads;   // input rows (token or KV rows)
  std::vector<size_t> writes;  // output scatter rows
  // KV: indices / reducer; Beam: branch/trie commands
};

// 1) relations -> decision plan (Host CPU)
DecisionPlan dp = decide(relations, options);

// 2) decision plan -> execution plan/schedule
ExecutionPlan ep = to_execution_plan(dp, workload); // includes rewrite/fusion/verify
PlanSchedule sched = build_schedule(ep, width, elem_bytes, double_buffer, streams);

// 3) backend execution
// ACLNN: prepared binding + aggregate launch + scatter
// GE:    GELoweringPlan -> GE Graph/Session -> execute
```

## What does "executable capability" mean?

"Executable capability" here does not mean "we can draw a plan". It means:

> **Starting from Relation input, the system can plan/decide/lower/bind on Host, execute on a real NPU, and pass full output validation end to end.**

A capability counts as executable only when all four hold:

1. **Host can plan**: produces valid DecisionPlan / ExecutionPlan / Schedule;
2. **Backend can lower/bind**: ACLNN can submit directly, GE can build an execution graph;
3. **Real device can execute**: runs on actual Ascend NPU;
4. **Result can be validated**: output matches reference, mapping/budget/contracts are fail-closed.

### Currently executable end to end

| Capability | Host planning | Real NPU execution | Notes |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | Supported | Supported | ACLNN `gate -> up -> SiLU-mul -> down`; serial/parallel/auto/decision |
| Shared-weight expert merge | Supported | Supported | merge by `WeightKey.storage`; shared MoE 4 groups -> 1 group |
| Relation rewrite / legality verifier | Supported | Supported | canonicalize / fuse_same_expert / verify, `rewrite_verified=1` |
| KV `auto/shared/tiled/direct` | Supported | Supported | `kge_kv_runner`; ACLNN IndexSelect + ReduceSum/ReduceMax |
| MoE/KV/Beam backend comparison | Supported | Supported (ACLNN/GE) | one ExecutionPlan lowers to ACLNN and GE |
| Plan cache / prepared binding | Supported | Supported | PlanCache / ArtifactCache / BindingGuard |
| Schedule/event/workspace plan | Supported | Supported (plan + verify) | slot/workspace/events/join, `schedule.verified=true` |
| Incremental group reuse | Supported | Verified | IncrementalGroupCache reuses unchanged groups |
| ResourcePlan / memory budget | Supported | Fail-closed | reject over-budget metadata |
| Distributed halo / paged offload | Planned | Not supported | Host design direction only |
| Autograd / VJP | Not supported | Not supported | bidirectional MappingContract reserved |

## Why relation-centric orchestration? (logical chain)

1. **Scenario problem**: in dynamic inference, which tokens go to which expert and which KV rows are repeatedly read change every request; fixed static shapes are unrealistic, while per-token/per-relation backend calls create heavy Host overhead.
2. **Why backends alone are not enough**: ACLNN/GE only execute; they do not know which relations share weights, which KV reads can be unioned, or which groups can fuse. Leaving these decisions to each backend duplicates logic.
3. **Abstract into relations**: expressing "input rows -> op/weight/KV -> output rows" as a Relation lets Host see sharing, merging, reuse, and scheduling opportunities in one place.
4. **Plan and decide on Host**: relation merging, shared weights, KV union/tile, cost model, memory/schedule planning all happen on CPU; workers never call ACL or allocate device memory.
5. **Aggregate execution and plan reuse**: contiguous pack per group, reused buffers/workspaces, fewer launches; prepared binding / plan cache / incremental group cache reuse prior results.
6. **Backends only lower/execute**: ACLNN and GE consume the same fused plan; relation fusion, rewriting, and validation are backend-agnostic Host capabilities.
7. **Verifiable gains**: measure Host submit, plan_ms, cache hit, group/launch count, workspace/event compliance; E2E is the final outcome, not the only metric.

## Measured at a glance (separated by protocol, fully sourced)

> The home page keeps only a few traceable conclusions; full tables, protocols and reproduction commands live on the [Results](benchmarks/results.md) page and in the committed reports. Every number below comes from a report or `data/` JSON committed on `origin/main` (commit `4742a94`); the different measurement protocols are listed separately instead of being mixed into one table.

### A. Typical-user before/after: PyTorch/torch_npu eager vs the KGE runner

Source: [`reports/en/before_after_user_baseline_validation.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/before_after_user_baseline_validation.md) (measured 2026-12-22 on real NPU `Ascend910_9362`, CANN 9.2.0, PyTorch/torch_npu 2.7.1, FP32; reproduction script `scripts/bench_before_after_npu.py`, raw results in `data/before_after_user_baselines/`); the same table is mirrored on the [Results](benchmarks/results.md) page. Host is submit/CPU work; E2E includes each side's own transfers and synchronization boundaries; validation is excluded from timing.

| Scenario | Host before -> after | Host speedup | E2E before -> after | E2E speedup |
|---|---|---:|---|---:|
| Short MoE 1024 (4 experts, 111 relations) | 0.517 -> 0.413 ms | 1.25x | 2.321 -> 1.232 ms | **1.88x** |
| Shared-weight MoE 1024 | 0.509 -> 0.369 ms | 1.38x | 2.438 -> 1.089 ms | **2.24x** |
| MoE 1M (2048 relations) | 0.550 -> 200.884 ms (different window, see note) | no speedup listed | 1892.127 -> 1747.485 ms | **1.08x** |
| KV identical sum (512x topk 256, 131072x64) | 33.466 -> 0.624 ms | **53.66x** | 33.581 -> 1.018 ms | **32.99x** |

Note: the KGE Host value `200.884 ms` for MoE 1M is the full CPU work of the parallel pack path (including packing/scatter); it is not the same window as the steady Host-submit microbenchmarks for short models, so no Host speedup is claimed from it. The long-workload conclusion is the E2E 1.08x and the report's boundaries.

### B. Host-submit microbenchmarks and same-backend contract validation (separate protocol; do not add to A)

Source: [`reports/en/backend_contract_validation.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/backend_contract_validation.md) Sections 21/24/25 (2026-12-22, same machine, CANN 9.2.0, FP32, prepared steady state).

- **Host enqueue microbenchmarks** (the per-iter pack + H2D + launch window, not an E2E metric): short MoE 0.491 -> **0.135 ms** (3.6x), shared-weight MoE 0.518 -> **0.045 ms** (11.5x), shared-weight multi-tower 0.499 -> **0.039 ms** (12.7x). The narrower FP32 `launch_ms` window is 0.045 -> 0.040 ms (Section 25); it must not be mixed with the submit window or added to E2E numbers.
- **Same-backend steady E2E (Section 21 aligned boundary)**: short MoE 2.563 -> **1.804 ms** (1.42x), shared-weight MoE 2.370 -> **2.136 ms** (1.11x), shared-weight multi-tower 2.528 -> **2.288 ms** (1.10x), MoE 1M 2224.009 -> **2170.060 ms** (1.02x), multi-tower 1M 2349.386 -> **2222.020 ms** (1.06x). The KGE+GE path is a separate backend protocol (shared MoE/multi-tower steady about 4.545/4.554 ms vs a GE direct baseline around 7.619 ms; see report Sections 18-21); the shorthand **"7.619 -> 4.525 ms" must not be used**.

### C. OpenFold GE orchestration (OF-GE-Orch, CANN 9.3.0 real device, same-backend GE direct vs KGE-lowered)

Sources: [OpenFold GE Orchestration Benefit](scenarios/openfold-ge-orchestration.md) and [`reports/en/openfold_ge_orch_benefit.md`](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md) ([Chinese report (中文)](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)). Environment/identity: CANN 9.3.0, Ascend910, `/dev/davinci4,5`; base commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` plus a dirty-worktree snapshot; formal five-round evidence run `orch-full-20270101T0632Z-a4d78ae`.

- **140 cells, 80 differentials, 480 direct-vs-lowered NPZ file pairs**, direct-vs-lowered `max_abs_diff = 0.0`, 80/80 `structure_ok=true`; the O5 final review verdict is **PASS** (open blocker/major/minor = 0/0/0).
- Same-strategy lowering vs direct is at **steady parity**; the ~2x/6x grouped/padded decrease is a **physical grouping strategy gain** from fewer execution groups, equally available with manual direct strategies, and **must not be attributed to KGE orchestration**.
- Median KGE Host prepare is positive (about **+9 to +77 ms**), a real cost rather than a gain; Host prepare, cold, H2D/D2H and validation must never be added to steady.
- Boundaries: a fixed six-instance fixture (lengths `59,59,48,48,32,32`) plus four small real modules; this **does not extrapolate to full OpenFold/AlphaFold end-to-end and no KGE-specific E2E speedup is claimed**; plan/graph/session cache and async overlap were not implemented or validated in this run.
- The earlier strict T5 OF-GE-2x2 matrix passed **28/28 cells** (CANN 9.3.0, `/dev/davinci12,13`); see the [OpenFold / AlphaFold real-module scenario](scenarios/ai4s-openfold.md).

## Choose a path

### Use KGE-LANG

1. [Quick Start](getting-started.md) — build C++ runners and execute a real MoE workload.
2. [Core Concepts](concepts.md) — relations, Host planning, aggregate execution, decision plans, KV strategies, and contracts.
3. [Relation Exec](guides/relation-exec.md) — serial/parallel/auto/decision planners.
4. [KV Runner](guides/kv-runner.md) — shared/tiled/direct KV plans with ACLNN kernels and prepared bindings.

### Scenario experiments and OpenFold GE validation

1. [OpenFold GE Orchestration Benefit](scenarios/openfold-ge-orchestration.md) — OF-GE-Orch three-layer attribution, relation ledgers, 140 cells / 80 differentials and the Host timing protocol (CANN 9.3.0).
2. [OpenFold / AlphaFold real modules](scenarios/ai4s-openfold.md) — strict T5 OF-GE-2x2 28/28, historical ACLNN/GE evidence and timing corrections.
3. [Scenario index](scenarios/index.md) — unified protocol and boundaries for MoE/KV/Beam, GNO and OpenFold.
4. Authoritative reports (GitHub-pinned to commit `4742a94`): [English OF-GE-Orch report](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md), [Chinese report (中文)](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md), [before/after user baseline](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/before_after_user_baseline_validation.md), [backend contract validation](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/backend_contract_validation.md).

### Understand the internals

1. [Architecture Overview](internals/architecture.md) — complete technical architecture and guidance.
2. [Relation Planning](internals/relation-planning.md) — sharding, grouping, coverage checks.
3. [Decision Layer](internals/decision-layer.md) — merging, weight sharing, KV unions, scheduling, contracts.
4. [NPU Backend](internals/npu-backend.md) — ACLNN/GE lowering, caches, performance protocol.
5. [Roadmap](reference/roadmap.md) — next relation-centric Host development plan.
