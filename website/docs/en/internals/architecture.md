---
title: "Architecture Overview"
description: "Complete KGE-LANG technical architecture and guidance: one relation-centric Host orchestration model with two backend lowering/execution layers."
---

# Architecture Overview and Technical Guide

> This is the normative technical architecture guide for KGE-LANG. Core principle: **KGE-LANG is one relation-centric Host front-end orchestration framework; ACLNN and GE are two execution backends under the same relation plan, not two separate technical models.**

## 1. Purpose and position

KGE-LANG is a Host front-end orchestration layer: it accepts MoE, multi-tower, shared-weight, KV, and Beam workloads, builds and merges relations on Host CPU, makes weight/KV sharing decisions, plans execution and scheduling, then lowers the plan to a backend.

The acceptance goal is **relation-centric Host orchestration acceleration**, not replacing ACLNN/GE or optimizing backend kernels/engines:

- Same-backend comparison: no-KGE baseline vs KGE+backend;
- Host metrics: Host submit (pack/H2D/launch), plan_ms, cache/binding hits;
- Backend metrics only validate whether relation-plan lowering yields real structural gains;
- GE 1M large-MatMul backend throughput is not an acceptance metric.

## 2. Overall architecture

```text
Workload / API entry
(MoE, multi-tower, shared weights, KV, Beam)
          │
          ▼
Relation representation
- Dense/MLP relation: WeightKey / WeightStorage / shape / group
- SparseKV relation: KVKey / indices / reducer / snapshot
- Beam: branch / Trie / BackendPlan commands
          │
          ▼
Unified relation decision layer (Host CPU)
- DecisionPlan
- CostModel / relation merging / shared-weight physical grouping
- KV union / shared / direct / tiled decisions
- ResourcePlan / MappingContract / ReducerContract / verify_plan
- PlanCache / ArtifactCache / BindingGuard
          │
          ▼
Unified execution plan & schedule layer (Host CPU)
- ExecutionPlan: groups / reads / writes / expert
- ExecutionSchedule: slots / waves / streams / fingerprint
- Prepared Binding / resident buffers / async slot / multi-stream
- BackendPlan / capability / precision / budget / differential
          │
          ├──────────────────────────────┐
          ▼                              ▼
   ACLNN backend                     GE backend
   C++ runner execution              GELoweringPlan v2-v5
   aclnnMatmul / Silu / Mul          GE GraphBuilder / Session
   KV Gather / Reduce                Python adapter + fast host binding
   Beam Matmul                       KV plan/graph artifact cache
```

## 3. One model, two backends

ACLNN and GE share all Host orchestration assets:

- Relation IR: `Relation`, `DecisionWorkload`, `WeightKey`, `KVKey`;
- Decisions: `DecisionPlan`, `CostModel`, shared-weight merging, KV union/shared/direct/tiled, `verify_plan`;
- Plan: `ExecutionPlan` groups/reads/writes;
- Schedule: `ExecutionSchedule` slots/waves/streams/fingerprint;
- Cache/binding: PlanCache, ArtifactCache, prepared binding, BindingGuard;
- Backend contract: `BackendCapabilities/Registry/BackendPlan`, fallback, precision, budget, differential.

| Dimension | KGE+ACLNN | KGE+GE |
|---|---|---|
| Shared relation model | Yes | Yes |
| Shared DecisionPlan/ExecutionPlan | Yes | Yes |
| Shared CostModel/relation decisions | Yes | Yes |
| Execution mechanism | C++ direct ACLNN kernels | GE GraphBuilder/Session |
| Schedule lowering | prepared / resident / async slot / multi-stream | per-stream graph, schedule metadata, partial concurrency |
| Integration | inside C++ runner process | Python GE adapter + GE runtime |
| Current role | main execution backend for current workloads | backend validating structural gains of relation-plan lowering |

## 4. Layer responsibilities

### 4.1 Relation representation

- Dense/MLP: `WeightKey.storage`, shape/group, tokens/reads/writes;
- SparseKV: `KVKey` (storage/rows/width/dtype/reducer/snapshot), `indices`, `output_id`;
- Shared weights: multiple relations/groups may reference the same `WeightKey.storage`;
- All planning depends only on these descriptors and plans, not backend internals.

### 4.2 Relation planning and decision

- `DecisionPlan`: merge relations, detect shared weights, choose KV strategy, group by dependency/cost, collect diagnostics;
- `CostModel`: shared group rows/tile, KV union/shared/direct/tiled, backend estimates;
- Relation merging: same-expert/same-weight groups, shared-weight by storage, KV union shared groups vs direct/tiled;
- `ResourcePlan` / `MappingContract` / `ReducerContract`: fail-closed resource/mapping/reducer checks;
- `verify_plan`: validates grouping, coverage, mapping, relation consistency;
- `PlanCache`: cache by relations/KV/weight snapshot + config fingerprint;
- Worker threads process Host metadata only; no ACL calls, no device allocation.

### 4.3 Execution plan and schedule

- `ExecutionPlan`: physical groups, members, offsets, reads/writes, resource metadata;
- `ExecutionSchedule`: slots, waves, streams, fingerprint, plan JSON/DOT;
- Prepared binding: one-time pack/H2D per plan; BindingGuard invalidates on snapshot change;
- Resident per-group buffers/tensors;
- Async slots and multi-stream;
- Host goal: eliminate per-run Python/routing/planning overhead and reduce alloc/copy/launch count.

### 4.4 Backend contract

- `BackendCapabilities/Registry`: capability, dtype, constraints, fallback;
- `BackendPlan`: backend commands (group/slot/op/rows);
- Performance main table uses FP32;
- `ArtifactCache` / disk cache for plan/graph/binding artifacts;
- Differential/reference validation;
- Budget/fallback failures are explicit and auditable.

### 4.5 ACLNN backend

- Location: `cpp/adapters/qwen/kge_moe_runner.cpp`, `kge_kv_runner.cpp`, `kge_beam_runner.cpp`;
- MoE/Multi: ExecutionPlan-driven `aclnnMatmul`, `aclnnSilu`, `aclnnMul`; FP32 path supports prepared binding, resident buffers, 2 output slots (<=512MB), launch all groups then one sync;
- KV: ACLNN Gather + ReduceSum/ReduceMax with plan cache amortization and KV plan dump;
- Beam: Host Trie/branch command validation + ACLNN MatMul;
- Metrics: plan_ms, pack_ms, h2d_ms, launch_ms, sync_wait_ms, d2h_ms, scatter_ms, e2e_ms_per_iter.

### 4.6 GE backend

- Location: `scripts/kge_ge_lowering.py`, `ge_backend_adapter.py`, `ge_kv_adapter.py`, `ge_beam_adapter.py`, `ge_host_tensor.py`;
- Sole input: KGE `ExecutionPlan/BackendPlan`;
- Lowering evolution: v2 shared weight inputs; v3 same-expert relation-group batch fusion; v4 per-stream lowering from ExecutionPlan schedule with concurrent streams; v5 1M row-tile persistent per-expert subgraph experiment (not an acceptance target);
- KV: plan-driven shared union/direct lowering + plan/graph artifact cache;
- Beam: BackendPlan command binding + single MatMulV2 lowering;
- Host tensor: NumPy buffer + ctypes `EsCreateEsCTensor`, avoiding Python list serialization;
- Principle: GE adapter only consumes plans and never duplicates relation planning logic.

## 5. End-to-end flow

1. Load workload (raw BF16 data; execution/validation unified to FP32);
2. Build Relation/DecisionWorkload;
3. CostModel + decision -> DecisionPlan;
4. Generate ExecutionPlan/ExecutionSchedule + BackendPlan;
5. Execute backend path: ACLNN prepared binding/resident/async slots/launch or GE lowering/graph/session/stream/event/slot;
6. Output/scatter/validation outside timing;
7. Report Host and E2E metrics with plan/prepare/load separated.

## 6. Correctness and safety boundaries

- Optimizations must be relation-plan driven, auditable, fallback-capable;
- Reference validation, differential, budget, mapping/reducer contracts explicit;
- Never fabricate unmeasured numbers (e.g. GE 1M backend throughput);
- Main precision is FP32; BF16 is historical/appendix only;
- Small row-tolerance exceedance in 1M multi-tower is an FP32-vs-BF16-reference boundary, not a kernel error;
- Host workers never call devices; execution aggregates instead of one stream per relation.

## 7. Performance protocol

- **Cold**: includes plan/prepare, input H2D, launch, sync, output D2H, scatter;
- **Steady**: resident inputs/weights/bindings; aligned baseline and KGE boundaries;
- Host submit = pack + H2D + launch; plan_ms separate;
- GE load_ms / graph build separate; validation outside timing;
- Warmup then >=5 iterations, median/variance;
- Split main tables into Host orchestration gains and backend E2E to avoid confusion.

Current FP32 validation conclusions:

- Host enqueue speedup: short MoE 3.6x, shared MoE 11.5x, shared multi-tower 12.7x;
- Steady E2E speedup: short MoE 1.42x, shared 1.10-1.11x;
- KGE+GE lowering structural gain: shared MoE 7.619->4.545ms, shared multi-tower 7.612->4.554ms;
- KV plan cache: amortized 0.198ms at repeat=5.

## 8. Guidance and boundaries

1. Relation planning/merging/sharing/CostModel/schedule stay in the unified Host layer;
2. Backends only lower/execute and never fork relation decisions;
3. GE 1M large-MatMul throughput is not an acceptance target;
4. Continue Host track: plan/decision cost, group/launch merging, cache/binding, KV plan amortization, Beam active-relation pruning;
5. Any backend extension must pass BackendCapabilities/BackendPlan contracts and use matched precision/protocol;
6. Docs/reports must match code; sync bilingual docmd on every change.

## 9. Source index

- Relations/decisions: `cpp/adapters/qwen/relation_decision.hpp`, `relation_plan.hpp`, `execution_schedule.hpp`
- Cache/binding: `cpp/adapters/qwen/plan_cache.hpp`, `backend.hpp`
- Backend runners: `kge_moe_runner.cpp`, `kge_kv_runner.cpp`, `kge_beam_runner.cpp`
- GE lowering/adapters: `scripts/kge_ge_lowering.py`, `ge_backend_adapter.py`, `ge_kv_adapter.py`, `ge_beam_adapter.py`, `ge_host_tensor.py`
- Benchmarks/reports: `scripts/bench_before_after_npu.py`, `reports/backend_contract_validation*.md`


## 25. TIGA-inspired changes: rewrite pipeline / backend-agnostic fusion / cost calibration and incremental cache foundation

1. **Explicit relation rewrite pass pipeline**: added `cpp/adapters/qwen/relation_rewrite.hpp`
   - canonicalize read/write pairs (when no members);
   - fuse_same_expert: merge same-expert/shared-weight groups with member start offsets fixed;
   - deterministic group ordering + stats.
2. **Move expert-batch fusion into shared ExecutionPlan**
   - `to_execution_plan` applies `rewrite_execution_plan`, so ACLNN and GE share the fused plan;
   - shared MoE plan: 4 groups -> **1 group**; KGE+ACLNN FP32 launch_ms 0.045->0.040ms, e2e 2.122ms, validation 1024/1024;
   - same fused plan consumed by GE lowering: groups=1, expert_batches=1, e2e **4.499ms**, validation 1024/1024; proves relation fusion is a backend-agnostic Host planning result.
3. **Cost calibration and incremental cache foundation**
   - `BackendCostModel` adds measured prepare/launch calibration fields and `calibrate()`; estimates prefer measured values;
   - existing snapshot PlanCache/BindingGuard plus new `IncrementalGroupCache` (group content-fingerprint reuse) provide the basis for multi-snapshot incremental reuse.


### 25.1 Cost model calibration and incremental cache API completed
- MoE/KV runners accept `--aclnn-cost-prepare-ns/--aclnn-cost-launch-ns/--ge-cost-prepare-ns/--ge-cost-launch-ns`; measured values feed `BackendCostModel::calibrate()`, backend estimates/selection and output `backend_cost_calibrated`;
- `IncrementalGroupCache` API completed: group content fingerprint reuse for unchanged groups with reused/new stats; existing snapshot PlanCache/BindingGuard keeps whole-plan hit/invalidation protection.


## 27. AI4S real-scenario tests: stage 1 / stage 2

### Stage 1: NeuralOperator real model forward
- Added `scripts/bench_ai4s_neuralop.py` loading real `neuralop` `GNOBlock` (neighbor search + channel MLP + segment reduce) and `FNO` (spectral conv);
- real library source injected with `--neuralop-source`;
- CPU real-model forward (FP32, warmup+iters):
  - GNO (256 points/128 queries/batch2/ch3): host 26.00ms, e2e 26.00ms, params 9475, output finite;
  - FNO (2x1x32x32, hidden16): host 25.38ms, e2e 25.38ms, params 22849, output finite;
- relation opportunity: GNO maps to neighbor gather + channel MLP + segment reduce (neighbor relations/shared weights/tiled reduce); FNO is regular dense spectral conv with limited relation space (negative control);
- boundary: NPU execution needs neuralop dependencies plus torch_npu support checks for neighbor/segment/FFT ops; only real-model CPU forward harness completed, no fabricated NPU/KGE speedup.

### Stage 2: OpenFold / AlphaFold real module forward
- Added `scripts/bench_ai4s_openfold.py` loading real OpenFold source modules:
  - `TriangleMultiplicationOutgoing` (Evoformer triangle multiplicative update);
  - `PairTransition` (Evoformer pair transition MLP);
- CPU: triangle (c_z16,c_hidden8,nres32) host 1.80ms, e2e 1.81ms, params 1008, output finite;
- real NPU: triangle (c_z8,c_hidden4,nres16) host **0.612ms**, e2e **0.647ms**, output finite;
- boundary: full AlphaFold/OpenFold end-to-end needs multi-TB databases/weights/full JAX/PyTorch stack; current benchmark is real module forward only; module is dense pair/attention dominated with limited relation-centric space, recorded as a potential negative-result scenario.


### 27.1 NPU real-device execution correction (not fabricated)

After installing real neuraloperator dependencies in the NPU container via `remote_tool.sh` + `pip install --target /tmp/no_deps neuraloperator`, we ran real NeuralOperator with `PYTHONPATH=/tmp/no_deps:$PYTHONPATH` and `--device npu`:

- **GNOBlock on real NPU**: 256 points / 128 queries / batch2 / ch3, host **44.48ms**, e2e **44.53ms**, output_finite=true, checksum=988.2289;
- **FNO on real NPU failure boundary**: `torch.fft.fftshift` hits `isDifferentiableType INTERNAL ASSERT FAILED` on torch_npu; recorded as a torch_npu FFT operator boundary, not reported as success;
- OpenFold TriangleMultiplicationOutgoing on real NPU (measured earlier): c_z8/c_hidden4/nres16, host **0.612ms**, e2e **0.647ms**, output_finite=true;
- Correction: the earlier "NPU not run/missing dependencies" statement was inaccurate; the remote container supports pip. Stage 1 now includes real-NPU GNO execution and FNO operator boundary, and stage 2 includes real-NPU OpenFold module execution.


## 28. AI4S real-device CPU-vs-NPU strict numerical validation

Both real-model harnesses now run a CPU reference with identical weights/inputs (FP32, tol=0.05):

- **NeuralOperator GNOBlock (NPU)**: 256 points/128 queries/batch2/ch3, host 45.47ms, e2e 45.53ms, `reference_max_abs_err=0.0001626`, `reference_validation_ok=1`, output finite;
- **OpenFold TriangleMultiplicationOutgoing (NPU)**: c_z8/c_hidden4/nres16, host 0.640ms, e2e 0.677ms, `reference_max_abs_err=0.0`, `reference_validation_ok=1`, output finite;
- FNO NPU still records the `torch.fft.fftshift` operator-boundary failure, no fabricated result.


## 29. Protocol correction: CPU is validation oracle only; performance baseline must be CPU Host + NPU execution

CPU-only forward is not a user scenario; it is only a same-weight/same-input numerical oracle. The real user path is **Host CPU orchestration + NPU execution**. The AI4S harness now reports the real CPU+NPU path (weights resident on NPU; per iteration CPU input -> H2D -> NPU forward -> sync -> D2H):

| Model | device-resident step | **CPU+NPU user Host** | **CPU+NPU user E2E** | CPU-vs-NPU max_err |
|---|---:|---:|---:|---:|
| NeuralOperator GNOBlock (NPU) | 45.29ms | **39.38ms** | **39.48ms** | 0.0, validation ok |
| OpenFold TriangleMultiplicationOutgoing (NPU) | 0.645ms | **0.543ms** | **0.631ms** | 0.0, validation ok |

CPU reference is for numerical validation only; future KGE Host orchestration performance must be compared on the real CPU+NPU user path (Host submit + E2E), never CPU-only or device-only step as end-to-end baseline.


## 30. NeuralOperator GNO relation-plan prototype (real CPU+NPU comparison)

Added `scripts/bench_ai4s_gno_kge.py`: KGE relation-plan prototype on real `GNOBlock`:
- Host precomputes neighbor relation (neighbors_index/row_splits), groups queries, binds shared channel_mlp weights;
- steady-state reuses relation plan (skips per-iteration neighbor_search) and invokes the same neuralop integral kernel;
- baseline is real GNOBlock full CPU+NPU user path (re-runs neighbor search each iteration).

Real NPU (256 points/128 queries/ch3/hidden32, FP32, CPU input->H2D->forward->sync->D2H):
- baseline host/e2e: **40.238 / 40.320 ms**;
- KGE plan host/e2e: **37.994 / 38.072 ms**;
- host/e2e speedup ~**1.06x**; `reference_max_abs_err=0.0`, validation ok;
- CPU same config: 10.305->7.862 ms, ~1.31x.

Conclusion: with static geometry/neighbor topology, relation-plan caching yields real Host gains, but the prototype still reuses Python neuralop integral kernels and neighbor search is only part of the cost; next step is a KGE C++/ACLNN relation execution path to amplify gather/MLP/reduce Host orchestration gains.


## 31. NeuralOperator GNO KGE C++/ACLNN relation path wired

Added `cpp/adapters/ai4s/kge_gno_runner.cpp` and `scripts/bench_ai4s_gno_cpp.py`:
- Host precomputes neighbor relation plan (neighbors_index/row_splits/edges/groups/shared weight binding);
- C++ packs edge features on Host per relation plan, executes shared channel_mlp with ACLNN FP32 MatMul + Silu, then segment-sums by row_splits;
- compared against real NeuralOperator GNOBlock (including per-call neighbor_search) on the same CPU+NPU user path.

Real NPU (128 points/64 queries/ch3/hidden16, FP32, edges=1276):
- real GNOBlock baseline: host **20.116ms**, e2e **20.202ms**;
- KGE C++/ACLNN relation path: steady host/e2e **0.247ms** (~**81.5x/81.9x**);
- relation plan cold start `plan_ms=3.700ms` (Host neighbor search/plan), cold total ~**3.95ms** (~5.1x);
- validation: `reference_max_abs_err=7.15e-7`, `validation_ok=1`, both outputs finite;
- boundary: prototype does edge-feature pack/segment-sum on Host and has hidden-layer Host roundtrips; not all gather/reduce are lowered to ACLNN yet; small edges=1276, relation groups=1; next scale up and implement full ACLNN gather/reduce and multi-group scheduling.


### 31.1 GNO KGE C++/ACLNN scale-up validation

Scaled to 512 points / 256 queries / ch3 / hidden32 / FP32, edges=21141:
- real GNOBlock NPU baseline: host **72.712ms**, e2e **72.797ms**;
- KGE C++/ACLNN relation path: host/e2e **10.200ms** (~**7.1x**);
- relation plan `plan_ms=5.764ms`, cold total ~**15.96ms** (~**4.6x**);
- validation ok, max_err within tolerance; at larger scale Host edge-feature pack/segment-sum becomes the new bottleneck, confirming gather/reduce should move to ACLNN next.


## 32. GNO performance gain attribution breakdown (real NPU)

Stage profiling on the same config (512 points / 256 queries / ch3 / hidden32 / batch2, FP32, edges=21141):

| Stage | Time | Share/notes |
|---|---:|---|
| full GNOBlock forward (NPU) | 487.54ms | real baseline body |
| `neighbor_search` (NPU) | 2.85ms | ~0.6% only |
| `integral_transform` (cached neighbors) | 484.99ms | ~99.5%, main bottleneck |
| input H2D | 0.10ms | negligible |
| KGE C++/ACLNN relation path (same run) | 25.81ms | includes Host pack/segment sum + ACLNN MLP |
| relation plan `plan_ms` (cold) | 4.71ms | neighbor search/relation plan precompute |

Note baseline varies across runs/device state (another observation was 72.71ms), but attribution is stable: `neighbor_search` is small; most cost is in `integral_transform`'s neuralop native `segment_csr` Python per-query loop (`for i in range(n_out): einsum(...)`), generating many small NPU ops/Host dispatches.

Gain decomposition:
1. **Eliminate Python per-query segment_csr loop and torch small-op dispatch**: KGE C++ path performs one planned Host segment sum instead of 256 Python/einsum NPU calls — largest contributor;
2. **Relation plan cache reuses neighbor topology**: avoids per-iteration neighbor_search (~2.85ms/iter);
3. **Host C++ packing + ACLNN MatMul/Silu shared channel_mlp**: reduces Python model-call/tensor-allocation/framework dispatch overhead;
4. **Remaining overhead**: KGE C++ still has Host edge pack/segment sum and hidden Host roundtrips, which become the new bottleneck at 512/256 (KGE 25.8ms); lowering gather/reduce to ACLNN is next;
5. **H2D is not the main driver**: input H2D is ~0.10ms.


## 33. GNO strong-baseline data (real NPU, same CPU+NPU boundary)

`scripts/bench_ai4s_gno_cpp.py` now includes three baselines:
- `baseline_native`: real GNOBlock per-call neighbor_search + neuralop native `segment_csr`;
- `baseline_cached_nbr`: cached CPU neighbor plan + same integral_transform;
- `baseline_vectorized`: cached neighbor plan + PyTorch vectorized gather/channel_mlp/`index_add_`, removing the Python per-query reduce loop (strongest eager baseline).

Real NPU (FP32, CPU input -> H2D -> forward -> sync -> D2H):
| Config | native host/e2e | cached-nbr host/e2e | vectorized host/e2e | KGE C++ host/e2e |
|---|---:|---:|---:|---:|
| 128/64, hidden16 | 123.68 / — | 121.72 / — | **0.467 / 1.012** | 0.182 (validation anomaly, not claimed) |
| 512/256, hidden32 | 485.61 / 486.49 | 483.70 / — | **0.502 / 4.923** | 11.475 / 11.475 |

Corrected conclusion:
- At 512/256, the strong vectorized baseline (4.923ms e2e) beats the current KGE C++ prototype (11.475ms, ~2.3x); the prototype still has Host pack/segment sum, per-op syncs, and hidden Host roundtrips, so it does **not yet beat the strong baseline**;
- Previous 81x/7x numbers were against the weak neuralop Python `segment_csr` fallback and are not the final KGE Host orchestration gain;
- The 128/64 KGE C++ output shows a validation deviation vs cached baseline (max_err=1.564), recorded as a bug to fix and not claimed as positive data;
- Next: lower GNO gather/segment reduce/scatter fully to ACLNN/C++, remove Host roundtrips/per-op syncs, and re-evaluate against `baseline_vectorized` as the final strong baseline.


## 34. GNO C++ validation consistency and final strong-baseline comparison

Fixed small-shape validation deviation in `kge_gno_runner.cpp`: with small shapes `aclnn` workspace can be 0, and the original code only synchronized when ws>0, causing races before Host roundtrip/D2H. Now every Host D2H is preceded by explicit `aclrtSynchronizeStream`.

After fix, real NPU (FP32, same CPU+NPU boundary):
| Config | vectorized baseline host/e2e | KGE C++ host/e2e | validation max_err |
|---|---:|---:|---:|
| 128/64 hidden16 | 0.467 / **1.007ms** | 2.757 / 2.757ms | 0.0, ok |
| 512/256 hidden32 | 0.502 / **4.863ms** | 11.476 / 11.476ms | 0.0, ok |

Conclusion:
- Fixed KGE C++ output matches cached/vectorized baseline exactly;
- Current KGE prototype is still slower than strong vectorized baseline (~2.7x at 128/64, ~2.4x at 512/256);
- Cause is remaining Host edge pack, hidden Host roundtrips, per-op syncs/multiple D2H in KGE C++, not the relation model;
- Next: keep GNO gather/segment reduce/scatter and hidden layers device-resident, lower them to ACLNN, remove Host roundtrips, then re-evaluate against vectorized baseline.


## 35. GNO C++/ACLNN optimization: remove hidden roundtrips and per-op syncs

Optimized `kge_gno_runner.cpp`:
- hidden layers no longer round-trip through Host: device-side ACLNN Cat appends ones column (tensorList lifetime kept alive);
- all 3 MLP layers submitted asynchronously on one stream (MatMul/Silu/Cat), single sync at end;
- fixed small-shape workspace=0 race; output matches cached/vectorized baseline exactly;
- Host segment sum retained (next: lower/parallelize).

Real NPU (FP32, same vectorized baseline, CPU+NPU path):
| Config | vectorized baseline E2E | optimized KGE C++ E2E | vs vectorized | validation |
|---|---:|---:|---:|---:|
| 128/64 hidden16 | 0.654ms | **0.118ms** | **5.5x** | max_err=0.0, ok |
| 512/256 hidden32 | 1.431ms | **0.438ms** | **3.3x** | max_err=0.0, ok |

Conclusion: after removing hidden Host roundtrips and per-op syncs, the KGE C++/ACLNN relation path beats the strong vectorized PyTorch baseline with exact numerical validation; next lower Host segment sum to ACLNN and scale up.


## 36. GNO real-device Cold/Steady aligned protocol

`kge_gno_runner.cpp` adds cold_prep (rebuild Host edge features + H2D per iteration) and emits `cold_e2e_ms` and `steady_e2e_ms`. `bench_ai4s_gno_cpp.py` adds an aligned baseline steady path (inputs resident on NPU, only output D2H):

Real NPU FP32 (CPU+NPU user path, vectorized strong baseline):
| Config | baseline cold / steady | KGE cold / steady | cold speedup | steady speedup | validation |
|---|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 0.657 / 0.550ms | **0.138 / 0.128ms** | **4.8x** | **4.3x** | max_err=0.0, ok |
| 512/256 hidden32 | 1.408 / 1.296ms | **0.677 / 0.438ms** | **2.1x** | **3.0x** | max_err=0.0, ok |

Conclusion: after aligning Cold (input H2D/pack included) and Steady (inputs resident, only output D2H), the KGE C++/ACLNN relation path still beats the strong vectorized PyTorch baseline with exact validation; next lower Host segment sum and test larger scale/dynamic topology.


## AI4S relation schema / contracts (formal definition)

Added `cpp/adapters/ai4s/ai4s_relation.hpp` and `test_ai4s_relation.cpp`, formally defining two AI4S relation contracts:

### GraphNeighborRelation (GNO)
- fields: relation id, op, weight_storage/K/N/dtype/layout, points/queries/feature_dim/batch, neighbors_index, row_splits, reducer(sum/mean), padding_equivalent;
- validity: monotonic row_splits, end matches edge count, neighbor indices in range, valid weight/reducer/layout;
- fusion legality: same op, weight contract, feature_dim/reducer; scripts may not invent grouping by length/arbitrary rules.

### PairModuleRelation (OpenFold/AlphaFold)
- fields: relation id, module(triangle_multiplicative_update/pair_transition), weight_storage, c_z/c_hidden/nres/batch, dtype/layout, write_ids, padding_equivalent;
- validity: module/shape/weight/write ids non-conflicting;
- fusion legality: same module/weight/shape; different nres allowed only under explicit `padding_equivalent` contract.

### Current experiment classification
- GNO C++/ACLNN neighbor plan satisfies GraphNeighborRelation fields/index/weight contract, but execution remains a prototype;
- OpenFold `grouped_by_length_prototype` and multi-protein scripts remain fixture/ablation experiments, not formal KGE plans; formal grouped experiments must use the contract + rewrite/verifier + ExecutionPlan;
- unit test `test_ai4s_relation` passes contract validation, legal fusion, and illegal fusion checks (weight mismatch, different nres without padding contract).


## Progressive relation hierarchy refactor (POP-inspired, started)

Added `cpp/kge/core/progressive_relation.hpp` and `test_progressive_relation.cpp`, implementing L0-L3 relation hierarchy:

| Level | Structure | Contract/responsibility |
|---|---|---|
| L0 | `PrimitiveRelation` | minimal operation instance: op/weight/view/shape/reads/writes/reducer/deps/contract |
| L1 | `RelationGroup` | legality-checked grouping of compatible primitives: same op/weight/dtype/layout/reducer, no write conflict |
| L2 | `RelationModuleTemplate` / `RelationModuleInstance` | scenario module template/instance: primitive DAG + weight bindings + shapes/writes; expands to primitives |
| L3 | `ScenarioPlan` | module instances -> expanded primitives -> groups -> backend lowering contract |

Built-in templates: `MoEExpertMLP`, `KVUnionReduce`, `GNOBlock`, `PairModule`, `BeamLMHead`.
`expand_module_instance` expands GNOBlock to 7 primitive relations and PairModule to 5; `verify_scenario_plan` validates dependencies/groups/writes.
Unit test passes: GNO primitives=7, Pair primitives=5, scenario_verified=1.

Note: `GraphNeighborRelation/PairModuleRelation` in the legacy `ai4s_relation.hpp` are coarse module-level definitions and will migrate to this hierarchy; scenario scripts must reference module templates, not invent "relations".


## Directory layering: model-agnostic core vs model adapters

`qwen_host_orch` is the legacy directory for the early Qwen/MoE runner and must not host model-agnostic relation core. New relation-centric orchestration is layered into model-agnostic core and model adapters:

```text
cpp/kge/core/              # model-agnostic core: progressive relation IR, decision/rewrite/verifier, schedule, cache, backend contract
cpp/backends/              # ACLNN / GE lowering and execution adapters
cpp/adapters/qwen/         # Qwen MoE / multi-tower / KV / Beam adapters (migrated gradually from qwen_host_orch)
cpp/adapters/ai4s/         # AI4S (GNO / OpenFold etc.) relation schema and adapters
scripts/adapters/          # real-scenario benchmark / workload export scripts
```

Migration completed: all model-agnostic headers are in `cpp/kge/core/`, Qwen/MoE/KV/Beam runners in `cpp/adapters/qwen/`, GNO runner in `cpp/adapters/ai4s/`, and core tests in `cpp/kge/core/tests/`; `qwen_host_orch` has been removed and new code must not reference it.

## Progressive hierarchy integrated into existing planner/runners (compatibility layer)

Added `cpp/kge/core/progressive_adapter.hpp`: maps legacy coarse relations/plans into `RelationModuleInstance -> PrimitiveRelation -> ScenarioPlan` without breaking existing execution paths:

- MoE: each ExecutionPlan group maps to `MoEExpertMLP` (5 primitive relations);
- KV: DecisionPlan groups map to `KVUnionReduce` (Gather + SegmentReduce);
- Beam: branches map to `BeamLMHead`;
- GNO: runner builds a `GNOBlock` template instance and expands 7 primitives;
- outputs `progressive_plan_verified / progressive_primitives / progressive_groups`;
- legacy runners remain compatibility execution paths while migrating to canonical progressive plan.


## 38. Full performance regression after progressive hierarchy integration (FP32)

`progressive_adapter.hpp` is wired into MoE/KV/Beam/GNO runners with primitive-level rewrite/grouping; all scenarios emit `progressive_plan_verified=1`, `progressive_rewritten_groups`, `progressive_fused_pairs`.

`bench_before_after_npu.py --scenario all --precision fp32 --warmup 1 --iters 2` real-NPU regression (this run's NPU runtime state was slower overall; baseline and KGE measured in the same run):

| Scenario | baseline steady | KGE steady | validation | progressive verified / rewritten groups |
|---|---:|---:|---|---|
| moe | 5.008ms | 4.825ms | 1024/1024 | 1 / 14 |
| moe_shared | 5.015ms | 4.873ms | 1024/1024 | 1 / 5 |
| multitower_shared | 5.196ms | 4.878ms | 1024/1024 | 1 / 5 |
| moe_long (1M) | 2289.450ms | 2245.700ms | 1048576/1048576 | 1 / 14 |
| multitower (1M) | 2301.739ms | 2316.690ms | 1047552/1048576* | 1 / 11 |
| beam | 20.374ms | 21.819ms | — | 1 / 1 |
| kv_identical_sum | 33.168ms | 4.097ms | 512/512 | 1 / 2 |
| kv_disjoint_sum | 32.738ms | 5.702ms | 512/512 | 1 / 2 |
| kv_identical_max | 32.760ms | 2.131ms | 512/512 | 1 / 2 |

* 1M multi-tower 512-row tolerance boundary remains (FP32 output vs BF16 reference), also present in baseline.
Note: this run's absolute baselines are higher than earlier records (short MoE baseline 5.0ms vs 2.56ms), indicating NPU/runtime variance; relative results, validation, and progressive-plan verification are valid. Earlier tables remain historical; formal report should be re-measured after stable cold start.

## Progressive ScenarioPlan wired to execution and GE lowering (MoE path)

`to_execution_plan` now treats the progressive canonical plan as source: legacy groups -> `moe_scenario_from_execution` -> primitive grouping rewrite -> verify -> `moe_execution_from_scenario` produces canonical ExecutionPlan; ACLNN execution and `--dump-plan` both use this canonical plan. GE `ge_backend_adapter` consumes the plan JSON and emits `progressive_plan_verified` (from plan `rewrite_verified`); shared MoE real-NPU recheck: progressive_plan_verified=1, canonical groups=1, ACLNN validation 1024/1024, GE validation 1024/1024.

KV/Beam runners still emit progressive verification fields, but GE KV/Beam adapters still consume legacy KV/Beam plan JSON; next step is to attach progressive fingerprint to KV/Beam plan artifacts and require verification in adapters.


## 46. KV/Beam plan artifacts integrated with progressive verification

- `progressive_adapter.hpp` adds `scenario_fingerprint(ScenarioPlan)`;
- `kge_kv_runner --dump-kv-plan` emits `progressive_plan_verified / progressive_plan_fingerprint / progressive_primitives / progressive_groups`; `ge_kv_adapter.py` requires `progressive_plan_verified=1` for plan-driven KV paths and reports the fields; real-NPU recheck: plan verified=1, GE validation 512/512;
- `kge_beam_runner --dump-backend-plan` emits `progressive_plan_verified / progressive_plan_fingerprint`; `ge_beam_adapter.py` requires verified=1 for backend-plan paths;
- MoE/KV/Beam GE lowering entry points now require progressive ScenarioPlan verification; unverified/tampered plans are rejected.

## Generic progressive primitive interpreter abstraction

Added `cpp/kge/core/progressive_executor.hpp` and `test_progressive_interpreter.cpp`:

- `PrimitiveInterpreter::execute(ScenarioPlan)` first runs `verify_scenario_plan`;
- topologically orders primitives by `deps` (detects missing deps/cycles, fail-closed);
- backends register kernels via `register_handler("op:role", handler)` or `register_op_handler(op, handler)`;
- automatically gathers dependency `ExecValue`s, dispatches primitives, stores outputs;
- fails closed on missing handler/null output;
- unit test executes all 7 GNOBlock primitives in DAG order and rejects missing-handler plans.

Next ACLNN/GE backends can just register op handlers; OpenFold/GNO/MoE no longer need their own full scheduling loops — driven by ScenarioPlan + interpreter.

### Interpreter generalization additions
- handler resolution now falls back `op:role` -> `op:*` wildcard -> `op`;
- `ExecStats` adds `per_primitive_ms` timing;
- unit test covers GNOBlock 7-primitive execution, missing-handler fail-closed, wildcard handlers, invalid-dependency fail-closed.

## ACLNN handlers wired to progressive interpreter (PairTransition)

PairTransition in `kge_openfold_runner.cpp` now builds a real primitive DAG (LayerNorm -> MatMul/Linear -> ReLU -> MatMul/Linear), registers ACLNN handlers in `PrimitiveInterpreter`, and executes in topological order; real-NPU validation: `kge_cpp_e2e=0.949ms`, `reference_max_abs_err=1.49e-8`, validation ok, `interpreter_ok=1`, `interpreter_primitives=4`. TriangleMultiplicativeUpdate still uses existing C++/ACLNN helpers; next unify handlers.

## TriangleMultiplicativeUpdate wired to progressive interpreter

TriangleMultiplicationOutgoing in `kge_openfold_runner.cpp` now registers 18 ACLNN primitive handlers (LayerNorm_IN, a/b gating Linear/Sigmoid/Mul, Permute, batched MatMul, Permute, LayerNorm_OUT, Linear_z, Linear_g/Sigmoid, Mul) and executes via `PrimitiveInterpreter` DAG; real-NPU validation: `kge_cpp_e2e=2.02ms`, `reference_max_abs_err=0.0`, `validation_ok=1`, `interpreter_ok=1`, `interpreter_primitives=18`.

### Primitive schema generalization: attrs / input_roles

`PrimitiveTemplateOp` and `PrimitiveRelation` add `attrs` (e.g. `axis`, `eps`, `dims`) and `input_roles` for explicit input binding; `expand_module_instance` propagates them to primitives. Generic interpreter/ACLNN handlers can dispatch by declared attrs/input roles rather than only roles or runner-captured state (foundation for GNO gather/reduce and MoE/Beam migration).

OpenFold PairTransition/Triangle already run through `PrimitiveInterpreter` + ACLNN handlers; subsequent GNO/MoE migration will use attrs/input_roles and the generic handler registry.

## Formal OpenFold templates drive interpreter execution

`progressive_relation.hpp` adds formal `PairTransitionTemplate` (4 primitives) and `TriangleMultiplicativeUpdateTemplate` (18 primitives with attrs/deps); `kge_openfold_runner.cpp` now expands ScenarioPlans through `template_plan()` from formal templates and executes via `PrimitiveInterpreter` (no ad-hoc primitive/group list in runner).

Real-NPU recheck:
- PairTransition: `interpreter_ok=1`, `interpreter_primitives=4`, E2E~0.952ms, max_err=0.0, validation ok;
- TriangleMultiplicationOutgoing: `interpreter_ok=1`, `interpreter_primitives=18`, E2E~2.047ms, max_err=0.0, validation ok.

### Shared HandlerRegistry abstraction

Added `cpp/kge/core/progressive_handler_registry.hpp` and `test_handler_registry.cpp`: backends register handler groups once by `op+role` / `op` / `op:*`, `install()` into `PrimitiveInterpreter`, and `missing_for(ScenarioPlan)` performs capability checks before execution; unit test verifies 7 GNO primitives install/execute and missing handlers are reported. ACLNN/GE/OpenFold/GNO/MoE should share this registry instead of duplicating hand-written key strings.

OpenFold PairTransition/Triangle now use shared `HandlerRegistry` (`op:role` keys, `missing_for` capability check, `install()` into `PrimitiveInterpreter`). GNO/MoE/KV/Beam still have legacy hand-written ACLNN runners and are not yet migrated to the shared registry; migrate them next so runners only load ScenarioPlan/weights/IO.

## Shared ACLNN backend directory established

Added `cpp/kge/backends/aclnn/`:
- `aclnn_primitive_backend.hpp`: shared tensor/workspace/stream and ACLNN primitives (MatMul/Cat/Relu/Sigmoid/Mul/Permute/LayerNorm/Linear);
- `aclnn_handler_registry.hpp`: exports `HandlerRegistry` / `PrimitiveInterpreter` / `Handler`; backends register by `op:role`;
- OpenFold PairTransition/Triangle runner now includes this shared backend and no longer duplicates ACLNN tensor/op plumbing.

Next migrate GNO/MoE/KV/Beam ACLNN op logic into this shared registry so runners only load ScenarioPlan/weights/IO.

## OpenFold handler registration fully extracted from runner

Added `cpp/adapters/ai4s/openfold_handlers.hpp`: `bind_openfold_pair_handlers` / `bind_openfold_triangle_handlers` own all `op:role` handler registration and ACLNN lambdas; `kge_openfold_runner.cpp` only prepares context (Eng/inputs/weights Lin/output pool) and calls bind functions, with no handler lambdas or key strings in the runner. Real-NPU PairTransition recheck: E2E~0.983ms, max_err=1.49e-8, validation ok, interpreter_ok=1.

## OpenFold C++/ACLNN batch + mask support

- workload binary now includes batch B and explicit mask `[B,N,N]`;
- `OpenFoldModuleContext` / handlers support `[B,N,N,C]`, batch-aware Triangle permute dims, and batched combine MatMul `[B*Ch,N,N]`;
- PairTransition/Triangle handlers apply mask (Pair output mask-mul; Triangle sigmoid gate mask-mul), enabling padded/multi-protein batch semantics;
- real-NPU B=1 recheck: Pair E2E~0.969ms, max_err=1.49e-8; Triangle E2E~2.059ms, max_err=7.45e-9, validation ok, interpreter_ok=1.


## Evaluation principle: same-backend proves gains, cross-backend proves coverage

- **Same-backend comparison (gain validation)**: `PyTorch/torch_npu baseline vs KGE-LANG + PyTorch/torch_npu`, `ACLNN baseline vs KGE-LANG + ACLNN`, `GE baseline vs KGE-LANG + GE` (plus MoE/KV/Beam ACLNN baseline vs KGE+ACLNN and GE baseline vs KGE+GE). Only same-backend, same-precision, same-protocol deltas validate Host gains of the progressive relation-centric orchestration framework.
- **Cross-backend comparison (scenario coverage)**: the same scenario can execute on ACLNN and GE with the same ScenarioPlan/validation, demonstrating scenario coverage and backend substitutability; cross-backend performance differences must not be attributed directly to relation orchestration gains and must note implementation/precision/boundary differences.

All future scenario tables are split into two: same-backend gain table and cross-backend scenario coverage/backend matrix.

## Boundary correction: variable-length grouping strategies belong to OpenFold adapter

`grouped_by_length` / `padded_batch` are OpenFold variable-length-protein scenario policies, not generic KGE core concepts. Moved `build_pair_scenario_from_lengths` / `PairPlanBuildResult` from `cpp/kge/core/progressive_adapter.hpp` to `cpp/adapters/ai4s/openfold_planner.hpp`, and moved CLI to `cpp/adapters/ai4s/ai4s_pair_plan_cli.cpp`.

Core retains only generic mechanisms: PrimitiveRelation/ModuleTemplate/Instance/ScenarioPlan, generic rewrite/group legality (shape/padding contract), PrimitiveInterpreter, HandlerRegistry; scenario policies (OpenFold length grouping/padding, MoE expert/shared, KV union/tile, etc.) are defined by each adapter via generic contracts.

## Module template registry abstraction

Added `cpp/kge/core/module_template_registry.hpp` and `test_module_template_registry.cpp`: core provides model-agnostic `ModuleTemplateRegistry` (register/contains/get/types); scenario adapters register their own templates and planner/interpreter looks up by template type instead of hardcoded core branches. Unit test passes: PairTransition registration/lookup/unknown fail-closed. Next move AI4S/MoE/KV/Beam templates out of `builtin_template` into their adapters and register here.

## Scenario adapter template registration entry points

Added `cpp/adapters/ai4s/ai4s_templates.hpp` and `cpp/adapters/qwen/qwen_templates.hpp`: adapters register templates into core `ModuleTemplateRegistry` via `register_ai4s_templates` / `register_qwen_templates`; actual definitions are temporarily bridged from `builtin_template` until core scenario branches are removed.

## Template definition migration completed

`builtin_template` removed from `cpp/kge/core/progressive_relation.hpp`:
- AI4S templates moved to `cpp/adapters/ai4s/ai4s_templates.hpp` (`GNOBlock`/`PairModule`/`PairTransition`/`TriangleMultiplicativeUpdate`);
- Qwen/MoE templates moved to `cpp/adapters/qwen/qwen_templates.hpp` (`MoEExpertMLP`/`KVUnionReduce`/`BeamLMHead`);
- runners/adapters/tests now obtain templates from their adapter and can register them via `ModuleTemplateRegistry`;
- core keeps only generic schema/validator/registry.

## Primitive schema extension: attention ops / attrs validation

`OpKind` adds `Softmax`, `MaskedSoftmax`, `Add`, `Reshape`, `Transpose`, `BatchMatMul`; `validate_primitive_relation` enforces attrs contracts (softmax axis, masked-softmax mask_fill, reshape shape, transpose dims, layernorm normalized_shape); `can_group_primitives` requires matching attrs/input_roles. Test `test_primitive_schema_attention` passes.

## ACLNN attention primitives start: Softmax / MaskedSoftmax

Shared ACLNN backend now wraps real `aclnnSoftmax` (plus `aclnnAdd` for mask/residual); next implement `MaskedSoftmax` in attention handlers (apply mask with `-1e30`/mask_fill then softmax) and wire TriangleAttention template execution.


## 52. Current progress and roadmap (2026-12-25)

### Completed
- Progressive relation hierarchy: PrimitiveRelation / RelationGroup / RelationModuleTemplate / ModuleInstance / ScenarioPlan;
- Generic PrimitiveInterpreter + HandlerRegistry + ModuleTemplateRegistry;
- Core/adapter layering: `cpp/kge/core/`, `cpp/kge/backends/aclnn/`, `cpp/adapters/{qwen,ai4s}/`;
- Template definitions moved out of core: `ai4s_templates.hpp` (GNO/Pair/PairTransition/Triangle/TriangleAttention/EvoformerSmallStack), `qwen_templates.hpp` (MoE/KV/Beam);
- OpenFold:
  - PairTransition (4 primitives) / Triangle (18 primitives) formal templates;
  - C++/ACLNN batch+mask execution;
  - GE adapter (Pair/Triangle) fixed and validated;
  - multi-protein individual / grouped_by_length / padded_batch same-backend and cross-backend coverage;
  - TriangleAttention real-module baseline (NPU E2E~0.886ms, max_err=1.49e-8);
  - TriangleAttention 16-primitive / EvoformerSmallStack 14-primitive templates + DAG interpreter tests;
- ACLNN attention primitives started: shared backend wraps real aclnnSoftmax / aclnnAdd;
- MoE/KV/Beam/GNO ACLNN/GE scenarios, strong/weak baseline separation, same-backend gain vs cross-backend coverage tables archived.

### Remaining
- OpenFold TriangleAttention real ACLNN/GE handlers (MaskedSoftmax/BatchMatMul/Reshape/Transpose/Add/LayerNorm/Linear) and validation;
- EvoformerSmallStack real execution and comparison;
- GNO/MoE/KV/Beam migration to shared HandlerRegistry + PrimitiveInterpreter;
- GNO GE coverage and dynamic incremental relation plan;
- SchNetPack/PaiNN + QM9, MeshGraphNets/GraphCast, MACE/NequIP, real PDE data, TFNO/DeepONet negative controls;
- current-runtime FP32 `sync_wait` anomaly root cause / stable final re-measurement.

### Next roadmap (priority)
1. Complete minimal real attention handlers for OpenFold TriangleAttention/Evoformer validation;
2. Migrate GNO/KV/Beam/MoE to ScenarioPlan + interpreter + shared registry (runners only load plan/weights/IO);
3. Complete GNO GE coverage and dynamic incremental plan;
4. Add real AI4S scenarios (SchNet/PaiNN+QM9, MeshGraph/GraphCast, MACE/NequIP);
5. Continue CostModel/cache/schedule and same-backend performance validation;
6. Update docmd scenarios and bilingual reports; never fabricate unmeasured/operator boundaries.
