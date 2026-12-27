---
title: "OpenFold / AlphaFold Real Module Scenario"
description: "Real OpenFold Evoformer module forward on Ascend NPU, numerical validation and full-pipeline boundaries."
---

# OpenFold / AlphaFold Real Module Scenario

## Subject

- Real source: `aqlaboratory/openfold`;
- Modules: `TriangleMultiplicationOutgoing` (Evoformer triangle multiplicative update), `PairTransition` (pair transition MLP);
- Missing optional CUDA extension `attn_core_inplace_cuda` stubbed; FP32.

## Results

| Module / config | Device | Host | E2E | validation |
|---|---|---:|---:|---|
| TriangleMultiplicationOutgoing (c_z16,c_hidden8,nres32) | CPU | 1.80ms | 1.81ms | output finite |
| TriangleMultiplicationOutgoing (c_z8,c_hidden4,nres16) | NPU | 0.640ms | 0.677ms | CPU-vs-NPU max_err=0.0, ok |
| PairTransition | CPU/NPU | pending | pending | pending |

## Conclusions and boundaries

- real OpenFold module NPU forward runs and passes same-weight/same-input CPU reference comparison;
- full AlphaFold/OpenFold end-to-end requires multi-TB databases, weights and full JAX/PyTorch stack, not run as a reproducible benchmark here;
- Evoformer modules are dense pair/attention dominated with limited relation-centric space, tracked as a potential negative-result scenario.

## Key files

- `scripts/bench_ai4s_openfold.py`
- reports: `reports/backend_contract_validation.md` / `reports/en/backend_contract_validation.md`


## OpenFold test fixture (real features.pkl) real-device results

Added `scripts/bench_ai4s_openfold_fixture.py`, loading OpenFold `tests/test_data/features.pkl` real fixture to build pair input and run real OpenFold Evoformer modules (NPU, FP32, strict CPU-vs-NPU validation):

Fixture: 59 residues, 8 templates, 7435 MSA rows.

| Module | Host | E2E | CPU-vs-NPU max_err | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing (c_z16,c_hidden8) | 1.042ms | 1.322ms | 0.0 | ok |
| PairTransition (c_z16,n=2) | 0.922ms | 0.933ms | 0.0 | ok |

- Note: fixture-derived pair input from real OpenFold test data, not full AF2 database/pipeline;
- PairTransition NPU strict result now added;
- Next: use fixture for multi-protein/dynamic-residue scenarios to evaluate relation grouping/shared-weight opportunities; record negative result if dense-dominated.


## Multi-protein / variable residue-length scenario (OpenFold fixture)

Added `scripts/bench_ai4s_openfold_multi.py`: derives 6 variable-length proteins from real OpenFold feature fixture (`lengths=[59,59,48,48,32,32]`, 3 length relation groups, max=59):
- `baseline_individual`: one call per protein (6 launches, no padding);
- `padded_batch`: pad to 59 and run one batch (1 launch, padding waste);
- `grouped_by_length_prototype`: group by exact residue length, shared weights, one batch call per group (3 launches, no padding).

Real NPU results (FP32, all validations pass):
| Module | individual | padded_batch | grouped_by_length_prototype | Conclusion |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | padded batch fastest; grouped-by-length prototype second; launch consolidation beats small padding waste |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | individual fastest; lightweight module makes grouping/batching Host overhead dominate |

Conclusion (relation-centric boundary):
- for variable-length proteins, do not hardcode grouping or padding batch;
- CostModel must choose individual / padded / grouped ExecutionPlan using `launch cost vs padding compute waste vs group count`;
- recorded as honest OpenFold negative/boundary evidence, not fabricated universal gain; next integrate this cost-based strategy selection into KGE Host orchestration.


## 纠偏：关系必须是预定义契约，不能临时造关系分组

上述多蛋白实验中的 `grouped_by_length_prototype` **不是正式 KGE relation plan**，只是把等长蛋白按 batching 策略临时分组的消融实验；它没有经过 KGE 的 Relation schema、legality/contract 校验和 ExecutionPlan 生成。后续正式场景必须遵守：

- 关系类型/字段由统一 schema 预定义：kind/op、weight/view、shape/layout、reads/writes、reducer、dependency、mapping contract；
- 关系合并/分组必须由 rewrite pass + legality verifier 判断（同 op、同权重绑定、同 shape/dtype、写映射无冲突、padding 语义等价等），不能由用例脚本随意定义“新关系”；
- AI4S 场景必须先完成真实模型→Relation IR 的正式映射与契约验证，再谈 KGE grouped/ExecutionPlan 收益。


## Correction: relations must follow predefined contracts, not ad-hoc grouping

`grouped_by_length_prototype` in the multi-protein experiment above is **not a formal KGE relation plan**; it is only an ablation that batches equal-length proteins in the benchmark script without KGE Relation schema, legality/contract checks, or ExecutionPlan generation. Future formal scenarios must obey:

- relation types/fields are predefined by a unified schema: kind/op, weight/view, shape/layout, reads/writes, reducer, dependency, mapping contract;
- fusion/grouping must be decided by rewrite passes + legality verifier (same op, same weight binding, same shape/dtype, non-conflicting write mapping, padding-equivalent semantics), not invented by benchmark scripts;
- AI4S scenarios must first complete formal real-model -> Relation IR mapping and contract validation before claiming KGE grouped/ExecutionPlan gains.


## 43. Scenario completion: OpenFold multi-protein full table and KV plan_ms

### OpenFold multi-protein variable-length full table (real fixture, NPU, FP32)
Lengths `[59,59,48,48,32,32]` (6 proteins, 3 length groups, max59):

| Module | individual | padded_batch | grouped_by_length_prototype | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | ok |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | ok |

Note: `grouped_by_length_prototype` remains an ablation, not a formal KGE plan; optimal strategy differs by module (triangle prefers padded batch, pair prefers individual), requiring CostModel selection over formal PairModuleTemplate instance groups.

### KV GE current-runtime plan_ms (separate)
| Scenario | GE baseline exec | KGE+GE exec | KGE plan_ms |
|---|---:|---:|---:|
| KV identical sum | 0.838ms | 0.950ms | 1.020ms |
| KV disjoint sum | 0.922ms | 0.934ms | 1.367ms |
| KV identical max | 0.860ms | 0.925ms | 1.016ms |

### Scenarios still explicitly marked as boundaries
- MoE 1M / multi-tower 1M GE: untested by established boundary (not an acceptance metric, not an omission);
- NeuralOperator FNO NPU: real `torch.fft.fftshift` operator boundary failure;
- OpenFold full AF2 pipeline: database/JAX/weight dependency boundary; only real module/fixture benchmarks;
- OpenFold formal KGE primitive ScenarioPlan execution: not integrated yet; no fabricated grouped KGE gains.


## 45. OpenFold formal PairModuleTemplate ScenarioPlan verification

Added `cpp/kge/core/ai4s_pair_plan_cli.cpp` (`build_ai4s_plan_cli.sh`) and `build_pair_scenario_from_lengths`: expands multi-protein lengths `[59,59,48,48,32,32]` through formal `PairModuleTemplate` into primitive relations and legal ScenarioPlans:

| Strategy | instances | primitives | groups | formal_pair_plan_verified |
|---|---:|---:|---:|---:|
| individual | 6 | 30 | 30 | 1 |
| grouped_by_length | 6 | 30 | 15 | 1 |
| padded_batch | 6 | 30 | 5 | 1 |

- different nres cannot fuse without explicit `padding_equivalent` contract; padded strategy declares it;
- `bench_ai4s_openfold_multi.py` now calls the formal checker and emits `formal_plan_verified_all=1`;
- note: execution still uses real OpenFold PyTorch modules as a fixture benchmark, not a KGE C++/ACLNN primitive executor; `grouped_by_length_prototype` remains an execution ablation while formal plan verification passes.


## 47. OpenFold real modules wired to KGE C++/ACLNN primitive executor

Added `cpp/adapters/ai4s/kge_openfold_runner.cpp` (`build_openfold.sh`) and `scripts/bench_ai4s_openfold_aclnn.py`:
- real OpenFold PairTransition primitive DAG: LayerNorm -> Linear -> ReLU -> Linear -> mask-mul;
- real TriangleMultiplicationOutgoing primitive DAG: LayerNorm_IN -> a/b gating projections (Linear/Sigmoid/Mul) -> Permute -> batched MatMul -> Permute -> LayerNorm_OUT -> Linear -> Linear_g/Sigmoid/Mul;
- all ops use ACLNN FP32 kernels (MatMul/Cat/Relu/Sigmoid/Permute/LayerNorm/Mul) and pass progressive PairModule ScenarioPlan verification;
- weights/inputs come from real OpenFold `features.pkl` fixture; strict comparison against real OpenFold PyTorch modules.

Real-NPU results (fixture N=59, c_z=16, c_hidden=8):
| Module | KGE C++/ACLNN steady E2E | reference max_err | validation | progressive verified |
|---|---:|---:|---|---|
| PairTransition | **0.9515ms** | **0.0** | ok | 1 |
| TriangleMultiplicationOutgoing | **2.0017ms** | **0.0** | ok | 1 |

Note: these are real OpenFold primitive executions via C++/ACLNN with progressive ScenarioPlan verification; full AF2 pipeline still has database/JAX boundary; generic interpreter abstraction can be further generalized, but PairTransition/Triangle execution paths are now wired.


## 48. OpenFold multi-protein variable-length real C++/ACLNN execution

Added `scripts/bench_ai4s_openfold_multi_aclnn.py`, executing six proteins `[59,59,48,48,32,32]` with real C++ batch+mask runner for individual / grouped_by_length / padded_batch formal ScenarioPlans, validated against real OpenFold PyTorch modules per protein:

| Module | Strategy | groups | C++/ACLNN E2E (sum of group steady times) | max_abs_err | validation |
|---|---|---:|---:|---:|---|
| PairTransition | individual | 6 | 5.772ms | 1e-8 | ok |
| PairTransition | grouped_by_length | 3 | 4.689ms | 1e-8 | ok |
| PairTransition | padded_batch | 1 | **1.017ms** | 1e-8 | ok |
| TriangleMultiplicationOutgoing | individual | 6 | 16.181ms | 1e-8 | ok |
| TriangleMultiplicationOutgoing | grouped_by_length | 3 | 8.677ms | 1e-8 | ok |
| TriangleMultiplicationOutgoing | padded_batch | 1 | **5.524ms** | 1e-8 | ok |

- all three strategies pass real C++/ACLNN batch+mask execution and validation;
- padded_batch is fastest on this workload/device (launch consolidation outweighs padding waste);
- note: E2E is sum of per-group steady execution inside C++ runners; full AF2 pipeline remains bounded by database/JAX constraints.


## 49. Corrected OpenFold table format: baseline / KGE+ACLNN / KGE+GE

The previous section only listed KGE C++/ACLNN strategies and did not match our standard baseline vs KGE+ACLNN vs KGE+GE comparison format. Corrected below (OpenFold GE backend not integrated, KGE+GE explicitly untested):

| Module | Strategy | OpenFold PyTorch/torch_npu baseline (CPU+NPU) | KGE+ACLNN C++ batch runner | KGE+GE | validation | KGE+ACLNN vs baseline |
|---|---|---:|---:|---:|---|---:|
| PairTransition | individual | 2.105ms | 5.772ms | not integrated/untested | 1e-8, ok | 0.36x |
| PairTransition | grouped_by_length | 2.957ms | 4.689ms | not integrated/untested | 1e-8, ok | 0.63x |
| PairTransition | padded_batch | 3.155ms | **1.017ms** | not integrated/untested | 1e-8, ok | **3.10x** |
| TriangleMultiplicationOutgoing | individual | 4.087ms | 16.181ms | not integrated/untested | 1e-8, ok | 0.25x |
| TriangleMultiplicationOutgoing | grouped_by_length | 2.650ms | 8.677ms | not integrated/untested | 1e-8, ok | 0.31x |
| TriangleMultiplicationOutgoing | padded_batch | 1.290ms | 5.524ms | not integrated/untested | 1e-8, ok | 0.23x |

Notes:
- baseline is real OpenFold PyTorch/torch_npu module fixture multi-protein CPU+NPU time;
- KGE+ACLNN is current C++ ACLNN batch+mask runner sum of per-group steady E2E;
- measurement boundaries still differ (Python baseline call vs C++ per-group steady); current table is debug/validation-stage data and must not overstate gains;
- PairTransition padded_batch shows clear KGE C++ gain, but Triangle C++ handler composition is slower (multi-op/permute/sync overhead); the difference between this C++/ACLNN prototype and the mature PyTorch/torch_npu stack must not be treated as Host orchestration gain; core evaluation should compare individual/grouped/padded relation strategies on the same backend, or use a matched 2x2 protocol once OpenFold GE backend is integrated;
- OpenFold GE backend not integrated; KGE+GE marked untested; full AF2 pipeline remains boundary.


## 50. OpenFold multi-protein comparison format: KGE-LANG + PyTorch / ACLNN baseline / KGE-LANG + ACLNN

Aligned baseline protocol and added ACLNN baseline:

- **PyTorch/torch_npu baseline (no KGE)**: per-protein real OpenFold module execution;
- **KGE-LANG + PyTorch/torch_npu**: KGE relation strategy (individual / grouped_by_length / padded_batch) executed on the same real OpenFold PyTorch/torch_npu backend;
- **ACLNN baseline (no KGE)**: direct C++/ACLNN per-protein execution (individual strategy, no KGE grouping/batching);
- **KGE-LANG + ACLNN**: C++/ACLNN batch+mask runner + formal ScenarioPlan strategy;
- **KGE-LANG + GE**: OpenFold GE backend not integrated, explicitly untested.

| Module | KGE strategy | PyTorch/torch_npu baseline (no KGE) | KGE-LANG + PyTorch/torch_npu | ACLNN baseline (no KGE) | KGE-LANG + ACLNN | KGE-LANG + GE | validation |
|---|---|---:|---:|---:|---:|---|---:|
| PairTransition | individual | 2.105ms | 2.105ms | 5.772ms | 5.772ms | not integrated | ok |
| PairTransition | grouped_by_length | 2.105ms | 2.957ms | 5.772ms | 4.689ms | not integrated | ok |
| PairTransition | padded_batch | 2.105ms | 3.155ms | 5.772ms | **1.017ms** | not integrated | ok |
| TriangleMultiplicationOutgoing | individual | 4.087ms | 4.087ms | 16.181ms | 16.181ms | not integrated | ok |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.087ms | 2.650ms | 16.181ms | 8.677ms | not integrated | ok |
| TriangleMultiplicationOutgoing | padded_batch | 4.087ms | **1.290ms** | 16.181ms | 5.524ms | not integrated | ok |

Notes:
- for the same module+strategy, KGE-LANG + PyTorch and KGE-LANG + ACLNN each use their own backend; ACLNN baseline is direct per-protein individual execution;
- all validations pass (max_err<=1e-8);
- backend implementation differences remain (mature PyTorch/torch_npu stack vs C++/ACLNN prototype), so performance conclusions must compare within the same backend: KGE-LANG+PyTorch vs PyTorch baseline, and KGE-LANG+ACLNN vs ACLNN baseline; cross-backend is reference only;
- currently KGE+PyTorch padded_batch is best for Triangle (1.290ms vs 4.087ms); KGE+ACLNN padded_batch is best for Pair (1.017ms vs 5.772ms);
- KGE+GE not integrated, explicitly untested.


## 51. Same-backend gains vs cross-backend coverage: OpenFold multi-protein current recheck

Same-run results (FP32, CPU+NPU, all validations pass):
| Module | Strategy | PyTorch/torch_npu baseline (no KGE) | KGE-LANG+PyTorch/torch_npu | same-backend PyTorch gain | ACLNN baseline (no KGE) | KGE-LANG+ACLNN | same-backend ACLNN gain |
|---|---|---:|---:|---:|---:|---:|---:|
| PairTransition | individual | 2.116ms | 2.116ms | 1.00x | 3.797ms | 3.797ms | 1.00x |
| PairTransition | grouped_by_length | 2.116ms | 1.609ms | 1.32x | 3.797ms | 4.062ms | 0.93x |
| PairTransition | padded_batch | 2.116ms | **0.873ms** | **2.42x** | 3.797ms | **0.711ms** | **5.34x** |
| TriangleMultiplicationOutgoing | individual | 4.326ms | 4.326ms | 1.00x | 9.950ms | 9.950ms | 1.00x |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326ms | 2.759ms | 1.57x | 9.950ms | 7.016ms | 1.42x |
| TriangleMultiplicationOutgoing | padded_batch | 4.326ms | **1.326ms** | **3.26x** | 9.950ms | **4.815ms** | **2.07x** |

Cross-backend coverage:
- ACLNN covered for PairTransition/Triangle (formal template/ScenarioPlan/interpreter/ACLNN handlers, validation max_err<=1e-8);
- GE not integrated for OpenFold pair/triangle, coverage matrix marked uncovered;
- PyTorch vs ACLNN differences are execution-implementation/cross-backend coverage reference, not framework gain claims.


## OpenFold GE integration attempt (status)

- Added `scripts/ge_openfold_adapter.py` building PairTransition/Triangle graphs with GE ES GraphBuilder.
- PairTransition GE multi-protein real-NPU result (FP32, validation max_err≈0.002759 ok):
  - GE baseline (individual, no KGE grouping): 2.502ms;
  - KGE+GE grouped_by_length: 2.319ms;
  - KGE+GE padded_batch: **0.944ms**.
- TriangleMultiplicationOutgoing GE: current GE graph execution fails (RunGraphWithStreamAsync error 1343225857, likely batched MatMul/3D reshape/permute GE boundary); no trustworthy data reported, not fabricated; need locate GE op/graph boundary before completing KGE+GE vs GE baseline.

## OpenFold GE Triangle fix and results

TriangleMultiplicationOutgoing GE failure was located to using `MatMulV2` for 3D `[B*Ch,N,N]` batched combine; switching to `es_nn.BatchMatMulV2` makes GE execution pass. Multi-protein `[59,59,48,48,32,32]` (FP32, validation max_err~1e-6 ok):
- GE baseline (individual, no KGE grouping): 2.562ms;
- KGE+GE grouped_by_length: 1.860ms;
- KGE+GE padded_batch: **1.099ms**.

## OpenFold TriangleAttention real-module fixture result

Added `scripts/bench_ai4s_openfold_attention.py`: real OpenFold `TriangleAttention` (c_in=16,c_hidden=4,no_heads=4) on features.pkl fixture (N=59), real NPU execution:
- E2E~0.886ms; CPU-vs-NPU max_err=1.49e-8; validation ok.
C++/ACLNN 28-primitive ScenarioPlan and GE GraphBuilder validation were subsequently completed (Slices 2–4).


## OpenFold TriangleAttention GE validation (Slice 4)

Added `scripts/ge_openfold_attention_adapter.py` to build the real OpenFold `TriangleAttention` graph with GE ES GraphBuilder (c_in=16,c_hidden=4,no_heads=4) and execute on NPU. `features.pkl` fixture, FP32, real-device results:

- Single protein N=59:
  - GE individual/padded: E2E≈0.97–1.02ms, max_abs_err=5.07e-7, validation ok.
- Multi-protein `[59,59,48,48,32,32]`:
  - individual (6 groups): 6.2199ms, max_abs_err=5.07e-7;
  - grouped_by_length (3 groups): 3.1268ms, max_abs_err=5.07e-7;
  - padded_batch (1 group): 4.9284ms, max_abs_err=5.07e-7;
  - all `validation_ok=1`.

This completes GE backend coverage for TriangleAttention, consistent with the ACLNN-side 28-primitive ScenarioPlan validation; same-backend comparison remains GE baseline vs KGE+GE strategies.


## EvoformerSmallStack real execution validation (ACLNN)

Updated `EvoformerSmallStack` to a real 19-primitive executable template and added:

- `cpp/adapters/ai4s/openfold_evoformer_small_handlers.hpp`: LayerNorm / QKV-out Linear / Reshape / Transpose / BatchMatMul / Softmax / residual Add / MLP ReLU handlers;
- `cpp/adapters/ai4s/kge_evoformer_small_runner.cpp`: real C++/ACLNN ScenarioPlan runner;
- `scripts/bench_ai4s_openfold_evoformer_small_aclnn.py`: reference using OpenFold `LayerNorm`/`Linear` primitives.

features.pkl fixture (N=59, B=1, C=16, Ch=8, FP32) real-device result:
- `interpreter_ok=1`, `interpreter_primitives=19`, `registered_handlers=19`;
- `reference_max_abs_err = 3.81e-6`, `validation_ok=1`;
- Note: this validates the simplified EvoformerSmallStack, not the full OpenFold EvoformerBlock/Stack or full AF2 pipeline.


## OpenFold ACLNN warmup/iters performance mode (Cold + Steady)

The TriangleAttention and EvoformerSmallStack C++/ACLNN runners now support `--warmup N --iters M`. Timing covers only `PrimitiveInterpreter::execute + stream sync`; input/weight preparation, first ACLNN initialization, output copy and validation are outside timing. Repeated-execution ACLNN executor/workspace lifetime and tensor-list reuse issues were also fixed.

Real-device results (features.pkl, N=59, B=1, FP32, `warmup=3, iters=10`):

| Module | cold_ms | steady median_ms | steady min_ms | validation |
|---|---:|---:|---:|---:|
| TriangleAttention (28 primitives) | 512.65 | 9.43 | 8.53 | max_err=1.49e-8, ok |
| EvoformerSmallStack (21 primitives) | 512.87 | 4.48 | 4.47 | max_err=3.81e-6, ok |

Note: these are ACLNN steady execution times; a same-backend ACLNN baseline has not yet been established, so this is not yet a same-backend KGE orchestration gain claim.


### Same-backend ACLNN direct baseline comparison

Added `--direct` direct ACLNN baseline (same weights/input and same ACLNN op sequence, without ScenarioPlan/PrimitiveInterpreter/HandlerRegistry) and compared with KGE+ACLNN interpreter under identical `warmup=3, iters=10`:

| Module | ACLNN direct baseline steady median_ms | KGE+ACLNN interpreter steady median_ms | interpreter overhead | validation |
|---|---:|---:|---:|---:|
| TriangleAttention (28 primitives) | 8.96 | 8.99 | +0.03ms (~0.3%) | both max_err=1.49e-8, ok |
| EvoformerSmallStack (21 primitives) | 4.48 | 4.50 | +0.01ms (~0.3%) | both max_err=3.81e-6, ok |

Conclusion: for single-protein dense modules the PrimitiveInterpreter/HandlerRegistry overhead is tiny (~0.3%), but there is no significant same-backend orchestration gain in this dense case. This matches the OpenFold dense pair/attention negative/boundary evidence; gains should be evaluated on multi-protein relation strategies/GE and not fabricated for single-protein dense runs.


## Multi-protein same-backend ACLNN Cold/Steady table (OpenFold TriangleAttention / EvoformerSmallStack)

Multi-protein `[59,59,48,48,32,32]`, features.pkl fixture, FP32, `warmup=2, iters=5`. Under the same ACLNN backend, compare `aclnn_direct_baseline` (direct ACLNN op sequence) with `KGE+ACLNN interpreter` strategies individual / grouped_by_length / padded_batch; all validations pass (TriangleAttention max_err=1.49e-8, EvoformerSmallStack max_err=3.81e-6).

### TriangleAttention (28 primitives)
| Path/strategy | groups | steady median sum | steady min sum | cold sum | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline (individual) | 6 | 43.72ms | 39.95ms | 3074.51ms | ok |
| KGE+ACLNN individual | 6 | 45.39ms | 41.73ms | 3076.97ms | ok |
| KGE+ACLNN grouped_by_length | 3 | 35.98ms | 35.90ms | 1549.22ms | ok |
| KGE+ACLNN padded_batch | 1 | **33.20ms** | **33.11ms** | **537.94ms** | ok |

Same-backend steady gains vs ACLNN direct individual: grouped_by_length ≈1.21×, padded_batch ≈1.32×; single individual interpreter is roughly flat vs direct (~+3.8%).

### EvoformerSmallStack (21 primitives)
| Path/strategy | groups | steady median sum | steady min sum | cold sum | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline (individual) | 6 | 22.36ms | 22.30ms | 3033.14ms | ok |
| KGE+ACLNN individual | 6 | 22.41ms | 22.33ms | 3038.05ms | ok |
| KGE+ACLNN grouped_by_length | 3 | 17.43ms | 16.48ms | 1514.39ms | ok |
| KGE+ACLNN padded_batch | 1 | **9.97ms** | **9.93ms** | **530.68ms** | ok |

Same-backend steady gains vs ACLNN direct individual: grouped_by_length ≈1.28×, padded_batch ≈2.24×; single individual interpreter is flat vs direct.


### Cold timing audit: real first execution, but dominated by first ACLNN initialization

To verify whether cold_ms is genuine or affected by pre-caching/pre-warming:

- Timing boundary: `aclInit`, `aclrtSetDevice`, stream creation, weight/input upload and ScenarioPlan/registry setup are outside timing. **cold is the first `PrimitiveInterpreter::execute` (or `--direct` ACLNN op sequence) in a fresh process plus `aclrtSynchronizeStream`**; no warmup or pre-caching happens before cold. The parent Python process only runs the CPU reference and dumps the binary; it executes no ACLNN ops.
- Added split fields `cold_execute_ms` (host submission) and `cold_sync_ms`; also fixed the earlier issue where `e.collect()` was inside timing (cleanup is now outside timing).
- Measured (warmup=3, iters=10, multiple fresh processes):

| Module/path | cold_ms | cold_execute_ms | cold_sync_ms | steady_median_ms |
|---|---:|---:|---:|---:|
| TriangleAttention interpreter | 511.69 | 509.48 | 2.21 | 8.59 |
| TriangleAttention direct baseline | 515.30 | 512.90 | 2.40 | 8.58 |
| EvoformerSmallStack interpreter | 503.03 | 503.03 | 0.0009 | 4.47 |
| EvoformerSmallStack direct baseline | 514.69 | 514.69 | 0.0011 | 4.48 |

Conclusion:
- cold is not fabricated by pre-caching or back-calculated after warmup; it is real fresh-process first-execution time;
- however it is almost entirely **host-side first ACLNN operator loading/initialization (~500–515ms)**, not model computation. Direct and interpreter show the same fixed overhead, and repeated fresh processes stay around ~500ms, so there is no cross-process pre-warming/cache;
- therefore cold must not be presented as pure model cold compute time. The multi-protein `cold_ms_sum` is the sum of per-group subprocess first-init overhead; grouped/padded cold reduction mainly comes from fewer groups/processes, not faster single-model compute;
- formal model performance uses steady median/min (post-warmup in the same process; cleanup/validation/IO excluded). Cold is reported only as "fresh-process first execute including ACLNN initialization".


## GE multi-protein same-backend Cold/Steady table (TriangleAttention / EvoformerSmallStack)

Added split timing to GE ES GraphBuilder adapters: `graph_build_ms` (Session/add_graph graph construction), `cold_ms` (first graph execution + sync, after graph build), `steady_median_ms`/`steady_min_ms` (post-warmup same-process iterations). Multi-protein `[59,59,48,48,32,32]`, features.pkl, FP32, `iters=5`; all validations pass (TriangleAttention max_err=5.07e-7, EvoformerSmallStack max_err=3.81e-6).

### TriangleAttention GE
| Strategy | groups | steady median sum | steady min sum | cold sum | graph build sum | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.562ms | 4.678ms | 1897.96ms | 98.15ms | ok |
| KGE+GE grouped_by_length | 3 | 2.784ms | 2.399ms | 611.78ms | 9.17ms | ok |
| KGE+GE padded_batch | 1 | **0.932ms** | **0.926ms** | **222.76ms** | **2.73ms** | ok |

### EvoformerSmallStack GE
| Strategy | groups | steady median sum | steady min sum | cold sum | graph build sum | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.553ms | 4.841ms | 2284.11ms | 234.03ms | ok |
| KGE+GE grouped_by_length | 3 | 2.785ms | 2.409ms | 528.80ms | 9.61ms | ok |
| KGE+GE padded_batch | 1 | **0.930ms** | **0.782ms** | **179.22ms** | **2.73ms** | ok |

Conclusion: under the GE backend, grouped/padded show clear steady-state gains (~2× and ~6× vs GE individual), but cold sum and graph-build sum are also dominated by the number of groups/sessions and must be reported separately from steady compute.
