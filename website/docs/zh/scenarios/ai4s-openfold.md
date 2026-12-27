---
title: "OpenFold / AlphaFold 真实模块场景"
description: "真实 OpenFold Evoformer 模块在 Ascend NPU 上的 forward 实验、数值校验与完整 pipeline 边界。"
---

# OpenFold / AlphaFold 真实模块场景

## 实验对象

- 真实源码：`aqlaboratory/openfold`；
- 模块：
  - `TriangleMultiplicationOutgoing`（Evoformer triangle multiplicative update）；
  - `PairTransition`（Evoformer pair transition MLP）；
- 处理：缺失的 `attn_core_inplace_cuda` 可选 CUDA 扩展使用 stub；FP32。

## 结果

| 模块 / 配置 | 设备 | Host | E2E | validation |
|---|---|---:|---:|---|
| TriangleMultiplicationOutgoing（c_z16,c_hidden8,nres32） | CPU | 1.80ms | 1.81ms | output finite |
| TriangleMultiplicationOutgoing（c_z8,c_hidden4,nres16） | NPU | 0.640ms | 0.677ms | CPU-vs-NPU max_err=0.0，ok |
| PairTransition | CPU/NPU | 待补充 | 待补充 | 待补充 |

## 结论与边界

- 真实 OpenFold 模块 NPU forward 已跑通并通过同权重/同输入 CPU reference 对比；
- 完整 AlphaFold/OpenFold 端到端推理依赖多 TB 数据库、权重和 JAX/PyTorch 完整环境，当前不作为可复现 benchmark 执行；
- Evoformer 模块以 dense pair/attention 为主，关系中心编排空间有限，作为潜在负结果场景持续记录。

## 关键文件

- `scripts/bench_ai4s_openfold.py`
- 报告：`reports/backend_contract_validation.md` / `reports/en/backend_contract_validation.md`


## OpenFold 测试夹具（真实 features.pkl）真机结果

已新增 `scripts/bench_ai4s_openfold_fixture.py`，直接加载 OpenFold `tests/test_data/features.pkl` 真实夹具构造 pair 输入，运行真实 OpenFold Evoformer 模块（NPU，FP32，CPU-vs-NPU 严格校验）：

夹具信息：59 residues、8 templates、7435 MSA rows。

| 模块 | Host | E2E | CPU-vs-NPU max_err | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing (c_z16,c_hidden8) | 1.042ms | 1.322ms | 0.0 | ok |
| PairTransition (c_z16,n=2) | 0.922ms | 0.933ms | 0.0 | ok |

- 说明：使用真实 OpenFold feature fixture 派生的 pair 输入，不是完整 AF2 数据库/pipeline；
- 已补齐 PairTransition 的 NPU 严格结果；
- 下一步：可用该测试夹具继续构造多蛋白/动态残基长度场景，评估关系分组/共享权重机会；若 dense 主导则记录负结果。


## 多蛋白 / 动态残基长度场景（OpenFold fixture）

新增 `scripts/bench_ai4s_openfold_multi.py`，使用真实 OpenFold feature fixture 派生 6 个变长蛋白（长度 `[59,59,48,48,32,32]`，3 个 length relation groups，max=59）：
- `baseline_individual`：每个蛋白单独调用（6 launches，无 padding）；
- `padded_batch`：pad 到 59 后一次 batch 调用（1 launch，但有 padding waste）；
- `grouped_by_length_prototype`：按精确残基长度分组、共享权重、每组一次 batch 调用（3 launches，无 padding）。

真机 NPU 结果（FP32，validation 全部通过）：
| 模块 | individual | padded_batch | grouped_by_length_prototype | 结论 |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | padded batch 最快；grouped-by-length prototype 次之，说明 launch 合并收益大于少量 padding浪费 |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | individual 最快；模块计算轻，分组/批处理 Host 开销反而更明显 |

结论（关系中心边界）：
- 变长蛋白场景下，是否按长度分组、是否 padding batch，不能固定选一种；
- 需要 CostModel 根据 `launch 开销 vs padding 计算浪费 vs 组数` 选择 individual / padded / grouped 三种关系执行计划；
- 当前结果作为 OpenFold 多蛋白场景的真实负/边界证据，不伪造统一收益；后续应把该 cost-based 策略选择纳入 KGE Host 编排。


## 纠偏：关系必须是预定义契约，不能临时造关系分组

上述多蛋白实验中的 `grouped_by_length_prototype` **不是正式 KGE relation plan**，只是把等长蛋白按 batching 策略临时分组的消融实验；它没有经过 KGE 的 Relation schema、legality/contract 校验和 ExecutionPlan 生成。后续正式场景必须遵守：

- 关系类型/字段由统一 schema 预定义：kind/op、weight/view、shape/layout、reads/writes、reducer、dependency、mapping contract；
- 关系合并/分组必须由 rewrite pass + legality verifier 判断（同 op、同权重绑定、同 shape/dtype、写映射无冲突、padding 语义等价等），不能由用例脚本随意定义“新关系”；
- AI4S 场景必须先完成真实模型→Relation IR 的正式映射与契约验证，再谈 KGE grouped/ExecutionPlan 收益。


## 43. 场景补齐：OpenFold 多蛋白完整表与 KV plan_ms

### OpenFold 多蛋白 variable-length 完整表（真实 fixture，NPU，FP32）
长度 `[59,59,48,48,32,32]`（6 proteins，3 length groups，max59）：

| 模块 | individual | padded_batch | grouped_by_length_prototype | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | ok |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | ok |

说明：`grouped_by_length_prototype` 仍为消融，不是正式 KGE plan；两模块最优策略不同（triangle padded batch 最优，pair individual 最优），需要 CostModel 在 formal PairModuleTemplate 实例组间选择。

### KV GE 当前运行时 plan_ms（单独列）
| 场景 | GE baseline exec | KGE+GE exec | KGE plan_ms |
|---|---:|---:|---:|
| KV identical sum | 0.838ms | 0.950ms | 1.020ms |
| KV disjoint sum | 0.922ms | 0.934ms | 1.367ms |
| KV identical max | 0.860ms | 0.925ms | 1.016ms |

### 当前仍明确标记边界的场景
- MoE 1M / 多塔 1M GE：按既定边界未测（不作为验收项，非遗漏）；
- NeuralOperator FNO NPU：真实记录 `torch.fft.fftshift` 算子边界失败；
- OpenFold 完整 AF2 pipeline：数据库/JAX/权重依赖边界，当前只做真实模块/fixture；
- OpenFold 正式 KGE primitive ScenarioPlan 执行接入后续已完成（见 Pair/Triangle 与 TriangleAttention 章节）。


## 45. OpenFold 正式 PairModuleTemplate ScenarioPlan 验证

新增 `cpp/kge/core/ai4s_pair_plan_cli.cpp`（`build_ai4s_plan_cli.sh`）与 `build_pair_scenario_from_lengths`：基于正式 `PairModuleTemplate` 将多蛋白长度 `[59,59,48,48,32,32]` 展开为 primitive relations 并生成合法 ScenarioPlan：

| 策略 | instances | primitives | groups | formal_pair_plan_verified |
|---|---:|---:|---:|---:|
| individual | 6 | 30 | 30 | 1 |
| grouped_by_length | 6 | 30 | 15 | 1 |
| padded_batch | 6 | 30 | 5 | 1 |

- 不同 nres 无 `padding_equivalent` contract 时禁止融合；padded 策略显式声明 padding contract；
- `bench_ai4s_openfold_multi.py` 已调用正式 checker 并输出 `formal_plan_verified_all=1`；
- 说明：执行仍使用真实 OpenFold PyTorch 模块做 fixture benchmark，不是 KGE C++/ACLNN primitive 执行器；`grouped_by_length_prototype` 保留为执行消融，正式计划校验通过。


## 47. OpenFold 真实模块接入 KGE C++/ACLNN primitive executor

新增 `cpp/adapters/ai4s/kge_openfold_runner.cpp`（`build_openfold.sh`）与 `scripts/bench_ai4s_openfold_aclnn.py`：
- 真实 OpenFold PairTransition primitive DAG：LayerNorm → Linear → ReLU → Linear → mask-mul；
- 真实 TriangleMultiplicationOutgoing primitive DAG：LayerNorm_IN → a/b gating projections（Linear/Sigmoid/Mul）→ Permute → batched MatMul → Permute → LayerNorm_OUT → Linear → Linear_g/Sigmoid/Mul；
- 全部使用 ACLNN FP32 算子（MatMul/Cat/Relu/Sigmoid/Permute/LayerNorm/Mul），并通过 progressive PairModule ScenarioPlan 校验；
- 权重/输入来自 OpenFold 真实 `features.pkl` fixture；与真实 OpenFold PyTorch 模块输出严格对比。

真机 NPU 结果（fixture N=59，c_z=16，c_hidden=8）：
| 模块 | KGE C++/ACLNN steady E2E | reference max_err | validation | progressive verified |
|---|---:|---:|---|---|
| PairTransition | **0.9515ms** | **0.0** | ok | 1 |
| TriangleMultiplicationOutgoing | **2.0017ms** | **0.0** | ok | 1 |

说明：这是真实 OpenFold primitive 经 C++/ACLNN 执行并通过 progressive ScenarioPlan 校验；完整 AF2 pipeline 仍受数据库/JAX 边界限制；generic interpreter 抽象仍可继续泛化，但 PairTransition/Triangle 两条真实模块执行已打通。


## 48. OpenFold 多蛋白 variable-length 真实 C++/ACLNN 执行

新增 `scripts/bench_ai4s_openfold_multi_aclnn.py`，使用 C++ batch+mask runner 真实执行 `[59,59,48,48,32,32]` 六个蛋白的 individual / grouped_by_length / padded_batch 三种正式 ScenarioPlan 策略，并与真实 OpenFold PyTorch 模块逐蛋白对比：

| 模块 | 策略 | groups | C++/ACLNN E2E（各 group steady 之和） | max_abs_err | validation |
|---|---|---:|---:|---:|---|
| PairTransition | individual | 6 | 5.772ms | 1e-8 | ok |
| PairTransition | grouped_by_length | 3 | 4.689ms | 1e-8 | ok |
| PairTransition | padded_batch | 1 | **1.017ms** | 1e-8 | ok |
| TriangleMultiplicationOutgoing | individual | 6 | 16.181ms | 1e-8 | ok |
| TriangleMultiplicationOutgoing | grouped_by_length | 3 | 8.677ms | 1e-8 | ok |
| TriangleMultiplicationOutgoing | padded_batch | 1 | **5.524ms** | 1e-8 | ok |

- 三种策略均通过真实 C++/ACLNN batch+mask 执行与 validation；
- padded_batch 在当前负载/设备下最快（launch 合并收益大于 padding waste）；
- 说明：E2E 是各 group 在 C++ runner 内 steady 执行时间之和；完整 AF2 pipeline 仍受数据库/JAX 边界限制。


## 49. 纠正 OpenFold 场景表格式：baseline / KGE+ACLNN / KGE+GE

上一节仅列了 KGE C++/ACLNN 三个策略，不符合我们统一的 **baseline vs KGE+ACLNN vs KGE+GE** 对比格式，已纠正如下（当时 GE backend 尚未接入；后续已接入，见下文 GE 结果）：

| 模块 | 策略 | OpenFold PyTorch/torch_npu baseline（CPU+NPU） | KGE+ACLNN C++ batch runner | KGE+GE | validation | KGE+ACLNN vs baseline |
|---|---|---:|---:|---:|---|---:|
| PairTransition | individual | 2.105ms | 5.772ms | 接入前历史未测 | 1e-8，ok | 0.36× |
| PairTransition | grouped_by_length | 2.957ms | 4.689ms | 接入前历史未测 | 1e-8，ok | 0.63× |
| PairTransition | padded_batch | 3.155ms | **1.017ms** | 接入前历史未测 | 1e-8，ok | **3.10×** |
| TriangleMultiplicationOutgoing | individual | 4.087ms | 16.181ms | 接入前历史未测 | 1e-8，ok | 0.25× |
| TriangleMultiplicationOutgoing | grouped_by_length | 2.650ms | 8.677ms | 接入前历史未测 | 1e-8，ok | 0.31× |
| TriangleMultiplicationOutgoing | padded_batch | 1.290ms | 5.524ms | 接入前历史未测 | 1e-8，ok | 0.23× |

说明：
- baseline 为真实 OpenFold PyTorch/torch_npu 模块在 fixture 多蛋白上的 CPU+NPU 执行时间；
- KGE+ACLNN 为当前 C++ ACLNN batch+mask runner 的各 group steady E2E 之和；
- 两者测量边界仍有差异（baseline Python 调用 vs C++ per-group steady），当前表为调试/验证阶段数据，不能夸大收益；
- 结果说明：PairTransition padded_batch 下 KGE C++ 收益明显，但 Triangle 当前 C++ ACLNN handler 组合更慢（多算子/permute/同步开销），不能把该 C++/ACLNN prototype 与 PyTorch/torch_npu 成熟执行栈的差异当作 Host 编排收益结论；core 评测应使用同一后端比较 individual/grouped/padded 关系策略，或等 OpenFold GE backend 接入后用同口径 2×2 对比；
- OpenFold GE 后端当时未接入；后续已接入，见下文 GE 结果；完整 AF2 pipeline 仍为边界。


## 50. OpenFold 多蛋白对比格式补齐：KGE-LANG + PyTorch / ACLNN baseline / KGE-LANG + ACLNN

按反馈把 baseline 口径拉齐并增加 ACLNN baseline：

- **PyTorch/torch_npu baseline（无 KGE）**：每个蛋白单独执行真实 OpenFold 模块；
- **KGE-LANG + PyTorch/torch_npu**：同一真实 OpenFold PyTorch/torch_npu 后端上执行 KGE 关系策略（individual / grouped_by_length / padded_batch）；
- **ACLNN baseline（无 KGE）**：C++/ACLNN 逐蛋白直接执行（individual 策略，未经 KGE 关系分组/批处理）；
- **KGE-LANG + ACLNN**：C++/ACLNN batch+mask runner + formal ScenarioPlan/strategy；
- **KGE-LANG + GE**：后续已接入 OpenFold GE backend，见下文 GE 结果。

| 模块 | KGE 策略 | PyTorch/torch_npu baseline（无 KGE） | KGE-LANG + PyTorch/torch_npu | ACLNN baseline（无 KGE） | KGE-LANG + ACLNN | KGE-LANG + GE | validation |
|---|---|---:|---:|---:|---:|---|---:|
| PairTransition | individual | 2.105ms | 2.105ms | 5.772ms | 5.772ms | 接入前历史未测 | ok |
| PairTransition | grouped_by_length | 2.105ms | 2.957ms | 5.772ms | 4.689ms | 接入前历史未测 | ok |
| PairTransition | padded_batch | 2.105ms | 3.155ms | 5.772ms | **1.017ms** | 接入前历史未测 | ok |
| TriangleMultiplicationOutgoing | individual | 4.087ms | 4.087ms | 16.181ms | 16.181ms | 接入前历史未测 | ok |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.087ms | 2.650ms | 16.181ms | 8.677ms | 接入前历史未测 | ok |
| TriangleMultiplicationOutgoing | padded_batch | 4.087ms | **1.290ms** | 16.181ms | 5.524ms | 接入前历史未测 | ok |

说明：
- 同一组 module+strategy 下，KGE-LANG + PyTorch 与 KGE-LANG + ACLNN 各自使用对应后端；ACLNN baseline 是逐蛋白 individual 的 ACLNN 直接执行；
- 所有 validation 通过（max_err≤1e-8）；
- 后端实现差异仍然存在（PyTorch/torch_npu 成熟栈 vs C++/ACLNN prototype），所以性能结论必须按同后端列比较：KGE-LANG+PyTorch vs PyTorch baseline，以及 KGE-LANG+ACLNN vs ACLNN baseline；跨后端只作为参考；
- 当前 KGE+PyTorch padded_batch 对 Triangle 最优（1.290ms vs 4.087ms）；KGE+ACLNN padded_batch 对 Pair 最优（1.017ms vs 5.772ms）；
- KGE+GE 后续已接入，见下文 GE 结果。


## 51. 同后端收益 vs 跨后端覆盖：OpenFold 多蛋白当前运行复测

同轮运行（FP32，CPU+NPU，validation 全部通过）：
| 模块 | 策略 | PyTorch/torch_npu baseline（无 KGE） | KGE-LANG+PyTorch/torch_npu | 同后端 PyTorch 收益 | ACLNN baseline（无 KGE） | KGE-LANG+ACLNN | 同后端 ACLNN 收益 |
|---|---|---:|---:|---:|---:|---:|---:|
| PairTransition | individual | 2.116ms | 2.116ms | 1.00× | 3.797ms | 3.797ms | 1.00× |
| PairTransition | grouped_by_length | 2.116ms | 1.609ms | 1.32× | 3.797ms | 4.062ms | 0.93× |
| PairTransition | padded_batch | 2.116ms | **0.873ms** | **2.42×** | 3.797ms | **0.711ms** | **5.34×** |
| TriangleMultiplicationOutgoing | individual | 4.326ms | 4.326ms | 1.00× | 9.950ms | 9.950ms | 1.00× |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326ms | 2.759ms | 1.57× | 9.950ms | 7.016ms | 1.42× |
| TriangleMultiplicationOutgoing | padded_batch | 4.326ms | **1.326ms** | **3.26×** | 9.950ms | **4.815ms** | **2.07×** |

跨后端覆盖：
- ACLNN 已覆盖 PairTransition/Triangle（formal template/ScenarioPlan/interpreter/ACLNN handlers，validation max_err≤1e-8）；
- 后续 GE 已接入 OpenFold pair/triangle/attention/small-stack，见下文 GE 结果；
- PyTorch 与 ACLNN 之间性能差异不作框架收益结论，仅作后端执行实现差异/场景覆盖参考。


## OpenFold GE 接入尝试（状态）

- 新增 `scripts/ge_openfold_adapter.py` 基于 GE ES GraphBuilder 构建 PairTransition/Triangle 图并执行。
- PairTransition GE 多蛋白真机结果（FP32，validation max_err≈0.002759 ok）：
  - GE baseline（individual，无 KGE 分组）：2.502ms；
  - KGE+GE grouped_by_length：2.319ms；
  - KGE+GE padded_batch：**0.944ms**。
- TriangleMultiplicationOutgoing GE：当前 GE 图执行失败（RunGraphWithStreamAsync error 1343225857，疑似 batched MatMul/3D reshape/permute GE 边界），未产出可信数据，不伪造；需继续定位 GE 算子/图边界后再补 KGE+GE vs GE baseline。

## OpenFold GE Triangle 修复与结果

TriangleMultiplicationOutgoing GE 图失败原因定位为 batched MatMul 使用 `MatMulV2` 处理 3D `[B*Ch,N,N]` 图；改为 `es_nn.BatchMatMulV2` 后 GE 真机执行通过。多蛋白 `[59,59,48,48,32,32]`（FP32，validation max_err≈1e-6 ok）：
- GE baseline（individual，无 KGE 分组）：2.562ms；
- KGE+GE grouped_by_length：1.860ms；
- KGE+GE padded_batch：**1.099ms**。

## OpenFold TriangleAttention 真实模块 fixture 结果

新增 `scripts/bench_ai4s_openfold_attention.py`：真实 OpenFold `TriangleAttention`（c_in=16,c_hidden=4,no_heads=4）在 features.pkl fixture（N=59）上真机 NPU 执行：
- E2E≈0.886ms；CPU-vs-NPU max_err=1.49e-8；validation ok。
后续已由 Slice 2–4 完成真实 C++/ACLNN 28-primitive ScenarioPlan 与 GE GraphBuilder 验证。


## OpenFold TriangleAttention GE 验证（Slice 4）

新增 `scripts/ge_openfold_attention_adapter.py`，基于 GE ES GraphBuilder 构建真实 OpenFold `TriangleAttention`（c_in=16,c_hidden=4,no_heads=4）图并执行。features.pkl fixture，FP32，真机结果：

- 单蛋白 N=59：
  - GE individual/padded：E2E≈0.97–1.02ms，max_abs_err=5.07e-7，validation ok。
- 多蛋白 `[59,59,48,48,32,32]`：
  - individual（6 组）：6.2199ms，max_abs_err=5.07e-7；
  - grouped_by_length（3 组）：3.1268ms，max_abs_err=5.07e-7；
  - padded_batch（1 组）：4.9284ms，max_abs_err=5.07e-7；
  - 全部 `validation_ok=1`。

该结果完成 TriangleAttention 的 GE 后端覆盖，并与 ACLNN 侧 28-primitive ScenarioPlan/validation 结果一致；同后端对比仍按 GE baseline vs KGE+GE 策略口径记录。


## EvoformerSmallStack 真实执行验证（ACLNN）

已将 `EvoformerSmallStack` 模板修正为 19 个真实可执行 primitives，并新增：

- `cpp/adapters/ai4s/openfold_evoformer_small_handlers.hpp`：LayerNorm / QKV-out Linear / Reshape / Transpose / BatchMatMul / Softmax / residual Add / MLP ReLU handlers；
- `cpp/adapters/ai4s/kge_evoformer_small_runner.cpp`：真实 C++/ACLNN ScenarioPlan runner；
- `scripts/bench_ai4s_openfold_evoformer_small_aclnn.py`：使用 OpenFold `LayerNorm`/`Linear` primitives 的真实 reference。

features.pkl fixture（N=59, B=1, C=16, Ch=8, FP32）真机结果：
- `interpreter_ok=1`，`interpreter_primitives=19`，`registered_handlers=19`；
- `reference_max_abs_err = 3.81e-6`，`validation_ok=1`；
- 说明：这是 EvoformerSmallStack 简化 stack 的真实执行验证，不等同于完整 OpenFold EvoformerBlock/Stack 或完整 AF2 pipeline。


## OpenFold ACLNN warmup/iters 性能模式（Cold + Steady）

TriangleAttention 与 EvoformerSmallStack 的 C++/ACLNN runner 现已支持 `--warmup N --iters M`，计时仅覆盖 `PrimitiveInterpreter::execute + stream sync`，输入/权重准备、首次 ACLNN 初始化、输出拷贝和 validation 均在计时外；同时修复了重复执行时 ACLNN executor/workspace 生命周期及 tensor list 复用问题。

真机结果（features.pkl, N=59, B=1, FP32, `warmup=3, iters=10`）：

| 模块 | 冷启动 cold_ms | 稳态 median_ms | 稳态 min_ms | validation |
|---|---:|---:|---:|---:|
| TriangleAttention（28 primitives） | 512.65 | 9.43 | 8.53 | max_err=1.49e-8, ok |
| EvoformerSmallStack（21 primitives） | 512.87 | 4.48 | 4.47 | max_err=3.81e-6, ok |

说明：这是 ACLNN 后端的稳态执行时间；尚未建立同底层 ACLNN baseline，因此暂不能据此宣称同后端 KGE 编排收益。


### 同后端 ACLNN direct baseline 对比

新增 `--direct` 直接 ACLNN baseline（相同权重/输入、相同 ACLNN ops 顺序，无 ScenarioPlan/PrimitiveInterpreter/HandlerRegistry），与 KGE+ACLNN interpreter 在相同 `warmup=3, iters=10` 下对比：

| 模块 | ACLNN direct baseline 稳态 median_ms | KGE+ACLNN interpreter 稳态 median_ms | interpreter 开销 | validation |
|---|---:|---:|---:|---:|
| TriangleAttention（28 primitives） | 8.96 | 8.99 | +0.03ms（约 0.3%） | 双方 max_err=1.49e-8，ok |
| EvoformerSmallStack（21 primitives） | 4.48 | 4.50 | +0.01ms（约 0.3%） | 双方 max_err=3.81e-6，ok |

结论：单蛋白 dense 场景下 PrimitiveInterpreter/HandlerRegistry 编排开销很小（约 0.3%），但同后端未出现显著编排收益；这与“OpenFold dense pair/attention 以负结果/边界证据记录”的定位一致，收益应看多蛋白关系策略/GE等场景，不伪造单蛋白提速。


## 多蛋白同后端 ACLNN Cold/Steady 表（OpenFold TriangleAttention / EvoformerSmallStack）

多蛋白 `[59,59,48,48,32,32]`，features.pkl fixture，FP32，`warmup=2, iters=5`，同一底层 ACLNN 基线下比较 `aclnn_direct_baseline`（直接 ACLNN op 序列）与 `KGE+ACLNN interpreter` 的 individual / grouped_by_length / padded_batch 策略；validation 全部通过（TriangleAttention max_err=1.49e-8，EvoformerSmallStack max_err=3.81e-6）。

### TriangleAttention（28 primitives）
| 路径/策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline（individual） | 6 | 43.72ms | 39.95ms | 3074.51ms | ok |
| KGE+ACLNN individual | 6 | 45.39ms | 41.73ms | 3076.97ms | ok |
| KGE+ACLNN grouped_by_length | 3 | 35.98ms | 35.90ms | 1549.22ms | ok |
| KGE+ACLNN padded_batch | 1 | **33.20ms** | **33.11ms** | **537.94ms** | ok |

同后端稳态收益（相对 ACLNN direct individual）：grouped_by_length ≈1.21×，padded_batch ≈1.32×；单条 individual interpreter 与 direct 基本持平（约 +3.8%）。

### EvoformerSmallStack（21 primitives）
| 路径/策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | validation |
|---|---:|---:|---:|---:|---:|
| ACLNN direct baseline（individual） | 6 | 22.36ms | 22.30ms | 3033.14ms | ok |
| KGE+ACLNN individual | 6 | 22.41ms | 22.33ms | 3038.05ms | ok |
| KGE+ACLNN grouped_by_length | 3 | 17.43ms | 16.48ms | 1514.39ms | ok |
| KGE+ACLNN padded_batch | 1 | **9.97ms** | **9.93ms** | **530.68ms** | ok |

同后端稳态收益（相对 ACLNN direct individual）：grouped_by_length ≈1.28×，padded_batch ≈2.24×；单条 individual interpreter 与 direct 持平。


### Cold 口径核查：真实首次执行，但包含 ACLNN 首次初始化

针对 cold_ms 是否存在提前预缓存/虚假口径，做了拆分计时核查：

- 计时结构：`aclInit`、`aclrtSetDevice`、stream 创建、权重/输入上传、ScenarioPlan/registry 构建均在计时外；**cold 是 fresh process 中第一次 `PrimitiveInterpreter::execute`（或 `--direct` 直接 ACLNN op 序列）+ `aclrtSynchronizeStream`**，计时前没有任何 warmup 或预缓存；父 Python 进程只做 CPU reference/文件 dump，不执行 ACLNN 算子。
- 新增拆分字段：`cold_execute_ms`（host 提交阶段）与 `cold_sync_ms`；同时修正先前 `e.collect()` 落在计时区间内的问题，现在 cleanup 在计时外。
- 实测（warmup=3, iters=10，多次 fresh process）：

| 模块/路径 | cold_ms | cold_execute_ms | cold_sync_ms | steady_median_ms |
|---|---:|---:|---:|---:|
| TriangleAttention interpreter | 511.69 | 509.48 | 2.21 | 8.59 |
| TriangleAttention direct baseline | 515.30 | 512.90 | 2.40 | 8.58 |
| EvoformerSmallStack interpreter | 503.03 | 503.03 | 0.0009 | 4.47 |
| EvoformerSmallStack direct baseline | 514.69 | 514.69 | 0.0011 | 4.48 |

结论：
- cold 不是预缓存造成的假数据，也不是 warmup 后倒推；它是真实 fresh-process 首次执行时间；
- 但它几乎全部来自 **host 侧第一次 ACLNN 算子加载/初始化（约 500–515ms）**，不是模型计算本身；direct 与 interpreter 都有相同固定开销，多次 fresh process 仍稳定在约 500ms，说明没有跨进程预缓存；
- 因此不能把 cold 当作“纯模型冷启动计算时间”；多蛋白表里的 `cold_ms_sum` 是各组子进程首次初始化开销之和，grouped/padded 的 cold 下降主要来自分组数/进程数减少，而不是单次模型计算变快；
- 正式模型性能判断使用 steady median/min（同进程 warmup 后计时，cleanup/validation/IO 均在计时外）；cold 仅作为“fresh-process 首次执行（含 ACLNN 初始化）”口径记录，并明确标注。


## GE 多蛋白同后端 Cold/Steady 表（TriangleAttention / EvoformerSmallStack）

在 GE ES GraphBuilder adapter 中补充拆分计时：`graph_build_ms`（Session/add_graph 图构建）、`cold_ms`（首次图执行+sync，位于图构建之后）、`steady_median_ms`/`steady_min_ms`（warmup 后同进程多迭代）。多蛋白 `[59,59,48,48,32,32]`，features.pkl，FP32，`iters=5`，validation 全部通过（TriangleAttention max_err=5.07e-7，EvoformerSmallStack max_err=3.81e-6）。

### TriangleAttention GE
| 策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | graph build 合计 | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.562ms | 4.678ms | 1897.96ms | 98.15ms | ok |
| KGE+GE grouped_by_length | 3 | 2.784ms | 2.399ms | 611.78ms | 9.17ms | ok |
| KGE+GE padded_batch | 1 | **0.932ms** | **0.926ms** | **222.76ms** | **2.73ms** | ok |

### EvoformerSmallStack GE
| 策略 | groups | steady median 合计 | steady min 合计 | cold 合计 | graph build 合计 | validation |
|---|---:|---:|---:|---:|---:|---:|
| GE individual baseline | 6 | 5.553ms | 4.841ms | 2284.11ms | 234.03ms | ok |
| KGE+GE grouped_by_length | 3 | 2.785ms | 2.409ms | 528.80ms | 9.61ms | ok |
| KGE+GE padded_batch | 1 | **0.930ms** | **0.782ms** | **179.22ms** | **2.73ms** | ok |

结论：GE 同后端下 grouped/padded 稳态收益明显（相对 GE individual：约 2× 与约 6×），但 cold 合计与 graph build 合计同样主要受分组/Session 数量影响，必须与稳态计算口径分开报告。
