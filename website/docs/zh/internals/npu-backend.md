---
title: "NPU 后端"
description: "ACLNN/GE 后端的执行分层、内存/workspace 生命周期、编译与性能口径。"
---

# NPU 后端

## 1. 运行时分层

- Adapter/runner：准备权重、输入、输出与模型维度；通过 `Eng`/`Lin`/handlers 调用 ACLNN，或通过 GE ES GraphBuilder 构建 GE 图。
- ACLNN backend：封装 `aclTensor` 创建（`Eng::mk`）、workspace/executor 管理、MatMul/Cat/Permute/LayerNorm/Softmax/Add/Mul/Sigmoid/Relu 等操作。
- Runtime：Ascend CANN，stream 异步执行 + 显式 sync；真机验证经 `remote_tool.sh` 进入 NPU 容器。

## 2. 内存与资源所有权

- 输入/权重/中间 tensor 通过 `alloc_t`/`upload` 创建并上传；
- `Eng::mk` 持久化 shape/stride 元数据，避免重复执行时临时元数据失效；
- `Eng::ws_keep` 保存 workspace，`Eng::ex_keep` 保存 executor；`Eng::collect()` 在 stream sync 后销毁 executor、释放 workspace；
- `Eng::cat` 使用的 tensor list 不销毁复用的 tone tensor（避免重复执行时 descriptor 失效）；
- 计时时 `e.collect()` 位于计时区间之外。

## 3. 编译与执行

- 历史现网报告环境为 Ascend910（`dav-2201`）、CANN 9.2.0；T5 严格 OF-GE-2x2 真机复测在 CANN 9.3.0（inner `V100R001C13B066`）、`/dev/davinci12` 与 `/dev/davinci13`（`npu-smi 25.5.5`，Ascend910）完成；CANN 9.2.0 历史表与 9.3.0/T5 表分别标注、不混表；
- CUDA/可选算子不可用时用 stub 仅为导入真实 OpenFold 模型（FP32）；
- 算子执行需正确设置 stream；异步提交后通过 `aclrtSynchronizeStream` 同步；
- 失败时返回明确错误，不静默回退到其他后端。

## 4. GE 后端

- OpenFold GE 现有两条独立路径：**GE direct baseline** 由 legacy ES GraphBuilder adapter（`ge_openfold_adapter.py`/`ge_openfold_attention_adapter.py`/`ge_openfold_evoformer_small_adapter.py` 的 `build_graph`）构建静态图，cell 标签 `ge_direct_baseline`、`progressive_plan_verified=0`；**KGE+GE lowered** 由 ScenarioPlan JSON 经 `scripts/kge_ge_lowering.py` lower 成 GE 描述符，再由 `scripts/ge_openfold_scenario_adapter.py` 构图执行，cell 标签 `kge_ge_lowered`、`progressive_plan_verified=1`，并提供 `--auto`/`--manual-strategy`/`--plan-json` 三种模式；
- 这里的“共享 GE lowering”是 **OpenFold ScenarioPlan→GE 图描述符的 Python 共享 lowering 层**（配合 `cpp/kge/core/scenario_plan_json.hpp` 的 JSON schema/指纹/门禁），**不是**通用 GE interpreter，也不替代 ACLNN `PrimitiveInterpreter`；direct 与 lowered 的图构建仍相互独立；
- GE 路径与 ACLNN runner 共享模型权重/输入/fixture 与 CPU reference validation；T5 严格 2×2（commit `2c3032d`，CANN 9.3.0）28/28 通过，direct-vs-lowered NPZ `max_abs_diff=0.0`；
- KV GE plan/exec 分开计时；KV GE baseline 为强路径。

## 5. 性能协议

- FP32；Cold/Steady 双口径；validation 在计时外；
- Steady 仅计模型/图执行 + sync；权重/输入准备、graph build、cleanup、输出拷贝不计时；
- ACLNN cold 拆分 `cold_execute_ms` / `cold_sync_ms`：约 500ms 来自首次 ACLNN 算子初始化/加载，不是纯模型计算；multi-protein cold sum 受分组/进程数影响；
- GE 记录 `steady_median_ms`/`steady_min_ms`（仅图执行 + sync）、`cold_ms`（图构建后首次图执行），并把一次性准备成本分列：`graph_construct_ms_sum`（Python `GraphBuilder.build_and_reset`，T5 lowered 约 363–397ms、direct 约 1.46–19.96ms）、`graph_build_ms_sum`（`Session(...)` + `add_graph`，不是 GraphBuilder 构造；lowered individual 约 700–721ms）、`lowering_ms`（规划/分批/lowering host 成本）以及 `input_h2d_ms_sum`/`d2h_ms_sum`；这些 construct/build/lowering/H2D/D2H 均在 steady 计时外，不得记为稳态回归。**O1a 计时口径更正（不得把 363–397ms 笼统称为纯 GraphBuilder 成本）**：T5 lowered `graph_construct_ms_sum` 约 363–397ms 的首批次包含惰性 `ge.es` import；O1a 已将 import 拆为 `ge_es_import_ms`（OF-GE-Orch O3 中位数约 360.4ms、范围 355.3–1856.2ms），同期 `graph_construct_ms_sum` 仅 1.31–24.26ms。旧 T5 lowered individual 的 `graph_build_ms_sum`（约 700–721ms）窗口可能包含旧 `Session`（含 out/dev/stream）销毁；O1a 已拆出 `session_teardown_ms_sum`（O3 中位数约 427.0ms）。旧 T5 `kge_host_extra_ms`（365–415ms 估算）在 O1a `disjoint_top_level_v2` 修正前不作为归因依据，O3/O4 改用顶层互不嵌套的 `host_prepare_ms` 窗口之差；
- 同后端验证收益，跨后端只验证覆盖。

## 6. 边界

- 完整 AF2 pipeline、1M GE 大图等按场景边界未覆盖；
- 当前 FP32 MatMul `sync_wait` 异常仍在定位，当前运行时性能表需标注 provisional；
- 历史稳定表与 profiling 见 `reports/backend_contract_validation*.md`。
