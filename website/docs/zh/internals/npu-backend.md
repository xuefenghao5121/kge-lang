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

- 真机为 Ascend910（`dav-2201`），CANN 9.2.0；
- CUDA/可选算子不可用时用 stub 仅为导入真实 OpenFold 模型（FP32）；
- 算子执行需正确设置 stream；异步提交后通过 `aclrtSynchronizeStream` 同步；
- 失败时返回明确错误，不静默回退到其他后端。

## 4. GE 后端

- GE 通过 ES GraphBuilder 构建静态图并执行（OpenFold Pair/Triangle/TriangleAttention/EvoformerSmallStack adapter）；
- GE 路径与 ACLNN runner 共享模型权重/输入/fixture 与 validation，但图构建独立；
- 当前 GE 是独立 adapter 图路径，尚未统一为从 ScenarioPlan 自动 lowering 的共享 GE interpreter；
- KV GE plan/exec 分开计时；KV GE baseline 为强路径。

## 5. 性能协议

- FP32；Cold/Steady 双口径；validation 在计时外；
- Steady 仅计模型/图执行 + sync；权重/输入准备、graph build、cleanup、输出拷贝不计时；
- ACLNN cold 拆分 `cold_execute_ms` / `cold_sync_ms`：约 500ms 来自首次 ACLNN 算子初始化/加载，不是纯模型计算；multi-protein cold sum 受分组/进程数影响；
- GE 记录 `graph_build_ms`、`cold_ms`（图构建后首次图执行）、`steady_median_ms`/`steady_min_ms`；
- 同后端验证收益，跨后端只验证覆盖。

## 6. 边界

- 完整 AF2 pipeline、1M GE 大图等按场景边界未覆盖；
- 当前 FP32 MatMul `sync_wait` 异常仍在定位，当前运行时性能表需标注 provisional；
- 历史稳定表与 profiling 见 `reports/backend_contract_validation*.md`。
