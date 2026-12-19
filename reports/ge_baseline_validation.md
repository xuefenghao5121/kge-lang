# CANN GE 图引擎并行 Host 基线验证

验证时间：2026-12-19，真机 NPU `Ascend910_9362`，CANN 9.2.0

## GE 编译环境修复

- 原因 1：直接使用 `MatMulV3` 时 GE op_proto/infer_datatype 未注册，设置 `IGNORE_INFER_ERROR=1`
  后因输出 shape 推断为空（shape=(1,)）导致 TBE `MatMulV3` tiling 编译失败；
- 修复：改用 GE 已注册且可编译的 `MatMulV2`（支持 FP32，输入/权重通过 `Tensor.to_device()`
  常驻 device，图只含 MatMulV2 + Swish + Mul），并补充
  `LD_LIBRARY_PATH=.../opp/built-in/op_proto/lib/linux/aarch64`；
- 构建并执行真实 MoE 组件图（4 experts × gate/up/Swish*up/down，FP32 权重，
  输入/权重 device 常驻，避免每次 H2D）。

## 真机结果（相同 MoE 组件，1024 tokens，111 关系）

| 方案 | 指标 | 结果 |
|---|---|---:|
| CANN GE 图引擎图执行 | `Session.run_graph` 中位数 | **9.253 ms**（5 次：8.69–11.93ms） |
| CANN GE 图引擎图执行 | 输出校验 | ok，`max_abs_err=0.00989` |
| 关系中心两级方案 | 同负载 e2e | **0.969 ms** |
| grouped_packed（串行 Host 规划） | 同负载 e2e | 3.083 ms |
| bucketed_padded（串行 Host 规划） | 同负载 e2e | 3.105 ms |

结论：在可工作的 true CANN GE 图引擎基线上，关系中心两级方案（0.969ms）比 GE graph 执行
（9.253ms）快约 **9.5×**，也快于 grouped/bucketed padded 串行规划基线。
注：GE 基线图使用 FP32（MatMulV2 可编译路径），关系方案为 BF16 ACLNN；GE 权重/输入已
device 常驻，未计入加载时间（图加载/权重上传约 10.3s 一次性开销）；GE run_graph 为同步执行。

脚本：`scripts/ge_moe_baseline.py`；数据：`data/ge_moe_baseline_result.json`。

## 4. 纯 Host 异步提交口径（run_graph_with_stream_async）

- GE `run_graph_with_stream_async` Host 提交（device 输入/权重常驻）：中位数 **0.430ms**（5 次 0.407–1.808ms，首轮预热尖峰）；
- device 同步等待中位数 9.178ms，e2e 中位数 9.603ms（不作为 Host 优化判据）；
- 同一 MoE 111 关系负载：关系两级 Host span ≈0.56ms（plan 0.382 + launch约0.18ms），grouped/bucketed 串行 Host span ≈2.68/2.70ms；GE 预编译静态图 Host 提交 0.430ms，但不含每条关系动态描述符规划（固定 shape 图预编译，load/上传约10.4s）。
