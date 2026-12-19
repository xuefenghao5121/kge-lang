# 关系中心编排验证范围标记与下一阶段计划

## 1. 场景标记：同构 dense decode（不作为关系编排优势场景）

- 场景：OneRec-1.7B 等 dense 自回归 decode，请求 shape 同构、可简单 batching。
- 现有结论：C++ 两级方案 286.9 tok/s vs C++ batching 283.4 tok/s；等长 B8 299.3 vs 310.7 tok/s；
  关系编排只追平 batching，无增量优势。
- 标记：**已知边界/回退场景**，不作为关系中心编排的价值证明；该场景由聚合执行层回退
  batching/cost model 选择，关系规划层只做轻量分组。

## 2. 真实异构组件验证计划

| 组件 | 状态 | 说明 |
|---|---|---|
| MoE 动态路由专家 MLP | 已有真机验证 | 真实 Qwen 权重切片 + 真实隐藏状态 + router + ACLNN 5 步 MLP；1M 长序列/2048 关系/真实规模 TopK 描述符：Host span 93.94→8.08ms（11.6×），device sync 相同（125.6ms） |
| 多塔（multi-tower）推荐组件 | 待实现 | 多个不同权重/形状塔并行处理同一批候选/特征；关系 = (chunk/tower)，Host 规划含形状/Tiling/MemPlan；执行层按塔聚合；对比 grouped/bucketed 与 GE 基线 |
| 语义 ID 约束 beam 组件 | 待实现 | 真实 SID tokenizer/前缀树约束、动态分支数/树深/mask；关系 = (request/branch)，Host 规划含 trie 转移/掩码构造/可变 shape tiling/mem plan；执行层按分支聚合 |

## 3. 并行 Host 基线：CANN GE 图引擎

- 方向：使用 CANN GE 图引擎构建同组件的图（MatMul/Swish/Mul 等真实算子 + 权重常驻），
  用 GE 自身的图编译/Tiling/MemPlan/图执行作为 Host 并行基线；
- 不是使用我们的关系规划并行逻辑作为基线；
- 当前探测：远程 CANN 9.2.0 有 `ge` Python API/`libge_*`/`graph`，但直接自建 MatMulV3 graph
  报 `op_proto`/infer_datatype 未加载，需要先解决 GE op_proto/OM 图构建路径，再对比
  Host span / Host submission / device wait，保持相同 device 工作量和输入常驻口径。

## 4. 最终验证：真实 Host-Device 异步重叠推理

- 目标：在真实 NPU 上实现 double-buffer/多 batch 异步流水：
  Host 在 device 执行 batch k 的同时，完成 batch k+1 的关系规划与提交；
- 对比：
  1. relation 两级编排；
  2. grouped/bucketed batching（串行 Host 规划）；
  3. CANN GE 图引擎基线；
- 指标：稳态吞吐、Host span、Host 溢出/device 空泡、device 利用率、p50/p99；
- 判据：在真实异步流水下，关系编排应保持 device 不断流并降低 Host 侧等待/空泡；
  同构 dense decode 仍按标记走 batching 回退。
