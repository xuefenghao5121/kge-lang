# 关系中心编排验证执行总结

## 已完成并留存报告

1. 同构 dense decode 边界标记：`reports/validation_scope_and_plan.md`
2. 真实 MoE 组件（Qwen 真实权重/隐藏状态/路由 + ACLNN 5 步专家 MLP）：
   - 111 关系真实描述符：`reports/moe_hetero_component_validation.md`
   - 1M 长序列/2048 关系/真实 TopK 描述符：`reports/moe_long_sequence_1m_validation.md`
   - Host 隔离口径（输入常驻，plan/launch/sync 分离）：`data/qwen_moe_long_validation_v2/`
3. 真实异步 Host-Device 重叠（1M 长序列，8192 关系，4 batch 流水）：
   - `reports/async_overlap_validation.md`
   - relation Host span 121ms vs grouped 1499ms（12.35×），e2e 528.6 vs 1625.1ms（3.07×）
4. 真实多塔组件（Qwen layer0/1/2 真实权重切片，6144 关系，1M 长序列，4 batch 异步流水）：
   - `reports/multitower_async_validation.md`
   - relation Host span 84.6ms vs grouped 1123.5ms（13.3×），e2e 526.7 vs 1250.5ms（2.37×）
5. 两级结构与聚合执行验证：`reports/planner_agg_validation.md`
6. OneRec 真实生成式推荐模型端到端：`reports/onerec_kge_cpp_validation.md`、`reports/onerec_kge_v2_comparison.md`
7. Qwen 生成式推荐/推理场景数据：`reports/qwen_dynamic_scenarios_validation.md`、`reports/qwen_genrec_validation.md`、`reports/qwen_relation_throughput_validation.md`

## 仍待完成项

1. **约束 Beam 组件**：真实 OneRec SID 前缀树约束、动态分支/mask、Host 规划并行 + 聚合执行 + 异步流水尚未实现；
2. **CANN GE 图引擎并行 Host 基线**：远程 GE Python/C++ API 可用，但自建 graph 当前失败：
   - 未设置 `IGNORE_INFER_ERROR` 时报 `op_proto/infer_datatype` 未加载；
   - 设置后报 `MatMulV3` TBE op 编译失败（`opp/built-in/op_impl/.../mat_mul_v3.py`）；
   - 需改走 ATC ONNX→OM 路径或修复 GE TBE 编译环境后，才能作为并行 Host 基线对比；
3. 多塔/约束 beam 与 GE 基线的统一异步流水对比尚未全部闭合。
