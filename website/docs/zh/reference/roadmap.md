---
title: "路线图"
description: "KGE-LANG 当前状态、产品化方向与明确的非目标。"
---

# 路线图

## 当前已支持

- 面向 MoE、多塔、约束 Beam 与 KV 负载的 C++ 关系规划/聚合执行 runner。
- 真实 Ascend NPU ACLNN 内核执行与全量校验。
- 关系级决策层：合并、权重共享、KV 策略、依赖调度、映射/覆盖检查。
- 多条目 LRU 计划缓存（snapshot key）与 prepared workspace。
- KV 与 MoE 的设备预绑定及 `BindingGuard`。
- 运行时参考校验、typed diagnostics、ResourcePlan/预算、ReducerContract/MappingContract。
- 单元测试与真机验证报告。

## 产品化方向

1. **稳定 C++ SDK**：抽出 `Relation/HostPlanner/AggregateExecutor/Backend` 接口、内存池/workspace、多设备/多 stream、metrics/timeline。
2. **Python binding/插件**：接入现有推理框架与模型（OneRec/HSTU 等动态推荐模型）。
3. **约束 Beam 统一路径**：将已验证的 Python/C++ Beam 实验产品化到统一关系规划/执行框架。
4. **算子覆盖**：补齐通用 op/ACLNN 覆盖、错误处理与诊断。
5. **打包与 CI**：CMake/wheel 安装包、自动化回归 sweep 与可复现基准产物。

## 规划中的能力

- 分布式 halo / paged offload（Host 设计方向，尚未实现）。
- `sum`/`max` 之外的自定义 reducer lowering/契约。
- 更灵活的异步调度与多 stream 重叠策略。

## 明确的非目标/边界

- 尚未实现 Autograd/VJP；MappingContract 仅预留双向语义。
- 同构 dense decode 不作为关系编排优势场景，回退 batching/静态图。
- KGE-LANG 不宣称设备内核加速；优化范围是 Host 编排。

## 参与贡献

- 真机实验前先跑 CPU 单元测试。
- 每次优化都使用 `--reference-check` 与全量校验。
- Host/设备指标分开记录，并同步更新中英文文档/报告。
- 验证约定见仓库 README 与 `reports/`。
