# kge-lang：关系中心 Host 编排（真机 NPU 实现）

面向动态异构推理（生成式推荐 / MoE / 多塔 / 约束 Beam 等）的 **Host 侧关系规划与聚合执行框架**。
优化目标是 Host 侧编排开销，不追求压缩 NPU 设备算子执行时间；同构 dense decode 明确回退 batching。

## 核心思想

1. **关系规划层**：对一批独立关系（shape、TopK/KV 描述符、Trie 约束、op/weight/group）在 CPU 上并行完成
   纯 Host 规划（合法性校验、InferShape/block 统计、Tiling、MemPlan、mask/分组/打包偏移），
   不调用设备接口/不做设备分配；
2. **聚合执行层**：按 op/weight/group 分组无 padding 打包、预分配/复用 buffer、每组一次聚合 ACLNN
   Launch，多 batch 双缓冲异步提交与 device 执行重叠；对同构 dense decode 由 cost model 回退 batching。

## 真机验证结果（Ascend910_9362，CANN 9.2.0）

| 场景 | 关键 Host 侧结果 |
|---|---|
| 真实 MoE（111 关系，真实 TopK 描述符） | Host plan 2.50→0.38ms（6.55×）；Host span ~0.56ms vs grouped/bucketed ~2.68/2.70ms |
| 真实 MoE 1M 长序列（2048 关系，Host 隔离） | Host span 93.94→8.08ms（11.6×）；同 exact-packed device wait 均 125.6ms |
| MoE 1M×4 batch 异步流水（8192 关系） | Host span 1499→114ms；吞吐 2.58M→7.76M tok/s（p50）；校验 maxerr=0 |
| 多塔 1M×4 batch 异步（6144 关系） | Host span 1123→84.6ms（13.3×）；e2e 2.37× |
| 约束 Beam（真实 OneRec SID Trie，256 分支） | Host span 790→53.6ms（14.7×）；e2e 13.5×；logits maxerr=0 |
| 公平基线（并行规划 grouped_packed） | 111 关系 Host span p50 0.646ms，与 relation ~0.56ms 接近；优势来自关系规划+分组打包组合，非仅多线程 |
| CANN GE 图引擎基线（异步 Host 提交） | 0.430ms（静态预编译图，不含动态关系规划；图加载约 10.4s） |

完整汇总与边界见 [reports/consolidated_results.md](reports/consolidated_results.md) 与
[reports/final_supplement_validation.md](reports/final_supplement_validation.md)。

## 设计与文档

- [关系驱动执行：CPU 复现、在线 MoE 基线与真机验收](docs/relation_execution.md)。新模式按计划实际读取和回填数据；上表历史测量不代表新模式的端到端性能。
- 设计总览与代码/报告索引：[docs/relation_centric_orchestration.md](docs/relation_centric_orchestration.md)
- 汇总结果：[reports/consolidated_results.md](reports/consolidated_results.md)
- 详细真机报告：
  - [reports/planner_agg_validation.md](reports/planner_agg_validation.md)
  - [reports/moe_hetero_component_validation.md](reports/moe_hetero_component_validation.md)
  - [reports/moe_long_sequence_1m_validation.md](reports/moe_long_sequence_1m_validation.md)
  - [reports/async_overlap_validation.md](reports/async_overlap_validation.md)
  - [reports/multitower_async_validation.md](reports/multitower_async_validation.md)
  - [reports/constrained_beam_relation_validation.md](reports/constrained_beam_relation_validation.md)
  - [reports/ge_baseline_validation.md](reports/ge_baseline_validation.md)
  - [reports/final_supplement_validation.md](reports/final_supplement_validation.md)

## 目录

| 路径 | 内容 |
|---|---|
| `cpp/qwen_host_orch/` | 两级结构、MoE/多塔/约束 Beam C++ 真机 runner 及构建脚本 |
| `cpp/onerec_kge/` | OneRec-1.7B C++ Host 下沉（共享权重、无 GIL、真实 ACLNN） |
| `cpp/cann_backend/`、`cpp/minimal_npu_op/` | CANN ACLNN 参考后端与最小自定义算子验证 |
| `scripts/` | 真实权重/路由/Trie/描述符负载构造与真机验证脚本 |
| `proto/`、`ge/` | `proto/execution` 是 CPU 稀疏 KV 执行原型；旧 Host 计时和 GE 仿真仍可单独运行 |
| `data/` | 真机验证产物（JSON/log） |
| `reports/` | 最终真机验证报告 |
| `docs/` | 框架设计总览 |

## 构建运行

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_planner_agg.sh
bash cpp/qwen_host_orch/build_moe.sh
```

更完整的构建/运行命令与脚本说明见 `docs/relation_centric_orchestration.md`。
