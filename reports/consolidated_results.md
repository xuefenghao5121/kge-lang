# 关系中心编排验证结果汇总（真机 NPU）

> 主结果已更新为“一般用户 before/after”口径：见 `reports/before_after_user_baseline_validation.md`。本文件保留内部基线/消融与历史汇总。

硬件：真实 NPU `Ascend910_9362`，CANN 9.2.0（40 核 CPU）
原则：关系中心编排用于优化 Host 侧；同构 dense decode 标记为 batching 回退边界；
Host 侧指标以 Host plan + Host submit/Launch span 为主，device 执行固定或异步重叠。

## 1. 场景结果总览

| # | 场景/组件 | 对比与结果 | 关键结论 | 报告/数据 |
|---:|---|---|---|---|
| 1 | 同构 dense decode（Qwen/OneRec） | 两级方案 286.9 tok/s vs 单进程 batching 283.4；等长 B8 299.3 vs 310.7 | 标记为已知边界，无增量优势，回退 batching | `reports/onerec_kge_v2_comparison.md` |
| 2 | 真实 OneRec-1.7B 端到端推理 | Python batching B8 213.5、Python 多进程 W8 95.3；C++ batching B8 310.7；两级方案变长 286.9 tok/s | 两级方案与强 batching 持平，较 Python 多进程 3.01×，较 Python batching 2.06× | `reports/onerec_kge_v2_comparison.md`、`data/onerec_kge_cpp_benchmark_v2.json` |
| 3 | 15 类动态场景方案对比（两级 packed 聚合 vs padded batching） | 14/15 场景胜出，稳定区间 1.04–4.28×；dense decode 回退 batching | 高异构/padding 场景收益显著 | `reports/planner_agg_validation.md` |
| 4 | 异构 3 权重组（48 关系） | 两级 packed 0.575ms vs padded 3.133ms（5.45×） | 关系分组/无 padding 聚合有效 | `reports/planner_agg_validation.md` |
| 5 | 真实 MoE 组件（111 关系，真实描述符） | Host span 0.56ms vs grouped 2.68ms / bucketed 2.70ms（约 4.8×）；GE 图引擎 Host 异步提交 0.430ms | 关系编排 Host 侧相对 grouped/bucketed 明显占优；GE 预编译静态图 Host 提交略低但不支持动态关系规划 | `reports/moe_hetero_component_validation.md` |
| 6 | 真实 MoE 1M 长序列（2048 关系，Host 隔离） | Host span 8.08ms vs grouped 93.94ms（11.6×）/ bucketed 94.18ms；device wait 均 125.6ms | Host 收益独立于 device 执行时间 | `reports/moe_long_sequence_1m_validation.md`、`data/qwen_moe_long_validation_v2/` |
| 7 | 真实 MoE 异步流水（1M×4 batch，8192 关系） | Host span 121.4ms vs 1499.4/1509.3ms（12.35×）；e2e 528.6 vs 1625.1/1707.2ms（3.07×/3.23×） | 异步重叠下 Host 被隐藏，吞吐 7.93M vs 2.58/2.46M tok/s | `reports/async_overlap_validation.md`、`data/qwen_moe_async_validation/` |
| 8 | 真实多塔组件异步流水（1M×4 batch，6144 关系） | Host span 84.6ms vs 1123.5/1122.7ms（13.3×）；e2e 526.7 vs 1250.5/1295.5ms（2.37×/2.46×） | 多塔异构组件同样取得 Host 压缩与吞吐提升 | `reports/multitower_async_validation.md`、`data/qwen_multitower_async_validation/` |
| 9 | 约束 Beam（OneRec + 真实 SID Trie） | beam=4、3 级 SID、真实 NPU，wall 0.666s，所有分支满足 Trie 约束 | 真实模型/SID Trie 约束 beam 正向推理通过 | `reports/constrained_beam_validation.md`、`data/onerec_constrained_beam_result.json` |
| 10 | CANN GE 图引擎 Host 异步基线（MoE 1024tokens/111 关系） | `run_graph_with_stream_async` Host 提交中位数 **0.430ms**（同步等待另计 9.18ms）；relation Host span ~0.56ms，grouped/bucketed Host span ~2.68/2.70ms | GE 预编译静态图 Host 提交低但不做动态关系规划；动态场景 relation Host 规划并行占优 | `reports/ge_baseline_validation.md`、`scripts/ge_moe_baseline.py` |

## 2. Host 侧关键数字（真机）

- 111 关系真实 MoE：Host plan 串行 2.502ms → 并行 0.382ms（**6.55×**）；
- 1M 长序列 2048 关系 Host 隔离：Host span 93.94ms → **8.08ms（11.6×）**，
  同 exact-packed device wait 均为 125.6ms；
- 1M 异步流水 8192 关系：Host span 1499.4ms → **121.4ms（12.35×）**，吞吐 2.58M→7.93M tok/s；
- 多塔 1M 异步流水：Host span 1123.5ms → **84.6ms（13.3×）**，吞吐 3.35M→7.96M tok/s。

## 3. 已标记边界与待办

- 同构 dense decode：不作为关系编排优势场景（回退 batching/cost model）；
- 约束 beam：已完成真实模型 NPU 推理验证，尚未接入 C++ 关系规划层/异步流水对比；
- GE 基线：`MatMulV3` 无法编译，已用 `MatMulV2`(FP32) 打通；
  后续如需纯 Host 对比，应改用 GE 异步提交/单独度量 GE Host 图规划与提交开销。
