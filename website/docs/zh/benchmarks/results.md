---
title: "实测结果"
description: "Ascend910_9362 + CANN 9.2.0 上的 Host pre-NPU、设备与端到端实测结果。"
---

# 基准测试结果

以下数据来自仓库 `reports/` 中的真机 NPU 报告。Host 优化结果与设备/搬运时间分开报告。

## 场景总览

| # | 场景 | 基线 vs KGE-LANG | 关键结论 |
|---:|---|---|---|
| 1 | 同构 dense decode（Qwen/OneRec） | 两级方案 286.9 tok/s vs batching 283.4；等长 B8 299.3 vs 310.7 | 已知边界；回退 batching |
| 2 | OneRec-1.7B 端到端 | Python batching B8 213.5；Python 多进程 W8 95.3；C++ batching B8 310.7；两级变长 286.9 tok/s | 与强 batching 持平；较 Python W8 3.01×、Python batching 2.06× |
| 3 | 15 类动态场景（两级 packed vs padded batching） | 14/15 胜出，1.04–4.28×；dense decode 回退 batching | 异构/padding 场景收益明显 |
| 4 | 异构 3 权重组（48 关系） | packed 0.575ms vs padded 3.133ms（5.45×） | 分组 + 无 padding 有效 |
| 5 | 真实 MoE 组件（111 关系） | Host span 0.56ms vs grouped 2.68 / bucketed 2.70ms（~4.8×）；GE 静态图 Host submit 0.430ms | 关系 Host 优于 grouped/bucketed；GE 静态提交低但不做动态规划 |
| 6 | 真实 MoE 1M 长序列（2048 关系） | Host span 8.08ms vs grouped 93.94 / bucketed 94.18ms（11.6×）；device wait ~125.6ms | Host 收益独立于设备执行 |
| 7 | MoE 1M×4 异步（8192 关系） | Host span 114–121ms vs 1499/1509ms（~12.4×）；E2E 528.6 vs 1625/1707ms；p50 吞吐 7.76–7.93M vs 2.58/2.46M tok/s | 异步隐藏 Host 工作 |
| 8 | 多塔 1M×4 异步（6144 关系） | Host span 84.6ms vs 1123.5/1122.7ms（13.3×）；E2E 526.7 vs 1250.5/1295.5ms（2.37–2.46×） | 多塔同样受益 |
| 9 | 约束 Beam（OneRec SID Trie） | Host span 53.6ms vs 790.4ms（14.7×）；E2E 58.7 vs 794.5ms（13.5×）；logits max error 0 | 真实约束 Beam 真机通过 |

## 关系级决策与 Host 规划

| 场景 | 结果 |
|---|---|
| `relation_exec` 1M 长负载并行 | W1→W8 plan 6.053→2.420ms（2.50×），host_span 6.453→2.821ms；checksum 一致 |
| 共享权重 4 专家（`--planner decision`） | 组 4→1；launch 0.808–0.862→0.264–0.274ms；Host span 0.858–0.918→0.329–0.350ms（~2.6×） |
| 决策并行 sweep（修复回退后） | 4096 auto-serial 87.7µs；16384 W4 250.4µs（修复前 1.30×）；65536 W8 663.0µs（2.49×） |
| 计划缓存 1024 tokens | plan 0.084–0.104→0.0024–0.0031ms |
| 计划缓存 1M 长负载 | plan 4.943→0.0006ms；host_span 5.344→0.409ms |
| 在线 planner 缓存 1M | plan 7.112→近 0ms；host_span 7.548→0.383ms |
| 运行时参考校验 | 优化/缓存计划 `plan_equivalent=1`，不一致 fail-closed |

## KV 设备执行与预绑定

| 指标 | 结果 |
|---|---|
| KV 决策并行（512×256 相同 TiledUnion） | W1→W8 642.8→265.0µs（2.43×）；不相交回退 direct |
| KV 相同索引 shared vs direct | shared launch 3.0 vs direct 6.2ms；E2E 5.2 vs 9.0ms |
| KV prepared binding direct | E2E 22.47→8.71ms（2.58×） |
| KV prepared binding tiled | E2E 6.21→5.39ms（~15%） |
| KV prepared binding shared | E2E 5.47→5.13ms（~6%） |
| Guard 失效 | 显式重建，校验/checksum 不变 |

## MoE 预绑定

| 负载 | 模式 | binding_groups | `host_pre_npu_ms` | 校验 |
|---|---|---:|---:|---|
| 短负载（1024 tokens） | regular | 0 | 2.289 | 10240/10240，checksum 稳定 |
| 短负载（1024 tokens） | prepared | 4 | 2.183 | 同上 |
| 短负载 decision | prepared | 4 | 2.353 | 10240/10240，checksum 稳定 |
| 1M 长负载 | regular | 0 | 963.725 | 3145728/3145728，checksum 稳定 |
| 1M 长负载 | prepared | 4 | **940.706** | 同上 |
| 短负载 `--row-limit 1` | regular | 0 | 2.226 | 5120/5120，checksum 稳定 |
| 短负载 `--row-limit 1` | prepared | 1024 | **1.959** | 同上 |

## ResourcePlan 与正确性

- 默认负载元数据 8288 bytes；预算 1MB 通过，预算 1 byte fail-closed（退出码 1）。
- mapping verified=true，启用双向校验。
- 所有报告负载全量 token 校验通过。
- 单元测试（`test_relation_plan`、`test_relation_decision`）通过；已有 ASan/UBSan sweep 报告通过。

## 边界

- 结果适用于所述硬件/软件（`Ascend910_9362`，CANN 9.2.0）与负载；请在目标机器重新测量。
- Host 规划优化不代表 NPU 内核执行时间收益。
- 同构 dense decode 明确不作为关系编排优势声明。
- 完整协议、日志与逐项数据见 `reports/` 中各报告。
