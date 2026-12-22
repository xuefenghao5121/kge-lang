---
title: "实测结果"
description: "Ascend910_9362 + CANN 9.2.0 上的一般用户使用 KGE-LANG 前后对比。"
---

# 基准测试结果

主表直接对比 **未使用 KGE-LANG 的一般用户实现（before）** 与 **使用 KGE-LANG runner（after）**；两端使用相同真机负载、相同数据类型、相同输出校验。

- **Before**：常规 PyTorch + torch_npu 实现（Python 路由/分发/循环下发）；
- **After**：对应 KGE-LANG runner（MoE/多塔用 `relation_exec`；KV 用 `kge_kv_runner` prepared；约束 Beam 用 `kge_beam_runner`）；
- Host = Host 提交/CPU 工作；E2E 包含双方各自的数据搬运与同步边界；
- 内部 `grouped_packed` / `bucketed_padded` 和 CANN GE 静态图不再作为主表基线，仅保留为机制消融/静态图参考。

完整协议、原始数据与复现命令见 `reports/before_after_user_baseline_validation.md` 与 `data/before_after_user_baselines/`。

## 一般用户前后对比

| 场景 | 未使用 KGE-LANG 的一般实现（before） | 使用 KGE-LANG（after） | Host 加速 | E2E 加速 | 校验 |
|---|---|---:|---:|---:|---|
| MoE 1024 tokens（4 experts，111 关系） | PyTorch eager per-expert loop：Host 0.513 ms / E2E 4.968 ms | KGE `relation_exec --planner decision --prepared`：0.396 / 5.145 ms | 1.29× | 0.97× | 1024/1024 vs 5120/5120 通过 |
| 共享权重 MoE 1024 tokens | PyTorch eager per-expert loop（共享权重）：0.513 / 4.997 ms | KGE decision（权重合并）：0.264 / 6.265 ms | 1.94× | 0.80× | 1024/1024 vs 5120/5120 通过 |
| MoE 1M tokens（2048 关系） | PyTorch eager per-expert loop：0.567 / 1891.031 ms | KGE parallel + prepared：316.129 / 2100.700 ms | 0.00× | 0.90× | 1048576/1048576 vs 2097152/2097152 通过 |
| 多塔 1M tokens（3 towers，6144 关系） | PyTorch eager per-tower loop：0.454 / 1877.449 ms | KGE parallel + prepared：317.757 / 2065.960 ms | 0.00× | 0.91× | 1048576/1048576 vs 2097152/2097152 通过 |
| 约束 Beam（256 branches，OneRec SID Trie） | PyTorch batched lm_head + Python trie traversal：0.245 / 4.815 ms | KGE beam runner：25.278 / 26.463 ms | 0.01× | 0.18× | 705536/705536 vs 705536/705536 通过 |
| KV identical，sum（512×topk 256，131072×64） | torch_npu per-relation `index_select` + `sum`：32.860 / 33.144 ms | KGE KV auto + prepared：0.608 / 1.589 ms | **54.03×** | **20.86×** | 512/512 vs 512/512 通过 |
| KV disjoint，sum | torch_npu per-relation `index_select` + `sum`：32.737 / 33.138 ms | KGE KV auto + prepared：1.234 / 2.225 ms | **26.52×** | **14.89×** | 512/512 vs 512/512 通过 |
| KV identical，max | torch_npu per-relation `index_select` + `amax`：32.660 / 33.112 ms | KGE KV auto + prepared：0.592 / 0.823 ms | **55.21×** | **40.21×** | 512/512 vs 512/512 通过 |

KGE 的 `prepare_ms` 独立于稳态指标：短 MoE 0.885ms、共享权重 MoE 1.533ms、长 MoE 214.860ms、多塔 274.476ms、KV identical sum 1.023ms、KV disjoint sum 20.335ms。

## 直接对比的结论

1. **KV 收益最大且稳定**：用 KGE 规划/共享/预绑定替换逐关系 Python `index_select + reduce` 循环后，Host 提升 26–55×，E2E 提升 15–40×。
2. **短 MoE Host 更快但 E2E 基本持平**：Host 提交快 1.3–1.9×；设备计算约 4ms 主导 E2E。共享权重合并降低了 Host 工作，但当前单组大矩阵调度 E2E 慢约 20%。
3. **大 MoE / 多塔当前 Host CPU 侧反而退化**：PyTorch 异步提交只需 0.45–0.57ms，而当前 KGE Host 路径花约 316–318ms 做 Host 行打包（`pack_ms`），E2E 慢约 9–10%。这是当前实现的真实瓶颈，不应再宣称 1M 场景 Host 全面领先。
4. **Beam 当前因 dense mask 规划退化**：PyTorch 批量 lm_head + Python 稀疏 Trie 遍历 E2E 为 4.8ms；KGE beam runner 的 `plan_one` 对每个 branch 扫描全词表构造 dense mask/checksum（Host 约 25ms），导致 E2E 慢约 5.5×。需要改成稀疏 allowed-token 规划。
5. **旧内部 grouped/bucketed 与 CANN GE 结果**保留为消融/参考，不能替代一般用户前后对比。

## 既有模型级 dense decode 基线

来自 `reports/consolidated_results.md` 的既有 OneRec-1.7B 测量：

- Python batching B8：213.5 tok/s；Python 多进程 W8：95.3 tok/s；
- C++ batching B8：310.7 tok/s；KGE 两级变长：286.9 tok/s；
- 同构 dense decode 明确回退 batching，不作为 KGE 关系编排优势场景。

## 附录：内部消融 / 静态图参考

这些数字不是主表 before/after 结果：

- 内部 grouped/bucketed C++ 后端基线用于隔离规划/打包机制（例如 111 关系 MoE 内部配置中 Host plan 串行 2.50ms → 并行 0.38ms；grouped/bucketed E2E 3.08/3.11ms vs KGE relation 0.97ms）；
- 计划缓存：1M plan 4.943→0.0006ms；KV prepared direct E2E 22.47→8.71ms；
- CANN GE 静态图参考（`reports/ge_baseline_validation.md`）：FP32 MatMulV2、输入/权重常驻、约 10.3s 加载时间不计；GE 图执行 9.253ms、Host submit 0.430ms。它是静态图 vs 动态规划参考，不是一般用户前后基线。

其余历史协议与逐场景日志见 `reports/`。
