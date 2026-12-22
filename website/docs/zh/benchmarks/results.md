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
| MoE 1024 tokens（4 experts，111 关系） | PyTorch eager per-expert loop：Host 0.517 ms / E2E 2.321 ms | KGE `relation_exec --planner decision --prepared`：0.413 / 1.232 ms | 1.25× | **1.88×** | 1024/1024 vs 5120/5120 通过 |
| 共享权重 MoE 1024 tokens | PyTorch eager per-expert loop（共享权重）：0.509 / 2.438 ms | KGE decision（权重合并 + CostModel 物理分组 256）：0.369 / 1.089 ms | 1.38× | **2.24×** | 1024/1024 vs 5120/5120 通过 |
| MoE 1M tokens（2048 关系） | PyTorch eager per-expert loop：0.550 / 1892.127 ms | KGE parallel + prepared：200.884 / 1747.485 ms | 0.00× | **1.08×** | 1048576/1048576 vs 2097152/2097152 通过 |
| 多塔 1M tokens（3 towers，6144 关系） | PyTorch eager per-tower loop：0.455 / 1888.426 ms | KGE parallel + prepared：214.579 / 1825.076 ms | 0.00× | **1.03×** | 1048576/1048576 vs 2097152/2097152 通过 |
| 约束 Beam（256 branches，OneRec SID Trie） | PyTorch batched lm_head + Python trie traversal：0.242 / 2.598 ms | KGE beam runner：0.197 / 2.665 ms | 1.23× | 0.97× | 705536/705536 vs 705536/705536 通过 |
| KV identical，sum（512×topk 256，131072×64） | torch_npu per-relation `index_select` + `sum`：33.466 / 33.581 ms | KGE KV auto + prepared：0.624 / 1.018 ms | **53.66×** | **32.99×** | 512/512 vs 512/512 通过 |
| KV disjoint，sum | torch_npu per-relation `index_select` + `sum`：35.157 / 35.259 ms | KGE KV auto + prepared：1.244 / 1.794 ms | **28.26×** | **19.66×** | 512/512 vs 512/512 通过 |
| KV identical，max | torch_npu per-relation `index_select` + `amax`：33.823 / 33.927 ms | KGE KV auto + prepared：0.608 / 0.779 ms | **55.61×** | **43.54×** | 512/512 vs 512/512 通过 |

KGE 的 `prepare_ms` 独立于稳态指标：短 MoE 0.867ms、共享权重 MoE 0.995ms、长 MoE 215.650ms、多塔 231.632ms、KV identical sum 1.047ms、KV disjoint sum 19.600ms、KV max 1.033ms。

## KGE-LANG 自身优化前后对比

来自各阶段提交保存的原始结果（不同 NPU 会话，绝对值存在波动）：

| 场景 | S0 初始 | S1 pack/Beam | S2 共享 tile | S3 异步/当前 | S0→当前 |
|---|---:|---:|---:|---:|---:|
| 短 MoE 1024 | 5.145 | 1.516 | 1.516 | 1.232 | 4.18× |
| 共享权重 MoE | 6.265 | 2.927 | 1.232 | 1.089 | 5.75× |
| MoE 1M | 2100.700 | 1760.316 | 1760.316 | 1747.485 | 1.20× |
| 多塔 1M | 2065.960 | 1722.550 | 1722.550 | 1825.076 | 1.13× |
| 约束 Beam | 26.463 | 2.665 | 2.665 | 2.665 | 9.93× |
| KV identical sum | 1.589 | 1.018 | 1.018 | 1.018 | 1.56×（会话波动） |

阶段：S0 `c3dc761`；S1 `6dc05a0` 并行 Host pack/scatter + 稀疏 Beam；S2 `420d8d7` 共享权重物理分组；S3 `3212508` 计划级异步执行。

## 最近交付特性：同 expert 多 slot 异步

| 场景 | Baseline E2E | KGE 交付前 | KGE 交付后 | vs Baseline | 交付前后 |
|---|---:|---:|---:|---:|---:|
| 短 MoE 1024 | 2.321 ms | 1.232 ms | 1.232 ms | 1.88× | 1.00× |
| 共享权重 MoE | 2.438 ms | 1.285 ms | **1.089 ms** | **2.24×** | **1.18×** |
| MoE 1M | 1892.127 ms | 1747.485 ms | 1747.485 ms | 1.08× | 1.00× |
| 多塔 1M | 1888.426 ms | 1825.076 ms | 1825.076 ms | 1.03× | 1.00× |
| 约束 Beam | 2.598 ms | 2.665 ms | 2.665 ms | 0.97× | 1.00× |
| KV identical sum | 33.581 ms | 1.018 ms | 1.018 ms | 32.99× | 1.00× |

共享权重交付前后 E2E 1.285→1.089ms（1.18×），Host 0.404→0.369ms（1.10×），full reference-check 3072/3072 通过；其他场景该特性不改变分组路径。

## 直接对比的结论

1. **KV 收益最大且稳定**：KGE 规划/共享/预绑定相对逐关系 Python 循环，Host 提升 28–56×，E2E 提升 20–44×。
2. **短 MoE E2E 已提升 1.88×**（Host 1.25×）；并行 Host pack/scatter 后，**MoE 1M E2E 提升 1.08×，多塔 1M 提升 1.03×**。Host 行打包/回填仍约 98/92ms 与 97/56ms，但已不再压过节省的编排/设备开销。
3. **共享权重 MoE 现 E2E 提升 2.24×**（Host 1.38×）：保留关系级权重共享合并，同时用 CostModel 物理分组（`shared_group_rows=256`）解耦物理 tile。
4. **Beam 已转为基本持平**（E2E 0.97×，Host 1.23×）：用稀疏 Trie allowed-token 规划替换全词表 dense mask 后，E2E 由设备主导。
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
