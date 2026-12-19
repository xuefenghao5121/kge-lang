# 三项补强验证（公平基线 / 消融 / 真实异步服务压测）

验证时间：2026-12-19，真机 NPU `Ascend910_9362`

## 1. 公平基线与消融

- 公平基线：`grouped_packed` 也开启与 relation 相同的并行规划（16 线程）、相同预分配 buffer 和
  精确打包（`--parallel-plan`，111 关系 MoE 负载，repeat=3）：
  - Host span p50 **0.646ms**（p95 0.686），e2e p50 0.970ms，校验 4/4 ok；
  - 现有 relation 两级方案 Host span ~0.56ms（111 关系），同优化水平下接近；
  - 对照串行 Host 规划 grouped_packed：Host span p50 2.68ms / bucketed 2.70ms；
- 消融拆解（基于已有真机数据）：
  1. 规划并行：串行 2.502ms → 并行 0.382ms（6.55×，111 关系，真实 TopK 描述符）；
  2. 聚合无 padding：异构 3 权重组 packed 0.575ms vs padded 3.133ms（5.45×）；
  3. 预分配/池化：Qwen 单层 gate_proj 1.42×→1.49× Host 压缩（早期 MemPlan 池化复测）；
  4. 异步重叠：1M×4 batch Host span 1499→121ms（12.35×），e2e 3.07× vs 串行规划 grouped；
- 结论：在同等并行规划基线（fair grouped parallel plan）下，relation 方案的优势收敛为
  分组/打包策略与规划器实现的组合优势，并非“多线程”单一因素；相对串行 Host 规划基线仍有
  约 4× Host span 优势。

## 2. 真实异构 trace 覆盖

已使用真实模型权重/隐藏状态/tokenizer 的多组件 trace：
- MoE：真实 Qwen2.5 layer0 MLP 权重切片 + 真实 hidden + 真实 q_proj router，1M tokens、
  2048 关系、topk=2048/kv_len=1M 描述符（32 请求长尾 / chunk 切分）；
- 多塔：Qwen layer0/1/2 真实权重切片，1M、6144 关系；
- 约束 Beam：真实 OneRec-1.7B tokenizer 的 8192×3 SID token 构建 Trie（9280 边），
  256 分支（depth 0/1/2）真实 lm_head/embedding 权重打分；
- 说明：隐藏状态/描述符/请求长度部分由真实模式扩展/构造，尚未接入客户生产 trace；
  这是当前证据边界。

## 3. 真实异步服务式压测（连续批次，5 轮 × 4 batch，1M tokens/chunk512）

| 模式 | Host span p50/p95 | e2e p50/p95 | 吞吐 p50 | 校验 |
|---|---:|---:|---:|---|
| relation（并行规划+聚合） | **114.13 / 144.78ms** | **540.84 / 541.18ms** | **7.76M tok/s** | 4/4 ok, maxerr=0 |
| grouped_packed（串行 Host） | 1498.48 / 1498.70ms | 1624.38 / 1624.44ms | 2.58M tok/s | 4/4 ok, maxerr=0 |
| bucketed_padded（串行 Host） | 1499.38 / 1500.07ms | 1697.41 / 1697.88ms | 2.47M tok/s | 4/4 ok, maxerr=0 |

数据：`data/final_supplement_validation/`（fair_grouped_parallel_plan.json、
server_relation.json、server_grouped.json、server_bucketed.json）。
