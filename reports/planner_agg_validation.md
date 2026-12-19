# 修正方案验证：关系规划层 + 聚合执行层（真机）

验证时间：2026-12-18
硬件：真实 NPU，SOC `Ascend910_9362`，CANN 9.2.0

## 1. 修正后的两级结构实现

实现：`cpp/qwen_host_orch/kge_planner_agg_runner.cpp`（build：`build_planner_agg.sh`）。

**关系规划层（并行，纯 CPU）**
- 对每条关系计算 InferShape/Tiling/打包偏移/校验信息（纯 Host 计算，不调用 ACL/CANN）；
- 支持跨权重/算子分组（`GroupData`），每个 group 有自己的 weight/shape；
- 使用持久 C++ ThreadPool（默认 8 planner threads）并行规划，同时记录串行规划耗时做对比；
- 规划阶段不做任何设备下发、不做 malloc，因此不受 CANN/ATen Host 锁影响。

**聚合执行层（单线程少 launch，预分配）**
- 按 `(op/weight)` 分组后，每组把所有关系的 token 行**无 padding 连续打包**；
- 每组设备侧输入/输出/权重/workspace/tensor 预分配；每个 batch 只做每 group 一次
  `aclnnMatmulGetWorkspaceSize + aclnnMatmul`（G 个 group 共 G 次 Launch，而非每关系一次）；
- 单 ACL stream 顺序提交、统一同步；输出按关系切片与参考值校验；
- 不再使用“每关系一个 worker/stream/独立 MemPlan 分配”的旧并行模型。

## 2. 异构多组负载验证（关系用于异构调度）

负载：真实 Qwen2.5-1.5B `gate_proj` 权重按输出列切成 3 个真实异构权重组（不同 N），
总计 48 条关系、1024 个有效 token：

| group | Q | N | 有效 tokens | padding 倍数 |
|---|---:|---:|---:|---:|
| video_tower | 24 | 4096 | 512 | 2.20× |
| ad_tower | 16 | 2816 | 256 | 1.88× |
| product_tower | 8 | 2048 | 256 | 2.72× |
| 合计 | 48 | — | 1024 | 2304 padded rows = 2.25× |

脚本：`scripts/prepare_qwen_grouped_workload.py`。

| 模式 | e2e (ms) | exec (ms) | plan 串行 (ms) | plan 并行 (ms) | 有效吞吐 (tok/s) | 校验 |
|---|---:|---:|---:|---:|---:|---|
| 修正方案 `packed`（分组打包聚合） | **0.575** | 0.349 | 0.0045 | 0.2189 | **1.78M** | 48/48 ok |
| 单进程分组 padded batching | 3.133 | 2.899 | — | — | 0.327M | 48/48 ok |

修正方案相对 padded batching：**5.45×**（无 padding、预分配缓冲与每 group 单次聚合下发）。

## 3. 单组 15 类场景复测（新方案 vs 单进程 padded batching）

稳态中位数（repeat=5，剔除首轮），全部配置校验通过（`validation_ok=total`）。

| 场景 | padding 倍数 | padded e2e (ms) | packed e2e (ms) | packed 相对 padded | plan 串行/并行 (ms) |
|---|---:|---:|---:|---:|---:|
| DSA TopK | 5.25× | 5.238 | 1.770 | **2.96×** | 0.0053 / 0.5494 |
| MoE 动态路由 | 6.44× | 6.096 | 2.245 | **2.72×** | 0.0049 / 0.2826 |
| Continuous Batching | 3.97× | 3.973 | 1.383 | **2.87×** | 0.0050 / 0.1500 |
| 投机解码/Beam | 1.81× | 2.449 | 1.520 | 1.61× | 0.0047 / 0.2933 |
| 多模态变分辨率 | 3.45× | 3.787 | 2.025 | 1.87× | 0.0047 / 0.0780 |
| RAG/Rerank | 2.00× | 7.704* | 1.474 | 5.22×* | 0.0046 / 0.2829 |
| 多 Agent/CFG | 1.97× | 2.626 | 1.445 | 1.82× | 0.0046 / 0.2245 |
| Diffusion/DiT | 1.72× | 2.059 | 1.979 | 1.04× | 0.0047 / 0.1465 |
| 推荐/多任务 | 2.06× | 2.612 | 2.210 | 1.18× | 0.0048 / 0.2941 |
| GNN/流式 ASR | 1.97× | 2.778 | 1.655 | 1.68× | 0.0046 / 0.4235 |
| 生成式推荐-用户历史 | 7.25× | 6.510 | 1.521 | **4.28×** | 0.0050 / 0.1538 |
| 生成式推荐-语义 ID beam | 1.69× | 2.646 | 1.552 | 1.71× | 0.0047 / 0.2916 |
| 生成式推荐-稀疏召回 | 4.12× | 3.983 | 1.546 | **2.58×** | 0.0048 / 0.2844 |
| 生成式推荐-多任务候选 | 2.16× | 3.007 | 2.148 | 1.40× | 0.0047 / 0.2148 |
| 生成式推荐-dense decode | 1.25× | 1.900 | 2.210 | 0.86× | 0.0043 / 0.2904 |

\* RAG padded 的稳态采样受主机抖动影响（rep1/4 有 12ms 尖峰），packed 稳定在 1.5ms 左右，
方向一致但 5.22× 绝对值偏高；dense decode 低 padding 场景 padded batching 略快（1.16×）。

关键观察：
1. **修正方案在 14/15 场景超过单进程 padded batching（1.04–4.28× 稳定区间）**，
   高异构场景（用户历史 4.28×、DSA 2.96×、MoE 2.72×、稀疏召回 2.58×）收益最大；
2. **关系异构调度验证成立**：3 个不同权重/输出维度的组共 48 条关系，planner 完成分组与打包规划，
   执行层仅发 3 次聚合 matmul，无 padding（waste 1.0），相对 padded batching 5.45×；
3. **“规划的并行取代下发的并行”验证结论**：
   - 规划层已实现无锁并行规划，但当前元数据规划量很小：串行约 4–5µs，并行约 80–550µs，
     并行规划本身反而慢于串行（线程调度开销 > 规划计算量）；规划层不是瓶颈；
   - 真正带来收益的是：**不并行下发**（每 group 单次 launch、单 stream）+ **预分配缓冲/workspace**
     + **关系分组打包无 padding**；
   - 因此后续规划层可改为“小 workload 串行、大规划 workload 再并行”的自适应策略；
4. **dense decode 同构低 padding 场景**（1.25×）：packed 2.210ms 略慢于 padded 1.900ms，
   说明执行层需要保留 padded/batching 策略，由规划层的 cost model 按 padding 代价选择
   `packed` 或 `padded/batched`；关系编排不应强制所有场景走无 padding 路径。

## 4. 结论

- 两级结构（关系规划 + 聚合执行）已在真机通过正确性和性能验证；
- 旧方案“一关系一 worker/stream/独立 MemPlan”被替换为“关系分组规划 + 分组聚合批量执行”，
  解决了旧方案的 Host 锁竞争/多次小 launch/padding 问题；
- 对异构/高 padding 场景收益显著（1.4–5.4×），对 dense 低 padding 场景保留 batching 回退；
- 规划并行化可保留为可选策略，待规划计算变重（真实 Tiling/Workspace/约束推导）再启用；
- 下一步建议：在规划层加入 cost model 自动选择 packed/padded/grouped 策略，并继续用 OneRec-1.7B
  等真实模型端到端验证。
