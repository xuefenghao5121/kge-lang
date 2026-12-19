# 1M 长序列 MoE 组件 Host 规划验证

验证时间：2026-12-18
硬件：真实 NPU `Ascend910_9362`，CANN 9.2.0（40 核 CPU、229GB 内存）

## 1. 负载构造（真实 1M 长序列规模）

脚本：`scripts/prepare_qwen_moe_long_workload.py`
数据：`/mnt/workspace/models/qwen_moe_long_workload/`（输入/参考各 3GB）

- 序列长度：**1,048,576 tokens**（1M 长序列，单客户端请求）
- 路由：真实 Qwen2.5 layer0 隐藏状态与 router 权重；按真实路由模式扩展到 1M，
  expert token 数 `[56320, 411648, 347136, 233472]`，capacity=411648，padding waste=1.57×
- 关系粒度：按 2048-token chunk 切分，关系 = `(chunk, expert)`，共 **2048 条关系**
- 每条关系带真实规模 DSA/TopK 描述符：`topk=2048`、`kv_len=1,048,576`（1M）、
  `block_shift=6`、20 AICore；共 4.2M int32 描述符
- Host 规划层实际执行：描述符合法性校验、block 统计、20 核贪心负载均衡 Tiling、
  MemPlan（gather/tile/scatter/workspace 对齐与偏移）
- 执行层：真实 MoE 专家 MLP（4 experts × gate/up/SiLU*up/down = 20 个 ACLNN op，
  处理全部 1M tokens），3GB H2D、输出校验（每 expert 采样 1024 行，全量 `max_abs_err=0`，
  各模式 checksum 一致）

## 2. 真机结果（repeat=2，毫秒）

| 模式 | plan (ms) | plan 串行 (ms) | plan 并行 (ms) | exec (ms) | e2e (ms) | 有效吞吐 | padding waste |
|---|---:|---:|---:|---:|---:|---:|---:|
| `relation` 关系编排 W=8 | 12.56 | 93.89 | 12.56 | 739.6 | **752.2** | 1.394M tok/s | 1.00× |
| `relation` 关系编排 W=16 | **8.03** | 94.24 | 8.03 | 738.5 | **746.5** | **1.405M tok/s** | 1.00× |
| `relation` 关系编排 W=32 | 7.94 | 93.84 | 7.94 | 759.6 | 767.5 | 1.366M tok/s | 1.00× |
| `grouped_packed`（串行 Host 规划） | 93.82 | 93.82 | — | 747.5 | 841.3 | 1.246M tok/s | 1.00× |
| `bucketed_padded`（串行 Host 规划） | 93.87 | 93.87 | — | 1199.0 | 1292.9 | 0.811M tok/s | 1.57× |

说明：`relation` 模式的 `plan_ser` 为同一次串行规划对照测量（不调度）；实际调度使用并行规划。

## 3. 结论

1. **规划工作量随 1M 长序列真实放大**：2048 条关系 × 2048 TopK 描述符，
   串行 Host 规划约 **93.8ms**，已占 `grouped_packed` 端到端约 11%；
   并行关系规划 W=8/16/32 降到 **12.6/8.0/7.9ms**（并行加速约 7.5–11.8×）；
2. **关系编排端到端相对 grouped/bucketed batching 有明确提升**：
   - 相对 `grouped_packed`：746.5ms vs 841.3ms，约 **1.13×**（主要来自规划 93.8→8.0ms）；
   - 相对 `bucketed_padded`：746.5ms vs 1292.9ms，约 **1.73×**（规划并行 + 1.57× padding 规避）；
3. **执行层仍是当前 1M 规模的主要耗时（~739ms）**：包含 3GB H2D、20 个大算子下发/执行与同步；
   若后续通过算子融合/ACL graph/流式分块进一步压缩执行层，
   Host 规划（8ms vs 94ms）的相对收益占比会进一步放大；
4. 所有模式 4/4 experts 采样校验通过，`max_abs_err=0`，输出 checksum 完全一致，
   验证了 1M 长序列下真实规划负载中关系中心编排器的 Host 侧价值。

## 4. Host 侧隔离口径复测（消除 H2D 干扰）

上述 v1 的 `exec_ms` 含 3GB H2D 传输和 device 执行，会掩盖 Host 编排收益。按“验证关系中心编排
哲学只关心 Host 侧”的原则，v2 改为：
- 输入显存常驻（预拷入 device，模拟真实模型激活，不计 3GB H2D）；
- 将 Host 侧提交（20 次 ACLNN GetWorkspaceSize/Launch）与 device 同步等待分开计时；
- 对同构 exact-packed 的 `relation` 与 `grouped_packed`，device 工作量完全相同（sync_wait 相同）。

真机结果（1M tokens，2048 关系，repeat=2 中位数，ms）：

| 模式 | plan (ms) | Host launch (ms) | **Host span (ms)** | device sync wait (ms) | e2e (ms) |
|---|---:|---:|---:|---:|---:|
| `relation` W=8 | 12.50 | 0.192 | **12.70** | 125.64 | 138.33 |
| `relation` W=16 | 7.90 | 0.181 | **8.08** | 125.61 | 133.69 |
| `grouped_packed`（串行规划） | 93.77 | 0.171 | **93.94** | 125.69 | 219.63 |
| `bucketed_padded`（串行规划） | 93.99 | 0.192 | **94.18** | 197.67 | 291.85 |

Host 侧结论：
- 同构 exact-packed 下，**device sync wait 同为 ~125.6ms，Host launch 同为 ~0.18ms**；
- Host planning 从 93.77ms 降到 **7.90ms（11.9×）**，Host span 从 93.94ms 降到 **8.08ms（11.6×）**；
- e2e 差 219.63→133.69ms（85.9ms）与 Host span 节省（85.9ms）完全对应，说明
  **关系中心编排的收益就是纯 Host 侧收益，不依赖/不要求压缩后端 NPU exec 时间**；
- `bucketed_padded` 额外的 sync wait（197.7 vs 125.6ms）来自其 1.57× padding 计算，属于
  batching 策略差异，不是关系编排 Host 优化的部分。
- 后续验证应继续采用 Host span / Host 压缩比 / 固定 device 服务时间模型（或异步流水下
  Host 供数能力）作为判据；“压缩执行层”不是关系中心编排的目标，设备耗时可以固定/独立度量。

数据：`data/qwen_moe_long_validation/`（v1）、`data/qwen_moe_long_validation_v2/`（Host 隔离口径）；
负载脚本：`scripts/prepare_qwen_moe_long_workload.py`。
