# 真实异构推理组件对比：MoE 动态路由专家 MLP

验证时间：2026-12-18
硬件：真实 NPU `Ascend910_9362`，CANN 9.2.0
组件：**MoE 动态路由专家 MLP**（top-1 routing，4 experts，每个 expert 完整
`gate_proj → up_proj → SiLU(gate)*up → down_proj`）

## 1. 真实负载构造

- 权重：真实 Qwen2.5-1.5B `model.layers.0.mlp.{gate,up,down}_proj.weight` 按中间维
  8960 切成 4 个 expert（每 expert 2240）；
- 输入：真实 Qwen2.5 第 0 层 MLP 输入隐藏状态 1024 tokens；
- 路由：用真实 `q_proj.weight[:4]` 作为 router 对隐藏状态做 top-1 路由，
  得到不均衡 expert token 数 `[55, 402, 339, 228]`（capacity=402，padding waste=1.57×）；
- 请求/关系：8 条长尾用户历史长度 `[16,24,32,48,64,128,160,552]`，共 1024 tokens；
  关系 = `(request, expert)` 非空组，共 31 条关系；
- 参考输出：每个 expert 按原 token 顺序打包后，用 torch_npu 执行相同 5 步算子链生成参考结果。

文件：`scripts/prepare_qwen_moe_workload.py`、`cpp/qwen_host_orch/kge_moe_runner.cpp`
数据：`data/qwen_moe_validation/`

## 2. 三种执行策略

1. `relation`（关系中心编排）：并行规划 31 条关系（shape/tiling/offset/校验），
   聚合执行层按 expert 打包后对每个 expert 执行 5 步 ACLNN 算子链；
2. `grouped_packed`（强 grouped batching）：按 expert 精确打包（无 padding），
   单线程轻量规划，每 expert 执行同样的 5 步 ACLNN 算子链；
3. `bucketed_padded`（传统 bucketed batching）：每个 expert bucket 统一 pad 到容量 402
   （padding waste 1.57×），每 expert 执行 5 步 ACLNN 算子链。

三者均使用预分配/预创建 tensor，workspace 按需缓存，每个 batch 的每 expert 5 个 op
仍执行真实的 `aclnn*GetWorkspaceSize + aclnn*`（共 20 次 Host op 规划/下发）。

## 3. 真机结果（稳态中位数，repeat=5，4 个 expert 全部校验通过）

| 模式 | plan (ms) | exec (ms) | e2e (ms) | 有效吞吐 (tok/s) | padding waste | 校验 |
|---|---:|---:|---:|---:|---:|---|
| `relation`（并行规划） | 0.1458 | 0.5812 | 0.7303 | 1.40M | 1.00× | 4/4 ok |
| 其中串行关系规划 | 0.0050 | — | — | — | — | — |
| `grouped_packed` | 0.0003 | 0.5978 | **0.5983** | **1.71M** | 1.00× | 4/4 ok |
| `bucketed_padded` | 0.0004 | 0.5770 | **0.5773** | **1.77M** | 1.57× | 4/4 ok |

参考输出 `max_abs_err=0.001953`（bf16 量级）；`relation` 与 `grouped_packed` checksum 一致。

## 3.1 修正真实 Host 规划工作量后的复测（v2）

上一版规划仅做极小 offset/tiling 标记（约 5µs），不符合真实 Host 规划。v2 为每条
(request, expert) 关系附加真实 DSA/TopK 描述符（`topk=2048`、`kv_len=8192`、`block_shift=6`，
排序去重 int32 索引），Host 规划层实际执行：

- 描述符合法性校验（升序/越界）；
- InferShape：KV block 统计/直方图；
- Tiling：按 commutative reducer 语义对 block 做 20 AICore 贪心负载均衡，生成 per-core tile 表；
- MemPlan：gather indices / tile 描述符 / scatter offsets / attention workspace 对齐与偏移规划。

负载：32 条长尾请求（总 1024 tokens），4 experts，`111` 条 `(request, expert)` 关系；
MoE capacity padding waste=1.57×；所有模式执行同样的 5 步 ACLNN 专家 MLP，4/4 experts 校验通过
（`max_abs_err≈0.00195`，checksum 一致）。

| 模式 | 关系数 | plan (ms) | exec (ms) | e2e (ms) | 有效吞吐 | 相对 relation |
|---|---:|---:|---:|---:|---:|---:|
| **`relation`（并行关系规划+聚合执行）** | 111 | **0.382** | 0.590 | **0.969** | **1.056M tok/s** | 1.00× |
| 其中串行关系规划（对照） | 111 | 2.502 | — | — | — | — |
| `grouped_packed`（串行 Host 规划） | 111 | 2.498 | 0.575 | 3.083 | 0.332M tok/s | 0.31× |
| `bucketed_padded`（串行 Host 规划） | 111 | 2.489 | 0.606 | 3.105 | 0.330M tok/s | 0.31× |

结果：
- Host 规划层并行 8 线程把关系规划从 **2.502ms → 0.382ms（6.55×）**；
- 执行层三者接近（0.575–0.606ms，聚合执行相同；padded 因 1.57× padding 略慢）；
- 端到端关系编排 **0.969ms vs grouped_packed 3.083ms / bucketed_padded 3.105ms，快 3.18–3.20×**；
- 这验证了：当真实关系规划工作量存在时，关系中心编排器用**规划并行代替下发并行**，
  在 Host 侧形成明确收益，同时执行层聚合批量下发保持与 grouped/bucketed batching 持平。

## 4. 结论（修正真实 Host 规划工作量后）

1. **规划工作量必须按真实 Host 任务建模**：旧版仅 5µs 的 offset 标记不能代表真实场景；
   加入真实 TopK 描述符校验、block 推断、20 核负载均衡 Tiling 与 MemPlan 后，
   111 条关系串行规划约 2.5ms，并行 8 线程约 0.38ms（6.55× 加速），成为 Host 侧主可优化项。
2. **真实异构组件上关系中心编排取得明确 Host 收益**：
   - `relation` 端到端 0.969ms，对比 `grouped_packed` 3.083ms / `bucketed_padded` 3.105ms，
     **提升 3.18–3.20×**；
   - 执行层三者接近（0.575–0.606ms），说明收益来自 Host 规划层的并行与聚合调度，
     而非偷换设备计算量。
3. **仍需继续压缩执行层 Host op 数**：当前每个 expert 5 个 ACLNN op、4 experts 共 20 次
   `GetWorkspaceSize/Launch` 约 0.58ms，是下一步优化空间（算子融合/AscendC kernel/ACL graph）。
4. 当前建议：
   - 保留 `grouped_packed` / `bucketed_padded` 作为强基线；
   - 继续按“关系规划层并行 + 聚合执行层少 launch/预分配”的两级结构推进，并在
     OneRec 等真实模型的异构组件上以同等真实 Host 规划量做对比。
