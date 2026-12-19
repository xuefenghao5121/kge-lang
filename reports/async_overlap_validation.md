# 异步 Host-Device 重叠验证（1M 长序列 MoE，4 batch 流水）

验证时间：2026-12-18
硬件：真实 NPU `Ascend910_9362`，CANN 9.2.0（40 核 CPU）

## 1. 负载

- 1M tokens 长序列，MoE 4 experts（真实 Qwen2.5 layer0 MLP 权重切片 + 真实隐藏状态/路由）；
- chunk=512 生成 **8192 条 `(chunk, expert)` 关系**，每条关系 topk=2048、kv_len=1M 描述符；
- Host 规划层：描述符校验、block 统计、20 核负载均衡 Tiling、MemPlan；
- 执行层：4 experts × gate/up/SiLU-mul/down 共 20 个 ACLNN op，处理 1M tokens；
- 异步流水：连续提交 **4 个 1M-token batch**（双缓冲输出），Host 在 device 执行 batch i 时
  继续规划并提交 batch i+1，仅最后统一 sync；输入常驻显存；每 expert 采样校验 `max_abs_err=0`，
  checksum 一致。

脚本：`scripts/prepare_qwen_moe_long_chunk512.py`、`cpp/qwen_host_orch/kge_moe_runner.cpp`
数据：`data/qwen_moe_async_validation/`

## 2. 真机结果（4 iters，共 4M tokens，ms）

| 模式 | Host plan 总 | Host launch 总 | Host span 总 | 末次 sync wait | 总 e2e | 吞吐 | 相对 relation |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`relation`（并行规划+聚合执行）** | **120.56** | 0.80 | **121.35** | 406.81 | **528.65** | **7.93M tok/s** | 1.00× |
| `grouped_packed`（串行规划） | 1498.64 | 0.76 | 1499.41 | 125.71 | 1625.12 | 2.58M tok/s | 0.33× |
| `bucketed_padded`（串行规划） | 1508.56 | 0.78 | 1509.34 | 197.84 | 1707.18 | 2.46M tok/s | 0.31× |

## 3. 结论

1. **真实异步重叠生效**：`relation` 模式 Host span 仅 121ms，4 个 batch 的 device 执行
   （约 4×125=500ms）与 Host 规划/submit 重叠，总 e2e 528.65ms ≈ 首次 Host 规划 +
   device 流水时间；Host 被 device 隐藏；
2. **Host 侧优化直接转化为吞吐收益**：`grouped_packed` 串行规划 1498.6ms > device 500ms，
   Host 成为瓶颈、device 空闲；总时间 1625ms，是 relation 的 **3.07×**；
   `bucketed_padded` 因串行规划+1.57× padding，1707ms，是 relation 的 **3.23×**；
3. Host span 从 1499.4ms 压到 121.4ms（**12.35×**），且与后端 NPU 执行工作量无关
   （exact-packed 下 device 相同），符合关系中心编排器聚焦 Host 侧的定位；
4. 已知边界：同构 dense decode 仍标记为回退 batching 场景；多塔/约束 beam 组件与 CANN GE
   图引擎基线待继续补充（GE 自建 graph 当前受 op_proto/infer_datatype 加载问题阻塞，
   需走 OM/图编译完整路径）。
