# 多塔组件异步 Host-Device 重叠验证（1M 长序列）

验证时间：2026-12-18，真机 NPU `Ascend910_9362`

## 负载
- 3 个真实多塔 MLP（分别取 Qwen2.5 layer0/1/2 的真实 gate/up/down 权重切片，NE=2240）；
- 1M tokens 隐藏状态，真实 q_proj 路由权重 top-1 动态塔路由；tower token 数 `[87040,473088,488448]`，padding waste 1.397×；
- chunk=512 生成 **6144 条 `(chunk, tower)` 关系**，每条关系 topk=2048、kv_len=1M 描述符；Host 规划执行描述符校验/block 统计/20 核均衡 Tiling/MemPlan；
- 执行层：3 towers × 5 ACLNN op（gate/up/SiLU-mul/down），输入常驻显存；4 个 1M-token batch 异步流水，双缓冲输出；3/3 towers 校验 `max_abs_err=0.000122`，checksum 一致。

## 结果（4 iters 共 4M tokens，ms）

| 模式 | Host span 总 | device 末次 wait | 总 e2e | 吞吐 | 相对 relation |
|---|---:|---:|---:|---:|---:|
| **relation（并行规划+聚合）** | **84.64** | 441.80 | **526.71** | **7.96M tok/s** | 1.00× |
| grouped_packed（串行规划） | 1123.51 | 126.94 | 1250.45 | 3.35M tok/s | **2.37× 慢** |
| bucketed_padded（串行规划） | 1122.73 | 172.74 | 1295.47 | 3.24M tok/s | **2.46× 慢** |

结论：多塔异构组件上同样验证了关系规划并行 + 聚合执行在真实异步流水下把 Host span 压缩 13.3×
（1123.5→84.6ms），device 执行被 Host 隐藏，吞吐相对 grouped/bucketed batching 提升 2.37–2.46×。
数据：`data/qwen_multitower_async_validation/`；负载脚本：`scripts/prepare_qwen_multitower_workload.py`。
