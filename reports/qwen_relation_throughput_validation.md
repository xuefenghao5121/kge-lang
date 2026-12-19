# 真实推理任务吞吐验证：Qwen2.5-1.5B 多请求关系级并行

验证时间：2026-12-18
硬件：真实 NPU，SOC `Ascend910_9362`（`npu:0`），CANN 9.2.0

## 1. 真实推理任务定义

用真实 Qwen2.5-1.5B-Instruct（bf16）做在线多请求推理：

- 固定 prompt（中文请求写 Python 快速排序），每条请求 greedy 生成 32 个新 token；
- 每个请求视为一条独立“关系”，由独立关系 worker（独立进程 + 独立 NPU context/stream）执行
  `预填充 + decode` 的完整 Host 下发与设备执行链路；
- 对比串行 1 请求（W=1）与 W=2/4/8 条关系并行（每个 worker 1 条请求）；
- 计时：所有 worker 模型加载/预热完成并在 barrier 对齐后开始，统计从并行开始到全部请求结束的
  wall time，吞吐 = 总生成 token 数 / wall time。

对应脚本：`scripts/qwen_relation_throughput_npu.py`
结果文件：`data/qwen_host_orch_validation_bf16/qwen_relation_throughput.json`

## 2. 实测吞吐

| W（并行请求/关系数） | 每 worker 耗时 (s) | 总生成 tokens | wall time (s) | 吞吐 (tok/s) | 相对 W=1 |
|---:|---|---:|---:|---:|---:|
| 1 | 0.977 | 32 | 0.977 | 32.77 | 1.00× |
| 2 | 1.032–1.053 | 64 | 1.053 | 60.76 | 1.85× |
| 4 | 1.010–1.066 | 128 | 1.066 | 120.04 | 3.66× |
| 8 | 1.052–1.122 | 256 | 1.122 | 228.17 | 6.96× |

结论：在真实 NPU + 真实 Qwen2.5-1.5B 推理任务上，关系级 Host 并行带来了可观的吞吐提升：
W=8 时从 32.8 tok/s 提升到 **228.2 tok/s（6.96×）**；单请求延迟基本不变
（每 worker 32 token 约 1.0–1.12 s），说明当前单请求推理是 Host 下发瓶颈，设备仍有较大余量。

## 3. 与 kge-lang C++ 关系级编排结果的关系

- 前面 `cpp/qwen_host_orch` 用真实 Qwen 第 0 层 `gate_proj` 权重/隐藏状态在真机上验证了
  C++ 关系级 Host 编排（InferShape→Tiling→MemPlan→Launch + ACLNN Matmul）：
  数值/checksum/整模型替换均正确；受 MemPlan 中 `aclrtMalloc`/`GetWorkspaceSize` 等锁竞争影响，
  当前真机 Host 压缩为 1.42×，对应层算子吞吐约 1.31×（512 token e2e 4.14ms→3.16ms）。
- 本次多请求实验测的是**整模型真实推理任务**下关系级 Host 并行的吞吐上限：
  由于 HF/PyTorch eager 单步 Host 下发约 28.6 ms（占 e2e 96%），把请求级关系分给多个
  worker 后吞吐近线性扩展到 8 worker。

## 3.1 传统 batching 对照（单进程共享一份模型）

脚本 `scripts/qwen_batch_throughput_npu.py`，同一 Qwen2.5-1.5B、同一 prompt、每请求 32 tokens，
单进程一次 forward 批处理 B 条请求（重复 2 次取较快值）：

| batch size B | wall time (s) | 总生成 tokens | 吞吐 (tok/s) | 相对 B=1 |
|---:|---:|---:|---:|---:|
| 1 | 0.939 | 32 | 34.07 | 1.00× |
| 2 | 0.949 | 64 | 67.42 | 1.98× |
| 4 | 0.950 | 128 | 134.80 | 3.96× |
| 8 | 0.950 | 256 | 269.57 | 7.91× |

对照关系并行多进程（W=8：228.17 tok/s，6.96×）：

- 对“同构、互相独立、shape 相同”的批量请求，**单进程 batching（269.6 tok/s）优于多进程关系并行
  （228.2 tok/s）**，且只需一份模型权重（约 2.9GB HBM），总 wall time 也更短；
- 原因是当前单步 Host 开销在 batch 内被复用（B=1..8 的转发耗时几乎都是 0.94–0.95s），
  而多进程方案每进程各自承担一份 Host 下发 + 模型副本；
- 因此 kge-lang 关系级 Host 并行的价值应聚焦在不能简单 batch 的场景（动态 shape/动态关系数、
  DSA TopK 等关系粒度异构、每关系 Host 准备量较大），或与 batching 结合；
  对于本任务，若目标是纯吞吐，优先单进程 batching。

数据：`data/qwen_host_orch_validation_bf16/qwen_batch_throughput.json`。

## 4. 口径说明与下一步

- 本次用独立进程 worker 是为了绕开 Python GIL 并提供独立 NPU stream，本质是“关系级并行”
  的多进程实现；每个进程持有自己的模型副本（bf16 约 2.9 GB），W=8 时占用约 24 GB HBM。
- 要把它变成生产级 kge-lang 方案，需要：
  1. 在单进程内用 kge-lang C++/无 GIL 线程池实现关系级 Host 编排，共享一份模型权重；
  2. 消除/池化 MemPlan 中的设备内存分配与 workspace 规划锁竞争，把单进程内关系并行
     压缩从当前 1.42× 提升到接近波次上限；
  3. 在同一进程内对比“关系级 Host 并行”和传统 batching 的吞吐与延迟，给出最终选型。
