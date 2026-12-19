# 真实推荐模型真机验证：OpenOneRec/OneRec-1.7B

验证时间：2026-12-18
硬件：真实 NPU，SOC `Ascend910_9362`，CANN 9.2.0

## 1. 模型与任务

- 模型：**OpenOneRec/OneRec-1.7B**（真实开源生成式推荐基础模型，Qwen3 架构，1.77B 参数，bf16）
- 来源：ModelScope，下载到 NPU 容器 `/mnt/workspace/models/OpenOneRec--OneRec-1.7B`（模型文件 4.26 GB）
- 真机加载耗时：约 **2.06 s**
- 推荐输入：使用模型自带的 Itemic SID token 构造用户观看序列
  `<|sid_begin|><s_a_340><s_b_6566><s_c_5603><|sid_end|>`，按模型 chat template
  （`enable_thinking=False`）构造推荐 prompt
- 生成：greedy 生成 16 个 token（可输出合法的 SID 序列）
- 脚本：`scripts/onerec_rec_benchmark_npu.py`
- 数据：`data/onerec_rec_benchmark_16tok.json`

示例输出 SID：
`<|sid_begin|><s_a_340><s_b_6566><s_c_5603><|sid_end|>...`

## 2. 单请求与等长 batching

| 模式 | batch/请求数 | 生成 tokens | wall (s) | 吞吐 (tok/s) |
|---|---:|---:|---:|---:|
| 单请求 | 1 | 16 | 0.648 | 24.7 |
| 等长 batching | 2 | 32 | 0.632 | 50.6 |
| 等长 batching | 4 | 64 | 0.653 | 98.0 |
| 等长 batching | 8 | 128 | 0.649 | 197.2 |

B=1 到 B=8 的 wall time 基本不变（约 0.65s），吞吐近线性到 **7.98×**，说明 OneRec 单请求推理同样是
Host 下发瓶颈、device 有大量余量。

## 3. 变长用户历史：单进程 padded batching vs 关系并行 worker

8 条请求，用户历史 item 数 `[1,2,4,8,16,32,64,128]`，对应输入长度
`[41,46,56,76,116,196,356,676]` tokens（有效 1563 tokens；按最大长度 padding 后 5408 tokens，
padding 倍数 **3.46×**），每请求生成 16 tokens（总 128 tokens）：

| 模式 | wall (s) | 吞吐 (tok/s) | 相对单进程 batching | 备注 |
|---|---:|---:|---:|---|
| 单进程 padded batching | **0.962** | **133.1** | 1.00× | 8 条请求一次 padded batch |
| 关系 worker W=1 | 5.531 | 23.1 | 0.17× | 单进程逐请求串行 |
| 关系 worker W=2 | 3.074 | 41.6 | 0.31× | 2 进程，各 4 请求 |
| 关系 worker W=4 | 1.780 | 71.9 | 0.54× | 4 进程，各 2 请求 |
| 关系 worker W=8 | 1.318 | 97.1 | 0.73× | 8 进程，各 1 请求；启动约 22.8s |

结果：在真实 OneRec-1.7B 上，即使变长历史造成 **3.46× padding 浪费**，单进程 padded batching
（133.1 tok/s）仍比 W=8 关系并行 worker（97.1 tok/s）快 **1.37×**；等长 B=8 batching 更达到
197.2 tok/s。原因是：
- OneRec 单步 Host 下发开销占主导，batching 把同一份 Host 下发摊到多个请求上；
- 关系多进程方案每个进程持有一份 4.26GB 模型副本（W=8 约 34GB HBM），且 8 进程同时下发造成
  Host/CPU/device 竞争，单请求延迟从 0.65s 升到约 1.3s，规模扩展只有约 4.2× 而非 8×；
- padded prefill 的额外计算（padding 3.46×）只增加了约 0.31s，尚不足以抵消 batching 节省的 Host 开销。

## 4. 说明与边界

- 本次是真实模型端到端推理（真实权重、真实 SID prompt、真实 NPU 执行生成）；关系并行仍用
  多进程 Python worker 实现（每进程独立 ACL context/stream），尚未替换为单进程内 kge-lang
  C++ 无 GIL 线程池共享权重方案。
- 尝试更极端历史长度（item 数到 1024，batch padded 行约 41k tokens）时发生 NPU OOM
  （logits/attention 瞬态内存超 64GB），未计入结果；更长历史需要分块 prefill 或更小 batch。
- 如果要验证关系级编排在真实推荐模型上的极限收益，需要进一步把 Host 编排下沉到
  kge-lang C++ 层（避免每进程模型副本和 Python GIL/调度开销），并比较 bucketing/prefill-chunk 基线。
