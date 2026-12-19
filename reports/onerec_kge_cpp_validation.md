# 真实推荐模型上的 kge-lang C++ Host 编排验证（OneRec-1.7B）

验证时间：2026-12-18
硬件：真实 NPU，SOC `Ascend910_9362`，CANN 9.2.0
模型：**OpenOneRec/OneRec-1.7B**（真实生成式推荐模型，Qwen3 架构，1.77B 参数，bf16）

## 1. 实现架构

将 OneRec-1.7B 的完整前向与关系级 Host 编排下沉到 C++ 扩展
（`cpp/onerec_kge/onerec_kge.cpp`，基于 libtorch + torch_npu C++ API）：

- Python 侧只负责加载真实 OneRec 权重（一次，NPU 上）并传给 C++ `init_model`；
- C++ 实现完整 Qwen3 前向：embedding、RMSNorm、q_norm/k_norm、RoPE、GQA attention + KV cache、
  SwiGLU MLP、final norm、lm_head、greedy 生成；
- 所有 C++ 线程**只读共享同一份模型权重**，无 Python 调用、无 GIL；
- 提供两种执行路径：
  1. `generate_batch`：单进程 batching（支持变长请求按最大长度 padding 的 dense batch）；
  2. `generate_relation_parallel`：kge-lang 关系级并行，C++ 线程池 W 个 worker，每 worker
     独立 NPU stream（`getNPUStreamFromPool`），每条请求作为一条关系，独立 KV cache。
- 正确性验证：单请求 16 tokens greedy 输出与 Python HF `model.generate` **逐 token ID 完全一致**；
  关系并行输出与单进程 padded batching 输出 **逐请求完全一致**。

脚本：`scripts/test_onerec_kge_ext.py`、`scripts/onerec_kge_benchmark.py`
结果：`data/onerec_kge_cpp_benchmark.json`

## 2. 真机结果（生成 16 tokens/请求，2 次取较快，e2e wall）

### 2.1 等长 batching

| 模式 | batch | 生成 tokens | wall (s) | 吞吐 (tok/s) | Python HF 旧基线 |
|---|---:|---:|---:|---:|---:|
| C++ 单请求 | 1 | 16 | 0.407 | 39.3 | 24.7 |
| C++ batching | 2 | 32 | 0.414 | 77.3 | 50.6 |
| C++ batching | 4 | 64 | 0.414 | 154.6 | 98.0 |
| C++ batching | 8 | 128 | 0.406 | **315.6** | 197.2 |

Host 编排下沉 C++ 后，单请求/等长 batching 吞吐相对 Python HF 提升约 **1.6×**。

### 2.2 变长用户历史（items = 1,2,4,8,16,32,64,128；padding 3.46×）

| 模式 | wall (s) | 吞吐 (tok/s) | 相对 C++ padded batching |
|---|---:|---:|---:|
| C++ 单进程 padded batching | **0.586** | **218.3** | 1.00× |
| C++ 关系 worker W=1 | 3.607 | 35.5 | 0.16× |
| C++ 关系 worker W=2 | 2.081 | 61.5 | 0.28× |
| C++ 关系 worker W=4 | 2.158 | 59.3 | 0.27× |
| C++ 关系 worker W=8 | 3.895 | 32.9 | 0.15× |
| （旧 Python 多进程 W=8） | 1.318 | 97.1 | — |
| （旧 Python padded batching） | 0.962 | 133.1 | — |

关系 worker 输出全部 `match_padded_batch_tokens=true`，但性能结论很明确：

- C++ 共享权重单进程关系并行最佳只在 **W=2（61.5 tok/s）**，W=4/8 反而更差，
  单请求延迟从 ~0.44s 恶化到 W4 的 ~1.0–1.6s、W8 的 ~1.9–3.9s；
- 原因不是 GIL 或模型副本：C++ 无 GIL 且共享一份权重；而是 **torch_npu / ATen 多线程 Host
  下发路径存在严重全局竞争**（简单 16×16 matmul 线程基准也显示 W4/W8 吞吐明显劣化，
  且部分线程等待序列化）；MemPlan/workspace/张量分配与 ACL op 下发在多 stream 线程下互相阻塞；
- 因此即使把 Host 编排下沉到 C++ 并共享权重，真实 OneRec 模型上单进程 padded batching
  （218.3 tok/s）仍比最佳 C++ 关系并行（61.5 tok/s）快 **3.55×**；等长 B=8（315.6 tok/s）快 **5.13×**。
- 与旧 Python 多进程关系 worker 对比：C++ 关系线程序（W=8 32.9 tok/s）明显差于 Python 多进程
  W=8（97.1 tok/s），因为多进程隔离了 torch_npu context/allocator/锁竞争；但多进程要 8 份
  OneRec 权重（约 34GB HBM）和 22.8s 启动时间。

## 3. 结论与边界

- 已按要求将 Host 编排下沉到 kge-lang C++ 层（无 GIL、单进程共享权重、独立 NPU stream），
  并完成与单进程 batching 的真机对比；
- C++ 下沉带来绝对值提升（单请求 24.7→39.3 tok/s，等长 B8 197.2→315.6 tok/s，
  变长 padded batch 133.1→218.3 tok/s），验证了去 Python/GIL 的收益；
- 但在当前 torch_npu/ATen Host 接口上，关系级并行的极限收益仍被多线程 op 下发/分配全局锁压制，
  无法超过单进程 batching；要真正逼近“关系级并行极限”，下一步必须绕开 ATen/torch_npu
  通用分发层，直接用 ACLNN/CANN 原语 + 预分配池实现 OneRec 前向，或继续走 batching/图执行路径。
