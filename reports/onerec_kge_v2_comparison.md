# OneRec-1.7B 复测：修正后两级方案 vs 旧关系并行 vs batching

验证时间：2026-12-18
模型：OpenOneRec/OneRec-1.7B（真实生成式推荐模型，Qwen3 架构，1.77B params，bf16）
硬件：真实 NPU `Ascend910_9362`，CANN 9.2.0
任务：Q=8 条用户历史（items=[1,2,4,8,16,32,64,128]），每条 greedy 生成 16 tokens；
prompt 有效 tokens=1563，按最长 676 padding 后=5408（padding 3.46×）。

数据：`data/onerec_kge_cpp_benchmark_v2.json`、`data/onerec_rec_benchmark_rerun.json`
脚本：`scripts/onerec_kge_benchmark_v2.py`（新 C++ 两级方案 / 旧 C++ 关系 worker / C++ batching）、
`scripts/onerec_rec_benchmark_npu.py`（Python HF 基线复测）

## 1. 变长用户历史（Q=8，共生成 128 tokens）

| 实现/方案 | wall (s) | 吞吐 (tok/s) | 相对旧 C++ 关系最佳 |
|---|---:|---:|---:|
| Python HF padded batching | 0.918 | 139.4 | — |
| Python 多进程关系 worker W=8 | 1.343 | 95.3 | — |
| C++ 旧关系 worker W=1 | 4.147 | 30.9 | — |
| C++ 旧关系 worker W=2（旧最佳） | 2.148 | 59.6 | 1.00× |
| C++ 旧关系 worker W=4 | 4.137 | 30.9 | — |
| C++ 旧关系 worker W=8 | 4.611 | 27.8 | — |
| C++ 单进程 padded batching | 0.452 | 283.4 | 4.75× |
| **C++ 修正两级方案（规划+聚合执行）** | **0.446** | **286.9** | **4.81×** |
| 其中规划层（串行 / 并行8线程） | — | 0.0067ms / 0.400ms | — |
| 其中聚合执行 | 0.4458s | — | — |

校验：旧关系各 W 与修正方案输出均与 padded batching 逐 token 一致（`match=true`）。

## 2. 等长 batching（8 条相同 8-item 请求，128 tokens）

| 实现 | wall (s) | 吞吐 (tok/s) |
|---|---:|---:|
| Python HF batching B=8 | 0.600 | 213.5 |
| C++ 单进程 batching B=8 | 0.412 | 310.7 |
| C++ 修正两级方案 B=8 | 0.428 | 299.3 |
| 其中规划层（串行 / 并行8） | 0.0026ms / 0.423ms | — |

## 3. 复测结论

1. **修正方案相对旧关系并行大幅提升**：Q=8 变长历史下
   **286.9 tok/s vs 旧 C++ 关系最佳 59.6 tok/s（4.81×）**，
   相比 Python 多进程关系 W=8（95.3 tok/s）提升 **3.01×**；
2. **修正方案与强 batching 基线持平**：286.9 vs C++ padded batching 283.4 tok/s
   （差在测量噪声/规划开销范围内），等长 B=8 为 299.3 vs 310.7 tok/s；
   说明“规划层 + 聚合批量执行”在真实生成式推荐模型上实现了
   **不牺牲吞吐、同时支持异构规划** 的目标；
3. **规划并行仍不是瓶颈**：元数据规划量很小，串行 0.003–0.007ms，
   并行 8 线程 0.40–0.42ms（线程调度开销 > 计算量）；当前可让小 plan 走串行，
   大规模关系规划再启用并行；
4. **真实推荐模型上的关系编排定位得到验证**：
   - 同构 dense decode（OneRec 主路径）：由聚合执行层走 batching/单次下发；
   - 异构/变长/多权重场景（前一轮 3-group 与 15 场景验证）：关系规划层负责分组、打包与异构调度，
     packed 聚合执行相对 padded batching 提升显著（3-group 5.45×，15 场景多数 1.0–4.3×）。
