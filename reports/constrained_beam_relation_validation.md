# 约束 Beam 接入关系规划层 + 异步流水真机验证

验证时间：2026-12-19，真机 NPU `Ascend910_9362`，CANN 9.2.0

## 实现
- 真实 OneRec-1.7B tokenizer SID token（8192×3）构建 a→b→c 真实 Trie（9280 条边）；
- 256 条 beam 分支关系（depth 0/1/2 混合），隐藏状态与 lm_head 权重取真实 OneRec 权重（H=2048，V=176384）；
- C++ 关系规划层（`cpp/qwen_host_orch/kge_beam_runner.cpp`）：
  - 每条关系遍历 Trie 前缀，生成合法子 token 列表与 vocab 约束 mask，计算校验/规划结果；
  - relation 模式并行规划（16 线程）；bucketed_batched 模式串行规划作为 batching 基线；
- 聚合执行层：单次 ACLNN MatMul 对全部 256 分支计算 logits（bbox 16-bit），双缓冲输出；
- 异步流水：4 个 batch 连续提交，Host 规划与 device 执行重叠，最后统一 sync；
- 输出校验：前 4 分支全 vocab logits 与 torch_npu 参考对比 `max_abs_err=0`，bad=0。

## 真机结果（4 iters，256 分支，ms）

| 模式 | Host plan 总 | Host launch 总 | Host span | 末次 device wait | 总 e2e |
|---|---:|---:|---:|---:|---:|
| **relation（并行规划+聚合）** | **53.09** | 0.53 | **53.63** | 5.07 | **58.70** |
| bucketed_batched（串行规划） | 789.89 | 0.50 | 790.39 | 4.13 | 794.52 |

结论：约束 Beam 已接入关系规划层与异步流水；Host span 790.39→53.63ms（**14.7×**），
端到端 794.52→58.70ms（**13.5×**），真实 NPU logits 校验 `max_abs_err=0`。

数据：`data/onerec_beam_relation_validation/`；负载脚本：`scripts/prepare_onerec_beam_workload.py`。
