# 约束 Beam 组件真机验证（OneRec-1.7B + 真实 SID Trie）

验证时间：2026-12-19，真机 NPU `Ascend910_9362`

## 实现
- 模型：真实 OpenOneRec/OneRec-1.7B（bf16）在真实 NPU 执行；
- 约束：从真实 OneRec tokenizer 提取 8192 个 `<s_a_*>`、8192 个 `<s_b_*>`、8192 个 `<s_c_*>`
  semantic-ID token，构建真实 SID 前缀 Trie（a→b→c 合法项目录）；
- Beam 搜索：beam=4，按 trie 合法子节点对每步 logits 做约束筛选，执行 3 级 SID 展开（a/b/c）；
- 结果校验：所有候选分支均满足 trie 约束（`ok=true`）。

## 真机结果
- `wall_s = 0.666 s`（含 4 beams × 3 steps 的真实 NPU 前向 + Trie 约束筛选）
- 输出示例 top-1：`<s_a_37><s_b_267><s_c_433>`（score 35.6875，合法）
- 输出示例 top-2：`<s_a_37><s_b_272><s_c_453>`（score 34.0，合法）

脚本：`scripts/onerec_constrained_beam_npu.py`；数据：`data/onerec_constrained_beam_result.json`。
说明：本组件已在真实 NPU 上完成真实模型/真实 SID Trie 约束 beam 正向推理验证；
与 C++ 关系编排异步流水对比的接入仍需后续将约束规划层下沉到 C++。
