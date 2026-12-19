# 真实 NPU 端到端 Qwen2.5-1.5B-Instruct 验证

验证时间：2026-12-18
设备：真实 NPU（via `remote_tool.sh`），SOC `Ascend910_9362`，`torch_npu` 可见 2 个 device。

## 1. 环境与模型

- 模型：`Qwen/Qwen2.5-1.5B-Instruct`（bf16，`model.safetensors` 3.09 GB）
- 模型来源：ModelScope，下载到 NPU 容器 `/mnt/workspace/models/Qwen2.5-1.5B-Instruct`
- 远程安装的 Python 依赖（`pip install --user`）：
  `transformers==4.51.3`、`accelerate==1.16.0`、`safetensors`、`einops==0.8.2`
- 运行前执行：`source /home/developer/Ascend/cann-9.2.0/set_env.sh`
- 验证脚本：`scripts/run_qwen15b_npu.py`
- 完整日志：`data/qwen15b_e2e_real_npu.log`

软件版本：`torch 2.7.1+cpu`、`torch_npu 2.7.1.post4`。

## 2. 运行方式

```bash
/usr/local/bin/remote_tool.sh -c /tmp/sync_qwen_script.conf exec --no-sync \
  -w /mnt/workspace/xuefenghao/kge-lang \
  --command 'source /home/developer/Ascend/cann-9.2.0/set_env.sh; \
             export TOKENIZERS_PARALLELISM=false; \
             python3 -u scripts/run_qwen15b_npu.py'
```

脚本流程：`AutoTokenizer` + `AutoModelForCausalLM(torch_dtype=torch.bfloat16)` 加载模型 →
`.to("npu:0")` → chat template 构造输入 → warmup 16 tokens → greedy 生成 32/128 tokens，
使用 `torch.npu.synchronize()` 计时。

## 3. 结果

模型加载耗时 **2.69 s**，NPU 显存占用约 **2945.4 MB**（bf16）。

| prompt | 输入 tokens | 生成上限 | 实际生成 tokens | 耗时 | 吞吐 |
|---|---:|---:|---:|---:|---:|
| 短问答（解释稀疏注意力） | 41 | 32 | 24（EOS 结束） | 0.723 s | 33.17 tok/s |
| 短问答（解释稀疏注意力） | 41 | 128 | 24（EOS 结束） | 0.714 s | 33.60 tok/s |
| 代码生成（快速排序） | 45 | 32 | 32 | 0.920 s | 34.77 tok/s |
| 代码生成（快速排序） | 45 | 128 | 128 | 3.866 s | 33.11 tok/s |

输出示例（短问答）：

> 稀疏注意力是一种神经网络注意力机制，通过引入稀疏权重矩阵来减少计算量和内存需求。

代码生成输出为结构完整、中文注释合理的 Python 快速排序实现（受 128 token 上限截断），
输出内容与上下文连贯，端到端推理正确。

## 4. 注意事项

- 首次加载时出现一次 `Sliding Window Attention is enabled but not implemented for sdpa` 提示；
  `config.json` 中 `use_sliding_window=false`、`sliding_window=32768`，对本次短上下文生成无影响；
  如需完全消除提示可改用 `attn_implementation="eager"`。
- `do_sample=False` 而模型 generation_config 带 `temperature/top_p/top_k`，transformers 给出
  warning，不影响 greedy 结果。
- 本次为 HF `generate` 端到端推理验证（正确性 + 吞吐），未接入 kge-lang 的关系级 Host 编排；
  后续可将 kge-lang 编排层与模型每步算子下发链路结合做进一步对比。
