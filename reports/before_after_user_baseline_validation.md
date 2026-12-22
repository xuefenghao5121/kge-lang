# 使用 KGE-LANG 前后：一般用户基线验证

验证时间：2026-12-22，真机 NPU `Ascend910_9362`，CANN 9.2.0，PyTorch/torch_npu 2.7.1。

## 1. 对比口径

主结果只比较“未使用 KGE-LANG 的一般用户实现（before）”与“使用 KGE-LANG runner（after）”：

- **before**：直接用 PyTorch + torch_npu 写出的常规实现（Python 路由/分组/循环下发）；
- **after**：对应 KGE-LANG runner（MoE/多塔用 `relation_exec --planner decision` 或 `parallel`，KV 用 `kge_kv_runner --strategy auto --binding-mode prepared`，Beam 用 `kge_beam_runner`）；
- 相同权重/输入/路由/Trie/KV/形状、相同 BF16/FP32 数据类型、相同设备；
- 双端都做全量输出校验；
- 报告 **Host dispatch**（Python/C++ 提交侧开销）和 **E2E**（包含同步与必要的数据搬运）；
- 内部 `grouped_packed` / `bucketed_padded` / CANN GE 静态图不再作为主表基线。

复现脚本：`scripts/bench_before_after_npu.py`；原始结果：`data/before_after_user_baselines/`。

## 2. 主结果

| 场景 | 未用 KGE-LANG 的一般实现（before） | 使用 KGE-LANG（after） | Host 加速 | E2E 加速 | 校验 |
|---|---|---:|---:|---:|---|
| MoE 1024 tokens（4 experts，111 关系） | PyTorch eager per-expert loop：Host 0.513 ms / E2E 4.968 ms | KGE `relation_exec --planner decision --prepared`：Host 0.396 ms / E2E 5.145 ms | 1.29× | 0.97× | 1024/1024 vs 5120/5120，通过 |
| MoE 共享权重 1024 tokens | PyTorch eager per-expert loop（共享权重）：0.513 / 4.997 ms | KGE decision（权重合并）：0.264 / 6.265 ms | 1.94× | 0.80× | 1024/1024 vs 5120/5120，通过 |
| MoE 1M tokens（2048 关系） | PyTorch eager per-expert loop：0.567 / 1891.031 ms | KGE parallel + prepared：316.129 / 2100.700 ms | 0.00× | 0.90× | 1048576/1048576 vs 2097152/2097152，通过 |
| 多塔 1M tokens（3 towers，6144 关系） | PyTorch eager per-tower loop：0.454 / 1877.449 ms | KGE parallel + prepared：317.757 / 2065.960 ms | 0.00× | 0.91× | 1048576/1048576 vs 2097152/2097152，通过 |
| 约束 Beam（256 branches，OneRec SID Trie） | PyTorch batched lm_head + Python trie traversal：0.245 / 4.815 ms | KGE beam runner：25.278 / 26.463 ms | 0.01× | 0.18× | 705536/705536 vs 705536/705536，通过 |
| KV identical，sum（512×topk 256，131072×64） | torch_npu per-relation `index_select` + `sum`：32.860 / 33.144 ms | KGE KV auto + prepared：0.608 / 1.589 ms | 54.03× | 20.86× | 512/512 vs 512/512，通过 |
| KV disjoint，sum | torch_npu per-relation `index_select` + `sum`：32.737 / 33.138 ms | KGE KV auto + prepared：1.234 / 2.225 ms | 26.52× | 14.89× | 512/512 vs 512/512，通过 |
| KV identical，max | torch_npu per-relation `index_select` + `amax`：32.660 / 33.112 ms | KGE KV auto + prepared：0.592 / 0.823 ms | 55.21× | 40.21× | 512/512 vs 512/512，通过 |

- Host 列：baseline 为 Python 提交/下发耗时（不含输入输出拷回，E2E 包含完整边界）；KGE 为 runner 输出的 Host CPU 工作（MoE/多塔为 `plan + pack + launch`，Beam 为 `plan + launch`，KV 为 `binding + launch` 稳态）。
- E2E 列：两端都包含各自的输入输出搬运/同步边界，是直接的用户可见前后对比。
- KGE 的 `prepare_ms` 单独报告，不计入稳态 Host/E2E：MoE 1024 0.885 ms、MoE shared 1.533 ms、MoE long 214.860 ms、多塔 274.476 ms、KV identical sum 1.023 ms、KV disjoint sum 20.335 ms、KV max 数据见原始 JSON。

## 3. 关键观察

1. **KV 场景收益最大且稳定**：把用户每关系 Python 循环 `index_select + reduce` 替换为 KGE 的计划/共享/预绑定执行，Host 提升 26–55×，E2E 提升 15–40×。
2. **短 MoE**：KGE 的 Host 提交侧快 1.3–1.9×，但设备计算约 4 ms 主导 E2E，两者 E2E 基本持平（0.80–0.97×）；共享权重下 KGE 合并为单组，但当前单组大矩阵调度 E2E 仍慢约 20%。
3. **MoE 1M / 多塔 1M**：PyTorch eager 的 Python 提交异步且快（0.45–0.57 ms），KGE 当前 Host CPU 侧需要做约 316–318 ms 的 Host 行打包（`pack_ms`），因此 Host 指标反而更差，E2E 慢约 9–10%。这是当前实现的真实瓶颈，不应再宣称 1M 场景 Host 全面领先。
4. **约束 Beam**：PyTorch 侧直接批量 lm_head + Python 稀疏 Trie 遍历即可（E2E 4.8 ms）；KGE beam runner 当前 `plan_one` 会为每个 branch 扫描全词表构造 dense mask/checksum（Host 约 25 ms），导致 E2E 慢约 5.5×。需要把约束规划改为稀疏 allowed-token 规划后才能体现收益。
5. **旧结果中的内部 grouped/bucketed 与 GE 对比**：仍可作为机制消融与静态图参考，但不能替代一般用户前后对比。

## 4. 已有模型级 dense decode 基线（既有测量）

`reports/consolidated_results.md` 中已记录 OneRec-1.7B dense decode：

- Python batching B8：213.5 tok/s；Python 多进程 W8：95.3 tok/s；
- C++ batching B8：310.7 tok/s；KGE 两级变长：286.9 tok/s；
- 同构 dense decode 明确回退 batching，不作为 KGE 关系编排优势场景。

## 5. 复现

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh
bash cpp/qwen_host_orch/build_kv_runner.sh
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/qwen_host_orch/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 \
  -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase -o cpp/qwen_host_orch/kge_beam_runner

python3 scripts/bench_before_after_npu.py --scenario moe --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario moe_shared --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario moe_long --warmup 1 --iters 2
python3 scripts/bench_before_after_npu.py --scenario multitower --warmup 1 --iters 2
python3 scripts/bench_before_after_npu.py --scenario beam --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv_disjoint --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv_max --warmup 2 --iters 5
```
