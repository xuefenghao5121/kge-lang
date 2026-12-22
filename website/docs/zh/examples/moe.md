---
title: "MoE 推理"
description: "通过关系规划、聚合 ACLNN 执行与异步流水运行真实 MoE 专家 MLP 组件。"
---

# MoE 推理示例

MoE runner 执行真实专家 MLP 组件：

```text
x  ──► gate_proj ──► SiLU ──┐
     └► up_proj ─────────────┴─► 逐元素 mul ──► down_proj ──► out
```

每个专家组复用共享 device buffer，每个计划分组执行一次聚合 ACLNN 内核序列。

## 负载目录

负载目录包含路由与请求元数据，以及可选的 TopK 描述符：

```text
requests.txt      # 请求长度/批次元数据
route.bin         # token → expert 路由
input.bin         # hidden states
expert_*/         # 权重矩阵（或共享权重）
ref.bin           # 可选参考输出
desc_meta.txt     # 可选 chunk/描述符元数据
```

可用脚本构造真实模型形状负载：

```bash
python3 scripts/prepare_qwen_moe_workload.py
python3 scripts/prepare_qwen_moe_long_workload.py
python3 scripts/prepare_qwen_moe_long_chunk512.py
python3 scripts/prepare_shared_weight_workload.py
```

## 一般用户前后对比

`scripts/bench_before_after_npu.py` 在相同负载上用普通 PyTorch/torch_npu per-expert 循环与 KGE-LANG 对比（相同 BF16 算子与全量校验）：

| 场景 | 一般用户 before（Host / E2E） | KGE-LANG after（Host / E2E） | E2E 加速 |
|---|---|---:|---:|
| MoE 1024 tokens（111 关系） | 0.513 / 4.968 ms | 0.396 / 5.145 ms | 0.97× |
| 共享权重 MoE 1024 tokens | 0.513 / 4.997 ms | 0.264 / 6.265 ms | 0.80× |
| MoE 1M tokens（2048 关系） | 0.567 / 1891.031 ms | 316.129 / 2100.700 ms | 0.90× |

当前结论：短 MoE 的 Host 提交更快，但设备计算主导 E2E，整体接近持平；共享权重合并降低了 Host 工作但当前单组 E2E 较慢；大 MoE 当前受 KGE Host 行打包（`pack_ms` 约 316ms）拖累。详见[实测结果](../benchmarks/results.md)与 `reports/before_after_user_baseline_validation.md`。

## 计划缓存与预绑定

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --plan-cache --prepared --reference-check full \
  --repeat 1 --iters 10 --json-out /tmp/prepared.json
```

1M 长负载上，`--plan-cache` 将 `plan_ms_total` 从 4.943ms 降至 0.0006ms，`host_span_ms` 从 5.344ms 降至 0.409ms。`--prepared` 额外创建按组 device tensor 视图（`MoEDeviceBinding`），由 snapshot/指针/shape/config/plan 指纹保护；1024 组负载下 `host_pre_npu_ms` 降低约 12%。

## 边界

- MoE top-1 代理路由负载用于验证执行路径，不代表完整模型精度。
- 同构 dense decode 是已知 batching/静态图边界，不作为关系编排优势场景。
- `--prepared` 将准备成本移到 `prepare_ms`，应分别评估稳态与一次性成本。
