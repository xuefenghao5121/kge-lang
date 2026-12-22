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

## Host 规划对比

```bash
# grouped 基线路径
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode grouped_exec --planner serial --repeat 2 --iters 10 \
  --json-out /tmp/grouped.json

# 关系中心路径
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner serial --repeat 2 --iters 10 \
  --json-out /tmp/relation.json

# 并行关系规划
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner parallel --planner-threads 4 \
  --repeat 2 --iters 20 --json-out /tmp/relation-w4.json
```

真实负载结果（111 关系，1024 tokens）：

- Host plan 串行 2.50ms → 并行 0.382ms（6.55×）；
- Host span ≈0.56ms vs grouped ≈2.68ms、bucketed ≈2.70ms；
- 全量 token 校验通过，checksum 稳定。

## 共享权重专家

存在 `weight_groups.txt` 时，decision planner 会合并共享权重专家：

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 \
  --repeat 2 --iters 5 --explain
```

实测：物理组 4→1；launch 0.808–0.862→0.264–0.274ms；Host span 0.858–0.918→0.329–0.350ms（约 2.6×）。

## 1M 长序列与异步 batch

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_long_workload \
  --mode relation_exec --planner parallel --planner-threads 8 \
  --repeat 1 --iters 3 --json-out /tmp/long.json
```

Host 隔离结果（2048 关系）：

- Host span 93.94ms → 8.08ms（11.6×）；
- 同 exact-packed device wait 均约 125.6ms，确认收益来自 Host 侧。

1M×4 batch 异步服务化流水（8192 关系）：Host span 1499ms → 114–121ms，p50 吞吐 2.58M → 7.76–7.93M tok/s，校验误差为 0。完整协议见 `reports/async_overlap_validation.md`。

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
