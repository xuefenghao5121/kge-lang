---
title: "多塔与异步流水"
description: "运行异构多塔投影与 Host-Device 异步流水，复用 buffer 并重叠执行。"
---

# 多塔与异步流水

动态推荐与混合模型常包含多个不同 shape/权重的塔/投影，并需要跨请求批量执行。KGE-LANG 将每个塔投影视为关系，按执行 key 分组，并让 Host 规划/打包与设备执行重叠。

## 构造负载

```bash
python3 scripts/prepare_qwen_multitower_workload.py
```

负载包含多个不同 shape/权重的塔投影；runner 按塔/权重组打包行并提交聚合 launch。

## 运行多塔组件

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_multitower_workload \
  --mode relation_exec --planner parallel --planner-threads 8 \
  --repeat 1 --iters 5 --json-out /tmp/multitower.json
```

1M×4 batch 异步流水验证脚本与协议见 `reports/multitower_async_validation.md` 与 `scripts/prepare_qwen_multitower_workload.py`。

## 一般用户前后对比

真实 `Ascend910_9362`（1M tokens，3 towers）：

| 实现 | Host | E2E |
|---|---:|---:|
| PyTorch/torch_npu eager per-tower loop（一般用户） | 0.455 ms | 1888.426 ms |
| KGE-LANG parallel + prepared | 214.579 ms | 1825.076 ms |

并行 Host pack/scatter 与计划级异步提交后，KGE E2E 比一般 PyTorch 实现快 **1.03×**（pack 214ms、scatter 56ms）；旧 13.3× grouped/bucketed 对比属于内部消融，不是一般用户基线。详见[实测结果](../benchmarks/results.md)。

## 双缓冲异步模型

```text
batch 0: pack → submit → device execute ─┐
batch 1: pack → submit → device execute ─┼─ overlap
batch 2: pack → submit → device execute ─┤
batch 3: pack → submit → device execute ─┘
          │
          └─ 仅在复用 buffer 前等待对应提交完成
```

关键规则：

- 每个 buffer slot 只在上一提交同步完成后复用。
- input/result workspace 预分配并跨迭代复用。
- 关系规划 worker 仍只做 Host 元数据；ACL 提交在协调线程/stream 上进行。

## 相关报告

- `reports/multitower_async_validation.md`
- `reports/async_overlap_validation.md`
- `reports/consolidated_results.md`

## 注意事项

- 大规模异步 sweep 前，先用较小 batch 运行 `--reference-check` 验证计划等价性。
- Host 指标与设备/搬运指标需分开看；异步会隐藏 Host 开销，因此 E2E 不是唯一指标。
