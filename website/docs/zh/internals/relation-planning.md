---
title: "关系规划层"
description: "Host planner 如何在完全不调用设备接口的情况下生成分块、并行、可校验的执行计划。"
---

# 关系规划层

Host planner 仅使用 CPU 内存与元数据，将动态路由/描述符转换为 `ExecutionPlan`。

## 输入与输出

输入：

- 请求长度与逐 token/专家路由；
- 专家/权重组与 shape 元数据；
- 可选 TopK/KV 描述符、偏移与 Trie 约束；
- 限制参数：experts、chunk size、row limit、planner threads、minimum tokens。

输出：

```text
ExecutionPlan {
  tokens, relations,
  groups[]: {
    expert, op/weight identity,
    reads[], writes[],
    weight/group metadata
  },
  mapping, resources, stats
}
```

## 串行与并行

- **串行**：按 chunk/关系稳定线性扫描，构造专家组与成员/偏移数组。
- **并行**：按 token 区间切分给 worker；各 worker 生成局部稳定专家选择；协调线程按请求/chunk/专家顺序归并计数，分配关系 ID，切分分组，并行填写映射，并校验边界、顺序、路由与完整覆盖。

并行 worker 不调用 ACL、不分配设备内存。线程池与临时 vector 跨规划调用复用；除非显式开启计划缓存，否则不缓存上次路由或计划。

## 失败行为

- worker 异常在所有任务结束后抛出；不会下发半份计划。
- 校验失败（越界 token、重复/缺失行、错误偏移、成员覆盖、路由不一致）会在执行前抛错。
- `--row-limit` 将大的专家组切分为有界提交。

## Planner 选择

| Planner | 行为 |
|---|---|
| `serial` | 始终串行，确定性参考路径 |
| `parallel` | 强制并行，线程上限由 `--planner-threads` 控制 |
| `auto` | 保守内置门槛；未标定/ARM 主机回退 serial |
| `decision` | 关系决策层 + `ExecutionPlan` 转换 |

对于 `auto`，可在目标机器标定后使用 `--planner-min-tokens N` 覆盖内置门槛。`planner_reason` 记录 `single_worker`、`uncalibrated`、`below_threshold`、`above_threshold` 或强制策略。

## 校验与参考比较

计划内部校验：

- 所有读写索引在范围内且组大小匹配；
- token 覆盖完整且唯一；
- 专家顺序稳定、成员边界正确；
- 权重分组与 KV 反向映射（如存在）。

`--reference-check=off|sampled|full` 会额外构建独立串行参考计划，比较 groups/members/offsets/reads/writes/weights/KV inverse；不一致即 fail-closed。

## 单元测试

`cpp/qwen_host_orch/test_relation_plan.cpp` 覆盖映射、损坏计划、CPU 专家数值输出、非法路由、缺失/重复行、错误成员偏移以及跨分片/分组场景。运行方式见[快速上手](../getting-started.md)。
