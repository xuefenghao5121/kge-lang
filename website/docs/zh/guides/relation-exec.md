---
title: "Relation Exec"
description: "使用 grouped_exec/relation_exec 与 serial/parallel/auto/decision planner 运行 kge_moe_runner。"
---

# Relation Exec

`kge_moe_runner` 是主要的 MoE 真机 runner，通过 ACLNN 执行 experts MLP（`gate → up → SiLU-mul → down`），同时暴露 Host 规划、打包、缓存、预绑定与诊断能力。

## 模式与 planner

| 参数 | 取值 | 作用 |
|---|---|---|
| `--mode` | `grouped_exec`、`relation_exec` | 物理执行路径：grouped 与关系中心规划 |
| `--planner` | `serial`、`parallel`、`auto`、`decision` | Host 规划策略 |
| `--planner-threads` | 整数 | 并行规划 worker 上限 |
| `--planner-min-tokens` | 整数 | 覆盖 auto 门槛（仅 `--planner auto`） |
| `--row-limit` | 整数 | 每组提交的最大行数 |
| `--workload-dir` | 路径 | requests、route、input、权重及可选描述符目录 |
| `--experts` | 整数 | 专家数量 |
| `--repeat` | 整数 | 预热/测量重复次数 |
| `--iters` | 整数 | 每次重复的迭代次数 |
| `--tol` | 浮点 | 校验容差 |

### Serial / Parallel / Auto

`relation_exec` 构造分块关系与成员映射；`grouped_exec` 构造更简单的专家分组计划。两者共享执行与校验逻辑。并行规划只处理 Host 元数据，worker 内不调用 ACL。

`auto` 在 x86_64 小 worker 配置上使用保守内置门槛，其余配置（包括 ARM）回退 serial。请在目标机器实测后使用 `--planner-min-tokens` 标定。

### Decision planner

`--planner decision` 调用关系级决策层：关系合并、权重共享、KV 策略决策、依赖调度、覆盖/映射检查与 CostModel 选择。异构和共享权重负载优先使用该路径。

## 缓存、workspace 与预绑定

| 参数 | 行为 |
|---|---|
| `--plan-cache` | 基于 route/weight/kv 快照与配置哈希缓存计划 |
| `--plan-cache-entries` | LRU 最大条目数（默认 8） |
| `--plan-cache-bytes` | 可选元数据字节预算 |
| `--prepared` | 测量前预建计划、Host workspace 与 `MoEDeviceBinding` |
| `--invalidate-binding-at N` | 在第 N 个测量迭代模拟 guard 失效 |

`--prepared` 输出 binding 统计：

```text
binding_enabled, binding_checks, binding_hits, binding_invalidations,
binding_binds, binding_rebuilds, binding_rebuild_ms, binding_groups
```

如果 group 的 expert/rows 与绑定描述符不匹配，执行会安全回退到常规 `bind_rows + submit_expert` 路径。

## 诊断与预算

| 参数 | 行为 |
|---|---|
| `--explain` | 人类可读决策解释与每组原因 |
| `--explain-json PATH` | 输出 pass 耗时、resources、mapping、schedule、findings |
| `--reference-check off\|sampled\|full` | 独立串行参考计划比较 |
| `--decision-strategy auto\|serial\|parallel` | 覆盖 dense 策略选择 |
| `--cost-serial-ns`、`--cost-parallel-fixed-us`、`--cost-parallel-serial-fraction`、`--cost-parallel-gain-margin` | Cost model 标定 |
| `--kv-strategy auto\|shared\|tiled\|direct` | 决策负载 KV 策略 |
| `--kv-tile-relations`、`--kv-tile-rows` | Tiled KV 参数 |
| `--memory-budget-bytes N` | 元数据超预算 fail-closed |

## 示例

共享权重 MoE（4 专家合并为 1 个物理组）：

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 \
  --repeat 2 --iters 5 --reference-check full \
  --json-out /tmp/shared.json
```

1M token 长负载并行规划：

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_long_workload \
  --mode relation_exec --planner parallel --planner-threads 8 \
  --repeat 1 --iters 5 --reference-check sampled \
  --json-out /tmp/long-w8.json
```

Prepared MoE binding 与失效重建验证：

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --repeat 1 --iters 5 --prepared --invalidate-binding-at 3 \
  --json-out /tmp/binding-inv.json
```

## 如何读输出

- `plan_ms_total` 及其 `select_ms` / `decision_ms` / `group_plan_ms` 衡量 Host 规划。
- `pack_ms` 衡量 Host 打包；`host_pre_npu_ms = plan + pack`。
- `launch_ms_total`、`sync_wait_ms`、`h2d_ms`、`d2h_ms` 是设备/搬运分段，不是 Host 优化目标。
- `validation_total == validation_ok` 且 `plan_equivalent == 1` 表示配置的校验全部通过。
- `plan_cache_*` 与 `binding_*` 是独立计数器；`prepare_ms` 单独报告，不混入稳态规划时间。
