---
title: "诊断与调优"
description: "使用 explain、reference check、内存预算与 binding 失效模拟诊断并调优计划。"
---

# 诊断与调优

KGE-LANG 默认关闭详细诊断，避免增加热路径开销；需要定位决策、验证优化或标定阈值时再显式开启。

## 决策解释

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner decision --explain \
  --repeat 1 --iters 5
```

`--explain` 输出策略、关系/分组数量、权重/KV 合并、fallback 原因、估算工作量/成本以及每组原因。

机器可读诊断：

```bash
--explain-json /tmp/explain.json
```

JSON 包含：

- `resources`：元数据字节、最大组行数、预算与 `within_budget`；
- `mapping`：forward/adjoint 行数、inverse 项数、shared/direct 计数、`verified`；
- `schedule`：workers、tasks、load imbalance、strategy reason；
- `findings`：如 `PARALLEL_SERIAL_SELECTED`、`KV_TILED_CHOSEN`、`MERGED_BY_EXECUTION_KEY` 以及 KV fallback 原因。

仅当启用 `--explain`、`--explain-json` 或设置内存预算时才开启诊断采集。

## 运行时参考计划校验

`--reference-check=off|sampled|full` 使用独立串行参考 planner 与优化/缓存计划比较：

```bash
--reference-check full
```

成功时输出 `plan_equivalent=1`、`reference_failures=0`；任意不一致会 fail-closed 并以非零退出。参考耗时单独记为 `reference_check_ms`，不计入 `plan_ms_total` / `host_span_ms`。

## 内存预算 fail-closed

```bash
--memory-budget-bytes 1000000
```

规划器统计 `ResourcePlan` 元数据字节（分组、成员、偏移、反向映射、权重/索引描述符）并拒绝超预算计划。例如默认负载元数据为 8288 bytes：1MB 通过，`--memory-budget-bytes 1` 失败退出码为 1。

## Cost model 与策略控制

Dense 规划通过 `CostModel` 选择 serial/parallel：

```bash
--decision-strategy auto|serial|parallel
--cost-serial-ns <ns>
--cost-parallel-fixed-us <us>
--cost-parallel-serial-fraction <ratio>
--cost-parallel-gain-margin <ratio>
```

已验证主机上的行为：4096 关系自动选 serial（`auto_serial_cost`）；16384/65536 关系自动选 parallel（`auto_parallel_cost`）。在目标机器上启用激进 auto 阈值前请先实测标定。

## 缓存与预绑定诊断

| 字段组 | 关注点 |
|---|---|
| `plan_cache_*` | entries、bytes、hits、misses、invalidations、evictions、oversized |
| `prepared_mode`, `prepare_ms` | 移出测量循环的准备成本 |
| `binding_checks/hits/invalidations/binds/rebuilds/rebuild_ms` | guard 行为与显式重建成本 |
| `binding_groups` | 预绑定计划分组数 |
| `reference_check` | `off`/`sampled`/`full` 与 `plan_equivalent` |

MoE 使用 `--invalidate-binding-at N`、KV runner 使用同名参数模拟 guard 失效：runner 必须重建/重新绑定、递增失效与重建计数，同时保持校验/checksum 不变。

## 常见现象与处理

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `auto` 总是回退 serial | 主机未标定、负载过小或 ARM 默认 | 在目标机标定 `--planner-min-tokens` / cost 参数 |
| binding 每次都重建 | snapshot/指针/shape/config 每次变化 | 检查 workload 重载路径或缓存 key 输入 |
| KV 回退 direct | 低重叠、非结合 reducer 或预算超限 | 查看 `kv_strategy_reason`；调整 tile 或预算后尝试 shared/tiled |
| 校验失败 | 内核/计划不一致或 reducer 不支持 | 运行 `--reference-check full`，检查 `mapping.verified` 与日志 |
| 元数据预算被拒 | 分组/行数超过配置上限 | 提高预算或降低 `--row-limit`/关系数量 |

## 复现验证材料

完整报告位于仓库：

- `reports/consolidated_results.md`
- `reports/relation_decision_validation.md`
- `reports/relation_execution_npu_validation.md`
- `reports/final_supplement_validation.md`
- `reports/en/`（部分英文报告）

每份报告记录硬件、命令、指标、正确性校验与已知边界。
