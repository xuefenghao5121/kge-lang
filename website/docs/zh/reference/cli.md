---
title: "CLI 参考"
description: "KGE-LANG runner、planner、缓存、预绑定、诊断与校验的命令行参数。"
---

# CLI 参考

所有 runner 编译为 `cpp/qwen_host_orch/` 下的原生 C++ 二进制，运行前需 source CANN 环境：

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
```

## 构建脚本

| 脚本 | 产物 |
|---|---|
| `build_planner_agg.sh` | 两级规划/聚合原型 |
| `build_moe.sh` | `kge_moe_runner` |
| `build_kv_runner.sh` | `kge_kv_runner` |
| `build_decision_bench.sh` | 决策基准 |
| `build.sh` | Qwen 单层 runner |

## `kge_moe_runner`

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir PATH --mode relation_exec --planner decision ...
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--mode` | 必填 | `grouped_exec` 或 `relation_exec` |
| `--workload-dir` | — | 包含 requests/route/input/weights 的负载目录 |
| `--planner` | `serial` | `serial`、`parallel`、`auto`、`decision` |
| `--planner-threads` | `8` | 并行规划 worker 上限 |
| `--planner-min-tokens` | `0` | 覆盖 auto 门槛（仅 `--planner auto`） |
| `--row-limit` | `0` | 每组提交最大行数（0=不限） |
| `--physical-group-rows N` | `0` | 决策合并后的物理分组行上限（0=自动/不额外拆分） |
| `--backend auto\|aclnn\|ge` | `auto` | 后端能力选择（GE BF16 按契约 fail-closed/回退 ACLNN） |
| `--dump-plan PATH` | — | 导出 ExecutionPlan/schedule JSON 或 DOT |
| `--dump-output PATH` | — | 导出最终 ACLNN BF16 输出用于 backend differential 校验 |
| `--dump-backend-plan PATH` | — | 导出 lowered BackendPlan JSON/DOT |
| `--artifact-cache-dir DIR` | — | 持久化 backend plan 缓存目录 |
| `--backend-budget-bytes N` | `0` | metadata+artifact 超预算 fail-closed |
| `--policy-profile PATH` | — | 加载 Host policy profile 默认值（`key=value`）；CLI 参数覆盖 |
| `--execution-streams N` | `1` | 异步 group 的计划级 stream 数（可选多 stream） |
| `--cost-shared-group-rows N` | `256` | CostModel 对共享权重 dense 组的物理 tile 大小 |
| `--experts` | `4` | 专家数 |
| `--repeat` | `1` | 重复次数（每次含 warmup） |
| `--iters` | `5` | 每次重复的测量迭代数 |
| `--tol` | 浮点 | 校验容差 |
| `--validate-rows` | `0` | 可选行校验数量 |
| `--parallel-plan` | flag | 强制旧并行计划路径 |
| `--json-out PATH` | — | 写出结果 JSON 数组 |
| `--explain` | flag | 人类可读决策解释 |
| `--explain-json PATH` | — | 写出 typed diagnostic JSON |
| `--plan-cache` | flag | 开启 snapshot-keyed 计划缓存 |
| `--plan-cache-entries N` | `8` | LRU 条目上限 |
| `--plan-cache-bytes N` | `0` | LRU 字节预算（0=不限） |
| `--prepared` | flag | 预建计划/workspace/MoE binding |
| `--invalidate-binding-at N` | `-1` | 模拟 binding guard 失效 |
| `--reference-check MODE` | `off` | `off`、`sampled`、`full` |
| `--decision-strategy MODE` | `auto` | `auto`、`serial`、`parallel` |
| `--cost-serial-ns N` | 内置 | Cost model 标定 |
| `--cost-parallel-fixed-us N` | 内置 | Cost model 标定 |
| `--cost-parallel-serial-fraction R` | 内置 | Cost model 标定 |
| `--cost-parallel-gain-margin R` | 内置 | Cost model 标定 |
| `--kv-strategy S` | `auto` | `auto`、`shared`、`tiled`、`direct` |
| `--kv-tile-relations N` | 内置 | Tiled KV 每 tile 关系数 |
| `--kv-tile-rows N` | 内置 | Tiled KV 行上限 |
| `--memory-budget-bytes N` | `0` | fail-closed 元数据预算 |

### 主要输出字段

`plan_ms_total`、`select_ms`、`decision_ms`、`group_plan_ms`、`pack_ms`、`host_pre_npu_ms`、`host_span_ms`、`h2d_ms`、`launch_ms_total`、`sync_wait_ms`、`d2h_ms`、`e2e_ms`、`group_submissions`、`gather_rows`、`peak_row_bytes`、`validation_total`、`validation_ok`、`max_abs_err`、`checksum`、`plan_equivalent`、`plan_cache_*`、`binding_*`、`reference_check*`、`decision_*`。

## `kge_kv_runner`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--pattern` | `identical` | `identical` 或 `disjoint` |
| `--strategy` | `auto` | `auto`、`shared`、`tiled`、`direct` |
| `--op` | `sum` | `sum` 或 `max` |
| `--binding-mode` | `prepared` | `prepared` 或 `regular` |
| `--workers` | `1` | 规划 worker 数 |
| `--tile-relations` | `32` | 每 tile 关系数 |
| `--relations` | `512` | 关系数量 |
| `--topk` | `256` | 每条关系读取行数 |
| `--kv-len` | `131072` | 源 KV 行数 |
| `--width` | `64` | 特征宽度 |
| `--iters` | `3` | 测量迭代次数 |
| `--seed` | `123` | 索引种子 |
| `--invalidate-binding-at N` | `-1` | 模拟 binding 失效 |
| `--json-out PATH` | — | 写出 JSON 结果 |

## `kge_beam_runner`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--workload-dir` | 内置路径 | Beam 负载（hidden/weight/trie/branches/ref） |
| `--mode` | `relation` | 规划模式 |
| `--iters` | `4` | 测量迭代次数 |
| `--planner-threads` | `8` | worker 线程数 |
| `--repeat` | `1` | 重复次数 |
| `--json-out PATH` | — | 写出 JSON 结果 |

## Host 规划单元测试

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan

g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_decision.cpp -o /tmp/kge-test-decision
/tmp/kge-test-decision
```

## 文档站命令

在 `website/` 下（Node.js 20+）：

```bash
npm install
npm run dev       # 开发服务器
npm run build     # 静态产物 website/site/
npm run validate  # 链接/元数据校验
```
