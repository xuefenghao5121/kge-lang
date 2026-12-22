---
title: "快速上手"
description: "编译 KGE-LANG runner，并在真机 Ascend NPU 上运行共享权重 MoE 负载。"
---

# 快速上手

本指南帮助你在真机 NPU 环境从零跑通并验证一个 MoE 负载。

## 环境要求

- Ascend NPU 环境，CANN 9.2.0，已在 `Ascend910_9362`（`dav-2201`）上验证。
- Linux aarch64，`g++` 支持 C++17 与 `pthread`。
- Python 3 用于构造负载脚本。
- source CANN 环境后可见 `acl.h` / ACLNN 头文件与库。

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
```

::: callout warning "需要真机 NPU"
Host 规划单元测试可在 CPU 运行；实际执行使用 ACLNN 设备内核，因此 `kge_moe_runner`、`kge_kv_runner`、`kge_beam_runner` 必须在配置好 Ascend 设备与 CANN runtime 的机器上运行。
:::

## 编译 runner

```bash
# 两级结构规划/聚合原型
bash cpp/qwen_host_orch/build_planner_agg.sh

# 真实 MoE / 多塔 runner（同时构建关系 planner）
bash cpp/qwen_host_orch/build_moe.sh

# KV 设备 runner
bash cpp/qwen_host_orch/build_kv_runner.sh

# 决策基准
bash cpp/qwen_host_orch/build_decision_bench.sh
```

可选的约束 Beam runner：

```bash
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/qwen_host_orch/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 \
  -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase \
  -o cpp/qwen_host_orch/kge_beam_runner
```

## 运行 CPU 单元测试

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan

g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_decision.cpp -o /tmp/kge-test-decision
/tmp/kge-test-decision
```

预期输出包含 `PASS: mapping, corruption, CPU expert outputs` 和 `PASS: relation merge, weight sharing, kv union, scheduling, coverage, parallel, plan cache`。

## 运行真实共享权重 MoE 负载

构造共享权重负载，并比较 grouped 与 decision planner：

```bash
python3 scripts/prepare_shared_weight_workload.py

./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 \
  --repeat 2 --iters 5 --explain --json-out /tmp/shared.json
```

JSON 中常用字段：

| 字段 | 含义 |
|---|---|
| `plan_ms_total`, `select_ms`, `decision_ms`, `group_plan_ms` | Host 规划分段 |
| `pack_ms`, `host_pre_npu_ms` | Host 打包与总 Host pre-NPU 窗口 |
| `h2d_ms`, `launch_ms_total`, `sync_wait_ms`, `d2h_ms`, `e2e_ms` | 设备与搬运分段 |
| `group_submissions`, `gather_rows` | 物理分组数与搬运行数 |
| `validation_total`, `validation_ok`, `checksum` | 全量 token 校验结果 |
| `plan_equivalent` | 运行时参考计划比较结果（`--reference-check`） |

## 开启缓存与预绑定

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --repeat 1 --iters 10 --reference-check full \
  --plan-cache --prepared --json-out /tmp/moe-prepared.json
```

`--prepared` 会在测量循环前构建计划、Host `ExecutionWorkspace` 与 `MoEDeviceBinding`。可关注 `prepare_ms`、`binding_checks`、`binding_hits`、`binding_groups`、`binding_rebuilds`。

## 本地预览本站

站点源码位于 `website/`，基于 docmd：

```bash
cd website
npm install
npm run dev      # 本地开发预览
npm run build    # 产物输出到 website/site/
npm run validate # 检查链接与元数据
```

docmd 需要 Node.js 20+。生产构建是纯静态目录，可部署到 GitHub Pages 或其他静态服务。

## 下一步

- [核心概念](concepts.md)：理解整体模型。
- [Relation Exec](guides/relation-exec.md)：planner 与缓存参数。
- [KV Runner](guides/kv-runner.md)：KV 设备执行与预绑定。
- [实测结果](benchmarks/results.md)：真机性能数据。
