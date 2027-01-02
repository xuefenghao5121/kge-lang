---
title: "快速上手"
description: "编译 KGE-LANG runner，并在真机 Ascend NPU 上运行共享权重 MoE 负载。"
---

# 快速上手

本指南帮助你在真机 NPU 环境从零跑通并验证一个 MoE 负载。

## 环境要求

仓库文档涉及两套不同时间、不同负载的已验证环境；引用数字或复现前先确认对应环境，不要混表：

1. **历史 Qwen MoE / KV / Beam 真机环境（本页下文 runner 走查）**：CANN 9.2.0，`Ascend910_9362`（`dav-2201`，2 chip、每 chip 20 AICore@1650MHz、64GB HBM），PyTorch/torch_npu 2.7.1，验证时间 2026-12-22。
2. **当前 OpenFold / T5 / OF-GE-Orch 环境**：CANN 9.3.0（inner `V100R001C13B066`），Ascend910；T5 严格 OF-GE-2x2 矩阵使用 `/dev/davinci12`、`/dev/davinci13`（commit `2c3032d`，2026-12-31，28/28 通过）；OF-GE-Orch 五轮使用 `/dev/davinci4`、`/dev/davinci5`（基线 commit `a4d78aee9d646b091ff0edc8c923fea952c441a8` 加 dirty worktree 快照，证据 run `orch-full-20270101T0632Z-a4d78ae`，2027-01-01，140 cells / 80 differentials / O5 PASS）。

通用要求：

- Linux aarch64，`g++` 支持 C++17 与 `pthread`；Python 3 用于负载构造与驱动脚本。
- source 对应 CANN 版本的 `set_env.sh` 后可见 `acl.h` / ACLNN 头文件与库；OpenFold GE 构图脚本还需要可 import GE 的 CANN Python 环境。

```bash
# Qwen MoE 历史走查环境
source /home/developer/Ascend/cann-9.2.0/set_env.sh
# OpenFold / T5 / OF-GE-Orch 环境
source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
```

注意：`/home/developer/Ascend/...` 与 `/mnt/workspace/models/...` 是验证机上的**机器特定路径**，不是所有用户的默认 CANN/模型路径；在自己的机器上请替换为实际的 CANN 安装目录、workload 与 fixture 路径。

::: callout warning "需要真机 NPU 的部分"
实际 ACLNN/GE 执行（`kge_moe_runner`、`kge_kv_runner`、`kge_beam_runner`，以及 `scripts/bench_ai4s_openfold_*.py` 的非 dry-run 运行）必须在配置好 Ascend 设备与 CANN runtime 的机器上运行；CPU 上可运行的 Host-only 测试见下文“运行 CPU 单元测试”。
:::

## 编译 runner

```bash
# 两级结构规划/聚合原型
bash cpp/adapters/qwen/build_planner_agg.sh

# 真实 MoE / 多塔 runner（同时构建关系 planner）
bash cpp/adapters/qwen/build_moe.sh

# KV 设备 runner
bash cpp/adapters/qwen/build_kv_runner.sh

# 决策基准
bash cpp/adapters/qwen/build_decision_bench.sh
```

可选的约束 Beam runner：

```bash
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/adapters/qwen/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 \
  -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase \
  -o cpp/adapters/qwen/kge_beam_runner
```

## 运行 CPU 单元测试（无需 NPU）

以下命令已在纯 CPU 环境核对通过。C++ 测试需要显式 `-Icpp/kge/core`（头文件不在测试目录下）：

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror -Icpp/kge/core \
  cpp/kge/core/tests/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan

g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror -Icpp/kge/core \
  cpp/kge/core/tests/test_relation_decision.cpp -o /tmp/kge-test-decision
/tmp/kge-test-decision
```

预期输出包含 `PASS: mapping, corruption, CPU expert outputs` 和 `PASS: relation merge, weight sharing, kv union, scheduling, coverage, parallel, plan cache`。

OF-GE-Orch 的 Python Host-only 永久测试同样不需要 NPU/CANN（已核对 rc=0）：

```bash
python3 scripts/test_openfold_ge_orch.py    # H1–H16：驱动/统计/NPZ 差分/manifest/嵌套计时回归
python3 scripts/test_of_ge_orch_ledger.py   # O1a L1–L5：关系账本 schema/负例/CLI 路径
```

需要 planner 二进制的集成子测试在 `/tmp/openfold_kge_planner_cli` 缺失时打印显式 SKIP；planner 编译与完整参数见 [CLI 参考](reference/cli.md) 的 “OpenFold GE 编排（OF-GE-Orch）驱动与测试” 一节。

## 运行真实共享权重 MoE 负载

构造共享权重负载，并比较 grouped 与 decision planner：

```bash
python3 scripts/prepare_shared_weight_workload.py

./cpp/adapters/qwen/kge_moe_runner \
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
./cpp/adapters/qwen/kge_moe_runner \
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
npm ci
npm run check:docs  # 源树 Markdown 链接 + zh/en 路由/导航 parity
npm run dev         # 本地开发预览
npm run build       # 产物输出到 website/site/
npm run validate    # 检查链接与元数据
npm run check:site  # 构建产物 HTML 本地链接门禁（build 后运行）
```

docmd 需要 Node.js 20+（CI 使用 Node 22）。生产构建是纯静态目录，可部署到 GitHub Pages 或其他静态服务。

## 下一步

- [核心概念](concepts.md)：理解整体模型。
- [Relation Exec](guides/relation-exec.md)：planner 与缓存参数。
- [KV Runner](guides/kv-runner.md)：KV 设备执行与预绑定。
- [实测结果](benchmarks/results.md)：真机性能数据（一般用户 before/after，CANN 9.2.0）。
- [OpenFold / AlphaFold 真实模块](scenarios/ai4s-openfold.md)：T5 严格 OF-GE-2x2（CANN 9.3.0，28/28）与历史证据。
- [OpenFold GE 编排收益实验](scenarios/openfold-ge-orchestration.md)：OF-GE-Orch 140 cells / 80 differentials / O5 PASS、三层归因与 Host 计时口径（CANN 9.3.0）。
