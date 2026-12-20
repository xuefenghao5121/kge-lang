# 关系驱动执行真机验证：在线 MoE 打包、执行与回填

验证日期：2026-12-20  
代码版本：`02966328818afe1b89698090425e38114b0d0561`（`main`，提交 `0296632`）  
验证范围：`cpp/qwen_host_orch/kge_moe_runner.cpp` 的 `relation_exec`、`grouped_exec` 在线执行路径及旧模式回归。稀疏 KV `proto/execution` 仍为 CPU 原型，本次未进行 NPU 移植或测试。

## 1. 结论摘要

1. **真机构建成功**：CANN 9.2.0 / Ascend910_9362 下 `build_moe.sh` 编译通过，仅有 CANN 头文件弃用警告。
2. **数值校验通过**：1024-token 短负载的 96 次测量运行均通过全量 token 校验；1M-token 长负载两种模式各通过 1,048,576 个 token 的校验。各配对运行的 checksum 一致。
3. **短负载没有稳定性能收益**：`row_limit=0` 时，relation/grouped 的 e2e p50 分别为 **1.717/1.659 ms**；`row_limit=128` 时为 **2.407/2.386 ms**。relation 的额外关系构造与覆盖检查使 plan p50 增加约 **0.033 ms**，但两组提交数、打包/传输/计算路径相同。
4. **1M 长负载仅完成单次可行性与性能采样**：relation/grouped e2e 为 **2408.700/2521.990 ms**，relation 低约 **4.5%**；单次结果受 H2D 等波动影响，不能据此认定稳定收益。
5. **旧模式回归通过**：`relation`、`grouped_packed`、`bucketed_padded` 均成功运行，4/4 专家通过默认全量有效 token 数值检查。
6. **不可直接对比历史 Host 隔离数据**：新模式的 e2e 包含在线 CPU 打包、H2D、逐组同步、D2H 和 CPU 回填；旧报告的部分数据使用显存常驻输入并单独统计 Host span。两者口径不同。

## 2. 环境

| 项目 | 配置 |
|---|---|
| 执行方式 | CPU 容器通过 `/usr/local/bin/remote_tool.sh` 唤醒并同步到配对 NPU 容器 |
| SoC | `Ascend910_9362` |
| `npu-smi` | NPU 7，Chip 0/1，单 chip 64GB HBM；进程内使用 `aclrtSetDevice(0)` |
| 架构 / 编译器 | aarch64 / g++ 13.3.0 |
| CANN | 9.2.0（`/home/developer/Ascend/cann-9.2.0`） |
| Python / NumPy（结果汇总） | Python 3.12 / NumPy 1.26.4 |
| 构建命令 | `bash cpp/qwen_host_orch/build_moe.sh` |

## 3. 负载与口径

沿用 NPU 容器中已有的真实 Qwen2.5 layer-0 MLP 权重、隐藏状态及代理 top-1 路由负载。每个 token 只路由到一个专家，专家计算为 gate/up MatMul、SiLU、Mul、down MatMul，共 5 个 ACLNN 算子。

| 负载 | tokens | 请求 / chunk | experts / K / NE | 专家 token 数 | 关系数 |
|---|---:|---|---|---|---:|
| `qwen_moe_workload` | 1,024 | 32 个请求；`desc_meta.txt` 无第 5 项，chunk 使用默认值 `2^30` | 4 / 1536 / 2240 | 55、402、339、228 | 111 |
| `qwen_moe_long_workload` | 1,048,576 | 1 个请求；chunk=2048 | 4 / 1536 / 2240 | 56,320、411,648、347,136、233,472 | 2048 |

- `relation_exec`：按 request、chunk、expert 在线构造关系，再按专家和 `row_limit` 拆批。
- `grouped_exec`：直接按专家收集原始 token，使用相同的行上限和执行路径，不构造关系成员。
- 两种模式均从原始 `input.bin` 开始，执行 CPU 打包、同步 H2D、ACLNN 提交、Stream 同步、D2H、CPU 回填，最后按原 token 顺序独立对照 `ref.bin`。
- `e2e_ms` 从本轮规划开始到全部 token 回填结束，**不包含**结果参考比较；预热、模型/权重加载及进程启动不计入。
- `plan_ms_total` 包含关系/分组构造和映射检查；`sync_wait_ms` 为 `aclrtSynchronizeStream` 墙钟时间；`throughput` 按本轮实际 gather 的有效 token 数计算。
- 数值容限使用默认 `0.05`（BF16 输出）。`validation_total/ok` 在新在线模式中按 token 计数。

## 4. 1024-token 短负载性能

### 4.1 总体结果

每种 `row_limit`、每种模式均运行 24 个独立进程；每进程预热 1 次后测量 1 次。每轮随机交换两种模式顺序，共 **96 次测量运行**。p50/p95 使用 NumPy 线性分位数。

| row_limit | 模式 | 提交组数 | e2e p50 (ms) | e2e p95 (ms) | e2e mean (ms) | plan p50 (ms) | 吞吐 p50 (tok/s) | 最大绝对误差 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | relation_exec | 4 | **1.7165** | 1.7901 | 1.7173 | 0.0446 | 596,555 | 0.00195312 |
| 0 | grouped_exec | 4 | **1.6594** | 1.7994 | 1.6847 | 0.0125 | 617,102 | 0.00195312 |
| 128 | relation_exec | 10 | **2.4072** | 2.4389 | 2.4063 | 0.0461 | 425,385 | 0.00390625 |
| 128 | grouped_exec | 10 | **2.3858** | 2.4534 | 2.3911 | 0.0130 | 429,216 | 0.00390625 |

`row_limit=128` 时，四个专家的批次数分别为 1、4、3、2，总提交数由 4 增至 10；两种模式的提交数和最大组大小一致。拆批使 e2e p50 增加约 0.7 ms，主要来自更多 H2D、launch 和同步，而不是关系元数据。

### 4.2 配对比较

对每个 rep 计算 `grouped_e2e / relation_e2e`：

| row_limit | 比值 p50 | 比值 mean | 最小值 | 最大值 | 解释 |
|---:|---:|---:|---:|---:|---|
| 0 | 0.9761 | 0.9816 | 0.9168 | 1.0912 | 配对中位比值表示 relation 约长 2.4%；波动区间覆盖正负约 9%，无稳定优势 |
| 128 | 0.9896 | 0.9938 | 0.9684 | 1.0247 | relation 约长 1.0%，差异很小 |

从 e2e p50 的绝对值看，relation 在两种行上限下分别增加约 **0.057 ms / 0.021 ms**；从均值看分别增加约 **1.9% / 0.6%**。这些差异小于部分传输和运行间波动。

### 4.3 阶段耗时中位数（ms）

| row_limit | 模式 | plan | pack | H2D | launch | sync wait | D2H | scatter |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | relation | 0.0446 | 0.3025 | 0.2592 | 0.1670 | 0.4803 | 0.2660 | 0.1165 |
| 0 | grouped | 0.0125 | 0.2971 | 0.2567 | 0.1654 | 0.4791 | 0.2680 | 0.1172 |
| 128 | relation | 0.0461 | 0.3073 | 0.3352 | 0.3900 | 0.7578 | 0.3373 | 0.1284 |
| 128 | grouped | 0.0130 | 0.3079 | 0.3422 | 0.3934 | 0.7485 | 0.3449 | 0.1278 |

relation 的可测量增量主要是规划与成员覆盖检查；pack、H2D、launch、sync、D2H、scatter 与 grouped 基本相同。该结果符合两种模式生成等价物理批次的设计。

### 4.4 数值结果

- 每种配置、每种模式的 24 次运行均为 `validation_ok=validation_total=1024`。
- 每个配置/模式累计校验 24,576 个 token；四项合计 98,304 个 token 输出。
- 同一轮 relation/grouped 的 checksum 完全一致。
- 所有输出均为有限值，最大绝对误差远低于容限 0.05。

## 5. 1M-token 长负载

长负载每种模式运行 1 次，`row_limit=0`，预热 1 次、测量 1 次。该测试用于验证 2048 关系、百万 token 映射、较大缓冲区及全量回填，不用于形成稳定 p50/p95。

| 模式 | 关系数 | 提交组数 | e2e (ms) | plan (ms) | pack (ms) | H2D (ms) | sync wait (ms) | D2H (ms) | scatter (ms) | 吞吐 (tok/s) | 校验 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| relation_exec | 2048 | 4 | **2408.700** | 9.937 | 527.833 | 721.404 | 126.159 | 717.695 | 173.794 | 435,328 | 1,048,576 / 1,048,576 |
| grouped_exec | 0 | 4 | **2521.990** | 7.758 | 535.899 | 842.206 | 126.216 | 707.720 | 170.033 | 415,774 | 1,048,576 / 1,048,576 |

两种模式的最大绝对误差均为 **0**，checksum 均为 `1896061428968061850`。单次 e2e 相差 113.29 ms，而 H2D 单项相差 120.80 ms；因此约 4.5% 的 e2e 差异不能直接归因于关系规划，需要更多重复采样和传输稳定性分析。

本次 `peak_row_bytes` 为 2,529,165,312 B（约 2.36 GiB），仅统计同时存活的 packed/result 行缓冲，不包含最终输出、关系元数据、权重、Device workspace 和其他设备缓冲区。

## 6. 旧模式回归

使用同一 1024-token workload，各运行 1 次 `--repeat 1 --iters 1`。旧校验器的计数单位是专家；未指定 `--validate-rows` 时，每个专家会检查其全部有效 token，因此 `4/4` 表示 4 个专家均通过全量有效行检查。

| 模式 | plan total (ms) | launch total (ms) | host span (ms) | sync wait (ms) | e2e (ms) | 校验 | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|---|---:|
| relation | 0.5983 | 0.1539 | 0.7523 | 0.3789 | 1.1317 | 4/4 专家 | 0.00195312 |
| grouped_packed | 2.5062 | 0.1454 | 2.6516 | 0.3858 | 3.0379 | 4/4 专家 | 0.00195312 |
| bucketed_padded | 2.4789 | 0.1352 | 2.6141 | 0.2807 | 2.8952 | 4/4 专家 | 0.00195312 |

`relation` 与 `grouped_packed` 的 checksum 相同；`bucketed_padded` 因包含 padding 计算/布局，checksum 不同是预期现象。以上为单次冒烟回归，不作为旧模式之间的稳定性能结论。

## 7. 限制与后续建议

1. 短负载只有 1024 token，规划开销和传输波动处于同一数量级；当前结果只能说明“等价物理批次下无明显收益”，不能外推到 1M 或更多请求场景。
2. 在线路径逐组同步并复用专家缓冲区，未实现异步 H2D/计算/D2H 流水；不能用本次 e2e 评估历史异步流水的收益。
3. 长负载应至少进行 20–30 次随机配对重复，并分别报告 H2D、D2H、pack、scatter 和 device sync 的分布，再判断约 4.5% 的差异是否可重复。
4. 若目标是评估纯 Host 规划优势，应继续沿用输入/输出显存常驻、隔离 Host span 的旧基准；若目标是评估端到端在线执行，则应统一采用本次包含数据搬运和回填的口径。
5. 本次使用代理 top-1 路由和单层 MLP 组件，不代表完整 Qwen 或 MoE 模型的端到端精度与性能。

## 8. 复现

在 NPU 容器中：

```bash
cd /mnt/workspace/xuefenghao/kge-lang
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh

./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --row-limit 0 \
  --repeat 1 --iters 1 --json-out /tmp/relation_exec.json

./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode grouped_exec --row-limit 0 \
  --repeat 1 --iters 1 --json-out /tmp/grouped_exec.json
```

将 `--workload-dir` 改为 `/mnt/workspace/models/qwen_moe_long_workload` 可复现百万-token 单次测试；将 `--row-limit` 改为 `128` 可复现拆批路径。24 轮随机顺序配对流程与 `docs/relation_execution.md` 第 3 节一致，结果汇总使用各 JSON 中的 `e2e_ms`、`plan_ms_total`、阶段耗时和校验字段。

通过 CPU 容器的 `remote_tool.sh` 执行时，需要先把当前仓库同步到 NPU 容器；`/mnt/workspace` 在两个容器之间不是共享盘。

## 9. 原始结果

本次会话已将以下结果拉回 CPU 容器的 `/tmp/opencode/kge-npu-results/`：

- `kge-npu-bench/summary.json`：短负载汇总；
- `kge-npu-bench/records.json`：96 次测量的完整记录；
- `kge-npu-bench/<row_limit>/<mode>-<rep>.json`：单次运行 JSON；
- `kge_relation_long.json`、`kge_grouped_long.json`：长负载结果；
- `kge_relation_legacy.json`、`kge_grouped_packed_legacy.json`、`kge_bucketed_padded_legacy.json`：旧模式回归结果。

远端临时副本位于 `/tmp/kge-npu-bench/` 和 `/tmp/kge_*_long.json`、`/tmp/kge_*_legacy.json`。这些路径是临时测试产物，不随 Git 仓库发布。
