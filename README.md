# kge-lang：关系中心 Host 编排（真机 NPU 实现）

面向动态异构推理（生成式推荐 / MoE / 多塔 / 约束 Beam 等）的 **Host 侧关系规划与聚合执行框架**。
优化目标是 Host 侧编排开销，不追求压缩 NPU 设备算子执行时间；同构 dense decode 明确回退 batching。

## 核心思想

1. **关系规划层**：对一批独立关系（shape、TopK/KV 描述符、Trie 约束、op/weight/group）在 CPU 上并行完成
   纯 Host 规划（合法性校验、InferShape/block 统计、Tiling、MemPlan、mask/分组/打包偏移），
   不调用设备接口/不做设备分配；
2. **聚合执行层**：按 op/weight/group 分组无 padding 打包、预分配/复用 buffer、每组一次聚合 ACLNN
   Launch，多 batch 双缓冲异步提交与 device 执行重叠；对同构 dense decode 由 cost model 回退 batching。
3. **关系级决策层**：按 `(kind, stage, op, weight/view/shape)` 合并关系、识别权重共享、对稀疏 KV 做并集/去重，
   按依赖 DAG 调度并做关系/成员覆盖校验；通过 `relation_exec --planner decision` 接入主路径。

## 一般用户前后对比（最新主表）

未使用 KGE-LANG 的一般 PyTorch/torch_npu 实现（before） vs 使用 KGE-LANG（after），相同负载/dtype/全量校验（`Ascend910_9362` + CANN 9.2.0）：

| 场景 | Before（Host / E2E ms） | After（Host / E2E ms） | E2E 加速 |
|---|---|---:|---:|
| KV identical sum（512 关系） | 33.466 / 33.581 | 0.624 / **1.018** | **32.99×** |
| KV disjoint sum | 35.157 / 35.259 | 1.244 / **1.794** | **19.66×** |
| KV identical max | 33.823 / 33.927 | 0.608 / **0.779** | **43.54×** |
| MoE 1024 tokens（111 关系） | 0.517 / 2.321 | 0.413 / 1.232 | **1.88×** |
| 共享权重 MoE 1024 tokens | 0.517 / 2.525 | 0.404 / 1.285 | **1.96×** |
| MoE 1M tokens（2048 关系） | 0.550 / 1892.127 | 200.884 / 1747.485 | **1.08×** |
| 多塔 1M tokens（3 towers） | 0.455 / 1888.426 | 214.579 / 1825.076 | **1.03×** |
| 约束 Beam（256 branches） | 0.242 / 2.598 | 0.197 / 2.665 | 0.97× |

结论：KV 收益 20–44×；并行 Host pack/scatter、计划级异步提交后短 MoE E2E 提升 1.88×、大 MoE/多塔提升 1.08×/1.03×；稀疏 Trie 规划使 Beam 基本持平（0.97×）；共享权重 MoE 经 CostModel 物理分组解耦后 E2E 提升 1.96×（Host 1.28×）。完整协议、原始数据与复现命令见 [reports/before_after_user_baseline_validation.md](reports/before_after_user_baseline_validation.md)；脚本 `scripts/bench_before_after_npu.py`，原始结果 `data/before_after_user_baselines/`。

## 内部基线/消融与历史真机验证（Ascend910_9362，CANN 9.2.0）

| 场景 | 关键 Host 侧结果 |
|---|---|
| 真实 MoE（111 关系，真实 TopK 描述符） | Host plan 2.50→0.38ms（6.55×）；Host span ~0.56ms vs grouped/bucketed ~2.68/2.70ms |
| 真实 MoE 1M 长序列（2048 关系，Host 隔离） | Host span 93.94→8.08ms（11.6×）；同 exact-packed device wait 均 125.6ms |
| MoE 1M×4 batch 异步流水（8192 关系） | Host span 1499→114ms；吞吐 2.58M→7.76M tok/s（p50）；校验 maxerr=0 |
| 多塔 1M×4 batch 异步（6144 关系） | Host span 1123→84.6ms（13.3×）；e2e 2.37× |
| 约束 Beam（真实 OneRec SID Trie，256 分支） | Host span 790→53.6ms（14.7×）；e2e 13.5×；logits maxerr=0 |
| 公平基线（并行规划 grouped_packed） | 111 关系 Host span p50 0.646ms，与 relation ~0.56ms 接近；优势来自关系规划+分组打包组合，非仅多线程 |
| CANN GE 图引擎基线（异步 Host 提交） | 0.430ms（静态预编译图，不含动态关系规划；图加载约 10.4s） |

完整汇总与边界见 [reports/consolidated_results.md](reports/consolidated_results.md) 与
[reports/final_supplement_validation.md](reports/final_supplement_validation.md)。

## 内部消融：关系级决策与 `relation_exec` Host 优化结果

| 场景 | 关键 Host 侧结果 |
|---|---|
| `relation_exec` Host 规划优化（1024 token） | `row_limit=0` plan 0.056–0.064ms vs grouped 0.050–0.056ms；`row_limit=128` plan 0.058–0.071ms vs 0.052–0.058ms |
| `relation_exec` 1M 长负载 | plan 8.293ms vs grouped 8.309ms；Host span 8.701ms vs 8.729ms |
| 共享权重 4 专家（`relation_exec --planner decision`，`row_limit=0`） | 物理组 4→1；launch 0.808–0.862→0.242–0.274ms；Host span 0.858–0.918→0.329–0.350ms（约 2.6×） |
| 共享权重 4 专家（`row_limit=512`） | 物理组 4→2；Host span 0.910–0.994→0.536–0.558ms（约 1.7×） |
| 关系级决策器（rows=4，p50） | 64 关系 `row_limit=0` decide 2.32us vs 完整 grouped 计划 2.51us；4096 关系 `row_limit=128` decide 101.02us vs 110.58us |
| KV 决策（NPU Host） | 512 条完全相同关系读取行 131072→256，plan 0.63ms；不相交回退 direct，plan 1.19ms |
| 关系并行 `relation_exec`（1M token） | W1→W8：plan 6.053→2.420ms（2.50×），host_span 6.453→2.821ms；checksum 一致；grouped parallel W8 2.123ms |
| 关系级并行决策（16384/65536 关系） | 16384 关系 W1 399.3→W4 253.8us（1.57×）；65536 关系 W1 2294.1→W8 627.8us（3.65×） |
| 快照令牌 + 计划缓存（`--plan-cache`） | 1024 token plan 0.084–0.104→0.0024–0.0031ms；1M plan 4.943→0.0006ms，host_span 5.344→0.409ms；校验/checksum 一致 |
| 在线 planner 计划缓存（`relation_exec/grouped_exec`） | 1024 token plan 0.050–0.066→0.0001–0.0002ms；1M plan 7.112→0.0000ms，host_span 7.548→0.383ms；checksum 一致 |
| Host workspace buffer 复用 | `ExecutionWorkspace` 跨迭代复用 output/packed/result；长负载 pack 约 315–318ms，warmup 后无重复大缓冲分配 |
| 运行时差分验证（`--reference-check`） | `off/sampled/full` 串行参考计划比对；成功 `plan_equivalent=1`，失败 fail-closed；参考耗时单独计 `reference_check_ms`，不污染 `plan_ms_total`/`host_span_ms` |
| 显式 Pass 拆分 + `--explain-json` | 8 个 pass 诊断（validate→…→verify_coverage），输出 per-pass 耗时/计数与 per-group reason；热路径保持 fused 实现 |
| 成本模型 + 自动策略/标定 | Dense 自动选择 serial/parallel：4096 串行回退；16384 W4 234.6us（2.36×）；65536 W8 710us（3.17×）；支持 `--decision-strategy` 与 cost 参数标定 |
| 热路径诊断隔离 | `collect_diagnostics` 默认关闭；仅 `--explain`/`--explain-json` 开启 reason/fallback/load_imbalance，校验/checksum 不变 |
| 多条目 LRU 缓存 + prepared/regular | `--plan-cache-entries/bytes` 支持 LRU 淘汰/bytes 预算/oversized；`--prepared` 预建计划并预分配 workspace，`prepare_ms` 单独输出；1M prepared prepare 221.7ms、测量 host_span 0.397ms |
| KV 决策并行化 + 策略矩阵 | `auto/shared/tiled/direct` + tile 参数；512×256 相同索引 TiledUnion W1→W8 642.8→265.0us（2.43×）；不相交正确回退 direct；输出 `kv_tiled_groups/kv_strategy_reason` |
| KV 设备执行内核对接 | `kge_kv_runner` 用 `aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax` 执行 shared/tiled/direct 计划；identical 下 shared launch 3.0 vs direct 6.2ms、e2e 5.2 vs 9.0ms；全量校验通过 |
| Device Prepared Binding（KV） | `--binding-mode prepared/regular` + `BindingGuard`（snapshot/指针/shape/op/config 校验）；direct prepared e2e 8.7 vs regular 22.5ms（2.58×），tiled 5.39 vs 6.21ms；guard 失效触发重建，校验/checksum 不变 |
| Device Prepared Binding（MoE） | `kge_moe_runner --prepared` 预建 `MoEDeviceBinding`（按 group 绑定 expert 共享 buffer 的 x/gate/up/silu/act/out tensor）+ `BindingGuard`（snapshot/指针/rows/cols/mode/row_limit/plan 指纹）；输出 `binding_*` 统计，`--invalidate-binding-at` 触发重建；1M host_pre_npu 963.7→940.7ms，1024 组场景 2.226→1.959ms（约 12%），校验/checksum 一致 |
| ResourcePlan/预算/ReducerContract/MappingContract | `--memory-budget-bytes` 超限 fail-closed；输出 resources/mapping/schedule/findings；`sum/max` 结构匹配 lowering 与双向映射校验；默认诊断关闭不增热路径开销 |
| 支持矩阵与协议 | 新增 `docs/support_matrix.md` / `docs/support_matrix_EN.md` |

完整说明见 [reports/relation_decision_validation.md](reports/relation_decision_validation.md)（英文版见
[reports/en/relation_decision_validation.md](reports/en/relation_decision_validation.md)）。

## 设计与文档

- [一般用户 before/after 验证报告](reports/before_after_user_baseline_validation.md)
- [Backend Contract / GE 适配 / Artifact Cache / 计划调度验证](reports/backend_contract_validation.md)
- [关系驱动执行：CPU 复现、在线 MoE 基线与真机验收](docs/relation_execution.md)。新模式按计划实际读取和回填数据；上表历史测量不代表新模式的端到端性能。
- 设计总览与代码/报告索引：[docs/relation_centric_orchestration.md](docs/relation_centric_orchestration.md)
- 汇总结果：[reports/consolidated_results.md](reports/consolidated_results.md)
- 详细真机报告（英文版统一位于 `reports/en/`）：
  - [reports/relation_decision_validation.md](reports/relation_decision_validation.md)
  - [reports/relation_execution_npu_validation.md](reports/relation_execution_npu_validation.md)
  - [reports/planner_agg_validation.md](reports/planner_agg_validation.md)
  - [reports/moe_hetero_component_validation.md](reports/moe_hetero_component_validation.md)
  - [reports/moe_long_sequence_1m_validation.md](reports/moe_long_sequence_1m_validation.md)
  - [reports/async_overlap_validation.md](reports/async_overlap_validation.md)
  - [reports/multitower_async_validation.md](reports/multitower_async_validation.md)
  - [reports/constrained_beam_relation_validation.md](reports/constrained_beam_relation_validation.md)
  - [reports/ge_baseline_validation.md](reports/ge_baseline_validation.md)
  - [reports/final_supplement_validation.md](reports/final_supplement_validation.md)

## 文档站点

基于 [docmd](https://docmd.io) 的双语介绍站点位于 [`website/`](website/)，覆盖概览、快速上手、核心概念、使用指南、示例、架构实现、基准测试与参考：

- 中文入口：https://xuefenghao5121.github.io/kge-lang/zh/
- 英文入口：https://xuefenghao5121.github.io/kge-lang/
- 本地预览：`cd website && npm install && npm run dev`；构建：`npm run build`（输出 `website/site/`）；校验：`npm run validate`
- docmd 同时生成离线搜索、`llms.txt` / `llms-full.txt`、OKF 知识包与本地 MCP 文档缓存；`website/` 源码支持中英文独立导航。

## 目录

| 路径 | 内容 |
|---|---|
| `cpp/qwen_host_orch/` | 两级结构、MoE/多塔/约束 Beam C++ 真机 runner、关系级决策层与构建脚本 |
| `cpp/onerec_kge/` | OneRec-1.7B C++ Host 下沉（共享权重、无 GIL、真实 ACLNN） |
| `cpp/cann_backend/`、`cpp/minimal_npu_op/` | CANN ACLNN 参考后端与最小自定义算子验证 |
| `scripts/` | 真实权重/路由/Trie/描述符负载构造与真机验证脚本 |
| `proto/`、`ge/` | `proto/execution` 是 CPU 稀疏 KV 执行原型；旧 Host 计时和 GE 仿真仍可单独运行 |
| `data/` | 真机验证产物（JSON/log） |
| `reports/` | 最终真机验证报告 |
| `docs/` | 框架设计总览 |
| `website/` | 基于 docmd 的中英文文档站点源码（`cd website && npm run dev/build`） |

## 构建运行

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_planner_agg.sh
bash cpp/qwen_host_orch/build_moe.sh
bash cpp/qwen_host_orch/build_decision_bench.sh

# 关系级决策单测
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan && /tmp/kge-test-plan
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_decision.cpp -o /tmp/kge-test-decision && /tmp/kge-test-decision

# 共享权重 MoE 验证
python3 scripts/prepare_shared_weight_workload.py
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 --repeat 2 --iters 5
```

更完整的构建/运行命令与脚本说明见 `docs/relation_centric_orchestration.md`。
