# 关系中心编排（Relation-Centric Host Orchestration）设计总览

> 最新一般用户 before/after 对比见 `reports/before_after_user_baseline_validation.md`；本文内部 grouped/bucketed/GE 数字作为消融与参考。

## 1. 定位与核心思想

本项目面向**动态异构推理**（生成式推荐/稀疏注意力/MoE/多塔/约束 beam 等），
优化目标是 **Host 侧编排开销**，不是 NPU 设备算子执行时间。

核心思想是两级结构：

1. **关系规划层（Relation Planning Layer）**
   - 输入：一批独立关系（`Relation`：op/weight、shape、TopK/KV 描述符、约束 trie、reducer 等）；
   - 在每个 CPU 线程上并行完成纯 Host 工作：描述符合法性校验、InferShape/Tiling、
     MemPlan（workspace/gather/scatter/offset/对齐）、异构分组与打包规划、约束 mask 构造；
   - 规划阶段不调用 ACL/CANN 设备接口、不做设备内存分配，避免 CANN/ATen Host 全局锁竞争。
2. **聚合执行层（Aggregate Execution Layer）**
   - 按 `(op, weight, shape/tower/expert)` 对关系分组；
   - 同组关系无 padding 连续打包，使用预分配/复用的 input/output/workspace buffer；
   - 每组做一次聚合 ACLNN Launch（代码路径由 `aclnnMatmul` 等原语组成），
     通过少 stream/双缓冲异步提交与 device 执行重叠；
   - 对同构 dense decode，规划层通过 cost model 回退 batching/静态图。

已被验证的设计边界：
- **不采用**“每条关系一个 worker/executor/stream 独立下发”的旧并行方式：真实 NPU 上
  CANN/ATen Host 锁竞争会让 W 增大反向劣化；关系并行只做规划层并行，执行层聚合。
- 同构 dense decode（如 OneRec 主路径）不作为关系编排优势场景，保留 batching/图执行。

## 2. 软件框架与关键代码

| 路径 | 作用 |
|---|---|
| `cpp/qwen_host_orch/kge_planner_agg_runner.cpp` | 两级结构原型：并行关系规划 + 分组打包聚合执行 + 预分配 buffer + 15 类动态场景/异构权重组验证 |
| `cpp/qwen_host_orch/kge_moe_runner.cpp` | 真实 MoE 专家 MLP 组件：真实 router/权重/ACLNN `gate→up→SiLU-mul→down`，支持在线 `relation_exec/grouped_exec`、`--planner decision`、1M 长序列、TopK 描述符规划、双缓冲异步流水 |
| `cpp/qwen_host_orch/relation_plan.hpp`、`parallel_plan.hpp` | 关系执行计划、并行/串行规划与扁平 token 映射、成员覆盖校验 |
| `cpp/qwen_host_orch/relation_decision.hpp`、`kge_decision_bench.cpp` | 关系级决策层原型：关系合并、权重共享、KV 并集/去重、依赖调度、覆盖检查与真实 NPU 基准 |
| `cpp/qwen_host_orch/kge_beam_runner.cpp` | 约束 Beam 组件：真实 OneRec SID Trie 约束规划 + ACLNN lm_head 聚合打分 + 异步流水 |
| `cpp/qwen_host_orch/kge_qwen_runner.cpp` | Qwen 单层 gate_proj 场景验证：串行/关系并行/池化 MemPlan/双缓冲 |
| `cpp/onerec_kge/onerec_kge.cpp`、`test_ext.cpp` | OneRec-1.7B C++ Host 下沉扩展：无 GIL、共享权重、Qwen3 前向 + 图/请求聚合执行 |
| `cpp/qwen_host_orch/build_*.sh` | 各 runner 的编译脚本 |
| `scripts/prepare_*.py` | 真实 Qwen/OneRec 权重/隐藏状态/路由/Trie/描述符负载构造 |
| `proto/`、`ge/` | 早期 x86 关系编排原型与 GE 仿真源码（保留源码） |
| `scripts/*benchmark*.py`、`cpp/qwen_host_orch/*runner*` | 真机执行与基线对比脚本 |

## 3. 关键设计文档与实验报告

| 文档 | 内容 |
|---|---|
| `reports/consolidated_results.md` | **全部真机场景验证结果集中汇总（当前主入口）** |
| `reports/planner_agg_validation.md` | 两级结构、异构分组、15 场景 packed 聚合 vs padded batching |
| `reports/moe_hetero_component_validation.md` | 真实 MoE 组件、真实 TopK 描述符规划验证 |
| `reports/moe_long_sequence_1m_validation.md` | 1M 长序列 Host 隔离口径（plan/launch/sync 分离） |
| `reports/async_overlap_validation.md` | MoE 真机 Host-Device 异步重叠 4 batch 流水验证 |
| `reports/multitower_async_validation.md` | 多塔组件真机异步重叠验证 |
| `reports/constrained_beam_relation_validation.md` | 约束 Beam 接入关系规划层 + 异步流水验证 |
| `reports/final_supplement_validation.md` | 公平基线、消融、真实异构 trace、异步服务压测 |
| `reports/relation_execution_npu_validation.md` | 在线 `relation_exec/grouped_exec` 打包、执行与回填真机验收 |
| `reports/relation_decision_validation.md` | 关系级决策接入、`relation_exec` Host 优化与共享权重真机验证 |
| `reports/ge_baseline_validation.md` | CANN GE 图引擎基线及异步 Host 提交口径 |

## 4. 已验证的关键 Host 侧结果（真机 Ascend910_9362）

- 111 关系真实 MoE 描述符：Host plan 串行 2.502ms → 并行 0.382ms（6.55×）；
  relation Host span ≈0.56ms vs grouped/bucketed 串行 Host span ≈2.68/2.70ms；
- 1M 长序列 MoE（2048 关系，输入常驻/同步拆分）：relation Host span 8.08ms vs
  grouped 93.94ms（11.6×），同 exact-packed device wait 均 125.6ms；
- 1M×4 batch 异步流水（8192 关系）：Host span 121.4ms vs 1499.4/1509.3ms（12.35×），
  e2e 528.6 vs 1625.1/1707.2ms（3.07×/3.23×）；
- 多塔 1M×4 batch（6144 关系）：Host span 84.6ms vs 1123.5/1122.7ms（13.3×），
  e2e 526.7 vs 1250.5/1295.5ms（2.37×/2.46×）；
- 约束 Beam（256 分支、真实 OneRec SID Trie、4 batch 异步）：Host span 53.6ms vs
  bucketed_batched 790.4ms（14.7×），e2e 58.7 vs 794.5ms，logits max_abs_err=0；
- CANN GE 图引擎异步 Host 提交口径（MoE 111 关系）：Host submit 中位数 0.430ms
  （静态预编译图，不含动态关系规划；图加载约 10.4s）。
- `relation_exec` Host 路径优化后：1M 长负载 plan 8.293ms vs grouped 8.309ms；共享权重 4 专家经 `relation_exec --planner decision` 合并为 1 组，Host span 0.858–0.918→0.329–0.350ms（约 2.6×）。
- `relation_exec --planner parallel`（1M 长负载）：W1→W8 plan 6.053→2.420ms（2.50×）、host_span 6.453→2.821ms；统一输出 `select_ms/decision_ms/group_plan_ms/host_pre_npu_ms`，checksum 一致。
- 关系级并行决策（TIGA 回退修复后）：16384 关系 W1→W4 399.3→253.8us（1.57×）；65536 关系 W1→W8 2294.1→627.8us（3.65×）；`--explain` 输出组原因/fallback/pass 耗时。
- 快照令牌 + 计划缓存：`--plan-cache` 基于 route/weight/kv 快照与配置哈希复用 `DecisionWorkload/DecisionPlan/ExecutionPlan`；1M 长负载 plan 4.943→0.0006ms、host_span 5.344→0.409ms，快照变化显式失效重建。
- 在线 planner 缓存与 workspace 复用：`relation_exec/grouped_exec --plan-cache` 复用 `ExecutionPlan + PlanStats`，1M plan 7.112→0.0000ms、host_span 7.548→0.383ms；`ExecutionWorkspace` 跨迭代复用 output/packed/result；`KVKey` 增加 snapshot id/version 隔离不同 KV 快照。
- 运行时差分验证：`--reference-check=off|sampled|full` 使用独立串行参考 planner 比对优化/缓存计划，覆盖 group/members/offset/reads/writes/weights/KV inverse；不一致 fail-closed，参考耗时单独记为 `reference_check_ms`。
- 显式 pass 诊断：`diagnose_decision()` 拆出 validate/canonicalize/classify/weight/kv/schedule/physical/verify 8 个 pass；`--explain-json` 输出每 pass 耗时/计数与 per-group reason，热路径仍保持 fused 实现。
- 成本模型与自动策略：`CostModel` 按关系工作量估算 serial/parallel 成本，自动选择策略并输出 `strategy_reason/cost_*`；支持 `--decision-strategy` 与 cost 参数标定；4096 自动串行回退，16384 W4 234.6us，65536 W8 710us。
- 多条目 LRU 缓存与 prepared：`--plan-cache-entries/bytes` 支持 LRU 淘汰与字节预算，`--prepared` 预建计划并预分配 workspace；1M prepared `prepare_ms=221.7ms`，测量循环 `host_span=0.397ms`，校验/checksum 一致。
- KV 决策并行化与策略矩阵：`--kv-strategy auto|shared|tiled|direct`、`--kv-tile-relations/rows`；tile/shared/direct 组构建并行，union 支持有序不相交拼接与 dense seen 优化；512×256 相同索引 TiledUnion W1→W8 642.8→265.0us（2.43×），不相交回退 direct。
- KV 设备执行内核：`kge_kv_runner` 以 `aclnnIndexSelect` gather + `aclnnReduceSum/aclnnAmax` reduce 执行 shared/tiled/direct KV 计划；identical 场景 shared launch 3.0 vs direct 6.2ms、e2e 5.2 vs 9.0ms，全量输出校验通过。
- Device Prepared Binding：`kge_kv_runner --binding-mode prepared|regular` 与 `BindingGuard`（KV snapshot/数据指针/shape/op/config guard）；prepared 预绑定 device KV/index/inverse/output tensor 与 workspace，direct 策略 prepared e2e 8.7 vs regular 22.5ms（2.58×），tiled 5.39 vs 6.21ms；guard 失效显式重建（rebuild/invalidation 计数），校验/checksum 一致。
- MoE Device Prepared Binding：`kge_moe_runner --prepared` 预建 `MoEDeviceBinding`，按 `ExecutionPlan.groups` 为每组预创建 x/gate/up/silu/act/out device tensor（复用 expert 共享 buffer），`submit_expert_with_tensors` 走预绑定 tensor；`BindingGuard` 校验 route/weight/kv snapshot、输入指针/bytes、rows/cols、mode/row_limit 与 plan group 指纹；输出 `binding_enabled/checks/hits/invalidations/binds/rebuilds/rebuild_ms/groups`，支持 `--invalidate-binding-at N` 模拟失效重建，group 不匹配时 fail-safe 回退 regular 路径；`relation_exec --planner serial|decision` 均支持。1M `host_pre_npu_ms` 963.7→940.7ms，row-limit=1（1024 组）2.226→1.959ms（约 12%），校验/checksum 一致。
- ResourcePlan/预算/ReducerContract/MappingContract/typed diagnostics：`--memory-budget-bytes` 超限 fail-closed；sum/max 降低到 aclnn.reducesum/amax，非结合/非确定走 ordered/balanced fallback；双向映射校验；`--explain-json` 输出 resources/mapping/schedule/findings；支持矩阵见 `docs/support_matrix.md`。
- 热路径诊断隔离：`collect_diagnostics` 默认关闭，仅 `--explain`/`--explain-json` 开启详细 reason/fallback/load_imbalance。

注：同构 dense decode 已标记为回退 batching 场景（OneRec 上两级方案 286.9 vs batching 283.4 tok/s），
不作为关系编排优势证据。

## 5. 构建与运行（真机 NPU 容器）

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh

# 两级结构原型
bash cpp/qwen_host_orch/build_planner_agg.sh
# MoE / 多塔 + 异步
bash cpp/qwen_host_orch/build_moe.sh
# 约束 Beam
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/qwen_host_orch/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase -o cpp/qwen_host_orch/kge_beam_runner

# 共享权重 MoE 与关系级决策验证
python3 scripts/prepare_shared_weight_workload.py
./cpp/qwen_host_orch/kge_moe_runner --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
  --mode relation_exec --planner decision --row-limit 0 --repeat 2 --iters 5

# 负载构造示例
python3 scripts/prepare_qwen_moe_long_workload.py
python3 scripts/prepare_qwen_multitower_workload.py
python3 scripts/prepare_onerec_beam_workload.py
```

## 6. 后续产品化方向

- 抽出稳定 C++ SDK：`Relation/HostPlanner/AggregateExecutor/Backend` 接口、内存池/workspace、
  多设备/多 stream、metrics/timeline；
- 提供 Python binding/插件，接入现有推理框架与模型（OneRec/HSTU 等）；
- 将约束 Beam Python 验证路径进一步产品化到统一 C++ 关系规划/执行框架；
- 补齐通用算子覆盖、错误处理、安装包（CMake/wheel）与自动化回归。
