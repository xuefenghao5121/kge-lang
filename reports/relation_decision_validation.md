# 关系级决策接入与 `relation_exec` Host 路径优化验证

日期：2026-12-21  
环境：Ascend910_9362，CANN 9.2.0  
代码版本：`62e094f` 之后的工作树

## 1. 范围

本次验证包含三部分：

1. 关系级决策原型：`relation_decision.hpp`、`kge_decision_bench.cpp`；
2. 主路径 `relation_exec` 的 Host 规划优化：`relation_plan.hpp`；
3. 关系级权重共享/合并决策接入 `relation_exec --planner decision`，并在共享权重 MoE 负载上验证真实 NPU 收益。

优化目标仍为 Host 侧编排性能，不以 E2E 或设备算子时间作为验收指标。

## 2. 关系级决策原型

### 2.1 决策能力

- Dense 关系按 `(kind, stage, op, weight/view/shape/dtype/layout)` 合并；
- 精确 `WeightKey` 复用 `WeightResource`，同 storage 不同 view 只共享存储、不错误合并；
- KV 关系按 `KVKey` 分组，按重叠率、总行数、预算和 reducer 结合性选择共享并集或直接读取；
- 依赖 DAG 按 stage 调度，覆盖校验检查关系成员、输出唯一性、依赖顺序和 weight 资源一致性；
- 生产热路径仅执行 `decide()`，`verify_plan()` 作为测试/采样审计路径。

### 2.2 Host 规划结果（rows=4，p50 us）

| 关系数 | row_limit | relation_decision | grouped_full_plan | grouped_by_weight（仅分类） | verify（诊断） |
|---:|---:|---:|---:|---:|---:|
| 64 | 0 | **2.32** | 2.51 | 0.95 | 2.73 |
| 256 | 0 | 6.49 | 6.29 | 2.40 | 10.45 |
| 1024 | 0 | 21.76 | 19.10 | 8.57 | 44.80 |
| 4096 | 0 | 111.53 | 95.38 | 32.66 | 284.61 |
| 64 | 128 | **2.51** | 2.92 | 0.93 | 2.73 |
| 256 | 128 | **7.33** | 7.99 | 2.38 | 10.45 |
| 1024 | 128 | **25.27** | 28.25 | 8.05 | 44.80 |
| 4096 | 128 | **101.02** | 110.58 | 30.90 | 284.61 |

- `row_limit=128` 通过预计算每 class 总行数与组数、一次性预分配组和成员容量、单遍填充 member/offset/关系索引，4096 关系从优化前 126.47 us 降到 101.02 us；
- 与完整 grouped 计划基线基本持平或更优；“仅分类”基线不构造完整执行计划与成员映射，不是同口径基线。

### 2.3 KV 决策（NPU Host）

| 场景 | 关系数 | 组数 | 读取行 | 输出行 | plan p50 |
|---|---:|---:|---:|---:|---:|
| 完全相同索引 | 512 | 1 | **256** | 131072 | 0.63 ms |
| 不相交索引 | 512 | 512 | 131072 | 131072 | 1.19 ms |

- 优化前 `kv_identical` / `kv_disjoint` plan 分别约 2.97 ms / 9.60 ms；
- 当前仅验证 Host 决策与行数收益，尚未接入真实 NPU KV gather/reduce 内核。

## 3. 主路径 `relation_exec` 优化

### 3.1 改动

- `select()` / `plan_relations()` 改为扁平关系 token 存储：chunk 内计数、前缀偏移、单数组填充，移除逐关系 token vector 小分配；
- 组构造预计算每专家总行数与组数，精确预留 groups、reads、members；
- `check_members` 支持扁平关系结构并保留完整覆盖校验；
- 保持 `select()` / `check_members(plan, vector<Relation>)` 对外 API 兼容。

### 3.2 1024 token 短负载（serial，p50 ms）

`row_limit=0`：

| 模式 | plan | host_span |
|---|---:|---:|
| `relation_exec` 优化后 | **0.056–0.064**（优化前 0.10–0.19） | **0.832–0.855** |
| `grouped_exec` | 0.050–0.056 | 0.865–0.902 |

`row_limit=128`：

| 模式 | plan | host_span |
|---|---:|---:|
| `relation_exec` 优化后 | **0.058–0.071**（优化前 0.10–0.21） | **2.116–2.174** |
| `grouped_exec` | 0.052–0.058 | 2.046–2.079 |

### 3.3 1M token 长负载

| 模式 | plan (ms) | local (ms) | fill (ms) | members (ms) | host_span (ms) |
|---|---:|---:|---:|---:|---:|
| `relation_exec` 优化后 | **8.293**（优化前 10.102） | 3.327 | 2.634 | 0.810 | **8.701** |
| `grouped_exec` | 8.309 | 3.575 | 3.209 | 0 | 8.729 |

- 全量校验 `1048576/1048576`，checksum 一致：`1896061428968061850`；
- 短负载 checksum 与 grouped/relation 一致，数值校验通过。

## 4. 关系级合并/共享接入 `relation_exec`

### 4.1 接入方式

- 新增可选规划器：`--mode relation_exec --planner decision`；
- workload 可提供 `weight_groups.txt`，声明逻辑专家共享的 leader 权重；
- `build_decision_workload()` 使用 leader 权重组生成 `WeightKey`；
- 共享同一权重键的关系自动合并为同一物理组；
- `init_ctx()` 按权重组总 token 数分配 leader 专家 buffer 容量；
- 执行仍使用真实 ACLNN `gate/up/SiLU-mul/down`，输出按原 token 顺序回填并全量校验。

### 4.2 共享权重 4 专家负载

使用 `scripts/prepare_shared_weight_workload.py` 在 NPU 上生成 `qwen_moe_shared_workload`：4 个逻辑专家共享 expert_0 的真实权重，并重新计算每个专家的 `ref.bin`（expert_0 `maxerr=0.001953125`）。

`row_limit=0`：

| 模式 | 单 iter 组数 | plan p50 (ms) | launch p50 (ms) | host_span p50 (ms) | 校验 |
|---|---:|---:|---:|---:|---|
| `grouped_exec serial` | 4 | 0.050–0.056 | 0.808–0.862 | 0.858–0.918 | 5120/5120，maxerr=0 |
| `relation_exec serial` | 4 | 0.057–0.068 | 0.801–0.804 | 0.858–0.872 | 5120/5120，maxerr=0 |
| `relation_exec decision` | **1** | 0.065–0.076 | **0.264–0.274** | **0.329–0.350** | 5120/5120，maxerr=0.00195 |

- 关系共享/合并将提交组数 **4→1**；
- Host launch 降低约 **3.0×**，Host span 降低约 **2.6×**；
- 合并后 Matmul batch 形状变化带来 BF16 舍入差异（maxerr=0.00195），校验通过；`grouped_exec` 与 `relation_exec serial` checksum 一致，`decision` checksum 因舍入不同而不同。

`row_limit=512`：

| 模式 | 组数 | launch p50 (ms) | host_span p50 (ms) |
|---|---:|---:|---:|
| `grouped_exec serial` | 4 | 0.856–0.934 | 0.910–0.994 |
| `relation_exec decision` | **2** | 0.469–0.476 | 0.536–0.558 |

- 关系共享/合并将组数 **4→2**，Host span 约降低 **1.7×**。

## 5. Host 预处理计时链路与关系并行加速验证

### 5.1 统一计时段

runner JSON 新增并统一输出以下 Host 分段字段：

```text
select_ms          // request/route/chunk -> 关系/组输入扫描
decision_ms        // 关系级决策（merge/weight share/KV union/调度）
group_plan_ms      // member/offset/物理组映射与转换
pack_ms            // Host 侧按组打包
host_pre_npu_ms    // plan_ms_total + pack_ms，即 NPU 处理前 Host 开销
launch_ms_total    // ACLNN 提交
host_span_ms       // plan_ms_total + launch_ms_total
```

`relation_exec/grouped_exec/relation_exec --planner decision` 均输出统一的 `select_ms/decision_ms/group_plan_ms/host_pre_npu_ms`；决策路径额外统计 `planner_workers_max/planner_tasks`。示例（1024 token，5 iters 累计/平均口径）：

| 模式 | plan p50 (ms) | select | decision | group_plan | host_pre_npu | host_span |
|---|---:|---:|---:|---:|---:|---:|
| `grouped_exec serial` | 0.0478 | 0.0307 | 0 | 0.0089 | 1.4196 | 0.9492 |
| `relation_exec serial` | 0.0569 | 0.0226 | 0 | 0.0203 | 1.4541 | 0.9327 |
| `relation_exec decision` | 0.0805 | 0.0281 | 0.0363 | 0.0161 | 1.4915 | 0.8944 |

### 5.2 关系级并行决策扩展

`relation_decision` 新增 Dense 关系并行路径：按连续关系分片，worker 并行校验/分类，协调线程按原顺序归并，class 级并行生成成员；并行计划与串行参考逐项一致（`test_relation_decision` 覆盖 8192 关系、W=2/4、row_limit=0/128）。关系数 `<8192` 时回退串行，避免线程池唤醒成本。

NPU Host 扫描（rows=4，row_limit=0，p50 us，回退修复后）：

| 关系数 | workers=1 | workers=2 | workers=4 | workers=8 | 最速加速 |
|---:|---:|---:|---:|---:|---:|
| 4096 | 85.6 | 84.8 | 85.1 | 84.7 | 串行回退 |
| 16384 | 399.3 | 289.3 | **253.8** | 272.2 | 1.57× |
| 65536 | 2294.1 | 1009.0 | 764.7 | **627.8** | 3.65× |

> 首轮 TIGA 落地中 coordinator 新增 O(n) cost-prefix 分片计算，导致 16384/65536 并行决策出现回退（如 65536 W4 1667→1839us）。修复方式：恢复 O(1) 均匀分片，把 work_cost 统计移入并行 worker，并将 `rel_class/class_relations/weight relation_ids/member` 构造合并为并行 pass（`row_limit=0`），消除多个串行 O(n) 协调遍历。修复后相比 TIGA 前进一步提速：16384 W4 325.2→253.8us，65536 W4 1667.0→764.7us，W8 1653.5→627.8us。

### 5.3 `relation_exec` 关系并行 Host 预处理（1M 长负载）

`relation_exec --planner parallel`，`row_limit=0`，NPU 真实设备校验：

| workers | plan_ms_total | select_ms | group_plan_ms | launch_ms_total | host_span_ms | 校验 |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 6.053 | 2.741 | 0.808 | 0.400 | 6.453 | 1048576/1048576 |
| 2 | 4.134 | 1.555 | 1.169 | 0.410 | 4.544 | 1048576/1048576 |
| 4 | 2.766 | 0.773 | 1.229 | 0.424 | 3.190 | 1048576/1048576 |
| 8 | **2.420** | **0.476** | 1.421 | 0.401 | **2.821** | 1048576/1048576 |

- W1→W8：plan 2.50×、host_span 2.29×；`select_ms` 2.741→0.476ms（5.76×），`mapping_ms` 2.415→0.375ms（6.44×）；
- 所有 worker 数 checksum 一致：`1896061428968061850`；
- 公平基线 `grouped_exec --planner parallel`：W1 6.548ms→W8 2.123ms（3.08×）；W8 时 relation 比 grouped 多约 0.30ms 成员覆盖/关系语义成本，但整体仍由并行扫描显著加速。

### 5.4 决策解释与代数契约

runner 支持 `--explain`，按 group 输出合并/回退原因、pass 耗时、worker/tasks、load_imbalance 和 KV fallback 统计：

```text
decision relations=111 groups=4 dense_groups=4 workers=0 tasks=0 load_imbalance=0
weights views=4 storages=4 reuses=107 merged_groups=4 kv_shared=0 kv_direct=0
fallbacks small=0 budget=0 low_overlap=0 non_associative=0 non_deterministic=0
timing classify_us=7.27 group_us=4.88 total_us=12.15
group[0] kind=dense op=0 expert=0 rows=55 read_rows=55 members=23 reason=merged
...
```

- KV reducer 契约新增 `deterministic` 要求；`associative=false` 或 `deterministic=false` 时共享 union 明确回退 direct，并计入 `fallback_non_associative/fallback_non_deterministic`；
- `DecisionStats` 输出 `classify_ns/group_ns/merged_groups/fallback_*/load_imbalance`，runner JSON 对应输出 `decision_classify_ms/decision_group_ms/decision_merged_groups/decision_kv_*_groups/decision_fallback_*/decision_load_imbalance`；
- Dense 并行分片按 `1 + rows/8` 估算代价做连续区间划分，保持原有关系顺序和 determinism。

### 5.5 快照令牌与计划缓存复用

新增 `plan_cache.hpp` 与 runner `--plan-cache`：

- 生成 `RouteSnapshot/WeightSnapshot/KvSnapshot`（id/version + 路由、形状、权重组分指纹）；
- `PlanCacheKey = (route/weight/kv snapshot, row_limit, config_hash)`；
- 缓存内容为 `DecisionWorkload + DecisionPlan + ExecutionPlan`，命中时跳过 select/decide/group_plan；
- 快照版本/边界/指纹变化时显式失效并重建，命中/未命中/失效分别统计；
- 输出字段：`plan_cache_enabled/hits/misses/invalidations/total_*/lookup_ms`，以及 snapshot version。

真实 NPU 结果（1024 token，5 iters × 2 reps 累计/平均口径）：

| row_limit | 模式 | plan p50 (ms) | host_span (ms) | cache hits/misses(total) | 校验 |
|---:|---|---:|---:|---|---|
| 0 | 无缓存 | 0.084–0.095 | 0.862–0.885 | - | 5120/5120 |
| 0 | `--plan-cache` | **0.0024–0.0030** | **0.779** | 5/1（总计 10/1） | 5120/5120 |
| 128 | 无缓存 | 0.102–0.104 | 2.076–2.320 | - | 5120/5120 |
| 128 | `--plan-cache` | **0.0025–0.0031** | **1.908–1.918** | 5/1（总计 10/1） | 5120/5120 |

1M 长负载（单次采样）：无缓存 plan **4.943 ms**，缓存命中 plan **0.0006 ms**；host_span **5.344→0.409 ms**；`host_pre_npu_ms` 从 526.88→524.78 ms（pack 占主导）；校验 `1048576/1048576`，checksum 一致 `1896061428968061850`。

快照失效语义由 `test_relation_decision.cpp` 覆盖：route/weight/kv 任一 version/元数据变化都会触发 `invalidated` 并重建；`PlanCache` 统计 hits/misses/invalidations。

### 5.6 在线 planner 计划缓存、KV snapshot 与 workspace buffer 复用

- `--plan-cache` 已扩展到 `relation_exec/grouped_exec` 在线 planner 路径：缓存 `ExecutionPlan + PlanStats`，key 包含 route/weight/kv snapshot、mode、experts、chunk、row_limit；命中时跳过 `Planner::build()`，阶段耗时只在重建时累计；
- `KVKey` 增加 `snapshot_id/snapshot_version`，同一 KV 索引但不同快照版本不会被合并到同一 union class；
- `relation_plan.hpp` 新增 `ExecutionWorkspace<T>` / `execute_with_workspace()`：`output/packed/result` 缓冲跨迭代/重复复用，旧 `execute()` API 保持兼容。

真实 NPU 结果（1024 token，2 reps × 5 iters）：

| 模式 | row_limit | 无缓存 plan (ms) | 缓存 plan (ms) | 无缓存 host_pre_npu (ms) | 缓存 host_pre_npu (ms) | 校验 |
|---|---:|---:|---:|---:|---:|---|
| `relation_exec` | 0 | 0.0584 | **0.0002** | 1.2109 | **1.0913** | 5120/5120 |
| `relation_exec` | 128 | 0.0656 | **0.0001** | 1.1672 | **1.0510** | 5120/5120 |
| `grouped_exec` | 0 | 0.0501 | **0.0002** | 1.2401 | **1.1116** | 5120/5120 |
| `grouped_exec` | 128 | 0.0521 | **0.0001** | 1.1450 | 1.1432 | 5120/5120 |
| `relation_exec --planner decision` | 0 | 0.0805 | **0.0017** | 1.4915 | **1.1679** | 5120/5120 |

（缓存列总计 `hits=10, misses=1`，miss 来自 warmup；checksum 均与无缓存一致。）

1M 长负载 `relation_exec`（单次）：

| 指标 | 无缓存 | `--plan-cache` |
|---|---:|---:|
| plan_ms_total | 7.1121 | **0.0000** |
| pack_ms | 315.47 | 318.01 |
| host_pre_npu_ms | 322.58 | **318.01** |
| host_span_ms | 7.548 | **0.383** |
| 校验 / checksum | 1048576/1048576, `1896061428968061850` | 一致 |

workspace buffer 复用后长负载 pack 阶段不再每个 group 重新分配大 `packed/result` 缓冲；当前长负载 `pack_ms` 约 315–318ms，规划缓存命中后 `host_pre_npu_ms` 主要由数据搬运主导。

### 5.7 运行时差分验证与 fail-closed 参考路径

runner 新增 `--reference-check=off|sampled|full`：

- `off`：关闭（默认）；
- `sampled`：每 4 次迭代抽样一次（含 warmup）；
- `full`：每次迭代都校验；
- 参考计划由独立的串行 reference planner 重新生成：
  - 决策路径：serial `decide()`（workers=1，不走 cache）→ 比较 `DecisionPlan` 与 `ExecutionPlan`；
  - 在线路径：serial `Planner` 重新 build → 比较 `ExecutionPlan`；
- 比较覆盖：group key/expert/rows/members/offset/reads/writes、weight resources、relation_first/last、KV union/inverse、fallback/merged 统计；
- 参考计算在 `plan_ms_total` / `host_span_ms` / `e2e_ms` 之外单独计时，输出 `reference_check_ms`；
- 不一致时打印 `REFERENCE MISMATCH` 并以非零状态 fail closed，不输出成功行；成功输出 `plan_equivalent=1`、`reference_checks`、`reference_failures=0`。

真实 NPU 验证（1024 token，2 reps × 5 iters）：

| 模式 | 参考模式 | reference_checks/rep | reference_check_ms/rep | plan_equivalent | 校验 |
|---|---|---:|---:|---:|---|
| `relation_exec serial --plan-cache` | full | 5 | 0.073–0.081 | 1 | 5120/5120 |
| `grouped_exec serial --plan-cache` | full | 5 | 0.063–0.066 | 1 | 5120/5120 |
| `relation_exec --planner decision --plan-cache` | full | 5 | 0.118–0.120 | 1 | 5120/5120 |
| `relation_exec --planner parallel`（4 线程） | sampled | 1 | 0.019–0.020 | 1 | 5120/5120 |

1M 长负载 `relation_exec serial --plan-cache --reference-check full`：

- `reference_checks=1`（warmup miss 后的测量迭代）；
- `reference_check_ms=7.52ms` 单独记录，不进入 `plan_ms_total`（0.00002ms）与 `host_span_ms`（0.395ms）；
- `plan_equivalent=1`，全量校验 `1048576/1048576`，checksum `1896061428968061850`。

单元测试同时对 `decision_plan_equivalent` / `execution_plan_equivalent` 做了变异反例校验（修改 group rows / reads 后返回不一致）。

### 5.8 显式 Pass 拆分与 `--explain-json`

新增 `PassDiagnostic/GroupDiagnostic/DecisionDiagnostics` 以及 `diagnose_decision()`，将决策诊断拆成 8 个显式 pass：

```text
validate_relations
canonicalize_execution_keys
classify_and_merge
plan_weight_resources
plan_kv
schedule
build_physical_plan
verify_coverage
```

- 默认热路径仍走融合实现，诊断逻辑不进入 `decide()` 热路径；
- runner 新增 `--explain-json <path>`，输出结构化 JSON：
  - 每个 pass 的耗时、关系数、class/group/member/rows、merged/fallback/worker/task；
  - 每个 group 的 kind/expert/op/rows/read_rows/members/reason；
  - `groups_omitted` 控制大 group 场景输出上限；
- 真实 NPU 示例（111 关系，`relation_exec --planner decision --plan-cache`）：
  - `classes=4`、`groups=4`、`merged_groups=4`；
  - validate/canonicalize/classify/weight/kv/schedule/physical/verify 各 pass 独立 ns；
  - `verify_coverage verified=true`；
  - `plan_equivalent=1`，校验 `1024/1024`，checksum `2282858104718064917`。

### 5.9 成本模型、自动策略选择与热路径统计隔离

新增 `Strategy(Auto/Serial/Parallel)` 与 `CostModel`：

```text
serial_ns_per_relation      = 30 ns   （默认）
parallel_fixed_ns           = 100 us  （默认）
parallel_serial_fraction    = 0.20
parallel_gain_margin        = 0.95
sample_relations            = 64
```

- `decide()` 在 Dense 关系上按采样工作量估算：
  - `work_units` 基于关系数 + `row_limit` 拆分代价；
  - `serial_ns = work_units * serial_ns_per_relation`；
  - `parallel_ns = fixed + serial_ns * (1/workers + serial_fraction)`；
  - 当 `parallel_ns <= serial_ns * margin` 选择并行，否则串行；
- 策略原因与估算写入 `DecisionStats` / JSON / `--explain`：
  - `strategy_reason`：`single_worker/auto_serial_cost/auto_parallel_cost/forced_serial/forced_parallel/serial_general`；
  - `estimated_work_units`、`cost_serial_ns`、`cost_parallel_ns`；
- runner 支持：
  - `--decision-strategy auto|serial|parallel`；
  - `--cost-serial-ns`、`--cost-parallel-fixed-us`、`--cost-parallel-serial-fraction`、`--cost-parallel-gain-margin`；
- 热路径统计隔离：`Options.collect_diagnostics` 默认 false；仅 `--explain`/`--explain-json` 开启；未开启时不累计 merged/fallback/load_imbalance/reason，JSON 中 `decision_diagnostics_enabled=0`、`decision_merged_groups=0`（校验/checksum 不变）。

真实 NPU 自动策略扫描（rows=4，row_limit=0，p50 us）：

| 关系数 | workers | 策略原因 | cost_serial | cost_parallel | decide p50 |
|---:|---:|---|---:|---:|---:|
| 4096 | 2/4/8 | auto_serial_cost | 122.9 | 139.9–186.0 | 113.0–114.4 |
| 16384 | 2 | auto_parallel_cost | 491.5 | 444.1 | 280.1 |
| 16384 | 4 | auto_parallel_cost | 491.5 | 321.2 | **234.6** |
| 16384 | 8 | auto_parallel_cost | 491.5 | 259.7 | 251.1 |
| 65536 | 4 | auto_parallel_cost | 1966.1 | 984.7 | 799.4 |
| 65536 | 8 | auto_parallel_cost | 1966.1 | 739.0 | **710.0** |

- 4096 关系自动回退串行，相比强制 W8 并行消除了之前的性能回退；
- 16384 W4 相对 W1 约 2.36×，65536 W8 相对 W1 约 3.17×；
- 标定验证：111 关系通过 `--decision-strategy auto --cost-parallel-fixed-us 0 --cost-parallel-serial-fraction 0` 估算 `serial=3330ns > parallel=832.5ns`，自动选择 `auto_parallel_cost`，校验 `1024/1024`，checksum 与串行一致。

### 5.10 多条目 LRU 计划缓存与 prepared/regular 语义

`PlanCache` 从单条缓存扩展为多条目 LRU：

- 支持 `--plan-cache-entries N`（条目上限）和 `--plan-cache-bytes N`（字节上限）；
- 条目按最近使用顺序维护，超限时按 LRU 淘汰并统计 `evictions`；
- 单个 entry 超过字节上限时返回有效临时引用但不缓存，统计 `oversized`；
- 输出 `entries/bytes/evictions/oversized/max_entries/max_bytes`；
- snapshot version/fingerprint 变化时清理同一 snapshot identity 的旧条目并计入 `invalidations`；
- 单元测试覆盖：条目 LRU 淘汰、字节预算淘汰、超大 entry、snapshot 失效、disabled 语义。

新增 `--prepared`（prepared/regular）：

- prepared 模式显式构建 plan cache entry + `ExecutionWorkspace::prepare()` 预分配 output/packed/result，准备耗时单独输出 `prepare_ms`；
- 测量循环只做 cache lookup + 执行，不包含准备阶段；
- regular 模式不预分配，执行期按需分配；`--plan-cache` 单独控制缓存；
- 输出字段：`prepared_mode`、`prepare_ms`、`plan_cache_entries/bytes/max_entries/max_bytes`。

真实 NPU 结果：

| 模式 | 场景 | prepare_ms | plan_ms_total | host_span_ms | cache entries/bytes | 校验/checksum |
|---|---|---:|---:|---:|---|---|
| `relation_exec --plan-cache` | 1024 token | 0 | 0.0002 | 0.755 | 1 / 19,472 B | 5120/5120，一致 |
| `relation_exec --prepared` | 1024 token | 1.10 | 0.0001 | 0.774–0.788 | 1 / 19,472 B | 5120/5120，一致 |
| `relation_exec --planner decision --prepared` | 1024 token | 0.766 | 0.0045–0.0064 | 0.761–0.824 | 1 / 53,176 B | 5120/5120，一致 |
| `relation_exec --prepared` | 1M token | 221.70 | 0.0000 | 0.397 | 1 / 16,826,792 B | 1048576/1048576，`1896061428968061850` |

1M prepared 的 `prepare_ms=221.7ms` 包含规划构建与 workspace 预分配（output/packed/result 大缓冲），测量循环中不再承担该开销；`host_pre_npu_ms` 312.54ms 由 pack 主导。

### 5.11 KV 决策并行化与策略矩阵

新增 KV 策略矩阵：

- `--kv-strategy auto|shared|tiled|direct`
  - `auto`：保留原 greedy bucket + 阈值/预算/代数判断；
  - `shared`：显式 SharedUnion，忽略 `min_kv_rows`，仍要求 `associative && deterministic`、overlap、预算；
  - `tiled`：按 `--kv-tile-relations` / `--kv-tile-rows` 连续关系分块，每块独立 shared/direct；
  - `direct`：强制逐关系 direct；
- 输出 `kv_tiled_groups`、`kv_strategy_reason`（`kv_auto/kv_shared_union/kv_tiled_union/kv_direct`）；
- 并行化：
  - tile 之间并行构建 union/inverse/members；
  - SharedUnion/Direct 的 union、inverse/member 按 worker 连续分块并行（避免每关系线程任务开销）；
  - union 优化：有序不相交区间直接拼接；大 KV 且索引规模足够时用 dense seen 数组构造 union；稀疏重叠且大索引规模才走并行 merge；
- `GroupReason` 增加 `kv_tiled_union`、`kv_direct_forced`。

真实 NPU KV 扫描（512 关系，每关系 256 索引，p50 us）：

| 场景 | 策略 | W1 | W4 | W8 | 组数 | 读取行 | 说明 |
|---|---|---:|---:|---:|---:|---:|---|
| identical | auto | 414.3 | 389.7 | 421.1 | 1 | 256 | 保持原共享 |
| identical | shared_union | 288.8 | 284.3 | 303.4 | 1 | 256 | 显式共享 |
| identical | tiled_union | 642.8 | 286.9 | **265.0** | 16 | 4096 | 16 tile，W8 2.43× |
| identical | direct | 294.8 | **263.9** | 266.6 | 512 | 131072 | 强制 direct |
| disjoint | auto | 1012.7 | 980.0 | 996.6 | 512 | 131072 | 保持原 fallback |
| disjoint | shared_union | 336.5 | 283.7 | 293.1 | 512 | 131072 | 低重叠回退 direct |
| disjoint | tiled_union | 314.2 | 281.2 | 276.2 | 512 | 131072 | tile 低重叠回退 direct |
| disjoint | direct | 293.4 | 262.0 | 266.9 | 512 | 131072 | 强制 direct |

- TiledUnion 相同索引下 W1→W8：**642.8→265.0us（2.43×）**；read_rows 从 256 增至 4096（代价是分组/读取略增，但换并行与更低单组 inverse 峰值）；
- 不相交场景各显式策略能正确回退 direct，不错误共享；
- `--kv-strategy/--kv-tile-*` 已接入 runner decision 路径并输出策略原因与 tiled 组数；没有 KV 关系的 dense handler 也正确输出 kv strategy reason。

### 5.12 KV 设备执行内核对接（真实 NPU）

新增 `kge_kv_runner.cpp` + `build_kv_runner.sh`，把 `DecisionPlan` 的 KV shared/tiled/direct 组真正落到 NPU：

- `shared_union/tiled_union` 组：
  - `aclnnIndexSelect` 从 KV 表 gather union 行；
  - 成员关系如 inverse 为恒等且长度等于 union 长度，直接对 union 结果归约；
  - 否则用成员 inverse 经 `aclnnIndexSelect` 取局部行；
  - `aclnnReduceSum`（sum）或 `aclnnAmax`（max）沿 dim=0 归约，`keepDims=true` 输出 `[1, F]`；
- `direct` 组：
  - `aclnnIndexSelect` 按关系 indices 直接从 KV 表 gather，再归约；
- 支持 `--pattern identical|disjoint`、`--strategy auto|shared|tiled|direct`、`--workers`、`--tile-relations`、`--op sum|max`；
- 输出 `plan_ms/h2d_kv_ms/prepare_ms/launch_ms/sync_wait_ms/d2h_ms/e2e_ms` 与 `read_rows/output_rows/validation/max_abs_err/checksum`；
- CPU 参考按原关系 indices 逐元素归约，校验全部输出。

真实 NPU 结果（512 关系 × 256 indices，F=64，KV=131072×64 float32，`op=sum`，3 iters 平均）：

| 场景 | 策略 | workers | 组数 | 读取行 | plan_ms | launch_ms | sync_ms | e2e_ms | 校验 / maxerr | checksum |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| identical | auto | 1 | 1 | 256 | 0.747 | 3.061 | 2.133 | 5.220 | 512/512，1.1e-5 | `11419267396123556739` |
| identical | shared | 1 | 1 | 256 | 0.538 | 3.045 | 2.138 | 5.210 | 512/512，1.1e-5 | 同上 |
| identical | tiled | 4 | 16 | 4096 | 0.511 | 3.120 | 2.133 | 5.280 | 512/512，1.1e-5 | 同上 |
| identical | direct | 1 | 512 | 131072 | 0.426 | 6.275 | 2.655 | 8.958 | 512/512，1.1e-5 | 同上 |
| disjoint | auto | 1 | 512 | 131072 | 1.355 | 6.246 | 2.440 | 8.714 | 512/512，2.7e-5 | `1696381891955490053` |
| disjoint | shared | 1 | 512 | 131072 | 0.617 | 6.352 | 2.602 | 8.982 | 512/512，2.7e-5 | 同上 |
| disjoint | tiled | 1 | 512 | 131072 | 0.451 | 6.253 | 2.428 | 8.709 | 512/512，2.7e-5 | 同上 |
| disjoint | direct | 1 | 512 | 131072 | 0.432 | 6.268 | 2.413 | 8.709 | 512/512，2.7e-5 | 同上 |

`op=max` 小负载（8 关系 ×32 indices，F=16，KV=4096）：1 组 shared、8/8 校验通过，`max_abs_err=0`。

- identical 场景：shared/tiled 的读取行远低于 direct（256/4096 vs 131072），launch 3.0 vs 6.2ms（约 2×），e2e 5.0–5.3 vs 9.0ms（约 1.7×）；
- tiled 与 shared 设备时间接近，但 tiled 多 16 组、读取 4096 行，Host 规划在 W4 下更快，体现策略权衡；
- disjoint 场景所有策略正确回退到 direct，checksum 一致、无错误共享；
- KV 设备执行与 Host 策略/计划已端到端打通。

### 5.13 Device Prepared Binding

在 `plan_cache.hpp` 新增 `DeviceBindingKey` 与 `BindingGuard`，在 `kge_kv_runner` 中新增：

```text
--binding-mode prepared|regular   // 默认 prepared
--invalidate-binding-at N         // 在第 N 个测量迭代模拟 guard 失效
```

- `DeviceBinding` 负责预绑定/管理：
  - KV table/index/gathered/inverse/member-rows device buffer；
  - ACLNN index/output tensor；
  - output device buffer 与 ACLNN workspace arena；
- prepared：
  - 启动前一次性构建 binding、bind guard；
  - 每次调用前 `guard.validate(binding_key)` 检查 KV snapshot/数据指针/字节数/shape/op/config；
  - 命中后只执行 ACLNN launch + sync + D2H；
  - guard 失效时销毁旧 binding、重建并计数 `binding_rebuilds/binding_invalidations`；
  - `prepare_ms` 单独统计，`binding_ms` 为重建均摊；
- regular：
  - 每次调用重建 index/tensor/buffer binding，`binding_ms` 作为单次调用成本计入 `e2e_ms`；
- guard key 包含：KV snapshot id/version、host 数据指针/字节数、kv_len/width/op、计划规模/策略/tile/workers 配置 hash；
- 单元测试 `BindingGuard` 覆盖 metadata 比较、mismatch 失效、显式 invalidate、rebind。

真实 NPU 结果（512 关系 × 256 indices，F=64，KV=131072×64 float32，op=sum，3 iters 平均）：

| 场景/策略 | binding_mode | prepare_ms | binding_ms/iter | binding_invalidations/rebuilds | launch_ms | e2e_ms | 校验/chk |
|---|---|---:|---:|---|---:|---:|---|
| identical shared | prepared | 1.008 | 0 | 0 / 0 | 3.028 | **5.127** | 512/512，chk 11419267396123556739 |
| identical shared | regular | 0 | 0.329 | 0 / 0 | 3.050 | 5.465 | 同上 |
| identical tiled | prepared | 1.966 | 0 | 0 / 0 | 3.135 | **5.387** | 同上 |
| identical tiled | regular | 0 | 0.809 | 0 / 0 | 3.240 | 6.214 | 同上 |
| identical direct | prepared | 19.686 | 0 | 0 / 0 | 6.593 | **8.709** | 同上 |
| identical direct | regular | 0 | 13.327 | 0 / 0 | 6.498 | 22.470 | 同上 |
| disjoint direct | prepared | 19.527 | 0 | 0 / 0 | 6.356 | **8.701** | 512/512，chk 1696381891955490053 |
| disjoint direct | regular | 0 | 13.187 | 0 / 0 | 6.405 | 22.103 | 同上 |
| identical shared，`--invalidate-binding-at 1` | prepared | 1.022 | 0.161 | **1 / 1** | 3.109 | 5.293 | 512/512，chk 同上 |

- prepared 把 binding 创建成本移到 `prepare_ms`，稳态循环无 binding 重建开销；
- direct 策略 group 数 512，regular 每次调用重建 512 组 tensor/buffer 平均 13.2ms；prepared 稳态 e2e **8.7ms vs 22.5ms（约 2.58×）**；
- tiled prepared 5.39 vs regular 6.21ms（约 15%）；shared prepared 5.13 vs 5.47ms（约 6%）；
- guard 失效模拟：`checks=4, hits=3, invalidations=1, rebuilds=1`，重建 0.482ms，输出校验/checksum 不变；binding invalid 后显式重建并重新 bind；
- 所有 prepared/regular 模式校验通过、checksum 一致。

### 5.14 ResourcePlan、预算规划、ReducerContract、MappingContract 与 Typed Diagnostics

本轮将剩余 TIGA 语义与诊断项补齐：

- **ReducerContract**：
  - 新增 `ReducerKind`/`ReducerContract`：`identity/associative/commutative/deterministic/combine/finalize/lowering`；
  - `sum` → `aclnn.reducesum.segment`，`max` → `aclnn.amax`；
  - `associative=false` → `explicit_ordered_reduce`；`deterministic=false` → `balanced_tree_reduce`；
  - `DecisionStats.reducer_lowering` 与 JSON/`--explain-json` 输出；
  - 单测覆盖 sum/max/non-associative/non-deterministic。
- **MappingContract**：
  - 新增 `MappingContract`：forward_rows/adjoint_rows/inverse_entries/shared/direct/verified；
  - `verify_mapping_contract()` 同时检查前向索引覆盖、反向 inverse 还原、union 行被使用、dense relation 覆盖；
  - `verify_plan()` 强制调用双向映射校验；`--explain-json` 输出 mapping 结果；
  - 单测覆盖 inverse 变异拒绝。
- **ResourcePlan 与预算 fail-closed**：
  - 统计 group/member/KV rows/inverse/weight/index 元数据字节、max_group_rows、budget/within_budget/reason；
  - `--memory-budget-bytes N` 超限时 fail closed，抛 `decision metadata memory budget exceeded`，runner 非零退出；
  - 诊断 JSON/runner JSON 输出 `resources`/`decision_metadata_peak_bytes/decision_within_budget`；
  - NPU 默认负载验证：metadata=8288 B，budget=1MB 通过；budget=1 失败退出 1；max_group_rows=402；mapping verified=true；
- **Typed Diagnostics / Schedule / Findings**：
  - `--explain-json` 顶层新增 `resources/mapping/schedule/findings`；
  - findings 支持 `PARALLEL_SERIAL_SELECTED`、`KV_TILED_CHOSEN`、`KV_SHARED_UNION_CHOSEN`、`KV_FALLBACK_SMALL/BUDGET/LOW_OVERLAP/NON_ASSOCIATIVE/NON_DETERMINISTIC`、`MERGED_BY_EXECUTION_KEY`；
  - `schedule` 输出 workers/tasks/load_imbalance/strategy_reason；
- **Skew 调度说明**：保留 load_imbalance/成本估算与 tile/class 并行；尝试将关系的 chunk 数扩大到 workers×4 的动态队列导致并行决策回退，已回退该改动，维持已验证的均匀分片 + 成本选择；
- **Support Matrix**：新增 `docs/support_matrix.md` / `docs/support_matrix_EN.md`，列出真实支持/计划中能力与 benchmark 协议。

注意：ResourcePlan 与 mapping 的详细统计默认只在 `collect_diagnostics` 或设置预算时计算，避免增加默认热路径开销。

性能回归修复与复测：初版 `finalize_resources` 在 Dense 路径也会遍历全部关系查找 KV reducer，导致 16384/65536 并行决策变慢；修复为仅在 `kv_relations > 0` 时扫描。修复后 NPU sweep：

| 关系数 | W1 | W2 | W4 | W8 | 自动策略 |
|---:|---:|---:|---:|---:|---|
| 4096 | 87.7 | 86.8 | 87.9 | 88.5 | auto_serial_cost |
| 16384 | 391.3 | 296.2 | **250.4** | 261.5 | auto_parallel_cost |
| 65536 | 1619.1 | 996.5 | 743.2 | **663.0** | auto_parallel_cost |

相对 TIGA 前（831aae3）：16384 W4 325.2→250.4us（约 1.30×），65536 W8 1653.5→663.0us（约 2.49×）；4096 自动回退串行无回退。

### 5.15 MoE Device Prepared Binding

`kge_moe_runner --prepared` 在原有计划缓存与 Host `ExecutionWorkspace` 基础上新增 MoE device binding：

- 新增 `MoEDeviceBinding`：按 `ExecutionPlan.groups` 顺序为每组预创建指向 expert 共享 device buffer 的 `x/gate/up/silu/act/out` `aclTensor`；
- `submit_expert` 重构为 `submit_expert_with_tensors`，旧有 `out_slot` 双缓冲/常规路径保持兼容；
- `BindingGuard` 绑定 key 包含 route/weight/kv snapshot version、输入指针/bytes、rows/cols、mode/row_limit 以及 plan group 指纹（expert/rows）；命中时直接走预绑定 tensor，group 不匹配或未 prepare 时回退 `bind_rows + submit_expert`；
- `relation_exec --planner serial` 与 `relation_exec --planner decision` 均支持 `--prepared`；
- 输出字段：`binding_enabled/checks/hits/invalidations/binds/rebuilds/rebuild_ms/groups`；新增 `--invalidate-binding-at N` 在测量迭代模拟 guard 失效并触发显式重建。

真机 NPU 结果（short workload，`--reference-check full`）：

| 场景 | prepared | prepare_ms | binding (checks/hits/inv/rebuild/groups) | host_pre_npu_ms | e2e_ms | 校验 |
|---|---:|---:|---|---:|---:|---|
| relation_exec serial regular | 0 | 0 | 0/0/0/0/0 | 2.289 | 14.196 | 10240/10240，chk 2282858104718064917 |
| relation_exec serial prepared | 1 | 1.055 | 11/11/0/0/4 | 2.183 | 13.832 | 同上 |
| relation_exec decision prepared | 1 | 1.130 | 11/11/0/0/4 | 2.353 | 14.265 | 10240/10240，同上 chk |
| relation_exec serial prepared，`--invalidate-binding-at 3` | 1 | 1.073 | 6/5/1/1/4 | 1.125 | 7.129 | 5120/5120，同上 chk |

长负载与多 group 场景：

| 负载 | 模式 | binding_groups | host_pre_npu_ms | e2e_ms | 校验 |
|---|---|---:|---:|---:|---|
| 1M long workload | regular | 0 | 963.725 | 5985.891 | 3145728/3145728，chk 1896061428968061850 |
| 1M long workload | prepared | 4 | 940.706 | 6027.063 | 同上 |
| short `--row-limit 1` | regular | 0 | 2.226 | 418.966 | 5120/5120，chk 116816717835312425 |
| short `--row-limit 1` | prepared | 1024 | 1.959 | 419.334 | 同上 |

- prepared 将 binding 创建移到 `prepare_ms`（短负载约 1.0–1.1ms），稳态循环仅做 guard 校验；
- 长负载 host pre-NPU 963.7→940.7ms（约 2.4%，主要来自计划缓存/binding 复用；e2e 受 H2D/D2H/sync 主导，差异在噪声内）；
- row-limit=1 产生 1024 个 group，binding 复用使 host pre-NPU 2.226→1.959ms（约 12%）；
- guard 失效模拟：`checks=6, hits=5, invalidations=1, binds=2, rebuilds=1, rebuild_ms=0.033`，校验/checksum 不变；
- 单元测试 `test_relation_plan`、`test_relation_decision` 通过。

复现命令：

```bash
./cpp/qwen_host_orch/kge_moe_runner --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --repeat 1 --iters 10 --reference-check full --prepared
./cpp/qwen_host_orch/kge_moe_runner --mode relation_exec --planner decision \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --repeat 1 --iters 10 --reference-check full --prepared
./cpp/qwen_host_orch/kge_moe_runner --mode relation_exec \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --row-limit 1 --repeat 1 --iters 5 --reference-check sampled --prepared
```

## 6. 回归与测试

- `test_relation_plan`：mapping、corruption、CPU expert outputs 通过；
- `test_relation_decision`：合并、权重共享、KV union、依赖调度、故障注入通过；
- ASan/UBSan 通过；
- 真实 NPU 短负载/长负载/共享权重负载全量 token 校验通过。

## 7. 复现命令

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan && /tmp/kge-test-plan
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_relation_decision.cpp -o /tmp/kge-test-decision && /tmp/kge-test-decision
bash cpp/qwen_host_orch/build_moe.sh
python3 scripts/prepare_shared_weight_workload.py

for spec in "grouped_exec serial 0" "relation_exec serial 0" "relation_exec decision 0" \
            "grouped_exec serial 512" "relation_exec decision 512"; do
  set -- $spec
  ./cpp/qwen_host_orch/kge_moe_runner \
    --workload-dir /mnt/workspace/models/qwen_moe_shared_workload \
    --mode "$1" --planner "$2" --row-limit "$3" --repeat 2 --iters 5
done
```
