---
title: "NPU 后端"
description: "MoE、KV、Beam 与多塔负载的 ACLNN 内核集成与同步模型。"
---

# NPU 后端

KGE-LANG 通过 ACL / ACLNN 面向真实 Ascend NPU 执行。报告中的验证硬件为 `Ascend910_9362`，CANN 9.2.0，编译架构 `dav-2201`。

## 运行时分层

- **ACL runtime**：设备/stream 管理、H2D/D2H 拷贝、buffer 分配释放与事件计时。
- **ACLNN**：matmul、激活、逐元素、gather 与归约的 workspace 查询与执行。
- **Runner**：持有 Host 负载、设备 buffer、tensor 描述符、workspace 与校验/回填逻辑。

## 内核映射

| 负载 | ACLNN 序列 |
|---|---|
| MoE 专家 MLP | `aclnnMatmul`（gate）→ `aclnnMatmul`（up）→ `aclnnSilu` → `aclnnMul` → `aclnnMatmul`（down） |
| KV sum | `aclnnIndexSelect`（gather）→ `aclnnReduceSum` |
| KV max | `aclnnIndexSelect`（gather）→ `aclnnAmax` |
| Beam / 多塔 | 共享 buffer 与异步 stream 的 ACLNN 投影/LM-head matmul |

## Buffer 与 workspace 所有权

- hidden states、权重、中间激活与输出 buffer 按 expert/计划分组分配一次并复用。
- ACLNN workspace 通过 `GetWorkspaceSize` 获取，仅在需要更大空间时扩容。
- Host `ExecutionWorkspace` 复用 output/packed/result vector，避免每次迭代重新分配大块内存。
- 预绑定 tensor 视图引用这些 buffer；guard 失效时重建视图，不改变数据所有权语义。

## 执行与同步模型

- 规划与校验在 CPU；ACL 提交由协调线程在 active stream 上完成。
- 当前每个分组回调结束后同步，再复用同一设备输入/输出 buffer；异步双缓冲流水使用两组 buffer，并在复用 slot 前等待前一次提交。
- 计时使用 Host `clock_gettime` 记录阶段，并在需要处使用 ACL event；`launch_ms_total`、`sync_wait_ms`、`h2d_ms`、`d2h_ms`、`e2e_ms` 与 Host pre-NPU 指标分开报告。

## 校验

每个 runner 对全量 token/行与 CPU 参考或确定性期望值进行比较，并输出校验计数与 checksum。缓存/预绑定路径额外支持 `--reference-check`，与独立串行计划比较。

## 编译要求

构建脚本会引用 CANN 头文件与库：

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh
bash cpp/qwen_host_orch/build_kv_runner.sh
```

仓库中的自定义 AscendC kernel 使用 `--npu-arch=dav-2201`；最小独立示例见仓库 README 与 `cpp/minimal_npu_op/`。

## Backend 契约、GE 适配与 Artifact Cache

- `backend.hpp` 定义 `BackendCapabilities`、`Registry::select()` 能力/回退检查（typed reason）、带版本 key 的 `ArtifactCache`（LRU entries/bytes、snapshot/plan/config key）以及 float/BF16 differential 校验。
- 注册 ACLNN（BF16/FP32 matmul/silu/mul/index_select/reduce）和 GE（FP32 matmul/swish/mul）能力；不支持的请求 fail-closed 或显式回退（如 GE BF16 回退 ACLNN 并给出原因）。
- `kge_moe_runner --dump-plan PATH` 导出关系中心 `ExecutionPlan` + schedule/fingerprint（JSON 或 DOT）；`scripts/ge_backend_adapter.py` 读取计划 JSON，通过 CANN GE ES GraphBuilder/Session 执行计划分组，并按同一 reference 做全量校验。
- `execution_schedule.hpp` 生成计划级 buffer slot 调度（`schedule_slots/peak_rows/peak_bytes/fingerprint`）与 JSON/DOT 计划导出，用于诊断与 golden fixture。
- `--dump-output PATH` 导出 ACLNN 输出，配合 `scripts/ge_backend_adapter.py --aclnn-output PATH` 逐 token 做 ACLNN vs GE differential 校验（短 MoE：`differential_ok=1`，最大误差 0.009891）。

### Backend 路线状态与影响

| 技术点 | 做法 | 影响 | 状态 |
|---|---|---|---|
| Backend-aware CostModel | 估算 ACLNN vs GE prepare/launch/reuse/warm-cache 成本 | 避免不划算的 GE 冷启动 | header + 单测 |
| 持久化 artifact cache | 进程内 LRU `ArtifactCache` 接入 MoE prepared binding、KV DeviceBinding、Beam BackendPlan；`DiskArtifactCache` 缓存 lowered backend plan | 三类场景 artifact 统一复用 | MoE/KV/Beam 校验通过；Disk hit 0→1 |
| BackendPlan IR | `lower_backend_plan`、JSON/DOT、`--dump-backend-plan` | 明确 planner→backend 边界 | 已实现 |
| Buffer slot / 异步 | schedule slot；distinct-expert 与同 expert 多组均异步单次 sync；重复 expert 分配 ExtraSlot（≤4/专家、≤512MB，超限回退同步） | 去掉每 group sync | 已实现；共享权重 full reference check 3072/3072 通过 |
| 多 stream/event | schedule 分配 group→stream；`--execution-streams N` 创建 aux stream 并统一 join | 更多 Host/Device 重叠基础 | 已实现 stream 分配/join；reused-slot event 依赖待扩展 |
| KV/Beam 统一 contract | KV/Beam 接入 capability/backend plan/dump/artifact cache/budget；新增 GE KV/Beam 执行 adapter | 全场景后端可插拔 | 已实现 contract + GE KV/Beam adapter（校验通过） |
| Shape 特化缓存 | fingerprint 缓存 lowered backend plan 与 GE AIR graph | 避免重复图构建/特化 | 已实现 AIR graph cache（hit 0→1，build 43→34ms）；session 编译/加载持久缓存待做（load 仍约 10s） |
| Artifact 预算 | metadata+artifact 超限 fail-closed | 后端内存可控 | `--backend-budget-bytes` 已验证 |
| 诊断/golden | plan/backend JSON/DOT/fingerprint 测试 | 回归/调试可见性 | 已实现 |
| 离线策略 profile | `policy_profile.hpp` + `--policy-profile PATH` 加载 planner/cost/physical tile/KV/backend/cache/budget 默认值 | 消除硬编码阈值，按目标机/后端切换策略 | 已实现；真机 shared workload 验证 `physical_group_rows=128` |

- 详见 `reports/backend_contract_validation.md` 与 `test_backend.cpp`。

## 边界

- `kge_moe_runner` 与 `kge_kv_runner` 需要真机 NPU；纯 CPU 容器无法运行 ACL 设备内核。
- 数值校验依赖负载参考数据与容差；务必检查 `validation_ok`、`max_abs_err` 与 checksum。


## 14. KGE+ACLNN FP32 Host 编排优化与后续空间（统一 FP32 口径）

### 14.1 FP32 ACLNN Host 优化
`kge_moe_runner --precision fp32 --backend aclnn` 改为关系中心 prepared 路径：
- prepared binding：按 plan groups 一次性 pack/H2D 并常驻 device x/输出/中间 buffer；稳态 pack=0；
- 常驻 per-group buffer/tensor，消除每轮重复分配；
- 2 个异步输出 slot（总输出 ≤512MB 时启用），同 stream 顺序提交；
- 所有 group 先全部 launch 再一次 sync，替代逐 group sync；
- D2H/scatter 复用常驻 host buffer；输出同时提供 `e2e_ms`（total）和 `e2e_ms_per_iter`。

真机 FP32 对比（benchmark 同轮，per-iter ms）：
- 短 MoE：ACLNN baseline 3.923 → KGE+ACLNN **1.970**（约 1.99×）；
- 共享 MoE：3.957 → **3.869**（波动，prepared 直测约 2.18）；
- 共享多塔：3.941 → **2.358**（约 1.67×）；
- MoE 1M：3664.113 → **2170.06**（约 1.69×，其中 d2h 1394ms + scatter 410ms）；
- 多塔 1M：3640.982 → **2222.02**（约 1.64×，validation 1047552/1048576，与 FP32 baseline 相同的 512 行超容差）；
- Beam FP32：19.888 → **19.907**（单 MatMul，基本持平，Host plan 已非瓶颈）。

### 14.2 KGE+GE 剩余优化空间（关系中心前提）
- **同 expert 多 group 合并**：Lowering v2 已共享 weight input，但仍是每 group 一组 MatMul 节点；可按 plan 将共享同 expert 的所有 group 行 concat 成一个 batch MatMul，再按 group 行边界 split，减少 GE 节点/launch 数（shared MoE 4 groups → 1 个 MatMul 链），收益直接来自关系复用。
- **计划级调度下沉**：将 ExecutionPlan 的 slots/stream/event/workspace 计划映射为 GE 多 stream/event 依赖与常驻输入输出，减少 Python 侧逐组提交与同步。
- **KV plan 摊销**：GE 执行收益仅 0.05ms 级，KGE plan 0.98–1.40ms 占主导；需 Prepared Binding/ArtifactCache 缓存整个 KV plan+GE graph，只按关系快照失效，避免每次重复规划。
- **CostModel 后端校准**：用 GE/ACLNN 实测 plan/launch/sync/图构建成本校准 shared_group_rows 与 KV union 策略；当前 256 tile 对 GE 未必最优。

### 14.3 Beam 与 1M 大图分析
- **Beam**：GE 图是单个静态 MatMulV2，branch/Trie 规划不改变矩阵尺寸，因此 KGE+GE 无结构收益（107.854 vs 113.631ms 属波动）。关系中心优化只能来自“按关系裁剪实际需计算的分支行/输出词表子集”或把 trie 约束变成动态 shape/稀疏选择；当前 workload 256 分支全活跃且 lm_head dense，所以 GE 侧空间有限。
- **1M MoE GE**：单张 1M FP32 大图图编译/内存不可行；关系中心方向是按 ExecutionPlan group/expert 边界 + 内存预算分块，构建**持久化 per-expert/per-tile GE 子图并缓存**，权重常驻、输入输出按 slot/stream 流式复用，图构建与稳态 E2E 分离度量；同时复用 shared weight binding 与 artifact cache，避免整图重编译。


## 15. KGE→GE Lowering v3：同 expert 关系组 batch 融合

基于关系计划，将共享同一 expert 的多个 relation groups 按 plan 行边界 concat 成单个 expert batch，输入一个 GE MatMul 链，输出后按原 group row_offset 切分回填。`ge_backend_adapter.py` 已消费 v3 lowering：

| 场景 | GE 基线 | v2（共享权重输入） | v3（expert batch 融合） | v3 相对 GE 基线 |
|---|---:|---:|---:|---:|
| 短 MoE | 7.694 | 7.321 | 7.349 | 快约 4.5% |
| 共享权重 MoE | 7.619 | 7.174 | **4.545** | 快约 **40.3%** |
| 共享权重多塔 | 7.612 | 7.177 | **4.554** | 快约 **40.2%** |

- shared MoE/多塔：`lowering_expert_batches=1`，groups `e0=[0,1,2,3]` 融合为单个 expert batch；
- validation 全部 1024/1024；短 MoE 4 expert batches（无共享，节点数不变）。


## 16. KV GE Plan/Graph Artifact Cache

`ge_kv_adapter.py` 新增基于 lowering+plan fingerprint 的 artifact cache（`--artifact-cache-dir`）：缓存 KV lowering JSON 与 GE graph `.air`，二次运行直接复用图，避免重复 lowering/构图。

- 真机 identical sum 512 relations：首次 `kv_plan_cache_hit=0, kv_graph_cache_hit=0, graph_build=1.567ms`；二次 `hit=1/1, graph_build=0.513ms`；
- 执行 E2E 0.159/0.162ms，validation 512/512；KGE plan 开销仍需通过 runner 侧 plan cache 摊销（下一项）。


## 17. KV Runner 侧 KGE Plan Cache 摊销

`kge_kv_runner` 接入 `kge::cache::PlanCache<DecisionPlan>`（按 relations/kv snapshot/config fingerprint 缓存），新增 `--plan-repeat N` 与输出字段 `plan_cache_enabled/plan_cache_hits/plan_repeat/plan_ms_amortized`。

- 真机 512 relations identical sum，`--plan-repeat 5`：`plan_cache_hits=4`，首次 `plan_ms=0.988ms`，摊销后 **0.198ms**；
- validation 512/512；
- KV+GE 稳态总账由 `0.159ms exec + 0.988ms plan` 降为 `0.159ms exec + 0.198ms plan`（复用同一关系快照时）。


## 18. ExecutionPlan 调度信息下沉 GE

`kge_ge_lowering.py` 新增 `lower_moe_plan_streams`：读取 ExecutionPlan `schedule`（fingerprint/stream_count/slots/waves/group stream 分配），单 stream 保留 v3 expert batch 融合路径；多 stream 按 group 的 stream 归属拆分为 per-stream lowering。`ge_backend_adapter.py` 已消费并输出 `lowering_schedule_fingerprint/stream_count/slots/workspace_slots`，并将 slots 作为常驻输入输出/workspace 映射元数据。

- 真机 shared MoE（stream_count=1，4 slots）：validation 1024/1024，e2e 5.519ms；
- 多 stream 的 per-stream GE graph/session 并发 launch 与 event join 仍是下一步执行层实现。


## 19. GE 多 stream 调度执行落地

`ge_backend_adapter.py` 已支持 per-stream GE graph/session 执行：按 ExecutionPlan 的 group `stream` 归属拆分 lowering，每个 stream 构建独立图/Session/常驻输入，使用独立 `torch.npu.Stream` 并发提交并统一 join。

- 真机短 MoE，`--execution-streams 2`：`lowering_stream_count=2`、`execution_streams_used=2`、`nodes_per_stream=[2,2]`，validation 1024/1024，e2e **6.131ms**（单 stream 7.349ms，约快 16.6%）；
- shared MoE 单 stream（expert batch 融合）仍为 4.524ms，validation 1024/1024；
- workspace/slot 元数据已从 ExecutionPlan 传递；显式 event 依赖 join 仍可用当前 stream join 等价替代。


## 20. 1M MoE 分块持久化 GE 子图实验

新增 `lower_moe_plan_tiled` 与 `ge_backend_adapter.py --tile-rows`：
- 按 ExecutionPlan group/expert 边界将 1M 行切片为固定 tile；
- 每个 expert 构建一个固定 shape 的持久化 GE 子图，权重常驻 device；
- 按 tile 流式 H2D → GE 执行 → D2H，并按 plan group 的 token 映射做向量化校验；
- 图构建/加载与稳态分离。

真机 1M FP32 测试结果：`--tile-rows 32768/131072` 运行 240s 超时，未产出可信性能数字。瓶颈已定位为当前 Python GE adapter 的 `Tensor(data=list)` host 输入构造/序列化（每个 tile 需把数十亿 float 转 Python list），不是关系计划或 GE 图能力本身；因此 1M GE 性能不能伪造，需改成 C++/共享内存直接 buffer 绑定后再测。


## 21. FP32 双口径性能协议（Cold / Steady-state）

`bench_before_after_npu.py` 已补齐 baseline steady-state：输入预置 device（计时外），仍包含 compute+输出 D2H+sync；KGE prepared 为输入/权重/绑定常驻，计时内 launch+sync+D2H+scatter。validation 均在计时外、全 FP32。

### 稳态 steady-state E2E（per-iter ms，FP32，同边界）
| 场景 | ACLNN baseline steady | KGE+ACLNN steady | KGE+GE steady | baseline→KGE ACLNN |
|---|---:|---:|---:|---:|
| 短 MoE | 2.563 | **1.804** | 7.321 | 1.42× |
| 共享权重 MoE | 2.370 | **2.136** | **4.545**（v3） | 1.11× |
| 共享权重多塔 | 2.528 | **2.288** | **4.554**（v3） | 1.10× |
| MoE 1M | 2224.009 | **2170.060** | 未测（GE adapter host 序列化瓶颈） | 1.02× |
| 多塔 1M | 2349.386 | **2222.020** | 未测 | 1.06× |
| Beam | 19.888 | 19.907 | 113.631 | ~1.00× |
| KV identical sum | — (FP32 eager 33.397 cold) | 1.043 | 0.162 exec + 0.198 amortized plan | — |

### Cold / 首次调用 E2E（FP32）
- Baseline cold 包含每轮输入 H2D + compute + 输出 D2H：短 MoE 4.070、共享 MoE 3.959、共享多塔 4.021、1M MoE 4107.673、多塔 1M 3718.661；
- KGE 非 prepared（`--prepared` 关闭）会将 plan/pack/H2D 计入循环，冷启动与 baseline 的差异需要配合 plan_ms/prepare_ms 单独度量；
- 结论：之前把 KGE prepared steady 对 baseline cold 会高估 Host 收益；稳态同边界下短 MoE Host 编排收益约 1.42×，共享场景约 1.10–1.11×，1M 约 1.02–1.06×。


## 22. GE Adapter Host Tensor 绑定优化

新增 `scripts/ge_host_tensor.py`：绕过 GE Python `Tensor(data=list)`，用 NumPy 连续 buffer + ctypes 直接调用 `EsCreateEsCTensor` 构造 host tensor 后 `to_device()`；MoE/KV/Beam adapter 统一使用。

- shared MoE 真机：`load_ms` 降至约 **35.2ms**（原 list 路径约 2.7–10.2s），e2e 4.569ms，validation 1024/1024；
- 1M tiled GE 仍 180s 超时，但已排除 Python list 序列化；剩余瓶颈转向 1M FP32 GE 图构建/大 MatMul 计算与多 tile 运行，需要逐 tile profiling，不能伪造数字。


## 23. 1M Tiled GE 分阶段 Profiling

在消除 Python host tensor 序列化后，对 1M MoE tiled 路径加入阶段计时：

- lowering + 权重加载：**0.08s**；
- per-expert 固定 shape 子图构建/Session 加载：**0.17s**（4 expert）；
- 瓶颈集中在首次 `run_tiles` 的 GE FP32 大 batch MatMul 执行：`--tile-rows 131072` 在 60s 内未完成 warmup（8 tiles），说明 GE 侧 1M FP32 大矩阵执行本身是主要成本，不再是构图/权重/Host 绑定；
- 当前不报告 1M GE E2E 伪数字；下一步需要单 tile/单 MatMul 形状 profiling，按关系 plan 选择更优 tile_rows/分块粒度并评估 GE FP32 大 batch 吞吐边界。


## 24. 回到主线：关系中心 Host 编排加速验证

目的校准：KGE-LANG 的核心价值是 Host 前端关系编排加速；GE/ACLNN 后端是执行层，KGE+GE 的批量融合只作为“关系计划 lowering 可产生真实结构收益”的验证，不再投入 GE 后端 1M FP32 大 MatMul 性能调优。

Host 侧稳态指标（FP32，short/shared/multi，prepared input，per-iter ms）：

| 场景 | baseline Host submit | KGE Host submit（pack+h2d+launch） | Host enqueue 加速 | KGE plan_ms（单列） | 稳态 E2E 加速 |
|---|---:|---:|---:|---:|---:|
| 短 MoE | 0.491 | **0.135** | **3.6×** | 0.035 | 1.42× |
| 共享 MoE | 0.518 | **0.045** | **11.5×** | 0.034 | 1.11× |
| 共享多塔 | 0.499 | **0.039** | **12.7×** | 0.031 | 1.10× |

Host 加速来源（全部来自关系中心编排）：
- ExecutionPlan groups/读写下发与 prepared binding，消除每轮 Python 路由/计划与输入 pack/H2D（pack≈0、h2d≈0）；
- 常驻 per-group buffer 与按 plan 预生成的 launch 序列，减少重复分配与 host-side dispatch；
- 共享权重关系合并减少 group/launch 数（shared MoE/multi Host submit 再降约 3×）；
- 稳态 E2E 加速主要受设备执行/D2H 限制，因此 Host 加速比 E2E 更明显（3.6–12.7× vs 1.1–1.4×）。

后续只沿 Host 编排主线验证：关系规划/决策成本、group/launch 合并、cache/binding 命中、KV plan 摊销、Beam 活跃关系裁剪；GE 1M 后端吞吐不作为本项目验收项。
