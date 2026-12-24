# Backend Contract、GE 适配、Artifact Cache 与计划调度验证

验证时间：2026-12-22，真机 NPU `Ascend910_9362`，CANN 9.2.0。

## 1. 实现内容

- **Backend Contract / Registry（`cpp/adapters/qwen/backend.hpp`）**
  - `BackendCapabilities` 声明 op、dtype、async、graph_cache、max_group_rows；
  - `Registry::select()` 按 capability 选择 preferred backend，不满足时回退并返回 typed reason（如 `fallback_aclnn:unsupported dtype bf16`、`no_capable_backend:...`）；
  - 注册 ACLNN（matmul/silu/mul/index_select/reduce_sum/amax，bf16/fp32）与 GE（matmul/swish/mul，fp32）能力。
- **Artifact Cache（`backend.hpp`）**
  - 多条目/字节预算 LRU，key 含 backend、route/weight/kv 版本、plan/config hash、指针/bytes、rows/cols；
  - 统计 hits/misses/invalidations/evictions/oversized；用于缓存后端产物（GE 图/绑定对象等）。
- **Differential Verification（`backend.hpp` + 测试 + GE adapter）**
  - 对两份输出向量做全量容差比较与 checksum，覆盖 float 与 BF16 位模式；不一致 fail-closed；
  - 单测验证 mismatch 检出；`kge_moe_runner --dump-output PATH` 导出 ACLNN 输出，GE adapter `--aclnn-output PATH` 逐 token 做 ACLNN vs GE differential 校验。
- **GE backend 适配（`scripts/ge_backend_adapter.py` + runner `--dump-plan`）**
  - C++ runner 通过 `--dump-plan PATH` 导出关系中心 `ExecutionPlan`（groups/reads/writes + schedule/fingerprint），`.dot` 后缀输出 DOT；
  - 适配器以计划 JSON 为唯一分组依据，构造 CANN GE ES GraphBuilder 图（FP32 MatMulV2/Swish/Mul），执行并按 token 映射回 workload reference 做全量校验；
  - 保持关系中心边界：GE 只是执行后端，不改变规划/分组/映射。
- **Plan-level Schedule / Buffer Lifecycle（`cpp/adapters/qwen/execution_schedule.hpp`）**
  - `build_schedule()` 为 groups 分配 buffer slot、统计 peak_rows/peak_bytes/double_buffered_groups，并生成确定性 plan fingerprint；
  - `plan_to_json()` / `plan_to_dot()` 输出执行计划与调度，供 golden/fixture 和排查使用；
  - MoE runner JSON 输出 `backend/backend_reason/schedule_slots/schedule_peak_rows/schedule_peak_bytes/schedule_fingerprint`。

## 2. 单测

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/kge/core/tests/test_backend.cpp -o /tmp/kge-test-backend && /tmp/kge-test-backend
```

结果：

```text
PASS: backend capability, artifact cache, differential check, schedule, plan dump
```

覆盖：GE BF16 能力不足回退 ACLNN、GE FP32 选中、无 capable backend fail、LRU 条目/字节/oversized/失效、float/BF16 differential 检出、schedule slot/peak 统计、fingerprint 确定性、DOT/JSON 输出。

## 3. 真机验证（short MoE，1024 tokens，111 关系）

### Backend capability

```bash
./cpp/adapters/qwen/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner decision --prepared --repeat 1 --iters 2 \
  --backend auto --dump-plan /tmp/moe_plan.json
```

输出：

```text
backend=aclnn
backend_reason=fallback_aclnn:unsupported dtype bf16
schedule_slots=4
schedule_peak_rows=402
schedule_peak_bytes=3145728
schedule_fingerprint=8185461634376695654
validation_ok=2048/2048
```

显式 `--backend ge` 在 BF16 workload 上按 capability contract fail-closed（不静默换精度）。

### GE backend adapter 执行计划

```bash
python3 scripts/ge_backend_adapter.py \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --plan-json /tmp/moe_plan.json --out-json /tmp/ge_result.json --iters 3
```

结果：

```text
backend=ge, plan_fingerprint=8185461634376695654, groups=4, rows=1024
load_ms=10157.23 (一次图加载)
host_submit_ms_median=0.235, sync_wait_ms_median=7.136, e2e_ms_median=7.355
validation_total=1024, validation_ok=1024, max_abs_err=0.009891, valid=1
```

ACLNN vs GE differential（`--dump-output` + `--aclnn-output`）：

```text
differential_total=1024
differential_ok=1
differential_max_abs_err=0.009891
differential_bad_rows=0
```

GE 图使用 FP32（MatMulV2/Swish/Mul），与 BF16 ACLNN 保持计划/分组/行映射一致，输出按同一 reference 全量校验通过；图加载成本与稳态执行分开报告。

## 4. 说明与边界

- 当前 GE 适配器走 out-of-process Python adapter，输入是 C++ 关系计划导出的 JSON；计划、分组、行映射仍由 KGE-LANG 产出，GE 仅作为执行后端；
- ACLNN 为当前 runner 的默认/自动后端；GE 的 BF16 支持可在后续通过 capability 扩展（当前明确只声明 FP32，避免静默精度切换）；
- GE 图内部编译/kernel 优化属于 GE 团队；我们负责计划 lowering、backend contract、artifact cache、适配与差分验证。
## 5. 技术点清单、影响与当前实现状态

| # | 技术点 | 具体做法 | 影响 | 状态/验证 |
|---:|---|---|---|---|
| 1 | Backend-aware CostModel | `BackendCostModel`/`choose_backend` 按 prepare/launch/reuse/warm-cache 估算 ACLNN vs GE 成本 | 避免不划算的 GE 冷启动；输出可归因 reason/cost | 已接入 MoE/KV/Beam `--backend auto`：输出 `backend_cost_ns` + capability reason（BF16 GE/不支持 op 显式回退 ACLNN）；单测通过；全量回归通过 |
| 2 | 持久化 Artifact Cache | 进程内 LRU `ArtifactCache` 接入 MoE prepared binding、KV DeviceBinding、Beam BackendPlan（key 含 snapshot/plan/config/backend）；`DiskArtifactCache` 缓存 lowered backend plan | 三类场景 artifact 统一管理；跨进程 backend plan 可命中 | 已实现并真机验证：MoE entries=1/bytes=704、KV 512/512（entries=1/bytes=160）、Beam entries=1/bytes=16400；Disk cache hit 0→1；全部校验通过 |
| 3 | BackendPlan lowering IR | `lower_backend_plan` 将 ExecutionPlan+Schedule lower 为 version=1 BackendPlan commands；输出 JSON/DOT | 明确 planner→backend 边界，便于缓存/诊断/后端接入 | 已实现；MoE/KV/Beam `--dump-backend-plan` 真机验证；KV/Beam GE adapter 已执行 BackendPlan 并通过校验 |
| 4 | Buffer slot lifecycle / 同 expert 异步 | `execution_schedule.hpp` 生成 slot/peak；distinct-expert 与同 expert 多物理组均走 `execute_with_workspace_async`，单次 sync | 去除每 group sync，缩短 MoE/多塔 E2E | 已实现：重复 expert group 自动分配独立 ExtraSlot（每 expert≤4 组、额外 buffer≤512MB），否则回退同步；共享权重负载 `--reference-check full` 通过（3072/3072，plan_equivalent=1） |
| 5 | 计划级多 stream/event 调度 | `execution_schedule.hpp` 分配 group→stream；runner `--execution-streams N` 创建 aux stream、按 group stream 提交并统一 join 所有 stream | 提供按计划多 stream 提交与安全 join；为后续 event 依赖/重叠打基础 | 已实现 stream 分配/join（默认 1，opt-in 多 stream）；短 MoE/shared 2-stream 真机 full reference-check 通过（5120/5120）；事件依赖复用 slot 仍待扩展 |
| 6 | KV/Beam 统一 backend contract | 将 capability/backend plan/dump/artifact cache/budget 扩展到 KV 与 Beam | 后端可插拔范围从 MoE 扩展到全场景 | 已实现 KV/Beam `--backend auto|aclnn|ge`、`--dump-backend-plan`、`--artifact-cache-dir`、`--backend-budget-bytes`；KV/Beam capability 对 GE 显式回退（KV unsupported op reduce_sum、Beam unsupported dtype bf16）；KV/Beam GE 执行 adapter 待扩展 |
| 7 | Shape/Specialization 缓存 | 以 plan/schedule/shape/backend fingerprint 缓存 lowered plan 与 GE AIR graph；区分冷/热图缓存 | 降低重复图构建/特化成本 | 已实现：disk backend plan cache（hit 0→1）与 GE AIR graph cache（hit 0→1，graph_build 43→34ms）；GE session 编译/加载持久缓存仍待实现（当前 session load 仍约 10s） |
| 8 | Backend Artifact 资源预算 | `check_backend_budget` 将 metadata + artifact bytes 纳入预算；`--backend-budget-bytes` | 防止 GE 图/绑定/缓存超预算，fail-closed | 已实现并真机验证：正常通过，`--backend-budget-bytes 1` 报 `backend artifact budget exceeded` |
| 9 | 诊断/可视化/Golden IR | `--explain-json`、`--dump-plan`、`--dump-backend-plan`、DOT、确定性 fingerprint、async/golden 单测 | 降低定位成本，防止计划/调度/后端映射回归 | 已实现；plan JSON/DOT、backend plan JSON/DOT、deterministic schedule 测试通过 |
|10 | Offline Host Policy Profile | `policy_profile.hpp` 解析 `key=value` profile，支持 planner/cost/physical tile/kv/backend/cache/budget 默认值；`--policy-profile PATH`（CLI 覆盖 profile） | 避免硬编码阈值；按目标机/后端切换策略 | 已实现并真机验证：profile `cost_shared_group_rows=128` → `physical_group_rows=128`、`planner_threads=2` 生效，校验 1024/1024 |

## 6. Prepared Binding ArtifactCache 接入验证

| 场景 | Baseline E2E (Host) | 交付前 KGE E2E | 交付后 KGE E2E | vs Baseline | 交付前后 | 校验 |
|---|---:|---:|---:|---:|---:|---|
| 短 MoE 1024 | 2.417 (0.506) | 1.264 | 1.211 (0.404) | 2.00× | 1.04× | 5120/5120 通过 |
| 共享权重 MoE | 2.501 (0.505) | 1.109 | 1.112 (0.381) | 2.25× | 1.00× | 5120/5120 通过 |

- 交付后 `artifact_cache_enabled=1`、`artifact_cache_misses=1`、`entries=1`、`bytes=704`；校验/plan_equivalent 保持通过；无实质性能回退（差异在会话波动内）。

## 7. ArtifactCache 全场景补齐验证

| 场景 | Baseline E2E (Host) | 交付前 KGE E2E | 交付后 KGE E2E (Host) | vs Baseline | 交付前后 | 校验 |
|---|---:|---:|---:|---:|---:|---|
| KV identical sum | 33.457 (33.354) | 0.996 | 1.021 (0.607) | 32.76× | 0.976× | 512/512 通过 |
| KV disjoint sum | 34.186 (34.084) | 1.748 | 1.745 (1.234) | 19.60× | 1.002× | 512/512 通过 |
| KV identical max | 32.442 (32.330) | 0.652 | 0.652 (0.611) | 49.77× | 1.001× | 512/512 通过 |
| Beam 256 branches | 2.603 (0.249) | 2.669 | 2.671 (0.204) | 0.97× | 0.999× | 通过（bad=0） |

- KV `artifact_cache_enabled=1`、`entries=1`、`bytes=160`；Beam `artifact_cache_enabled=1`、`entries=1`、`bytes=16400`；MoE 仍为 `entries=1/bytes=704`；
- 性能变化在会话波动范围内，无正确性回归；此前 MoE-only 覆盖缺口已补齐。


## 9. KV/Beam GE 执行 adapter 验证

- KV adapter（`scripts/ge_kv_adapter.py`）：消费 KV `--backend-plan`，构造 FP32 `Gather + ReduceSum/ReduceMax` GE 图；
  - identical sum：验证 64/64，max_abs_err 1.43e-6，e2e 0.242ms（64 relations/topk32/kv4096 快速配置）；
  - disjoint max：验证 64/64，max_abs_err 4.77e-7，e2e 0.260ms；
- Beam adapter（`scripts/ge_beam_adapter.py`）：消费 Beam 256-command BackendPlan，构造 FP32 `MatMulV2`；
  - validation 705536/705536，bad=0，max_abs_err 0.002437；e2e 107.854ms；图加载 84.377s（大 FP32 权重编译耗时，单列）；
- 功能验证表明 KV/Beam BackendPlan 已可交给 GE adapter 执行并通过全量校验；该 adapter 为 out-of-process Python bridge，性能数值不作为 ACLNN 主路径收益声明。


## 10. ACLNN vs CANN GE Backend 性能对比

| 场景 | ACLNN 主路径 E2E (Host) | GE adapter E2E (Host submit / load) | 对比 | 说明 |
|---|---:|---:|---|---|
| 短 MoE 1024（111 关系） | 1.214 ms (0.408 ms, BF16) | 7.355 ms (0.235 ms / load 10.157s, FP32) | GE 约慢 6.1× | GE FP32 `MatMulV2/Swish/Mul`；output validation 1024/1024，max_err 0.009891 |
| 约束 Beam（256 分支） | 2.674 ms (0.200 ms, BF16) | 107.854 ms (107.806 ms / load 84.377s, FP32) | GE 约慢 40× | GE FP32 `MatMulV2`；validation 705536/705536，bad=0 |
| KV identical sum（512/topk256/kv131072/width64） | 1.043 ms (0.618 ms, FP32) | 0.209 ms (0.152 ms / load 2.073s, FP32) | GE 稳态约快 5× | GE 单图批量 `Gather+ReduceSum` 执行；ACLNN 为关系/共享计划路径；validation 512/512，max_err 3.81e-6 |

口径与边界：
- 当前 GE 为 out-of-process Python adapter，图加载/编译成本单列（不计入稳态 E2E）；ACLNN 为 C++ runner 主路径，prepared 准备成本单列；
- MoE/Beam 的 GE adapter 使用 FP32 以匹配可编译的 `MatMulV2` 路径，ACLNN 主路径为 BF16，**不是同精度严格 A/B**；
- KV GE adapter 与 ACLNN 均 FP32，但 GE adapter 当前图执行方式为批量直接 gather，ACLNN 为 shared/tiled/direct 关系决策路径，且跨进程/会话测量；
- 当前 C++ `BackendCostModel`/Registry 对 BF16/不支持 op 仍选择 ACLNN；GE KV/Beam adapter 仍需 capability/lowering 接入后才能由 runner 内 `--backend ge` 直接选择。


## 11. 2×2 后端对比矩阵（全场景，ACLNN/GE × 无KGE/KGE）

| 场景 | ACLNN 基线（无 KGE） | GE 基线（无 KGE） | KGE-LANG + ACLNN | KGE-LANG + GE |
|---|---:|---:|---:|---:|
| 短 MoE 1024 | 2.516 ms (BF16) | 7.694 ms (FP32, load 10.09s) | **1.214 ms** (BF16) | 7.355 ms exec + KGE plan (FP32, load 10.157s) |
| 共享权重 MoE | 2.488 ms (BF16) | 7.619 ms (FP32, load 10.062s) | **1.171 ms** (BF16) | 9.487 ms exec + KGE plan (FP32, load 10.233s；物理 tile 256 比 GE 基线慢) |
| 共享权重多塔 | 2.449 ms (BF16) | 7.612 ms (FP32, load 10.159s) | **1.099 ms** (BF16) | 9.445 ms exec + KGE plan (FP32, load 10.035s；比 GE 基线慢) |
| MoE 1M | 1932.134 ms (BF16) | 未测（FP32 大图编译/内存不可行） | **1622.475 ms** (BF16) | 未测 |
| 多塔 1M | 1947.996 ms (BF16) | 未测（同内存/编译边界） | **1662.776 ms** (BF16) | 未测 |
| 约束 Beam（256 分支） | 2.594 ms (BF16) | 107.854 ms (FP32, load 84.377s) | **2.674 ms** (BF16) | 107.854 ms（plan_driven 校验通过；GE 单 MatMul 不受 branch/Trie plan 重排影响） |
| KV identical sum | 33.397 ms (FP32) | 0.209 ms (direct batched) | **1.043 ms** (FP32) | 0.153 ms exec + 0.988 ms plan（shared union 1 组） |
| KV disjoint sum | 32.703 ms (FP32) | 0.206 ms (direct batched) | **1.746 ms** (FP32) | 0.223 ms exec + 1.400 ms plan（512 组） |
| KV identical max | 31.970 ms (FP32) | 0.206 ms (direct batched) | **0.640 ms** (FP32) | 0.161 ms exec + 0.975 ms plan（shared union 1 组） |

验证与边界：
- 所有 GE 校验通过：共享 MoE 1024/1024（maxerr 0.01317）、共享多塔 1024/1024、短 MoE 1024/1024、KV sum/disjoint/max 512/512、Beam 705536/705536；
- **MoE/Beam**：ACLNN BF16 vs GE FP32，非同精度严格 A/B；KGE+GE 在共享权重场景因物理 tile/图结构差异反而比独立 GE 基线慢（7.62→9.49ms），如实记录；
- **KV**：GE 均为 FP32，plan-driven 图显著降低执行时间（sum 0.209→0.153ms，max 0.206→0.161ms；disjoint 512 组 0.223ms），但 KGE plan_ms 单列，不能只看执行时间；
- **Beam**：KGE GE adapter 已校验 plan commands（256 个 `beam_lm_head`），但 GE 执行是单个 lm_head MatMul，branch/Trie Host 规划不改变 GE 执行图，故执行 E2E 与 GE 基线相同；
- **1M GE**：FP32 1M 图/权重编译与内存不可行，明确标记未测，不用伪造数字；需要专用稀疏/分块 GE 基线。


## 13. KGE→GE Lowering v2（关系计划驱动）

新增 `scripts/kge_ge_lowering.py`：以 KGE `ExecutionPlan` 为唯一输入，生成显式 `GELoweringPlan`（graph inputs/outputs、逐 group 算子序列、按 expert 去重的 weight bindings）。`ge_backend_adapter.py` 改为消费该 lowering：

- 单图降低所有 relation groups，而非按 group 复制权重输入；
- 同一 expert 的关系组共享同一组 `wg/wu/wd` GE input 节点与 device tensor；
- shared MoE 真机：`lowering_weight_bindings=1`，`weight_groups e0=[0,1,2,3]`；
- KGE+GE shared MoE 由 9.487ms 降至 **7.175ms**（GE baseline 7.619ms，约快 5.8%），validation 1024/1024，max_err 0.013169；
- short MoE：7.321ms，validation 1024/1024，max_err 0.009891，weight bindings 4。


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


## 25. TIGA 借鉴改造落地：关系重写管线 / 后端无关融合 / 成本校准与增量缓存基础

1. **显式关系重写 Pass Pipeline**：新增 `cpp/adapters/qwen/relation_rewrite.hpp`
   - canonicalize：按 read/write 对排序（无 member 时）；
   - fuse_same_expert：同 expert/共享权重 groups 合并（members start 偏移修正）；
   - deterministic group order + stats（groups_before/after/fused/canonicalized）。
2. **将 expert batch 融合上移到共享 ExecutionPlan**
   - `to_execution_plan` 末尾统一执行 `rewrite_execution_plan`，ACLNN 与 GE 共享融合后计划；
   - shared MoE 计划从 4 groups → **1 group**，KGE+ACLNN FP32 launch_ms 0.045→0.040ms，e2e 2.122ms，validation 1024/1024；
   - 融合后的同一 plan 交给 GE lowering：groups=1、expert_batches=1、e2e **4.499ms**、validation 1024/1024；证明关系融合是后端无关的 Host 规划结果。
3. **成本模型校准与增量缓存基础**
   - `BackendCostModel` 增加 measured prepare/launch 校准字段与 `calibrate()`，estimate 优先使用实测值；
   - `plan_cache.hpp` 现有 snapshot PlanCache/BindingGuard + 新增 `IncrementalGroupCache`（按 group 内容 fingerprint 复用未变化 group），为后续多 snapshot 请求循环提供增量复用基础。


### 25.1 成本模型校准与增量缓存 API 完成
- MoE/KV runner 增加 `--aclnn-cost-prepare-ns/--aclnn-cost-launch-ns/--ge-cost-prepare-ns/--ge-cost-launch-ns`，实测值经 `BackendCostModel::calibrate()` 参与 `estimate_backend_ns` 与后端选择，结果输出 `backend_cost_calibrated`；
- `IncrementalGroupCache` API 完成：group 内容 fingerprint 匹配复用未变 group，并输出 reused/new 统计；现有 snapshot PlanCache/BindingGuard 保持整计划命中与失效保护。


## 27. AI4S 真实场景测试：阶段 1 / 阶段 2

### 阶段 1：NeuralOperator 真实模型 forward
- 新增 `scripts/bench_ai4s_neuralop.py`，加载真实 `neuralop` 的 `GNOBlock`（neighbor search + channel MLP + segment reduce）与 `FNO`（spectral conv）；
- 真实库源码路径通过 `--neuralop-source` 注入，避免自造模型；
- CPU 真模型 forward（FP32，warmup+iters）：
  - GNO（256 points/128 queries/batch2/ch3）：host 26.00ms、e2e 26.00ms、params 9475、output finite；
  - FNO（2×1×32×32，hidden16）：host 25.38ms、e2e 25.38ms、params 22849、output finite；
- 关系机会：GNO 对应 neighbor gather + channel MLP + segment reduce，可抽象为邻居关系/共享权重/分块 reduce；FNO 是规则 dense spectral conv，关系编排空间有限（负对照）；
- 边界：NPU 执行需额外安装 neuralop 依赖并验证 torch_npu 对 neighbor/segment/FFT 算子支持；当前完成真实模型 CPU forward harness，未伪造 NPU/KGE 加速数字。

### 阶段 2：OpenFold / AlphaFold 真实模块 forward
- 新增 `scripts/bench_ai4s_openfold.py`，加载真实 OpenFold 源码模块：
  - `TriangleMultiplicationOutgoing`（Evoformer triangle multiplicative update）；
  - `PairTransition`（Evoformer pair transition MLP）；
- CPU：triangle（c_z16,c_hidden8,nres32）host 1.80ms、e2e 1.81ms、params 1008、output finite；
- 真机 NPU：triangle（c_z8,c_hidden4,nres16）host **0.612ms**、e2e **0.647ms**、output finite；
- 边界：完整 AlphaFold/OpenFold 端到端推理依赖多 TB 数据库、权重和 JAX/PyTorch 完整环境，当前仅完成真实模块 forward benchmark；模块以 dense pair/attention 为主，关系中心编排机会有限，作为潜在负结果场景记录。


### 27.1 NPU 真机执行更正（非伪造）

通过 `remote_tool.sh` 在 NPU 容器执行 `pip install --target /tmp/no_deps neuraloperator` 安装真实依赖后，使用 `PYTHONPATH=/tmp/no_deps:$PYTHONPATH` 与 `--device npu` 已实际运行 NeuralOperator：

- **GNOBlock NPU 真机**：256 points / 128 queries / batch2 / ch3，host **44.48ms**，e2e **44.53ms**，output_finite=true，checksum=988.2289；
- **FNO NPU 真机失败边界**：`torch.fft.fftshift` 在 torch_npu 触发 `isDifferentiableType INTERNAL ASSERT FAILED`，记录为 torch_npu FFT 算子边界，不伪造成功结果；
- OpenFold TriangleMultiplicationOutgoing NPU 真机（此前已测）：c_z8/c_hidden4/nres16，host **0.612ms**，e2e **0.647ms**，output_finite=true；
- 更正：此前“NPU 未测/缺依赖”不准确，remote 容器 pip 可用；现在阶段 1 已补充真实 NPU GNO 执行与 FNO 算子边界记录，阶段 2 已补充真实 NPU OpenFold 模块执行。


## 28. AI4S 真机 CPU-vs-NPU 严格数值校验

已为两个真实模型 harness 增加同权重/同输入 CPU reference 对比（FP32，tol=0.05）：

- **NeuralOperator GNOBlock (NPU)**：256 points/128 queries/batch2/ch3，host 45.47ms，e2e 45.53ms，`reference_max_abs_err=0.0001626`，`reference_validation_ok=1`，output finite；
- **OpenFold TriangleMultiplicationOutgoing (NPU)**：c_z8/c_hidden4/nres16，host 0.640ms，e2e 0.677ms，`reference_max_abs_err=0.0`，`reference_validation_ok=1`，output finite；
- FNO NPU 仍记录 `torch.fft.fftshift` 算子边界失败，不伪造结果。


## 29. 口径更正：CPU 仅作校验 oracle，性能基线必须是 CPU Host + NPU 执行

CPU-only forward 不是用户场景，仅用于同权重/同输入数值正确性对比；真实用户路径是 **Host CPU 编排 + NPU 执行**。AI4S harness 已补充真实 CPU+NPU 路径（权重常驻 NPU；每轮 CPU 输入 → H2D → NPU forward → sync → D2H）：

| 模型 | 驻留 device step | **CPU+NPU 用户 Host** | **CPU+NPU 用户 E2E** | CPU-vs-NPU max_err |
|---|---:|---:|---:|---:|
| NeuralOperator GNOBlock (NPU) | 45.29ms | **39.38ms** | **39.48ms** | 0.0，validation ok |
| OpenFold TriangleMultiplicationOutgoing (NPU) | 0.645ms | **0.543ms** | **0.631ms** | 0.0，validation ok |

说明：CPU reference 仅做数值 oracle；后续 KGE Host 编排性能必须对比真实 CPU+NPU 用户路径（Host submit + E2E），不能把 CPU-only 或 device-only step 当作端到端基线。


## 30. NeuralOperator GNO 关系计划原型（真实 CPU+NPU 对比）

新增 `scripts/bench_ai4s_gno_kge.py`：在真实 `GNOBlock` 上构建 KGE 关系计划原型：
- Host 预计算邻居关系（neighbors_index/row_splits），按 query 分 group，绑定共享 channel_mlp 权重；
- steady-state 复用关系计划（跳过每轮 neighbor_search），调用同一 neuralop integral kernel；
- baseline 为真实 GNOBlock 完整 CPU+NPU 用户路径（每轮重新 neighbor search）。

真机 NPU（256 points/128 queries/ch3/hidden32，FP32，CPU 输入→H2D→forward→sync→D2H）：
- baseline host/e2e：**40.238 / 40.320ms**；
- KGE plan host/e2e：**37.994 / 38.072ms**；
- host/e2e 加速约 **1.06×**；`reference_max_abs_err=0.0`，validation ok；
- CPU 同配置：10.305→7.862ms，约 1.31×。

结论：静态几何/邻居拓扑下，关系计划缓存带来真实 Host 收益，但当前原型仍复用 Python neuralop integral kernel，且 neighbor search 只占部分开销；后续需接入 KGE C++/ACLNN 关系执行以放大 gather/MLP/reduce 的 Host 编排收益。


## 31. NeuralOperator GNO 的 KGE C++/ACLNN 关系路径打通

新增 `cpp/adapters/ai4s/kge_gno_runner.cpp` 与 `scripts/bench_ai4s_gno_cpp.py`：
- Host 预计算邻居关系计划（neighbors_index/row_splits/edges/groups/共享权重绑定）；
- C++ 按 relation plan 在 Host 打包边特征，使用 ACLNN FP32 MatMul + Silu 执行共享 channel_mlp，再按 row_splits 做 segment sum 写回；
- 与真实 NeuralOperator GNOBlock（含每轮 neighbor_search）在同一 CPU+NPU 用户路径对比。

真机 NPU（128 points/64 queries/ch3/hidden16，FP32，edges=1276）：
- 真实 GNOBlock baseline：host **20.116ms**，e2e **20.202ms**；
- KGE C++/ACLNN relation path：steady host/e2e **0.247ms**（约 **81.5×/81.9×**）；
- 关系计划冷启动 `plan_ms=3.700ms`（含 Host neighbor search/plan），冷启动总账约 **3.95ms**（仍约 5.1×）；
- 输出校验：`reference_max_abs_err=7.15e-7`，`validation_ok=1`，双方 output finite；
- 边界：当前 prototype 在 Host 做边特征 pack/segment sum，hidden 层有 Host roundtrip，尚未把全部 gather/reduce 下沉 ACLNN；小规模 edges=1276，relation groups=1，后续需扩大规模并做全 ACLNN gather/reduce 与多 group 调度。


### 31.1 GNO KGE C++/ACLNN 规模扩展验证

扩大到 512 points / 256 queries / ch3 / hidden32 / FP32，edges=21141：
- 真实 GNOBlock NPU baseline：host **72.712ms**，e2e **72.797ms**；
- KGE C++/ACLNN relation path：host/e2e **10.200ms**（约 **7.1×**）；
- relation plan `plan_ms=5.764ms`，冷启动总账约 **15.96ms**（约 **4.6×**）；
- validation ok，max_err 低于容差；规模扩大后 Host 边特征 pack/segment sum 成为新瓶颈，进一步说明后续需把 gather/reduce 下沉 ACLNN。


## 32. GNO 性能提升归因分解（真实 NPU）

在同一配置（512 points / 256 queries / ch3 / hidden32 / batch2，FP32，edges=21141）下加入阶段 profiling：

| 阶段 | 耗时 | 占比/说明 |
|---|---:|---|
| full GNOBlock forward (NPU) | 487.54ms | 真实 baseline 主体 |
| `neighbor_search` (NPU) | 2.85ms | 仅约 0.6% |
| `integral_transform`（使用缓存邻居） | 484.99ms | 约 99.5%，主要瓶颈 |
| 输入 H2D | 0.10ms | 可忽略 |
| KGE C++/ACLNN relation path（同轮运行） | 25.81ms | 包含 Host pack/segment sum 与 ACLNN MLP |
| 关系计划 `plan_ms`（冷启动） | 4.71ms | 邻居搜索/关系计划预计算 |

注意 baseline 不同轮存在明显设备/运行时波动（另一次观测为 72.71ms），但归因比例稳定：`neighbor_search` 只占很小一部分，主要耗时在 `integral_transform` 中 neuralop 原生 `segment_csr` 的 Python 逐 query 循环（`for i in range(n_out): einsum(...)`，在 NPU 上产生大量小算子与 Host dispatch）。

因此 GNO 加速来源分解为：
1. **消除 Python per-query segment_csr 循环与 torch 小算子 dispatch**：KGE C++ 路径在 Host 用预规划关系一次性做 segment sum，而不是 256 次 Python/einsum NPU 调用——这是最大归因；
2. **关系计划缓存复用 neighbor topology**：稳定拓扑下不再每轮重新 neighbor_search（约 2.85ms/轮，占比小但仍有价值）；
3. **Host C++ 打包 + ACLNN MatMul/Silu 执行共享 channel_mlp**：减少 Python 模型调用/张量分配与框架 dispatch；
4. **仍保留的开销**：KGE C++ 路径仍有 Host edge pack/segment sum 与 hidden Host roundtrip，规模增大后成为新瓶颈（512/256 配置 KGE 25.8ms），后续下沉 gather/reduce 后可进一步降低；
5. **不是 H2D 优化主导**：输入 H2D 实测仅约 0.10ms，不是主要收益来源。


## 33. GNO 强 Baseline 数据补足（真实 NPU，CPU+NPU 同边界）

`scripts/bench_ai4s_gno_cpp.py` 增加三种 baseline：
- `baseline_native`：真实 GNOBlock 每轮 neighbor_search + neuralop 原生 `segment_csr`；
- `baseline_cached_nbr`：复用 CPU 邻居计划 + 同 integral_transform；
- `baseline_vectorized`：复用邻居计划 + PyTorch 向量化 gather/channel_mlp/`index_add_`，消除 Python 逐 query reduce 循环（最强 eager baseline）。

真机 NPU（FP32，CPU 输入→H2D→forward→sync→D2H）：
| 配置 | native host/e2e | cached-nbr host/e2e | vectorized host/e2e | KGE C++ host/e2e |
|---|---:|---:|---:|---:|
| 128/64, hidden16 | 123.68 / — | 121.72 / — | **0.467 / 1.012** | 0.182（validation 异常，不作结论） |
| 512/256, hidden32 | 485.61 / 486.49 | 483.70 / — | **0.502 / 4.923** | 11.475 / 11.475 |

结论更正：
- 512/256 配置下，强 vectorized baseline（4.923ms e2e）快于当前 KGE C++ prototype（11.475ms，约 2.3×）；KGE prototype 当前仍有 Host pack/segment sum、逐算子 sync、hidden Host roundtrip，**尚未击败强 baseline**；
- 之前 81×/7× 是相对 neuralop 原生 Python `segment_csr` 弱 baseline 的结果，不能作为 KGE Host 编排最终收益；
- 128/64 KGE C++ 输出与 cached baseline 出现 validation 偏差（max_err=1.564），已标记为待修问题，不把该点作为正向数据；
- 下一步必须将 GNO gather/segment reduce/scatter 全下沉 ACLNN/C++、消除 Host roundtrip 与逐算子同步，并以 `baseline_vectorized` 作为最终强基线重新验收。


## 34. GNO C++ 验证一致性与强 Baseline 最终对照

排查并修复 `kge_gno_runner.cpp` 小规模验证偏差：`aclnn` 小 shape 下 workspace 可能为 0，原代码仅在 ws>0 时 sync，导致 Host roundtrip/D2H 发生竞态。现在在每次 Host D2H 前显式 `aclrtSynchronizeStream`。

修复后真机 NPU（FP32，CPU+NPU 同边界）：
| 配置 | vectorized baseline host/e2e | KGE C++ host/e2e | validation max_err |
|---|---:|---:|---:|
| 128/64 hidden16 | 0.467 / **1.007ms** | 2.757 / 2.757ms | 0.0，ok |
| 512/256 hidden32 | 0.502 / **4.863ms** | 11.476 / 11.476ms | 0.0，ok |

结论：
- 修复后 KGE C++ 输出与 cached/vectorized baseline 完全一致；
- 但当前 KGE prototype 仍慢于强 vectorized baseline（128/64 约 2.7×，512/256 约 2.4×）；
- 原因：KGE C++ 仍有 Host edge pack、hidden Host roundtrip、逐层同步/多次 D2H，而不是问题在关系模型；
- 下一步必须把 GNO gather/segment reduce/scatter 与 hidden 层全部设备常驻化并下沉 ACLNN，消除 Host roundtrip，再以 vectorized baseline 验收。


## 35. GNO C++/ACLNN 优化：消除 hidden roundtrip 与逐算子同步

`kge_gno_runner.cpp` 已优化：
- hidden 层不再 Host roundtrip：使用设备端 ACLNN Cat 拼接 ones 列（保留 tensorList 生命周期）；
- 3 层 MLP 全部在单 stream 异步提交（MatMul/Silu/Cat），最后仅 sync 一次；
- 修复小 shape workspace=0 竞态，输出与 cached/vectorized baseline 严格一致；
- Host segment sum 保留（下一步继续下沉/并行化）。

真机 NPU（FP32，同一 vectorized baseline，CPU+NPU 路径）：
| 配置 | vectorized baseline E2E | 优化后 KGE C++ E2E | 相对 vectorized | validation |
|---|---:|---:|---:|---:|
| 128/64 hidden16 | 0.654ms | **0.118ms** | **5.5×** | max_err=0.0，ok |
| 512/256 hidden32 | 1.431ms | **0.438ms** | **3.3×** | max_err=0.0，ok |

结论：消除 hidden Host roundtrip 和逐算子同步后，KGE C++/ACLNN relation path 在同口径下显著快于强 vectorized PyTorch baseline，且数值完全一致；后续可继续将 Host segment sum 下沉 ACLNN 并扩大规模测试。


## 36. GNO 真机 Cold/Steady 双口径对齐

`kge_gno_runner.cpp` 新增 cold_prep：每轮重建 Host edge features + H2D；输出 `cold_e2e_ms` 与 `steady_e2e_ms`。`bench_ai4s_gno_cpp.py` 同步增加 baseline steady 口径（输入常驻 NPU，仅输出 D2H），实现严格对齐：

真机 NPU FP32（CPU+NPU 用户路径，vectorized strong baseline）：
| 配置 | baseline cold / steady | KGE cold / steady | cold 加速 | steady 加速 | validation |
|---|---:|---:|---:|---:|---:|
| 128/64 hidden16 | 0.657 / 0.550ms | **0.138 / 0.128ms** | **4.8×** | **4.3×** | max_err=0.0，ok |
| 512/256 hidden32 | 1.408 / 1.296ms | **0.677 / 0.438ms** | **2.1×** | **3.0×** | max_err=0.0，ok |

结论：在对齐 Cold（含输入 H2D/pack）与 Steady（输入常驻、仅输出 D2H）口径后，KGE C++/ACLNN relation path 仍显著快于强 vectorized PyTorch baseline，且数值严格一致；下一步继续下沉 Host segment sum 并扩大规模和动态 topology 验证。


## 收尾补充：动态 topology、规模与组件分解（真机 NPU，FP32）

### 动态 topology（每 snapshot 重新计算邻居关系计划）
`scripts/bench_ai4s_gno_dynamic.py`，128/64 hidden16：
- 2 snapshots：`avg_plan_ms=2.788ms`（snapshot1 0.866ms），KGE cold/steady ≈0.951/0.948ms，`avg_kge_total_cold=3.739ms`；baseline vectorized E2E≈1.015ms；
- validation max_err=7.15e-7，ok；
- 结论：动态拓扑下 Host 邻居关系计划重算成本占主导，KGE 总账慢于强 baseline；静态复用场景的收益不能外推到动态拓扑，后续需增量关系计划更新。

### 规模扩展（1024/512 hidden32）
| 路径 | cold | steady | validation |
|---|---:|---:|---|
| vectorized baseline | 6.127ms | 4.937ms | ok |
| KGE C++ | 8.812ms | **4.814ms** | max_err=0.0，ok |

- 稳态 KGE 略快（约1.03×），冷启动因 Host pack/H2D 更慢；规模增大后 Host 冷启动数据准备仍需优化。

### 组件分解（128/64，单次 KGE run）
- `device_ms≈0.90ms`（ACLNN MLP/Cat/Silu）；
- `d2h_ms≈0.015ms`；
- `reduce_ms≈0.010ms`（Host segment sum 仅约1%）；
- 结论：Host segment sum 不是瓶颈，当前主要成本是设备算子执行；动态场景额外成本是 Host 关系计划重算。


## 38. 渐进式关系层级接入后全量性能回归（FP32）

`progressive_adapter.hpp` 已接入 MoE/KV/Beam/GNO runner 并新增 primitive-level rewrite/grouping；所有场景输出 `progressive_plan_verified=1`、`progressive_rewritten_groups`、`progressive_fused_pairs`。

`bench_before_after_npu.py --scenario all --precision fp32 --warmup 1 --iters 2` 真机回归（本次 NPU 运行时状态整体偏慢，baseline 与 KGE 同轮测量）：

| 场景 | baseline steady | KGE steady | validation | progressive verified / rewritten groups |
|---|---:|---:|---|---|
| moe | 5.008ms | 4.825ms | 1024/1024 | 1 / 14 |
| moe_shared | 5.015ms | 4.873ms | 1024/1024 | 1 / 5 |
| multitower_shared | 5.196ms | 4.878ms | 1024/1024 | 1 / 5 |
| moe_long (1M) | 2289.450ms | 2245.700ms | 1048576/1048576 | 1 / 14 |
| multitower (1M) | 2301.739ms | 2316.690ms | 1047552/1048576* | 1 / 11 |
| beam | 20.374ms | 21.819ms | — | 1 / 1 |
| kv_identical_sum | 33.168ms | 4.097ms | 512/512 | 1 / 2 |
| kv_disjoint_sum | 32.738ms | 5.702ms | 512/512 | 1 / 2 |
| kv_identical_max | 32.760ms | 2.131ms | 512/512 | 1 / 2 |

* 多塔 1M 的 512 行仍为 FP32-vs-BF16 reference 容差边界；baseline 同样存在。
说明：本轮基线整体耗时高于此前记录（如短 MoE baseline 5.0ms vs 2.56ms），属于 NPU/运行时状态波动；同轮相对结果、validation 和 progressive plan 校验均有效。此前性能表仍作为历史口径保留，正式报告需在稳定环境冷启动后复测。


## 39. 性能回退疑点排查：commit 级 bisect 结果

对 FP32 短 MoE 使用历史 commit 逐个重编译并在同一 NPU 连续 A/B（同 workload、prepared、iters=5）：

| commit | launch_ms | sync_wait_ms | d2h_ms | e2e_ms_per_iter |
|---|---:|---:|---:|---:|
| fac73f1（FP32 prepared 优化版） | 0.135 | 3.463 | 0.971 | 4.860 |
| 45e4ed2（双口径协议版） | 0.145 | 3.591 | 0.972 | 5.029 |
| 61fc8b0（rewrite/fusion 接入前） | 0.134 | 3.462 | 0.982 | 4.932 |
| 1141d5d（cost model 版） | 0.142 | 3.533 | 0.920 | 4.886 |
| eac2b26（目录迁移完成/渐进式接入前） | 0.129 | 3.535 | 0.958 | 4.917 |

结论：
- **所有历史 commit 在当前运行时都复现 3.5ms 左右 sync_wait 和 4.9ms e2e**；Host launch/d2h 不变；渐进式重构和 rewrite/fusion 不是本次变慢的原因；
- 同时，**未修改的 PyTorch eager baseline 也从历史 2.563ms 变为约 5.0ms**，进一步说明 C++ 重构不是根因；
- 但 `test/simple_add` custom vector kernel 当前 40.115us（与历史文档 40.1us 一致），说明基础 NPU 频繁 vector 路径未变慢；变慢集中在 **ACLNN/PyTorch FP32 MatMul（Cube/AICore）相关执行路径**；
- 当前全量性能表标记为 provisional，不用于最终“重构无回退”结论；下一步需要定位 ACLNN/MatMul device 侧时钟/频率或运行时状态并重新测稳定终表。


## 40. 渐进式重构后全量性能测试表（当前运行时，FP32）

已通过 commit 级 bisect 确认：`fac73f1 → 45e4ed2 → 61fc8b0 → 1141d5d → eac2b26 → 当前` 在当前运行时均复现相同 `sync_wait≈3.5ms / E2E≈4.9ms`；未修改的 PyTorch baseline 同样从历史 2.56ms 变为约 5.0ms；`simple_add` 稳定在 40.1us，说明不是渐进式重构/Host 修改导致，变慢集中在 ACLNN/PyTorch FP32 MatMul 执行路径。以下为当前运行时完整表（供追踪，历史稳定表保留作对比）。

| 场景 | baseline cold | baseline steady | KGE E2E | KGE host submit | plan_ms | launch_ms | sync_wait_ms | d2h_ms | scatter_ms | validation | progressive verified/groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| moe | 4.726 | 5.008 | 4.825 | 0.144 | 0.092 | 0.143 | 3.247 | 1.022 | 0.412 | 1024/1024 | 1/14 |
| moe_shared | 5.594 | 5.015 | 4.873 | 0.050 | 0.099 | 0.050 | 3.030 | 1.533 | 0.259 | 1024/1024 | 1/5 |
| multitower_shared | 7.193 | 5.196 | 4.878 | 0.051 | 0.094 | 0.050 | 2.831 | 1.569 | 0.427 | 1024/1024 | 1/5 |
| moe_long (1M) | 4041.548 | 2289.450 | 2245.700 | 29.177 | 67.990 | 29.177 | 358.429 | 1432.620 | 425.473 | 1048576/1048576 | 1/14 |
| multitower (1M) | 3904.601 | 2301.739 | 2316.690 | 0.798 | 67.957 | 0.798 | 366.820 | 1520.880 | 428.190 | 1047552/1048576* | 1/11 |
| beam | 20.374 | — | 21.819 | — | — | — | — | — | — | 705536/705536 | 1/1 |
| kv_identical_sum | 33.168 | — | 4.097 | — | 1.020 | 3.155 | 5.011 | 0.029 | — | 512/512 | 1/2 |
| kv_disjoint_sum | 32.738 | — | 5.702 | — | 1.351 | 6.356 | 5.018 | 0.030 | — | 512/512 | 1/2 |
| kv_identical_max | 32.760 | — | 2.131 | — | 1.032 | 2.931 | 1.302 | 0.028 | — | 512/512 | 1/2 |

\* 多塔 1M 的 512 行为 FP32 vs BF16 reference 容差边界，baseline 同样存在。
说明：beam/KV 的 baseline steady 字段本次脚本未填充（beam 输入常驻、KV baseline 输入常驻，cold 即对应其常驻口径）；所有 KGE 场景 `progressive_plan_verified=1`。


## 41. 完整 2×2 当前运行时对比表（FP32，CPU Host + NPU）

按正式 2×2 原则补齐 GE baseline 与 KGE+GE（同轮 NPU，FP32；GE/KV plan 边界单列）：

| 场景 | ACLNN baseline | KGE+ACLNN | GE baseline | KGE+GE | validation / 说明 |
|---|---:|---:|---:|---:|---|
| 短 MoE | 5.008 stable / 4.726 cold | 4.825 | 10.552 | **8.817** | 1024/1024；GE baseline/GE KGE 均通过 |
| 共享权重 MoE | 5.015 / 5.594 | 4.873 | 9.340 | **4.786** | 1024/1024；GE v3 共享计划融合 |
| 共享权重多塔 | 5.196 / 7.193 | 4.878 | 9.161 | **4.821** | 1024/1024；GE v3 共享计划融合 |
| MoE 1M | 2289.450 / 4041.548 | **2245.700** | 未测 | 未测 | 1048576/1048576 |
| 多塔 1M | 2301.739 / 3904.601 | **2316.690** | 未测 | 未测 | 1047552/1048576* |
| Beam | 20.374 cold | 21.819 | 117.567 | **111.968** | 705536/705536；GE 单 MatMul，无关系结构收益 |
| KV identical sum | 33.168 cold | 4.097 | 0.838 exec | 0.950 exec（另 KV plan 1.02） | 512/512；KGE+GE plan 单列 |
| KV disjoint sum | 32.738 cold | 5.702 | 未测当前 | 未测当前 | 512/512（历史数据保留） |
| KV identical max | 32.760 cold | 2.131 | 未测当前 | 未测当前 | 512/512（历史数据保留） |

说明：
- ACLNN/GE baseline、KGE 均在当前运行时测量；历史稳定表保留对比；
- GE baseline 使用真实 GE baseline script；KGE+GE 使用 plan-driven adapter；KV 的 GE 执行与 KGE plan 分开；
- 共享/短 MoE 当前运行时 GE baseline 约 9–10.5ms；KGE+GE 4.8–8.8ms；
- GE 1M 按既定边界未测；Beam GE 仍为单 MatMul 无结构收益；
- 此前 2×2 历史稳定数值仍见前文/报告，当前表用于渐进式重构后同一运行时对照。


## 42. 补齐 2×2 未测 KV 场景与 AI4S 场景表

### KV 当前运行时补齐（FP32，GE exec 与 KGE plan 单列）
| 场景 | ACLNN baseline cold | KGE+ACLNN | GE baseline exec | KGE+GE exec | validation |
|---|---:|---:|---:|---:|---|
| KV identical sum | 33.168 | 4.097 | 0.838 | 0.950（另 plan≈1.02） | 512/512 |
| KV disjoint sum | 32.738 | 5.702 | 0.922 | 0.934（KGE plan 单列） | 512/512 |
| KV identical max | 32.760 | 2.131 | 0.860 | 0.925（KGE plan 单列） | 512/512 |

### AI4S 场景表（严格强 baseline，非弱 fallback）
| 场景 | 路径 / baseline | KGE+ACLNN | validation / 状态 |
|---|---|---:|---|
| NeuralOperator GNO 128/64 hidden16 | vectorized strong baseline cold/steady **0.657 / 0.550ms** | KGE C++ cold/steady **0.138 / 0.128ms**（4.8× / 4.3×） | max_err=0.0，ok |
| NeuralOperator GNO 512/256 hidden32 | vectorized strong baseline **1.408 / 1.296ms** | KGE C++ **0.677 / 0.438ms**（2.1× / 3.0×） | max_err=0.0，ok |
| NeuralOperator FNO NPU | torch_npu FFT path | 未接入 KGE | 算子边界：`torch.fft.fftshift` internal assert，未伪造结果 |
| OpenFold TriangleMultiplicationOutgoing fixture | CPU/NPU real module baseline：host/e2e 1.042/1.322ms | 未接入正式 primitive KGE plan | CPU-vs-NPU max_err=0.0，ok |
| OpenFold PairTransition fixture | CPU/NPU real module baseline：host/e2e 0.922/0.933ms | 未接入正式 primitive KGE plan | CPU-vs-NPU max_err=0.0，ok |
| OpenFold multi-protein [59,59,48,48,32,32] | individual 4.087ms / padded batch 1.290ms / grouped_by_length_prototype 2.650ms（triangle）；pair individual 2.105ms 最快 | 仅消融，不是正式 KGE plan | validation ok；负/边界证据 |
| MoE/Multi 1M GE | — | — | **未测**：GE 1M 大 MatMul 按既定边界不作为验收项（非遗漏） |

说明：AI4S 当前没有 GE 后端对照；GNO/OpenFold 的 KGE 路径是 ACLNN/C++ prototype；OpenFold 尚未完成正式 primitive RelationModule → ScenarioPlan 执行接入，因此不伪造 KGE grouped 结果。


## 43. 场景补齐：OpenFold 多蛋白完整表与 KV plan_ms

### OpenFold 多蛋白 variable-length 完整表（真实 fixture，NPU，FP32）
长度 `[59,59,48,48,32,32]`（6 proteins，3 length groups，max59）：

| 模块 | individual | padded_batch | grouped_by_length_prototype | validation |
|---|---:|---:|---:|---|
| TriangleMultiplicationOutgoing | 4.087ms | **1.290ms** | 2.650ms | ok |
| PairTransition | **2.105ms** | 3.155ms | 2.957ms | ok |

说明：`grouped_by_length_prototype` 仍为消融，不是正式 KGE plan；两模块最优策略不同（triangle padded batch 最优，pair individual 最优），需要 CostModel 在 formal PairModuleTemplate 实例组间选择。

### KV GE 当前运行时 plan_ms（单独列）
| 场景 | GE baseline exec | KGE+GE exec | KGE plan_ms |
|---|---:|---:|---:|
| KV identical sum | 0.838ms | 0.950ms | 1.020ms |
| KV disjoint sum | 0.922ms | 0.934ms | 1.367ms |
| KV identical max | 0.860ms | 0.925ms | 1.016ms |

### 当前仍明确标记边界的场景
- MoE 1M / 多塔 1M GE：按既定边界未测（不作为验收项，非遗漏）；
- NeuralOperator FNO NPU：真实记录 `torch.fft.fftshift` 算子边界失败；
- OpenFold 完整 AF2 pipeline：数据库/JAX/权重依赖边界，当前只做真实模块/fixture；
- OpenFold 正式 KGE primitive ScenarioPlan 执行接入：尚未完成，不伪造 grouped KGE 收益。


## 44. KV 场景：GE baseline 本身就是强路径

当前运行时 KV 对比：

| 场景 | ACLNN baseline | KGE+ACLNN | GE baseline exec | KGE+GE exec | KGE plan |
|---|---:|---:|---:|---:|---:|
| identical sum | 33.168 | 4.097 | **0.838** | 0.950 | 1.020 |
| disjoint sum | 32.738 | 5.702 | **0.922** | 0.934 | 1.367 |
| identical max | 32.760 | 2.131 | **0.860** | 0.925 | 1.016 |

结论：
- GE baseline 本身就是 batched `Gather + Reduce` 单图路径，设备执行已接近最优；KGE+GE 当前 exec 略慢/持平，且 KGE plan（1.0–1.37ms）单独存在，总账明显不如 GE baseline；
- ACLNN baseline 慢是因为 PyTorch 逐 relation 循环；不能用它对 GE baseline 判断后端优劣；
- KV 场景要体现 KGE 价值，必须同时满足：关系计划可摊销（snapshot 稳定、plan cache 命中）且 shared union 真正减少设备工作量；否则直接走 GE baseline 更优；
- 因此 KV 当前应归类为“GE 强 baseline 领先”，KGE+GE 收益不成立，不夸大。


## 45. OpenFold 正式 PairModuleTemplate ScenarioPlan 验证

新增 `cpp/kge/core/ai4s_pair_plan_cli.cpp`（`build_ai4s_plan_cli.sh`）与 `build_pair_scenario_from_lengths`：基于正式 `PairModuleTemplate` 将多蛋白长度 `[59,59,48,48,32,32]` 展开为 primitive relations 并生成合法 ScenarioPlan：

| 策略 | instances | primitives | groups | formal_pair_plan_verified |
|---|---:|---:|---:|---:|
| individual | 6 | 30 | 30 | 1 |
| grouped_by_length | 6 | 30 | 15 | 1 |
| padded_batch | 6 | 30 | 5 | 1 |

- 不同 nres 无 `padding_equivalent` contract 时禁止融合；padded 策略显式声明 padding contract；
- `bench_ai4s_openfold_multi.py` 已调用正式 checker 并输出 `formal_plan_verified_all=1`；
- 说明：执行仍使用真实 OpenFold PyTorch 模块做 fixture benchmark，不是 KGE C++/ACLNN primitive 执行器；`grouped_by_length_prototype` 保留为执行消融，正式计划校验通过。


## 46. KV/Beam plan artifact 接入 progressive verification

- `progressive_adapter.hpp` 新增 `scenario_fingerprint(ScenarioPlan)`；
- `kge_kv_runner --dump-kv-plan` 现在写入 `progressive_plan_verified / progressive_plan_fingerprint / progressive_primitives / progressive_groups`；`ge_kv_adapter.py` 对带 plan 的 KV 路径强制要求 `progressive_plan_verified=1` 并回传字段；真机复测：plan verified=1，GE validation 512/512；
- `kge_beam_runner --dump-backend-plan` 现在写入 `progressive_plan_verified / progressive_plan_fingerprint`；`ge_beam_adapter.py` 对带 backend plan 路径强制要求 verified=1；
- 至此 MoE/KV/Beam 的 GE lowering 入口均要求 progressive ScenarioPlan 校验，未验证/篡改 plan 会被拒绝。


## 47. OpenFold 真实模块接入 KGE C++/ACLNN primitive executor

新增 `cpp/adapters/ai4s/kge_openfold_runner.cpp`（`build_openfold.sh`）与 `scripts/bench_ai4s_openfold_aclnn.py`：
- 真实 OpenFold PairTransition primitive DAG：LayerNorm → Linear → ReLU → Linear → mask-mul；
- 真实 TriangleMultiplicationOutgoing primitive DAG：LayerNorm_IN → a/b gating projections（Linear/Sigmoid/Mul）→ Permute → batched MatMul → Permute → LayerNorm_OUT → Linear → Linear_g/Sigmoid/Mul；
- 全部使用 ACLNN FP32 算子（MatMul/Cat/Relu/Sigmoid/Permute/LayerNorm/Mul），并通过 progressive PairModule ScenarioPlan 校验；
- 权重/输入来自 OpenFold 真实 `features.pkl` fixture；与真实 OpenFold PyTorch 模块输出严格对比。

真机 NPU 结果（fixture N=59，c_z=16，c_hidden=8）：
| 模块 | KGE C++/ACLNN steady E2E | reference max_err | validation | progressive verified |
|---|---:|---:|---|---|
| PairTransition | **0.9515ms** | **0.0** | ok | 1 |
| TriangleMultiplicationOutgoing | **2.0017ms** | **0.0** | ok | 1 |

说明：这是真实 OpenFold primitive 经 C++/ACLNN 执行并通过 progressive ScenarioPlan 校验；完整 AF2 pipeline 仍受数据库/JAX 边界限制；generic interpreter 抽象仍可继续泛化，但 PairTransition/Triangle 两条真实模块执行已打通。


## 48. OpenFold 多蛋白 variable-length 真实 C++/ACLNN 执行

新增 `scripts/bench_ai4s_openfold_multi_aclnn.py`，使用 C++ batch+mask runner 真实执行 `[59,59,48,48,32,32]` 六个蛋白的 individual / grouped_by_length / padded_batch 三种正式 ScenarioPlan 策略，并与真实 OpenFold PyTorch 模块逐蛋白对比：

| 模块 | 策略 | groups | C++/ACLNN E2E（各 group steady 之和） | max_abs_err | validation |
|---|---|---:|---:|---:|---|
| PairTransition | individual | 6 | 5.772ms | 1e-8 | ok |
| PairTransition | grouped_by_length | 3 | 4.689ms | 1e-8 | ok |
| PairTransition | padded_batch | 1 | **1.017ms** | 1e-8 | ok |
| TriangleMultiplicationOutgoing | individual | 6 | 16.181ms | 1e-8 | ok |
| TriangleMultiplicationOutgoing | grouped_by_length | 3 | 8.677ms | 1e-8 | ok |
| TriangleMultiplicationOutgoing | padded_batch | 1 | **5.524ms** | 1e-8 | ok |

- 三种策略均通过真实 C++/ACLNN batch+mask 执行与 validation；
- padded_batch 在当前负载/设备下最快（launch 合并收益大于 padding waste）；
- 说明：E2E 是各 group 在 C++ runner 内 steady 执行时间之和；完整 AF2 pipeline 仍受数据库/JAX 边界限制。


## 49. 纠正 OpenFold 场景表格式：baseline / KGE+ACLNN / KGE+GE

上一节仅列了 KGE C++/ACLNN 三个策略，不符合我们统一的 **baseline vs KGE+ACLNN vs KGE+GE** 对比格式，已纠正如下（OpenFold GE backend 尚未接入，KGE+GE 明确标记未测）：

| 模块 | 策略 | OpenFold PyTorch/torch_npu baseline（CPU+NPU） | KGE+ACLNN C++ batch runner | KGE+GE | validation | KGE+ACLNN vs baseline |
|---|---|---:|---:|---:|---|---:|
| PairTransition | individual | 2.105ms | 5.772ms | 未接入/未测 | 1e-8，ok | 0.36× |
| PairTransition | grouped_by_length | 2.957ms | 4.689ms | 未接入/未测 | 1e-8，ok | 0.63× |
| PairTransition | padded_batch | 3.155ms | **1.017ms** | 未接入/未测 | 1e-8，ok | **3.10×** |
| TriangleMultiplicationOutgoing | individual | 4.087ms | 16.181ms | 未接入/未测 | 1e-8，ok | 0.25× |
| TriangleMultiplicationOutgoing | grouped_by_length | 2.650ms | 8.677ms | 未接入/未测 | 1e-8，ok | 0.31× |
| TriangleMultiplicationOutgoing | padded_batch | 1.290ms | 5.524ms | 未接入/未测 | 1e-8，ok | 0.23× |

说明：
- baseline 为真实 OpenFold PyTorch/torch_npu 模块在 fixture 多蛋白上的 CPU+NPU 执行时间；
- KGE+ACLNN 为当前 C++ ACLNN batch+mask runner 的各 group steady E2E 之和；
- 两者测量边界仍有差异（baseline Python 调用 vs C++ per-group steady），当前表为调试/验证阶段数据，不能夸大收益；
- 结果说明：PairTransition padded_batch 下 KGE C++ 收益明显，但 Triangle 当前 C++ ACLNN handler 组合更慢（多算子/permute/同步开销），不能把该 C++/ACLNN prototype 与 PyTorch/torch_npu 成熟执行栈的差异当作 Host 编排收益结论；core 评测应使用同一后端比较 individual/grouped/padded 关系策略，或等 OpenFold GE backend 接入后用同口径 2×2 对比；
- OpenFold GE 后端尚未接入，KGE+GE 明确标为未测；完整 AF2 pipeline 仍为边界。


## 50. OpenFold 多蛋白对比格式补齐：KGE-LANG + PyTorch / ACLNN baseline / KGE-LANG + ACLNN

按反馈把 baseline 口径拉齐并增加 ACLNN baseline：

- **PyTorch/torch_npu baseline（无 KGE）**：每个蛋白单独执行真实 OpenFold 模块；
- **KGE-LANG + PyTorch/torch_npu**：同一真实 OpenFold PyTorch/torch_npu 后端上执行 KGE 关系策略（individual / grouped_by_length / padded_batch）；
- **ACLNN baseline（无 KGE）**：C++/ACLNN 逐蛋白直接执行（individual 策略，未经 KGE 关系分组/批处理）；
- **KGE-LANG + ACLNN**：C++/ACLNN batch+mask runner + formal ScenarioPlan/strategy；
- **KGE-LANG + GE**：OpenFold GE backend 尚未接入，明确标注未测。

| 模块 | KGE 策略 | PyTorch/torch_npu baseline（无 KGE） | KGE-LANG + PyTorch/torch_npu | ACLNN baseline（无 KGE） | KGE-LANG + ACLNN | KGE-LANG + GE | validation |
|---|---|---:|---:|---:|---:|---|---:|
| PairTransition | individual | 2.105ms | 2.105ms | 5.772ms | 5.772ms | 未接入/未测 | ok |
| PairTransition | grouped_by_length | 2.105ms | 2.957ms | 5.772ms | 4.689ms | 未接入/未测 | ok |
| PairTransition | padded_batch | 2.105ms | 3.155ms | 5.772ms | **1.017ms** | 未接入/未测 | ok |
| TriangleMultiplicationOutgoing | individual | 4.087ms | 4.087ms | 16.181ms | 16.181ms | 未接入/未测 | ok |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.087ms | 2.650ms | 16.181ms | 8.677ms | 未接入/未测 | ok |
| TriangleMultiplicationOutgoing | padded_batch | 4.087ms | **1.290ms** | 16.181ms | 5.524ms | 未接入/未测 | ok |

说明：
- 同一组 module+strategy 下，KGE-LANG + PyTorch 与 KGE-LANG + ACLNN 各自使用对应后端；ACLNN baseline 是逐蛋白 individual 的 ACLNN 直接执行；
- 所有 validation 通过（max_err≤1e-8）；
- 后端实现差异仍然存在（PyTorch/torch_npu 成熟栈 vs C++/ACLNN prototype），所以性能结论必须按同后端列比较：KGE-LANG+PyTorch vs PyTorch baseline，以及 KGE-LANG+ACLNN vs ACLNN baseline；跨后端只作为参考；
- 当前 KGE+PyTorch padded_batch 对 Triangle 最优（1.290ms vs 4.087ms）；KGE+ACLNN padded_batch 对 Pair 最优（1.017ms vs 5.772ms）；
- KGE+GE 尚未接入，明确未测。


## 51. 同后端收益 vs 跨后端覆盖：OpenFold 多蛋白当前运行复测

同轮运行（FP32，CPU+NPU，validation 全部通过）：
| 模块 | 策略 | PyTorch/torch_npu baseline（无 KGE） | KGE-LANG+PyTorch/torch_npu | 同后端 PyTorch 收益 | ACLNN baseline（无 KGE） | KGE-LANG+ACLNN | 同后端 ACLNN 收益 |
|---|---|---:|---:|---:|---:|---:|---:|
| PairTransition | individual | 2.116ms | 2.116ms | 1.00× | 3.797ms | 3.797ms | 1.00× |
| PairTransition | grouped_by_length | 2.116ms | 1.609ms | 1.32× | 3.797ms | 4.062ms | 0.93× |
| PairTransition | padded_batch | 2.116ms | **0.873ms** | **2.42×** | 3.797ms | **0.711ms** | **5.34×** |
| TriangleMultiplicationOutgoing | individual | 4.326ms | 4.326ms | 1.00× | 9.950ms | 9.950ms | 1.00× |
| TriangleMultiplicationOutgoing | grouped_by_length | 4.326ms | 2.759ms | 1.57× | 9.950ms | 7.016ms | 1.42× |
| TriangleMultiplicationOutgoing | padded_batch | 4.326ms | **1.326ms** | **3.26×** | 9.950ms | **4.815ms** | **2.07×** |

跨后端覆盖：
- ACLNN 已覆盖 PairTransition/Triangle（formal template/ScenarioPlan/interpreter/ACLNN handlers，validation max_err≤1e-8）；
- GE 尚未接入 OpenFold pair/triangle，覆盖矩阵标记未覆盖；
- PyTorch 与 ACLNN 之间性能差异不作框架收益结论，仅作后端执行实现差异/场景覆盖参考。
