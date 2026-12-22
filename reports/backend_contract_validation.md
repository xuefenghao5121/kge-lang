# Backend Contract、GE 适配、Artifact Cache 与计划调度验证

验证时间：2026-12-22，真机 NPU `Ascend910_9362`，CANN 9.2.0。

## 1. 实现内容

- **Backend Contract / Registry（`cpp/qwen_host_orch/backend.hpp`）**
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
- **Plan-level Schedule / Buffer Lifecycle（`cpp/qwen_host_orch/execution_schedule.hpp`）**
  - `build_schedule()` 为 groups 分配 buffer slot、统计 peak_rows/peak_bytes/double_buffered_groups，并生成确定性 plan fingerprint；
  - `plan_to_json()` / `plan_to_dot()` 输出执行计划与调度，供 golden/fixture 和排查使用；
  - MoE runner JSON 输出 `backend/backend_reason/schedule_slots/schedule_peak_rows/schedule_peak_bytes/schedule_fingerprint`。

## 2. 单测

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_backend.cpp -o /tmp/kge-test-backend && /tmp/kge-test-backend
```

结果：

```text
PASS: backend capability, artifact cache, differential check, schedule, plan dump
```

覆盖：GE BF16 能力不足回退 ACLNN、GE FP32 选中、无 capable backend fail、LRU 条目/字节/oversized/失效、float/BF16 differential 检出、schedule slot/peak 统计、fingerprint 确定性、DOT/JSON 输出。

## 3. 真机验证（short MoE，1024 tokens，111 关系）

### Backend capability

```bash
./cpp/qwen_host_orch/kge_moe_runner \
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


## 12. Persistent GE Worker C++ 接入验证

`kge_moe_runner --backend ge --mode relation_exec --planner decision` 已接入 C++ `GeWorkerClient`：

- runner 自动启动 `scripts/ge_backend_worker.py`（Unix socket）；
- 将 `ExecutionPlan` groups/reads 转为 worker `moe_plan` 请求，BF16 host 输入/权重转 FP32，返回 group 输出并按 writes 回填校验；
- 真机 short MoE 验证：`validation=1024/1024`，`max_abs_err=0.009891`，`valid=1`，`groups=4`；
- 当前性能：`plan_ms=0.035ms`、`startup_ms=4808ms`、`host_submit/e2e=15782ms`（每次请求经 socket 发送 164MB FP32 权重并由 Python `Tensor(list)` 构造，属于 PoC 数据面瓶颈；不是 KGE+GE 最终性能）；
- 下一步必须把权重/输入/输出改为常驻 device tensor + 共享内存/一次性绑定，只在 prepare/快照变化时上传，再测稳态 GE 性能。


### 12.1 Worker bind/run 数据面优化

- 新增 `moe_bind`：将 groups/输入/权重一次性上传并构造 device tensor，缓存 GE Session + device inputs；
- 新增 `moe_run`：只发送 key，复用常驻 device inputs 执行，返回输出；
- 真机 short MoE（2 iters）：`validation=1024/1024`、`max_abs_err=0.009891`、`graph_cache_hit=1`；
- `host_submit/e2e` 从 15782ms 降至 2364ms（约 6.7×），但输出 `to_host()`/Python 数据序列化仍是主要瓶颈；下一步需要共享内存/设备输出直读。
