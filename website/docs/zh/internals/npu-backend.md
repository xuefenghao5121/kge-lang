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
| 持久化 artifact cache | 进程内 LRU `ArtifactCache` 接入 prepared `MoEDeviceBinding`；`DiskArtifactCache` 缓存 lowered backend plan | binding/plan artifact 统一复用 | 真机 artifact_cache entries=1/bytes=704，Disk hit 0→1，校验 5120/5120 |
| BackendPlan IR | `lower_backend_plan`、JSON/DOT、`--dump-backend-plan` | 明确 planner→backend 边界 | 已实现 |
| Buffer slot / 异步 | schedule slot；distinct-expert 与同 expert 多组均异步单次 sync；重复 expert 分配 ExtraSlot（≤4/专家、≤512MB，超限回退同步） | 去掉每 group sync | 已实现；共享权重 full reference check 3072/3072 通过 |
| 多 stream/event | schedule 分配 group→stream；`--execution-streams N` 创建 aux stream 并统一 join | 更多 Host/Device 重叠基础 | 已实现 stream 分配/join；reused-slot event 依赖待扩展 |
| KV/Beam 统一 contract | KV/Beam 接入 capability/backend plan/dump/artifact cache/budget；GE capability 显式回退 | 全场景后端可插拔 | 已实现 contract；KV/Beam GE 执行 adapter 待扩展 |
| Shape 特化缓存 | fingerprint 缓存 lowered backend plan 与 GE AIR graph | 避免重复图构建/特化 | 已实现 AIR graph cache（hit 0→1，build 43→34ms）；session 编译/加载持久缓存待做（load 仍约 10s） |
| Artifact 预算 | metadata+artifact 超限 fail-closed | 后端内存可控 | `--backend-budget-bytes` 已验证 |
| 诊断/golden | plan/backend JSON/DOT/fingerprint 测试 | 回归/调试可见性 | 已实现 |
| 离线策略 profile | `policy_profile.hpp` + `--policy-profile PATH` 加载 planner/cost/physical tile/KV/backend/cache/budget 默认值 | 消除硬编码阈值，按目标机/后端切换策略 | 已实现；真机 shared workload 验证 `physical_group_rows=128` |

- 详见 `reports/backend_contract_validation.md` 与 `test_backend.cpp`。

## 边界

- `kge_moe_runner` 与 `kge_kv_runner` 需要真机 NPU；纯 CPU 容器无法运行 ACL 设备内核。
- 数值校验依赖负载参考数据与容差；务必检查 `validation_ok`、`max_abs_err` 与 checksum。
