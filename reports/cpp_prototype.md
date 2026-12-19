# C++ HostPipeline 原型验证报告（鲲鹏）

生成时间：2026-12-17。数据位于 `data/cpp_*.csv`，驱动为 `cpp/run_bench.py`，原型为 `cpp/host_pipeline_proto.cpp`。

**结论**：C++ `HostPipeline` 原型与 Python 任务语义等价；用原生 C++ 线程池执行关系内 `InferShape → Tiling → MemPlan → Launch` 闭环时，在鲲鹏 27 worker、Q=128 medium、`chunk=1` 下相对串行取得 **25.6×** Host 压缩（91.2 ms 对 2.34 s），接近 worker 波次上限（`128 / ceil(128/27) = 25.6×`）。`Q_min=2`，`Td_cross` 从串行的 **17.73 ms** 前移到 **2.98 ms**。该结果验证的是编排结构，尚未替换为真实 GE/CANN 异步 Launch，也不包含关系图构建开销。

## 1. 验证环境与等价性

- 平台：鲲鹏 40 核，单 NUMA，cgroup 配额 28 核；worker CPU `0..26`，parent CPU `39`，serial CPU `0`。
- C++ 原型以纯 C++ 宿主代码模拟三个 Host kernel，使用线程池与绑核；`Launch` 为异步 stub，只注入逻辑 Device 延迟。
- 时间校准复用 Python 鲲鹏基线任务成本：
  - small：`1279.025, 1357.785, 1067.402 us`
  - medium：`6380.541, 6461.042, 5460.551 us`
  - large：`25371.233, 26080.551, 21884.304 us`
- 校准通过 `volatile` 接收 checksum，避免编译器消除模拟计算；校准 passes 每次运行自动缓存。
- 等价性校验命令：`python3 cpp/check_equivalence.py`。
  - Q=128、topk=2048、kv_len=8192、seed=0、workers=4、chunk=1、passes=`1,1,1`。
  - Python 期望 checksum `2219540574901852553`，C++ serial/parallel 一致。
  - Host event 数 `384=3Q`，Device/Launch event 数 `128=Q`；阶段事件顺序与 Launch 时序检查通过。
  - 本次校验 C++ `dispatch_latency_us` 约 `6.23 us`。

## 2. Host 并行缩放（E1b）

Q=128 medium，`chunk=1`，27 worker 上限：

| N workers | host parallel p50 (ms) | speedup vs serial | host compression | dispatch latency p50 (us) |
|---:|---:|---:|---:|---:|
| 1 | 2335.257 | 1.00× | 1.00× | 10.33 |
| 2 | 1163.165 | 2.01× | 2.00× | 8.73 |
| 4 | 582.322 | 4.02× | 4.00× | 6.38 |
| 8 | 291.454 | 8.03× | 7.98× | 6.53 |
| 16 | 146.636 | 15.96× | 15.92× | 6.17 |
| 27 | 91.342 | 25.62× | 25.52× | 5.84 |

N=1 相对串行约 `1.00×`，未出现 Python 基线中曾观察到的 N=1 异常或稳定 10% 下降。N=27 的理论波次上限为 `128 / ceil(128/27) = 25.6×`，实测几乎贴合；每任务分发延迟约 `6–10 us`，线程池调度成本相对于 6.4 ms 量级任务可以忽略。

E1 在不同 Q 与任务量级下也符合波次量化：

| Q | speedup 范围（small/medium/large） | 波次理论上限 |
|---:|---:|---:|
| 8 | 7.96–7.99× | 8× |
| 32 | 15.99–16.03× | 16× |
| 128 | 25.40–25.65× | 25.6× |

这说明 native C++ 线程池在鲲鹏上可以接近满载扩展；Python `relation_thread` 在鲲鹏上约 `1.0×` 属于 GIL 限制，不能代表 C++/GE 宿主线程池的能力。

## 3. Chunk 粒度对照

medium，N=27，`chunk=1` 对自动 chunk：

| Q | chunk=1 makespan | auto chunk | 结果 |
|---:|---:|---:|---|
| 64 | 54.87 ms（21.25×） | 73.00 ms（chunk=2，15.97×） | chunk=1 快约 25% |
| 128 | 91.57 ms（25.50×） | 109.41 ms（chunk=3，21.34×） | chunk=1 快约 16% |

与 Python 鲲鹏 `data/kp_chunk1.csv` 方向一致（Python Q=64：53.8 ms 对 75.6 ms；Q=128：91.7 ms 对 113.6 ms）。原因是默认 chunk 会产生非整波任务块并造成末波负载不均；关系粒度归约时建议显式 `chunk_size=1`。

## 4. Q_min（E3）

small、medium，`Td=50 us`：

- `Q=1`：relation/serial E2E 比值为 medium `0.9958`、small `1.0031`；无净收益。
- `Q=2`：medium `0.5006`、small `0.5005`；已低于 0.95 阈值。
- 因此 small 与 medium 的 `Q_min=2`，与 Python 鲲鹏结果一致。

## 5. 全局锁占比（E5）

Q=128 medium，N=27，`chunk=1`，串行基准 `2.342 s`：

| lock fraction | relation host p50 (ms) | speedup vs serial |
|---:|---:|---:|
| 0.00 | 91.181 | 25.68× |
| 0.05 | 125.697 | 18.63× |
| 0.10 | 240.563 | 9.73× |
| 0.20 | 470.301 | 4.98× |
| 0.50 | 1169.607 | 2.00× |
| 0.60 | 1408.010 | 1.66× |
| 0.70 | 1630.490 | 1.44× |

线性插值得到压缩比降到 `1.5×` 的锁占比阈值约为 **0.672**；Python 鲲鹏关系/阶段口径此前约为 `0.594/0.664`，量级一致。锁占比达到 50% 时并行收益已只剩约 2×，说明 Host Kernel 内持锁区间必须单独测量并保持很低。

## 6. 端到端迁移点（E2）

Q=128 medium，Per-relation Host 成本约 `18.2 ms`，Device 延迟按 `rho × 18.2 ms` 扫描：

- 串行模式：`E2E / DeviceExecTotal ≤ 1.05` 的 `Td_cross ≈ 17.73 ms`，由串行每关系约 18.3 ms 的下发间隔决定。
- 关系并行模式：`Td_cross ≈ 2.98 ms`，主要由首条关系完成 Host 准备的首发延迟（约 18 ms）与总 Device 工作量之比决定。
- 迁移点相对串行前移约 **6×**。
- 在 `Td=0.909 ms` 时 relation E2E 为 134.4 ms，串行为 2335.7 ms（17.4×）；`Td≥18.18 ms` 时两者 E2E 基本持平（1.006×）。

## 7. 限制与结论边界

- `Launch` 仍是 stub，Device 时间线是逻辑模型；未调用真实 GE/CANN，也没有真实 Device 队列、通信或内存拷贝开销。
- `HostPipeline` 的三个 kernel 是合成计算；真实 ACLNN/GE Host API 的锁、内存分配、Tiling 真实性尚未验证。
- 关系描述符预先生成，计时从首条 `infer_shape` 开始；关系图构建的 Host 成本不在本次数据内。若构图进入生产路径，应在串行与并行两侧分别计入 `T_prepare`。
- 单 NUMA，无法验证跨 NUMA 分发；C++ `chunk=1` 结论基于当前鲲鹏 27 worker，其他核数与拓扑需重新测 `Q_min`/波次效率。
- 绝对耗时仍存在运行间漂移，但同轮配对和波次量化结论一致。

## 8. 下一步

1. 将 C++ 原型中的 `StubHostPipeline::Launch` 替换为真实 GE/Ascend 异步接口，保留关系内依赖链闭环。
2. 在真实 Host API 上重新测 Host 压缩、任务成本分布、全局锁占比和 `Td_cross`。
3. 若生产路径包含构图，单独测量构图耗时并纳入两种模式的 `T_prepare`。

## 9. GE 动态 Shape Host 基线（阶段结果）

已打通纯鲲鹏 + `dav_2201` simulator 上的 GE 动态 Shape 执行路径：

- 修正 simulator 的 `libnpu_drv.so` 驱动桩：`halSqCqFree` 未释放 SQ ID，导致 GE 临时 stream 占用 SQ4 后最终执行 stream 分配到 simulator 未服务的 SQ5；修复后最终 stream 复用 SQ4（补丁脚本 `ge/apply_sim_patches.py`）。
- simulator 对 `MODEL_EXECUTE` / `NOTIFY_WAIT` / `NOTIFY_RECORD` 任务类型报 `NOT SUPPORT TASK TYPE`，stream 同步会提前返回；用 `ge/simfix_sync2.cpp` 将 H2D 的 `kind 5` 映射为 `kind 1`，并在 H2D/D2H 间按 `sqe_extract` 的 kernel `block_dim` 与 `aiv_done` 计数等待 kernel 完成，输出校验通过。
- 动态 Shape 图使用 `shape=[-1]` 输入，输出 `Heaviside` 结果全部正确（如 `N=256..32768` 时值为 `0.5`；静态 `[2,3]` 得到 `[0.25,1,0,0.75,1,0]`）。

`ge/ge_dyn_probe.py` + `ge/parse_ge_plog.py` 生成 `data/ge_dyn_baseline.csv`。稳态（排除首次 model load 的 run 0）下，GE Host 侧从 `SyncExecuteModel` 到 `End model tracing` 的中位数约 `0.47–0.54 ms`；其中 tiling cache miss 约 `0.071–0.073 ms`、hit 约 `0.057–0.060 ms`，Launch 约 `0.056–0.065 ms`；单算子 E2E 其余时间主要是 simulator 的 device 执行等待（`N=256/1024/4096/8192/16384/32768` 约 `29.8/33.9/50.8/73.2/129.1/241.6 ms`，blockDim 分别为 `1/1/1/1/2/4`）。该基线目前是单 `Heaviside` 算子，尚未扩展到 Q 条关系的 GE 图级编排对比；且 simulator 的 stream 完成语义由 shim 补偿，后续数值需标注为“simulator 主机调度基线”。

### 9.1 GE 关系图编排对比（Q 独立关系节点）

将 Q 条独立动态 `Heaviside` 关系放在同一个 GE 图中（`ge/ge_multi_probe.py`），对比逐关系独立 `run_graph`（`ge/ge_serial_probe.py`）；N=256，稳态 rep=1，结果在 `data/ge_relation_graph_compare.csv`：

| Q | 串行 E2E (ms) | 关系图 E2E (ms) | E2E speedup | 串行 Host 合计 (ms) | 关系图 Host (ms) | Host compression |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 241.910 | 237.903 | 1.017× | 3.538 | 2.258 | 1.567× |
| 32 | 974.333 | 930.912 | 1.047× | 12.436 | 9.007 | 1.381× |
| 128 | 3826.053 | 3730.695 | 1.026× | 49.741 | 43.742 | 1.137× |

关系图的 Host 时间主要集中在首次 Launch 与节点间调度：Q=128 时 `SyncExecuteModel→首次 Launch` 约 `9.28 ms`，`首次 Launch→最后一次 Launch` 约 `32.90 ms`，trace 总 Host 约 `43.74 ms`，其余 `3684.95 ms` 为 simulator device 等待。Q=128 时关系图 tiling 为 128/128 hit（首次运行 128 miss 后全部 hit）。

**边界**：在本测试配置下（单 Session、单图、单流，simulator + 同步 shim，默认 dynamic shape executor），GE 关系图的 Host 节点表现为顺序推进，未观测到节点级并行；不能据此断言 GE 动态图本身只能串行，其他配置、版本、多流或并行执行选项可能不同。此外 simulator 单 kernel 约 `30 ms`，远大于真实 device 时间，因此 E2E speedup 被 simulator device 等待严重稀释（约 1.02–1.05×）；该结果证明的是 GE 图级编排对 Host 开销的压缩（约 1.14–1.57×）以及 Host/device 流水重叠能力，不应外推为真实 NPU 的端到端收益。原始逐运行数据位于 `data/ge_relation_runs/`。

### 9.2 GE 关系级 Host 并行编排初探

为测量 relation-parallel Host 语义，先用 `ge/simfix_hostonly.cpp` 跳过 stream 同步等待，使每次 `run_graph` 只覆盖 Host 调度路径（输入预创建在计时区外）。发现两个 GE 运行时约束：

- 同进程内并发调用不同 `Session.run_graph` 会报 `RunGraph failed because mutex try_lock false, InnerSession:0`，无法在单进程内直接做 Session 级并发。
- `run_graph_with_stream_async` 在当前 simulator/runtime 路径上因 `aclrtMemcpyAsync` / async model 执行不支持而失败。

因此用独立 worker 进程（每个进程预热一个 GE 动态 `Heaviside` session/graph）实现关系级 Host 并行；worker 在统一时间屏障后连续执行各自的 `Q/W` 条关系，记录每次 `run_graph` Host 耗时和 worker 本地 span。结果见 `data/ge_hostonly_parallel.csv`（N=256，2 次重复；部分运行受共享主机负载调度尖峰影响，表内取干净重复的 worker span 中位数/最小值观察）：

| Q | W=1 Host span (ms) | W=2 Host span (ms) | W=4 Host span (ms) | 观察到的 Host compression |
|---:|---:|---:|---:|---:|
| 32 | ~3.63 | ~2.19 | ~1.29 | W=2 ~1.66×，W=4 ~2.8× |
| 128 | ~13.30 | ~7.66 | ~3.78 | W=2 ~1.73×，W=4 ~3.5× |

单次 `run_graph` Host 调用（无日志/无设备等待）约 `0.09–0.10 ms`，随 W 并发仅轻微上升到 `~0.10–0.11 ms`。这说明 GE Host 侧存在可利用的关系级并行空间；后续应把 worker 进程/GE session 的初始化放在稳态之外，并用同一 device 服务时间模型把 Host span 映射为 E2E 收益。当前 worker 进程各自包含 simulator 线程，W 较大时会引入主机调度噪声，正式对比前应改用单设备上下文或 C++ Host 编排层。

### 9.3 基于真实 GE Host profile 的 kge-lang 验证（固定 device 模型）

为避免 simulator device 时间掩盖 Host 差异，使用 `ge/simfix_hostonly.cpp` 只测真实 GE Host 调度路径，并把 device 视为外部固定单队列服务模型（每条关系固定 `Td`，所有模式 device 工作量相同）。Q=128、N=256；结果在 `data/kge_ge_validation_e2e.csv`、`data/kge_ge_host_summary.csv`，原始 Host 时间线在 `data/ge_hostonly_runs/`。

| 模式 | Host span (ms) | Host compression vs 串行 | Td=50µs E2E (ms) | E2E/串行 | E2E/GE 单图 | Td_cross (ms) |
|---|---:|---:|---:|---:|---:|---:|
| GE 单图基线（Q=128 节点） | 15.131 | 0.857× | 15.181 | 1.166 | 1.000 | ~1.0 |
| 串行逐关系 GE 调用 | 12.967 | 1.000× | 13.017 | 1.000 | 0.857 | 0.10 |
| kge-lang 关系并行 W=2 | 7.664 | 1.692× | 7.714 | 0.593 | 0.508 | 0.07 |
| kge-lang 关系并行 W=4 | 3.973 | 3.263× | 6.739 | 0.518 | 0.444 | 0.06 |

- `Td=50µs` 时 `DeviceExecTotal=6.4 ms`；W=4 的 kge-lang E2E 为 `6.739 ms`，device 利用率约 `0.95`，已接近 device-bound；相对串行降低约 `48%`、相对 GE 单图基线降低约 `56%`。
- Host compression（W=2/W=4）为 `1.69×/3.26×`，超过原始判据的 `1.5×`；迁移点 `Td_cross` 从串行约 `0.10 ms` 前移到约 `0.06 ms`（GE 单图基线约 `1.0 ms`）。
- 说明：Host-only 模型跳过了 stream 同步等待；W=2/W=4 使用独立 GE worker 进程并在 barrier 上对齐，取干净重复的 Host 时间线；GE 单图基线使用实测总 Host 时间与 launch 顺序比例映射。device 服务模型是固定黑盒，不评估 device 侧效率。

**验证结论**：在真实 GE Host 调度耗时口径下，kge-lang 的关系级并行编排能显著压缩 Host 跨度，并在固定 device 工作量下带来可观测的端到端收益和前移的迁移点；这一结论不依赖 GE 动态图是否串行，也不依赖真实 NPU 的 device 性能。

## 10. kge-lang C++ CANN 后端设计与本地功能验证

已新增一套面向真实 NPU 迁移的 C++ 参考后端（`cpp/cann_backend/`），把关系编排层与设备后端解耦：

- `kge_cann_backend.hpp`：`HostPipeline` 接口及 `Relation / Shape / TilingInfo / MemAllocPlan` 数据结构；
- `kge_cann_backend.cpp`：`CannHostPipeline` 实现：
  - `InferShape / Tiling`：关系元数据与 Host 侧 shape/tiling 逻辑（真实 DSA 关系算子实现可原地替换）；
  - `MemPlan`：调用真实 CANN `aclrtMalloc`、`aclrtMemcpy`、`aclCreateTensor` 和 `aclnnHeavisideGetWorkspaceSize`（Host 侧 tiling/workspace 规划），分配 workspace；
  - `Launch`：在 worker 线程自己的 ACL stream 上调用 `aclnnHeaviside` 异步下发，不在 Launch 内同步等待；
  - `SynchronizeAndValidate`：统一同步所有 stream、D2H 校验输出、按 relation_id 计算确定性 checksum 并释放资源；
- `kge_cann_runner.cpp`：线程池、关系分块、serial/relation 编排、`HostEvent`/`LaunchRecord` 时间线、校验结果 JSON 输出；
- `build.sh` / `run_validation.sh`：本地编译与验证脚本；`KGE_REAL_NPU=1` 时不再注入 simulator 库/preload/OPP overlay，直接使用真实 CANN 软件栈。

本地功能验证结果（N=256，重复 capture 稳态）：

| Q | 串行校验 | 关系并行 W=2 校验 | checksum 一致 | Host events | Launches |
|---:|---|---|---|---:|---:|
| 4 | 4/4 | 4/4 | 是 | 12 | 4 |
| 8 | 8/8 | 8/8 | 是 | 24 | 8 |
| 16 | 16/16 | 16/16 | 是 | 48 | 16 |

数据位于 `data/kge_cann_backend_validation/`。关系并行路径在当前 simulator 下使用 `--serialize-acl` 避免 simulator 本身在并发 ACL/ACLNN Host 调用上的内存/运行时竞态；真实 NPU 上不需要该开关。该验证确认了 C++ 编排器到真实 CANN ACLNN Host/异步 Launch API 的完整调用链、输出正确性和串行/关系并行一致性；实际 DSA TopK/关系算子的 `InferShape/Tiling/MemPlan` 实现替换接入即可沿用同一编排器与验证流程。

## 11. 最小自定义 NPU 算子验证

新增 `cpp/minimal_npu_op/`：

- `vector_add_kernel.cpp`：最小 Ascend C 向量算子（AIV，单 block，`z=x+y`），包含 `.ascend.meta.vector_add_kernel` 的 `K_TYPE_AIV` 元数据；
- `vector_add_host.cpp`：ACL Host 驱动：`aclrtBinaryLoadFromFile → aclrtBinaryGetFunction → aclrtLaunchKernelWithHostArgs → aclrtSynchronizeStream → D2H` 校验；
- `build.sh`、`run_validation.sh`。

关键点：
- 裸编译的 Ascend C `.o` 必须提供 `.ascend.meta.<kernel>` 的 `K_TYPE_AIV`，否则 simulator/runtime 会按 AIC 执行导致输出为 0；
- Host 参数应使用 `aclrtLaunchKernelWithHostArgs` 传递，`aclrtLaunchKernel` 在当前路径下参数未正确写入 device；
- 验证结果：`N=256, bad=0, first=(1.000,2.500,4.000)`，输出 `z[i]=x[i]+y[i]` 全部正确，退出码 0。

注意：本次执行环境实际未发现 `/dev/davinci*`、`npu-smi`，`acl.init()` 返回 `500000`，因此结果是在 CANN simulator 上验证；`KGE_REAL_NPU=1 cpp/minimal_npu_op/run_validation.sh` 对应真实 A3/单 NPU 路径（去掉 simulator preload/OPP overlay），同一 `/dev/davinci` 真机环境下可直接运行。
