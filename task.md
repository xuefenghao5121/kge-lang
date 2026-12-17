下面是一份 **4 周、4 个里程碑、可直接排期的纯 x86 原型验证任务路书**。原型只验证一件事：**Host 侧以“关系”为单位批量并行完成 InferShape/Tiling/内存规划准备，能否显著压缩逐算子串行下发时间，并把端到端从 Host Bound 推向 Device Bound**。不依赖 CANN/TIGA 编译器，不跑 NPU，不实现完整 DeepSeek；用**合成 DSA TopK 关系 + Host 任务模拟 + 异步 Device 延迟注入**完成验证。

---

## 1. 目标、边界与成功判据

**目标**
- 在 x86 多核上对比 `serial`、`stage-parallel`、`relation-parallel` 三种 Host 编排模式；
- 测量 Host 下发压缩比、端到端随 Device 延迟的迁移点、关系级并行的净收益阈值 \(Q_{\min}\)；
- 输出可迁移到鲲鹏 + GE 的最小接口设计。

**边界**
- 不调用 GE、不跑 Ascend C、不移植 TIGA 编译器；
- 关系描述符用 JSON/Python 数据结构模拟，承载 TIGA 风格的 `relation + reducer` 语义；
- Device 执行用独立线程队列 + 固定/随机延迟模拟，端到端按流水线时间线计算，不用简单 `max` 近似。

**成功判据**
- \(Q=128\)、TopK=2048、中等任务成本下，阶段并行 Host 压缩比 ≥ **1.5×**；
- \(T_d=50\mu s\) 时端到端降低 ≥ **10%**，或迁移点相对串行前移 ≥ **15%**；
- 给出 \(Q_{\min}\) 净收益阈值曲线，且 \(Q_{\min}\) ≤ 算法团队估计的实际每批关系数；
- 报告明确回答：压缩多少、迁移点是否前移、净收益阈值、回退阈值、迁移到 GE/鲲鹏的最小接口。

---

## 2. 组织、资源与节奏

**角色投入（约 2 FTE × 4 周）**

| 角色 | 投入 | 职责 |
|---|---:|---|
| TL | 0.2 FTE | 范围冻结、接口评审、Go/No-Go 决策 |
| 系统工程师 | 0.3 FTE | x86 环境、绑核/调频、NUMA 记录、计时校准 |
| 性能工程师 | 0.5 FTE | 实验矩阵、指标定义、数据分析、报告 |
| 开发工程师 | 1.0 FTE | 描述符、任务模拟、编排器、Device 模拟、记录分析 |

**资源**
- 1 台 x86 服务器，建议 **16–32 物理核、64GB+ 内存**；
- Python 3.10+，`numpy`、`pandas`、`matplotlib`，可选 `pyarrow`；
- 权限：`taskset`/`numactl` 绑核、`cpupower` 调频、读取 `/proc`；
- 记录 `lscpu`、`numactl -H`、CPU 频率策略、后台负载。

**节奏**
- 每日 15 分钟站会；每周五评审；
- 决策门：M0 第 2 天、M1 第 5 天、M2 第 10 天、M3 第 15 天、M4 第 20 天。

---

## 3. 里程碑总览

| 周 | 里程碑 | 关键结果 | 交付物 |
|---|---|---|---|
| W1 | M0–M1 | 范围冻结；三模式原型可运行 | `env_report.md`、`schema.md`、可运行原型 |
| W2 | M2 | E1 Host 压缩实验完成 | `data/e1.csv`、压缩比曲线 |
| W3 | M3 | E2/E3 端到端与阈值实验完成 | `data/e2.csv`、`e3.csv`、迁移点/Q_min |
| W4 | M4 | 报告、迁移接口、Go/No-Go | `report.md`、`migration.md`、`decision_gate.md` |

---

## 4. 详细 WBS

| 编号 | 任务 | 产出 | 角色 | 人日 | 依赖 | 验收 |
|---|---|---|---|---:|---|---|
| T0 | 环境与基线校准 | `env_report.md`、`baseline_timing.py` | 系统 | 2 | — | 记录核数/NUMA/频率；空任务调度开销可复现 |
| T1 | 关系描述符 schema 与生成器 | `descriptors/schema.md`、`generator.py` | 开发 | 2 | T0 | 固定 seed 生成 Q 条 DSA TopK 关系；JSON 校验通过 |
| T2 | Host 任务模拟库 | `tasks/host_tasks.py`、`profiles.yaml` | 开发 | 3 | T1 | 实现 `infer_shape→tiling→mem_plan` 依赖；成本可校准 |
| T3 | 三种编排器 | `orchestrator/serial.py`、`stage_parallel.py`、`relation_parallel.py` | 开发 | 4 | T2 | 三模式可运行；ProcessPool 预创建；异常可记录 |
| T4 | 异步 Device 模拟器 | `device/simulator.py` | 开发 | 2 | T3 | 独立队列执行；记录提交/开始/结束；延迟可注入 |
| T5 | 记录与分析 | `recorder/recorder.py`、`analysis/analyze.py` | 性能 | 2 | T3/T4 | 输出 CSV、Gantt、中位数/p95 |
| T6 | 实验脚本与配置 | `experiments/run_matrix.py`、`configs/*.yaml` | 性能 | 2 | T5 | 预热 5 次、重复 20 次、随机顺序、绑核 |
| T7 | E1 Host 压缩实验 | `data/e1.csv`、`plots/e1_host_compression.png` | 性能 | 3 | T6 | 数据完整率 100%；ProcessPool/ThreadPool 对照 |
| T8 | E2 端到端迁移实验 | `data/e2.csv`、`plots/e2_e2e_vs_td.png` | 性能 | 3 | T7 | Td 扫描完成；迁移点可计算 |
| T9 | E3 净收益阈值实验 | `data/e3.csv`、`plots/e3_net_benefit.png` | 性能 | 2 | T8 | 给出 Q_min 与回退阈值 |
| T10 | 报告与迁移接口 | `reports/report.md`、`reports/migration.md` | TL/性能 | 3 | T9 | 回答 5 个必答问题；含 GE/鲲鹏映射 |
| T11 | 评审与决策门 | `reports/decision_gate.md` | TL | 1 | T10 | 明确 Go/No-Go 与 Phase2 动作 |

---

## 5. 原型设计要点

**关系描述符**：每条关系包含 `relation_id`、`query_id`、`topk_indices`、`kv_offsets`、`reducer={op, associative, commutative}`、`tasks=["infer_shape","tiling","mem_plan"]`、`device_delay_us`。`reducer` 的代数声明用于标记同关系内归约并发安全性，对应 TIGA 的 reducer 语义。

**负载生成**：Q 条关系，每条从 KV length=8192 随机选 TopK=2048 并排序，固定 seed；每关系 3 个 Host 任务，依赖为 `infer_shape → tiling → mem_plan`，跨关系独立。

**编排模式**
- `serial`：逐关系、逐任务串行；
- `stage_parallel`：跨关系同名阶段并行，阶段间屏障，主验收模式；
- `relation_parallel`：关系间整条并行，作为对照；
- 主执行器 `ProcessPoolExecutor`，`ThreadPoolExecutor` 作 GIL 对照；worker 预创建，按关系分块减少 IPC。

**Device 模拟**：独立线程队列，Host 下发后异步提交；记录提交、开始、结束时间；端到端从首个 Host 任务开始到最后 Device 任务结束；计算 `overlap_ratio` 和 `host_bound_fraction`。

**任务成本校准**：先测空任务调度开销，再设 `small/medium/large = 10×/50×/200×` 调度开销，避免任务过小导致调度开销主导。

**计时控制**：`taskset -c 0-15` 绑核；有权限则 `cpupower frequency-set -g performance`；预热 5 次、重复 20 次、随机化顺序；报告中位数与 p95。

---

## 6. 实验矩阵

| 实验 | 模式 | Q | TopK | 任务成本 | Td (μs) | 重复 | 目的 |
|---|---|---|---|---:|---:|---:|---|
| E1 | serial / stage_process / stage_thread / relation_process | 8,32,128,256 | 2048 | small/medium/large | 0 | 20 | Host 压缩比与 GIL/IPC 影响 |
| E2 | serial / stage_process | 128 | 2048 | medium | 10,25,50,100,200 | 20 | 端到端迁移点 |
| E3 | serial / stage_process | 8,16,32,64,128 | 2048 | small/medium | 50 | 20 | 净收益阈值 Q_min |
| 可选 E4 | serial / stage_process | 128 | 512/2048 | medium | 50 | 20 | TopK 敏感性 |

**指标定义**
- `HostSerial = Σ(t_infer + t_tiling + t_mem)`；
- `HostParallel = makespan(stage/relation parallel)`；
- `HostCompression = HostSerial / HostParallel`；
- `E2E = last_device_end - first_host_start`；
- `Overlap = DeviceExecTotal / E2E`；
- `HostBoundFraction = HostDispatchTotal / E2E`；
- `Td_cross = min{Td | E2E ≤ 1.05 × DeviceExecTotal}`；
- `Q_min = min{Q | E2E_parallel ≤ 0.95 × E2E_serial}`；
- `NetBenefit = HostSerial - HostParallel - IPC/调度开销`。

**CSV 字段**：`run_id, mode, Q, topk, profile, td_us, host_serial_us, host_parallel_us, host_compression, device_exec_us, e2e_us, overlap_ratio, host_bound_fraction, p50, p95`。

---

## 7. 验收门槛与决策门

| 里程碑 | 验收门槛 |
|---|---|
| M0 | 范围、参数、角色、资源冻结；接口评审通过 |
| M1 | 三模式可运行；100 次无异常；时间线事件完整；单次运行 <10s；schema 校验通过 |
| M2 | E1 完成；每配置重复 ≥20；数据完整率 100%；输出 ProcessPool vs ThreadPool 对照 |
| M3 | E2/E3 完成；迁移点前移 ≥15%；给出 Q_min；并行模式 p95 Host 耗时 ≤ 串行 p95 ×1.1 |
| M4 | 报告回答 5 问；迁移接口文档完成；Go/No-Go 纪要签署 |

**Go 标准**：Q=128 medium 下 Host 压缩 ≥1.5×；E2 在 Td=50μs 时端到端降低 ≥10% 或迁移点前移 ≥15%；Q_min ≤ 实际每批关系数。  
**No-Go**：Host 压缩 <1.3×，或 Q_min 大于实际关系数。中间态：先优化批处理/IPC 后复测。  
**回退路径**：No-Go 则转向 MoE 路由索引异步回传与 grouped_matmul 预 Tiling 重叠，或算子组并行；Go 则进入 Phase2，把 Device 模拟替换为 GE 异步接口。

---

## 8. 风险登记与缓解

| 风险 | 缓解 |
|---|---|
| GIL 导致线程池假并行 | 主实验用 ProcessPool，ThreadPool 仅作对照 |
| ProcessPool IPC 吞噬收益 | 按关系分块批处理；记录 IPC 开销；设 Q_min |
| 计时噪声 | 绑核、调频、预热、重复、中位数/p95、随机顺序 |
| 模拟保真度不足 | 报告明确“只估计 Host 压缩比”；Phase2 用真实 NPU 替换 sleep |
| 任务成本过小 | 以空任务调度开销为基准校准 small/medium/large |
| 未模拟 NUMA | x86 记录 NUMA；鲲鹏阶段按 NUMA 分区进程池 |
| 关系规模选择偏差 | 扫描 Q/TopK/任务成本，报告敏感性 |

---

## 9. 从 x86 到鲲鹏/GE 的迁移映射

| x86 原型组件 | 鲲鹏 + GE 目标 |
|---|---|
| 关系描述符 JSON | Indexer 输出的 TopK 索引 + GE 异步子图请求 |
| Host 任务模拟 | GE Host Kernel：InferShape/Tiling/AllocMem/Launch |
| ProcessPool 编排器 | 鲲鹏 NUMA 分区进程池/线程池，Host 预编排层 |
| Device 模拟器 | 真实 NPU 执行时间，GE profiling/msprof |
| 时间线记录 | GE profiling + 端到端 Host Bound 比例 |
| Q_min 阈值 | 实际模型每批关系数下的回退策略 |

**Phase2 最小动作**：把 `device_sim.submit()` 替换为 GE 异步执行接口；把关系描述符生成替换为 DSA Indexer 输出；在鲲鹏上按 NUMA 节点分区 worker，复用同一套记录与分析脚本。

---

## 10. 交付物清单与报告模板

**交付物**
- `proto/descriptors/schema.md`、`generator.py`
- `proto/tasks/host_tasks.py`、`profiles.yaml`
- `proto/orchestrator/{serial,stage_parallel,relation_parallel}.py`
- `proto/device/simulator.py`
- `proto/recorder/recorder.py`、`analysis/analyze.py`
- `proto/experiments/run_matrix.py`、`configs/*.yaml`
- `data/e1.csv`、`e2.csv`、`e3.csv`
- `plots/e1_host_compression.png`、`e2_e2e_vs_td.png`、`e3_net_benefit.png`
- `reports/report.md`、`migration.md`、`decision_gate.md`

**报告必须回答 5 问**
1. 关系级并行把 Host 下发压缩了多少？在什么 Q/任务成本下成立？
2. 端到端迁移点是否前移？前移多少？
3. 净收益阈值 Q_min 是多少？低于它是否应回退串行？
4. 哪些结论可迁移到鲲鹏/GE，哪些不能外推？
5. Phase2 的最小接口和 Go/No-Go 建议是什么？

**一句话决策建议**：如果 x86 原型在 Q=128、中等任务成本下拿不到 ≥1.5× 的 Host 压缩，或 Q_min 高于实际模型每批关系数，就不应继续投入“关系级 Host 编排”，而应转向 MoE 路由索引异步回传与预 Tiling 重叠这一更窄的切入点；如果拿到，则用 Phase2 把 Device 模拟替换为 GE 异步接口，在鲲鹏上按 NUMA 分区复测。
