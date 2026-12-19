# kge-lang：关系级 Host 编排（原型 + 真机 C++ 实现）

> 真机 NPU 实现、设计总结与集中结果见：
> [docs/relation_centric_orchestration.md](docs/relation_centric_orchestration.md)、
> [reports/consolidated_results.md](reports/consolidated_results.md)。

验证一个设计思路：在面向计算图的执行之前，先在 Host 侧组织一个面向"关系"的图，
以关系为单位并行完成 InferShape / Tiling / 内存规划，能否把下发时间压缩到让端到端离开 Host Bound。

路书见 [task.md](task.md)（T0–T11，4 周 2 人力）。本仓库是完整实现：三模式原型、五组实验、三份报告和 Go/No-Go 结论。

## 一句话结论

7 个同构 P-core 上，以关系为单位并行（依赖链在一个 worker 内跑完、算完就下发）：

- Host 下发时间压到串行的 **1/4.65**（Q=128，medium）；
- Host Bound → Device Bound 的分界（`task.md` 称"迁移点"，指标 `Td_cross`）从 Td=11.2 ms 前移到 **2.33 ms（前移 79%）**；
- 净收益阈值 **Q_min = 2**（每批至少 2 条关系才值得并行）；
- 按阶段并行、阶段间设屏障的结构：Host 压缩比相同（4.64×），但迁移点推后到 29.3 ms，Device Bound 区比串行慢 2–11%，**不建议**；
- 全局锁占比 ≥ 约 60% 时压缩比掉到 1.5× 以下（E5）。

判定：**relation_process 条件 Go**（待"实际每批关系数 ≥ 2"确认），详见 [reports/decision_gate.md](reports/decision_gate.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `task.md` | 路书：范围、指标公式、Go/No-Go 判据 |
| `proto/` | 原型代码（见下） |
| `reports/` | [report.md](reports/report.md) 实验报告（回答路书 5 问）；[migration.md](reports/migration.md) 鲲鹏 + GE 迁移接口；[decision_gate.md](reports/decision_gate.md) 决策门 |
| `data/` | 全部实验原始数据（`*_runs.csv` 逐次，`*.csv` 汇总）与校准（`baseline.json`）、判据评估（`decision_summary.json`） |
| `plots/` | E1/E1b/E2/E3/E5 五张图 |
| `env_report.md` | 测量机器环境、空任务开销定标、sleep 精度、频率效应 |

## proto/ 结构

```
proto/
├── common.py                 # 拓扑读取、绑核、忙进程检测
├── descriptors/              # Relation 描述符：生成、schema、校验
├── tasks/host_tasks.py       # infer_shape → tiling → mem_plan（合成成本，含锁占比注入）
├── orchestrator/             # serial / stage_parallel / relation_parallel × 进程池|线程池
├── device/simulator.py       # 单设备流 FCFS，logical（逻辑时间）/ realtime 两种模式
├── recorder/                 # 事件时间线与指标计算
├── experiments/              # 基线定标、自检、E1/E1b/E2/E3/E5 矩阵、run_all.sh
└── analysis/                 # 汇总、迁移点、Q_min、判据评估、画图
```

## 复现

```bash
# 全部实验（基线校准 → M1 自检 → E1/E1b/E2/E3/E5），约 4 小时
bash proto/experiments/run_all.sh

# 中断后续跑：同一命令即可，已完成的运行自动跳过
# 只看判据评估：
python3 -m proto.analysis.decision
```

实验前提见 [env_report.md](env_report.md)：需要稳定空闲的同构 P-core；`--perf` 选项可用 sudo 把 governor
切到 performance 并在结束时恢复。

## 注意

- Host 任务成本是合成的（按空任务开销的 10×/50×/200× 定标），Device 是延迟注入模拟。4.65× 含 x86
  全核频率效应（0.725）和 Python 进程池 IPC，**不能直接外推到鲲鹏 + GE**；要实测的四个量见
  [reports/migration.md](reports/migration.md) §6。
- `data/` 里是 2026-12-17 在 i7-13700（8 P-core + 8 E-core，单 NUMA，governor=performance）上跑的数据，
  共 3760 次运行，每配置 20 次重复，漂移检查最大 8.0%。
