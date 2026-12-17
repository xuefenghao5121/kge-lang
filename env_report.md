# 环境与基线校准（T0）

测量时间：2026-12-17 10:13:29，脚本 `proto/experiments/baseline_timing.py`，原始数据 `data/baseline.json`。

## 机器

- CPU：13th Gen Intel(R) Core(TM) i7-13700，8 个 P-core（带超线程）+ 8 个 E-core，共 24 个逻辑 CPU，1 个 NUMA 节点
- 内核 7.0.0-43-generic；`isolcpus`=无，`nohz_full`=无
- 调频：driver `intel_pstate`，governor `performance`，EPP `performance`，频率范围 800–5100 MHz。测量时 governor 是经用户同意后用 sudo 切到 performance 的（run_all.sh --perf），每轮实验结束后由脚本恢复为 powersave；全部实验结束后已核对恢复。
- timer slack：50 µs
- 空闲状态：POLL 退出延迟 0 µs，C1_ACPI 退出延迟 1 µs，C2_ACPI 退出延迟 127 µs，C3_ACPI 退出延迟 1048 µs
- 内存：31706 MB，可用 12293 MB；load average 2.17 / 2.38 / 2.45
- 软件：Python 3.12.3，numpy 2.4.4，pandas 2.3.3，PyYAML 6.0.1

## 后台负载

采样期间持续占用 CPU 超过 50% 的其他进程：

- PID 2931028 `python3`：占 CPU 120%，未绑核，当前在逻辑 CPU 10

它没有绑核并且会换核。实验在每次运行前检查它的位置，把它所在的物理核整个排除；有这类进程时固定给它留一个 P-core 的余量，所以可用 worker 数不随它换核而变。每次运行还记录它当时是否压在实验核上（runs CSV 的 `bg_overlap` 列）。

## 绑核方案

- worker：逻辑 CPU [0, 2, 4, 6, 8, 12, 14]，各占一个 P-core 的主线程；同构 worker 数 N=7
- serial 模式的主进程：逻辑 CPU 0
- 并行模式的主进程、进程池管理线程、Device 线程：逻辑 CPU 16（E-core）
- 避开的逻辑 CPU：[10, 11]
- 每次计时前主进程和全部 worker 自旋 100 ms

worker 同负载耗时（µs，越小越好）：最小 314，中位 316，最大 341。

## 空任务调度开销

O_hot：worker 连续被喂空任务时每个任务的平均下发成本。O_cold：worker 睡 2 ms 后单个空任务的往返延迟（中位数）。

| 执行器 | N | O_hot (µs) | O_cold (µs) |
|---|---:|---:|---:|
| process | 1 | 91.9 | 143.9 |
| process | 2 | 67.0 | 175.2 |
| process | 4 | 69.0 | 179.7 |
| process | 7 | 72.2 | 225.2 |
| thread | 1 | 18.9 | 22.7 |
| thread | 2 | 7.5 | 26.7 |
| thread | 4 | 7.7 | 44.9 |
| thread | 7 | 7.5 | 41.3 |

三档任务成本按 **O_hot（process，N=7）= 84.2 µs** 定标。这个值是定标前紧接着重测的一次；O_hot 自身在各次测量间有 ±20% 的波动（本次工作中见到 57–92 µs），所以所有实验复用同一份定标（`data/baseline.json`），不各自重测。

## 任务成本校准

每个任务的成本 = 倍数 × O_hot。passes 是任务体遍历 TopK 数组的次数，只校准一次；回测耗时是 3 个 worker 的中位数。

| 档位 | 倍数 | passes（shape/tiling/mem） | 目标 (µs) | 回测 (µs) | 每关系合计 (µs) |
|---|---:|---|---:|---|---:|
| small | 10× | 13 / 13 / 9 | 842 | 809 / 753 / 837 | 2399 |
| medium | 50× | 65 / 66 / 43 | 4210 | 4041 / 3777 / 3963 | 11782 |
| large | 200× | 259 / 263 / 171 | 16839 | 16044 / 14983 / 15293 | 46319 |

回测是在单个 worker 上量的。全核满载时同一个任务会变慢，见下面的"全核频率效应"。

## sleep 精度

`clock_nanosleep` 睡到绝对时刻，实际多睡的量：

| 目标 (µs) | 超出 p50 (µs) | 超出 p95 (µs) |
|---:|---:|---:|
| 10 | 54.3 | 58.3 |
| 25 | 54.9 | 66.6 |
| 50 | 54.7 | 79.0 |
| 100 | 54.6 | 55.4 |
| 1000 | 55.8 | 99.0 |
| 5000 | 57.2 | 75.3 |

10–100 µs 档的超出量与被测量同量级，所以 Device 模拟默认用逻辑时间，不真实 sleep。

## 全核频率效应

同一个任务（infer_shape 5 遍，TopK=2048）：只有 1 个 worker 在跑时 246 µs；7 个 worker 同时满载、持续约 72 s 时，前 10 s 是单核的 1.38 倍，最后 10 s 是 1.38 倍（339 µs）。测量时 governor = performance。

并行模式的 worker 处于全核满载，serial 只用一个核，同一个任务在并行模式下更慢。并行效率（压缩比 ÷ worker 数）里要扣掉这一项，它是 x86 的物理效应，不能直接外推到鲲鹏。
