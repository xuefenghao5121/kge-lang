# 迁移接口：从 x86 原型到鲲鹏 + GE

生成时间：2026-12-17。配套 `reports/report.md`（结论与数据）和 `reports/decision_gate.md`（判据对照）。
标注约定同主报告：**【实测】** 是 x86 原型数据给出的，**【推断】** 是我据此对鲲鹏 + GE 的判断。

## 1. 带到 Phase2 的是什么

**带进去的是一个结构，不是一个倍数。**

- **结构**：以关系为单位，每条关系的 `InferShape → Tiling → MemPlan → Launch` 依赖链在同一个 worker 里顺序跑完，
  算完就下发，阶段之间不设屏障。worker 按关系分块领取任务。
- **不是倍数**：x86 上的 4.65× 包含全核频率效应（0.725）和 Python 进程池的 IPC
  （热态空任务下发一次 84 µs，一次真实往返约 0.5 ms），这两项在鲲鹏 + GE 上都不存在或不同。
  **【推断】** 鲲鹏上的压缩比要实测，方向不确定。

**【实测】** 支撑这个结构的两条证据：

1. 阶段屏障会把首次下发从 12 ms 推迟到 175 ms（Q=128，medium），使 Host 和 Device 零重叠。
   阶段并行的 Host 压缩比与关系并行相同（4.64 对 4.65），迁移点却从 2.33 ms 推后到 29.3 ms。
2. 单条关系的 Host 工作量小于几倍的派发开销时并行无益：Q = 1 时并行比串行慢 25%（一次往返）到 37–82%（三次往返）。

## 2. 组件映射

| x86 原型 | 位置 | 鲲鹏 + GE 对应物 | 迁移时的注意点 |
|---|---|---|---|
| `Relation` 描述符 | `proto/descriptors/generator.py`、`schema.md` | Indexer 输出的 TopK 索引张量与偏移，作为异步子图请求的动态输入 | 下标要是升序去重的；`reducer` 声明决定 tiling 能否合并非相邻 block |
| `infer_shape` / `tiling` / `mem_plan` | `proto/tasks/host_tasks.py` | GE Host Kernel：InferShape / Tiling / AllocMem | 原型里三者等成本；真实成本分布要用 profiling 量 |
| `run_chain` | `proto/tasks/host_tasks.py` | 一个 worker 线程对一条关系顺序执行三个 Host Kernel | 依赖链必须留在同一个 worker 内 |
| `Orchestrator.run` | `proto/orchestrator/relation_parallel.py`、`base.py` | Host 预编排层：把一批关系分块派给 worker 池 | 分块大小默认 ⌈Q ÷ (2N)⌉，每个 worker 约 2 块 |
| `HostPool` | `proto/orchestrator/executors.py` | 进程内线程池，按 NUMA 节点分区 | 见 §4；不要用进程池，也不要用带 GIL 的运行时 |
| `device_sim.submit()` | `proto/device/simulator.py` | GE 异步执行接口（下发后不等待完成） | **Phase2 唯一必须替换的运行时入口** |
| `GLOBAL_LOCK` + `lock_fraction` | `host_tasks.py`、`executors.py` | GE Host Kernel 内部的锁（内存分配器、下发队列等） | 原型是人为注入的；Phase2 用 profiling 量出真实占比 |
| `RunRecord` / `compute_metrics` | `proto/recorder/recorder.py` | GE profiling / msprof 导出的 timeline | 字段对齐后 `analyze.py` 可以直接读 |
| `analyze.py` / `decision.py` | `proto/analysis/` | 同一套脚本 | 汇总、迁移点、Q_min、判据评估都能复用 |

## 3. Phase2 最小接口

预编排层只依赖下面四个入口。前三个对应原型里 `run_chain` 顺序调用的三个任务，第四个替换 `device_sim.submit()`。

```cpp
struct Relation {
  int64_t       relation_id;
  Span<int32_t> topk_indices;   // 升序去重，长度 TopK
  Span<int32_t> kv_offsets;     // 与 topk_indices 等长
  Reducer       reducer;        // {op, associative, commutative}
};

class HostPipeline {
 public:
  virtual Shape   InferShape(const Relation&) = 0;
  virtual Tiling  Tiling(const Relation&, const Shape&) = 0;
  virtual MemPlan MemPlan(const Relation&, const Tiling&) = 0;   // workspace 大小与偏移，AllocMem 在这里
  virtual Status  Launch(const Relation&, const MemPlan&) = 0;   // 异步下发，不等待完成
};

// 把一批关系分块派给线程池；每条关系在 worker 内跑完四个入口；事件写进 timeline。
Status DispatchRelations(std::span<const Relation> batch,
                         HostPipeline& pipeline,
                         ThreadPool& workers,
                         Timeline* timeline);
```

**必须守住的约束**（每一条都有 x86 数据对应）：

1. **`Launch` 在 worker 线程内同步调用，一条关系算完就下发。** 不要回到主线程统一发。
   原型里 Device 的到达时刻取的就是 `mem_plan` 结束的时刻；按分块收齐再发会让设备空转（见主报告 §5 第 1 条）。
2. **三个 Host Kernel 之间、关系之间都不设屏障。** 阶段屏障把迁移点推后 162%。
3. **事件时间戳在 worker 内取，随结果批量带回。** 不要为每条事件单独走一次进程间通信。
   原型里 IPC 延迟之和占 worker 总时间的 1.2%（relation 模式）到 3.3%（stage 模式）（Q = 128、medium）；
   任务越小占比越高：Q = 128、small 时是 6% 到 13%，Q = 8、small 时是 21% 到 47%。
4. **分块按关系，不按阶段。** 每个 worker 约 2 块：N = 1 时并行机制的额外开销在 ±1% 以内，N = 7 时 worker 利用率 90%。

**替换顺序**（Phase2 最小动作）：

1. `device_sim.submit()` → GE 异步执行接口。接口签名不变：`(relation_id, device_delay)` 变成真正的下发。
2. 描述符生成 → Indexer 输出。`generator.py` 退化为一个适配器，`validate()` 的校验项照用。
3. `HostPool` → 按 NUMA 分区的线程池。见 §4。
4. 记录与分析脚本不动。

## 4. NUMA 分区

原型是单 NUMA，这一节没有实测支撑，是**【推断】**，Phase2 要先验证。

- 每个 NUMA 节点一个线程池，线程绑在本节点的核上；关系按节点切分，描述符复制到本节点内存后再用。
  目的是让 worker 读 `topk_indices` 不跨节点。
- Indexer 的输出在哪个节点上生成、怎么切分到各节点，是 Phase2 要先测的开销：
  **【实测】** 原型里一条关系的描述符约 16 KB（两个 int32[2048] 数组），Q = 128 时一批约 2 MB。
- 各节点的 worker 数可以不同；分块大小按各节点的 worker 数算。
- 下发路径要留在进程内：原型里热态空任务下发一次，进程池 84 µs，线程池 7.5 µs；进程池下一次真实往返约 0.5 ms。
  **【推断】** C++ 进程内线程池是微秒级。x86 的 Q_min = 2 是在每次往返约 0.5 ms 的进程池开销下测的，鲲鹏上线程池的 Q_min 预计更低。

## 5. 回退策略

| 条件 | 动作 | 依据 |
|---|---|---|
| 每批关系数 Q ≤ 1 | 回退串行 | Q_min = 2；Q = 1 时并行慢 25%（【实测】，进程池开销下） |
| 每批关系数 Q = 2–4 且 Host 任务很小 | 看实测；原型里 relation 模式 Q = 2 已降到 0.63–0.66 | E3 |
| Host Kernel 里持全局锁的工作占比 ≥ 约 60% | 并行拿不到 1.5×，不值得做 | E5 临界点 59–60%（【实测】）；占比 ≤ 10% 基本无影响 |
| Device 延迟 Td 远大于 Host makespan ÷ Q | 并行与否对端到端影响很小，可以关掉省资源 | E2：Td = 59 ms（串行 Host 成本的 6 倍）时三种模式相差 2.2%，Td 更大时差距继续缩小 |

**不建议采用的回退**：按阶段并行（stage 模式）。它的 Host 压缩比与关系并行相同，但迁移点比串行还晚。

## 6. Phase2 要先量出来的数

原型回答不了、但决定鲲鹏上收益大小的四个量：

1. **真实的单关系 Host 成本**：InferShape + Tiling + AllocMem + Launch 在鲲鹏上的耗时及分布。
   原型用的是 1.9 / 9.4 / 37 ms 三档合成成本。
2. **真实的全局锁占比**：Host Kernel 里有多长时间在 allocation、stream、context 这类锁内。
   用 E5 的曲线对照：超过约 60% 就拿不到 1.5×。
3. **鲲鹏的并行效率**：N 个核同时满载时单核变慢多少。x86 上是 1.38 倍，直接决定压缩比的上限。
4. **跨 NUMA 分发描述符的开销**。见 §4。

这四个量出来之前，不要把 4.65× 写进任何计划里。
