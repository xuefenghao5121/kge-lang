# 关系驱动执行：复现与验收

新入口与旧的 `run_matrix`、`--mode relation` 分开。旧入口保留调度模拟和预打包实验；不要拿它们的校验和或 Host 计时替代执行验证。两端遵循[同一映射契约](../proto/descriptors/schema.md)，不要求使用同一序列化格式。

## 在线 MoE：只看 Host 规划

结论：在本机的大输入上，并行生成完整关系计划比串行生成快，但仍比同资源的普通并行分组慢。保留关系 ID 和成员区间有成本。本次没有减少专家提交次数，也没有测试 NPU 加速。下面的 CPU 计时不含执行，不能与后文含计算的串行实验或旧版重型 TopK 报告直接相除。

### 入口与边界

`relation_exec` 和 `grouped_exec` 都支持 `--planner serial|parallel|auto`，默认 `serial`，可复现 [Issue #2](https://github.com/xuefenghao5121/kge-lang/issues/2) 的串行路径。`--planner-threads` 为 worker 上限（默认 8）。非串行策略在预热前建池，复用线程及暂存向量容量，不缓存上次路由或计划。旧 `relation`、`grouped_packed`、`bucketed_padded` 及 `--parallel-plan` 仍走原来的预打包实验。

并行路径按连续 token 分片，局部稳定选择专家行。协调线程按请求、chunk、专家顺序归并计数，跨分片的同一关系只分配一个 ID。按专家累计行数切组，再并行定长写入成员和行映射，检查相邻边界、行顺序、路由、回填及完整覆盖。任务失败会等整批结束再抛出，不会下发半份计划。`execute` 仍按计划的专家及读写行执行；worker 不调用 ACL。普通并行分组不建 chunk 片段或关系成员。

`auto` 每次只选一条路径。内置门槛仅适用于 x86_64、2 或 4 个 worker、4 专家、chunk ≥ 2048、平均请求长度 ≥ 32、`row_limit` 为 0 或 ≥ 2048：至少 65,536 token 时并行。其余配置没有内置定标，包括默认的 8 worker 和 ARM，均回退串行。`--planner-min-tokens N`（正整数，仅适用于 `auto`）用目标机实测的门槛替换整套内置条件，单 worker 仍回退。`planner_reason` 记录 `single_worker`、`uncalibrated`、`below_threshold`、`above_threshold`（含等于）或强制策略。内置条件是有限样本上的保守策略，不保证所有机器或路由都加速。

### 无 ACL 复现

在仓库根目录用 Linux、g++ 13、Python 3.12 和 NumPy 运行：

```bash
g++ -std=c++17 -O3 -pthread -Wall -Wextra -Werror cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan
for seed in 41 913; do
  python3 scripts/bench_moe_host.py --seed "$seed" --jsonl "/tmp/host-$seed.jsonl" > "/tmp/summary-$seed.jsonl"
done
# 用已有负载替代合成输入，只读 requests.txt、route.bin 及可选 desc_meta.txt 第五项
export WORKLOAD=/mnt/workspace/models/qwen_moe_workload
python3 scripts/bench_moe_host.py --workload-dir "$WORKLOAD" --experts 4 --row-limit 0 \
  --threads 1 2 4 8 16 --repeats 30 --jsonl /tmp/host-real.jsonl
```

每种规模、路由和线程上限用同一份输入，预热 3 轮，随后 30 轮，每轮随机排列六种策略：

- A/B：普通串行 / 并行分组；C/D：关系串行 / 并行规划；D1：D 的算法仅用一个 worker；auto：关系自适应。B、D 和 auto 共用同一线程池。
- `--jsonl` 每行是一个样本，按 `case, seed, tokens, threads, rep` 配对。`mode, requests, experts, chunk, row_limit, min_tokens_override, reason, workers, tasks, relations, groups` 记录配置和实际行为；`workers` 为参与该次规划的不同 worker 数，串行计 0。`ns` 从调用 `build` 到完整计划返回，含策略、分配、调度、等待、合并和内部校验。`local_ns, prefix_ns, fill_ns, mapping_ns, members_ns` 是阶段墙钟，不含全部外围开销。每次返回后另与串行参考逐项比较，不计入 `ns`。
- 标准输出每行汇总一组 `p50_p95_us`（µs）和 `paired_median_ci95`（逐轮耗时比中位数、按轮重采样 4000 次的 95% 区间上下界）。比值不是两个 p50 相除；区间只反映固定输入下的重复测量波动。

### 独立验证结果

本机 CPU 亲和性允许 4 个逻辑 CPU，脚本在 1/2/4/8/16 中实际测试 1/2/4。每个种子 5,400 个正式样本。用种子 41 的强制路径定标，16,384 时 D 相对 A 仍可能退化，65,536 时 2/4 worker 的 C/D 达 2.37–3.05。固定策略后换种子 913 验证。均匀路由为单大请求（1024 时为 32×32），不限行；偏斜为 90:10、两空专家、长尾请求，行上限 2048（1024 时为 128）。均为 chunk=2048。两类负载同时改变了请求形状和行上限，不能把差异完全归因于偏斜。

下表为验证集，时间为 **规划 p50/p95，µs**。比值大于 1 表示 D 更快。

|token / 路由 / worker|C|D|C/D [95% CI]|A/D|B/D|D1/D|
|---|---:|---:|---:|---:|---:|---:|
|1024 均匀 4|26.5/33.1|80.4/85.9|0.33 [0.32, 0.35]|0.09|0.74|0.77|
|1024 偏斜 4|8.7/11.4|74.9/83.5|0.12 [0.11, 0.12]|0.09|0.80|0.79|
|16384 偏斜 4|137/149|119/133|1.16 [1.12, 1.17]|0.86|0.83|1.11|
|65536 均匀 4|650/730|242/252|2.72 [2.65, 2.77]|2.23|0.84|1.40|
|65536 偏斜 4|649/675|257/272|2.51 [2.48, 2.52]|2.05|0.90|1.42|
|262144 均匀 4|3005/3161|713/743|4.18 [4.11, 4.25]|3.33|0.89|3.52|
|262144 偏斜 4|2697/2785|799/819|3.34 [2.27, 3.44]|2.65|0.94|1.80|
|1048576 均匀 2|12995/15111|2681/2742|4.83 [4.78, 4.91]|4.21|0.90|3.41|
|1048576 均匀 4|12083/14445|2681/4256|4.60 [4.21, 4.62]|4.16|0.86|3.26|
|1048576 偏斜 2|6593/7604|2871/2959|2.30 [2.27, 2.31]|1.73|0.95|1.92|
|1048576 偏斜 4|7399/11070|2847/2893|2.70 [2.59, 2.95]|2.98|0.95|1.91|

1024 和 16384 的 auto 均未派发任务，2/4 worker 的 C/auto 区间都包含 1，未检出稳定退化，但不能据此证明零开销。三个更大规模的 12 种双/四 worker 配置均选并行，C/auto 为 2.09–4.82，B/D 为 0.84–0.95。与普通并行相比，D 多耗时约 5%–19%（`1/(B/D)-1`）。D1 与 C 的数据布局和分配方式不同，D1/D 也受分片、缓存和分配影响，不能将 C/D 解释成纯线程扩展倍数。1M 均匀时 4 worker 的 D 尾延迟高于 2 worker，不能默认线程越多越好。

CPU 测试覆盖乱序、异常后复用、同形换路由、非法路由、缺行、重复行、错误成员偏移、跨分片/跨组和逐 token 专家数值。ASan/UBSan、TSan 和旧 Python/C++ 校验通过。用临时 CPU 接口替身检查了 32 组在线配置、三个旧模式及 `--parallel-plan`，另对 2048 条关系 × TopK 2048 核对旧串行与 1/2/4 worker 的逐关系及总校验和。替身不验证 ACL 兼容性或真实 MLP 数值；本机缺少 `acl/acl.h`，Ascend 性能和阈值待测。

## 早期 CPU 结果（串行 MoE 与 KV）

Linux x86_64、4 个逻辑 CPU、Python 3.12 / NumPy 2.5.5、g++ 13 `-O3`，使用下文默认命令。关系确实改变了读取、专家选择和回填，但下列负载均没有证明在线规划比直接计算或普通分组更快。

KV 共 576 个正式样本，表内为求和路径，毫秒。除墙钟 p95 外列出中位数，每次均提交 8 块。

|选择|策略|墙钟 p50 / p95|规划 / 搬运（worker 总和）|源行 / gather 次数|行缓冲峰值 B|
|---|---|---:|---:|---:|---:|
|随机|direct|1.558 / 2.057|0 / 0.612|16384 / 32|196608|
|随机|fixed|1.547 / 2.202|0 / 0.644|16384 / 64|98304|
|随机|chain|1.715 / 2.304|0.874 / 0.595|16384 / 32|196608|
|随机|tiled|1.853 / 2.086|1.014 / 0.624|16384 / 64|98304|
|随机|shared|2.259 / 2.703|1.777 / 1.059|14926 / 8|919872|
|随机|auto|2.004 / 2.159|1.543 / 0.583|16384 / 32|196608|
|完全相同|direct|1.405 / 1.777|0 / 0.451|16384 / 32|196608|
|完全相同|fixed|1.445 / 2.245|0 / 0.523|16384 / 64|98304|
|完全相同|chain|1.646 / 2.080|0.856 / 0.457|16384 / 32|196608|
|完全相同|tiled|1.720 / 2.118|0.947 / 0.496|16384 / 64|98304|
|完全相同|shared|1.727 / 1.958|1.582 / 0.148|4096 / 8|196608|
|完全相同|auto|1.845 / 2.391|1.690 / 0.166|4096 / 8|196608|

完全相同的选择消除了 75% 的源行读取，但规划和逆映射检查抵消了节省。`max` 也如此：直接读取 p50/p95 为 1.489/1.918 ms，共享为 1.683/1.919 ms。随机输入的 `auto` 虽然回退，仍付出了判断重叠的成本。

CPU 专家基准共 400 个正式样本，每次均读取 32768 行，时间单位 µs。两种规划按同一上限生成等价的物理批次；增加关系元数据和覆盖检查并未减少提交。

|路由 / 行上限|策略|墙钟 p50 / p95|规划 / 打包 / 回填 p50|行缓冲峰值 B / 提交数 p50|
|---|---|---:|---:|---:|
|均匀 / 不限|grouped_exec|430 / 464|310 / 55 / 24|132688 / 4|
|均匀 / 不限|relation_exec|746 / 778|581 / 47 / 25|132688 / 4|
|均匀 / 512|grouped_exec|254 / 335|153 / 45 / 21|8192 / 66|
|均匀 / 512|relation_exec|613 / 660|447 / 43 / 21|8192 / 66|
|偏斜 / 不限|grouped_exec|548 / 664|389 / 113 / 22|471760 / 2|
|偏斜 / 不限|relation_exec|719 / 823|421 / 176 / 22|471760 / 2|
|偏斜 / 512|grouped_exec|220 / 236|137 / 36 / 19|8192 / 65|
|偏斜 / 512|relation_exec|408 / 423|321 / 36 / 19|8192 / 65|

7 组 KV 测试、C++ 数值与错误计划测试（另跑 ASan/UBSan）、旧五模式各 100 轮及 Python/C++ 等价检查均通过。临时 CPU 接口替身验证了两种在线模式的行数、传输和全量回填流程，不能验证 ACL API 兼容性或真实 MLP 数值。本机没有 Ascend 和 CANN 头文件，真机构建、数值及性能均待验证。

## 1. CPU 稀疏 KV

在仓库根目录、Linux 环境下使用 Python 3.10+、NumPy 和 PyYAML：

```bash
python3 -m unittest -v proto.execution.test_kv
python3 -m proto.experiments.run_execution --op sum --jsonl /tmp/kv-sum.jsonl
python3 -m proto.experiments.run_execution --op max --jsonl /tmp/kv-max.jsonl
```

最小调用：

```python
import numpy as np
from proto.descriptors.generator import generate
from proto.execution.kv import plan_kv, execute

kv = np.arange(8192 * 96, dtype=np.int32).reshape(8192, 96)
kv.flags.writeable = False
relations = generate(4, topk=512, kv_stride_bytes=kv.strides[0])
plan = plan_kv(relations, kv, "auto")
outputs, stats = execute(plan, kv)
print(plan.strategy, plan.reason, stats, outputs[0][:3])
```

`plan_kv` 先核对输入与实际行步长，再验证物理行选择、归约顺序及唯一输出。用规划器返回的计划直接执行，不要手工拼接或修改计划。一个计划内的关系必须共用一份只读 KV，调用期间不得经其他别名修改。`sum` 采用 NumPy 默认累加类型；对于不可结合归约和浮点求和，禁用分块重结合。

六种模式共用相同的常驻 fork 池、分块及输入。`direct`、`fixed` 是不构造计划的直接计算和固定 256 行切块；`chain` 在普通任务池内规划并独立读取每条关系；`tiled` 复用 Host 分块逻辑；`shared` 在任务块内对 KV 行取并集并按成员逆映射归约。`auto` 默认仅在多关系、合计至少 256 行、可省至少 25% 源行且共享缓冲估计不超过 8 MiB 时采用共享读取。该阈值是启发式选择，不是速度保证。预算覆盖共享行、最长成员展开和逆索引，不包括 `unique` 的规划临时空间；强制 `shared` 也遵守预算。

默认 Q=32、TopK=512、KV=8192×96 int32、每块 4 条关系、最多 3 个 worker，2 轮预热后随机交错 24 轮。每轮用原始下标独立重算并逐元素核对。`random` 为独立抽样，`identical` 为所有 query 选择相同行的极端对照。计时从父进程提交前到全部结果回收，含规划、校验计划、IPC 和计算，不含建池、生成输入和参考结果比较。JSONL 记录每块的提交、开始、计划完成、执行完成、父进程结果可用时间，单位 ns；`plan_worker_ms` 和 `move_worker_ms` 是 worker 耗时之和，不能与墙钟直接相加。`gather_rows` 只计对源 KV 的索引，搬运时间还包含局部展开。`peak_row_bytes` 是单个任务同时存活的行缓冲峰值，不是进程 RSS 或实测内存带宽。

## 2. CPU 专家路径及旧回归

```bash
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan --bench
g++ -O3 -std=c++17 -pthread cpp/host_pipeline_proto.cpp -o /tmp/kge-host-pipeline
PYTHONPATH=. python3 cpp/check_equivalence.py --cpp /tmp/kge-host-pipeline
python3 -c 'from proto.experiments import run_matrix as m; m.ROOT=m.Path("/tmp/kge-exec-regression"); raise SystemExit(m.main())' --selfcheck
```

最后一条把旧自检的定标和结果目录指向临时目录，避免覆盖仓库数据。C++ 测试用逐 token 公式独立核对 2×2 整数专家矩阵，覆盖分块、合并、拆批、偏斜及空专家，另有错误路由、逆映射和成员覆盖反例。基准是单线程、32768 个 token、4 个专家、请求内 chunk=128、均匀或约 90:10 的双专家路由、每种配置预热 2 轮后随机配对 50 轮。`cap=0` 表示不限行。两种方式都含在线规划、校验、打包、计算和回填。`peak_row_bytes` 仅计同时存活的 packed 和 result 行缓冲；不计最终输出、规划元数据、设备工作区。程序输出的 `submits` 是专家组调用次数。

## 3. Ascend 真机验收

使用与 [prepare_qwen_moe_workload.py](../scripts/prepare_qwen_moe_workload.py) 或长序列脚本相同格式的已生成负载。这里的 top-1 路由是代理路由，不代表完整 MoE 模型。`requests.txt`、`route.bin`、`input.bin`、非空专家的权重及 `ref.bin` 必需。若存在 `desc_meta.txt`，只取第五项作为 chunk 大小；不需要 `desc_indices.bin`。输入与路由在一次进程内固定，反复执行时重新规划和打包。默认 K=1536、NE=2240、4 个专家。

先在目标 Host 跑上面的无 ACL 扫描，固定 CPU 亲和性，按线程数、分组上限和真实请求形状定标；用另一个负载目录验证。只在确定门槛后为该配置设置 `MIN_TOKENS`，否则不设置。下例用 `WORKERS` 指定已测试的上限，短、长负载分开运行并保存结果。

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh
export WORKLOAD=/mnt/workspace/models/qwen_moe_workload
export WORKERS=4
python3 - <<'PY'
import json, os, random, subprocess, tempfile
from scripts.bench_moe_host import summarize
rng = random.Random(101)
out = tempfile.mkdtemp(prefix="moe-host-")
print("raw JSON:", out)
cap, workers = os.getenv("ROW_LIMIT", "0"), os.environ["WORKERS"]
cases = dict(A=("grouped_exec", "serial"), B=("grouped_exec", "parallel"),
             C=("relation_exec", "serial"), D=("relation_exec", "parallel"),
             D1=("relation_exec", "parallel"), auto=("relation_exec", "auto"))
samples = []
for rep in range(30):
    for key in rng.sample(list(cases), len(cases)):
        mode, policy = cases[key]
        extra = (["--planner-min-tokens", os.environ["MIN_TOKENS"]]
                 if key == "auto" and os.getenv("MIN_TOKENS") else [])
        path = f"{out}/{key}-{workers}-{cap}-{rep}.json"
        subprocess.run(["cpp/qwen_host_orch/kge_moe_runner", "--workload-dir", os.environ["WORKLOAD"],
                        "--mode", mode, "--planner", policy, "--row-limit", cap,
                        "--planner-threads", "1" if key == "D1" else workers,
                        "--repeat", "1", "--iters", "1", "--json-out", path, *extra], check=True)
        with open(path) as f:
            row, = json.load(f)
        assert row["validation_ok"] == row["validation_total"] == row["gather_rows"]
        samples.append((key, rep, row))
assert len({r["group_submissions"] for _, _, r in samples}) == 1
for metric in ("plan_ms_total", "launch_ms_total", "host_span_ms"):
    print(metric, summarize([dict(mode=k, rep=i, ns=r[metric]*1e6) for k, i, r in samples]))
PY
```

分别用 `ROW_LIMIT=0` 和 `ROW_LIMIT=128` 等实际配置复测。保留每轮 JSON，检查 `planner_reason`、`planner_workers_max`、`planner_tasks`、各阶段 `*_ms` 和全量验证结果。以 `plan_ms_total` 为主指标，另报 `launch_ms_total` 与 `host_span_ms = plan_ms_total + launch_ms_total`。后者是分段求和，不是连续墙钟；不含打包、回填、传输、逐组同步等待或参考结果比较。`e2e_ms` 不作为 Host 验收指标。

`relation_exec` 按请求分块和专家生成关系，`grouped_exec` 直接按专家收集 token。两者均使用相同行上限、权重常驻、每组按有效行绑定张量、H2D、五个 ACLNN 算子、同步、D2H 和回填。该版本逐组同步，不提供提前下发或传输重叠。`--row-limit` 能限制单组临时内存，但越小提交次数越多。不能带 `--parallel-plan` 或非零 `--validate-rows`。

每进程先预热一次，正式样本的 `e2e_ms` 累加每次从规划到写回完成的墙钟时间，不含模型加载、预热、参考对照。按原路由独立遍历各专家的 `ref.bin`，全量校验每次输出，拒绝非有限值。默认绝对误差容限 0.05。比较时保持 `iters` 一致；`gather_rows`、`group_submissions`、各阶段耗时及验证 token 数均为本轮所有迭代之和。只有真机构建、全量数值验证和同口径对照完成后才能判断 NPU 收益。
