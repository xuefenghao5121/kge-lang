# 关系驱动执行：复现与验收

新入口与旧的 `run_matrix`、`--mode relation` 分开。旧入口保留调度模拟和预打包实验；不要拿它们的校验和或 Host 计时替代执行验证。两端遵循[同一映射契约](../proto/descriptors/schema.md)，不要求使用同一序列化格式。

## 本次 CPU 结果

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
g++ -O3 -std=c++17 -Wall -Wextra -Werror cpp/qwen_host_orch/test_relation_plan.cpp -o /tmp/kge-test-plan
/tmp/kge-test-plan --bench
g++ -O3 -std=c++17 -pthread cpp/host_pipeline_proto.cpp -o /tmp/kge-host-pipeline
PYTHONPATH=. python3 cpp/check_equivalence.py --cpp /tmp/kge-host-pipeline
python3 -c 'from proto.experiments import run_matrix as m; m.ROOT=m.Path("/tmp/kge-exec-regression"); raise SystemExit(m.main())' --selfcheck
```

最后一条把旧自检的定标和结果目录指向临时目录，避免覆盖仓库数据。C++ 测试用逐 token 公式独立核对 2×2 整数专家矩阵，覆盖分块、合并、拆批、偏斜及空专家，另有错误路由、逆映射和成员覆盖反例。基准是单线程、32768 个 token、4 个专家、请求内 chunk=128、均匀或约 90:10 的双专家路由、每种配置预热 2 轮后随机配对 50 轮。`cap=0` 表示不限行。两种方式都含在线规划、校验、打包、计算和回填。`peak_row_bytes` 仅计同时存活的 packed 和 result 行缓冲；不计最终输出、规划元数据、设备工作区。程序输出的 `submits` 是专家组调用次数。

## 3. Ascend 真机验收

使用与 [prepare_qwen_moe_workload.py](../scripts/prepare_qwen_moe_workload.py) 或长序列脚本相同格式的已生成负载。这里的 top-1 路由是代理路由，不代表完整 MoE 模型。`requests.txt`、`route.bin`、`input.bin`、非空专家的权重及 `ref.bin` 必需。若存在 `desc_meta.txt`，只取第五项作为 chunk 大小；不需要 `desc_indices.bin`。输入与路由在一次进程内固定，反复执行时重新规划和打包。默认 K=1536、NE=2240、4 个专家。

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh
export WORKLOAD=/mnt/workspace/models/qwen_moe_workload
python3 - <<'PY'
import json, os, random, subprocess
import numpy as np
rng = random.Random(101)
for cap in (0, 128):
    samples = {"grouped_exec": [], "relation_exec": []}
    for rep in range(24):
        for mode in rng.sample(list(samples), 2):
            path = f"/tmp/{mode}-{cap}-{rep}.json"
            subprocess.run(["cpp/qwen_host_orch/kge_moe_runner", "--workload-dir", os.environ["WORKLOAD"],
                            "--mode", mode, "--row-limit", str(cap), "--repeat", "1",
                            "--iters", "1", "--json-out", path], check=True)
            with open(path) as f:
                row, = json.load(f)
            assert row["validation_ok"] == row["validation_total"] == row["gather_rows"]
            samples[mode].append(row["e2e_ms"])
    for name, values in samples.items():
        print(name, cap, "p50/p95 ms", np.percentile(values, [50, 95]))
PY
```

`relation_exec` 按请求分块和专家生成关系，`grouped_exec` 直接按专家收集 token。两者均使用相同行上限、权重常驻、每组按有效行绑定张量、H2D、五个 ACLNN 算子、同步、D2H 和回填。该版本逐组同步，不提供提前下发或传输重叠。`--row-limit` 能限制单组临时内存，但越小提交次数越多。不能带 `--parallel-plan` 或非零 `--validate-rows`。

每进程先预热一次，正式样本的 `e2e_ms` 累加每次从规划到写回完成的墙钟时间，不含模型加载、预热、参考对照。按原路由独立遍历各专家的 `ref.bin`，全量校验每次输出，拒绝非有限值。默认绝对误差容限 0.05。比较时保持 `iters` 一致；`gather_rows`、`group_submissions`、各阶段耗时及验证 token 数均为本轮所有迭代之和。只有真机构建、全量数值验证和同口径对照完成后才能判断 NPU 收益。
