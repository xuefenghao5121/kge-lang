# 真实 NPU 硬件验证记录（kge-lang）

验证时间：2026-12-18
方式：通过 `/usr/local/bin/remote_tool.sh` 唤醒配对 NPU 实例，同步 `kge-lang` 并在 NPU 容器内使用
`KGE_REAL_NPU=1`（不注入 simulator preload/OPP overlay）构建和运行。

## 1. 真机环境

- 镜像：`py3.12-a3-arm-20261106-npu`
- `npu-smi`：NPU 6，Ascend910，2 chip，每 chip 20 AICore，64GB HBM
- `acl.get_soc_name()`：`Ascend910_9362`
- CANN：`/home/developer/Ascend/cann-9.2.0`，已 `source set_env.sh`

## 2. 最小自定义算子（cpp/minimal_npu_op）

命令：

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
KGE_REAL_NPU=1 bash cpp/minimal_npu_op/run_validation.sh
```

结果（日志 `data/minimal_npu_op_validation_real_npu.log`）：

```
vector_add_kernel: N=256 bad=0 first=(1.000,2.500,4.000) expected=(1.000)
```

退出码 0，自定义 Ascend C `vector_add` 在真实 NPU 上结果正确。

## 3. CANN ACLNN 后端验证（cpp/cann_backend）

命令：

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
KGE_REAL_NPU=1 bash cpp/cann_backend/run_validation.sh
```

官方脚本结果（Q=4/8/16，N=256，repeat=3，串行 vs relation W=2）：

| Q | serial 校验 | relation W=2 校验 | checksum 一致 | Host events / Launches | serial host (ms) | relation W=2 host (ms) |
|---:|---|---|---|---:|---:|---:|
| 4 | 4/4 | 4/4 | 是 | 12 / 4 | 0.685 | 1.594 |
| 8 | 8/8 | 8/8 | 是 | 24 / 8 | 1.109 | 1.942 |
| 16 | 16/16 | 16/16 | 是 | 48 / 16 | 1.784 | 2.159 |

结论：真实 NPU 上 ACLNN 调用链（`aclrtMalloc`/`aclrtMemcpy`/`aclCreateTensor`/
`aclnnHeavisideGetWorkspaceSize`/`aclnnHeaviside` 异步下发/`aclrtSynchronizeStream`/D2H 校验）
工作正常，串行与关系并行输出 checksum 完全一致。Q 很小时并行线程开销大于收益，因此 host span
压缩比 <1（0.43×/0.57×/0.83×），符合预期。

产物：`data/kge_cann_backend_validation_real_npu/`（JSON + log）。

## 4. 更大规模真机补充测试（稳态）

直接使用 `kge_cann_runner`（同一真机环境，`--precreate-streams`，repeat=3，chunk=1）：

| N (topk) | Q | serial host p50 (ms) | relation W=2 | W=2 压缩 | relation W=4 | W=4 压缩 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 64 | 6.063 | 4.475 | 1.35× | 4.365 | 1.39× |
| 256 | 128 | 12.047 | 9.180 | 1.31× | 7.780 | 1.55× |
| 4096 | 64 | 8.111 | 5.549 | 1.46× | 4.506 | 1.80× |
| 4096 | 128 | 15.934 | 10.237 | 1.56× | 8.036 | 1.98× |

- 每个配置全部 repeat 均 `validation_failed=0`、`validation_ok=Q`、`host_events=3Q`、`launches=Q`；
- 同一 (N,Q) 下 serial / W=2 / W=4 的 checksum 完全一致；
- Q=128 的第 0 次 repeat 出现约 59–68 ms 的首轮抖动（后续 repeat 回落到 8–16 ms），
  上表取 repeat 的中位数；首轮抖动推测与运行时/设备内存首次扩展有关；
- 产物：`data/kge_cann_backend_validation_real_extra/`。

## 5. 结论

- kge-lang 的 C++ 编排器 + 真实 CANN ACLNN 后端在真实 Ascend910_9362 NPU 上功能验证通过：
  最小自定义算子正确，串行/关系并行输出一致，事件与 Launch 计数正确。
- 真机上关系级并行在 Q≥64 时对 Host 下发有稳定收益（W=4 约 1.4–2.0×），
  但 Q=4/8/16、topk=256 时收益为负，说明并行阈值 Q_min 与任务粒度相关。
- 本次验证使用内置 `aclnnHeaviside` 作为关系代理算子，评估口径是 Host span 与正确性，
  未包含真实 DSA TopK 算子实现和端到端 Device 性能。
