# 真实 NPU 上 kge-lang 关系级 Host 编排验证（Qwen2.5-1.5B）

验证时间：2026-12-18
硬件：真实 NPU，SOC `Ascend910_9362`（2 chip × 20 AICore，CANN 9.2.0）

## 1. 验证目标

在真实 NPU 上，用真实 Qwen2.5-1.5B 的权重和隐藏状态构造关系级 Host 编排负载：
每条关系独立执行 `InferShape → Tiling → MemPlan → Launch`，其中 `Launch` 是真实的
ACLNN 算子 `aclnnMatmul`（Qwen 第 0 层 MLP `gate_proj`，权重 `[8960,1536]`，真实 bf16 权重），
对比串行与关系并行（kge-lang 风格线程池 + 每 worker 独立 ACL stream）的 Host 跨度、
端到端耗时和数值正确性。

工作负载构造：
- 取 Qwen2.5-1.5B 一个真实长 prompt，抓取第 0 层 `mlp.gate_proj` 的真实输入（bf16）；
- 每条关系处理 `T` 个 token，形状 `[T, 1536] @ [1536, 8960]`；
- 输入/权重/参考输出由 `scripts/prepare_qwen_relation_workload.py` 导出为 bf16 raw；
- 对应 `Q_T` 关系数 Q、每关系 token 数 T，总 token 数 `Q*T=256~512`。

实现位置：`cpp/qwen_host_orch/`（`kge_qwen_runner.cpp`、`build.sh`）。

## 2. 正确性与端到端语义验证

所有配置（Q=32/64/128，T=4/8/16）的每个 repeat 均满足：
`validation_failed=0`、`validation_ok=Q`、`host_events=3Q`、`launches=Q`；
串行 / W=2/4/8/16 的输出 checksum 完全一致；相对 torch NPU `F.linear` 参考输出
`max_abs_err = 0.015625`（bf16 舍入量级）。

把关系并行输出替换回真实 Qwen2.5-1.5B 的 `model.layers[0].mlp.gate_proj` 做整模型前向
（`scripts/verify_qwen_orch_e2e.py`，512 tokens）：
- logits `mean_abs_diff=0.036`、`max_abs_diff=0.625`；
- 最后一个位置 top1 token 一致；
- greedy 生成 8 个 token 的 id 完全一致：
  `[7979, 5373, 111390, 100367, 33108, 62945, 64682, 107973]`。

日志：`data/qwen_host_orch_validation_bf16/qwen_orch_e2e_verify.log`。

## 3. 真机 Host 编排性能

测量方法：每个配置 repeat=9，取稳态（剔除第 0 次）中位数；真实 NPU 执行，每 repeat 后同步
所有 stream 并 D2H 校验。时间单位 ms。

| Q | T | 总 token | serial host | serial e2e | 最佳 W | 最佳 host | host 压缩 | e2e 压缩 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 4 | 512 | 4.109 | 4.140 | 4 | 2.896 | **1.42×** | 1.31× |
| 64 | 8 | 512 | 2.374 | 2.408 | 4 | 1.985 | 1.20× | 1.08× |
| 64 | 4 | 256 | 2.304 | 2.330 | 2 | 2.082 | 1.11× | 1.01× |
| 32 | 16 | 512 | 1.526 | 1.574 | 2 | 1.570 | 0.97× | 0.89× |

Q=128/T=4 各 worker 数：

| W | host (ms) | host 压缩 | e2e (ms) | e2e 压缩 |
|---:|---:|---:|---:|---:|
| serial | 4.109 | 1.00× | 4.140 | 1.00× |
| 2 | 3.326 | 1.24× | 3.544 | 1.17× |
| 4 | 2.896 | 1.42× | 3.159 | 1.31× |
| 8 | 3.262 | 1.26× | 3.631 | 1.14× |
| 16 | 4.227 | 0.97× | 4.819 | 0.86× |

分阶段耗时（Q=128/T=4，稳态中位数，注意并行列为各线程累计和）：

| 模式 | host 总跨度 | InferShape 累计 | Tiling 累计 | MemPlan 累计 |
|---|---:|---:|---:|---:|
| serial | 4.109 | 0.012 | 0.031 | 3.241 |
| W=2 | 3.326 | 0.015 | 0.031 | 4.976 |
| W=4 | 2.896 | 0.015 | 0.035 | 9.663 |
| W=8 | 3.262 | 0.017 | 0.041 | 23.209 |
| W=16 | 4.227 | 0.018 | 0.050 | 60.830 |

观察：
- Host 时间几乎全部在 **MemPlan**（串行约 79%），其中包含 `aclrtMalloc`/`aclrtMemcpy`/
  `aclCreateTensor`/`aclnnMatmulGetWorkspaceSize` 等真实 Host 路径；
- 并行时 MemPlan 累计耗时随 W 急剧膨胀（3.24 → 60.83 ms），说明该路径内存在全局锁/串行化，
  是当前真机并行压缩只到 1.42× 的主要原因；
- InferShape/Tiling 占比可忽略；Q 越小、单关系工作量越小，并行越容易被调度/锁开销吃掉；
- W=16 时 Host 跨度和 e2e 均变差，当前实现存在最佳 worker 数（本测试为 W=4 左右）。

## 4. 真实 Qwen 模型的 Host 下发画像（上下文）

`scripts/qwen_host_profile_npu.py` 在真机上测 Qwen2.5-1.5B decode：
- 32 个 decode step，单步 host enqueue 中位数 **28.6 ms**（min 27.8 / max 51.4），
  单步 e2e 中位数 **29.7 ms**，host 占 e2e 约 **96%**；
- 对照：单次 `torch` matmul (1536×8960 bf16) host enqueue 约 0.019 ms、device e2e 约 0.17 ms，
  说明 HF/PyTorch eager 在 CPU 侧逐算子 Python/dispatcher 开销是单步瓶颈，device 并非瓶颈；
- 这说明真实模型上确实存在 Host 侧下发瓶颈，关系级 Host 编排有应用空间；同时说明当前
  C++ ACLNN 单关系 Host 成本（约 31 us/关系）远低于 HF eager 的 Python 逐算子路径。

日志：`data/qwen_host_orch_validation_bf16/qwen_host_profile.log`。

## 4.1 MemPlan 池化优化复测

在 `--pooled` 模式下，把每条关系的输入/输出设备内存、tensor 句柄和 workspace 预分配到关系批次外
（保留 MemPlan 中真实的输入 H2D 拷贝、`aclnnMatmulGetWorkspaceSize` 和 Launch），其余不变。
Q=128/T=4 稳态中位数：

| 模式 | host (ms) | host 压缩 | e2e (ms) | e2e 压缩 |
|---|---:|---:|---:|---:|
| serial pooled | 3.380 | 1.00× | 3.409 | 1.00× |
| W=2 pooled | 2.514 | 1.34× | 2.723 | 1.25× |
| W=4 pooled | 2.273 | 1.49× | 2.610 | 1.31× |
| W=8 pooled | 2.805 | 1.20× | 3.173 | 1.07× |
| W=16 pooled | 3.403 | 0.99× | 4.085 | 0.83× |

所有配置 `validation_ok=128/128`、checksum 与串行一致。池化比原始实现（1.42×）小幅提升到
**1.49×**；并行时 MemPlan 累计耗时仍从 2.53ms 膨胀到 7.29ms(W=4)/19.37ms(W=8)，说明主要剩余瓶颈
是 `aclnnMatmulGetWorkspaceSize` 等 ACLNN 主机侧全局状态/锁，而不是输入/输出 malloc 本身。
数据：`data/qwen_host_orch_validation_pooled/`。

## 5. 结论与下一步

- **能力验证通过**：kge-lang 关系级 Host 编排 + 真实 ACLNN Matmul 在真实 NPU 上完成
  真实 Qwen2.5-1.5B 层算子计算，数值、checksum、事件/Launch 计数全部正确，并可替换回
  整模型前向且 greedy 输出一致。
- **性能现状**：真实 Qwen gate_proj 负载下当前实现 Host 压缩最高 1.42×（Q=128, T=4, W=4），
  低于理想波次上限，瓶颈在 MemPlan 中的设备内存/工作区/tiling Host 调用串行化。
- **下一步优先优化**：
  1. 将 `aclrtMalloc`/`aclrtMemcpy`/workspace 分配移到关系批次外，使用预分配内存池；
  2. 复用 tensor/executor 或缓存 tiling/workspace 规划结果，降低 MemPlan 锁竞争；
  3. 拆解 MemPlan 内部各子步骤耗时定位具体全局锁；
  4. 在此基础上再接入真实模型每步算子下发链路做端到端对比。

## 6. 复现命令

```bash
# 1) 构建（在 NPU 容器内）
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build.sh

# 2) 生成真实 Qwen 权重/隐藏状态负载（Q=128, T=4, bf16）
export TOKENIZERS_PARALLELISM=false
Q_RELATIONS=128 T_TOKENS=4 DTYPE=bf16 \
  QWEN_WORKLOAD_DIR=/mnt/workspace/models/qwen_relation_workload_Q128_T4 \
  python3 -u scripts/prepare_qwen_relation_workload.py

# 3) 跑 kge-lang 关系级 Host 编排
D=/mnt/workspace/models/qwen_relation_workload_Q128_T4
cpp/qwen_host_orch/kge_qwen_runner --bf16 --mode relation --workers 4 \
  --relations 128 --tokens 4 --kdim 1536 --ndim 8960 --repeat 9 \
  --precreate-streams --tol 0.05 --workload-dir "$D" --out-bin "$D/kge_out.bin"

# 4) 把输出代回 Qwen 整模型验证
QWEN_WORKLOAD_DIR="$D" python3 -u scripts/verify_qwen_orch_e2e.py
```
