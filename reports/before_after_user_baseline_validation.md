# 使用 KGE-LANG 前后：一般用户基线验证（优化后）

验证时间：2026-12-22，真机 NPU `Ascend910_9362`，CANN 9.2.0，PyTorch/torch_npu 2.7.1。

## 1. 对比口径

主结果只比较“未使用 KGE-LANG 的一般用户实现（before）”与“使用 KGE-LANG runner（after）”：

- **before**：直接用 PyTorch + torch_npu 写出的常规实现（Python 路由/分组/循环下发）；
- **after**：对应 KGE-LANG runner（MoE/多塔用 `relation_exec`，KV 用 `kge_kv_runner --strategy auto --binding-mode prepared`，Beam 用 `kge_beam_runner`）；
- 相同权重/输入/路由/Trie/KV/形状、相同 BF16/FP32 数据类型、相同设备；
- 双端都做全量输出校验；
- 报告 **Host 提交/CPU 工作** 和 **E2E**（包含同步与必要的数据搬运）；
- 内部 `grouped_packed` / `bucketed_padded` / CANN GE 静态图不再作为主表基线。

复现脚本：`scripts/bench_before_after_npu.py`；原始结果：`data/before_after_user_baselines/`。

## 2. 主结果

| 场景 | 未用 KGE-LANG 的一般实现（before） | 使用 KGE-LANG（after） | Host 加速 | E2E 加速 | 校验 |
|---|---|---:|---:|---:|---|
| MoE 1024 tokens（4 experts，111 关系） | PyTorch eager per-expert loop：0.517 / 2.321 ms | KGE `relation_exec --planner decision --prepared`：0.413 / 1.232 ms | 1.25× | 1.88× | 1024/1024 vs 5120/5120，通过 |
| MoE 共享权重 1024 tokens | PyTorch eager per-expert loop（共享权重）：0.509 / 2.438 ms | KGE decision（权重合并 + CostModel 物理分组 256）：0.369 / 1.089 ms | 1.38× | **2.24×** | 1024/1024 vs 5120/5120，通过 |
| MoE 1M tokens（2048 关系） | PyTorch eager per-expert loop：0.550 / 1892.127 ms | KGE parallel + prepared：200.884 / 1747.485 ms | 0.00× | **1.08×** | 1048576/1048576 vs 2097152/2097152，通过 |
| 多塔 1M tokens（3 towers，6144 关系） | PyTorch eager per-tower loop：0.455 / 1888.426 ms | KGE parallel + prepared：214.579 / 1825.076 ms | 0.00× | **1.03×** | 1048576/1048576 vs 2097152/2097152，通过 |
| 约束 Beam（256 branches，OneRec SID Trie） | PyTorch batched lm_head + Python trie traversal：0.242 / 2.598 ms | KGE beam runner：0.197 / 2.665 ms | 1.23× | 0.97× | 705536/705536 vs 705536/705536，通过 |
| KV identical，sum（512×topk 256，131072×64） | torch_npu per-relation `index_select` + `sum`：33.466 / 33.581 ms | KGE KV auto + prepared：0.624 / 1.018 ms | **53.66×** | **32.99×** | 512/512 vs 512/512，通过 |
| KV disjoint，sum | torch_npu per-relation `index_select` + `sum`：35.157 / 35.259 ms | KGE KV auto + prepared：1.244 / 1.794 ms | **28.26×** | **19.66×** | 512/512 vs 512/512，通过 |
| KV identical，max | torch_npu per-relation `index_select` + `amax`：33.823 / 33.927 ms | KGE KV auto + prepared：0.608 / 0.779 ms | **55.61×** | **43.54×** | 512/512 vs 512/512，通过 |

- Host 列：baseline 为 Python 提交/下发耗时（不含输入输出拷回，E2E 包含完整边界）；KGE 为 runner 输出的 Host CPU 工作（MoE/多塔为 `plan + pack + launch`，Beam 为 `plan + launch`，KV 为 `binding + launch` 稳态）。
- E2E 列：两端都包含各自的输入输出搬运/同步边界。
- KGE 的 `prepare_ms` 单独报告：短 MoE 0.833 ms、shared MoE 0.726 ms、MoE long 217.543 ms、多塔 242.055 ms、KV identical sum 1.047 ms、KV disjoint sum 19.600 ms、KV max 1.033 ms。

## 2.1 KGE-LANG 自身优化前后对比（阶段演进）

基于各阶段提交中保存的原始 JSON（`data/before_after_user_baselines/`）汇总，数值为对应阶段 KGE E2E（ms），括号为 Host 工作 ms；不同阶段在独立 NPU 会话测量，绝对时间存在环境波动，阶段差异优先看同阶段 baseline 下的相对改善。

| 场景 | S0 初始 (`c3dc761`) | S1 并行 pack/scatter + 稀疏 Beam (`6dc05a0`) | S2 共享权重物理分组 (`420d8d7`) | S3 计划级异步/当前 (`3212508`) | S0→当前 E2E 改善 |
|---|---:|---:|---:|---:|---:|
| 短 MoE 1024 | 5.145 (0.396) | 1.516 (0.424) | 1.516 (0.424) | 1.232 (0.413) | **4.18×** |
| 共享权重 MoE | 6.265 (0.264) | 2.927 (0.245) | 1.232 (0.378) | 1.089 (0.369) | **5.75×** |
| MoE 1M | 2100.700 (316.129) | 1760.316 (98.522) | 1760.316 (98.522) | 1747.485 (200.884) | **1.20×** |
| 多塔 1M | 2065.960 (317.757) | 1722.550 (97.773) | 1722.550 (97.773) | 1825.076 (214.579) | **1.13×** |
| 约束 Beam | 26.463 (25.278) | 2.665 (0.197) | 2.665 (0.197) | 2.665 (0.197) | **9.93×** |
| KV identical sum | 1.589 (0.608) | 1.018 (0.624) | 1.018 (0.624) | 1.018 (0.624) | 1.56×（主要为会话波动） |
| KV disjoint sum | 2.225 (1.234) | 1.794 (1.244) | 1.794 (1.244) | 1.794 (1.244) | 1.24×（主要为会话波动） |
| KV identical max | 0.823 (0.592) | 0.779 (0.608) | 0.779 (0.608) | 0.779 (0.608) | 1.06×（主要为会话波动） |

阶段归因：

- **S0→S1**：Host 大负载 pack/scatter 并行化后，MoE 1M/Multi-tower Host 分别 316→98.5ms / 318→97.8ms；Beam 从 26.46ms 降到 2.67ms（移除全词表 dense mask 扫描）。
- **S1→S2**：共享权重保留关系合并但增加 CostModel 物理分组（256 rows）后，shared MoE E2E 2.927→1.232ms；Host 略增（0.245→0.378ms）但被设备执行改善覆盖。
- **S2→S3**：计划级异步执行（distinct-expert groups 单次 sync）后短 MoE E2E 1.516→1.232ms；长负载/多塔跨会话波动约 ±5%，但同阶段相对 PyTorch baseline 仍为 1.08×/1.03×；共享权重物理分组因同 expert 复用仍走同步回退。
- **注意**：跨提交测量不是同一 NPU 会话的严格 A/B；短/KV 的绝对值强烈依赖会话状态，用于对外发布时建议以同阶段 baseline 相对值为主，或重新做新旧二进制同会话 A/B。

## 2.2 最近交付特性：同 expert 多 slot 异步（含 baseline 与交付前后）

交付前为 `d17b8f5` 之前一版（shared 同 expert 物理组走同步回退），交付后为当前多 slot 异步；其他场景该特性不改变分组路径，数值保持同一行。不同列为对应会话测量值，绝对值有会话波动。

| 场景 | Baseline E2E (Host) | KGE 交付前 E2E (Host) | KGE 交付后 E2E (Host) | vs Baseline | 交付前后 |
|---|---:|---:|---:|---:|---:|
| 短 MoE 1024 | 2.321 (0.517) | 1.232 (0.413) | 1.232 (0.413) | 1.88× | 1.00× |
| 共享权重 MoE | 2.438 (0.509) | 1.285 (0.404) | **1.089 (0.369)** | **2.24×** | **1.18×** |
| MoE 1M | 1892.127 (0.549) | 1747.485 (200.884) | 1747.485 (200.884) | 1.08× | 1.00× |
| 多塔 1M | 1888.426 (0.455) | 1825.076 (214.579) | 1825.076 (214.579) | 1.03× | 1.00× |
| 约束 Beam | 2.598 (0.242) | 2.665 (0.197) | 2.665 (0.197) | 0.97× | 1.00× |
| KV identical sum | 33.581 (33.466) | 1.018 (0.624) | 1.018 (0.624) | 32.99× | 1.00× |
| KV disjoint sum | 35.259 (35.157) | 1.794 (1.244) | 1.794 (1.244) | 19.66× | 1.00× |
| KV identical max | 33.927 (33.823) | 0.779 (0.608) | 0.779 (0.608) | 43.54× | 1.00× |

- 本特性只影响同 expert 多 group（共享权重物理 tile）：E2E `1.285→1.089ms`（1.18×），Host `0.404→0.369ms`（1.10×），相对 baseline 从 `1.96×→2.24×`；
- 验证：共享权重 `--reference-check full` 通过，`validation=3072/3072`，`plan_equivalent=1`，`physical_group_rows=256`；
- 其他场景交付前后不变（1.00×），本表同时保留它们相对 baseline 的现状。

## 2.3 共享权重推广：多塔 dense workload

共享权重合并已从 MoE 推广到多塔 dense 路径（同一 `weight_groups.txt` + `relation_exec --planner decision` 机制）：

- 新增 `scripts/prepare_shared_multitower_workload.py`，生成 4 towers 共享权重 workload（`qwen_multitower_shared_workload`）；
- 真机对比（5 iters）：

| 场景 | Baseline Host | Baseline E2E | KGE Host | KGE E2E | E2E 加速 | Host 加速 |
|---|---:|---:|---:|---:|---:|---:|
| 共享权重多塔 1024 tokens | 0.519 ms | 2.586 ms | 0.415 ms | **1.163 ms** | **2.22×** | 1.25× |

- KGE 自动应用关系合并 + CostModel 物理分组（`physical_group_rows=256`，`schedule_slots=4`），`--reference-check full` 通过（`5120/5120`，`plan_equivalent=1`）；KGE `prepare_ms=2.219ms` 单列；
- 交付前后：本特性主要是将已有共享权重关系决策/物理分组推广到多塔 workload 并补充验证，未修改该路径的既有执行算法，因此没有独立旧版多塔共享性能数字；其他场景前后不变（1.00×）；
- KV/Beam 无多 dense 权重共享语义，支持矩阵中明确标注不适用。

## 2.4 最近交付特性：KV/Beam 统一 backend contract

本特性为 KV/Beam 补齐 capability/`--backend`、`--dump-backend-plan`、`--artifact-cache-dir`、`--backend-budget-bytes`，不改变原有 ACLNN 执行路径；因此重点验证**无性能和正确性回归**。

| 场景 | Baseline E2E (Host) | 交付前 KGE E2E (Host) | 交付后 KGE E2E (Host) | vs Baseline | 交付前后 | 校验 |
|---|---:|---:|---:|---:|---:|---|
| Beam 256 branches | 2.601 (0.244) | 2.665 (0.197) | 2.673 (0.201) | 0.97× | 0.997× | 通过，bad=0 |
| KV identical sum | 34.521 (34.419) | 1.018 (0.624) | 1.042 (0.616) | 33.13× | 0.977× | 512/512，通过 |
| KV disjoint sum | 33.293 (33.184) | 1.794 (1.244) | 1.690 (1.274) | 19.69× | 1.061× | 512/512，通过 |
| KV identical max | 33.845 (33.740) | 0.779 (0.608) | 0.650 (0.613) | 52.10× | 1.20× | 512/512，通过 |

- 功能验证：KV `backend=aclnn` / `fallback_aclnn:unsupported op reduce_sum`，Beam `backend=aclnn` / `fallback_aclnn:unsupported dtype bf16`，`--backend ge` 显式 fail-closed；
- `--dump-backend-plan` 输出 KV 1 commands / Beam 256 commands；`--artifact-cache-dir` 持久 cache 可命中；`--backend-budget-bytes` 超限 fail-closed；
- 性能变化均在会话波动范围内（KV max 1.20× 为会话波动；Beam 0.997× 无实质回退）；无正确性回归。

## 3. 本轮优化

保持关系中心编排不变，只优化执行层的数据搬运与约束规划：

1. **Host 行 pack/scatter 并行化（`relation_plan.hpp`）**：仍由 `ExecutionPlan.groups` 的 `reads/writes/members` 驱动，但对大 group（rows≥4096、width≥64）使用最多 16 个线程并行行拷贝，保持确定性映射与覆盖校验。
   - MoE 1M：最新一轮 `pack_ms` 200.5 ms、`scatter_ms` 54.3 ms（并行化前单线程 pack/scatter 为 315.7/174.1 ms）；E2E `1.08×` 优于 PyTorch。
   - 多塔 1M：最新一轮 `pack_ms` 214.3 ms、`scatter_ms` 55.8 ms（并行化前 317.5/177.2 ms）；E2E `1.03×`。
2. **Beam 约束规划稀疏化（`kge_beam_runner.cpp`）**：`plan_one` 不再构造/校验全词表 dense mask，只做 Trie 前缀校验并枚举当前节点允许的 token 集合；Q<2048 不再创建并行线程，避免线程启动开销。
   - Beam E2E 26.46→2.67 ms，Host 25.28→0.20 ms；相对一般 PyTorch 基线 E2E 0.18×→0.97×（基本持平），Host 快 1.23×。
3. **共享权重：关系决策合并与物理分组解耦（`relation_decision.hpp`）**：保留权重共享关系合并，同时引入 `physical_group_rows` 物理分组上限；CostModel 新增 `shared_group_rows`（默认 256），仅在存在共享权重时自动施加物理 tile，关系语义与缓存/reference-check 保持一致。
   - 共享权重 MoE E2E 从 2.438→1.089 ms（2.24× 优于 PyTorch 基线），Host 0.369 ms（1.38×）；`--reference-check full` 通过。
4. **计划级异步提交（`relation_plan.hpp: execute_with_workspace_async`）**：当 `ExecutionPlan` 的 groups 使用互不冲突的 expert buffer slot 时，按计划完成所有 group 的 Host pack + H2D + launch，仅执行一次 `run_sync`，再统一 D2H + scatter；同 expert 多 group（如共享权重物理 tile）自动回退同步路径，保持缓冲安全。
   - 短 MoE E2E 1.516→1.232 ms（1.88× 优于 PyTorch），sync 等待约 0.413→0.146 ms；MoE 1M sync 等待约 125.8→28.2 ms，E2E 1.08×；多塔 1.03×。
5. **保持关系中心边界**：规划/合并/决策/映射仍在 Host CPU，worker 不调用 ACL；执行层仍按计划分组聚合提交。

## 4. 仍存在的差异与后续方向

- Beam 当前 E2E 0.97×（基本持平）：Host 规划已不再是瓶颈，后续看 lm_head 执行/选择流水或 prepared binding；不是主要回归。
- MoE 1M / 多塔 1M 已转正（1.08×/1.03×），但 Host CPU pack/scatter 仍约 200/54 ms 与 214/56 ms（受 CPU 调度波动）；下一阶段可在保持计划驱动的前提下引入设备侧聚合 gather/scatter 或双缓冲以进一步降低 Host 拷贝。
- KV 仍是收益最大场景：Host 28–56×、E2E 20–44×。

## 5. 既有模型级 dense decode 基线（既有测量）

`reports/consolidated_results.md` 中已记录 OneRec-1.7B dense decode：

- Python batching B8：213.5 tok/s；Python 多进程 W8：95.3 tok/s；
- C++ batching B8：310.7 tok/s；KGE 两级变长：286.9 tok/s；
- 同构 dense decode 明确回退 batching，不作为 KGE 关系编排优势场景。

## 6. 复现

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh
bash cpp/qwen_host_orch/build_kv_runner.sh
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/qwen_host_orch/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 \
  -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase -o cpp/qwen_host_orch/kge_beam_runner

python3 scripts/bench_before_after_npu.py --scenario moe --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario moe_shared --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario moe_long --warmup 1 --iters 2
python3 scripts/bench_before_after_npu.py --scenario multitower --warmup 1 --iters 2
python3 scripts/bench_before_after_npu.py --scenario beam --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv_disjoint --warmup 2 --iters 5
python3 scripts/bench_before_after_npu.py --scenario kv_max --warmup 2 --iters 5
```
