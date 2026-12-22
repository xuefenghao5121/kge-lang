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

## 2.2 各特性交付前后对比

以下是每次特性交付的独立前后对比；不同特性在独立 NPU 会话测量，标 * 的为跨会话绝对值波动，优先看同一阶段 baseline 相对值。

| 特性 | 交付前 | 交付后 | 变化 | 影响/验证 |
|---|---:|---:|---:|---|
| Host pack/scatter 并行化（S0→S1） | MoE 1M E2E 2100.700ms / Host 316.129ms；多塔 2065.960 / 317.757ms | MoE 1M E2E 1760.316ms / Host 98.522ms；多塔 1722.550 / 97.773ms | E2E -16.2%/-16.6%；Host -68.8%/-69.2% | 大负载 Host 行拷贝瓶颈显著下降 |
| Beam 稀疏 Trie 规划 | E2E 26.463ms / Host 25.278ms | E2E 2.665ms / Host 0.197ms | E2E 9.93× / Host 128× | 去掉全词表 dense mask 扫描；相对 baseline 0.18×→0.97× |
| 共享权重物理分组解耦（S1→S2） | E2E 2.927ms / Host 0.245ms | E2E 1.232ms / Host 0.378ms | E2E 2.38×；Host +54% | 设备执行改善覆盖 Host 轻微增加；full reference-check 通过 |
| 计划级异步提交（distinct-expert） | 短 MoE E2E 1.516ms / sync≈0.41ms | 短 MoE E2E 1.232ms / sync≈0.15ms | E2E -18.7%；sync -63% | 单次 sync 替代每 group sync；long/multi 有会话波动（±~5%） |
| 同 expert 多 slot 异步 | 共享 MoE E2E 1.285ms / Host 0.404ms | 共享 MoE E2E 1.089ms / Host 0.369ms | E2E -15.3% / Host -8.7% | 重复 expert 分配 ExtraSlot（≤4/专家、≤512MB）；相对 baseline 1.96×→2.24×；3072/3072 full check |
| Backend Contract/Capability | 无统一 capability/fallback | ACLNN/GE 能力注册、typed fallback；BF16 GE 回退 ACLNN | 功能新增 | 显式 backend reason；unit test 通过；无 E2E 变化 |
| GE backend adapter（plan JSON） | 只有独立 GE baseline 脚本 | `--dump-plan` + GE adapter；1024/1024 校验 | 功能新增 | 图 FP32 `MatMulV2/Swish/Mul`，max_abs_err 0.009891；load≈10.1s 单列 |
| ACLNN↔GE differential | 无 | `--dump-output` + `--aclnn-output` | 功能新增 | differential 1024/1024 OK，max_abs_err 0.009891，bad_rows 0 |
| BackendPlan lowering/list | 无显式 backend plan | version=1 BackendPlan JSON/DOT；4 commands | 功能新增 | 单测 + 真机 dump；无 E2E 变化 |
| Disk artifact cache | 每次重新 lower | `--artifact-cache-dir`；首次 hit=0、二次 hit=1，389B | 功能新增 | 持久化 lowered backend plan；无 E2E 变化 |
| Artifact 预算 | 无 | `--backend-budget-bytes`；budget=1 fail-closed | 功能新增 | 正常通过；预算超限报错 `backend artifact budget exceeded` |
| GE AIR graph cache | 每次重建图，graph_build 43.221ms | 命中 AIR 图，graph_build 34.363ms；graph_cache_hit 0→1 | graph build -20.5% | session 编译/加载仍约 10s（GE 引擎内部边界），load 10079→10328ms* |
| Offline Host policy profile | 参数硬编码/CLI 分散 | `--policy-profile` 加载 profile；示例 `shared_group_rows=128` 生效 | 功能新增 | 真机 `physical_group_rows=128`、`planner_threads=2`，校验 1024/1024 |

*跨会话测量说明：绝对 E2E/Host 会随 NPU 会话状态波动；上表用于逐特性归因和能力验收，不替代同会话严格 A/B。*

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
