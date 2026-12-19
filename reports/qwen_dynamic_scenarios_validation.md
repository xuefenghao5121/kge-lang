# 真机动态关系场景验证（10 类推理场景）

验证时间：2026-12-18
硬件：真实 NPU，SOC `Ascend910_9362`，CANN 9.2.0
核心思路：用真实 Qwen2.5-1.5B 的 `model.layers[0].mlp.gate_proj` 权重（bf16）和真实隐藏状态，
为每类推理场景构造**动态/异构的关系大小分布**（每组 Q 条关系、关系大小 `M_i`，总有效 token 均为 1024），
在真机上对比：

1. **单进程 batching（`padded`）**：单进程按 `max(M_i)` padding 成稠密矩阵一次 `aclnnMatmul`
   （静态 shape 单进程 batching 基线）；
2. `serial`：kge-lang 关系链串行（每条关系 `InferShape→Tiling→MemPlan→Launch`）；
3. `relation W=2/4/8/16/32`：kge-lang 关系级并行（线程池 + 每 worker 独立 ACL stream）。

实现：`cpp/qwen_host_orch/kge_qwen_runner.cpp`（`--sizes-file` / `--mode padded`）；
负载生成：`scripts/prepare_qwen_scenarios.py`；数据：`data/qwen_scenario_validation/`。

## 1. 与单进程 batching 对比（关系并行取 W=2/4/8 最佳）

稳态中位数（repeat=5，剔除首次），均为 ms；“相对单进程 batching”= `batching_e2e / 最佳关系并行 e2e`。

| 场景 | Q | padding 倍数 | 单进程 batching e2e | 最佳关系并行 (W, e2e) | 相对单进程 batching |
|---|---:|---:|---:|---:|---:|
| DSA/稀疏注意力 TopK | 128 | 5.25× | 5.881 | W8: 3.667 | **1.60×** |
| MoE 动态路由 | 64 | 6.44× | 6.272 | W4: 2.975 | **2.11×** |
| Continuous Batching | 32 | 3.97× | 3.887 | W4: 2.498 | **1.56×** |
| 投机解码/Beam/Best-of-N | 64 | 1.81× | 2.567 | W4: 2.938 | 0.87× |
| 多模态/变分辨率 | 16 | 3.45× | 4.141 | W4: 1.641 | **2.52×** |
| RAG/Embedding/Rerank | 64 | 2.00× | 2.703 | W4: 3.027 | 0.89× |
| 多 Agent/工具/CFG | 48 | 1.97× | 2.781 | W8: 3.006 | 0.93× |
| Diffusion/DiT/视频 | 32 | 1.72× | 2.722 | W4: 2.251 | **1.21×** |
| 推荐/多任务/稀疏特征 | 64 | 2.06× | 2.886 | W8: 3.368 | 0.86× |
| GNN/不规则/流式 ASR | 96 | 1.97× | 2.833 | W4: 4.126 | 0.69× |

正确性：所有场景的 `serial / W2/4/8/16/32` 均 `validation_ok=Q`、`validation_failed=0`，
且各关系模式 checksum 完全一致；`padded` 为同一 ACLNN Matmul 算子的单进程 batching 基线。

## 2. 关键观察

1. **高 padding 浪费场景关系并行明显胜过单进程 batching**：
   - MoE（6.44× padding）、多模态变分辨率（3.45×）、DSA TopK（5.25×）、Continuous Batching（3.97×）、
     Diffusion（1.72×）下关系并行相对单进程 batching 快 **1.2–2.5×**，主要来自避免 padding 计算；
2. **低异构场景单进程 batching 仍更快**：
   - 投机解码、RAG、多 Agent、推荐、GNN/ASR 的 padding 倍数只有 1.7–2.1×，
     关系模式需要每关系 Host 路径与多次小 matmul，开销超过省下的 padding 计算（0.69–0.93×）；
3. **关系级并行 Host 压缩仍受 ACLNN 锁限制**：
   - 变 shape 负载下 MemPlan（`aclrtMalloc`/`aclnnMatmulGetWorkspaceSize` 等）累计耗时随 W 膨胀
     （如 DSA 串行 3.39ms → W4 14.34ms → W8 22.75ms），全局锁竞争比固定 shape 更严重；
   - 当前真机收益主要来自**关系化避免 padding**，而非 Host 并行本身。

## 2.1 关系 worker 数扫描（对比单进程 batching）

对 10 个场景扫描单进程 batching 与 W=2/4/8/16/32（e2e ms，repeat=5 稳态中位数）：

| 场景 | 单进程 batching | W2 | W4 | W8 | W16 | W32 |
|---|---:|---:|---:|---:|---:|---:|
| DSA TopK | 5.881 | 4.57 | 4.50 | **3.67** (1.60×) | 6.72 (0.87×) | 8.52 (0.69×) |
| MoE 动态路由 | 6.272 | 3.24 | **2.98** (2.11×) | 3.02 (2.08×) | 4.49 (1.40×) | 7.67 (0.82×) |
| Continuous Batching | 3.887 | 2.64 | **2.50** (1.56×) | 2.81 (1.38×) | 4.42 (0.88×) | 7.74 (0.50×) |
| 投机解码/Beam | 2.567 | 3.27 | **2.94** (0.87×) | 3.38 (0.76×) | 4.36 (0.59×) | 8.20 (0.31×) |
| 多模态变分辨率 | 4.141 | 1.80 | **1.64** (2.52×) | 2.28 (1.82×) | 4.02 (1.03×) | 4.51 (0.92×) |
| RAG/Rerank | 2.703 | 4.02 | **3.03** (0.89×) | 3.49 (0.78×) | 4.53 (0.60×) | 7.90 (0.34×) |
| 多 Agent/CFG | 2.781 | 3.73 | 3.01 (0.92×) | **3.01** (0.93×) | 4.62 (0.60×) | 7.87 (0.35×) |
| Diffusion/DiT | 2.722 | 2.36 | **2.25** (1.21×) | 2.85 (0.96×) | 3.94 (0.69×) | 7.55 (0.36×) |
| 推荐/多任务 | 2.886 | 3.85 | 3.48 (0.83×) | **3.37** (0.86×) | 5.30 (0.54×) | 7.68 (0.38×) |
| GNN/流式 ASR | 2.833 | 4.71 | **4.13** (0.69×) | 4.59 (0.62×) | 5.03 (0.56×) | 8.17 (0.35×) |

括号内为相对单进程 batching 的加速比（>1 为关系并行更快）。

结论（以单进程 batching 为基线）：

- worker 数并非越多越好：各场景最优集中在 **W=4–8**，超过后（W=16/32）e2e 普遍变差；
- 即使最优 W，关系并行也只在 **padding 浪费 ≥3× 的场景**（MoE、多模态、DSA、Continuous Batching）
  和 Diffusion 上跑赢单进程 batching（1.21–2.52×）；
- W=16/32 在几乎所有场景下都慢于单进程 batching（W32 仅 0.31–0.92×），
  即使 MoE 这种 6.4× padding 浪费场景，W32 也只有 0.82×，说明 ACLNN Host 锁竞争已经
  吃掉 padding 收益；
- 低异构场景（padding 1.7–2.1×）单进程 batching 始终优于关系并行（0.69–0.93×）。

## 3. 结论

- 10 类动态推理场景已在真机上全部跑通并完成正确性校验；
- 以单进程 batching 为对比基线：kge-lang 关系级并行的优势区间是 **padding 浪费 ≥3× 的
  异构/动态关系场景**（MoE 路由、DSA TopK、多模态变分辨率、Continuous Batching）以及 Diffusion；
- 对低异构场景（padding <2×），单进程 batching 更简单高效；且 worker 数应控制在小范围（W=4–8），
  盲目增加 W 会因 ACLNN MemPlan 锁竞争反向劣化；
- 下一步优化重点：缓存/池化 `aclnnMatmulGetWorkspaceSize` 与 workspace，消除变 shape 下的
  ACLNN Host 全局锁，让小关系也具备并行收益。
