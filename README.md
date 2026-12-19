# kge-lang：关系中心 Host 编排（x86 原型 + 真机 NPU C++ 实现）

本仓库包含两个阶段：

1. **早期 x86 合成原型**（`proto/`、`task.md`、`reports/report.md`、`reports/decision_gate.md`、`reports/migration.md`）：
   用合成 Host 任务成本和 Device 延迟注入模型做控制变量实验，验证关系级并行的编排结构、迁移点与
   Q_min 阈值；其中的“Host 成本合成 / Device 延迟注入”仅指这部分历史原型，不代表后续真机实现。
2. **真机 NPU 关系中心编排实现**（`cpp/`、`scripts/`、`docs/`、`reports/consolidated_results.md`）：
   - 真实 NPU（Ascend910_9362）+ CANN 9.2.0；
   - 真实 OneRec-1.7B / Qwen2.5-1.5B 权重、隐藏状态、router、OneRec SID tokenizer Trie；
   - 真实 CANN ACLNN 算子（MatMul/SiLU/Mul/Swish 等）与 GE 图引擎基线；
   - 关系规划层 + 聚合执行层两级结构：并行完成真实描述符/约束/Tiling/MemPlan 规划，
     按 op/weight/group 打包聚合执行、预分配 buffer、Host-Device 异步流水；
   - 真机报告见 [docs/relation_centric_orchestration.md](docs/relation_centric_orchestration.md)、
     [reports/consolidated_results.md](reports/consolidated_results.md)。

## 核心设计（真机阶段）

- **关系规划层**：对每条关系（shape、TopK/KV 描述符、Trie 约束、op/weight/group）并行做纯 Host
  规划（合法性校验、InferShape/block 统计、Tiling、MemPlan、mask/分组/打包偏移），不调用设备接口。
- **聚合执行层**：按 op/weight 分组无 padding 打包，预分配/复用 buffer，每组一次聚合 ACLNN Launch，
  多 batch 双缓冲异步提交与 device 执行重叠；同构 dense decode 由 cost model 回退 batching。
- **边界结论**：旧的“每条关系独立 worker/stream 下发”在真机上被 CANN/ATen Host 锁竞争否证；
  同构 dense decode 只追平 batching，不作为优势场景。

## 关键真机结果

- 111 关系真实 MoE：Host plan 串行 2.50ms → 并行 0.38ms（6.55×）；
- 1M 长序列 Host 隔离：Host span 93.9→8.1ms（11.6×），同 exact-packed device wait 均 125.6ms；
- 1M×4 batch 异步流水：Host span 1499→114ms，吞吐 2.58M→7.76M tok/s（p50 压测）；
- 多塔 1M×4 batch：Host span 1123→84.6ms（13.3×）；
- 约束 Beam（真实 OneRec SID Trie）：Host span 790→53.6ms（14.7×），logits max_abs_err=0；
- CANN GE 异步 Host submit 基线：0.430ms（静态预编译图，不含动态关系规划）。

## 目录

| 路径 | 内容 |
|---|---|
| `docs/relation_centric_orchestration.md` | **设计总览与代码/报告索引** |
| `reports/consolidated_results.md` | **真机场景结果集中汇总** |
| `cpp/qwen_host_orch/` | 关系两级结构、MoE/多塔/约束 Beam C++ 真机 runner |
| `cpp/onerec_kge/` | OneRec-1.7B C++ Host 下沉（共享权重、无 GIL） |
| `cpp/cann_backend/`、`cpp/minimal_npu_op/`、`cpp/host_pipeline_proto.cpp` | 早期 CANN/最小算子/HostPipeline 原型 |
| `scripts/` | 真实权重/路由/Trie/描述符负载构造与真机基准脚本 |
| `ge/` | GE 图级探针与验证脚本 |
| `proto/`、`task.md`、`reports/report.md` 等 | 历史 x86 合成成本原型（合成 Host 成本/延迟注入模型仅属于此部分） |

## 构建运行（真机 NPU 容器）

```bash
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_planner_agg.sh
bash cpp/qwen_host_orch/build_moe.sh
```

更完整的命令、脚本和报告链接见 `docs/relation_centric_orchestration.md`。

## 注意

- `proto/` 中的 Host 任务成本合成（10×/50×/200× 空任务开销定标）与 Device 延迟注入模型只用于
  早期 x86 原型控制变量实验；**真机 C++ 实现使用真实 ACLNN/GE 算子、真实模型权重/隐藏状态，
  指标默认以 Host span（plan + launch）为主，device 执行固定或异步重叠**。
- `proto/` 的 x86 数据为 2026-12-17 i7-13700 上 3760 次运行结果，不能直接外推真机；
  真机结果以 `reports/consolidated_results.md` 为准。
