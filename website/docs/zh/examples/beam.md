---
title: "约束 Beam"
description: "基于真实 OneRec SID Trie 规划 Beam 分支约束，并通过聚合 ACLNN launch 为分支打分。"
---

# 约束 Beam

带结构化 token 约束的 Beam 搜索（如 OneRec 语义 ID Trie）每步会产生动态候选分支。KGE-LANG 把每个分支约束与候选 logits 读写视为关系，在 Host 校验 Trie 约束，并在设备侧聚合打分。

## 展示内容

- 真实 OneRec SID Trie 约束的 Beam 候选校验；
- 256 分支共享 hidden/weight tensor 的 Host 关系规划；
- ACLNN `lm_head` 打分 + 异步双缓冲流水；
- 严格端到端校验选中 token/logits。

## 构造负载

```bash
python3 scripts/prepare_onerec_beam_workload.py
```

生成的目录包含 hidden states、LM head 权重、Trie 边、分支前缀与参考输出。

## 编译运行

```bash
g++ -std=c++17 -O2 -pthread -Icpp/qwen_host_orch \
  -I/home/developer/Ascend/cann-9.2.0/include \
  -I/home/developer/Ascend/cann-9.2.0/include/aclnnop/level2 \
  cpp/qwen_host_orch/kge_beam_runner.cpp \
  -L/home/developer/Ascend/cann-9.2.0/lib64 \
  -Wl,-rpath,/home/developer/Ascend/cann-9.2.0/lib64 \
  -lascendcl -lopapi -lnnopbase \
  -o cpp/qwen_host_orch/kge_beam_runner

./cpp/qwen_host_orch/kge_beam_runner \
  --workload-dir /mnt/workspace/models/onerec_beam_workload \
  --mode relation --iters 4 --planner-threads 8 --repeat 1 \
  --json-out /tmp/beam.json
```

## 一般用户前后对比

真实 OneRec SID Trie 负载（256 branches）：

| 实现 | Host | E2E |
|---|---:|---:|
| PyTorch 批量 lm_head + Python Trie 遍历（一般用户） | 0.242 ms | 2.598 ms |
| KGE beam runner | 0.197 ms | 2.665 ms |

改为稀疏 Trie allowed-token 规划后，KGE Host 快 1.23×（0.197ms），E2E 基本持平（0.97×，2.665 vs 2.598ms）。旧 14.7× grouped/bucketed 对比属于内部消融，不是一般用户基线。详见[实测结果](../benchmarks/results.md)。

## 正确性保障

- 打分前校验 Trie 邻接与分支前缀；输出分支必须满足全部前缀约束。
- Hidden states 与 LM head 权重为只读输入；输出行按 branch/query 索引回填。
- 每次测量迭代都校验参考 logits 与分支约束。
- 大规模运行前建议先用较小 repeat/iters 验证。

## 相关报告

- `reports/constrained_beam_relation_validation.md`
- `reports/consolidated_results.md`
- `scripts/prepare_onerec_beam_workload.py`
