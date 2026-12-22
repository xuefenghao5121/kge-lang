---
title: "Constrained Beam"
description: "Plan beam-search branch constraints from a real OneRec SID Trie and score branches with aggregate ACLNN launches."
---

# Constrained Beam

Beam search with structured token constraints (for example OneRec semantic ID tries) produces a dynamic set of candidate branches per step. KGE-LANG treats each branch constraint and candidate logits read/write as relations, checks trie constraints on the Host, and aggregates scoring into device matmul launches.

## What it demonstrates

- Real OneRec SID Trie constraint validation over beam candidates;
- Host relation planning for 256 branches with shared hidden/weight tensors;
- ACLNN `lm_head` scoring + async double-buffered pipeline;
- Strict end-to-end validation of selected tokens/logits.

## Workload preparation

```bash
python3 scripts/prepare_onerec_beam_workload.py
```

The generated directory contains hidden states, LM head weights, trie edges, branch prefixes, and reference outputs.

## Build and run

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

## Typical-user before/after result

Real OneRec SID Trie workload (256 branches):

| Implementation | Host | E2E |
|---|---:|---:|
| PyTorch batched lm_head + Python trie traversal (typical user) | 0.242 ms | 2.598 ms |
| KGE beam runner | 0.197 ms | 2.665 ms |

After replacing full-vocab dense-mask planning with sparse Trie allowed-token planning, KGE Host is 1.23× faster (0.197 ms) and E2E is basically tied (0.97×, 2.665 vs 2.598 ms). The older 14.7× grouped/bucketed comparison was an internal ablation, not a typical-user baseline. See [Results](../benchmarks/results.md).

## How the plan stays correct

- Trie adjacency and branch prefixes are validated before scoring; emitted branches must satisfy all prefix constraints.
- Hidden states and LM head weights are read-only inputs; output rows are mapped back by branch/query index.
- The runner checks reference logits and selected branch constraints on every measured run.
- Large runs should first be checked on a smaller repeat/iteration count before full sweeps.

## Reports

- `reports/constrained_beam_relation_validation.md`
- `reports/consolidated_results.md`
- `scripts/prepare_onerec_beam_workload.py`
