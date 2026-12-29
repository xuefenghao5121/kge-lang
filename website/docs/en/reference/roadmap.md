---
title: "Roadmap"
description: "KGE-LANG current capabilities, planned work, non-goals and milestones."
---

# Roadmap

## Currently supported

- Progressive relation hierarchy: `PrimitiveRelation (L0)` → `RelationGroup (L1)` → `ModuleTemplate/Instance (L2)` → `ScenarioPlan (L3)`;
- `PrimitiveInterpreter` + `HandlerRegistry` + `ModuleTemplateRegistry`;
- Core/adapter separation: `cpp/kge/core/`, `cpp/kge/backends/aclnn/`, `cpp/adapters/{qwen,ai4s}/`;
- ACLNN/GE paths, ScenarioPlan/template verification, fail-closed handler checks;
- Scenarios:
  - MoE/multitower/KV/Beam: ACLNN/GE 2×2, same-backend validation, KV plan/GE baseline boundaries;
  - GNO: strong vectorized baseline, ACLNN, dynamic-topology experiment;
  - OpenFold: PairTransition, Triangle, TriangleAttention (28 primitives), EvoformerSmallStack (21 primitives, simplified stack); ACLNN/GE real-module validation and multi-protein same-backend Cold/Steady tables;
- FP32 Cold/Steady protocol: warmup/iters, direct baseline, split cold execute/sync, separate GE graph build; validation outside timing.

## Planned work

1. **Shared HandlerRegistry migration**
   - Migrate GNO/KV/Beam/MoE runners to `ScenarioPlan + PrimitiveInterpreter + shared HandlerRegistry`;
   - Runners keep only plan/weights/IO;
   - Preserve existing validation and performance results.
2. **GNO completion**
   - GNO GE coverage;
   - Dynamic-topology incremental relation plans/caching.
3. **New AI4S scenarios**
   - SchNetPack/PaiNN + QM9;
   - MeshGraphNets/GraphCast;
   - MACE/NequIP;
   - Real PDE data, TFNO/DeepONet negative controls.
4. **Runtime/performance closure**
   - Locate the current FP32 ACLNN/PyTorch MatMul `sync_wait` anomaly;
   - Re-run stable final tables and sync reports/docmd.
5. **OpenFold extensions (optional)**
   - TriangleAttentionEndingNode / TriangleMultiplicationIncoming;
   - Selected real EvoformerBlock/Stack submodules (still not full AF2 pipeline).
6. **Engineering**
   - CostModel/cache/scheduling improvements;
   - Shared ScenarioPlan-to-GE lowering/interpreter;
   - Unified documentation/report protocol.

## Explicit non-goals/boundaries

- ACLNN/GE internal operator/kernel optimization is not the core contribution;
- No independent framework fork per model; new scenarios use templates/handlers/runner;
- No fabricated untested scenarios or cross-backend gains;
- Full AlphaFold/OpenFold pipeline and multi-TB databases/JAX are out of scope;
- 1M GE large MatMul, FNO NPU FFT and similar boundaries are explicitly marked untested/operator boundaries.

## Unified acceptance criteria

- Per scenario: implementation + compile + real-device validation + performance record;
- Same-backend gain checks: ACLNN direct baseline vs KGE+ACLNN, GE individual vs KGE+GE, PyTorch vs KGE+PyTorch;
- Cross-backend only coverage/replaceability;
- Strong/weak baselines separated; FP32; Cold/Steady dual metrics; validation outside timing;
- Negative results and boundaries recorded without exaggerating gains.
