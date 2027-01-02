---
title: "OpenFold GE Orchestration Benefit"
description: "OF-GE-Orch: ScenarioPlan relation ledgers, ABBA pairing, three-layer attribution, and boundaries."
---

# OpenFold GE Orchestration Benefit

This page documents OF-GE-Orch (OpenFold GE orchestration benefit attribution) methodology, relation ledgers, and CANN 9.3.0 real-device results. Full reports: [English report](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md) and [Chinese report (中文)](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md); design protocol (Chinese-only): [O0 design](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/docs/design/of_ge_orchestration_benefit.md); prior correctness/differential evidence: [T5 validation report (English)](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_2x2_validation.md). Chinese page: [OpenFold GE 编排收益实验](https://xuefenghao5121.github.io/kge-lang/zh/scenarios/openfold-ge-orchestration/).

## Relation modules (L2)

OF-GE-Orch reuses four small real OpenFold L2 module templates (`cpp/adapters/ai4s/ai4s_templates.hpp`):

| module_key | C++ `template_type` | Primitives per instance | `weight_bindings` | Template inputs | Note |
|---|---|---:|---|---|---|
| `pair` | `PairTransition` | 4 (`ln, lin1, relu, lin2`) | `pair_weights` | `pair_tensor, mask` | real PairTransition module |
| `triangle` | `TriangleMultiplicativeUpdate` | 18 | `triangle_weights` | `pair_tensor, mask` | triangle multiplication outgoing |
| `attention` | `OpenFoldTriangleAttention` | 28 | `attention_weights` | `pair_tensor, mask` | triangle attention |
| `evoformer_small` | `EvoformerSmallStack` | 21 | `evoformer_weights` | `pair_tensor, mask` | simplified pair-attention/MLP stack, **not** full AF2/Evoformer |

- Multiple instances of the same module share one weight set (`weight_storage=1`, module-level `weight_bindings`); this is the source of weight reuse.
- Each module instance in `ScenarioPlan` has `shape` `[1,L,L,c_z]` (`L=max_len` when padded).
- Modeling boundary: OpenFold primitive `reads` are always empty and conflict detection covers only `writes`; read/write conflict checking must not be claimed.

## Fine-grained relations (L0)

L0 is a `PrimitiveRelation` (`cpp/kge/core/progressive_relation.hpp`) with fields `id, module_instance_id, template_type, layer, op(OpKind), role, weight_storage, weight_binding, dtype, layout, shape, reads, writes, reducer, deps, padding_equivalent, contract, input_roles, attrs, output`.

**One L0 primitive ≠ one GE kernel ≠ one launch.** After lowering, one primitive may expand into multiple GE sub-ops. For example, `PairTransition.lin1` (`MatMul`) lowers to `Reshape(normed → [B*N*N, C])` → `MatMulV2(x2, W:lin1, b:lin1)` → `Reshape(y → [B,N,N,Ch])`. The smallest observable adapter dispatch unit is one `Session.run_graph_with_stream_async` per execution group per iteration; GE-internal kernel launches are not observable and are not claimed, and `ge_nodes`/`node_types` are used as structural proxies only.

Across six instances, per-cell L0 primitive totals are: pair `24`, triangle `108`, attention `168`, evoformer_small `126` (i.e. 4/18/28/21 per instance). KGE lowering inserts extra `Reshape` view nodes for attention/evoformer_small (padded: attention 48 vs direct 45, evoformer_small 38 vs direct 32; pair 9=9, triangle 35=35), yet output differentials remain `0.0`.

## Relation groups: semantic vs physical

| Dimension | Semantic RelationGroup | Physical execution group / GE batch |
|---|---|---|
| Source | `ScenarioPlan.groups[]` (C++ planner) | KGE `plan_batches()` (`scripts/kge_ge_lowering.py`) or legacy adapter `legacy_groups()` |
| Meaning | legal, shareable, jointly lowerable primitive set | one aggregated GE Graph/Session/run execution |
| Construction | greedy over `role`, `template_type`, strategy (`individual`/`grouped`/`padded`) and `can_group_primitives` | Union-Find over instances, ordered by minimum instance index |
| Validation | `verify_scenario_plan`: non-empty, known primitive references, pairwise legality, complete coverage | in-batch shape/N consistency, member coverage, inferred strategy structure matching `plan.strategy`; any failure fails closed |

**A semantic relation group is not a batch/execution group**; `groups[]` must not be called execution groups directly. `individual` has one execution group per instance (6 physical groups), `grouped_by_length` has 2 instances per group (3 physical groups), and `padded_batch` has 6 instances per group (1 physical group). Planner names are `individual`/`grouped`/`padded`; display names are `individual`/`grouped_by_length`/`padded_batch`.

### Relation ledger table (per-cell counts, identical across 5 rounds)

All 140 ledgers use schema `of_ge_orch_relation_ledger_v1`. Two `ledger_source` values are bound to paths:

- `kge_scenario_plan` (80 files, `path=kge_ge_lowered`, `progressive_plan_verified=1`): includes plan JSON, descriptor, complete `lowering_map`, and `plan_identity`;
- `observational_legacy_ge` (60 files, `path=ge_direct_baseline`, `progressive_plan_verified=0`): observational external ledger with `primitive_relations_summary=null`, `semantic_groups_summary=null`, `plan_identity=null`, but with execution groups, members, graph nodes, and `source_refs`. Primitive/semantic counts of 0 in legacy ledgers are an expected distinction, **not a failed KGE relation extraction**.

| module | L0 primitives | semantic groups (ind / group / pad) | execution groups (ind / group / pad) | members | padding_elements (ind / group / pad) | graph nodes direct (ind / group / pad) | graph nodes KGE (ind / group / pad) |
|---|---:|---|---|---:|---|---|---|
| pair | 24 | 24 / 12 / 4 | 6 / 3 / 1 | 6 | 0 / 0 / 7268 | 54 / 27 / 9 | 54 / 27 / 9 |
| triangle | 108 | 108 / 54 / 18 | 6 / 3 / 1 | 6 | 0 / 0 / 7268 | 210 / 105 / 35 | 210 / 105 / 35 |
| attention | 168 | 168 / 84 / 28 | 6 / 3 / 1 | 6 | 0 / 0 / 7268 | 270 / 135 / 45 | 288 / 144 / 48 |
| evoformer_small | 126 | 126 / 63 / 21 | 6 / 3 / 1 | 6 | 0 / 0 / 7268 | 192 / 96 / 32 | 228 / 114 / 38 |

`auto` semantic/physical counts equal `padded` (KGE auto selected `padded_batch` in all 20/20 auto cells). Padding counts `N²` space elements (`unit=space_elements`): `valid_elements = 2·59² + 2·48² + 2·32² = 13,618`, `padding_elements = 6·59² − 13,618 = 7,268`, `padding_ratio = 0.34798429570046924`; grouped/individual are 0. Summed gate counts over the 140 ledgers are primitive 8,520, semantic 3,905, execution 420, members 840, graph_nodes 13,200, and padding_elements 436,080.

## ScenarioPlan, fingerprints, and gates

The KGE path's only plan chain (the only grouping decision is the C++ planner + `plan_batches`; the driver/lowered adapter contain no second Python grouping implementation):

```text
C++ planner (openfold_kge_planner_cli.cpp)
  -> ScenarioPlan JSON (--dump-plan-json, scenario_plan_json.hpp)
  -> content_fingerprint / legacy_fingerprint / progressive_plan_verified
  -> Python load_scenario_plan validates schema/fingerprint/verified/structure
  -> plan_batches derives physical groups (Union-Find)
  -> lower_openfold_scenario builds GE descriptors
  -> build_lowered_graph -> GE Session/run
```

- **Fingerprint**: `content_fingerprint` is an FNV-1a 64 of canonical JSON; the hashed core contains `schema_version/kind/module/strategy/module_params/template/requests/instances/primitives/groups/plan_contract/verify`, excluding `source/fingerprints/timing_ms/progressive_plan_verified` and similar. `legacy_fingerprint` is for comparison with C++ only, not a gate.
- **Two-level gates**: L1 (Python, always run) requires `progressive_plan_verified==1`, `verify.ok`, matching recomputed fingerprint, and structural re-validation; L2 (C++ `--plan-json` re-verification) requires planner `verified==1` and matching `content_fingerprint`. In `--auto`/`--manual-strategy` mode the plan is exported by the same planner subprocess, so `c_reverify="n/a"`. Field tampering, wrong version, fingerprint mismatch, broken member coverage/dependencies/shape/padding equivalence/strategy structure all fail closed.
- **Evidence chain**: all 80 plan JSONs, 80 descriptor JSONs, and 80 KGE ledgers are persisted and traceable; for pair padded, `content_fingerprint=15724832207615420054`, `legacy_fingerprint=11947875261119924313`, `verified=1`, `progressive_plan_verified=1`, `strategy=padded`, `mapped_strategy=padded_batch`. `lowering_map` covers every layer of every batch and `primitive_ids` contains all members.
- **CostModel disclosure**: planner CostModel constants are calibrated for **ACLNN** multi-protein runs (`launch_ms=2.58/1.643`, `compute_unit=40.5e-6/17.94e-6`, `eff(b)=1/(1+0.2(b−1))`), not GE; GE selection quality is borrowed.

## Performance attribution (three layers)

### Seven-variant definitions and fair pairing

| Variant | Path/strategy source | Grouping source | Role | KGE-attributable |
|---|---|---|---|---|
| `ge_naive_individual` | legacy + `--manual-strategy individual` | `legacy_groups()` | **primary before baseline** | no |
| `ge_manual_grouped_by_length` | legacy + `--manual-strategy grouped_by_length` | `legacy_groups()` | strategy ablation | no |
| `ge_manual_padded_batch` | legacy + `--manual-strategy padded_batch` | `legacy_groups()` | **manual physical-strategy upper-bound ablation**, not the product baseline | no |
| `kge_ge_manual_individual` | scenario + `--manual-strategy individual` | `ScenarioPlan.groups` → `plan_batches` | isolate Host preparation and equivalence | Host preparation only |
| `kge_ge_manual_grouped_by_length` | scenario + `--manual-strategy grouped_by_length` | same | same | Host preparation only |
| `kge_ge_manual_padded_batch` | scenario + `--manual-strategy padded_batch` | same | same | Host preparation only |
| `kge_ge_auto` | scenario + `--auto` | same | **KGE orchestration option** | automatic decision + legality/fingerprint guarantees |

Pairing protocol: 4 modules × 7 variants × 5 ABBA rounds = **140 cells** (one independent subprocess per cell; round order forward/reverse/reverse/forward/forward, variant and module sequences both reversed); `warmup=2`, `iters=5`, lengths `59,59,48,48,32,32`, cell timeout 1800 s, differential threshold `1e-5`. Each variant is paired within the same module, lengths, warmup/iters; `ge_naive_individual` is the primary before baseline and `ge_manual_padded_batch` is only a manual-strategy upper-bound ablation. 80 differentials = 60 same-strategy manual + 20 auto-vs-selected-direct, each comparing 6 instances → 480 direct↔lowered NPZ file pairs (a paired-comparison count, not 960 distinct NPZ files; the formal run has 840 `.npz` files under `npz/` because some direct outputs are reused across manual/auto differentials); each NPZ holds 7 numeric arrays, i.e. **3,360 array-level numeric comparisons**, plus one string array excluded from numeric comparison.

### Core results (five-round medians, n=5, all low_confidence)

Steady `steady_median_ms_sum` (graph execution + stream sync only):

| module | ge_naive | kge_ind | ge_grouped | kge_grouped | ge_padded | kge_padded | kge_auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| pair | 5.5620 | 5.5635 | 2.7812 | 2.7803 | 0.9262 | 0.9269 | 0.9276 |
| triangle | 5.5646 | 5.5582 | 2.7817 | 2.7790 | 0.9260 | 0.9241 | 0.9267 |
| attention | 5.5523 | 5.5577 | 2.7753 | 2.7689 | 0.9339 | 0.9314 | 0.9262 |
| evoformer_small | 5.5563 | 5.5535 | 2.7733 | 2.7762 | 0.9263 | 0.9275 | 0.9274 |

> **Physical grouping gain ≠ KGE orchestration gain.** The roughly 2× (grouped_by_length) and 6× (padded_batch) steady decrease from `individual` is equally attainable on the legacy direct path with manual `--manual-strategy` (`strategy_gain` medians: grouped 2.0003–2.0017, padded 5.9427–6.0093); it is a strategy gain from reducing execution groups and **must not be attributed to KGE orchestration**.

| module | strategy gain: grouped | strategy gain: padded | parity: individual | parity: grouped | parity: padded | decision regret (ms) | host extra: ind / grp / pad (ms) |
|---|---:|---:|---:|---:|---:|---:|---|
| pair | 2.0010 | 6.0009 | 0.99973 | 1.00032 | 0.99871 | +0.0004 | +13.021 / +11.790 / +9.281 |
| triangle | 2.0003 | 6.0093 | 1.00176 | 1.00104 | 1.00443 | −0.0006 | +36.613 / +26.486 / +29.686 |
| attention | 2.0017 | 5.9427 | 1.00004 | 1.00184 | 1.00940 | −0.0077 | +77.138 / +65.296 / +36.853 |
| evoformer_small | 2.0014 | 6.0014 | 1.00058 | 0.99968 | 0.99978 | +0.0005 | +45.959 / +33.018 / +26.856 |

- **strategy gain**: `steady(ge_naive_individual) / steady(ge_manual_<s>)`, not KGE-attributable.
- **same-strategy parity**: `steady(direct_<s>) / steady(kge_ge_manual_<s>)`; together with the 80/80 zero output differentials it supports "output equivalence + steady parity", with no meaningful steady speedup or regression.
- **decision regret**: `steady(kge_ge_auto) − min_s steady(ge_direct_manual_s)` per round, then five-round median; ranges are in the report (pair [−0.0129, +0.0016], triangle [−0.0095, +0.0057], attention [−0.0285, −0.0026], evoformer_small [−0.0034, +0.0034]). **KGE auto selected `padded_batch` in 20/20 auto cells, decision regret is near zero, but it is low-confidence and does not prove a robust speedup**: these differences are <0.03 ms, all 60 paired series are `n=5`, `n_samples=5`, `low_confidence=true`, and negative values only mean auto was slightly faster in that round.
- **host extra**: KGE's same-strategy Host preparation extra cost has positive medians (about +9 to +77 ms); it is real cost, not benefit, and `kge_host_extra_ms` must not be added to steady.

### Host `disjoint_top_level_v2` protocol

```text
KGE host_prepare_ms =
    planner_ms
  + plan_load_ms
  + lowering_total_ms
  + graph_construct_ms_sum
  + graph_build_ms_sum
  + input_h2d_ms_sum

direct host_prepare_ms =
    graph_construct_ms_sum
  + graph_build_ms_sum
  + input_h2d_ms_sum

kge_host_extra_ms = host_prepare_ms(kge_ge_manual_<s>) - host_prepare_ms(ge_manual_<s>)
```

Nested/overlapping fields are not summed again (diagnostics only): `plan_ms`, `plan_batches_ms`, `lowering_ms`, `lowering_body_ms`, `descriptor_validate_ms`, `internal_load_plan_ms`, `internal_plan_batches_ms`, `ge_es_import_ms`, `session_teardown_ms_sum`, `adapter_e2e_ms`. `lowering_total_ms` includes internal load/analyze/lower/validate (currently one defensive reload/analysis, a real current cost); `graph_build_ms_sum` is `Session(...)` creation + `add_graph` (including GE runtime graph registration, not pure Python/CPU time); `adapter_e2e_ms` is a coarse sanity window not strictly comparable across direct/KGE. **Host prepare, cold, H2D/D2H, and validation must not be added to steady to claim end-to-end speedup**; the legacy `e2e_ms_sum` still equals steady.

**Host outlier and noise disclosure**: `kge_host_extra_ms` has two negative extremes — `evoformer_small` grouped round 3 (direct host_prepare `550.6858 ms` vs KGE `56.8949 ms`, delta `−493.7909 ms`, directly caused by direct `graph_build_ms_sum=538.7184 ms`) and `evoformer_small` individual round 5 (direct `133.4873 ms` vs KGE `95.1597 ms`, delta `−38.3276 ms`, direct `graph_build_ms_sum=111.6873 ms`). They are one-time Host timing spikes/noise and **must not be used to claim KGE saves Host cost**. This also corrects the T5 window: T5 lowered `graph_construct_ms_sum` (~363–397 ms) included the lazy `ge.es` import on the first batch and was not pure GraphBuilder cost; T5 lowered `graph_build_ms_sum` may include old Session destruction; O1a separated them into `ge_es_import_ms` and `session_teardown_ms_sum`, and the old `kge_host_extra_ms` (before O1a's `disjoint_top_level_v2` correction) is not an attribution basis.

### Numerical differentials and error

- 80/80 driver differentials pass: 60 manual same-strategy + 20 auto-vs-selected-direct, 80 groups × 6 instances = **480 direct↔lowered NPZ file pairs** (a file-pair comparison count, not 960 distinct NPZ files; the formal run's `npz/` actually contains 840 `.npz` files because some direct outputs are reused across manual/auto differentials); each NPZ holds 7 numeric arrays, corresponding to **3,360 array-level numeric comparisons**, plus one string array (`strategy`) excluded from the numeric max-abs-diff; direct-vs-lowered `max_abs_diff = 0.0` (threshold `1e-5`), all keys/shapes match, and group-structure comparisons pass for both manual and auto (80/80 `structure_ok=true`).
- Against the OpenFold CPU reference: pair `5.085021257400513e-07`, triangle `5.047768354415894e-07`, attention `5.066394805908203e-07`, evoformer_small `3.814697265625e-06`; **global maximum observed error `3.814697265625e-06`**, 140/140 `validation_ok=1`. **Threshold `0.05` is the adapter's loose failure gate, not a measured-precision claim.**
- Independent verifier: `ok=true`, `cells=140`, `diffs=80`, `npz_files_compared=480`, `independent_max_abs_diff=0.0`, `manifest_entries_checked=1708`, `error_count=0` (`/tmp/opencode/of-ge-orch/independent-verify-full.json`); `sha256-manifest.txt` has 1,708 lines (80 plans + 80 descriptors + 140 ledgers + 140 json + 280 logs + 980 NPZ-dir files + 8 root files).

## Boundaries and reproduction

### Boundaries and non-claims

- **Fixed workload**: one fixed six-instance fixture (`features.pkl`, lengths `59,59,48,48,32,32`) and four small real modules. Steady values are nearly identical across the four modules (a near-plateau across modules), dominated by the repeated GE execution/sync floor at these tiny shapes; **this must not be extrapolated to full OpenFold/AlphaFold end-to-end inference, protein-scale sequences, distributed inference, or production throughput**.
- **Statistical boundary**: all 60 paired series are round-median `n=5`, `n_samples=5`, `low_confidence=true`; this page adds no p-values/confidence intervals and does not claim statistical significance or universal optimality.
- **Host/end-to-end**: Host prepare, cold, D2H, and validation must not be added to steady; this run neither implemented nor validated `kge_ge_cached_async` (plan/graph/session cache and async overlap), and did not run a true request-level end-to-end test.
- **Other**: no claim that the CostModel is GE-calibrated (it is ACLNN-calibrated); no claim of read/write conflict detection (`reads` empty); `ge_manual_padded_batch` is only a manual physical-strategy upper-bound ablation, not the product baseline.
- **Uncovered**: second length vectors/larger protein counts/larger scale, other CANN versions or hardware, full EvoformerBlock/Stack and the full AF2 pipeline.

### Evidence identity and reproduction

- Base commit `a4d78aee9d646b091ff0edc8c923fea952c441a8`; dirty worktree snapshot (`git_dirty=true`, `summary.json` records `git_dirty_files=18`; `SNAPSHOT.txt` lists 17 entries, the difference being the `fusion_result.json` that appeared during the run; see report Section 8.4).
- Authoritative evidence root (outside the repository, read-only): `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae`; release snapshot: `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae` (local CPU synced view: `SNAPSHOT.txt` and `src/`; the NPU host also has the planner binary, see below); smoke+ gate: `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae` (7 variants, one round, 7/7 passed, 4 differentials, not a formal statistical source).
- Early-smoke/quarantine evidence boundaries (outside the repository, read-only; these are not the formal five-round 140-cell statistical source, and pass status differs by directory): `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke-20270101T0627Z-a4d78ae/` is an early 2-cell smoke with 2/2 passed and `orch.exit=0` but no `matrix.exit`; `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/quarantine/orch-smoke-20270101T062437Z-a4d78ae-wrapper-console/` is a wrapper/coverage-protection incident quarantine directory containing only `console.log` and `orch.exit=2`, with no `summary.json`/`matrix.exit`; it is **not passing evidence**; `orch-smoke7-20270101T0631Z-a4d78ae/` is a 7/7 PASS smoke+ gate (`orch.exit=0`, `matrix.exit=0`) but not a formal five-round statistical source, and it must not be changed to a failure.
- Lock/exit codes: `orch.lock` (0 bytes), `orch.exit=0`, `matrix.exit=0`; artifacts: 140 json, 280 logs, 80 plans, 80 descriptors, 140 ledgers, 840 NPZ + 140 `index.json`, 1,708 manifest lines; `summary.json` 3,484,527 bytes sha256 `c1c6117633aa0f71cd09f2babbed9f237146db3cb79a54be1d8a38d387234e2a`.
- Environment: CANN 9.3.0 (inner `V100R001C13B066`), Python 3.12.9, numpy 2.5.5, torch 2.10.0+cpu, torch_npu 2.10.0.post7, `npu-smi 25.5.5`, Ascend910 (`/dev/davinci4`, `/dev/davinci5`).
- Audit disclosures (CPU/NPU filesystem boundary): the release-root planner path recorded by the run had `exists=true`/`executable=true` in preflight, consistent with the evidence. The CPU Pod and NPU Pod `/mnt/workspace` trees are not shared and deployment used selective `rsync`; the planner was compiled on the NPU side under the release root, and the coordinator pulled only the evidence `--pull-dir` without the compiled artifact, so the local CPU view of that release root showed only `SNAPSHOT.txt` and `src/`. The coordinator re-checked on the NPU host via `/usr/local/bin/remote_tool.sh exec --no-sync`: `openfold_kge_planner_cli` still exists (383,112 bytes), sha256 `8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c`, matching the known snapshot hash; this is not a missing-artifact anomaly and is not listed as an O5 unresolved issue. For reproduction, still compile the planner from source into `/tmp` on the machine executing the benchmark (see the reproduction command below). The coordinator summary's "5-round padded/auto padding total 36,340" does not match the raw ledgers (7,268 per cell; 60 padded/auto cells total 436,080); this page and the report use the raw-ledger recomputation.

Reproduction (run from a source root containing `cpp/` and `scripts/`: a current worktree root, or `$REL/src` when using the remote release snapshot `$REL=/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae`; the release outer root `$REL` contains `SNAPSHOT.txt`, `src/`, and the compiled planner but is not itself the source root for the `cpp/...` paths. Write new output and the freshly compiled binary to `/tmp`; do not overwrite the release binary or the formal evidence directory):

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli

source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
export OF=${OF:-/mnt/workspace/.ai4s_deps}
mkdir -p /tmp/of-ge-orch-repro

python3 scripts/bench_ai4s_openfold_ge_orch.py \
  --modules pair,triangle,attention,evoformer_small \
  --rounds 5 --warmup 2 --iters 5 \
  --lengths 59,59,48,48,32,32 \
  --cell-timeout-seconds 1800 --differential-threshold 1e-5 \
  --planner /tmp/openfold_kge_planner_cli \
  --openfold-source "$OF" \
  --fixture "$OF/tests/test_data/features.pkl" \
  --out-dir /tmp/of-ge-orch-repro \
  --out-json /tmp/of-ge-orch-repro/summary.json \
  --require-npu
```

### Related pages

- English report: [reports/en/openfold_ge_orch_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_orch_benefit.md); Chinese report (中文): [reports/openfold_ge_orch_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_orch_benefit.md)
- Design document (Chinese-only): [docs/design/of_ge_orchestration_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/docs/design/of_ge_orchestration_benefit.md)
- Prior T5 report (English): [reports/en/openfold_ge_2x2_validation.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/en/openfold_ge_2x2_validation.md); Chinese original: [reports/openfold_ge_2x2_validation.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/reports/openfold_ge_2x2_validation.md)
- Existing OpenFold scenario page: [OpenFold / AlphaFold real-module scenario](ai4s-openfold.md)
- Methodology: [Methodology & Protocol](../benchmarks/methodology.md)
- Relation planning: [Relation Planning](../internals/relation-planning.md)
- Roadmap: [Roadmap and remaining tasks](../reference/roadmap.md)
- Chinese page: [OpenFold GE 编排收益实验](https://xuefenghao5121.github.io/kge-lang/zh/scenarios/openfold-ge-orchestration/)
