# OF-GE-Orch: OpenFold GE Orchestration Benefit Attribution Report (CANN 9.3.0 real device, 5 ABBA rounds)

- Report date: 2027-01-01
- Repository branch: `xuefenghao5121/of-ge-2x2`
- Base commit: `a4d78aee9d646b091ff0edc8c923fea952c441a8` (dirty worktree snapshot; see Section 2.2)
- Result schema: `of_ge_orch_benefit_v1`; ledger schema: `of_ge_orch_relation_ledger_v1`
- Evidence generated (UTC): `2027-01-01T06:31:21.884619+00:00`
- Authoritative evidence root (outside the repository, read-only): `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae`
- Single-round 7-variant smoke+ gate (outside the repository, read-only, not a formal statistical source): `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae`
- Design protocol: [docs/design/of_ge_orchestration_benefit.md](../../docs/design/of_ge_orchestration_benefit.md) (hereafter "O0 design"); prior T5 evidence and reports: [reports/openfold_ge_2x2_validation.md](../openfold_ge_2x2_validation.md), [reports/en/openfold_ge_2x2_validation.md](openfold_ge_2x2_validation.md)
- Chinese counterpart: [reports/openfold_ge_orch_benefit.md](../openfold_ge_orch_benefit.md)

> **One-sentence conclusion**: The 140-cell ABBA paired experiment shows that KGE+GE lowered and legacy GE direct are bit-exact equivalent in output (80/80 differentials, maximum absolute direct-vs-lowered difference `0.0` across 480 direct↔lowered NPZ file pairs (80 groups × 6 instances, corresponding to 3,360 array-level numeric comparisons)) and at parity in steady time (medians of the 12 same-strategy parity series are 0.99871–1.00940); KGE auto selected `padded_batch` in all 20/20 auto cells with round-median decision regret near zero (module medians −0.0077 to +0.0005 ms), but every paired series is low-confidence at n=5; the roughly 2×/6× steady gain from physical grouping is equally available through manual direct strategies and **must not be attributed to KGE orchestration**, so no end-to-end KGE speedup can currently be claimed.

## 1. Executive summary

This run executed `scripts/bench_ai4s_openfold_ge_orch.py` (schema `of_ge_orch_benefit_v1`) on a CANN 9.3.0 real device with a fixed six-instance fixture: 4 modules (`pair`, `triangle`, `attention`, `evoformer_small`) × 7 variants × 5 ABBA rounds = **140 cells** (7 cells per module per round), plus 80 differentials (60 same-strategy manual + 20 auto-vs-selected-direct). Top-level results are `ok=true`, `expected_cells=140`, `passed_cells=140`, `failed_cells=0`, `timeout_cells=0`, `label_gate_failed_cells=0`, `ledger_gate_failed_cells=0`, `failures=[]`, with `orch.exit=0` and `matrix.exit=0`.

Honest core findings:

1. **Output equivalence**: all 80/80 differentials pass; across 480 direct↔lowered NPZ file pairs (80 groups × 6 instances; each NPZ holds 7 numeric arrays, i.e. 3,360 array-level numeric comparisons in total, plus one string array excluded from numeric comparison) `max_abs_diff=0.0`, and all keys/shapes match. Group-structure comparisons also pass for both manual and auto differentials. Against the OpenFold CPU reference, the global maximum observed absolute error is `3.814697265625e-06` (evoformer_small); the other modules are `5.047768354415894e-07`–`5.085021257400513e-07`. The adapter's loose failure threshold `0.05` is a gate, not measured precision.
2. **Steady parity, not KGE speedup**: the `same_strategy_parity` medians for same-strategy direct vs KGE+GE lowered are 0.99871–1.00940 (n=5), with per-round spread covering the point estimates; same-strategy lowering provides no meaningful steady gain or regression. The roughly 2×/6× steady decrease from `ge_naive_individual` → `grouped_by_length` → `padded_batch` also exists on the legacy direct path (`strategy_gain` medians 2.0003–2.0017 and 5.9427–6.0093). It is a **physical grouping/batching strategy gain and must not be attributed to KGE orchestration**.
3. **Near-zero decision regret, low confidence**: KGE auto selected `padded_batch` in all 20/20 auto cells, matching the best direct manual variant in each paired round. `decision_regret_ms` (auto − best direct manual that round) has medians pair `+0.0004`, triangle `−0.0006`, attention `−0.0077`, evoformer_small `+0.0005` ms. These differences are tiny against the ~0.92 ms padded steady level, and all 60 paired series are `low_confidence=true` (`n=5`, `n_samples=5`). Negative values only mean auto was slightly faster in that paired round; they **do not prove a robust speedup**. The planner CostModel constants are calibrated for ACLNN, so GE selection quality is borrowed.
4. **Host extra cost is positive and reported separately**: under `disjoint_top_level_v2`, same-strategy `kge_host_extra_ms` medians are pair `+9.281`–`+13.021`, triangle `+26.486`–`+36.613`, attention `+36.853`–`+77.138`, and evoformer_small `+26.856`–`+45.959` ms. Two negative extremes (evoformer grouped round 3 `−493.7909 ms`, evoformer individual round 5 `−38.3276 ms`) are dominated by one-time `graph_build_ms_sum` spikes on the direct side; they are Host timing noise and **cannot be used to claim KGE saves Host cost**.
5. **Window discipline**: Host prepare, cold, H2D/D2H, validation, and adapter_e2e all sit outside steady timing and **must never be summed with steady to claim end-to-end speedup**. This run neither implemented nor validated `kge_ge_cached_async` (plan/graph/session cache and asynchronous overlap), and did not test larger-scale or real end-to-end OpenFold; stage-two work is in Section 9.3.

## 2. Evidence identity and reproduction command

### 2.1 Identity and integrity

| Item | Value |
|---|---|
| Recorded commit | `a4d78aee9d646b091ff0edc8c923fea952c441a8` |
| Dirty flag | `git_dirty=true`; driver records `git_dirty_files` length 18 (list in Section 2.2) |
| Release snapshot | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae` (local CPU synced view: `SNAPSHOT.txt` and `src/`; the NPU run host also has the compiled `openfold_kge_planner_cli` at the same path, see Section 2.3) |
| Evidence root | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae` |
| Driver | `scripts/bench_ai4s_openfold_ge_orch.py`; schema `of_ge_orch_benefit_v1` |
| Lock and exit codes | `orch.lock` (0 bytes, single-instance flock); `orch.exit=0`; `matrix.exit=0`; `console.log` records `ok=true`, 140 cells, 0 failed, 80 differentials |
| Summary hashes and sizes | `summary.json` 3,484,527 bytes, sha256 `c1c6117633aa0f71cd09f2babbed9f237146db3cb79a54be1d8a38d387234e2a`; `summary.md` 146,870 bytes, sha256 `652894750c12bb1bba4c6b6f3e1c78c0f53149229a799aae62318715e91a6dde`; `sha256-manifest.txt` 1,708 lines, sha256 `5acd5d01d482744239a89bfc2086925feed54d19770ae4b797c8391c11bde766` |
| Artifact counts | `json/` 140, `logs/` 280 (140×2), `plans/` 80, `descriptors/` 80, `ledgers/` 140, 840 NPZ files + 140 `index.json` (980 files under `npz/`), 1,708 manifest lines |
| Identity cross-check | The 8 key scripts under the release snapshot's `src/` (driver, ledger, timing, scenario adapter, three legacy adapters, lowering) have identical sha256 to the current worktree |

### 2.2 Dirty snapshot disclosure

This run was **not a clean tagged release**: commit `a4d78ae` was overlaid with 18 dirty worktree entries to produce the release snapshot. The 18 entries in `summary.json -> git_dirty_files` are:

```text
 M scripts/ge_openfold_adapter.py
 M scripts/ge_openfold_attention_adapter.py
 M scripts/ge_openfold_evoformer_small_adapter.py
 M scripts/ge_openfold_scenario_adapter.py
 M scripts/kge_ge_lowering.py
?? docs/design/of_ge_orchestration_benefit.md
?? docs/runbooks/
?? fusion_result.json
?? reports/orca_of_ge_2x2_retrospective.md
?? reports/orca_of_ge_orch_o2_f1_remediation.md
?? reports/orca_of_ge_orch_o2_pre_npu_review.md
?? scripts/bench_ai4s_openfold_ge_orch.py
?? scripts/ge_openfold_timing.py
?? scripts/of_ge_orch_ledger.py
?? scripts/orca_workflow_status.py
?? scripts/test_of_ge_orch_ledger.py
?? scripts/test_openfold_ge_orch.py
?? scripts/test_orca_workflow_status.py
```

The `git status --short` block in `SNAPSHOT.txt` lists 17 of these entries (without the untracked `fusion_result.json` that appeared during the run); `fusion_result.json` is also absent from the current worktree. This report treats the 18-entry `summary.json` record as authoritative and preserves this discrepancy disclosure (also see Section 8.4).

### 2.3 Environment

| Item | Value |
|---|---|
| CANN | 9.3.0, inner version `V100R001C13B066`; `/home/developer/Ascend/cann-9.3.0` |
| Python | `/opt/buildtools/python-3.12.9/bin/python3`, 3.12.9 |
| Dependencies | numpy 2.5.5, torch 2.10.0+cpu, torch_npu 2.10.0.post7 |
| NPU | `npu-smi 25.5.5`, Ascend910, devices `/dev/davinci4`, `/dev/davinci5` |
| Preflight | planner/fixture/openfold-source/cann/npu all `exists=true`, `ok=true`; `python_version_ok=true` |
| Fixture / source | `/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl`; `/mnt/workspace/.ai4s_deps` |

**Evidence identity and CPU/NPU filesystem-boundary disclosure**: the run records (`environment.json`, `summary.json.config.argv`, `resource_preflight`) point the planner at `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae/openfold_kge_planner_cli`, and the run-time preflight recorded `exists=true`, `executable=true` for that path, consistent with the run evidence. The CPU Pod and NPU Pod `/mnt/workspace` trees are **not shared**: deployment used selective `rsync` to place evidence and sources on the NPU host, and the planner was compiled on the NPU side under the remote release root; this round's coordinator pulled only the evidence `--pull-dir`, not the compiled release binary, so the local CPU worktree view of that release root shows only `SNAPSHOT.txt` and `src/`. The coordinator re-checked on the NPU host with `/usr/local/bin/remote_tool.sh exec --no-sync`: `$REL/openfold_kge_planner_cli` still exists (`-rwxrwxr-x`, 383,112 bytes) with sha256 `8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c`, matching the known snapshot planner hash. **This is not a missing-artifact evidence anomaly and is not listed as an O5 unresolved issue.** For reproduction, still compile the planner from source into `/tmp` on the machine executing the benchmark (see Section 2.4).

### 2.4 Authoritative run command and reproduction

The recorded command (`summary.json.command`, working directory is the release snapshot's `src/`) is:

```bash
scripts/bench_ai4s_openfold_ge_orch.py \
  --modules pair,triangle,attention,evoformer_small \
  --rounds 5 --warmup 2 --iters 5 \
  --lengths 59,59,48,48,32,32 \
  --cell-timeout-seconds 1800 \
  --differential-threshold 1e-5 \
  --planner /mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae/openfold_kge_planner_cli \
  --openfold-source /mnt/workspace/.ai4s_deps \
  --fixture /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl \
  --out-dir /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae \
  --out-json /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae/summary.json \
  --require-npu
```

This is the audit record of the formal evidence; **do not reuse the same `--out-dir/--out-json` to overwrite accepted evidence**. For reproduction, write to a fresh `/tmp` directory and first compile the planner from current sources. Run the compiler and Python reproduction commands from a source root containing `cpp/` and `scripts/`: a current worktree root, or `$REL/src` when using the remote release snapshot `$REL=/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae`. The release outer root `$REL` contains `SNAPSHOT.txt`, `src/`, and the compiled planner; it is not itself the source root for the `cpp/...` paths. Write the freshly compiled binary to `/tmp`; do not overwrite the release binary or formal evidence.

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

### 2.5 smoke+ gate

`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae` is the `pair` module, 7-variant, 1-round, warmup=2/iters=5 smoke+ run: `ok=true`, 7/7 cells passed, 0 failed/timeout/label/ledger-gate failures, 4 differentials (3 manual + 1 auto) with `max_abs_diff=0.0`, 7 ledgers, 4 plans/descriptors, 42 NPZ + 7 `index.json`, 93 manifest lines; all 15 paired series are `low_confidence=true` (n=1). It verifies the 7-variant chain, differentials and paired statistics are operational and is **not used as a formal 5-round statistical source**.

## 3. Experimental design: seven variants / ABBA / 140 cells / 80 differentials

### 3.1 Seven variants and fair pairing

| Variant id | Code path | Strategy source | Grouping source | Role | KGE-attributable |
|---|---|---|---|---|---|
| `ge_naive_individual` | legacy adapter + `--manual-strategy individual` | manual (most naive) | Python `legacy_groups()` | **primary before baseline** | no |
| `ge_manual_grouped_by_length` | legacy adapter + `--manual-strategy grouped_by_length` | manual | Python `legacy_groups()` | strategy ablation | no |
| `ge_manual_padded_batch` | legacy adapter + `--manual-strategy padded_batch` | manual | Python `legacy_groups()` | **manual physical-strategy upper-bound ablation**, not the product baseline | no |
| `kge_ge_manual_individual` | scenario adapter + `--manual-strategy individual` | planner `--strategy` forced | `ScenarioPlan.groups` → `plan_batches` | isolate plan/lowering/graph cost and equivalence | Host preparation only |
| `kge_ge_manual_grouped_by_length` | scenario adapter + `--manual-strategy grouped_by_length` | planner `--strategy` forced | same | same | Host preparation only |
| `kge_ge_manual_padded_batch` | scenario adapter + `--manual-strategy padded_batch` | planner `--strategy` forced | same | same | Host preparation only |
| `kge_ge_auto` | scenario adapter + `--auto` | planner CostModel automatic | same | **KGE orchestration option** | automatic decision + legality/fingerprint guarantees |

`ge_naive_individual` is the primary before baseline, following the repository methodology (manual padded/grouped runners are not used as the primary before baseline); `ge_manual_padded_batch` is only a manual physical-strategy upper-bound ablation and cannot be used to claim KGE-only benefit. The legacy adapters' default no-`--manual-strategy` three-strategy scan (`mode="direct"`) is rejected by the driver; every direct cell in this experiment explicitly requests a single strategy.

### 3.2 ABBA and scale

- 4 modules × 7 variants × 5 rounds = **140 cells**, one independent subprocess per cell; `--warmup 2 --iters 5`, lengths `59,59,48,48,32,32`, cell timeout 1800 s, differential threshold `1e-5`, `--require-npu`, `--enable-npz` (default on), single-instance flock.
- Within a module the variant order is fixed with same-strategy direct/lowered adjacent: `ge_naive_individual`, `kge_ge_manual_individual`, `ge_manual_grouped_by_length`, `kge_ge_manual_grouped_by_length`, `ge_manual_padded_batch`, `kge_ge_manual_padded_batch`, `kge_ge_auto`.
- The 5 actual round orders are **forward, reverse, reverse, forward, forward** (`summary.rounds`), i.e. the ABBA rotation designed as `r % 4 ∈ {0,1}` forward and `∈ {2,3}` reverse (variant and module sequences both reversed).
- Every cell immediately runs the label gate and ledger gate: 140/140 cells have `label_gate.ok=true` and `ledger_gate.ok=true`; 140/140 have `rc=0`, `timed_out=false`, `status=ok`, `validation_ok=1`, `top_validation_ok=1`.
- **80 differentials** = 60 `manual_same_strategy` (4 modules × 3 strategies × 5 rounds) + 20 `auto_vs_selected_direct` (4 modules × 5 rounds); each compares 6 instances → **480 direct↔lowered NPZ file pairs** (a paired-comparison count, not 960 distinct NPZ files; the formal run has 840 `.npz` files under `npz/` because some direct outputs are reused across manual/auto differentials). Each NPZ contains 7 numeric arrays, so the 480 pairs correspond to **3,360 array-level numeric comparisons**; one additional string array (`strategy`) is excluded from the numeric max-abs-diff. Both manual and auto differentials include group-structure comparison (`ignored_order=true`); all have `structure_ok=true`.

## 4. Relation ledger summary

### 4.1 Two ledger sources and counts

All 140 ledgers use `schema=of_ge_orch_relation_ledger_v1`. Note that each ledger file (`ledgers/*.ledger.json`) does **not** carry a top-level `gate_ok` field itself; the 140/140 gate results live in the aggregate summary at `summary.json -> ledgers[].gate_ok` and `summary.json -> cells[].ledger_gate.ok` (both 140/140 `true`):

- `kge_scenario_plan` (80 files, `path=kge_ge_lowered`, `progressive_plan_verified=1`): includes plan JSON, descriptor, primitive/semantic/execution counts, the complete `lowering_map`, and `plan_identity`;
- `observational_legacy_ge` (60 files, `path=ge_direct_baseline`, `progressive_plan_verified=0`): no KGE IR; `primitive_relations_summary=null`, `semantic_groups_summary=null`, `plan_identity=null`, `lowering_map=null`, but includes execution groups, members, graph nodes, and `source_refs` (runtime AST-resolved line numbers for `legacy_groups`/`run_group`/`build_graph`). Primitive/semantic counts of 0 in legacy ledgers are an **expected schema/source distinction, not a failed KGE relation extraction**.

Per module per round (the 5 rounds of a given module/variant have identical counts), **per cell** counts are below; `members` is 6 in every cell:

| module | L0 primitives | semantic groups (ind / group / pad; auto = pad) | execution groups (ind / group / pad; auto = pad) | padding_elements (ind / group / pad) | graph nodes direct (ind / group / pad) | graph nodes KGE (ind / group / pad) |
|---|---:|---|---|---|---|---|
| pair | 24 | 24 / 12 / 4 | 6 / 3 / 1 | 0 / 0 / 7268 | 54 / 27 / 9 | 54 / 27 / 9 |
| triangle | 108 | 108 / 54 / 18 | 6 / 3 / 1 | 0 / 0 / 7268 | 210 / 105 / 35 | 210 / 105 / 35 |
| attention | 168 | 168 / 84 / 28 | 6 / 3 / 1 | 0 / 0 / 7268 | 270 / 135 / 45 | 288 / 144 / 48 |
| evoformer_small | 126 | 126 / 63 / 21 | 6 / 3 / 1 | 0 / 0 / 7268 | 192 / 96 / 32 | 228 / 114 / 38 |

- L0 primitives per instance: pair 4, triangle 18, attention 28, evoformer_small 21 (totals 24/108/168/126 for six instances).
- **Semantic relation groups and physical execution groups must be distinguished**: semantic groups come from `ScenarioPlan.groups[]` (legal relation sets aggregated by role/strategy); execution/physical groups come from `plan_batches()` (KGE) or legacy `legacy_groups()` (direct), corresponding to one GE Graph/Session/run batch. A semantic group must not be called a batch/execution group.
- Summed gate counts over the 140 ledgers: primitive_relations 8,520; semantic_groups 3,905; execution_groups 420; members 840; graph_nodes 13,200; padding_elements 436,080. Each padded/auto cell has `padding_elements=7268`; across the 60 padded/auto cells the total is 436,080 (the 40 KGE padded+auto cells total 290,720). **Note**: the coordinator evidence brief's "5-round padded/auto padding total 36,340" cannot be reproduced from the 140 ledgers; 36,340 equals a single module and single padded variant across 5 rounds (5 × 7,268). This report uses the raw-ledger recomputation (also see Section 8.4).

### 4.2 Padding, graph nodes, and plan/descriptor evidence

- `padding_elements` counts `N²` space elements (`unit=space_elements`, excluding the batch dimension and `c_z` channels). For the T5 length vector, `valid_elements = 2·59² + 2·48² + 2·32² = 13,618`; the padded group has `N=59, B=6`, so `padding_elements = 6·59² − 13,618 = 7,268`, with `padding_ratio = 7,268 / 20,886 = 0.34798429570046924`; grouped/individual have `padding_elements=0`.
- **Graph nodes are not submission count**: the smallest observable adapter dispatch unit is one `Session.run_graph_with_stream_async` per execution group per iteration; GE-internal kernel launches are not observable and are not claimed. Generic KGE lowering inserts rank-alignment `Reshape` view nodes for attention/evoformer_small: attention padded 48 vs direct 45, evoformer_small padded 38 vs direct 32; the differences are all `Reshape` (48 vs 45, 38 vs 32); pair padded 9 = 9 and triangle padded 35 = 35. Despite different view-node counts, all 80 differential groups remain `0.0`.
- **Plan and descriptor artifacts are persisted**: 80 `plans/`, 80 `descriptors/`, and 80 KGE ledgers form a traceable chain. For `pair` padded, `plan_identity.content_fingerprint=15724832207615420054`, `legacy_fingerprint=11947875261119924313`, `verified=1`, `progressive_plan_verified=1`, `strategy=padded`, `mapped_strategy=padded_batch`, `cxx_reverify="n/a"` (in `--auto`/`--manual-strategy` mode the plan is exported by the same planner subprocess and no extra `--plan-json` re-verification is performed); `lowering_map` has 4 entries covering all 4 layers, each `primitive_ids` containing all 6 members.
- Modeling boundary: OpenFold primitive `reads` are always empty (`primitive_relations_summary.reads_nonempty=0`), and read/write conflict detection covers only `writes`; the project must not claim read/write conflict checking.

## 5. Timing tables (window boundaries)

### 5.1 Window definitions

- **steady (`steady_median_ms_sum`)**: after `--warmup 2` in the same process, five `--iters 5` repetitions of `run_graph_with_stream_async + synchronize` are summarized by median per execution group, then summed across execution groups. It covers **graph execution + stream sync only**; weight/input preparation, plan/lowering, GraphBuilder construction, Session/`add_graph`, Session teardown, H2D/D2H, output conversion, validation, and NPZ writing are outside timing. "Round median" in this report is the median of the 5 rounds' per-cell `steady_median_ms_sum`; range is the 5-round min/max.
- **cold (`cold_ms_sum`)**: first `run + synchronize` after graph construction, excluding H2D; includes first-execution/runtime/process behavior and must not be read as model-compute speedup.
- **Host prepare (`disjoint_top_level_v2`)**: sums only disjoint top-level sequential windows — KGE = `planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`; direct = `graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum`. Nested/overlapping fields (`plan_ms`, `plan_batches_ms`, `lowering_ms`, `lowering_body_ms`, `descriptor_validate_ms`, `internal_load_plan_ms`, `internal_plan_batches_ms`, `ge_es_import_ms`, `session_teardown_ms_sum`, `adapter_e2e_ms`) are diagnostics only and **are not summed again**.
- **Separate one-time/diagnostic windows**: `ge_es_import_ms` (first lazy `from ge.es` import, n=80, median 360.4094, range 355.2835–1856.1801 ms), `session_teardown_ms_sum` (old Session/out/dev/stream destruction, n=140, median 427.0167, range 138.6027–1133.2114 ms), `graph_construct_ms_sum` (GraphBuilder construction, 1.3147–24.2613, median 5.4405), `graph_build_ms_sum` (`Session(...)` creation + `add_graph`, including GE runtime graph registration, not pure Python/CPU time; median 10.6910, range 4.3463–538.7184 with the maximum from an outlier), `npz_write_ms_sum` (6.0570–9.1349), and `adapter_e2e_ms` (coarse sanity window, 1,327.3738–5,211.1559, median 2,234.0272; not strictly comparable across direct/KGE and attribution uses segmented fields).
- **Legacy key**: `e2e_ms_sum` still equals `steady_median_ms_sum` in the current schema (e.g. pair KGE padded r1 both 0.9243) and is not a true end-to-end time.

> Difference from T5 protocol: T5 lowered `graph_construct_ms_sum` (~363–397 ms) included the lazy `ge.es` import on the first batch (not pure GraphBuilder cost), and lowered `graph_build_ms_sum` could include old Session destruction. O1a separated them into `ge_es_import_ms` and `session_teardown_ms_sum`, so this run's `graph_construct_ms_sum` drops to the 1.3–24.3 ms level while import/teardown are disclosed as separate diagnostic fields.

### 5.2 steady five-round medians and ranges (ms)

Each cell is "5-round median [min, max]", n=5; every series is `round_medians` and low-confidence.

| module | ge_naive_individual | kge_ge_manual_individual | ge_manual_grouped | kge_ge_manual_grouped | ge_manual_padded | kge_ge_manual_padded | kge_ge_auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| pair | 5.5620 [5.5580, 5.5652] | 5.5635 [5.5630, 5.5690] | 2.7812 [2.7740, 2.7844] | 2.7803 [2.7787, 2.7837] | 0.9262 [0.9240, 0.9406] | 0.9269 [0.9243, 0.9274] | 0.9276 [0.9256, 0.9284] |
| triangle | 5.5646 [5.5606, 5.5792] | 5.5582 [5.5543, 5.5605] | 2.7817 [2.7794, 2.7947] | 2.7790 [2.7779, 2.7817] | 0.9260 [0.9210, 0.9350] | 0.9241 [0.9209, 0.9248] | 0.9267 [0.9194, 0.9283] |
| attention | 5.5523 [5.5499, 5.5693] | 5.5577 [5.5521, 5.5615] | 2.7753 [2.7734, 2.7788] | 2.7689 [2.7653, 2.8435] | 0.9339 [0.9266, 0.9522] | 0.9314 [0.9243, 0.9372] | 0.9262 [0.9237, 0.9278] |
| evoformer_small | 5.5563 [5.5505, 5.5727] | 5.5535 [5.5510, 5.5640] | 2.7733 [2.7696, 2.7811] | 2.7762 [2.7724, 2.7788] | 0.9263 [0.9257, 0.9282] | 0.9275 [0.9252, 0.9311] | 0.9274 [0.9223, 0.9292] |

Observation: steady values are nearly identical across the four small modules (individual ~5.55–5.57 ms, grouped ~2.77–2.78 ms, padded/auto ~0.92–0.93 ms), apparently dominated by the repeated GE execution/sync floor at these tiny shapes; this near-plateau across modules cannot be extrapolated to full OpenFold/AlphaFold or production throughput.

### 5.3 cold (`cold_ms_sum`, five-round median, ms)

| module | ge_naive_individual | kge_ge_manual_individual | ge_manual_grouped | kge_ge_manual_grouped | ge_manual_padded | kge_ge_manual_padded | kge_ge_auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| pair | 1177.18 | 1165.70 | 783.20 | 764.39 | 511.72 | 500.99 | 497.88 |
| triangle | 1728.48 | 1671.80 | 1101.85 | 1028.21 | 612.50 | 583.45 | 579.93 |
| attention | 1942.67 | 1826.62 | 1127.57 | 1088.19 | 649.80 | 614.70 | 626.70 |
| evoformer_small | 1819.84 | 1655.17 | 1023.41 | 1009.66 | 583.59 | 563.82 | 565.04 |

Overall range across 140 cells: 482.1143–2795.3895 ms. Cold mainly reflects fresh-process first graph execution/runtime initialization, and different strategies have different group counts; it must not be interpreted as model compute speed.

### 5.4 Host prepare segments (`disjoint_top_level_v2`, median ms)

Direct path (no planner/lowering fields; not filled with zeros in gaps):

| module | strategy | graph_construct_ms_sum | graph_build_ms_sum | input_h2d_ms_sum | host_prepare_ms [min, max] |
|---|---|---:|---:|---:|---:|
| pair | ge_naive_individual | 6.5782 | 18.1637 | 3.2881 | 28.0818 [27.3784, 30.8481] |
| pair | ge_manual_grouped | 3.6066 | 10.2412 | 1.8301 | 15.5886 [15.5043, 16.6311] |
| pair | ge_manual_padded | 1.3954 | 4.4574 | 1.7521 | 7.6357 [7.4070, 8.0828] |
| triangle | ge_naive_individual | 16.5350 | 18.9580 | 6.0546 | 41.8649 [41.3416, 83.4646] |
| triangle | ge_manual_grouped | 8.4618 | 10.6951 | 3.3938 | 22.4754 [22.3905, 32.5290] |
| triangle | ge_manual_padded | 3.2752 | 4.5972 | 2.3345 | 10.3751 [9.9051, 10.4478] |
| attention | ge_naive_individual | 19.3664 | 19.0270 | 5.0189 | 43.5724 [42.1642, 45.2360] |
| attention | ge_manual_grouped | 10.0517 | 11.0993 | 2.5979 | 23.6213 [23.3517, 24.4948] |
| attention | ge_manual_padded | 3.7059 | 4.5763 | 1.3192 | 9.5921 [9.3339, 10.5984] |
| evoformer_small | ge_naive_individual | 16.2405 | 18.9695 | 5.7887 | 41.7228 [40.5989, 133.4873] |
| evoformer_small | ge_manual_grouped | 8.1611 | 10.7400 | 3.8907 | 22.9793 [22.0944, 550.6858] |
| evoformer_small | ge_manual_padded | 3.0813 | 4.7199 | 4.7386 | 12.5737 [11.7543, 17.3136] |

KGE path (including planner/plan_load/lowering_total top-level windows):

| module | strategy | planner_ms | plan_load_ms | lowering_total_ms | graph_construct_ms_sum | graph_build_ms_sum | input_h2d_ms_sum | host_prepare_ms [min, max] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pair | kge_ge_manual_individual | 4.2949 | 2.5057 | 3.9540 | 6.3125 | 20.0436 | 3.4586 | 40.8808 [39.9487, 44.6879] |
| pair | kge_ge_manual_grouped | 5.1172 | 2.1122 | 3.2675 | 3.3880 | 10.9805 | 2.0239 | 28.4214 [26.8227, 43.8198] |
| pair | kge_ge_manual_padded | 4.6898 | 1.8846 | 2.5817 | 1.3466 | 5.0725 | 1.7366 | 17.3640 [15.9927, 50.0307] |
| pair | kge_ge_auto | 4.1222 | 1.9053 | 2.5571 | 1.3374 | 4.8873 | 1.7326 | 16.5836 [15.7552, 51.5572] |
| triangle | kge_ge_manual_individual | 6.2105 | 10.0083 | 17.1482 | 18.1110 | 21.0713 | 5.8494 | 80.3775 [77.9545, 93.4317] |
| triangle | kge_ge_manual_grouped | 6.2184 | 8.0710 | 11.7185 | 9.3595 | 12.1434 | 3.1088 | 50.5211 [48.8084, 70.4988] |
| triangle | kge_ge_manual_padded | 6.5587 | 6.8719 | 9.2870 | 3.3556 | 5.1209 | 2.1209 | 39.8882 [32.3391, 44.9211] |
| triangle | kge_ge_auto | 6.2542 | 6.8934 | 9.3797 | 3.3666 | 5.3288 | 2.1663 | 37.0467 [33.8226, 53.0497] |
| attention | kge_ge_manual_individual | 9.0243 | 34.6739 | 25.3543 | 23.9951 | 23.6314 | 4.5623 | 122.3742 [100.0048, 125.5193] |
| attention | kge_ge_manual_grouped | 11.8711 | 26.3924 | 18.5750 | 12.3159 | 12.9306 | 2.4855 | 88.9149 [81.5981, 95.5251] |
| attention | kge_ge_manual_padded | 6.4521 | 10.3045 | 13.9668 | 4.5039 | 5.3494 | 1.3019 | 46.8251 [41.0538, 65.4597] |
| attention | kge_ge_auto | 8.9832 | 10.1835 | 13.8878 | 4.5370 | 5.8138 | 1.2840 | 44.9583 [43.5606, 76.1326] |
| evoformer_small | kge_ge_manual_individual | 9.0654 | 11.3537 | 18.8371 | 20.2617 | 23.3436 | 5.8534 | 91.4282 [85.0740, 107.0980] |
| evoformer_small | kge_ge_manual_grouped | 6.9191 | 9.0411 | 13.2594 | 10.4521 | 13.4773 | 4.0503 | 57.9044 [55.1122, 87.4693] |
| evoformer_small | kge_ge_manual_padded | 6.4421 | 7.6709 | 10.3250 | 3.7106 | 5.4560 | 5.1825 | 38.9801 [36.6443, 43.0805] |
| evoformer_small | kge_ge_auto | 8.3148 | 7.7229 | 10.5504 | 3.7149 | 5.2061 | 5.6959 | 43.1866 [40.5130, 57.2226] |

(Note: `host_prepare_ms` is computed by summing the disjoint fields per round and then taking the 5-round median, so it can differ slightly from the sum of component medians; attribution uses the per-round `host_prepare_ms` in `summary.json`.)

Corrected Host conclusion: after O1a, KGE's extra Host preparation cost over direct is no longer dominated by a ~360 ms lazy import; it consists of `planner_ms` (~4–12 ms), `plan_load_ms` (~2–35 ms, higher for individual/grouped), `lowering_total_ms` (~3–25 ms, including one defensive reload/analysis that is a real current cost), and Session/add_graph differences. These are per-fresh-process prepare costs and **must not be added to steady to claim a speedup**, nor mixed with the old T5 `kge_host_extra_ms` (pre-O1a window correction, not used for attribution).

### 5.5 Data movement, validation, and error (five-round medians)

| module | variant | input_h2d_ms | d2h_ms | validation_ms | CPU reference max_abs_err |
|---|---|---:|---:|---:|---:|
| pair | ge_naive_individual | 3.2881 | 308.3555 | 1.1356 | 5.085021257400513e-07 |
| pair | kge_ge_manual_individual | 3.4586 | 306.4024 | 0.4349 | 5.085021257400513e-07 |
| pair | ge_manual_grouped | 1.8301 | 312.3869 | 0.9751 | 5.085021257400513e-07 |
| pair | kge_ge_manual_grouped | 2.0239 | 314.8813 | 0.3509 | 5.085021257400513e-07 |
| pair | ge_manual_padded | 1.7521 | 633.9309 | 0.8465 | 5.085021257400513e-07 |
| pair | kge_ge_manual_padded | 1.7366 | 629.4786 | 0.3364 | 5.085021257400513e-07 |
| pair | kge_ge_auto | 1.7326 | 636.5149 | 0.3357 | 5.085021257400513e-07 |
| triangle | ge_naive_individual | 6.0546 | 299.9102 | 1.1720 | 5.047768354415894e-07 |
| triangle | kge_ge_manual_individual | 5.8494 | 299.8555 | 0.4421 | 5.047768354415894e-07 |
| triangle | ge_manual_grouped | 3.3938 | 307.3611 | 1.0259 | 5.047768354415894e-07 |
| triangle | kge_ge_manual_grouped | 3.1088 | 308.1468 | 0.3471 | 5.047768354415894e-07 |
| triangle | ge_manual_padded | 2.3345 | 616.1870 | 0.9719 | 5.047768354415894e-07 |
| triangle | kge_ge_manual_padded | 2.1209 | 622.4588 | 0.3350 | 5.047768354415894e-07 |
| triangle | kge_ge_auto | 2.1663 | 630.8500 | 0.3301 | 5.047768354415894e-07 |
| attention | ge_naive_individual | 5.0189 | 302.2630 | 1.0331 | 5.066394805908203e-07 |
| attention | kge_ge_manual_individual | 4.5623 | 303.7789 | 0.4370 | 5.066394805908203e-07 |
| attention | ge_manual_grouped | 2.5979 | 307.2543 | 0.8473 | 5.066394805908203e-07 |
| attention | kge_ge_manual_grouped | 2.4855 | 312.0718 | 0.3454 | 5.066394805908203e-07 |
| attention | ge_manual_padded | 1.3192 | 618.9307 | 0.6745 | 5.066394805908203e-07 |
| attention | kge_ge_manual_padded | 1.3019 | 627.2670 | 0.3321 | 5.066394805908203e-07 |
| attention | kge_ge_auto | 1.2840 | 629.4344 | 0.3401 | 5.066394805908203e-07 |
| evoformer_small | ge_naive_individual | 5.7887 | 336.5260 | 1.9085 | 3.814697265625e-06 |
| evoformer_small | kge_ge_manual_individual | 5.8534 | 332.1288 | 0.4392 | 3.814697265625e-06 |
| evoformer_small | ge_manual_grouped | 3.8907 | 343.3584 | 1.2631 | 3.814697265625e-06 |
| evoformer_small | kge_ge_manual_grouped | 4.0503 | 343.2480 | 0.3522 | 3.814697265625e-06 |
| evoformer_small | ge_manual_padded | 4.7386 | 663.9480 | 0.9297 | 3.814697265625e-06 |
| evoformer_small | kge_ge_manual_padded | 5.1825 | 662.2521 | 0.3250 | 3.814697265625e-06 |
| evoformer_small | kge_ge_auto | 5.6959 | 659.4685 | 0.3218 | 3.814697265625e-06 |

Global ranges (140 cells): `input_h2d_ms_sum` 1.2623–9.1059, `d2h_ms_sum` 298.4908–673.0418, `validation_ms_sum` 0.3177–2.0071 ms. D2H sits outside steady and is large (~0.30–0.67 s summed per cell, growing with padded), so it must be reported separately and never merged into any steady speedup ratio. `validation_ok=1` and `top_validation_ok=1` hold for 140/140 cells; the global maximum observed CPU reference error is `3.814697265625e-06`, and the adapter's loose `0.05` threshold is only a gate, not a measured-precision claim.

## 6. Three-layer / five-class attribution

### 6.1 Framework

| Layer | Class | Comparison/formula | Attributability |
|---|---|---|---|
| ① Strategy gain | `strategy_gain[s]` | `steady[ge_naive_individual] / steady[ge_manual_<s>]` | **not KGE-attributable**: equally available with manual direct strategies |
| ② Orchestration benefit | `decision_regret_ms` | `steady[kge_ge_auto] − min_s steady[ge_manual_s]` per round | KGE-attributable: automatic decision/legality/fingerprint guarantees; **no steady speedup claimed** |
| ② Orchestration benefit | `same_strategy_parity` | `steady[direct_<s>] / steady[kge_ge_manual_<s>]` | shows lowering output equivalence and steady parity |
| ③ KGE net Host cost | `kge_host_extra_ms` | `host_prepare[kge_ge_manual_<s>] − host_prepare[ge_manual_<s>]` (`disjoint_top_level_v2`) | KGE-attributable: real current planner/plan_load/lowering/graph/Session cost |
| ④ Auto-decision cost | `auto_plan_delta_ms` | `plan_ms[auto] − plan_ms[manual_<selected>]` (also `planner_ms`, `planner_cold_plan_ms`) | KGE-attributable CostModel three-candidate selection cost |
| ⑤ Reuse/overlap | `kge_ge_cached_async` | plan/graph/session cache and async overlap | stage two, **not implemented/validated in this run, no claim** |

Explicitly not attributable: GE kernel performance, H2D/D2H bandwidth, the manual grouping strategy itself, GE/ACLNN/PyTorch cross-backend differences, GE compiler view folding, and Session lifetime differences (now separated). In addition, the planner CostModel constants are calibrated for **ACLNN** (`launch_ms=2.58/1.643`, `compute_unit=40.5e-6/17.94e-6`, `eff(b)=1/(1+0.2(b−1))`); GE selection quality is borrowed.

### 6.2 ① `strategy_gain` (ratio, n=5, all low_confidence)

| module | grouped_by_length median [min, max] | padded_batch median [min, max] | n |
|---|---|---|---:|
| pair | 2.0010 [1.9961, 2.0057] | 6.0009 [5.9166, 6.0173] | 5 |
| triangle | 2.0003 [1.9911, 2.0057] | 6.0093 [5.9509, 6.0569] | 5 |
| attention | 2.0017 [1.9993, 2.0042] | 5.9427 [5.8396, 6.0105] | 5 |
| evoformer_small | 2.0014 [1.9978, 2.0121] | 6.0014 [5.9844, 6.0161] | 5 |

**Interpretation boundary**: this is a physical/manual grouping gain (fewer execution groups) that the legacy direct path obtains as well; it must not be presented as KGE-exclusive benefit.

### 6.3 ② `same_strategy_parity` (ratio, n=5, all low_confidence)

Formula is direct / KGE-lowered; >1 means KGE-lowered was faster that round, <1 means direct was faster; both are parity within noise.

| module | individual median [min, max] | grouped_by_length median [min, max] | padded_batch median [min, max] | n |
|---|---|---|---|---:|
| pair | 0.99973 [0.99802, 1.00014] | 1.00032 [0.99652, 1.00079] | 0.99871 [0.99687, 1.01763] | 5 |
| triangle | 1.00176 [1.00011, 1.00409] | 1.00104 [0.99917, 1.00605] | 1.00443 [0.99589, 1.01223] | 5 |
| attention | 1.00004 [0.99791, 1.00209] | 1.00184 [0.97542, 1.00427] | 1.00940 [0.98953, 1.02250] | 5 |
| evoformer_small | 1.00058 [0.99858, 1.00391] | 0.99968 [0.99762, 1.00245] | 0.99978 [0.99613, 1.00065] | 5 |

**Interpretation boundary**: together with the 80/80 zero output differentials, the supported claim is "shared lowering is output-equivalent and at steady parity"; no steady speedup can be claimed. The attention grouped single-round minimum 0.97542 (round 4, KGE grouped 2.8435 ms) and padded single-round maximum 1.02250 are round-to-round spread.

### 6.4 ② `decision_regret_ms` (auto − best direct manual that round, ms, n=5)

| module | median | min | max | n |
|---|---:|---:|---:|---:|
| pair | +0.0004 | −0.0129 | +0.0016 | 5 |
| triangle | −0.0006 | −0.0095 | +0.0057 | 5 |
| attention | −0.0077 | −0.0285 | −0.0026 | 5 |
| evoformer_small | +0.0005 | −0.0034 | +0.0034 | 5 |

- KGE auto selected `padded_batch` in all 20/20 auto cells (consistent `auto_selected_strategy`), matching the manual optimum; **decision regret is near zero**.
- Negative values mean auto was slightly faster in that paired round, not a robust speedup; against the ~0.92 ms padded steady level these differences are <0.03 ms and low-confidence (n=5). The CostModel uses borrowed ACLNN calibration and covers only one length vector, so it does not prove robust optimality on other length distributions.

### 6.5 ③ `kge_host_extra_ms` (`disjoint_top_level_v2`, ms, n=5)

| module | individual median [min, max] | grouped_by_length median [min, max] | padded_batch median [min, max] | n |
|---|---|---|---|---:|
| pair | +13.021 [+11.867, +13.840] | +11.790 [+11.234, +27.982] | +9.281 [+8.357, +42.481] | 5 |
| triangle | +36.613 [+9.967, +42.262] | +26.486 [+17.062, +48.108] | +29.686 [+22.434, +34.473] | 5 |
| attention | +77.138 [+57.841, +81.947] | +65.296 [+57.244, +71.904] | +36.853 [+31.342, +55.868] | 5 |
| evoformer_small | +45.959 [−38.328, +66.499] | +33.018 [−493.791, +57.027] | +26.856 [+19.331, +30.904] | 5 |

**Interpretation boundary**: the medians are positive, meaning KGE pays roughly 9–77 ms extra Host preparation per fresh process under the current window definition; this is real cost, not a benefit. The two negative extremes come from direct-side outlier spikes (Section 8.3) and must not be read as KGE savings. Host preparation includes one-time session/add_graph costs and must not be added to steady.

### 6.6 ④ `auto_plan_delta_ms` (auto − same-module manual padded, ms, n=5)

| module | metric | median | min | max | n |
|---|---|---:|---:|---:|---:|
| pair | plan_ms | −1.1837 | −5.1922 | +34.9225 | 5 |
| pair | planner_ms | −1.1627 | −5.2030 | +34.8727 | 5 |
| pair | planner_cold_plan_ms | +0.0959 | +0.0897 | +0.1219 | 5 |
| triangle | plan_ms | +0.2566 | −7.8337 | +2.2783 | 5 |
| triangle | planner_ms | +0.2643 | −12.2596 | +2.3450 | 5 |
| triangle | planner_cold_plan_ms | +0.4061 | +0.3490 | +0.4282 | 5 |
| attention | plan_ms | +2.2119 | −19.0067 | +10.2958 | 5 |
| attention | planner_ms | +2.5853 | −19.4874 | +34.3853 | 5 |
| attention | planner_cold_plan_ms | +0.6236 | −23.4539 | +0.6304 | 5 |
| evoformer_small | plan_ms | +3.9734 | −2.2278 | +18.5407 | 5 |
| evoformer_small | planner_ms | +2.2586 | −2.3029 | +18.5335 | 5 |
| evoformer_small | planner_cold_plan_ms | +0.4302 | +0.4252 | +0.4988 | 5 |

`plan_ms`/`planner_ms` include planner subprocess creation and Python loading and are susceptible to process-level noise, so their min/max spread is large. In-process `planner_cold_plan_ms` (3-candidate build+verify+select vs 1 candidate) goes from +0.096 ms (pair) to +0.624 ms (attention; excluding the attention single-point −23.45 noise, the rest are positive). Automatic decision-making carries a measurable but small in-process selection cost; because `plan_ms` is noisy and every series is low-confidence, no robust end-to-end planning-latency benefit is claimed.

## 7. Numerical differentials and independent verification

### 7.1 Driver differentials

| Category | Groups | Instances per group | Paired NPZ file pairs (groups × instances) | `max_abs_diff` | Threshold | Result |
|---|---:|---:|---:|---:|---:|---|
| manual same-strategy (individual / grouped / padded) | 60 | 6 | 360 | 0.0 | `1e-5` | all `ok=true`, `passed=true` |
| auto vs selected direct (all `padded_batch`) | 20 | 6 | 120 | 0.0 | `1e-5` | all `ok=true`, `passed=true` |
| Total | 80 | 6 | **480** | **0.0** | `1e-5` | 80/80 passed |

> **480 / 3,360 convention (S1-DOC erratum)**: the 360/120/**480** entries in the table are counts of direct↔lowered **NPZ file pairs** (differential groups × 6 instances per group), not counts of distinct NPZ files and not counts of numeric arrays. The formal run's `npz/` directory actually contains 840 `.npz` files (some direct outputs are reused across manual/auto differentials, so there are not 960 distinct files). Each NPZ holds 7 numeric arrays (`output`, `reference`, `abs_err`, `max_abs_err`, `instance_id`, `length`, `batch_index`), so the 480 pairs correspond to **3,360 array-level numeric comparisons**; one additional string array (`strategy`) is excluded from the numeric max-abs-diff. The machine field `npz_files_compared=480` retains its file-pair semantics and is unchanged.

- All 80/80 differentials have matching keys/shapes, `npz_ok=true`, `structure_ok=true` (`ignored_order=true`), `missing_direct=[]`, `shape_mismatch=[]`, `over_threshold=[]`, `errors=[]`.
- Group-structure comparison covers both manual same-strategy and auto-vs-selected-direct (auto differentials now also run group-structure comparison).
- Observed error vs OpenFold CPU reference: pair `5.085021257400513e-07`, triangle `5.047768354415894e-07`, attention `5.066394805908203e-07`, evoformer_small `3.814697265625e-06` (identical across all 35 cells of the module); global maximum `3.814697265625e-06`. The adapter's loose fail line `max_abs_err <= 0.05` is a gate, not a measured-precision claim.

### 7.2 Independent verifier and manifest

- Independent verifier result `/tmp/opencode/of-ge-orch/independent-verify-full.json`: `ok=true`, `cells=140`, `diffs=80`, `npz_files_compared=480`, `independent_max_abs_diff=0.0`, `manifest_entries_checked=1708`, `error_count=0`. Its script is `/tmp/opencode/of-ge-orch/independent_verify_full.py` (read-only verification; writes nothing into the evidence tree).
- `sha256-manifest.txt` has 1,708 lines: `plans` 80, `descriptors` 80, `ledgers` 140, `json` 140, `logs` 280, `npz` 980 (840 `.npz` + 140 `index.json`), and 8 root-level files (`summary.json`, `summary.md`, `environment.json`, `environment.txt`, `planned_commands.json`, `console.log`, `orch.exit`, `matrix.exit`); total 1,708. Independent verification recorded that all 1,708 manifest hashes and the ledger hashes in cell gate records match; cell ledger records carry both `ledger_sha256` and `ledger_file_sha256`.

## 8. Gaps, noise/negatives, Host outliers, low-confidence warnings, and uncovered scope

### 8.1 `summary.json -> gaps` (12 entries, preserved as-is; no interpolation or zero-filling)

| Gap metric | cells_affected | reason | Note |
|---|---:|---|---|
| `auto_selected_strategy` | 120 | `not_applicable_manual_path` | non-auto cells have no such field |
| `planner_ms`, `plan_ms`, `plan_load_ms`, `plan_batches_ms`, `internal_plan_batches_ms`, `lowering_ms`, `descriptor_validate_ms`, `ge_es_import_ms`, `plan_content_fingerprint`, `plan_legacy_fingerprint` | 60 each | `not_applicable_direct_path` | direct path has no KGE plan/lowering fields; 10 × 60 = 600 cell-metric gaps |
| `plan_verified` | 140 | `mixed` | 60 direct cells `not_applicable_direct_path`, 80 KGE cells `field_absent` (verification lives in `plan.gate`/ledger `plan_identity`, not this flattened field) |

`failures=[]`, `timeout_cells=0`, `label_gate_failed_cells=0`, `ledger_gate_failed_cells=0`, `failed_cells=0`; no negative failures are hidden. Missing fields are not used for sums or back-filled.

### 8.2 Noise, low confidence, and statistical discipline

- All **60 paired series** (15 series definitions × 4 modules; each series includes strategy_gain, parity, decision_regret, kge_host_extra, auto_plan_delta, etc.) are marked `sample_type="round_medians"`, `n=5`, `n_samples=5`, `low_confidence=true`.
- `warnings` (1 entry): `60 paired series are low_confidence (n<5 or n_samples<20); round-median p95 is not an iteration sample; single/few-round differences are not conclusive`.
- This report adds no p-values or confidence intervals absent from the data and does not treat 5 rounds as a universal performance law. Per-round min/max are given in the tables; single-round numbers are not standalone conclusions.

### 8.3 Host outliers and one-time noise

| Location | Observation | Attribution boundary |
|---|---|---|
| `r03__o05__evoformer_small__ge_manual_grouped_by_length` vs `r03__o04__...kge_ge_manual_grouped_by_length` | direct host_prepare 550.6858 ms vs KGE 56.8949 ms → `kge_host_extra_ms = −493.7909 ms`; directly caused by direct `graph_build_ms_sum=538.7184 ms` (`graph_construct=8.0425`, `h2d=3.9249`) | one-time Session/add_graph Host timing spike; not a KGE Host saving |
| `r05__o22__evoformer_small__ge_naive_individual` vs `r05__o23__...kge_ge_manual_individual` | direct host_prepare 133.4873 ms vs KGE 95.1597 ms → `kge_host_extra_ms = −38.3276 ms`; direct `graph_build_ms_sum=111.6873 ms` | same; one-time Host noise |
| Other one-time spikes (diagnostics only, not summed) | `ge_es_import_ms` max 1856.1801 ms (a pair KGE individual round); `cold_ms_sum` max 2795.3895 ms (an attention KGE individual round); other `graph_build_ms_sum` spikes (triangle direct individual max 61.1331, evo direct individual max 111.6873) | import/first-run/runtime behavior, not model compute or orchestration benefit |

This report keeps those min values in the `kge_host_extra_ms` table while explicitly labeling them Host timing noise; the medians are positive. No "KGE saves Host cost" claim holds.

### 8.4 Evidence/summary discrepancies and audit disclosures (no silent number changes)

1. **Padding total**: the coordinator evidence brief states "5-round padded/auto padding_elements total 36,340", but recomputation from the 140 raw ledgers gives 7,268 per cell; all padded/auto cells (60 cells) total 436,080, and the KGE padded+auto cells (40 cells) total 290,720; 36,340 equals one module and one padded variant across 5 rounds (5 × 7,268). This report uses the raw-ledger recomputation.
2. **Dirty-file count**: `summary.json` records 18 entries, including the untracked `fusion_result.json` that appeared during the run; the `git status --short` block in `SNAPSHOT.txt` lists only 17 entries (without `fusion_result.json`). The other 17 entries agree.
3. **The planner binary not being visible locally is a CPU/NPU filesystem boundary, not a missing artifact**: as described in Section 2.3, CPU Pod and NPU Pod `/mnt/workspace` trees are not shared and deployment used selective `rsync`; the coordinator pulled only the evidence `--pull-dir` and not the release binary. Run-time preflight `exists=true`/`executable=true` is consistent, and the NPU-host re-check confirms the binary exists (383,112 bytes) with sha256 `8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c`, matching the known snapshot hash. This is not listed as an O5 unresolved issue; reproduction still compiles the planner from source into `/tmp`.
4. Apart from the disclosures above, spot checks of `summary.json` key numbers (140 cells, 80 differentials, 480 NPZ file pairs / 3,360 array-level numeric comparisons, max diff 0.0, global max_abs_err, all attribution medians/min/max/n, ledger counts) reproduce consistently from the raw cell JSONs, ledgers, and `summary.json` itself.

### 8.5 Uncovered scope

- **Single fixed workload**: one fixed six-instance synthetic packing fixture (lengths `59,59,48,48,32,32`, first sample 59 residues) and four small real OpenFold modules; no second length vector (e.g. a distribution where padded is not obviously optimal), larger protein counts, real protein-scale sequences/full OpenFold, distributed inference, or production throughput.
- **Near-plateau across modules**: steady values are nearly identical across the four modules, dominated by the repeated GE execution/sync floor at these tiny shapes; cannot be extrapolated to full AlphaFold/OpenFold end-to-end or production throughput.
- **Stage-two capabilities not covered**: `kge_ge_cached_async` (plan cache, graph/session cache, H2D/run/D2H overlap) is not implemented/validated; `--artifact-cache-dir` still reports not supported yet.
- **No end-to-end/no async**: the only meaningful cross-path comparison is segmented Host and steady; adapter_e2e is coarse and not strictly comparable across paths; D2H does not overlap compute; there is no true request-level end-to-end measurement.
- **Statistics and calibration**: all n=5 are low-confidence with no significance test; CostModel constants are ACLNN-calibrated (borrowed on GE); OpenFold primitive `reads` are always empty and read/write conflict detection is not implemented.
- **Environment**: only one CANN 9.3.0 (inner `V100R001C13B066`)/Ascend910 (`/dev/davinci4,5`) environment; no CANN-version or hardware cross-check.

## 9. Conclusions, claimable/not-claimable lists, and stage-two work

### 9.1 Claimable

1. On this fixed workload and environment, KGE+GE lowered and legacy GE direct are **bit-exact equivalent** on all 80 groups / 480 paired NPZ output files (corresponding to 3,360 array-level numeric comparisons; `max_abs_diff=0.0`, threshold `1e-5`); both manual and auto differentials pass group-structure comparison.
2. Against the OpenFold CPU reference, the global maximum observed absolute error is `3.814697265625e-06` (`validation_ok=1`, 140/140); `0.05` is only a loose gate.
3. Same-strategy lowered vs direct is at **steady parity** (12 parity medians 0.99871–1.00940, per-round spread covering the point estimates), with no meaningful steady speedup or regression.
4. The planner automatically selected `padded_batch` in 20/20 auto cells with round-median decision regret near zero (−0.0077 to +0.0005 ms); the decision comes from the C++ planner + ScenarioPlan without driver/adapter Python grouping logic, and relation ledgers, fingerprints, and gates are traceable (80 plan/descriptor files, 140 ledgers, 1,708 manifest lines).
5. KGE's current Host preparation extra cost is positive (medians +9.281 to +77.138 ms, `disjoint_top_level_v2`), with lazy import (`ge_es_import_ms`) and Session teardown (`session_teardown_ms_sum`) separated from the construction window and disclosed individually.
6. Physical/manual grouping (`ge_naive_individual` → grouped / padded) substantially reduces execution groups and steady time (~2× / 6×, equally available on the manual direct path), and padding (7,268 elements per padded cell, ratio 0.347984) and graph-node changes are recorded.

### 9.2 Not claimable

1. The roughly 2×/6× grouped/padded steady decrease must not be presented as KGE-exclusive orchestration benefit or end-to-end speedup.
2. No claim that KGE is steady-time faster than direct; parity and regret are low-confidence, and negative regret is not a robust speedup.
3. No statistical significance, universal optimality, or generalization to other length distributions/full OpenFold/AlphaFold/production throughput — one fixed six-instance fixture, n=5, one CANN/hardware environment.
4. `max_abs_err <= 0.05` must not be presented as measured precision (global observed maximum is `3.814697265625e-06`).
5. Host prepare, cold, D2H, validation must not be summed with steady to claim end-to-end speedup; `adapter_e2e_ms` must not be strictly compared across paths.
6. The two negative `kge_host_extra_ms` extremes (−493.7909 / −38.3276 ms) must not be presented as KGE Host savings; they are one-time direct-side graph_build spikes.
7. No claim that `kge_ge_cached_async` cache reuse or async overlap is implemented/validated.
8. No claim that the CostModel is GE-calibrated (it is ACLNN-calibrated and borrowed on GE), and no claim of read/write conflict detection (`reads` empty).

### 9.3 Stage-two work

- **Cached/async**: implement and validate `kge_ge_cached_async` — cross-process plan cache (`--plan-json` consumption mode with separate `load_ms`), `(module, strategy, lengths, content_fp)` graph/session cache, and cross-batch H2D/run/D2H pipeline overlap; acceptance requires non-degraded NPZ differentials and identical ledger `execution_groups`, failing closed otherwise.
- **Host deduplicated loading**: `lowering_total_ms` currently includes one defensive reload/plan analysis (a real current cost); stage two should split/deduplicate loading and analysis, reduce repeated `load_scenario_plan`/`plan_batches`, and re-evaluate Host preparation benefit only after the fixed `plan_load_ms`/`lowering_total_ms` cost is reduced.
- **Larger scale / real end-to-end**: cover more length vectors (including distributions where padded is not optimal to test auto-decision diversity), larger protein counts/real protein scales, real OpenFold/AlphaFold end-to-end chains, async overlap and throughput; recalibrate the GE CostModel independently and increase rounds/samples to escape low confidence.
- **O5 final review (completed, verdict PASS)**: O1a/O1b/O2/O2-F1/O3/O4 are complete; the O5 final review and the O5-F1 targeted re-check are done, with final verdict **PASS** and open blocker/major/minor = **0/0/0** after O5-F1. The originally recorded MNR-01 was withdrawn by O5-F1 as a review citation error, and MNR-02 remains a non-blocking follow-up schema/ergonomics suggestion (not counted as a deliverable defect). See the [O5 final review report](../orca_of_ge_orch_o5_final_review.md) (Section 4 Findings and Section 10 O5-F1 re-check).

## 10. Appendix: evidence file map and reproduction/audit commands

### 10.1 Evidence file map (all outside the repository, read-only)

```text
/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae/
  summary.json  summary.md  orch.lock  orch.exit  matrix.exit  console.log
  environment.json  environment.txt  planned_commands.json
  plans/        80 ScenarioPlan JSON files
  descriptors/  80 lowered descriptor JSON files
  ledgers/      140 of_ge_orch_relation_ledger_v1 JSON files
  json/         140 cell JSON files
  logs/         280 stdout/stderr logs
  npz/          840 .npz files + 140 index.json files
  sha256-manifest.txt   1,708 lines
```

- smoke+: `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae/` (7 cells, 4 differentials, 42 NPZ + 7 index).
- Early-smoke and quarantine evidence boundaries (all outside the repository, read-only; **not** formal 140-cell evidence, and their pass/fail status must not be rewritten):
  - `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke-20270101T0627Z-a4d78ae/`: early 2-cell smoke; `summary.json` records `ok=true`, 2/2 passed and `orch.exit=0`, but there is **no `matrix.exit`**; it is not the formal five-round 140-cell evidence.
  - `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/quarantine/orch-smoke-20270101T062437Z-a4d78ae-wrapper-console/`: wrapper/coverage-protection incident quarantine directory containing only `console.log` and `orch.exit=2`, with **no `summary.json`/`matrix.exit`**; it is not passing evidence.
  - The smoke+ directory above, `orch-smoke7-20270101T0631Z-a4d78ae/`, is a **7/7 PASS** smoke+ gate (`orch.exit=0`, `matrix.exit=0`), but it is not a formal five-round statistical source and must not be changed to a failure.
- Release snapshot: `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae/` (local CPU synced view: `SNAPSHOT.txt`, `src/`; the NPU host also has the planner binary, see Section 2.3).
- Independent verifier: `/tmp/opencode/of-ge-orch/independent-verify-full.json` and `/tmp/opencode/of-ge-orch/independent_verify_full.py`.
- T5 historical evidence (read-only reference, not overwritten): `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean/`.

Reproduction/audit commands (read-only; write nothing into the evidence tree):

```bash
python3 -I - <<'PY'
import json
root = '/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae'
s = json.load(open(root + '/summary.json'))
print(s['ok'], s['expected_cells'], s['passed_cells'], len(s['differentials']), len(s['pairs']))
print('max_diff', max(r['direct_vs_lowered_max_abs_diff']
      for d in s['differentials'] for r in d['rows']))
print('attr keys', sorted(s['attribution']))
print('gaps', [(g['metric'], g.get('n_cells'), g['reason']) for g in s['gaps']])
PY
# Independent verification (read-only; if the script/environment still exist)
python3 -I /tmp/opencode/of-ge-orch/independent_verify_full.py 2>/dev/null || true
```

Key related links:

- O0 design: [docs/design/of_ge_orchestration_benefit.md](../../docs/design/of_ge_orchestration_benefit.md)
- Chinese report: [reports/openfold_ge_orch_benefit.md](../openfold_ge_orch_benefit.md)
- Chinese/English docmd pages: [website/docs/zh/scenarios/openfold-ge-orchestration.md](../../website/docs/zh/scenarios/openfold-ge-orchestration.md), [website/docs/en/scenarios/openfold-ge-orchestration.md](../../website/docs/en/scenarios/openfold-ge-orchestration.md)
- T5 report: [reports/openfold_ge_2x2_validation.md](../openfold_ge_2x2_validation.md)
