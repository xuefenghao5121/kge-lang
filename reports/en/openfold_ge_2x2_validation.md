# OF-GE-2x2 Strict OpenFold GE 2×2 Matrix Validation Report

- Report date: 2026-12-31
- Repository branch: `xuefenghao5121/of-ge-2x2`
- Validated commit: `2c3032d763c8e37dba46c3368fde4cdebfcac11c`
- Result schema: `of_ge_2x2_matrix_v1`
- Evidence generated at (UTC): `2026-12-31T08:03:21.001638+00:00`
- Final verdict: **SHIP**
- Independent adversarial review: `/tmp/cursor-of-ge-t5/report.md` (blocker=0, major=0, minor=5, nit=5; report sha256 `8c23046ff66dd6bd5b7c53500505b0bf3d02e44376435b3ae8f0b445ae90e46e`)
- Accepted evidence root (outside the repository): `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean`

The Chinese-primary report is [../openfold_ge_2x2_validation.md](../openfold_ge_2x2_validation.md). The acceptance criteria and documentation checklist are in [`../../docs/design/of_ge_2x2_lowering.md`](../../docs/design/of_ge_2x2_lowering.md) §6.4 and §8.

## 1. Executive Summary

This validation ran the strict OpenFold GE 2×2 comparison on a real CANN 9.3.0 NPU environment through one matrix driver. The matrix covers 4 modules (pair, triangle, attention, evoformer_small) × 3 strategies (individual, grouped_by_length, padded_batch) × direct/lowered GE paths, giving 24 manual cells. Four additional lowered `--auto` cells bring the total to **28/28 passed, with failed_cells=0**.

Top-level result:

```text
ok=true
plan_ok=true
strict_2x2_ok=true
case_ok=true
differential_ok=true
auto_differential_ok=true
expected_cells=28
passed_cells=28
failed_cells=0
```

Key conclusions:

1. **Correct identities:** all 12 direct cells report `path=ge_direct_baseline`, `progressive_plan_verified=0`, and `kge_bound=0`; all 16 lowered cells (12 manual-strategy cells plus 4 auto cells) report `path=kge_ge_lowered`, `progressive_plan_verified=1`, and `kge_bound=1`.
2. **Differentials pass:** the 12 manual differential groups and 4 auto differential groups each compare 6 instances, with `max_abs_diff=0.0` against threshold `1e-5`.
3. **Complete artifacts:** independent review counted 28 cell JSON files, 28 stdout logs, 28 stderr logs, 28 `index.json` files, 168 NPZ files, and 28 planned commands. Every process had `rc=0` and `validation_ok=1`; no stdout JSON fallback was used.
4. **Independent host verification passed:** Cursor reran lowering, build, matrix, dry-run, help, and `git diff --check` in an isolated `/tmp` directory; all relevant return codes were 0.
5. **Timing semantics must remain separated:** the lowered-path `graph_construct_ms_sum` of approximately 363–397 ms is one-time GraphBuilder construction cost; Python lowering time is reported separately as `lowering_ms`. Steady-state timing remains roughly sub-millisecond to about 2 ms; the construction cost must not be described as a steady-state regression.
6. **Bounded scope:** the real-device run covers only the fixed six-length fixture, `warmup=2`, `iters=5`, and one CANN/device environment. A13 boundary lengths, all-unique e2e lengths, and cross-CANN-version behavior are outside these 28 cells.

## 2. Evidence Identity, Provenance, and Completeness

### 2.1 Source Snapshot and Hashes

The accepted run used a release snapshot corresponding to the commit rather than the development worktree:

| Item | Value |
|---|---|
| Run root / `summary.root` | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/src` |
| Planner | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/openfold_kge_planner_cli` |
| Version file | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/RELEASE.txt` |
| `RELEASE.txt` contents | `2c3032d763c8e37dba46c3368fde4cdebfcac11c` |
| Fixture | `/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl` |
| OpenFold source | `/mnt/workspace/.ai4s_deps` |
| Output directory | `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean` |

Independently recomputed artifact hashes:

| File | Size (bytes) | sha256 |
|---|---:|---|
| `summary.json` | 280660 | `82efbe473741426de87ec25910157210fb636a24a2279aee0e09f545136da620` |
| `summary.md` | 6597 | `c68a0701e3c46799758ed18cc574a8301f6550226b875e8ee14016490ab0fcc4` |
| `/tmp/cursor-of-ge-t5/report.md` | 17346 | `8c23046ff66dd6bd5b7c53500505b0bf3d02e44376435b3ae8f0b445ae90e46e` |

`summary.json` has no separate git SHA field (Cursor N5). The identity chain is therefore established by the release snapshot path, `RELEASE.txt`, matching hashes of the T5 scripts between the development worktree and snapshot, and the summary hashes above. This report records the full commit explicitly instead of relying only on the run-directory name.

### 2.2 Quarantined Duplicate-Launch Directory

An aborted dual-launch directory from an incident was quarantined at `/tmp/opencode/t5-verify/quarantine/t5-full-2c3032d-aborted-dual-20261231-155621/`. It lacks `summary.json` and `matrix.exit` and contains only some pair cells. It is **not passing evidence**. All conclusions in this report use only the clean locked run under `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean`.

### 2.3 The 28 Cells and Artifact Counts

| Class | Count | Identity |
|---|---:|---|
| Manual direct | 12 | 4 modules × 3 strategies; `ge_direct_baseline` / `progressive_plan_verified=0` / `kge_bound=0` |
| Manual lowered | 12 | 4 modules × 3 strategies; `kge_ge_lowered` / `progressive_plan_verified=1` / `kge_bound=1` |
| Auto lowered | 4 | One per module; all selected `padded_batch`; `kge_ge_lowered` / `progressive_plan_verified=1` / `kge_bound=1` |
| Total | **28** | `expected_cells=28`, `passed_cells=28`, `failed_cells=0` |

Independent filesystem counts were 28 `json/` cell JSON files, 28 stdout logs, 28 stderr logs, 28 NPZ `index.json` files, 168 NPZ files, and 28 planned commands. The planned cell-id set exactly matches `json/` and `summary.cells[]`; the `--out-json`, `--out-npz`, stdout, and stderr paths of all 28 commands are unique.

All 28 cells have `rc=0`, `validation_ok=1`, and `stdout_json_fallback=false`. Each of the 28 stderr files is 160 bytes and contains only the same `LD_PRELOAD` Warning (with different timestamps). Independent scanning found no `Traceback`, `RuntimeError`, `AssertionError`, `ERROR`, or `FAIL`. The 28 stdout logs contain no timeout, skip, fallback, or Exception.

## 3. Environment and Run Parameters

| Item | Value |
|---|---|
| CANN | 9.3.0; inner version `V100R001C13B066` |
| CANN path | `/home/developer/Ascend/cann-9.3.0` |
| Device nodes | `/dev/davinci12`, `/dev/davinci13` |
| `npu-smi` | 25.5.5, Ascend910; `npu-smi info` rc=0 |
| Python | 3.12.9 |
| numpy | 2.5.5 |
| torch | 2.10.0+cpu |
| torch_npu | 2.10.0.post7 |
| Fixed lengths | `59,59,48,48,32,32` |
| warmup / iters | `2` / `5` |
| Differential threshold | `1e-5` |
| Per-cell timeout | `1800` seconds |

CANN 9.3.0 results must not be mixed with historical CANN 9.2.0 reports. All direct/lowered/auto data in this run came from the same clean run and environment.

## 4. Canonical Command

The following command is copied exactly from line 8 of `summary.md` and `summary.json.command`. Its working directory was the release snapshot `/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/src`:

```bash
scripts/bench_ai4s_openfold_ge_2x2.py --openfold-source /mnt/workspace/.ai4s_deps --fixture /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl --planner /mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/2c3032d/openfold_kge_planner_cli --warmup 2 --iters 5 --differential-threshold 1e-5 --cell-timeout-seconds 1800 --out-dir /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean --out-json /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean/summary.json
```

This command is the audit record for the accepted evidence; do not reuse the same `--out-dir/--out-json` and overwrite it. For local reproduction, use the `/tmp` output paths in the reproduction section below.

## 5. Numerical Validation and Independent NPZ Reload

### 5.1 Maximum Errors Against the OpenFold CPU Reference

Direct and lowered cells report the same observed error against the same OpenFold CPU reference:

| Module | CPU reference `max_abs_err` |
|---|---:|
| pair | `5.085021257400513e-07` |
| triangle | `5.047768354415894e-07` |
| attention | `5.066394805908203e-07` |
| evoformer_small | `3.814697265625e-06` |

These values are below the matrix differential threshold of `1e-5`. The adapter's looser internal validation failure line is `0.05`; `0.05` is a gate threshold, not a measured accuracy statement, and must not be conflated with the observed errors above.

### 5.2 Direct-vs-Lowered Differentials

| Differential class | Groups | Compared instances per group | `max_abs_diff` | Threshold | Result |
|---|---:|---:|---:|---:|---|
| Manual differential | 12 | 6 | `0.0` | `1e-5` | All `ok=true` |
| Auto differential | 4 | 6 | `0.0` | `1e-5` | All `ok=true` |

All four auto cells selected `padded_batch`, and `planner.mapped_strategy` agrees with the recorded selection. Manual differentials also compare group structure; auto differentials currently perform the NPZ comparison without the additional group-structure comparison (Cursor M5; see §9). **[S1-DOC clarification (2027-01, follow-up status; the T5 `2c3032d` historical record is unchanged)]** This qualifier applies only to the T5 matrix driver (`bench_ai4s_openfold_ge_2x2.py`): its auto-differential group-structure follow-up (M5) remains open, and T5 matrix auto must not be described as structurally compared. The later OF-GE-Orch driver (`bench_ai4s_openfold_ge_orch.py`) runs group-structure comparison for both manual and auto differentials through `build_differential_entry()`, and the formal OF-GE-Orch evidence is 80/80 `structure_ok=true`; those 80/80 belong to a different driver/run and must not be misattributed to this T5 matrix.

### 5.3 NPZ Reload Methodology

The Cursor review did not rely only on the `summary.md` table. It used numpy to reload all 12 manual differential groups and all 4 auto-vs-selected-direct comparisons:

- NPZ keys are `(strategy, instance_id, length)`; each group covers 6 instances.
- Both `output` and `reference` arrays are `float32`.
- For the L=59 sample of all four modules, output shape is `(59, 59, 16)`.
- Every `max|direct.output - lowered.output|` was `0.0`.
- Negative probes with a missing file or extra key made the comparator return `ok=false`; leftover files not present in the index were ignored and did not affect comparison, as designed.

## 6. Complete Timing Tables and Semantics

The following 12 manual-matrix rows are numerically copied from the canonical `summary.md` (column order and decimal formatting are normalized for this table). Units are ms. `steady`, `graph_construct`, `lowering`, and `kge_host_extra` are summarized values for the corresponding cell.

| module | strategy | rc D/L | validation D/L | CPU maxerr | direct steady | lowered steady | direct graph_construct | lowered graph_construct | lowered lowering.ms | NPZ compared | max diff | kge_host_extra_ms | status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pair | individual | 0/0 | 1/1 | 5.085021257400513e-07 | 0.9714 | 0.9734 | 6.5453 | 380.6191 | 3.525687 | 6 | 0.0 | 377.599487 | ok |
| pair | grouped_by_length | 0/0 | 1/1 | 5.085021257400513e-07 | 0.4837 | 0.4994 | 3.4946 | 396.8711 | 2.810309 | 6 | 0.0 | 396.18680900000004 | ok |
| pair | padded_batch | 0/0 | 1/1 | 5.085021257400513e-07 | 0.1859 | 0.1808 | 1.4604 | 364.539 | 2.351871 | 6 | 0.0 | 365.430471 | ok |
| triangle | individual | 0/0 | 1/1 | 5.047768354415894e-07 | 1.3936 | 1.4059 | 17.3628 | 380.1174 | 14.993822 | 6 | 0.0 | 377.748422 | ok |
| triangle | grouped_by_length | 0/0 | 1/1 | 5.047768354415894e-07 | 0.701 | 0.6768 | 9.2519 | 368.4769 | 42.833641 | 6 | 0.0 | 402.058641 | ok |
| triangle | padded_batch | 0/0 | 1/1 | 5.047768354415894e-07 | 0.2621 | 0.2667 | 3.2127 | 363.2909 | 10.06166 | 6 | 0.0 | 370.13986000000006 | ok |
| attention | individual | 0/0 | 1/1 | 5.066394805908203e-07 | 1.9352 | 1.8791 | 19.9603 | 391.1224 | 43.486416 | 6 | 0.0 | 414.64851600000003 | ok |
| attention | grouped_by_length | 0/0 | 1/1 | 5.066394805908203e-07 | 1.1417 | 1.1172 | 9.7434 | 367.2118 | 17.218798 | 6 | 0.0 | 374.68719799999997 | ok |
| attention | padded_batch | 0/0 | 1/1 | 5.066394805908203e-07 | 0.8841 | 0.8478 | 3.4854 | 365.5313 | 12.940172 | 6 | 0.0 | 374.986072 | ok |
| evoformer_small | individual | 0/0 | 1/1 | 3.814697265625e-06 | 1.4373 | 1.3853 | 16.1889 | 378.1374 | 17.195508 | 6 | 0.0 | 379.14400800000004 | ok |
| evoformer_small | grouped_by_length | 0/0 | 1/1 | 3.814697265625e-06 | 0.7841 | 0.7328 | 8.2487 | 370.2343 | 12.447652 | 6 | 0.0 | 374.43325200000004 | ok |
| evoformer_small | padded_batch | 0/0 | 1/1 | 3.814697265625e-06 | 0.3557 | 0.3461 | 3.4159 | 362.5986 | 10.087661 | 6 | 0.0 | 369.270361 | ok |

### Auto Table

| module | selected strategy | rc | validation | CPU maxerr | steady ms | auto differential | max diff | status |
|---|---|---:|---:|---:|---:|---|---:|---|
| pair | padded_batch | 0 | 1 | 5.085021257400513e-07 | 0.1846 | true | 0.0 | ok |
| triangle | padded_batch | 0 | 1 | 5.047768354415894e-07 | 0.2659 | true | 0.0 | ok |
| attention | padded_batch | 0 | 1 | 5.066394805908203e-07 | 0.8498 | true | 0.0 | ok |
| evoformer_small | padded_batch | 0 | 1 | 3.814697265625e-06 | 0.3432 | true | 0.0 | ok |

### 6.1 Timing Definitions

- `steady`: for each group, after 2 warmup iterations, 5 calls to `run_graph_with_stream_async + stream.synchronize()` are timed and the median is taken. The cell's `steady_median_ms_sum` then sums these medians over the strategy's groups. It is the steady-state execution metric and excludes validation, NPZ writing, and output conversion.
- `graph_construct`: time to construct the Python/GE graph object. Direct cells use the legacy `build_graph`; lowered cells build a graph from the ScenarioPlan descriptor via `build_lowered_graph`. Values are summed over groups/batches and represent one-time graph construction.
- `graph_build`: time for `Session(...)` creation and `Session.add_graph(...)`, recorded separately from `graph_construct`. In the full cell JSON, `graph_build_ms_sum` ranges from 4.0383 to 22.9315 ms for the 12 direct cells and from 4.181 to 720.5915 ms for the 12 lowered cells; for example, the pair/individual sample has `graph_build_ms` around 700.2792 ms. It must not be folded into steady ms.
- `lowering.ms`: Python-side ScenarioPlan JSON parsing, verification, batch planning, and lowering to GE descriptors. It exists only for the lowered path.
- `input_h2d_ms` / `d2h_ms`: the lowered adapter's separate timing blocks for input tensor preparation/upload and output `to_host`, `np.asarray`, and reshape. The corresponding summary fields are null in the direct legacy adapter. These blocks lie outside the steady timing loop and should not be added to steady time and then labeled steady-state performance.
- `kge_host_extra_ms`: the matrix driver's estimate `lowering_ms + lowered graph_construct_ms_sum - direct graph_construct_ms_sum`. It explains one-time host construction overhead; it is not a same-strategy steady-state speedup ratio.

Accordingly, the lowered construction cost of approximately 363–397 ms and the Session/add_graph cost that can reach hundreds of milliseconds must be read as cold-start/one-time construction costs. The steady data does not show a significant same-strategy regression for lowered versus direct, but this report does not claim a runtime speedup either.

## 7. Independent Host Verification

The Cursor review compiled its planner independently under `/tmp/cursor-of-ge-t5/` and set `PYTHONDONTWRITEBYTECODE=1` and `PYTHONPYCACHEPREFIX=/tmp/cursor-of-ge-t5/pycache`. `/tmp/cursor-of-ge-t5/host-rcs.txt` records:

```text
lowering_rc=0
build_rc=0
matrix_rc=0
dryrun_rc=0
e2e_help_rc=0
matrix_help_rc=0
git_diff_check_rc=0
git_status_rc=0
```

Key host commands and logs:

| Command | rc | Log / evidence |
|---|---:|---|
| `python3 scripts/test_openfold_ge_lowering.py --planner /tmp/cursor-of-ge-t5/openfold_kge_planner_cli` | 0 | `/tmp/cursor-of-ge-t5/lowering.log` |
| `python3 scripts/test_openfold_ge_build.py --planner /tmp/cursor-of-ge-t5/openfold_kge_planner_cli` | 0 | `/tmp/cursor-of-ge-t5/build.log` |
| `python3 scripts/test_openfold_ge_2x2_matrix.py --planner /tmp/cursor-of-ge-t5/openfold_kge_planner_cli` | 0 | `/tmp/cursor-of-ge-t5/matrix.log` |
| `python3 scripts/bench_ai4s_openfold_ge_2x2.py --dry-run ... --out-json /tmp/cursor-of-ge-t5/dryrun-summary.json` | 0 | `/tmp/cursor-of-ge-t5/dryrun-summary.json` |
| `python3 scripts/bench_ai4s_openfold_kge_bound_e2e.py --help` | 0 | `/tmp/cursor-of-ge-t5/e2e-help.log` |
| `python3 scripts/bench_ai4s_openfold_ge_2x2.py --help` | 0 | `/tmp/cursor-of-ge-t5/matrix-help.log` |

The matrix test's key PASS line reports `cells=28 manual=24 auto=4` and covers `label_gates`, `json_fallback`, `npz_comparator`, `structure`, `metrics`, `summary`, and `e2e_helpers`. The dry run returned `dry_run=true`, `ok=true`, `expected_cells=28`, `planned_commands=28`, and `cells=[]`, and created neither `json/` nor `npz/`, clearly distinguishing planning mode from the real-device run.

## 8. Reproduction

Run the following commands from the repository root. The host tests do not require an NPU; a full matrix requires visible `/dev/davinci*` nodes, otherwise the driver preflight returns 2. Write all new artifacts under `/tmp`; do not write into the accepted evidence root or the source tree.

### 8.1 Build the Planner and Run Host Tests

```bash
g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \
  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp \
  -o /tmp/openfold_kge_planner_cli

source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"

python3 scripts/test_openfold_ge_lowering.py \
  --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_build.py \
  --planner /tmp/openfold_kge_planner_cli
python3 scripts/test_openfold_ge_2x2_matrix.py \
  --planner /tmp/openfold_kge_planner_cli
```

Without a device, first run the dry-run planning check:

```bash
python3 scripts/bench_ai4s_openfold_ge_2x2.py \
  --openfold-source /mnt/workspace/.ai4s_deps \
  --fixture /mnt/workspace/.ai4s_deps/tests/test_data/features.pkl \
  --planner /tmp/openfold_kge_planner_cli \
  --dry-run \
  --out-json /tmp/of_ge_2x2_dryrun.json
```

### 8.2 Real-Device Matrix with Outputs Under `/tmp`

```bash
source "${CANN:-/home/developer/Ascend/cann-9.3.0}/set_env.sh"
export OF=/mnt/workspace/.ai4s_deps
export FX="$OF/tests/test_data/features.pkl"
mkdir -p /tmp/of-ge-2x2-repro

python3 scripts/bench_ai4s_openfold_ge_2x2.py \
  --openfold-source "$OF" \
  --fixture "$FX" \
  --planner /tmp/openfold_kge_planner_cli \
  --warmup 2 \
  --iters 5 \
  --differential-threshold 1e-5 \
  --cell-timeout-seconds 1800 \
  --out-dir /tmp/of-ge-2x2-repro \
  --out-json /tmp/of-ge-2x2-repro/summary.json
```

For another CANN, fixture, or device, record the environment separately and do not mix results with this CANN 9.3.0 run. The release planner and summary hashes in the accepted evidence root are for audit; reproduction experiments should not overwrite that directory.

## 9. Boundaries, Non-Blocking Findings, and T6 Documentation Impact

### 9.1 Validation Boundaries

- Inputs are fixed to the six lengths `59,59,48,48,32,32` in `features.pkl`, with fixed `warmup=2` and `iters=5`; the results cannot be generalized to arbitrary lengths or arbitrary warmup/iteration counts.
- The real-device run covers only CANN 9.3.0 and the environment containing `/dev/davinci12` and `/dev/davinci13`; it was not rerun on CANN 9.2.0 or another Ascend model.
- A13 mask/shape boundaries such as `N=1`, `N=8`, `N=59`, `[59,8]`, and `[8,8,8]` are outside these 28 cells.
- The all-unique-length e2e degeneration scenario, where grouped strategy degenerates to individual, is not covered by this fixed repeated-length fixture.
- `summary.json` has no explicit git SHA field; identity relies on the release snapshot, `RELEASE.txt`, and script hashes.
- Raw `summary.json`, NPZ files, and logs were not copied into git. The repository stores this report and summary-level figures only.

### 9.2 Cursor Minor Follow-Ups

- **M1:** If the `validation_semantic` tag is stripped and both the unflatten target and primitive shape are mutated, the host gate still has a residual hole. Production lowering always adds the tag and all current real descriptors pass. Follow-up work should propagate output shapes, reject unknown semantics, and add adversarial cases.
- **M2:** The e2e path indexes `results` with `mapped_strategy`, while the adapter uses `strategy_inferred` as its key. This can mismatch when all-unique lengths make grouped strategy degenerate. The current repeated-length fixture does not trigger it.
- **M3:** Matrix negative tests mostly cover helpers and monkeypatching; there is not yet a reduced end-to-end subprocess matrix covering timeout, missing cell JSON, and nonzero rc.
- **M4:** The pair/triangle direct adapters can still return rc=0 when validation fails. The matrix driver independently checks JSON `validation_ok`, and this run did not trigger the issue. They should align with attention/evo adapters by exiting 1 on validation failure.
- **M5:** Auto differentials perform only NPZ comparison and not the additional group-structure comparison used by the manual path. The four auto NPZ/JSON structures were consistent in this run.

> **Follow-up status note (S1-DOC documentation erratum, 2027-01; the T5 `2c3032d` historical snapshot and the original M4/M5 entries above are preserved verbatim — nothing is deleted or rewritten)**
>
> - **M4 was fixed after T5 (O2-M3/O2-F1)**: in the T5 `2c3032d` historical snapshot, the M4 entry above covered only the shared pair/triangle `scripts/ge_openfold_adapter.py`: it could write failure JSON and still return rc=0, whereas the tails of `scripts/ge_openfold_attention_adapter.py` and `scripts/ge_openfold_evoformer_small_adapter.py` already ran `sys.exit(0 if res['validation_ok'] else 1)` based on `validation_ok`. Thus the M4 entry above is the accurately scoped historical record; it must not be rewritten to say that all three adapters had the same rc=0 defect at T5, nor that the unified fix already existed at T5. The later O2-M3/O2-F1 work unified `_validation_exit()` across all three direct adapters: only when the top-level `validation_ok` field is explicitly false/0 do they, after JSON writing, stdout printing and `GeApi.ge_finalize()`, print `validation failed: ...` to stderr and exit rc=1; missing/`None`/true `validation_ok` is not misjudged. O2-F1 added H16 (`test_direct_adapter_validation_exit`, AST+exec coverage of failure rc=1/stderr and no false positive when not run) for this contract, covered by the later S1 Host re-verification.
> - **M5 must be distinguished by driver**: the M5 entry above concerns the T5 matrix driver (`bench_ai4s_openfold_ge_2x2.py`), whose auto differential remains mainly NPZ comparison; that T5 follow-up remains open. The later OF-GE-Orch driver (`bench_ai4s_openfold_ge_orch.py`) runs group-structure comparison for both manual and auto differentials through `build_differential_entry()`; the formal OF-GE-Orch evidence is 80 differentials with 80/80 `structure_ok=true` (see the [Chinese report](../openfold_ge_orch_benefit.md) and the [English report](openfold_ge_orch_benefit.md)). Those 80/80 must not be read back as this T5 matrix (12 manual + 4 auto = 16 differential groups) having completed auto structure comparison.

### 9.3 Nit Follow-Ups

- **N1:** `cells[].path` in `summary.json` uses the short labels `direct`/`lowered`; the full paths are stored in cell JSON.
- **N2:** `plan_ok` remains true in successful summaries because invalid plans raise before summary creation; the field alone does not prove plan re-verification.
- **N3:** The NPZ comparator checks keys, shapes, and values but not dtype; all arrays in this run were `float32`.
- **N4:** The matrix test's PASS string unconditionally contains `preflight_exit2=1`; the branch is really executed on device-free hosts, while readers on hosts with devices should interpret the label carefully.
- **N5:** The summary lacks an explicit git SHA. This report closes the audit chain with the full commit, release snapshot, and hashes.

### 9.4 T6 Documentation Impact

- Adds the [Chinese-primary report](../openfold_ge_2x2_validation.md) and this full English report, plus an entry in the [English report index](README.md).
- Updates the root `README.md` and `README_EN.md` with OF-GE-2x2 completion status, report links, and T2/T3/T5 host-test commands.
- Adds a narrow `.gitignore` entry for the local `cpp/adapters/ai4s/openfold_kge_planner_cli` build product without removing tracked binaries.
- This same T6 changeset updates the 14 bilingual pages under `website/docs/`; generated `website/site/` and `website/node_modules/` are not committed.

## 10. Final Verdict and Release Recommendation

Independent host verification returned rc=0, and the official NPU evidence is consistent across hashes, counts, identity, logs, NPZ reload, and differential results. All 28/28 cells passed, and both manual and auto NPZ differentials were `0.0`. The Cursor review's blocker=0, major=0, minor=5, and nit=5 findings do not block T6 documentation synchronization.

**Final recommendation: SHIP.** This report may be published with T6 documentation as the formal OF-GE-2x2 strict OpenFold GE 2×2 validation record. M1–M5, N1–N5, A13 boundaries, and all-unique-length coverage should remain tracked hardening/extension work; the document must not present them as completed generic boundary validation or as a steady-state speedup claim.
