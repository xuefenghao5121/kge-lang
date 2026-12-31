#!/usr/bin/env python3
"""Host-only tests for the OpenFold GE strict 2x2 matrix driver (T5)."""
import argparse
import contextlib
import copy
import glob
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import bench_ai4s_openfold_ge_2x2 as matrix  # noqa: E402
import bench_ai4s_openfold_kge_bound_e2e as e2e  # noqa: E402


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def expect_arg_error(argv):
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            matrix.parse_config(argv)
    except SystemExit as exc:
        check(int(exc.code) == 2,
              f"expected argparse exit 2 for {argv}, got {exc.code}")
        return str(stderr.getvalue())
    raise AssertionError(f"expected argparse error for {argv}")


def valid_direct_doc(strategy, *, graph_construct_ms_sum=1.25):
    return {
        "backend": "ge",
        "path": "ge_direct_baseline",
        "kge_bound": 0,
        "manual_baseline": 1,
        "mode": "manual_strategy",
        "manual_strategy": strategy,
        "auto_selected_strategy": None,
        "plan": None,
        "lowering": None,
        "progressive_plan_verified": 0,
        "validation_ok": 1,
        "results": {
            strategy: {
                "groups": 1,
                "validation_ok": 1,
                "steady_median_ms_sum": 1.5,
                "steady_min_ms_sum": 1.4,
                "cold_ms_sum": 2.0,
                "graph_build_ms_sum": 0.3,
                "graph_construct_ms_sum": graph_construct_ms_sum,
                "max_abs_err": 5e-7,
                "group_details": [
                    {"validation_ok": 1, "instance_ids": [1, 2],
                     "lengths": [59, 59], "B": 2, "N": 59}
                ],
            }
        },
        "plan_plus_steady_ms": None,
    }


def valid_lowered_manual_doc(strategy, *, graph_construct_ms_sum=2.5):
    return {
        "backend": "ge",
        "path": "kge_ge_lowered",
        "kge_bound": 1,
        "manual_baseline": 0,
        "mode": "manual_strategy",
        "manual_strategy": strategy,
        "auto_selected_strategy": None,
        "progressive_plan_verified": 1,
        "validation_ok": 1,
        "plan": {
            "source": "planner",
            "progressive_plan_verified": 1,
            "gate": {
                "schema_ok": 1,
                "fingerprint_ok": 1,
                "structure_ok": 1,
                "c_reverify": "n/a",
            },
            "plan_ms": 0.5,
        },
        "lowering": {"strategy_inferred": strategy, "ms": 0.75},
        "results": {
            strategy: {
                "groups": 1,
                "validation_ok": 1,
                "steady_median_ms_sum": 1.6,
                "steady_min_ms_sum": 1.5,
                "cold_ms_sum": 2.1,
                "graph_build_ms_sum": 0.4,
                "graph_construct_ms_sum": graph_construct_ms_sum,
                "lowering_ms_sum": 0.75,
                "input_h2d_ms_sum": 0.1,
                "d2h_ms_sum": 0.2,
                "validation_ms_sum": 0.05,
                "max_abs_err": 5.1e-7,
                "group_details": [
                    {"validation_ok": 1, "instance_ids": [1, 2],
                     "lengths": [59, 59], "B": 2, "N": 59}
                ],
            }
        },
        "plan_plus_steady_ms": 2.1,
    }


def valid_auto_doc(selected="padded_batch"):
    doc = valid_lowered_manual_doc(selected)
    doc["mode"] = "auto"
    doc["manual_strategy"] = None
    doc["auto_selected_strategy"] = selected
    doc["planner"] = {"mapped_strategy": selected, "verified": 1}
    return doc


def make_artifact_pair(base_dir, *, strategy="individual",
                       instances=None, threshold_exact=True):
    import numpy as np
    if instances is None:
        instances = [
            (1, 59), (2, 59), (3, 48), (4, 48), (5, 32), (6, 32)
        ]
    direct_dir = os.path.join(base_dir, "direct")
    lowered_dir = os.path.join(base_dir, "lowered")
    os.makedirs(direct_dir, exist_ok=True)
    os.makedirs(lowered_dir, exist_ok=True)
    d_index, l_index = [], []
    for idx, (instance_id, length) in enumerate(instances):
        c_dim = 3
        ref = (np.arange(length * length * c_dim, dtype=np.float32)
               .reshape(length, length, c_dim) / 1000.0)
        out = ref + np.float32(1e-4 * (idx + 1))
        for directory, entries, prefix in (
            (direct_dir, d_index, "d"), (lowered_dir, l_index, "l")
        ):
            filename = (
                f"{strategy}__group000__instance{instance_id:03d}"
                f"__L{length}.npz"
            )
            np.savez(
                os.path.join(directory, filename),
                output=out,
                reference=ref,
                abs_err=np.abs(out - ref).astype(np.float32),
                max_abs_err=np.float32(np.abs(out - ref).max()),
                instance_id=np.int64(instance_id),
                length=np.int64(length),
                batch_index=np.int64(0),
                strategy=np.asarray(strategy),
            )
            entries.append({
                "strategy": strategy,
                "group_id": 0,
                "batch_id": 0,
                "instance_id": instance_id,
                "length": length,
                "file": filename,
                "max_abs_err": float(np.abs(out - ref).max()),
                "validation_ok": 1,
            })
    for directory, entries in ((direct_dir, d_index), (lowered_dir, l_index)):
        with open(os.path.join(directory, "index.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2)
    return direct_dir, lowered_dir


def test_cell_plan(planner, tmpdir):
    out_json = os.path.join(tmpdir, "dry_plan", "summary.json")
    config, _ = matrix.parse_config([
        "--fixture", os.path.join(tmpdir, "fixture.pkl"),
        "--planner", planner,
        "--out-json", out_json,
        "--openfold-source", "",
    ])
    planned = matrix.build_cell_plan(config)
    check(len(planned) == 28, f"expected 28 planned cells, got {len(planned)}")
    manual = [c for c in planned if c["kind"] == "manual"]
    auto = [c for c in planned if c["kind"] == "auto"]
    check(len(manual) == 24, f"manual cells {len(manual)} != 24")
    check(len(auto) == 4, f"auto cells {len(auto)} != 4")
    check(not matrix.validate_planned_cells(planned, config),
          "validate_planned_cells returned errors")
    check(len({c["cell_id"] for c in planned}) == 28,
          "cell ids not unique")
    check(len({c["json_path"] for c in planned}) == 28,
          "json paths not unique")
    check(len({c["npz_dir"] for c in planned}) == 28,
          "npz dirs not unique")
    out_dir = config["out_dir"]
    for cell in planned:
        cid = cell["cell_id"]
        check(cell["json_path"] ==
              os.path.join(out_dir, "json", f"{cid}.json"),
              f"{cid}: json path mismatch")
        check(cell["stdout_log"] ==
              os.path.join(out_dir, "logs", f"{cid}.stdout.log"),
              f"{cid}: stdout log path mismatch")
        check(cell["stderr_log"] ==
              os.path.join(out_dir, "logs", f"{cid}.stderr.log"),
              f"{cid}: stderr log path mismatch")
        check(cell["npz_dir"] ==
              os.path.join(out_dir, "npz", cell["module"], cell["path"],
                           cell["strategy"]),
              f"{cid}: npz dir layout mismatch: {cell['npz_dir']}")
        cmd = cell["cmd"]
        check(cmd[0] == sys.executable,
              f"{cid}: command must start with sys.executable")
        check(os.path.isabs(cmd[1]) and os.path.isfile(cmd[1]),
              f"{cid}: script path must be absolute existing: {cmd[1]}")
        for flag in ("--warmup", "--iters", "--openfold-source", "--fixture",
                     "--lengths", "--out-json", "--out-npz"):
            check(flag in cmd, f"{cid}: command missing {flag}")
        check(cmd[cmd.index("--warmup") + 1] == "2" and
              cmd[cmd.index("--iters") + 1] == "5",
              f"{cid}: warmup/iters mismatch")
        if cell["path"] == "direct":
            check(cell["kind"] == "manual", f"{cid}: direct must be manual")
            check("--auto" not in cmd, f"{cid}: direct must not use --auto")
            check("--planner" not in cmd,
                  f"{cid}: direct must not pass --planner")
            check("--manual-strategy" in cmd and
                  cmd[cmd.index("--manual-strategy") + 1]
                  == cell["strategy"], f"{cid}: direct strategy mismatch")
            if cell["module"] in ("pair", "triangle"):
                check(cmd[1].endswith("ge_openfold_adapter.py"),
                      f"{cid}: pair/triangle direct script mismatch")
                check(cmd[cmd.index("--module") + 1] == cell["module"],
                      f"{cid}: pair/triangle direct --module mismatch")
            elif cell["module"] == "attention":
                check(cmd[1].endswith("ge_openfold_attention_adapter.py"),
                      f"{cid}: attention direct script mismatch")
                check("--module" not in cmd,
                      f"{cid}: attention direct must not pass --module")
            else:
                check(cmd[1].endswith(
                    "ge_openfold_evoformer_small_adapter.py"),
                    f"{cid}: evo direct script mismatch")
                check("--module" not in cmd,
                      f"{cid}: evo direct must not pass --module")
        else:
            check(cmd[1].endswith("ge_openfold_scenario_adapter.py"),
                  f"{cid}: lowered script mismatch")
            check("--planner" in cmd and
                  cmd[cmd.index("--planner") + 1] == planner,
                  f"{cid}: lowered planner flag mismatch")
            check(cmd[cmd.index("--module") + 1] == cell["module"],
                  f"{cid}: lowered --module mismatch")
            if cell["kind"] == "manual":
                check("--manual-strategy" in cmd and
                      cmd[cmd.index("--manual-strategy") + 1]
                      == cell["strategy"], f"{cid}: lowered strategy mismatch")
                check("--auto" not in cmd,
                      f"{cid}: lowered manual must not use --auto")
            else:
                check("--auto" in cmd, f"{cid}: auto missing --auto")
                check("--manual-strategy" not in cmd,
                      f"{cid}: auto must not pass --manual-strategy")
    # --no-auto and narrowed scope
    config_no_auto, _ = matrix.parse_config([
        "--fixture", "fx", "--planner", planner,
        "--out-json", out_json, "--no-auto",
    ])
    check(len(matrix.build_cell_plan(config_no_auto)) == 24,
          "--no-auto should yield 24 cells")
    config_direct, _ = matrix.parse_config([
        "--fixture", "fx", "--planner", planner,
        "--out-json", out_json, "--paths", "direct",
    ])
    check(len(matrix.build_cell_plan(config_direct)) == 12,
          "--paths direct should yield 12 cells")
    # argument errors exit 2
    base = [
        "--fixture", "fx", "--planner", planner,
        "--out-json", out_json,
    ]
    expect_arg_error(base + ["--modules", "pair,bogus"])
    expect_arg_error(base + ["--modules", ""])
    expect_arg_error(base + ["--strategies", ""])
    expect_arg_error(base + ["--paths", "bogus"])
    expect_arg_error(base + ["--paths", ""])
    expect_arg_error(base + ["--warmup", "0"])
    expect_arg_error(base + ["--warmup", "-1"])
    expect_arg_error(base + ["--iters", "0"])
    expect_arg_error(base + ["--cell-timeout-seconds", "0"])
    expect_arg_error(base + ["--cell-timeout-seconds", "-1"])
    expect_arg_error(base + ["--lengths", ""])
    expect_arg_error(base + ["--lengths", "59,0"])
    expect_arg_error(base + ["--out-json", ""])
    expect_arg_error(base + ["--include-auto", "--no-auto"])
    expect_arg_error(base + ["--planner", ""])
    expect_arg_error(base + ["--out-dir", ""])
    check(len(matrix.build_cell_plan(config_direct)) == 12,
          "direct-only plan count changed")
    print("PASS matrix plan: cells=28 manual=24 auto=4 paths_unique=1 "
          "module_scripts=1 flags=1 scope=1 arg_errors=16")


def test_dry_run_cli(planner, tmpdir):
    out_json = os.path.join(tmpdir, "dry_cli", "summary.json")
    script = SCRIPTS / "bench_ai4s_openfold_ge_2x2.py"
    proc = subprocess.run(
        [
            sys.executable, str(script), "--dry-run",
            "--openfold-source", os.path.join(tmpdir, "missing_of"),
            "--fixture", os.path.join(tmpdir, "missing_fixture.pkl"),
            "--planner", planner,
            "--out-json", out_json,
        ],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )
    check(proc.returncode == 0,
          f"dry-run rc={proc.returncode} stderr={proc.stderr[-500:]}")
    stdout_doc = json.loads(proc.stdout)
    check(stdout_doc.get("dry_run") is True and
          len(stdout_doc.get("planned_commands") or []) == 28,
          "dry-run stdout planned_commands != 28")
    check(os.path.isfile(out_json), "dry-run out-json missing")
    out_dir = os.path.join(tmpdir, "dry_cli", "summary_artifacts")
    check(os.path.isdir(out_dir), "dry-run artifacts dir missing")
    planned_path = os.path.join(out_dir, "planned_commands.json")
    check(os.path.isfile(planned_path), "planned_commands.json missing")
    planned = json.load(open(planned_path, encoding="utf-8"))
    check(len(planned) == 28, f"planned_commands count {len(planned)} != 28")
    for name in ("environment.json", "environment.txt", "summary.json",
                 "summary.md"):
        check(os.path.isfile(os.path.join(out_dir, name)),
              f"dry-run missing {name}")
    check(not os.path.exists(os.path.join(out_dir, "logs")),
          "dry-run must not create logs dir")
    check(not os.path.exists(os.path.join(out_dir, "json")),
          "dry-run must not create result json dir")
    check(not os.path.exists(os.path.join(out_dir, "npz")),
          "dry-run must not create npz dir")
    print("PASS dry_run: rc=0 planned_commands=28 stdout_json=1 "
          "env_files=1 no_adapter_run=1")


def test_label_gates():
    strategy = "individual"
    direct = valid_direct_doc(strategy)
    lowered = valid_lowered_manual_doc(strategy)
    auto = valid_auto_doc("padded_batch")
    check(matrix.validate_direct_result(direct, strategy) == [],
          f"valid direct rejected: {matrix.validate_direct_result(direct, strategy)}")
    check(matrix.validate_lowered_manual_result(lowered, strategy) == [],
          f"valid lowered rejected: {matrix.validate_lowered_manual_result(lowered, strategy)}")
    check(matrix.validate_lowered_auto_result(auto) == [],
          f"valid auto rejected: {matrix.validate_lowered_auto_result(auto)}")

    def expect_fail(fn, doc, label):
        errors = fn(doc)
        check(bool(errors), f"{label}: expected gate failure, got []")

    mutated = copy.deepcopy(direct)
    mutated["path"] = "kge_ge_lowered"
    expect_fail(lambda d: matrix.validate_direct_result(d, strategy),
                mutated, "direct path swap")
    mutated = copy.deepcopy(lowered)
    mutated["path"] = "ge_direct_baseline"
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered path swap")
    mutated = copy.deepcopy(direct)
    del mutated["progressive_plan_verified"]
    expect_fail(lambda d: matrix.validate_direct_result(d, strategy),
                mutated, "direct missing progressive_plan_verified")
    mutated = copy.deepcopy(lowered)
    del mutated["progressive_plan_verified"]
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered missing top progressive_plan_verified")
    mutated = copy.deepcopy(lowered)
    del mutated["plan"]["progressive_plan_verified"]
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered missing plan progressive_plan_verified")
    mutated = copy.deepcopy(lowered)
    mutated["plan"] = None
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered plan null")
    mutated = copy.deepcopy(lowered)
    mutated["plan"]["gate"]["fingerprint_ok"] = 0
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered gate failure")
    mutated = copy.deepcopy(lowered)
    mutated["lowering"]["strategy_inferred"] = "padded_batch"
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered strategy mismatch")
    mutated = copy.deepcopy(lowered)
    mutated["manual_strategy"] = "padded_batch"
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered manual_strategy mismatch")
    mutated = copy.deepcopy(lowered)
    mutated["results"]["individual"]["validation_ok"] = 0
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered result validation_ok=0")
    mutated = copy.deepcopy(lowered)
    mutated["results"]["individual"]["group_details"][0]["validation_ok"] = 0
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered group validation_ok=0")
    mutated = copy.deepcopy(lowered)
    mutated["validation_ok"] = 0
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered top validation_ok=0")
    mutated = copy.deepcopy(lowered)
    mutated["results"]["individual"]["graph_construct_ms_sum"] = None
    expect_fail(lambda d: matrix.validate_lowered_manual_result(d, strategy),
                mutated, "lowered missing graph_construct_ms_sum")
    mutated = copy.deepcopy(auto)
    mutated["planner"]["mapped_strategy"] = "individual"
    expect_fail(matrix.validate_lowered_auto_result, mutated,
                "auto mapped_strategy mismatch")
    mutated = copy.deepcopy(auto)
    mutated["manual_strategy"] = "individual"
    expect_fail(matrix.validate_lowered_auto_result, mutated,
                "auto manual_strategy not null")
    mutated = copy.deepcopy(auto)
    mutated["auto_selected_strategy"] = "bogus"
    expect_fail(matrix.validate_lowered_auto_result, mutated,
                "auto selected strategy invalid")
    mutated = copy.deepcopy(auto)
    mutated["plan"]["gate"]["schema_ok"] = 0
    expect_fail(matrix.validate_lowered_auto_result, mutated,
                "auto gate failure")
    mutated = copy.deepcopy(auto)
    mutated["results"]["padded_batch"]["validation_ok"] = 0
    expect_fail(matrix.validate_lowered_auto_result, mutated,
                "auto result validation_ok=0")

    planned = {
        "cell_id": "pair__direct__individual", "module": "pair",
        "path": "direct", "strategy": "individual", "kind": "manual",
        "expected_strategy": "individual", "cmd": ["x"],
        "json_path": "j", "npz_dir": "n",
        "stdout_log": "s", "stderr_log": "e",
    }
    record_ok = matrix.build_cell_record(
        planned, 0, direct, json_exists=True
    )
    check(record_ok["ok"] and record_ok["label_gate"]["ok"],
          f"valid cell record failed: {record_ok['errors']}")
    record_rc = matrix.build_cell_record(
        planned, 1, direct, json_exists=True
    )
    check(not record_rc["ok"] and any("rc=" in e for e in record_rc["errors"]),
          "rc!=0 did not fail cell gate")
    print("PASS label_gates: direct=1 lowered=1 auto=1 negatives=18 rc_gate=1")


def test_json_fallback(tmpdir):
    text = (
        "[INFO] [ge.es._plugin_loader] ES plugin 'hccl' loaded\n"
        "[INFO] noise { broken\n"
        "{\"path\": \"ge_direct_baseline\", \"validation_ok\": 1, "
        "\"nested\": {\"x\": 1}}\ntrailing\n"
    )
    obj = matrix.extract_json_from_stdout(text)
    check(obj == {
        "path": "ge_direct_baseline", "validation_ok": 1,
        "nested": {"x": 1},
    }, f"fallback parsed {obj!r}")
    check(matrix.extract_json_from_stdout("pure garbage no json") is None,
          "pure garbage should return None")
    check(matrix.extract_json_from_stdout("") is None,
          "empty text should return None")

    json_path = os.path.join(tmpdir, "missing_cell.json")
    stdout_path = os.path.join(tmpdir, "fallback.stdout.log")
    with open(stdout_path, "w", encoding="utf-8") as fh:
        fh.write("[INFO] prefix\n{\"path\": \"x\", \"validation_ok\": 1}\n")
    data, meta = matrix.load_result_payload(json_path, stdout_path)
    check(data == {"path": "x", "validation_ok": 1},
          "stdout fallback data mismatch")
    check(meta["stdout_json_fallback"] is True and
          meta["json_exists"] is False, f"fallback meta {meta}")
    with open(stdout_path, "w", encoding="utf-8") as fh:
        fh.write("no json here")
    data, meta = matrix.load_result_payload(json_path, stdout_path)
    check(data is None and "no JSON object" in (meta["json_error"] or ""),
          f"garbage fallback meta {meta}")
    with open(json_path, "w", encoding="utf-8") as fh:
        fh.write("{not valid json")
    with open(stdout_path, "w", encoding="utf-8") as fh:
        fh.write("{\"stdout\": true}")
    data, meta = matrix.load_result_payload(json_path, stdout_path)
    check(data is None and "invalid out-json" in (meta["json_error"] or "") and
          meta["stdout_json_fallback"] is False,
          f"invalid out-json should not fallback: {meta}")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({"json_file": True}, fh)
    data, meta = matrix.load_result_payload(json_path, stdout_path)
    check(data == {"json_file": True} and meta["json_exists"] is True and
          meta["stdout_json_fallback"] is False,
          f"valid out-json meta {meta}")
    print("PASS json_fallback: prefix_decode=1 garbage_fail=1 "
          "stdout_fallback=1 no_invalid_fallback=1")


def test_npz_comparator(tmpdir):
    direct_dir, lowered_dir = make_artifact_pair(
        os.path.join(tmpdir, "exact")
    )
    result = matrix.compare_npz_artifacts(direct_dir, lowered_dir, 1e-5)
    check(result["ok"] is True and result["compared"] == 6,
          f"exact comparator failed: {result['errors']} "
          f"compared={result['compared']}")
    check(result["max_abs_diff"] == 0.0,
          f"exact max diff {result['max_abs_diff']}")
    check(len(result["rows"]) == 6 and
          all(r["within_threshold"] for r in result["rows"]),
          "exact rows mismatch")

    # Unindexed leftover NPZ in the directory must not be compared.
    import numpy as np
    np.savez(
        os.path.join(direct_dir, "leftover_old_strategy.npz"),
        output=np.zeros((4, 4, 3), dtype=np.float32),
        reference=np.ones((4, 4, 3), dtype=np.float32),
    )
    result_leftover = matrix.compare_npz_artifacts(
        direct_dir, lowered_dir, 1e-5
    )
    check(result_leftover["ok"] is True and
          result_leftover["compared"] == 6,
          "unindexed leftover NPZ affected comparator")
    check("leftover_old_strategy.npz" in
          result_leftover["direct_meta"]["unindexed_npz"],
          "leftover not reported in unindexed meta")

    # Missing entry in direct index.
    base = os.path.join(tmpdir, "missing")
    ddir, ldir = make_artifact_pair(base)
    d_index = json.load(open(os.path.join(ddir, "index.json")))
    json.dump(d_index[:-1], open(os.path.join(ddir, "index.json"), "w"))
    res = matrix.compare_npz_artifacts(ddir, ldir, 1e-5)
    check(res["ok"] is False and len(res["missing_direct"]) == 1,
          f"missing direct not detected: {res}")

    # Extra entry in direct index (missing in lowered).
    base = os.path.join(tmpdir, "extra")
    ddir, ldir = make_artifact_pair(base)
    l_index = json.load(open(os.path.join(ldir, "index.json")))
    json.dump(l_index[:-1], open(os.path.join(ldir, "index.json"), "w"))
    res = matrix.compare_npz_artifacts(ddir, ldir, 1e-5)
    check(res["ok"] is False and len(res["extra_direct"]) == 1,
          f"extra direct not detected: {res}")

    # Shape mismatch.
    base = os.path.join(tmpdir, "shape")
    ddir, ldir = make_artifact_pair(base)
    l_index = json.load(open(os.path.join(ldir, "index.json")))
    first = l_index[0]
    np.savez(
        os.path.join(ldir, first["file"]),
        output=np.zeros((2, 2, 3), dtype=np.float32),
        reference=np.zeros((2, 2, 3), dtype=np.float32),
    )
    res = matrix.compare_npz_artifacts(ddir, ldir, 1e-5)
    check(res["ok"] is False and len(res["shape_mismatch"]) == 1,
          f"shape mismatch not detected: {res}")

    # Diff over threshold.
    base = os.path.join(tmpdir, "threshold")
    ddir, ldir = make_artifact_pair(base)
    l_index = json.load(open(os.path.join(ldir, "index.json")))
    first = l_index[0]
    path = os.path.join(ldir, first["file"])
    data = np.load(path)
    changed = np.asarray(data["output"], dtype=np.float32) + np.float32(1e-3)
    np.savez(path, output=changed, reference=data["reference"])
    res = matrix.compare_npz_artifacts(ddir, ldir, 1e-5)
    check(res["ok"] is False and len(res["over_threshold"]) == 1,
          f"over-threshold not detected: {res}")
    check(abs(res["max_abs_diff"] - 1e-3) < 1e-6,
          f"over-threshold max diff {res['max_abs_diff']}")

    # Key includes strategy.
    base = os.path.join(tmpdir, "strategy_key")
    ddir, ldir = make_artifact_pair(base)
    l_index = json.load(open(os.path.join(ldir, "index.json")))
    l_index[0]["strategy"] = "padded_batch"
    json.dump(l_index, open(os.path.join(ldir, "index.json"), "w"))
    res = matrix.compare_npz_artifacts(ddir, ldir, 1e-5)
    check(res["ok"] is False and
          len(res["missing_direct"]) == 1 and len(res["extra_direct"]) == 1,
          "strategy part of key not enforced")
    print("PASS npz_comparator: exact=1 leftover_ignored=1 missing=1 extra=1 "
          "shape=1 threshold=1 strategy_key=1")


def test_structure_compare():
    def doc(groups, strategy="individual"):
        return {
            "results": {
                strategy: {
                    "groups": len(groups),
                    "group_details": [
                        {
                            "instance_ids": ids,
                            "lengths": lengths,
                            "B": len(ids),
                            "N": max(lengths),
                            "validation_ok": 1,
                        }
                        for ids, lengths in groups
                    ],
                }
            }
        }

    direct = doc([([1, 2], [59, 59]), ([3, 4], [48, 48])])
    lowered_same = doc([([1, 2], [59, 59]), ([3, 4], [48, 48])])
    res = matrix.compare_group_structure(direct, lowered_same, "individual")
    check(res["ok"] and res["order_matches"],
          f"matching structure failed: {res}")
    lowered_reordered = doc([([3, 4], [48, 48]), ([1, 2], [59, 59])])
    res = matrix.compare_group_structure(direct, lowered_reordered, "individual")
    check(res["ok"] and not res["order_matches"] and
          res["direct_order"] == [[1, 2], [3, 4]] and
          res["lowered_order"] == [[3, 4], [1, 2]],
          f"reordered structure should align by instance_ids: {res}")
    lowered_missing = doc([([1, 2], [59, 59])])
    res = matrix.compare_group_structure(direct, lowered_missing, "individual")
    check(not res["ok"] and any("missing in lowered" in e
                               for e in res["errors"]),
          f"missing group not detected: {res}")
    lowered_bad_b = doc([([1, 2], [59, 48]), ([3, 4], [48, 48])])
    res = matrix.compare_group_structure(direct, lowered_bad_b, "individual")
    check(not res["ok"] and any("lengths mismatch" in e
                               for e in res["errors"]),
          f"lengths mismatch not detected: {res}")
    lowered_bad_n = doc([([1, 2], [59, 59]), ([3, 4], [48, 48])])
    lowered_bad_n["results"]["individual"]["group_details"][1]["N"] = 59
    res = matrix.compare_group_structure(direct, lowered_bad_n, "individual")
    check(not res["ok"] and any("N mismatch" in e for e in res["errors"]),
          f"N mismatch not detected: {res}")
    lowered_bad_dim = doc([([1, 2], [59, 59]), ([3, 4], [48, 48])])
    lowered_bad_dim["results"]["individual"]["group_details"][1]["B"] = 1
    res = matrix.compare_group_structure(direct, lowered_bad_dim, "individual")
    check(not res["ok"] and any("B mismatch" in e for e in res["errors"]),
          f"B mismatch not detected: {res}")
    duplicated = doc([([1, 2], [59, 59]), ([1, 2], [59, 59])])
    res = matrix.compare_group_structure(direct, duplicated, "individual")
    check(not res["ok"] and any("duplicate instance_ids" in e
                               for e in res["errors"]),
          f"duplicate group not detected: {res}")
    print("PASS structure_compare: match=1 reordered_align=1 missing=1 "
          "lengths=1 dims=1 duplicate=1")


def test_metrics_and_overhead():
    direct = valid_direct_doc("individual")
    direct["results"]["individual"].update({
        "steady_median_ms_sum": 1.5,
        "steady_min_ms_sum": None,
        "cold_ms_sum": None,
        "graph_build_ms_sum": 0.3,
        "graph_construct_ms_sum": None,
        "lowering_ms_sum": None,
        "input_h2d_ms_sum": None,
        "d2h_ms_sum": None,
        "validation_ms_sum": None,
        "max_abs_err": 5e-7,
        "groups": 1,
    })
    dm = matrix.extract_metrics(direct, "individual")
    for key in ("steady_min_ms_sum", "cold_ms_sum", "graph_construct_ms_sum",
                "lowering_ms_sum", "input_h2d_ms_sum", "d2h_ms_sum",
                "validation_ms_sum"):
        check(dm[key] is None, f"direct null {key} became {dm[key]!r}")
    check(dm["steady_median_ms_sum"] == 1.5 and
          dm["graph_build_ms_sum"] == 0.3 and
          dm["max_abs_err"] == 5e-7,
          f"direct numeric metrics mismatch: {dm}")
    check(dm["lowering_ms"] is None and dm["plan_plus_steady_ms"] is None,
          "direct lowering/plan_plus should be null")
    lowered = valid_lowered_manual_doc("individual")
    lm = matrix.extract_metrics(lowered, "individual")
    check(lm["lowering_ms"] == 0.75 and lm["lowering_ms_sum"] == 0.75 and
          lm["input_h2d_ms_sum"] == 0.1 and
          lm["plan_plus_steady_ms"] == 2.1,
          f"lowered metrics mismatch: {lm}")
    overhead = matrix.compute_host_overhead(
        {"graph_construct_ms_sum": 10.0},
        {"lowering_ms": 5.0, "graph_construct_ms_sum": 12.0},
    )
    check(overhead["overhead_status"] == "ok" and
          abs(overhead["kge_host_extra_ms"] - 7.0) < 1e-12,
          f"overhead numeric mismatch: {overhead}")
    for dval, lval in (
        ({"graph_construct_ms_sum": None},
         {"lowering_ms": 5.0, "graph_construct_ms_sum": 12.0}),
        ({"graph_construct_ms_sum": 10.0},
         {"lowering_ms": None, "graph_construct_ms_sum": 12.0}),
        ({"graph_construct_ms_sum": 10.0},
         {"lowering_ms": 5.0, "graph_construct_ms_sum": None}),
    ):
        overhead = matrix.compute_host_overhead(dval, lval)
        check(overhead["kge_host_extra_ms"] is None and
              overhead["overhead_status"] == "missing_timing",
              f"missing timing not preserved: {overhead}")
    print("PASS metrics: null_preserved=1 numeric=1 overhead=7.0 "
          "missing_overhead_null=1")


def test_summary_outputs(planner, tmpdir):
    out_json = os.path.join(tmpdir, "summary_case", "summary.json")
    config, _ = matrix.parse_config([
        "--fixture", os.path.join(tmpdir, "fixture.pkl"),
        "--planner", planner,
        "--out-json", out_json,
    ])
    planned = matrix.build_cell_plan(config)
    check(len(planned) == 28, "summary test planned cells != 28")
    cells = []
    for planned_cell in planned:
        if planned_cell["path"] == "direct":
            doc = valid_direct_doc(planned_cell["strategy"])
        elif planned_cell["kind"] == "auto":
            doc = valid_auto_doc("padded_batch")
        else:
            doc = valid_lowered_manual_doc(planned_cell["strategy"])
        cells.append(matrix.build_cell_record(
            planned_cell, 0, doc, json_exists=True
        ))
    diffs = []
    for module in config["modules"]:
        for strategy in config["strategies"]:
            diffs.append({
                "module": module, "strategy": strategy, "ok": True,
                "compared": 6, "max_abs_diff": 0.0,
                "kge_host_extra_ms": 1.0, "overhead_status": "ok",
                "errors": [], "rows": [], "missing_direct": [],
                "extra_direct": [], "shape_mismatch": [],
            })
    auto_diffs = []
    for module in config["modules"]:
        auto_diffs.append({
            "module": module, "strategy": "padded_batch", "ok": True,
            "skipped": False, "compared": 6, "max_abs_diff": 0.0,
            "errors": [], "rows": [],
        })
    env = {
        "generated_at_utc": "2026-01-01T00:00:00+00:00",
        "env_vars": {"ASCEND_HOME_PATH": "/fake/cann"},
        "version_files": {},
        "dev_davinci": ["/dev/davinci0"],
        "npu_smi": {"rc": 0, "stdout": "Ascend910 fake", "stderr": None,
                    "error": None},
        "optional_imports": {"numpy": {"available": True, "version": "1.0"}},
    }
    summary = matrix.summarize_matrix(
        config, env, planned, cells, diffs, auto_diffs,
        dry_run=False, generated_at_utc="2026-01-01T00:00:00+00:00",
        summary_md_path=os.path.join(config["out_dir"], "summary.md"),
    )
    check(summary["ok"] is True and summary["strict_2x2_ok"] is True and
          summary["case_ok"] is True and summary["differential_ok"] is True and
          summary["auto_differential_ok"] is True,
          f"all-pass summary flags mismatch: "
          f"{ {k: summary[k] for k in ('ok','strict_2x2_ok','case_ok','differential_ok','auto_differential_ok')} }")
    check(summary["expected_cells"] == 28 and
          summary["passed_cells"] == 28 and
          summary["failed_cells"] == 0 and summary["failures"] == [],
          "all-pass summary counts/failures mismatch")
    matrix.write_summary_outputs(
        config["out_dir"], summary, out_json=config["out_json"]
    )
    summary_json = os.path.join(config["out_dir"], "summary.json")
    summary_md = os.path.join(config["out_dir"], "summary.md")
    check(os.path.isfile(summary_json) and os.path.isfile(summary_md) and
          os.path.isfile(out_json),
          "summary files not written")
    doc = json.load(open(summary_json, encoding="utf-8"))
    for key in ("schema", "ok", "strict_2x2_ok", "case_ok",
                "differential_ok", "auto_differential_ok", "generated_at_utc",
                "root", "command", "argv", "config", "environment",
                "expected_cells", "passed_cells", "failed_cells", "cells",
                "differentials", "auto_differentials", "failures",
                "summary_md"):
        check(key in doc, f"summary.json missing key {key}")
    md = open(summary_md, encoding="utf-8").read()
    for fragment in ("## Strict 2x2 table", "## Auto table", "## Failures",
                     "| module | strategy |", "| module | selected strategy |",
                     "pair", "evoformer_small", "null"):
        check(fragment in md, f"summary.md missing {fragment!r}")

    # Failed cell -> overall/strict false, failures populated, md includes log.
    failed_cells = list(cells)
    failed_cells[0] = matrix.build_cell_record(
        planned[0], 1, valid_direct_doc(planned[0]["strategy"]),
        json_exists=True,
    )
    summary_fail = matrix.summarize_matrix(
        config, env, planned, failed_cells, diffs, auto_diffs,
        dry_run=False, generated_at_utc="2026-01-01T00:00:00+00:00",
        summary_md_path=os.path.join(config["out_dir"], "summary_fail.md"),
    )
    check(summary_fail["ok"] is False and
          summary_fail["strict_2x2_ok"] is False and
          summary_fail["case_ok"] is False and
          summary_fail["failed_cells"] == 1 and
          summary_fail["failures"] and
          summary_fail["failures"][0]["kind"] == "cell",
          "failed cell summary flags/failures mismatch")
    md_fail = matrix.render_summary_md(summary_fail)
    check(planned[0]["stdout_log"] in md_fail and "## Failures" in md_fail,
          "failure log path missing from summary.md")
    # Differential failure with all cells passing -> overall/strict false.
    bad_diffs = copy.deepcopy(diffs)
    bad_diffs[0]["ok"] = False
    bad_diffs[0]["errors"] = ["max diff exceeded"]
    summary_diff_fail = matrix.summarize_matrix(
        config, env, planned, cells, bad_diffs, auto_diffs,
        dry_run=False, generated_at_utc="2026-01-01T00:00:00+00:00",
        summary_md_path=os.path.join(config["out_dir"], "summary_diff_fail.md"),
    )
    check(summary_diff_fail["ok"] is False and
          summary_diff_fail["strict_2x2_ok"] is False and
          summary_diff_fail["differential_ok"] is False and
          any(f["kind"] == "differential"
              for f in summary_diff_fail["failures"]),
          "diff failure summary flags/failures mismatch")

    # Exit code semantics: failure summary -> exit 1 (pure monkeypatch).
    orig_preflight, orig_run = matrix.preflight, matrix.run_matrix
    try:
        matrix.preflight = lambda cfg: []
        matrix.run_matrix = lambda cfg: {
            "ok": False, "failures": [{"kind": "cell"}]
        }
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            rc = matrix.main([
                "--fixture", os.path.join(tmpdir, "fx.pkl"),
                "--planner", planner,
                "--out-json", out_json,
            ])
        check(rc == 1, f"matrix failure main rc={rc} != 1")
        matrix.preflight = lambda cfg: ["no device"]
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            rc = matrix.main([
                "--fixture", os.path.join(tmpdir, "fx.pkl"),
                "--planner", planner,
                "--out-json", out_json,
            ])
        check(rc == 2, f"matrix preflight failure main rc={rc} != 2")
    finally:
        matrix.preflight, matrix.run_matrix = orig_preflight, orig_run
    # Host no-device preflight check when no /dev/davinci* exists (skip on NPU).
    if not glob.glob("/dev/davinci[0-9]*"):
        fixture = os.path.join(tmpdir, "exists.pkl")
        open(fixture, "w").close()
        proc = subprocess.run(
            [
                sys.executable, str(SCRIPTS / "bench_ai4s_openfold_ge_2x2.py"),
                "--fixture", fixture, "--planner", planner,
                "--openfold-source", "",
                "--out-json", os.path.join(tmpdir, "preflight", "summary.json"),
            ],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120,
        )
        check(proc.returncode == 2,
              f"host no-device normal run rc={proc.returncode} != 2")
        check("davinci" in proc.stderr or "NPU" in proc.stderr,
              f"host no-device stderr unclear: {proc.stderr[-300:]}")
    print("PASS summary: all_pass=1 json_md_written=1 cell_fail=1 diff_fail=1 "
          "exit1=1 preflight_exit2=1")


def test_e2e_helpers(planner):
    import types
    args = types.SimpleNamespace(
        openfold_source="/tmp/of_source",
        fixture="/tmp/fixture.pkl",
        planner=planner,
        warmup=2,
        iters=5,
    )
    ge_cmd = e2e.build_ge_exec_command(
        "attention", [59, 59], "/tmp/plan.json", "/tmp/result.json", args
    )
    check(os.path.basename(ge_cmd[1]) == "ge_openfold_scenario_adapter.py",
          f"GE cmd script {ge_cmd[1]}")
    for flag in ("--plan-json", "--planner", "--warmup", "--iters",
                 "--module"):
        check(flag in ge_cmd, f"GE cmd missing {flag}")
    check(ge_cmd[ge_cmd.index("--module") + 1] == "attention",
          "GE cmd module mismatch")
    check(ge_cmd[ge_cmd.index("--planner") + 1] == planner,
          "GE cmd planner mismatch")
    check("--auto" not in ge_cmd, "GE cmd must not pass --auto")
    joined = " ".join(ge_cmd)
    check("ge_openfold_attention_adapter.py" not in joined and
          "ge_openfold_evoformer_small_adapter.py" not in joined,
          "GE cmd references legacy adapter")
    ge_evo = e2e.build_ge_exec_command(
        "evoformer_small", [48], "/tmp/p2.json", "/tmp/r2.json", args
    )
    check(ge_evo[ge_evo.index("--module") + 1] == "evoformer_small",
          "GE evo module mismatch")
    check("ge_openfold_evoformer_small_adapter.py" not in " ".join(ge_evo),
          "GE evo cmd references legacy adapter")
    aclnn_cmd = e2e.build_aclnn_exec_command("attention", [59], args)
    check(os.path.basename(aclnn_cmd[1]) ==
          "bench_ai4s_openfold_attention_multi_aclnn.py",
          f"ACLNN script {aclnn_cmd[1]}")
    check("--auto" in aclnn_cmd, "ACLNN cmd must keep its --auto")
    check(planner not in aclnn_cmd, "ACLNN cmd must not use matrix planner flag")
    aclnn_evo = e2e.build_aclnn_exec_command("evoformer_small", [59], args)
    check(os.path.basename(aclnn_evo[1]) ==
          "bench_ai4s_openfold_evoformer_small_multi_aclnn.py" and
          "--auto" in aclnn_evo, "ACLNN evo cmd mismatch")

    import ge_openfold_scenario_adapter as scenario
    check(e2e.ge_module_params("attention") ==
          scenario._planner_params("attention", 16, None, 4, 4)[1],
          "attention e2e planner params drifted from scenario adapter")
    check(e2e.ge_module_params("evoformer_small") ==
          scenario._planner_params("evoformer_small", 16, None, 4, 4)[1],
          "evo e2e planner params drifted from scenario adapter")
    result_doc = {
        "path": "kge_ge_lowered",
        "validation_ok": 1,
        "auto_selected_strategy": None,
        "planner": {"mapped_strategy": "padded_batch"},
        "plan": {"content_fingerprint": "fp-123"},
        "results": {
            "padded_batch": {
                "steady_median_ms_sum": 1.25,
                "validation_ok": 1,
            }
        },
    }
    info = e2e.extract_ge_result_info(result_doc)
    check(info["mapped_strategy"] == "padded_batch" and
          info["exec_steady_ms"] == 1.25 and info["validation_ok"] == 1 and
          info["content_fingerprint"] == "fp-123" and
          info["adapter_path"] == "kge_ge_lowered",
          f"GE result extraction mismatch: {info}")
    print("PASS e2e_helpers: ge_adapter=1 plan_json=1 planner=1 no_legacy=1 "
          "no_ge_auto=1 aclnn_auto=1 params_aligned=1 result_extract=1")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", required=True)
    args = parser.parse_args(argv)
    planner = os.path.abspath(args.planner)
    if not os.path.isfile(planner):
        print(f"planner not found: {args.planner}", file=sys.stderr)
        return 2
    tmpdir = tempfile.mkdtemp(prefix="of_ge_2x2_matrix_test_")
    try:
        test_cell_plan(planner, tmpdir)
        test_dry_run_cli(planner, tmpdir)
        test_label_gates()
        test_json_fallback(tmpdir)
        test_npz_comparator(tmpdir)
        test_structure_compare()
        test_metrics_and_overhead()
        test_summary_outputs(planner, tmpdir)
        test_e2e_helpers(planner)
        print(
            "PASS openfold ge 2x2 matrix: plan=1 dry_run=1 label_gates=1 "
            "json_fallback=1 npz_comparator=1 structure=1 metrics=1 "
            "summary=1 e2e_helpers=1"
        )
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"FAIL openfold ge 2x2 matrix: {exc}", file=sys.stderr)
        sys.exit(1)
