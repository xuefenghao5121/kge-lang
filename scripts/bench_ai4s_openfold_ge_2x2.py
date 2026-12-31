#!/usr/bin/env python3
"""Strict OpenFold GE 2x2 matrix driver (host orchestrator, no GE/NPU imports).

Drives the existing direct/lowered adapters as isolated subprocesses, one
process per cell, validates label/schema gates, compares per-instance NPZ
artifacts and writes machine-readable and Markdown summaries.
"""
import argparse
import contextlib
import datetime
import glob
import importlib
import io
import json
import math
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

SCHEMA_VERSION = "of_ge_2x2_matrix_v1"
DEFAULT_OPENFOLD_SOURCE = "/mnt/workspace/.ai4s_deps"
DEFAULT_PLANNER = str(
    ROOT / "cpp" / "adapters" / "ai4s" / "openfold_kge_planner_cli"
)
DEFAULT_LENGTHS = "59,59,48,48,32,32"
DEFAULT_MODULES = ["pair", "triangle", "attention", "evoformer_small"]
DEFAULT_STRATEGIES = ["individual", "grouped_by_length", "padded_batch"]
DEFAULT_PATHS = ["direct", "lowered"]

DIRECT_SCRIPTS = {
    "pair": ("scripts/ge_openfold_adapter.py", ["--module", "pair"]),
    "triangle": ("scripts/ge_openfold_adapter.py", ["--module", "triangle"]),
    "attention": ("scripts/ge_openfold_attention_adapter.py", []),
    "evoformer_small": (
        "scripts/ge_openfold_evoformer_small_adapter.py", []
    ),
}

ENV_KEYS = (
    "ASCEND_HOME_PATH",
    "ASCEND_TOOLKIT_HOME",
    "CANN_HOME",
    "CANN",
    "ASCEND_OPP_PATH",
    "ASCEND_AICPU_PATH",
)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer, got {value!r}"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer, got {value!r}"
        )
    return parsed


def _positive_float(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"expected a positive number, got {value!r}"
        ) from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(
            f"expected a positive number, got {value!r}"
        )
    return parsed


def _nonneg_float(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative number, got {value!r}"
        ) from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative number, got {value!r}"
        )
    return parsed


def parse_lengths(text):
    if text is None or str(text).strip() == "":
        raise ValueError("must contain at least one positive length")
    tokens = [token.strip() for token in str(text).split(",")]
    if any(token == "" for token in tokens):
        raise ValueError(f"empty length token in {text!r}")
    lengths = []
    for token in tokens:
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"non-integer length {token!r}") from exc
        if value <= 0:
            raise ValueError(f"lengths must be positive, got {value}")
        lengths.append(value)
    return lengths


def parse_choice_list(text, allowed, label):
    if text is None or str(text).strip() == "":
        raise ValueError("must contain at least one value")
    tokens = [token.strip() for token in str(text).split(",")]
    if any(token == "" for token in tokens):
        raise ValueError(f"empty token in {text!r}")
    unknown = [token for token in tokens if token not in allowed]
    if unknown:
        raise ValueError(
            f"unknown value(s) {unknown}; choose from {', '.join(allowed)}"
        )
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"duplicate value(s) in {text!r}")
    return tokens


def build_parser():
    parser = argparse.ArgumentParser(
        description="OpenFold GE strict 2x2 matrix driver"
    )
    parser.add_argument(
        "--openfold-source", default=DEFAULT_OPENFOLD_SOURCE
    )
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--planner", default=DEFAULT_PLANNER)
    parser.add_argument("--lengths", default=DEFAULT_LENGTHS)
    parser.add_argument("--modules", default=",".join(DEFAULT_MODULES))
    parser.add_argument(
        "--strategies", default=",".join(DEFAULT_STRATEGIES)
    )
    parser.add_argument("--paths", default=",".join(DEFAULT_PATHS))
    auto_group = parser.add_mutually_exclusive_group()
    auto_group.add_argument(
        "--include-auto", dest="include_auto", action="store_true",
        default=True,
    )
    auto_group.add_argument(
        "--no-auto", dest="include_auto", action="store_false"
    )
    parser.add_argument("--warmup", type=_positive_int, default=2)
    parser.add_argument("--iters", type=_positive_int, default=5)
    parser.add_argument(
        "--differential-threshold", type=_nonneg_float, default=1e-5
    )
    parser.add_argument(
        "--cell-timeout-seconds", type=_positive_float, default=1800.0
    )
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_config(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.out_json is None or not str(args.out_json).strip():
        parser.error("--out-json requires a non-empty path")
    if not str(args.fixture).strip():
        parser.error("--fixture requires a non-empty path")
    if not str(args.planner).strip():
        parser.error("--planner requires a non-empty path")
    try:
        lengths = parse_lengths(args.lengths)
    except ValueError as exc:
        parser.error(f"--lengths: {exc}")
    try:
        modules = parse_choice_list(
            args.modules, DEFAULT_MODULES, "--modules"
        )
        strategies = parse_choice_list(
            args.strategies, DEFAULT_STRATEGIES, "--strategies"
        )
        paths = parse_choice_list(args.paths, DEFAULT_PATHS, "--paths")
    except ValueError as exc:
        parser.error(str(exc))
    out_json = os.path.abspath(args.out_json)
    if args.out_dir is not None:
        if not str(args.out_dir).strip():
            parser.error("--out-dir requires a non-empty path")
        out_dir = os.path.abspath(args.out_dir)
    else:
        out_path = pathlib.Path(out_json)
        out_dir = str(out_path.parent / (out_path.stem + "_artifacts"))
    openfold_source = str(args.openfold_source or "")
    if openfold_source:
        openfold_source = os.path.abspath(openfold_source)
    raw_argv = list(sys.argv if argv is None else argv)
    config = {
        "schema": SCHEMA_VERSION,
        "openfold_source": openfold_source,
        "fixture": os.path.abspath(args.fixture),
        "planner": os.path.abspath(args.planner),
        "lengths": lengths,
        "lengths_str": ",".join(str(x) for x in lengths),
        "modules": modules,
        "strategies": strategies,
        "paths": paths,
        "include_auto": bool(args.include_auto),
        "warmup": int(args.warmup),
        "iters": int(args.iters),
        "differential_threshold": float(args.differential_threshold),
        "cell_timeout_seconds": float(args.cell_timeout_seconds),
        "out_json": out_json,
        "out_dir": out_dir,
        "dry_run": bool(args.dry_run),
        "argv": raw_argv,
        "command": shlex.join(raw_argv),
    }
    return config, parser


def build_cell_plan(config):
    out_dir = config["out_dir"]
    planned = []
    for module in config["modules"]:
        for path in config["paths"]:
            for strategy in config["strategies"]:
                cell_id = f"{module}__{path}__{strategy}"
                json_path = os.path.join(
                    out_dir, "json", f"{cell_id}.json"
                )
                if path == "direct":
                    npz_dir = os.path.join(
                        out_dir, "npz", module, "direct", strategy
                    )
                    script_rel, extra = DIRECT_SCRIPTS[module]
                    cmd = [
                        sys.executable,
                        str(ROOT / script_rel),
                        *extra,
                        "--manual-strategy", strategy,
                    ]
                else:
                    npz_dir = os.path.join(
                        out_dir, "npz", module, "lowered", strategy
                    )
                    cmd = [
                        sys.executable,
                        str(SCRIPTS / "ge_openfold_scenario_adapter.py"),
                        "--module", module,
                        "--manual-strategy", strategy,
                        "--planner", str(config["planner"]),
                    ]
                cmd += [
                    "--warmup", str(config["warmup"]),
                    "--iters", str(config["iters"]),
                    "--openfold-source", str(config["openfold_source"]),
                    "--fixture", str(config["fixture"]),
                    "--lengths", config["lengths_str"],
                    "--out-json", json_path,
                    "--out-npz", npz_dir,
                ]
                planned.append({
                    "cell_id": cell_id,
                    "module": module,
                    "path": path,
                    "strategy": strategy,
                    "kind": "manual",
                    "expected_strategy": strategy,
                    "cmd": cmd,
                    "cmd_shell": shlex.join(cmd),
                    "json_path": json_path,
                    "npz_dir": npz_dir,
                    "stdout_log": os.path.join(
                        out_dir, "logs", f"{cell_id}.stdout.log"
                    ),
                    "stderr_log": os.path.join(
                        out_dir, "logs", f"{cell_id}.stderr.log"
                    ),
                })
        if config["include_auto"] and "lowered" in config["paths"]:
            cell_id = f"{module}__lowered__auto"
            json_path = os.path.join(out_dir, "json", f"{cell_id}.json")
            npz_dir = os.path.join(
                out_dir, "npz", module, "lowered", "auto"
            )
            cmd = [
                sys.executable,
                str(SCRIPTS / "ge_openfold_scenario_adapter.py"),
                "--module", module,
                "--auto",
                "--planner", str(config["planner"]),
                "--warmup", str(config["warmup"]),
                "--iters", str(config["iters"]),
                "--openfold-source", str(config["openfold_source"]),
                "--fixture", str(config["fixture"]),
                "--lengths", config["lengths_str"],
                "--out-json", json_path,
                "--out-npz", npz_dir,
            ]
            planned.append({
                "cell_id": cell_id,
                "module": module,
                "path": "lowered",
                "strategy": "auto",
                "kind": "auto",
                "expected_strategy": None,
                "cmd": cmd,
                "cmd_shell": shlex.join(cmd),
                "json_path": json_path,
                "npz_dir": npz_dir,
                "stdout_log": os.path.join(
                    out_dir, "logs", f"{cell_id}.stdout.log"
                ),
                "stderr_log": os.path.join(
                    out_dir, "logs", f"{cell_id}.stderr.log"
                ),
            })
    return planned


def validate_planned_cells(planned, config):
    errors = []
    ids = set()
    json_paths = set()
    npz_dirs = set()
    log_paths = set()
    out_dir = os.path.abspath(config["out_dir"])
    for cell in planned:
        cid = cell.get("cell_id")
        if cid in ids:
            errors.append(f"duplicate cell_id {cid!r}")
        ids.add(cid)
        for field, seen in (
            ("json_path", json_paths),
            ("npz_dir", npz_dirs),
            ("stdout_log", log_paths),
            ("stderr_log", log_paths),
        ):
            value = os.path.abspath(cell.get(field, ""))
            if value in seen:
                errors.append(f"duplicate {field} {value!r}")
            seen.add(value)
            if not _is_within(value, out_dir) or value == out_dir:
                errors.append(
                    f"{cid}: {field} {value!r} is outside out_dir {out_dir!r}"
                )
        cmd = cell.get("cmd") or []
        if not cmd or "--out-json" not in cmd or "--out-npz" not in cmd:
            errors.append(f"{cid}: command missing out-json/out-npz")
    return errors


def _is_within(path, base):
    try:
        return os.path.commonpath(
            [os.path.abspath(path), os.path.abspath(base)]
        ) == os.path.abspath(base)
    except ValueError:
        return False


def extract_json_from_stdout(text):
    """Find and decode the first JSON object in a text stream (plugin logs okay)."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start < 0:
            return None
        try:
            obj, _end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            return obj
        idx = start + 1


def load_result_payload(json_path, stdout_log_path):
    meta = {
        "json_exists": False,
        "stdout_json_fallback": False,
        "json_error": None,
    }
    if os.path.isfile(json_path):
        meta["json_exists"] = True
        try:
            with open(json_path, encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError("result JSON is not an object")
            return data, meta
        except Exception as exc:  # noqa: BLE001
            meta["json_error"] = (
                f"invalid out-json: {type(exc).__name__}: {exc}"
            )
            return None, meta
    if os.path.isfile(stdout_log_path):
        try:
            with open(stdout_log_path, encoding="utf-8") as fh:
                text = fh.read()
        except Exception as exc:  # noqa: BLE001
            meta["json_error"] = (
                f"failed reading stdout log: {type(exc).__name__}: {exc}"
            )
            return None, meta
        obj = extract_json_from_stdout(text)
        if obj is not None:
            meta["stdout_json_fallback"] = True
            return obj, meta
        meta["json_error"] = "no JSON object found in stdout log"
        return None, meta
    meta["json_error"] = "missing out-json file and stdout log"
    return None, meta


def _check_target_result(data, expected_strategy):
    errors = []
    results = data.get("results")
    if not isinstance(results, dict) or not results:
        errors.append("results missing or empty")
        return errors
    if set(results.keys()) != {expected_strategy}:
        errors.append(
            f"results keys {sorted(results.keys())} != {[expected_strategy]}"
        )
    result = results.get(expected_strategy)
    if not isinstance(result, dict):
        errors.append(f"results[{expected_strategy!r}] missing/not object")
        return errors
    if result.get("validation_ok") != 1:
        errors.append(
            f"results[{expected_strategy!r}].validation_ok != 1"
        )
    groups = result.get("groups")
    if not _is_number(groups) or int(groups) != groups or int(groups) <= 0:
        errors.append(
            f"results[{expected_strategy!r}].groups invalid: {groups!r}"
        )
    details = result.get("group_details")
    if not isinstance(details, list) or not details:
        errors.append(
            f"results[{expected_strategy!r}].group_details missing/empty"
        )
    else:
        if _is_number(groups) and int(groups) != len(details):
            errors.append(
                f"results[{expected_strategy!r}].groups {groups} != "
                f"len(group_details) {len(details)}"
            )
        for idx, group in enumerate(details):
            if not isinstance(group, dict):
                errors.append(f"group_details[{idx}] is not an object")
            elif group.get("validation_ok") != 1:
                errors.append(f"group_details[{idx}].validation_ok != 1")
    gc = result.get("graph_construct_ms_sum")
    if not _is_number(gc):
        errors.append(
            f"results[{expected_strategy!r}].graph_construct_ms_sum is "
            f"not numeric: {gc!r}"
        )
    return errors


def validate_direct_result(data, strategy):
    if not isinstance(data, dict):
        return ["result JSON is not an object"]
    errors = []
    checks = (
        ("backend", "ge"),
        ("path", "ge_direct_baseline"),
        ("kge_bound", 0),
        ("manual_baseline", 1),
        ("mode", "manual_strategy"),
        ("manual_strategy", strategy),
        ("auto_selected_strategy", None),
        ("plan", None),
        ("lowering", None),
        ("progressive_plan_verified", 0),
        ("validation_ok", 1),
    )
    for key, expected in checks:
        if data.get(key) != expected or (
            expected is None and key not in data
        ):
            errors.append(f"{key} != {expected!r} (actual {data.get(key)!r})")
    if data.get("build_only") not in (None, 0):
        errors.append(f"build_only={data.get('build_only')!r} in device matrix")
    errors += _check_target_result(data, strategy)
    return errors


def _validate_plan_gate(plan, require_manual_c_reverify):
    errors = []
    if not isinstance(plan, dict):
        return ["plan is null/not an object"]
    if plan.get("progressive_plan_verified") != 1:
        errors.append(
            "plan.progressive_plan_verified != 1 "
            f"(actual {plan.get('progressive_plan_verified')!r})"
        )
    gate = plan.get("gate")
    if not isinstance(gate, dict):
        errors.append("plan.gate missing/not an object")
        return errors
    for key in ("schema_ok", "fingerprint_ok", "structure_ok"):
        if gate.get(key) != 1:
            errors.append(f"plan.gate.{key} != 1 (actual {gate.get(key)!r})")
    if require_manual_c_reverify and gate.get("c_reverify") != "n/a":
        errors.append(
            "plan.gate.c_reverify != 'n/a' "
            f"(actual {gate.get('c_reverify')!r})"
        )
    return errors


def validate_lowered_manual_result(data, strategy):
    if not isinstance(data, dict):
        return ["result JSON is not an object"]
    errors = []
    checks = (
        ("backend", "ge"),
        ("path", "kge_ge_lowered"),
        ("kge_bound", 1),
        ("manual_baseline", 0),
        ("mode", "manual_strategy"),
        ("manual_strategy", strategy),
        ("auto_selected_strategy", None),
        ("progressive_plan_verified", 1),
        ("validation_ok", 1),
    )
    for key, expected in checks:
        if data.get(key) != expected or (
            expected is None and key not in data
        ):
            errors.append(f"{key} != {expected!r} (actual {data.get(key)!r})")
    if data.get("build_only") not in (None, 0):
        errors.append(f"build_only={data.get('build_only')!r} in device matrix")
    plan = data.get("plan")
    if not isinstance(plan, dict):
        errors.append("plan is null/not an object")
    else:
        if plan.get("source") != "planner":
            errors.append(
                f"plan.source != 'planner' (actual {plan.get('source')!r})"
            )
        errors += _validate_plan_gate(plan, require_manual_c_reverify=True)
    lowering = data.get("lowering")
    if not isinstance(lowering, dict):
        errors.append("lowering is null/not an object")
    else:
        if lowering.get("strategy_inferred") != strategy:
            errors.append(
                "lowering.strategy_inferred != strategy "
                f"(actual {lowering.get('strategy_inferred')!r})"
            )
        if not _is_number(lowering.get("ms")):
            errors.append(
                f"lowering.ms is not numeric: {lowering.get('ms')!r}"
            )
    errors += _check_target_result(data, strategy)
    return errors


def validate_lowered_auto_result(data):
    if not isinstance(data, dict):
        return ["result JSON is not an object"]
    errors = []
    checks = (
        ("backend", "ge"),
        ("path", "kge_ge_lowered"),
        ("kge_bound", 1),
        ("manual_baseline", 0),
        ("mode", "auto"),
        ("manual_strategy", None),
        ("progressive_plan_verified", 1),
        ("validation_ok", 1),
    )
    for key, expected in checks:
        if data.get(key) != expected or (
            expected is None and key not in data
        ):
            errors.append(f"{key} != {expected!r} (actual {data.get(key)!r})")
    if data.get("build_only") not in (None, 0):
        errors.append(f"build_only={data.get('build_only')!r} in device matrix")
    selected = data.get("auto_selected_strategy")
    if selected not in DEFAULT_STRATEGIES:
        errors.append(
            f"auto_selected_strategy invalid: {selected!r}"
        )
    planner = data.get("planner")
    if not isinstance(planner, dict) or planner.get("mapped_strategy") != selected:
        errors.append(
            "planner.mapped_strategy != auto_selected_strategy "
            f"(actual {(planner or {}).get('mapped_strategy')!r})"
        )
    plan = data.get("plan")
    if not isinstance(plan, dict):
        errors.append("plan is null/not an object")
    else:
        errors += _validate_plan_gate(plan, require_manual_c_reverify=False)
    lowering = data.get("lowering")
    if not isinstance(lowering, dict):
        errors.append("lowering is null/not an object")
    else:
        if selected in DEFAULT_STRATEGIES and (
            lowering.get("strategy_inferred") != selected
        ):
            errors.append(
                "lowering.strategy_inferred != auto_selected_strategy "
                f"(actual {lowering.get('strategy_inferred')!r})"
            )
        if not _is_number(lowering.get("ms")):
            errors.append(
                f"lowering.ms is not numeric: {lowering.get('ms')!r}"
            )
    if selected in DEFAULT_STRATEGIES:
        errors += _check_target_result(data, selected)
    return errors


def validate_label_gate(planned, data):
    if planned.get("path") == "direct" and planned.get("kind") == "manual":
        return validate_direct_result(data, planned["expected_strategy"])
    if planned.get("path") == "lowered" and planned.get("kind") == "manual":
        return validate_lowered_manual_result(data, planned["strategy"])
    if planned.get("path") == "lowered" and planned.get("kind") == "auto":
        return validate_lowered_auto_result(data)
    return [f"unknown cell kind/path: {planned.get('path')}/{planned.get('kind')}"]


def extract_metrics(data, target_strategy):
    data = data if isinstance(data, dict) else {}
    results = data.get("results")
    res = (
        results.get(target_strategy)
        if isinstance(results, dict) and target_strategy is not None
        else None
    )
    res = res if isinstance(res, dict) else {}
    lowering = data.get("lowering")
    lowering = lowering if isinstance(lowering, dict) else {}
    plan = data.get("plan")
    plan = plan if isinstance(plan, dict) else {}
    return {
        "groups": res.get("groups"),
        "steady_median_ms_sum": res.get("steady_median_ms_sum"),
        "steady_min_ms_sum": res.get("steady_min_ms_sum"),
        "cold_ms_sum": res.get("cold_ms_sum"),
        "graph_build_ms_sum": res.get("graph_build_ms_sum"),
        "graph_construct_ms_sum": res.get("graph_construct_ms_sum"),
        "max_abs_err": res.get("max_abs_err"),
        "validation_ok": res.get("validation_ok"),
        "e2e_ms_sum": res.get("e2e_ms_sum"),
        "host_submit_ms_median_sum": res.get("host_submit_ms_median_sum"),
        "sync_wait_ms_median_sum": res.get("sync_wait_ms_median_sum"),
        "lowering_ms_sum": res.get("lowering_ms_sum"),
        "input_h2d_ms_sum": res.get("input_h2d_ms_sum"),
        "d2h_ms_sum": res.get("d2h_ms_sum"),
        "validation_ms_sum": res.get("validation_ms_sum"),
        "lowering_ms": lowering.get("ms"),
        "plan_plus_steady_ms": data.get("plan_plus_steady_ms"),
        "plan_ms": plan.get("plan_ms"),
    }


def compute_host_overhead(direct_metrics, lowered_metrics):
    direct_metrics = direct_metrics or {}
    lowered_metrics = lowered_metrics or {}
    lowering_ms = lowered_metrics.get("lowering_ms")
    lowered_gc = lowered_metrics.get("graph_construct_ms_sum")
    direct_gc = direct_metrics.get("graph_construct_ms_sum")
    if not all(_is_number(v) for v in (lowering_ms, lowered_gc, direct_gc)):
        return {
            "kge_host_extra_ms": None,
            "overhead_status": "missing_timing",
        }
    value = float(lowering_ms) + float(lowered_gc) - float(direct_gc)
    return {"kge_host_extra_ms": value, "overhead_status": "ok"}


def build_cell_record(
    planned,
    rc,
    json_data,
    *,
    timed_out=False,
    execution_error=None,
    json_exists=False,
    stdout_json_fallback=False,
    json_error=None,
    started_at_utc=None,
    ended_at_utc=None,
    wall_ms=None,
):
    exec_errors = []
    if rc != 0:
        exec_errors.append(f"rc={rc!r}")
    if timed_out:
        exec_errors.append("timed_out=true")
    if execution_error:
        exec_errors.append(f"execution_error: {execution_error}")
    json_errors = []
    if json_error:
        json_errors.append(json_error)
    if json_data is None:
        json_errors.append("result JSON unavailable")
    label_errors = []
    if isinstance(json_data, dict):
        label_errors = validate_label_gate(planned, json_data)
    target_strategy = planned.get("expected_strategy")
    if planned.get("kind") == "auto" and isinstance(json_data, dict):
        target_strategy = json_data.get("auto_selected_strategy")
    metrics = extract_metrics(json_data, target_strategy)
    errors = exec_errors + json_errors + label_errors
    return {
        "cell_id": planned["cell_id"],
        "module": planned["module"],
        "path": planned["path"],
        "strategy": planned["strategy"],
        "kind": planned["kind"],
        "expected_strategy": planned.get("expected_strategy"),
        "target_strategy": target_strategy,
        "cmd": planned["cmd"],
        "cmd_shell": planned.get("cmd_shell", shlex.join(planned["cmd"])),
        "json_path": planned["json_path"],
        "npz_dir": planned["npz_dir"],
        "stdout_log": planned["stdout_log"],
        "stderr_log": planned["stderr_log"],
        "rc": rc,
        "timed_out": bool(timed_out),
        "execution_error": execution_error,
        "started_at_utc": started_at_utc,
        "ended_at_utc": ended_at_utc,
        "wall_ms": wall_ms,
        "json_exists": bool(json_exists),
        "stdout_json_fallback": bool(stdout_json_fallback),
        "json_error": json_error,
        "label_gate": {"ok": not label_errors, "errors": label_errors},
        "metrics": metrics,
        "errors": errors,
        "ok": not errors,
        "status": "ok" if not errors else "failed",
    }


def compare_group_structure(direct_data, lowered_data, strategy):
    errors = []

    def get_result(data):
        if not isinstance(data, dict):
            return None, "result JSON is not an object"
        results = data.get("results")
        if not isinstance(results, dict):
            return None, "results missing/not object"
        res = results.get(strategy)
        if not isinstance(res, dict):
            return None, f"results[{strategy!r}] missing"
        details = res.get("group_details")
        if not isinstance(details, list):
            return None, f"results[{strategy!r}].group_details is not a list"
        return res, None

    dres, derr = get_result(direct_data)
    lres, lerr = get_result(lowered_data)
    if derr:
        errors.append(f"direct: {derr}")
    if lerr:
        errors.append(f"lowered: {lerr}")
    if derr or lerr:
        return {
            "ok": False,
            "strategy": strategy,
            "errors": errors,
            "order_matches": False,
            "direct_order": [],
            "lowered_order": [],
        }
    dgroups = dres.get("groups")
    lgroups = lres.get("groups")
    if dgroups != lgroups:
        errors.append(f"groups mismatch direct={dgroups} lowered={lgroups}")

    def map_groups(details, side):
        mapping = {}
        order = []
        for idx, group in enumerate(details):
            if not isinstance(group, dict):
                errors.append(f"{side}: group_details[{idx}] is not an object")
                continue
            ids = group.get("instance_ids")
            if not isinstance(ids, list) or not ids:
                errors.append(
                    f"{side}: group_details[{idx}] missing instance_ids"
                )
                continue
            key = tuple(ids)
            order.append(list(key))
            if key in mapping:
                errors.append(f"{side}: duplicate instance_ids group {key}")
                continue
            mapping[key] = group
        return mapping, order

    dmap, dorder = map_groups(dres["group_details"], "direct")
    lmap, lorder = map_groups(lres["group_details"], "lowered")
    for key in sorted(set(dmap) - set(lmap)):
        errors.append(f"group {list(key)} missing in lowered")
    for key in sorted(set(lmap) - set(dmap)):
        errors.append(f"group {list(key)} missing in direct")
    for key in sorted(set(dmap) & set(lmap)):
        dg, lg = dmap[key], lmap[key]
        for field in ("B", "N"):
            if dg.get(field) != lg.get(field):
                errors.append(
                    f"group {list(key)} {field} mismatch "
                    f"direct={dg.get(field)} lowered={lg.get(field)}"
                )
        for field in ("lengths", "instance_ids"):
            if dg.get(field) != lg.get(field):
                errors.append(
                    f"group {list(key)} {field} mismatch "
                    f"direct={dg.get(field)} lowered={lg.get(field)}"
                )
    return {
        "ok": not errors,
        "strategy": strategy,
        "errors": errors,
        "direct_groups": dgroups,
        "lowered_groups": lgroups,
        "direct_order": dorder,
        "lowered_order": lorder,
        "order_matches": dorder == lorder,
    }


def _load_index_entries(directory):
    index_path = os.path.join(directory, "index.json")
    meta = {
        "directory": directory,
        "index_exists": False,
        "count": 0,
        "malformed": [],
        "unindexed_npz": [],
        "error": None,
    }
    if not os.path.isfile(index_path):
        return {}, meta
    meta["index_exists"] = True
    try:
        with open(index_path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        meta["error"] = f"index.json unreadable: {type(exc).__name__}: {exc}"
        return {}, meta
    if not isinstance(raw, list):
        meta["error"] = "index.json is not a list"
        return {}, meta
    entries = {}
    referenced = set()
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            meta["malformed"].append(f"entry {idx} is not an object")
            continue
        try:
            strategy = entry["strategy"]
            instance_id = int(entry["instance_id"])
            length = int(entry["length"])
            filename = entry["file"]
            if not isinstance(strategy, str) or not strategy:
                raise ValueError("strategy must be a non-empty string")
            if not isinstance(filename, str) or not filename:
                raise ValueError("file must be a non-empty string")
        except Exception as exc:  # noqa: BLE001
            meta["malformed"].append(f"entry {idx}: {exc}")
            continue
        key = (strategy, instance_id, length)
        if key in entries:
            meta["malformed"].append(f"duplicate key {list(key)}")
            continue
        entries[key] = {"entry": entry, "path": os.path.join(directory, filename)}
        referenced.add(filename)
    meta["count"] = len(entries)
    if os.path.isdir(directory):
        meta["unindexed_npz"] = sorted(
            name for name in os.listdir(directory)
            if name.endswith(".npz") and name not in referenced
        )
    return entries, meta


def compare_npz_artifacts(direct_dir, lowered_dir, threshold):
    import numpy as np

    errors = []
    d_entries, d_meta = _load_index_entries(direct_dir)
    l_entries, l_meta = _load_index_entries(lowered_dir)
    for side, meta in (("direct", d_meta), ("lowered", l_meta)):
        if not meta["index_exists"]:
            errors.append(f"{side}: index.json missing in {meta['directory']}")
        if meta.get("error"):
            errors.append(f"{side}: {meta['error']}")
        if meta["malformed"]:
            errors.append(
                f"{side}: malformed index entries: {meta['malformed']}"
            )
    d_keys = set(d_entries)
    l_keys = set(l_entries)
    missing_direct = sorted(l_keys - d_keys)
    extra_direct = sorted(d_keys - l_keys)
    rows = []
    missing_files = []
    shape_mismatch = []
    over_threshold = []
    max_diff = 0.0
    common_keys = sorted(d_keys & l_keys)
    for key in common_keys:
        d_item = d_entries[key]
        l_item = l_entries[key]
        d_path = d_item["path"]
        l_path = l_item["path"]
        if not os.path.isfile(d_path):
            missing_files.append(
                {"side": "direct", "key": list(key), "file": d_path}
            )
            continue
        if not os.path.isfile(l_path):
            missing_files.append(
                {"side": "lowered", "key": list(key), "file": l_path}
            )
            continue
        try:
            with np.load(d_path) as d_npz, np.load(l_path) as l_npz:
                for field in ("output", "reference"):
                    if field not in d_npz.files:
                        raise KeyError(f"direct missing array {field!r}")
                    if field not in l_npz.files:
                        raise KeyError(f"lowered missing array {field!r}")
                d_out = np.asarray(d_npz["output"])
                l_out = np.asarray(l_npz["output"])
                d_ref = np.asarray(d_npz["reference"])
                l_ref = np.asarray(l_npz["reference"])
        except Exception as exc:  # noqa: BLE001
            errors.append(
                f"key {list(key)}: failed reading npz: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        if (
            d_out.shape != l_out.shape
            or d_ref.shape != l_ref.shape
            or d_out.shape != d_ref.shape
            or l_out.shape != l_ref.shape
        ):
            shape_mismatch.append({
                "key": list(key),
                "direct_output_shape": list(d_out.shape),
                "lowered_output_shape": list(l_out.shape),
                "direct_reference_shape": list(d_ref.shape),
                "lowered_reference_shape": list(l_ref.shape),
            })
            continue
        d_out64 = d_out.astype(np.float64)
        l_out64 = l_out.astype(np.float64)
        d_ref64 = d_ref.astype(np.float64)
        l_ref64 = l_ref.astype(np.float64)
        diff = (
            float(np.max(np.abs(d_out64 - l_out64)))
            if d_out64.size else 0.0
        )
        d_ref_err = (
            float(np.max(np.abs(d_out64 - d_ref64)))
            if d_out64.size else 0.0
        )
        l_ref_err = (
            float(np.max(np.abs(l_out64 - l_ref64)))
            if l_out64.size else 0.0
        )
        max_diff = max(max_diff, diff)
        within = bool(diff <= float(threshold))
        row = {
            "strategy": key[0],
            "instance_id": key[1],
            "length": key[2],
            "file_direct": d_item["entry"]["file"],
            "file_lowered": l_item["entry"]["file"],
            "direct_shape": list(d_out.shape),
            "lowered_shape": list(l_out.shape),
            "direct_vs_lowered_max_abs_diff": diff,
            "direct_vs_reference_max_abs_err": d_ref_err,
            "lowered_vs_reference_max_abs_err": l_ref_err,
            "within_threshold": within,
        }
        rows.append(row)
        if not within:
            over_threshold.append({
                "key": list(key),
                "diff": diff,
                "threshold": float(threshold),
            })
    if not common_keys:
        errors.append("no instances compared")
    elif len(rows) != len(common_keys):
        errors.append(
            f"compared {len(rows)} != common keys {len(common_keys)}"
        )
    ok = bool(
        d_meta["index_exists"]
        and l_meta["index_exists"]
        and not errors
        and not missing_direct
        and not extra_direct
        and not missing_files
        and not shape_mismatch
        and not over_threshold
        and len(rows) == len(common_keys)
        and len(rows) > 0
    )
    return {
        "ok": ok,
        "threshold": float(threshold),
        "compared": len(rows),
        "max_abs_diff": max_diff,
        "max_direct_vs_lowered_diff": max_diff,
        "rows": rows,
        "missing_direct": [
            {"key": list(key)} for key in missing_direct
        ],
        "extra_direct": [
            {"key": list(key)} for key in extra_direct
        ],
        "missing_in_direct": [
            {"key": list(key)} for key in missing_direct
        ],
        "missing_in_lowered": [
            {"key": list(key)} for key in extra_direct
        ],
        "missing_files": missing_files,
        "shape_mismatch": shape_mismatch,
        "over_threshold": over_threshold,
        "errors": errors,
        "direct_meta": d_meta,
        "lowered_meta": l_meta,
    }


def _empty_metrics():
    return extract_metrics({}, None)


def build_differential(
    module, strategy, direct_cell, lowered_cell,
    direct_data, lowered_data, threshold
):
    errors = []
    if direct_cell is None:
        errors.append("direct cell missing")
    elif not direct_cell.get("ok"):
        errors.extend(
            f"direct cell: {err}" for err in direct_cell.get("errors", [])
        )
    if lowered_cell is None:
        errors.append("lowered cell missing")
    elif not lowered_cell.get("ok"):
        errors.extend(
            f"lowered cell: {err}" for err in lowered_cell.get("errors", [])
        )
    if direct_data is not None and lowered_data is not None:
        structure = compare_group_structure(
            direct_data, lowered_data, strategy
        )
    else:
        structure = {
            "ok": False,
            "strategy": strategy,
            "errors": ["missing result JSON for structure compare"],
            "order_matches": False,
            "direct_order": [],
            "lowered_order": [],
        }
    if direct_cell is not None and lowered_cell is not None:
        npz = compare_npz_artifacts(
            direct_cell["npz_dir"], lowered_cell["npz_dir"], threshold
        )
    else:
        npz = {
            "ok": False,
            "threshold": float(threshold),
            "compared": 0,
            "max_abs_diff": None,
            "rows": [],
            "missing_direct": [],
            "extra_direct": [],
            "missing_files": [],
            "shape_mismatch": [],
            "over_threshold": [],
            "errors": ["missing cell for NPZ compare"],
            "direct_meta": None,
            "lowered_meta": None,
        }
    direct_metrics = extract_metrics(direct_data, strategy)
    lowered_metrics = extract_metrics(lowered_data, strategy)
    overhead = compute_host_overhead(direct_metrics, lowered_metrics)
    ok = bool(
        direct_cell is not None
        and direct_cell.get("ok")
        and lowered_cell is not None
        and lowered_cell.get("ok")
        and structure.get("ok")
        and npz.get("ok")
    )
    return {
        "module": module,
        "strategy": strategy,
        "ok": ok,
        "errors": errors
        + [f"structure: {e}" for e in structure.get("errors", [])]
        + [f"npz: {e}" for e in npz.get("errors", [])],
        "threshold": float(threshold),
        "compared": npz.get("compared", 0),
        "max_abs_diff": npz.get("max_abs_diff"),
        "max_direct_vs_lowered_diff": npz.get("max_abs_diff"),
        "rows": npz.get("rows", []),
        "missing_direct": npz.get("missing_direct", []),
        "extra_direct": npz.get("extra_direct", []),
        "missing_in_direct": npz.get("missing_in_direct", []),
        "missing_in_lowered": npz.get("missing_in_lowered", []),
        "missing_files": npz.get("missing_files", []),
        "shape_mismatch": npz.get("shape_mismatch", []),
        "over_threshold": npz.get("over_threshold", []),
        "direct_meta": npz.get("direct_meta"),
        "lowered_meta": npz.get("lowered_meta"),
        "structure": structure,
        "structure_ok": structure.get("ok"),
        "structure_errors": structure.get("errors", []),
        "order_matches": structure.get("order_matches"),
        "direct_order": structure.get("direct_order"),
        "lowered_order": structure.get("lowered_order"),
        "direct_metrics": direct_metrics,
        "lowered_metrics": lowered_metrics,
        "kge_host_extra_ms": overhead["kge_host_extra_ms"],
        "overhead_status": overhead["overhead_status"],
        "direct_cell_id": direct_cell["cell_id"] if direct_cell else None,
        "lowered_cell_id": lowered_cell["cell_id"] if lowered_cell else None,
    }


def build_auto_differential(
    module, auto_cell, auto_data, direct_cell, direct_data, threshold
):
    errors = []
    selected = None
    if isinstance(auto_data, dict):
        selected = auto_data.get("auto_selected_strategy")
    if auto_cell is None:
        return {
            "module": module,
            "strategy": selected,
            "ok": False,
            "skipped": False,
            "threshold": float(threshold),
            "compared": 0,
            "max_abs_diff": None,
            "errors": ["auto cell missing"],
            "auto_cell_id": None,
            "direct_cell_id": direct_cell["cell_id"] if direct_cell else None,
        }
    if not auto_cell.get("ok"):
        errors.extend(
            f"auto cell: {err}" for err in auto_cell.get("errors", [])
        )
    if selected is None:
        errors.append("auto cell has no selected strategy")
    if direct_cell is None:
        if errors:
            return {
                "module": module,
                "strategy": selected,
                "ok": False,
                "skipped": False,
                "threshold": float(threshold),
                "compared": 0,
                "max_abs_diff": None,
                "errors": errors + ["direct selected-strategy cell missing"],
                "auto_cell_id": auto_cell["cell_id"],
                "direct_cell_id": None,
            }
        return {
            "module": module,
            "strategy": selected,
            "ok": True,
            "skipped": True,
            "skip_reason": "direct selected-strategy cell not in scope",
            "threshold": float(threshold),
            "compared": 0,
            "max_abs_diff": None,
            "errors": [],
            "auto_cell_id": auto_cell["cell_id"],
            "direct_cell_id": None,
        }
    if not direct_cell.get("ok"):
        errors.extend(
            f"direct cell: {err}"
            for err in direct_cell.get("errors", [])
        )
    if direct_data is None:
        errors.append("direct selected-strategy result JSON unavailable")
    if selected is None:
        npz = {
            "ok": False,
            "threshold": float(threshold),
            "compared": 0,
            "max_abs_diff": None,
            "rows": [],
            "missing_direct": [],
            "extra_direct": [],
            "missing_files": [],
            "shape_mismatch": [],
            "over_threshold": [],
            "errors": ["auto selected strategy unknown"],
            "direct_meta": None,
            "lowered_meta": None,
        }
    else:
        npz = compare_npz_artifacts(
            direct_cell["npz_dir"], auto_cell["npz_dir"], threshold
        )
    ok = bool(
        auto_cell.get("ok")
        and not errors
        and direct_cell is not None
        and direct_cell.get("ok")
        and npz.get("ok")
    )
    return {
        "module": module,
        "strategy": selected,
        "ok": ok,
        "skipped": False,
        "threshold": float(threshold),
        "compared": npz.get("compared", 0),
        "max_abs_diff": npz.get("max_abs_diff"),
        "rows": npz.get("rows", []),
        "missing_direct": npz.get("missing_direct", []),
        "extra_direct": npz.get("extra_direct", []),
        "missing_files": npz.get("missing_files", []),
        "shape_mismatch": npz.get("shape_mismatch", []),
        "over_threshold": npz.get("over_threshold", []),
        "errors": errors
        + [f"npz: {e}" for e in npz.get("errors", [])],
        "direct_meta": npz.get("direct_meta"),
        "lowered_meta": npz.get("lowered_meta"),
        "auto_cell_id": auto_cell["cell_id"],
        "direct_cell_id": direct_cell["cell_id"] if direct_cell else None,
    }


def _safe_import_info(module_name):
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            module = importlib.import_module(module_name)
        return {
            "available": True,
            "version": getattr(module, "__version__", None),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "version": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _read_version_files():
    result = {}
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "CANN_HOME"):
        base = os.environ.get(env_key)
        if not base:
            continue
        candidates = []
        for pattern in (
            "version.cfg",
            "ascend_toolkit_install.info",
            "*/version.cfg",
            "*/ascend_toolkit_install.info",
            "compiler/version.info",
            "opp/version.info",
        ):
            candidates.extend(sorted(glob.glob(os.path.join(base, pattern))))
        for path in candidates:
            if not os.path.isfile(path):
                continue
            if path in result:
                continue
            entry = {
                "env_var": env_key,
                "filename": os.path.basename(path),
                "path": path,
                "content": None,
                "error": None,
            }
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    entry["content"] = fh.read()
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
            result[path] = entry
    return result


def _collect_npu_smi():
    try:
        proc = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=15
        )
        return {
            "command": "npu-smi info",
            "rc": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "command": "npu-smi info",
            "rc": None,
            "stdout": None,
            "stderr": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def collect_environment(config=None):
    argv = (
        list(sys.argv) if config is None
        else list(config.get("argv", sys.argv))
    )
    timestamp = utc_now()
    env_vars = {key: os.environ.get(key) for key in ENV_KEYS}
    environment = {
        "generated_at_utc": timestamp,
        "timestamp": timestamp,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "argv": argv,
        "command": shlex.join(argv) if argv else "",
        "cwd": os.getcwd(),
        "root": str(ROOT),
        "env_vars": env_vars,
        "version_files": _read_version_files(),
        "dev_davinci": sorted(glob.glob("/dev/davinci[0-9]*")),
        "npu_smi": _collect_npu_smi(),
        "optional_imports": {
            name: _safe_import_info(name)
            for name in ("numpy", "torch", "torch_npu")
        },
    }
    environment.update(env_vars)
    return environment


def render_environment_txt(environment):
    lines = [
        "OF-GE-2x2 matrix environment",
        f"generated_at_utc={environment.get('generated_at_utc')}",
        f"python_executable={environment.get('python_executable')}",
        f"python_version={environment.get('python_version')}",
        f"cwd={environment.get('cwd')}",
        f"root={environment.get('root')}",
        f"argv={' '.join(environment.get('argv') or [])}",
        "--- env vars ---",
    ]
    for key, value in (environment.get("env_vars") or {}).items():
        lines.append(f"{key}={value}")
    lines.append("--- CANN version files ---")
    version_files = environment.get("version_files") or {}
    if not version_files:
        lines.append("(none found)")
    for path, entry in version_files.items():
        lines.append(f"[{path}]")
        if entry.get("error"):
            lines.append(f"error={entry['error']}")
        elif entry.get("content") is not None:
            lines.append(entry["content"].rstrip())
    lines.append("--- /dev/davinci* ---")
    devices = environment.get("dev_davinci") or []
    lines.append(",".join(devices) if devices else "(none)")
    lines.append("--- npu-smi info ---")
    npu = environment.get("npu_smi") or {}
    if npu.get("error"):
        lines.append(f"error={npu['error']}")
    else:
        lines.append(f"rc={npu.get('rc')}")
        if npu.get("stdout"):
            lines.append(npu["stdout"].rstrip())
        if npu.get("stderr"):
            lines.append("stderr:")
            lines.append(npu["stderr"].rstrip())
    lines.append("--- optional imports ---")
    for name, info in (environment.get("optional_imports") or {}).items():
        lines.append(
            f"{name}: available={info.get('available')} "
            f"version={info.get('version')} error={info.get('error')}"
        )
    return "\n".join(lines) + "\n"


def write_environment_files(out_dir, environment):
    os.makedirs(out_dir, exist_ok=True)
    with open(
        os.path.join(out_dir, "environment.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump(environment, fh, ensure_ascii=False, indent=2)
    with open(
        os.path.join(out_dir, "environment.txt"), "w", encoding="utf-8"
    ) as fh:
        fh.write(render_environment_txt(environment))


def write_planned_commands(out_dir, planned):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "planned_commands.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(planned, fh, ensure_ascii=False, indent=2)
    return path


def cleanup_cell_outputs(planned, out_dir):
    out_abs = os.path.abspath(out_dir)
    npz_root = os.path.join(out_abs, "npz")
    json_path = os.path.abspath(planned["json_path"])
    npz_dir = os.path.abspath(planned["npz_dir"])
    for path in (json_path, os.path.abspath(planned["stdout_log"]),
                 os.path.abspath(planned["stderr_log"])):
        if not _is_within(path, out_abs) or path == out_abs:
            raise RuntimeError(
                f"refusing to clean path outside out_dir: {path}"
            )
        if os.path.isfile(path):
            os.remove(path)
    if not _is_within(npz_dir, npz_root) or npz_dir in (out_abs, npz_root):
        raise RuntimeError(
            f"refusing to clean non-cell npz path: {npz_dir}"
        )
    if os.path.isdir(npz_dir):
        shutil.rmtree(npz_dir)


def run_planned_cell(planned, config):
    out_dir = config["out_dir"]
    os.makedirs(os.path.join(out_dir, "json"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "npz"), exist_ok=True)
    cleanup_cell_outputs(planned, out_dir)
    started_at = utc_now()
    t0 = time.perf_counter()
    rc = None
    timed_out = False
    execution_error = None
    with open(planned["stdout_log"], "w", encoding="utf-8") as so, \
            open(planned["stderr_log"], "w", encoding="utf-8") as se:
        try:
            proc = subprocess.run(
                planned["cmd"],
                cwd=str(ROOT),
                stdout=so,
                stderr=se,
                timeout=float(config["cell_timeout_seconds"]),
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            execution_error = (
                f"timeout after {config['cell_timeout_seconds']}s"
            )
        except Exception as exc:  # noqa: BLE001
            execution_error = f"{type(exc).__name__}: {exc}"
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ended_at = utc_now()
    data, meta = load_result_payload(
        planned["json_path"], planned["stdout_log"]
    )
    return build_cell_record(
        planned,
        rc,
        data,
        timed_out=timed_out,
        execution_error=execution_error,
        json_exists=meta["json_exists"],
        stdout_json_fallback=meta["stdout_json_fallback"],
        json_error=meta["json_error"],
        started_at_utc=started_at,
        ended_at_utc=ended_at,
        wall_ms=wall_ms,
    ), data


def _fmt(value, digits=None):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        if digits is None:
            return str(value)
        return f"{float(value):.{digits}f}"
    return str(value)


def _cell_lookup(cells):
    return {cell.get("cell_id"): cell for cell in cells}


def render_summary_md(summary):
    lines = [
        "# OF-GE-2x2 strict 2x2 matrix summary",
        "",
        f"- schema: `{summary.get('schema')}`",
        f"- generated_at_utc: `{summary.get('generated_at_utc')}`",
        f"- dry_run: `{_fmt(summary.get('dry_run'))}`",
        f"- ok: `{_fmt(summary.get('ok'))}` "
        f"strict_2x2_ok: `{_fmt(summary.get('strict_2x2_ok'))}` "
        f"case_ok: `{_fmt(summary.get('case_ok'))}` "
        f"differential_ok: `{_fmt(summary.get('differential_ok'))}` "
        f"auto_differential_ok: `{_fmt(summary.get('auto_differential_ok'))}`",
        f"- expected_cells: `{_fmt(summary.get('expected_cells'))}` "
        f"passed_cells: `{_fmt(summary.get('passed_cells'))}` "
        f"failed_cells: `{_fmt(summary.get('failed_cells'))}`",
        f"- command: `{summary.get('command', '')}`",
        f"- root: `{summary.get('root')}`",
    ]
    config = summary.get("config") or {}
    lines += [
        f"- lengths: `{config.get('lengths_str')}`",
        f"- warmup: `{_fmt(config.get('warmup'))}` "
        f"iters: `{_fmt(config.get('iters'))}`",
        f"- differential_threshold: "
        f"`{_fmt(config.get('differential_threshold'))}`",
        f"- cell_timeout_seconds: "
        f"`{_fmt(config.get('cell_timeout_seconds'))}`",
        f"- openfold_source: `{config.get('openfold_source')}`",
        f"- planner: `{config.get('planner')}`",
        f"- fixture: `{config.get('fixture')}`",
        f"- out_dir: `{config.get('out_dir')}`",
        "",
        "## Environment summary",
        "",
    ]
    env = summary.get("environment") or {}
    env_vars = env.get("env_vars") or {}
    for key in ENV_KEYS:
        lines.append(f"- {key}: `{_fmt(env_vars.get(key))}`")
    vfiles = env.get("version_files") or {}
    if vfiles:
        for path, entry in vfiles.items():
            content = entry.get("content")
            if content is None:
                lines.append(f"- version file `{path}`: error `{entry.get('error')}`")
            else:
                first = content.strip().splitlines()[:6]
                lines.append(
                    f"- version file `{path}`: `{' / '.join(first)}`"
                )
    else:
        lines.append("- version files: `(none found)`")
    devices = env.get("dev_davinci") or []
    lines.append(
        "- /dev/davinci*: "
        + (", ".join(f"`{d}`" for d in devices) if devices else "`(none)`")
    )
    npu = env.get("npu_smi") or {}
    if npu.get("error"):
        lines.append(f"- npu-smi info: error `{npu['error']}`")
    else:
        out_lines = (npu.get("stdout") or "").strip().splitlines()
        summary_line = " / ".join(out_lines[:4]) if out_lines else "(empty)"
        lines.append(
            f"- npu-smi info: rc=`{_fmt(npu.get('rc'))}` `{summary_line}`"
        )
    imports = env.get("optional_imports") or {}
    if imports:
        parts = []
        for name, info in imports.items():
            ver = info.get("version") if info.get("available") else None
            parts.append(
                f"{name}={_fmt(ver)}"
                + ("" if info.get("available") else f"({info.get('error')})")
            )
        lines.append("- optional imports: " + ", ".join(parts))
    lines += [
        "",
        "## Strict 2x2 table",
        "",
        "| module | strategy | direct rc | direct path | direct validation | "
        "direct CPU maxerr | direct steady | direct graph_construct | "
        "lowered rc | lowered path | lowered validation | "
        "lowered CPU maxerr | lowered steady | lowered graph_construct | "
        "lowered lowering.ms | NPZ compared | direct-vs-lowered max diff | "
        "kge_host_extra_ms | status |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"
        "---:|---:|---:|---:|---|",
    ]
    cells = _cell_lookup(summary.get("cells") or [])
    diffs = {
        (d.get("module"), d.get("strategy")): d
        for d in (summary.get("differentials") or [])
    }
    modules = config.get("modules") or DEFAULT_MODULES
    strategies = config.get("strategies") or DEFAULT_STRATEGIES
    paths = config.get("paths") or DEFAULT_PATHS
    for module in modules:
        for strategy in strategies:
            dcell = cells.get(f"{module}__direct__{strategy}")
            lcell = cells.get(f"{module}__lowered__{strategy}")
            dm = (dcell or {}).get("metrics") or {}
            lm = (lcell or {}).get("metrics") or {}
            diff = diffs.get((module, strategy))
            def cell_val(cell, key):
                if not cell or key not in cell or cell.get(key) is None:
                    return "n/a"
                return cell.get(key)
            if summary.get("dry_run") or (dcell is None and lcell is None):
                status = "not_run"
            elif (diff and diff.get("ok")
                  and dcell and dcell.get("ok")
                  and lcell and lcell.get("ok")):
                status = "ok"
            else:
                status = "FAIL"
            lines.append(
                "| {module} | {strategy} | {drc} | {dpath} | {dval} | "
                "{dmax} | {dsteady} | {dgc} | {lrc} | {lpath} | {lval} | "
                "{lmax} | {lsteady} | {lgc} | {llow} | {compared} | "
                "{maxdiff} | {overhead} | {status} |".format(
                    module=module,
                    strategy=strategy,
                    drc=cell_val(dcell, "rc"),
                    dpath=cell_val(dcell, "path"),
                    dval=_fmt(dm.get("validation_ok")),
                    dmax=_fmt(dm.get("max_abs_err")),
                    dsteady=_fmt(dm.get("steady_median_ms_sum")),
                    dgc=_fmt(dm.get("graph_construct_ms_sum")),
                    lrc=cell_val(lcell, "rc"),
                    lpath=cell_val(lcell, "path"),
                    lval=_fmt(lm.get("validation_ok")),
                    lmax=_fmt(lm.get("max_abs_err")),
                    lsteady=_fmt(lm.get("steady_median_ms_sum")),
                    lgc=_fmt(lm.get("graph_construct_ms_sum")),
                    llow=_fmt(lm.get("lowering_ms")),
                    compared=_fmt((diff or {}).get("compared")),
                    maxdiff=_fmt((diff or {}).get("max_abs_diff")),
                    overhead=_fmt((diff or {}).get("kge_host_extra_ms")),
                    status=status,
                )
            )
    lines += [
        "",
        "## Auto table",
        "",
        "| module | selected strategy | rc | validation | CPU maxerr | "
        "steady | auto differential | max diff | status |",
        "|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    auto_diffs = {
        d.get("module"): d for d in (summary.get("auto_differentials") or [])
    }
    for module in modules:
        cell = cells.get(f"{module}__lowered__auto")
        adiff = auto_diffs.get(module)
        metrics = (cell or {}).get("metrics") or {}
        selected = (
            (adiff or {}).get("strategy")
            or (cell or {}).get("target_strategy")
        )
        if cell is None and adiff is None:
            lines.append(
                f"| {module} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | not_run |"
            )
            continue
        status = "ok" if (adiff and adiff.get("ok")) else "FAIL"
        if adiff and adiff.get("skipped"):
            status = "skipped"
        lines.append(
            "| {module} | {selected} | {rc} | {val} | {maxerr} | "
            "{steady} | {diffok} | {maxdiff} | {status} |".format(
                module=module,
                selected=_fmt(selected),
                rc=(cell or {}).get("rc", "n/a"),
                val=_fmt(metrics.get("validation_ok")),
                maxerr=_fmt(metrics.get("max_abs_err")),
                steady=_fmt(metrics.get("steady_median_ms_sum")),
                diffok=_fmt((adiff or {}).get("ok")),
                maxdiff=_fmt((adiff or {}).get("max_abs_diff")),
                status=status,
            )
        )
    lines += ["", "## Failures", ""]
    failures = summary.get("failures") or []
    if not failures:
        lines.append("none")
    else:
        for failure in failures:
            kind = failure.get("kind")
            ident = failure.get("cell_id") or (
                f"{failure.get('module')}/{failure.get('strategy')}"
            )
            lines.append(f"- {kind} `{ident}`:")
            for err in failure.get("errors") or []:
                lines.append(f"  - {err}")
            for key in ("stdout_log", "stderr_log"):
                if failure.get(key):
                    lines.append(f"  - {key}: `{failure[key]}`")
            for key, value in (failure.get("related_logs") or {}).items():
                if value:
                    lines.append(f"  - {key}: `{value}`")
    lines.append("")
    return "\n".join(lines)


def summarize_matrix(
    config, environment, planned_cells, cells, differentials,
    auto_differentials, *, dry_run=False, generated_at_utc=None,
    summary_md_path=None,
):
    generated_at_utc = generated_at_utc or utc_now()
    planned_cells = list(planned_cells)
    cells = list(cells)
    differentials = list(differentials)
    auto_differentials = list(auto_differentials)
    expected = len(planned_cells)
    passed = sum(1 for cell in cells if cell.get("ok"))
    failed = len(cells) - passed
    if dry_run:
        ok = True
        strict_2x2_ok = False
        case_ok = False
        differential_ok = False
        auto_differential_ok = False
    else:
        case_ok = bool(
            len(cells) == expected and all(c.get("ok") for c in cells)
        )
        differential_ok = bool(all(d.get("ok") for d in differentials))
        auto_differential_ok = bool(
            all(d.get("ok") for d in auto_differentials)
        )
        ok = bool(case_ok and differential_ok and auto_differential_ok)
        scope_full = (
            set(config["modules"]) == set(DEFAULT_MODULES)
            and len(config["modules"]) == len(DEFAULT_MODULES)
            and set(config["strategies"]) == set(DEFAULT_STRATEGIES)
            and len(config["strategies"]) == len(DEFAULT_STRATEGIES)
            and set(config["paths"]) == set(DEFAULT_PATHS)
            and len(config["paths"]) == len(DEFAULT_PATHS)
            and bool(config.get("include_auto"))
        )
        strict_2x2_ok = bool(
            ok and scope_full
            and len(differentials)
            == len(config["modules"]) * len(config["strategies"])
        )
    failures = []
    if not dry_run:
        cell_by_id = {cell.get("cell_id"): cell for cell in cells}
        for cell in cells:
            if not cell.get("ok"):
                failures.append({
                    "kind": "cell",
                    "cell_id": cell.get("cell_id"),
                    "module": cell.get("module"),
                    "path": cell.get("path"),
                    "strategy": cell.get("strategy"),
                    "rc": cell.get("rc"),
                    "errors": list(cell.get("errors") or []),
                    "stdout_log": cell.get("stdout_log"),
                    "stderr_log": cell.get("stderr_log"),
                })
        for diff in differentials:
            if not diff.get("ok"):
                related_logs = {}
                for side, key in (
                    ("direct", "direct_cell_id"),
                    ("lowered", "lowered_cell_id"),
                ):
                    cid = diff.get(key)
                    if cid in cell_by_id:
                        related_logs[f"{side}_stdout_log"] = (
                            cell_by_id[cid].get("stdout_log")
                        )
                        related_logs[f"{side}_stderr_log"] = (
                            cell_by_id[cid].get("stderr_log")
                        )
                failures.append({
                    "kind": "differential",
                    "module": diff.get("module"),
                    "strategy": diff.get("strategy"),
                    "errors": list(diff.get("errors") or []),
                    "compared": diff.get("compared"),
                    "max_abs_diff": diff.get("max_abs_diff"),
                    "related_logs": related_logs,
                })
        for diff in auto_differentials:
            if not diff.get("ok"):
                related_logs = {}
                for side, key in (
                    ("direct", "direct_cell_id"),
                    ("auto", "auto_cell_id"),
                ):
                    cid = diff.get(key)
                    if cid in cell_by_id:
                        related_logs[f"{side}_stdout_log"] = (
                            cell_by_id[cid].get("stdout_log")
                        )
                        related_logs[f"{side}_stderr_log"] = (
                            cell_by_id[cid].get("stderr_log")
                        )
                failures.append({
                    "kind": "auto_differential",
                    "module": diff.get("module"),
                    "strategy": diff.get("strategy"),
                    "errors": list(diff.get("errors") or []),
                    "compared": diff.get("compared"),
                    "max_abs_diff": diff.get("max_abs_diff"),
                    "related_logs": related_logs,
                })
    summary = {
        "schema": SCHEMA_VERSION,
        "dry_run": bool(dry_run),
        "ok": ok,
        "plan_ok": True,
        "strict_2x2_ok": strict_2x2_ok,
        "case_ok": case_ok,
        "differential_ok": differential_ok,
        "auto_differential_ok": auto_differential_ok,
        "generated_at_utc": generated_at_utc,
        "root": str(ROOT),
        "command": config.get("command", ""),
        "argv": list(config.get("argv", [])),
        "config": config,
        "environment": environment,
        "expected_cells": expected,
        "passed_cells": passed,
        "failed_cells": failed,
        "cells": cells,
        "differentials": differentials,
        "auto_differentials": auto_differentials,
        "failures": failures,
        "planned_commands": planned_cells,
        "summary_md": str(summary_md_path) if summary_md_path else None,
    }
    summary["summary_md"] = str(summary_md_path) if summary_md_path else None
    return summary


def write_summary_outputs(out_dir, summary, out_json=None):
    os.makedirs(out_dir, exist_ok=True)
    summary_md_path = os.path.join(out_dir, "summary.md")
    summary_path = os.path.join(out_dir, "summary.json")
    summary["summary_md"] = summary_md_path
    markdown = render_summary_md(summary)
    with open(summary_md_path, "w", encoding="utf-8") as fh:
        fh.write(markdown)
    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(payload)
    if out_json:
        out_json_abs = os.path.abspath(out_json)
        if out_json_abs != os.path.abspath(summary_path):
            parent = os.path.dirname(out_json_abs)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_json_abs, "w", encoding="utf-8") as fh:
                fh.write(payload)
            summary_path = out_json_abs
    return summary_path, summary_md_path


def preflight(config):
    errors = []
    if not os.path.isfile(config["fixture"]):
        errors.append(f"fixture file not found: {config['fixture']}")
    if not os.path.isfile(config["planner"]) or not os.access(
        config["planner"], os.X_OK
    ):
        errors.append(
            f"planner missing or not executable: {config['planner']}"
        )
    if config["openfold_source"] and not os.path.isdir(
        config["openfold_source"]
    ):
        errors.append(
            f"openfold-source directory not found: {config['openfold_source']}"
        )
    devices = sorted(glob.glob("/dev/davinci[0-9]*"))
    if not devices:
        errors.append(
            "no NPU device nodes /dev/davinci[0-9]* found; refusing normal "
            "matrix run (use --dry-run for host planning)"
        )
    return errors


def run_matrix(config):
    planned = build_cell_plan(config)
    plan_errors = validate_planned_cells(planned, config)
    if plan_errors:
        raise RuntimeError(
            "invalid planned commands: " + "; ".join(plan_errors)
        )
    out_dir = config["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    environment = collect_environment(config)
    write_environment_files(out_dir, environment)
    write_planned_commands(out_dir, planned)
    summary_md_path = os.path.join(out_dir, "summary.md")
    if config.get("dry_run"):
        summary = summarize_matrix(
            config, environment, planned, [], [], [],
            dry_run=True, generated_at_utc=utc_now(),
            summary_md_path=summary_md_path,
        )
        write_summary_outputs(
            out_dir, summary, out_json=config.get("out_json")
        )
        return summary
    cells = []
    cell_by_id = {}
    data_by_id = {}
    for planned_cell in planned:
        cell, data = run_planned_cell(planned_cell, config)
        cells.append(cell)
        cell_by_id[cell["cell_id"]] = cell
        data_by_id[cell["cell_id"]] = data
    differentials = []
    for module in config["modules"]:
        for strategy in config["strategies"]:
            if "direct" not in config["paths"] or "lowered" not in config["paths"]:
                continue
            d_id = f"{module}__direct__{strategy}"
            l_id = f"{module}__lowered__{strategy}"
            differentials.append(build_differential(
                module, strategy,
                cell_by_id.get(d_id), cell_by_id.get(l_id),
                data_by_id.get(d_id), data_by_id.get(l_id),
                config["differential_threshold"],
            ))
    auto_differentials = []
    for module in config["modules"]:
        auto_id = f"{module}__lowered__auto"
        auto_cell = cell_by_id.get(auto_id)
        if auto_cell is None:
            continue
        auto_data = data_by_id.get(auto_id)
        selected = (
            auto_data.get("auto_selected_strategy")
            if isinstance(auto_data, dict) else None
        )
        direct_id = (
            f"{module}__direct__{selected}" if selected is not None else None
        )
        direct_cell = cell_by_id.get(direct_id) if direct_id else None
        direct_data = data_by_id.get(direct_id) if direct_id else None
        auto_differentials.append(build_auto_differential(
            module, auto_cell, auto_data,
            direct_cell, direct_data, config["differential_threshold"],
        ))
    summary = summarize_matrix(
        config, environment, planned, cells, differentials,
        auto_differentials, dry_run=False,
        generated_at_utc=utc_now(), summary_md_path=summary_md_path,
    )
    write_summary_outputs(out_dir, summary, out_json=config.get("out_json"))
    return summary


def main(argv=None):
    config, _parser = parse_config(argv)
    if not config["dry_run"]:
        errors = preflight(config)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 2
    try:
        summary = run_matrix(config)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if config["dry_run"]:
        return 0
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
