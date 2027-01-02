#!/usr/bin/env python3
"""OF-GE-Orch paired benchmark driver (host orchestrator, no GE/NPU imports).

Drives the existing direct (legacy GE) and KGE+GE lowered adapters as
isolated subprocesses, one process per cell, over ABBA-ordered rounds.  The
driver only constructs commands, runs processes, persists artifacts, invokes
the O1a ledger gate, and performs statistical attribution.  It deliberately
contains no Python grouping/aggregation decision logic: every strategy
decision is either a CLI enum value or comes from the C++ planner / adapter.
"""
import argparse
import contextlib
import copy
import datetime
import glob
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

SCRIPTS = pathlib.Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import bench_ai4s_openfold_ge_2x2 as t5  # noqa: E402
import of_ge_orch_ledger as orch_ledger  # noqa: E402

SCHEMA_VERSION = "of_ge_orch_benefit_v1"
T5_ROOT = "/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean"
DEFAULT_OPENFOLD_SOURCE = "/mnt/workspace/.ai4s_deps"
DEFAULT_FIXTURE = "/mnt/workspace/.ai4s_deps/tests/test_data/features.pkl"
DEFAULT_PLANNER = str(
    ROOT / "cpp" / "adapters" / "ai4s" / "openfold_kge_planner_cli"
)
DEFAULT_LENGTHS = "59,59,48,48,32,32"
DEFAULT_MODULES = ["pair", "triangle", "attention", "evoformer_small"]
MANUAL_STRATEGIES = ["individual", "grouped_by_length", "padded_batch"]
VARIANTS = [
    "ge_naive_individual",
    "kge_ge_manual_individual",
    "ge_manual_grouped_by_length",
    "kge_ge_manual_grouped_by_length",
    "ge_manual_padded_batch",
    "kge_ge_manual_padded_batch",
    "kge_ge_auto",
]
DIRECT_VARIANT_FOR_STRATEGY = {
    "individual": "ge_naive_individual",
    "grouped_by_length": "ge_manual_grouped_by_length",
    "padded_batch": "ge_manual_padded_batch",
}
KGE_MANUAL_VARIANT_FOR_STRATEGY = {
    strategy: f"kge_ge_manual_{strategy}" for strategy in MANUAL_STRATEGIES
}
AUTO_VARIANT = "kge_ge_auto"
DIRECT_VARIANTS = [
    "ge_naive_individual",
    "ge_manual_grouped_by_length",
    "ge_manual_padded_batch",
]
KGE_MANUAL_VARIANTS = [
    "kge_ge_manual_individual",
    "kge_ge_manual_grouped_by_length",
    "kge_ge_manual_padded_batch",
]
VARIANT_STRATEGY = {
    "ge_naive_individual": "individual",
    "kge_ge_manual_individual": "individual",
    "ge_manual_grouped_by_length": "grouped_by_length",
    "kge_ge_manual_grouped_by_length": "grouped_by_length",
    "ge_manual_padded_batch": "padded_batch",
    "kge_ge_manual_padded_batch": "padded_batch",
    "kge_ge_auto": "auto",
}
VARIANT_PATH = {
    "ge_naive_individual": "ge_direct_baseline",
    "ge_manual_grouped_by_length": "ge_direct_baseline",
    "ge_manual_padded_batch": "ge_direct_baseline",
    "kge_ge_manual_individual": "kge_ge_lowered",
    "kge_ge_manual_grouped_by_length": "kge_ge_lowered",
    "kge_ge_manual_padded_batch": "kge_ge_lowered",
    "kge_ge_auto": "kge_ge_lowered",
}
VARIANT_KIND = {
    variant: ("auto" if variant == AUTO_VARIANT else "manual")
    for variant in VARIANTS
}
SCENARIO_SCRIPT = "scripts/ge_openfold_scenario_adapter.py"
DIRECT_SCRIPTS = t5.DIRECT_SCRIPTS

TRACKED_METRICS = [
    "steady_median_ms_sum",
    "steady_min_ms_sum",
    "cold_ms_sum",
    "wall_ms",
    "planner_ms",
    "plan_ms",
    "plan_load_ms",
    "plan_batches_ms",
    "internal_plan_batches_ms",
    "lowering_ms",
    "descriptor_validate_ms",
    "ge_es_import_ms",
    "graph_construct_ms_sum",
    "graph_build_ms_sum",
    "session_teardown_ms_sum",
    "input_h2d_ms_sum",
    "d2h_ms_sum",
    "validation_ms_sum",
    "npz_write_ms_sum",
    "adapter_e2e_ms",
    "padding_elements",
    "graph_nodes_sum",
    "validation_ok",
    "plan_content_fingerprint",
    "plan_legacy_fingerprint",
    "plan_verified",
    "auto_selected_strategy",
]
KGE_ONLY_METRICS = {
    "planner_ms",
    "plan_ms",
    "plan_load_ms",
    "plan_batches_ms",
    "internal_plan_batches_ms",
    "lowering_ms",
    "descriptor_validate_ms",
    "ge_es_import_ms",
    "plan_content_fingerprint",
    "plan_legacy_fingerprint",
    "plan_verified",
}
AUTO_PLAN_DELTA_METRICS = [
    "plan_ms",
    "planner_ms",
    "plan_load_ms",
    "plan_batches_ms",
    "lowering_ms",
    "planner_cold_plan_ms",
]
CORE_HOST_FIELDS = [
    "graph_construct_ms_sum",
    "graph_build_ms_sum",
    "input_h2d_ms_sum",
]
HOST_PREPARE_FORMULA = "disjoint_top_level_v2"
KGE_HOST_PREPARE_FIELDS = [
    "planner_ms",
    "plan_load_ms",
    "lowering_total_ms",
] + CORE_HOST_FIELDS
# Backwards-compatible name only; summation uses KGE_HOST_PREPARE_FIELDS.
KGE_HOST_EXTRA_FIELDS = list(KGE_HOST_PREPARE_FIELDS)
NESTED_HOST_PREPARE_FIELDS = [
    "plan_ms",
    "plan_batches_ms",
    "lowering_ms",
    "lowering_body_ms",
    "descriptor_validate_ms",
    "internal_load_plan_ms",
    "internal_plan_batches_ms",
    "ge_es_import_ms",
    "session_teardown_ms_sum",
    "adapter_e2e_ms",
]
HOST_PREPARE_FORMULA_EXPRESSION = {
    "kge": (
        "planner_ms + plan_load_ms + lowering_total_ms + "
        "graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum"
    ),
    "direct": (
        "graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum"
    ),
}
INTERPRETATION_BOUNDARIES = {
    "strategy_gain": (
        "策略收益来自人工/物理分组（legacy direct 路径同样可得），"
        "不可归因于 KGE 编排。"
    ),
    "decision_regret": (
        "决策遗憾描述 KGE 自动编排与同轮人工 direct 最优的 steady 差异；"
        "缺少显著多轮证据时不得声称 steady 加速；CostModel 为 ACLNN 标定"
        "（借用），reads 为空的建模边界须披露。"
    ),
    "same_strategy_parity": (
        "衡量 lowered 与 direct 同策略执行等价性与 steady 平价；"
        "缺乏显著多轮证据时不得声称加速。"
    ),
    "kge_host_extra": (
        "仅使用 O1a 修正后的可比较 Host 准备窗口，按 disjoint_top_level_v2 "
        "口径相加互不嵌套的顶层顺序窗口：KGE = planner_ms + plan_load_ms + "
        "lowering_total_ms + graph_construct_ms_sum + graph_build_ms_sum + "
        "input_h2d_ms_sum；direct = graph_construct_ms_sum + "
        "graph_build_ms_sum + input_h2d_ms_sum。嵌套子阶段（plan_ms、"
        "plan_batches_ms、lowering_ms、lowering_body_ms、"
        "descriptor_validate_ms、internal_load_plan_ms、"
        "internal_plan_batches_ms、ge_es_import_ms、"
        "session_teardown_ms_sum、adapter_e2e_ms）保留为诊断字段但不进入"
        "求和。lowering_total_ms 包含内部 load/analyze/lower/descriptor "
        "validate，当前实现存在一次防御性重新加载/分析，这是真实当前成本，"
        "后续阶段二可优化。graph_construct_ms_sum 是 GraphBuilder 构图；"
        "graph_build_ms_sum 是 Session + add_graph，包含 GE runtime graph "
        "registration 成本，不是纯 Python/CPU 时间。adapter_e2e_ms 是粗粒度 "
        "sanity window，跨 direct/KGE 路径不能严格直接比较，归因以分段字段"
        "为准。不得与 steady 相加称加速比。"
    ),
    "auto_plan_delta": (
        "量化 CostModel 自动选择与对应手工 KGE 计划在 plan/planner 准备"
        "字段上的差值，不包含策略收益，也不得与 steady 相加称加速比。"
    ),
}
ENV_KEYS = t5.ENV_KEYS


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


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


def _nonneg_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer, got {value!r}"
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer, got {value!r}"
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


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value):
    return _is_number(value) and float(value) == int(value)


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


def parse_choice_list(text, allowed, label, *, preserve_order=True,
                      canonical=None):
    if text is None or str(text).strip() == "":
        raise ValueError(f"{label} must contain at least one value")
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
    if canonical is not None:
        token_set = set(tokens)
        return [item for item in canonical if item in token_set]
    if preserve_order:
        return tokens
    return tokens


def _is_within(path, base):
    try:
        return os.path.commonpath(
            [os.path.realpath(os.path.abspath(path)),
             os.path.realpath(os.path.abspath(base))]
        ) == os.path.realpath(os.path.abspath(base))
    except ValueError:
        return False


def _safe_int_or_none(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return None
    return None


def _safe_number_or_none(value):
    return value if _is_number(value) else None


def _safe_str_or_none(value):
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def build_parser():
    parser = argparse.ArgumentParser(
        description="OF-GE-Orch paired benchmark driver"
    )
    parser.add_argument(
        "--openfold-source", default=DEFAULT_OPENFOLD_SOURCE
    )
    parser.add_argument("--fixture", default=DEFAULT_FIXTURE)
    parser.add_argument("--planner", default=DEFAULT_PLANNER)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--out-json", default=None)
    parser.add_argument(
        "--modules", default=",".join(DEFAULT_MODULES)
    )
    parser.add_argument("--lengths", default=DEFAULT_LENGTHS)
    parser.add_argument("--rounds", type=_positive_int, default=5)
    parser.add_argument("--warmup", type=_nonneg_int, default=2)
    parser.add_argument("--iters", type=_positive_int, default=5)
    parser.add_argument(
        "--cell-timeout-seconds", type=_positive_float, default=1800.0
    )
    parser.add_argument(
        "--differential-threshold", type=_nonneg_float, default=1e-5
    )
    parser.add_argument(
        "--baselines", default=",".join(VARIANTS)
    )
    npz_group = parser.add_mutually_exclusive_group()
    npz_group.add_argument(
        "--enable-npz", dest="enable_npz", action="store_true",
        default=True,
    )
    npz_group.add_argument(
        "--no-npz", dest="enable_npz", action="store_false"
    )
    parser.add_argument("--dry-run", action="store_true")
    lock_group = parser.add_mutually_exclusive_group()
    lock_group.add_argument(
        "--lock", dest="lock", action="store_true", default=True
    )
    lock_group.add_argument(
        "--no-lock", dest="lock", action="store_false"
    )
    parser.add_argument("--require-npu", action="store_true", default=False)
    return parser


def parse_config(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not str(args.planner).strip():
        parser.error("--planner requires a non-empty path")
    if not str(args.fixture).strip():
        parser.error("--fixture requires a non-empty path")
    if args.out_dir is not None and not str(args.out_dir).strip():
        parser.error("--out-dir requires a non-empty path")
    if args.out_json is not None and not str(args.out_json).strip():
        parser.error("--out-json requires a non-empty path")
    try:
        lengths = parse_lengths(args.lengths)
    except ValueError as exc:
        parser.error(f"--lengths: {exc}")
    try:
        modules = parse_choice_list(
            args.modules, DEFAULT_MODULES, "--modules"
        )
        baselines = parse_choice_list(
            args.baselines, VARIANTS, "--baselines",
            canonical=VARIANTS,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if not modules:
        parser.error("--modules requires at least one module")
    if not baselines:
        parser.error("--baselines requires at least one variant")
    now = datetime.datetime.now(datetime.timezone.utc)
    if args.out_dir is not None:
        out_dir = os.path.abspath(str(args.out_dir))
    else:
        out_dir = os.path.join(
            "/tmp", "of-ge-orch-" + now.strftime("%Y%m%dT%H%M%SZ")
        )
    if args.out_json is not None:
        out_json = os.path.abspath(str(args.out_json))
    else:
        out_json = os.path.join(out_dir, "summary.json")
    openfold_source = str(args.openfold_source or "")
    if openfold_source:
        openfold_source = os.path.abspath(openfold_source)
    raw_argv = list(sys.argv if argv is None else argv)
    config = {
        "schema": SCHEMA_VERSION,
        "openfold_source": openfold_source,
        "fixture": os.path.abspath(str(args.fixture)),
        "planner": os.path.abspath(str(args.planner)),
        "out_dir": out_dir,
        "out_json": out_json,
        "out_json_within_out_dir": _is_within(out_json, out_dir),
        "modules": modules,
        "lengths": lengths,
        "lengths_str": ",".join(str(x) for x in lengths),
        "rounds": int(args.rounds),
        "warmup": int(args.warmup),
        "iters": int(args.iters),
        "cell_timeout_seconds": float(args.cell_timeout_seconds),
        "differential_threshold": float(args.differential_threshold),
        "baselines": baselines,
        "enable_npz": bool(args.enable_npz),
        "dry_run": bool(args.dry_run),
        "lock": bool(args.lock),
        "require_npu": bool(args.require_npu),
        "cwd": os.getcwd(),
        "root": str(ROOT),
        "argv": raw_argv,
        "command": shlex.join(raw_argv),
    }
    return config, parser


def _round_order(round_number):
    return "forward" if round_number % 4 in (0, 1) else "reverse"


def _build_cell_command(config, cell_id, module, variant, path, kind,
                        strategy, json_path, npz_dir, plan_path,
                        descriptor_path):
    planned = []
    if variant == AUTO_VARIANT:
        command = [
            sys.executable,
            str(ROOT / SCENARIO_SCRIPT),
            "--module", module,
            "--auto",
            "--planner", str(config["planner"]),
        ]
    elif path == "ge_direct_baseline":
        script_rel, extra = DIRECT_SCRIPTS[module]
        command = [
            sys.executable,
            str(ROOT / script_rel),
            *extra,
            "--manual-strategy", strategy,
        ]
    else:
        command = [
            sys.executable,
            str(ROOT / SCENARIO_SCRIPT),
            "--module", module,
            "--manual-strategy", strategy,
            "--planner", str(config["planner"]),
        ]
    command += [
        "--warmup", str(config["warmup"]),
        "--iters", str(config["iters"]),
        "--openfold-source", str(config["openfold_source"]),
        "--fixture", str(config["fixture"]),
        "--lengths", config["lengths_str"],
        "--out-json", json_path,
    ]
    if config["enable_npz"]:
        command += ["--out-npz", npz_dir]
    if path == "kge_ge_lowered":
        command += [
            "--plan-out", plan_path,
            "--descriptor-out", descriptor_path,
        ]
    return command


def build_cell_plan(config):
    out_dir = config["out_dir"]
    selected_variants = [
        variant for variant in VARIANTS
        if variant in set(config["baselines"])
    ]
    rounds = []
    planned = []
    for round_number in range(1, int(config["rounds"]) + 1):
        order = _round_order(round_number)
        modules = list(config["modules"])
        variants = list(selected_variants)
        if order == "reverse":
            modules = list(reversed(modules))
            variants = list(reversed(variants))
        round_cell_ids = []
        position = 0
        for module in modules:
            for variant in variants:
                position += 1
                path = VARIANT_PATH[variant]
                kind = VARIANT_KIND[variant]
                strategy = VARIANT_STRATEGY[variant]
                cell_id = (
                    f"r{round_number:02d}__o{position:02d}__{module}"
                    f"__{variant}"
                )
                json_path = os.path.join(
                    out_dir, "json", f"{cell_id}.json"
                )
                npz_dir = os.path.join(
                    out_dir, "npz", module, variant,
                    f"r{round_number:02d}",
                )
                if path == "kge_ge_lowered":
                    plan_path = os.path.join(
                        out_dir, "plans",
                        f"{cell_id}.scenario_plan.json",
                    )
                    descriptor_path = os.path.join(
                        out_dir, "descriptors",
                        f"{cell_id}.descriptor.json",
                    )
                else:
                    plan_path = None
                    descriptor_path = None
                ledger_path = os.path.join(
                    out_dir, "ledgers", f"{cell_id}.ledger.json"
                )
                stdout_log = os.path.join(
                    out_dir, "logs", f"{cell_id}.stdout.log"
                )
                stderr_log = os.path.join(
                    out_dir, "logs", f"{cell_id}.stderr.log"
                )
                command = _build_cell_command(
                    config, cell_id, module, variant, path, kind,
                    strategy, json_path, npz_dir, plan_path,
                    descriptor_path,
                )
                if path == "kge_ge_lowered":
                    adapter_py = str(ROOT / SCENARIO_SCRIPT)
                else:
                    script_rel, _extra = DIRECT_SCRIPTS[module]
                    adapter_py = str(ROOT / script_rel)
                entry = {
                    "cell_id": cell_id,
                    "round": round_number,
                    "order_position": position,
                    "module": module,
                    "variant": variant,
                    "path": path,
                    "strategy": strategy,
                    "kind": kind,
                    "expected_strategy": (
                        None if kind == "auto" else strategy
                    ),
                    "adapter_py": adapter_py,
                    "cmd": command,
                    "cmd_shell": shlex.join(command),
                    "cwd": str(ROOT),
                    "json_path": json_path,
                    "npz_dir": npz_dir,
                    "npz_enabled": bool(config["enable_npz"]),
                    "plan_path": plan_path,
                    "descriptor_path": descriptor_path,
                    "ledger_path": ledger_path,
                    "stdout_log": stdout_log,
                    "stderr_log": stderr_log,
                }
                planned.append(entry)
                round_cell_ids.append(cell_id)
        rounds.append({
            "round": round_number,
            "order": order,
            "cells": round_cell_ids,
        })
    return planned, rounds


def validate_planned_cells(planned, config):
    errors = []
    out_dir = os.path.abspath(config["out_dir"])
    ids = set()
    seen = {
        "json_path": set(),
        "npz_dir": set(),
        "stdout_log": set(),
        "stderr_log": set(),
        "ledger_path": set(),
        "plan_path": set(),
        "descriptor_path": set(),
    }
    for cell in planned:
        cid = cell.get("cell_id")
        if not cid:
            errors.append("planned cell missing cell_id")
            continue
        if cid in ids:
            errors.append(f"duplicate cell_id {cid!r}")
        ids.add(cid)
        for field, paths in seen.items():
            value = cell.get(field)
            if value is None:
                continue
            absolute = os.path.abspath(value)
            if absolute in paths:
                errors.append(f"{cid}: duplicate {field} {absolute!r}")
            paths.add(absolute)
            if not _is_within(absolute, out_dir) or absolute == out_dir:
                errors.append(
                    f"{cid}: {field} {absolute!r} outside out_dir {out_dir!r}"
                )
        cmd = cell.get("cmd") or []
        if not cmd:
            errors.append(f"{cid}: empty command")
            continue
        if "--out-json" not in cmd:
            errors.append(f"{cid}: command missing --out-json")
        if cell.get("npz_enabled") and "--out-npz" not in cmd:
            errors.append(f"{cid}: command missing --out-npz")
        if cell.get("path") == "kge_ge_lowered":
            for flag in ("--plan-out", "--descriptor-out", "--planner"):
                if flag not in cmd:
                    errors.append(f"{cid}: KGE command missing {flag}")
            if "--manual-strategy" not in cmd and "--auto" not in cmd:
                errors.append(f"{cid}: KGE command missing strategy flag")
        else:
            if "--manual-strategy" not in cmd:
                errors.append(f"{cid}: direct command missing --manual-strategy")
            if "--auto" in cmd:
                errors.append(f"{cid}: direct command must not pass --auto")
        if cell.get("kind") == "auto" and "--auto" not in cmd:
            errors.append(f"{cid}: auto cell missing --auto")
        if cell.get("kind") == "manual" and "--auto" in cmd:
            errors.append(f"{cid}: manual cell must not pass --auto")
        for flag in ("--warmup", "--iters", "--openfold-source", "--fixture",
                     "--lengths", "--out-json"):
            if flag not in cmd:
                errors.append(f"{cid}: command missing {flag}")
            else:
                value = cmd[cmd.index(flag) + 1]
                expected = {
                    "--warmup": str(config["warmup"]),
                    "--iters": str(config["iters"]),
                    "--openfold-source": str(config["openfold_source"]),
                    "--fixture": str(config["fixture"]),
                    "--lengths": config["lengths_str"],
                    "--out-json": cell["json_path"],
                }[flag]
                if value != expected:
                    errors.append(
                        f"{cid}: {flag} value {value!r} != {expected!r}"
                    )
    return errors


def validate_out_dir_safety(config, *, strict_existing=True):
    errors = []
    out_dir = os.path.abspath(config["out_dir"])
    out_real = os.path.realpath(out_dir)
    t5_real = os.path.realpath(T5_ROOT)
    root_real = os.path.realpath(str(ROOT))
    if _is_within(out_real, t5_real) or out_real == t5_real:
        errors.append(
            f"out_dir {out_dir!r} is equal to or inside protected T5 evidence "
            f"root {T5_ROOT!r}; refusing"
        )
    if _is_within(out_real, root_real) or out_real == root_real:
        errors.append(
            f"out_dir {out_dir!r} is inside the source repository "
            f"{str(ROOT)!r}; refusing"
        )
    out_json = os.path.abspath(config["out_json"])
    out_json_real = os.path.realpath(out_json)
    if _is_within(out_json_real, t5_real) or out_json_real == t5_real:
        errors.append(
            f"out_json {out_json!r} is equal to or inside protected T5 "
            f"evidence root {T5_ROOT!r}; refusing"
        )
    if _is_within(out_json_real, root_real) or out_json_real == root_real:
        errors.append(
            f"out_json {out_json!r} is inside the source repository; refusing"
        )
    if os.path.exists(out_dir):
        if not os.path.isdir(out_dir):
            errors.append(f"out_dir {out_dir!r} exists and is not a directory")
        else:
            entries = sorted(os.listdir(out_dir))
            allowed = False
            if not entries:
                allowed = True
            elif entries == ["orch.lock"]:
                lock_path = os.path.join(out_dir, "orch.lock")
                if os.path.isfile(lock_path) and os.path.getsize(lock_path) == 0:
                    allowed = True
            if not allowed and not strict_existing:
                # Dry-run may re-use a previous dry-run output directory
                # (so the acceptance command is idempotent) but must never
                # overwrite a real evidence directory.
                dry_names = {
                    "summary.json", "summary.md", "planned_commands.json",
                    "orch.lock",
                }
                if (
                    set(entries) <= dry_names
                    and all(
                        os.path.isfile(os.path.join(out_dir, name))
                        for name in entries
                    )
                ):
                    if "summary.json" in entries:
                        try:
                            with open(
                                os.path.join(out_dir, "summary.json"),
                                "r", encoding="utf-8",
                            ) as fh:
                                previous = json.load(fh)
                            if isinstance(previous, dict) and (
                                previous.get("dry_run") is True
                            ):
                                allowed = True
                        except Exception:  # noqa: BLE001
                            allowed = False
                    else:
                        allowed = True
            if not allowed:
                errors.append(
                    f"out_dir {out_dir!r} is not empty (contains "
                    f"{entries[:10]}); refusing to overwrite existing evidence"
                )
    if os.path.exists(out_json) and os.path.isdir(out_json):
        errors.append(f"out_json {out_json!r} is a directory")
    if _is_within(out_json, out_dir) and out_json != out_dir:
        evidence_dirs = {
            "json", "logs", "npz", "plans", "descriptors", "ledgers",
        }
        rel = os.path.relpath(out_json, out_dir)
        first = rel.split(os.sep)[0]
        if first in evidence_dirs:
            errors.append(
                f"out_json {out_json!r} must not live inside evidence "
                f"subdirectory {first!r}"
            )
    return errors


def _python_version_ok():
    return sys.version_info[:2] == (3, 12)


def _python_version_string():
    return "{}.{}.{}".format(*sys.version_info[:3])


def _detect_cann_toolkit():
    for key in ("ASCEND_TOOLKIT_HOME", "CANN_HOME", "CANN"):
        value = os.environ.get(key)
        if value and str(value).strip():
            return str(value).strip(), key
    for candidate in sorted(
        glob.glob("/home/developer/Ascend/cann-*")
    ):
        if os.path.isdir(candidate):
            return candidate, "glob:/home/developer/Ascend/cann-*"
    return "", None


def _needs_planner(config):
    return any(
        str(variant).startswith("kge_ge_")
        for variant in (config.get("baselines") or VARIANTS)
    )


def collect_resource_preflight(config):
    """Assess host resources without creating evidence directories.

    Dry-run is strictly read-only (no subprocess probing); it never returns
    hard errors, only warnings. Real runs treat missing required planner,
    fixture, openfold-source and (with --require-npu) CANN/NPU resources as
    exit-2 errors before any evidence directory or lock is created.
    """
    dry_run = bool(config.get("dry_run"))
    warnings = []
    errors = []

    def add_warning(entry, code, message):
        full = f"{code}: {message}"
        entry["warning"] = full
        if full not in warnings:
            warnings.append(full)
        return full

    needs_planner = _needs_planner(config)
    planner = str(config.get("planner") or "")
    planner_exists = bool(planner) and os.path.isfile(planner)
    planner_executable = planner_exists and os.access(planner, os.X_OK)
    planner_ok = (not needs_planner) or (
        planner_exists and planner_executable
    )
    planner_entry = {
        "required": bool(needs_planner),
        "path": planner,
        "exists": bool(planner_exists),
        "executable": bool(planner_executable),
        "ok": bool(planner_ok),
        "warning": None,
    }
    if not planner_ok:
        if not planner_exists:
            msg = add_warning(
                planner_entry, "missing_planner",
                f"planner binary not found for KGE baselines: {planner}",
            )
        else:
            msg = add_warning(
                planner_entry, "planner_not_executable",
                f"planner binary is not executable: {planner}",
            )
        if not dry_run:
            errors.append(msg)

    fixture = str(config.get("fixture") or "")
    fixture_exists = bool(fixture) and os.path.isfile(fixture)
    fixture_entry = {
        "required": True,
        "path": fixture,
        "exists": bool(fixture_exists),
        "ok": bool(fixture_exists),
        "warning": None,
    }
    if not fixture_exists:
        msg = add_warning(
            fixture_entry, "missing_fixture",
            f"fixture file not found: {fixture}",
        )
        if not dry_run:
            errors.append(msg)

    openfold_source = str(config.get("openfold_source") or "")
    source_required = bool(openfold_source)
    source_exists = (
        bool(openfold_source) and os.path.isdir(openfold_source)
    )
    source_ok = (not source_required) or source_exists
    source_entry = {
        "required": bool(source_required),
        "path": openfold_source,
        "exists": bool(source_exists),
        "ok": bool(source_ok),
        "warning": None,
    }
    if source_required and not source_exists:
        msg = add_warning(
            source_entry, "missing_openfold_source",
            f"openfold-source directory not found: {openfold_source}",
        )
        if not dry_run:
            errors.append(msg)

    cann_required = bool(config.get("require_npu"))
    cann_path, cann_source = _detect_cann_toolkit()
    cann_exists = bool(cann_path) and os.path.isdir(cann_path)
    set_env_path = (
        os.path.join(cann_path, "set_env.sh") if cann_path else ""
    )
    set_env_exists = bool(set_env_path) and os.path.isfile(set_env_path)
    cann_ok = cann_exists
    cann_entry = {
        "required": bool(cann_required),
        "path": cann_path,
        "exists": bool(cann_exists),
        "source": cann_source,
        "set_env_path": set_env_path or None,
        "set_env_exists": bool(set_env_exists),
        "ok": bool(cann_ok),
        "warning": None,
    }
    if not cann_ok:
        msg = add_warning(
            cann_entry, "missing_cann",
            "CANN toolkit not detected (source set_env.sh or set "
            "ASCEND_TOOLKIT_HOME)",
        )
        if not dry_run and cann_required:
            errors.append(msg)
    elif not set_env_exists:
        msg = add_warning(
            cann_entry, "cann_set_env_missing",
            f"set_env.sh not found under CANN path {cann_path}",
        )
        if not dry_run and cann_required:
            errors.append(msg)

    devices = sorted(glob.glob("/dev/davinci[0-9]*"))
    npu_smi_which = shutil.which("npu-smi")
    npu_required = bool(config.get("require_npu"))
    npu_entry = {
        "required": bool(npu_required),
        "path": npu_smi_which or "npu-smi",
        "exists": bool(npu_smi_which),
        "devices": devices,
        "ok": True,
        "warning": None,
    }
    if dry_run:
        npu_available = bool(devices) and bool(npu_smi_which)
        npu_entry["ok"] = bool(
            npu_available if npu_required else True
        )
        if npu_required and not npu_available:
            msg = add_warning(
                npu_entry, "missing_npu",
                "npu-smi or /dev/davinci* device node not found "
                "(--require-npu set; dry-run does not execute probes)",
            )
            npu_entry["ok"] = False
    else:
        if npu_required:
            npu_probe_ok = True
            if not devices:
                msg = add_warning(
                    npu_entry, "missing_npu",
                    "no NPU device nodes /dev/davinci[0-9]* found "
                    "(--require-npu set)",
                )
                errors.append(msg)
                npu_probe_ok = False
            if not npu_smi_which:
                msg = add_warning(
                    npu_entry, "missing_npu_smi",
                    "npu-smi binary not found (--require-npu set)",
                )
                errors.append(msg)
                npu_probe_ok = False
            else:
                npu = t5._collect_npu_smi()
                npu_entry["rc"] = npu.get("rc")
                npu_entry["probe_error"] = npu.get("error")
                if npu.get("error"):
                    msg = add_warning(
                        npu_entry, "npu_smi_error",
                        f"--require-npu: npu-smi info failed: "
                        f"{npu['error']}",
                    )
                    errors.append(msg)
                    npu_probe_ok = False
                elif npu.get("rc") != 0:
                    msg = add_warning(
                        npu_entry, "npu_smi_failed",
                        f"--require-npu: npu-smi info rc={npu.get('rc')!r}",
                    )
                    errors.append(msg)
                    npu_probe_ok = False
                elif "No running processes found" not in (
                    npu.get("stdout") or ""
                ):
                    msg = add_warning(
                        npu_entry, "npu_not_clean",
                        "--require-npu: npu-smi did not report "
                        "'No running processes found'; clean device first",
                    )
                    errors.append(msg)
                    npu_probe_ok = False
            npu_entry["ok"] = bool(devices) and bool(
                npu_smi_which
            ) and bool(npu_probe_ok)
        else:
            npu_available = bool(devices) and bool(npu_smi_which)
            npu_entry["ok"] = bool(npu_available)
            if not npu_available:
                add_warning(
                    npu_entry, "npu_unavailable",
                    "npu-smi or /dev/davinci* device node not found "
                    "(--require-npu not set; continuing)",
                )

    return {
        "dry_run": dry_run,
        "planner": planner_entry,
        "fixture": fixture_entry,
        "openfold_source": source_entry,
        "cann": cann_entry,
        "npu": npu_entry,
        "python_version": _python_version_string(),
        "python_version_ok": _python_version_ok(),
        "warnings": warnings,
        "errors": errors,
    }


def preflight_resources(config):
    return list(collect_resource_preflight(config).get("errors") or [])


def acquire_out_dir_lock(out_dir):
    import fcntl
    path = os.path.join(out_dir, "orch.lock")
    try:
        fh = open(path, "a+", encoding="utf-8")
    except OSError as exc:
        return None, f"failed to open lock file {path}: {exc}"
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        try:
            fh.close()
        except OSError:
            pass
        return None, f"failed to acquire lock {path}: {exc}"
    return fh, None


def release_out_dir_lock(fh):
    if fh is None:
        return
    import fcntl
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        try:
            fh.close()
        except OSError:
            pass


def _read_git_commit_pure():
    git_path = os.path.join(str(ROOT), ".git")
    git_dir = None
    try:
        if os.path.isdir(git_path):
            git_dir = git_path
        elif os.path.isfile(git_path):
            with open(git_path, "r", encoding="utf-8") as fh:
                line = fh.readline().strip()
            if line.startswith("gitdir:"):
                target = line.split(":", 1)[1].strip()
                if not os.path.isabs(target):
                    target = os.path.join(str(ROOT), target)
                git_dir = os.path.abspath(target)
    except OSError:
        return "unknown"
    if not git_dir:
        return "unknown"
    try:
        commondir = None
        common_file = os.path.join(git_dir, "commondir")
        if os.path.isfile(common_file):
            with open(common_file, "r", encoding="utf-8") as fh:
                raw = fh.read().strip()
            commondir = (
                raw if os.path.isabs(raw)
                else os.path.abspath(os.path.join(git_dir, raw))
            )
        head_file = os.path.join(git_dir, "HEAD")
        with open(head_file, "r", encoding="utf-8") as fh:
            head = fh.read().strip()
        if not head.startswith("ref:"):
            return head or "unknown"
        ref = head.split(":", 1)[1].strip()
        candidates = [git_dir]
        if commondir:
            candidates.append(commondir)
        for base in candidates:
            ref_file = os.path.join(base, *ref.split("/"))
            if os.path.isfile(ref_file):
                with open(ref_file, "r", encoding="utf-8") as fh:
                    sha = fh.read().strip()
                if sha:
                    return sha
        for base in candidates:
            packed = os.path.join(base, "packed-refs")
            if not os.path.isfile(packed):
                continue
            with open(packed, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith(("^", "#")):
                        continue
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref:
                        return parts[0]
    except OSError:
        return "unknown"
    return "unknown"


def get_git_state(allow_subprocess=True):
    commit = "unknown"
    dirty = None
    dirty_files = []
    if allow_subprocess:
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                commit = proc.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0:
                dirty_files = [
                    line for line in proc.stdout.splitlines() if line.strip()
                ]
                dirty = bool(dirty_files)
        except Exception:  # noqa: BLE001
            pass
    if commit == "unknown":
        commit = _read_git_commit_pure()
    return commit, dirty, dirty_files


def collect_run_environment(config):
    environment = t5.collect_environment(config)
    environment["python_version_ok"] = _python_version_ok()
    environment["python_version_expected"] = "3.12.x"
    return environment


def collect_dry_run_environment(config):
    return {
        "generated_at_utc": utc_now(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "python_version_ok": _python_version_ok(),
        "python_version_expected": "3.12.x",
        "argv": list(config.get("argv") or []),
        "command": config.get("command", ""),
        "cwd": os.getcwd(),
        "root": str(ROOT),
        "env_vars": {key: os.environ.get(key) for key in ENV_KEYS},
        "dev_davinci": sorted(glob.glob("/dev/davinci[0-9]*")),
        "npu_smi": {
            "skipped": True,
            "reason": "dry_run: no subprocess executed",
        },
        "optional_imports": {
            "skipped": True,
            "reason": "dry_run: no import probes executed",
        },
        "note": "dry_run: subprocess/import probes skipped",
    }


def _render_environment_txt(environment):
    text = t5.render_environment_txt(environment)
    first_newline = text.find("\n")
    if first_newline >= 0:
        text = (
            "OF-GE-Orch benchmark environment"
            + text[first_newline:]
        )
    return text


def write_json_atomic(path, payload):
    absolute = os.path.abspath(path)
    parent = os.path.dirname(absolute)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".tmp_", suffix=".json", dir=parent or "."
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, absolute)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return absolute


def write_text_atomic(path, text):
    absolute = os.path.abspath(path)
    parent = os.path.dirname(absolute)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".tmp_", suffix=".txt", dir=parent or "."
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, absolute)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return absolute


def write_environment_files(out_dir, environment):
    os.makedirs(out_dir, exist_ok=True)
    write_json_atomic(
        os.path.join(out_dir, "environment.json"), environment
    )
    write_text_atomic(
        os.path.join(out_dir, "environment.txt"),
        _render_environment_txt(environment),
    )


def write_planned_commands(out_dir, planned, config, generated_at_utc=None):
    generated_at_utc = generated_at_utc or utc_now()
    payload = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": generated_at_utc,
        "cwd": str(ROOT),
        "config": config,
        "commands": planned,
    }
    path = os.path.join(out_dir, "planned_commands.json")
    write_json_atomic(path, payload)
    return path


def _clean_number(value):
    return value if _is_number(value) else None


def extract_metrics(data, target_strategy, wall_ms=None):
    data = data if isinstance(data, dict) else {}
    results = data.get("results")
    res = (
        results.get(target_strategy)
        if isinstance(results, dict) and target_strategy is not None
        else None
    )
    res = res if isinstance(res, dict) else {}
    plan = data.get("plan")
    plan = plan if isinstance(plan, dict) else {}
    lowering = data.get("lowering")
    lowering = lowering if isinstance(lowering, dict) else {}
    planner = data.get("planner")
    planner = planner if isinstance(planner, dict) else {}
    details = res.get("group_details")
    graph_nodes_by_group = None
    graph_nodes_sum = None
    graph_node_types = None
    if isinstance(details, list):
        nodes = []
        all_numeric = bool(details)
        type_totals = {}
        for detail in details:
            if not isinstance(detail, dict):
                all_numeric = False
                nodes.append(None)
                continue
            node_count = detail.get("ge_nodes")
            nodes.append(node_count if _is_number(node_count) else None)
            if not _is_number(node_count):
                all_numeric = False
            node_types = detail.get("node_types")
            if isinstance(node_types, dict):
                for key, value in node_types.items():
                    if _is_number(value):
                        type_totals[key] = (
                            type_totals.get(key, 0) + int(value)
                        )
        graph_nodes_by_group = nodes
        if all_numeric:
            graph_nodes_sum = sum(int(n) for n in nodes)
        if type_totals:
            graph_node_types = type_totals
    adapter_e2e = res.get("adapter_e2e_ms")
    if not _is_number(adapter_e2e):
        adapter_e2e = data.get("adapter_e2e_ms")
    validation_ok = res.get("validation_ok")
    if validation_ok is None:
        validation_ok = data.get("validation_ok")
    metrics = {
        "groups": _safe_int_or_none(res.get("groups")),
        "steady_median_ms_sum": _clean_number(
            res.get("steady_median_ms_sum")
        ),
        "steady_min_ms_sum": _clean_number(res.get("steady_min_ms_sum")),
        "cold_ms_sum": _clean_number(res.get("cold_ms_sum")),
        "e2e_ms_sum": _clean_number(res.get("e2e_ms_sum")),
        "max_abs_err": _clean_number(res.get("max_abs_err")),
        "validation_ok": _safe_int_or_none(validation_ok),
        "top_validation_ok": _safe_int_or_none(data.get("validation_ok")),
        "wall_ms": _clean_number(wall_ms),
        "cell_json_wall_ms": _clean_number(
            data.get("wall_ms") if "wall_ms" in data else None
        ),
        "plan_plus_steady_ms": _clean_number(
            data.get("plan_plus_steady_ms")
        ),
        "planner_ms": _clean_number(plan.get("planner_ms")),
        "plan_ms": _clean_number(plan.get("plan_ms")),
        "plan_load_ms": _clean_number(plan.get("plan_load_ms")),
        "plan_l2_reverify_ms": _clean_number(plan.get("l2_reverify_ms")),
        "plan_batches_ms": _clean_number(lowering.get("plan_batches_ms")),
        "internal_plan_batches_ms": _clean_number(
            lowering.get("internal_plan_batches_ms")
        ),
        "internal_load_plan_ms": _clean_number(
            lowering.get("internal_load_plan_ms")
        ),
        "lowering_ms": _clean_number(lowering.get("ms")),
        "lowering_body_ms": _clean_number(lowering.get("lowering_ms")),
        "lowering_total_ms": _clean_number(lowering.get("total_ms")),
        "descriptor_validate_ms": _clean_number(
            lowering.get("descriptor_validate_ms")
        ),
        "ge_es_import_ms": _clean_number(data.get("ge_es_import_ms")),
        "graph_construct_ms_sum": _clean_number(
            res.get("graph_construct_ms_sum")
        ),
        "graph_build_ms_sum": _clean_number(res.get("graph_build_ms_sum")),
        "session_teardown_ms_sum": _clean_number(
            res.get("session_teardown_ms_sum")
        ),
        "input_h2d_ms_sum": _clean_number(res.get("input_h2d_ms_sum")),
        "d2h_ms_sum": _clean_number(res.get("d2h_ms_sum")),
        "validation_ms_sum": _clean_number(res.get("validation_ms_sum")),
        "npz_write_ms_sum": _clean_number(res.get("npz_write_ms_sum")),
        "npz_index_write_ms": _clean_number(res.get("npz_index_write_ms")),
        "host_submit_ms_median_sum": _clean_number(
            res.get("host_submit_ms_median_sum")
        ),
        "sync_wait_ms_median_sum": _clean_number(
            res.get("sync_wait_ms_median_sum")
        ),
        "adapter_e2e_ms": _clean_number(adapter_e2e),
        "padding_elements": _safe_int_or_none(res.get("padding_elements")),
        "valid_elements": _safe_int_or_none(res.get("valid_elements")),
        "padding_ratio": _clean_number(res.get("padding_ratio")),
        "graph_nodes_sum": graph_nodes_sum,
        "graph_nodes_by_group": graph_nodes_by_group,
        "graph_node_types": graph_node_types,
        "plan_content_fingerprint": _safe_str_or_none(
            plan.get("content_fingerprint")
        ),
        "plan_legacy_fingerprint": _safe_str_or_none(
            plan.get("legacy_fingerprint")
        ),
        "plan_verified": _safe_int_or_none(plan.get("verified")),
        "plan_progressive_plan_verified": _safe_int_or_none(
            plan.get("progressive_plan_verified")
        ),
        "auto_selected_strategy": _safe_str_or_none(
            data.get("auto_selected_strategy")
        ),
        "planner_cold_plan_ms": _clean_number(
            planner.get("cold_plan_ms")
        ),
        "planner_select_ms": _clean_number(planner.get("select_ms")),
        "planner_estimated_ms": _clean_number(planner.get("estimated_ms")),
        "planner_forced": _safe_int_or_none(planner.get("forced")),
        "planner_estimated_by_strategy": (
            copy.deepcopy(planner.get("estimated_by_strategy"))
            if isinstance(planner.get("estimated_by_strategy"), dict)
            else None
        ),
        "planner_build_ms_by_strategy": (
            copy.deepcopy(planner.get("build_ms_by_strategy"))
            if isinstance(planner.get("build_ms_by_strategy"), dict)
            else None
        ),
        "planner_verify_ms_by_strategy": (
            copy.deepcopy(planner.get("verify_ms_by_strategy"))
            if isinstance(planner.get("verify_ms_by_strategy"), dict)
            else None
        ),
        "mode": _safe_str_or_none(data.get("mode")),
    }
    return metrics


def _validate_result_block(data, target_strategy, errors):
    results = data.get("results")
    if not isinstance(results, dict) or not results:
        errors.append("results missing or empty")
        return
    if set(results.keys()) != {target_strategy}:
        errors.append(
            f"results keys {sorted(results.keys())} != {[target_strategy]}"
        )
    result = results.get(target_strategy)
    if not isinstance(result, dict):
        errors.append(f"results[{target_strategy!r}] missing/not object")
        return
    if result.get("validation_ok") != 1:
        errors.append(f"results[{target_strategy!r}].validation_ok != 1")
    groups = result.get("groups")
    if not _is_int(groups) or int(groups) <= 0:
        errors.append(
            f"results[{target_strategy!r}].groups invalid: {groups!r}"
        )
    details = result.get("group_details")
    if not isinstance(details, list) or not details:
        errors.append(
            f"results[{target_strategy!r}].group_details missing/empty"
        )
        return
    if _is_int(groups) and int(groups) != len(details):
        errors.append(
            f"results[{target_strategy!r}].groups {groups} != "
            f"len(group_details) {len(details)}"
        )
    for idx, detail in enumerate(details):
        if not isinstance(detail, dict):
            errors.append(f"group_details[{idx}] is not an object")
        elif detail.get("validation_ok") != 1:
            errors.append(f"group_details[{idx}].validation_ok != 1")


def _validate_plan_identity(plan, errors, *, manual, expected_strategy=None):
    if not isinstance(plan, dict):
        errors.append("plan is null/not an object")
        return
    if manual and plan.get("source") != "planner":
        errors.append(
            f"plan.source != 'planner' (actual {plan.get('source')!r})"
        )
    if plan.get("progressive_plan_verified") != 1:
        errors.append(
            "plan.progressive_plan_verified != 1 "
            f"(actual {plan.get('progressive_plan_verified')!r})"
        )
    content_fp = plan.get("content_fingerprint")
    if not isinstance(content_fp, str) or not content_fp:
        errors.append("plan.content_fingerprint missing/empty")
    if "legacy_fingerprint" not in plan or plan.get("legacy_fingerprint") is None:
        errors.append("plan.legacy_fingerprint missing")
    gate = plan.get("gate")
    if not isinstance(gate, dict):
        errors.append("plan.gate missing/not object")
        return
    for key in ("schema_ok", "fingerprint_ok", "structure_ok"):
        if gate.get(key) != 1:
            errors.append(
                f"plan.gate.{key} != 1 (actual {gate.get(key)!r})"
            )
    if manual and gate.get("c_reverify") != "n/a":
        errors.append(
            "plan.gate.c_reverify != 'n/a' "
            f"(actual {gate.get('c_reverify')!r})"
        )
    if expected_strategy is not None:
        if plan.get("strategy") not in (None, expected_strategy):
            # plan block in the adapter does not carry the display strategy
            # in every version; only reject an explicit mismatch.
            errors.append(
                "plan.strategy mismatch: "
                f"{plan.get('strategy')!r} != {expected_strategy!r}"
            )


def validate_direct_label(data, variant, expected_strategy):
    errors = []
    if not isinstance(data, dict):
        return ["result JSON is not an object"]
    checks = (
        ("backend", "ge"),
        ("path", "ge_direct_baseline"),
        ("kge_bound", 0),
        ("progressive_plan_verified", 0),
        ("mode", "manual_strategy"),
        ("manual_strategy", expected_strategy),
    )
    for key, expected in checks:
        if data.get(key) != expected:
            errors.append(
                f"{key} != {expected!r} (actual {data.get(key)!r})"
            )
    if data.get("mode") == "direct":
        errors.append(
            "mode='direct' is the legacy three-strategy scan, not the "
            f"requested single variant {variant!r}"
        )
    if "auto_selected_strategy" not in data or (
        data.get("auto_selected_strategy") is not None
    ):
        errors.append(
            "auto_selected_strategy must be present and null for direct "
            f"(actual {data.get('auto_selected_strategy')!r})"
        )
    if data.get("plan") is not None or data.get("lowering") is not None:
        errors.append("direct cell must have plan=null and lowering=null")
    if data.get("build_only") not in (None, 0):
        errors.append(f"build_only={data.get('build_only')!r}")
    if data.get("validation_ok") != 1:
        errors.append(
            f"validation_ok != 1 (actual {data.get('validation_ok')!r})"
        )
    _validate_result_block(data, expected_strategy, errors)
    return errors


def validate_kge_manual_label(data, variant, expected_strategy):
    errors = []
    if not isinstance(data, dict):
        return ["result JSON is not an object"]
    checks = (
        ("backend", "ge"),
        ("path", "kge_ge_lowered"),
        ("kge_bound", 1),
        ("progressive_plan_verified", 1),
        ("mode", "manual_strategy"),
        ("manual_strategy", expected_strategy),
    )
    for key, expected in checks:
        if data.get(key) != expected:
            errors.append(
                f"{key} != {expected!r} (actual {data.get(key)!r})"
            )
    if "auto_selected_strategy" not in data or (
        data.get("auto_selected_strategy") is not None
    ):
        errors.append(
            "auto_selected_strategy must be present and null for manual KGE "
            f"(actual {data.get('auto_selected_strategy')!r})"
        )
    if data.get("build_only") not in (None, 0):
        errors.append(f"build_only={data.get('build_only')!r}")
    if data.get("validation_ok") != 1:
        errors.append(
            f"validation_ok != 1 (actual {data.get('validation_ok')!r})"
        )
    _validate_plan_identity(
        data.get("plan"), errors, manual=True,
        expected_strategy=None,
    )
    planner = data.get("planner")
    if not isinstance(planner, dict) or planner.get("verified") != 1:
        errors.append(
            "planner verified != 1 "
            f"(actual {(planner or {}).get('verified')!r})"
        )
    lowering = data.get("lowering")
    if not isinstance(lowering, dict):
        errors.append("lowering is null/not an object")
    else:
        if lowering.get("strategy_inferred") != expected_strategy:
            errors.append(
                "lowering.strategy_inferred != strategy "
                f"(actual {lowering.get('strategy_inferred')!r})"
            )
        if not _is_number(lowering.get("ms")):
            errors.append(
                f"lowering.ms is not numeric: {lowering.get('ms')!r}"
            )
    _validate_result_block(data, expected_strategy, errors)
    return errors


def validate_kge_auto_label(data, variant):
    errors = []
    if not isinstance(data, dict):
        return ["result JSON is not an object"]
    checks = (
        ("backend", "ge"),
        ("path", "kge_ge_lowered"),
        ("kge_bound", 1),
        ("progressive_plan_verified", 1),
    )
    for key, expected in checks:
        if data.get(key) != expected:
            errors.append(
                f"{key} != {expected!r} (actual {data.get(key)!r})"
            )
    mode = data.get("mode")
    auto_marker = data.get("auto")
    if mode not in ("auto", None) and auto_marker is not True:
        errors.append(
            f"auto marker invalid: mode={mode!r} auto={auto_marker!r}"
        )
    if mode != "auto" and auto_marker is not True:
        errors.append(
            "mode != 'auto' and auto marker is not true "
            f"(actual mode={mode!r} auto={auto_marker!r})"
        )
    if mode in ("direct", "manual_strategy", "plan_json"):
        errors.append(f"mode={mode!r} rejected for auto variant")
    if "manual_strategy" not in data or data.get("manual_strategy") is not None:
        errors.append(
            "manual_strategy must be present and null for auto "
            f"(actual {data.get('manual_strategy')!r})"
        )
    selected = data.get("auto_selected_strategy")
    if selected not in MANUAL_STRATEGIES:
        errors.append(
            f"auto_selected_strategy invalid: {selected!r}"
        )
    if data.get("build_only") not in (None, 0):
        errors.append(f"build_only={data.get('build_only')!r}")
    if data.get("validation_ok") != 1:
        errors.append(
            f"validation_ok != 1 (actual {data.get('validation_ok')!r})"
        )
    _validate_plan_identity(
        data.get("plan"), errors, manual=False,
    )
    planner = data.get("planner")
    if not isinstance(planner, dict):
        errors.append("planner missing/not object")
    else:
        if selected in MANUAL_STRATEGIES and (
            planner.get("mapped_strategy") != selected
        ):
            errors.append(
                "planner.mapped_strategy != auto_selected_strategy "
                f"(actual {planner.get('mapped_strategy')!r})"
            )
        if planner.get("verified") != 1:
            errors.append(
                f"planner.verified != 1 (actual {planner.get('verified')!r})"
            )
    lowering = data.get("lowering")
    if not isinstance(lowering, dict):
        errors.append("lowering is null/not an object")
    else:
        if selected in MANUAL_STRATEGIES and (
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
    if selected in MANUAL_STRATEGIES:
        _validate_result_block(data, selected, errors)
    return errors


def validate_label_gate(planned, data):
    variant = planned.get("variant")
    if variant not in VARIANTS:
        return [f"unknown variant: {variant!r}"]
    path = planned.get("path")
    if path != VARIANT_PATH[variant]:
        return [
            f"planned path {path!r} does not match variant {variant!r}"
        ]
    if variant in DIRECT_VARIANTS:
        return validate_direct_label(
            data, variant, VARIANT_STRATEGY[variant]
        )
    if variant in KGE_MANUAL_VARIANTS:
        return validate_kge_manual_label(
            data, variant, VARIANT_STRATEGY[variant]
        )
    if variant == AUTO_VARIANT:
        return validate_kge_auto_label(data, variant)
    return [f"unsupported variant: {variant!r}"]


def target_strategy_for_cell(planned, data):
    if planned.get("kind") == "auto":
        if isinstance(data, dict):
            selected = data.get("auto_selected_strategy")
            if selected in MANUAL_STRATEGIES:
                return selected
        return None
    return planned.get("expected_strategy")


def verify_ledger_document(ledger, side):
    errors = list(orch_ledger.verify_ledger(ledger, side=side))
    if not isinstance(ledger, dict):
        return errors or ["LG1: ledger must be an object"]
    if side == "legacy":
        if ledger.get("ledger_source") != "observational_legacy_ge":
            errors.append(
                "LG1: legacy ledger_source must be 'observational_legacy_ge'"
            )
        if ledger.get("path") != "ge_direct_baseline":
            errors.append("LG1: legacy path must be 'ge_direct_baseline'")
        if ledger.get("progressive_plan_verified") != 0:
            errors.append("LG6: legacy progressive_plan_verified must be 0")
        if ledger.get("plan_identity") is not None:
            errors.append("LG6: legacy plan_identity must be null")
        if ledger.get("lowering_map") is not None:
            errors.append("LG6: legacy lowering_map must be null")
        refs = ledger.get("source_refs")
        if not isinstance(refs, list) or not refs:
            errors.append("LG6: legacy source_refs missing/empty")
    else:
        if ledger.get("ledger_source") != "kge_scenario_plan":
            errors.append("LG1: KGE ledger_source must be 'kge_scenario_plan'")
        if ledger.get("path") != "kge_ge_lowered":
            errors.append("LG1: KGE path must be 'kge_ge_lowered'")
        if ledger.get("progressive_plan_verified") != 1:
            errors.append("LG2: KGE progressive_plan_verified must be 1")
        identity = ledger.get("plan_identity")
        if not isinstance(identity, dict) or identity.get("verified") != 1:
            errors.append("LG2: KGE plan_identity.verified must be 1")
        if ledger.get("lowering_map") is None:
            errors.append("LG4: KGE lowering_map missing")
    # Deduplicate while keeping order.
    deduped = []
    seen = set()
    for error in errors:
        if error not in seen:
            seen.add(error)
            deduped.append(error)
    return deduped


def _load_json_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def evaluate_ledger_gate(planned, config, cell_data, *,
                         cell_json_path=None, environment=None,
                         git_commit="unknown", out_dir=None):
    result = {
        "ok": False,
        "errors": [],
        "ledger": None,
        "ledger_summary": None,
        "ledger_path": planned.get("ledger_path"),
        "ledger_source": (
            "kge_scenario_plan"
            if planned.get("path") == "kge_ge_lowered"
            else "observational_legacy_ge"
        ),
    }
    errors = result["errors"]
    out_dir = out_dir or config["out_dir"]
    if not isinstance(cell_data, dict):
        errors.append("LG: cell result JSON unavailable for ledger gate")
        return result
    cell_doc = copy.deepcopy(cell_data)
    cell_doc["cell_id"] = planned.get("cell_id") or cell_doc.get("cell_id")
    cell_doc.setdefault("fixture_path", config.get("fixture"))
    cell_doc["summary_json"] = "summary.json"
    variant = planned.get("variant")
    if planned.get("path") == "kge_ge_lowered":
        plan_path = planned.get("plan_path")
        descriptor_path = planned.get("descriptor_path")
        missing = []
        if not plan_path or not os.path.isfile(plan_path):
            missing.append(f"plan file missing: {plan_path}")
        if not descriptor_path or not os.path.isfile(descriptor_path):
            missing.append(f"descriptor file missing: {descriptor_path}")
        if missing:
            errors.extend(
                f"LG2: KGE cell requires persisted plan/descriptor; {m}"
                for m in missing
            )
            return result
        try:
            plan_doc = _load_json_file(plan_path)
            descriptor_doc = _load_json_file(descriptor_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(
                "LG2: failed reading persisted plan/descriptor: "
                f"{type(exc).__name__}: {exc}"
            )
            return result
        plan_fp = None
        if isinstance(plan_doc.get("fingerprints"), dict):
            plan_fp = plan_doc["fingerprints"].get("content")
        plan_fp = _safe_str_or_none(plan_fp)
        cell_plan = cell_doc.get("plan")
        cell_plan = cell_plan if isinstance(cell_plan, dict) else {}
        planner = cell_doc.get("planner")
        planner = planner if isinstance(planner, dict) else {}
        lp = cell_plan.get("legacy_fingerprint")
        fp_checks = {
            "plan JSON content_fingerprint": plan_fp,
            "cell plan.content_fingerprint": _safe_str_or_none(
                cell_plan.get("content_fingerprint")
            ),
            "cell planner.content_fingerprint": _safe_str_or_none(
                planner.get("content_fingerprint")
            ),
            "descriptor content_fingerprint": _safe_str_or_none(
                descriptor_doc.get("content_fingerprint")
            ),
        }
        if not plan_fp:
            errors.append("LG2: plan JSON content_fingerprint missing")
        for label, value in fp_checks.items():
            if not value:
                errors.append(f"LG2: {label} missing/empty")
            elif plan_fp and value != plan_fp:
                errors.append(
                    f"LG2: fingerprint mismatch: plan JSON={plan_fp!r} != "
                    f"{label}={value!r}"
                )
        if lp is None:
            errors.append("LG2: cell plan.legacy_fingerprint missing")
        expected_strategy = (
            selected_auto_strategy(cell_doc)
            if planned.get("kind") == "auto"
            else planned.get("expected_strategy")
        )
        if expected_strategy in MANUAL_STRATEGIES:
            lowering = cell_doc.get("lowering")
            lowering = lowering if isinstance(lowering, dict) else {}
            if lowering.get("strategy_inferred") != expected_strategy:
                errors.append(
                    "LG2: lowering.strategy_inferred != expected strategy "
                    f"({lowering.get('strategy_inferred')!r} != "
                    f"{expected_strategy!r})"
                )
        if errors:
            return result
        npz_entries = None
        if planned.get("npz_enabled"):
            index_path = os.path.join(planned["npz_dir"], "index.json")
            if os.path.isfile(index_path):
                try:
                    npz_entries = _load_json_file(index_path)
                except Exception:  # noqa: BLE001
                    npz_entries = None
        try:
            ledger = orch_ledger.build_kge_ledger(
                cell=cell_doc,
                plan=plan_doc,
                descriptor=descriptor_doc,
                npz_index=npz_entries,
                evidence_root=out_dir,
                git_commit=git_commit,
                environment=environment,
                plan_json_path=plan_path,
                descriptor_path=descriptor_path,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(
                f"LG: failed to build KGE ledger: "
                f"{type(exc).__name__}: {exc}"
            )
            return result
        ledger_path = planned.get("ledger_path") or os.path.join(
            out_dir, "ledgers", f"{planned.get('cell_id')}.ledger.json"
        )
        try:
            orch_ledger.write_ledger(ledger_path, ledger)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"LG: failed to write ledger: {exc}")
            return result
        reloaded = _load_json_file(ledger_path)
        errors.extend(verify_ledger_document(reloaded, "kge"))
        summary = orch_ledger.summarize_ledger(reloaded)
        result["ledger"] = reloaded
        result["ledger_summary"] = summary
        result["ledger_path"] = ledger_path
        result["ledger_sha256"] = summary.get("ledger_sha256")
        result["ledger_file_sha256"] = _sha256_file(ledger_path)
        result["counts"] = {
            key: summary.get(key) for key in (
                "modules", "primitive_relations", "semantic_groups",
                "execution_groups", "members", "padding_elements",
                "graph_nodes",
            )
        }
        result["fingerprints"] = {
            "plan_content_fingerprint": plan_fp,
            "cell_content_fingerprint": _safe_str_or_none(
                cell_plan.get("content_fingerprint")
            ),
            "descriptor_content_fingerprint": _safe_str_or_none(
                descriptor_doc.get("content_fingerprint")
            ),
        }
        result["ok"] = not errors
        return result
    # Legacy observational ledger path.
    errors.extend(_legacy_cell_identity_errors(cell_doc))
    adapter_py_path = planned.get("adapter_py")
    if not adapter_py_path:
        errors.append("LG6: legacy cell missing adapter_py_path")
        return result
    npz_entries = None
    if planned.get("npz_enabled"):
        index_path = os.path.join(planned["npz_dir"], "index.json")
        if os.path.isfile(index_path):
            try:
                npz_entries = _load_json_file(index_path)
            except Exception:  # noqa: BLE001
                npz_entries = None
    try:
        ledger = orch_ledger.build_legacy_ledger(
            cell=cell_doc,
            npz_index=npz_entries,
            adapter_py_path=adapter_py_path,
            evidence_root=out_dir,
            git_commit=git_commit,
            environment=environment,
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(
            f"LG6: failed to build legacy ledger: "
            f"{type(exc).__name__}: {exc}"
        )
        return result
    ledger_path = planned.get("ledger_path") or os.path.join(
        out_dir, "ledgers", f"{planned.get('cell_id')}.ledger.json"
    )
    try:
        orch_ledger.write_ledger(ledger_path, ledger)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"LG6: failed to write ledger: {exc}")
        return result
    reloaded = _load_json_file(ledger_path)
    errors.extend(verify_ledger_document(reloaded, "legacy"))
    summary = orch_ledger.summarize_ledger(reloaded)
    result["ledger"] = reloaded
    result["ledger_summary"] = summary
    result["ledger_path"] = ledger_path
    result["ledger_sha256"] = summary.get("ledger_sha256")
    result["ledger_file_sha256"] = _sha256_file(ledger_path)
    result["counts"] = {
        key: summary.get(key) for key in (
            "modules", "primitive_relations", "semantic_groups",
            "execution_groups", "members", "padding_elements",
            "graph_nodes",
        )
    }
    result["plan_identity_is_null"] = reloaded.get("plan_identity") is None
    result["progressive_plan_verified"] = reloaded.get(
        "progressive_plan_verified"
    )
    result["ok"] = not errors
    return result


def _legacy_cell_identity_errors(cell_doc):
    errors = []
    if cell_doc.get("path") != "ge_direct_baseline":
        errors.append(
            "LG6: legacy cell path != 'ge_direct_baseline' "
            f"(actual {cell_doc.get('path')!r})"
        )
    if cell_doc.get("progressive_plan_verified") != 0:
        errors.append(
            "LG6: legacy cell progressive_plan_verified != 0 (forged/"
            f"unexpected: {cell_doc.get('progressive_plan_verified')!r})"
        )
    if cell_doc.get("plan") is not None:
        errors.append("LG6: legacy cell plan must be null")
    if cell_doc.get("plan_identity") is not None:
        errors.append("LG6: legacy cell must not carry plan_identity")
    return errors


def selected_auto_strategy(data):
    if isinstance(data, dict):
        selected = data.get("auto_selected_strategy")
        if selected in MANUAL_STRATEGIES:
            return selected
    return None


def _sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_cell_subprocess(cmd, stdout_log, stderr_log, timeout_seconds,
                        cwd=None, grace_seconds=5.0):
    os.makedirs(os.path.dirname(os.path.abspath(stdout_log)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(stderr_log)), exist_ok=True)
    started_at = utc_now()
    t0 = time.perf_counter()
    rc = None
    timed_out = False
    execution_error = None
    proc = None
    try:
        with open(stdout_log, "w", encoding="utf-8") as so, open(
            stderr_log, "w", encoding="utf-8"
        ) as se:
            proc = subprocess.Popen(
                cmd, cwd=cwd, stdout=so, stderr=se,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=float(timeout_seconds))
            except subprocess.TimeoutExpired:
                timed_out = True
                execution_error = f"timeout after {timeout_seconds}s"
                pgid = proc.pid
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    proc.wait(timeout=grace_seconds)
                except subprocess.TimeoutExpired:
                    pass
                # Ensure any surviving process-group children are killed.
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                if proc.poll() is None:
                    try:
                        rc = proc.wait(timeout=grace_seconds)
                    except subprocess.TimeoutExpired:
                        rc = None
                else:
                    rc = proc.returncode
    except Exception as exc:  # noqa: BLE001
        execution_error = f"{type(exc).__name__}: {exc}"
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=grace_seconds)
            except Exception:  # noqa: BLE001
                pass
        if proc is not None:
            rc = proc.returncode
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ended_at = utc_now()
    return {
        "rc": rc,
        "timed_out": timed_out,
        "execution_error": execution_error,
        "wall_ms": wall_ms,
        "started_at_utc": started_at,
        "ended_at_utc": ended_at,
    }


def _cleanup_cell_outputs(planned, out_dir):
    out_abs = os.path.abspath(out_dir)
    for key in ("json_path", "stdout_log", "stderr_log", "plan_path",
                "descriptor_path", "ledger_path"):
        value = planned.get(key)
        if not value:
            continue
        path = os.path.abspath(value)
        if not _is_within(path, out_abs) or path == out_abs:
            raise RuntimeError(
                f"refusing to clean path outside out_dir: {path}"
            )
        if os.path.isfile(path):
            os.remove(path)
    npz_dir = planned.get("npz_dir")
    if npz_dir:
        npz_abs = os.path.abspath(npz_dir)
        npz_root = os.path.join(out_abs, "npz")
        if not _is_within(npz_abs, npz_root) or npz_abs in (
            out_abs, npz_root
        ):
            raise RuntimeError(
                f"refusing to clean non-cell npz path: {npz_abs}"
            )
        if os.path.isdir(npz_abs):
            shutil.rmtree(npz_abs)


def run_planned_cell(planned, config, *, environment=None,
                     git_commit="unknown"):
    out_dir = config["out_dir"]
    for sub in ("json", "logs", "npz", "plans", "descriptors", "ledgers"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    _cleanup_cell_outputs(planned, out_dir)
    exec_result = run_cell_subprocess(
        planned["cmd"],
        planned["stdout_log"],
        planned["stderr_log"],
        config["cell_timeout_seconds"],
        cwd=str(ROOT),
    )
    data, meta = t5.load_result_payload(
        planned["json_path"], planned["stdout_log"]
    )
    rc = exec_result["rc"]
    timed_out = exec_result["timed_out"]
    execution_error = exec_result["execution_error"]
    label_errors = []
    if isinstance(data, dict):
        label_errors = validate_label_gate(planned, data)
    else:
        label_errors = ["result JSON unavailable"]
    target_strategy = target_strategy_for_cell(planned, data)
    metrics = extract_metrics(
        data, target_strategy, wall_ms=exec_result["wall_ms"]
    )
    ledger_gate = {
        "ok": False,
        "errors": ["ledger gate skipped: result JSON unavailable"],
        "ledger": None,
    }
    if isinstance(data, dict):
        ledger_gate = evaluate_ledger_gate(
            planned, config, data,
            cell_json_path=planned["json_path"],
            environment=environment,
            git_commit=git_commit,
            out_dir=out_dir,
        )
    errors = []
    if rc != 0:
        errors.append(f"rc={rc!r}")
    if timed_out:
        errors.append("timed_out=true")
    if execution_error:
        errors.append(f"execution_error: {execution_error}")
    if meta.get("json_error"):
        errors.append(meta["json_error"])
    if data is None:
        errors.append("result JSON unavailable")
    errors.extend(f"label_gate: {err}" for err in label_errors)
    errors.extend(f"ledger_gate: {err}" for err in ledger_gate["errors"])
    if timed_out:
        status = "timeout"
    elif rc != 0 or data is None:
        status = "failed"
    elif label_errors:
        status = "label_gate_failed"
    elif not ledger_gate.get("ok"):
        status = "ledger_gate_failed"
    elif meta.get("json_error"):
        status = "failed"
    else:
        status = "ok"
    record = {
        "cell_id": planned["cell_id"],
        "round": planned["round"],
        "order_position": planned["order_position"],
        "module": planned["module"],
        "variant": planned["variant"],
        "path": planned["path"],
        "strategy": planned["strategy"],
        "kind": planned["kind"],
        "expected_strategy": planned.get("expected_strategy"),
        "target_strategy": target_strategy,
        "cmd": planned["cmd"],
        "cmd_shell": planned.get("cmd_shell", shlex.join(planned["cmd"])),
        "json_path": planned["json_path"],
        "npz_dir": planned["npz_dir"],
        "plan_path": planned.get("plan_path"),
        "descriptor_path": planned.get("descriptor_path"),
        "ledger_path": planned.get("ledger_path"),
        "stdout_log": planned["stdout_log"],
        "stderr_log": planned["stderr_log"],
        "started_at_utc": exec_result["started_at_utc"],
        "ended_at_utc": exec_result["ended_at_utc"],
        "wall_ms": exec_result["wall_ms"],
        "rc": rc,
        "timed_out": bool(timed_out),
        "execution_error": execution_error,
        "json_exists": bool(meta.get("json_exists")),
        "stdout_json_fallback": bool(meta.get("stdout_json_fallback")),
        "json_error": meta.get("json_error"),
        "data_available": isinstance(data, dict),
        "label_gate": {
            "ok": not label_errors,
            "errors": label_errors,
        },
        "ledger_gate": {
            "ok": bool(ledger_gate.get("ok")),
            "errors": list(ledger_gate.get("errors") or []),
            "ledger_path": ledger_gate.get("ledger_path"),
            "ledger_source": ledger_gate.get("ledger_source"),
            "ledger_sha256": ledger_gate.get("ledger_sha256"),
            "ledger_file_sha256": ledger_gate.get("ledger_file_sha256"),
            "counts": ledger_gate.get("counts"),
        },
        "metrics": metrics,
        "errors": errors,
        "ok": status == "ok",
        "status": status,
    }
    return record, data, ledger_gate


def _percentile_nearest_rank(ordered, percentile):
    if not ordered:
        return None
    index = int(math.ceil(float(percentile) * len(ordered))) - 1
    index = max(0, min(len(ordered) - 1, index))
    return ordered[index]


def compute_stats(values):
    numeric = [float(v) for v in values if _is_number(v)]
    if not numeric:
        return {
            "n": 0, "median": None, "min": None, "max": None,
            "p95": None,
        }
    ordered = sorted(numeric)
    n = len(ordered)
    median = (
        ordered[n // 2] if n % 2
        else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
    )
    return {
        "n": n,
        "median": median,
        "min": ordered[0],
        "max": ordered[-1],
        "p95": _percentile_nearest_rank(ordered, 0.95),
    }


def make_stats_block(values, rounds, *, formula, module, units,
                     interpretation_boundary, metric=None,
                     sample_type="round_medians", n_samples=None,
                     extras=None):
    stats = compute_stats(values)
    n_valid = stats["n"]
    if n_samples is None:
        n_samples = n_valid
    missing_rounds = [
        round_number
        for round_number, value in zip(rounds, values)
        if value is None
    ]
    block = {
        "formula": formula,
        "module": module,
        "units": units,
        "round_values": list(values),
        "rounds": list(rounds),
        "median": stats["median"],
        "min": stats["min"],
        "max": stats["max"],
        "p95": stats["p95"],
        "n": n_valid,
        "n_samples": int(n_samples),
        "sample_type": sample_type,
        "low_confidence": bool(n_valid < 5 or int(n_samples) < 20),
        "missing_rounds": missing_rounds,
        "missing": len(missing_rounds),
        "interpretation_boundary": interpretation_boundary,
    }
    if metric is not None:
        block["metric"] = metric
    if extras:
        block.update(extras)
    return block


def host_prepare_ms(metrics, is_kge):
    metrics = metrics if isinstance(metrics, dict) else {}
    fields = (
        list(KGE_HOST_PREPARE_FIELDS) if is_kge
        else list(CORE_HOST_FIELDS)
    )
    missing = [key for key in fields if not _is_number(metrics.get(key))]
    components = {
        key: (float(metrics[key]) if _is_number(metrics.get(key)) else None)
        for key in fields
    }
    ignored_nested_fields = [
        key for key in NESTED_HOST_PREPARE_FIELDS
        if _is_number(metrics.get(key)) and key not in fields
    ]
    details = {
        "formula": HOST_PREPARE_FORMULA,
        "formula_expression": HOST_PREPARE_FORMULA_EXPRESSION[
            "kge" if is_kge else "direct"
        ],
        "components": components,
        "ignored_nested_fields": ignored_nested_fields,
        "missing": missing,
    }
    if missing:
        return None, details
    return float(sum(components[key] for key in fields)), details


def _cell_missing_reason(cell, metric):
    if cell is None:
        return "variant_not_planned"
    status = cell.get("status")
    if status == "timeout":
        return "timeout"
    if not cell.get("data_available", True) and not cell.get("ok", False):
        return "cell_failed"
    variant = cell.get("variant")
    if metric in KGE_ONLY_METRICS and variant in DIRECT_VARIANTS:
        return "not_applicable_direct_path"
    if metric == "auto_selected_strategy" and cell.get("kind") != "auto":
        return "not_applicable_manual_path"
    if cell.get("status") not in (None, "ok") and not cell.get("ok", True):
        return "cell_failed"
    return "field_absent"


def _round_numbers_from_config(config, cells):
    rounds = config.get("rounds")
    if isinstance(rounds, (list, tuple)):
        return [int(r) for r in rounds]
    if _is_int(rounds) and int(rounds) > 0:
        return list(range(1, int(rounds) + 1))
    found = sorted({
        int(cell.get("round")) for cell in cells
        if cell.get("round") is not None
    })
    return found


def _make_pair_entry(pair_name, series, module, strategy, metric, block,
                     ratio_definition=None, baseline_variant=None,
                     comparison_variant=None, extra=None):
    entry = {
        "pair": pair_name,
        "series": series,
        "module": module,
        "strategy": strategy,
        "metric": metric,
        "formula": block.get("formula"),
        "units": block.get("units"),
        "ratios_by_round": (
            list(block.get("round_values") or [])
            if block.get("units") == "ratio" else None
        ),
        "values_by_round": list(block.get("round_values") or []),
        "round_values": list(block.get("round_values") or []),
        "rounds": list(block.get("rounds") or []),
        "median": block.get("median"),
        "min": block.get("min"),
        "max": block.get("max"),
        "p95": block.get("p95"),
        "n": block.get("n"),
        "n_samples": block.get("n_samples"),
        "sample_type": block.get("sample_type"),
        "low_confidence": block.get("low_confidence"),
        "missing": block.get("missing"),
        "missing_rounds": list(block.get("missing_rounds") or []),
        "interpretation_boundary": block.get("interpretation_boundary"),
    }
    if ratio_definition is not None:
        entry["ratio_definition"] = ratio_definition
    if baseline_variant is not None:
        entry["baseline_variant"] = baseline_variant
    if comparison_variant is not None:
        entry["comparison_variant"] = comparison_variant
    for key, value in block.items():
        if key in ("round_values", "rounds", "median", "min", "max",
                   "p95", "n", "n_samples", "sample_type",
                   "low_confidence", "missing", "missing_rounds",
                   "interpretation_boundary", "formula", "module",
                   "units", "metric"):
            continue
        entry[key] = value
    if extra:
        entry.update(extra)
    return entry


def _add_pair_gap(gaps, *, pair_name, series, module, strategy, metric,
                  missing_rounds, missing_cells, missing_reasons,
                  planned_variants):
    if not missing_rounds:
        return
    cells_affected = []
    for cell_id in missing_cells:
        if cell_id and cell_id not in cells_affected:
            cells_affected.append(cell_id)
    reasons_by_round = {}
    for round_number, reason in missing_reasons:
        reasons_by_round.setdefault(reason, [])
        if round_number not in reasons_by_round[reason]:
            reasons_by_round[reason].append(round_number)
    reason_keys = list(reasons_by_round.keys())
    gap = {
        "metric": series,
        "scope": "pairs",
        "pair": pair_name,
        "module": module,
        "strategy": strategy,
        "metric_base": metric,
        "cells_affected": cells_affected,
        "n_cells": len(cells_affected),
        "rounds_affected": list(missing_rounds),
        "reason": reason_keys[0] if len(reason_keys) == 1 else "mixed",
        "reasons": reasons_by_round,
    }
    if pair_name in ("decision_regret", "auto_plan_delta"):
        gap["attribution_key"] = pair_name if pair_name == "decision_regret" else (
            f"{pair_name}:{metric}"
        )
    gaps.append(gap)


def build_pairs_and_attribution(config, cell_records):
    """Compute paired statistics and three-layer attribution from cell metrics."""
    pairs = []
    gaps = []
    warnings = []
    attribution = {
        "strategy_gain": {},
        "decision_regret_ms": {},
        "same_strategy_parity": {},
        "kge_host_extra_ms": {},
        "auto_plan_delta_ms": {},
    }
    modules = list(config.get("modules") or [])
    if not modules:
        modules = sorted({
            cell.get("module") for cell in cell_records
            if cell.get("module") is not None
        })
    rounds = _round_numbers_from_config(config, cell_records)
    baselines = config.get("baselines") or VARIANTS
    planned_variants = set(baselines)
    by_key = {}
    for cell in cell_records:
        key = (
            cell.get("module"), cell.get("variant"), cell.get("round")
        )
        by_key[key] = cell

    def metric_of(module, variant, round_number, metric):
        cell = by_key.get((module, variant, round_number))
        if cell is None:
            return None, None
        metrics = cell.get("metrics")
        if not isinstance(metrics, dict):
            return None, cell
        return metrics.get(metric), cell

    def add_series(pair_name, series, module, strategy, metric,
                   values, formula, units, boundary,
                   ratio_definition=None, baseline_variant=None,
                   comparison_variant=None, extras=None,
                   missing_meta=None):
        block = make_stats_block(
            values, rounds, formula=formula, module=module, units=units,
            interpretation_boundary=boundary, metric=metric,
            extras=extras,
        )
        entry = _make_pair_entry(
            pair_name, series, module, strategy, metric, block,
            ratio_definition=ratio_definition,
            baseline_variant=baseline_variant,
            comparison_variant=comparison_variant,
            extra=extras,
        )
        pairs.append(entry)
        missing_rounds = block["missing_rounds"]
        missing_cells = []
        missing_reasons = []
        if missing_meta:
            for round_number in missing_rounds:
                for info in missing_meta.get(round_number, []):
                    if info.get("cell_id"):
                        missing_cells.append(info["cell_id"])
                    missing_reasons.append(
                        (round_number, info.get("reason", "field_absent"))
                    )
        if missing_rounds and not missing_reasons:
            missing_reasons = [
                (round_number, "field_absent")
                for round_number in missing_rounds
            ]
        _add_pair_gap(
            gaps, pair_name=pair_name, series=series, module=module,
            strategy=strategy, metric=metric, missing_rounds=missing_rounds,
            missing_cells=missing_cells, missing_reasons=missing_reasons,
            planned_variants=planned_variants,
        )
        return entry, block

    for module in modules:
        # 1) same_strategy_parity: direct manual vs KGE manual.
        for strategy in MANUAL_STRATEGIES:
            direct_variant = DIRECT_VARIANT_FOR_STRATEGY[strategy]
            kge_variant = KGE_MANUAL_VARIANT_FOR_STRATEGY[strategy]
            if direct_variant not in planned_variants or (
                kge_variant not in planned_variants
            ):
                continue
            series = f"same_strategy_parity:{strategy}"
            values = []
            details = []
            missing_meta = {}
            for round_number in rounds:
                base_value, base_cell = metric_of(
                    module, direct_variant, round_number,
                    "steady_median_ms_sum",
                )
                comp_value, comp_cell = metric_of(
                    module, kge_variant, round_number,
                    "steady_median_ms_sum",
                )
                ratio = None
                delta_pct = None
                if _is_number(base_value) and _is_number(comp_value):
                    if float(comp_value) != 0.0:
                        ratio = float(base_value) / float(comp_value)
                    delta_pct = (
                        (float(comp_value) - float(base_value))
                        / float(base_value) * 100.0
                        if float(base_value) != 0.0 else None
                    )
                else:
                    reasons = []
                    for variant, cell, value in (
                        (direct_variant, base_cell, base_value),
                        (kge_variant, comp_cell, comp_value),
                    ):
                        if not _is_number(value):
                            reason = _cell_missing_reason(
                                cell, "steady_median_ms_sum"
                            )
                            reasons.append({
                                "cell_id": (cell or {}).get("cell_id"),
                                "reason": reason,
                                "variant": variant,
                            })
                    if len(reasons) == 1 and _is_number(comp_value) and (
                        float(comp_value) == 0.0
                    ):
                        reasons.append({
                            "cell_id": (comp_cell or {}).get("cell_id"),
                            "reason": "zero_denominator",
                            "variant": kge_variant,
                        })
                    missing_meta[round_number] = reasons
                values.append(ratio)
                details.append({
                    "round": round_number,
                    "baseline_value": base_value,
                    "comparison_value": comp_value,
                    "ratio": ratio,
                    "delta_pct": delta_pct,
                    "baseline_cell_id": (base_cell or {}).get("cell_id"),
                    "comparison_cell_id": (comp_cell or {}).get("cell_id"),
                })
            formula = (
                f"steady_median_ms_sum({direct_variant}) / "
                f"steady_median_ms_sum({kge_variant})"
            )
            entry, block = add_series(
                "same_strategy_parity", series, module, strategy,
                "steady_median_ms_sum", values, formula, "ratio",
                INTERPRETATION_BOUNDARIES["same_strategy_parity"],
                ratio_definition="baseline / comparison",
                baseline_variant=direct_variant,
                comparison_variant=kge_variant,
                extras={"round_details": details},
                missing_meta=missing_meta,
            )
            attribution["same_strategy_parity"][
                f"{module}::{strategy}"
            ] = copy.deepcopy(block)

        # 2) strategy_gain: direct naive individual vs direct manual strategy.
        naive_variant = "ge_naive_individual"
        for strategy in ("grouped_by_length", "padded_batch"):
            direct_variant = DIRECT_VARIANT_FOR_STRATEGY[strategy]
            if naive_variant not in planned_variants or (
                direct_variant not in planned_variants
            ):
                continue
            series = f"strategy_gain:{strategy}"
            values = []
            details = []
            missing_meta = {}
            for round_number in rounds:
                base_value, base_cell = metric_of(
                    module, naive_variant, round_number,
                    "steady_median_ms_sum",
                )
                comp_value, comp_cell = metric_of(
                    module, direct_variant, round_number,
                    "steady_median_ms_sum",
                )
                ratio = None
                delta_pct = None
                if _is_number(base_value) and _is_number(comp_value):
                    if float(comp_value) != 0.0:
                        ratio = float(base_value) / float(comp_value)
                    delta_pct = (
                        (float(comp_value) - float(base_value))
                        / float(base_value) * 100.0
                        if float(base_value) != 0.0 else None
                    )
                else:
                    reasons = []
                    for variant, cell, value in (
                        (naive_variant, base_cell, base_value),
                        (direct_variant, comp_cell, comp_value),
                    ):
                        if not _is_number(value):
                            reasons.append({
                                "cell_id": (cell or {}).get("cell_id"),
                                "reason": _cell_missing_reason(
                                    cell, "steady_median_ms_sum"
                                ),
                                "variant": variant,
                            })
                    if len(reasons) == 1 and _is_number(comp_value) and (
                        float(comp_value) == 0.0
                    ):
                        reasons.append({
                            "cell_id": (comp_cell or {}).get("cell_id"),
                            "reason": "zero_denominator",
                            "variant": direct_variant,
                        })
                    missing_meta[round_number] = reasons
                values.append(ratio)
                details.append({
                    "round": round_number,
                    "baseline_value": base_value,
                    "comparison_value": comp_value,
                    "ratio": ratio,
                    "delta_pct": delta_pct,
                    "baseline_cell_id": (base_cell or {}).get("cell_id"),
                    "comparison_cell_id": (comp_cell or {}).get("cell_id"),
                })
            formula = (
                f"steady_median_ms_sum({naive_variant}) / "
                f"steady_median_ms_sum({direct_variant})"
            )
            entry, block = add_series(
                "strategy_gain", series, module, strategy,
                "steady_median_ms_sum", values, formula, "ratio",
                INTERPRETATION_BOUNDARIES["strategy_gain"],
                ratio_definition="baseline / comparison",
                baseline_variant=naive_variant,
                comparison_variant=direct_variant,
                extras={"round_details": details},
                missing_meta=missing_meta,
            )
            attribution["strategy_gain"][
                f"{module}::{strategy}"
            ] = copy.deepcopy(block)

        # 3) decision_regret: auto vs best direct manual in the same round.
        if AUTO_VARIANT in planned_variants:
            values = []
            details = []
            missing_meta = {}
            selected_by_round = []
            best_by_round = []
            compared_by_round = []
            for round_number in rounds:
                auto_value, auto_cell = metric_of(
                    module, AUTO_VARIANT, round_number,
                    "steady_median_ms_sum",
                )
                direct_candidates = []
                for strategy in MANUAL_STRATEGIES:
                    direct_variant = DIRECT_VARIANT_FOR_STRATEGY[strategy]
                    value, cell = metric_of(
                        module, direct_variant, round_number,
                        "steady_median_ms_sum",
                    )
                    if _is_number(value):
                        direct_candidates.append(
                            (float(value), strategy, direct_variant, cell)
                        )
                selected = None
                if auto_cell is not None:
                    metrics = auto_cell.get("metrics") or {}
                    selected = metrics.get("auto_selected_strategy")
                    if selected is None:
                        selected = auto_cell.get("target_strategy")
                selected_by_round.append(selected)
                best_strategy = None
                best_variant = None
                best_value = None
                compared = [item[1] for item in direct_candidates]
                compared_by_round.append(compared)
                if direct_candidates:
                    # Deterministic tie-break: canonical MANUAL_STRATEGIES
                    # order via min on (value, order_index).
                    order = {
                        name: idx
                        for idx, name in enumerate(MANUAL_STRATEGIES)
                    }
                    direct_candidates.sort(
                        key=lambda item: (item[0], order[item[1]])
                    )
                    best_value, best_strategy, best_variant, _best_cell = (
                        direct_candidates[0]
                    )
                    if len(compared) < len(MANUAL_STRATEGIES):
                        warnings.append(
                            "decision_regret subset: module="
                            f"{module} round={round_number} compared only "
                            f"{compared} of {MANUAL_STRATEGIES}"
                        )
                best_by_round.append(best_strategy)
                regret = None
                if _is_number(auto_value) and best_value is not None:
                    regret = float(auto_value) - float(best_value)
                else:
                    reasons = []
                    if not _is_number(auto_value):
                        reasons.append({
                            "cell_id": (auto_cell or {}).get("cell_id"),
                            "reason": _cell_missing_reason(
                                auto_cell, "steady_median_ms_sum"
                            ),
                            "variant": AUTO_VARIANT,
                        })
                    if best_value is None:
                        for strategy in MANUAL_STRATEGIES:
                            direct_variant = DIRECT_VARIANT_FOR_STRATEGY[
                                strategy
                            ]
                            value, cell = metric_of(
                                module, direct_variant, round_number,
                                "steady_median_ms_sum",
                            )
                            if not _is_number(value):
                                reasons.append({
                                    "cell_id": (cell or {}).get("cell_id"),
                                    "reason": _cell_missing_reason(
                                        cell, "steady_median_ms_sum"
                                    ),
                                    "variant": direct_variant,
                                })
                    missing_meta[round_number] = reasons
                values.append(regret)
                details.append({
                    "round": round_number,
                    "regret_ms": regret,
                    "auto_steady_ms": auto_value,
                    "best_steady_ms": best_value,
                    "best_strategy": best_strategy,
                    "best_variant": best_variant,
                    "selected_strategy": selected,
                    "compared_strategies": compared,
                    "auto_cell_id": (auto_cell or {}).get("cell_id"),
                })
            formula = (
                "steady_median_ms_sum(kge_ge_auto) - "
                "min_s steady_median_ms_sum(ge_direct_manual_s)"
            )
            series = "decision_regret"
            entry, block = add_series(
                "decision_regret", series, module, "auto",
                "steady_median_ms_sum", values, formula, "ms",
                INTERPRETATION_BOUNDARIES["decision_regret"],
                baseline_variant="ge_direct_manual_min",
                comparison_variant=AUTO_VARIANT,
                extras={
                    "round_details": details,
                    "regret_ms_by_round": list(values),
                    "selected_by_round": selected_by_round,
                    "best_strategy_by_round": best_by_round,
                    "compared_strategies_by_round": compared_by_round,
                },
                missing_meta=missing_meta,
            )
            attribution["decision_regret_ms"][module] = copy.deepcopy(block)

        # 4) kge_host_extra: KGE manual vs direct manual host prep.
        for strategy in MANUAL_STRATEGIES:
            direct_variant = DIRECT_VARIANT_FOR_STRATEGY[strategy]
            kge_variant = KGE_MANUAL_VARIANT_FOR_STRATEGY[strategy]
            if direct_variant not in planned_variants or (
                kge_variant not in planned_variants
            ):
                continue
            series = f"kge_host_extra:{strategy}"
            values = []
            details = []
            missing_meta = {}
            for round_number in rounds:
                direct_cell = by_key.get(
                    (module, direct_variant, round_number)
                )
                kge_cell = by_key.get((module, kge_variant, round_number))
                direct_hp, direct_meta = host_prepare_ms(
                    (direct_cell or {}).get("metrics") or {}, is_kge=False
                )
                kge_hp, kge_meta = host_prepare_ms(
                    (kge_cell or {}).get("metrics") or {}, is_kge=True
                )
                extra = None
                if _is_number(direct_hp) and _is_number(kge_hp):
                    extra = float(kge_hp) - float(direct_hp)
                else:
                    reasons = []
                    if direct_hp is None:
                        for key in direct_meta["missing"]:
                            reasons.append({
                                "cell_id": (direct_cell or {}).get("cell_id"),
                                "reason": _cell_missing_reason(
                                    direct_cell, key
                                ),
                                "variant": direct_variant,
                                "field": key,
                            })
                    if kge_hp is None:
                        for key in kge_meta["missing"]:
                            reasons.append({
                                "cell_id": (kge_cell or {}).get("cell_id"),
                                "reason": _cell_missing_reason(
                                    kge_cell, key
                                ),
                                "variant": kge_variant,
                                "field": key,
                            })
                    if not reasons:
                        reasons = [{
                            "cell_id": (kge_cell or {}).get("cell_id")
                            or (direct_cell or {}).get("cell_id"),
                            "reason": "missing_side",
                        }]
                    missing_meta[round_number] = reasons
                values.append(extra)
                details.append({
                    "round": round_number,
                    "host_prepare_ms_direct": direct_hp,
                    "host_prepare_ms_kge": kge_hp,
                    "kge_host_extra_ms": extra,
                    "formula": HOST_PREPARE_FORMULA,
                    "formula_expression": {
                        "direct": direct_meta["formula_expression"],
                        "kge": kge_meta["formula_expression"],
                    },
                    "direct_formula": direct_meta["formula"],
                    "kge_formula": kge_meta["formula"],
                    "direct_components": direct_meta["components"],
                    "kge_components": kge_meta["components"],
                    "direct_ignored_nested_fields": (
                        direct_meta["ignored_nested_fields"]
                    ),
                    "kge_ignored_nested_fields": (
                        kge_meta["ignored_nested_fields"]
                    ),
                    "ignored_nested_fields": sorted(
                        set(direct_meta["ignored_nested_fields"])
                        | set(kge_meta["ignored_nested_fields"])
                    ),
                    "direct_missing": direct_meta["missing"],
                    "kge_missing": kge_meta["missing"],
                    "direct_details": direct_meta,
                    "kge_details": kge_meta,
                    "direct_cell_id": (direct_cell or {}).get("cell_id"),
                    "kge_cell_id": (kge_cell or {}).get("cell_id"),
                })
            formula = (
                f"host_prepare_ms({kge_variant}) - "
                f"host_prepare_ms({direct_variant})"
            )
            entry, block = add_series(
                "kge_host_extra", series, module, strategy,
                "host_prepare_ms", values, formula, "ms",
                INTERPRETATION_BOUNDARIES["kge_host_extra"],
                baseline_variant=direct_variant,
                comparison_variant=kge_variant,
                extras={
                    "round_details": details,
                    "host_prepare_formula": HOST_PREPARE_FORMULA,
                    "host_prepare_formula_expression": dict(
                        HOST_PREPARE_FORMULA_EXPRESSION
                    ),
                    "host_prepare_fields": {
                        "kge": list(KGE_HOST_PREPARE_FIELDS),
                        "direct": list(CORE_HOST_FIELDS),
                    },
                    "ignored_nested_fields": list(
                        NESTED_HOST_PREPARE_FIELDS
                    ),
                    "kge_host_extra_ms_by_round": list(values),
                },
                missing_meta=missing_meta,
            )
            attribution["kge_host_extra_ms"][
                f"{module}::{strategy}"
            ] = copy.deepcopy(block)

        # 5) auto_plan_delta: auto vs KGE manual selected strategy.
        if AUTO_VARIANT in planned_variants:
            for metric in AUTO_PLAN_DELTA_METRICS:
                values = []
                details = []
                missing_meta = {}
                selected_by_round = []
                for round_number in rounds:
                    auto_value, auto_cell = metric_of(
                        module, AUTO_VARIANT, round_number, metric
                    )
                    selected = None
                    if auto_cell is not None:
                        metrics = auto_cell.get("metrics") or {}
                        selected = metrics.get("auto_selected_strategy")
                        if selected is None:
                            selected = auto_cell.get("target_strategy")
                    if selected not in MANUAL_STRATEGIES:
                        selected = None
                    selected_by_round.append(selected)
                    manual_variant = (
                        KGE_MANUAL_VARIANT_FOR_STRATEGY[selected]
                        if selected else None
                    )
                    manual_value = None
                    manual_cell = None
                    if manual_variant is not None:
                        manual_value, manual_cell = metric_of(
                            module, manual_variant, round_number, metric
                        )
                    delta = None
                    if _is_number(auto_value) and _is_number(manual_value):
                        delta = float(auto_value) - float(manual_value)
                    else:
                        reasons = []
                        if not _is_number(auto_value):
                            reasons.append({
                                "cell_id": (auto_cell or {}).get("cell_id"),
                                "reason": _cell_missing_reason(
                                    auto_cell, metric
                                ),
                                "variant": AUTO_VARIANT,
                            })
                        if selected is None:
                            reasons.append({
                                "cell_id": (auto_cell or {}).get("cell_id"),
                                "reason": "strategy_unresolved",
                                "variant": AUTO_VARIANT,
                            })
                        elif manual_variant not in planned_variants:
                            reasons.append({
                                "cell_id": None,
                                "reason": "selected_manual_not_planned",
                                "variant": manual_variant,
                            })
                        elif not _is_number(manual_value):
                            reasons.append({
                                "cell_id": (manual_cell or {}).get("cell_id"),
                                "reason": _cell_missing_reason(
                                    manual_cell, metric
                                ),
                                "variant": manual_variant,
                            })
                        if not reasons:
                            reasons = [{
                                "cell_id": (auto_cell or {}).get("cell_id"),
                                "reason": "missing_side",
                            }]
                        missing_meta[round_number] = reasons
                    values.append(delta)
                    details.append({
                        "round": round_number,
                        "auto_value": auto_value,
                        "selected_strategy": selected,
                        "manual_variant": manual_variant,
                        "manual_value": manual_value,
                        "delta_ms": delta,
                        "auto_cell_id": (auto_cell or {}).get("cell_id"),
                        "manual_cell_id": (manual_cell or {}).get("cell_id"),
                    })
                series = f"auto_plan_delta:{metric}"
                formula = (
                    f"{metric}(kge_ge_auto) - "
                    f"{metric}(kge_ge_manual_<selected_strategy>)"
                )
                entry, block = add_series(
                    "auto_plan_delta", series, module, "auto",
                    metric, values, formula, "ms",
                    INTERPRETATION_BOUNDARIES["auto_plan_delta"],
                    baseline_variant="kge_ge_manual_<selected>",
                    comparison_variant=AUTO_VARIANT,
                    extras={
                        "round_details": details,
                        "delta_ms_by_round": list(values),
                        "selected_strategy_by_round": selected_by_round,
                    },
                    missing_meta=missing_meta,
                )
                attribution["auto_plan_delta_ms"][
                    f"{module}::{metric}"
                ] = copy.deepcopy(block)
    return pairs, attribution, gaps, warnings


def compare_npz_pair(direct_dir, lowered_dir, threshold):
    raw = t5.compare_npz_artifacts(direct_dir, lowered_dir, threshold)
    return {
        "threshold": float(threshold),
        "compared": raw.get("compared", 0),
        "instances_compared": raw.get("compared", 0),
        "max_abs_diff": raw.get("max_abs_diff"),
        "passed": bool(raw.get("ok")),
        "ok": bool(raw.get("ok")),
        "missing_direct": raw.get("missing_direct", []),
        "extra_direct": raw.get("extra_direct", []),
        "missing_in_direct": raw.get("missing_in_direct", []),
        "missing_in_lowered": raw.get("missing_in_lowered", []),
        "missing_files": raw.get("missing_files", []),
        "shape_mismatch": raw.get("shape_mismatch", []),
        "over_threshold": raw.get("over_threshold", []),
        "errors": list(raw.get("errors") or []),
        "rows": raw.get("rows", []),
        "direct_meta": raw.get("direct_meta"),
        "lowered_meta": raw.get("lowered_meta"),
    }


def _structure_compare(direct_ledger, lowered_ledger):
    if not isinstance(direct_ledger, dict) or not isinstance(
        lowered_ledger, dict
    ):
        return {
            "ok": False,
            "structure_mismatch": True,
            "errors": [
                "LG7: missing direct or KGE ledger for structure compare"
            ],
        }
    return orch_ledger.compare_execution_group_multiset(
        direct_ledger, lowered_ledger
    )


def build_differential_entry(
    round_number, module, pair_name, kind, strategy,
    direct_planned, lowered_planned, direct_cell, lowered_cell,
    direct_ledger, lowered_ledger, threshold, npz_enabled,
):
    errors = []
    if direct_planned is None:
        errors.append("direct cell not planned")
    if lowered_planned is None:
        errors.append("lowered/auto cell not planned")
    if direct_cell is None:
        errors.append("direct cell missing")
    elif not direct_cell.get("ok"):
        errors.extend(
            f"direct cell: {err}"
            for err in (direct_cell.get("errors") or ["failed"])
        )
    if lowered_cell is None:
        errors.append("lowered/auto cell missing")
    elif not lowered_cell.get("ok"):
        errors.extend(
            f"lowered/auto cell: {err}"
            for err in (lowered_cell.get("errors") or ["failed"])
        )
    direct_dir = direct_planned.get("npz_dir") if direct_planned else None
    lowered_dir = (
        lowered_planned.get("npz_dir") if lowered_planned else None
    )
    npz_dirs = {"direct": direct_dir, "lowered": lowered_dir}
    if npz_enabled:
        if direct_dir and lowered_dir and os.path.isdir(direct_dir) and (
            os.path.isdir(lowered_dir)
        ):
            npz = compare_npz_pair(direct_dir, lowered_dir, threshold)
        else:
            npz = {
                "threshold": float(threshold),
                "compared": 0,
                "instances_compared": 0,
                "max_abs_diff": None,
                "passed": False,
                "ok": False,
                "missing_direct": [],
                "extra_direct": [],
                "missing_files": [],
                "shape_mismatch": [],
                "over_threshold": [],
                "errors": [
                    "NPZ directory missing for differential: "
                    f"direct={direct_dir} lowered={lowered_dir}"
                ],
                "rows": [],
            }
        passed = bool(npz.get("passed"))
    else:
        npz = {
            "threshold": float(threshold),
            "compared": 0,
            "instances_compared": 0,
            "max_abs_diff": None,
            "passed": None,
            "ok": None,
            "errors": [],
            "rows": [],
            "skipped": True,
            "skip_reason": "npz_disabled",
        }
        passed = None
    structure = _structure_compare(direct_ledger, lowered_ledger)
    structure_errors = list(structure.get("errors") or [])
    npz_errors = list(npz.get("errors") or [])
    all_errors = (
        errors
        + [f"npz: {err}" for err in npz_errors]
        + [f"structure: {err}" for err in structure_errors]
    )
    ok = bool(
        not all_errors
        and not errors
        and (not npz_enabled or npz.get("passed") is True)
        and structure.get("ok") is True
    )
    return {
        "round": round_number,
        "module": module,
        "pair": pair_name,
        "kind": kind,
        "strategy": strategy,
        "direct_variant": (
            direct_planned.get("variant") if direct_planned else None
        ),
        "lowered_variant": (
            lowered_planned.get("variant") if lowered_planned else None
        ),
        "direct_cell_id": (
            direct_cell.get("cell_id") if direct_cell else None
        ),
        "lowered_cell_id": (
            lowered_cell.get("cell_id") if lowered_cell else None
        ),
        "threshold": float(threshold),
        "compared": npz.get("compared", 0),
        "instances_compared": npz.get("instances_compared",
                                      npz.get("compared", 0)),
        "max_abs_diff": npz.get("max_abs_diff"),
        "passed": passed,
        "ok": ok,
        "errors": all_errors,
        "npz_dirs": npz_dirs,
        "npz_ok": npz.get("passed"),
        "npz_skipped": bool(npz.get("skipped")),
        "npz": npz,
        "structure": structure,
        "structure_ok": structure.get("ok"),
        "structure_mismatch": bool(structure.get("structure_mismatch")),
        "structure_errors": structure_errors,
        "missing_direct": npz.get("missing_direct", []),
        "extra_direct": npz.get("extra_direct", []),
        "missing_files": npz.get("missing_files", []),
        "shape_mismatch": npz.get("shape_mismatch", []),
        "over_threshold": npz.get("over_threshold", []),
        "rows": npz.get("rows", []),
    }


def build_auto_differential_entry(
    round_number, module, auto_planned, auto_cell, auto_data,
    direct_planned_by_variant, cell_by_variant, ledger_by_variant,
    threshold, npz_enabled,
):
    auto_dir = auto_planned.get("npz_dir") if auto_planned else None
    selected = (
        auto_data.get("auto_selected_strategy")
        if isinstance(auto_data, dict) else None
    )
    if selected not in MANUAL_STRATEGIES:
        errors = [
            "strategy_unresolved: auto_selected_strategy missing or "
            f"invalid (actual {selected!r})"
        ]
        if auto_cell is not None and not auto_cell.get("ok"):
            errors.extend(
                f"auto cell: {err}"
                for err in (auto_cell.get("errors") or ["failed"])
            )
        return {
            "round": round_number,
            "module": module,
            "pair": "auto",
            "kind": "auto_vs_selected_direct",
            "strategy": None,
            "strategy_unresolved": True,
            "error_code": "strategy_unresolved",
            "direct_variant": None,
            "lowered_variant": (
                auto_planned.get("variant") if auto_planned else AUTO_VARIANT
            ),
            "direct_cell_id": None,
            "lowered_cell_id": (
                auto_cell.get("cell_id") if auto_cell else None
            ),
            "threshold": float(threshold),
            "compared": 0,
            "instances_compared": 0,
            "max_abs_diff": None,
            "passed": False,
            "ok": False,
            "errors": errors,
            "npz_dirs": {"direct": None, "lowered": auto_dir},
            "npz_ok": False,
            "npz_skipped": False,
            "npz": {
                "ok": False,
                "passed": False,
                "errors": ["strategy_unresolved"],
                "compared": 0,
                "max_abs_diff": None,
            },
            "structure": {
                "ok": False,
                "structure_mismatch": True,
                "errors": ["LG7: strategy_unresolved"],
            },
            "structure_ok": False,
            "structure_mismatch": True,
            "structure_errors": ["LG7: strategy_unresolved"],
            "missing_direct": [],
            "extra_direct": [],
            "missing_files": [],
            "shape_mismatch": [],
            "over_threshold": [],
            "rows": [],
        }
    direct_variant = DIRECT_VARIANT_FOR_STRATEGY[selected]
    direct_planned = direct_planned_by_variant.get(direct_variant)
    if direct_planned is None:
        auto_errors = []
        if auto_cell is None:
            auto_errors.append("auto cell missing")
        elif not auto_cell.get("ok"):
            auto_errors.extend(
                f"auto cell: {err}"
                for err in (auto_cell.get("errors") or ["failed"])
            )
        skipped_ok = not auto_errors
        return {
            "round": round_number,
            "module": module,
            "pair": "auto",
            "kind": "auto_vs_selected_direct",
            "strategy": selected,
            "skipped": True,
            "skip_reason": "direct_selected_strategy_not_planned",
            "direct_variant": direct_variant,
            "lowered_variant": (
                auto_planned.get("variant") if auto_planned else AUTO_VARIANT
            ),
            "direct_cell_id": None,
            "lowered_cell_id": (
                auto_cell.get("cell_id") if auto_cell else None
            ),
            "threshold": float(threshold),
            "compared": 0,
            "instances_compared": 0,
            "max_abs_diff": None,
            "passed": None,
            "ok": skipped_ok,
            "errors": auto_errors,
            "npz_dirs": {"direct": None, "lowered": auto_dir},
            "npz_skipped": True,
            "npz": {
                "ok": None,
                "passed": None,
                "errors": [],
                "skipped": True,
                "skip_reason": "direct_selected_strategy_not_planned",
                "compared": 0,
                "max_abs_diff": None,
                "rows": [],
            },
            "structure": {
                "ok": None,
                "structure_mismatch": False,
                "errors": [],
                "skipped": True,
                "skip_reason": "direct_selected_strategy_not_planned",
            },
            "structure_ok": None,
            "structure_mismatch": False,
            "structure_errors": [],
            "missing_direct": [],
            "extra_direct": [],
            "missing_files": [],
            "shape_mismatch": [],
            "over_threshold": [],
            "rows": [],
        }
    direct_cell = cell_by_variant.get(direct_variant)
    direct_ledger = ledger_by_variant.get(direct_variant)
    auto_ledger = ledger_by_variant.get(auto_planned.get("variant"))
    entry = build_differential_entry(
        round_number, module, "auto", "auto_vs_selected_direct",
        selected, direct_planned, auto_planned, direct_cell, auto_cell,
        direct_ledger, auto_ledger, threshold, npz_enabled,
    )
    return entry


def build_cell_gaps(cells):
    buckets = {}
    for cell in cells:
        metrics = cell.get("metrics") or {}
        variant = cell.get("variant")
        for metric in TRACKED_METRICS:
            value = metrics.get(metric)
            if value is not None:
                continue
            if metric in KGE_ONLY_METRICS and variant in DIRECT_VARIANTS:
                reason = "not_applicable_direct_path"
            elif metric == "auto_selected_strategy" and (
                cell.get("kind") != "auto"
            ):
                reason = "not_applicable_manual_path"
            elif cell.get("status") == "timeout":
                reason = "timeout"
            elif not cell.get("data_available", True):
                reason = "cell_failed"
            elif cell.get("status") not in (None, "ok") and not cell.get(
                "ok", True
            ):
                reason = "cell_failed"
            else:
                reason = "field_absent"
            bucket = buckets.setdefault(
                metric, {"cells": [], "reasons": {}}
            )
            cell_id = cell.get("cell_id")
            if cell_id and cell_id not in bucket["cells"]:
                bucket["cells"].append(cell_id)
            bucket["reasons"].setdefault(reason, [])
            if cell_id and cell_id not in bucket["reasons"][reason]:
                bucket["reasons"][reason].append(cell_id)
    gaps = []
    for metric in sorted(buckets):
        bucket = buckets[metric]
        reasons = bucket["reasons"]
        reason_keys = sorted(reasons)
        gaps.append({
            "metric": metric,
            "scope": "cell_metrics",
            "cells_affected": bucket["cells"],
            "n_cells": len(bucket["cells"]),
            "reason": (
                reason_keys[0] if len(reason_keys) == 1 else "mixed"
            ),
            "reasons": reasons,
        })
    return gaps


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


def _environment_md_lines(environment):
    env = environment or {}
    lines = []
    env_vars = env.get("env_vars") or {}
    for key in ENV_KEYS:
        lines.append(f"- {key}: `{_fmt(env_vars.get(key))}`")
    vfiles = env.get("version_files") or {}
    if isinstance(vfiles, dict) and vfiles:
        for path, entry in vfiles.items():
            if not isinstance(entry, dict):
                continue
            content = entry.get("content")
            if content is None:
                lines.append(
                    f"- version file `{path}`: error `{entry.get('error')}`"
                )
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
    if npu.get("skipped"):
        lines.append(
            f"- npu-smi info: skipped (`{npu.get('reason')}`)"
        )
    elif npu.get("error"):
        lines.append(f"- npu-smi info: error `{npu['error']}`")
    else:
        out_lines = (npu.get("stdout") or "").strip().splitlines()
        summary_line = " / ".join(out_lines[:4]) if out_lines else "(empty)"
        lines.append(
            f"- npu-smi info: rc=`{_fmt(npu.get('rc'))}` `{summary_line}`"
        )
    imports = env.get("optional_imports") or {}
    if imports.get("skipped"):
        lines.append("- optional imports: skipped")
    elif imports:
        parts = []
        for name, info in imports.items():
            if not isinstance(info, dict):
                continue
            ver = info.get("version") if info.get("available") else None
            parts.append(
                f"{name}={_fmt(ver)}"
                + (
                    "" if info.get("available")
                    else f"({info.get('error')})"
                )
            )
        lines.append("- optional imports: " + ", ".join(parts))
    return lines


def _resource_preflight_md_lines(preflight):
    preflight = preflight or {}
    lines = [
        "",
        "## Resource preflight",
        "",
        "| resource | required | path | exists | ok | warning |",
        "|---|---|---|---|---|---|",
    ]
    for name in (
        "planner", "fixture", "openfold_source", "cann", "npu",
    ):
        entry = preflight.get(name) or {}
        lines.append(
            "| {name} | {required} | `{path}` | {exists} | {ok} | "
            "{warning} |".format(
                name=name,
                required=_fmt(entry.get("required")),
                path=_fmt(entry.get("path")),
                exists=_fmt(entry.get("exists")),
                ok=_fmt(entry.get("ok")),
                warning=_fmt(entry.get("warning")),
            )
        )
    lines.append(
        f"- python_version: `{_fmt(preflight.get('python_version'))}` "
        f"python_version_ok: `{_fmt(preflight.get('python_version_ok'))}`"
    )
    return lines


def _host_prepare_boundary_md_lines(attribution):
    lines = [
        "",
        "### Host prepare attribution (`disjoint_top_level_v2`)",
        "",
        "- KGE formula: "
        f"`{HOST_PREPARE_FORMULA_EXPRESSION['kge']}`",
        "- direct formula: "
        f"`{HOST_PREPARE_FORMULA_EXPRESSION['direct']}`",
        "- 嵌套诊断字段保留但不进入求和：`"
        + ", ".join(NESTED_HOST_PREPARE_FIELDS) + "`",
        "- caveat: "
        + INTERPRETATION_BOUNDARIES["kge_host_extra"],
    ]
    host_blocks = (
        (attribution or {}).get("kge_host_extra_ms") or {}
    )
    for key, block in host_blocks.items():
        round_details = block.get("round_details") or []
        sample = None
        for detail in round_details:
            if isinstance(detail, dict) and (
                detail.get("host_prepare_ms_direct") is not None
                or detail.get("host_prepare_ms_kge") is not None
            ):
                sample = detail
                break
        if sample is None and round_details:
            sample = round_details[0]
        if isinstance(sample, dict):
            lines.append(
                f"- components `{key}` (round "
                f"{sample.get('round')}): direct="
                f"`{json.dumps(sample.get('direct_components'), ensure_ascii=False, sort_keys=True)}` "
                f"kge=`{json.dumps(sample.get('kge_components'), ensure_ascii=False, sort_keys=True)}`"
            )
        else:
            lines.append(
                f"- components `{key}`: unavailable (no round details)"
            )
    return lines


def render_summary_md(summary):
    config = summary.get("config") or {}
    dry_run = bool(summary.get("dry_run"))
    lines = [
        "# OF-GE-Orch paired benchmark summary",
        "",
        f"- schema: `{summary.get('schema')}`",
        f"- generated_at_utc: `{summary.get('generated_at_utc')}`",
        f"- dry_run: `{_fmt(dry_run)}`",
        f"- ok: `{_fmt(summary.get('ok'))}`",
        f"- evidence_root: `{summary.get('evidence_root')}`",
        f"- git_commit: `{summary.get('git_commit')}`",
        f"- git_dirty: `{_fmt(summary.get('git_dirty'))}`",
        f"- git_dirty_files: `{len(summary.get('git_dirty_files') or [])}`",
        f"- command: `{summary.get('command', config.get('command', ''))}`",
        "",
        "## Configuration",
        "",
        f"- modules: `{','.join(config.get('modules') or [])}`",
        f"- baselines: `{','.join(config.get('baselines') or [])}`",
        f"- lengths: `{config.get('lengths_str')}`",
        f"- rounds: `{_fmt(config.get('rounds'))}` "
        f"warmup: `{_fmt(config.get('warmup'))}` "
        f"iters: `{_fmt(config.get('iters'))}`",
        f"- cell_timeout_seconds: "
        f"`{_fmt(config.get('cell_timeout_seconds'))}`",
        f"- differential_threshold: "
        f"`{_fmt(config.get('differential_threshold'))}`",
        f"- enable_npz: `{_fmt(config.get('enable_npz'))}` "
        f"lock: `{_fmt(config.get('lock'))}` "
        f"require_npu: `{_fmt(config.get('require_npu'))}`",
        f"- openfold_source: `{config.get('openfold_source')}`",
        f"- fixture: `{config.get('fixture')}`",
        f"- planner: `{config.get('planner')}`",
        f"- out_dir: `{config.get('out_dir')}`",
        f"- out_json: `{config.get('out_json')}`",
        "",
        "## Environment summary",
        "",
    ]
    lines.extend(_environment_md_lines(summary.get("environment")))
    lines.extend(
        _resource_preflight_md_lines(summary.get("resource_preflight"))
    )
    if dry_run:
        rounds = summary.get("rounds") or []
        planned = summary.get("planned_commands") or []
        lines += [
            "",
            "## Dry-run plan",
            "",
            f"- planned_commands: `{len(planned)}`",
            f"- rounds: `{len(rounds)}`",
            "- cells executed: `0` (dry-run; no cell results are fabricated)",
            "",
            "| round | order | cell_count | first_cell | last_cell |",
            "|---:|---|---:|---|---|",
        ]
        for round_entry in rounds:
            cell_ids = round_entry.get("cells") or []
            lines.append(
                "| {r} | {order} | {count} | {first} | {last} |".format(
                    r=round_entry.get("round"),
                    order=round_entry.get("order"),
                    count=len(cell_ids),
                    first=cell_ids[0] if cell_ids else "n/a",
                    last=cell_ids[-1] if cell_ids else "n/a",
                )
            )
        lines += [
            "",
            "## Boundaries",
            "",
            "- 策略收益若在正式运行中计算，来自人工/物理分组，不可归因于 KGE 编排。",
            "- 本轮未实现/未验证缓存与异步 overlap；dry-run 无任何性能结论。",
            "",
        ]
        dry_warnings = summary.get("warnings") or []
        lines += ["## Warnings", ""]
        if dry_warnings:
            lines.extend(f"- {warning}" for warning in dry_warnings)
        else:
            lines.append("none")
        lines.append("")
        return "\n".join(lines)
    cells = summary.get("cells") or []
    status_counts = {}
    for cell in cells:
        status = cell.get("status")
        status_counts[status] = status_counts.get(status, 0) + 1
    lines += [
        "",
        "## Counts",
        "",
        f"- expected_cells: `{_fmt(summary.get('expected_cells'))}` "
        f"passed_cells: `{_fmt(summary.get('passed_cells'))}` "
        f"failed_cells: `{_fmt(summary.get('failed_cells'))}`",
        f"- timeout_cells: `{_fmt(summary.get('timeout_cells'))}` "
        f"label_gate_failed_cells: "
        f"`{_fmt(summary.get('label_gate_failed_cells'))}` "
        f"ledger_gate_failed_cells: "
        f"`{_fmt(summary.get('ledger_gate_failed_cells'))}`",
        f"- status_counts: `{json.dumps(status_counts, sort_keys=True)}`",
        f"- differentials: `{len(summary.get('differentials') or [])}` "
        f"pairs: `{len(summary.get('pairs') or [])}` "
        f"ledgers: `{len(summary.get('ledgers') or [])}` "
        f"gaps: `{len(summary.get('gaps') or [])}` "
        f"failures: `{len(summary.get('failures') or [])}` "
        f"warnings: `{len(summary.get('warnings') or [])}`",
        "",
        "## Cells",
        "",
        "| round | order | module | variant | rc | wall_ms | steady_ms | "
        "validation | label | ledger | status |",
        "|---:|---:|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for cell in cells:
        metrics = cell.get("metrics") or {}
        lines.append(
            "| {round} | {order} | {module} | {variant} | {rc} | {wall} | "
            "{steady} | {validation} | {label} | {ledger} | {status} |".format(
                round=cell.get("round"),
                order=cell.get("order_position"),
                module=cell.get("module"),
                variant=cell.get("variant"),
                rc=_fmt(cell.get("rc")),
                wall=_fmt(cell.get("wall_ms"), 1),
                steady=_fmt(metrics.get("steady_median_ms_sum")),
                validation=_fmt(metrics.get("validation_ok")),
                label=_fmt((cell.get("label_gate") or {}).get("ok")),
                ledger=_fmt((cell.get("ledger_gate") or {}).get("ok")),
                status=cell.get("status"),
            )
        )
    differentials = summary.get("differentials") or []
    lines += [
        "",
        "## Differentials",
        "",
        "| round | module | pair | strategy | direct_variant | "
        "lowered_variant | instances | max_abs_diff | threshold | passed | "
        "ok |",
        "|---:|---|---|---|---|---|---:|---:|---:|---|---|",
    ]
    if not differentials:
        lines.append("| n/a | n/a | n/a | n/a | n/a | n/a | 0 | null | "
                     "null | null | n/a |")
    for diff in differentials:
        lines.append(
            "| {round} | {module} | {pair} | {strategy} | {direct} | "
            "{lowered} | {instances} | {maxdiff} | {threshold} | {passed} | "
            "{ok} |".format(
                round=diff.get("round"),
                module=diff.get("module"),
                pair=diff.get("pair"),
                strategy=_fmt(diff.get("strategy")),
                direct=_fmt(diff.get("direct_variant")),
                lowered=_fmt(diff.get("lowered_variant")),
                instances=_fmt(diff.get("instances_compared")),
                maxdiff=_fmt(diff.get("max_abs_diff")),
                threshold=_fmt(diff.get("threshold")),
                passed=_fmt(diff.get("passed")),
                ok=_fmt(diff.get("ok")),
            )
        )
    lines += [
        "",
        "## Pairs",
        "",
        "| series | module | strategy | metric | units | median | min | max | "
        "p95 | n | n_samples | missing | low_confidence |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    pairs = summary.get("pairs") or []
    if not pairs:
        lines.append("| n/a | n/a | n/a | n/a | n/a | null | null | null | "
                     "null | 0 | 0 | n/a | n/a |")
    for pair in pairs:
        lines.append(
            "| {series} | {module} | {strategy} | {metric} | {units} | "
            "{median} | {minv} | {maxv} | {p95} | {n} | {nsamples} | "
            "{missing} | {low} |".format(
                series=pair.get("series"),
                module=pair.get("module"),
                strategy=_fmt(pair.get("strategy")),
                metric=pair.get("metric"),
                units=pair.get("units"),
                median=_fmt(pair.get("median")),
                minv=_fmt(pair.get("min")),
                maxv=_fmt(pair.get("max")),
                p95=_fmt(pair.get("p95")),
                n=_fmt(pair.get("n")),
                nsamples=_fmt(pair.get("n_samples")),
                missing=_fmt(pair.get("missing")),
                low=_fmt(pair.get("low_confidence")),
            )
        )
    lines += [
        "",
        "## Attribution",
        "",
        "| block | key | formula | units | median | min | max | p95 | n | "
        "n_samples | missing_rounds | low_confidence |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    attribution = summary.get("attribution") or {}
    for block_name in (
        "strategy_gain", "decision_regret_ms", "same_strategy_parity",
        "kge_host_extra_ms", "auto_plan_delta_ms",
    ):
        entries = attribution.get(block_name) or {}
        for key, block in entries.items():
            lines.append(
                "| {block} | {key} | {formula} | {units} | {median} | "
                "{minv} | {maxv} | {p95} | {n} | {nsamples} | {missing} | "
                "{low} |".format(
                    block=block_name,
                    key=key,
                    formula=block.get("formula"),
                    units=block.get("units"),
                    median=_fmt(block.get("median")),
                    minv=_fmt(block.get("min")),
                    maxv=_fmt(block.get("max")),
                    p95=_fmt(block.get("p95")),
                    n=_fmt(block.get("n")),
                    nsamples=_fmt(block.get("n_samples")),
                    missing=_fmt(block.get("missing_rounds")),
                    low=_fmt(block.get("low_confidence")),
                )
            )
    lines += _host_prepare_boundary_md_lines(attribution)
    lines += ["", "## Gaps", ""]
    gaps = summary.get("gaps") or []
    if not gaps:
        lines.append("none")
    else:
        for gap in gaps:
            lines.append(
                "- `" + json.dumps(
                    gap, ensure_ascii=False, sort_keys=True
                ) + "`"
            )
    lines += ["", "## Failures", ""]
    failures = summary.get("failures") or []
    if not failures:
        lines.append("none")
    else:
        for failure in failures:
            kind = failure.get("kind")
            ident = (
                failure.get("cell_id")
                or failure.get("diff_id")
                or (
                    f"{failure.get('round')}/"
                    f"{failure.get('module')}/{failure.get('pair', '')}"
                )
            )
            lines.append(f"- {kind} `{ident}`:")
            for err in failure.get("errors") or []:
                lines.append(f"  - {err}")
            for key in ("ledger_errors", "label_errors"):
                for err in failure.get(key) or []:
                    lines.append(f"  - {key}: {err}")
            for key in ("stdout_log", "stderr_log"):
                if failure.get(key):
                    lines.append(f"  - {key}: `{failure[key]}`")
    lines += ["", "## Warnings", ""]
    warnings = summary.get("warnings") or []
    if not warnings:
        lines.append("none")
    else:
        for warning in warnings:
            lines.append(f"- {warning}")
    lines += [
        "",
        "## Boundaries",
        "",
        "- 策略收益（strategy_gain）来自人工/物理分组，legacy direct 路径同样可得，"
        "不可归因于 KGE 编排。",
        "- decision_regret 与 same_strategy_parity 描述 KGE 编排决策与 lowering "
        "等价性/平价；缺少显著多轮证据时不得声称 steady 加速。",
        "- kge_host_extra_ms 仅使用 O1a 修正后的可比较 Host 窗口，按 "
        "disjoint_top_level_v2 口径顺序相加互不嵌套的顶层窗口（KGE: "
        "planner_ms + plan_load_ms + lowering_total_ms + graph_construct_ms_sum "
        "+ graph_build_ms_sum + input_h2d_ms_sum；direct: "
        "graph_construct_ms_sum + graph_build_ms_sum + input_h2d_ms_sum）；"
        "嵌套子阶段保留为诊断字段但不重复求和。lowering_total_ms 包含内部 "
        "load/analyze/lower/validate，当前存在一次防御性重新加载/分析，是真实"
        "当前成本，后续阶段二可优化。graph_build_ms_sum 是 Session + "
        "add_graph（包含 GE runtime graph registration，不是纯 Python/CPU "
        "时间）；adapter_e2e_ms 是粗粒度 sanity window，跨 direct/KGE 路径"
        "不能严格直接比较，归因以分段字段为准；不得与 steady 相加称加速比。",
        "- 本轮未实现/未验证 kge_ge_cached_async（plan/graph/session cache 与"
        "异步 overlap）；不得表述为已验证缓存或异步 overlap。",
        "- CostModel 常数按 ACLNN 标定，GE 上的自动选择质量属于借用；OpenFold "
        "primitive reads 为空的建模边界须披露。",
        "- direct 路径没有 KGE plan/lowering 字段，相关 null 原样保留并列入 "
        "gaps，不插值、不填 0。",
        "",
    ]
    return "\n".join(lines)


def _collect_failures(cells, differentials):
    failures = []
    cell_by_id = {}
    for cell in cells:
        cell_by_id[cell.get("cell_id")] = cell
        if not cell.get("ok"):
            failures.append({
                "kind": "cell",
                "cell_id": cell.get("cell_id"),
                "round": cell.get("round"),
                "module": cell.get("module"),
                "variant": cell.get("variant"),
                "path": cell.get("path"),
                "strategy": cell.get("strategy"),
                "status": cell.get("status"),
                "rc": cell.get("rc"),
                "timed_out": cell.get("timed_out"),
                "errors": list(cell.get("errors") or []),
                "label_gate_ok": (
                    (cell.get("label_gate") or {}).get("ok")
                ),
                "label_errors": list(
                    (cell.get("label_gate") or {}).get("errors") or []
                ),
                "ledger_gate_ok": (
                    (cell.get("ledger_gate") or {}).get("ok")
                ),
                "ledger_errors": list(
                    (cell.get("ledger_gate") or {}).get("errors") or []
                ),
                "stdout_log": cell.get("stdout_log"),
                "stderr_log": cell.get("stderr_log"),
            })
    for diff in differentials:
        if diff.get("ok"):
            continue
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
            "diff_id": (
                f"r{diff.get('round')}__{diff.get('module')}"
                f"__{diff.get('pair')}"
            ),
            "round": diff.get("round"),
            "module": diff.get("module"),
            "pair": diff.get("pair"),
            "strategy": diff.get("strategy"),
            "error_code": diff.get("error_code"),
            "strategy_unresolved": diff.get("strategy_unresolved", False),
            "errors": list(diff.get("errors") or []),
            "compared": diff.get("compared"),
            "max_abs_diff": diff.get("max_abs_diff"),
            "structure_errors": list(
                diff.get("structure_errors") or []
            ),
            "related_logs": related_logs,
        })
    return failures


def write_sha256_manifest(out_dir):
    out_dir = os.path.abspath(out_dir)
    include_top = [
        "summary.json", "summary.md", "planned_commands.json",
        "environment.json", "environment.txt",
    ]
    include_dirs = [
        "plans", "descriptors", "ledgers", "json", "logs", "npz",
    ]
    excluded = {"orch.lock", "orch.exit", "sha256-manifest.txt"}
    rel_paths = set()
    for name in include_top:
        path = os.path.join(out_dir, name)
        if os.path.isfile(path):
            rel_paths.add(name)
    for dirname in include_dirs:
        base = os.path.join(out_dir, dirname)
        if not os.path.isdir(base):
            continue
        for dirpath, _dirnames, filenames in os.walk(base):
            for filename in filenames:
                full = os.path.join(dirpath, filename)
                if not os.path.isfile(full):
                    continue
                rel = os.path.relpath(full, out_dir).replace(os.sep, "/")
                if rel in excluded:
                    continue
                rel_paths.add(rel)
    sorted_paths = sorted(rel_paths)
    lines = []
    for rel in sorted_paths:
        digest = _sha256_file(os.path.join(out_dir, *rel.split("/")))
        lines.append(f"{digest}  {rel}\n")
    manifest_path = os.path.join(out_dir, "sha256-manifest.txt")
    write_text_atomic(manifest_path, "".join(lines))
    return {
        "path": manifest_path,
        "entries": len(sorted_paths),
        "files": sorted_paths,
    }


def _env_warnings(environment, config):
    warnings = []
    if config.get("dry_run"):
        return warnings
    env = environment or {}
    devices = env.get("dev_davinci") or []
    if not devices:
        warnings.append(
            "no /dev/davinci* device nodes found; continuing because "
            "--require-npu was not set"
        )
    npu = env.get("npu_smi") or {}
    if npu.get("error"):
        warnings.append(f"npu-smi info unavailable: {npu['error']}")
    elif npu.get("rc") == 0 and npu.get("stdout") is not None:
        if "No running processes found" not in npu.get("stdout", ""):
            warnings.append(
                "npu-smi info did not report 'No running processes found'; "
                "verify device cleanliness manually"
            )
    if not config.get("enable_npz"):
        warnings.append(
            "NPZ artifacts disabled (--no-npz); differentials only check "
            "cell gates and execution-group structure"
        )
    return warnings


def _timing_window_warnings(cells):
    warnings = []
    kge_cells = [
        cell for cell in cells
        if cell.get("path") == "kge_ge_lowered" and cell.get("ok")
    ]
    if kge_cells:
        required = [
            "planner_ms", "plan_load_ms", "lowering_total_ms",
            "descriptor_validate_ms", "ge_es_import_ms",
            "session_teardown_ms_sum",
        ]
        missing = set()
        for cell in kge_cells:
            metrics = cell.get("metrics") or {}
            for key in required:
                if metrics.get(key) is None:
                    missing.add(key)
        if missing:
            warnings.append(
                "KGE timing fields missing (pre-O1a window): "
                f"{sorted(missing)}; kge_host_extra_ms unavailable for "
                "affected rounds and reported as null in gaps"
            )
    direct_cells = [
        cell for cell in cells
        if cell.get("path") == "ge_direct_baseline" and cell.get("ok")
    ]
    missing_direct = [
        key for key in
        ("graph_construct_ms_sum", "graph_build_ms_sum", "input_h2d_ms_sum")
        if any(
            (cell.get("metrics") or {}).get(key) is None
            for cell in direct_cells
        )
    ]
    if missing_direct:
        warnings.append(
            "direct Host preparation fields missing: "
            f"{missing_direct}; kge_host_extra_ms reported as null in gaps"
        )
    return warnings


def run_dry_run(config):
    planned, planned_rounds = build_cell_plan(config)
    plan_errors = validate_planned_cells(planned, config)
    if plan_errors:
        raise RuntimeError(
            "invalid planned commands: " + "; ".join(plan_errors)
        )
    out_dir = config["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    environment = collect_dry_run_environment(config)
    resource_preflight = collect_resource_preflight(config)
    warnings = ["dry_run: planned commands only; no subprocess run"]
    for warning in resource_preflight.get("warnings") or []:
        if warning not in warnings:
            warnings.append(warning)
    if not resource_preflight.get("python_version_ok", True):
        warnings.append(
            "python_version_warning: expected Python 3.12.x, got "
            f"{resource_preflight.get('python_version')}"
        )
    git_commit, _dirty, _dirty_files = get_git_state(False)
    generated_at = utc_now()
    write_planned_commands(
        out_dir, planned, config, generated_at_utc=generated_at
    )
    summary = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": generated_at,
        "git_commit": git_commit,
        "git_dirty": None,
        "git_dirty_files": [],
        "git_dirty_note": "dry_run: git status not evaluated",
        "evidence_root": out_dir,
        "dry_run": True,
        "ok": True,
        "config": config,
        "environment": environment,
        "resource_preflight": resource_preflight,
        "rounds": planned_rounds,
        "cells": [],
        "ledgers": [],
        "differentials": [],
        "pairs": [],
        "attribution": {
            "strategy_gain": {},
            "decision_regret_ms": {},
            "same_strategy_parity": {},
            "kge_host_extra_ms": {},
            "auto_plan_delta_ms": {},
        },
        "gaps": [],
        "failures": [],
        "warnings": warnings,
        "planned_commands": planned,
        "expected_cells": len(planned),
        "passed_cells": 0,
        "failed_cells": 0,
        "timeout_cells": 0,
        "label_gate_failed_cells": 0,
        "ledger_gate_failed_cells": 0,
        "summary_md": "summary.md",
        "sha256_manifest": "sha256-manifest.txt",
    }
    summary["summary_md"] = os.path.join(out_dir, "summary.md")
    _write_summary_files(out_dir, summary, config)
    return summary


def _write_summary_files(out_dir, summary, config):
    summary_json_path = os.path.join(out_dir, "summary.json")
    summary["summary_md"] = os.path.join(out_dir, "summary.md")
    summary["out_json"] = config.get("out_json")
    write_json_atomic(summary_json_path, summary)
    out_json = config.get("out_json")
    if out_json and os.path.abspath(out_json) != os.path.abspath(
        summary_json_path
    ):
        write_json_atomic(out_json, summary)
    write_text_atomic(
        os.path.join(out_dir, "summary.md"),
        render_summary_md(summary),
    )
    return summary_json_path


def run_matrix(config):
    planned, planned_rounds = build_cell_plan(config)
    plan_errors = validate_planned_cells(planned, config)
    if plan_errors:
        raise RuntimeError(
            "invalid planned commands: " + "; ".join(plan_errors)
        )
    resource_preflight = collect_resource_preflight(config)
    out_dir = config["out_dir"]
    for sub in ("json", "logs", "npz", "plans", "descriptors", "ledgers"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    environment = collect_run_environment(config)
    write_environment_files(out_dir, environment)
    git_commit, git_dirty, git_dirty_files = get_git_state(True)
    generated_at = utc_now()
    write_planned_commands(
        out_dir, planned, config, generated_at_utc=generated_at
    )
    warnings = _env_warnings(environment, config)
    for warning in resource_preflight.get("warnings") or []:
        if warning not in warnings:
            warnings.append(warning)
    if not resource_preflight.get("python_version_ok", True):
        python_warning = (
            "python_version_warning: expected Python 3.12.x, got "
            f"{resource_preflight.get('python_version')}"
        )
        if python_warning not in warnings:
            warnings.append(python_warning)
    cells = []
    ledgers = []
    cell_by_id = {}
    data_by_id = {}
    ledger_by_id = {}
    ledger_gate_by_id = {}
    for planned_cell in planned:
        cell, data, ledger_gate = run_planned_cell(
            planned_cell, config, environment=environment,
            git_commit=git_commit,
        )
        cells.append(cell)
        cell_by_id[cell["cell_id"]] = cell
        data_by_id[cell["cell_id"]] = data
        ledger_gate_by_id[cell["cell_id"]] = ledger_gate
        if isinstance(ledger_gate.get("ledger"), dict):
            ledger_by_id[cell["cell_id"]] = ledger_gate["ledger"]
            summary = ledger_gate.get("ledger_summary") or {}
            counts = ledger_gate.get("counts") or {}
            rel_ledger = os.path.relpath(
                ledger_gate.get("ledger_path") or "", out_dir
            ).replace(os.sep, "/")
            ledgers.append({
                "cell_id": cell["cell_id"],
                "round": cell["round"],
                "module": cell["module"],
                "variant": cell["variant"],
                "path": cell["path"],
                "ledger_source": ledger_gate.get("ledger_source"),
                "ledger_path": rel_ledger,
                "ledger_path_abs": ledger_gate.get("ledger_path"),
                "ledger_sha256": ledger_gate.get("ledger_sha256"),
                "ledger_file_sha256": ledger_gate.get(
                    "ledger_file_sha256"
                ),
                "counts": counts,
                "gate_ok": bool(ledger_gate.get("ok")),
                "errors": list(ledger_gate.get("errors") or []),
            })
    warnings.extend(_timing_window_warnings(cells))
    differentials = []
    for round_number in range(1, int(config["rounds"]) + 1):
        for module in config["modules"]:
            planned_by_variant = {
                p["variant"]: p for p in planned
                if p["round"] == round_number and p["module"] == module
            }
            cell_by_variant = {
                cell["variant"]: cell for cell in cells
                if cell["round"] == round_number and cell["module"] == module
            }
            data_by_variant = {}
            ledger_by_variant = {}
            for variant, cell in cell_by_variant.items():
                data_by_variant[variant] = data_by_id.get(cell["cell_id"])
                ledger_by_variant[variant] = ledger_by_id.get(cell["cell_id"])
            for strategy in MANUAL_STRATEGIES:
                direct_variant = DIRECT_VARIANT_FOR_STRATEGY[strategy]
                kge_variant = KGE_MANUAL_VARIANT_FOR_STRATEGY[strategy]
                direct_planned = planned_by_variant.get(direct_variant)
                kge_planned = planned_by_variant.get(kge_variant)
                if direct_planned is None or kge_planned is None:
                    continue
                diff = build_differential_entry(
                    round_number, module,
                    f"manual_{strategy}",
                    "manual_same_strategy", strategy,
                    direct_planned, kge_planned,
                    cell_by_variant.get(direct_variant),
                    cell_by_variant.get(kge_variant),
                    ledger_by_variant.get(direct_variant),
                    ledger_by_variant.get(kge_variant),
                    config["differential_threshold"],
                    config["enable_npz"],
                )
                differentials.append(diff)
            auto_planned = planned_by_variant.get(AUTO_VARIANT)
            if auto_planned is not None:
                auto_cell = cell_by_variant.get(AUTO_VARIANT)
                auto_data = data_by_variant.get(AUTO_VARIANT)
                auto_diff = build_auto_differential_entry(
                    round_number, module, auto_planned, auto_cell,
                    auto_data, planned_by_variant, cell_by_variant,
                    ledger_by_variant,
                    config["differential_threshold"],
                    config["enable_npz"],
                )
                if auto_diff.get("skipped"):
                    warnings.append(
                        f"auto differential skipped at round={round_number} "
                        f"module={module}: {auto_diff.get('skip_reason')}"
                    )
                differentials.append(auto_diff)
    pairs, attribution, pair_gaps, pair_warnings = (
        build_pairs_and_attribution(config, cells)
    )
    warnings.extend(pair_warnings)
    gaps = build_cell_gaps(cells) + pair_gaps
    failures = _collect_failures(cells, differentials)
    passed_cells = sum(1 for cell in cells if cell.get("ok"))
    failed_cells = len(cells) - passed_cells
    timeout_cells = sum(
        1 for cell in cells if cell.get("status") == "timeout"
    )
    label_gate_failed = sum(
        1 for cell in cells
        if cell.get("status") == "label_gate_failed"
    )
    ledger_gate_failed = sum(
        1 for cell in cells
        if cell.get("status") == "ledger_gate_failed"
    )
    low_confidence_pairs = [
        pair.get("series")
        for pair in pairs
        if pair.get("low_confidence")
    ]
    if low_confidence_pairs:
        warnings.append(
            f"{len(low_confidence_pairs)} paired series are low_confidence "
            "(n<5 or n_samples<20); round-median p95 is not an iteration "
            "sample; single/few-round differences are not conclusive"
        )
    ok = bool(
        len(cells) == len(planned)
        and all(cell.get("ok") for cell in cells)
        and all(diff.get("ok") for diff in differentials)
        and not failures
    )
    summary = {
        "schema": SCHEMA_VERSION,
        "generated_at_utc": generated_at,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_dirty_files": git_dirty_files,
        "evidence_root": out_dir,
        "dry_run": False,
        "ok": ok,
        "config": config,
        "environment": environment,
        "resource_preflight": resource_preflight,
        "rounds": planned_rounds,
        "cells": cells,
        "ledgers": ledgers,
        "differentials": differentials,
        "pairs": pairs,
        "attribution": attribution,
        "gaps": gaps,
        "failures": failures,
        "warnings": warnings,
        "planned_commands": planned,
        "expected_cells": len(planned),
        "passed_cells": passed_cells,
        "failed_cells": failed_cells,
        "timeout_cells": timeout_cells,
        "label_gate_failed_cells": label_gate_failed,
        "ledger_gate_failed_cells": ledger_gate_failed,
        "differentials_ok": all(diff.get("ok") for diff in differentials),
        "summary_md": os.path.join(out_dir, "summary.md"),
        "sha256_manifest": os.path.join(
            out_dir, "sha256-manifest.txt"
        ),
        "out_json": config.get("out_json"),
    }
    _write_summary_files(out_dir, summary, config)
    write_sha256_manifest(out_dir)
    return summary


def _print_status(summary):
    payload = {
        "schema": summary.get("schema"),
        "ok": summary.get("ok"),
        "dry_run": summary.get("dry_run"),
        "evidence_root": summary.get("evidence_root"),
        "summary_json": os.path.join(
            summary.get("evidence_root") or "", "summary.json"
        ),
        "planned_commands_count": len(
            summary.get("planned_commands") or []
        ),
        "cells_count": len(summary.get("cells") or []),
        "failed_cells": summary.get("failed_cells"),
        "differentials_count": len(summary.get("differentials") or []),
        "failures_count": len(summary.get("failures") or []),
    }
    print(json.dumps(payload, ensure_ascii=False))


def main(argv=None):
    config, _parser = parse_config(argv)
    safety_errors = validate_out_dir_safety(
        config, strict_existing=not config["dry_run"]
    )
    if safety_errors:
        for err in safety_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 2
    if config["dry_run"]:
        try:
            summary = run_dry_run(config)
        except Exception as exc:  # noqa: BLE001
            print(
                f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr
            )
            return 1
        for warning in (
            (summary.get("resource_preflight") or {}).get("warnings") or []
        ):
            print(f"WARNING: {warning}", file=sys.stderr)
        _print_status(summary)
        return 0
    errors = preflight_resources(config)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 2
    out_dir = config["out_dir"]
    lock_handle = None
    try:
        os.makedirs(out_dir, exist_ok=True)
        if config["lock"]:
            lock_handle, lock_error = acquire_out_dir_lock(out_dir)
            if lock_error:
                print(f"ERROR: {lock_error}", file=sys.stderr)
                return 2
        summary = run_matrix(config)
        _print_status(summary)
        return 0 if summary.get("ok") else 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        release_out_dir_lock(lock_handle)


if __name__ == "__main__":
    sys.exit(main())
