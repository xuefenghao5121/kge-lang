#!/usr/bin/env python3
"""KGE+GE lowered OpenFold ScenarioPlan adapter (OF-GE-2x2 T3).

Consumes a validated ScenarioPlan JSON (or obtains one from the planner in the
same invocation), lowers it through kge_ge_lowering, and constructs GE ES
graphs from the resulting pure-data descriptors. This is the KGE+GE lowered
path only: it never imports legacy direct adapters and never performs Python
side strategy grouping or padding.
"""
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import kge_ge_lowering as lowering  # noqa: E402

TIMING_SCOPE = (
    "input/weight prep, lowering, graph construct, graph build, H2D, D2H and "
    "validation are outside steady; steady = run_graph_with_stream_async + synchronize"
)
PLANNER_COMPILE_CMD = (
    "g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \\\n"
    "  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli\n"
    "then pass --planner /tmp/openfold_kge_planner_cli (or build the default path)"
)


def _positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def _nonneg_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}")
    return parsed


def _parse_lengths(text):
    lengths = []
    for token in str(text).split(","):
        token = token.strip()
        if token == "":
            continue
        value = int(token)
        if value <= 0:
            raise ValueError(f"lengths must be positive integers, got {token!r}")
        lengths.append(value)
    if not lengths:
        raise ValueError("--lengths must contain at least one positive length")
    return lengths


def _load_ge_api():
    # GE's ES plugin loader logs informational lines to stdout at import time;
    # capture them so adapter stdout remains a parseable JSON document.
    with contextlib.redirect_stdout(io.StringIO()):
        from ge.es import GraphBuilder, nn as es_nn, math as es_math
        from ge.graph import DataType
    return GraphBuilder, es_nn, es_math, DataType


def _node_type(node):
    return getattr(node, "type", type(node).__name__)


def summarize_graph(graph):
    counts = {}
    for node in graph.get_all_nodes():
        node_type = _node_type(node)
        counts[node_type] = counts.get(node_type, 0) + 1
    return counts


def count_compute_nodes(node_summary):
    return sum(
        count for node_type, count in node_summary.items()
        if node_type not in ("Data", "Const", "NetOutput")
    )


def build_lowered_graph(batch_descriptor):
    """Build a GE ES Graph from one lowered batch descriptor.

    Returns (graph, input_names, output_names, node_summary). Does not create a
    Session or touch any device runtime.
    """
    GraphBuilder, es_nn, es_math, DataType = _load_ge_api()
    batch_id = batch_descriptor.get("batch_id", 0)
    builder = GraphBuilder(f"of_scenario_b{batch_id}")
    tensors = {}
    input_names = []
    for idx, spec in enumerate(batch_descriptor["graph_inputs"]):
        name = spec["name"]
        if name in tensors:
            raise RuntimeError(f"duplicate graph input name: {name}")
        tensor = builder.create_input(
            idx,
            name=name,
            data_type=DataType.DT_FLOAT,
            shape=[int(x) for x in spec["shape"]],
        )
        tensors[name] = tensor
        input_names.append(name)

    for op in batch_descriptor["ops"]:
        for sub in op.get("ge", []):
            sub_op = sub["op"]
            sub_inputs = []
            for name in sub.get("inputs", []):
                if name not in tensors:
                    raise RuntimeError(
                        f"role {op.get('role')}: undefined GE input {name!r}"
                    )
                sub_inputs.append(tensors[name])
            attrs = sub.get("attrs", {}) or {}
            if sub_op == "LayerNorm":
                if len(sub_inputs) != 3:
                    raise RuntimeError("LayerNorm expects 3 inputs")
                result = es_nn.LayerNorm(
                    sub_inputs[0], sub_inputs[1], sub_inputs[2],
                    begin_norm_axis=attrs.get("begin_norm_axis", -1),
                    begin_params_axis=attrs.get("begin_params_axis", -1),
                    epsilon=attrs.get("epsilon", 1e-5),
                ).y
            elif sub_op == "MatMulV2":
                if len(sub_inputs) == 3:
                    result = es_nn.MatMulV2(sub_inputs[0], sub_inputs[1], sub_inputs[2])
                elif len(sub_inputs) == 2:
                    result = es_nn.MatMulV2(sub_inputs[0], sub_inputs[1])
                else:
                    raise RuntimeError("MatMulV2 expects 2 or 3 inputs")
            elif sub_op == "BatchMatMulV2":
                if len(sub_inputs) != 2:
                    raise RuntimeError("BatchMatMulV2 expects 2 inputs")
                result = es_nn.BatchMatMulV2(sub_inputs[0], sub_inputs[1])
            elif sub_op == "Add":
                if len(sub_inputs) != 2:
                    raise RuntimeError("Add expects 2 inputs")
                result = es_math.Add(sub_inputs[0], sub_inputs[1])
            elif sub_op == "Mul":
                if len(sub_inputs) != 2:
                    raise RuntimeError("Mul expects 2 inputs")
                result = es_math.Mul(sub_inputs[0], sub_inputs[1])
            elif sub_op == "Relu":
                if len(sub_inputs) != 1:
                    raise RuntimeError("Relu expects 1 input")
                result = es_nn.Relu(sub_inputs[0])
            elif sub_op == "Sigmoid":
                if len(sub_inputs) != 1:
                    raise RuntimeError("Sigmoid expects 1 input")
                result = es_nn.Sigmoid(sub_inputs[0])
            elif sub_op == "SoftmaxV2":
                if len(sub_inputs) != 1:
                    raise RuntimeError("SoftmaxV2 expects 1 input")
                result = es_nn.SoftmaxV2(sub_inputs[0], axes=attrs.get("axes", [-1]))
            elif sub_op == "Reshape":
                if len(sub_inputs) != 1:
                    raise RuntimeError("Reshape expects 1 input")
                result = es_math.Reshape(sub_inputs[0], [int(x) for x in attrs["shape"]])
            elif sub_op == "Permute":
                if len(sub_inputs) != 1:
                    raise RuntimeError("Permute expects 1 input")
                result = es_math.Permute(sub_inputs[0], order=[int(x) for x in attrs["order"]])
            elif sub_op == "BroadcastTo":
                if len(sub_inputs) != 1:
                    raise RuntimeError("BroadcastTo expects 1 input")
                result = es_math.BroadcastTo(
                    sub_inputs[0], [int(x) for x in attrs["shape"]]
                )
            else:
                raise RuntimeError(f"unsupported GE sub-op: {sub_op!r}")
            outputs = sub.get("outputs", [])
            if len(outputs) != 1:
                raise RuntimeError(
                    f"role {op.get('role')}: expected exactly one GE output, got {outputs!r}"
                )
            if outputs[0] in tensors:
                raise RuntimeError(f"duplicate GE tensor name: {outputs[0]}")
            tensors[outputs[0]] = result
        op_output = op.get("output")
        if op_output not in tensors:
            raise RuntimeError(f"role {op.get('role')}: output {op_output!r} missing")

    output_names = [spec["name"] for spec in batch_descriptor["graph_outputs"]]
    output_tensors = []
    for name in output_names:
        if name not in tensors:
            raise RuntimeError(f"graph output {name!r} is not defined")
        output_tensors.append(tensors[name])
    graph = builder.build_and_reset(output_tensors)
    node_summary = summarize_graph(graph)
    return graph, input_names, output_names, node_summary


def _planner_params(module_key, c_z, c_hidden, heads, head_dim):
    if module_key == "attention":
        eff_hidden = c_hidden if c_hidden is not None else heads * head_dim
        return (
            {"c_z": c_z, "c_hidden": eff_hidden, "heads": heads, "head_dim": head_dim},
            {"c_z": c_z, "c_hidden": eff_hidden, "heads": heads, "head_dim": head_dim},
        )
    if module_key == "pair":
        eff_hidden = c_hidden if c_hidden is not None else 2 * c_z
        params = {"c_z": c_z, "c_hidden": eff_hidden}
        return params, dict(params)
    eff_hidden = c_hidden if c_hidden is not None else 8
    params = {"c_z": c_z, "c_hidden": eff_hidden}
    return params, dict(params)


def _effective_module_params(plan, module_key, args):
    params = dict(plan["module_params"])
    if module_key == "attention":
        if "c_hidden" not in params:
            if args.c_hidden is not None:
                params["c_hidden"] = args.c_hidden
            else:
                params["c_hidden"] = int(params.get("heads", args.heads)) * int(
                    params.get("head_dim", args.head_dim)
                )
    return params


def _parse_last_json(stdout):
    lines = [line.strip() for line in (stdout or "").splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("planner produced no stdout")
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"planner stdout last line is not valid JSON: {lines[-1][:200]!r}"
        ) from exc


def _l2_reverify(planner_path, plan_json_path, plan):
    proc = subprocess.run(
        [str(planner_path), "--plan-json", str(plan_json_path)],
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"L2 planner --plan-json failed: returncode={proc.returncode} "
            f"stderr_tail={(proc.stderr or '')[-2000:]!r}"
        )
    l2 = _parse_last_json(proc.stdout)
    if not isinstance(l2, dict):
        raise RuntimeError("L2 planner summary is not a JSON object")
    if l2.get("verified") != 1:
        raise RuntimeError(f"L2 planner reverify failed: verified={l2.get('verified')!r}")
    expected_fp = plan["fingerprints"]["content"]
    if l2.get("content_fingerprint") != expected_fp:
        raise RuntimeError(
            "L2 planner content fingerprint mismatch: "
            f"c++={l2.get('content_fingerprint')!r} python={expected_fp!r}"
        )
    return l2


def _acquire_plan(args, planner_path, template_type, lengths, planner_params):
    tmpdir = tempfile.mkdtemp(prefix="of_ge_plan_")
    tmp_path = os.path.join(tmpdir, "scenario_plan.json")
    try:
        if args.plan_json is not None:
            plan_path = args.plan_json
            t0 = time.perf_counter()
            plan = lowering.load_scenario_plan(plan_path)
            l2 = _l2_reverify(planner_path, plan_path, plan)
            plan_ms = (time.perf_counter() - t0) * 1000.0
            return plan, None, l2, plan_ms
        strategy = None if args.auto else lowering.DISPLAY_TO_PLANNER[args.manual_strategy]
        t0 = time.perf_counter()
        summary = lowering.run_planner(
            planner_path,
            template_type,
            lengths,
            strategy=strategy,
            dump_plan_json=tmp_path,
            module_params=planner_params,
        )
        for key in ("module", "strategy", "verified", "content_fingerprint"):
            if key not in summary:
                raise RuntimeError(f"planner summary missing required key {key!r}")
        if summary.get("verified") != 1:
            raise RuntimeError(f"planner reported verified={summary.get('verified')!r}")
        plan = lowering.load_scenario_plan(tmp_path)
        if summary["content_fingerprint"] != plan["fingerprints"]["content"]:
            raise RuntimeError(
                "planner summary content_fingerprint does not match dumped plan JSON"
            )
        if args.manual_strategy is not None:
            expected = lowering.DISPLAY_TO_PLANNER[args.manual_strategy]
            if summary.get("strategy") != expected or plan["strategy"] != expected:
                raise RuntimeError(
                    f"manual strategy mismatch: requested={expected!r} "
                    f"summary={summary.get('strategy')!r} plan={plan['strategy']!r}"
                )
        else:
            expected_mapped = lowering.PLANNER_TO_DISPLAY.get(plan["strategy"])
            if summary.get("mapped_strategy") != expected_mapped:
                raise RuntimeError(
                    f"auto strategy mapping mismatch: summary="
                    f"{summary.get('mapped_strategy')!r} plan={expected_mapped!r}"
                )
        plan_ms = (time.perf_counter() - t0) * 1000.0
        return plan, summary, None, plan_ms
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _planner_block(summary, l2, plan):
    if summary is not None:
        return {
            "module": summary.get("module", plan["module"]),
            "strategy": summary.get("strategy", plan["strategy"]),
            "mapped_strategy": summary.get(
                "mapped_strategy", lowering.PLANNER_TO_DISPLAY.get(plan["strategy"])
            ),
            "verified": int(
                summary.get("verified") == 1
                and plan.get("progressive_plan_verified") == 1
            ),
            "cold_plan_ms": summary.get("cold_plan_ms", 0.0),
            "cache_hit_median_ms": summary.get("cache_hit_median_ms", 0.0),
            "estimated_ms": summary.get("estimated_ms", 0.0),
            "content_fingerprint": plan["fingerprints"]["content"],
            "legacy_fingerprint": str(plan["fingerprints"].get("legacy_scenario")),
            "build_ms_by_strategy": summary.get("build_ms_by_strategy", {}),
            "verify_ms_by_strategy": summary.get("verify_ms_by_strategy", {}),
            "select_ms": summary.get("select_ms", 0.0),
        }
    return {
        "module": plan["module"],
        "strategy": plan["strategy"],
        "mapped_strategy": lowering.PLANNER_TO_DISPLAY.get(
            plan["strategy"], plan["strategy"]
        ),
        "verified": int(
            plan.get("progressive_plan_verified") == 1
            and (l2 or {}).get("verified") == 1
        ),
        "cold_plan_ms": (l2 or {}).get("cold_plan_ms", 0.0),
        "cache_hit_median_ms": (l2 or {}).get("cache_hit_median_ms", 0.0),
        "estimated_ms": (l2 or {}).get("estimated_ms", 0.0),
        "content_fingerprint": plan["fingerprints"]["content"],
        "legacy_fingerprint": str(plan["fingerprints"].get("legacy_scenario")),
        "build_ms_by_strategy": {},
        "verify_ms_by_strategy": {},
        "select_ms": (l2 or {}).get("select_ms", 0.0),
        "load_ms": (l2 or {}).get("load_ms", 0.0),
    }


def _run_device_lowered(descriptors, args, plan):
    """Reserved device execution entry point; never fabricates results.

    T3 host scope validates graph construction only. Actual NPU/GE Session
    execution (weights, H2D/D2H, validation, timing) remains part of the
    device validation checklist and requires a real NPU device.
    """
    try:
        import torch
        import torch_npu  # noqa: F401
        import acl  # noqa: F401
    except Exception as exc:
        raise RuntimeError(f"GE device execution unavailable: {exc}") from exc
    try:
        device_count = int(torch.npu.device_count())
    except Exception as exc:
        raise RuntimeError(f"GE device execution unavailable: {exc}") from exc
    if device_count <= 0:
        raise RuntimeError(
            "GE device execution unavailable: torch.npu.device_count()==0 "
            "(no NPU device present; refusing to fabricate timing/max_err)"
        )
    raise RuntimeError(
        "GE device execution for the lowered adapter is reserved for the device "
        "validation milestone (Session/weights/validation not run in host-only T3)"
    )


def _build_parser():
    parser = argparse.ArgumentParser(
        description="OpenFold KGE+GE lowered ScenarioPlan GE adapter"
    )
    parser.add_argument(
        "--module", required=True, choices=list(lowering.OPENFOLD_TEMPLATE_KEYS.keys())
    )
    parser.add_argument("--openfold-source", default="")
    parser.add_argument("--fixture", default="")
    parser.add_argument("--lengths", default="59,59,48,48,32,32")
    parser.add_argument("--c-z", type=_positive_int, default=16)
    parser.add_argument("--c-hidden", type=_positive_int, default=None)
    parser.add_argument("--heads", type=_positive_int, default=4)
    parser.add_argument("--head-dim", type=_positive_int, default=4)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument(
        "--manual-strategy",
        choices=list(lowering.DISPLAY_TO_PLANNER.keys()),
        default=None,
    )
    parser.add_argument("--plan-json", default=None)
    parser.add_argument(
        "--planner",
        default=os.path.join(ROOT, "cpp", "adapters", "ai4s", "openfold_kge_planner_cli"),
    )
    parser.add_argument("--warmup", type=_nonneg_int, default=2)
    parser.add_argument("--iters", type=_positive_int, default=5)
    parser.add_argument("--artifact-cache-dir", default="")
    parser.add_argument("--out-json", default="")
    parser.add_argument(
        "--build-only",
        action="store_true",
        help=(
            "Host-only dry run: acquire/lower plan and construct GE graphs without "
            "creating a Session or running device validation; emits validation_ok=0"
        ),
    )
    return parser


def _print_json_result(result, out_json):
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
    print(text)


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.plan_json is not None and not str(args.plan_json).strip():
        parser.error("--plan-json requires a non-empty path")
    if args.artifact_cache_dir:
        parser.error("--artifact-cache-dir: not supported yet")
    mode_count = int(bool(args.auto)) + int(args.manual_strategy is not None) + int(
        args.plan_json is not None
    )
    if mode_count != 1:
        parser.error(
            "exactly one of --auto, --manual-strategy, --plan-json is required"
        )
    try:
        lengths = _parse_lengths(args.lengths)
    except ValueError as exc:
        parser.error(f"--lengths: {exc}")
    if not args.build_only:
        if not args.fixture:
            parser.error("--fixture is required unless --build-only is specified")
        if not os.path.isfile(args.fixture):
            parser.error(f"--fixture path not found: {args.fixture}")
    planner_path = args.planner
    if not os.path.isfile(planner_path):
        print(f"planner binary not found: {planner_path}", file=sys.stderr)
        print("build it first:", file=sys.stderr)
        print(PLANNER_COMPILE_CMD, file=sys.stderr)
        return 2

    module_key = args.module
    template_type = lowering.OPENFOLD_TEMPLATE_KEYS[module_key]
    _output_params, planner_params = _planner_params(
        module_key, args.c_z, args.c_hidden, args.heads, args.head_dim
    )
    try:
        plan, summary, l2, plan_ms = _acquire_plan(
            args, planner_path, template_type, lengths, planner_params
        )
        if plan["module"] != template_type:
            raise RuntimeError(
                f"plan module {plan['module']!r} does not match --module "
                f"{module_key!r} ({template_type!r})"
            )
        module_params = _effective_module_params(plan, module_key, args)
        batches_meta = lowering.plan_batches(plan)
        descriptor = lowering.lower_openfold_scenario(plan)
        if len(batches_meta) != len(descriptor["batches"]):
            raise RuntimeError("plan_batches/lowering batch count mismatch")
        lowering_ms = descriptor["lowering_ms"]
        residues = [int(req["residue_length"]) for req in plan["requests"]]
        mode = (
            "auto" if args.auto
            else ("manual_strategy" if args.manual_strategy is not None else "plan_json")
        )
        planner_block = _planner_block(summary, l2, plan)
        plan_block = {
            "source": "planner" if summary is not None else "plan_json",
            "schema_version": plan["schema_version"],
            "progressive_plan_verified": plan["progressive_plan_verified"],
            "content_fingerprint": plan["fingerprints"]["content"],
            "legacy_fingerprint": str(plan["fingerprints"].get("legacy_scenario")),
            "instances": len(plan["instances"]),
            "primitives": len(plan["primitives"]),
            "groups": len(plan["groups"]),
            "plan_ms": round(plan_ms, 6),
            "gate": {
                "schema_ok": 1,
                "fingerprint_ok": 1,
                "structure_ok": 1,
                "c_reverify": "ok" if l2 is not None else "n/a",
            },
        }
        lowering_block = {
            "version": descriptor["version"],
            "ms": round(lowering_ms, 6),
            "strategy_inferred": descriptor["strategy_inferred"],
            "strategy_degenerate": bool(descriptor["strategy_degenerate"]),
            "batches": len(descriptor["batches"]),
            "ops_per_batch": [len(b["ops"]) for b in descriptor["batches"]],
            "unsupported": [],
        }

        built_batches = []
        for batch_descriptor in descriptor["batches"]:
            t0 = time.perf_counter()
            graph, input_names, output_names, node_summary = build_lowered_graph(
                batch_descriptor
            )
            construct_ms = (time.perf_counter() - t0) * 1000.0
            built_batches.append({
                "descriptor": batch_descriptor,
                "graph": graph,
                "input_names": input_names,
                "output_names": output_names,
                "node_summary": node_summary,
                "graph_construct_ms": construct_ms,
                "ge_nodes": count_compute_nodes(node_summary),
            })

        if not args.build_only:
            _run_device_lowered(descriptor["batches"], args, plan)

        strategy_key = descriptor["strategy_inferred"]
        group_details = []
        for built in built_batches:
            batch = built["descriptor"]
            group_details.append({
                "batch_id": batch["batch_id"],
                "N": batch["N"],
                "B": batch["B"],
                "instance_ids": batch["instance_ids"],
                "lengths": batch["lengths"],
                "lowering_ms": None,
                "graph_construct_ms": round(built["graph_construct_ms"], 4),
                "graph_build_ms": None,
                "input_h2d_ms": None,
                "cold_ms": None,
                "steady_median_ms": None,
                "steady_min_ms": None,
                "host_submit_ms_median": None,
                "sync_wait_ms_median": None,
                "d2h_ms": None,
                "validation_ms": None,
                "max_abs_err": None,
                "validation_ok": 0,
                "ge_nodes": built["ge_nodes"],
                "graph_input_names": built["input_names"],
                "graph_output_names": built["output_names"],
                "node_types": built["node_summary"],
            })
        results = {
            strategy_key: {
                "groups": len(built_batches),
                "e2e_ms_sum": None,
                "steady_median_ms_sum": None,
                "steady_min_ms_sum": None,
                "cold_ms_sum": None,
                "graph_build_ms_sum": None,
                "max_abs_err": None,
                "validation_ok": 0,
                "host_submit_ms_median_sum": None,
                "sync_wait_ms_median_sum": None,
                "lowering_ms_sum": round(lowering_ms, 6),
                "graph_construct_ms_sum": round(
                    sum(b["graph_construct_ms"] for b in built_batches), 4
                ),
                "input_h2d_ms_sum": None,
                "d2h_ms_sum": None,
                "validation_ms_sum": None,
                "group_details": group_details,
            }
        }
        result = {
            "backend": "ge",
            "path": "kge_ge_lowered",
            "module": plan["module"],
            "module_key": module_key,
            "precision": "fp32",
            "library": "openfold/alphafold fixture",
            "residue_lengths": residues,
            "module_params": module_params,
            "mode": mode,
            "kge_bound": 1,
            "manual_baseline": 0,
            "manual_strategy": args.manual_strategy,
            "auto_selected_strategy": (
                planner_block.get("mapped_strategy") if args.auto else None
            ),
            "planner": planner_block,
            "plan": plan_block,
            "lowering": lowering_block,
            "results": results,
            "plan_plus_steady_ms": None,
            "validation_ok": 0,
            "timing_scope": TIMING_SCOPE,
            "build_only": int(bool(args.build_only)),
        }
        _print_json_result(result, args.out_json)
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
