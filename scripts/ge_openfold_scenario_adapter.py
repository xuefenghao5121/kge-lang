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
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import types

import numpy as np

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import kge_ge_lowering as lowering  # noqa: E402
import ge_openfold_timing as timing  # noqa: E402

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


def _out_npz_dir(value):
    if value == "":
        return ""
    lowered = str(value).lower()
    if lowered.endswith(".npz"):
        raise argparse.ArgumentTypeError(
            "--out-npz is an output DIRECTORY for per-instance .npz files "
            "(it must not end with .npz)"
        )
    return str(value)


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


_GE_API = None


def _load_ge_api():
    global _GE_API
    if _GE_API is not None:
        return _GE_API
    # GE's ES plugin loader logs informational lines to stdout at import time;
    # capture them so adapter stdout remains a parseable JSON document.
    with contextlib.redirect_stdout(io.StringIO()):
        from ge.es import GraphBuilder, nn as es_nn, math as es_math
        from ge.graph import DataType
    _GE_API = (GraphBuilder, es_nn, es_math, DataType)
    return _GE_API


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
    lowering.validate_lowered_batch(batch_descriptor)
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
        t_total = time.perf_counter()
        if args.plan_json is not None:
            plan_path = args.plan_json
            t_load = time.perf_counter()
            plan = lowering.load_scenario_plan(plan_path)
            plan_load_ms = (time.perf_counter() - t_load) * 1000.0
            t_l2 = time.perf_counter()
            l2 = _l2_reverify(planner_path, plan_path, plan)
            l2_ms = (time.perf_counter() - t_l2) * 1000.0
            plan_ms = (time.perf_counter() - t_total) * 1000.0
            plan_timing = {
                "plan_ms": plan_ms,
                "planner_ms": l2_ms,
                "plan_load_ms": plan_load_ms,
                "l2_reverify_ms": l2_ms,
            }
            return plan, None, l2, plan_timing
        strategy = None if args.auto else lowering.DISPLAY_TO_PLANNER[args.manual_strategy]
        t_planner = time.perf_counter()
        summary = lowering.run_planner(
            planner_path,
            template_type,
            lengths,
            strategy=strategy,
            dump_plan_json=tmp_path,
            module_params=planner_params,
        )
        planner_ms = (time.perf_counter() - t_planner) * 1000.0
        for key in ("module", "strategy", "verified", "content_fingerprint"):
            if key not in summary:
                raise RuntimeError(f"planner summary missing required key {key!r}")
        if summary.get("verified") != 1:
            raise RuntimeError(f"planner reported verified={summary.get('verified')!r}")
        t_load = time.perf_counter()
        plan = lowering.load_scenario_plan(tmp_path)
        plan_load_ms = (time.perf_counter() - t_load) * 1000.0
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
        plan_ms = (time.perf_counter() - t_total) * 1000.0
        plan_timing = {
            "plan_ms": plan_ms,
            "planner_ms": planner_ms,
            "plan_load_ms": plan_load_ms,
            "l2_reverify_ms": None,
        }
        return plan, summary, None, plan_timing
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
            "estimated_by_strategy": summary.get("estimated_by_strategy", {}),
            "forced": int(summary.get("forced", 0)),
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
        "estimated_by_strategy": (l2 or {}).get("estimated_by_strategy", {}),
        "forced": int((l2 or {}).get("forced", 0)),
        "content_fingerprint": plan["fingerprints"]["content"],
        "legacy_fingerprint": str(plan["fingerprints"].get("legacy_scenario")),
        "build_ms_by_strategy": {},
        "verify_ms_by_strategy": {},
        "select_ms": (l2 or {}).get("select_ms", 0.0),
        "load_ms": (l2 or {}).get("load_ms", 0.0),
    }


PARAM_MAP = {
    "pair": {
        "g:ln": "ln_g",
        "beta:ln": "ln_b",
        "W:lin1": "W_l1",
        "b:lin1": "B_l1",
        "W:lin2": "W_l2",
        "b:lin2": "B_l2",
    },
    "triangle": {
        "g:ln_in": "ln_in_g",
        "beta:ln_in": "ln_in_b",
        "W:linear_a_g": "W_a_g_w",
        "b:linear_a_g": "B_a_g_w",
        "W:linear_a_p": "W_a_p_w",
        "b:linear_a_p": "B_a_p_w",
        "W:linear_b_g": "W_b_g_w",
        "b:linear_b_g": "B_b_g_w",
        "W:linear_b_p": "W_b_p_w",
        "b:linear_b_p": "B_b_p_w",
        "g:ln_out": "ln_out_g",
        "beta:ln_out": "ln_out_b",
        "W:linear_z": "W_lz",
        "b:linear_z": "B_lz",
        "W:linear_g": "W_lg",
        "b:linear_g": "B_lg",
    },
    "attention": {
        "g:ln": "ln_g",
        "beta:ln": "ln_b",
        "W:tri": "tri_w",
        "W:q": "q_w",
        "W:k": "k_w",
        "W:v": "v_w",
        "W:g": "g_w",
        "b:g": "g_b",
        "W:out": "o_w",
        "b:out": "o_b",
    },
    "evoformer_small": {
        "g:ln0": "ln0_g",
        "beta:ln0": "ln0_b",
        "g:ln1": "ln1_g",
        "beta:ln1": "ln1_b",
        "W:q": "q_w",
        "W:k": "k_w",
        "W:v": "v_w",
        "W:attn_out": "o_w",
        "b:attn_out": "o_b",
        "W:fc1": "fc1_w",
        "b:fc1": "fc1_b",
        "W:fc2": "fc2_w",
        "b:fc2": "fc2_b",
    },
}


def stub():
    if "attn_core_inplace_cuda" not in sys.modules:
        m = types.ModuleType("attn_core_inplace_cuda")
        m.forward = 1
        m.backward = 2
        sys.modules["attn_core_inplace_cuda"] = m


def fixture_base(fx, n_res, c_z):
    pos = np.asarray(fx["template_all_atom_positions"], dtype=np.float32)
    mask = np.asarray(fx["template_all_atom_mask"], dtype=np.float32)
    den = np.maximum(mask.sum(axis=2, keepdims=True), 1.0)
    emb = ((pos * mask[..., None]).sum(axis=2) / den).transpose(1, 0, 2).reshape(
        n_res, -1
    )
    if emb.shape[1] < 8:
        emb = np.pad(emb, ((0, 0), (0, 8 - emb.shape[1])))
    return np.concatenate(
        [
            np.broadcast_to(emb[:, :8][:, None, :], (n_res, n_res, 8)),
            np.broadcast_to(emb[:, -8:][None, :, :], (n_res, n_res, 8)),
        ],
        axis=-1,
    )[:, :, :c_z].astype(np.float32)


def _f32(tensor):
    return np.ascontiguousarray(
        tensor.detach().float().cpu().numpy(), dtype=np.float32
    )


def _build_reference_bundle(module_key, args, fx, lengths, module_params):
    """Build deterministic OpenFold CPU references and legacy-style weights."""
    import torch

    if args.openfold_source:
        source = str(args.openfold_source)
        if source not in sys.path:
            sys.path.insert(0, source)
    stub()
    n_fx = int(fx["aatype"].shape[0])
    c_z = int(module_params.get("c_z", args.c_z))
    base = fixture_base(fx, n_fx, c_z)
    zs = []
    refs = []
    if module_key == "pair":
        torch.manual_seed(0)
        from openfold.model.pair_transition import PairTransition
        model = PairTransition(c_z=c_z, n=2).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0, 0.02)
        ch = int(model.linear_1.weight.shape[0])
        plan_ch = int(module_params.get("c_hidden", ch))
        if plan_ch != ch:
            raise RuntimeError(
                f"module_params.c_hidden {plan_ch} does not match "
                f"PairTransition hidden {ch}"
            )
        with torch.no_grad():
            for length in lengths:
                z = torch.from_numpy(
                    np.ascontiguousarray(base[:length, :length, :])
                ).float().unsqueeze(0)
                zs.append(
                    np.ascontiguousarray(z[0].numpy(), dtype=np.float32)
                )
                refs.append(
                    np.ascontiguousarray(
                        model(z).detach().float().cpu()[0].numpy(),
                        dtype=np.float32,
                    )
                )
        params = {
            "ln_g": model.layer_norm.weight.detach().cpu().numpy(),
            "ln_b": model.layer_norm.bias.detach().cpu().numpy(),
            "W_l1": model.linear_1.weight.detach().float().cpu().numpy().T,
            "B_l1": model.linear_1.bias.detach().cpu().numpy(),
            "W_l2": model.linear_2.weight.detach().float().cpu().numpy().T,
            "B_l2": model.linear_2.bias.detach().cpu().numpy(),
        }
    elif module_key == "triangle":
        ch = int(module_params.get("c_hidden", 8))
        torch.manual_seed(0)
        from openfold.model.triangular_multiplicative_update import (
            TriangleMultiplicationOutgoing,
        )
        model = TriangleMultiplicationOutgoing(c_z=c_z, c_hidden=ch).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0, 0.02)
        model_ch = int(model.c_hidden)
        weight_ch = int(model.linear_a_p.weight.shape[0])
        if ch != model_ch or ch != weight_ch:
            raise RuntimeError(
                f"module_params.c_hidden {ch} does not match "
                f"TriangleMultiplicationUpdate c_hidden {model_ch} / weight {weight_ch}"
            )
        with torch.no_grad():
            for length in lengths:
                z = torch.from_numpy(
                    np.ascontiguousarray(base[:length, :length, :])
                ).float().unsqueeze(0)
                zs.append(
                    np.ascontiguousarray(z[0].numpy(), dtype=np.float32)
                )
                refs.append(
                    np.ascontiguousarray(
                        model(z).detach().float().cpu()[0].numpy(),
                        dtype=np.float32,
                    )
                )
        params = {
            "ln_in_g": _f32(model.layer_norm_in.weight),
            "ln_in_b": _f32(model.layer_norm_in.bias),
            "ln_out_g": _f32(model.layer_norm_out.weight),
            "ln_out_b": _f32(model.layer_norm_out.bias),
        }
        for name, obj in (
            ("a_g", model.linear_a_g),
            ("a_p", model.linear_a_p),
            ("b_g", model.linear_b_g),
            ("b_p", model.linear_b_p),
        ):
            params["W_" + name + "_w"] = _f32(obj.weight).T
            params["B_" + name + "_w"] = _f32(obj.bias)
        for name, obj in (("lz", model.linear_z), ("lg", model.linear_g)):
            params["W_" + name] = _f32(obj.weight).T
            params["B_" + name] = _f32(obj.bias)
    elif module_key == "attention":
        from openfold.model.triangular_attention import TriangleAttention
        heads = int(module_params.get("heads", args.heads))
        head_dim = int(module_params.get("head_dim", args.head_dim))
        torch.manual_seed(0)
        model = TriangleAttention(
            c_in=c_z, c_hidden=head_dim, no_heads=heads, starting=True
        ).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0, 0.02)
        with torch.no_grad():
            for length in lengths:
                z = np.ascontiguousarray(base[:length, :length, :])
                zs.append(z)
                out = (
                    model(
                        torch.from_numpy(z).unsqueeze(0),
                        torch.ones(1, length, length),
                    )
                    .float()
                    .numpy()
                    .reshape(length, length, c_z)
                )
                refs.append(np.ascontiguousarray(out, dtype=np.float32))
        sd = model.state_dict()
        params = {
            "ln_g": _f32(sd["layer_norm.weight"]),
            "ln_b": _f32(sd["layer_norm.bias"]),
            "tri_w": _f32(sd["linear.weight"]).T,
            "tri_z": np.zeros(heads, dtype=np.float32),
            "q_w": _f32(sd["mha.linear_q.weight"]).T / np.sqrt(head_dim),
            "k_w": _f32(sd["mha.linear_k.weight"]).T,
            "v_w": _f32(sd["mha.linear_v.weight"]).T,
            "v_z": np.zeros(heads * head_dim, dtype=np.float32),
            "g_w": _f32(sd["mha.linear_g.weight"]).T,
            "g_b": _f32(sd["mha.linear_g.bias"]),
            "o_w": _f32(sd["mha.linear_o.weight"]).T,
            "o_b": _f32(sd["mha.linear_o.bias"]),
        }
    elif module_key == "evoformer_small":
        from openfold.model.primitives import LayerNorm, Linear

        class SmallStack(torch.nn.Module):
            def __init__(self, c, ch):
                super().__init__()
                self.ln0 = LayerNorm(c)
                self.ln1 = LayerNorm(c)
                self.q = Linear(c, c, bias=False)
                self.k = Linear(c, c, bias=False)
                self.v = Linear(c, c, bias=False)
                self.o = Linear(c, c, bias=True)
                self.fc1 = Linear(c, ch, bias=True)
                self.fc2 = Linear(ch, c, bias=True)

            def forward(self, z, mask=None):
                batch, n_res, _, c = z.shape
                x = self.ln0(z)
                q = self.q(x).reshape(batch * n_res, n_res, c)
                k = self.k(x).reshape(batch * n_res, n_res, c)
                v = self.v(x).reshape(batch * n_res, n_res, c)
                sc = torch.matmul(q / (c ** 0.5), k.transpose(-1, -2))
                if mask is not None:
                    sc = sc + (1e9 * (mask - 1.0)).reshape(
                        batch * n_res, 1, n_res
                    )
                pr = torch.softmax(sc, dim=-1)
                ctx = torch.matmul(pr, v).reshape(batch, n_res, n_res, c)
                p1 = z + self.o(ctx)
                return p1 + self.fc2(torch.relu(self.fc1(self.ln1(p1))))

        ch = int(module_params.get("c_hidden", 8))
        torch.manual_seed(0)
        model = SmallStack(c_z, ch).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0, 0.02)
        with torch.no_grad():
            for length in lengths:
                z = np.ascontiguousarray(base[:length, :length, :])
                zs.append(z)
                out = (
                    model(
                        torch.from_numpy(z).unsqueeze(0),
                        torch.ones(1, length, length),
                    )
                    .float()
                    .numpy()
                    .reshape(length, length, c_z)
                )
                refs.append(np.ascontiguousarray(out, dtype=np.float32))
        sd = model.state_dict()

        def transpose(name):
            return _f32(sd[name]).T

        params = {
            "ln0_g": _f32(sd["ln0.weight"]),
            "ln0_b": _f32(sd["ln0.bias"]),
            "ln1_g": _f32(sd["ln1.weight"]),
            "ln1_b": _f32(sd["ln1.bias"]),
            "q_w": transpose("q.weight") / np.sqrt(c_z),
            "k_w": transpose("k.weight"),
            "v_w": transpose("v.weight"),
            "qz": np.zeros(c_z, dtype=np.float32),
            "o_w": transpose("o.weight"),
            "o_b": _f32(sd["o.bias"]),
            "fc1_w": transpose("fc1.weight"),
            "fc1_b": _f32(sd["fc1.bias"]),
            "fc2_w": transpose("fc2.weight"),
            "fc2_b": _f32(sd["fc2.bias"]),
        }
    else:
        raise RuntimeError(f"unsupported module_key {module_key!r}")
    return refs, zs, params


def _feed_for_batch(batch, params, zs, lengths, module_key):
    """Build positional GE feeds strictly following descriptor graph_inputs."""
    if module_key not in PARAM_MAP:
        raise RuntimeError(f"unsupported module_key {module_key!r} for feed mapping")
    b_dim = int(batch["B"])
    n_dim = int(batch["N"])
    instance_ids = [int(x) for x in batch["instance_ids"]]
    batch_lengths = [int(x) for x in batch["lengths"]]
    if len(instance_ids) != b_dim or len(batch_lengths) != b_dim:
        raise RuntimeError(
            f"batch dimensions B={b_dim} do not match instance_ids/lengths"
        )
    graph_inputs = batch.get("graph_inputs", [])
    z_spec = next(
        (spec for spec in graph_inputs if spec.get("name") == "z"), None
    )
    if z_spec is None:
        raise RuntimeError("descriptor graph_inputs missing 'z'")
    c_dim = int(z_spec["shape"][-1])
    padded = bool(batch.get("padded"))
    z_stack = []
    if padded:
        z_batch = np.zeros((b_dim, n_dim, n_dim, c_dim), dtype=np.float32)
        mask = np.zeros((b_dim, n_dim, n_dim), dtype=np.float32)
    else:
        z_batch = None
        mask = np.ones((b_dim, n_dim, n_dim), dtype=np.float32)
    for j, instance_id in enumerate(instance_ids):
        ref_idx = instance_id - 1
        if ref_idx < 0 or ref_idx >= len(lengths):
            raise RuntimeError(
                f"instance_id {instance_id} out of range for {len(lengths)} lengths"
            )
        length = batch_lengths[j]
        if int(lengths[ref_idx]) != length:
            raise RuntimeError(
                f"instance {instance_id}: length {lengths[ref_idx]} != "
                f"batch length {length}"
            )
        if length > n_dim:
            raise RuntimeError(
                f"instance {instance_id}: length {length} > batch N {n_dim}"
            )
        z_arr = np.asarray(zs[ref_idx], dtype=np.float32)
        if z_arr.shape != (length, length, c_dim):
            raise RuntimeError(
                f"instance {instance_id}: z shape {z_arr.shape} != "
                f"{(length, length, c_dim)}"
            )
        if padded:
            z_batch[j, :length, :length, :] = z_arr
            mask[j, :length, :length] = 1.0
        else:
            if length != n_dim:
                raise RuntimeError(
                    f"non-padded member {j}: length {length} != N {n_dim}"
                )
            z_stack.append(z_arr)
    if not padded:
        z_batch = np.ascontiguousarray(np.stack(z_stack, axis=0), dtype=np.float32)
    feeds = []
    for spec in graph_inputs:
        name = spec["name"]
        shape = [int(x) for x in spec["shape"]]
        if name == "z":
            arr = z_batch
        elif name in ("mask_c", "mask_ch"):
            arr = np.broadcast_to(mask[..., None], tuple(shape))
        elif name == "mask_bias":
            if module_key == "attention":
                arr = (1e9 * (mask - 1.0)).reshape(b_dim, n_dim, 1, 1, n_dim)
            elif module_key == "evoformer_small":
                arr = np.repeat(
                    (1e9 * (mask - 1.0)).reshape(b_dim * n_dim, 1, n_dim),
                    n_dim,
                    axis=1,
                )
            else:
                raise RuntimeError(
                    f"mask_bias input is not expected for module {module_key!r}"
                )
        else:
            mapping = PARAM_MAP[module_key]
            if name not in mapping:
                raise RuntimeError(
                    f"unmapped GE graph input {name!r} for module {module_key!r}"
                )
            key = mapping[name]
            if key not in params:
                raise RuntimeError(
                    f"missing reference parameter {key!r} for GE input {name!r}"
                )
            arr = params[key]
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if tuple(arr.shape) != tuple(shape):
            raise RuntimeError(
                f"GE input {name!r} feed shape {tuple(arr.shape)} != "
                f"descriptor shape {tuple(shape)}"
            )
        feeds.append(arr)
    return feeds


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise RuntimeError("median of empty timing list")
    if count % 2:
        return ordered[count // 2]
    return 0.5 * (ordered[count // 2 - 1] + ordered[count // 2])


def _require_device_runtime():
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
    return torch, acl


def _run_device_lowered(
    built_batches, args, module_key, module_params, lengths, strategy_key
):
    """Execute every lowered batch through a real GE Session and validate."""
    t_prepare = time.perf_counter()
    torch, acl = _require_device_runtime()
    import openfold_npz_artifacts as npz_artifacts
    from ge.ge_global import GeApi
    from ge.session import Session
    from ge_host_tensor import host_tensor_fast

    acl.init()
    acl.rt.set_device(0)
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    try:
        with open(args.fixture, "rb") as fh:
            fx = pickle.load(fh)
        refs, zs, params = _build_reference_bundle(
            module_key, args, fx, lengths, module_params
        )
        runtime_prepare_ms = (time.perf_counter() - t_prepare) * 1000.0
        metrics = {}
        artifact_entries = []
        for built in built_batches:
            batch = built["descriptor"]
            batch_id = int(batch["batch_id"])
            t0 = time.perf_counter()
            sess = Session({"ge.exec.deviceId": "0"})
            if sess.add_graph(0, built["graph"]) != 0:
                raise RuntimeError(
                    f"Session.add_graph failed for batch {batch_id}"
                )
            graph_build_ms = (time.perf_counter() - t0) * 1000.0
            stream = torch.npu.Stream()
            feeds = _feed_for_batch(batch, params, zs, lengths, module_key)
            if len(feeds) != len(built["input_names"]):
                raise RuntimeError(
                    f"batch {batch_id}: feed count {len(feeds)} != graph inputs "
                    f"{len(built['input_names'])}"
                )
            t0 = time.perf_counter()
            dev = [host_tensor_fast(arr) for arr in feeds]
            input_h2d_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            out = sess.run_graph_with_stream_async(
                0, stream.npu_stream, dev
            )
            stream.synchronize()
            cold_ms = (time.perf_counter() - t0) * 1000.0
            for _ in range(args.warmup):
                out = sess.run_graph_with_stream_async(
                    0, stream.npu_stream, dev
                )
                stream.synchronize()
            steady_times = []
            submit_times = []
            sync_times = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                out = sess.run_graph_with_stream_async(
                    0, stream.npu_stream, dev
                )
                t1 = time.perf_counter()
                stream.synchronize()
                t2 = time.perf_counter()
                submit_times.append((t1 - t0) * 1000.0)
                sync_times.append((t2 - t1) * 1000.0)
                steady_times.append((t2 - t0) * 1000.0)
            steady_median_ms = _median(steady_times)
            steady_min_ms = min(steady_times)
            host_submit_ms_median = _median(submit_times)
            sync_wait_ms_median = _median(sync_times)

            out_specs = batch.get("graph_outputs", [])
            if len(out_specs) == 0:
                raise RuntimeError(f"batch {batch_id}: graph_outputs is empty")
            if len(out) < len(out_specs):
                raise RuntimeError(
                    f"batch {batch_id}: Session returned {len(out)} outputs, "
                    f"expected {len(out_specs)}"
                )
            t0 = time.perf_counter()
            output_arrays = []
            for idx, spec in enumerate(out_specs):
                ov = out[idx]
                if hasattr(ov, "to_host"):
                    try:
                        ov = ov.to_host()
                    except Exception:
                        pass
                arr = np.asarray(
                    ov.data if hasattr(ov, "data") else ov, dtype=np.float32
                )
                out_shape = [int(x) for x in spec["shape"]]
                output_arrays.append(
                    np.ascontiguousarray(arr.reshape(out_shape), dtype=np.float32)
                )
            d2h_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            primary = output_arrays[0]
            members = []
            group_err = 0.0
            for j, instance_id in enumerate(batch["instance_ids"]):
                instance_id = int(instance_id)
                ref_idx = instance_id - 1
                length = int(batch["lengths"][j])
                if int(lengths[ref_idx]) != length:
                    raise RuntimeError(
                        f"batch {batch_id}: instance {instance_id} length "
                        f"{lengths[ref_idx]} != {length}"
                    )
                out_slice = primary[j, :length, :length, :]
                ref = refs[ref_idx]
                if tuple(out_slice.shape) != tuple(ref.shape):
                    raise RuntimeError(
                        f"batch {batch_id}: instance {instance_id} slice shape "
                        f"{tuple(out_slice.shape)} != reference {tuple(ref.shape)}"
                    )
                err = float(np.abs(out_slice - ref).max())
                err_ok = int(err <= 0.05)
                group_err = max(group_err, err)
                members.append(
                    (j, instance_id, length, out_slice, ref, err, err_ok)
                )
            validation_ok = int(all(member[6] for member in members))
            validation_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            if args.out_npz:
                for (j, instance_id, length, out_slice, ref, err, err_ok) in members:
                    artifact_entries.append(npz_artifacts.save_instance_npz(
                        args.out_npz,
                        strategy_key,
                        batch_id,
                        batch_id,
                        j,
                        instance_id,
                        length,
                        out_slice,
                        ref,
                        validation_ok=err_ok,
                        max_abs_err=err,
                    ))
            npz_write_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            del out, dev, stream, sess, ov
            session_teardown_ms = (time.perf_counter() - t0) * 1000.0
            metrics[batch_id] = {
                "graph_build_ms": graph_build_ms,
                "input_h2d_ms": input_h2d_ms,
                "cold_ms": cold_ms,
                "steady_median_ms": steady_median_ms,
                "steady_min_ms": steady_min_ms,
                "host_submit_ms_median": host_submit_ms_median,
                "sync_wait_ms_median": sync_wait_ms_median,
                "d2h_ms": d2h_ms,
                "validation_ms": validation_ms,
                "npz_write_ms": npz_write_ms,
                "session_teardown_ms": session_teardown_ms,
                "max_abs_err": group_err,
                "validation_ok": validation_ok,
            }
        npz_index_write_ms = None
        if args.out_npz:
            t0 = time.perf_counter()
            npz_artifacts.write_index(args.out_npz, artifact_entries)
            npz_index_write_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "runtime_prepare_ms": runtime_prepare_ms,
            "npz_index_write_ms": npz_index_write_ms,
        }
        return metrics, meta
    finally:
        try:
            GeApi.ge_finalize()
        except Exception:
            pass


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
    parser.add_argument("--plan-out", default=None)
    parser.add_argument("--descriptor-out", default=None)
    parser.add_argument(
        "--planner",
        default=os.path.join(ROOT, "cpp", "adapters", "ai4s", "openfold_kge_planner_cli"),
    )
    parser.add_argument("--warmup", type=_nonneg_int, default=2)
    parser.add_argument("--iters", type=_positive_int, default=5)
    parser.add_argument("--artifact-cache-dir", default="")
    parser.add_argument("--out-json", default="")
    parser.add_argument(
        "--out-npz",
        type=_out_npz_dir,
        default="",
        help=(
            "Output DIRECTORY for per-instance .npz artifacts and index.json "
            "(must not end with .npz); --build-only does not write artifacts"
        ),
    )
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


def _write_json_file(path, payload, flag):
    if path is None:
        return
    try:
        parent = os.path.dirname(os.path.abspath(str(path)))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"failed to write {flag} {path!r}: {exc}") from exc


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.plan_json is not None and not str(args.plan_json).strip():
        parser.error("--plan-json requires a non-empty path")
    if args.plan_out is not None and not str(args.plan_out).strip():
        parser.error("--plan-out requires a non-empty path")
    if args.descriptor_out is not None and not str(args.descriptor_out).strip():
        parser.error("--descriptor-out requires a non-empty path")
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
    adapter_start = time.perf_counter()
    try:
        plan, summary, l2, plan_timing = _acquire_plan(
            args, planner_path, template_type, lengths, planner_params
        )
        plan_ms = plan_timing["plan_ms"]
        if plan["module"] != template_type:
            raise RuntimeError(
                f"plan module {plan['module']!r} does not match --module "
                f"{module_key!r} ({template_type!r})"
            )
        _write_json_file(args.plan_out, plan, "--plan-out")
        module_params = _effective_module_params(plan, module_key, args)
        t0 = time.perf_counter()
        descriptor = lowering.lower_openfold_scenario(plan)
        lowering_total_ms = (time.perf_counter() - t0) * 1000.0
        descriptor_batches = descriptor.get("batches")
        if not isinstance(descriptor_batches, list) or not descriptor_batches:
            raise RuntimeError("lowered descriptor has no batches")
        # lower_openfold_scenario already runs validate_lowered_descriptor;
        # re-run it defensively so a partial/tampered descriptor can never
        # reach graph construction. This validation is outside the
        # host_prepare lowering_total_ms window.
        lowering.validate_lowered_descriptor(descriptor)
        _write_json_file(args.descriptor_out, descriptor, "--descriptor-out")
        lowering_ms = descriptor["lowering_ms"]
        desc_timing = (
            descriptor.get("timing_ms")
            if isinstance(descriptor.get("timing_ms"), dict) else {}
        )
        lowering_body_ms = desc_timing.get("lower_ms")
        if lowering_body_ms is None:
            lowering_body_ms = lowering_ms
        descriptor_validate_ms = desc_timing.get("descriptor_validate_ms")
        internal_load_plan_ms = desc_timing.get("load_plan_ms")
        internal_plan_batches_ms = desc_timing.get("plan_batches_ms")
        lowering_before_validate_ms = desc_timing.get(
            "lowering_before_validate_ms"
        )
        if lowering_before_validate_ms is None:
            lowering_before_validate_ms = lowering_ms
        residues = [int(req["residue_length"]) for req in plan["requests"]]
        plan_lengths = [None] * len(plan["requests"])
        for req in plan["requests"]:
            instance_id = int(req["instance_id"])
            if instance_id < 1 or instance_id > len(plan_lengths):
                raise RuntimeError(
                    f"plan request instance_id {instance_id} out of range"
                )
            plan_lengths[instance_id - 1] = int(req["residue_length"])
        if any(length is None for length in plan_lengths):
            raise RuntimeError(
                "plan requests do not cover consecutive instance ids"
            )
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
            "planner_ms": round(plan_timing["planner_ms"], 6),
            "plan_load_ms": round(plan_timing["plan_load_ms"], 6),
            "l2_reverify_ms": (
                round(plan_timing["l2_reverify_ms"], 6)
                if plan_timing.get("l2_reverify_ms") is not None else None
            ),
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
            "lowering_ms": round(lowering_body_ms, 6),
            "lowering_body_ms": round(lowering_body_ms, 6),
            "lowering_before_validate_ms": round(
                float(lowering_before_validate_ms), 6
            ),
            "plan_batches_ms": (
                round(float(internal_plan_batches_ms), 6)
                if internal_plan_batches_ms is not None else None
            ),
            "descriptor_validate_ms": (
                round(descriptor_validate_ms, 6)
                if descriptor_validate_ms is not None else None
            ),
            "internal_load_plan_ms": (
                round(internal_load_plan_ms, 6)
                if internal_load_plan_ms is not None else None
            ),
            "internal_plan_batches_ms": (
                round(internal_plan_batches_ms, 6)
                if internal_plan_batches_ms is not None else None
            ),
            "total_ms": round(lowering_total_ms, 6),
            "strategy_inferred": descriptor["strategy_inferred"],
            "strategy_degenerate": bool(descriptor["strategy_degenerate"]),
            "batches": len(descriptor_batches),
            "ops_per_batch": [len(b["ops"]) for b in descriptor_batches],
            "unsupported": [],
        }

        t0 = time.perf_counter()
        _load_ge_api()
        ge_es_import_ms = (time.perf_counter() - t0) * 1000.0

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

        strategy_key = descriptor["strategy_inferred"]
        device_metrics = {}
        device_meta = {}
        if not args.build_only:
            device_metrics, device_meta = _run_device_lowered(
                built_batches, args, module_key, module_params, plan_lengths,
                strategy_key,
            )
        adapter_end = time.perf_counter()
        runtime_prepare_ms = (
            device_meta.get("runtime_prepare_ms", 0.0)
            if device_metrics else 0.0
        )
        adapter_e2e_ms = max(
            0.0,
            (adapter_end - adapter_start) * 1000.0
            - float(runtime_prepare_ms)
            - float(ge_es_import_ms),
        )
        group_details = []
        for built in built_batches:
            batch = built["descriptor"]
            padding = timing.padding_fields(
                batch["lengths"], batch["B"], batch["N"]
            )
            detail = {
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
                "npz_write_ms": None,
                "session_teardown_ms": None,
                "max_abs_err": None,
                "validation_ok": 0,
                "ge_nodes": built["ge_nodes"],
                "graph_input_names": built["input_names"],
                "graph_output_names": built["output_names"],
                "node_types": built["node_summary"],
                "padding_elements": padding["padding_elements"],
                "valid_elements": padding["valid_elements"],
                "padding_ratio": padding["padding_ratio"],
            }
            metrics = device_metrics.get(int(batch["batch_id"]))
            if metrics is not None:
                detail.update({
                    "graph_build_ms": round(metrics["graph_build_ms"], 4),
                    "input_h2d_ms": round(metrics["input_h2d_ms"], 4),
                    "cold_ms": round(metrics["cold_ms"], 4),
                    "steady_median_ms": round(metrics["steady_median_ms"], 4),
                    "steady_min_ms": round(metrics["steady_min_ms"], 4),
                    "host_submit_ms_median": round(
                        metrics["host_submit_ms_median"], 4
                    ),
                    "sync_wait_ms_median": round(
                        metrics["sync_wait_ms_median"], 4
                    ),
                    "d2h_ms": round(metrics["d2h_ms"], 4),
                    "validation_ms": round(metrics["validation_ms"], 4),
                    "npz_write_ms": round(metrics["npz_write_ms"], 4),
                    "session_teardown_ms": round(
                        metrics["session_teardown_ms"], 4
                    ),
                    "max_abs_err": metrics["max_abs_err"],
                    "validation_ok": int(metrics["validation_ok"]),
                })
            group_details.append(detail)
        padding_totals = timing.aggregate_padding(group_details)
        if device_metrics:
            ordered_metrics = [
                device_metrics[int(built["descriptor"]["batch_id"])]
                for built in built_batches
            ]
            steady_sum = sum(
                metric["steady_median_ms"] for metric in ordered_metrics
            )
            result_entry = {
                "groups": len(built_batches),
                "e2e_ms_sum": round(steady_sum, 4),
                "steady_median_ms_sum": round(steady_sum, 4),
                "steady_min_ms_sum": round(
                    sum(metric["steady_min_ms"] for metric in ordered_metrics), 4
                ),
                "cold_ms_sum": round(
                    sum(metric["cold_ms"] for metric in ordered_metrics), 4
                ),
                "graph_build_ms_sum": round(
                    sum(metric["graph_build_ms"] for metric in ordered_metrics), 4
                ),
                "max_abs_err": max(
                    metric["max_abs_err"] for metric in ordered_metrics
                ),
                "validation_ok": int(all(
                    metric["validation_ok"] for metric in ordered_metrics
                )),
                "host_submit_ms_median_sum": round(
                    sum(
                        metric["host_submit_ms_median"]
                        for metric in ordered_metrics
                    ), 4
                ),
                "sync_wait_ms_median_sum": round(
                    sum(
                        metric["sync_wait_ms_median"]
                        for metric in ordered_metrics
                    ), 4
                ),
                "lowering_ms_sum": round(lowering_ms, 6),
                "graph_construct_ms_sum": round(
                    sum(b["graph_construct_ms"] for b in built_batches), 4
                ),
                "input_h2d_ms_sum": round(
                    sum(metric["input_h2d_ms"] for metric in ordered_metrics), 4
                ),
                "d2h_ms_sum": round(
                    sum(metric["d2h_ms"] for metric in ordered_metrics), 4
                ),
                "validation_ms_sum": round(
                    sum(metric["validation_ms"] for metric in ordered_metrics), 4
                ),
                "session_teardown_ms_sum": round(
                    sum(
                        metric["session_teardown_ms"]
                        for metric in ordered_metrics
                    ), 4
                ),
                "npz_write_ms_sum": round(
                    sum(metric["npz_write_ms"] for metric in ordered_metrics), 4
                ),
                "npz_index_write_ms": (
                    round(device_meta["npz_index_write_ms"], 4)
                    if device_meta.get("npz_index_write_ms") is not None
                    else None
                ),
                "adapter_e2e_ms": round(adapter_e2e_ms, 4),
                "padding_elements": padding_totals["padding_elements"],
                "valid_elements": padding_totals["valid_elements"],
                "padding_ratio": padding_totals["padding_ratio"],
                "group_details": group_details,
            }
        else:
            result_entry = {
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
                "session_teardown_ms_sum": None,
                "npz_write_ms_sum": None,
                "npz_index_write_ms": None,
                "adapter_e2e_ms": round(adapter_e2e_ms, 4),
                "padding_elements": padding_totals["padding_elements"],
                "valid_elements": padding_totals["valid_elements"],
                "padding_ratio": padding_totals["padding_ratio"],
                "group_details": group_details,
            }
        results = {strategy_key: result_entry}
        validation_ok = int(all(
            entry["validation_ok"] for entry in results.values()
        ))
        plan_plus_steady_ms = None
        if device_metrics:
            plan_plus_steady_ms = round(
                plan_block["plan_ms"]
                + results[strategy_key]["steady_median_ms_sum"],
                4,
            )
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
            "progressive_plan_verified": int(
                plan.get("progressive_plan_verified", 0)
            ),
            "manual_strategy": args.manual_strategy,
            "auto_selected_strategy": (
                planner_block.get("mapped_strategy") if args.auto else None
            ),
            "planner": planner_block,
            "plan": plan_block,
            "lowering": lowering_block,
            "results": results,
            "plan_plus_steady_ms": plan_plus_steady_ms,
            "validation_ok": validation_ok,
            "timing_scope": TIMING_SCOPE,
            "build_only": int(bool(args.build_only)),
            "ge_es_import_ms": round(ge_es_import_ms, 4),
            "adapter_e2e_ms": round(adapter_e2e_ms, 4),
        }
        _print_json_result(result, args.out_json)
        if args.build_only:
            return 0
        return 0 if validation_ok else 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
