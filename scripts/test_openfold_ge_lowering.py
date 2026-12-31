#!/usr/bin/env python3
"""Host-only tests for OpenFold ScenarioPlan JSON -> GE lowering descriptors (T2)."""
import argparse
import ast
import copy
import json
import os
import pathlib
import shutil
import sys
import tempfile
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import kge_ge_lowering as lowering  # noqa: E402

MODULES = [
    "PairTransition",
    "TriangleMultiplicativeUpdate",
    "OpenFoldTriangleAttention",
    "EvoformerSmallStack",
]
STRATEGIES = ["individual", "grouped", "padded"]
FIXTURE_LENGTHS = [59, 59, 48, 48, 32, 32]
PLANNER_COMPILE_CMD = (
    "g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \\\n"
    "  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli"
)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def module_params_for(module):
    if module == "OpenFoldTriangleAttention":
        return {"c_z": 16, "heads": 4, "head_dim": 4}
    if module == "PairTransition":
        return {"c_z": 16, "c_hidden": 32}
    return {"c_z": 16, "c_hidden": 8}


def canonical_core(doc):
    core = {
        k: v for k, v in doc.items()
        if k not in ("source", "fingerprints", "timing_ms", "progressive_plan_verified")
    }
    return json.dumps(core, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def recompute_content(doc):
    out = copy.deepcopy(doc)
    out["fingerprints"]["content"] = lowering.fnv1a64_text(canonical_core(out))
    return out


def dump_json(path, doc):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return path


def generate_plan(planner, tmpdir, module, lengths, strategy, tag):
    path = os.path.join(tmpdir, f"{tag}.json")
    summary = lowering.run_planner(
        planner,
        module,
        lengths,
        strategy=strategy,
        dump_plan_json=path,
        module_params=module_params_for(module),
    )
    check(summary.get("strategy") == strategy,
          f"{tag}: summary strategy {summary.get('strategy')!r} != {strategy!r}")
    check(summary.get("mapped_strategy") == lowering.PLANNER_TO_DISPLAY[strategy],
          f"{tag}: mapped_strategy mismatch")
    check(summary.get("forced") == 1, f"{tag}: expected forced=1 from --strategy")
    check(os.path.isfile(path), f"{tag}: planner did not dump {path}")
    doc = lowering.load_scenario_plan(path)
    check(summary.get("content_fingerprint") == doc["fingerprints"]["content"],
          f"{tag}: summary content_fingerprint != dumped JSON content")
    return path, summary, doc


def test_p1_load_and_fingerprint(planner, tmpdir):
    plans = {}
    for module in MODULES:
        for strategy in STRATEGIES:
            tag = f"p1_{module}_{strategy}"
            path, summary, doc = generate_plan(
                planner, tmpdir, module, FIXTURE_LENGTHS, strategy, tag
            )
            canonical = canonical_core(doc)
            check(lowering.fnv1a64_text(canonical) == doc["fingerprints"]["content"],
                  f"{tag}: Python FNV mismatch")
            # load path and dict forms both normalize successfully.
            from_path = lowering.load_scenario_plan(path)
            from_dict = lowering.load_scenario_plan(doc)
            check(from_path == doc and from_dict == doc,
                  f"{tag}: load_scenario_plan normalization mismatch")
            check(doc["module_params"] == module_params_for(module),
                  f"{tag}: planner module_params mismatch {doc['module_params']}")
            plans[(module, strategy)] = (path, summary, doc)

    # Fail-closed loader gates (content, verification, structure, operands).
    base = copy.deepcopy(plans[("OpenFoldTriangleAttention", "individual")][2])
    tampered = copy.deepcopy(base)
    tampered["primitives"][0]["attrs"]["normalized_shape"] = "Ch"
    try:
        lowering.load_scenario_plan(tampered)
        raise AssertionError("expected PlanJsonError for content tamper")
    except lowering.PlanJsonError as exc:
        check("content fingerprint mismatch" in str(exc), f"unexpected message: {exc}")

    no_verify = copy.deepcopy(base)
    no_verify["verify"] = {"ok": False, "reason": "forced_failure"}
    try:
        lowering.load_scenario_plan(no_verify)
        raise AssertionError("expected PlanJsonError for verify.ok=false")
    except lowering.PlanJsonError as exc:
        check("forced_failure" in str(exc), f"verify reason missing: {exc}")

    unverified = copy.deepcopy(base)
    unverified["progressive_plan_verified"] = 0
    try:
        lowering.load_scenario_plan(unverified)
        raise AssertionError("expected PlanJsonError for progressive_plan_verified=0")
    except lowering.PlanJsonError:
        pass

    bad_schema = copy.deepcopy(base)
    bad_schema["schema_version"] = 2
    try:
        lowering.load_scenario_plan(recompute_content(bad_schema))
        raise AssertionError("expected PlanJsonError for schema_version=2")
    except lowering.PlanJsonError:
        pass

    bad_deps = copy.deepcopy(base)
    bad_deps["primitives"][1]["deps"] = [999]
    try:
        lowering.load_scenario_plan(recompute_content(bad_deps))
        raise AssertionError("expected PlanStructureError for deps out of range")
    except lowering.PlanStructureError as exc:
        check("deps[0]" in str(exc) or "out of range" in str(exc), str(exc))

    bad_cycle = copy.deepcopy(base)
    bad_cycle["primitives"][0]["deps"] = [1]
    try:
        lowering.load_scenario_plan(recompute_content(bad_cycle))
        raise AssertionError("expected PlanStructureError for dependency cycle")
    except lowering.PlanStructureError as exc:
        check("cycle" in str(exc), str(exc))

    bad_operand = copy.deepcopy(base)
    bad_operand["primitives"][1]["inputs"] = ["not_x_norm"]
    try:
        lowering.load_scenario_plan(recompute_content(bad_operand))
        raise AssertionError("expected PlanStructureError for operand name mismatch")
    except lowering.PlanStructureError as exc:
        check("primitives[1].inputs[0]" in str(exc), str(exc))

    bad_cover = copy.deepcopy(base)
    bad_cover["groups"] = bad_cover["groups"][:-1]
    try:
        lowering.load_scenario_plan(recompute_content(bad_cover))
        raise AssertionError("expected PlanStructureError for coverage mismatch")
    except lowering.PlanStructureError as exc:
        check("coverage mismatch" in str(exc), str(exc))

    print("PASS P1 load/fingerprint: plans=12 python_fnv=1 fail_closed_gates=ok")
    return plans


def test_p2_plan_batches(plans):
    total_batches = 0
    for (module, strategy), (_path, _summary, doc) in sorted(plans.items()):
        batches = lowering.plan_batches(doc)
        n_inst = len(doc["instances"])
        n_prim = len(doc["primitives"])
        check(n_prim % n_inst == 0,
              f"{module}/{strategy}: primitives not divisible by instances")
        layers = n_prim // n_inst
        check(len(doc["groups"]) % layers == 0,
              f"{module}/{strategy}: groups not divisible by template layers")
        check(len(batches) == len(doc["groups"]) // layers,
              f"{module}/{strategy}: batch count {len(batches)} != groups/layers")
        expected_strategy = lowering.PLANNER_TO_DISPLAY[strategy]
        for batch in batches:
            check(set(batch) == {
                "batch_id", "instance_ids", "B", "N", "lengths", "padded", "strategy"
            }, f"{module}/{strategy}: unexpected batch keys {sorted(batch)}")
            check(batch["strategy"] == expected_strategy,
                  f"{module}/{strategy}: batch strategy {batch['strategy']} != "
                  f"{expected_strategy}")
            check(batch["B"] == len(batch["instance_ids"]) == len(batch["lengths"]),
                  f"{module}/{strategy}: inconsistent batch lengths")
            check(batch["N"] > 0, f"{module}/{strategy}: invalid N")
        total_batches += len(batches)
    print(f"PASS P2 plan_batches: strategy_consistent=1 batches_total={total_batches}")


def test_p3_lower(plans):
    lowered = {}
    total_batches = 0
    total_ops = 0
    for (module, strategy), (path, _summary, doc) in sorted(plans.items()):
        desc = lowering.lower_openfold_scenario(doc)
        desc_path = lowering.lower_openfold_scenario(path)
        check(desc["version"] == lowering.OPENFOLD_LOWERING_VERSION,
              f"{module}/{strategy}: wrong lowering version")
        check(desc["backend"] == "ge" and desc["precision"] == "fp32" and
              desc["source"] == "kge_scenario_plan",
              f"{module}/{strategy}: descriptor header mismatch")
        check(desc["module"] == module and desc["strategy"] == strategy,
              f"{module}/{strategy}: module/strategy mismatch")
        check(desc["content_fingerprint"] == doc["fingerprints"]["content"],
              f"{module}/{strategy}: content fingerprint mismatch")
        check("unsupported" not in desc, f"{module}/{strategy}: unsupported placeholder")
        check("batches" in desc and desc["batches"], f"{module}/{strategy}: no batches")
        check(len(desc["batches"]) == len(desc_path["batches"]) ==
              len(lowering.plan_batches(doc)),
              f"{module}/{strategy}: batch count mismatch")
        layers = len(doc["primitives"]) // len(doc["instances"])
        for batch in desc["batches"]:
            check("unsupported" not in batch, f"{module}/{strategy}: batch unsupported")
            check(len(batch["ops"]) == layers,
                  f"{module}/{strategy}: ops count {len(batch['ops'])} != {layers}")
            for seq, op in enumerate(batch["ops"]):
                check(op["seq"] == seq, f"{module}/{strategy}: non-sequential op")
                check(all(k in op for k in ("prim", "op_kind", "role", "shape", "ge")),
                      f"{module}/{strategy}: op missing descriptor fields")
            total_ops += len(batch["ops"])
        total_batches += len(desc["batches"])
        json.dumps(desc)  # must be JSON-serializable
        lowered[(module, strategy)] = desc
    print(f"PASS P3 lower: plans=12 batches={total_batches} ops={total_ops} "
          "json_serializable=1 unsupported=0")
    return lowered


def _role_shapes(batch):
    return {op["role"]: op["shape"] for op in batch["ops"]}


def test_p4_shapes(lowered):
    # Pair: lin1 -> [B,N,N,Ch], lin2 -> [B,N,N,C]
    pair = _role_shapes(lowered[("PairTransition", "padded")]["batches"][0])
    check(pair["ln"] == [6, 59, 59, 16], f"pair ln shape {pair['ln']}")
    check(pair["lin1"] == [6, 59, 59, 32], f"pair lin1 shape {pair['lin1']}")
    check(pair["relu"] == [6, 59, 59, 32], f"pair relu shape {pair['relu']}")
    check(pair["lin2"] == [6, 59, 59, 16], f"pair lin2 shape {pair['lin2']}")

    # Triangle: permute dims and combine_matmul -> [B,Ch,N,N]
    tri = _role_shapes(
        lowered[("TriangleMultiplicativeUpdate", "padded")]["batches"][0]
    )
    expected_tri = {
        "ln_in": [6, 59, 59, 16],
        "linear_a_g": [6, 59, 59, 8],
        "sigmoid_a": [6, 59, 59, 8],
        "linear_a_p": [6, 59, 59, 8],
        "mul_a": [6, 59, 59, 8],
        "perm_a": [6, 8, 59, 59],
        "linear_b_g": [6, 59, 59, 8],
        "sigmoid_b": [6, 59, 59, 8],
        "linear_b_p": [6, 59, 59, 8],
        "mul_b": [6, 59, 59, 8],
        "perm_b": [6, 8, 59, 59],
        "combine_matmul": [6, 8, 59, 59],
        "perm_p": [6, 59, 59, 8],
        "ln_out": [6, 59, 59, 8],
        "linear_z": [6, 59, 59, 16],
        "linear_g": [6, 59, 59, 16],
        "sigmoid_g": [6, 59, 59, 16],
        "final_mul": [6, 59, 59, 16],
    }
    for role, expected in expected_tri.items():
        check(tri.get(role) == expected,
              f"triangle {role} shape {tri.get(role)} != {expected}")

    # Attention: semantic shapes derived from attrs/ops (B=6,N=59,C=16,H=4,D=4).
    attn = _role_shapes(
        lowered[("OpenFoldTriangleAttention", "padded")]["batches"][0]
    )
    expected_attn = {
        "ln": [6, 59, 59, 16],
        "tri": [6, 59, 59, 4],
        "q": [6, 59, 59, 16],
        "k": [6, 59, 59, 16],
        "v": [6, 59, 59, 16],
        "g": [6, 59, 59, 16],
        "q_heads": [6, 59, 59, 4, 4],
        "k_heads": [6, 59, 59, 4, 4],
        "v_heads": [6, 59, 59, 4, 4],
        "q_t": [6, 59, 4, 59, 4],
        "k_t": [6, 59, 4, 59, 4],
        "k_tt": [6, 59, 4, 4, 59],
        "qk": [6, 59, 4, 59, 59],
        "tri_bias": [6, 4, 59, 59],
        "tri_bias_view": [6, 1, 4, 59, 59],
        "mask_input": [6, 59, 1, 1, 59],
        "mask_add": [6, 59, 4, 59, 59],
        "tri_add": [6, 59, 4, 59, 59],
        "softmax": [6, 59, 4, 59, 59],
        "v_t": [6, 59, 4, 59, 4],
        "av": [6, 59, 4, 59, 4],
        "out_t": [6, 59, 59, 4, 4],
        "out_flat": [6, 59, 59, 16],
        "g_heads": [6, 59, 59, 4, 4],
        "sigmoid_g": [6, 59, 59, 4, 4],
        "gate": [6, 59, 59, 4, 4],
        "gated_flat": [6, 59, 59, 16],
        "out": [6, 59, 59, 16],
    }
    check(len(attn) == 28, f"attention role count {len(attn)}")
    for role, expected in expected_attn.items():
        check(attn.get(role) == expected,
              f"attention {role} shape {attn.get(role)} != {expected}")

    # Evoformer: semantic shapes (B=6,N=59,C=16,Ch=8).
    evo = _role_shapes(
        lowered[("EvoformerSmallStack", "padded")]["batches"][0]
    )
    expected_evo = {
        "ln0": [6, 59, 59, 16],
        "q": [6, 59, 59, 16],
        "k": [6, 59, 59, 16],
        "v": [6, 59, 59, 16],
        "q_seq": [354, 59, 16],
        "k_seq": [354, 59, 16],
        "v_seq": [354, 59, 16],
        "k_t": [354, 16, 59],
        "qk": [354, 59, 59],
        "mask_input": [354, 59, 59],
        "mask_add": [354, 59, 59],
        "softmax": [354, 59, 59],
        "pv": [354, 59, 16],
        "ctx": [6, 59, 59, 16],
        "attn_out": [6, 59, 59, 16],
        "res1": [6, 59, 59, 16],
        "ln1": [6, 59, 59, 16],
        "fc1": [6, 59, 59, 8],
        "relu": [6, 59, 59, 8],
        "fc2": [6, 59, 59, 16],
        "res2": [6, 59, 59, 16],
    }
    check(len(evo) == 21, f"evo role count {len(evo)}")
    for role, expected in expected_evo.items():
        check(evo.get(role) == expected,
              f"evo {role} shape {evo.get(role)} != {expected}")

    print("PASS P4 shapes: pair=4 triangle=18 attention=28 evo=21 semantic=1")


def test_p5_topology_and_masks(lowered):
    total_checked = 0
    for (module, strategy), desc in sorted(lowered.items()):
        for batch in desc["batches"]:
            graph_input_names = [gi["name"] for gi in batch["graph_inputs"]]
            check(len(graph_input_names) == len(set(graph_input_names)),
                  f"{module}/{strategy}: duplicate graph input names")
            for gi in batch["graph_inputs"]:
                check(all(k in gi for k in ("name", "role", "shape", "dtype")),
                      f"{module}/{strategy}: graph input missing fields")
                check(isinstance(gi["shape"], list) and
                      all(isinstance(x, int) and x > 0 for x in gi["shape"]),
                      f"{module}/{strategy}: invalid graph input shape {gi}")
            defined = set(graph_input_names)
            for seq, op in enumerate(batch["ops"]):
                check(op["seq"] == seq, f"{module}/{strategy}: seq mismatch")
                for sub in op["ge"]:
                    check(isinstance(sub.get("inputs"), list) and
                          isinstance(sub.get("outputs"), list),
                          f"{module}/{strategy}/{op['role']}: invalid ge descriptor")
                    for name in sub["inputs"]:
                        check(name in defined,
                              f"{module}/{strategy}/{op['role']}: undefined input {name}")
                    for name in sub["outputs"]:
                        check(name not in defined,
                              f"{module}/{strategy}/{op['role']}: duplicate output {name}")
                        defined.add(name)
                check(op["output"] in defined,
                      f"{module}/{strategy}/{op['role']}: output not defined")
            for out in batch["graph_outputs"]:
                check(out["name"] in defined,
                      f"{module}/{strategy}: graph output {out['name']} undefined")
                check(len(out["instance_slices"]) == batch["B"],
                      f"{module}/{strategy}: instance_slices count mismatch")
            total_checked += 1

    # Evo res1 second operand is template input pair_tensor -> graph input z;
    # ln0 first operand is also z.
    evo_batch = lowered[("EvoformerSmallStack", "padded")]["batches"][0]
    evo_inputs = {gi["name"]: gi for gi in evo_batch["graph_inputs"]}
    check(evo_inputs["z"]["role"] == "pair_tensor", "evo z role")
    check(evo_inputs["z"]["shape"] == [6, 59, 59, 16], "evo z shape")
    evo_ops = {op["role"]: op for op in evo_batch["ops"]}
    check(evo_ops["ln0"]["ge"][0]["inputs"][0] == "z",
          f"evo ln0 input {evo_ops['ln0']['ge'][0]['inputs']}")
    check(evo_ops["res1"]["op_kind"] == "Add", "evo res1 op kind")
    check(evo_ops["res1"]["ge"][0]["inputs"] == ["a_out", "z"],
          f"evo res1 inputs {evo_ops['res1']['ge'][0]['inputs']}")
    check("mask_bias" in evo_inputs and
          evo_inputs["mask_bias"]["shape"] == [354, 59, 59],
          "evo mask_bias input")

    # Pair mask multiply: extra template input mask -> graph input mask_c.
    pair_batch = lowered[("PairTransition", "padded")]["batches"][0]
    pair_inputs = {gi["name"]: gi for gi in pair_batch["graph_inputs"]}
    check(pair_inputs["mask_c"]["role"] == "mask" and
          pair_inputs["mask_c"]["shape"] == [6, 59, 59, 16],
          "pair mask_c input")
    pair_ops = {op["role"]: op for op in pair_batch["ops"]}
    lin2_ge = pair_ops["lin2"]["ge"]
    check(lin2_ge[-1]["op"] == "Mul" and
          "mask_c" in lin2_ge[-1]["inputs"] and
          lin2_ge[-1]["outputs"] == ["pair_tensor_out"],
          f"pair lin2 mask multiply {lin2_ge[-1]}")

    # Triangle mask multiply: mask_ch consumed by sigmoid_a/sigmoid_b.
    tri_batch = lowered[("TriangleMultiplicativeUpdate", "padded")]["batches"][0]
    tri_inputs = {gi["name"]: gi for gi in tri_batch["graph_inputs"]}
    check(tri_inputs["mask_ch"]["shape"] == [6, 59, 59, 8],
          "triangle mask_ch shape")
    tri_ops = {op["role"]: op for op in tri_batch["ops"]}
    for role in ("sigmoid_a", "sigmoid_b"):
        check(tri_ops[role]["ge"][-1]["op"] == "Mul" and
              "mask_ch" in tri_ops[role]["ge"][-1]["inputs"],
              f"triangle {role} mask multiply {tri_ops[role]['ge'][-1]}")

    # Attention mask_bias and broadcast adds.
    attn_batch = lowered[("OpenFoldTriangleAttention", "padded")]["batches"][0]
    attn_inputs = {gi["name"]: gi for gi in attn_batch["graph_inputs"]}
    check(attn_inputs["mask_bias"]["shape"] == [6, 59, 1, 1, 59],
          "attention mask_bias shape")
    attn_ops = {op["role"]: op for op in attn_batch["ops"]}
    check(attn_ops["mask_input"]["ge"] == [],
          "attention mask_input must not emit compute op")
    broadcast_count = sum(
        1 for op in attn_batch["ops"] for sub in op["ge"]
        if sub["op"] == "BroadcastTo"
    )
    check(broadcast_count == 2, f"attention BroadcastTo count {broadcast_count}")
    check(attn_ops["mask_add"]["shape"] == [6, 59, 4, 59, 59],
          "attention mask_add shape")

    print(f"PASS P5 topology/masks: batches_checked={total_checked} "
          "evo_res1_pair_tensor=1 pair_mask_c=1 triangle_mask_ch=1 "
          "attention_mask_bias=1")


MODULE_KEYS = {
    "PairTransition": "pair",
    "TriangleMultiplicativeUpdate": "triangle",
    "OpenFoldTriangleAttention": "attention",
    "EvoformerSmallStack": "evoformer_small",
}
EXPECTED_PERMUTE_ORDERS = {
    "pair": {},
    "triangle": {
        "perm_a": [0, 3, 1, 2],
        "perm_b": [0, 3, 2, 1],
        "perm_p": [0, 2, 3, 1],
    },
    "attention": {
        "q_t": [0, 1, 3, 2, 4],
        "k_t": [0, 1, 3, 2, 4],
        "v_t": [0, 1, 3, 2, 4],
        "out_t": [0, 1, 3, 2, 4],
        "k_tt": [0, 1, 2, 4, 3],
        "tri_bias": [0, 3, 1, 2],
    },
    "evoformer_small": {
        "k_t": [0, 2, 1],
    },
}
TRANSPOSE_FLAG_KEYS = (
    "transpose_x", "transpose_y", "transpose_a", "transpose_b",
    "adj_x", "adj_y",
)


def _normalize_axes(axes, rank):
    if axes is None:
        return -1
    if isinstance(axes, int):
        axes = [axes]
    if not isinstance(axes, (list, tuple)):
        raise AssertionError(f"invalid Softmax axes {axes!r}")
    if len(axes) == 0:
        return -1
    if len(axes) != 1 or not isinstance(axes[0], int):
        raise AssertionError(f"invalid Softmax axes {axes!r}")
    if axes[0] == -1:
        return -1
    if rank > 0 and axes[0] == rank - 1:
        return -1
    raise AssertionError(
        f"Softmax axes {axes!r} is not the last axis (rank={rank})"
    )


def test_p5_attrs(lowered):
    permute_count = 0
    softmax_count = 0
    matmul_count = 0
    mask_input_count = 0
    mask_mul_count = 0
    softmax_roles = {"attention": 0, "evoformer_small": 0}
    for (module, strategy), desc in sorted(lowered.items()):
        key = MODULE_KEYS[module]
        expected_permutes = EXPECTED_PERMUTE_ORDERS[key]
        for batch in desc["batches"]:
            for gi in batch["graph_inputs"]:
                if gi["role"] in ("mask", "mask_bias"):
                    mask_input_count += 1
            for op in batch["ops"]:
                role = op["role"]
                out_rank = len(op.get("shape", []))
                for sub in op["ge"]:
                    sub_op = sub["op"]
                    attrs = sub.get("attrs", {})
                    if sub_op == "Permute":
                        permute_count += 1
                        order = attrs.get("order")
                        check(isinstance(order, list) and len(order) > 0 and
                              all(isinstance(x, int) for x in order),
                              f"{module}/{strategy}/{role}: invalid Permute order {order!r}")
                        check(sorted(order) == list(range(len(order))),
                              f"{module}/{strategy}/{role}: order not permutation {order}")
                        check(role in expected_permutes,
                              f"{module}/{strategy}: unexpected Permute role {role!r}")
                        check(order == expected_permutes[role],
                              f"{module}/{strategy}/{role}: order {order} != "
                              f"{expected_permutes[role]}")
                    elif sub_op == "SoftmaxV2":
                        softmax_count += 1
                        axes = attrs.get("axes", [-1])
                        check(_normalize_axes(axes, out_rank) == -1,
                              f"{module}/{strategy}/{role}: invalid Softmax axes {axes!r}")
                        if key in softmax_roles:
                            softmax_roles[key] += 1
                    elif sub_op in ("MatMulV2", "BatchMatMulV2"):
                        matmul_count += 1
                        for flag in TRANSPOSE_FLAG_KEYS:
                            check(not attrs.get(flag, False),
                                  f"{module}/{strategy}/{role}: unexpected {flag} in "
                                  f"{sub_op} attrs {attrs}")
                    elif sub_op == "Mul":
                        if any(name in ("mask_c", "mask_ch", "mask_bias")
                               for name in sub.get("inputs", [])):
                            mask_mul_count += 1
    # 12 fixture plans: triangle 3*(6+3+1)=30, attention 6*10=60,
    # evoformer 1*10=10, pair 0 -> 100 Permute sub-ops total.
    check(permute_count == 100, f"unexpected Permute count {permute_count}")
    for key in ("attention", "evoformer_small"):
        # 3 strategies have 6 + 3 + 1 = 10 batches; one softmax per batch.
        check(softmax_roles[key] == 10,
              f"{key}: softmax roles {softmax_roles[key]} != 10")
    check(mask_input_count > 0, "mask graph inputs missing")
    check(mask_mul_count > 0, "mask multiplicative Mul missing")
    print(f"PASS P5 attrs: permute={permute_count} softmax={softmax_count} "
          f"matmul_bmm={matmul_count} mask_inputs={mask_input_count} "
          f"mask_muls={mask_mul_count} semantic_table=1")


def test_p5_reshape_semantics(planner, tmpdir):
    positive = [
        ([6, 59, 59, 16], [20886, 16]),
        ([1, 59, 4, 59, 4], [236, 59, 4]),
        ([6, 59, 59, 4, 4], [6, 59, 59, 16]),
        ([6, 59, 59, 16], [6, 59, 59, 4, 4]),
        ([6, 4, 59, 59], [6, 1, 4, 59, 59]),
        ([354, 59, 16], [6, 59, 59, 16]),
    ]
    for in_shape, out_shape in positive:
        check(lowering.reshape_compatible(in_shape, out_shape),
              f"reshape_compatible rejected {in_shape} -> {out_shape}")
    check(not lowering.reshape_compatible([2, 3], [3, 2]),
          "reshape_compatible accepted axis swap [2,3] -> [3,2]")
    check(lowering.linear_flatten_target([2, 48, 48, 16]) == [4608, 16],
          "linear_flatten_target N=48 mismatch")
    check(lowering.linear_flatten_target([2, 32, 32, 16]) == [2048, 16],
          "linear_flatten_target N=32 mismatch")

    for tag, lengths, leading in (
        ("n48", [48, 48], 4608),
        ("n32", [32, 32], 2048),
    ):
        _path, _summary, doc = generate_plan(
            planner, tmpdir, "PairTransition", lengths, "grouped",
            f"reshape_{tag}",
        )
        desc = lowering.lower_openfold_scenario(doc)
        batch = desc["batches"][0]
        flatten = [
            sub for op in batch["ops"] for sub in op["ge"]
            if sub["op"] == "Reshape"
            and (sub.get("attrs") or {}).get("validation_semantic")
            == "linear_flatten"
        ]
        check(bool(flatten), f"{tag}: no linear_flatten Reshape found")
        check(flatten[0]["attrs"]["shape"] == [leading, 16],
              f"{tag}: flatten target {flatten[0]['attrs']['shape']} != "
              f"{[leading, 16]}")
        lowering.validate_lowered_batch(batch)  # unmutated must pass
        mutated = copy.deepcopy(batch)
        mutated_flatten = [
            sub for op in mutated["ops"] for sub in op["ge"]
            if sub["op"] == "Reshape"
            and (sub.get("attrs") or {}).get("validation_semantic")
            == "linear_flatten"
        ]
        mutated_flatten[0]["attrs"]["shape"] = [16, leading]
        try:
            lowering.validate_lowered_batch(mutated)
            raise AssertionError(
                f"{tag}: swapped linear flatten shape was accepted"
            )
        except lowering.LoweringShapeError as exc:
            message = str(exc)
            check("linear flatten" in message and "Reshape target" in message,
                  f"{tag}: unexpected error message {message}")
    print("PASS P5 reshape_semantics: linear_flatten=2 n48_mutation=1 "
          "n32_mutation=1 table=1")


def test_p6_strategy_matrix(planner, tmpdir, plans):
    # Fixture-length vectors across all four modules (plans generated in P1).
    for module in MODULES:
        pad = plans[(module, "padded")][2]
        pad_batches = lowering.plan_batches(pad)
        check(len(pad_batches) == 1, f"{module}: padded must be 1 batch")
        pb = pad_batches[0]
        check(pb["B"] == 6 and pb["N"] == 59 and pb["padded"] is True and
              pb["lengths"] == FIXTURE_LENGTHS,
              f"{module}: padded batch mismatch {pb}")
        pad_desc = lowering.lower_openfold_scenario(pad)
        check(pad_desc["strategy"] == "padded" and
              pad_desc["strategy_inferred"] == "padded_batch" and
              pad_desc["strategy_degenerate"] is False,
              f"{module}: padded descriptor strategy mismatch")

        grouped = plans[(module, "grouped")][2]
        grouped_batches = lowering.plan_batches(grouped)
        check(len(grouped_batches) == 3, f"{module}: grouped must be 3 batches")
        check([b["N"] for b in grouped_batches] == [59, 48, 32],
              f"{module}: grouped Ns {[b['N'] for b in grouped_batches]}")
        check([b["lengths"] for b in grouped_batches] ==
              [[59, 59], [48, 48], [32, 32]],
              f"{module}: grouped lengths mismatch")
        grouped_desc = lowering.lower_openfold_scenario(grouped)
        check(grouped_desc["strategy_inferred"] == "grouped_by_length",
              f"{module}: grouped inferred mismatch")

        individual = plans[(module, "individual")][2]
        ind_batches = lowering.plan_batches(individual)
        check(len(ind_batches) == 6, f"{module}: individual must be 6 batches")
        check([b["B"] for b in ind_batches] == [1] * 6, f"{module}: individual B")
        check([b["N"] for b in ind_batches] == FIXTURE_LENGTHS,
              f"{module}: individual Ns")
        ind_desc = lowering.lower_openfold_scenario(individual)
        check(ind_desc["strategy_inferred"] == "individual",
              f"{module}: individual inferred mismatch")

    # [59]: all three strategies -> 1 batch.
    single_desc = {}
    for strategy in STRATEGIES:
        _path, _summary, doc = generate_plan(
            planner, tmpdir, "OpenFoldTriangleAttention", [59], strategy,
            f"p6_single_{strategy}"
        )
        batches = lowering.plan_batches(doc)
        check(len(batches) == 1, f"single/{strategy}: expected 1 batch")
        check(batches[0]["B"] == 1 and batches[0]["N"] == 59 and
              batches[0]["lengths"] == [59],
              f"single/{strategy}: batch data {batches[0]}")
        desc = lowering.lower_openfold_scenario(doc)
        allowed = {
            ("individual", "individual"),
            ("grouped", "individual"),
            ("padded", "padded_batch"),
        }
        check((desc["strategy"], desc["strategy_inferred"]) in allowed,
              f"single/{strategy}: unexpected inferred {desc['strategy_inferred']}")
        single_desc[strategy] = desc

    # [59,48] grouped: 2 batches, degenerate grouped->individual.
    _p, _s, gdoc = generate_plan(
        planner, tmpdir, "OpenFoldTriangleAttention", [59, 48], "grouped",
        "p6_59_48_grouped"
    )
    g_batches = lowering.plan_batches(gdoc)
    check(len(g_batches) == 2, f"[59,48] grouped batches {len(g_batches)}")
    check([b["N"] for b in g_batches] == [59, 48],
          f"[59,48] grouped Ns {[b['N'] for b in g_batches]}")
    check(all(b["B"] == 1 for b in g_batches), "[59,48] grouped must be B=1")
    check(all(b["strategy"] == "individual" for b in g_batches),
          "[59,48] grouped batch strategy should degrade to individual")
    g_desc = lowering.lower_openfold_scenario(gdoc)
    check(g_desc["strategy"] == "grouped" and
          g_desc["strategy_inferred"] == "individual" and
          g_desc["strategy_degenerate"] is True,
          f"[59,48] grouped degenerate descriptor mismatch: "
          f"{g_desc['strategy']}/{g_desc['strategy_inferred']}/"
          f"{g_desc['strategy_degenerate']}")

    # [59,48] padded: 1 batch N=59, lengths=[59,48].
    _p, _s, pdoc = generate_plan(
        planner, tmpdir, "OpenFoldTriangleAttention", [59, 48], "padded",
        "p6_59_48_padded"
    )
    p_batches = lowering.plan_batches(pdoc)
    check(len(p_batches) == 1, f"[59,48] padded batches {len(p_batches)}")
    check(p_batches[0]["B"] == 2 and p_batches[0]["N"] == 59 and
          p_batches[0]["lengths"] == [59, 48] and
          p_batches[0]["padded"] is True,
          f"[59,48] padded batch {p_batches[0]}")
    p_desc = lowering.lower_openfold_scenario(pdoc)
    check(p_desc["strategy_inferred"] == "padded_batch" and
          p_desc["strategy_degenerate"] is False,
          "[59,48] padded descriptor mismatch")

    print("PASS P6 batch strategy matrix: fixture_len=1/3/6 single=1 "
          "degenerate_grouped=1 padded_59_48=1")


def test_negative_gates(planner, tmpdir, plans):
    # Undefined ge input in a mutated lowered descriptor must fail topology check.
    pair_doc = plans[("PairTransition", "padded")][2]
    desc = lowering.lower_openfold_scenario(pair_doc)
    mutated_desc = copy.deepcopy(desc)
    first_ge = mutated_desc["batches"][0]["ops"][0]["ge"]
    check(first_ge and first_ge[0]["inputs"], "expected first op ge inputs")
    first_ge[0]["inputs"][0] = "undefined_ge_value"
    try:
        lowering.validate_lowered_descriptor(mutated_desc)
        raise AssertionError("expected LoweringShapeError for undefined ge input")
    except lowering.LoweringShapeError as exc:
        check("undefined ge input value" in str(exc), str(exc))

    duplicate_output_desc = copy.deepcopy(desc)
    duplicate_output_desc["batches"][0]["graph_outputs"].append(
        copy.deepcopy(duplicate_output_desc["batches"][0]["graph_outputs"][0])
    )
    try:
        lowering.validate_lowered_descriptor(duplicate_output_desc)
        raise AssertionError("expected LoweringShapeError for duplicate graph output")
    except lowering.LoweringShapeError as exc:
        check("duplicate graph output" in str(exc), str(exc))

    bad_output_shape = copy.deepcopy(desc)
    bad_output_shape["batches"][0]["graph_outputs"][0]["shape"][-1] += 1
    try:
        lowering.validate_lowered_descriptor(bad_output_shape)
        raise AssertionError("expected LoweringShapeError for output shape mismatch")
    except lowering.LoweringShapeError as exc:
        check("shape" in str(exc), str(exc))

    bad_output_name = copy.deepcopy(desc)
    bad_output_name["batches"][0]["graph_outputs"][0]["name"] = "undefined_out"
    try:
        lowering.validate_lowered_descriptor(bad_output_name)
        raise AssertionError("expected LoweringShapeError for undefined output")
    except lowering.LoweringShapeError as exc:
        check("not defined" in str(exc), str(exc))

    # Forward dependency (valid JSON/fingerprint, non-topological layer order)
    # must fail lowering rather than emit a descriptor referencing an undefined value.
    forward = copy.deepcopy(plans[("PairTransition", "individual")][2])
    check(forward["primitives"][0]["role"] == "ln" and
          forward["primitives"][2]["role"] == "relu",
          "unexpected Pair primitive layout")
    forward["primitives"][0]["deps"] = [2]
    forward["primitives"][0]["inputs"] = ["hidden_relu"]
    forward["primitives"][2]["deps"] = []
    forward["primitives"][2]["inputs"] = ["pair_tensor"]
    forward = recompute_content(forward)
    lowering.load_scenario_plan(forward)  # structural/fingerprint gates pass
    try:
        lowering.lower_openfold_scenario(forward)
        raise AssertionError("expected LoweringShapeError for forward dependency")
    except lowering.LoweringShapeError as exc:
        check("not defined" in str(exc) or "undefined" in str(exc), str(exc))

    # A10: ambiguous group-to-batch mapping across layers.
    _p, _s, ambiguous_doc = generate_plan(
        planner, tmpdir, "OpenFoldTriangleAttention", [59, 59, 59],
        "individual", "neg_group_ambiguity"
    )
    ambiguous = copy.deepcopy(ambiguous_doc)
    check(ambiguous["groups"][0]["primitives"] == [0] and
          ambiguous["groups"][28]["primitives"] == [28] and
          ambiguous["groups"][1]["primitives"] == [1] and
          ambiguous["groups"][57]["primitives"] == [57],
          "unexpected individual group layout")
    groups = copy.deepcopy(ambiguous["groups"])
    groups[0]["primitives"] = [0, 28]   # layer 0 merges instances 0 and 1
    groups[1]["primitives"] = [1, 57]   # layer 1 merges instances 0 and 2
    ambiguous["groups"] = [
        group for idx, group in enumerate(groups) if idx not in (28, 57)
    ]
    ambiguous = recompute_content(ambiguous)
    lowering.load_scenario_plan(ambiguous)  # coverage still complete
    try:
        lowering.plan_batches(ambiguous)
        raise AssertionError("expected LoweringGroupError for ambiguous groups")
    except lowering.LoweringGroupError as exc:
        check("group mapping ambiguity" in str(exc), str(exc))

    # A11: plan strategy and inferred structure mismatch.
    padded_label = copy.deepcopy(
        plans[("OpenFoldTriangleAttention", "padded")][2]
    )
    for inst in padded_label["instances"]:
        inst["padding_equivalent"] = False
    for prim in padded_label["primitives"]:
        prim["padding_equivalent"] = False
    padded_label = recompute_content(padded_label)
    lowering.load_scenario_plan(padded_label)
    try:
        lowering.plan_batches(padded_label)
        raise AssertionError("expected LoweringGroupError for padded label mismatch")
    except lowering.LoweringGroupError as exc:
        check("strategy/structure mismatch" in str(exc), str(exc))

    grouped_label = copy.deepcopy(
        plans[("OpenFoldTriangleAttention", "grouped")][2]
    )
    grouped_label["strategy"] = "individual"
    grouped_label = recompute_content(grouped_label)
    lowering.load_scenario_plan(grouped_label)
    try:
        lowering.plan_batches(grouped_label)
        raise AssertionError("expected LoweringGroupError for individual label mismatch")
    except lowering.LoweringGroupError as exc:
        check("strategy/structure mismatch" in str(exc), str(exc))

    print("PASS negatives: undefined_ge_input=2 duplicate_graph_output=1 "
          "output_shape_mismatch=1 undefined_graph_output=1 "
          "group_ambiguity=1 strategy_mismatch=2")


def _write_fake_planner(path, body):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/sh\n" + body)
    os.chmod(path, 0o755)


def test_p7_fake_planners(tmpdir):
    fake_dir = os.path.join(tmpdir, "fake_planners")
    os.makedirs(fake_dir, exist_ok=True)
    cases = {
        "nonzero": (
            "echo 'planner boom stderr tail' >&2\n"
            "echo '{\"strategy\":\"padded\"}'\n"
            "exit 3\n",
            ("3", "boom stderr tail"),
        ),
        "bad_json": (
            "echo '{\"strategy\":\"padded\"}'\n"
            "echo 'not-json-last-line'\n",
            ("not-json-last-line",),
        ),
        "missing_strategy": (
            "echo '{\"module\":\"OpenFoldTriangleAttention\",\"verified\":1}'\n",
            ("strategy",),
        ),
    }
    for name, (body, fragments) in cases.items():
        script = os.path.join(fake_dir, f"fake_{name}.sh")
        _write_fake_planner(script, body)
        try:
            lowering.run_planner(script, "OpenFoldTriangleAttention", [59])
            raise AssertionError(f"fake planner {name} did not raise RuntimeError")
        except RuntimeError as exc:
            message = str(exc)
            for fragment in fragments:
                check(fragment in message,
                      f"fake planner {name}: message missing {fragment!r}: {message}")
    print("PASS P7 run_planner failures: nonzero=1 bad_json=1 missing_strategy=1")


def _imported_modules(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                modules.add(node.module)
    return modules


def test_p8_independence():
    lowering_path = SCRIPTS / "kge_ge_lowering.py"
    imports = _imported_modules(lowering_path)
    roots = {name.split(".")[0] for name in imports}
    forbidden = {"torch", "torch_npu", "acl", "ge"}
    check(not (roots & forbidden),
          f"kge_ge_lowering.py imports forbidden modules: {sorted(roots & forbidden)}")

    legacy = [
        SCRIPTS / "ge_openfold_adapter.py",
        SCRIPTS / "ge_openfold_attention_adapter.py",
        SCRIPTS / "ge_openfold_evoformer_small_adapter.py",
    ]
    for path in legacy:
        check(path.is_file(), f"legacy adapter missing: {path}")
        mods = _imported_modules(path)
        bad = [m for m in mods if m == "kge_ge_lowering" or
               m.startswith("kge_ge_lowering.")]
        check(not bad, f"legacy adapter {path.name} imports kge_ge_lowering: {bad}")

    adapter = SCRIPTS / "ge_openfold_scenario_adapter.py"
    if not adapter.is_file():
        print("SKIP(T3): ge_openfold_scenario_adapter.py not implemented")
    else:
        mods = _imported_modules(adapter)
        check("kge_ge_lowering" in mods or any(
            m.startswith("kge_ge_lowering.") for m in mods
        ), "ge_openfold_scenario_adapter.py does not import kge_ge_lowering")
    print("PASS P8 independence: lowering_pure_host=1 legacy_no_lowering_import=1")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", required=True)
    args = parser.parse_args(argv)
    planner = args.planner
    if not os.path.isfile(planner):
        print(f"planner not found: {planner}", file=sys.stderr)
        print("build it with:\n" + PLANNER_COMPILE_CMD, file=sys.stderr)
        return 2
    tmpdir = tempfile.mkdtemp(prefix="of_ge_lowering_test_")
    try:
        plans = test_p1_load_and_fingerprint(planner, tmpdir)
        test_p2_plan_batches(plans)
        lowered = test_p3_lower(plans)
        test_p4_shapes(lowered)
        test_p5_topology_and_masks(lowered)
        test_p5_attrs(lowered)
        test_p5_reshape_semantics(planner, tmpdir)
        test_p6_strategy_matrix(planner, tmpdir, plans)
        test_negative_gates(planner, tmpdir, plans)
        test_p7_fake_planners(tmpdir)
        test_p8_independence()
        print(
            "PASS openfold ge lowering: modules=4 strategies=3 plans=12 "
            "p1_p8_ok=1 plan_batches=1 lower_descriptors=1 shapes=1 "
            "topology=1 masks=1 attrs=1 reshape_semantics=1 batch_matrix=1 "
            "negatives=1 fake_planner=1 "
            "independence=1"
        )
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"FAIL openfold ge lowering: {exc}", file=sys.stderr)
        sys.exit(1)
