#!/usr/bin/env python3
"""KGE ExecutionPlan -> GE lowering plan.

Relation-centric lowering boundary: the KGE plan is the sole source of truth.
This module lowers plan groups into explicit GE graph inputs/outputs and
deduplicated per-expert weight bindings so multiple relation groups sharing an
expert reuse the same GE weight input nodes (no per-group weight duplication).
"""
import json


def lower_moe_plan(plan, K, NE):
    groups = plan.get("groups", [])
    if not groups:
        raise ValueError("plan has no groups")
    weight_bindings = {}
    graph_inputs = []
    lowered_groups = []
    for gi, g in enumerate(groups):
        expert = int(g["expert"])
        rows = int(g["rows"])
        if rows <= 0 or rows != len(g.get("reads", [])):
            raise ValueError(f"invalid group {gi}: rows={rows}")
        if expert not in weight_bindings:
            weight_bindings[expert] = {
                "expert": expert,
                "wg": f"wg_e{expert}",
                "wu": f"wu_e{expert}",
                "wd": f"wd_e{expert}",
                "shapes": {"wg": [K, NE], "wu": [K, NE], "wd": [NE, K]},
                "groups": [],
            }
            graph_inputs.append({"name": f"wg_e{expert}", "expert": expert, "role": "wg", "shape": [K, NE]})
            graph_inputs.append({"name": f"wu_e{expert}", "expert": expert, "role": "wu", "shape": [K, NE]})
            graph_inputs.append({"name": f"wd_e{expert}", "expert": expert, "role": "wd", "shape": [NE, K]})
        weight_bindings[expert]["groups"].append(gi)
        graph_inputs.append({"name": f"x_g{gi}", "group": gi, "role": "x", "shape": [rows, K]})
        lowered_groups.append({
            "group": gi,
            "expert": expert,
            "rows": rows,
            "x_input": f"x_g{gi}",
            "weight_binding": f"e{expert}",
            "ops": [
                {"op": "MatMulV2", "in": [f"x_g{gi}", f"wg_e{expert}"], "out": f"gate_g{gi}"},
                {"op": "MatMulV2", "in": [f"x_g{gi}", f"wu_e{expert}"], "out": f"up_g{gi}"},
                {"op": "Swish", "in": [f"gate_g{gi}"], "out": f"swish_g{gi}"},
                {"op": "Mul", "in": [f"swish_g{gi}", f"up_g{gi}"], "out": f"act_g{gi}"},
                {"op": "MatMulV2", "in": [f"act_g{gi}", f"wd_e{expert}"], "out": f"y_g{gi}"},
            ],
            "output": f"y_g{gi}",
        })
    return {
        "version": 2,
        "backend": "ge",
        "precision": "fp32",
        "source": "kge_execution_plan",
        "K": K,
        "NE": NE,
        "num_groups": len(groups),
        "num_weight_bindings": len(weight_bindings),
        "weight_bindings": list(weight_bindings.values()),
        "graph_inputs": graph_inputs,
        "graph_outputs": [f"y_g{gi}" for gi in range(len(groups))],
        "groups": lowered_groups,
        "reuse": {
            "weight_inputs_deduplicated": True,
            "single_graph": True,
            "relation_groups_reusing_weight": {
                f"e{e}": v["groups"] for e, v in weight_bindings.items() if len(v["groups"]) > 1
            },
        },
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-json", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--NE", type=int, required=True)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    p = json.load(open(a.plan_json))
    lp = lower_moe_plan(p, a.K, a.NE)
    json.dump(lp, open(a.out_json, "w"), indent=2)
