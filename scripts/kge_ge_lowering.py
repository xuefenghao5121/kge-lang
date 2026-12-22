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


def lower_kv_plan(plan, pattern, R, topk, F, op_default):
    groups = plan.get("groups") if plan else []
    relations = plan.get("relations") if plan else []
    op = plan.get("op", op_default) if plan else op_default
    any_shared = bool(groups) and any(g.get("shared") for g in groups)
    if not any_shared:
        indices = []
        if plan:
            for i in range(R):
                rel = next((r for r in relations if int(r.get("output_id", i)) == i), relations[i])
                indices.append(list(rel["indices"]))
        else:
            indices = [None] * R
        g_inputs = [{"name": "kv", "role": "kv", "shape": [None, F]},
                    {"name": "idx", "role": "idx", "shape": [R, topk]}]
        g_outputs = [{"name": "y", "shape": [R, F]}]
        lowered_groups = [{
            "group": 0, "shared": False, "rows": R, "read_rows": topk,
            "indices": indices if plan else None,
            "ops": ["Gather", "ReduceSum" if op == "sum" else "ReduceMax"],
            "output": "y",
        }]
        return {
            "version": 2, "backend": "ge", "precision": "fp32", "kind": "kv",
            "source": "kge_kv_plan", "op": op, "pattern": pattern,
            "single_graph": True, "any_shared": False,
            "num_groups": len(groups), "num_relations": R, "topk": topk,
            "graph_inputs": g_inputs, "graph_outputs": g_outputs,
            "groups": lowered_groups,
            "relation_to_output": {str(i): i for i in range(R)},
            "reuse": {"shared_union": False, "groups": 1},
        }
    input_specs = [{"name": "kv", "role": "kv", "shape": [None, F]}]
    outputs = []
    lowered_groups = []
    rel_to_output = {}
    for gi, g in enumerate(groups):
        idx_name = f"idx{gi}"
        input_specs.append({"name": idx_name, "role": "idx", "group": gi,
                            "shape": [len(g["kv_rows"])], "kv_rows": g["kv_rows"]})
        outs = []
        for m in g["members"]:
            rid = int(m["relation_id"])
            oid = int(next((r["output_id"] for r in relations if int(r["id"]) == rid), rid))
            rel_to_output[str(rid)] = oid
        out_name = f"y{gi}"
        outs.append({"name": out_name, "shape": [F], "group": gi,
                     "member_output_ids": [int(m.get("relation_id")) for m in g["members"]]})
        outputs.append(outs[0])
        lowered_groups.append({
            "group": gi, "shared": True, "rows": int(g["rows"]),
            "read_rows": int(g.get("read_rows", len(g["kv_rows"]))),
            "ops": ["Gather", "ReduceSum" if op == "sum" else "ReduceMax"],
            "indices": g["kv_rows"], "output": out_name,
            "span": g.get("span"), "members": g["members"],
        })
        for r in relations:
            pass
    # also identity relations not in shared groups
    for r in relations:
        rid = int(r["id"]); oid = int(r.get("output_id", rid))
        rel_to_output.setdefault(str(rid), oid)
    return {
        "version": 2, "backend": "ge", "precision": "fp32", "kind": "kv",
        "source": "kge_kv_plan", "op": op, "pattern": pattern,
        "single_graph": True, "any_shared": True,
        "num_groups": len(groups), "num_relations": R, "topk": topk,
        "graph_inputs": input_specs, "graph_outputs": outputs,
        "groups": lowered_groups, "relation_to_output": rel_to_output,
        "reuse": {"shared_union": True, "groups": len(groups),
                  "shared_relations": sum(len(g["members"]) for g in groups)},
    }


def lower_beam_plan(plan, Q, H, V):
    cmds = plan.get("commands", []) if plan else []
    plan_driven = bool(plan)
    if plan and (len(cmds) != Q or any(c.get("op") != "beam_lm_head" for c in cmds)):
        raise ValueError("beam backend plan does not match workload branches")
    branches = []
    for i in range(Q):
        cmd = cmds[i] if cmds else {"op": "beam_lm_head", "branch": i}
        branches.append({
            "branch": i, "command": cmd,
            "ops": [{"op": "MatMulV2", "in": ["hidden", "weight"], "out": f"y_b{i}"}],
            "output_row": i,
        })
    return {
        "version": 2, "backend": "ge", "precision": "fp32", "kind": "beam",
        "source": "kge_beam_backend_plan", "single_graph": True,
        "plan_driven": plan_driven, "branches": Q,
        "graph_inputs": [
            {"name": "hidden", "role": "hidden", "shape": [Q, H]},
            {"name": "weight", "role": "weight", "shape": [H, V]},
        ],
        "graph_outputs": [{"name": "y", "shape": [Q, V]}],
        "grouped_matmul": {
            "op": "MatMulV2", "in": ["hidden", "weight"], "out": "y",
            "branches": Q, "shared_weight_input": True,
        },
        "branches_lowered": branches,
        "reuse": {"single_graph": True, "shared_weight_input": True,
                  "branch_commands_bound": len(cmds)},
    }
