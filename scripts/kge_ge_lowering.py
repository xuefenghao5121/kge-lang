#!/usr/bin/env python3
"""KGE ExecutionPlan -> GE lowering plan.

Relation-centric lowering boundary: the KGE plan is the sole source of truth.
This module lowers plan groups into explicit GE graph inputs/outputs and
deduplicated per-expert weight bindings so multiple relation groups sharing an
expert reuse the same GE weight input nodes (no per-group weight duplication).
"""
import json


def lower_moe_plan(plan, K, NE):
    """Lower relation groups into persistent per-expert GE batch graphs.

    Relation-centric fusion: all groups sharing an expert are concatenated
    into one expert batch input, computed by one MatMul chain, then split by
    the group row ranges for KGE output mapping. This removes duplicate GE
    nodes/launches for reused experts while keeping KGE plan groups as the
    sole source of truth.
    """
    groups = plan.get("groups", [])
    if not groups:
        raise ValueError("plan has no groups")
    by_expert = {}
    ordered_groups = []
    for gi, g in enumerate(groups):
        orig_g = int(g.get("group", gi))
        expert = int(g["expert"])
        rows = int(g["rows"])
        if rows <= 0 or rows != len(g.get("reads", [])):
            raise ValueError(f"invalid group {orig_g}: rows={rows}")
        if expert not in by_expert:
            by_expert[expert] = {"expert": expert, "total_rows": 0, "groups": []}
        off = by_expert[expert]["total_rows"]
        by_expert[expert]["total_rows"] += rows
        g_lower = {
            "group": orig_g,
            "expert": expert,
            "rows": rows,
            "row_offset": off,
            "expert_batch": f"e{expert}",
            "weight_binding": f"e{expert}",
            "reads": g.get("reads", []),
            "writes": g.get("writes", []),
            "output": f"y_e{expert}",
        }
        by_expert[expert]["groups"].append(g_lower)
        ordered_groups.append(g_lower)
    graph_inputs = []
    expert_batches = []
    weight_bindings = []
    for expert in sorted(by_expert):
        eb = by_expert[expert]
        graph_inputs.append({"name": f"x_e{expert}", "expert": expert, "role": "x",
                             "shape": [eb["total_rows"], K]})
        graph_inputs.extend([
            {"name": f"wg_e{expert}", "expert": expert, "role": "wg", "shape": [K, NE]},
            {"name": f"wu_e{expert}", "expert": expert, "role": "wu", "shape": [K, NE]},
            {"name": f"wd_e{expert}", "expert": expert, "role": "wd", "shape": [NE, K]},
        ])
        weight_bindings.append({
            "expert": expert, "wg": f"wg_e{expert}", "wu": f"wu_e{expert}", "wd": f"wd_e{expert}",
            "shapes": {"wg": [K, NE], "wu": [K, NE], "wd": [NE, K]},
            "groups": [g["group"] for g in eb["groups"]],
            "total_rows": eb["total_rows"],
        })
        expert_batches.append({
            "expert": expert,
            "x_input": f"x_e{expert}",
            "total_rows": eb["total_rows"],
            "output": f"y_e{expert}",
            "groups": eb["groups"],
            "ops": [
                {"op": "MatMulV2", "in": [f"x_e{expert}", f"wg_e{expert}"], "out": f"gate_e{expert}"},
                {"op": "MatMulV2", "in": [f"x_e{expert}", f"wu_e{expert}"], "out": f"up_e{expert}"},
                {"op": "Swish", "in": [f"gate_e{expert}"], "out": f"swish_e{expert}"},
                {"op": "Mul", "in": [f"swish_e{expert}", f"up_e{expert}"], "out": f"act_e{expert}"},
                {"op": "MatMulV2", "in": [f"act_e{expert}", f"wd_e{expert}"], "out": f"y_e{expert}"},
            ],
        })
    sched = plan.get("schedule", {}) or {}
    return {
        "version": 3,
        "backend": "ge",
        "schedule": {
            "fingerprint": sched.get("fingerprint"),
            "stream_count": int(sched.get("stream_count", 1)),
            "slots": sched.get("slots", []),
            "group_schedule": sched.get("groups", []),
        },
        "precision": "fp32",
        "source": "kge_execution_plan",
        "K": K, "NE": NE,
        "num_groups": len(groups),
        "num_expert_batches": len(expert_batches),
        "num_weight_bindings": len(weight_bindings),
        "weight_bindings": weight_bindings,
        "expert_batches": expert_batches,
        "graph_inputs": graph_inputs,
        "graph_outputs": [f"y_e{e}" for e in sorted(by_expert)],
        "groups": ordered_groups,
        "reuse": {
            "weight_inputs_deduplicated": True,
            "single_graph": True,
            "group_batch_fusion": True,
            "groups_fused_per_expert": {
                f"e{e}": [g["group"] for g in by_expert[e]["groups"]]
                for e in sorted(by_expert) if len(by_expert[e]["groups"]) > 1
            },
            "relation_groups_reusing_weight": {
                f"e{e}": [g["group"] for g in by_expert[e]["groups"]]
                for e in sorted(by_expert) if len(by_expert[e]["groups"]) > 1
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



def lower_moe_plan_streams(plan, K, NE):
    sched = plan.get("schedule", {}) or {}
    stream_count = int(sched.get("stream_count", 1))
    if stream_count <= 1:
        lp = lower_moe_plan(plan, K, NE)
        lp["streams"] = [{"stream": 0, "lowering": lp, "groups": [g["group"] for g in lp["groups"]]}]
        lp["version"] = 4
        return lp
    stream_by_group = {}
    for gs in sched.get("groups", []):
        stream_by_group[int(gs["group"])] = int(gs.get("stream", 0))
    by_stream = {}
    for gi, g in enumerate(plan.get("groups", [])):
        gid = int(g.get("group", gi))
        st = stream_by_group.get(gid, 0)
        by_stream.setdefault(st, []).append({**g, "group": gid})
    streams = []
    for st in sorted(by_stream):
        sub = {"groups": by_stream[st], "schedule": sched}
        sl = lower_moe_plan(sub, K, NE)
        sl["schedule"] = {
            "fingerprint": sched.get("fingerprint"),
            "stream_count": stream_count,
            "slots": sched.get("slots", []),
            "group_schedule": [x for x in sched.get("groups", [])
                               if int(x.get("stream", 0)) == st],
        }
        streams.append({"stream": st, "lowering": sl,
                        "groups": [g["group"] for g in sl["groups"]]})
    return {
        "version": 4, "backend": "ge", "precision": "fp32",
        "source": "kge_execution_plan", "K": K, "NE": NE,
        "num_groups": len(plan.get("groups", [])),
        "stream_count": stream_count, "streams": streams,
        "schedule": sched,
        "reuse": {"single_graph": stream_count == 1, "multi_stream": stream_count > 1,
                  "workspace_slots": len(sched.get("slots", []))},
    }


def lower_moe_plan_tiled(plan, K, NE, tile_rows):
    groups = plan.get("groups", [])
    if tile_rows <= 0 or not groups:
        raise ValueError("tiled lowering requires groups and tile_rows>0")
    experts = sorted({int(g["expert"]) for g in groups})
    graph_inputs, expert_batches, weight_bindings, tiles = [], [], [], []
    for e in experts:
        graph_inputs.extend([
            {"name": f"x_tile_e{e}", "expert": e, "role": "x", "shape": [tile_rows, K]},
            {"name": f"wg_e{e}", "expert": e, "role": "wg", "shape": [K, NE]},
            {"name": f"wu_e{e}", "expert": e, "role": "wu", "shape": [K, NE]},
            {"name": f"wd_e{e}", "expert": e, "role": "wd", "shape": [NE, K]},
        ])
        weight_bindings.append({
            "expert": e, "wg": f"wg_e{e}", "wu": f"wu_e{e}", "wd": f"wd_e{e}",
            "shapes": {"wg": [K, NE], "wu": [K, NE], "wd": [NE, K]},
            "groups": [int(g.get("group", gi)) for gi, g in enumerate(groups) if int(g["expert"]) == e],
            "total_rows": tile_rows,
        })
        expert_batches.append({
            "expert": e, "x_input": f"x_tile_e{e}", "total_rows": tile_rows,
            "output": f"y_tile_e{e}",
            "ops": [
                {"op": "MatMulV2", "in": [f"x_tile_e{e}", f"wg_e{e}"], "out": f"gate_e{e}"},
                {"op": "MatMulV2", "in": [f"x_tile_e{e}", f"wu_e{e}"], "out": f"up_e{e}"},
                {"op": "Swish", "in": [f"gate_e{e}"], "out": f"swish_e{e}"},
                {"op": "Mul", "in": [f"swish_e{e}", f"up_e{e}"], "out": f"act_e{e}"},
                {"op": "MatMulV2", "in": [f"act_e{e}", f"wd_e{e}"], "out": f"y_tile_e{e}"},
            ],
        })
    for gi, g in enumerate(groups):
        gid = int(g.get("group", gi))
        e = int(g["expert"])
        reads = g.get("reads", [])
        rows = len(reads)
        for off in range(0, rows, tile_rows):
            n = min(tile_rows, rows - off)
            tiles.append({
                "group": gid, "expert": e, "tile_offset": off,
                "rows": n, "reads": reads[off:off + n],
                "writes": g.get("writes", [])[off:off + n],
            })
    return {
        "version": 5, "backend": "ge", "precision": "fp32",
        "source": "kge_execution_plan", "kind": "moe_tiled",
        "tiled": True, "tile_rows": tile_rows, "K": K, "NE": NE,
        "num_groups": len(groups), "num_expert_batches": len(expert_batches),
        "num_weight_bindings": len(weight_bindings),
        "weight_bindings": weight_bindings,
        "expert_batches": expert_batches,
        "graph_inputs": graph_inputs,
        "graph_outputs": [f"y_tile_e{e}" for e in experts],
        "tiles": tiles,
        "reuse": {"single_graph": False, "persistent_per_expert_subgraphs": True,
                  "tile_rows": tile_rows, "weight_inputs_deduplicated": True},
    }
