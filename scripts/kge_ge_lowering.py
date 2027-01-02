#!/usr/bin/env python3
"""KGE ExecutionPlan -> GE lowering plan.

Relation-centric lowering boundary: the KGE plan is the sole source of truth.
This module lowers plan groups into explicit GE graph inputs/outputs and
deduplicated per-expert weight bindings so multiple relation groups sharing an
expert reuse the same GE weight input nodes (no per-group weight duplication).
"""
import copy
import json
import os
import subprocess
import time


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


# ---------------------------------------------------------------------------
# OpenFold ScenarioPlan JSON v1 contract -> GE lowering descriptors (T2).
#
# This section is pure host-side Python 3: it must be importable without
# torch / torch_npu / acl / ge and emits JSON-serializable descriptors only.
# ---------------------------------------------------------------------------

SCENARIO_PLAN_SCHEMA_VERSION = 1
OPENFOLD_LOWERING_VERSION = 1

PLANNER_TO_DISPLAY = {
    "individual": "individual",
    "grouped": "grouped_by_length",
    "padded": "padded_batch",
}
DISPLAY_TO_PLANNER = {display: planner for planner, display in PLANNER_TO_DISPLAY.items()}

OPENFOLD_TEMPLATE_KEYS = {
    "pair": "PairTransition",
    "triangle": "TriangleMultiplicativeUpdate",
    "attention": "OpenFoldTriangleAttention",
    "evoformer_small": "EvoformerSmallStack",
}
_OPENFOLD_TEMPLATES = set(OPENFOLD_TEMPLATE_KEYS.values())


class PlanJsonError(ValueError):
    """ScenarioPlan JSON format / schema / fingerprint / verification gate."""


class PlanStructureError(PlanJsonError):
    """ScenarioPlan structural inconsistency (indices, duplicates, cycles, groups)."""


class LoweringUnsupportedError(ValueError):
    """Op / attr / fn / template not supported by the OpenFold lowering."""


class LoweringShapeError(ValueError):
    """Shape expression or shape inference failure."""


class LoweringGroupError(ValueError):
    """Group / strategy / batch-batching structure inconsistency."""


_HASH_CORE_EXCLUDED = ("source", "fingerprints", "timing_ms", "progressive_plan_verified")
_TOP_LEVEL_REQUIRED = (
    "schema_version", "kind", "module", "strategy", "module_params", "template",
    "requests", "instances", "primitives", "groups", "plan_contract", "verify",
    "progressive_plan_verified", "fingerprints", "source", "timing_ms",
)
_INSTANCE_REQUIRED = (
    "id", "template_type", "weight_storage", "dtype", "layout", "shape",
    "write_ids", "reducer", "padding_equivalent",
)
_PRIMITIVE_REQUIRED = (
    "id", "instance", "layer", "op", "role", "output", "weight_binding",
    "weight_storage", "dtype", "layout", "shape", "writes", "deps",
    "padding_equivalent", "inputs", "attrs",
)
_GROUP_REQUIRED = ("id", "primitives", "group_key", "contract")
_TEMPLATE_REQUIRED = ("type", "version", "inputs", "outputs", "weight_bindings")
_MODULE_REQUIRED_PARAMS = {
    "OpenFoldTriangleAttention": ("c_z", "heads", "head_dim"),
    "EvoformerSmallStack": ("c_z", "c_hidden"),
    "PairTransition": ("c_z", "c_hidden"),
    "TriangleMultiplicativeUpdate": ("c_z", "c_hidden"),
}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _path_key(prefix, key):
    return f"{prefix}.{key}" if prefix else key


def _path_idx(prefix, idx):
    return f"{prefix}[{idx}]"


def _require(obj, key, path):
    if not isinstance(obj, dict):
        raise PlanJsonError(f"{path or '$'}: expected object")
    if key not in obj:
        raise PlanJsonError(f"{_path_key(path, key)}: missing required field")
    return obj[key]


def _require_fields(obj, fields, path):
    if not isinstance(obj, dict):
        raise PlanJsonError(f"{path or '$'}: expected object")
    for key in fields:
        if key not in obj:
            raise PlanJsonError(f"{_path_key(path, key)}: missing required field")


def _check_contract(contract, path):
    if not isinstance(contract, dict):
        raise PlanJsonError(f"{path}: expected object")
    for key in ("contract", "observation", "impact", "verified"):
        if key not in contract:
            raise PlanJsonError(f"{_path_key(path, key)}: missing required field")
    for key in ("contract", "observation", "impact"):
        if not isinstance(contract[key], str):
            raise PlanJsonError(f"{_path_key(path, key)}: expected string")
    if not isinstance(contract["verified"], bool):
        raise PlanJsonError(f"{_path_key(path, 'verified')}: expected boolean")


def fnv1a64_text(s):
    """FNV-1a 64 over UTF-8 bytes; matches kge::cache::fnv1a64 decimal output."""
    h = 1469598103934665603
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return str(h)


def load_scenario_plan(src):
    """Load and validate a ScenarioPlan JSON v1 path or dict."""
    if isinstance(src, dict):
        doc = copy.deepcopy(src)
    elif isinstance(src, (str, os.PathLike)):
        try:
            with open(src, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PlanJsonError(f"failed to load ScenarioPlan JSON: {exc}") from exc
    else:
        raise PlanJsonError("load_scenario_plan expects a JSON path or dict")
    if not isinstance(doc, dict):
        raise PlanJsonError("$: top-level JSON value must be an object")
    for key in _TOP_LEVEL_REQUIRED:
        if key not in doc:
            raise PlanJsonError(f"{key}: missing required field")

    schema_version = doc["schema_version"]
    if not _is_int(schema_version) or schema_version != SCENARIO_PLAN_SCHEMA_VERSION:
        raise PlanJsonError(f"schema_version: unsupported schema_version {schema_version!r}")
    if doc["kind"] != "kge.scenario_plan":
        raise PlanJsonError(f"kind: expected 'kge.scenario_plan', got {doc['kind']!r}")
    module = doc["module"]
    if not isinstance(module, str) or not module:
        raise PlanJsonError("module: expected non-empty string")
    strategy = doc["strategy"]
    if not isinstance(strategy, str):
        raise PlanJsonError("strategy: expected string")
    if strategy not in PLANNER_TO_DISPLAY:
        raise PlanJsonError(f"strategy: unknown strategy {strategy!r}")

    verify = doc["verify"]
    if not isinstance(verify, dict):
        raise PlanJsonError("verify: expected object")
    ok = _require(verify, "ok", "verify")
    reason = _require(verify, "reason", "verify")
    if ok is not True:
        raise PlanJsonError(f"verify.ok: plan is not verified (reason={reason!r})")
    if not isinstance(reason, str):
        raise PlanJsonError("verify.reason: expected string")
    ppv = doc["progressive_plan_verified"]
    if not _is_int(ppv) or ppv != 1:
        raise PlanJsonError(
            f"progressive_plan_verified: expected 1, got {ppv!r} (reason={reason!r})"
        )

    fingerprints = doc["fingerprints"]
    if not isinstance(fingerprints, dict):
        raise PlanJsonError("fingerprints: expected object")
    if "legacy_scenario" not in fingerprints:
        raise PlanJsonError("fingerprints.legacy_scenario: missing required field")
    if "content" not in fingerprints:
        raise PlanJsonError("fingerprints.content: missing required field")
    content_file = fingerprints["content"]
    if not isinstance(content_file, str):
        raise PlanJsonError("fingerprints.content: expected string")
    try:
        core = {k: v for k, v in doc.items() if k not in _HASH_CORE_EXCLUDED}
        core_text = json.dumps(core, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise PlanJsonError(f"failed to canonicalize scenario plan core: {exc}") from exc
    recomputed = fnv1a64_text(core_text)
    if recomputed != content_file:
        raise PlanJsonError(
            f"content fingerprint mismatch: file={content_file} recomputed={recomputed}"
        )

    module_params = doc["module_params"]
    if not isinstance(module_params, dict):
        raise PlanJsonError("module_params: expected object")
    for key, value in module_params.items():
        if not _is_int(value):
            raise PlanJsonError(f"module_params.{key}: expected integer")
    for key in _MODULE_REQUIRED_PARAMS.get(module, ()):
        if key not in module_params:
            raise PlanJsonError(f"module_params.{key}: missing required module parameter")

    template = doc["template"]
    if not isinstance(template, dict):
        raise PlanJsonError("template: expected object")
    _require_fields(template, _TEMPLATE_REQUIRED, "template")
    if template["type"] != module:
        raise PlanStructureError(
            f"template.type: template type {template['type']!r} does not match module {module!r}"
        )
    for key in ("inputs", "outputs", "weight_bindings"):
        if not isinstance(template[key], list) or not all(
            isinstance(item, str) for item in template[key]
        ):
            raise PlanJsonError(f"template.{key}: expected list of strings")
    template_input_set = set(template["inputs"])

    source = doc["source"]
    if not isinstance(source, dict):
        raise PlanJsonError("source: expected object")
    for key in ("tool", "tool_version", "git_commit"):
        if key not in source:
            raise PlanJsonError(f"source.{key}: missing required field")
    if not isinstance(doc["timing_ms"], dict):
        raise PlanJsonError("timing_ms: expected object")

    instances = doc["instances"]
    if not isinstance(instances, list):
        raise PlanJsonError("instances: expected list")
    if not instances:
        raise PlanStructureError("instances: must not be empty")
    seen_instance_ids = set()
    for idx, inst in enumerate(instances):
        path = _path_idx("instances", idx)
        _require_fields(inst, _INSTANCE_REQUIRED, path)
        iid = inst["id"]
        if not _is_int(iid) or iid <= 0:
            raise PlanStructureError(f"{_path_key(path, 'id')}: invalid instance id")
        if iid in seen_instance_ids:
            raise PlanStructureError(f"{_path_key(path, 'id')}: duplicate instance id {iid}")
        seen_instance_ids.add(iid)
        if inst["template_type"] != module:
            raise PlanStructureError(
                f"{_path_key(path, 'template_type')}: expected {module!r}"
            )
        shape = inst["shape"]
        if not isinstance(shape, list) or not shape or any(
            not _is_int(dim) or dim <= 0 for dim in shape
        ):
            raise PlanStructureError(f"{_path_key(path, 'shape')}: invalid shape")
        write_ids = inst["write_ids"]
        if not isinstance(write_ids, list) or not write_ids or any(
            not _is_int(w) for w in write_ids
        ):
            raise PlanStructureError(f"{_path_key(path, 'write_ids')}: invalid write_ids")
        if len(set(write_ids)) != len(write_ids):
            raise PlanStructureError(f"{_path_key(path, 'write_ids')}: duplicate write id")
        if not isinstance(inst["reducer"], str):
            raise PlanJsonError(f"{_path_key(path, 'reducer')}: expected string")
        if not isinstance(inst["padding_equivalent"], bool):
            raise PlanJsonError(f"{_path_key(path, 'padding_equivalent')}: expected boolean")

    requests = doc["requests"]
    if not isinstance(requests, list):
        raise PlanJsonError("requests: expected list")
    if len(requests) != len(instances):
        raise PlanStructureError(
            f"requests: must align with instances (requests={len(requests)}, "
            f"instances={len(instances)})"
        )
    for idx, req in enumerate(requests):
        path = _path_idx("requests", idx)
        _require_fields(req, ("instance_id", "residue_length"), path)
        if req["instance_id"] != instances[idx]["id"]:
            raise PlanStructureError(
                f"{_path_key(path, 'instance_id')}: expected {instances[idx]['id']}"
            )
        if not _is_int(req["residue_length"]) or req["residue_length"] <= 0:
            raise PlanStructureError(
                f"{_path_key(path, 'residue_length')}: must be a positive integer"
            )

    primitives = doc["primitives"]
    if not isinstance(primitives, list):
        raise PlanJsonError("primitives: expected list")
    if not primitives:
        raise PlanStructureError("primitives: empty primitive set")
    seen_prim_ids = set()
    for idx, prim in enumerate(primitives):
        path = _path_idx("primitives", idx)
        _require_fields(prim, _PRIMITIVE_REQUIRED, path)
        pid = prim["id"]
        if not _is_int(pid) or pid <= 0:
            raise PlanStructureError(f"{_path_key(path, 'id')}: invalid primitive id")
        if pid in seen_prim_ids:
            raise PlanStructureError(
                f"{_path_key(path, 'id')}: duplicate primitive id {pid}"
            )
        seen_prim_ids.add(pid)
        if not _is_int(prim["instance"]) or not (
            0 <= prim["instance"] < len(instances)
        ):
            raise PlanStructureError(f"{_path_key(path, 'instance')}: out of range")
        if not _is_int(prim["layer"]) or prim["layer"] < 0:
            raise PlanStructureError(f"{_path_key(path, 'layer')}: invalid layer")
        if not isinstance(prim["op"], str) or not isinstance(prim["role"], str):
            raise PlanJsonError(f"{path}: op/role must be strings")
        if not isinstance(prim["output"], str) or not isinstance(prim["weight_binding"], str):
            raise PlanJsonError(f"{path}: output/weight_binding must be strings")
        shape = prim["shape"]
        if not isinstance(shape, list) or any(not _is_int(x) for x in shape):
            raise PlanStructureError(f"{_path_key(path, 'shape')}: invalid shape")
        writes = prim["writes"]
        if not isinstance(writes, list) or any(not _is_int(w) for w in writes):
            raise PlanStructureError(f"{_path_key(path, 'writes')}: invalid writes")
        if len(set(writes)) != len(writes):
            raise PlanStructureError(f"{_path_key(path, 'writes')}: duplicate write id")
        if not isinstance(prim["padding_equivalent"], bool):
            raise PlanJsonError(f"{_path_key(path, 'padding_equivalent')}: expected boolean")
        inputs = prim["inputs"]
        if not isinstance(inputs, list) or not all(isinstance(x, str) for x in inputs):
            raise PlanJsonError(f"{_path_key(path, 'inputs')}: expected list of strings")
        if not isinstance(prim["attrs"], dict):
            raise PlanJsonError(f"{_path_key(path, 'attrs')}: expected object")
        for attr_key, attr_value in prim["attrs"].items():
            if not isinstance(attr_key, str) or not isinstance(attr_value, str):
                raise PlanJsonError(f"{_path_key(path, 'attrs')}: attributes must be strings")
        deps = prim["deps"]
        if not isinstance(deps, list):
            raise PlanJsonError(f"{_path_key(path, 'deps')}: expected list")
        seen_deps = set()
        for j, dep in enumerate(deps):
            dep_path = _path_idx(_path_key(path, "deps"), j)
            if not _is_int(dep) or not (0 <= dep < len(primitives)):
                raise PlanStructureError(f"{dep_path}: out of range")
            if dep in seen_deps:
                raise PlanStructureError(f"{dep_path}: duplicate dependency")
            seen_deps.add(dep)
        if len(inputs) < len(deps):
            raise PlanStructureError(
                f"{_path_key(path, 'inputs')}: fewer operands than deps"
            )

    # Iterative cycle detection over 0-based deps indices.
    state = [0] * len(primitives)
    for start in range(len(primitives)):
        if state[start] != 0:
            continue
        state[start] = 1
        stack = [[start, 0]]
        while stack:
            node, next_dep = stack[-1]
            deps = primitives[node]["deps"]
            if next_dep >= len(deps):
                state[node] = 2
                stack.pop()
                continue
            dep = deps[next_dep]
            stack[-1][1] = next_dep + 1
            if state[dep] == 1:
                raise PlanStructureError(
                    f"{_path_idx(_path_key(_path_idx('primitives', node), 'deps'), next_dep)}: "
                    "dependency cycle"
                )
            if state[dep] == 0:
                state[dep] = 1
                stack.append([dep, 0])

    # Operand naming consistency against producer outputs and template inputs.
    for idx, prim in enumerate(primitives):
        inputs = prim["inputs"]
        deps = prim["deps"]
        path = _path_idx("primitives", idx)
        for j, dep in enumerate(deps):
            expected = primitives[dep]["output"]
            if inputs[j] != expected:
                raise PlanStructureError(
                    f"{_path_idx(_path_key(path, 'inputs'), j)}: input {inputs[j]!r} "
                    f"does not match dependency output {expected!r}"
                )
        for j in range(len(deps), len(inputs)):
            if inputs[j] not in template_input_set:
                raise PlanStructureError(
                    f"{_path_idx(_path_key(path, 'inputs'), j)}: unknown template input "
                    f"{inputs[j]!r}"
                )

    groups = doc["groups"]
    if not isinstance(groups, list):
        raise PlanJsonError("groups: expected list")
    seen_group_ids = set()
    covered = set()
    for gi, group in enumerate(groups):
        path = _path_idx("groups", gi)
        _require_fields(group, _GROUP_REQUIRED, path)
        gid = group["id"]
        if not _is_int(gid):
            raise PlanStructureError(f"{_path_key(path, 'id')}: invalid group id")
        if gid in seen_group_ids:
            raise PlanStructureError(f"{_path_key(path, 'id')}: duplicate group id {gid}")
        seen_group_ids.add(gid)
        gprims = group["primitives"]
        if not isinstance(gprims, list):
            raise PlanJsonError(f"{_path_key(path, 'primitives')}: expected list")
        if not gprims:
            raise PlanStructureError(f"{path}: empty group")
        for k, pidx in enumerate(gprims):
            ppath = _path_idx(_path_key(path, "primitives"), k)
            if not _is_int(pidx) or not (0 <= pidx < len(primitives)):
                raise PlanStructureError(f"{ppath}: out of range")
            pid = primitives[pidx]["id"]
            if pid in covered:
                raise PlanStructureError(f"{ppath}: duplicate primitive coverage")
            covered.add(pid)
        if not isinstance(group["group_key"], str):
            raise PlanJsonError(f"{_path_key(path, 'group_key')}: expected string")
        _check_contract(group["contract"], _path_key(path, "contract"))
    if len(covered) != len(primitives):
        raise PlanStructureError(
            f"groups: primitive coverage mismatch (covered={len(covered)}, "
            f"primitives={len(primitives)})"
        )
    _check_contract(doc["plan_contract"], "plan_contract")
    return doc


def run_planner(planner_path, module, lengths, *, strategy=None,
                dump_plan_json=None, module_params=None, timeout=30.0):
    """Run the C++ planner once and return its last-line JSON summary."""
    if isinstance(lengths, str):
        lengths_arg = lengths
    else:
        lengths_arg = ",".join(str(int(x)) for x in lengths)
    cmd = [str(planner_path), "--module", str(module), "--lengths", lengths_arg]
    if strategy is not None and str(strategy) not in ("", "auto"):
        cmd += ["--strategy", str(strategy)]
    if dump_plan_json is not None and str(dump_plan_json) != "":
        cmd += ["--dump-plan-json", str(dump_plan_json)]
    if module_params:
        for key, flag in (
            ("c_z", "--c-z"),
            ("c_hidden", "--c-hidden"),
            ("heads", "--heads"),
            ("head_dim", "--head-dim"),
        ):
            if module_params.get(key) is not None:
                cmd += [flag, str(module_params[key])]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"planner timed out after {timeout}s: {cmd}") from exc
    except OSError as exc:
        raise RuntimeError(f"planner failed to start: {exc}") from exc
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "")[-2000:]
        stdout_tail = (proc.stdout or "")[-500:]
        raise RuntimeError(
            f"planner failed: returncode={proc.returncode} "
            f"stderr_tail={stderr_tail!r} stdout_tail={stdout_tail!r}"
        )
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(
            f"planner produced no output: returncode={proc.returncode} "
            f"stderr_tail={(proc.stderr or '')[-2000:]!r}"
        )
    last_line = lines[-1]
    try:
        summary = json.loads(last_line)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"planner stdout last line is not valid JSON: {last_line[:200]!r} "
            f"stderr_tail={(proc.stderr or '')[-2000:]!r}"
        ) from exc
    if not isinstance(summary, dict):
        raise RuntimeError("planner stdout last line must be a JSON object")
    if "strategy" not in summary:
        raise RuntimeError("planner summary missing 'strategy' key")
    planner_strategy = summary["strategy"]
    if planner_strategy not in PLANNER_TO_DISPLAY:
        raise RuntimeError(f"unknown planner strategy: {planner_strategy!r}")
    summary["mapped_strategy"] = PLANNER_TO_DISPLAY[planner_strategy]
    return summary


class _UnionFind:
    def __init__(self, count):
        self.parent = list(range(count))
        self.rank = [0] * count

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _analyze_plan_batches(plan):
    if not isinstance(plan, dict):
        raise LoweringGroupError("plan must be a dict")
    instances = plan["instances"]
    primitives = plan["primitives"]
    groups = plan["groups"]
    requests = plan["requests"]
    n_inst = len(instances)
    n_prim = len(primitives)
    if n_inst == 0:
        raise LoweringGroupError("empty instances")
    if n_prim == 0 or n_prim % n_inst != 0:
        raise LoweringGroupError(
            f"cannot derive template primitive count (primitives={n_prim}, instances={n_inst})"
        )
    template_layers = n_prim // n_inst

    inst_id_to_idx = {}
    for idx, inst in enumerate(instances):
        iid = inst["id"]
        if iid in inst_id_to_idx:
            raise LoweringGroupError(f"duplicate instance id {iid}")
        inst_id_to_idx[iid] = idx
    residue_by_id = {}
    for req in requests:
        iid = req["instance_id"]
        if iid in residue_by_id:
            raise LoweringGroupError(f"duplicate request for instance {iid}")
        residue_by_id[iid] = req["residue_length"]
    for inst in instances:
        if inst["id"] not in residue_by_id:
            raise LoweringGroupError(f"missing request for instance {inst['id']}")

    prim_cells = []
    by_inst_layer = {}
    for idx, prim in enumerate(primitives):
        ii = prim["instance"]
        if not (0 <= ii < n_inst):
            raise LoweringGroupError(f"primitives[{idx}].instance: out of range")
        layer = prim["layer"]
        key = (ii, layer)
        if key in by_inst_layer:
            raise LoweringGroupError(
                f"duplicate primitive for instance {instances[ii]['id']} layer {layer}"
            )
        by_inst_layer[key] = idx
        prim_cells.append(key)
    for ii in range(n_inst):
        for layer in range(template_layers):
            if (ii, layer) not in by_inst_layer:
                raise LoweringGroupError(
                    f"instance {instances[ii]['id']} missing primitive layer {layer}"
                )

    uf = _UnionFind(n_inst)
    group_cells = []
    for gi, group in enumerate(groups):
        cells = set()
        inst_set = set()
        for pidx in group["primitives"]:
            if not isinstance(pidx, int) or not (0 <= pidx < n_prim):
                raise LoweringGroupError(f"groups[{gi}].primitives: index out of range")
            ii, layer = prim_cells[pidx]
            cells.add((ii, layer))
            inst_set.add(ii)
        if not inst_set:
            raise LoweringGroupError(f"groups[{gi}]: empty group")
        ordered_insts = sorted(inst_set)
        for other in ordered_insts[1:]:
            uf.union(ordered_insts[0], other)
        group_cells.append((cells, ordered_insts, gi))

    components = {}
    for ii in range(n_inst):
        root = uf.find(ii)
        components.setdefault(root, []).append(ii)
    ordered_components = sorted(
        (sorted(members) for members in components.values()), key=lambda m: m[0]
    )

    batches = []
    for batch_id, members in enumerate(ordered_components):
        shapes = [instances[ii]["shape"] for ii in members]
        if any(not isinstance(shape, list) or len(shape) < 2 for shape in shapes):
            raise LoweringGroupError(f"batch {batch_id}: invalid instance shape")
        ns = {shape[1] for shape in shapes}
        if len(ns) != 1:
            raise LoweringGroupError(
                f"batch {batch_id}: inconsistent N across instances ({sorted(ns)})"
            )
        n_res = next(iter(ns))
        lengths = [residue_by_id[instances[ii]["id"]] for ii in members]
        padded = all(instances[ii]["padding_equivalent"] for ii in members)
        if padded and n_res != max(lengths):
            raise LoweringGroupError(
                f"batch {batch_id}: padded N={n_res} != max(lengths)={max(lengths)}"
            )
        if not padded and any(shape != shapes[0] for shape in shapes):
            raise LoweringGroupError(
                f"batch {batch_id}: non-padded instances must share the same shape"
            )
        batches.append({
            "batch_id": batch_id,
            "instance_ids": [instances[ii]["id"] for ii in members],
            "B": len(members),
            "N": n_res,
            "lengths": lengths,
            "padded": padded,
            "strategy": None,
            "_members": members,
        })

    for batch in batches:
        members = batch["_members"]
        for layer in range(template_layers):
            member_cells = {(ii, layer) for ii in members}
            covering = [
                (gi, cells)
                for cells, _insts, gi in group_cells
                if cells & member_cells
            ]
            if len(covering) != 1:
                raise LoweringGroupError(
                    f"batch {batch['batch_id']} layer {layer}: group mapping ambiguity "
                    f"(covering_groups={len(covering)})"
                )
            _gi, cells = covering[0]
            if cells != member_cells:
                raise LoweringGroupError(
                    f"batch {batch['batch_id']} layer {layer}: group does not exactly "
                    "cover batch members"
                )

    all_single = all(batch["B"] == 1 for batch in batches)
    all_padded = all(inst["padding_equivalent"] for inst in instances)
    all_non_padded = all(not inst["padding_equivalent"] for inst in instances)
    if all_single and all_non_padded:
        inferred = "individual"
    elif all_padded:
        inferred = "padded_batch"
    elif all_non_padded:
        inferred = "grouped_by_length"
    else:
        raise LoweringGroupError(
            "strategy/structure mismatch: mixed padding_equivalent flags"
        )

    plan_strategy = plan.get("strategy")
    allowed = {
        ("individual", "individual"),
        ("grouped", "grouped_by_length"),
        ("padded", "padded_batch"),
        ("grouped", "individual"),
    }
    if (plan_strategy, inferred) not in allowed:
        raise LoweringGroupError(
            f"strategy/structure mismatch: plan.strategy={plan_strategy!r} "
            f"inferred={inferred!r}"
        )
    degenerate = plan_strategy == "grouped" and inferred == "individual"
    for batch in batches:
        batch["strategy"] = inferred
    return {
        "batches": batches,
        "strategy_inferred": inferred,
        "strategy_degenerate": degenerate,
        "template_layers": template_layers,
    }


def plan_batches(plan):
    """Derive instance batches and strategy from plan groups (design section 3.4)."""
    analysis = _analyze_plan_batches(plan)
    result = []
    for batch in analysis["batches"]:
        result.append({
            "batch_id": batch["batch_id"],
            "instance_ids": list(batch["instance_ids"]),
            "B": batch["B"],
            "N": batch["N"],
            "lengths": list(batch["lengths"]),
            "padded": bool(batch["padded"]),
            "strategy": batch["strategy"],
        })
    return result


def _eval_expr(expr, symbols):
    if not isinstance(expr, str):
        raise LoweringShapeError(f"invalid shape expression {expr!r}")
    expr = expr.strip()
    if not expr:
        raise LoweringShapeError("empty shape expression")
    value = 1
    for token in expr.split("*"):
        token = token.strip()
        if not token:
            raise LoweringShapeError(f"invalid shape expression {expr!r}")
        if token.isascii() and token.isdigit():
            factor = int(token)
        elif token in symbols and symbols[token] is not None:
            factor = int(symbols[token])
        else:
            raise LoweringShapeError(f"invalid shape expression {expr!r}")
        if factor <= 0:
            raise LoweringShapeError(f"non-positive factor in shape expression {expr!r}")
        value *= factor
    return value


def _eval_shape_attr(expr, symbols, path):
    if not isinstance(expr, str) or not expr.strip():
        raise LoweringShapeError(f"{path}: missing/invalid shape attr")
    shape = []
    for part in expr.split(","):
        shape.append(_eval_expr(part, symbols))
    return shape


def _parse_dims_attr(expr, path):
    if not isinstance(expr, str) or not expr.strip():
        raise LoweringShapeError(f"{path}: missing/invalid dims attr")
    dims = []
    for part in expr.split(","):
        token = part.strip()
        if not (token.isascii() and token.isdigit()):
            raise LoweringShapeError(f"{path}: invalid dims attr {expr!r}")
        dims.append(int(token))
    return dims


def _prod(values):
    result = 1
    for value in values:
        result *= int(value)
    return result


_SUPPORTED_OP_KINDS = {
    "LayerNorm", "MatMul", "BatchMatMul", "Add", "Mul", "Elementwise",
    "Reshape", "Transpose", "Softmax",
}


class _BatchLowerer:
    def __init__(self, plan, batch, symbols, module, template_layers):
        self.plan = plan
        self.batch = batch
        self.symbols = symbols
        self.module = module
        self.template = plan["template"]
        self.primitives = plan["primitives"]
        self.instances = plan["instances"]
        self.by_inst_layer = {}
        for idx, prim in enumerate(self.primitives):
            self.by_inst_layer[(prim["instance"], prim["layer"])] = idx
        self.template_layers = template_layers
        self.graph_inputs = []
        self._input_by_name = {}
        self.value_shapes = {}
        self.defined_values = set()
        self.ops = []
        self.seq = 0
        self._tmp_counter = 0
        self._reserved = {prim["output"] for prim in self.primitives}
        self._reserved.update(self.template.get("outputs", []))
        self._reserved.update(self.template.get("inputs", []))
        self._default_binding = (
            self.template["weight_bindings"][0]
            if len(self.template.get("weight_bindings", [])) == 1
            else None
        )
        first_inst = self.instances[batch["_members"][0]]
        self.weight_bindings = {}
        for binding in self.template.get("weight_bindings", []):
            self.weight_bindings[binding] = {
                "binding": binding,
                "weight_storage": first_inst.get("weight_storage", 0),
                "instance_ids": list(batch["instance_ids"]),
                "roles": [],
                "weight_inputs": [],
                "bias_inputs": [],
                "layernorm_inputs": [],
            }
        self._add_input(
            "z", "pair_tensor", [self.symbols["B"], self.symbols["N"],
                                 self.symbols["N"], self.symbols["C"]]
        )

    def _temp(self, base):
        while True:
            self._tmp_counter += 1
            name = f"{base}__t{self._tmp_counter}"
            if (name not in self._reserved and name not in self.defined_values
                    and name not in self._input_by_name):
                self._reserved.add(name)
                return name

    def _add_input(self, name, role, shape, extra=None):
        shape = [int(x) for x in shape]
        if name in self._input_by_name:
            existing = self._input_by_name[name]
            if existing["shape"] != shape or existing["role"] != role:
                raise LoweringShapeError(
                    f"graph input {name!r}: conflicting shape/role"
                )
            return name
        entry = {"name": name, "role": role, "shape": shape, "dtype": "float32"}
        if extra:
            entry.update(extra)
        self.graph_inputs.append(entry)
        self._input_by_name[name] = entry
        self.defined_values.add(name)
        self.value_shapes[name] = shape
        return name

    def _emit(self, ge, op, inputs, outputs, attrs=None):
        for name in inputs:
            if name not in self.defined_values:
                raise LoweringShapeError(f"op {op}: undefined input value {name!r}")
        for name in outputs:
            if name in self.defined_values:
                raise LoweringShapeError(f"op {op}: output value {name!r} already defined")
        ge.append({
            "op": op,
            "inputs": list(inputs),
            "outputs": list(outputs),
            "attrs": dict(attrs or {}),
        })
        for name in outputs:
            self.defined_values.add(name)

    def _binding_for_prim(self, prim):
        binding = prim.get("weight_binding") or ""
        if binding:
            return binding
        if prim.get("op") == "LayerNorm" and self._default_binding:
            return self._default_binding
        return None

    def _record_binding(self, prim, role, name, kind):
        binding = self._binding_for_prim(prim)
        if binding is None:
            return
        if binding not in self.weight_bindings:
            first_inst = self.instances[self.batch["_members"][0]]
            self.weight_bindings[binding] = {
                "binding": binding,
                "weight_storage": first_inst.get("weight_storage", 0),
                "instance_ids": list(self.batch["instance_ids"]),
                "roles": [],
                "weight_inputs": [],
                "bias_inputs": [],
                "layernorm_inputs": [],
            }
        entry = self.weight_bindings[binding]
        if role not in entry["roles"]:
            entry["roles"].append(role)
        list_key = {
            "weight": "weight_inputs",
            "bias": "bias_inputs",
            "layernorm": "layernorm_inputs",
        }[kind]
        if name not in entry[list_key]:
            entry[list_key].append(name)

    def _resolve_operands(self, prim):
        deps = prim["deps"]
        inputs = prim["inputs"]
        operands = []
        for j, dep in enumerate(deps):
            dep_prim = self.primitives[dep]
            expected = dep_prim["output"]
            if inputs[j] != expected:
                raise LoweringShapeError(
                    f"primitive role {prim['role']}: input {inputs[j]!r} != "
                    f"producer output {expected!r}"
                )
            if expected not in self.value_shapes:
                raise LoweringShapeError(
                    f"primitive role {prim['role']}: dependency value {expected!r} "
                    "is not defined in topological order"
                )
            operands.append(expected)
        mask_mult = False
        template_inputs = set(self.template.get("inputs", []))
        for extra in inputs[len(deps):]:
            if extra == "mask":
                mask_mult = True
            elif extra == "pair_tensor":
                operands.append("z")
            elif extra in template_inputs:
                if extra in self._input_by_name:
                    operands.append(extra)
                else:
                    raise LoweringUnsupportedError(
                        f"unsupported template input {extra!r} for role {prim['role']}"
                    )
            else:
                raise LoweringShapeError(
                    f"primitive role {prim['role']}: unknown template input {extra!r}"
                )
        return operands, mask_mult

    def _mask_input_name(self, output_shape, role):
        if self.module == "PairTransition":
            name = "mask_c"
        elif self.module == "TriangleMultiplicativeUpdate":
            name = "mask_ch"
        elif len(output_shape) == 4 and output_shape[-1] == self.symbols.get("C"):
            name = "mask_c"
        elif (self.symbols.get("Ch") is not None
              and len(output_shape) >= 1
              and output_shape[-1] == self.symbols.get("Ch")):
            name = "mask_ch"
        else:
            name = f"mask_{role}"
        self._add_input(name, "mask", output_shape)
        return name

    def _binary_operands(self, ge, role, out_name, name_a, shape_a, name_b, shape_b):
        shape_a = list(shape_a)
        shape_b = list(shape_b)
        if shape_a == shape_b:
            return name_a, name_b, shape_a
        if len(shape_a) != len(shape_b) and _prod(shape_a) == _prod(shape_b):
            if len(shape_a) < len(shape_b):
                temp = self._temp(out_name + "__reshape_a")
                self._emit(ge, "Reshape", [name_a], [temp], {"shape": shape_b})
                return temp, name_b, shape_b
            temp = self._temp(out_name + "__reshape_b")
            self._emit(ge, "Reshape", [name_b], [temp], {"shape": shape_a})
            return name_a, temp, shape_a
        rank = max(len(shape_a), len(shape_b))
        pad_a = [1] * (rank - len(shape_a)) + shape_a
        pad_b = [1] * (rank - len(shape_b)) + shape_b
        out_shape = []
        for dim_a, dim_b in zip(pad_a, pad_b):
            if dim_a == dim_b:
                out_shape.append(dim_a)
            elif dim_a == 1:
                out_shape.append(dim_b)
            elif dim_b == 1:
                out_shape.append(dim_a)
            else:
                raise LoweringShapeError(
                    f"{role}: incompatible broadcast shapes {shape_a} and {shape_b}"
                )
        conv_a, conv_b = name_a, name_b
        if shape_a != out_shape:
            temp = self._temp(out_name + "__bcast_a")
            self._emit(ge, "BroadcastTo", [name_a], [temp], {"shape": list(out_shape)})
            conv_a = temp
        if shape_b != out_shape:
            temp = self._temp(out_name + "__bcast_b")
            self._emit(ge, "BroadcastTo", [name_b], [temp], {"shape": list(out_shape)})
            conv_b = temp
        return conv_a, conv_b, out_shape

    def _lower_primitive(self, prim_idx, prim):
        role = prim["role"]
        op_kind = prim["op"]
        attrs = prim.get("attrs", {})
        deps = prim["deps"]
        out_name = prim["output"]
        if op_kind not in _SUPPORTED_OP_KINDS:
            raise LoweringUnsupportedError(f"unsupported op {op_kind!r} role {role}")
        if op_kind == "Elementwise" and role == "mask_input":
            if "mask_shape" not in attrs:
                raise LoweringShapeError(f"mask_input role {role}: missing mask_shape attr")
            shape = _eval_shape_attr(attrs["mask_shape"], self.symbols,
                                     f"role {role}.mask_shape")
            self._add_input(
                out_name, "mask_bias", shape,
                {"mask_fill": attrs.get("mask_fill", "1e9")}
            )
            self.value_shapes[out_name] = list(shape)
            return {
                "seq": self.seq,
                "prim": prim_idx,
                "op_kind": op_kind,
                "role": role,
                "output": out_name,
                "shape": [int(x) for x in shape],
                "ge": [],
            }

        operands, mask_mult = self._resolve_operands(prim)
        ge = []
        pre_name = out_name if not mask_mult else self._temp(out_name + "__pre_mask")
        out_shape = None

        if op_kind == "LayerNorm":
            if len(operands) != 1:
                raise LoweringShapeError(f"LayerNorm role {role}: expected 1 operand")
            x_name = operands[0]
            in_shape = self.value_shapes[x_name]
            norm_expr = attrs.get("normalized_shape")
            if not isinstance(norm_expr, str) or not norm_expr.strip():
                raise LoweringShapeError(
                    f"LayerNorm role {role}: missing normalized_shape attr"
                )
            norm_dim = _eval_expr(norm_expr, self.symbols)
            if not in_shape or in_shape[-1] != norm_dim:
                raise LoweringShapeError(
                    f"LayerNorm role {role}: normalized_shape={norm_dim} does not "
                    f"match input {in_shape}"
                )
            binding = self._binding_for_prim(prim)
            extra = {"param_role": role}
            if binding:
                extra["weight_binding"] = binding
            gamma = f"g:{role}"
            beta = f"beta:{role}"
            self._add_input(gamma, "gamma", [norm_dim], extra)
            self._add_input(beta, "beta", [norm_dim], extra)
            self._record_binding(prim, role, gamma, "layernorm")
            self._record_binding(prim, role, beta, "layernorm")
            self._emit(
                ge, "LayerNorm", [x_name, gamma, beta], [pre_name],
                {
                    "epsilon": 1e-5,
                    "begin_norm_axis": -1,
                    "begin_params_axis": -1,
                    "normalized_shape": norm_dim,
                },
            )
            out_shape = list(in_shape)

        elif op_kind in ("MatMul", "BatchMatMul"):
            is_bmm = op_kind == "BatchMatMul"
            if op_kind == "MatMul":
                bmm_attr = attrs.get("bmm")
                if bmm_attr == "1":
                    is_bmm = True
                elif len(deps) == 2:
                    raise LoweringUnsupportedError(
                        f"MatMul role {role}: 2 deps requires bmm=1"
                    )
            if is_bmm:
                if len(operands) != 2:
                    raise LoweringShapeError(
                        f"{op_kind} role {role}: expected 2 operands"
                    )
                a_name, b_name = operands
                shape_a = list(self.value_shapes[a_name])
                shape_b = list(self.value_shapes[b_name])
                if len(shape_a) < 3 or len(shape_b) < 3:
                    raise LoweringShapeError(
                        f"{op_kind} role {role}: batch matmul requires rank >= 3"
                    )
                if len(shape_a) != len(shape_b) or shape_a[:-2] != shape_b[:-2]:
                    raise LoweringShapeError(
                        f"{op_kind} role {role}: batch dims mismatch "
                        f"{shape_a} vs {shape_b}"
                    )
                m_dim, k_dim = shape_a[-2], shape_a[-1]
                k2_dim, n_dim = shape_b[-2], shape_b[-1]
                if k_dim != k2_dim:
                    raise LoweringShapeError(
                        f"{op_kind} role {role}: inner dim mismatch {k_dim} vs {k2_dim}"
                    )
                batch_dims = shape_a[:-2]
                batch_prod = _prod(batch_dims)
                out_shape = list(batch_dims) + [m_dim, n_dim]
                a_flat = self._temp(out_name + "__a3")
                b_flat = self._temp(out_name + "__b3")
                mm_out = self._temp(out_name + "__bmm")
                self._emit(ge, "Reshape", [a_name], [a_flat],
                           {"shape": [batch_prod, m_dim, k_dim]})
                self._emit(ge, "Reshape", [b_name], [b_flat],
                           {"shape": [batch_prod, k2_dim, n_dim]})
                self._emit(ge, "BatchMatMulV2", [a_flat, b_flat], [mm_out], {})
                self._emit(ge, "Reshape", [mm_out], [pre_name],
                           {"shape": list(out_shape)})
            else:
                if len(deps) != 1 or len(operands) != 1:
                    raise LoweringShapeError(
                        f"MatMul role {role}: linear layer expects exactly 1 dep"
                    )
                x_name = operands[0]
                in_shape = list(self.value_shapes[x_name])
                if not in_shape:
                    raise LoweringShapeError(f"MatMul role {role}: empty input shape")
                in_dim = in_shape[-1]
                out_expr = attrs.get("out_dim")
                if not isinstance(out_expr, str) or not out_expr.strip():
                    raise LoweringShapeError(
                        f"MatMul role {role}: missing out_dim attr"
                    )
                out_dim = _eval_expr(out_expr, self.symbols)
                bias_attr = attrs.get("bias")
                if bias_attr not in ("0", "1"):
                    raise LoweringUnsupportedError(
                        f"MatMul role {role}: unsupported missing/invalid bias attr "
                        f"{bias_attr!r}"
                    )
                out_shape = list(in_shape[:-1]) + [out_dim]
                binding = prim.get("weight_binding") or ""
                extra = {"param_role": role}
                if binding:
                    extra["weight_binding"] = binding
                w_name = f"W:{role}"
                self._add_input(w_name, "weight", [in_dim, out_dim], extra)
                self._record_binding(prim, role, w_name, "weight")
                leading = list(in_shape[:-1])
                leading_prod = _prod(leading)
                flat_in = self._temp(out_name + "__flat_in")
                self._emit(ge, "Reshape", [x_name], [flat_in],
                           {"shape": [leading_prod, in_dim],
                            "validation_semantic": "linear_flatten"})
                mm_inputs = [flat_in, w_name]
                if bias_attr == "1":
                    b_name = f"b:{role}"
                    self._add_input(b_name, "bias", [out_dim], extra)
                    self._record_binding(prim, role, b_name, "bias")
                    mm_inputs.append(b_name)
                mm_out = self._temp(out_name + "__mm")
                self._emit(ge, "MatMulV2", mm_inputs, [mm_out], {})
                self._emit(ge, "Reshape", [mm_out], [pre_name],
                           {"shape": list(out_shape)})

        elif op_kind in ("Add", "Mul"):
            if len(operands) != 2:
                raise LoweringShapeError(
                    f"{op_kind} role {role}: expected 2 operands, got {len(operands)}"
                )
            a_name, b_name = operands
            shape_a = self.value_shapes[a_name]
            shape_b = self.value_shapes[b_name]
            conv_a, conv_b, out_shape = self._binary_operands(
                ge, role, out_name, a_name, shape_a, b_name, shape_b
            )
            self._emit(ge, op_kind, [conv_a, conv_b], [pre_name], {})

        elif op_kind == "Elementwise":
            fn = attrs.get("fn")
            if fn not in ("relu", "sigmoid"):
                raise LoweringUnsupportedError(
                    f"Elementwise role {role}: unsupported fn {fn!r}"
                )
            if len(operands) != 1:
                raise LoweringShapeError(
                    f"Elementwise role {role}: expected 1 operand"
                )
            x_name = operands[0]
            out_shape = list(self.value_shapes[x_name])
            self._emit(
                ge, "Relu" if fn == "relu" else "Sigmoid",
                [x_name], [pre_name], {}
            )

        elif op_kind == "Reshape":
            if len(operands) != 1:
                raise LoweringShapeError(f"Reshape role {role}: expected 1 operand")
            shape_expr = attrs.get("shape")
            if not isinstance(shape_expr, str):
                raise LoweringShapeError(f"Reshape role {role}: missing shape attr")
            target_shape = _eval_shape_attr(shape_expr, self.symbols,
                                            f"role {role}.shape")
            x_name = operands[0]
            in_shape = list(self.value_shapes[x_name])
            if _prod(in_shape) != _prod(target_shape):
                raise LoweringShapeError(
                    f"Reshape role {role}: element count mismatch {in_shape} vs "
                    f"{target_shape}"
                )
            self._emit(ge, "Reshape", [x_name], [pre_name],
                       {"shape": list(target_shape)})
            out_shape = list(target_shape)

        elif op_kind == "Transpose":
            if len(operands) != 1:
                raise LoweringShapeError(f"Transpose role {role}: expected 1 operand")
            dims_expr = attrs.get("dims")
            if not isinstance(dims_expr, str):
                raise LoweringShapeError(f"Transpose role {role}: missing dims attr")
            dims = _parse_dims_attr(dims_expr, f"role {role}.dims")
            x_name = operands[0]
            in_shape = list(self.value_shapes[x_name])
            if len(dims) != len(in_shape) or sorted(dims) != list(range(len(in_shape))):
                raise LoweringShapeError(
                    f"Transpose role {role}: dims {dims} do not match input rank "
                    f"{len(in_shape)}"
                )
            out_shape = [in_shape[d] for d in dims]
            self._emit(ge, "Permute", [x_name], [pre_name], {"order": dims})

        elif op_kind == "Softmax":
            axis = attrs.get("axis")
            if axis is None or str(axis) != "-1":
                raise LoweringUnsupportedError(
                    f"Softmax role {role}: unsupported axis {axis!r}"
                )
            if len(operands) != 1:
                raise LoweringShapeError(f"Softmax role {role}: expected 1 operand")
            x_name = operands[0]
            out_shape = list(self.value_shapes[x_name])
            self._emit(ge, "SoftmaxV2", [x_name], [pre_name], {"axes": [-1]})

        else:
            raise LoweringUnsupportedError(f"unsupported op {op_kind!r} role {role}")

        if out_shape is None:
            raise LoweringShapeError(f"role {role}: failed to derive output shape")
        if mask_mult:
            mask_name = self._mask_input_name(out_shape, role)
            self._emit(ge, "Mul", [pre_name, mask_name], [out_name], {})
        self.value_shapes[out_name] = list(out_shape)
        return {
            "seq": self.seq,
            "prim": prim_idx,
            "op_kind": op_kind,
            "role": role,
            "output": out_name,
            "shape": [int(x) for x in out_shape],
            "ge": ge,
        }

    def lower(self):
        members = self.batch["_members"]
        for layer in range(self.template_layers):
            prim_indices = []
            for ii in members:
                pidx = self.by_inst_layer.get((ii, layer))
                if pidx is None:
                    raise LoweringGroupError(
                        f"batch {self.batch['batch_id']} layer {layer}: missing primitive"
                    )
                prim_indices.append(pidx)
            prim_idx = prim_indices[0]
            prim = self.primitives[prim_idx]
            for other_idx in prim_indices[1:]:
                other = self.primitives[other_idx]
                for key in ("op", "role", "output", "inputs", "attrs",
                            "weight_binding", "weight_storage", "dtype", "layout",
                            "padding_equivalent"):
                    if other.get(key) != prim.get(key):
                        raise LoweringGroupError(
                            f"batch {self.batch['batch_id']} layer {layer}: "
                            f"primitive mismatch on {key}"
                        )
            self.seq = layer
            self.ops.append(self._lower_primitive(prim_idx, prim))

        graph_outputs = []
        for out_name in self.template.get("outputs", []):
            if out_name not in self.value_shapes:
                raise LoweringShapeError(
                    f"template output {out_name!r} was not produced"
                )
            out_shape = list(self.value_shapes[out_name])
            slices = []
            for bidx, ii in enumerate(members):
                inst = self.instances[ii]
                length = self.batch["lengths"][bidx]
                slice_shape = ([1, length, length, out_shape[-1]]
                               if out_shape else [1, length, length])
                slices.append({
                    "batch_index": bidx,
                    "instance_id": inst["id"],
                    "length": length,
                    "shape": slice_shape,
                })
            graph_outputs.append({
                "name": out_name,
                "shape": out_shape,
                "instance_slices": slices,
            })
        return {
            "batch_id": self.batch["batch_id"],
            "B": self.batch["B"],
            "N": self.batch["N"],
            "lengths": list(self.batch["lengths"]),
            "instance_ids": list(self.batch["instance_ids"]),
            "padded": bool(self.batch["padded"]),
            "strategy": self.batch["strategy"],
            "graph_inputs": self.graph_inputs,
            "graph_outputs": graph_outputs,
            "ops": self.ops,
            "weight_bindings": list(self.weight_bindings.values()),
        }


def lower_openfold_scenario(plan):
    """Lower a (loaded or raw) ScenarioPlan dict into GE batch descriptors."""
    start = time.perf_counter()
    t_load = time.perf_counter()
    full = load_scenario_plan(plan)
    load_plan_ms = (time.perf_counter() - t_load) * 1000.0
    module = full["module"]
    if module not in _OPENFOLD_TEMPLATES:
        raise LoweringUnsupportedError(f"unsupported template: {module!r}")
    for idx, inst in enumerate(full["instances"]):
        if inst.get("dtype") != 1 or inst.get("layout") != 0:
            raise LoweringUnsupportedError(
                f"instances[{idx}]: unsupported dtype/layout "
                f"{inst.get('dtype')}/{inst.get('layout')}"
            )
    for idx, prim in enumerate(full["primitives"]):
        if prim.get("dtype") != 1 or prim.get("layout") != 0:
            raise LoweringUnsupportedError(
                f"primitives[{idx}]: unsupported dtype/layout "
                f"{prim.get('dtype')}/{prim.get('layout')}"
            )
    module_params = full["module_params"]

    def param_int(key):
        if key not in module_params or not _is_int(module_params[key]):
            raise LoweringShapeError(f"module_params.{key}: expected integer")
        value = module_params[key]
        if value <= 0:
            raise LoweringShapeError(f"module_params.{key}: must be positive")
        return value

    symbols = {"C": param_int("c_z")}
    if module == "OpenFoldTriangleAttention":
        symbols["H"] = param_int("heads")
        symbols["D"] = param_int("head_dim")
        if "c_hidden" in module_params:
            symbols["Ch"] = param_int("c_hidden")
    else:
        symbols["Ch"] = param_int("c_hidden")
        if "heads" in module_params:
            symbols["H"] = param_int("heads")
        if "head_dim" in module_params:
            symbols["D"] = param_int("head_dim")

    t_analyze = time.perf_counter()
    analysis = _analyze_plan_batches(full)
    analyze_ms = (time.perf_counter() - t_analyze) * 1000.0
    t_lower = time.perf_counter()
    batches = []
    for batch in analysis["batches"]:
        batch_symbols = dict(symbols)
        batch_symbols["B"] = batch["B"]
        batch_symbols["N"] = batch["N"]
        lowerer = _BatchLowerer(
            full, batch, batch_symbols, module, analysis["template_layers"]
        )
        batches.append(lowerer.lower())
    lower_batches_ms = (time.perf_counter() - t_lower) * 1000.0
    lowering_ms = (time.perf_counter() - start) * 1000.0
    descriptor = {
        "version": OPENFOLD_LOWERING_VERSION,
        "backend": "ge",
        "precision": "fp32",
        "source": "kge_scenario_plan",
        "module": module,
        "strategy": full["strategy"],
        "strategy_inferred": analysis["strategy_inferred"],
        "strategy_degenerate": bool(analysis["strategy_degenerate"]),
        "module_params": copy.deepcopy(module_params),
        "content_fingerprint": full["fingerprints"]["content"],
        "batches": batches,
        "lowering_ms": lowering_ms,
    }
    t_validate = time.perf_counter()
    validate_lowered_descriptor(descriptor)
    validate_ms = (time.perf_counter() - t_validate) * 1000.0
    descriptor["timing_ms"] = {
        "load_plan_ms": load_plan_ms,
        "plan_batches_ms": analyze_ms,
        "lower_ms": lower_batches_ms,
        "lowering_before_validate_ms": lowering_ms,
        "descriptor_validate_ms": validate_ms,
        "total_ms": (time.perf_counter() - start) * 1000.0,
    }
    return descriptor


def _shape_prefix_products(shape):
    acc = 1
    prefixes = []
    for dim in shape:
        acc *= int(dim)
        prefixes.append(acc)
    return prefixes


def reshape_compatible(in_shape, out_shape):
    """True when out_shape is an in-order dim split/merge of in_shape."""
    if not in_shape or not out_shape:
        return False
    if _prod(in_shape) != _prod(out_shape):
        return False
    boundaries = sorted(
        set(_shape_prefix_products(in_shape))
        | set(_shape_prefix_products(out_shape))
    )
    prev = 1
    for boundary in boundaries:
        if boundary % prev != 0:
            return False
        prev = boundary
    return prev == _prod(in_shape)


def linear_flatten_target(in_shape):
    """Semantic target shape for a Linear-layer leading-dimension flatten."""
    if not isinstance(in_shape, (list, tuple)) or len(in_shape) < 2:
        raise LoweringShapeError(
            f"linear flatten requires rank >= 2 input shape, got {in_shape!r}"
        )
    return [_prod(in_shape[:-1]), int(in_shape[-1])]


def validate_lowered_batch(batch):
    """Fail-closed topology/shape check over one lowered GE batch descriptor.

    Reused by validate_lowered_descriptor and by graph construction entry
    points so a batch descriptor cannot bypass validation by skipping the
    descriptor-level wrapper.
    """
    if not isinstance(batch, dict):
        raise LoweringShapeError("lowered batch descriptor must be a dict")
    batch_id = batch.get("batch_id")
    graph_inputs = batch.get("graph_inputs", [])
    if not isinstance(graph_inputs, list):
        raise LoweringShapeError(f"batch {batch_id}: graph_inputs must be a list")
    input_shapes = {}
    graph_input_names = []
    for gi in graph_inputs:
        if (not isinstance(gi, dict) or not isinstance(gi.get("name"), str)
                or not gi["name"]):
            raise LoweringShapeError(
                f"batch {batch_id}: graph input missing name"
            )
        name = gi["name"]
        graph_input_names.append(name)
        shape = gi.get("shape")
        if (not isinstance(shape, list) or len(shape) == 0
                or any(not _is_int(dim) or dim <= 0 for dim in shape)):
            raise LoweringShapeError(
                f"batch {batch_id}: graph input {name!r} has invalid shape {shape!r}"
            )
        input_shapes[name] = [int(dim) for dim in shape]
    if len(graph_input_names) != len(set(graph_input_names)):
        raise LoweringShapeError(
            f"batch {batch_id}: duplicate graph input names"
        )
    graph_outputs = batch.get("graph_outputs", [])
    if not isinstance(graph_outputs, list):
        raise LoweringShapeError(f"batch {batch_id}: graph_outputs must be a list")
    graph_output_names = []
    for go in graph_outputs:
        if not isinstance(go, dict) or not isinstance(go.get("name"), str) or not go["name"]:
            raise LoweringShapeError(
                f"batch {batch_id}: graph output missing name"
            )
        graph_output_names.append(go["name"])
    if len(graph_output_names) != len(set(graph_output_names)):
        raise LoweringShapeError(
            f"batch {batch_id}: duplicate graph output names"
        )
    defined = set(graph_input_names)
    shape_by_name = dict(input_shapes)

    def require_shape(value, tag):
        if (not isinstance(value, list) or len(value) == 0
                or any(not _is_int(dim) or dim <= 0 for dim in value)):
            raise LoweringShapeError(f"{tag} has invalid shape {value!r}")
        return [int(dim) for dim in value]

    for seq, op in enumerate(batch.get("ops", [])):
        if not isinstance(op, dict):
            raise LoweringShapeError(f"batch {batch_id}: op {seq} must be a dict")
        if op.get("seq") != seq:
            raise LoweringShapeError(
                f"batch {batch_id}: op seq mismatch at {seq}"
            )
        ge_subops = op.get("ge", [])
        role = op.get("role")
        for sub in ge_subops:
            if not isinstance(sub, dict) or not isinstance(sub.get("op"), str):
                raise LoweringShapeError(
                    f"batch {batch_id} role {role}: malformed ge subop"
                )
            sub_op = sub["op"]
            in_names = sub.get("inputs", [])
            for name in in_names:
                if name not in defined:
                    raise LoweringShapeError(
                        f"batch {batch_id} role {role}: "
                        f"undefined ge input value {name!r}"
                    )
            outputs = sub.get("outputs", [])
            if len(outputs) != 1:
                raise LoweringShapeError(
                    f"batch {batch_id} role {role}: "
                    f"expected exactly one ge output, got {outputs!r}"
                )
            for name in outputs:
                if name in defined:
                    raise LoweringShapeError(
                        f"batch {batch_id} role {role}: "
                        f"ge output value {name!r} already defined"
                    )
                defined.add(name)
            sub_out = outputs[0]
            sub_attrs = sub.get("attrs", {}) or {}
            if sub_op in ("Reshape", "BroadcastTo"):
                if len(in_names) != 1:
                    raise LoweringShapeError(
                        f"batch {batch_id} role {role}: {sub_op} expects 1 input"
                    )
                target_shape = require_shape(
                    sub_attrs.get("shape"),
                    f"batch {batch_id} role {role} {sub_op} target",
                )
                in_shape = shape_by_name.get(in_names[0])
                if sub_op == "Reshape":
                    semantic = sub_attrs.get("validation_semantic")
                    if semantic == "linear_flatten":
                        if in_shape is None:
                            raise LoweringShapeError(
                                f"batch {batch_id} role {role}: linear flatten "
                                "Reshape input shape is unknown"
                            )
                        expected_shape = linear_flatten_target(in_shape)
                        if target_shape != expected_shape:
                            raise LoweringShapeError(
                                f"batch {batch_id} role {role}: linear flatten "
                                f"Reshape target {target_shape} != expected "
                                f"{expected_shape} for input shape {in_shape}"
                            )
                    elif (in_shape is not None
                            and not reshape_compatible(in_shape, target_shape)):
                        raise LoweringShapeError(
                            f"batch {batch_id} role {role}: Reshape target "
                            f"{target_shape} is not an in-order split/merge of "
                            f"input shape {in_shape}"
                        )
                elif in_shape is not None:
                    if len(target_shape) < len(in_shape):
                        raise LoweringShapeError(
                            f"batch {batch_id} role {role}: BroadcastTo target "
                            f"{target_shape} has lower rank than input {in_shape}"
                        )
                    padded = [1] * (len(target_shape) - len(in_shape)) + in_shape
                    for dim_out, dim_in in zip(target_shape, padded):
                        if dim_out != dim_in and dim_in != 1:
                            raise LoweringShapeError(
                                f"batch {batch_id} role {role}: BroadcastTo target "
                                f"{target_shape} is not broadcast-compatible with "
                                f"input {in_shape}"
                            )
                shape_by_name[sub_out] = target_shape
            elif sub_op == "Permute":
                if len(in_names) != 1:
                    raise LoweringShapeError(
                        f"batch {batch_id} role {role}: Permute expects 1 input"
                    )
                order = sub_attrs.get("order")
                if (not isinstance(order, list) or len(order) == 0
                        or any(not _is_int(x) for x in order)
                        or sorted(int(x) for x in order) != list(range(len(order)))):
                    raise LoweringShapeError(
                        f"batch {batch_id} role {role}: invalid Permute order "
                        f"{order!r}"
                    )
                in_shape = shape_by_name.get(in_names[0])
                if in_shape is not None:
                    if len(order) != len(in_shape):
                        raise LoweringShapeError(
                            f"batch {batch_id} role {role}: Permute order {order} "
                            f"rank != input rank {len(in_shape)}"
                        )
                    shape_by_name[sub_out] = [
                        in_shape[int(dim)] for dim in order
                    ]
        out_name = op.get("output")
        if out_name not in defined:
            raise LoweringShapeError(
                f"batch {batch_id} role {role}: "
                f"output value {out_name!r} is not defined"
            )
        if ge_subops:
            last_output = ge_subops[-1].get("outputs", [None])[0]
            if last_output != out_name:
                raise LoweringShapeError(
                    f"batch {batch_id} role {role}: "
                    f"output value {out_name!r} != last ge output {last_output!r}"
                )
        op_shape = op.get("shape")
        if op_shape is not None:
            op_shape = require_shape(
                op_shape, f"batch {batch_id} role {role} output"
            )
            if out_name in shape_by_name and shape_by_name[out_name] != op_shape:
                raise LoweringShapeError(
                    f"batch {batch_id} role {role}: "
                    f"output {out_name!r} shape {op_shape} != existing shape "
                    f"{shape_by_name[out_name]}"
                )
            shape_by_name[out_name] = op_shape
        elif out_name not in shape_by_name:
            raise LoweringShapeError(
                f"batch {batch_id} role {role}: "
                f"output {out_name!r} is missing shape"
            )
    for out in graph_outputs:
        out_name = out["name"]
        if out_name not in defined:
            raise LoweringShapeError(
                f"batch {batch_id}: graph output {out_name!r} is not defined"
            )
        out_shape = out.get("shape")
        if out_shape is not None:
            out_shape = require_shape(
                out_shape, f"batch {batch_id}: graph output {out_name!r}"
            )
            if (out_name in shape_by_name
                    and shape_by_name[out_name] != out_shape):
                raise LoweringShapeError(
                    f"batch {batch_id}: graph output {out_name!r} shape "
                    f"{out_shape} != producer shape {shape_by_name[out_name]}"
                )
        elif out_name not in shape_by_name:
            raise LoweringShapeError(
                f"batch {batch_id}: graph output {out_name!r} is missing shape"
            )
    return batch


def validate_lowered_descriptor(descriptor):
    """Fail-closed topology check over a lowered GE batch descriptor."""
    if not isinstance(descriptor, dict):
        raise LoweringShapeError("lowered descriptor must be a dict")
    for batch in descriptor.get("batches", []):
        validate_lowered_batch(batch)
    return descriptor
