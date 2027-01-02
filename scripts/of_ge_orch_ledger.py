#!/usr/bin/env python3
"""OF-GE-Orch relation ledger builder/validator (schema v1, pure stdlib).

Builds a machine-checkable ledger for one OpenFold GE cell on either side:

* KGE+GE lowered: ``ledger_source=kge_scenario_plan`` from ScenarioPlan JSON,
  lowered descriptor JSON and the cell result JSON;
* legacy GE direct: ``ledger_source=observational_legacy_ge`` from the cell
  result JSON, NPZ index and AST-parsed adapter source references.

The module must not import torch/CANN/GE adapters so host tests stay light.
``verify_ledger`` returns error strings prefixed with LG1..LG7.  LG7 is a
pairwise check and is exposed through ``compare_execution_group_multiset``.
"""
import argparse
import ast
import copy
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

LEDGER_SCHEMA = "of_ge_orch_relation_ledger_v1"

PLANNER_TO_DISPLAY = {
    "individual": "individual",
    "grouped": "grouped_by_length",
    "padded": "padded_batch",
}
DISPLAY_TO_PLANNER = {
    display: planner for planner, display in PLANNER_TO_DISPLAY.items()
}
TEMPLATE_TO_MODULE = {
    "PairTransition": "pair",
    "TriangleMultiplicativeUpdate": "triangle",
    "OpenFoldTriangleAttention": "attention",
    "EvoformerSmallStack": "evoformer_small",
}
_VIEW_OPS = {"Reshape", "Permute", "BroadcastTo"}
_HASH_CORE_EXCLUDED = (
    "source",
    "fingerprints",
    "timing_ms",
    "progressive_plan_verified",
)
_LEGACY_TEMPLATES = {
    "pair": {
        "template_type": "PairTransition",
        "primitive_count_per_instance": 4,
        "weight_binding": "pair_weights",
    },
    "triangle": {
        "template_type": "TriangleMultiplicativeUpdate",
        "primitive_count_per_instance": 18,
        "weight_binding": "triangle_weights",
    },
    "attention": {
        "template_type": "OpenFoldTriangleAttention",
        "primitive_count_per_instance": 28,
        "weight_binding": "attention_weights",
    },
    "evoformer_small": {
        "template_type": "EvoformerSmallStack",
        "primitive_count_per_instance": 21,
        "weight_binding": "evoformer_weights",
    },
}
_TEMPLATE_INPUTS = ["pair_tensor", "mask"]
_TEMPLATE_OUTPUTS = ["pair_tensor_out"]
_MASK_SEMANTICS = {
    "pair": "zero-fill + multiplicative mask_c (lin2)",
    "triangle": "zero-fill + multiplicative mch/mcz masks",
    "attention": "zero-fill + additive mask_bias",
    "evoformer_small": "zero-fill + additive mask_bias",
}
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _load_json_doc(value, label):
    if isinstance(value, dict):
        return copy.deepcopy(value)
    if isinstance(value, (str, os.PathLike)):
        try:
            with open(value, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"failed to load {label} JSON: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError(f"{label} JSON must be an object")
        return doc
    raise ValueError(f"{label} must be a dict or JSON path")


def _load_json_list(value, label):
    if value is None:
        return []
    if isinstance(value, list):
        return copy.deepcopy(value)
    if isinstance(value, dict):
        for key in ("entries", "npz_keys", "items"):
            if isinstance(value.get(key), list):
                return copy.deepcopy(value[key])
        return [copy.deepcopy(value)]
    if isinstance(value, (str, os.PathLike)):
        try:
            with open(value, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"failed to load {label}: {exc}") from exc
        if isinstance(doc, list):
            return doc
        if isinstance(doc, dict):
            return _load_json_list(doc, label)
        raise ValueError(f"{label} must be a JSON list")
    raise ValueError(f"{label} must be a list, dict or JSON path")


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(doc):
    text = json.dumps(doc, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fnv1a64_text(text):
    value = 1469598103934665603
    for byte in text.encode("utf-8"):
        value ^= byte
        value = (value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return str(value)


def _recompute_content_fingerprint(plan_doc):
    core = {
        key: value
        for key, value in plan_doc.items()
        if key not in _HASH_CORE_EXCLUDED
    }
    canonical = json.dumps(
        core, sort_keys=True, ensure_ascii=True, separators=(",", ":")
    )
    return _fnv1a64_text(canonical)


def _artifact_ref(path, evidence_root):
    if not path:
        return None
    raw = str(path)
    absolute = os.path.abspath(raw)
    if evidence_root:
        root = os.path.abspath(str(evidence_root))
        try:
            if os.path.commonpath([absolute, root]) == root:
                return os.path.relpath(absolute, root).replace(os.sep, "/")
        except ValueError:
            pass
    return raw


def _resolve_artifact(ref, evidence_root):
    if not ref:
        return None
    candidates = []
    if os.path.isabs(str(ref)):
        candidates.append(str(ref))
    if evidence_root:
        candidates.append(os.path.join(str(evidence_root), str(ref)))
    candidates.append(str(ref))
    candidates.append(os.path.join(_REPO_ROOT, str(ref)))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def _artifact_sha256(path, doc):
    if path and os.path.isfile(path):
        return _sha256_file(path), "file_bytes"
    return _canonical_json_sha256(doc), "canonical_json"


def _read_json_arg(value, label):
    if isinstance(value, (str, os.PathLike)):
        try:
            with open(value, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"failed to load {label} JSON: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError(f"{label} JSON must be an object")
        return doc, str(value)
    if isinstance(value, dict):
        return copy.deepcopy(value), None
    raise ValueError(f"{label} must be a dict or JSON path")


def _int_list(value):
    if not isinstance(value, list):
        return []
    return [int(item) for item in value]


def _sorted_lengths_by_instance(plan):
    requests = plan.get("requests") or []
    pairs = sorted(
        (
            int(req.get("instance_id", idx + 1)),
            int(req.get("residue_length", 0)),
        )
        for idx, req in enumerate(requests)
    )
    if pairs:
        return [length for _iid, length in pairs]
    return []


def _primary_strategy(cell, default=None):
    results = cell.get("results")
    if isinstance(results, dict) and results:
        manual = cell.get("manual_strategy")
        if manual in results:
            return manual
        auto = cell.get("auto_selected_strategy")
        if auto in results:
            return auto
        if default in results:
            return default
        return next(iter(results))
    return default or cell.get("manual_strategy")


def _result_entry(cell, strategy):
    results = cell.get("results")
    if isinstance(results, dict):
        entry = results.get(strategy)
        if isinstance(entry, dict):
            return entry
        if len(results) == 1:
            only = next(iter(results.values()))
            if isinstance(only, dict):
                return only
    return {}


def _group_detail_for_batch(result_entry, batch_id):
    details = result_entry.get("group_details") if isinstance(result_entry, dict) else None
    if not isinstance(details, list):
        return None
    for detail in details:
        if not isinstance(detail, dict):
            continue
        if detail.get("batch_id") == batch_id:
            return detail
    if 0 <= batch_id < len(details) and isinstance(details[batch_id], dict):
        if details[batch_id].get("batch_id") in (None, batch_id):
            return details[batch_id]
    return None


def _padding_values(lengths, B=None, N=None):
    lengths = [int(length) for length in lengths]
    B = len(lengths) if B is None else int(B)
    N = (max(lengths) if lengths else 0) if N is None else int(N)
    valid = sum(length * length for length in lengths)
    total = B * N * N
    padding = total - valid
    ratio = (padding / total) if total else 0.0
    return valid, padding, ratio


def _npz_entries_for_group(npz_index, strategy, batch_id, instance_ids):
    if not npz_index:
        return []
    matched = {}
    for entry in npz_index:
        if not isinstance(entry, dict):
            continue
        e_strategy = entry.get("strategy")
        if e_strategy not in (None, "", strategy):
            continue
        e_batch = entry.get("batch_id", entry.get("group_id"))
        if e_batch is not None and int(e_batch) != int(batch_id):
            continue
        e_group = entry.get("group_id")
        if e_group is not None and int(e_group) != int(batch_id):
            continue
        iid = entry.get("instance_id")
        if iid is None:
            continue
        matched[int(iid)] = entry
    keys = []
    for iid in instance_ids:
        entry = matched.get(int(iid))
        if entry is None:
            continue
        keys.append({
            "instance_id": int(entry.get("instance_id")),
            "length": int(entry.get("length")),
            "file": entry.get("file"),
        })
    return keys


def _derived_cell_id(cell, strategy, side):
    module_key = cell.get("module_key")
    if not module_key:
        module = cell.get("module")
        module_key = TEMPLATE_TO_MODULE.get(module, module or "unknown")
    path_tag = "lowered" if side == "kge" else "direct"
    strat = strategy
    if cell.get("mode") == "auto":
        strat = "auto"
    elif cell.get("mode") == "direct":
        strat = "scan"
    if not strat:
        strat = "unknown"
    return f"{module_key}__{path_tag}__{strat}"


def _fixture_block(cell, lengths):
    fixture = cell.get("fixture")
    if not isinstance(fixture, dict):
        fixture = {}
    path = fixture.get("path") or cell.get("fixture_path")
    sha256 = fixture.get("sha256") or cell.get("fixture_sha256")
    first = fixture.get("first_sample_residues")
    if first is None:
        first = cell.get("first_sample_residues")
    if first is None and lengths:
        first = int(lengths[0])
    return {
        "path": path,
        "sha256": sha256,
        "first_sample_residues": int(first) if first is not None else None,
    }


def _metrics_ref(cell, cell_id, strategy, cell_path, evidence_root, side):
    cell_json = cell.get("cell_json_path") or cell.get("_cell_json_path")
    if not cell_json and cell_path:
        cell_json = _artifact_ref(cell_path, evidence_root)
    if not cell_json:
        cell_json = f"json/{cell_id}.json"
    fields = [
        f"results.{strategy}.steady_median_ms_sum",
        f"results.{strategy}.group_details",
    ]
    if side == "kge":
        fields += ["plan", "lowering", "planner"]
    metrics = {
        "cell_json": cell_json,
        "summary_json": cell.get("summary_json") or "summary.json",
        "summary_cell_pointer": cell.get("summary_cell_pointer"),
        "fields": fields,
    }
    if side == "legacy":
        metrics["notes"] = [
            "primitive_relations_summary/semantic_groups_summary/lowering_map/"
            "plan_identity are null: legacy ge_direct_baseline does not pass "
            "through the KGE IR"
        ]
    return metrics


def _plan_strategy_map(plan, descriptor):
    plan_strategy = plan.get("strategy")
    mapped = PLANNER_TO_DISPLAY.get(plan_strategy)
    inferred = descriptor.get("strategy_inferred") if isinstance(descriptor, dict) else None
    if inferred is None and mapped is not None:
        inferred = mapped
    return plan_strategy, mapped, inferred


def _plan_fingerprints(plan):
    fingerprints = plan.get("fingerprints")
    if not isinstance(fingerprints, dict):
        return None, None
    content = fingerprints.get("content")
    legacy = fingerprints.get("legacy_scenario")
    return (
        str(content) if content is not None else None,
        str(legacy) if legacy is not None else None,
    )


def _planner_identity_block(plan, cell, plan_fp, legacy_fp):
    planner_cell = cell.get("planner") if isinstance(cell.get("planner"), dict) else {}
    timing = plan.get("timing_ms") if isinstance(plan.get("timing_ms"), dict) else {}
    build_ms = planner_cell.get("build_ms_by_strategy")
    if not isinstance(build_ms, dict) or not build_ms:
        build_ms = timing.get("build") if isinstance(timing.get("build"), dict) else {}
    verify_ms = planner_cell.get("verify_ms_by_strategy")
    if not isinstance(verify_ms, dict) or not verify_ms:
        verify_ms = timing.get("verify") if isinstance(timing.get("verify"), dict) else {}
    estimated = planner_cell.get("estimated_by_strategy")
    if not isinstance(estimated, dict):
        estimated = {}
    cold = planner_cell.get("cold_plan_ms")
    if cold is None:
        cold = timing.get("cold_plan")
    select_ms = planner_cell.get("select_ms")
    if select_ms is None:
        select_ms = timing.get("select", 0.0)
    forced = planner_cell.get("forced")
    if forced is None:
        forced = cell.get("forced")
    planner_fp = planner_cell.get("content_fingerprint")
    return {
        "cold_plan_ms": cold,
        "build_ms_by_strategy": build_ms,
        "verify_ms_by_strategy": verify_ms,
        "select_ms": select_ms,
        "estimated_by_strategy": estimated,
        "forced": int(forced) if forced is not None else None,
        "content_fingerprint": str(planner_fp) if planner_fp is not None else plan_fp,
        "legacy_fingerprint": (
            str(planner_cell.get("legacy_fingerprint"))
            if planner_cell.get("legacy_fingerprint") is not None
            else legacy_fp
        ),
    }


def _semantic_group_ids_by_batch(plan, template_layers):
    primitives = plan.get("primitives") or []
    groups = plan.get("groups") or []
    instances = plan.get("instances") or []
    id_to_index = {}
    for idx, inst in enumerate(instances):
        if isinstance(inst, dict) and inst.get("id") is not None:
            id_to_index[int(inst["id"])] = idx
    cell_to_group = {}
    for group in groups:
        if not isinstance(group, dict):
            continue
        gid = group.get("id")
        for pidx in group.get("primitives") or []:
            if not isinstance(pidx, int) or not (0 <= pidx < len(primitives)):
                continue
            prim = primitives[pidx]
            key = (int(prim.get("instance", -1)), int(prim.get("layer", -1)))
            cell_to_group.setdefault(key, []).append(gid)
    return id_to_index, cell_to_group


def _kge_execution_groups(plan, descriptor, cell, npz_index, strategy_display):
    batches = descriptor.get("batches") if isinstance(descriptor, dict) else None
    if not isinstance(batches, list):
        return []
    instances = plan.get("instances") or []
    primitives = plan.get("primitives") or []
    template_layers = (
        len(primitives) // len(instances) if instances else 0
    )
    id_to_index, cell_to_group = _semantic_group_ids_by_batch(plan, template_layers)
    result_entry = _result_entry(cell, strategy_display)
    groups = []
    for batch in batches:
        if not isinstance(batch, dict):
            continue
        batch_id = int(batch.get("batch_id", len(groups)))
        instance_ids = _int_list(batch.get("instance_ids"))
        lengths = _int_list(batch.get("lengths"))
        B = int(batch.get("B", len(instance_ids)))
        N = int(batch.get("N", max(lengths) if lengths else 0))
        padded = bool(batch.get("padded", strategy_display == "padded_batch"))
        valid, padding, ratio = _padding_values(lengths, B, N)
        detail = _group_detail_for_batch(result_entry, batch_id) or {}
        graph_input_names = detail.get("graph_input_names")
        if not isinstance(graph_input_names, list):
            graph_input_names = [
                spec.get("name")
                for spec in (batch.get("graph_inputs") or [])
                if isinstance(spec, dict)
            ]
        graph_output_names = detail.get("graph_output_names")
        if not isinstance(graph_output_names, list):
            graph_output_names = [
                spec.get("name")
                for spec in (batch.get("graph_outputs") or [])
                if isinstance(spec, dict)
            ]
        ge_nodes = detail.get("ge_nodes")
        if ge_nodes is None:
            ge_nodes = sum(
                len(op.get("ge") or [])
                for op in (batch.get("ops") or [])
                if isinstance(op, dict)
            )
        node_types = detail.get("node_types")
        if not isinstance(node_types, dict):
            node_types = None
        semantic_group_ids = []
        members = []
        for iid in instance_ids:
            ii = id_to_index.get(iid)
            if ii is None:
                members.append(None)
            else:
                members.append(ii)
        for layer in range(template_layers):
            ids_at_layer = []
            missing = False
            for ii in members:
                if ii is None:
                    missing = True
                    break
                found = cell_to_group.get((ii, layer)) or []
                if not found:
                    missing = True
                    break
                ids_at_layer.extend(found)
            unique_ids = sorted({int(gid) for gid in ids_at_layer})
            if missing or len(unique_ids) != 1:
                semantic_group_ids.append(None)
            else:
                semantic_group_ids.append(unique_ids[0])
        groups.append({
            "path": "kge_ge_lowered",
            "strategy": strategy_display,
            "planner_strategy": plan.get("strategy"),
            "batch_id": batch_id,
            "instance_ids": instance_ids,
            "lengths": lengths,
            "B": B,
            "N": N,
            "padding": {
                "padded": padded,
                "valid_elements": valid,
                "padding_elements": padding,
                "padding_ratio": ratio,
                "unit": "space_elements",
                "mask_semantics": _MASK_SEMANTICS.get(
                    TEMPLATE_TO_MODULE.get(plan.get("module"), "pair"),
                    "zero-fill + module mask",
                ),
            },
            "semantic_group_ids": semantic_group_ids,
            "graph": {
                "ge_nodes": int(ge_nodes) if ge_nodes is not None else None,
                "node_types": node_types,
                "graph_input_names": graph_input_names,
                "graph_output_names": graph_output_names,
            },
            "npz_keys": _npz_entries_for_group(
                npz_index, strategy_display, batch_id, instance_ids
            ),
            "launches_per_iteration": 1,
            "timing_ref": f"metrics_ref.group_details[{batch_id}]",
        })
    return groups


def _kge_lowering_map(plan, descriptor):
    primitives = plan.get("primitives") or []
    instances = plan.get("instances") or []
    instance_index_by_id = {}
    for idx, inst in enumerate(instances):
        if isinstance(inst, dict) and inst.get("id") is not None:
            instance_index_by_id[int(inst["id"])] = idx
    by_inst_layer = {}
    for prim in primitives:
        if not isinstance(prim, dict):
            continue
        key = (int(prim.get("instance", -1)), int(prim.get("layer", -1)))
        by_inst_layer[key] = prim
    batches = descriptor.get("batches") if isinstance(descriptor, dict) else None
    if not isinstance(batches, list):
        return []
    mapping = []
    for batch in batches:
        if not isinstance(batch, dict):
            continue
        batch_id = int(batch.get("batch_id", 0))
        instance_ids = _int_list(batch.get("instance_ids"))
        member_indices = [instance_index_by_id.get(iid) for iid in instance_ids]
        for op in batch.get("ops") or []:
            if not isinstance(op, dict):
                continue
            seq = int(op.get("seq", 0))
            role = op.get("role")
            op_kind = op.get("op_kind")
            primitive_ids = []
            lookup_ok = bool(member_indices) and all(
                ii is not None for ii in member_indices
            )
            if lookup_ok:
                for ii in member_indices:
                    prim = by_inst_layer.get((ii, seq))
                    if prim is None:
                        lookup_ok = False
                        break
                    if role is not None and prim.get("role") != role:
                        lookup_ok = False
                        break
                    if op_kind is not None and prim.get("op") != op_kind:
                        lookup_ok = False
                        break
                    primitive_ids.append(int(prim.get("id")))
            if not lookup_ok:
                primitive_ids = []
            ge_ops = []
            compute_nodes = 0
            view_nodes = 0
            for sub in op.get("ge") or []:
                if not isinstance(sub, dict):
                    continue
                sub_op = sub.get("op")
                ge_ops.append({
                    "op": sub_op,
                    "inputs": list(sub.get("inputs") or []),
                    "outputs": list(sub.get("outputs") or []),
                    "attrs": copy.deepcopy(sub.get("attrs") or {}),
                })
                if sub_op in _VIEW_OPS:
                    view_nodes += 1
                else:
                    compute_nodes += 1
            mapping.append({
                "batch_id": batch_id,
                "seq": seq,
                "layer": seq,
                "role": role,
                "op_kind": op_kind,
                "primitive_ids": primitive_ids,
                "ge": ge_ops,
                "compute_nodes": compute_nodes,
                "view_nodes": view_nodes,
                "output": op.get("output"),
                "shape": _int_list(op.get("shape")),
            })
    return mapping


def build_kge_ledger(
    *,
    cell,
    plan,
    descriptor,
    npz_index=None,
    evidence_root,
    git_commit,
    environment=None,
    plan_json_path=None,
    descriptor_path=None,
    source_refs=None,
):
    """Build a KGE+GE lowered relation ledger from persisted artifacts."""
    cell_doc, cell_path = _read_json_arg(cell, "cell")
    plan_doc, plan_path_in = _read_json_arg(plan, "plan")
    descriptor_doc, descriptor_path_in = _read_json_arg(descriptor, "descriptor")
    plan_path = plan_json_path or plan_path_in
    descriptor_path_resolved = descriptor_path or descriptor_path_in
    npz_entries = _load_json_list(npz_index, "npz index")
    strategy, mapped_strategy, strategy_inferred = _plan_strategy_map(
        plan_doc, descriptor_doc
    )
    display_strategy = strategy_inferred or mapped_strategy or strategy
    env = (
        copy.deepcopy(environment)
        if isinstance(environment, dict)
        else copy.deepcopy(cell_doc.get("environment") or {})
    )
    cell_id = cell_doc.get("cell_id")
    if not cell_id:
        cell_id = _derived_cell_id(cell_doc, display_strategy, "kge")
    lengths = _int_list(cell_doc.get("residue_lengths"))
    if not lengths:
        lengths = _sorted_lengths_by_instance(plan_doc)
    template = plan_doc.get("template") if isinstance(plan_doc.get("template"), dict) else {}
    instances = plan_doc.get("instances") or []
    primitives = plan_doc.get("primitives") or []
    groups = plan_doc.get("groups") or []
    module_type = template.get("type") or plan_doc.get("module")
    module_key = cell_doc.get("module_key") or TEMPLATE_TO_MODULE.get(
        module_type, module_type
    )
    weight_bindings = template.get("weight_bindings") or []
    weight_binding = (
        weight_bindings[0] if len(weight_bindings) == 1 else weight_bindings
    )
    template_layers = len(primitives) // len(instances) if instances else 0
    modules = [{
        "module_key": module_key,
        "template_type": module_type,
        "module_version": template.get("version"),
        "instance_count": len(instances),
        "weight_binding": weight_binding,
        "weight_storage_shared": True,
        "template_inputs": list(template.get("inputs") or []),
        "template_outputs": list(template.get("outputs") or []),
        "primitive_count_per_instance": template_layers,
        "derived_from_template_header": False,
    }]
    per_op_kind = {}
    per_role = {}
    reads_nonempty = 0
    for prim in primitives:
        if not isinstance(prim, dict):
            continue
        op_kind = prim.get("op")
        role = prim.get("role")
        per_op_kind[op_kind] = per_op_kind.get(op_kind, 0) + 1
        per_role[role] = per_role.get(role, 0) + 1
        if prim.get("reads"):
            reads_nonempty += 1
    instance_ids = sorted(
        int(inst["id"])
        for inst in instances
        if isinstance(inst, dict) and inst.get("id") is not None
    )
    plan_sha, _sha_source = _artifact_sha256(plan_path, plan_doc)
    plan_ref = _artifact_ref(plan_path, evidence_root)
    descriptor_sha = (
        _artifact_sha256(descriptor_path_resolved, descriptor_doc)[0]
        if descriptor_path_resolved
        else None
    )
    content_fp, legacy_fp = _plan_fingerprints(plan_doc)
    verify_ok = (
        isinstance(plan_doc.get("verify"), dict)
        and plan_doc["verify"].get("ok") is True
    )
    ppv = int(plan_doc.get("progressive_plan_verified", 0) or 0)
    planner_block = _planner_identity_block(
        plan_doc, cell_doc, content_fp, legacy_fp
    )
    cell_plan = cell_doc.get("plan") if isinstance(cell_doc.get("plan"), dict) else {}
    cell_fp = cell_plan.get("content_fingerprint")
    if cell_fp is None and isinstance(cell_doc.get("planner"), dict):
        cell_fp = cell_doc["planner"].get("content_fingerprint")
    cxx_gate = cell_plan.get("gate") if isinstance(cell_plan.get("gate"), dict) else {}
    cxx_reverify = cxx_gate.get("c_reverify")
    if cxx_reverify not in ("ok", "n/a"):
        cxx_reverify = "ok" if cell_doc.get("mode") == "plan_json" else "n/a"
    plan_identity = {
        "plan_json_path": plan_ref,
        "sha256": plan_sha,
        "schema_version": plan_doc.get("schema_version"),
        "content_fingerprint": content_fp,
        "legacy_fingerprint": legacy_fp,
        "verified": int(bool(verify_ok and ppv == 1)),
        "progressive_plan_verified": ppv,
        "cxx_reverify": cxx_reverify,
        "strategy": strategy,
        "mapped_strategy": mapped_strategy,
        "strategy_inferred": strategy_inferred,
        "strategy_degenerate": bool(
            descriptor_doc.get("strategy_degenerate", False)
        ),
        "planner": planner_block,
        "descriptor_json_path": _artifact_ref(
            descriptor_path_resolved, evidence_root
        ),
        "descriptor_sha256": descriptor_sha,
        "descriptor_content_fingerprint": (
            str(descriptor_doc.get("content_fingerprint"))
            if descriptor_doc.get("content_fingerprint") is not None
            else None
        ),
        "cell_content_fingerprint": (
            str(cell_fp) if cell_fp is not None else content_fp
        ),
    }
    size_histogram = {}
    group_keys = []
    covered = set()
    for group in groups:
        if not isinstance(group, dict):
            continue
        members = group.get("primitives") or []
        size_histogram[str(len(members))] = (
            size_histogram.get(str(len(members)), 0) + 1
        )
        key = group.get("group_key")
        if key not in group_keys:
            group_keys.append(key)
        for pidx in members:
            if isinstance(pidx, int):
                covered.add(pidx)
    semantic_groups_summary = {
        "total": len(groups),
        "size_histogram": size_histogram,
        "group_keys": group_keys,
        "coverage_complete": bool(len(covered) == len(primitives)),
        "cxx_verified": int(bool(verify_ok and ppv == 1)),
    }
    ledger = {
        "schema": LEDGER_SCHEMA,
        "generated_at_utc": _utc_now(),
        "git_commit": str(git_commit) if git_commit is not None else "unknown",
        "evidence_root": str(evidence_root),
        "cell_id": str(cell_id),
        "ledger_source": "kge_scenario_plan",
        "path": "kge_ge_lowered",
        "progressive_plan_verified": ppv,
        "variant": _kge_variant(cell_doc, display_strategy),
        "fixture": _fixture_block(cell_doc, lengths),
        "lengths": lengths,
        "environment": env,
        "modules": modules,
        "primitive_relations_summary": {
            "total": len(primitives),
            "per_op_kind": per_op_kind,
            "per_role": per_role,
            "instance_span": (
                [min(instance_ids), max(instance_ids)]
                if instance_ids else [None, None]
            ),
            "reads_nonempty": reads_nonempty,
            "full_artifact": plan_ref,
            "artifact_sha256": plan_sha,
        },
        "semantic_groups_summary": semantic_groups_summary,
        "execution_groups": _kge_execution_groups(
            plan_doc, descriptor_doc, cell_doc, npz_entries, display_strategy
        ),
        "lowering_map": _kge_lowering_map(plan_doc, descriptor_doc),
        "plan_identity": plan_identity,
        "metrics_ref": _metrics_ref(
            cell_doc, str(cell_id), display_strategy, cell_path,
            evidence_root, "kge",
        ),
        "source_refs": copy.deepcopy(source_refs) if source_refs else [],
    }
    return ledger


def _kge_variant(cell, display_strategy):
    if cell.get("mode") == "auto":
        return "kge_ge_auto"
    strategy = display_strategy or cell.get("manual_strategy") or "unknown"
    return f"kge_ge_manual_{strategy}"


def _legacy_variant(cell, strategy):
    if cell.get("mode") == "direct":
        return "ge_direct_scan"
    mapping = {
        "individual": "ge_naive_individual",
        "grouped_by_length": "ge_manual_grouped_by_length",
        "padded_batch": "ge_manual_padded_batch",
    }
    return mapping.get(strategy, f"ge_manual_{strategy}")


def _legacy_execution_groups(cell, npz_entries, strategy, module_key):
    result_entry = _result_entry(cell, strategy)
    details = result_entry.get("group_details")
    lengths_all = _int_list(cell.get("residue_lengths"))
    groups = []
    if isinstance(details, list) and details:
        for idx, detail in enumerate(details):
            if not isinstance(detail, dict):
                continue
            gidx = int(detail.get("group_id", idx))
            batch_id = int(detail.get("batch_id", gidx))
            instance_ids = _int_list(detail.get("instance_ids"))
            lengths = _int_list(detail.get("lengths"))
            B = int(detail.get("B", len(instance_ids)))
            N = int(detail.get("N", max(lengths) if lengths else 0))
            display_strategy = detail.get("strategy") or strategy
            padded = bool(detail.get("padded", display_strategy == "padded_batch"))
            valid, padding, ratio = _padding_values(lengths, B, N)
            graph = {
                "ge_nodes": (
                    int(detail["ge_nodes"])
                    if detail.get("ge_nodes") is not None else None
                ),
                "node_types": (
                    detail.get("node_types")
                    if isinstance(detail.get("node_types"), dict) else None
                ),
                "graph_input_names": (
                    list(detail["graph_input_names"])
                    if isinstance(detail.get("graph_input_names"), list) else None
                ),
                "graph_output_names": (
                    list(detail["graph_output_names"])
                    if isinstance(detail.get("graph_output_names"), list) else None
                ),
            }
            groups.append({
                "path": "ge_direct_baseline",
                "strategy": display_strategy,
                "batch_id": batch_id,
                "instance_ids": instance_ids,
                "lengths": lengths,
                "B": B,
                "N": N,
                "padding": {
                    "padded": padded,
                    "valid_elements": valid,
                    "padding_elements": padding,
                    "padding_ratio": ratio,
                    "unit": "space_elements",
                    "mask_semantics": _MASK_SEMANTICS.get(
                        module_key, "zero-fill + module mask"
                    ),
                },
                "semantic_group_ids": None,
                "graph": graph,
                "npz_keys": _npz_entries_for_group(
                    npz_entries, display_strategy, batch_id, instance_ids
                ),
                "launches_per_iteration": 1,
                "timing_ref": f"metrics_ref.group_details[{gidx}]",
            })
        return groups
    if npz_entries:
        grouped = {}
        order = []
        for entry in npz_entries:
            if not isinstance(entry, dict):
                continue
            e_strategy = entry.get("strategy")
            if e_strategy not in (None, "", strategy):
                continue
            gid = int(entry.get("group_id", entry.get("batch_id", 0)))
            key = (e_strategy or strategy, gid)
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(entry)
        for (display_strategy, gid) in order:
            entries = sorted(
                grouped[(display_strategy, gid)],
                key=lambda item: int(item.get("instance_id", 0)),
            )
            instance_ids = [int(item.get("instance_id")) for item in entries]
            lengths = [int(item.get("length")) for item in entries]
            B = len(instance_ids)
            N = max(lengths) if lengths else 0
            padded = display_strategy == "padded_batch"
            valid, padding, ratio = _padding_values(lengths, B, N)
            groups.append({
                "path": "ge_direct_baseline",
                "strategy": display_strategy,
                "batch_id": int(entries[0].get("batch_id", gid)),
                "instance_ids": instance_ids,
                "lengths": lengths,
                "B": B,
                "N": N,
                "padding": {
                    "padded": padded,
                    "valid_elements": valid,
                    "padding_elements": padding,
                    "padding_ratio": ratio,
                    "unit": "space_elements",
                    "mask_semantics": _MASK_SEMANTICS.get(
                        module_key, "zero-fill + module mask"
                    ),
                },
                "semantic_group_ids": None,
                "graph": {
                    "ge_nodes": None,
                    "node_types": None,
                    "graph_input_names": None,
                    "graph_output_names": None,
                },
                "npz_keys": _npz_entries_for_group(
                    npz_entries, display_strategy, gid, instance_ids
                ),
                "launches_per_iteration": 1,
                "timing_ref": f"metrics_ref.group_details[{gid}]",
            })
    return groups


def _adapter_ref_path(adapter_py_path):
    raw = str(adapter_py_path)
    absolute = os.path.abspath(raw)
    try:
        if os.path.commonpath([absolute, _REPO_ROOT]) == _REPO_ROOT:
            return os.path.relpath(absolute, _REPO_ROOT).replace(os.sep, "/")
    except ValueError:
        pass
    return raw


def _symbol_spans(tree):
    spans = {}

    def record(name, node):
        if not name:
            return
        start = getattr(node, "lineno", None)
        end = getattr(node, "end_lineno", start)
        if start is not None:
            spans.setdefault(name, []).append((int(start), int(end)))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            record(node.name, node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    record(target.id, node)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for item in target.elts:
                        if isinstance(item, ast.Name):
                            record(item.id, node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            record(node.target.id, node)
    return spans


def parse_adapter_source_refs(adapter_py_path):
    """AST-parse legacy adapter function/assignment line ranges."""
    if not adapter_py_path or not os.path.isfile(str(adapter_py_path)):
        raise ValueError(f"adapter source not found: {adapter_py_path!r}")
    with open(adapter_py_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=str(adapter_py_path))
    file_ref = _adapter_ref_path(adapter_py_path)
    functions = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.setdefault(node.name, node)
    refs = []

    def add(what, symbol, start, end):
        refs.append({
            "what": what,
            "file": file_ref,
            "lines": f"{int(start)}-{int(end)}",
            "symbol": symbol,
        })

    if "legacy_groups" in functions:
        node = functions["legacy_groups"]
        add("grouping", "legacy_groups", node.lineno, node.end_lineno)
    if "run_group" in functions:
        node = functions["run_group"]
        padding_node = None
        for child in ast.walk(node):
            if isinstance(child, ast.If):
                segment = ast.get_source_segment(source, child) or ""
                if "padded_batch" in segment:
                    padding_node = child
                    break
        if padding_node is not None:
            add("padding", "run_group", padding_node.lineno, padding_node.end_lineno)
        add("run_group", "run_group", node.lineno, node.end_lineno)
    if "build_graph" in functions:
        node = functions["build_graph"]
        add("graph", "build_graph", node.lineno, node.end_lineno)
    if "main" in functions:
        node = functions["main"]
        for child in ast.walk(node):
            if isinstance(child, ast.Assign):
                names = [
                    target.id for target in child.targets
                    if isinstance(target, ast.Name)
                ]
                if "strategies" in names:
                    add("strategy_scan", "main", child.lineno, child.end_lineno)
                    break
        add("main", "main", node.lineno, node.end_lineno)
    return refs


def build_legacy_ledger(
    *,
    cell,
    npz_index=None,
    adapter_py_path,
    evidence_root,
    git_commit,
    environment=None,
    source_refs=None,
):
    """Build an observational relation ledger for a legacy GE direct cell."""
    cell_doc, cell_path = _read_json_arg(cell, "cell")
    npz_entries = _load_json_list(npz_index, "npz index")
    if not adapter_py_path:
        raise ValueError("adapter_py_path is required for legacy ledger")
    adapter_refs = parse_adapter_source_refs(adapter_py_path)
    refs = list(adapter_refs)
    if source_refs:
        seen = {
            (ref.get("what"), ref.get("file"), ref.get("lines"), ref.get("symbol"))
            for ref in refs
            if isinstance(ref, dict)
        }
        for ref in source_refs:
            if not isinstance(ref, dict):
                continue
            key = (
                ref.get("what"), ref.get("file"), ref.get("lines"),
                ref.get("symbol"),
            )
            if key not in seen:
                refs.append(copy.deepcopy(ref))
                seen.add(key)
    module_type = cell_doc.get("module") or cell_doc.get("module_key")
    module_key = cell_doc.get("module_key") or TEMPLATE_TO_MODULE.get(
        module_type, module_type
    )
    if module_key not in _LEGACY_TEMPLATES:
        raise ValueError(f"unsupported legacy module_key {module_key!r}")
    template = _LEGACY_TEMPLATES[module_key]
    lengths = _int_list(cell_doc.get("residue_lengths"))
    strategy = _primary_strategy(cell_doc)
    if not strategy and npz_entries:
        first_strategy = next(
            (
                entry.get("strategy")
                for entry in npz_entries
                if isinstance(entry, dict) and entry.get("strategy")
            ),
            None,
        )
        strategy = first_strategy
    if not strategy:
        strategy = "individual"
    execution_groups = _legacy_execution_groups(
        cell_doc, npz_entries, strategy, module_key
    )
    if not lengths:
        id_lengths = {}
        for group in execution_groups:
            for iid, length in zip(
                group["instance_ids"], group["lengths"]
            ):
                id_lengths[int(iid)] = int(length)
        if id_lengths:
            lengths = [
                id_lengths[iid] for iid in sorted(id_lengths)
            ]
    env = (
        copy.deepcopy(environment)
        if isinstance(environment, dict)
        else copy.deepcopy(cell_doc.get("environment") or {})
    )
    instance_count = len(lengths)
    if instance_count == 0 and execution_groups:
        all_ids = sorted({
            int(iid)
            for group in execution_groups
            for iid in group["instance_ids"]
        })
        instance_count = len(all_ids)
    cell_id = cell_doc.get("cell_id")
    if not cell_id:
        cell_id = _derived_cell_id(cell_doc, strategy, "legacy")
    modules = [{
        "module_key": module_key,
        "template_type": cell_doc.get("module") or template["template_type"],
        "module_version": "1",
        "instance_count": instance_count,
        "weight_binding": template["weight_binding"],
        "weight_storage_shared": True,
        "template_inputs": list(_TEMPLATE_INPUTS),
        "template_outputs": list(_TEMPLATE_OUTPUTS),
        "primitive_count_per_instance": template["primitive_count_per_instance"],
        "derived_from_template_header": True,
        "source": "cpp/adapters/ai4s/ai4s_templates.hpp",
    }]
    ledger = {
        "schema": LEDGER_SCHEMA,
        "generated_at_utc": _utc_now(),
        "git_commit": str(git_commit) if git_commit is not None else "unknown",
        "evidence_root": str(evidence_root),
        "cell_id": str(cell_id),
        "ledger_source": "observational_legacy_ge",
        "path": "ge_direct_baseline",
        "progressive_plan_verified": 0,
        "variant": _legacy_variant(cell_doc, strategy),
        "fixture": _fixture_block(cell_doc, lengths),
        "lengths": lengths,
        "environment": env,
        "modules": modules,
        "primitive_relations_summary": None,
        "semantic_groups_summary": None,
        "execution_groups": execution_groups,
        "lowering_map": None,
        "plan_identity": None,
        "metrics_ref": _metrics_ref(
            cell_doc, str(cell_id), strategy, cell_path, evidence_root, "legacy"
        ),
        "source_refs": refs,
    }
    return ledger


def summarize_ledger(ledger):
    """Return compact counts suitable for summary.json ledgers[]."""
    if not isinstance(ledger, dict):
        raise ValueError("ledger must be a dict")
    groups = ledger.get("execution_groups") or []
    prim_summary = ledger.get("primitive_relations_summary")
    sem_summary = ledger.get("semantic_groups_summary")
    modules = ledger.get("modules") or []
    members = 0
    padding_elements = 0
    graph_nodes = 0
    for group in groups:
        if not isinstance(group, dict):
            continue
        members += len(group.get("instance_ids") or [])
        graph = group.get("graph") if isinstance(group.get("graph"), dict) else {}
        node_count = graph.get("ge_nodes")
        if node_count is None:
            node_types = graph.get("node_types")
            if isinstance(node_types, dict):
                node_count = sum(
                    int(count)
                    for node_type, count in node_types.items()
                    if node_type not in ("Data", "Const", "NetOutput")
                )
        if node_count is not None:
            graph_nodes += int(node_count)
        padding = group.get("padding")
        if isinstance(padding, dict) and padding.get("padding_elements") is not None:
            padding_elements += int(padding["padding_elements"])
    ledger_text = json.dumps(
        ledger, sort_keys=True, ensure_ascii=True, separators=(",", ":")
    )
    return {
        "cell_id": ledger.get("cell_id"),
        "ledger_source": ledger.get("ledger_source"),
        "path": ledger.get("path"),
        "modules": len(modules),
        "primitive_relations": (
            int(prim_summary.get("total", 0))
            if isinstance(prim_summary, dict) else 0
        ),
        "semantic_groups": (
            int(sem_summary.get("total", 0))
            if isinstance(sem_summary, dict) else 0
        ),
        "execution_groups": len(groups),
        "members": members,
        "padding_elements": padding_elements,
        "graph_nodes": graph_nodes,
        "ledger_sha256": hashlib.sha256(ledger_text.encode("utf-8")).hexdigest(),
    }


def _verify_line_ref(ref):
    if not isinstance(ref, dict):
        return "source_ref entry is not an object"
    file_ref = ref.get("file")
    lines = ref.get("lines")
    if not isinstance(file_ref, str) or not file_ref:
        return "source_ref missing file"
    if not isinstance(lines, str) or not re.match(r"^\d+(-\d+)?$", lines):
        return f"source_ref lines {lines!r} is not parseable"
    parts = [int(part) for part in lines.split("-")]
    start = parts[0]
    end = parts[1] if len(parts) > 1 else start
    if start < 1 or end < start:
        return f"source_ref lines {lines!r} has invalid range"
    resolved = None
    if os.path.isabs(file_ref):
        if os.path.isfile(file_ref):
            resolved = file_ref
    else:
        for base in (_REPO_ROOT, os.getcwd()):
            candidate = os.path.join(base, file_ref)
            if os.path.isfile(candidate):
                resolved = candidate
                break
    if resolved is None:
        return f"source_ref file {file_ref!r} not resolvable"
    with open(resolved, "r", encoding="utf-8") as fh:
        source = fh.read()
    line_count = len(source.splitlines())
    if end > line_count:
        return (
            f"source_ref {file_ref}:{lines} out of range "
            f"(file has {line_count} lines)"
        )
    symbol = ref.get("symbol")
    if symbol:
        try:
            tree = ast.parse(source, filename=resolved)
        except SyntaxError as exc:
            return f"source_ref file {file_ref!r} is not parseable: {exc}"
        spans = _symbol_spans(tree).get(symbol)
        if not spans:
            return f"source_ref symbol {symbol!r} not found in {file_ref}"
        if not any(
            start >= span_start and end <= span_end
            for span_start, span_end in spans
        ):
            return (
                f"source_ref {file_ref}:{lines} is outside symbol "
                f"{symbol!r} span"
            )
    return None


def _load_plan_for_verify(ledger):
    identity = ledger.get("plan_identity")
    if not isinstance(identity, dict):
        return None
    ref = identity.get("plan_json_path")
    path = _resolve_artifact(ref, ledger.get("evidence_root"))
    if path is None:
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _verify_kge(ledger, errors, side):
    identity = ledger.get("plan_identity")
    if not isinstance(identity, dict):
        errors.append("LG2: KGE plan_identity is missing or null")
        return None
    required = (
        "plan_json_path", "sha256", "schema_version", "content_fingerprint",
        "legacy_fingerprint", "verified", "progressive_plan_verified",
        "strategy", "mapped_strategy", "strategy_inferred", "planner",
        "descriptor_content_fingerprint", "cell_content_fingerprint",
    )
    for field in required:
        if field not in identity:
            errors.append(f"LG2: plan_identity.{field} missing")
    if identity.get("verified") != 1:
        errors.append(
            f"LG2: plan_identity.verified != 1 (actual "
            f"{identity.get('verified')!r})"
        )
    if ledger.get("progressive_plan_verified") != 1:
        errors.append(
            "LG2: progressive_plan_verified != 1 (actual "
            f"{ledger.get('progressive_plan_verified')!r})"
        )
    if identity.get("progressive_plan_verified") != 1:
        errors.append(
            "LG2: plan_identity.progressive_plan_verified != 1 (actual "
            f"{identity.get('progressive_plan_verified')!r})"
        )
    plan_fp = identity.get("content_fingerprint")
    if not isinstance(plan_fp, str) or not plan_fp:
        errors.append("LG2: plan_identity.content_fingerprint missing/empty")
    else:
        for label, value in (
            ("descriptor_content_fingerprint",
             identity.get("descriptor_content_fingerprint")),
            ("cell_content_fingerprint",
             identity.get("cell_content_fingerprint")),
        ):
            if value is None or str(value) == "":
                errors.append(f"LG2: plan_identity.{label} missing")
            elif str(value) != plan_fp:
                errors.append(
                    f"LG2: fingerprint mismatch: content_fingerprint={plan_fp!r} "
                    f"!= {label}={value!r}"
                )
        planner = identity.get("planner")
        if not isinstance(planner, dict):
            errors.append("LG2: plan_identity.planner missing/not object")
        else:
            planner_fp = planner.get("content_fingerprint")
            if planner_fp is None:
                errors.append("LG2: plan_identity.planner.content_fingerprint missing")
            elif str(planner_fp) != plan_fp:
                errors.append(
                    f"LG2: fingerprint mismatch: content_fingerprint={plan_fp!r} "
                    f"!= planner.content_fingerprint={planner_fp!r}"
                )
    strategy = identity.get("strategy")
    if strategy not in PLANNER_TO_DISPLAY:
        errors.append(f"LG2: plan_identity.strategy invalid: {strategy!r}")
    else:
        expected_mapped = PLANNER_TO_DISPLAY[strategy]
        if identity.get("mapped_strategy") != expected_mapped:
            errors.append(
                f"LG2: mapped_strategy {identity.get('mapped_strategy')!r} "
                f"!= {expected_mapped!r}"
            )
        if identity.get("strategy_inferred") != expected_mapped:
            errors.append(
                f"LG2: strategy_inferred {identity.get('strategy_inferred')!r} "
                f"!= {expected_mapped!r}"
            )
    plan_path_ref = identity.get("plan_json_path")
    plan_sha = identity.get("sha256")
    prim_summary = ledger.get("primitive_relations_summary")
    if not isinstance(prim_summary, dict):
        errors.append("LG2: primitive_relations_summary missing/not object")
    else:
        if not plan_path_ref:
            errors.append("LG2: plan_identity.plan_json_path missing")
        if not plan_sha:
            errors.append("LG2: plan_identity.sha256 missing")
        if prim_summary.get("artifact_sha256") != plan_sha:
            errors.append(
                "LG2: primitive_relations_summary.artifact_sha256 "
                f"{prim_summary.get('artifact_sha256')!r} != "
                f"plan_identity.sha256 {plan_sha!r}"
            )
        if not prim_summary.get("full_artifact"):
            errors.append("LG2: primitive_relations_summary.full_artifact missing")
    plan_doc = None
    resolved_plan = _resolve_artifact(plan_path_ref, ledger.get("evidence_root"))
    if plan_path_ref:
        if resolved_plan is None:
            errors.append(
                f"LG2: plan JSON file not found: {plan_path_ref!r}"
            )
        else:
            try:
                actual_sha = _sha256_file(resolved_plan)
            except OSError as exc:
                errors.append(f"LG2: cannot read plan JSON: {exc}")
                actual_sha = None
            if actual_sha is not None:
                if plan_sha and actual_sha != plan_sha:
                    errors.append(
                        f"LG2: plan JSON sha256 mismatch: file={actual_sha} "
                        f"ledger={plan_sha}"
                    )
                try:
                    with open(resolved_plan, "r", encoding="utf-8") as fh:
                        plan_doc = json.load(fh)
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    errors.append(f"LG2: failed to parse plan JSON: {exc}")
            if isinstance(plan_doc, dict):
                recomputed = _recompute_content_fingerprint(plan_doc)
                doc_fp = (
                    plan_doc.get("fingerprints", {}).get("content")
                    if isinstance(plan_doc.get("fingerprints"), dict) else None
                )
                if str(doc_fp) != recomputed:
                    errors.append(
                        f"LG2: plan JSON content fingerprint mismatch: "
                        f"file={doc_fp!r} recomputed={recomputed!r}"
                    )
                if plan_fp is not None and str(doc_fp) != str(plan_fp):
                    errors.append(
                        f"LG2: plan JSON fingerprint {doc_fp!r} != "
                        f"ledger content_fingerprint {plan_fp!r}"
                    )
                if plan_doc.get("progressive_plan_verified") != 1:
                    errors.append(
                        "LG2: plan JSON progressive_plan_verified != 1"
                    )
                verify_block = plan_doc.get("verify")
                if not isinstance(verify_block, dict) or verify_block.get("ok") is not True:
                    errors.append("LG2: plan JSON verify.ok is not true")
                if identity.get("schema_version") != plan_doc.get("schema_version"):
                    errors.append(
                        "LG2: schema_version mismatch between ledger and plan JSON"
                    )
                modules = ledger.get("modules") or []
                if modules and isinstance(modules[0], dict):
                    if modules[0].get("instance_count") != len(plan_doc.get("instances") or []):
                        errors.append(
                            "LG2: modules[0].instance_count != plan instances"
                        )
                if isinstance(prim_summary, dict):
                    if prim_summary.get("total") != len(plan_doc.get("primitives") or []):
                        errors.append(
                            "LG2: primitive_relations_summary.total != plan primitives"
                        )
                sem_summary = ledger.get("semantic_groups_summary")
                if isinstance(sem_summary, dict):
                    if sem_summary.get("total") != len(plan_doc.get("groups") or []):
                        errors.append(
                            "LG2: semantic_groups_summary.total != plan groups"
                        )
                    if sem_summary.get("coverage_complete") is not True:
                        errors.append(
                            "LG2: semantic_groups_summary.coverage_complete is not true"
                        )
    return plan_doc


def _verify_kge_groups(ledger, errors):
    groups = ledger.get("execution_groups")
    modules = ledger.get("modules") or []
    sem_summary = ledger.get("semantic_groups_summary")
    if not isinstance(groups, list) or not groups:
        errors.append("LG3: KGE execution_groups missing/empty")
        return 0
    instance_count = None
    template_layers = None
    if not modules or not isinstance(modules[0], dict):
        errors.append("LG3: modules missing/empty")
    else:
        instance_count = modules[0].get("instance_count")
        template_layers = modules[0].get("primitive_count_per_instance")
        if not isinstance(instance_count, int) or instance_count <= 0:
            errors.append(f"LG3: invalid instance_count {instance_count!r}")
        if not isinstance(template_layers, int) or template_layers <= 0:
            errors.append(
                f"LG3: invalid primitive_count_per_instance {template_layers!r}"
            )
    seen_instances = set()
    seen_batches = set()
    all_semantic_ids = []
    for idx, group in enumerate(groups):
        if not isinstance(group, dict):
            errors.append(f"LG3: execution_groups[{idx}] is not an object")
            continue
        batch_id = group.get("batch_id")
        if batch_id in seen_batches:
            errors.append(f"LG3: duplicate execution group batch_id {batch_id!r}")
        seen_batches.add(batch_id)
        iids = group.get("instance_ids")
        lengths = group.get("lengths")
        if not isinstance(iids, list) or not iids:
            errors.append(f"LG3: group {batch_id}: instance_ids missing/empty")
            continue
        if not isinstance(lengths, list) or len(lengths) != len(iids):
            errors.append(
                f"LG3: group {batch_id}: lengths count != instance_ids count"
            )
        if group.get("B") != len(iids):
            errors.append(
                f"LG3: group {batch_id}: B={group.get('B')!r} != "
                f"len(instance_ids)={len(iids)}"
            )
        for iid in iids:
            if iid in seen_instances:
                errors.append(
                    f"LG3: instance {iid!r} appears in more than one execution group"
                )
            seen_instances.add(iid)
        if template_layers is not None:
            sids = group.get("semantic_group_ids")
            if not isinstance(sids, list):
                errors.append(
                    f"LG3: group {batch_id}: semantic_group_ids missing/not list"
                )
            else:
                if len(sids) != template_layers:
                    errors.append(
                        f"LG3: group {batch_id}: semantic_group_ids count "
                        f"{len(sids)} != template layers {template_layers}"
                    )
                if any(sid is None for sid in sids):
                    errors.append(
                        f"LG3: group {batch_id}: semantic_group_ids has missing "
                        "layer coverage"
                    )
                valid_ids = [sid for sid in sids if isinstance(sid, int)]
                if len(valid_ids) != len(set(valid_ids)):
                    errors.append(
                        f"LG3: group {batch_id}: duplicate semantic_group_ids"
                    )
                all_semantic_ids.extend(valid_ids)
    if isinstance(instance_count, int) and instance_count > 0:
        expected = set(range(1, instance_count + 1))
        missing = sorted(expected - seen_instances)
        extra = sorted(seen_instances - expected)
        if missing:
            errors.append(f"LG3: missing instance_ids in execution_groups: {missing}")
        if extra:
            errors.append(f"LG3: unexpected instance_ids in execution_groups: {extra}")
    if len(all_semantic_ids) != len(set(all_semantic_ids)):
        errors.append("LG3: semantic_group_ids duplicated across execution groups")
    if isinstance(sem_summary, dict):
        total_groups = sem_summary.get("total")
        if isinstance(total_groups, int) and len(set(all_semantic_ids)) != total_groups:
            errors.append(
                "LG3: semantic group coverage "
                f"{len(set(all_semantic_ids))} != semantic_groups_summary.total "
                f"{total_groups}"
            )
    else:
        errors.append("LG3: semantic_groups_summary missing/not object")
    return template_layers or 0


def _verify_kge_lowering_map(ledger, errors, template_layers, plan_doc):
    lowering_map = ledger.get("lowering_map")
    group_ids = {
        group.get("batch_id"): group
        for group in (ledger.get("execution_groups") or [])
        if isinstance(group, dict)
    }
    if not isinstance(lowering_map, list) or not lowering_map:
        errors.append("LG4: KGE lowering_map missing/empty")
        return
    if template_layers <= 0:
        errors.append("LG4: cannot determine template layer count")
        return
    by_batch = {}
    seen_map_keys = set()
    for idx, item in enumerate(lowering_map):
        if not isinstance(item, dict):
            errors.append(f"LG4: lowering_map[{idx}] is not an object")
            continue
        batch_id = item.get("batch_id")
        layer = item.get("layer", item.get("seq"))
        key = (batch_id, layer)
        if key in seen_map_keys:
            errors.append(f"LG4: duplicate lowering_map entry for batch {batch_id} layer {layer}")
        seen_map_keys.add(key)
        group = group_ids.get(batch_id)
        if group is None:
            errors.append(
                f"LG4: lowering_map batch_id {batch_id!r} has no execution group"
            )
            B = None
        else:
            B = group.get("B")
        pids = item.get("primitive_ids")
        if not isinstance(pids, list):
            errors.append(
                f"LG4: batch {batch_id} layer {layer}: primitive_ids missing/not list"
            )
        else:
            if B is not None and len(pids) != B:
                errors.append(
                    f"LG4: batch {batch_id} layer {layer}: primitive_ids count "
                    f"{len(pids)} != B {B}"
                )
            if len(pids) != len(set(pids)):
                errors.append(
                    f"LG4: batch {batch_id} layer {layer}: duplicate primitive_ids"
                )
            if any(not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0 for pid in pids):
                errors.append(
                    f"LG4: batch {batch_id} layer {layer}: invalid primitive_ids"
                )
        if not isinstance(item.get("role"), str) or not item.get("role"):
            errors.append(f"LG4: batch {batch_id} layer {layer}: missing role")
        if not isinstance(item.get("op_kind"), str) or not item.get("op_kind"):
            errors.append(f"LG4: batch {batch_id} layer {layer}: missing op_kind")
        by_batch.setdefault(batch_id, set()).add(layer)
    for batch_id, group in group_ids.items():
        layers = by_batch.get(batch_id, set())
        expected = set(range(int(template_layers)))
        missing = sorted(expected - layers)
        extra = sorted(layer for layer in layers if layer not in expected)
        if missing:
            errors.append(
                f"LG4: batch {batch_id}: lowering_map missing layers {missing}"
            )
        if extra:
            errors.append(
                f"LG4: batch {batch_id}: lowering_map has unexpected layers {extra}"
            )
    if isinstance(plan_doc, dict):
        primitives = plan_doc.get("primitives") or []
        instances = plan_doc.get("instances") or []
        id_to_index = {
            int(inst["id"]): idx
            for idx, inst in enumerate(instances)
            if isinstance(inst, dict) and inst.get("id") is not None
        }
        by_inst_layer = {}
        for prim in primitives:
            if not isinstance(prim, dict):
                continue
            key = (int(prim.get("instance", -1)), int(prim.get("layer", -1)))
            by_inst_layer[key] = prim
        for item in lowering_map:
            if not isinstance(item, dict):
                continue
            batch_id = item.get("batch_id")
            layer = item.get("layer", item.get("seq"))
            group = group_ids.get(batch_id)
            if not isinstance(group, dict):
                continue
            pids = item.get("primitive_ids")
            if not isinstance(pids, list):
                continue
            member_indices = [
                id_to_index.get(int(iid)) for iid in (group.get("instance_ids") or [])
            ]
            expected_pids = []
            ok = True
            for ii in member_indices:
                if ii is None:
                    ok = False
                    break
                prim = by_inst_layer.get((ii, int(layer)))
                if prim is None:
                    ok = False
                    break
                if prim.get("role") != item.get("role") or prim.get("op") != item.get("op_kind"):
                    ok = False
                    break
                expected_pids.append(int(prim.get("id")))
            if ok and pids != expected_pids:
                errors.append(
                    f"LG4: batch {batch_id} layer {layer}: primitive_ids do not "
                    "match plan primitives"
                )


def _verify_lg5(ledger, errors):
    lengths_all = ledger.get("lengths")
    if not isinstance(lengths_all, list) or not lengths_all:
        errors.append("LG5: ledger lengths missing/empty")
        lengths_all = []
    else:
        lengths_all = [int(length) for length in lengths_all]
    groups = ledger.get("execution_groups")
    if not isinstance(groups, list) or not groups:
        errors.append("LG5: execution_groups missing/empty")
        return
    total_valid = 0
    for idx, group in enumerate(groups):
        if not isinstance(group, dict):
            continue
        batch_id = group.get("batch_id", idx)
        lengths = group.get("lengths")
        iids = group.get("instance_ids")
        if not isinstance(lengths, list) or not lengths:
            errors.append(f"LG5: group {batch_id}: lengths missing/empty")
            continue
        lengths = [int(length) for length in lengths]
        B = group.get("B")
        N = group.get("N")
        if not isinstance(B, int) or B != len(lengths):
            errors.append(f"LG5: group {batch_id}: B={B!r} != len(lengths)={len(lengths)}")
        if not isinstance(N, int) or N <= 0:
            errors.append(f"LG5: group {batch_id}: invalid N={N!r}")
            continue
        if any(length <= 0 for length in lengths):
            errors.append(f"LG5: group {batch_id}: non-positive length in {lengths}")
        max_length = max(lengths)
        if N != max_length:
            errors.append(
                f"LG5: group {batch_id}: N={N} != max(lengths)={max_length}"
            )
        valid, padding, ratio = _padding_values(lengths, len(lengths), N)
        total_valid += valid
        padding_block = group.get("padding")
        if not isinstance(padding_block, dict):
            errors.append(f"LG5: group {batch_id}: padding block missing")
            continue
        strategy = group.get("strategy")
        padded = padding_block.get("padded")
        expected_padded = strategy == "padded_batch"
        if bool(padded) != expected_padded:
            errors.append(
                f"LG5: group {batch_id}: padding.padded={padded!r} "
                f"disagrees with strategy {strategy!r}"
            )
        if expected_padded:
            if N != max_length:
                errors.append(
                    f"LG5: group {batch_id}: padded N={N} != max(lengths)={max_length}"
                )
        else:
            if any(length != N for length in lengths):
                errors.append(
                    f"LG5: group {batch_id}: non-padded lengths {lengths} "
                    f"not equal to N={N}"
                )
            if padding != 0:
                errors.append(
                    f"LG5: group {batch_id}: non-padded padding_elements={padding} != 0"
                )
        if padding_block.get("valid_elements") != valid:
            errors.append(
                f"LG5: group {batch_id}: valid_elements "
                f"{padding_block.get('valid_elements')!r} != {valid}"
            )
        if padding_block.get("padding_elements") != padding:
            errors.append(
                f"LG5: group {batch_id}: padding_elements "
                f"{padding_block.get('padding_elements')!r} != {padding}"
            )
        recorded_ratio = padding_block.get("padding_ratio")
        if not isinstance(recorded_ratio, (int, float)) or abs(
            float(recorded_ratio) - ratio
        ) > 1e-6:
            errors.append(
                f"LG5: group {batch_id}: padding_ratio "
                f"{recorded_ratio!r} != {ratio!r}"
            )
        if padding_block.get("unit") != "space_elements":
            errors.append(
                f"LG5: group {batch_id}: padding.unit != 'space_elements'"
            )
        if isinstance(iids, list):
            for iid, length in zip(iids, lengths):
                if (
                    isinstance(iid, int)
                    and 0 < iid <= len(lengths_all)
                    and lengths_all[iid - 1] != length
                ):
                    errors.append(
                        f"LG5: group {batch_id}: instance {iid} length {length} "
                        f"!= ledger lengths[{iid - 1}]={lengths_all[iid - 1]}"
                    )
    if lengths_all:
        expected_total = sum(length * length for length in lengths_all)
        if total_valid != expected_total:
            errors.append(
                f"LG5: sum(valid_elements)={total_valid} != "
                f"sum(lengths^2)={expected_total}"
            )


def _verify_legacy(ledger, errors):
    if ledger.get("progressive_plan_verified") != 0:
        errors.append(
            "LG6: legacy progressive_plan_verified != 0 (actual "
            f"{ledger.get('progressive_plan_verified')!r})"
        )
    if ledger.get("plan_identity") is not None:
        errors.append("LG6: legacy plan_identity must be null")
    if ledger.get("lowering_map") is not None:
        errors.append("LG6: legacy lowering_map must be null")
    refs = ledger.get("source_refs")
    if not isinstance(refs, list) or not refs:
        errors.append("LG6: legacy source_refs missing/empty")
        return
    for idx, ref in enumerate(refs):
        problem = _verify_line_ref(ref)
        if problem:
            errors.append(f"LG6: source_refs[{idx}]: {problem}")


def verify_ledger(ledger, side=None):
    """Return a list of fail-closed verification errors (LG1..LG7 prefixes)."""
    errors = []
    if not isinstance(ledger, dict):
        return ["LG1: ledger must be an object"]
    if ledger.get("schema") != LEDGER_SCHEMA:
        errors.append(
            f"LG1: schema {ledger.get('schema')!r} != {LEDGER_SCHEMA!r}"
        )
    source = ledger.get("ledger_source")
    path = ledger.get("path")
    if source == "kge_scenario_plan":
        actual_side = "kge"
        if path != "kge_ge_lowered":
            errors.append(
                f"LG1: ledger_source={source!r} requires path='kge_ge_lowered', "
                f"got {path!r}"
            )
    elif source == "observational_legacy_ge":
        actual_side = "legacy"
        if path != "ge_direct_baseline":
            errors.append(
                f"LG1: ledger_source={source!r} requires "
                f"path='ge_direct_baseline', got {path!r}"
            )
    else:
        actual_side = None
        errors.append(
            f"LG1: unknown ledger_source/path combination: "
            f"{source!r}/{path!r}"
        )
    if side is not None:
        normalized = str(side).lower()
        if normalized in ("direct", "legacy", "ge_direct_baseline"):
            expected_side = "legacy"
        elif normalized in ("kge", "lowered", "kge_ge_lowered"):
            expected_side = "kge"
        else:
            expected_side = None
            errors.append(f"LG1: unknown verify side {side!r}")
        if expected_side and actual_side and expected_side != actual_side:
            errors.append(
                f"LG1: ledger side {actual_side!r} != expected side "
                f"{expected_side!r}"
            )
    if actual_side == "kge":
        plan_doc = _verify_kge(ledger, errors, side)
        template_layers = _verify_kge_groups(ledger, errors)
        _verify_kge_lowering_map(ledger, errors, template_layers, plan_doc)
    elif actual_side == "legacy":
        _verify_legacy(ledger, errors)
    elif source in (None, ""):
        pass
    _verify_lg5(ledger, errors)
    return errors


def _execution_groups_of(value):
    if isinstance(value, dict):
        groups = value.get("execution_groups")
        return groups if isinstance(groups, list) else []
    if isinstance(value, list):
        return value
    return []


def compare_execution_group_multiset(left, right):
    """LG7: compare execution groups by (instance_ids, lengths) multiset."""
    from collections import Counter

    def signature(group):
        if not isinstance(group, dict):
            return ((), ())
        return (
            tuple(int(x) for x in (group.get("instance_ids") or [])),
            tuple(int(x) for x in (group.get("lengths") or [])),
        )

    left_groups = _execution_groups_of(left)
    right_groups = _execution_groups_of(right)
    left_counter = Counter(signature(group) for group in left_groups)
    right_counter = Counter(signature(group) for group in right_groups)
    matched = sum((left_counter & right_counter).values())
    left_only = list((left_counter - right_counter).elements())
    right_only = list((right_counter - left_counter).elements())
    ok = not left_only and not right_only and len(left_groups) == len(right_groups)
    errors = []
    if not ok:
        errors.append(
            "LG7: structure_mismatch: execution group (instance_ids, lengths) "
            f"multiset differs (left={len(left_groups)}, right={len(right_groups)}, "
            f"left_only={len(left_only)}, right_only={len(right_only)})"
        )
    return {
        "ok": ok,
        "structure_mismatch": not ok,
        "left_count": len(left_groups),
        "right_count": len(right_groups),
        "matched": matched,
        "left_only": [
            {"instance_ids": list(iids), "lengths": list(lens)}
            for iids, lens in left_only
        ],
        "right_only": [
            {"instance_ids": list(iids), "lengths": list(lens)}
            for iids, lens in right_only
        ],
        "ignored_order": True,
        "errors": errors,
    }


def write_ledger(path, ledger):
    """Persist a ledger JSON document, creating parent directories if needed."""
    parent = os.path.dirname(os.path.abspath(str(path)))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _default_git_commit():
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if proc.returncode != 0:
        return "unknown"
    commit = (proc.stdout or "").strip()
    return commit or "unknown"


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Build an OF-GE-Orch relation ledger JSON"
    )
    parser.add_argument("--side", required=True, choices=["kge", "legacy"])
    parser.add_argument("--cell-json", required=True)
    parser.add_argument("--plan-json", default=None)
    parser.add_argument("--descriptor-json", default=None)
    parser.add_argument("--npz-index", default=None)
    parser.add_argument("--adapter-py", default=None)
    parser.add_argument("--evidence-root", default="")
    parser.add_argument("--git-commit", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--strict", action="store_true")
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.side == "kge":
        if not args.plan_json:
            parser.error("--plan-json is required for --side kge")
        if not args.descriptor_json:
            parser.error("--descriptor-json is required for --side kge")
    if args.side == "legacy" and not args.adapter_py:
        parser.error("--adapter-py is required for --side legacy")
    evidence_root = args.evidence_root or "."
    git_commit = args.git_commit or _default_git_commit()
    try:
        cell_doc, cell_path = _read_json_arg(args.cell_json, "cell")
        if not cell_doc.get("cell_id"):
            cell_doc["cell_id"] = os.path.splitext(
                os.path.basename(str(args.cell_json))
            )[0]
        if not cell_doc.get("_cell_json_path"):
            cell_doc["_cell_json_path"] = _artifact_ref(
                args.cell_json, evidence_root
            )
        try:
            if args.side == "kge":
                plan_doc = _load_json_doc(args.plan_json, "plan")
                descriptor_doc = _load_json_doc(
                    args.descriptor_json, "descriptor"
                )
                npz_index = (
                    _load_json_list(args.npz_index, "npz index")
                    if args.npz_index else None
                )
                ledger = build_kge_ledger(
                    cell=cell_doc,
                    plan=plan_doc,
                    descriptor=descriptor_doc,
                    npz_index=npz_index,
                    evidence_root=evidence_root,
                    git_commit=git_commit,
                    plan_json_path=args.plan_json,
                    descriptor_path=args.descriptor_json,
                )
            else:
                npz_index = (
                    _load_json_list(args.npz_index, "npz index")
                    if args.npz_index else None
                )
                ledger = build_legacy_ledger(
                    cell=cell_doc,
                    npz_index=npz_index,
                    adapter_py_path=args.adapter_py,
                    evidence_root=evidence_root,
                    git_commit=git_commit,
                )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        write_ledger(args.out, ledger)
        errors = verify_ledger(ledger, side=args.side)
        for error in errors:
            print(error, file=sys.stderr)
        if errors and args.strict:
            return 1
        return 0
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
