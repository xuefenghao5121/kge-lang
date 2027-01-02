#!/usr/bin/env python3
"""Host-only tests for the OF-GE-Orch paired benchmark driver (H1-H13).

No NPU, GE or CANN runtime is required.  Integration sub-tests that need a
compiled planner binary skip with an explicit SKIP line when it is absent.
"""
import argparse
import ast
import contextlib
import copy
import fcntl
import io
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import bench_ai4s_openfold_ge_orch as orch  # noqa: E402
import of_ge_orch_ledger as ledger_mod  # noqa: E402

T5_ROOT = orch.T5_ROOT
FIXTURE_LENGTHS = [59, 59, 48, 48, 32, 32]
MODULES = ["pair", "triangle", "attention", "evoformer_small"]
MODULE_SPECS = {
    "pair": ("PairTransition", {"c_z": 16, "c_hidden": 32}),
    "triangle": (
        "TriangleMultiplicativeUpdate", {"c_z": 16, "c_hidden": 8}
    ),
    "attention": (
        "OpenFoldTriangleAttention",
        {"c_z": 16, "heads": 4, "head_dim": 4},
    ),
    "evoformer_small": ("EvoformerSmallStack", {"c_z": 16, "c_hidden": 8}),
}


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def dump_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return path


def close(a, b, tol=1e-9):
    check(a is not None and b is not None, f"compare None: {a!r} vs {b!r}")
    return abs(float(a) - float(b)) <= tol


def planned_for(variant):
    return {
        "variant": variant,
        "path": orch.VARIANT_PATH[variant],
        "kind": orch.VARIANT_KIND[variant],
        "expected_strategy": (
            None if orch.VARIANT_KIND[variant] == "auto"
            else orch.VARIANT_STRATEGY[variant]
        ),
        "module": "pair",
        "round": 1,
        "cell_id": f"r01__o01__pair__{variant}",
    }


def direct_doc(strategy, *, steady=1.5, graph_construct=1.0,
               graph_build=2.0, input_h2d=0.5):
    return {
        "backend": "ge",
        "path": "ge_direct_baseline",
        "module": "PairTransition",
        "module_key": "pair",
        "precision": "fp32",
        "residue_lengths": list(FIXTURE_LENGTHS),
        "mode": "manual_strategy",
        "kge_bound": 0,
        "manual_baseline": 1,
        "progressive_plan_verified": 0,
        "manual_strategy": strategy,
        "auto_selected_strategy": None,
        "planner": None,
        "plan": None,
        "lowering": None,
        "results": {
            strategy: {
                "groups": 1,
                "validation_ok": 1,
                "steady_median_ms_sum": steady,
                "steady_min_ms_sum": steady * 0.9,
                "cold_ms_sum": 10.0,
                "graph_build_ms_sum": graph_build,
                "graph_construct_ms_sum": graph_construct,
                "input_h2d_ms_sum": input_h2d,
                "d2h_ms_sum": 0.2,
                "validation_ms_sum": 0.1,
                "npz_write_ms_sum": 0.05,
                "session_teardown_ms_sum": 0.01,
                "adapter_e2e_ms": 12.0,
                "max_abs_err": 5e-7,
                "group_details": [{
                    "validation_ok": 1,
                    "instance_ids": [1, 2],
                    "lengths": [59, 59],
                    "B": 2,
                    "N": 59,
                    "ge_nodes": 9,
                    "node_types": {"MatMulV2": 2},
                    "graph_input_names": ["x"],
                    "graph_output_names": ["y"],
                }],
            }
        },
        "plan_plus_steady_ms": None,
        "validation_ok": 1,
    }


def kge_doc(strategy, *, steady=1.6, auto=False,
            selected=None, auto_marker=None):
    selected = selected or strategy
    plan_block = {
        "source": "planner",
        "progressive_plan_verified": 1,
        "content_fingerprint": "123456789",
        "legacy_fingerprint": "987654321",
        "instances": 6,
        "primitives": 24,
        "groups": 6,
        "plan_ms": 5.0,
        "planner_ms": 4.0,
        "plan_load_ms": 0.3,
        "verified": 1,
        "gate": {
            "schema_ok": 1,
            "fingerprint_ok": 1,
            "structure_ok": 1,
            "c_reverify": "n/a",
        },
    }
    lowering = {
        "version": "of_ge_lowering_v1",
        "ms": 9.0,
        "lowering_ms": 6.0,
        "lowering_body_ms": 6.0,
        "plan_batches_ms": 2.0,
        "descriptor_validate_ms": 1.0,
        "internal_plan_batches_ms": 2.0,
        "internal_load_plan_ms": 1.0,
        "total_ms": 10.0,
        "strategy_inferred": selected,
        "strategy_degenerate": False,
        "batches": 1,
        "ops_per_batch": [4],
        "unsupported": [],
    }
    planner = {
        "module": "PairTransition",
        "strategy": orch.orch_ledger.PLANNER_TO_DISPLAY.get(
            {"individual": "individual",
             "grouped_by_length": "grouped",
             "padded_batch": "padded"}.get(selected, "individual")
        ),
        "mapped_strategy": selected,
        "verified": 1,
        "cold_plan_ms": 0.5,
        "cache_hit_median_ms": 0.0,
        "estimated_ms": 0.4,
        "estimated_by_strategy": {
            "individual": 1.0, "grouped": 0.8, "padded": 0.6,
        },
        "forced": 0 if auto else 1,
        "select_ms": 0.1,
        "content_fingerprint": "123456789",
        "legacy_fingerprint": "987654321",
        "build_ms_by_strategy": {},
        "verify_ms_by_strategy": {},
    }
    doc = {
        "backend": "ge",
        "path": "kge_ge_lowered",
        "module": "PairTransition",
        "module_key": "pair",
        "precision": "fp32",
        "residue_lengths": list(FIXTURE_LENGTHS),
        "mode": "auto" if auto else "manual_strategy",
        "kge_bound": 1,
        "manual_baseline": 0,
        "progressive_plan_verified": 1,
        "manual_strategy": None if auto else strategy,
        "auto_selected_strategy": selected if auto else None,
        "planner": planner,
        "plan": plan_block,
        "lowering": lowering,
        "results": {
            selected: {
                "groups": 1,
                "validation_ok": 1,
                "steady_median_ms_sum": steady,
                "steady_min_ms_sum": steady * 0.9,
                "cold_ms_sum": 10.0,
                "graph_build_ms_sum": 4.0,
                "graph_construct_ms_sum": 5.0,
                "session_teardown_ms_sum": 0.01,
                "input_h2d_ms_sum": 0.6,
                "d2h_ms_sum": 0.7,
                "validation_ms_sum": 0.2,
                "npz_write_ms_sum": 0.05,
                "adapter_e2e_ms": 6.0,
                "lowering_ms_sum": 1.0,
                "padding_elements": 7268,
                "max_abs_err": 5e-7,
                "group_details": [{
                    "validation_ok": 1,
                    "instance_ids": [1, 2],
                    "lengths": [59, 59],
                    "B": 2,
                    "N": 59,
                    "ge_nodes": 10,
                    "node_types": {"LayerNorm": 1, "MatMulV2": 2},
                    "graph_input_names": ["x"],
                    "graph_output_names": ["y"],
                }],
            }
        },
        "plan_plus_steady_ms": 6.6,
        "validation_ok": 1,
        "ge_es_import_ms": 0.0,
        "adapter_e2e_ms": 6.0,
    }
    if auto_marker is not None:
        doc["auto"] = auto_marker
    return doc


def legacy_cell_doc(strategy, group_specs, *, module_key="pair",
                    module_type="PairTransition"):
    details = []
    for gidx, (N, ids, lengths, ge_nodes) in enumerate(group_specs):
        details.append({
            "group_id": gidx,
            "batch_id": gidx,
            "strategy": strategy,
            "N": N,
            "B": len(ids),
            "instance_ids": list(ids),
            "lengths": list(lengths),
            "lowering_ms": None,
            "graph_construct_ms": 1.0,
            "graph_build_ms": 2.0,
            "input_h2d_ms": 0.1,
            "cold_ms": 10.0,
            "steady_median_ms": 1.0,
            "steady_min_ms": 0.9,
            "host_submit_ms_median": 0.01,
            "sync_wait_ms_median": 0.02,
            "d2h_ms": 0.2,
            "validation_ms": 0.1,
            "npz_write_ms": 0.05,
            "session_teardown_ms": 0.01,
            "max_abs_err": 5e-7,
            "validation_ok": 1,
            "ge_nodes": ge_nodes,
        })
    return {
        "backend": "ge",
        "path": "ge_direct_baseline",
        "module": module_type,
        "module_key": module_key,
        "precision": "fp32",
        "residue_lengths": list(FIXTURE_LENGTHS),
        "module_params": {"c_z": 16, "c_hidden": 32},
        "mode": "manual_strategy",
        "kge_bound": 0,
        "manual_baseline": 1,
        "progressive_plan_verified": 0,
        "manual_strategy": strategy,
        "auto_selected_strategy": None,
        "planner": None,
        "plan": None,
        "lowering": None,
        "results": {
            strategy: {
                "groups": len(details),
                "validation_ok": 1,
                "max_abs_err": 5e-7,
                "e2e_ms_sum": 1.0,
                "steady_median_ms_sum": 1.0,
                "group_details": details,
            }
        },
        "plan_plus_steady_ms": None,
        "validation_ok": 1,
    }


def make_npz_pair(base_dir, *, strategy="individual", instances=None,
                  c_dim=3):
    import numpy as np
    if instances is None:
        instances = [
            (1, 59), (2, 59), (3, 48), (4, 48), (5, 32), (6, 32),
        ]
    direct_dir = os.path.join(base_dir, "direct")
    lowered_dir = os.path.join(base_dir, "lowered")
    os.makedirs(direct_dir, exist_ok=True)
    os.makedirs(lowered_dir, exist_ok=True)
    d_index, l_index = [], []
    for idx, (instance_id, length) in enumerate(instances):
        ref = (
            np.arange(length * length * c_dim, dtype=np.float32)
            .reshape(length, length, c_dim) / 1000.0
        )
        out = ref + np.float32(1e-4 * (idx + 1))
        for directory, entries, prefix in (
            (direct_dir, d_index, "d"), (lowered_dir, l_index, "l")
        ):
            filename = (
                f"{strategy}__group000__instance{instance_id:03d}"
                f"__L{length}.npz"
            )
            np.savez(
                os.path.join(directory, filename),
                output=out,
                reference=ref,
                abs_err=np.abs(out - ref).astype(np.float32),
                max_abs_err=np.float32(np.abs(out - ref).max()),
                instance_id=np.int64(instance_id),
                length=np.int64(length),
                batch_index=np.int64(0),
                strategy=np.asarray(strategy),
            )
            entries.append({
                "strategy": strategy,
                "group_id": 0,
                "batch_id": 0,
                "instance_id": instance_id,
                "length": length,
                "file": filename,
                "max_abs_err": float(np.abs(out - ref).max()),
                "validation_ok": 1,
            })
    for directory, entries in ((direct_dir, d_index), (lowered_dir, l_index)):
        with open(
            os.path.join(directory, "index.json"), "w", encoding="utf-8"
        ) as fh:
            json.dump(entries, fh, indent=2)
    return direct_dir, lowered_dir


def prepare_plan_artifacts(planner, tmpdir, module_key="pair"):
    import kge_ge_lowering as lowering
    template_type, module_params = MODULE_SPECS[module_key]
    out = {}
    for display in orch.MANUAL_STRATEGIES:
        planner_strategy = lowering.DISPLAY_TO_PLANNER[display]
        base = os.path.join(
            tmpdir, "precomputed", module_key, display
        )
        plan_path = base + ".scenario_plan.json"
        descriptor_path = base + ".descriptor.json"
        os.makedirs(os.path.dirname(plan_path), exist_ok=True)
        summary = lowering.run_planner(
            planner,
            template_type,
            FIXTURE_LENGTHS,
            strategy=planner_strategy,
            dump_plan_json=plan_path,
            module_params=module_params,
        )
        plan = lowering.load_scenario_plan(plan_path)
        descriptor = lowering.lower_openfold_scenario(plan)
        dump_json(descriptor_path, descriptor)
        out[display] = {
            "plan_path": plan_path,
            "descriptor_path": descriptor_path,
            "summary": summary,
            "plan": plan,
            "descriptor": descriptor,
            "module_key": module_key,
            "template_type": template_type,
            "module_params": module_params,
        }
    return out


FAKE_ADAPTER_SOURCE = r'''#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import sys
import numpy as np

SCRIPTS_DIR = __SCRIPTS_DIR__


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module")
    parser.add_argument("--manual-strategy")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--planner")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--iters", type=int)
    parser.add_argument("--lengths")
    parser.add_argument("--openfold-source")
    parser.add_argument("--fixture")
    parser.add_argument("--out-json")
    parser.add_argument("--out-npz")
    parser.add_argument("--plan-out")
    parser.add_argument("--descriptor-out")
    parser.add_argument("--fake-state")
    args, _unknown = parser.parse_known_args()
    with open(args.fake_state, "r", encoding="utf-8") as fh:
        state = json.load(fh)
    cell_id = os.path.splitext(os.path.basename(args.out_json))[0]
    parts = cell_id.split("__")
    module = parts[2]
    variant = parts[3]
    if variant == "kge_ge_auto":
        selected = "padded_batch"
        kind = "auto"
        strategy_display = selected
    else:
        selected = None
        kind = "manual"
        strategy_display = args.manual_strategy
    entry = state["%s:%s" % (module, strategy_display)]
    with open(entry["plan_path"], "r", encoding="utf-8") as fh:
        plan = json.load(fh)
    with open(entry["descriptor_path"], "r", encoding="utf-8") as fh:
        descriptor = json.load(fh)
    if args.plan_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.plan_out)),
                    exist_ok=True)
        shutil.copyfile(entry["plan_path"], args.plan_out)
    if args.descriptor_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.descriptor_out)),
                    exist_ok=True)
        shutil.copyfile(entry["descriptor_path"], args.descriptor_out)
    lengths = [int(req["residue_length"]) for req in plan["requests"]]
    batches = descriptor["batches"]
    group_count = max(1, len(batches))
    if variant == "ge_naive_individual":
        steady_target = 4.0
    elif variant == "ge_manual_grouped_by_length":
        steady_target = 2.0
    elif variant == "ge_manual_padded_batch":
        steady_target = 1.0
    elif variant == "kge_ge_manual_individual":
        steady_target = 3.5
    elif variant == "kge_ge_manual_grouped_by_length":
        steady_target = 1.8
    elif variant == "kge_ge_manual_padded_batch":
        steady_target = 0.9
    else:
        steady_target = 1.1
    is_kge = str(variant).startswith("kge_ge_")
    graph_construct_total = 1.1 if is_kge else 1.0
    graph_build_total = 2.2 if is_kge else 2.0
    input_h2d_total = 0.6 if is_kge else 0.5
    details = []
    artifact_entries = []
    for batch in batches:
        batch_id = int(batch["batch_id"])
        ge_nodes = sum(
            len(op.get("ge") or []) for op in (batch.get("ops") or [])
        )
        detail = {
            "group_id": batch_id,
            "batch_id": batch_id,
            "strategy": descriptor["strategy_inferred"],
            "N": batch["N"],
            "B": batch["B"],
            "instance_ids": batch["instance_ids"],
            "lengths": batch["lengths"],
            "lowering_ms": None,
            "graph_construct_ms": graph_construct_total / group_count,
            "graph_build_ms": graph_build_total / group_count,
            "input_h2d_ms": input_h2d_total / group_count,
            "cold_ms": 10.0 / group_count,
            "steady_median_ms": steady_target / group_count,
            "steady_min_ms": 0.9 * steady_target / group_count,
            "host_submit_ms_median": 0.01 / group_count,
            "sync_wait_ms_median": 0.02 / group_count,
            "d2h_ms": 0.2 / group_count,
            "validation_ms": 0.1 / group_count,
            "npz_write_ms": 0.05 / group_count,
            "session_teardown_ms": 0.01 / group_count,
            "max_abs_err": 0.0,
            "validation_ok": 1,
            "ge_nodes": ge_nodes,
            "node_types": {"MatMulV2": ge_nodes},
            "graph_input_names": [
                spec["name"] for spec in batch["graph_inputs"]
            ],
            "graph_output_names": [
                spec["name"] for spec in batch["graph_outputs"]
            ],
        }
        details.append(detail)
        if args.out_npz:
            os.makedirs(args.out_npz, exist_ok=True)
        for j, (iid, length) in enumerate(
            zip(batch["instance_ids"], batch["lengths"])
        ):
            if not args.out_npz:
                continue
            arr = np.full(
                (int(length), int(length), 2), float(iid),
                dtype=np.float32,
            )
            filename = (
                "%s__group%03d__instance%03d__L%d.npz"
                % (descriptor["strategy_inferred"], batch_id,
                   int(iid), int(length))
            )
            np.savez(
                os.path.join(args.out_npz, filename),
                output=arr,
                reference=arr,
                abs_err=np.zeros_like(arr),
                max_abs_err=np.float32(0.0),
                instance_id=np.int64(iid),
                length=np.int64(length),
                batch_index=np.int64(batch_id),
                strategy=np.asarray(descriptor["strategy_inferred"]),
            )
            artifact_entries.append({
                "strategy": descriptor["strategy_inferred"],
                "group_id": batch_id,
                "batch_id": batch_id,
                "instance_id": int(iid),
                "length": int(length),
                "file": filename,
                "max_abs_err": 0.0,
                "validation_ok": 1,
            })
    if args.out_npz:
        with open(
            os.path.join(args.out_npz, "index.json"),
            "w", encoding="utf-8",
        ) as fh:
            json.dump(artifact_entries, fh, indent=2)
    result_entry = {
        "groups": len(batches),
        "e2e_ms_sum": steady_target,
        "steady_median_ms_sum": steady_target,
        "steady_min_ms_sum": 0.9 * steady_target,
        "cold_ms_sum": 10.0,
        "graph_build_ms_sum": graph_build_total,
        "max_abs_err": 0.0,
        "validation_ok": 1,
        "host_submit_ms_median_sum": 0.01,
        "sync_wait_ms_median_sum": 0.02,
        "lowering_ms_sum": 1.0 if is_kge else None,
        "graph_construct_ms_sum": graph_construct_total,
        "input_h2d_ms_sum": input_h2d_total,
        "d2h_ms_sum": 0.2,
        "validation_ms_sum": 0.1,
        "session_teardown_ms_sum": 0.01,
        "npz_write_ms_sum": 0.05,
        "npz_index_write_ms": 0.01 if args.out_npz else None,
        "adapter_e2e_ms": 6.0 if is_kge else 12.0,
        "padding_elements": 0,
        "valid_elements": 0,
        "padding_ratio": 0.0,
        "group_details": details,
    }
    if is_kge:
        plan_ms = 6.0 if kind == "auto" else 5.0
        planner_ms = 5.0 if kind == "auto" else 4.0
        plan_block = {
            "source": "planner",
            "schema_version": plan["schema_version"],
            "progressive_plan_verified": plan["progressive_plan_verified"],
            "content_fingerprint": plan["fingerprints"]["content"],
            "legacy_fingerprint": str(
                plan["fingerprints"].get("legacy_scenario")
            ),
            "instances": len(plan["instances"]),
            "primitives": len(plan["primitives"]),
            "groups": len(plan["groups"]),
            "plan_ms": plan_ms,
            "planner_ms": planner_ms,
            "plan_load_ms": 0.3,
            "l2_reverify_ms": None,
            "verified": 1,
            "gate": {
                "schema_ok": 1,
                "fingerprint_ok": 1,
                "structure_ok": 1,
                "c_reverify": "n/a",
            },
        }
        planner_block = {
            "module": plan["module"],
            "strategy": plan["strategy"],
            "mapped_strategy": descriptor["strategy_inferred"],
            "verified": 1,
            "cold_plan_ms": 0.5,
            "cache_hit_median_ms": 0.0,
            "estimated_ms": 0.4,
            "estimated_by_strategy": {
                "individual": 1.0, "grouped": 0.8, "padded": 0.6,
            },
            "forced": 0 if kind == "auto" else 1,
            "select_ms": 0.1,
            "content_fingerprint": plan["fingerprints"]["content"],
            "legacy_fingerprint": str(
                plan["fingerprints"].get("legacy_scenario")
            ),
            "build_ms_by_strategy": {},
            "verify_ms_by_strategy": {},
        }
        lowering_block = {
            "version": descriptor["version"],
            "ms": 9.0,
            "lowering_ms": 6.0,
            "lowering_body_ms": 6.0,
            "plan_batches_ms": 2.0,
            "descriptor_validate_ms": 1.0,
            "internal_load_plan_ms": 1.0,
            "internal_plan_batches_ms": 2.0,
            "total_ms": 10.0,
            "strategy_inferred": descriptor["strategy_inferred"],
            "strategy_degenerate": bool(
                descriptor["strategy_degenerate"]
            ),
            "batches": len(batches),
            "ops_per_batch": [len(b["ops"]) for b in batches],
            "unsupported": [],
        }
        doc = {
            "backend": "ge",
            "path": "kge_ge_lowered",
            "module": plan["module"],
            "module_key": module,
            "precision": "fp32",
            "library": "openfold/alphafold fixture",
            "residue_lengths": lengths,
            "module_params": descriptor["module_params"],
            "mode": "auto" if kind == "auto" else "manual_strategy",
            "kge_bound": 1,
            "manual_baseline": 0,
            "progressive_plan_verified": int(
                plan["progressive_plan_verified"]
            ),
            "manual_strategy": None if kind == "auto" else strategy_display,
            "auto_selected_strategy": selected,
            "planner": planner_block,
            "plan": plan_block,
            "lowering": lowering_block,
            "results": {descriptor["strategy_inferred"]: result_entry},
            "plan_plus_steady_ms": plan_ms + steady_target,
            "validation_ok": 1,
            "timing_scope": "fake",
            "ge_es_import_ms": 0.0,
            "adapter_e2e_ms": 6.0,
        }
    else:
        doc = {
            "backend": "ge",
            "path": "ge_direct_baseline",
            "module": entry["template_type"],
            "module_key": module,
            "precision": "fp32",
            "library": "openfold/alphafold fixture",
            "residue_lengths": lengths,
            "module_params": entry["module_params"],
            "mode": "manual_strategy",
            "kge_bound": 0,
            "manual_baseline": 1,
            "progressive_plan_verified": 0,
            "manual_strategy": strategy_display,
            "auto_selected_strategy": None,
            "planner": None,
            "plan": None,
            "lowering": None,
            "results": {strategy_display: result_entry},
            "plan_plus_steady_ms": None,
            "validation_ok": 1,
            "adapter_e2e_ms": 12.0,
            "timing_scope": "fake",
        }
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
'''


def write_fake_adapter(tmpdir, filename="fake_adapter.py"):
    path = os.path.join(tmpdir, filename)
    source = FAKE_ADAPTER_SOURCE.replace(
        "__SCRIPTS_DIR__", repr(str(SCRIPTS))
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(source)
    return path


def synthetic_env():
    return {
        "generated_at_utc": "2027-01-01T00:00:00+00:00",
        "python_executable": sys.executable,
        "python_version": sys.version,
        "argv": ["test"],
        "command": "test",
        "cwd": os.getcwd(),
        "root": str(ROOT),
        "env_vars": {key: None for key in orch.ENV_KEYS},
        "version_files": {},
        "dev_davinci": ["/dev/davinci0"],
        "npu_smi": {
            "command": "npu-smi info",
            "rc": 0,
            "stdout": "No running processes found",
            "stderr": "",
            "error": None,
        },
        "optional_imports": {
            "numpy": {"available": True, "version": "test", "error": None},
        },
    }


@contextlib.contextmanager
def patched_run_driver(plan_patch=None, *, env=None, git_state=None):
    orig_build = orch.build_cell_plan
    orig_preflight = orch.preflight_resources
    orig_env = orch.collect_run_environment
    orig_git = orch.get_git_state
    try:
        if plan_patch is not None:
            def wrapped_build(config):
                planned, rounds = orig_build(config)
                planned = plan_patch(planned, config)
                return planned, rounds
            orch.build_cell_plan = wrapped_build
        orch.preflight_resources = lambda config: []
        orch.collect_run_environment = (
            lambda config: copy.deepcopy(env if env is not None
                                        else synthetic_env())
        )
        orch.get_git_state = (
            lambda allow: git_state if git_state is not None
            else ("testsha", False, [])
        )
        yield
    finally:
        orch.build_cell_plan = orig_build
        orch.preflight_resources = orig_preflight
        orch.collect_run_environment = orig_env
        orch.get_git_state = orig_git


def run_driver_capture(argv):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
        stderr
    ):
        rc = orch.main(argv)
    return rc, stdout.getvalue(), stderr.getvalue()


# ---------------------------------------------------------------------------
# H1: plan generation and ABBA order
# ---------------------------------------------------------------------------
def test_plan_generation(tmpdir):
    out_dir = os.path.join(tmpdir, "plan_h1")
    config, _ = orch.parse_config([
        "--out-dir", out_dir,
        "--out-json", os.path.join(out_dir, "summary.json"),
        "--rounds", "2", "--dry-run",
    ])
    planned, rounds = orch.build_cell_plan(config)
    check(len(planned) == 56, f"expected 56 cells, got {len(planned)}")
    check(len(rounds) == 2, f"expected 2 rounds, got {len(rounds)}")
    check(rounds[0]["order"] == "forward" and
          rounds[1]["order"] == "reverse",
          f"ABBA orders mismatch: {[r['order'] for r in rounds]}")
    check(not orch.validate_planned_cells(planned, config),
          f"validate_planned_cells errors: "
          f"{orch.validate_planned_cells(planned, config)}")
    for field in ("cell_id", "json_path", "npz_dir", "stdout_log",
                  "stderr_log", "ledger_path", "plan_path",
                  "descriptor_path"):
        values = [
            p.get(field) for p in planned if p.get(field) is not None
        ]
        check(len(values) == len(set(values)),
              f"{field} not unique: {len(values)} vs {len(set(values))}")
    for cell in planned:
        round_number = cell["round"]
        check(cell["cell_id"].startswith(
            f"r{round_number:02d}__o{cell['order_position']:02d}__"
        ), f"cell_id format mismatch: {cell['cell_id']}")
        check(cell["module"] in MODULES and cell["variant"] in orch.VARIANTS,
              f"unexpected cell: {cell}")
        cmd = cell["cmd"]
        check(cmd[0] == sys.executable, "cmd must start with sys.executable")
        check(os.path.isabs(cmd[1]) and os.path.isfile(cmd[1]),
              f"script not absolute/existing: {cmd[1]}")
        check("--out-json" in cmd and "--out-npz" in cmd,
              f"{cell['cell_id']}: missing out flags")
        check(cmd[cmd.index("--out-json") + 1] == cell["json_path"],
              f"{cell['cell_id']}: out-json mismatch")
        check(cmd[cmd.index("--out-npz") + 1] == cell["npz_dir"],
              f"{cell['cell_id']}: out-npz mismatch")
        check(cell["npz_dir"].endswith(
            f"npz/{cell['module']}/{cell['variant']}/r{round_number:02d}"
        ), f"{cell['cell_id']}: npz layout mismatch: {cell['npz_dir']}")
        if cell["path"] == "ge_direct_baseline":
            if cell["module"] in ("pair", "triangle"):
                check(cmd[1].endswith("ge_openfold_adapter.py"),
                      f"pair/triangle script mismatch: {cmd[1]}")
                check(cmd[cmd.index("--module") + 1] == cell["module"],
                      "direct --module mismatch")
            elif cell["module"] == "attention":
                check(cmd[1].endswith(
                    "ge_openfold_attention_adapter.py"), "attn script")
                check("--module" not in cmd, "attention no --module")
            else:
                check(cmd[1].endswith(
                    "ge_openfold_evoformer_small_adapter.py"), "evo script")
                check("--module" not in cmd, "evo no --module")
            check("--planner" not in cmd, "direct must not pass --planner")
            check("--auto" not in cmd, "direct must not pass --auto")
            check("--manual-strategy" in cmd and
                  cmd[cmd.index("--manual-strategy") + 1] ==
                  cell["strategy"], f"{cell['cell_id']}: manual flag")
            check(cell["plan_path"] is None and
                  cell["descriptor_path"] is None,
                  "direct cell must not plan/descriptor paths")
        else:
            check(cmd[1].endswith("ge_openfold_scenario_adapter.py"),
                  "KGE script mismatch")
            check("--planner" in cmd and
                  cmd[cmd.index("--planner") + 1] == config["planner"],
                  "KGE planner flag mismatch")
            check(cmd[cmd.index("--module") + 1] == cell["module"],
                  "KGE module flag mismatch")
            check("--plan-out" in cmd and "--descriptor-out" in cmd,
                  "KGE plan/descriptor flags missing")
            check(cmd[cmd.index("--plan-out") + 1] == cell["plan_path"],
                  "plan-out mismatch")
            check(cmd[cmd.index("--descriptor-out") + 1] ==
                  cell["descriptor_path"], "descriptor-out mismatch")
            if cell["kind"] == "auto":
                check("--auto" in cmd and "--manual-strategy" not in cmd,
                      "auto flags mismatch")
            else:
                check("--manual-strategy" in cmd and
                      cmd[cmd.index("--manual-strategy") + 1] ==
                      cell["strategy"], "KGE manual flags mismatch")
                check("--auto" not in cmd, "KGE manual must not use --auto")
    # Example IDs from the task specification.
    by_id = {cell["cell_id"]: cell for cell in planned}
    check(
        "r01__o03__pair__ge_manual_grouped_by_length" in by_id,
        "expected example cell id r01__o03__pair__ge_manual_grouped_by_length",
    )
    check(
        "r01__o04__pair__kge_ge_manual_grouped_by_length" in by_id,
        "expected example cell id r01__o04__pair__kge_ge_manual_"
        "grouped_by_length",
    )
    round1 = [c for c in planned if c["round"] == 1]
    check([c["module"] for c in round1[:7]] == ["pair"] * 7,
          "round 1 should start with pair variants")
    check([c["variant"] for c in round1[:7]] == orch.VARIANTS,
          "round 1 pair variant order mismatch")
    check(round1[7]["module"] == "triangle" and
          round1[14]["module"] == "attention" and
          round1[21]["module"] == "evoformer_small",
          "round 1 module order mismatch")
    round2 = [c for c in planned if c["round"] == 2]
    check(round2[0]["module"] == "evoformer_small" and
          round2[0]["variant"] == "kge_ge_auto",
          "round 2 must reverse module and variant order")
    check(round2[-1]["module"] == "pair" and
          round2[-1]["variant"] == "ge_naive_individual",
          "round 2 last cell mismatch")
    # 4-round ABBA sequence.
    cfg4, _ = orch.parse_config([
        "--out-dir", os.path.join(tmpdir, "plan_h1_4"),
        "--out-json", os.path.join(tmpdir, "plan_h1_4", "summary.json"),
        "--rounds", "4", "--dry-run",
    ])
    _planned4, rounds4 = orch.build_cell_plan(cfg4)
    check([r["order"] for r in rounds4] ==
          ["forward", "reverse", "reverse", "forward"],
          f"ABBA 4-round sequence mismatch: "
          f"{[r['order'] for r in rounds4]}")
    # Filtered baselines preserve canonical variant order.
    cfg_sub, _ = orch.parse_config([
        "--out-dir", os.path.join(tmpdir, "plan_h1_sub"),
        "--out-json", os.path.join(tmpdir, "plan_h1_sub", "summary.json"),
        "--modules", "pair", "--rounds", "1",
        "--baselines", "kge_ge_auto,ge_naive_individual", "--dry-run",
    ])
    planned_sub, _ = orch.build_cell_plan(cfg_sub)
    check(len(planned_sub) == 2 and
          [c["variant"] for c in planned_sub] ==
          ["ge_naive_individual", "kge_ge_auto"],
          "baseline filtering/canonical order mismatch")
    print("PASS H1 plan_generation: cells_56=1 unique_paths=1 abba=1 "
          "module_variant_flags=1 examples=1 filtered_2=1")


# ---------------------------------------------------------------------------
# H2: dry-run
# ---------------------------------------------------------------------------
def test_dry_run(planner, tmpdir):
    out_dir = os.path.join(tmpdir, "dry_h2")
    out_json = os.path.join(out_dir, "summary.json")
    orig_run = orch.run_cell_subprocess
    orig_cell = orch.run_planned_cell

    def fail_subprocess(*args, **kwargs):
        raise AssertionError("subprocess runner must not be called in dry-run")

    orig_run_py = subprocess.run
    orig_popen = subprocess.Popen
    subprocess.run = fail_subprocess
    subprocess.Popen = fail_subprocess
    orch.run_cell_subprocess = fail_subprocess
    orch.run_planned_cell = fail_subprocess
    try:
        rc, stdout, stderr = run_driver_capture([
            "--dry-run", "--rounds", "2",
            "--out-dir", out_dir, "--out-json", out_json,
            "--openfold-source", os.path.join(tmpdir, "missing_of"),
            "--fixture", os.path.join(tmpdir, "missing_fixture.pkl"),
            "--planner", os.path.join(tmpdir, "missing_planner"),
        ])
        # Re-running dry-run into the same dry-run directory is idempotent.
        rc_again, _stdout2, stderr2 = run_driver_capture([
            "--dry-run", "--rounds", "2",
            "--out-dir", out_dir, "--out-json", out_json,
            "--openfold-source", os.path.join(tmpdir, "missing_of"),
            "--fixture", os.path.join(tmpdir, "missing_fixture.pkl"),
            "--planner", os.path.join(tmpdir, "missing_planner"),
        ])
    finally:
        subprocess.run = orig_run_py
        subprocess.Popen = orig_popen
        orch.run_cell_subprocess = orig_run
        orch.run_planned_cell = orig_cell
    check(rc == 0, f"dry-run rc={rc} stderr={stderr[-400:]}")
    check(rc_again == 0,
          f"dry-run rerun rc={rc_again} stderr={stderr2[-400:]}")
    check(os.path.isfile(out_json), "dry-run summary.json missing")
    doc = json.load(open(out_json, encoding="utf-8"))
    check(doc["schema"] == "of_ge_orch_benefit_v1", "schema mismatch")
    check(doc["dry_run"] is True and doc["cells"] == [],
          "dry-run cells mismatch")
    check(doc["ledgers"] == [] and doc["differentials"] == [],
          "dry-run must not fabricate ledgers/differentials")
    check(len(doc["planned_commands"]) == 56,
          f"dry-run planned commands {len(doc['planned_commands'])} != 56")
    check(doc["ok"] is True, "dry-run ok should be true")
    preflight = doc.get("resource_preflight") or {}
    for name in ("planner", "fixture", "openfold_source", "cann", "npu"):
        entry = preflight.get(name)
        check(isinstance(entry, dict), f"preflight missing {name}")
        for field in ("required", "path", "exists", "ok", "warning"):
            check(field in entry,
                  f"preflight {name} missing {field}: {entry}")
    warning_text = "\n".join(doc.get("warnings") or [])
    for code in (
        "missing_planner", "missing_fixture", "missing_openfold_source",
    ):
        check(code in warning_text,
              f"dry-run warnings missing {code}: {warning_text}")
        check(code in stderr,
              f"dry-run stderr missing {code}: {stderr[-500:]}")
    check(preflight["planner"]["required"] is True and
          preflight["planner"]["ok"] is False and
          "missing_planner" in (preflight["planner"]["warning"] or ""),
          f"dry-run planner preflight mismatch: {preflight['planner']}")
    for sub in ("json", "npz", "ledgers", "plans", "descriptors"):
        check(not os.path.exists(os.path.join(out_dir, sub)),
              f"dry-run must not create {sub}/")
    check(os.path.isfile(os.path.join(out_dir, "planned_commands.json")),
          "planned_commands.json missing")
    check(os.path.isfile(os.path.join(out_dir, "summary.md")),
          "dry-run summary.md missing")
    md = open(os.path.join(out_dir, "summary.md"), encoding="utf-8").read()
    check("Dry-run plan" in md and "no cell results" in md,
          "dry-run summary.md content mismatch")
    planned_file = json.load(open(
        os.path.join(out_dir, "planned_commands.json"), encoding="utf-8"
    ))
    check(len(planned_file["commands"]) == 56 and
          planned_file["cwd"] == str(ROOT) and
          planned_file["generated_at_utc"],
          "planned_commands.json structure mismatch")
    # Default out_dir/out_json stability.
    default_cfg, _ = orch.parse_config(["--dry-run", "--rounds", "1"])
    check(default_cfg["out_dir"].startswith("/tmp/of-ge-orch-"),
          f"default out_dir unstable: {default_cfg['out_dir']}")
    check(default_cfg["out_json"] == os.path.join(
        default_cfg["out_dir"], "summary.json"
    ), "default out_json not under out_dir")
    # Dry-run does not require planner/fixture existence (checked above).
    print(f"PASS H2 dry_run: rc=0 planned=56 no_subprocess=1 "
          f"no_evidence_dirs=1 resource_preflight=1 warnings=1 "
          f"stdout_json={len(stdout) > 0}")


# ---------------------------------------------------------------------------
# H3: fake adapter extraction, gates, pairs and ratios
# ---------------------------------------------------------------------------
def test_fake_adapter(planner, tmpdir):
    # (a) Core extraction semantics without subprocess/planner.
    direct = direct_doc("individual")
    dm = orch.extract_metrics(direct, "individual", wall_ms=123.4)
    check(dm["wall_ms"] == 123.4, "driver wall_ms not extracted")
    check(dm["steady_median_ms_sum"] == 1.5, "direct steady mismatch")
    for key in ("planner_ms", "plan_ms", "plan_load_ms", "plan_batches_ms",
                "lowering_ms", "lowering_body_ms", "lowering_total_ms",
                "ge_es_import_ms", "plan_content_fingerprint",
                "plan_legacy_fingerprint", "plan_verified"):
        check(dm[key] is None, f"direct null {key} became {dm[key]!r}")
    check(dm["graph_nodes_sum"] == 9 and
          dm["graph_node_types"] == {"MatMulV2": 2},
          f"graph node extraction mismatch: {dm}")
    check(dm["padding_elements"] is None,
          "missing padding_elements must stay null")
    kge = kge_doc("individual")
    km = orch.extract_metrics(kge, "individual", wall_ms=456.7)
    check(km["planner_ms"] == 4.0 and km["plan_ms"] == 5.0 and
          km["plan_load_ms"] == 0.3 and km["plan_batches_ms"] == 2.0 and
          km["internal_plan_batches_ms"] == 2.0 and
          km["internal_load_plan_ms"] == 1.0 and
          km["lowering_ms"] == 9.0 and
          km["lowering_body_ms"] == 6.0 and
          km["lowering_total_ms"] == 10.0 and
          km["descriptor_validate_ms"] == 1.0,
          f"KGE plan/lowering extraction mismatch: {km}")
    check(km["ge_es_import_ms"] == 0.0 and
          km["graph_construct_ms_sum"] == 5.0 and
          km["graph_build_ms_sum"] == 4.0 and
          km["session_teardown_ms_sum"] == 0.01 and
          km["input_h2d_ms_sum"] == 0.6 and
          km["d2h_ms_sum"] == 0.7 and
          km["validation_ms_sum"] == 0.2 and
          km["npz_write_ms_sum"] == 0.05 and
          km["adapter_e2e_ms"] == 6.0 and
          km["padding_elements"] == 7268,
          f"KGE host/timing extraction mismatch: {km}")
    check(km["plan_content_fingerprint"] == "123456789" and
          km["plan_legacy_fingerprint"] == "987654321" and
          km["plan_verified"] == 1 and
          km["auto_selected_strategy"] is None,
          f"KGE plan identity extraction mismatch: {km}")
    auto = kge_doc("padded_batch", auto=True)
    planned_auto = planned_for("kge_ge_auto")
    check(orch.target_strategy_for_cell(planned_auto, auto) == "padded_batch",
          "auto target strategy mismatch")
    am = orch.extract_metrics(
        auto, orch.target_strategy_for_cell(planned_auto, auto)
    )
    check(am["auto_selected_strategy"] == "padded_batch",
          "auto selected strategy not extracted")
    hp_direct, hp_direct_meta = orch.host_prepare_ms(dm, is_kge=False)
    hp_kge, hp_kge_meta = orch.host_prepare_ms(km, is_kge=True)
    check(close(hp_direct, 3.5) and close(hp_kge, 23.9),
          f"host_prepare_ms mismatch direct={hp_direct} kge={hp_kge}")
    check(hp_direct_meta["formula"] == orch.HOST_PREPARE_FORMULA and
          hp_kge_meta["formula"] == orch.HOST_PREPARE_FORMULA and
          set(hp_kge_meta["components"]) ==
          set(orch.KGE_HOST_PREPARE_FIELDS) and
          hp_kge_meta["ignored_nested_fields"] and
          all(key not in hp_kge_meta["components"]
              for key in hp_kge_meta["ignored_nested_fields"]),
          f"host_prepare details mismatch: direct={hp_direct_meta} "
          f"kge={hp_kge_meta}")
    for nested in (
        "plan_ms", "plan_batches_ms", "lowering_ms", "lowering_body_ms",
        "descriptor_validate_ms", "internal_load_plan_ms",
        "internal_plan_batches_ms", "ge_es_import_ms",
        "session_teardown_ms_sum", "adapter_e2e_ms",
    ):
        check(nested in hp_kge_meta["ignored_nested_fields"],
              f"nested field {nested} not ignored: {hp_kge_meta}")
    hp_bad, hp_meta = orch.host_prepare_ms(
        {"graph_construct_ms_sum": 1.0}, is_kge=False
    )
    check(hp_bad is None and hp_meta["missing"],
          "host_prepare_ms must be null when fields are missing")
    print("PASS H3 fake_adapter_core: extraction=1 null_preserved=1 "
          "host_prepare=1 nested_ignored=1 auto_selected=1")

    if planner is None:
        print("SKIP H3 fake_adapter integration: planner not available")
        return
    pair_state = prepare_plan_artifacts(planner, tmpdir, "pair")
    state = {
        f"pair:{display}": info
        for display, info in pair_state.items()
    }
    state_path = dump_json(os.path.join(tmpdir, "fake_state.json"), state)
    fake_script = write_fake_adapter(tmpdir)
    out_dir = os.path.join(tmpdir, "fake_h3")
    out_json = os.path.join(out_dir, "summary.json")

    def patch_plan(planned, config):
        for cell in planned:
            cmd = [
                sys.executable, fake_script,
                "--module", cell["module"],
                "--planner", str(config["planner"]),
                "--warmup", str(config["warmup"]),
                "--iters", str(config["iters"]),
                "--lengths", config["lengths_str"],
                "--openfold-source", str(config["openfold_source"]),
                "--fixture", str(config["fixture"]),
                "--out-json", cell["json_path"],
                "--fake-state", state_path,
            ]
            if cell.get("npz_enabled"):
                cmd += ["--out-npz", cell["npz_dir"]]
            if cell["kind"] == "auto":
                cmd += ["--auto"]
            else:
                cmd += ["--manual-strategy", cell["strategy"]]
            if cell["path"] == "kge_ge_lowered":
                cmd += [
                    "--plan-out", cell["plan_path"],
                    "--descriptor-out", cell["descriptor_path"],
                ]
            cell["cmd"] = cmd
            cell["cmd_shell"] = " ".join(cmd)
        return planned

    with patched_run_driver(patch_plan):
        rc, stdout, stderr = run_driver_capture([
            "--modules", "pair", "--rounds", "1",
            "--out-dir", out_dir, "--out-json", out_json,
            "--fixture", "/tmp/fake-fixture.pkl",
            "--planner", planner,
            "--openfold-source", "",
            "--no-lock",
        ])
    check(rc == 0, f"H3 integration rc={rc} stderr={stderr[-800:]}")
    summary = json.load(open(out_json, encoding="utf-8"))
    check(summary["schema"] == "of_ge_orch_benefit_v1", "schema")
    check(summary["ok"] is True, f"summary not ok: "
          f"{summary.get('failures')}")
    check(len(summary["cells"]) == 7, "expected 7 cells")
    check(all(c["ok"] and c["status"] == "ok" for c in summary["cells"]),
          "not all cells ok")
    check(all(c["label_gate"]["ok"] and c["ledger_gate"]["ok"]
              for c in summary["cells"]),
          "gate failure in H3 integration")
    check(len(summary["ledgers"]) == 7, "expected 7 ledgers")
    check(all(item["gate_ok"] for item in summary["ledgers"]),
          "ledger summary gate not ok")
    for cell in summary["cells"]:
        metrics = cell["metrics"]
        if cell["path"] == "ge_direct_baseline":
            check(metrics["plan_ms"] is None and
                  metrics["lowering_ms"] is None and
                  metrics["plan_content_fingerprint"] is None,
                  f"direct cell non-null plan fields: {cell['cell_id']}")
        else:
            check(metrics["plan_verified"] == 1 and
                  metrics["plan_content_fingerprint"],
                  f"KGE cell metrics missing: {cell['cell_id']}")
            check(metrics["padding_elements"] is not None,
                  "KGE padding_elements missing")
    check(len(summary["differentials"]) == 4,
          f"expected 4 differentials, got "
          f"{len(summary['differentials'])}")
    for diff in summary["differentials"]:
        check(diff["ok"] and diff["passed"] is True,
              f"differential failed: {diff}")
        check(diff["compared"] == 6 and diff["max_abs_diff"] == 0.0,
              f"differential compare mismatch: {diff}")
        check(diff["structure_ok"] is True, "structure compare failed")
    pair_by_series = {p["series"]: p for p in summary["pairs"]}
    expected = {
        "same_strategy_parity:individual": 4.0 / 3.5,
        "same_strategy_parity:grouped_by_length": 2.0 / 1.8,
        "same_strategy_parity:padded_batch": 1.0 / 0.9,
        "strategy_gain:grouped_by_length": 2.0,
        "strategy_gain:padded_batch": 4.0,
    }
    for series, value in expected.items():
        check(series in pair_by_series, f"missing pair series {series}")
        entry = pair_by_series[series]
        check(close(entry["median"], value, 1e-6),
              f"{series} ratio {entry['median']} != {value}")
        check(entry["n"] == 1 and entry["n_samples"] == 1 and
              entry["sample_type"] == "round_medians" and
              entry["low_confidence"] is True,
              f"{series} stats metadata mismatch: {entry}")
    regret = pair_by_series["decision_regret"]
    check(close(regret["median"], 0.1, 1e-6),
          f"decision regret {regret['median']} != 0.1")
    check(regret["selected_by_round"] == ["padded_batch"] and
          regret["best_strategy_by_round"] == ["padded_batch"],
          "decision regret selected/best mismatch")
    host_extra = pair_by_series["kge_host_extra:padded_batch"]
    check(close(host_extra["median"], 14.7, 1e-6),
          f"kge_host_extra {host_extra['median']} != 14.7")
    host_block = summary["attribution"]["kge_host_extra_ms"][
        "pair::padded_batch"
    ]
    check(host_block.get("host_prepare_formula") ==
          orch.HOST_PREPARE_FORMULA and
          host_block["formula"].startswith("host_prepare_ms("),
          f"kge_host_extra block formula mismatch: {host_block}")
    host_detail = host_block["round_details"][0]
    check(host_detail.get("formula") == orch.HOST_PREPARE_FORMULA and
          "ignored_nested_fields" in host_detail and
          "plan_batches_ms" in host_detail["ignored_nested_fields"] and
          "lowering_total_ms" in host_detail["kge_components"] and
          "plan_batches_ms" not in host_detail["kge_components"] and
          "lowering_ms" not in host_detail["kge_components"] and
          "descriptor_validate_ms" not in host_detail["kge_components"],
          f"kge_host_extra detail mismatch: {host_detail}")
    check("graph_build_ms_sum" in host_block["interpretation_boundary"] and
          "Session + add_graph" in host_block["interpretation_boundary"] and
          "adapter_e2e_ms" in host_block["interpretation_boundary"] and
          "disjoint_top_level_v2" in host_block["interpretation_boundary"],
          f"kge_host_extra boundary mismatch: "
          f"{host_block['interpretation_boundary']}")
    auto_plan = pair_by_series["auto_plan_delta:plan_ms"]
    check(close(auto_plan["median"], 1.0, 1e-6),
          f"auto plan delta {auto_plan['median']} != 1.0")
    for block_name in (
        "strategy_gain", "decision_regret_ms", "same_strategy_parity",
        "kge_host_extra_ms", "auto_plan_delta_ms",
    ):
        check(block_name in summary["attribution"],
              f"attribution missing {block_name}")
        check(isinstance(summary["attribution"][block_name], dict),
              f"attribution {block_name} not dict")
    for entries in summary["attribution"].values():
        for block in entries.values():
            for key in (
                "formula", "module", "units", "round_values", "median",
                "min", "max", "n", "missing_rounds",
                "interpretation_boundary",
            ):
                check(key in block,
                      f"attribution block missing {key}: {block}")
    gaps_by_metric = {
        (gap["scope"], gap["metric"]): gap for gap in summary["gaps"]
    }
    plan_gap = gaps_by_metric.get(("cell_metrics", "plan_ms"))
    check(plan_gap is not None and
          plan_gap["reason"] == "not_applicable_direct_path" and
          len(plan_gap["cells_affected"]) == 3,
          f"direct plan_ms gap mismatch: {plan_gap}")
    manifest_path = os.path.join(out_dir, "sha256-manifest.txt")
    check(os.path.isfile(manifest_path), "manifest missing")
    manifest_rels = {
        line.split("  ", 1)[1].strip()
        for line in open(manifest_path, encoding="utf-8")
    }
    check("summary.json" in manifest_rels and
          "summary.md" in manifest_rels and
          "planned_commands.json" in manifest_rels and
          "environment.json" in manifest_rels and
          "environment.txt" in manifest_rels,
          "manifest missing top-level artifacts")
    check(any(r.startswith("plans/") for r in manifest_rels) and
          any(r.startswith("descriptors/") for r in manifest_rels) and
          any(r.startswith("ledgers/") for r in manifest_rels) and
          any(r.startswith("json/") for r in manifest_rels) and
          any(r.startswith("logs/") for r in manifest_rels) and
          any(r.startswith("npz/") for r in manifest_rels),
          "manifest missing evidence directories")
    check("orch.lock" not in manifest_rels and
          "orch.exit" not in manifest_rels,
          "manifest must exclude orch.lock/orch.exit")
    md = open(os.path.join(out_dir, "summary.md"),
              encoding="utf-8").read()
    for fragment in (
        "## Cells", "## Differentials", "## Pairs", "## Attribution",
        "## Gaps", "## Failures", "## Warnings", "## Boundaries",
        "不可归因于 KGE", "未验证", "overlap",
    ):
        check(fragment in md, f"summary.md missing {fragment!r}")
    print("PASS H3 fake_adapter_integration: rc=0 cells=7 gates=7 "
          "ledgers=7 differentials=4 ratios=1 regret=0.1 "
          "host_extra=14.7 auto_plan_delta=1.0 null_preserved=1 "
          "nested_ignored=1")
    return summary


# ---------------------------------------------------------------------------
# H4: timeout and process-group cleanup
# ---------------------------------------------------------------------------
def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = f"/proc/{pid}/stat"
    if os.path.isfile(stat_path):
        try:
            with open(stat_path, "r", encoding="utf-8") as fh:
                fields = fh.read().split()
            if len(fields) > 2 and fields[2] == "Z":
                return False
        except OSError:
            return False
    return True


def test_timeout(tmpdir):
    timeout_script = os.path.join(tmpdir, "fake_timeout.py")
    with open(timeout_script, "w", encoding="utf-8") as fh:
        fh.write(
            "import subprocess, sys, time\n"
            "idx = sys.argv.index('--child-pid-file') + 1\n"
            "pid_file = sys.argv[idx]\n"
            "child = subprocess.Popen(['sleep', '30'])\n"
            "with open(pid_file, 'a', encoding='utf-8') as fh:\n"
            "    fh.write(str(child.pid) + '\\n')\n"
            "    fh.flush()\n"
            "time.sleep(30)\n"
        )
    pid_file = os.path.join(tmpdir, "child.pid")
    out_dir = os.path.join(tmpdir, "timeout_h4")
    out_json = os.path.join(out_dir, "summary.json")

    def patch_plan(planned, config):
        for cell in planned:
            original = cell["cmd"]
            cell["cmd"] = [
                original[0], timeout_script,
                "--child-pid-file", pid_file,
            ] + original[2:]
            cell["cmd_shell"] = " ".join(cell["cmd"])
        return planned

    with patched_run_driver(patch_plan):
        started = time.perf_counter()
        rc, stdout, stderr = run_driver_capture([
            "--modules", "pair", "--rounds", "1",
            "--baselines",
            "ge_naive_individual,kge_ge_manual_individual",
            "--out-dir", out_dir, "--out-json", out_json,
            "--fixture", "/tmp/fake-fixture.pkl",
            "--planner", "/tmp/fake-planner",
            "--openfold-source", "",
            "--cell-timeout-seconds", "1",
            "--no-lock",
        ])
        elapsed = time.perf_counter() - started
    check(rc == 1, f"timeout main rc={rc} != 1")
    check(elapsed < 15.0, f"timeout run hung: {elapsed:.1f}s")
    check(os.path.isfile(pid_file), "fake timeout child pid file missing")
    child_pids = [
        int(line.strip())
        for line in open(pid_file, encoding="utf-8")
        if line.strip()
    ]
    check(len(child_pids) == 2,
          f"expected 2 timeout child pids, got {child_pids}")
    for child_pid in child_pids:
        deadline = time.time() + 3.0
        while time.time() < deadline and _pid_alive(child_pid):
            time.sleep(0.1)
        check(not _pid_alive(child_pid),
              f"timeout process group child {child_pid} still alive")
    summary = json.load(open(out_json, encoding="utf-8"))
    check(summary["ok"] is False and summary["failed_cells"] == 2,
          f"timeout summary flags: {summary.get('ok')} "
          f"{summary.get('failed_cells')}")
    check(summary["timeout_cells"] == 2, "timeout_cells != 2")
    for cell in summary["cells"]:
        check(cell["status"] == "timeout" and cell["timed_out"] is True,
              f"cell timeout fields mismatch: {cell['status']} "
              f"{cell['timed_out']}")
        check(cell["label_gate"]["ok"] is False and
              cell["ledger_gate"]["ok"] is False,
              "timeout gates should be false")
    failures = [f for f in summary["failures"] if f["kind"] == "cell"]
    check(len(failures) == 2 and all("timeout" in " ".join(f["errors"])
                                     for f in failures),
          f"timeout failures mismatch: {failures}")
    parity = [
        p for p in summary["pairs"]
        if p["series"] == "same_strategy_parity:individual"
    ]
    check(len(parity) == 1, "same_strategy_parity pair missing")
    check(parity[0]["round_values"] == [None] and
          parity[0]["median"] is None and
          parity[0]["n"] == 0 and
          parity[0]["missing"] == 1,
          f"timeout ratio not null: {parity[0]}")
    gap_series = {
        g["metric"] for g in summary["gaps"] if g["scope"] == "pairs"
    }
    check("same_strategy_parity:individual" in gap_series,
          "timeout missing pair not recorded in gaps")
    print("PASS H4 timeout: status=timeout timed_out=1 ratio_null=1 "
          "rc1=1 pg_clean=1 elapsed<15s=1")


# ---------------------------------------------------------------------------
# H5: rc!=0, missing JSON, stdout JSON fallback
# ---------------------------------------------------------------------------
def test_fallback_cases(planner, tmpdir):
    # Raw T5 fallback semantics.
    text = (
        "[INFO] plugin loaded\nnoise { broken\n"
        "{\"path\": \"ge_direct_baseline\", \"validation_ok\": 1}\n"
    )
    parsed = orch.t5.extract_json_from_stdout(text)
    check(parsed == {"path": "ge_direct_baseline", "validation_ok": 1},
          f"fallback parse mismatch: {parsed}")
    check(orch.t5.extract_json_from_stdout("garbage") is None,
          "garbage fallback should be None")
    json_path = os.path.join(tmpdir, "missing.json")
    stdout_path = os.path.join(tmpdir, "fallback.stdout.log")
    with open(stdout_path, "w", encoding="utf-8") as fh:
        fh.write("[INFO] prefix\n{\"x\": 1}\n")
    data, meta = orch.t5.load_result_payload(json_path, stdout_path)
    check(data == {"x": 1} and meta["stdout_json_fallback"] is True and
          meta["json_exists"] is False,
          f"stdout fallback meta mismatch: {meta}")
    with open(json_path, "w", encoding="utf-8") as fh:
        fh.write("{not json")
    with open(stdout_path, "w", encoding="utf-8") as fh:
        fh.write("{\"stdout\": true}")
    data, meta = orch.t5.load_result_payload(json_path, stdout_path)
    check(data is None and "invalid out-json" in (meta["json_error"] or "") and
          meta["stdout_json_fallback"] is False,
          "invalid out-json must not fallback")

    # Fake scripts for cell-level behavior.
    payload_script = os.path.join(tmpdir, "fake_payload.py")
    with open(payload_script, "w", encoding="utf-8") as fh:
        fh.write(
            "import json, sys\n"
            "mode, payload_path, out_path = sys.argv[1], sys.argv[2], "
            "sys.argv[3]\n"
            "doc = json.load(open(payload_path, encoding='utf-8'))\n"
            "if mode == 'stdout':\n"
            "    print('[INFO] noise')\n"
            "    print(json.dumps(doc))\n"
            "elif mode == 'write_rc':\n"
            "    json.dump(doc, open(out_path, 'w', encoding='utf-8'))\n"
            "    sys.exit(3)\n"
            "elif mode == 'nothing':\n"
            "    pass\n"
        )
    out_dir = os.path.join(tmpdir, "fallback_h5")
    os.makedirs(out_dir, exist_ok=True)
    config, _ = orch.parse_config([
        "--modules", "pair", "--rounds", "1",
        "--baselines", "ge_naive_individual,kge_ge_manual_individual",
        "--out-dir", out_dir,
        "--out-json", os.path.join(out_dir, "summary.json"),
        "--fixture", "/tmp/fx.pkl", "--planner",
        planner or "/tmp/planner", "--openfold-source", "",
        "--no-lock", "--no-npz",
    ])
    planned_all, _ = orch.build_cell_plan(config)
    direct_planned = [
        p for p in planned_all
        if p["variant"] == "ge_naive_individual"
    ][0]
    kge_planned = [
        p for p in planned_all
        if p["variant"] == "kge_ge_manual_individual"
    ][0]
    kge_payload = kge_doc("individual")
    kge_payload_path = dump_json(
        os.path.join(tmpdir, "kge_payload.json"), kge_payload
    )
    # 1) stdout fallback with KGE label valid but no plan/descriptor files.
    fallback_planned = copy.deepcopy(kge_planned)
    fallback_planned["cmd"] = [
        sys.executable, payload_script, "stdout", kge_payload_path,
        fallback_planned["json_path"],
    ]
    cell, data, ledger_gate = orch.run_planned_cell(
        fallback_planned, config, environment={}, git_commit="testsha"
    )
    check(cell["stdout_json_fallback"] is True and
          cell["json_exists"] is False,
          f"fallback flags mismatch: {cell}")
    check(cell["label_gate"]["ok"] is True,
          f"fallback label gate should pass: {cell['label_gate']}")
    check(cell["ledger_gate"]["ok"] is False and
          cell["status"] == "ledger_gate_failed",
          f"fallback ledger gate should fail: {cell['status']} "
          f"{cell['ledger_gate']}")
    joined = " ".join(cell["ledger_gate"]["errors"])
    check("plan file missing" in joined and
          "descriptor file missing" in joined,
          f"fallback ledger errors missing plan/descriptor: {joined}")
    # 2) rc != 0 with valid JSON written to out-json.
    direct_payload = direct_doc("individual")
    direct_payload_path = dump_json(
        os.path.join(tmpdir, "direct_payload.json"), direct_payload
    )
    rc_planned = copy.deepcopy(direct_planned)
    rc_planned["cmd"] = [
        sys.executable, payload_script, "write_rc", direct_payload_path,
        rc_planned["json_path"],
    ]
    cell_rc, _data, _ledger = orch.run_planned_cell(
        rc_planned, config, environment={}, git_commit="testsha"
    )
    check(cell_rc["rc"] == 3 and cell_rc["status"] == "failed" and
          not cell_rc["ok"],
          f"rc!=0 cell mismatch: {cell_rc['rc']} {cell_rc['status']}")
    check(any("rc=3" in err for err in cell_rc["errors"]),
          "rc!=0 error missing in cell errors")
    # 3) rc == 0 but no JSON at all.
    missing_planned = copy.deepcopy(direct_planned)
    missing_planned["cmd"] = [
        sys.executable, payload_script, "nothing", direct_payload_path,
        missing_planned["json_path"],
    ]
    cell_missing, _d, _l = orch.run_planned_cell(
        missing_planned, config, environment={}, git_commit="testsha"
    )
    check(cell_missing["rc"] == 0 and
          cell_missing["json_exists"] is False and
          not cell_missing["ok"] and
          cell_missing["label_gate"]["ok"] is False,
          f"missing JSON cell mismatch: {cell_missing}")
    check("result JSON unavailable" in " ".join(cell_missing["errors"]),
          "missing JSON error missing")
    print("PASS H5 fallback: raw_fallback=1 invalid_no_fallback=1 "
          "stdout_fallback=1 fallback_ledger_requires_plan=1 rc3=1 "
          "missing_json=1")


# ---------------------------------------------------------------------------
# H6: label gate positives and negatives
# ---------------------------------------------------------------------------
def test_label_gate():
    docs = {
        "ge_naive_individual": direct_doc("individual"),
        "ge_manual_grouped_by_length": direct_doc("grouped_by_length"),
        "ge_manual_padded_batch": direct_doc("padded_batch"),
        "kge_ge_manual_individual": kge_doc("individual"),
        "kge_ge_manual_grouped_by_length": kge_doc("grouped_by_length"),
        "kge_ge_manual_padded_batch": kge_doc("padded_batch"),
        "kge_ge_auto": kge_doc("padded_batch", auto=True),
    }
    for variant, doc in docs.items():
        planned = planned_for(variant)
        errors = orch.validate_label_gate(planned, doc)
        check(not errors, f"valid {variant} rejected: {errors}")
    negatives = []

    def expect_fail(variant, mutate, label):
        doc = copy.deepcopy(docs[variant])
        mutate(doc)
        errors = orch.validate_label_gate(planned_for(variant), doc)
        check(bool(errors), f"H6 negative {label}: expected failure, got []")
        negatives.append(label)

    expect_fail("ge_naive_individual",
                lambda d: d.__setitem__("mode", "direct"),
                "direct mode=direct")
    expect_fail("ge_naive_individual",
                lambda d: d.__setitem__("progressive_plan_verified", 1),
                "direct forged verified")
    expect_fail("ge_naive_individual",
                lambda d: d.__setitem__("path", "kge_ge_lowered"),
                "direct path swap")
    expect_fail("ge_naive_individual",
                lambda d: d.__setitem__("kge_bound", 1),
                "direct kge_bound=1")
    expect_fail("ge_naive_individual",
                lambda d: d.__setitem__("manual_strategy", "padded_batch"),
                "direct strategy mismatch")
    expect_fail("ge_naive_individual",
                lambda d: d.__setitem__("plan", {"verified": 1}),
                "direct plan non-null")
    expect_fail("ge_naive_individual",
                lambda d: d["results"].__setitem__(
                    "padded_batch", copy.deepcopy(d["results"]["individual"])
                ),
                "direct legacy multi-strategy results")
    expect_fail("kge_ge_manual_individual",
                lambda d: d.__setitem__("progressive_plan_verified", 0),
                "KGE manual verified 0")
    expect_fail("kge_ge_manual_individual",
                lambda d: d["plan"].__setitem__(
                    "progressive_plan_verified", 0),
                "KGE manual plan verified 0")
    expect_fail("kge_ge_manual_individual",
                lambda d: d["plan"]["gate"].__setitem__(
                    "fingerprint_ok", 0),
                "KGE manual gate fingerprint 0")
    expect_fail("kge_ge_manual_individual",
                lambda d: d["plan"].pop("content_fingerprint"),
                "KGE manual plan fingerprint missing")
    expect_fail("kge_ge_manual_individual",
                lambda d: d.__setitem__("path", "ge_direct_baseline"),
                "KGE manual path swap")
    expect_fail("kge_ge_manual_individual",
                lambda d: d.__setitem__("mode", "plan_json"),
                "KGE manual mode plan_json")
    expect_fail("kge_ge_manual_individual",
                lambda d: d["lowering"].__setitem__(
                    "strategy_inferred", "padded_batch"),
                "KGE manual lowering strategy mismatch")
    expect_fail("kge_ge_manual_individual",
                lambda d: d["planner"].__setitem__("verified", 0),
                "KGE manual planner unverified")
    expect_fail("kge_ge_manual_individual",
                lambda d: d.__setitem__("kge_bound", 0),
                "KGE manual kge_bound 0")
    expect_fail("kge_ge_auto",
                lambda d: d.__setitem__("mode", "direct"),
                "auto mode=direct")
    expect_fail("kge_ge_auto",
                lambda d: d.__setitem__("auto_selected_strategy", "bogus"),
                "auto selected bogus")
    expect_fail("kge_ge_auto",
                lambda d: (d.__setitem__("mode", "manual_strategy"),
                           d.pop("auto", None)),
                "auto missing marker")
    expect_fail("kge_ge_auto",
                lambda d: d["planner"].__setitem__(
                    "mapped_strategy", "individual"),
                "auto planner mapped mismatch")
    expect_fail("kge_ge_auto",
                lambda d: d.__setitem__("path", "ge_direct_baseline"),
                "auto path wrong")
    expect_fail("kge_ge_auto",
                lambda d: d.__setitem__("progressive_plan_verified", 0),
                "auto forged verified")
    expect_fail("kge_ge_auto",
                lambda d: d["plan"]["gate"].__setitem__("schema_ok", 0),
                "auto plan gate failure")
    expect_fail("kge_ge_auto",
                lambda d: d.__setitem__("manual_strategy", "individual"),
                "auto manual_strategy non-null")
    planned_bad = planned_for("ge_naive_individual")
    planned_bad["path"] = "kge_ge_lowered"
    check(bool(orch.validate_label_gate(
        planned_bad, docs["ge_naive_individual"]
    )), "planned path/variant mismatch not rejected")
    negatives.append("planned path mismatch")
    print(f"PASS H6 label_gate: variants=7 positives=7 "
          f"negatives={len(negatives)} mode_direct_rejected=1")


# ---------------------------------------------------------------------------
# H7: ledger gate positives and negatives
# ---------------------------------------------------------------------------
def test_ledger_gate(planner, tmpdir):
    out_dir = os.path.join(tmpdir, "ledger_h7")
    os.makedirs(out_dir, exist_ok=True)
    config = {
        "out_dir": out_dir,
        "fixture": "/tmp/fixture.pkl",
        "enable_npz": False,
        "differential_threshold": 1e-5,
        "baselines": orch.VARIANTS,
        "modules": ["pair"],
        "rounds": 1,
    }
    # Legacy positive.
    padded_specs = [(59, [1, 2, 3, 4, 5, 6], FIXTURE_LENGTHS, 9)]
    grouped_specs = [
        (32, [5, 6], [32, 32], 9),
        (48, [3, 4], [48, 48], 9),
        (59, [1, 2], [59, 59], 9),
    ]
    adapter_py = str(SCRIPTS / "ge_openfold_adapter.py")
    legacy_results = {}
    for strategy, specs in (
        ("padded_batch", padded_specs),
        ("grouped_by_length", grouped_specs),
    ):
        cell_doc = legacy_cell_doc(strategy, specs)
        planned = {
            "cell_id": f"r01__o01__pair__ge_manual_{strategy}",
            "round": 1,
            "module": "pair",
            "variant": f"ge_manual_{strategy}",
            "path": "ge_direct_baseline",
            "strategy": strategy,
            "kind": "manual",
            "expected_strategy": strategy,
            "adapter_py": adapter_py,
            "ledger_path": os.path.join(
                out_dir, "ledgers", f"{strategy}.ledger.json"
            ),
            "npz_dir": os.path.join(out_dir, "npz", strategy),
            "npz_enabled": False,
            "plan_path": None,
            "descriptor_path": None,
        }
        gate = orch.evaluate_ledger_gate(
            planned, config, cell_doc, environment={"python": "test"},
            git_commit="testsha", out_dir=out_dir,
        )
        check(gate["ok"] and not gate["errors"],
              f"H7 legacy positive {strategy} failed: {gate['errors']}")
        ledger = gate["ledger"]
        check(ledger["plan_identity"] is None and
              ledger["progressive_plan_verified"] == 0 and
              ledger["lowering_map"] is None,
              "legacy ledger identity fields wrong")
        check(ledger["source_refs"] and
              not orch.verify_ledger_document(ledger, "legacy"),
              "legacy source_refs/verify failed")
        symbols = {ref.get("symbol") for ref in ledger["source_refs"]}
        check({"legacy_groups", "run_group", "build_graph"} <= symbols,
              f"legacy source_refs symbols missing: {symbols}")
        check(os.path.isfile(gate["ledger_path"]),
              "legacy ledger file not written")
        legacy_results[strategy] = (planned, cell_doc, gate)
    # Legacy negatives: forged cell verified, forged cell plan identity,
    # tampered ledger verified / plan_identity.
    planned, cell_doc, gate = legacy_results["padded_batch"]
    forged_cell = copy.deepcopy(cell_doc)
    forged_cell["progressive_plan_verified"] = 1
    forged_gate = orch.evaluate_ledger_gate(
        planned, config, forged_cell, out_dir=out_dir
    )
    check(not forged_gate["ok"] and
          any("progressive_plan_verified" in err
              for err in forged_gate["errors"]),
          "legacy forged verified=1 not rejected")
    forged_cell = copy.deepcopy(cell_doc)
    forged_cell["plan_identity"] = {"verified": 1}
    forged_gate2 = orch.evaluate_ledger_gate(
        planned, config, forged_cell, out_dir=out_dir
    )
    check(not forged_gate2["ok"],
          "legacy forged cell plan_identity not rejected")
    tampered = copy.deepcopy(gate["ledger"])
    tampered["progressive_plan_verified"] = 1
    tampered["plan_identity"] = {"verified": 1, "content_fingerprint": "x"}
    errors = orch.verify_ledger_document(tampered, "legacy")
    check(any(err.startswith("LG6") for err in errors),
          f"legacy tampered ledger not rejected: {errors}")
    # Legacy cell with non-null plan rejected.
    forged_cell = copy.deepcopy(cell_doc)
    forged_cell["plan"] = {"verified": 1}
    check(not orch.evaluate_ledger_gate(
        planned, config, forged_cell, out_dir=out_dir
    )["ok"], "legacy cell plan non-null not rejected")
    print("PASS H7 ledger_gate_legacy: positive=2 negative_forged=3 "
          "source_refs=1")

    if planner is None:
        print("SKIP H7 ledger_gate_kge: planner not available")
        return
    pair_state = prepare_plan_artifacts(planner, tmpdir, "pair")
    info = pair_state["individual"]
    plan = info["plan"]
    descriptor = info["descriptor"]
    summary_info = info["summary"]
    out_dir_k = os.path.join(tmpdir, "ledger_h7_kge")
    os.makedirs(os.path.join(out_dir_k, "plans"), exist_ok=True)
    os.makedirs(os.path.join(out_dir_k, "descriptors"), exist_ok=True)
    os.makedirs(os.path.join(out_dir_k, "ledgers"), exist_ok=True)
    cell_id = "r01__o01__pair__kge_ge_manual_individual"
    plan_target = os.path.join(
        out_dir_k, "plans", f"{cell_id}.scenario_plan.json"
    )
    descriptor_target = os.path.join(
        out_dir_k, "descriptors", f"{cell_id}.descriptor.json"
    )
    shutil.copyfile(info["plan_path"], plan_target)
    shutil.copyfile(info["descriptor_path"], descriptor_target)
    cell_doc = {
        "backend": "ge",
        "path": "kge_ge_lowered",
        "module": plan["module"],
        "module_key": "pair",
        "precision": "fp32",
        "residue_lengths": list(FIXTURE_LENGTHS),
        "module_params": descriptor["module_params"],
        "mode": "manual_strategy",
        "kge_bound": 1,
        "manual_baseline": 0,
        "progressive_plan_verified": 1,
        "manual_strategy": "individual",
        "auto_selected_strategy": None,
        "planner": {
            "module": summary_info.get("module"),
            "strategy": summary_info.get("strategy"),
            "mapped_strategy": summary_info.get("mapped_strategy"),
            "verified": 1,
            "cold_plan_ms": summary_info.get("cold_plan_ms", 0.0),
            "estimated_ms": summary_info.get("estimated_ms", 0.0),
            "estimated_by_strategy": summary_info.get(
                "estimated_by_strategy", {}
            ),
            "forced": summary_info.get("forced", 1),
            "content_fingerprint": plan["fingerprints"]["content"],
            "legacy_fingerprint": str(
                plan["fingerprints"].get("legacy_scenario")
            ),
            "build_ms_by_strategy": summary_info.get(
                "build_ms_by_strategy", {}
            ),
            "verify_ms_by_strategy": summary_info.get(
                "verify_ms_by_strategy", {}
            ),
            "select_ms": summary_info.get("select_ms", 0.0),
        },
        "plan": {
            "source": "planner",
            "schema_version": plan["schema_version"],
            "progressive_plan_verified": plan["progressive_plan_verified"],
            "content_fingerprint": plan["fingerprints"]["content"],
            "legacy_fingerprint": str(
                plan["fingerprints"].get("legacy_scenario")
            ),
            "instances": len(plan["instances"]),
            "primitives": len(plan["primitives"]),
            "groups": len(plan["groups"]),
            "plan_ms": 0.5,
            "gate": {
                "schema_ok": 1,
                "fingerprint_ok": 1,
                "structure_ok": 1,
                "c_reverify": "n/a",
            },
        },
        "lowering": {
            "version": descriptor["version"],
            "ms": descriptor["lowering_ms"],
            "strategy_inferred": descriptor["strategy_inferred"],
            "strategy_degenerate": bool(
                descriptor["strategy_degenerate"]
            ),
            "batches": len(descriptor["batches"]),
            "ops_per_batch": [
                len(batch["ops"]) for batch in descriptor["batches"]
            ],
            "unsupported": [],
        },
        "results": {
            "individual": {
                "groups": len(descriptor["batches"]),
                "validation_ok": 1,
                "group_details": [{
                    "batch_id": batch["batch_id"],
                    "N": batch["N"],
                    "B": batch["B"],
                    "instance_ids": batch["instance_ids"],
                    "lengths": batch["lengths"],
                    "validation_ok": 1,
                    "ge_nodes": sum(
                        len(op.get("ge") or []) for op in batch["ops"]
                    ),
                } for batch in descriptor["batches"]],
            }
        },
        "validation_ok": 1,
    }
    planned_kge = {
        "cell_id": cell_id,
        "round": 1,
        "module": "pair",
        "variant": "kge_ge_manual_individual",
        "path": "kge_ge_lowered",
        "strategy": "individual",
        "kind": "manual",
        "expected_strategy": "individual",
        "adapter_py": str(SCRIPTS / "ge_openfold_scenario_adapter.py"),
        "plan_path": plan_target,
        "descriptor_path": descriptor_target,
        "ledger_path": os.path.join(
            out_dir_k, "ledgers", f"{cell_id}.ledger.json"
        ),
        "npz_dir": os.path.join(out_dir_k, "npz"),
        "npz_enabled": False,
    }
    gate = orch.evaluate_ledger_gate(
        planned_kge, dict(
            config, out_dir=out_dir_k, modules=["pair"]
        ),
        cell_doc, environment={"python": "test"}, git_commit="testsha",
        out_dir=out_dir_k,
    )
    check(gate["ok"] and not gate["errors"],
          f"H7 KGE positive failed: {gate['errors']}")
    ledger = gate["ledger"]
    check(ledger["ledger_source"] == "kge_scenario_plan" and
          ledger["path"] == "kge_ge_lowered" and
          ledger["progressive_plan_verified"] == 1 and
          ledger["plan_identity"]["verified"] == 1,
          "KGE ledger identity mismatch")
    check(gate["counts"]["primitive_relations"] == len(plan["primitives"])
          and gate["counts"]["execution_groups"] == 6,
          f"KGE ledger counts mismatch: {gate['counts']}")
    check(not orch.verify_ledger_document(ledger, "kge"),
          "KGE ledger verify failed")
    check(os.path.isfile(gate["ledger_path"]),
          "KGE ledger file not written")
    # Missing plan file.
    planned_missing = copy.deepcopy(planned_kge)
    planned_missing["plan_path"] = plan_target + ".missing"
    missing_gate = orch.evaluate_ledger_gate(
        planned_missing, config, cell_doc, out_dir=out_dir_k
    )
    check(not missing_gate["ok"] and any(
        "plan file missing" in err for err in missing_gate["errors"]
    ), f"KGE missing plan not rejected: {missing_gate['errors']}")
    # Missing descriptor file.
    planned_missing = copy.deepcopy(planned_kge)
    planned_missing["descriptor_path"] = descriptor_target + ".missing"
    missing_gate = orch.evaluate_ledger_gate(
        planned_missing, config, cell_doc, out_dir=out_dir_k
    )
    check(not missing_gate["ok"] and any(
        "descriptor file missing" in err
        for err in missing_gate["errors"]
    ), "KGE missing descriptor not rejected")
    # Cell fingerprint mismatch.
    bad_cell = copy.deepcopy(cell_doc)
    bad_cell["plan"]["content_fingerprint"] = "999999999"
    bad_gate = orch.evaluate_ledger_gate(
        planned_kge, config, bad_cell, out_dir=out_dir_k
    )
    check(not bad_gate["ok"] and any(
        "fingerprint mismatch" in err for err in bad_gate["errors"]
    ), f"KGE cell fingerprint mismatch not rejected: "
        f"{bad_gate['errors']}")
    # Descriptor fingerprint mismatch.
    descriptor_bad_path = os.path.join(
        out_dir_k, "descriptors", "bad.descriptor.json"
    )
    bad_descriptor = copy.deepcopy(descriptor)
    bad_descriptor["content_fingerprint"] = "888888888"
    dump_json(descriptor_bad_path, bad_descriptor)
    planned_bad_desc = copy.deepcopy(planned_kge)
    planned_bad_desc["descriptor_path"] = descriptor_bad_path
    bad_desc_gate = orch.evaluate_ledger_gate(
        planned_bad_desc, config, cell_doc, out_dir=out_dir_k
    )
    check(not bad_desc_gate["ok"] and any(
        "fingerprint mismatch" in err
        for err in bad_desc_gate["errors"]
    ), "KGE descriptor fingerprint mismatch not rejected")
    # Tampered KGE ledger.
    tampered = copy.deepcopy(ledger)
    tampered["plan_identity"]["verified"] = 0
    errors = orch.verify_ledger_document(tampered, "kge")
    check(any(err.startswith("LG2") for err in errors),
          f"KGE tampered ledger not rejected: {errors}")
    print("PASS H7 ledger_gate_kge: positive=1 ledger_counts=1 "
          "missing_plan=1 missing_descriptor=1 fingerprint_mismatch=2 "
          "tampered_ledger=1")


# ---------------------------------------------------------------------------
# H8: attribution formulas with synthetic numbers
# ---------------------------------------------------------------------------
def _synthetic_cells(rounds=3, *, nullable_round=None):
    base_direct = {
        "steady_min_ms_sum": None,
        "cold_ms_sum": 10.0,
        "graph_construct_ms_sum": 1.0,
        "graph_build_ms_sum": 2.0,
        "input_h2d_ms_sum": 0.5,
        "validation_ok": 1,
    }
    base_kge = {
        "steady_min_ms_sum": None,
        "cold_ms_sum": 10.0,
        "graph_construct_ms_sum": 1.1,
        "graph_build_ms_sum": 2.1,
        "input_h2d_ms_sum": 0.6,
        "plan_load_ms": 0.1,
        "lowering_ms": 9.0,
        "lowering_body_ms": 6.0,
        "lowering_total_ms": 10.0,
        "descriptor_validate_ms": 1.0,
        "plan_ms": 9.0,
        "planner_ms": 7.0,
        "plan_batches_ms": 2.0,
        "internal_load_plan_ms": 1.0,
        "internal_plan_batches_ms": 2.0,
        "planner_cold_plan_ms": 0.5,
        "plan_content_fingerprint": "fp",
        "plan_legacy_fingerprint": "lf",
        "plan_verified": 1,
        "validation_ok": 1,
    }
    cells = []

    def add(module, variant, round_number, metrics):
        metrics = dict(metrics)
        if nullable_round is not None and round_number == nullable_round:
            if variant == "ge_manual_grouped_by_length":
                metrics["steady_median_ms_sum"] = None
            if variant == "ge_manual_padded_batch":
                metrics["steady_median_ms_sum"] = 2.0
            if variant == "kge_ge_auto":
                metrics["steady_median_ms_sum"] = None
        cells.append({
            "cell_id": f"r{round_number:02d}__pair__{variant}",
            "round": round_number,
            "module": module,
            "variant": variant,
            "path": orch.VARIANT_PATH[variant],
            "kind": orch.VARIANT_KIND[variant],
            "strategy": orch.VARIANT_STRATEGY[variant],
            "expected_strategy": (
                orch.VARIANT_STRATEGY[variant]
                if orch.VARIANT_KIND[variant] == "manual" else None
            ),
            "target_strategy": (
                "padded_batch" if variant == "kge_ge_auto"
                else orch.VARIANT_STRATEGY[variant]
            ),
            "status": "ok",
            "ok": True,
            "data_available": True,
            "metrics": metrics,
            "label_gate": {"ok": True, "errors": []},
            "ledger_gate": {"ok": True, "errors": []},
        })

    for round_number in range(1, rounds + 1):
        for variant, steady in (
            ("ge_naive_individual", 10.0),
            ("ge_manual_grouped_by_length", 5.0),
            ("ge_manual_padded_batch", 2.0),
        ):
            metrics = dict(base_direct)
            metrics["steady_median_ms_sum"] = steady
            add("pair", variant, round_number, metrics)
        for variant, steady in (
            ("kge_ge_manual_individual", 8.0),
            ("kge_ge_manual_grouped_by_length", 4.0),
            ("kge_ge_manual_padded_batch", 1.6),
        ):
            metrics = dict(base_kge)
            metrics["steady_median_ms_sum"] = steady
            add("pair", variant, round_number, metrics)
        auto_metrics = dict(base_kge)
        auto_metrics.update({
            "steady_median_ms_sum": 2.2,
            "plan_ms": 10.0,
            "planner_ms": 8.0,
            "plan_load_ms": 1.0,
            "plan_batches_ms": 0.4,
            "lowering_ms": 11.0,
            "lowering_body_ms": 8.0,
            "lowering_total_ms": 12.0,
            "descriptor_validate_ms": 1.0,
            "internal_load_plan_ms": 1.0,
            "internal_plan_batches_ms": 0.4,
            "planner_cold_plan_ms": 0.8,
            "auto_selected_strategy": "padded_batch",
        })
        add("pair", "kge_ge_auto", round_number, auto_metrics)
    return cells


def _config_for_pair(rounds=3):
    return {
        "schema": orch.SCHEMA_VERSION,
        "modules": ["pair"],
        "baselines": list(orch.VARIANTS),
        "rounds": rounds,
        "enable_npz": True,
        "differential_threshold": 1e-5,
    }


def test_attribution_formulas():
    config = _config_for_pair(3)
    pairs, attr, gaps, warnings = orch.build_pairs_and_attribution(
        config, _synthetic_cells(3)
    )
    pair_by_series = {p["series"]: p for p in pairs}
    # strategy_gain is manual grouping gain, not attributable to KGE.
    for strategy, expected in (
        ("grouped_by_length", 2.0),
        ("padded_batch", 5.0),
    ):
        key = f"pair::{strategy}"
        check(key in attr["strategy_gain"],
              f"strategy_gain missing {key}")
        block = attr["strategy_gain"][key]
        check(block["formula"] ==
              f"steady_median_ms_sum(ge_naive_individual) / "
              f"steady_median_ms_sum(ge_manual_{strategy})",
              f"strategy_gain formula mismatch: {block['formula']}")
        check(block["module"] == "pair" and block["units"] == "ratio",
              "strategy_gain units/module mismatch")
        check(block["round_values"] == [expected] * 3,
              f"strategy_gain round values: {block['round_values']}")
        check(close(block["median"], expected) and
              close(block["min"], expected) and
              close(block["max"], expected) and
              block["n"] == 3 and block["missing_rounds"] == [],
              f"strategy_gain stats mismatch: {block}")
        check("不可归因于 KGE" in block["interpretation_boundary"],
              "strategy_gain boundary missing KGE exclusion")
    # same_strategy_parity.
    for strategy, expected in (
        ("individual", 10.0 / 8.0),
        ("grouped_by_length", 5.0 / 4.0),
        ("padded_batch", 2.0 / 1.6),
    ):
        key = f"pair::{strategy}"
        block = attr["same_strategy_parity"][key]
        check(block["formula"].startswith("steady_median_ms_sum(") and
              close(block["median"], expected),
              f"same_strategy_parity formula/value mismatch: {block}")
        check(all(close(v, expected) for v in block["round_values"]),
              f"same_strategy_parity round values: {block['round_values']}")
        check(block["units"] == "ratio" and
              block["round_values"] ==
              pair_by_series[f"same_strategy_parity:{strategy}"][
                  "ratios_by_round"
              ], "ratios_by_round alias mismatch")
    # decision_regret.
    regret = attr["decision_regret_ms"]["pair"]
    check(regret["formula"] ==
          "steady_median_ms_sum(kge_ge_auto) - min_s "
          "steady_median_ms_sum(ge_direct_manual_s)",
          f"decision_regret formula mismatch: {regret['formula']}")
    check(all(close(v, 0.2, 1e-9) for v in regret["round_values"]),
          f"decision_regret values: {regret['round_values']}")
    check(regret["units"] == "ms" and regret["n"] == 3 and
          "不得声称 steady 加速" in regret["interpretation_boundary"],
          "decision_regret metadata mismatch")
    regret_pair = pair_by_series["decision_regret"]
    check(regret_pair["selected_by_round"] == ["padded_batch"] * 3 and
          regret_pair["best_strategy_by_round"] == ["padded_batch"] * 3,
          "decision_regret selected/best mismatch")
    # kge_host_extra.
    for strategy in orch.MANUAL_STRATEGIES:
        key = f"pair::{strategy}"
        block = attr["kge_host_extra_ms"][key]
        check(all(close(v, 17.4, 1e-9) for v in block["round_values"]),
              f"kge_host_extra {key} values: {block['round_values']}")
        check(close(block["median"], 17.4) and block["units"] == "ms" and
              "O1a" in block["interpretation_boundary"] and
              block.get("host_prepare_formula") ==
              orch.HOST_PREPARE_FORMULA and
              "graph_build_ms_sum" in block["interpretation_boundary"] and
              "Session + add_graph" in block["interpretation_boundary"] and
              "adapter_e2e_ms" in block["interpretation_boundary"],
              "kge_host_extra metadata mismatch")
        detail = block["round_details"][0]
        check(detail.get("formula") == orch.HOST_PREPARE_FORMULA and
              "ignored_nested_fields" in detail and
              "plan_batches_ms" in detail["ignored_nested_fields"] and
              "lowering_ms" in detail["ignored_nested_fields"] and
              "lowering_total_ms" in detail["kge_components"] and
              all(key not in detail["kge_components"] for key in (
                  "plan_batches_ms", "lowering_ms",
                  "lowering_body_ms", "descriptor_validate_ms",
                  "internal_load_plan_ms", "internal_plan_batches_ms",
              )),
              f"kge_host_extra detail mismatch: {detail}")
    # auto_plan_delta for plan/planner fields.
    expected_deltas = {
        "plan_ms": 1.0,
        "planner_ms": 1.0,
        "plan_load_ms": 0.9,
        "plan_batches_ms": -1.6,
        "lowering_ms": 2.0,
        "planner_cold_plan_ms": 0.3,
    }
    for metric, expected in expected_deltas.items():
        key = f"pair::{metric}"
        check(key in attr["auto_plan_delta_ms"],
              f"auto_plan_delta missing {key}")
        block = attr["auto_plan_delta_ms"][key]
        check(all(close(v, expected, 1e-9)
                  for v in block["round_values"]),
              f"auto_plan_delta {metric} values: {block['round_values']}")
        check(close(block["median"], expected) and
              block["units"] == "ms" and
              "策略收益" in block["interpretation_boundary"],
              "auto_plan_delta metadata mismatch")
    # Required fields on every attribution block.
    for block_name, entries in attr.items():
        for key, block in entries.items():
            for field in (
                "formula", "module", "units", "round_values", "median",
                "min", "max", "n", "missing_rounds",
                "interpretation_boundary",
            ):
                check(field in block,
                      f"{block_name}:{key} missing {field}")
    # All values present -> no pair gaps.
    pair_gaps = [g for g in gaps if g["scope"] == "pairs"]
    check(not pair_gaps, f"unexpected pair gaps: {pair_gaps}")

    # Missing side -> null, no interpolation, and gaps recorded.
    nullable = _synthetic_cells(3, nullable_round=3)
    pairs2, attr2, gaps2, _warn2 = orch.build_pairs_and_attribution(
        config, nullable
    )
    pair2 = {p["series"]: p for p in pairs2}
    parity_g = attr2["same_strategy_parity"]["pair::grouped_by_length"]
    check(parity_g["round_values"][:2] == [1.25, 1.25] and
          parity_g["round_values"][2] is None,
          f"missing side not null: {parity_g['round_values']}")
    check(parity_g["n"] == 2 and parity_g["missing"] == 1 and
          parity_g["missing_rounds"] == [3] and
          close(parity_g["median"], 1.25),
          f"missing side stats wrong: {parity_g}")
    regret2 = attr2["decision_regret_ms"]["pair"]
    check(regret2["round_values"][:2] and
          all(close(v, 0.2, 1e-9) for v in regret2["round_values"][:2]) and
          regret2["round_values"][2] is None and
          regret2["missing_rounds"] == [3],
          f"decision_regret missing side wrong: {regret2}")
    pair_gap_metrics = {
        g["metric"]: g for g in gaps2 if g["scope"] == "pairs"
    }
    check("same_strategy_parity:grouped_by_length" in pair_gap_metrics,
          f"missing parity gap not recorded: {pair_gap_metrics.keys()}")
    check("decision_regret" in pair_gap_metrics,
          "missing decision_regret gap not recorded")
    gap = pair_gap_metrics["same_strategy_parity:grouped_by_length"]
    check(gap["rounds_affected"] == [3] and gap["reason"] in (
        "field_absent", "cell_failed", "mixed"
    ), f"parity gap reason mismatch: {gap}")
    check("pair::grouped_by_length" in attr2["same_strategy_parity"],
          "attribution missing block after null")
    print("PASS H8 attribution: strategy_gain=2/5 same_parity=1.25 "
          "regret=0.2 host_extra=17.4 auto_deltas=6 null_gap=1 "
          "no_interpolation=1 nested_ignored=1")


# ---------------------------------------------------------------------------
# H9: no second Python grouping implementation in driver
# ---------------------------------------------------------------------------
def test_no_second_grouping():
    source_path = SCRIPTS / "bench_ai4s_openfold_ge_orch.py"
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_exact = {
        "legacy_groups", "plan_batches", "plan_executed_groups",
        "grouped_by_length", "group_by_length", "sort_by_length",
        "aggregate_by_length", "build_groups",
    }
    pattern = re.compile(
        r"(group.*(length|shape)|(length|shape).*group|"
        r"sort.*length|length.*sort|legacy_groups|plan_batches)"
    )
    function_names = []
    bad_names = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
            function_names.append(name)
            lower = name.lower()
            if lower in forbidden_exact or pattern.search(lower):
                bad_names.append(name)
    check(not bad_names,
          f"H9 driver defines forbidden grouping/planning functions: "
          f"{bad_names}")
    # No calls to forbidden grouping/aggregation helpers.
    forbidden_calls = {
        "legacy_groups", "plan_batches", "_analyze_plan_batches",
        "group_by_length", "sort_by_length", "aggregate_by_length",
    }
    bad_calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = None
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        if name in forbidden_calls:
            bad_calls.append((name, getattr(node, "lineno", None)))
    check(not bad_calls, f"H9 driver calls forbidden helpers: {bad_calls}")
    # Driver must not import adapter/lowering implementation modules.
    forbidden_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(token in alias.name for token in (
                    "kge_ge_lowering", "ge_openfold_adapter",
                    "ge_openfold_scenario_adapter", "ge_openfold_timing",
                )):
                    forbidden_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if any(token in module for token in (
                "kge_ge_lowering", "ge_openfold_adapter",
                "ge_openfold_scenario_adapter", "ge_openfold_timing",
            )):
                forbidden_imports.append(module)
    check(not forbidden_imports,
          f"H9 driver imports adapter/lowering modules: {forbidden_imports}")
    # Strategy strings are allowed only as enum/command mapping constants.
    string_constants = {
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    check("grouped_by_length" in string_constants and
          "padded_batch" in string_constants,
          "strategy enum strings should remain present in driver")
    print(f"PASS H9 no_second_grouping: functions={len(function_names)} "
          "forbidden_defs=0 forbidden_calls=0 adapter_imports=0")


# ---------------------------------------------------------------------------
# H10: output safety
# ---------------------------------------------------------------------------
def test_output_safety(planner, tmpdir):
    # T5 root / inside T5 root.
    t5_probe = os.path.join(T5_ROOT, "_o1b_test_never_create_")
    check(not os.path.exists(t5_probe),
          f"probe path unexpectedly exists under T5 root: {t5_probe}")
    cfg_in_t5, _ = orch.parse_config([
        "--out-dir", t5_probe,
        "--out-json", os.path.join(t5_probe, "summary.json"),
        "--rounds", "1",
    ])
    errors = orch.validate_out_dir_safety(cfg_in_t5, strict_existing=True)
    check(any("T5" in err for err in errors),
          f"T5 root protection not detected: {errors}")
    rc, _out, err = run_driver_capture([
        "--out-dir", t5_probe,
        "--out-json", os.path.join(t5_probe, "summary.json"),
        "--fixture", "/tmp/fixture.pkl",
        "--planner", planner or "/tmp/planner",
        "--openfold-source", "",
        "--rounds", "1", "--no-lock",
    ])
    check(rc == 2, f"T5 root out_dir rc={rc} != 2")
    check(not os.path.exists(t5_probe),
          "driver created files/out_dir under T5 root")
    check("T5" in err, f"T5 error message unclear: {err[-300:]}")
    # Source tree.
    repo_probe = os.path.join(str(ROOT), "_o1b_test_never_create_")
    check(not os.path.exists(repo_probe),
          "repo probe path unexpectedly exists")
    rc, _out, err = run_driver_capture([
        "--out-dir", repo_probe,
        "--out-json", os.path.join(repo_probe, "summary.json"),
        "--fixture", "/tmp/fixture.pkl",
        "--planner", planner or "/tmp/planner",
        "--openfold-source", "",
        "--rounds", "1", "--no-lock",
    ])
    check(rc == 2, f"source tree out_dir rc={rc} != 2")
    check(not os.path.exists(repo_probe),
          "driver created files inside source tree")
    # Existing non-empty evidence dir is refused and untouched.
    existing = os.path.join(tmpdir, "existing_evidence")
    os.makedirs(existing, exist_ok=True)
    dump_json(os.path.join(existing, "summary.json"), {"old": True})
    os.makedirs(os.path.join(existing, "json"), exist_ok=True)
    with open(os.path.join(existing, "json", "old.json"), "w",
              encoding="utf-8") as fh:
        fh.write("{}")
    before = sorted(
        os.path.relpath(os.path.join(dp, name), existing)
        for dp, _dn, fns in os.walk(existing) for name in fns
    )
    cfg_existing, _ = orch.parse_config([
        "--out-dir", existing,
        "--out-json", os.path.join(existing, "summary.json"),
        "--rounds", "1",
    ])
    errors = orch.validate_out_dir_safety(cfg_existing, strict_existing=True)
    check(any("not empty" in err for err in errors),
          f"non-empty evidence not rejected: {errors}")
    rc, _out, err = run_driver_capture([
        "--out-dir", existing,
        "--out-json", os.path.join(existing, "summary.json"),
        "--fixture", "/tmp/fixture.pkl",
        "--planner", planner or "/tmp/planner",
        "--openfold-source", "",
        "--rounds", "1", "--no-lock",
    ])
    check(rc == 2, f"non-empty evidence rc={rc} != 2")
    after = sorted(
        os.path.relpath(os.path.join(dp, name), existing)
        for dp, _dn, fns in os.walk(existing) for name in fns
    )
    check(before == after, "existing evidence dir was modified")
    check(json.load(open(
        os.path.join(existing, "summary.json"), encoding="utf-8"
    )) == {"old": True}, "existing summary.json was overwritten")
    # Dry-run must also refuse to overwrite a real evidence directory.
    rc, _out, err = run_driver_capture([
        "--dry-run",
        "--out-dir", existing,
        "--out-json", os.path.join(existing, "summary.json"),
        "--rounds", "1",
    ])
    check(rc == 2, f"dry-run over evidence rc={rc} != 2")
    check(json.load(open(
        os.path.join(existing, "summary.json"), encoding="utf-8"
    )) == {"old": True}, "dry-run overwrote existing evidence")
    # Empty dir and empty-lock-only dir are allowed.
    empty = os.path.join(tmpdir, "empty_out")
    os.makedirs(empty, exist_ok=True)
    check(not orch.validate_out_dir_safety(
        type(cfg_existing)(cfg_existing, out_dir=empty,
                           out_json=os.path.join(empty, "summary.json")),
        strict_existing=True,
    ), "empty out_dir unexpectedly rejected")
    lock_only = os.path.join(tmpdir, "lock_only_out")
    os.makedirs(lock_only, exist_ok=True)
    open(os.path.join(lock_only, "orch.lock"), "a").close()
    check(not orch.validate_out_dir_safety(
        type(cfg_existing)(cfg_existing, out_dir=lock_only,
                           out_json=os.path.join(lock_only, "summary.json")),
        strict_existing=True,
    ), "empty orch.lock-only out_dir unexpectedly rejected")
    # Lock occupied -> rc=2 and no evidence written.
    locked_dir = os.path.join(tmpdir, "locked_out")
    os.makedirs(locked_dir, exist_ok=True)
    lock_path = os.path.join(locked_dir, "orch.lock")
    lock_fh = open(lock_path, "a+", encoding="utf-8")
    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        fixture = os.path.join(tmpdir, "dummy_fixture.pkl")
        open(fixture, "w").close()
        rc, _out, err = run_driver_capture([
            "--out-dir", locked_dir,
            "--out-json", os.path.join(locked_dir, "summary.json"),
            "--fixture", fixture,
            "--planner", planner or "/tmp/planner",
            "--openfold-source", "",
            "--rounds", "1", "--lock",
        ])
        check(rc == 2, f"lock occupied rc={rc} != 2")
        check("lock" in err.lower(), f"lock error message unclear: {err}")
        entries = sorted(os.listdir(locked_dir))
        check(entries == ["orch.lock"],
              f"lock failure wrote evidence files: {entries}")
    finally:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        lock_fh.close()
    print("PASS H10 output_safety: t5_root=1 no_files=1 source_tree=1 "
          "nonempty=1 untouched=1 lock_only_ok=1 lock_busy_rc2=1")


# ---------------------------------------------------------------------------
# H11: statistics
# ---------------------------------------------------------------------------
def test_statistics():
    stats = orch.compute_stats([1, 2, 3, 4, 5])
    check(stats == {
        "n": 5, "median": 3.0, "min": 1.0, "max": 5.0, "p95": 5.0
    }, f"stats mismatch: {stats}")
    stats = orch.compute_stats([1, 2, 3, 4])
    check(stats["median"] == 2.5 and stats["min"] == 1.0 and
          stats["max"] == 4.0 and stats["p95"] == 4.0 and
          stats["n"] == 4, f"even stats mismatch: {stats}")
    stats = orch.compute_stats([10, 1, 3, 7, 2])
    check(stats["median"] == 3.0 and stats["min"] == 1.0 and
          stats["max"] == 10.0 and stats["n"] == 5,
          f"unsorted stats mismatch: {stats}")
    stats = orch.compute_stats(list(range(1, 21)))
    check(stats["p95"] == 19.0 and stats["n"] == 20,
          f"n=20 p95 mismatch: {stats}")
    empty = orch.compute_stats([])
    check(empty == {"n": 0, "median": None, "min": None, "max": None,
                    "p95": None}, f"empty stats mismatch: {empty}")
    block = orch.make_stats_block(
        [1.0, 2.0, 3.0, 4.0], [1, 2, 3, 4], formula="f", module="pair",
        units="ratio", interpretation_boundary="b",
    )
    check(block["n"] == 4 and block["n_samples"] == 4 and
          block["sample_type"] == "round_medians" and
          block["low_confidence"] is True and
          block["median"] == 2.5 and block["p95"] == 4.0,
          f"stats block mismatch: {block}")
    block = orch.make_stats_block(
        [1.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 3, 4, 5], formula="f",
        module="pair", units="ratio", interpretation_boundary="b",
    )
    check(block["n"] == 5 and block["n_samples"] == 5 and
          block["low_confidence"] is True,
          "low_confidence n_samples<20 should be true")
    block = orch.make_stats_block(
        [1.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 3, 4, 5], formula="f",
        module="pair", units="ratio", interpretation_boundary="b",
        sample_type="pooled_iterations", n_samples=20,
    )
    check(block["low_confidence"] is False and
          block["sample_type"] == "pooled_iterations" and
          block["n_samples"] == 20,
          "low_confidence n=5 n_samples=20 should be false")
    block = orch.make_stats_block(
        [1.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 3, 4, 5], formula="f",
        module="pair", units="ratio", interpretation_boundary="b",
        sample_type="pooled_iterations", n_samples=19,
    )
    check(block["low_confidence"] is True,
          "low_confidence n_samples=19 should be true")
    block = orch.make_stats_block(
        [1.0, 2.0, 3.0, 4.0], [1, 2, 3, 4], formula="f",
        module="pair", units="ratio", interpretation_boundary="b",
        sample_type="pooled_iterations", n_samples=100,
    )
    check(block["low_confidence"] is True,
          "low_confidence n=4 should be true even with samples")
    # Pair entries expose honest sample_type/n_samples rather than fake
    # per-iteration samples.
    pairs, _attr, _gaps, _warn = orch.build_pairs_and_attribution(
        _config_for_pair(5), _synthetic_cells(5)
    )
    parity = [p for p in pairs if p["series"] ==
              "same_strategy_parity:individual"][0]
    check(parity["sample_type"] == "round_medians" and
          parity["n"] == 5 and parity["n_samples"] == 5 and
          parity["low_confidence"] is True and
          parity["p95"] is not None,
          f"pair sample metadata mismatch: {parity}")
    print("PASS H11 statistics: median_min_max_p95=1 n_samples=1 "
          "sample_type=round_medians=1 low_confidence_thresholds=1")


# ---------------------------------------------------------------------------
# H12: NPZ differential wrapper
# ---------------------------------------------------------------------------
def test_npz_differential(tmpdir):
    import numpy as np
    base = os.path.join(tmpdir, "npz_exact")
    ddir, ldir = make_npz_pair(base)
    res = orch.compare_npz_pair(ddir, ldir, 1e-5)
    check(res["passed"] is True and res["ok"] is True and
          res["compared"] == 6 and res["instances_compared"] == 6 and
          res["max_abs_diff"] == 0.0 and res["errors"] == [],
          f"exact NPZ differential mismatch: {res}")
    # Missing key in direct.
    base = os.path.join(tmpdir, "npz_missing")
    ddir, ldir = make_npz_pair(base)
    d_index = json.load(open(os.path.join(ddir, "index.json"),
                             encoding="utf-8"))
    json.dump(d_index[:-1], open(
        os.path.join(ddir, "index.json"), "w", encoding="utf-8"
    ))
    res = orch.compare_npz_pair(ddir, ldir, 1e-5)
    check(res["passed"] is False and len(res["missing_direct"]) == 1,
          f"missing key not detected: {res}")
    # Missing/extra in lowered.
    base = os.path.join(tmpdir, "npz_extra")
    ddir, ldir = make_npz_pair(base)
    l_index = json.load(open(os.path.join(ldir, "index.json"),
                             encoding="utf-8"))
    json.dump(l_index[:-1], open(
        os.path.join(ldir, "index.json"), "w", encoding="utf-8"
    ))
    res = orch.compare_npz_pair(ddir, ldir, 1e-5)
    check(res["passed"] is False and len(res["extra_direct"]) == 1,
          f"extra key not detected: {res}")
    # Shape mismatch.
    base = os.path.join(tmpdir, "npz_shape")
    ddir, ldir = make_npz_pair(base)
    l_index = json.load(open(os.path.join(ldir, "index.json"),
                             encoding="utf-8"))
    first = l_index[0]
    np.savez(
        os.path.join(ldir, first["file"]),
        output=np.zeros((2, 2, 3), dtype=np.float32),
        reference=np.zeros((2, 2, 3), dtype=np.float32),
    )
    res = orch.compare_npz_pair(ddir, ldir, 1e-5)
    check(res["passed"] is False and len(res["shape_mismatch"]) == 1,
          f"shape mismatch not detected: {res}")
    # Over threshold.
    base = os.path.join(tmpdir, "npz_threshold")
    ddir, ldir = make_npz_pair(base)
    l_index = json.load(open(os.path.join(ldir, "index.json"),
                             encoding="utf-8"))
    first = l_index[0]
    path = os.path.join(ldir, first["file"])
    data = np.load(path)
    changed = np.asarray(data["output"], dtype=np.float32) + np.float32(1e-3)
    np.savez(path, output=changed, reference=data["reference"])
    res = orch.compare_npz_pair(ddir, ldir, 1e-5)
    check(res["passed"] is False and len(res["over_threshold"]) == 1 and
          close(res["max_abs_diff"], 1e-3, 1e-6),
          f"over-threshold not detected: {res}")
    res_loose = orch.compare_npz_pair(ddir, ldir, 1e-2)
    check(res_loose["passed"] is True,
          "threshold semantics mismatch (1e-2 should pass)")
    # Missing index.json.
    base = os.path.join(tmpdir, "npz_noindex")
    ddir, ldir = make_npz_pair(base)
    os.remove(os.path.join(ddir, "index.json"))
    res = orch.compare_npz_pair(ddir, ldir, 1e-5)
    check(res["passed"] is False and any(
        "index.json missing" in err for err in res["errors"]
    ), f"missing index not detected: {res}")
    print("PASS H12 npz_differential: exact=1 missing=1 extra=1 shape=1 "
          "threshold=1 loose_threshold=1 no_index=1")


# ---------------------------------------------------------------------------
# H13: sha256 manifest
# ---------------------------------------------------------------------------
def test_manifest(tmpdir):
    out_dir = os.path.join(tmpdir, "manifest_h13")
    os.makedirs(out_dir, exist_ok=True)
    files = {
        "summary.json": "{}\n",
        "summary.md": "# md\n",
        "planned_commands.json": "[]\n",
        "environment.json": "{}\n",
        "environment.txt": "env\n",
        "plans/pair.plan.json": "{}\n",
        "descriptors/pair.desc.json": "{}\n",
        "ledgers/pair.ledger.json": "{}\n",
        "json/pair.json": "{}\n",
        "logs/pair.stdout.log": "out\n",
        "logs/pair.stderr.log": "err\n",
        "npz/pair/v/r01/index.json": "[]\n",
        "npz/pair/v/r01/a.npz": "binary-ish",
    }
    for rel, content in files.items():
        path = os.path.join(out_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
    # Excluded lock/exit files.
    with open(os.path.join(out_dir, "orch.lock"), "w",
              encoding="utf-8") as fh:
        fh.write("")
    with open(os.path.join(out_dir, "orch.exit"), "w",
              encoding="utf-8") as fh:
        fh.write("0\n")
    result = orch.write_sha256_manifest(out_dir)
    manifest_path = os.path.join(out_dir, "sha256-manifest.txt")
    check(os.path.isfile(manifest_path), "manifest file not written")
    check(result["path"] == manifest_path, "manifest result path mismatch")
    lines = [line.rstrip("\n") for line in open(
        manifest_path, encoding="utf-8"
    ) if line.strip()]
    check(result["entries"] == len(lines) == len(files),
          f"manifest entry count mismatch: {result['entries']} "
          f"{len(lines)} {len(files)}")
    rel_paths = []
    import hashlib
    for line in lines:
        check(re.match(r"^[0-9a-f]{64}  .+$", line) is not None,
              f"manifest line format mismatch: {line!r}")
        digest, rel = line.split("  ", 1)
        rel_paths.append(rel)
        check(rel not in ("orch.lock", "orch.exit", "sha256-manifest.txt"),
              f"excluded file present in manifest: {rel}")
        full = os.path.join(out_dir, *rel.split("/"))
        check(os.path.isfile(full), f"manifest path missing: {rel}")
        recomputed = hashlib.sha256(
            open(full, "rb").read()
        ).hexdigest()
        check(recomputed == digest,
              f"hash mismatch for {rel}: {recomputed} != {digest}")
    check(rel_paths == sorted(rel_paths),
          f"manifest paths not sorted: {rel_paths}")
    check(set(rel_paths) == set(files),
          f"manifest coverage mismatch: "
          f"missing={set(files) - set(rel_paths)} "
          f"extra={set(rel_paths) - set(files)}")
    print(f"PASS H13 manifest: entries={len(lines)} sorted=1 hashes=1 "
          "excludes_lock=1 excludes_exit=1")


# ---------------------------------------------------------------------------
# H14: nested host_prepare regression (O2-B1 / disjoint_top_level_v2)
# ---------------------------------------------------------------------------
def test_host_prepare_nested_regression():
    metrics = {
        "planner_ms": 4.0,
        "plan_load_ms": 0.3,
        "lowering_total_ms": 10.0,
        "graph_construct_ms_sum": 5.0,
        "graph_build_ms_sum": 4.0,
        "input_h2d_ms_sum": 0.6,
        "plan_ms": 5.0,
        "plan_batches_ms": 2.0,
        "lowering_ms": 9.0,
        "lowering_body_ms": 6.0,
        "descriptor_validate_ms": 1.0,
        "internal_load_plan_ms": 1.0,
        "internal_plan_batches_ms": 2.0,
        "ge_es_import_ms": 0.7,
        "session_teardown_ms_sum": 0.05,
        "adapter_e2e_ms": 25.0,
    }
    expected = 4.0 + 0.3 + 10.0 + 5.0 + 4.0 + 0.6
    hp, meta = orch.host_prepare_ms(metrics, is_kge=True)
    check(close(hp, expected),
          f"nested host_prepare mismatch: {hp} != {expected}")
    # Regression guard: if a future edit adds nested diagnostic fields
    # (lowering_total_ms + plan_batches_ms + lowering_ms +
    # descriptor_validate_ms, etc.) into the sum, this must fail.
    wrong_sum = (
        4.0 + 0.3
        + 10.0 + 2.0 + 9.0 + 1.0
        + 5.0 + 4.0 + 0.6
    )
    check(not close(hp, wrong_sum),
          f"host_prepare included nested fields: {hp} == {wrong_sum}")
    check(meta["formula"] == orch.HOST_PREPARE_FORMULA and
          meta["formula_expression"] ==
          orch.HOST_PREPARE_FORMULA_EXPRESSION["kge"] and
          set(meta["components"]) == set(orch.KGE_HOST_PREPARE_FIELDS) and
          meta["missing"] == [],
          f"host_prepare details mismatch: {meta}")
    for key in (
        "plan_ms", "plan_batches_ms", "lowering_ms", "lowering_body_ms",
        "descriptor_validate_ms", "internal_load_plan_ms",
        "internal_plan_batches_ms", "ge_es_import_ms",
        "session_teardown_ms_sum", "adapter_e2e_ms",
    ):
        check(key in meta["ignored_nested_fields"],
              f"nested field not reported ignored: {key}: {meta}")
        check(key not in meta["components"],
              f"nested field leaked into components: {key}: {meta}")
    missing = dict(metrics)
    missing.pop("lowering_total_ms")
    hp_missing, meta_missing = orch.host_prepare_ms(missing, is_kge=True)
    check(hp_missing is None and
          meta_missing["missing"] == ["lowering_total_ms"],
          f"missing lowering_total_ms must stay null without fallback: "
          f"{hp_missing} {meta_missing}")
    dhp, dmeta = orch.host_prepare_ms(metrics, is_kge=False)
    check(close(dhp, 5.0 + 4.0 + 0.6) and
          set(dmeta["components"]) == set(orch.CORE_HOST_FIELDS) and
          "plan_batches_ms" in dmeta["ignored_nested_fields"],
          f"direct host_prepare mismatch: {dhp} {dmeta}")
    check(list(orch.KGE_HOST_EXTRA_FIELDS) ==
          list(orch.KGE_HOST_PREPARE_FIELDS),
          "legacy KGE_HOST_EXTRA_FIELDS alias mismatch")
    print("PASS H14 host_prepare_nested: disjoint_top_level_v2=1 "
          "nested_ignored=1 wrong_sum_rejected=1 missing_total_null=1")


# ---------------------------------------------------------------------------
# H15: resource preflight (real failures vs dry-run warnings)
# ---------------------------------------------------------------------------
def test_resource_preflight(planner, tmpdir):
    fixture = os.path.join(tmpdir, "preflight_fixture.pkl")
    with open(fixture, "w", encoding="utf-8") as fh:
        fh.write("placeholder")
    dummy_planner = os.path.join(tmpdir, "dummy_planner")
    with open(dummy_planner, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/sh\nexit 0\n")
    os.chmod(dummy_planner, 0o755)
    missing_planner = os.path.join(tmpdir, "no_such_planner")
    missing_fixture = os.path.join(tmpdir, "no_such_fixture.pkl")
    missing_source = os.path.join(tmpdir, "no_such_openfold_source")

    def real_argv(out_dir, extra):
        return [
            "--modules", "pair", "--rounds", "1",
            "--out-dir", out_dir,
            "--out-json", os.path.join(out_dir, "summary.json"),
            "--openfold-source", "", "--no-lock",
            *extra,
        ]

    # Real run missing planner -> rc=2, no evidence dir/files created.
    out_missing_planner = os.path.join(tmpdir, "real_missing_planner")
    rc, _stdout, stderr = run_driver_capture(real_argv(
        out_missing_planner,
        ["--fixture", fixture, "--planner", missing_planner],
    ))
    check(rc == 2, f"real missing planner rc={rc} stderr={stderr[-400:]}")
    check("missing_planner" in stderr,
          f"real missing planner stderr unclear: {stderr[-400:]}")
    check(not os.path.exists(out_missing_planner),
          "real preflight failure created out_dir")

    # Real run missing fixture -> rc=2, no evidence dir/files created.
    out_missing_fixture = os.path.join(tmpdir, "real_missing_fixture")
    rc, _stdout, stderr = run_driver_capture(real_argv(
        out_missing_fixture,
        ["--fixture", missing_fixture, "--planner", dummy_planner],
    ))
    check(rc == 2, f"real missing fixture rc={rc} stderr={stderr[-400:]}")
    check("missing_fixture" in stderr,
          f"real missing fixture stderr unclear: {stderr[-400:]}")
    check(not os.path.exists(out_missing_fixture),
          "real fixture preflight failure created out_dir")

    # Real run missing openfold-source -> rc=2, no evidence dir/files.
    out_missing_source = os.path.join(tmpdir, "real_missing_source")
    rc, _stdout, stderr = run_driver_capture([
        "--modules", "pair", "--rounds", "1",
        "--out-dir", out_missing_source,
        "--out-json", os.path.join(out_missing_source, "summary.json"),
        "--openfold-source", missing_source,
        "--fixture", fixture, "--planner", dummy_planner,
        "--no-lock",
    ])
    check(rc == 2, f"real missing source rc={rc} stderr={stderr[-400:]}")
    check("missing_openfold_source" in stderr,
          f"real missing source stderr unclear: {stderr[-400:]}")
    check(not os.path.exists(out_missing_source),
          "real source preflight failure created out_dir")

    # Dry-run missing planner -> rc=0 with explicit warning code.
    dry_dir = os.path.join(tmpdir, "dry_missing_planner")
    dry_json = os.path.join(dry_dir, "summary.json")
    rc, _stdout, stderr = run_driver_capture([
        "--dry-run", "--modules", "pair", "--rounds", "1",
        "--out-dir", dry_dir, "--out-json", dry_json,
        "--fixture", fixture, "--planner", missing_planner,
        "--openfold-source", "",
    ])
    check(rc == 0, f"dry-run missing planner rc={rc} stderr={stderr[-400:]}")
    check("missing_planner" in stderr,
          f"dry-run missing planner stderr missing code: {stderr[-400:]}")
    doc = json.load(open(dry_json, encoding="utf-8"))
    check(any("missing_planner" in warning for warning in doc["warnings"]),
          f"dry-run warnings missing missing_planner: {doc['warnings']}")
    preflight = doc["resource_preflight"]
    for name in ("planner", "fixture", "openfold_source", "cann", "npu"):
        entry = preflight[name]
        for field in ("required", "path", "exists", "ok", "warning"):
            check(field in entry,
                  f"dry-run preflight {name} missing {field}: {entry}")
    check(preflight["planner"]["required"] is True and
          preflight["planner"]["ok"] is False and
          "missing_planner" in (preflight["planner"]["warning"] or ""),
          f"dry-run planner entry mismatch: {preflight['planner']}")
    check(preflight["fixture"]["required"] is True and
          preflight["fixture"]["ok"] is True,
          f"dry-run fixture entry mismatch: {preflight['fixture']}")
    check(preflight["openfold_source"]["required"] is False and
          preflight["openfold_source"]["ok"] is True,
          f"dry-run openfold_source entry mismatch: "
          f"{preflight['openfold_source']}")

    # Direct-only baseline filter does not require planner.
    direct_cfg, _ = orch.parse_config([
        "--modules", "pair", "--rounds", "1",
        "--baselines",
        "ge_naive_individual,ge_manual_grouped_by_length",
        "--out-dir", os.path.join(tmpdir, "direct_only"),
        "--out-json", os.path.join(tmpdir, "direct_only", "summary.json"),
        "--fixture", fixture, "--planner", missing_planner,
        "--openfold-source", "",
    ])
    direct_preflight = orch.collect_resource_preflight(direct_cfg)
    check(direct_preflight["errors"] == [],
          f"direct-only preflight should not require planner: "
          f"{direct_preflight['errors']}")
    check(direct_preflight["planner"]["required"] is False and
          direct_preflight["planner"]["ok"] is True and
          direct_preflight["planner"]["warning"] is None,
          f"direct-only planner entry mismatch: "
          f"{direct_preflight['planner']}")
    direct_dry_dir = os.path.join(tmpdir, "dry_direct_only")
    rc, _stdout, stderr = run_driver_capture([
        "--dry-run", "--modules", "pair", "--rounds", "1",
        "--baselines",
        "ge_naive_individual,ge_manual_grouped_by_length",
        "--out-dir", direct_dry_dir,
        "--out-json", os.path.join(direct_dry_dir, "summary.json"),
        "--fixture", fixture, "--planner", missing_planner,
        "--openfold-source", "",
    ])
    check(rc == 0, f"direct-only dry-run rc={rc} stderr={stderr[-400:]}")
    direct_doc = json.load(open(
        os.path.join(direct_dry_dir, "summary.json"), encoding="utf-8"
    ))
    check(not any("missing_planner" in warning
                  for warning in direct_doc["warnings"]),
          f"direct-only dry-run warned about planner: "
          f"{direct_doc['warnings']}")
    print("PASS H15 resource_preflight: real_missing_planner_rc2=1 "
          "real_missing_fixture_rc2=1 real_missing_source_rc2=1 "
          "no_out_dir_evidence=1 dry_missing_planner_warn=1 "
          "direct_only_no_planner=1")


# ---------------------------------------------------------------------------
# H16: direct adapter validation failure exit code consistency (O2-M3)
# ---------------------------------------------------------------------------
def test_direct_adapter_validation_exit():
    adapters = [
        (SCRIPTS / "ge_openfold_adapter.py", "PairTransition"),
        (
            SCRIPTS / "ge_openfold_attention_adapter.py",
            "OpenFoldTriangleAttention",
        ),
        (
            SCRIPTS / "ge_openfold_evoformer_small_adapter.py",
            "EvoformerSmallStack",
        ),
    ]
    for path, module_name in adapters:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        funcs = {
            node.name: node for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        check("_validation_failed" in funcs and "_validation_exit" in funcs,
              f"{path.name}: validation exit helpers missing")
        main_fn = funcs.get("main")
        check(main_fn is not None, f"{path.name}: main missing")
        called = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_validation_exit"
            for node in ast.walk(main_fn)
        )
        check(called,
              f"{path.name}: main does not use _validation_exit")
        exits_with_main = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "exit"
            for node in ast.walk(tree)
        )
        check(exits_with_main,
              f"{path.name}: entrypoint does not propagate exit code")
        ns = {"sys": sys}
        mod = ast.Module(
            body=[funcs["_validation_failed"], funcs["_validation_exit"]],
            type_ignores=[],
        )
        exec(compile(mod, str(path), "exec"), ns)
        for res, expected_rc in (
            ({
                "validation_ok": 0,
                "results": {
                    "individual": {
                        "max_abs_err": 0.25, "validation_ok": 0,
                    }
                },
            }, 1),
            ({"validation_ok": False}, 1),
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = ns["_validation_exit"](res, module_name)
            check(rc == expected_rc and
                  "validation failed:" in err.getvalue() and
                  module_name in err.getvalue(),
                  f"{path.name}: failure exit mismatch: rc={rc} "
                  f"stderr={err.getvalue()!r}")
        for res in (
            {"validation_ok": 1},
            {"validation_ok": True},
            {},
            {"validation_ok": None},
            {"results": {}},
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = ns["_validation_exit"](res, module_name)
            check(rc == 0 and err.getvalue() == "",
                  f"{path.name}: non-failing case misjudged: res={res} "
                  f"rc={rc} stderr={err.getvalue()!r}")
    print("PASS H16 direct_adapter_validation_exit: adapters=3 "
          "validation_false_rc1=1 stderr=1 no_validation_rc0=1")


# ---------------------------------------------------------------------------
# Planner resolution and main
# ---------------------------------------------------------------------------
def ensure_planner(path, tmpdir):
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return os.path.abspath(path)
    compiled = os.path.join(tmpdir, "openfold_kge_planner_cli")
    cmd = [
        "g++", "-std=c++17", "-O2",
        "-Icpp/kge/core", "-Icpp/adapters", "-Icpp/adapters/ai4s",
        "cpp/adapters/ai4s/openfold_kge_planner_cli.cpp",
        "-o", compiled,
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300
        )
    except Exception:  # noqa: BLE001
        return None
    if proc.returncode != 0 or not os.path.isfile(compiled):
        return None
    return compiled


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--planner", default="/tmp/openfold_kge_planner_cli"
    )
    args = parser.parse_args(argv)
    tmpdir = tempfile.mkdtemp(prefix="of-ge-orch-test-")
    try:
        planner = ensure_planner(args.planner, tmpdir)
        if planner is None:
            print(
                f"SKIP planner integration: planner not found at "
                f"{args.planner} and compile failed"
            )
        test_plan_generation(tmpdir)
        test_dry_run(planner, tmpdir)
        test_fake_adapter(planner, tmpdir)
        test_timeout(tmpdir)
        test_fallback_cases(planner, tmpdir)
        test_label_gate()
        test_ledger_gate(planner, tmpdir)
        test_attribution_formulas()
        test_no_second_grouping()
        test_output_safety(planner, tmpdir)
        test_statistics()
        test_npz_differential(tmpdir)
        test_manifest(tmpdir)
        test_host_prepare_nested_regression()
        test_resource_preflight(planner, tmpdir)
        test_direct_adapter_validation_exit()
        print(
            "PASS openfold ge orch bench: H1=1 H2=1 H3=1 H4=1 H5=1 "
            "H6=1 H7=1 H8=1 H9=1 H10=1 H11=1 H12=1 H13=1 H14=1 "
            "H15=1 H16=1"
        )
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"FAIL openfold ge orch bench: {exc}", file=sys.stderr)
        sys.exit(1)
