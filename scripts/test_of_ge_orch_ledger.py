#!/usr/bin/env python3
"""Host-only tests for the OF-GE-Orch relation ledger (O1a L1-L5)."""
import argparse
import copy
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import kge_ge_lowering as lowering  # noqa: E402
import of_ge_orch_ledger as ledger_mod  # noqa: E402

PLANNER_COMPILE_CMD = (
    "g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s "
    "cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o "
    "/tmp/openfold_kge_planner_cli"
)
FIXTURE_LENGTHS = [59, 59, 48, 48, 32, 32]
MODULES = [
    ("pair", "PairTransition", {"c_z": 16, "c_hidden": 32}),
    ("triangle", "TriangleMultiplicativeUpdate", {"c_z": 16, "c_hidden": 8}),
    (
        "attention",
        "OpenFoldTriangleAttention",
        {"c_z": 16, "heads": 4, "head_dim": 4},
    ),
    ("evoformer_small", "EvoformerSmallStack", {"c_z": 16, "c_hidden": 8}),
]
STRATEGIES = ["individual", "grouped", "padded"]
VALID_PADDING = sum(length * length for length in FIXTURE_LENGTHS)
TOTAL_PADDED_SPACE = len(FIXTURE_LENGTHS) * max(FIXTURE_LENGTHS) ** 2
EXPECTED_PADDING = TOTAL_PADDED_SPACE - VALID_PADDING


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def dump_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return path


def build_cell(module_key, template_type, module_params, plan, descriptor,
               summary, strategy_display, mode="manual_strategy"):
    cell_id = f"{module_key}__lowered__{strategy_display}"
    if mode == "auto":
        cell_id = f"{module_key}__lowered__auto"
    group_details = []
    for batch in descriptor["batches"]:
        ge_nodes = sum(len(op.get("ge") or []) for op in batch["ops"])
        group_details.append({
            "batch_id": batch["batch_id"],
            "N": batch["N"],
            "B": batch["B"],
            "instance_ids": batch["instance_ids"],
            "lengths": batch["lengths"],
            "strategy": descriptor["strategy_inferred"],
            "ge_nodes": ge_nodes,
            "graph_input_names": [
                spec["name"] for spec in batch["graph_inputs"]
            ],
            "graph_output_names": [
                spec["name"] for spec in batch["graph_outputs"]
            ],
        })
    planner_fp = summary["content_fingerprint"]
    return {
        "cell_id": cell_id,
        "backend": "ge",
        "path": "kge_ge_lowered",
        "module": template_type,
        "module_key": module_key,
        "precision": "fp32",
        "residue_lengths": list(FIXTURE_LENGTHS),
        "module_params": dict(module_params),
        "mode": mode,
        "kge_bound": 1,
        "manual_baseline": 0,
        "progressive_plan_verified": 1,
        "manual_strategy": strategy_display if mode != "auto" else None,
        "auto_selected_strategy": strategy_display if mode == "auto" else None,
        "planner": {
            "module": summary.get("module"),
            "strategy": summary.get("strategy"),
            "mapped_strategy": summary.get("mapped_strategy"),
            "verified": 1,
            "cold_plan_ms": summary.get("cold_plan_ms", 0.0),
            "estimated_ms": summary.get("estimated_ms", 0.0),
            "estimated_by_strategy": summary.get("estimated_by_strategy", {}),
            "forced": summary.get("forced", 0),
            "content_fingerprint": planner_fp,
            "legacy_fingerprint": str(summary.get("legacy_fingerprint")),
            "build_ms_by_strategy": summary.get("build_ms_by_strategy", {}),
            "verify_ms_by_strategy": summary.get("verify_ms_by_strategy", {}),
            "select_ms": summary.get("select_ms", 0.0),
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
            "strategy_degenerate": bool(descriptor["strategy_degenerate"]),
            "batches": len(descriptor["batches"]),
            "ops_per_batch": [
                len(batch["ops"]) for batch in descriptor["batches"]
            ],
            "unsupported": [],
        },
        "results": {
            strategy_display: {
                "groups": len(descriptor["batches"]),
                "validation_ok": 1,
                "group_details": group_details,
            }
        },
        "validation_ok": 1,
    }


def test_l1_l3(planner, tmpdir):
    evidence_root = os.path.join(tmpdir, "evidence")
    os.makedirs(evidence_root, exist_ok=True)
    artifacts = {}
    for module_key, template_type, params in MODULES:
        for strategy in STRATEGIES:
            display = lowering.PLANNER_TO_DISPLAY[strategy]
            cell_id = f"{module_key}__lowered__{display}"
            plan_path = os.path.join(
                evidence_root, "plans", f"{cell_id}.scenario_plan.json"
            )
            os.makedirs(os.path.dirname(plan_path), exist_ok=True)
            summary = lowering.run_planner(
                planner,
                template_type,
                FIXTURE_LENGTHS,
                strategy=strategy,
                dump_plan_json=plan_path,
                module_params=params,
            )
            check(
                summary.get("strategy") == strategy,
                f"{cell_id}: planner summary strategy mismatch",
            )
            plan = lowering.load_scenario_plan(plan_path)
            descriptor = lowering.lower_openfold_scenario(plan)
            descriptor_path = os.path.join(
                evidence_root, "descriptors",
                f"{cell_id}.descriptor.json",
            )
            dump_json(descriptor_path, descriptor)
            cell = build_cell(
                module_key, template_type, params, plan, descriptor,
                summary, display,
            )
            cell_path = dump_json(
                os.path.join(evidence_root, "json", f"{cell_id}.json"), cell
            )
            ledger = ledger_mod.build_kge_ledger(
                cell=cell,
                plan=plan,
                descriptor=descriptor,
                npz_index=None,
                evidence_root=evidence_root,
                git_commit="testsha",
                environment={"python": "test"},
                plan_json_path=plan_path,
                descriptor_path=descriptor_path,
            )
            ledger_path = os.path.join(
                evidence_root, "ledgers", f"{cell_id}.ledger.json"
            )
            ledger_mod.write_ledger(ledger_path, ledger)
            with open(ledger_path, "r", encoding="utf-8") as fh:
                reloaded = json.load(fh)
            errors = ledger_mod.verify_ledger(reloaded, side="kge")
            check(not errors, f"L1 {cell_id}: verify errors {errors}")
            check(
                reloaded["schema"] == ledger_mod.LEDGER_SCHEMA,
                f"{cell_id}: schema mismatch",
            )
            check(
                reloaded["ledger_source"] == "kge_scenario_plan"
                and reloaded["path"] == "kge_ge_lowered"
                and reloaded["progressive_plan_verified"] == 1,
                f"{cell_id}: source/path/verified mismatch",
            )
            check(
                reloaded["plan_identity"]["content_fingerprint"]
                == plan["fingerprints"]["content"],
                f"{cell_id}: plan fingerprint mismatch",
            )
            check(
                reloaded["primitive_relations_summary"]["total"]
                == len(plan["primitives"]),
                f"{cell_id}: primitive summary total mismatch",
            )
            check(
                reloaded["semantic_groups_summary"]["total"]
                == len(plan["groups"]),
                f"{cell_id}: semantic summary total mismatch",
            )
            artifacts[(module_key, strategy)] = {
                "cell": cell,
                "cell_path": cell_path,
                "plan": plan,
                "plan_path": plan_path,
                "descriptor": descriptor,
                "descriptor_path": descriptor_path,
                "ledger": reloaded,
                "ledger_path": ledger_path,
            }
            # L2: execution group and primitive_ids counts.
            template_layers = len(plan["primitives"]) // len(plan["instances"])
            expected_groups = len(plan["groups"]) // template_layers
            groups = reloaded["execution_groups"]
            check(
                len(groups) == expected_groups
                == len(descriptor["batches"]),
                f"L2 {cell_id}: group count {len(groups)} != "
                f"{expected_groups}/{len(descriptor['batches'])}",
            )
            by_batch = {group["batch_id"]: group for group in groups}
            lowering_map = reloaded["lowering_map"]
            check(
                len(lowering_map) == len(groups) * template_layers,
                f"L2 {cell_id}: lowering_map size mismatch",
            )
            for item in lowering_map:
                group = by_batch[item["batch_id"]]
                check(
                    len(item["primitive_ids"]) == group["B"],
                    f"L2 {cell_id}: primitive_ids count "
                    f"{len(item['primitive_ids'])} != B {group['B']}",
                )
                check(
                    item["compute_nodes"] + item["view_nodes"]
                    == len(item["ge"]),
                    f"L2 {cell_id}: compute/view node sum mismatch",
                )
            for group in groups:
                check(
                    len(group["semantic_group_ids"]) == template_layers,
                    f"L2 {cell_id}: semantic_group_ids length mismatch",
                )

            # L3: T5 padding vector.
            if strategy == "padded":
                check(
                    len(groups) == 1,
                    f"L3 {cell_id}: padded groups != 1",
                )
                padding = groups[0]["padding"]
                check(
                    padding["padded"] is True
                    and padding["padding_elements"] == EXPECTED_PADDING
                    and padding["valid_elements"] == VALID_PADDING
                    and padding["unit"] == "space_elements",
                    f"L3 {cell_id}: padded padding block {padding}",
                )
                check(
                    abs(
                        padding["padding_ratio"]
                        - EXPECTED_PADDING / TOTAL_PADDED_SPACE
                    )
                    < 1e-9,
                    f"L3 {cell_id}: padded ratio mismatch",
                )
            else:
                expected_b = 1 if strategy == "individual" else 2
                for group in groups:
                    padding = group["padding"]
                    check(
                        group["B"] == expected_b,
                        f"L3 {cell_id}: B {group['B']} != {expected_b}",
                    )
                    check(
                        padding["padding_elements"] == 0
                        and padding["valid_elements"]
                        == sum(x * x for x in group["lengths"])
                        and padding["padding_ratio"] == 0.0
                        and padding["padded"] is False,
                        f"L3 {cell_id}: non-padded padding block {padding}",
                    )

    # Exercise the CLI on one KGE artifact.
    sample = artifacts[("pair", "padded")]
    out_path = os.path.join(tmpdir, "cli_kge.ledger.json")
    rc = ledger_mod.main([
        "--side", "kge",
        "--cell-json", sample["cell_path"],
        "--plan-json", sample["plan_path"],
        "--descriptor-json", sample["descriptor_path"],
        "--evidence-root", evidence_root,
        "--git-commit", "testsha",
        "--out", out_path,
        "--strict",
    ])
    check(rc == 0, f"L1 CLI kge rc={rc}")
    with open(out_path, "r", encoding="utf-8") as fh:
        cli_ledger = json.load(fh)
    check(
        not ledger_mod.verify_ledger(cli_ledger, side="kge"),
        "L1 CLI kge ledger failed verification",
    )
    return artifacts


def make_legacy_cell(module_key, module_type, strategy, group_specs):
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
            "input_h2d_ms": None,
            "cold_ms": 10.0,
            "steady_median_ms": 1.0,
            "steady_min_ms": 0.9,
            "host_submit_ms_median": None,
            "sync_wait_ms_median": None,
            "d2h_ms": None,
            "validation_ms": None,
            "max_abs_err": 5e-7,
            "validation_ok": 1,
            "ge_nodes": ge_nodes,
        })
    return {
        "cell_id": f"{module_key}__direct__{strategy}__r01",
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


def make_npz_index(strategy, group_specs):
    entries = []
    for gidx, (_N, ids, lengths, _ge_nodes) in enumerate(group_specs):
        for j, (iid, length) in enumerate(zip(ids, lengths)):
            entries.append({
                "strategy": strategy,
                "group_id": gidx,
                "batch_id": gidx,
                "instance_id": int(iid),
                "length": int(length),
                "file": (
                    f"{strategy}__group{gidx:03d}__instance{int(iid):03d}"
                    f"__L{int(length)}.npz"
                ),
                "max_abs_err": 5e-7,
                "validation_ok": 1,
            })
    return entries


def test_l4_legacy(artifacts, tmpdir):
    evidence_root = os.path.join(tmpdir, "evidence")
    adapter_path = str(SCRIPTS / "ge_openfold_adapter.py")
    padded_specs = [
        (59, [1, 2, 3, 4, 5, 6], FIXTURE_LENGTHS, 9)
    ]
    grouped_specs = [
        (32, [5, 6], [32, 32], 9),
        (48, [3, 4], [48, 48], 9),
        (59, [1, 2], [59, 59], 9),
    ]
    legacy_ledgers = {}
    for strategy, specs in (
        ("padded_batch", padded_specs),
        ("grouped_by_length", grouped_specs),
    ):
        cell = make_legacy_cell("pair", "PairTransition", strategy, specs)
        cell_path = dump_json(
            os.path.join(
                evidence_root, "json", f"{cell['cell_id']}.json"
            ),
            cell,
        )
        npz_entries = make_npz_index(strategy, specs)
        npz_path = dump_json(
            os.path.join(
                evidence_root, "npz", "pair", "direct", strategy,
                "index.json",
            ),
            npz_entries,
        )
        ledger = ledger_mod.build_legacy_ledger(
            cell=cell,
            npz_index=npz_entries,
            adapter_py_path=adapter_path,
            evidence_root=evidence_root,
            git_commit="testsha",
            environment={"python": "test"},
        )
        ledger_path = os.path.join(
            evidence_root, "ledgers", f"{cell['cell_id']}.ledger.json"
        )
        ledger_mod.write_ledger(ledger_path, ledger)
        with open(ledger_path, "r", encoding="utf-8") as fh:
            reloaded = json.load(fh)
        errors = ledger_mod.verify_ledger(reloaded, side="legacy")
        check(not errors, f"L4 legacy {strategy}: verify errors {errors}")
        check(
            reloaded["ledger_source"] == "observational_legacy_ge"
            and reloaded["path"] == "ge_direct_baseline"
            and reloaded["progressive_plan_verified"] == 0
            and reloaded["plan_identity"] is None
            and reloaded["lowering_map"] is None,
            f"L4 legacy {strategy}: identity fields mismatch",
        )
        check(
            reloaded["modules"][0]["derived_from_template_header"] is True
            and reloaded["modules"][0]["primitive_count_per_instance"] == 4
            and reloaded["modules"][0]["instance_count"] == 6,
            f"L4 legacy {strategy}: module summary mismatch",
        )
        symbols = {ref.get("symbol") for ref in reloaded["source_refs"]}
        check(
            {"legacy_groups", "run_group", "build_graph", "main"} <= symbols,
            f"L4 legacy {strategy}: source_refs symbols {symbols}",
        )
        check(
            len(reloaded["execution_groups"]) == len(specs),
            f"L4 legacy {strategy}: execution group count mismatch",
        )
        check(
            sum(
                len(group["npz_keys"])
                for group in reloaded["execution_groups"]
            ) == 6,
            f"L4 legacy {strategy}: npz_keys mismatch",
        )
        if strategy == "padded_batch":
            padding = reloaded["execution_groups"][0]["padding"]
            check(
                padding["padding_elements"] == EXPECTED_PADDING
                and padding["valid_elements"] == VALID_PADDING
                and abs(
                    padding["padding_ratio"]
                    - EXPECTED_PADDING / TOTAL_PADDED_SPACE
                ) < 1e-9,
                f"L4 legacy padded padding mismatch: {padding}",
            )
            summary = ledger_mod.summarize_ledger(reloaded)
            check(
                summary["modules"] == 1
                and summary["execution_groups"] == 1
                and summary["members"] == 6
                and summary["padding_elements"] == EXPECTED_PADDING
                and summary["graph_nodes"] == 9,
                f"L4 summarize mismatch: {summary}",
            )
        else:
            for group in reloaded["execution_groups"]:
                check(
                    group["padding"]["padding_elements"] == 0,
                    f"L4 legacy grouped padding != 0: {group['padding']}",
                )
        legacy_ledgers[strategy] = {
            "cell": cell,
            "cell_path": cell_path,
            "npz_path": npz_path,
            "ledger": reloaded,
            "ledger_path": ledger_path,
        }
    # CLI legacy.
    sample = legacy_ledgers["padded_batch"]
    out_path = os.path.join(tmpdir, "cli_legacy.ledger.json")
    rc = ledger_mod.main([
        "--side", "legacy",
        "--cell-json", sample["cell_path"],
        "--npz-index", sample["npz_path"],
        "--adapter-py", adapter_path,
        "--evidence-root", evidence_root,
        "--git-commit", "testsha",
        "--out", out_path,
        "--strict",
    ])
    check(rc == 0, f"L4 CLI legacy rc={rc}")
    return legacy_ledgers


def assert_rejected(ledger, side, code, label):
    errors = ledger_mod.verify_ledger(ledger, side=side)
    check(
        any(error.startswith(code) for error in errors),
        f"L5 {label}: expected {code} error, got {errors}",
    )


def test_l5_negative(artifacts, legacy_ledgers):
    kge_padded = artifacts[("pair", "padded")]["ledger"]
    kge_grouped = artifacts[("pair", "grouped")]["ledger"]
    legacy_padded = legacy_ledgers["padded_batch"]["ledger"]
    legacy_grouped = legacy_ledgers["grouped_by_length"]["ledger"]

    # LG1 source/path mismatch.
    tampered = copy.deepcopy(kge_padded)
    tampered["path"] = "ge_direct_baseline"
    assert_rejected(tampered, "kge", "LG1", "source/path mismatch")

    # LG2 verified=0 / progressive_plan_verified=0.
    tampered = copy.deepcopy(kge_padded)
    tampered["plan_identity"]["verified"] = 0
    assert_rejected(tampered, "kge", "LG2", "verified=0")
    tampered = copy.deepcopy(kge_padded)
    tampered["progressive_plan_verified"] = 0
    assert_rejected(tampered, "kge", "LG2", "progressively_unverified")

    # LG2 fingerprint mismatch.
    tampered = copy.deepcopy(kge_padded)
    tampered["plan_identity"]["content_fingerprint"] = "0000000000000000000"
    assert_rejected(tampered, "kge", "LG2", "fingerprint wrong")
    tampered = copy.deepcopy(kge_padded)
    tampered["plan_identity"]["planner"]["content_fingerprint"] = "12345"
    assert_rejected(tampered, "kge", "LG2", "planner fingerprint wrong")
    tampered = copy.deepcopy(kge_padded)
    tampered["plan_identity"]["descriptor_content_fingerprint"] = "54321"
    assert_rejected(tampered, "kge", "LG2", "descriptor fingerprint wrong")

    # LG3 instance overlap.
    tampered = copy.deepcopy(kge_grouped)
    tampered["execution_groups"][1]["instance_ids"][0] = (
        tampered["execution_groups"][0]["instance_ids"][0]
    )
    assert_rejected(tampered, "kge", "LG3", "instance overlap")

    # LG3 missing semantic layer coverage.
    tampered = copy.deepcopy(kge_padded)
    tampered["execution_groups"][0]["semantic_group_ids"][0] = None
    assert_rejected(tampered, "kge", "LG3", "missing semantic layer")

    # LG4 missing lowering_map layer.
    tampered = copy.deepcopy(kge_padded)
    tampered["lowering_map"] = [
        item for item in tampered["lowering_map"]
        if not (item["batch_id"] == 0 and item["layer"] == 1)
    ]
    assert_rejected(tampered, "kge", "LG4", "missing lowering layer")

    # LG4 primitive_ids count mismatch.
    tampered = copy.deepcopy(kge_padded)
    tampered["lowering_map"][0]["primitive_ids"] = []
    assert_rejected(tampered, "kge", "LG4", "empty primitive_ids")

    # LG5 padded N mismatch and workload valid sum mismatch.
    tampered = copy.deepcopy(kge_padded)
    tampered["execution_groups"][0]["N"] = 58
    assert_rejected(tampered, "kge", "LG5", "padded N wrong")
    tampered = copy.deepcopy(legacy_padded)
    tampered["execution_groups"][0]["padding"]["padding_elements"] = 0
    assert_rejected(tampered, "legacy", "LG5", "padding elements wrong")

    # LG6 legacy forged plan_identity / verified / source refs.
    tampered = copy.deepcopy(legacy_padded)
    tampered["plan_identity"] = {
        "verified": 1,
        "content_fingerprint": "forged",
    }
    assert_rejected(tampered, "legacy", "LG6", "legacy forged plan_identity")
    tampered = copy.deepcopy(legacy_padded)
    tampered["progressive_plan_verified"] = 1
    assert_rejected(tampered, "legacy", "LG6", "legacy verified=1")
    tampered = copy.deepcopy(legacy_padded)
    tampered["source_refs"] = [{
        "what": "grouping",
        "file": "scripts/ge_openfold_adapter.py",
        "lines": "9999-10000",
        "symbol": "legacy_groups",
    }]
    assert_rejected(tampered, "legacy", "LG6", "bad source lines")
    tampered = copy.deepcopy(legacy_padded)
    tampered["source_refs"] = []
    assert_rejected(tampered, "legacy", "LG6", "empty source_refs")

    # LG7 pairwise multiset comparison ignores group order.
    matched = ledger_mod.compare_execution_group_multiset(
        legacy_grouped, kge_grouped
    )
    check(
        matched["ok"] is True and matched["structure_mismatch"] is False
        and matched["ignored_order"] is True,
        f"L5 LG7 grouped multiset mismatch: {matched}",
    )
    matched_padded = ledger_mod.compare_execution_group_multiset(
        legacy_padded, kge_padded
    )
    check(
        matched_padded["ok"] is True
        and matched_padded["structure_mismatch"] is False,
        f"L5 LG7 padded multiset mismatch: {matched_padded}",
    )
    tampered = copy.deepcopy(legacy_grouped)
    tampered["execution_groups"][0]["instance_ids"] = [1, 2]
    mismatched = ledger_mod.compare_execution_group_multiset(
        tampered, kge_grouped
    )
    check(
        mismatched["ok"] is False
        and mismatched["structure_mismatch"] is True
        and any(e.startswith("LG7") for e in mismatched["errors"]),
        f"L5 LG7 mismatch not detected: {mismatched}",
    )


def ensure_planner(path, tmpdir):
    if os.path.isfile(path):
        return path
    compiled = os.path.join(tmpdir, "openfold_kge_planner_cli")
    cmd = [
        "g++", "-std=c++17", "-O2",
        "-Icpp/kge/core", "-Icpp/adapters", "-Icpp/adapters/ai4s",
        "cpp/adapters/ai4s/openfold_kge_planner_cli.cpp",
        "-o", compiled,
    ]
    proc = subprocess.run(
        cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to compile planner rc={proc.returncode}: "
            f"{proc.stderr[-1000:]}"
        )
    return compiled


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--planner", default="/tmp/openfold_kge_planner_cli"
    )
    args = parser.parse_args(argv)
    tmpdir = tempfile.mkdtemp(prefix="of-ge-orch-ledger-test-")
    try:
        planner = ensure_planner(args.planner, tmpdir)
        artifacts = test_l1_l3(planner, tmpdir)
        legacy_ledgers = test_l4_legacy(artifacts, tmpdir)
        test_l5_negative(artifacts, legacy_ledgers)
        print(
            "PASS of_ge_orch_ledger: modules=4 strategies=3 kge_ledgers=12 "
            "lg1_lg5_ok=1 groups_counts_ok=1 padding_7268_ok=1 "
            "legacy_ledgers=2 lg1_lg5_lg6_ok=1 negatives=lg1_lg2_lg3_lg4_"
            "lg5_lg6_lg7_ok=1 cli_kge=1 cli_legacy=1"
        )
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"FAIL of_ge_orch_ledger: {exc}", file=sys.stderr)
        sys.exit(1)
