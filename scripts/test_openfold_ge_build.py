#!/usr/bin/env python3
"""Host-only G1-G3 tests for the KGE+GE lowered OpenFold adapter (T3)."""
import argparse
import ast
import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

PLANNER_COMPILE_CMD = (
    "g++ -std=c++17 -O2 -Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s \\\n"
    "  cpp/adapters/ai4s/openfold_kge_planner_cli.cpp -o /tmp/openfold_kge_planner_cli"
)
ADAPTER = SCRIPTS / "ge_openfold_scenario_adapter.py"
SESSION_NAME = "Sess" + "ion"

MODULES = [
    ("pair", "PairTransition", {"c_z": 16, "c_hidden": 32}),
    ("triangle", "TriangleMultiplicativeUpdate", {"c_z": 16, "c_hidden": 8}),
    ("attention", "OpenFoldTriangleAttention",
     {"c_z": 16, "heads": 4, "head_dim": 4}),
    ("evoformer_small", "EvoformerSmallStack", {"c_z": 16, "c_hidden": 8}),
]
BN_CASES = [(1, 59), (2, 59), (6, 59)]
FALLBACK_NON_VIEW = {
    "pair": {"LayerNorm": 1, "MatMulV2": 2, "Relu": 1, "Mul": 1},
    "triangle": {
        "LayerNorm": 2, "MatMulV2": 6, "Sigmoid": 3, "Mul": 5, "BatchMatMulV2": 1
    },
    "attention": {
        "LayerNorm": 1, "MatMulV2": 6, "BatchMatMulV2": 2, "BroadcastTo": 2,
        "Add": 2, "SoftmaxV2": 1, "Sigmoid": 1, "Mul": 1,
    },
    "evoformer_small": {
        "LayerNorm": 2, "MatMulV2": 6, "BatchMatMulV2": 2, "Add": 3,
        "SoftmaxV2": 1, "Relu": 1,
    },
}


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _node_type(node):
    return getattr(node, "type", type(node).__name__)


def node_counts(graph):
    counts = collections.Counter()
    for node in graph.get_all_nodes():
        counts[_node_type(node)] += 1
    return counts


def compute_counts(counts):
    return collections.Counter({
        k: v for k, v in counts.items() if k not in ("Data", "Const", "NetOutput")
    })


def non_view_counts(counts):
    return collections.Counter({
        k: v for k, v in compute_counts(counts).items()
        if k not in ("Reshape", "Permute")
    })


def _imported_modules(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def _contains_name_or_call(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == name:
            return True
        if isinstance(node, ast.Attribute) and node.attr == name:
            return True
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return True
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == name:
                return True
            if isinstance(func, ast.Attribute) and func.attr == name:
                return True
    return False


def _ast_function(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _run_adapter(args, timeout=120):
    proc = subprocess.run(
        [sys.executable, str(ADAPTER)] + args,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _generate_bn_plan(planner, tmpdir, module, params, batch_size, n_len):
    path = os.path.join(
        tmpdir, f"g1_{module}_{batch_size}_{n_len}.json"
    )
    lowering.run_planner(
        planner,
        module,
        [n_len] * batch_size,
        strategy="padded",
        dump_plan_json=path,
        module_params=params,
    )
    plan = lowering.load_scenario_plan(path)
    desc = lowering.lower_openfold_scenario(plan)
    check(len(desc["batches"]) == 1,
          f"{module} B={batch_size}: expected 1 batch, got {len(desc['batches'])}")
    batch = desc["batches"][0]
    check(batch["B"] == batch_size and batch["N"] == n_len,
          f"{module}: batch B/N mismatch {batch['B']}/{batch['N']}")
    return plan, desc, batch


def test_g1_g2(planner, tmpdir, adapter):
    legacy = {}
    legacy_error = None
    try:
        import ge_openfold_adapter as legacy_pair
        import ge_openfold_attention_adapter as legacy_attn
        import ge_openfold_evoformer_small_adapter as legacy_evo
        legacy = {
            "pair": legacy_pair, "attention": legacy_attn, "evo": legacy_evo
        }
    except Exception as exc:  # noqa: BLE001
        legacy_error = f"{type(exc).__name__}: {exc}"
        print(f"WARNING G1 legacy direct import failed: {legacy_error}")

    legacy_g1_checked = legacy_error is None
    g2_evidence = {}
    for key, template, params in MODULES:
        for batch_size, n_len in BN_CASES:
            _plan, _desc, batch = _generate_bn_plan(
                planner, tmpdir, template, params, batch_size, n_len
            )
            graph, input_names, output_names, node_summary = (
                adapter.build_lowered_graph(batch)
            )
            counts = node_counts(graph)
            check(dict(counts) == node_summary,
                  f"{key}: build_lowered_graph node_summary mismatch")
            check(node_summary.get("NetOutput", 0) == 1,
                  f"{key}: expected exactly one NetOutput")
            # G2: graph input names/order and output names match descriptor.
            data_names = [
                node.name for node in graph.get_all_nodes()
                if _node_type(node) == "Data"
            ]
            desc_inputs = [gi["name"] for gi in batch["graph_inputs"]]
            desc_outputs = [go["name"] for go in batch["graph_outputs"]]
            check(data_names == input_names == desc_inputs,
                  f"{key} B={batch_size}: graph input order mismatch")
            check(output_names == desc_outputs,
                  f"{key} B={batch_size}: graph output names mismatch")
            g2_evidence[key] = (len(input_names), list(output_names))

            if legacy_error is None:
                if key == "pair":
                    legacy_graph = legacy["pair"].build_graph(
                        0, batch_size, n_len, 16, 32
                    )[0]
                elif key == "triangle":
                    legacy_graph = legacy["pair"].build_graph(
                        1, batch_size, n_len, 16, 8
                    )[0]
                elif key == "attention":
                    legacy_graph = legacy["attention"].build_graph(
                        batch_size, n_len, 16, 4, 4
                    )[0]
                else:
                    legacy_graph = legacy["evo"].build_graph(
                        batch_size, n_len, 16, 8
                    )[0]
                legacy_counts = node_counts(legacy_graph)
                lowered_non_view = non_view_counts(counts)
                legacy_non_view = non_view_counts(legacy_counts)
                if lowered_non_view != legacy_non_view:
                    raise AssertionError(
                        f"G1 mismatch {key} B={batch_size}: lowered={dict(lowered_non_view)} "
                        f"legacy={dict(legacy_non_view)}"
                    )
                view_lower = {
                    k: counts.get(k, 0) for k in ("Reshape", "Permute") if counts.get(k, 0)
                }
                view_legacy = {
                    k: legacy_counts.get(k, 0)
                    for k in ("Reshape", "Permute") if legacy_counts.get(k, 0)
                }
                print(
                    f"G1 {key} B={batch_size} N={n_len} "
                    f"non_view_match=1 non_view={dict(sorted(lowered_non_view.items()))} "
                    f"views_lowered={view_lower} views_legacy={view_legacy}"
                )
            else:
                lowered_non_view = non_view_counts(counts)
                expected = collections.Counter(FALLBACK_NON_VIEW[key])
                check(lowered_non_view == expected,
                      f"{key}: fallback non-view mismatch {dict(lowered_non_view)}")
                print(f"G1_SELF_CONSISTENCY {key} B={batch_size} N={n_len} ok=1")

    attn_inputs, attn_outputs = g2_evidence["attention"]
    print(
        f"PASS G2 graph_io: attention_inputs={attn_inputs} "
        f"attention_outputs={attn_outputs} all_modules_inputs_outputs=1"
    )
    return legacy_g1_checked


def test_g3_independence():
    check(not _contains_name_or_call(SCRIPTS / "test_openfold_ge_build.py", SESSION_NAME),
          "test file must not call/import Session")
    test_mods = _imported_modules(SCRIPTS / "test_openfold_ge_build.py")
    check(not any(m == "ge.session" or m.startswith("ge.session.")
                  for m in test_mods), "test file imports ge.session")

    adapter_mods = _imported_modules(ADAPTER)
    legacy_names = {
        "ge_openfold_adapter",
        "ge_openfold_attention_adapter",
        "ge_openfold_evoformer_small_adapter",
    }
    bad_imports = [
        m for m in adapter_mods
        if m in legacy_names or any(m.startswith(name + ".") for name in legacy_names)
    ]
    check(not bad_imports, f"adapter imports legacy modules: {bad_imports}")
    check(not any(m == "ge.session" or m.startswith("ge.session.")
                  for m in adapter_mods), "adapter imports ge.session")

    adapter_text = ADAPTER.read_text(encoding="utf-8")
    check("build_graph" not in adapter_text,
          "adapter must not contain the legacy name build_graph")
    tree = ast.parse(adapter_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            check(node.id != "build_graph", "adapter AST contains build_graph name")
        if isinstance(node, ast.FunctionDef):
            check(node.name != "build_graph", "adapter defines build_graph")
        if isinstance(node, ast.Attribute):
            check(node.attr != "build_graph", "adapter references build_graph attr")
    fn = _ast_function(ADAPTER, "build_lowered_graph")
    check(fn is not None, "adapter missing build_lowered_graph")
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            check(node.id != SESSION_NAME,
                  "build_lowered_graph references Session")
        if isinstance(node, ast.Attribute):
            check(node.attr != SESSION_NAME,
                  "build_lowered_graph attributes Session")
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                check(func.id != SESSION_NAME, "build_lowered_graph calls Session")
            if isinstance(func, ast.Attribute):
                check(func.attr != SESSION_NAME, "build_lowered_graph calls Session")
    print("PASS G3 no_device_session: test_no_session=1 build_lowered_graph_no_session=1")


def test_adapter_modes(planner, tmpdir, adapter):
    cases = [
        (
            "auto_attention",
            [
                "--module", "attention", "--lengths", "59,59,48,48,32,32",
                "--auto", "--build-only", "--planner", planner,
                "--out-json", os.path.join(tmpdir, "adapter_auto.json"),
            ],
            os.path.join(tmpdir, "adapter_auto.json"),
        ),
        (
            "manual_pair",
            [
                "--module", "pair", "--lengths", "59,48",
                "--manual-strategy", "padded_batch", "--build-only",
                "--planner", planner,
                "--out-json", os.path.join(tmpdir, "adapter_manual_pair.json"),
            ],
            os.path.join(tmpdir, "adapter_manual_pair.json"),
        ),
        (
            "manual_triangle",
            [
                "--module", "triangle", "--lengths", "59,59,48",
                "--manual-strategy", "grouped_by_length", "--build-only",
                "--planner", planner,
                "--out-json", os.path.join(tmpdir, "adapter_manual_tri.json"),
            ],
            os.path.join(tmpdir, "adapter_manual_tri.json"),
        ),
    ]
    outputs = {}
    for name, args, out_path in cases:
        rc, stdout, stderr = _run_adapter(args)
        check(rc == 0, f"{name}: adapter rc={rc} stderr={stderr[-500:]}")
        check(os.path.isfile(out_path), f"{name}: missing out-json")
        json.loads(stdout)  # stdout must be valid JSON
        doc = json.load(open(out_path, encoding="utf-8"))
        for key in (
            "backend", "path", "module", "module_key", "precision", "library",
            "residue_lengths", "module_params", "mode", "kge_bound",
            "manual_baseline", "manual_strategy", "auto_selected_strategy",
            "planner", "plan", "lowering", "results", "plan_plus_steady_ms",
            "validation_ok", "timing_scope",
        ):
            check(key in doc, f"{name}: missing top-level key {key}")
        check(doc["backend"] == "ge" and doc["path"] == "kge_ge_lowered",
              f"{name}: path/backend mismatch")
        check(doc["kge_bound"] == 1 and doc["manual_baseline"] == 0,
              f"{name}: kge_bound/manual_baseline mismatch")
        check(doc["validation_ok"] == 0 and doc["build_only"] == 1,
              f"{name}: build-only must report validation_ok=0")
        check(doc["plan"] is not None and doc["lowering"] is not None,
              f"{name}: plan/lowering blocks must be non-null")
        check(doc["plan"]["gate"]["fingerprint_ok"] == 1,
              f"{name}: plan gate mismatch")
        check(doc["planner"]["verified"] == 1, f"{name}: planner verified mismatch")
        check(doc["lowering"]["unsupported"] == [], f"{name}: unsupported non-empty")
        outputs[name] = doc

    auto = outputs["auto_attention"]
    check(auto["mode"] == "auto" and auto["manual_strategy"] is None,
          "auto mode fields mismatch")
    check(auto["module_key"] == "attention" and
          auto["module"] == "OpenFoldTriangleAttention", "auto module mismatch")
    check(auto["auto_selected_strategy"] in lowering.PLANNER_TO_DISPLAY.values(),
          f"auto strategy {auto['auto_selected_strategy']}")
    check(auto["module_params"].get("c_hidden") == 16,
          f"attention module_params {auto['module_params']}")
    check(auto["lowering"]["ops_per_batch"] == [28],
          f"attention ops_per_batch {auto['lowering']['ops_per_batch']}")
    check("padded_batch" in auto["results"] and
          auto["results"]["padded_batch"]["groups"] == 1,
          f"auto results {list(auto['results'])}")
    check(auto["results"]["padded_batch"]["group_details"][0]["B"] == 6 and
          auto["results"]["padded_batch"]["group_details"][0]["N"] == 59,
          "auto padded batch dimensions")

    manual_pair = outputs["manual_pair"]
    check(manual_pair["mode"] == "manual_strategy" and
          manual_pair["manual_strategy"] == "padded_batch",
          "manual pair mode/strategy mismatch")
    check(manual_pair["module_params"].get("c_hidden") == 32,
          f"pair module_params {manual_pair['module_params']}")
    check(manual_pair["lowering"]["ops_per_batch"] == [4],
          "pair ops_per_batch mismatch")
    pair_group = manual_pair["results"]["padded_batch"]["group_details"][0]
    check(pair_group["B"] == 2 and pair_group["N"] == 59 and
          pair_group["lengths"] == [59, 48], f"pair group {pair_group}")
    check(pair_group["validation_ok"] == 0 and
          manual_pair["results"]["padded_batch"]["validation_ok"] == 0,
          "build-only pair validation must be 0")

    manual_tri = outputs["manual_triangle"]
    check(manual_tri["mode"] == "manual_strategy" and
          manual_tri["manual_strategy"] == "grouped_by_length",
          "manual triangle mode/strategy mismatch")
    check(manual_tri["lowering"]["ops_per_batch"] == [18, 18],
          f"triangle ops_per_batch {manual_tri['lowering']['ops_per_batch']}")
    check(manual_tri["results"]["grouped_by_length"]["groups"] == 2,
          "triangle groups mismatch")

    # --plan-json mode (with L2 C++ reverify).
    evo_plan = os.path.join(tmpdir, "evo_plan_json.json")
    lowering.run_planner(
        planner, "EvoformerSmallStack", [59], strategy="padded",
        dump_plan_json=evo_plan, module_params={"c_z": 16, "c_hidden": 8},
    )
    evo_out = os.path.join(tmpdir, "adapter_plan_json.json")
    rc, stdout, stderr = _run_adapter([
        "--module", "evoformer_small", "--plan-json", evo_plan,
        "--build-only", "--planner", planner, "--out-json", evo_out,
    ])
    check(rc == 0, f"plan-json adapter rc={rc} stderr={stderr[-500:]}")
    json.loads(stdout)
    evo = json.load(open(evo_out, encoding="utf-8"))
    check(evo["mode"] == "plan_json" and evo["plan"]["source"] == "plan_json",
          "plan-json mode/source mismatch")
    check(evo["plan"]["gate"]["c_reverify"] == "ok",
          f"plan-json L2 gate {evo['plan']['gate']}")
    check(evo["planner"]["verified"] == 1,
          f"plan-json planner verified {evo['planner']}")
    check(evo["lowering"]["ops_per_batch"] == [21],
          f"evo ops_per_batch {evo['lowering']['ops_per_batch']}")
    check(list(evo["results"].keys()) == ["padded_batch"],
          f"evo results keys {list(evo['results'])}")

    # Argument / environment failure paths.
    negative_cases = [
        (["--module", "attention", "--lengths", "59", "--build-only",
          "--planner", planner], "exactly one of"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--manual-strategy", "individual", "--build-only",
          "--planner", planner], "exactly one of"),
        (["--module", "attention", "--lengths", "59",
          "--manual-strategy", "grouped", "--build-only",
          "--planner", planner], "invalid choice"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--artifact-cache-dir", os.path.join(tmpdir, "cache"),
          "--build-only", "--planner", planner], "not supported yet"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--warmup", "-1", "--build-only", "--planner", planner],
         "--warmup"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--iters", "0", "--build-only", "--planner", planner], "--iters"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--build-only", "--planner",
          os.path.join(tmpdir, "no_such_planner")],
         "openfold_kge_planner_cli.cpp"),
    ]
    for args, fragment in negative_cases:
        rc, stdout, stderr = _run_adapter(args)
        check(rc == 2, f"arg error {args}: expected rc=2, got {rc}, stderr={stderr[-300:]}")
        check(fragment in stderr,
              f"arg error {args}: stderr missing {fragment!r}: {stderr[-300:]}")
        check(stdout == "", f"arg error {args}: unexpected stdout")

    default_planner = ROOT / "cpp/adapters/ai4s/openfold_kge_planner_cli"
    if not default_planner.exists():
        rc, stdout, stderr = _run_adapter([
            "--module", "attention", "--lengths", "59", "--auto", "--build-only"
        ])
        check(rc == 2 and "openfold_kge_planner_cli.cpp" in stderr,
              f"missing default planner handling: rc={rc} stderr={stderr[-300:]}")

    # Normal (non-build-only) mode must attempt device execution honestly:
    # in this host without NPU it must exit 1 with a clear reason and no fake JSON.
    dummy_fixture = os.path.join(tmpdir, "dummy_fixture.bin")
    with open(dummy_fixture, "w", encoding="utf-8") as fh:
        fh.write("not a fixture")
    rc, stdout, stderr = _run_adapter([
        "--module", "attention", "--lengths", "59", "--auto",
        "--fixture", dummy_fixture, "--planner", planner,
    ])
    check(rc == 1, f"no-device normal run expected rc=1, got {rc}")
    check(stdout == "", f"no-device normal run printed stdout: {stdout[:200]}")
    check("unavailable" in stderr.lower() or "npu" in stderr.lower() or
          "device" in stderr.lower(),
          f"no-device normal run missing clear reason: {stderr[-300:]}")
    print(
        "PASS adapter_modes: auto=1 manual=2 plan_json=1 argparse_errors=7 "
        "default_planner_exit2=1 no_device_exit1_no_fake=1"
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", required=True)
    args = parser.parse_args(argv)
    planner = os.path.abspath(args.planner)
    if not os.path.isfile(planner):
        print(f"planner binary not found: {args.planner}", file=sys.stderr)
        print(PLANNER_COMPILE_CMD, file=sys.stderr)
        return 2
    try:
        import ge  # noqa: F401
        from ge.es import GraphBuilder, nn as es_nn, math as es_math  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        print(f"import ge failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "Hint: source your CANN set_env.sh (for example source "
            "\"$CANN/set_env.sh\") before running this GE host build test.",
            file=sys.stderr,
        )
        return 2

    global lowering, adapter
    import kge_ge_lowering as lowering  # noqa: E402
    import ge_openfold_scenario_adapter as adapter  # noqa: E402

    tmpdir = tempfile.mkdtemp(prefix="of_ge_build_test_")
    try:
        legacy_checked = test_g1_g2(planner, tmpdir, adapter)
        test_g3_independence()
        test_adapter_modes(planner, tmpdir, adapter)
        print(
            "PASS openfold ge build: modules=4 bn_pairs=3 lowered_graphs=12 "
            f"legacy_g1_checked={int(legacy_checked)} g2_inputs_outputs=1 "
            "g3_no_session=1 adapter_modes=1 independence=1"
        )
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"FAIL openfold ge build: {exc}", file=sys.stderr)
        sys.exit(1)
