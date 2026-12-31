#!/usr/bin/env python3
"""Host-only G1-G3 tests for the KGE+GE lowered OpenFold adapter (T3)."""
import argparse
import ast
import collections
import copy
import json
import os
import pathlib
import re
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
BN_CASES = [
    (1, 59), (2, 59), (6, 59), (1, 8), (2, 8), (1, 1), (3, 32), (2, 48)
]
G1_LEGACY_BN = {(1, 59), (2, 59), (6, 59)}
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

PERMUTE_SEMANTIC = {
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


def _node_attr(node, key):
    try:
        if node.has_attr(key):
            return node.get_attr(key)
    except Exception:  # noqa: BLE001
        return None
    return None


def _node_input_pairs(node):
    pairs = []
    for idx in range(node.get_inputs_size()):
        try:
            src, port = node.get_in_data_nodes_and_port_indexes(idx)
        except Exception:  # noqa: BLE001
            continue
        if src is None:
            continue
        pairs.append((src, int(port)))
    return pairs


def _nonconst_input_pairs(node):
    return [
        (src, port) for src, port in _node_input_pairs(node)
        if _node_type(src) != "Const"
    ]


def _normalize_attr_list(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value.strip())
        except Exception:  # noqa: BLE001
            pass
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple)):
        try:
            return [int(x) for x in value]
        except (TypeError, ValueError) as exc:
            raise AssertionError(f"invalid integer list attr {value!r}") from exc
    if isinstance(value, str):
        cleaned = value.strip().strip("[]")
        if not cleaned:
            return []
        try:
            return [int(x.strip()) for x in cleaned.split(",") if x.strip()]
        except ValueError as exc:
            raise AssertionError(f"invalid integer list attr {value!r}") from exc
    raise AssertionError(f"invalid attr value {value!r}")


def _normalize_softmax_axes(value, rank):
    if value is None:
        return -1
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value.strip())
        except Exception:  # noqa: BLE001
            pass
    if isinstance(value, int):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = [int(x) for x in value]
    elif isinstance(value, str):
        values = _normalize_attr_list(value)
    else:
        raise AssertionError(f"invalid Softmax axes attr {value!r}")
    if not values:
        return -1
    if len(values) != 1:
        raise AssertionError(f"invalid Softmax axes attr {value!r}")
    axis = values[0]
    if axis == -1:
        return -1
    if rank > 0 and axis == rank - 1:
        return -1
    raise AssertionError(
        f"Softmax axes {value!r} is not the last axis (rank={rank})"
    )


def _creation_index(node):
    match = re.search(r"_(\d+)$", getattr(node, "name", "") or "")
    return int(match.group(1)) if match else 10 ** 9


def _attr_is_false(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in ("", "0", "false")
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return not bool(value)


def _const_shape_from_node(node):
    """Read the int target-shape Const input of a Reshape/BroadcastTo node."""
    shapes = []
    for src, _port in _node_input_pairs(node):
        if _node_type(src) != "Const":
            continue
        value = _node_attr(src, "value")
        if value is None:
            continue
        data = value.get_data() if hasattr(value, "get_data") else value
        if hasattr(data, "tolist"):
            data = data.tolist()
        if isinstance(data, (list, tuple)):
            try:
                shapes.append([int(x) for x in data])
            except (TypeError, ValueError):
                continue
        elif isinstance(data, int):
            shapes.append([int(data)])
    if len(shapes) != 1:
        return None
    return shapes[0]


def audit_lowered_graph_edges(module_key, batch, graph, input_names, output_names, stats):
    """Match descriptor ge[] sub-ops to real GE nodes, edges, ports and attrs."""
    data_nodes = [n for n in graph.get_all_nodes() if _node_type(n) == "Data"]
    if all(_node_attr(n, "index") is not None for n in data_nodes):
        data_nodes = sorted(data_nodes, key=lambda n: int(_node_attr(n, "index")))
    desc_inputs = batch["graph_inputs"]
    check(len(data_nodes) == len(desc_inputs),
          f"{module_key}: Data node count {len(data_nodes)} != desc {len(desc_inputs)}")
    check([n.name for n in data_nodes] ==
          [spec["name"] for spec in desc_inputs] == input_names,
          f"{module_key}: graph Data names/order mismatch descriptor graph_inputs")
    tensor_nodes = {}
    for node, spec in zip(data_nodes, desc_inputs):
        check(node.get_outputs_size() >= 1,
              f"{module_key}: Data {node.name} has no output")
        shape = list(node.get_output_desc(0).get_shape())
        check(shape == [int(x) for x in spec["shape"]],
              f"{module_key}: Data {node.name} shape {shape} != {spec['shape']}")
        tensor_nodes[node.name] = (node, 0)

    actual_nodes = [
        n for n in graph.get_all_nodes()
        if _node_type(n) not in ("Data", "Const", "NetOutput")
    ]
    actual_nodes.sort(key=lambda n: (_creation_index(n), n.name))
    expected = []
    for op in batch["ops"]:
        for sub in op.get("ge", []):
            expected.append((op, sub))
    check(len(actual_nodes) == len(expected),
          f"{module_key}: GE compute/view node count {len(actual_nodes)} != "
          f"descriptor subops {len(expected)}")
    actual_types = [_node_type(n) for n in actual_nodes]
    expected_types = [sub["op"] for _op, sub in expected]
    check(actual_types == expected_types,
          f"{module_key}: GE node type sequence mismatch\n"
          f"  graph={actual_types}\n  desc ={expected_types}")

    used = set()
    semantic_permutes = PERMUTE_SEMANTIC[module_key]
    for op, sub in expected:
        role = op["role"]
        sub_op = sub["op"]
        expected_inputs = []
        for name in sub.get("inputs", []):
            check(name in tensor_nodes,
                  f"{module_key}/{role}: descriptor input {name!r} not mapped")
            expected_inputs.append(tensor_nodes[name])
        candidates = []
        for idx, node in enumerate(actual_nodes):
            if idx in used or _node_type(node) != sub_op:
                continue
            pairs = _nonconst_input_pairs(node)
            if len(pairs) != len(expected_inputs):
                continue
            matched = True
            for (src, port), (exp_node, exp_port) in zip(pairs, expected_inputs):
                if (_node_type(src) != _node_type(exp_node) or
                        src.name != exp_node.name or port != exp_port):
                    matched = False
                    break
            if matched:
                candidates.append((idx, node, pairs))
        if not candidates:
            detail = []
            for idx, node in enumerate(actual_nodes):
                if idx in used or _node_type(node) != sub_op:
                    continue
                pairs = _nonconst_input_pairs(node)
                detail.append([
                    (_node_type(s), s.name, p) for s, p in pairs
                ])
            expected_names = [
                (_node_type(n), n.name, p) for n, p in expected_inputs
            ]
            raise AssertionError(
                f"{module_key}/{role} {sub_op}: no matching GE node with inputs "
                f"{expected_names}; candidates={detail[:4]}"
            )
        _idx, node, pairs = candidates[0]
        used.add(_idx)
        stats["subops"] += 1
        stats["edges"] += len(pairs)

        if sub_op == "Permute":
            expected_order = _normalize_attr_list(
                (sub.get("attrs") or {}).get("order")
            )
            actual_order = _normalize_attr_list(_node_attr(node, "order"))
            check(role in semantic_permutes,
                  f"{module_key}/{role}: unexpected Permute role")
            check(expected_order == semantic_permutes[role],
                  f"{module_key}/{role}: descriptor order {expected_order} != "
                  f"semantic {semantic_permutes[role]}")
            check(actual_order == expected_order,
                  f"{module_key}/{role}: GE Permute order {actual_order} != "
                  f"descriptor {expected_order}")
            stats["permutes"] += 1
        elif sub_op == "SoftmaxV2":
            rank = len(op.get("shape", []))
            expected_axes = _normalize_softmax_axes(
                (sub.get("attrs") or {}).get("axes", [-1]), rank
            )
            actual_raw = None
            for key in ("axes", "axis"):
                value = _node_attr(node, key)
                if value is not None:
                    actual_raw = value
                    break
            actual_axes = _normalize_softmax_axes(actual_raw, rank)
            check(expected_axes == -1 and actual_axes == -1,
                  f"{module_key}/{role}: Softmax axes descriptor="
                  f"{expected_axes} actual={actual_axes}")
            stats["softmax"] += 1
        elif sub_op in ("MatMulV2", "BatchMatMulV2"):
            attrs = sub.get("attrs") or {}
            for flag in TRANSPOSE_FLAG_KEYS:
                check(not attrs.get(flag, False),
                      f"{module_key}/{role}: descriptor {sub_op} has {flag}")
                actual_flag = _node_attr(node, flag)
                check(_attr_is_false(actual_flag),
                      f"{module_key}/{role}: GE {sub_op} has {flag}={actual_flag!r}")
            stats["matmul"] += 1
        elif sub_op in ("Reshape", "BroadcastTo"):
            raw_expected = (sub.get("attrs") or {}).get("shape")
            check(isinstance(raw_expected, list) and raw_expected,
                  f"{module_key}/{role}: {sub_op} descriptor missing shape")
            expected_shape = [int(x) for x in raw_expected]
            actual_shape = _const_shape_from_node(node)
            if actual_shape is None:
                stats["const_shape_unreadable"] += 1
            else:
                check(actual_shape == expected_shape,
                      f"{module_key}/{role}: GE {sub_op} Const target shape "
                      f"{actual_shape} != descriptor {expected_shape}")
                stats["const_shapes"] += 1

        outputs = sub.get("outputs", [])
        check(len(outputs) == 1,
              f"{module_key}/{role}: expected one subop output, got {outputs!r}")
        check(node.get_outputs_size() >= 1,
              f"{module_key}/{role}: GE node {node.name} has no output")
        out_name = outputs[0]
        check(out_name not in tensor_nodes,
              f"{module_key}/{role}: duplicate tensor name {out_name}")
        tensor_nodes[out_name] = (node, 0)
        if sub is op["ge"][-1] and out_name == op["output"]:
            desc_shape = list(node.get_output_desc(0).get_shape())
            if desc_shape:
                check(desc_shape == [int(x) for x in op["shape"]],
                      f"{module_key}/{role}: output shape {desc_shape} != "
                      f"{op['shape']}")
                stats["node_output_shapes"] += 1

    check(len(used) == len(actual_nodes),
          f"{module_key}: {len(actual_nodes) - len(used)} GE nodes unmatched")
    for op in batch["ops"]:
        check(op["output"] in tensor_nodes,
              f"{module_key}/{op['role']}: op output {op['output']} not mapped")

    # Mask graph inputs must actually be consumed by a compute/view node.
    for spec in desc_inputs:
        if (spec["role"] in ("mask", "mask_bias") or
                spec["name"] in ("mask_c", "mask_ch", "mask_bias")):
            mask_node, _port = tensor_nodes[spec["name"]]
            consumers = [
                n for n in actual_nodes
                for src, _p in _nonconst_input_pairs(n)
                if _node_type(src) == _node_type(mask_node) and
                src.name == mask_node.name
            ]
            check(consumers,
                  f"{module_key}: mask input {spec['name']} is not consumed")
            stats["mask_consumed"] += 1

    net_nodes = [n for n in graph.get_all_nodes() if _node_type(n) == "NetOutput"]
    check(len(net_nodes) == 1, f"{module_key}: expected 1 NetOutput, got {len(net_nodes)}")
    net = net_nodes[0]
    net_inputs = _nonconst_input_pairs(net)
    desc_outputs = batch["graph_outputs"]
    check([spec["name"] for spec in desc_outputs] == output_names,
          f"{module_key}: output names {output_names} != descriptor")
    check(len(net_inputs) == len(desc_outputs),
          f"{module_key}: NetOutput arity {len(net_inputs)} != {len(desc_outputs)}")
    for (src, port), spec in zip(net_inputs, desc_outputs):
        mapped_node, mapped_port = tensor_nodes[spec["name"]]
        check(_node_type(src) == _node_type(mapped_node) and
              src.name == mapped_node.name and port == mapped_port,
              f"{module_key}: NetOutput consumes {_node_type(src)}:{src.name}:{port} "
              f"expected {_node_type(mapped_node)}:{mapped_node.name}:{mapped_port} "
              f"({spec['name']})")
        stats["net_outputs"] += 1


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
    graph_stats = {
        "subops": 0, "edges": 0, "permutes": 0, "softmax": 0,
        "matmul": 0, "mask_consumed": 0, "net_outputs": 0,
        "node_output_shapes": 0, "const_shapes": 0,
        "const_shape_unreadable": 0,
    }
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
            audit_lowered_graph_edges(
                key, batch, graph, input_names, output_names, graph_stats
            )

            is_g1_legacy_case = (batch_size, n_len) in G1_LEGACY_BN
            if legacy_error is None and is_g1_legacy_case:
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
            elif legacy_error is not None and is_g1_legacy_case:
                lowered_non_view = non_view_counts(counts)
                expected = collections.Counter(FALLBACK_NON_VIEW[key])
                check(lowered_non_view == expected,
                      f"{key}: fallback non-view mismatch {dict(lowered_non_view)}")
                print(f"G1_SELF_CONSISTENCY {key} B={batch_size} N={n_len} ok=1")
            else:
                print(
                    f"G1_EXTRA {key} B={batch_size} N={n_len} "
                    "edge_attr_audit=1 legacy_multiset_compare=skipped_out_of_required_bn"
                )

    attn_inputs, attn_outputs = g2_evidence["attention"]
    check(graph_stats["const_shapes"] > 0,
          "no Reshape/BroadcastTo Const target shapes were readable")
    check(graph_stats["const_shape_unreadable"] == 0,
          f"{graph_stats['const_shape_unreadable']} Reshape/BroadcastTo Const "
          "target shapes were unreadable")
    shape_api = (
        "available" if graph_stats["node_output_shapes"] else "unavailable"
    )
    print(
        f"PASS G2 graph_io: attention_inputs={attn_inputs} "
        f"attention_outputs={attn_outputs} all_modules_inputs_outputs=1"
    )
    print(
        "PASS graph_detail: "
        f"descriptors={len(MODULES) * len(BN_CASES)} "
        f"subops={graph_stats['subops']} edges={graph_stats['edges']} "
        f"permutes={graph_stats['permutes']} softmax={graph_stats['softmax']} "
        f"matmul={graph_stats['matmul']} masks={graph_stats['mask_consumed']} "
        f"net_outputs={graph_stats['net_outputs']} "
        f"node_output_shapes_checked={graph_stats['node_output_shapes']} "
        f"node_output_shape_api={shape_api} "
        f"const_shapes={graph_stats['const_shapes']} "
        f"const_shape_unreadable={graph_stats['const_shape_unreadable']}"
    )
    return (
        legacy_g1_checked,
        graph_stats["const_shapes"],
        graph_stats["const_shape_unreadable"],
    )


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


def test_build_entry_validation(planner, tmpdir, adapter):
    _plan, _desc, batch = _generate_bn_plan(
        planner, tmpdir, "PairTransition", {"c_z": 16, "c_hidden": 32}, 1, 59
    )

    duplicate = copy.deepcopy(batch)
    duplicate["graph_outputs"].append(
        copy.deepcopy(duplicate["graph_outputs"][0])
    )
    try:
        adapter.build_lowered_graph(duplicate)
        raise AssertionError("build_lowered_graph accepted duplicate graph outputs")
    except lowering.LoweringShapeError as exc:
        check("duplicate graph output" in str(exc), str(exc))

    bad_shape = copy.deepcopy(batch)
    bad_shape["graph_outputs"][0]["shape"][-1] += 1
    try:
        adapter.build_lowered_graph(bad_shape)
        raise AssertionError("build_lowered_graph accepted output shape mismatch")
    except lowering.LoweringShapeError as exc:
        check("shape" in str(exc), str(exc))

    undefined = copy.deepcopy(batch)
    undefined["graph_outputs"][0]["name"] = "undefined_graph_output"
    try:
        adapter.build_lowered_graph(undefined)
        raise AssertionError("build_lowered_graph accepted undefined graph output")
    except lowering.LoweringShapeError as exc:
        check("not defined" in str(exc), str(exc))

    n48_path = os.path.join(tmpdir, "build_entry_pair_n48_grouped.json")
    lowering.run_planner(
        planner, "PairTransition", [48, 48], strategy="grouped",
        dump_plan_json=n48_path, module_params={"c_z": 16, "c_hidden": 32},
    )
    n48_desc = lowering.lower_openfold_scenario(
        lowering.load_scenario_plan(n48_path)
    )
    n48_batch = n48_desc["batches"][0]
    adapter.build_lowered_graph(n48_batch)  # unmutated descriptor accepted
    n48_mutated = copy.deepcopy(n48_batch)
    flatten = [
        sub for op in n48_mutated["ops"] for sub in op["ge"]
        if sub["op"] == "Reshape"
        and (sub.get("attrs") or {}).get("validation_semantic")
        == "linear_flatten"
    ]
    check(flatten and flatten[0]["attrs"]["shape"] == [4608, 16],
          f"N=48 flatten shape mismatch: "
          f"{flatten[0]['attrs']['shape'] if flatten else None}")
    flatten[0]["attrs"]["shape"] = [16, 4608]
    try:
        adapter.build_lowered_graph(n48_mutated)
        raise AssertionError(
            "build_lowered_graph accepted swapped N=48 linear flatten target"
        )
    except lowering.LoweringShapeError as exc:
        check("linear flatten" in str(exc), str(exc))

    print(
        "PASS build_entry_validation: duplicate_output=1 bad_output_shape=1 "
        "undefined_output=1 linear_flatten_swap=1"
    )


def test_feed_mapping(planner, tmpdir, adapter):
    import numpy as np

    prepared = {}
    for key, template, params in MODULES:
        for lengths, strategy in (([8, 4], "padded"), ([5, 5], "grouped")):
            plan_path = os.path.join(tmpdir, f"feed_{key}_{strategy}.json")
            lowering.run_planner(
                planner, template, lengths, strategy=strategy,
                dump_plan_json=plan_path, module_params=params,
            )
            plan = lowering.load_scenario_plan(plan_path)
            desc = lowering.lower_openfold_scenario(plan)
            check(len(desc["batches"]) == 1,
                  f"{key}/{strategy}: expected 1 feed batch")
            batch = desc["batches"][0]
            check(batch["padded"] == (strategy == "padded"),
                  f"{key}/{strategy}: padded flag mismatch")
            b_dim = batch["B"]
            n_dim = batch["N"]
            z_spec = next(
                gi for gi in batch["graph_inputs"] if gi["name"] == "z"
            )
            c_dim = int(z_spec["shape"][-1])
            zs = [
                np.full((length, length, c_dim), 10.0 + idx, dtype=np.float32)
                for idx, length in enumerate(lengths)
            ]
            mapping = adapter.PARAM_MAP[key]
            param_values = {}
            markers = {}
            marker = 100.0
            for gi in batch["graph_inputs"]:
                name = gi["name"]
                if name in ("z", "mask_c", "mask_ch", "mask_bias"):
                    continue
                check(name in mapping,
                      f"{key}/{strategy}: descriptor input {name!r} not mapped")
                shape = tuple(int(x) for x in gi["shape"])
                param_values[mapping[name]] = np.full(
                    shape, marker, dtype=np.float32
                )
                markers[name] = marker
                marker += 1.0
            feeds = adapter._feed_for_batch(
                batch, param_values, zs, lengths, key
            )
            check(len(feeds) == len(batch["graph_inputs"]),
                  f"{key}/{strategy}: feed count mismatch")
            mask = np.zeros((b_dim, n_dim, n_dim), dtype=np.float32)
            for j, iid in enumerate(batch["instance_ids"]):
                li = batch["lengths"][j]
                mask[j, :li, :li] = 1.0
            total_feeds = 0
            total_masks = 0
            for arr, spec in zip(feeds, batch["graph_inputs"]):
                name = spec["name"]
                shape = tuple(int(x) for x in spec["shape"])
                check(tuple(arr.shape) == shape,
                      f"{key}/{strategy}: {name} feed shape "
                      f"{tuple(arr.shape)} != {shape}")
                check(arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"],
                      f"{key}/{strategy}: {name} feed dtype/contiguity mismatch")
                if name == "z":
                    if batch["padded"]:
                        expected = np.zeros(
                            (b_dim, n_dim, n_dim, c_dim), dtype=np.float32
                        )
                        for j, iid in enumerate(batch["instance_ids"]):
                            li = batch["lengths"][j]
                            expected[j, :li, :li, :] = zs[int(iid) - 1]
                    else:
                        expected = np.stack(
                            [zs[int(iid) - 1] for iid in batch["instance_ids"]],
                            axis=0,
                        )
                    check(np.array_equal(arr, expected.astype(np.float32)),
                          f"{key}/{strategy}: z feed mismatch")
                elif name in ("mask_c", "mask_ch"):
                    expected = np.ascontiguousarray(
                        np.broadcast_to(mask[..., None], shape),
                        dtype=np.float32,
                    )
                    check(np.array_equal(arr, expected),
                          f"{key}/{strategy}: {name} mask value mismatch")
                    total_masks += 1
                elif name == "mask_bias":
                    if key == "attention":
                        expected = (1e9 * (mask - 1.0)).reshape(
                            b_dim, n_dim, 1, 1, n_dim
                        ).astype(np.float32)
                    else:
                        expected = np.repeat(
                            (1e9 * (mask - 1.0)).reshape(
                                b_dim * n_dim, 1, n_dim
                            ),
                            n_dim,
                            axis=1,
                        ).astype(np.float32)
                    check(np.array_equal(arr, expected),
                          f"{key}/{strategy}: mask_bias value mismatch")
                    total_masks += 1
                else:
                    expected = np.full(
                        shape, markers[name], dtype=np.float32
                    )
                    check(np.array_equal(arr, expected),
                          f"{key}/{strategy}: parameter feed {name} mismatch")
                total_feeds += 1
            print(
                f"FEED {key} strategy={strategy} B={b_dim} N={n_dim} "
                f"feeds={total_feeds} masks={total_masks} ok=1"
            )
            if not prepared:
                prepared = {
                    "key": key, "lengths": lengths, "batch": batch,
                    "params": param_values, "zs": zs,
                }

    key = prepared["key"]
    batch = prepared["batch"]
    params = prepared["params"]
    zs = prepared["zs"]
    lengths = prepared["lengths"]

    unmapped = copy.deepcopy(batch)
    unmapped["graph_inputs"].append({
        "name": "bogus_input", "role": "weight", "shape": [1],
        "dtype": "float32",
    })
    try:
        adapter._feed_for_batch(unmapped, params, zs, lengths, key)
        raise AssertionError("_feed_for_batch accepted an unmapped input")
    except RuntimeError as exc:
        check("unmapped" in str(exc), str(exc))

    mapped_name = next(
        gi["name"] for gi in batch["graph_inputs"]
        if gi["name"] not in ("z", "mask_c", "mask_ch", "mask_bias")
    )
    mapped_key = adapter.PARAM_MAP[key][mapped_name]
    wrong_params = dict(params)
    wrong_params[mapped_key] = np.zeros((1,), dtype=np.float32)
    try:
        adapter._feed_for_batch(batch, wrong_params, zs, lengths, key)
        raise AssertionError("_feed_for_batch accepted a wrong param shape")
    except RuntimeError as exc:
        check("feed shape" in str(exc), str(exc))

    missing_params = {
        name: value for name, value in params.items() if name != mapped_key
    }
    try:
        adapter._feed_for_batch(batch, missing_params, zs, lengths, key)
        raise AssertionError("_feed_for_batch accepted a missing parameter")
    except RuntimeError as exc:
        check("missing reference parameter" in str(exc), str(exc))

    print(
        "PASS feed_mapping: modules=4 padded_batches=4 grouped_batches=4 "
        "mask_formulas=1 param_map_swaps=0 negatives=3"
    )


def test_npz_artifacts(tmpdir):
    import numpy as np
    import openfold_npz_artifacts as artifacts

    out_dir = os.path.join(tmpdir, "npz_artifacts")
    length, c_dim = 4, 3
    reference = np.arange(length * length * c_dim, dtype=np.float32).reshape(
        length, length, c_dim
    ) / 10.0
    output_a = reference + np.float32(0.01)
    output_b = reference - np.float32(0.02)
    entry_a = artifacts.save_instance_npz(
        out_dir, "padded_batch", 0, 0, 0, 1, length,
        output_a, reference, validation_ok=1,
    )
    entry_b = artifacts.save_instance_npz(
        out_dir, "padded_batch", 0, 0, 1, 2, length,
        output_b, reference, validation_ok=1,
    )
    check(entry_a["file"] ==
          "padded_batch__group000__instance001__L4.npz", entry_a["file"])
    check(entry_b["file"] ==
          "padded_batch__group000__instance002__L4.npz", entry_b["file"])
    index_path = artifacts.write_index(out_dir, [entry_a, entry_b])
    check(os.path.isfile(index_path), "index.json missing")
    index = artifacts.load_index(out_dir)
    check(isinstance(index, list) and len(index) == 2,
          f"index entries {index}")
    for entry in index:
        for key in artifacts.INDEX_KEYS:
            check(key in entry, f"index entry missing {key}")

    data = np.load(os.path.join(out_dir, entry_a["file"]))
    for key in artifacts.NPZ_KEYS:
        check(key in data.files, f"npz missing key {key}")
    check(data["output"].dtype == np.float32 and
          data["output"].shape == (length, length, c_dim),
          "npz output dtype/shape mismatch")
    check(data["reference"].dtype == np.float32 and
          data["reference"].shape == (length, length, c_dim),
          "npz reference dtype/shape mismatch")
    check(data["abs_err"].dtype == np.float32 and
          np.allclose(data["abs_err"], np.abs(output_a - reference)),
          "npz abs_err mismatch")
    check(data["max_abs_err"].dtype == np.float32 and
          data["max_abs_err"].shape == (),
          "npz max_abs_err scalar dtype/shape mismatch")
    check(abs(float(data["max_abs_err"]) -
              float(np.abs(output_a - reference).max())) < 1e-6,
          "npz max_abs_err value mismatch")
    for key in ("instance_id", "length", "batch_index"):
        check(data[key].dtype == np.int64 and data[key].shape == (),
              f"npz {key} scalar int64 mismatch")
    check(int(data["instance_id"]) == 1 and int(data["length"]) == length and
          int(data["batch_index"]) == 0, "npz scalar values mismatch")
    check(data["strategy"].shape == () and
          str(data["strategy"]) == "padded_batch",
          f"npz strategy 0-d string mismatch: {data['strategy']!r}")
    data.close()

    # Re-saving the same instance must overwrite it and rewrite index.json.
    updated = reference + np.float32(0.03)
    entry_a2 = artifacts.save_instance_npz(
        out_dir, "padded_batch", 0, 0, 0, 1, length,
        updated, reference, validation_ok=1,
    )
    artifacts.write_index(out_dir, [entry_a2])
    index2 = artifacts.load_index(out_dir)
    check(len(index2) == 1 and index2[0]["file"] == entry_a["file"],
          f"index rewrite mismatch {index2}")
    data2 = np.load(os.path.join(out_dir, entry_a["file"]))
    check(np.allclose(data2["output"], updated),
          "overwritten npz content mismatch")
    data2.close()
    print(
        "PASS npz_artifacts: keys=8 dtype_shape=1 naming=1 index=1 "
        "overwrite=1"
    )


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
            "validation_ok", "timing_scope", "progressive_plan_verified",
        ):
            check(key in doc, f"{name}: missing top-level key {key}")
        check(doc["backend"] == "ge" and doc["path"] == "kge_ge_lowered",
              f"{name}: path/backend mismatch")
        check(doc["kge_bound"] == 1 and doc["manual_baseline"] == 0,
              f"{name}: kge_bound/manual_baseline mismatch")
        check(doc["progressive_plan_verified"] == 1,
              f"{name}: progressive_plan_verified mismatch")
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
        (["--module", "attention", "--plan-json", "", "--build-only",
          "--planner", planner], "--plan-json requires a non-empty path"),
        (["--module", "attention", "--plan-json", "   ", "--build-only",
          "--planner", planner], "--plan-json requires a non-empty path"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--warmup", "-1", "--build-only", "--planner", planner],
         "--warmup"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--iters", "0", "--build-only", "--planner", planner], "--iters"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--build-only", "--planner",
          os.path.join(tmpdir, "no_such_planner")],
         "openfold_kge_planner_cli.cpp"),
        (["--module", "attention", "--lengths", "59", "--auto",
          "--out-npz", os.path.join(tmpdir, "bad_artifacts.npz"),
          "--build-only", "--planner", planner], "must not end with .npz"),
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

    rc, stdout, stderr = _run_adapter(["--help"])
    check(rc == 0, f"scenario --help rc={rc} stderr={stderr[-300:]}")
    check("--out-npz" in stdout and "DIRECTORY" in stdout,
          "scenario --help missing --out-npz DIRECTORY contract")

    build_npz = os.path.join(tmpdir, "build_only_artifacts")
    rc, stdout, stderr = _run_adapter([
        "--module", "pair", "--lengths", "59",
        "--manual-strategy", "individual", "--build-only",
        "--planner", planner, "--out-npz", build_npz,
    ])
    check(rc == 0, f"build-only out-npz run rc={rc} stderr={stderr[-300:]}")
    build_doc = json.loads(stdout)
    check(build_doc["build_only"] == 1 and build_doc["validation_ok"] == 0,
          "build-only out-npz contract mismatch")
    check(not os.path.exists(build_npz),
          "build-only must not write npz artifacts")
    print(
        "PASS adapter_modes: auto=1 manual=2 plan_json=1 argparse_errors=10 "
        "default_planner_exit2=1 no_device_exit1_no_fake=1 "
        "build_only_no_artifacts=1 out_npz_help=1"
    )


def test_legacy_cli_args(tmpdir):
    import concurrent.futures

    scripts = {
        "pair": SCRIPTS / "ge_openfold_adapter.py",
        "attention": SCRIPTS / "ge_openfold_attention_adapter.py",
        "evo": SCRIPTS / "ge_openfold_evoformer_small_adapter.py",
    }
    missing_fixture = os.path.join(tmpdir, "legacy_missing_fixture.bin")
    jobs = []
    for name, script in scripts.items():
        jobs.append((
            f"help_{name}", [str(script), "--help"], 0, None, None,
        ))
        for flag, value in (("--warmup", "-1"), ("--iters", "0"),
                            ("--iters", "-1")):
            jobs.append((
                f"{name}_{flag}_{value}",
                [str(script), "--fixture", missing_fixture, flag, value],
                2, flag, None,
            ))
        jobs.append((
            f"{name}_out_npz_suffix",
            [str(script), "--fixture", missing_fixture,
             "--out-npz", os.path.join(tmpdir, f"{name}.npz")],
            2, "must not end with .npz", None,
        ))
        jobs.append((
            f"{name}_warmup0_allowed",
            [str(script), "--fixture", missing_fixture, "--warmup", "0",
             "--iters", "2"],
            1, None, None,
        ))

    def run_job(job):
        name, cmd, expected_rc, fragment, _unused = job
        proc = subprocess.run(
            [sys.executable] + cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        return name, expected_rc, fragment, proc.returncode, proc.stdout, proc.stderr, cmd[0]

    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as pool:
        results = list(pool.map(run_job, jobs))
    for name, expected_rc, fragment, rc, stdout, stderr, _script in results:
        if name.startswith("help_"):
            check(rc == 0, f"{name}: --help rc={rc} stderr={stderr[-300:]}")
            for flag in ("--manual-strategy", "--warmup", "--iters", "--out-json",
                         "--out-npz"):
                check(flag in stdout, f"{name}: --help missing {flag}")
            check("DIRECTORY" in stdout,
                  f"{name}: --help missing --out-npz DIRECTORY text")
            check("--auto" not in stdout and "--planner" not in stdout,
                  f"{name}: legacy --help still exposes --auto/--planner")
            check("{individual,grouped_by_length,padded_batch}" in stdout,
                  f"{name}: --help manual-strategy choices mismatch")
        elif fragment is not None:
            check(rc == expected_rc,
                  f"{name}: expected rc={expected_rc}, got {rc}, stderr={stderr[-300:]}")
            check(fragment in stderr,
                  f"{name}: stderr missing {fragment!r}: {stderr[-300:]}")
        else:
            # --warmup 0 is accepted; with a missing fixture it fails later (rc=1)
            # rather than at argparse validation (rc=2).
            check(rc == 1,
                  f"{name}: expected rc=1 after argparse accepts warmup 0, "
                  f"got {rc}, stderr={stderr[-300:]}")
            check("error: argument" not in stderr,
                  f"{name}: argparse rejected warmup 0: {stderr[-300:]}")
    print("PASS legacy_cli_args: help=3 negatives=12 warmup_zero_accepted=3")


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
        legacy_checked, const_shapes, const_unreadable = test_g1_g2(
            planner, tmpdir, adapter
        )
        test_g3_independence()
        test_build_entry_validation(planner, tmpdir, adapter)
        test_feed_mapping(planner, tmpdir, adapter)
        test_npz_artifacts(tmpdir)
        test_adapter_modes(planner, tmpdir, adapter)
        test_legacy_cli_args(tmpdir)
        print(
            f"PASS openfold ge build: modules=4 bn_pairs={len(BN_CASES)} "
            f"lowered_graphs={len(MODULES) * len(BN_CASES)} "
            f"legacy_g1_checked={int(legacy_checked)} g2_inputs_outputs=1 "
            f"graph_detail=1 const_shapes={const_shapes} "
            f"const_shape_unreadable={const_unreadable} "
            "build_entry_validation=1 "
            "feed_mapping=1 npz_artifacts=1 "
            "g3_no_session=1 adapter_modes=1 "
            "legacy_cli_args=1 independence=1"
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
