#!/usr/bin/env python3
"""GE backend adapter for a KGE-LANG MoE ExecutionPlan dump.

Consumes a relation-centric plan JSON (from `kge_moe_runner --dump-plan`) and
executes the planned groups through CANN GE ES GraphBuilder/Session.

The relation planner remains the source of truth: groups, experts and row
membership come from the plan. GE currently executes the MoE op chain in FP32
(MatMulV2/Swish/Mul), matching `scripts/ge_moe_baseline.py`; validation maps
rows back to the workload reference by token id.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch_npu  # noqa: F401
import acl
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn, math as es_math
from ge.graph import Graph, Tensor, DataType, Format, Placement
from ge.session import Session
from ge_host_tensor import host_tensor_fast
from kge_ge_lowering import lower_moe_plan, lower_moe_plan_streams, lower_moe_plan_tiled


def bf16_to_f32(path, shape=None):
    arr = np.fromfile(path, dtype=np.uint16)
    if shape is not None:
        arr = arr.reshape(shape)
    return torch.from_numpy(arr.astype(np.int16)).view(torch.bfloat16).float().numpy()


def host_tensor(arr, dtype=np.float32):
    return host_tensor_fast(arr, dtype)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload-dir", required=True)
    ap.add_argument("--plan-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--aclnn-output", default="")
    ap.add_argument("--artifact-cache-dir", default="")
    ap.add_argument("--tile-rows", type=int, default=0)
    args = ap.parse_args()

    wdir = args.workload_dir
    plan = json.load(open(args.plan_json))
    meta_path = os.path.join(wdir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    route = np.fromfile(os.path.join(wdir, "route.bin"), dtype=np.int32)
    total = int(route.size)
    K = int(meta.get("K", 1536))
    NE = int(meta.get("NE", 2240))
    inp = bf16_to_f32(os.path.join(wdir, "input.bin"), (total, K))
    groups = plan["groups"]
    assert len(groups) > 0

    # Map each token to its reference row (workload refs are packed per routed expert).
    refs_by_token = {}
    if args.tile_rows <= 0:
        for e in range(int(meta.get("E", 4))):
            ref_path = os.path.join(wdir, f"expert_{e}", "ref.bin")
            if os.path.exists(ref_path):
                idx = np.where(route == e)[0]
                ref = bf16_to_f32(ref_path, (int(idx.size), K))
                for j, tok in enumerate(idx):
                    refs_by_token[int(tok)] = ref[j]

    acl.init()
    acl.rt.set_device(0)
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    if args.tile_rows > 0:
        import sys, time as _time
        _t0 = _time.perf_counter()
        print("tiled:start", file=sys.stderr, flush=True)
        lowering = lower_moe_plan_tiled(plan, K, NE, args.tile_rows)
        E = int(meta.get("E", 4))
        weights = {}
        weights_host = {}
        for wb in lowering["weight_bindings"]:
            e = int(wb["expert"])
            ed = os.path.join(wdir, f"expert_{e}")
            weights[e] = (
                bf16_to_f32(os.path.join(ed, "gate.bin"), (K, NE)),
                bf16_to_f32(os.path.join(ed, "up.bin"), (K, NE)),
                bf16_to_f32(os.path.join(ed, "down.bin"), (NE, K)),
            )
        graphs, sessions = {}, {}
        print(f"tiled:weights_loaded {(_time.perf_counter()-_t0):.2f}s", file=sys.stderr, flush=True)
        graph_build_t0 = time.perf_counter()
        load_t0 = time.perf_counter()
        for eb in lowering["expert_batches"]:
            e = int(eb["expert"])
            b = GraphBuilder(f"kge_moe_ge_tiled_e{e}")
            input_tensors = {}
            lidx = 0
            for spec in lowering["graph_inputs"]:
                if int(spec["expert"]) != e:
                    continue
                input_tensors[spec["name"]] = b.create_input(
                    lidx, name=spec["name"], data_type=DataType.DT_FLOAT, shape=list(spec["shape"]))
                lidx += 1
            tx = input_tensors[f"x_tile_e{e}"]
            twg, twu, twd = input_tensors[f"wg_e{e}"], input_tensors[f"wu_e{e}"], input_tensors[f"wd_e{e}"]
            gate = es_nn.MatMulV2(tx, twg)
            up = es_nn.MatMulV2(tx, twu)
            act = es_math.Mul(es_nn.Swish(gate), up)
            y = es_nn.MatMulV2(act, twd)
            graphs[e] = b.build_and_reset([y])
            sess = Session({"ge.exec.deviceId": "0"})
            assert sess.add_graph(0, graphs[e]) == 0
            sessions[e] = sess
            wg, wu, wd = weights[e]
            weight_devs = {e: [host_tensor(wg), host_tensor(wu), host_tensor(wd)]}
        graph_build_ms = (time.perf_counter() - graph_build_t0) * 1e3
        print(f"tiled:graphs_built {_time.perf_counter()-_t0:.2f}s", file=sys.stderr, flush=True)
        weight_devs = {}
        for e in weights:
            wg, wu, wd = weights[e]
            weight_devs[e] = [host_tensor(wg), host_tensor(wu), host_tensor(wd)]
        load_ms = (time.perf_counter() - load_t0) * 1e3
        # token -> reference row rank within its routed expert
        ranks = np.zeros(total, dtype=np.int64)
        cnt = {e: 0 for e in range(E)}
        for tok in range(total):
            e = int(route[tok])
            ranks[tok] = cnt[e]
            cnt[e] += 1
        ref_maps = {}
        for e in range(E):
            rp = os.path.join(wdir, f"expert_{e}", "ref.bin")
            if os.path.exists(rp) and cnt[e] > 0:
                ref_maps[e] = np.memmap(rp, dtype=np.uint16, mode="r", shape=(cnt[e], K))
        stream = torch.npu.Stream()
        tile_rows = args.tile_rows
        def run_tiles(validate=False):
            valid = 0; total_rows = 0; maxerr = 0.0
            for tl in lowering["tiles"]:
                e = int(tl["expert"]); rows = int(tl["rows"])
                reads = np.asarray(tl["reads"], dtype=np.int64)
                x = inp[reads]
                if rows < tile_rows:
                    x = np.concatenate([x, np.zeros((tile_rows - rows, K), dtype=np.float32)], axis=0)
                dx = host_tensor(x)
                sess = sessions[e]
                out = sess.run_graph_with_stream_async(0, stream.npu_stream,
                                                       [dx] + weight_devs[e])
                stream.synchronize()
                ov = out[0]
                if hasattr(ov, "to_host"):
                    try:
                        ov = ov.to_host()
                    except Exception:
                        pass
                arr = np.asarray(ov.data if hasattr(ov, "data") else ov, dtype=np.float32).reshape(tile_rows, K)[:rows]
                if validate:
                    rm = ref_maps.get(e)
                    if rm is not None and rows > 0:
                        toks = np.asarray(tl["reads"], dtype=np.int64)
                        u = rm[ranks[toks]]
                        expm = torch.from_numpy(u.astype(np.int16)).view(torch.bfloat16).float().numpy()
                        em = np.abs(arr - expm)
                        maxerr = max(maxerr, float(em.max()))
                        total_rows += rows
                        valid += int((em <= args.tol).all(axis=1).sum())
            return valid, total_rows, maxerr
        run_tiles(False)
        print(f"tiled:warmup_done {_time.perf_counter()-_t0:.2f}s", file=sys.stderr, flush=True)
        hs, ss, es = [], [], []
        for it in range(args.iters):
            t0 = time.perf_counter()
            run_tiles(False)
            t1 = time.perf_counter()
            es.append((t1 - t0) * 1e3)
        print(f"tiled:timed {_time.perf_counter()-_t0:.2f}s", file=sys.stderr, flush=True)
        vv, vt, ve = run_tiles(True)
        print(f"tiled:validated {_time.perf_counter()-_t0:.2f}s", file=sys.stderr, flush=True)
        validation_total, validation_ok, max_err = vt, vv, ve
        ge_full = None
        diff_fields = {}
        result = {
            "backend": "ge", "backend_capability": "fp32_tiled_persistent_subgraphs",
            "backend_precision": "fp32", "precision": "fp32",
            "workload_dir": wdir, "plan_fingerprint": plan.get("schedule", {}).get("fingerprint"),
            "groups": len(groups), "rows": sum(int(g["rows"]) for g in groups),
            "iters": args.iters, "tiled": 1, "tile_rows": tile_rows,
            "lowering_version": lowering["version"],
        "progressive_plan_verified": int(plan.get("rewrite_verified", 0)),
            "lowering_expert_batches": lowering["num_expert_batches"],
            "lowering_reuse": lowering["reuse"],
            "graph_cache_key": None, "graph_cache_hit": 0,
            "graph_build_ms": graph_build_ms, "load_ms": load_ms,
            "host_submit_ms_median": 0.0, "sync_wait_ms_median": 0.0,
            "e2e_ms_median": float(np.median(es)) if es else 0.0,
            "validation_total": validation_total, "validation_ok": validation_ok,
            "max_abs_err": max_err,
            "valid": int(validation_total > 0 and validation_total == validation_ok),
            **diff_fields,
        }
        json.dump(result, open(args.out_json, "w"), indent=2)
        print(json.dumps(result, indent=2))
        GeApi.ge_finalize()
        return
    lowering = lower_moe_plan_streams(plan, K, NE)
    if lowering.get("stream_count", 1) > 1:
        # multi-stream lowering is partitioned per stream; execute streams sequentially here
        # only when explicitly requested via env, otherwise keep fused single-graph path
        pass
    key_basis = {
        "plan_fingerprint": plan.get("schedule", {}).get("fingerprint"),
        "K": K, "NE": NE, "total": total,
        "lowering_version": lowering["version"],
        "groups": [[int(g["expert"]), int(g["rows"])] for g in groups],
    }
    cache_key = hashlib.sha1(json.dumps(key_basis, sort_keys=True).encode()).hexdigest()
    air_path = os.path.join(args.artifact_cache_dir, cache_key + ".air") if args.artifact_cache_dir else ""
    graph = None
    graph_cache_hit = 0
    graph_build_t0 = time.perf_counter()
    if air_path and os.path.exists(air_path):
        try:
            graph = Graph("kge_moe_ge_backend")
            graph.load_from_air(air_path)
            graph_cache_hit = 1
        except Exception:
            graph = None

    # Lowering units: one unit for single-stream, per-stream units for multi-stream
    units = lowering["streams"] if int(lowering.get("stream_count", 1)) > 1 else [{"stream": 0, "lowering": lowering}]
    weights = {}
    for us in units:
        for wb in us["lowering"]["weight_bindings"]:
            expert = int(wb["expert"])
            if expert in weights:
                continue
            ed = os.path.join(wdir, f"expert_{expert}")
            weights[expert] = (
                bf16_to_f32(os.path.join(ed, "gate.bin"), (K, NE)),
                bf16_to_f32(os.path.join(ed, "up.bin"), (K, NE)),
                bf16_to_f32(os.path.join(ed, "down.bin"), (NE, K)),
            )
    graphs, sessions, dev_inputs_list, unit_lowerings = [], [], [], []
    graph_cache_hit = 0
    load_t0 = time.perf_counter()
    graph_build_t0 = time.perf_counter()
    for ui, us in enumerate(units):
        ul = us["lowering"]
        unit_lowerings.append(ul)
        bx = {}
        for eb in ul["expert_batches"]:
            expert = int(eb["expert"])
            parts = [inp[np.asarray(g["reads"], dtype=np.int64)] for g in eb["groups"]]
            bx[expert] = np.concatenate(parts, axis=0)
        uair = os.path.join(args.artifact_cache_dir, f"{cache_key}_s{us.get('stream', ui)}.air") if args.artifact_cache_dir else ""
        graph = None
        if uair and os.path.exists(uair):
            try:
                graph = Graph("kge_moe_ge_backend")
                graph.load_from_air(uair)
                graph_cache_hit = 1
            except Exception:
                graph = None
        if graph is None:
            b = GraphBuilder("kge_moe_ge_backend")
            input_tensors = {}
            for idx, spec in enumerate(ul["graph_inputs"]):
                input_tensors[spec["name"]] = b.create_input(
                    idx, name=spec["name"], data_type=DataType.DT_FLOAT, shape=list(spec["shape"]))
            refs = []
            for eb in ul["expert_batches"]:
                expert = eb["expert"]
                tx = input_tensors[eb["x_input"]]
                twg = input_tensors[f"wg_e{expert}"]
                twu = input_tensors[f"wu_e{expert}"]
                twd = input_tensors[f"wd_e{expert}"]
                gate = es_nn.MatMulV2(tx, twg)
                up = es_nn.MatMulV2(tx, twu)
                act = es_math.Mul(es_nn.Swish(gate), up)
                refs.append(es_nn.MatMulV2(act, twd))
            graph = b.build_and_reset(refs)
            if uair:
                os.makedirs(args.artifact_cache_dir, exist_ok=True)
                graph.save_to_air(uair)
        sess = Session({"ge.exec.deviceId": "0"})
        assert sess.add_graph(0, graph) == 0
        dev_inputs = []
        for spec in ul["graph_inputs"]:
            role = spec["role"]
            expert = int(spec["expert"])
            if role == "x":
                dev_inputs.append(host_tensor(bx[expert]))
            else:
                wg, wu, wd = weights[expert]
                dev_inputs.append(host_tensor({"wg": wg, "wu": wu, "wd": wd}[role]))
        graphs.append(graph)
        sessions.append(sess)
        dev_inputs_list.append(dev_inputs)
    load_ms = (time.perf_counter() - load_t0) * 1e3
    graph_build_ms = (time.perf_counter() - graph_build_t0) * 1e3

    nstreams = len(units)
    streams = [torch.npu.Stream() for _ in range(nstreams)]
    out_list = [None] * nstreams
    def launch_all():
        for ui in range(nstreams):
            out_list[ui] = sessions[ui].run_graph_with_stream_async(
                0, streams[ui].npu_stream, dev_inputs_list[ui])
    launch_all()
    for st in streams:
        st.synchronize()

    host_samples, sync_samples, e2e_samples = [], [], []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        launch_all()
        t1 = time.perf_counter()
        for st in streams:
            st.synchronize()
        t2 = time.perf_counter()
        host_samples.append((t1 - t0) * 1e3)
        sync_samples.append((t2 - t1) * 1e3)
        e2e_samples.append((t2 - t0) * 1e3)

    validation_total = 0
    validation_ok = 0
    max_err = 0.0
    ge_full = None
    if args.aclnn_output:
        ge_full = np.zeros((total, K), dtype=np.float32)
    group_rows = {}
    for ui, ul in enumerate(unit_lowerings):
        out_unit = out_list[ui]
        for oi, eb in enumerate(ul["expert_batches"]):
            ov = out_unit[oi]
            if hasattr(ov, "to_host"):
                try:
                    ov = ov.to_host()
                except Exception:
                    pass
            arr = np.asarray(ov.data if hasattr(ov, "data") else ov, dtype=np.float32)
            arr = arr.reshape(int(eb["total_rows"]), K)
            for lg in eb["groups"]:
                off = int(lg["row_offset"]); rows = int(lg["rows"])
                group_rows[int(lg["group"])] = (arr[off:off + rows], rows)
    for gi, g in enumerate(groups):
        arr, rows = group_rows[gi]
        if ge_full is not None:
            for local_row, tok in enumerate(g["reads"]):
                ge_full[int(tok)] = arr[local_row]
        for local_row, tok in enumerate(g["reads"]):
            expected = refs_by_token.get(int(tok))
            if expected is None:
                continue
            err = float(np.abs(arr[local_row] - expected).max())
            max_err = max(max_err, err)
            validation_total += 1
            if err <= args.tol:
                validation_ok += 1

    diff_fields = {}
    if args.aclnn_output:
        raw = np.fromfile(args.aclnn_output, dtype=np.uint16)
        assert raw.size == total * K, (raw.size, total * K)
        aclnn_full = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float().numpy().reshape(total, K)
        err = np.abs(ge_full - aclnn_full)
        diff_max = float(err.max())
        diff_bad = int((err > args.tol).any(axis=1).sum())
        diff_fields = {
            "aclnn_output": args.aclnn_output,
            "differential_total": total,
            "differential_ok": int(diff_bad == 0),
            "differential_max_abs_err": diff_max,
            "differential_bad_rows": diff_bad,
        }

    result = {
        "backend": "ge",
        "backend_capability": "fp32_matmulv2_swish_mul",
        "workload_dir": wdir,
        "plan_fingerprint": plan.get("schedule", {}).get("fingerprint"),
        "groups": len(groups),
        "lowering_version": lowering["version"],
        "lowering_weight_bindings": len(weights),
        "lowering_weight_inputs_deduplicated": True,
        "lowering_expert_batches": sum(len(ul["expert_batches"]) for ul in unit_lowerings),
        "lowering_group_batch_fusion": any(ul["reuse"].get("group_batch_fusion", False) for ul in unit_lowerings),
        "lowering_groups_fused_per_expert": {k: v for ul in unit_lowerings for k, v in ul["reuse"].get("groups_fused_per_expert", {}).items()},
        "lowering_schedule_fingerprint": (lowering.get("schedule") or {}).get("fingerprint"),
        "lowering_stream_count": int(lowering.get("stream_count", 1)),
        "lowering_nodes_per_stream": [len(ul["expert_batches"]) for ul in unit_lowerings],
        "execution_streams_used": nstreams,
        "lowering_slots": len((lowering.get("schedule") or {}).get("slots", [])),
        "lowering_workspace_slots": len((lowering.get("schedule") or {}).get("slots", [])),
        "lowering_reused_weight_groups": {k: v for ul in unit_lowerings for k, v in ul["reuse"].get("relation_groups_reusing_weight", {}).items()},
        "rows": sum(int(g["rows"]) for g in groups),
        "iters": args.iters,
        "graph_cache_key": cache_key,
        "graph_cache_hit": graph_cache_hit,
        "graph_build_ms": graph_build_ms,
        "load_ms": load_ms,
        "host_submit_ms_median": float(np.median(host_samples)),
        "sync_wait_ms_median": float(np.median(sync_samples)),
        "e2e_ms_median": float(np.median(e2e_samples)),
        "validation_total": validation_total,
        "validation_ok": validation_ok,
        "max_abs_err": max_err,
        "valid": int(validation_total > 0 and validation_total == validation_ok),
        **diff_fields,
    }
    json.dump(result, open(args.out_json, "w"), indent=2)
    print(json.dumps(result, indent=2))
    GeApi.ge_finalize()


if __name__ == "__main__":
    main()
