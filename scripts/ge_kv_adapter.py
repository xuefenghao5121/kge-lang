#!/usr/bin/env python3
"""Plan-driven GE adapter for KV relations (shared union / direct / inverse)."""
import argparse, hashlib, json, os, time
import numpy as np, torch, torch_npu, acl
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn, math as es_math
from ge.graph import Graph, Tensor, DataType, Format, Placement
from ge.session import Session
from ge_host_tensor import host_tensor_fast
from kge_ge_lowering import lower_kv_plan


def host_tensor(arr, dtype=np.float32):
    return host_tensor_fast(arr, dtype)

def to_host(t):
    if hasattr(t, "to_host"):
        try: t = t.to_host()
        except Exception: pass
    return np.asarray(t.data if hasattr(t, "data") else t, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="identical", choices=["identical", "disjoint"])
    ap.add_argument("--op", default="sum", choices=["sum", "max"])
    ap.add_argument("--relations", type=int, default=512)
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--kv-len", type=int, default=131072)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--backend-plan", default="")
    ap.add_argument("--kv-plan", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--artifact-cache-dir", default="")
    args = ap.parse_args()
    R, topk, kv_len, F = args.relations, args.topk, args.kv_len, args.width
    rng = np.random.default_rng(123)
    kv = rng.uniform(-1.0, 1.0, size=(kv_len, F)).astype(np.float32)
    if args.pattern == "identical":
        stride = max(1, min(8, kv_len // topk))
        idx_np = np.tile((np.arange(topk) * stride).astype(np.int32), (R, 1))
    else:
        idx_np = np.arange(R * topk, dtype=np.int32).reshape(R, topk)
    if args.kv_plan:
        plan = json.load(open(args.kv_plan))
        if int(plan.get("progressive_plan_verified", 0)) != 1:
            raise RuntimeError("KV plan missing verified progressive ScenarioPlan")
        rel_ids = {int(r["id"]): int(r["output_id"]) for r in plan["relations"]}
        groups = plan["groups"]
        op = plan["op"]
    else:
        plan = {}
        rel_ids = {i: i for i in range(R)}
        groups = [{"shared": False, "rows": 1, "read_rows": topk,
                   "kv_rows": idx_np[i].tolist(), "inverse": [],
                   "members": [{"relation_id": i, "length": topk, "inverse_offset": 0}]}
                  for i in range(R)]
        op = args.op
    # Explicit KGE->GE lowering: relation plan -> graph inputs/outputs/op groups.
    lowering = lower_kv_plan(plan if plan else None, args.pattern, R, topk, F, args.op)
    cache_key = hashlib.sha1(json.dumps({
        "lowering": lowering, "pattern": args.pattern, "op": args.op,
        "R": R, "topk": topk, "kv_len": kv_len, "F": F,
        "plan_fingerprint": plan.get("plan_fingerprint") if plan else None,
    }, sort_keys=True).encode()).hexdigest()
    cache_dir = args.artifact_cache_dir
    plan_cache_path = os.path.join(cache_dir, f"kv_plan_{cache_key}.json") if cache_dir else ""
    air_path = os.path.join(cache_dir, f"kv_graph_{cache_key}.air") if cache_dir else ""
    plan_cache_hit = 0
    lowered_plan_path = ""
    if plan_cache_path and os.path.exists(plan_cache_path):
        try:
            lowering = json.load(open(plan_cache_path))
            plan_cache_hit = 1
        except Exception:
            pass
    if cache_dir and not plan_cache_hit:
        os.makedirs(cache_dir, exist_ok=True)
        json.dump(lowering, open(plan_cache_path, "w"))
    lowered_plan_path = plan_cache_path
    any_shared = bool(lowering["any_shared"])
    if not plan:
        # fill direct indices for lowering metadata when using generated workload
        lowering["groups"][0]["indices"] = idx_np.tolist()
    acl.init(); acl.rt.set_device(0)
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    graph = None
    graph_cache_hit = 0
    graph_build_t0 = time.perf_counter()
    if air_path and os.path.exists(air_path):
        try:
            graph = Graph("kge_kv_ge_plan")
            graph.load_from_air(air_path)
            graph_cache_hit = 1
        except Exception:
            graph = None
    if graph is None:
        b = GraphBuilder("kge_kv_ge_plan")
        tkv = b.create_input(0, name="kv", data_type=DataType.DT_FLOAT, shape=[kv_len, F])
        inputs = [tkv]
        outs = []
        out_maps = []
        if not any_shared:
            # direct relations: one batched gather+reduce over the relation-order indices
            indices = np.stack([idx_np[i] for i in range(R)]).astype(np.int32) if not plan else np.stack([
                np.asarray(plan["relations"][i]["indices"], dtype=np.int32) for i in range(R)])
            tidx = b.create_input(1, name="idx", data_type=DataType.DT_INT32, shape=[R, topk])
            g = es_nn.Gather(tkv, tidx)
            axes = b.create_const_int32([1], [1])
            red = es_math.ReduceSum(g, axes) if op == "sum" else es_math.ReduceMax(g, axes)
            outs.append(red)
            out_maps.append(("direct", None))
            inputs.append(tidx)
        else:
            input_idx = 1
            for gi, g in enumerate(groups):
                rows = np.asarray(g["kv_rows"], dtype=np.int32)
                tw = b.create_input(input_idx, name=f"idx{gi}", data_type=DataType.DT_INT32,
                                    shape=[len(rows)])
                input_idx += 1
                inputs.append(tw)
                gathered = es_nn.Gather(tkv, tw)
                axes = b.create_const_int32([0], [1])
                red = es_math.ReduceSum(gathered, axes) if op == "sum" else es_math.ReduceMax(gathered, axes)
                # append shared result once; adapter maps members (identity/shared) to output ids
                outs.append(red)
                out_maps.append(("shared", (g, rows)))
        graph = b.build_and_reset(outs)
        if air_path:
            os.makedirs(cache_dir, exist_ok=True)
            graph.save_to_air(air_path)
    if not any_shared:
        indices = (np.stack([idx_np[i] for i in range(R)]).astype(np.int32) if not plan else np.stack([
            np.asarray(plan["relations"][i]["indices"], dtype=np.int32) for i in range(R)]))
        out_maps = [("direct", None)]
    else:
        out_maps = [("shared", (g, np.asarray(g["kv_rows"], dtype=np.int32))) for g in groups]
    graph_build_ms = (time.perf_counter() - graph_build_t0) * 1e3
    sess = Session({"ge.exec.deviceId": "0"})
    assert sess.add_graph(0, graph) == 0
    dev_inputs = [host_tensor(kv)]
    if not any_shared:
        dev_inputs.append(host_tensor(indices, np.int32))
    else:
        for g in groups:
            dev_inputs.append(host_tensor(np.asarray(g["kv_rows"], dtype=np.int32), np.int32))
    t0 = time.perf_counter()
    stream = torch.npu.Stream()
    out = sess.run_graph_with_stream_async(0, stream.npu_stream, dev_inputs)
    stream.synchronize()
    load_ms = (time.perf_counter() - t0) * 1e3
    hs, ss, es = [], [], []
    for _ in range(args.iters):
        s0 = time.perf_counter(); out = sess.run_graph_with_stream_async(0, stream.npu_stream, dev_inputs)
        s1 = time.perf_counter(); stream.synchronize(); s2 = time.perf_counter()
        hs.append((s1-s0)*1e3); ss.append((s2-s1)*1e3); es.append((s2-s0)*1e3)
    got = np.zeros((R, F), dtype=np.float32)
    if not any_shared:
        arr = to_host(out[0]).reshape(R, F)
        got = arr
    else:
        for oi, (kind, meta) in enumerate(out_maps):
            if kind != "shared": continue
            g, rows = meta
            vals = to_host(out[oi]).reshape(F)
            for m in g["members"]:
                rid = int(m["relation_id"]); oid = rel_ids.get(rid, rid)
                got[oid] = vals
    exp = np.zeros((R, F), dtype=np.float32)
    kv_cpu = torch.from_numpy(kv)
    for i in range(R):
        idx = plan["relations"][i]["indices"] if plan else idx_np[i]
        rows = kv_cpu.index_select(0, torch.tensor(idx, dtype=torch.int64))
        vals = rows.sum(0) if op == "sum" else rows.amax(0)
        oid = int(plan["relations"][i]["output_id"]) if plan else i
        exp[oid] = vals.numpy()
    err = np.abs(got - exp); maxerr = float(err.max()); ok = int((err <= 0.05).all(axis=1).sum())
    res = {"backend": "ge", "backend_capability": "fp32_plan_driven_gather_reduce",
           "lowering_version": lowering["version"],
           "lowering_single_graph": lowering["single_graph"],
           "lowering_graph_inputs": len(lowering["graph_inputs"]),
           "lowering_graph_outputs": len(lowering["graph_outputs"]),
           "lowering_reuse": lowering["reuse"],
           "kv_plan_cache_key": cache_key,
           "kv_plan_cache_hit": plan_cache_hit,
           "progressive_plan_verified": int(plan.get("progressive_plan_verified", 0)),
           "progressive_plan_fingerprint": plan.get("progressive_plan_fingerprint"),
           "kv_plan_artifact": lowered_plan_path,
           "kv_graph_cache_hit": graph_cache_hit,
           "kv_graph_build_ms": graph_build_ms,
           "pattern": args.pattern, "op": op, "plan_fingerprint": (plan.get("plan_fingerprint") if plan else None),
           "kge_plan_ms": (plan.get("plan_ms") if plan else None),
           "groups": len(groups), "relations": R, "topk": topk,
           "load_ms": load_ms, "host_submit_ms_median": float(np.median(hs)),
           "sync_wait_ms_median": float(np.median(ss)), "e2e_ms_median": float(np.median(es)),
           "validation_total": R, "validation_ok": ok, "max_abs_err": maxerr, "valid": int(ok == R)}
    if args.out_json: json.dump(res, open(args.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2)); GeApi.ge_finalize()


if __name__ == "__main__":
    main()
