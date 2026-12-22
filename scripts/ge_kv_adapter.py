#!/usr/bin/env python3
"""GE backend adapter for KV sparse gather/reduce relations.

Executes relation batches (pattern identical/disjoint, op sum/max) through CANN
GE ES GraphBuilder using Gather + ReduceSum/ReduceMax, and validates against a
CPU reference. Accepts --backend-plan JSON from kge_kv_runner for fingerprint
and capability/summary validation.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch_npu
import acl
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn, math as es_math
from ge.graph import Tensor, DataType, Format, Placement
from ge.session import Session


def host_tensor(arr, dtype=np.float32):
    a = np.ascontiguousarray(arr, dtype=dtype)
    dt = DataType.DT_INT32 if dtype == np.int32 else DataType.DT_FLOAT
    t = Tensor(data=a.reshape(-1).tolist(), data_type=dt, format=Format.FORMAT_ND,
               shape=list(a.shape), placement=Placement.PLACEMENT_HOST)
    return t.to_device()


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
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    R, topk, kv_len, F = args.relations, args.topk, args.kv_len, args.width
    rng = np.random.default_rng(123)
    kv = rng.uniform(-1.0, 1.0, size=(kv_len, F)).astype(np.float32)
    if args.pattern == "identical":
        stride = max(1, min(8, kv_len // topk))
        idx_np = np.tile((np.arange(topk) * stride).astype(np.int32), (R, 1))
    else:
        idx_np = np.arange(R * topk, dtype=np.int32).reshape(R, topk)
    plan = json.load(open(args.backend_plan)) if args.backend_plan else {}
    if plan and plan.get("backend") != "aclnn" and plan.get("backend") != "ge":
        raise RuntimeError("unexpected backend plan")

    acl.init(); acl.rt.set_device(0)
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    b = GraphBuilder("kge_kv_ge_backend")
    tkv = b.create_input(0, name="kv", data_type=DataType.DT_FLOAT, shape=[kv_len, F])
    tidx = b.create_input(1, name="idx", data_type=DataType.DT_INT32, shape=[R, topk])
    g = es_nn.Gather(tkv, tidx)
    axes = b.create_const_int32([1], [1])
    red = es_math.ReduceSum(g, axes) if args.op == "sum" else es_math.ReduceMax(g, axes)
    graph = b.build_and_reset([red])
    sess = Session({"ge.exec.deviceId": "0"})
    assert sess.add_graph(0, graph) == 0
    t0 = time.perf_counter()
    dev_kv = host_tensor(kv)
    dev_idx = host_tensor(idx_np, np.int32)
    load_ms = (time.perf_counter() - t0) * 1e3
    stream = torch.npu.Stream()
    out = sess.run_graph_with_stream_async(0, stream.npu_stream, [dev_kv, dev_idx])
    stream.synchronize()
    host_ms, sync_ms, e2e_ms = [], [], []
    for _ in range(args.iters):
        s0 = time.perf_counter()
        out = sess.run_graph_with_stream_async(0, stream.npu_stream, [dev_kv, dev_idx])
        s1 = time.perf_counter(); stream.synchronize(); s2 = time.perf_counter()
        host_ms.append((s1-s0)*1e3); sync_ms.append((s2-s1)*1e3); e2e_ms.append((s2-s0)*1e3)
    ov = out[0]
    if hasattr(ov, "to_host"):
        try: ov = ov.to_host()
        except Exception: pass
    got = np.asarray(ov.data if hasattr(ov, "data") else ov, dtype=np.float32).reshape(R, F)
    exp = np.zeros((R, F), dtype=np.float32)
    kv_cpu = torch.from_numpy(kv)
    idx_cpu = torch.from_numpy(idx_np.astype(np.int64))
    for i in range(R):
        rows = kv_cpu.index_select(0, idx_cpu[i])
        vals = rows.sum(0) if args.op == "sum" else rows.amax(0)
        exp[i] = vals.numpy()
    err = np.abs(got - exp)
    maxerr = float(err.max()); ok = int((err <= 0.05).all(axis=1).sum())
    res = {
        "backend": "ge", "backend_capability": "fp32_gather_reduce",
        "pattern": args.pattern, "op": args.op, "plan_fingerprint": plan.get("plan_fingerprint"),
        "groups": plan.get("commands", []).__len__(), "relations": R, "topk": topk,
        "load_ms": load_ms, "host_submit_ms_median": float(np.median(host_ms)),
        "sync_wait_ms_median": float(np.median(sync_ms)), "e2e_ms_median": float(np.median(e2e_ms)),
        "validation_total": R, "validation_ok": ok, "max_abs_err": maxerr, "valid": int(ok == R),
    }
    if args.out_json:
        json.dump(res, open(args.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))
    GeApi.ge_finalize()


if __name__ == "__main__":
    main()
