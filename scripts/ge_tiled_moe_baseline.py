#!/usr/bin/env python3
"""Tiled GE baseline / plan-driven GE adapter for 1M-token dense MoE workloads."""
import argparse, json, os, tempfile, time
import numpy as np, torch, torch_npu, acl
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn, math as es_math
from ge.graph import Tensor, DataType, Format, Placement
from ge.session import Session


def bf16_f32(path, shape):
    a = np.fromfile(path, dtype=np.uint16).reshape(shape)
    return torch.from_numpy(a.astype(np.int16)).view(torch.bfloat16).float().numpy()


def tensor_from_file(arr, shape, path):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(path)
    t = Tensor(file_path=path, data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND, shape=list(shape))
    return t.to_device()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload-dir", required=True)
    ap.add_argument("--plan-json", default="")
    ap.add_argument("--tile-rows", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    meta_path = os.path.join(args.workload_dir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    K, NE = int(meta.get("K", 1536)), int(meta.get("NE", 2240))
    route = np.fromfile(os.path.join(args.workload_dir, "route.bin"), dtype=np.int32)
    E = int(meta.get("E", int(route.max()) + 1))
    total = int(route.size)
    tile = args.tile_rows
    plan = json.load(open(args.plan_json)) if args.plan_json else None
    tmp = tempfile.mkdtemp(prefix="kge_ge_tiled_")
    # Build tasks: (expert, token_indices, ref_positions)
    tasks = []
    expert_pos = {}
    for e in range(E):
        idx = np.where(route == e)[0]
        expert_pos[e] = {int(t): j for j, t in enumerate(idx)}
    if plan:
        for g in plan.get("groups", []):
            e = int(g["expert"])
            reads = np.asarray(g["reads"], dtype=np.int64)
            for s in range(0, len(reads), tile):
                toks = reads[s:s + tile]
                tasks.append((e, toks))
    else:
        for e in range(E):
            idx = np.where(route == e)[0]
            for s in range(0, len(idx), tile):
                tasks.append((e, idx[s:s + tile]))
    # weights per expert as device tensors
    acl.init(); acl.rt.set_device(0)
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    weights = {}
    for e in range(E):
        d = os.path.join(args.workload_dir, f"expert_{e}")
        wg = bf16_f32(os.path.join(d, "gate.bin"), (K, NE))
        wu = bf16_f32(os.path.join(d, "up.bin"), (K, NE))
        wd = bf16_f32(os.path.join(d, "down.bin"), (NE, K))
        weights[e] = (tensor_from_file(wg, (K, NE), os.path.join(tmp, f"wg{e}.bin")),
                      tensor_from_file(wu, (K, NE), os.path.join(tmp, f"wu{e}.bin")),
                      tensor_from_file(wd, (NE, K), os.path.join(tmp, f"wd{e}.bin")))
    b = GraphBuilder("kge_tiled_moe_ge")
    tx = b.create_input(0, name="x", data_type=DataType.DT_FLOAT, shape=[tile, K])
    twg = b.create_input(1, name="wg", data_type=DataType.DT_FLOAT, shape=[K, NE])
    twu = b.create_input(2, name="wu", data_type=DataType.DT_FLOAT, shape=[K, NE])
    twd = b.create_input(3, name="wd", data_type=DataType.DT_FLOAT, shape=[NE, K])
    gate = es_nn.MatMulV2(tx, twg); up = es_nn.MatMulV2(tx, twu)
    act = es_math.Mul(es_nn.Swish(gate), up)
    y = es_nn.MatMulV2(act, twd)
    graph = b.build_and_reset([y])
    sess = Session({"ge.exec.deviceId": "0"})
    assert sess.add_graph(0, graph) == 0
    inp = np.memmap(os.path.join(args.workload_dir, "input.bin"), dtype=np.uint16, mode="r", shape=(total, K))
    # Pre-create input chunk device tensors
    t_prep0 = time.perf_counter()
    chunks = []
    for ti, (e, toks) in enumerate(tasks):
        n = len(toks)
        x = np.zeros((tile, K), dtype=np.float32)
        # convert bf16 rows to f32 via torch
        rows = np.asarray(inp[toks].astype(np.uint16))
        x[:n] = torch.from_numpy(rows.astype(np.int16)).view(torch.bfloat16).float().numpy()
        path = os.path.join(tmp, f"x{ti}.bin")
        chunks.append((tensor_from_file(x, (tile, K), path), e, n))
    prep_ms = (time.perf_counter() - t_prep0) * 1e3
    stream = torch.npu.Stream()
    out = sess.run_graph_with_stream_async(0, stream.npu_stream, [chunks[0][0], *weights[chunks[0][1]]])
    stream.synchronize()
    hs, ss, es = [], [], []
    for _ in range(args.iters):
        s0 = time.perf_counter()
        for xt, e, n in chunks:
            out = sess.run_graph_with_stream_async(0, stream.npu_stream, [xt, *weights[e]])
        s1 = time.perf_counter(); stream.synchronize(); s2 = time.perf_counter()
        hs.append((s1-s0)*1e3); ss.append((s2-s1)*1e3); es.append((s2-s0)*1e3)
    res = {"backend": "ge", "backend_capability": "fp32_tiled_matmulv2_swish_mul",
           "mode": "plan_driven" if plan else "baseline", "tile_rows": tile, "tasks": len(chunks),
           "experts": E, "K": K, "NE": NE, "total_tokens": total,
           "plan_fingerprint": (plan.get("schedule", {}).get("fingerprint") if plan else None),
           "prep_ms": prep_ms, "host_submit_ms_median": float(np.median(hs)),
           "sync_wait_ms_median": float(np.median(ss)), "e2e_ms_median": float(np.median(es))}
    if args.out_json: json.dump(res, open(args.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2)); GeApi.ge_finalize()
