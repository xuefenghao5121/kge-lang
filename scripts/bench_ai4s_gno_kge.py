#!/usr/bin/env python3
"""KGE relation-plan prototype on real NeuralOperator GNOBlock.

Baseline: real GNOBlock on CPU+NPU user path (neighbor search every call).
KGE path: Host precomputes and caches the neighbor relation plan (indices,
row_splits, groups, shared weight binding) once; steady-state calls reuse it
and invoke the same neuralop channel_mlp / integral_transform kernel.
"""
import argparse, json, sys, time
import torch
import torch_npu  # noqa: F401


def sync(dev):
    if dev == "npu":
        torch.npu.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuralop-source", default="")
    ap.add_argument("--device", default="npu", choices=["cpu", "npu"])
    ap.add_argument("--points", type=int, default=256)
    ap.add_argument("--queries", type=int, default=128)
    ap.add_argument("--channels", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--query-groups", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()
    if a.neuralop_source:
        sys.path.insert(0, a.neuralop_source)
    from neuralop.layers.gno_block import GNOBlock
    torch.manual_seed(0)
    dev = torch.device("npu:0") if a.device == "npu" else torch.device("cpu")
    model = GNOBlock(
        in_channels=a.channels, out_channels=a.channels, coord_dim=2,
        radius=a.radius, transform_type="nonlinear",
        pos_embedding_type=None,
        channel_mlp_layers=[a.hidden, a.hidden],
        use_open3d_neighbor_search=False, use_torch_scatter_reduce=False,
    ).eval()
    model = model.to(dev)
    y_cpu = torch.rand(a.points, 2)
    x_cpu = torch.rand(a.queries, 2)
    fy_cpu = torch.rand(a.batch, a.points, a.channels)
    y, x, fy = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)

    # Host relation plan: precompute neighbor topology once (static geometry snapshot).
    plan_t0 = time.perf_counter()
    with torch.no_grad():
        nbrs_cpu = model.neighbor_search(data=y_cpu, queries=x_cpu, radius=a.radius)
        nbrs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in nbrs_cpu.items()}
    plan_ms = (time.perf_counter() - plan_t0) * 1e3
    splits = nbrs["neighbors_row_splits"]
    num_edges = int(nbrs["neighbors_index"].numel())
    groups = []
    step_q = max(1, (a.queries + a.query_groups - 1) // a.query_groups)
    for q0 in range(0, a.queries, step_q):
        q1 = min(a.queries, q0 + step_q)
        e0 = int(splits[q0]); e1 = int(splits[q1])
        groups.append({"group": len(groups), "queries": [q0, q1], "edge_start": e0,
                       "edge_end": e1, "rows": e1 - e0,
                       "weight_binding": "channel_mlp_shared"})
    plan = {"version": 1, "kind": "gno_neighbor_relation", "points": a.points,
            "queries": a.queries, "num_edges": num_edges, "groups": groups,
            "weight_binding": "shared_channel_mlp", "plan_ms": plan_ms,
            "snapshot_cached": True}

    def baseline_step():
        yd, xd, fyd = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
        return model(yd, xd, fyd)

    def kge_step():
        yd, xd, fyd = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
        # reuse relation plan: no neighbor search, same real integral kernel
        return model.integral_transform(y=yd, x=xd, neighbors=nbrs, f_y=fyd)

    def bench(fn):
        with torch.no_grad():
            for _ in range(a.warmup):
                _ = fn(); sync(a.device)
            hs, es = [], []
            for _ in range(a.iters):
                sync(a.device)
                t0 = time.perf_counter()
                out = fn()
                t1 = time.perf_counter()
                sync(a.device)
                _ = out.cpu()
                t2 = time.perf_counter()
                hs.append((t1 - t0) * 1e3); es.append((t2 - t0) * 1e3)
            return out.detach().float().cpu(), float(sorted(hs)[len(hs)//2]), float(sorted(es)[len(es)//2])

    base_out, base_host, base_e2e = bench(baseline_step)
    kge_out, kge_host, kge_e2e = bench(kge_step)
    max_err = float((base_out - kge_out).abs().max())
    ok = bool(torch.isfinite(kge_out).all()) and max_err <= 0.05
    res = {
        "library": "neuraloperator", "model": "GNOBlock",
        "device": a.device, "precision": "fp32",
        "baseline_host_ms": base_host, "baseline_e2e_ms": base_e2e,
        "kge_host_ms": kge_host, "kge_e2e_ms": kge_e2e,
        "host_speedup": base_host / kge_host if kge_host > 0 else None,
        "e2e_speedup": base_e2e / kge_e2e if kge_e2e > 0 else None,
        "reference_max_abs_err": max_err, "validation_ok": int(ok),
        "output_finite": bool(torch.isfinite(kge_out).all()),
        "plan": plan,
    }
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
