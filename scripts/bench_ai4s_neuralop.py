#!/usr/bin/env python3
"""Real NeuralOperator (GINO/GNOBlock/FNO) forward benchmark for AI4S stage 1."""
import argparse, json, os, sys, time
import torch
import torch_npu  # noqa: F401


def sync(dev):
    if dev == "npu":
        torch.npu.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuralop-source", default="")
    ap.add_argument("--model", default="gno", choices=["gno", "fno"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "npu"])
    ap.add_argument("--points", type=int, default=256)
    ap.add_argument("--queries", type=int, default=128)
    ap.add_argument("--channels", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()
    if a.neuralop_source:
        sys.path.insert(0, a.neuralop_source)
    torch.manual_seed(0)
    dev = torch.device("npu:0") if a.device == "npu" else torch.device("cpu")
    if a.model == "gno":
        from neuralop.layers.gno_block import GNOBlock
        model = GNOBlock(
            in_channels=a.channels, out_channels=a.channels, coord_dim=2,
            radius=a.radius, transform_type="nonlinear",
            channel_mlp_layers=[a.hidden, a.hidden],
            use_open3d_neighbor_search=False, use_torch_scatter_reduce=False,
        ).to(dev).eval()
        y = torch.rand(a.points, 2, device=dev)
        x = torch.rand(a.queries, 2, device=dev)
        fy = torch.rand(a.batch, a.points, a.channels, device=dev)
        def step():
            return model(y, x, fy)
        relation_shape = {
            "kind": "GNO neighbor integral relation",
            "node_feature_table": [a.batch, a.points, a.channels],
            "queries": a.queries, "neighbors_search_radius": a.radius,
            "relation_opportunity": "neighbor gather + channel MLP + segment reduce (sum/mean); query/neighbor groups and shared weights",
        }
    else:
        from neuralop.models.fno import FNO
        model = FNO(n_modes=(8, 8), in_channels=1, out_channels=1,
                    hidden_channels=a.hidden, n_layers=2,
                    use_channel_mlp=True).to(dev).eval()
        x = torch.rand(a.batch, 1, 32, 32, device=dev)
        def step():
            return model(x)
        relation_shape = {
            "kind": "FNO spectral convolution",
            "input": [a.batch, 1, 32, 32],
            "relation_opportunity": "dense/regular FFT-grid compute; limited relation sharing (negative-control scenario)",
        }
    for _ in range(a.warmup):
        step(); sync(a.device)
    hs, es = [], []
    out = None
    for _ in range(a.iters):
        sync(a.device)
        t0 = time.perf_counter()
        out = step()
        t1 = time.perf_counter()
        sync(a.device)
        t2 = time.perf_counter()
        hs.append((t1 - t0) * 1e3); es.append((t2 - t0) * 1e3)
    ode = out.detach().float().cpu()
    res = {
        "library": "neuraloperator",
        "model": a.model, "device": a.device, "precision": "fp32",
        "params": sum(p.numel() for p in model.parameters()),
        "input_shape": list(ode.shape),
        "host_ms": float(sorted(hs)[len(hs)//2]),
        "e2e_ms": float(sorted(es)[len(es)//2]),
        "output_finite": bool(torch.isfinite(ode).all()),
        "output_checksum": float(ode.sum()),
        "relation_shape": relation_shape,
        "validation": "forward finite; reference validation pending KGE GNO adapter integration",
    }
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
