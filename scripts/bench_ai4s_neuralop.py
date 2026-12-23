#!/usr/bin/env python3
"""Real NeuralOperator (GINO/GNOBlock/FNO) forward benchmark for AI4S stage 1."""
import argparse, copy, json, os, sys, time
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
        y_cpu = torch.rand(a.points, 2)
        x_cpu = torch.rand(a.queries, 2)
        fy_cpu = torch.rand(a.batch, a.points, a.channels)
        y, x, fy = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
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
        x_cpu = torch.rand(a.batch, 1, 32, 32)
        x = x_cpu.to(dev)
        def step():
            return model(x)
        relation_shape = {
            "kind": "FNO spectral convolution",
            "input": [a.batch, 1, 32, 32],
            "relation_opportunity": "dense/regular FFT-grid compute; limited relation sharing (negative-control scenario)",
        }
    # Real user path on CPU+NPU: model weights resident on NPU, each call starts
    # from CPU inputs -> H2D -> NPU forward -> sync -> D2H output.
    user_host_ms = 0.0
    user_e2e_ms = 0.0
    if a.device == "npu":
        with torch.no_grad():
            for _ in range(a.warmup):
                yd, xd, fyd = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
                _ = model(yd, xd, fyd)
                torch.npu.synchronize()
            ush, use = [], []
            for _ in range(a.iters):
                torch.npu.synchronize()
                t0 = time.perf_counter()
                yd, xd, fyd = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
                out_user = model(yd, xd, fyd)
                t1 = time.perf_counter()
                torch.npu.synchronize()
                _ = out_user.cpu()
                t2 = time.perf_counter()
                ush.append((t1 - t0) * 1e3); use.append((t2 - t0) * 1e3)
        user_host_ms = float(sorted(ush)[len(ush) // 2])
        user_e2e_ms = float(sorted(use)[len(use) // 2])
    ref_out = None
    if a.device == "npu":
        ref_model = copy.deepcopy(model).to("cpu").eval()
        with torch.no_grad():
            if a.model == "gno":
                ref_out = ref_model(y_cpu, x_cpu, fy_cpu).detach().float()
            else:
                ref_out = ref_model(x_cpu).detach().float()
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
    max_err = 0.0
    valid = True
    if ref_out is not None:
        max_err = float((ode - ref_out).abs().max())
        valid = bool(torch.isfinite(ode).all()) and max_err <= 0.05
    res = {
        "library": "neuraloperator",
        "model": a.model, "device": a.device, "precision": "fp32",
        "params": sum(p.numel() for p in model.parameters()),
        "input_shape": list(ode.shape),
        "host_ms": float(sorted(hs)[len(hs)//2]),
        "e2e_ms": float(sorted(es)[len(es)//2]),
        "cpu_npu_user_host_ms": user_host_ms,
        "cpu_npu_user_e2e_ms": user_e2e_ms,
        "resident_device_host_ms": float(sorted(hs)[len(hs)//2]),
        "resident_device_e2e_ms": float(sorted(es)[len(es)//2]),
        "output_finite": bool(torch.isfinite(ode).all()),
        "output_checksum": float(ode.sum()),
        "reference_max_abs_err": max_err,
        "reference_validation_ok": int(valid),
        "relation_shape": relation_shape,
        "validation": "forward finite" if ref_out is None else "CPU-vs-NPU reference diff (tol 0.05)",
    }
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
