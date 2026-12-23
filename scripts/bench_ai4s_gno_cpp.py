#!/usr/bin/env python3
"""Real NeuralOperator GNOBlock vs KGE C++/ACLNN relation-path benchmark."""
import argparse, json, struct, subprocess, sys, time, tempfile, os
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


def sync(dev):
    if dev == "npu":
        torch.npu.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuralop-source", default="")
    ap.add_argument("--runner", default="./cpp/qwen_host_orch/kge_gno_runner")
    ap.add_argument("--device", default="npu", choices=["npu", "cpu"])
    ap.add_argument("--points", type=int, default=256)
    ap.add_argument("--queries", type=int, default=128)
    ap.add_argument("--channels", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()
    if a.neuralop_source:
        sys.path.insert(0, a.neuralop_source)
    from neuralop.layers.gno_block import GNOBlock
    torch.manual_seed(0)
    dev = torch.device("npu:0") if a.device == "npu" else torch.device("cpu")
    model = GNOBlock(
        in_channels=a.channels, out_channels=a.channels, coord_dim=2,
        radius=a.radius, transform_type="nonlinear", pos_embedding_type=None,
        channel_mlp_layers=[a.hidden, a.hidden],
        channel_mlp_non_linearity=F.silu,
        use_open3d_neighbor_search=False, use_torch_scatter_reduce=False,
    ).eval().to(dev)
    y_cpu = torch.rand(a.points, 2); x_cpu = torch.rand(a.queries, 2)
    fy_cpu = torch.rand(a.batch, a.points, a.channels)
    y, x, fy = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
    # Host relation plan: neighbor search once on CPU (static geometry snapshot)
    plan_t0 = time.perf_counter()
    with torch.no_grad():
        nbrs_cpu = model.neighbor_search(data=y_cpu, queries=x_cpu, radius=a.radius)
    plan_ms = (time.perf_counter() - plan_t0) * 1e3
    neigh = nbrs_cpu["neighbors_index"].to(torch.int32).cpu().numpy()
    splits = nbrs_cpu["neighbors_row_splits"].to(torch.int32).cpu().numpy()
    E = int(neigh.size)
    fcs = model.integral_transform.channel_mlp.fcs
    layers = [tuple(f.weight.detach().float().cpu().numpy().shape) for f in fcs]
    tmp_bin = tempfile.mktemp(suffix=".bin"); tmp_out = tempfile.mktemp(suffix=".bin")
    with open(tmp_bin, "wb") as f:
        f.write(struct.pack("<6i", a.points, a.queries, a.channels, a.batch, E, a.hidden))
        for arr in [y_cpu.numpy(), x_cpu.numpy(), fy_cpu.numpy(), neigh, splits]:
            f.write(np.ascontiguousarray(arr, dtype=np.int32 if arr.dtype==np.int32 else np.float32).tobytes())
        for fc in fcs:
            f.write(np.ascontiguousarray(fc.weight.detach().float().cpu().numpy(), dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(fc.bias.detach().float().cpu().numpy(), dtype=np.float32).tobytes())
    def baseline_step():
        yd, xd, fyd = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
        return model(yd, xd, fyd)

    nbrs_npu = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in nbrs_cpu.items()}
    counts = splits[1:] - splits[:-1]
    q_idx = torch.from_numpy(np.repeat(np.arange(a.queries, dtype=np.int64), counts)).to(dev)
    nbr_t = nbrs_npu["neighbors_index"].long()

    def baseline_cached_nbr():
        yd, xd, fyd = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
        return model.integral_transform(y=yd, x=xd, neighbors=nbrs_npu, f_y=fyd)

    def baseline_vectorized():
        yd, xd, fyd = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
        agg = torch.cat([yd[nbr_t], xd[q_idx]], dim=-1).unsqueeze(0).expand(a.batch, -1, -1)
        in_f = fyd[:, nbr_t, :]
        agg = torch.cat([agg, in_f], dim=-1)
        k = model.integral_transform.channel_mlp(agg.reshape(-1, agg.shape[-1])).reshape(a.batch, E, a.channels) * in_f
        out = torch.zeros(a.batch, a.queries, a.channels, device=dev)
        out.index_add_(1, q_idx, k)
        return out

    # steady user path: inputs resident on NPU, only output D2H inside timing
    y_dev, x_dev, fy_dev = y_cpu.to(dev), x_cpu.to(dev), fy_cpu.to(dev)
    def baseline_vectorized_runtime(yd, xd, fyd):
        agg = torch.cat([yd[nbr_t], xd[q_idx]], dim=-1).unsqueeze(0).expand(a.batch, -1, -1)
        in_f = fyd[:, nbr_t, :]
        agg = torch.cat([agg, in_f], dim=-1)
        k = model.integral_transform.channel_mlp(agg.reshape(-1, agg.shape[-1])).reshape(a.batch, E, a.channels) * in_f
        out = torch.zeros(a.batch, a.queries, a.channels, device=dev)
        out.index_add_(1, q_idx, k)
        return out

    def baseline_steady():
        return baseline_vectorized_runtime(y_dev, x_dev, fy_dev)

    def measure(fn):
        with torch.no_grad():
            for _ in range(a.warmup):
                _ = fn(); sync(a.device)
            hs, es = [], []
            for _ in range(a.iters):
                sync(a.device); t0 = time.perf_counter(); o = fn(); t1 = time.perf_counter()
                sync(a.device); _ = o.cpu(); t2 = time.perf_counter()
                hs.append((t1-t0)*1e3); es.append((t2-t0)*1e3)
            return o.detach().float().cpu(), float(sorted(hs)[len(hs)//2]), float(sorted(es)[len(es)//2])

    base_out, base_h, base_e = measure(baseline_step)
    cached_out, cached_h, cached_e = measure(baseline_cached_nbr)
    vec_out, vec_h, vec_e = measure(baseline_vectorized)
    steady_out, steady_h, steady_e = measure(baseline_steady)
    proc = subprocess.run([a.runner, "--bin", tmp_bin, "--out", tmp_out,
                           "--iters", str(a.iters), "--warmup", str(a.warmup)],
                          text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:])
    cpp_json = json.loads(proc.stdout.strip().splitlines()[-1])
    cpp_out = torch.from_numpy(np.fromfile(tmp_out, dtype=np.float32).reshape(a.batch, a.queries, a.channels))
    # Validate C++ against the same cached CPU neighbor plan (NPU native
    # neighbor search may pick boundary-neighbor ties slightly differently).
    max_err = float((cached_out - cpp_out).abs().max())
    ok = bool(torch.isfinite(cpp_out).all()) and max_err <= 0.05
    native_vs_cached = float((base_out - cached_out).abs().max())
    res = {
        "library": "neuraloperator", "model": "GNOBlock", "path": "KGE C++/ACLNN relation prototype",
        "device": a.device, "precision": "fp32",
        "baseline_host_ms": base_h,
        "baseline_e2e_ms": base_e,
        "baseline_cached_nbr_host_ms": cached_h,
        "baseline_cached_nbr_e2e_ms": cached_e,
        "baseline_vectorized_host_ms": vec_h,
        "baseline_vectorized_e2e_ms": vec_e,
        "native_vs_cached_nbr_max_abs_err": native_vs_cached,
        "vectorized_vs_cached_max_abs_err": float((cached_out - vec_out).abs().max()),
        "baseline_steady_host_ms": steady_h,
        "baseline_steady_e2e_ms": steady_e,
        "kge_cpp_host_ms": cpp_json["host_ms_per_iter"],
        "kge_cpp_e2e_ms": cpp_json["e2e_ms_per_iter"],
        "kge_cpp_steady_ms": cpp_json["steady_e2e_ms"],
        "kge_cpp_cold_ms": cpp_json["cold_e2e_ms"],
        "steady_speedup_vs_vectorized": steady_e / max(cpp_json["steady_e2e_ms"], 1e-9),
        "cold_speedup_vs_vectorized": vec_e / max(cpp_json["cold_e2e_ms"], 1e-9),
        "host_speedup": base_h / max(cpp_json["host_ms_per_iter"], 1e-9),
        "e2e_speedup": base_e / max(cpp_json["e2e_ms_per_iter"], 1e-9),
        "host_speedup_vs_cached_nbr": cached_h / max(cpp_json["host_ms_per_iter"], 1e-9),
        "e2e_speedup_vs_cached_nbr": cached_e / max(cpp_json["e2e_ms_per_iter"], 1e-9),
        "host_speedup_vs_vectorized": vec_h / max(cpp_json["host_ms_per_iter"], 1e-9),
        "e2e_speedup_vs_vectorized": vec_e / max(cpp_json["e2e_ms_per_iter"], 1e-9),
        "plan_ms": plan_ms, "relation_groups": 1, "edges": E,
        "reference_max_abs_err": max_err, "validation_ok": int(ok),
        "baseline_output_finite": bool(torch.isfinite(base_out).all()),
        "cpp_output_finite": bool(torch.isfinite(cpp_out).all()),
    }
    for p in (tmp_bin, tmp_out):
        try: os.unlink(p)
        except OSError: pass
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
