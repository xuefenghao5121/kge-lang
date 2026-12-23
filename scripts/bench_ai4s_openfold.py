#!/usr/bin/env python3
"""Real OpenFold/AlphaFold module forward benchmark for AI4S stage 2."""
import argparse, copy, json, sys, time, types
import torch
import torch_npu  # noqa: F401


def ensure_openfold_stubs():
    if "attn_core_inplace_cuda" not in sys.modules:
        m = types.ModuleType("attn_core_inplace_cuda")
        m.forward = 1
        m.backward = 2
        sys.modules["attn_core_inplace_cuda"] = m


def sync(dev):
    if dev == "npu":
        torch.npu.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openfold-source", default="")
    ap.add_argument("--module", default="triangle", choices=["triangle", "pair"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "npu"])
    ap.add_argument("--c_z", type=int, default=16)
    ap.add_argument("--c_hidden", type=int, default=8)
    ap.add_argument("--nres", type=int, default=32)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()
    if a.openfold_source:
        sys.path.insert(0, a.openfold_source)
    ensure_openfold_stubs()
    dev = torch.device("npu:0") if a.device == "npu" else torch.device("cpu")
    torch.manual_seed(0)
    if a.module == "triangle":
        from openfold.model.triangular_multiplicative_update import TriangleMultiplicationOutgoing
        model = TriangleMultiplicationOutgoing(c_z=a.c_z, c_hidden=a.c_hidden).to(dev).eval()
        z_cpu = torch.randn(a.batch, a.nres, a.nres, a.c_z)
        z = z_cpu.to(dev)
        def step():
            return model(z)
        relation_shape = {
            "kind": "Evoformer triangle multiplicative update",
            "pair_tensor": [a.batch, a.nres, a.nres, a.c_z],
            "relation_opportunity": "dense pair/triangle projections; limited dynamic relation sharing; multi-protein batch sharing possible",
        }
    else:
        from openfold.model.pair_transition import PairTransition
        model = PairTransition(a.c_z, 2).to(dev).eval()
        z_cpu = torch.randn(a.batch, a.nres, a.nres, a.c_z)
        z = z_cpu.to(dev)
        def step():
            return model(z)
        relation_shape = {
            "kind": "Evoformer pair transition MLP",
            "pair_tensor": [a.batch, a.nres, a.nres, a.c_z],
            "relation_opportunity": "pointwise dense MLP over pair rows; relation grouping by batch/row possible, kernel-dominated",
        }
    # Real user path on CPU+NPU: model weights resident on NPU, each call starts
    # from CPU input -> H2D -> NPU forward -> sync -> D2H output.
    user_host_ms = 0.0
    user_e2e_ms = 0.0
    if a.device == "npu":
        with torch.no_grad():
            for _ in range(a.warmup):
                zd = z_cpu.to(dev)
                _ = model(zd)
                torch.npu.synchronize()
            ush, use = [], []
            for _ in range(a.iters):
                torch.npu.synchronize()
                t0 = time.perf_counter()
                zd = z_cpu.to(dev)
                out_user = model(zd)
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
            ref_out = ref_model(z_cpu).detach().float()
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
        "library": "openfold/alphafold module", "model": a.module,
        "device": a.device, "precision": "fp32",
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
        "validation": "CPU-vs-NPU reference diff (tol 0.05); full AF2 pipeline not run",
    }
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
