#!/usr/bin/env python3
"""Real OpenFold/AlphaFold module forward benchmark for AI4S stage 2."""
import argparse, json, sys, time, types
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
        z = torch.randn(a.batch, a.nres, a.nres, a.c_z, device=dev)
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
        z = torch.randn(a.batch, a.nres, a.nres, a.c_z, device=dev)
        def step():
            return model(z)
        relation_shape = {
            "kind": "Evoformer pair transition MLP",
            "pair_tensor": [a.batch, a.nres, a.nres, a.c_z],
            "relation_opportunity": "pointwise dense MLP over pair rows; relation grouping by batch/row possible, kernel-dominated",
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
        "library": "openfold/alphafold module", "model": a.module,
        "device": a.device, "precision": "fp32",
        "params": sum(p.numel() for p in model.parameters()),
        "input_shape": list(ode.shape),
        "host_ms": float(sorted(hs)[len(hs)//2]),
        "e2e_ms": float(sorted(es)[len(es)//2]),
        "output_finite": bool(torch.isfinite(ode).all()),
        "output_checksum": float(ode.sum()),
        "relation_shape": relation_shape,
        "validation": "real OpenFold module forward finite; full AF2 pipeline (MSA databases/JAX) not run",
    }
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
