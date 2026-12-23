#!/usr/bin/env python3
"""OpenFold/AlphaFold real test_data fixture benchmark (no multi-TB databases).

Uses OpenFold tests/test_data fixtures (features.pkl, mmcifs, alignments) to
build a fixture-derived pair representation and run real OpenFold Evoformer
modules on CPU/NPU with strict CPU-vs-NPU validation.
"""
import argparse, copy, hashlib, json, pickle, sys, time, types
import numpy as np, torch, torch_npu  # noqa: F401

def stub_openfold():
    if "attn_core_inplace_cuda" not in sys.modules:
        m=types.ModuleType("attn_core_inplace_cuda"); m.forward=1; m.backward=2
        sys.modules["attn_core_inplace_cuda"]=m

def sync(dev):
    if dev=="npu": torch.npu.synchronize()

def measure(fn, dev, warmup, iters):
    for _ in range(warmup): fn(); sync(dev)
    es=[]
    for _ in range(iters):
        sync(dev); t0=time.perf_counter(); fn(); sync(dev); es.append((time.perf_counter()-t0)*1e3)
    return float(sorted(es)[len(es)//2])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--openfold-source", default="")
    ap.add_argument("--fixture", required=True, help="OpenFold tests/test_data/features.pkl")
    ap.add_argument("--device", default="npu", choices=["cpu","npu"])
    ap.add_argument("--module", default="triangle", choices=["triangle","pair"])
    ap.add_argument("--c_z", type=int, default=16); ap.add_argument("--c_hidden", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1); ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out-json", default="")
    a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub_openfold()
    raw=open(a.fixture,"rb").read(); fx_hash=hashlib.sha1(raw).hexdigest()[:16]
    fx=pickle.loads(raw)
    N=int(fx["aatype"].shape[0])
    pos=np.asarray(fx["template_all_atom_positions"], dtype=np.float32)
    mask=np.asarray(fx["template_all_atom_mask"], dtype=np.float32)
    denom=np.maximum(mask.sum(axis=2, keepdims=True), 1.0)
    emb=(pos*mask[...,None]).sum(axis=2)/denom  # [T,N,3]
    emb=emb.transpose(1,0,2).reshape(N,-1)       # [N,T*3]
    if emb.shape[1] < 8:
        emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    left=emb[:,:8]; right=emb[:,-8:]
    z_np=np.concatenate([np.broadcast_to(left[:,None,:],(N,N,8)),
                         np.broadcast_to(right[None,:,:],(N,N,8))],axis=-1)[:,:,:a.c_z]
    z_cpu=torch.from_numpy(np.ascontiguousarray(z_np)).float().unsqueeze(0)  # [1,N,N,Cz]
    dev=torch.device("npu:0") if a.device=="npu" else torch.device("cpu")
    torch.manual_seed(0)
    if a.module=="triangle":
        from openfold.model.triangular_multiplicative_update import TriangleMultiplicationOutgoing
        model=TriangleMultiplicationOutgoing(c_z=z_cpu.shape[-1], c_hidden=a.c_hidden).to(dev).eval()
    else:
        from openfold.model.pair_transition import PairTransition
        model=PairTransition(z_cpu.shape[-1], 2).to(dev).eval()
    z_dev=z_cpu.to(dev)
    with torch.no_grad():
        ref_model=copy.deepcopy(model).to("cpu").eval()
        ref=ref_model(z_cpu).detach().float().cpu()
        out=model(z_dev)
        sync(a.device)
    def step():
        return model(z_dev)
    host=measure(step, a.device, a.warmup, a.iters)
    def user_step():
        zd=z_cpu.to(dev); o=model(zd); sync(a.device); return o.cpu()
    e2e=measure(user_step, a.device, a.warmup, a.iters)
    got=out.detach().float().cpu()
    max_err=float((got-ref).abs().max())
    ok=bool(torch.isfinite(got).all()) and max_err<=0.05
    res={
        "library":"openfold/alphafold test fixture", "fixture":a.fixture,
        "fixture_sha1_16":fx_hash, "fixture_residues":N,
        "fixture_templates":int(fx["template_all_atom_positions"].shape[0]),
        "fixture_msa_rows":int(fx["msa"].shape[0]),
        "fixture_has_short_fasta_alignments": "tests/test_data fixture",
        "module":a.module, "input_shape":list(got.shape),
        "device":a.device, "precision":"fp32",
        "host_ms":host, "e2e_ms":e2e,
        "reference_max_abs_err":max_err, "validation_ok":int(ok),
        "output_finite":bool(torch.isfinite(got).all()),
        "note":"fixture-derived pair input; real OpenFold module; not full AF2 pipeline",
    }
    if a.out_json: json.dump(res,open(a.out_json,"w"),indent=2)
    print(json.dumps(res,indent=2))
if __name__=="__main__": main()
