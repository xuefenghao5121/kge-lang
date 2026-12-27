#!/usr/bin/env python3
"""Slice 2: real OpenFold TriangleAttention (fixture N=59) via C++/ACLNN ScenarioPlan."""
import argparse, copy, json, pathlib, pickle, struct, subprocess, sys, tempfile, time, types
import numpy as np, torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "cpp/adapters/ai4s/kge_openfold_attention_real_runner"

def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m = types.ModuleType('attn_core_inplace_cuda'); m.forward=1; m.backward=2
        sys.modules['attn_core_inplace_cuda'] = m

def fixture_base(fx, N, cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32)
    mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    return np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),
                           np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz].astype(np.float32)

def f32(t): return np.ascontiguousarray(t.detach().to('cpu',dtype=torch.float32).numpy())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--openfold-source',default='')
    ap.add_argument('--fixture',required=True)
    ap.add_argument('--mask-mode',default='ones',choices=['ones','checker'])
    ap.add_argument('--direct',action='store_true')
    ap.add_argument('--warmup',type=int,default=2); ap.add_argument('--iters',type=int,default=5)
    a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub()
    fx=pickle.load(open(a.fixture,'rb')); N=int(fx['aatype'].shape[0])
    B,C,H,D=1,16,4,4
    z=np.ascontiguousarray(fixture_base(fx,N,C))
    from openfold.model.triangular_attention import TriangleAttention
    torch.manual_seed(0)
    model=TriangleAttention(c_in=C,c_hidden=D,no_heads=H,starting=True).eval()
    with torch.no_grad():
        for p in model.parameters(): p.normal_(0,0.02)
    if a.mask_mode=='checker':
        m=torch.ones(N,N); m[::7,::5]=0.0; m[:,0]=0.0
        # keep at least one valid key per row
        m[:,0]=1.0
    else:
        m=torch.ones(N,N)
    zt=torch.from_numpy(z).unsqueeze(0); ref_model=copy.deepcopy(model).eval()
    with torch.no_grad(): ref=ref_model(zt,m).float().numpy().reshape(-1)
    sd=model.state_dict()
    def w(name): return f32(sd[name]).reshape(-1)
    hdr=struct.pack('5i',B,N,C,H,D)
    blob=bytearray(hdr)
    for arr in [z.reshape(-1), f32(m).reshape(-1), w('layer_norm.weight'), w('layer_norm.bias'),
                w('linear.weight'), w('mha.linear_q.weight'), w('mha.linear_k.weight'),
                w('mha.linear_v.weight'), w('mha.linear_g.weight'), w('mha.linear_g.bias'),
                w('mha.linear_o.weight'), w('mha.linear_o.bias')]:
        blob.extend(np.ascontiguousarray(arr,dtype=np.float32).tobytes())
    with tempfile.TemporaryDirectory() as td:
        bp=pathlib.Path('/tmp/attn_slice2.bin'); op=pathlib.Path('/tmp/attn_slice2.out')
        bp.write_bytes(blob)
        r=subprocess.run([str(RUNNER),'--bin',str(bp),'--out',str(op),'--warmup',str(a.warmup),'--iters',str(a.iters)] + (['--direct'] if a.direct else []),capture_output=True,text=True)
        if r.returncode!=0:
            print("RUNNER_RC",r.returncode,"OUT",repr(r.stdout),"ERR",repr(r.stderr)); sys.exit(1)
        meta=json.loads(r.stdout.strip().splitlines()[-1])
        got=torch.frombuffer(op.read_bytes(),dtype=torch.float32).clone()
    exp=torch.from_numpy(ref)
    err=float((got-exp).abs().max())
    meta.update({"precision":"fp32","fixture":"features.pkl","residues":N,"c_in":C,"c_hidden":D,"no_heads":H,
                 "mask_mode":a.mask_mode,"reference_max_abs_err":err,"validation_ok":int(err<=0.05),
                 "reference":"openfold TriangleAttention CPU"})
    print(json.dumps(meta,ensure_ascii=False))
    sys.exit(0 if meta["validation_ok"] else 1)
if __name__=='__main__': main()
