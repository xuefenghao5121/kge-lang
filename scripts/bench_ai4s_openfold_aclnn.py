#!/usr/bin/env python3
"""OpenFold real module forward via KGE C++/ACLNN primitive runner (PairTransition/Triangle)."""
import argparse, json, pickle, struct, subprocess, sys, tempfile, os, types
import numpy as np, torch, torch_npu  # noqa: F401

def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m=types.ModuleType('attn_core_inplace_cuda'); m.forward=1; m.backward=2; sys.modules['attn_core_inplace_cuda']=m

def build_fixture(fx, N, cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32)
    mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=(pos*mask[...,None]).sum(axis=2)/den
    emb=emb.transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    base=np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),
                         np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz]
    return base.astype(np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--openfold-source',default=''); ap.add_argument('--fixture',required=True)
    ap.add_argument('--module',default='triangle',choices=['triangle','pair'])
    ap.add_argument('--runner',default='./cpp/adapters/ai4s/kge_openfold_runner')
    ap.add_argument('--c_z',type=int,default=16); ap.add_argument('--c_hidden',type=int,default=8)
    ap.add_argument('--device',default='npu'); ap.add_argument('--iters',type=int,default=2)
    ap.add_argument('--out-json',default=''); ap.add_argument('--dump-bin',default='')
    a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub()
    fx=pickle.load(open(a.fixture,'rb')); N=int(fx['aatype'].shape[0])
    z_np=build_fixture(fx,N,a.c_z)
    c_z=z_np.shape[-1]
    if a.dump_bin:
        # mode used by C++ runner directly from already-built workload? not used here
        pass
    if a.module=='triangle':
        from openfold.model.triangular_multiplicative_update import TriangleMultiplicationOutgoing
        torch.manual_seed(0); model=TriangleMultiplicationOutgoing(c_z=c_z,c_hidden=a.c_hidden).eval()
        # deterministic nonzero final weights for meaningful activation
        with torch.no_grad():
            for p in model.parameters(): p.normal_(0,0.02)
        params=[model.layer_norm_in.weight, model.layer_norm_in.bias,
                model.layer_norm_out.weight, model.layer_norm_out.bias,
                model.linear_a_p.weight, model.linear_a_p.bias,
                model.linear_a_g.weight, model.linear_a_g.bias,
                model.linear_b_p.weight, model.linear_b_p.bias,
                model.linear_b_g.weight, model.linear_b_g.bias,
                model.linear_z.weight, model.linear_z.bias,
                model.linear_g.weight, model.linear_g.bias]
        typ=1; Ch=int(model.linear_a_p.weight.shape[0])
    else:
        from openfold.model.pair_transition import PairTransition
        torch.manual_seed(0); model=PairTransition(c_z=c_z,n=2).eval()
        with torch.no_grad():
            for p in model.parameters(): p.normal_(0,0.02)
        params=[model.layer_norm.weight, model.layer_norm.bias,
                model.linear_1.weight, model.linear_1.bias,
                model.linear_2.weight, model.linear_2.bias]
        typ=0; Ch=int(model.linear_1.weight.shape[0])
    z_cpu=torch.from_numpy(z_np).float().unsqueeze(0)
    with torch.no_grad():
        ref=model(z_cpu).detach().float().cpu().reshape(N,N,c_z)
    tmpb=tempfile.mktemp(suffix='.bin'); tmpo=tempfile.mktemp(suffix='.bin')
    with open(tmpb,'wb') as f:
        f.write(struct.pack('<5i',typ,N,c_z,Ch,1))
        f.write(np.ascontiguousarray(z_np,dtype=np.float32).tobytes())
        f.write(np.ones(N*N,dtype=np.float32).tobytes())
        for p in params:
            f.write(np.ascontiguousarray(p.detach().float().cpu().numpy(),dtype=np.float32).tobytes())
    proc=subprocess.run([a.runner,'--bin',tmpb,'--out',tmpo],text=True,capture_output=True)
    if proc.returncode!=0: raise RuntimeError(proc.stdout[-500:]+'\n'+proc.stderr[-1000:])
    cj=json.loads(proc.stdout.strip().splitlines()[-1])
    got=torch.from_numpy(np.fromfile(tmpo,dtype=np.float32).reshape(N,N,c_z))
    err=float((got-ref).abs().max()); ok=bool(torch.isfinite(got).all()) and err<=0.05
    res={'library':'openfold/alphafold fixture','path':'KGE C++/ACLNN primitive runner',
         'module':a.module,'residues':N,'c_z':c_z,'c_hidden':Ch,'device':a.device,'precision':'fp32',
         'kge_cpp_e2e_ms':cj.get('e2e_ms'),'reference_max_abs_err':err,'validation_ok':int(ok),
         'interpreter_ok':cj.get('interpreter_ok'),'interpreter_primitives':cj.get('interpreter_primitives'),
         'progressive_plan_verified':cj.get('progressive_plan_verified'),
         'runner':a.runner}
    for f in (tmpb,tmpo):
        try: os.unlink(f)
        except OSError: pass
    if a.out_json: json.dump(res,open(a.out_json,'w'),indent=2)
    print(json.dumps(res,indent=2))
if __name__=='__main__': main()
