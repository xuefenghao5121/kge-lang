#!/usr/bin/env python3
"""OpenFold TriangleAttention fixture benchmark (CPU+NPU, CPU validation)."""
import argparse,json,pickle,sys,time,types,copy
import numpy as np,torch,torch_npu
def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m=types.ModuleType('attn_core_inplace_cuda'); m.forward=1; m.backward=2; sys.modules['attn_core_inplace_cuda']=m
def fixture_base(fx,N,cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32); mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    return np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz].astype(np.float32)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--openfold-source',default=''); ap.add_argument('--fixture',required=True)
    ap.add_argument('--device',default='npu'); ap.add_argument('--c_z',type=int,default=16); ap.add_argument('--c_hidden',type=int,default=4); ap.add_argument('--iters',type=int,default=2); ap.add_argument('--out-json',default='')
    a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub(); fx=pickle.load(open(a.fixture,'rb')); N=int(fx['aatype'].shape[0]); z=np.ascontiguousarray(fixture_base(fx,N,a.c_z))
    from openfold.model.triangular_attention import TriangleAttention
    torch.manual_seed(0); model=TriangleAttention(c_in=a.c_z,c_hidden=a.c_hidden,no_heads=4,starting=True).eval()
    with torch.no_grad():
        for p in model.parameters(): p.normal_(0,0.02)
    z_cpu=torch.from_numpy(z).float().unsqueeze(0); mask=torch.ones(N,N)
    ref_model=copy.deepcopy(model).to('cpu').eval()
    dev=torch.device('npu:0') if a.device=='npu' else torch.device('cpu'); model=model.to(dev); z_dev=z_cpu.to(dev); mask_dev=mask.to(dev)
    with torch.no_grad():
        ref=ref_model(z_cpu,mask).detach().float().cpu()
        out=model(z_dev,mask_dev); torch.npu.synchronize()
    def step_true():
        return model(z_cpu.to(dev),mask_dev)
    for _ in range(1): step_true(); torch.npu.synchronize()
    ts=[]
    for _ in range(a.iters):
        torch.npu.synchronize(); t0=time.perf_counter(); o=step_true(); torch.npu.synchronize(); _=o.cpu(); ts.append((time.perf_counter()-t0)*1e3)
    got=out.detach().float().cpu(); err=float((got-ref).abs().max()); ok=bool(torch.isfinite(got).all()) and err<=0.05
    res={'library':'openfold/alphafold fixture','module':'TriangleAttention','device':a.device,'precision':'fp32','residues':N,'c_z':a.c_z,'c_hidden':a.c_hidden,'no_heads':4,'e2e_ms':float(sorted(ts)[0]),'reference_max_abs_err':err,'validation_ok':int(ok)}
    if a.out_json: json.dump(res,open(a.out_json,'w'),indent=2)
    print(json.dumps(res,indent=2))
if __name__=='__main__': main()
