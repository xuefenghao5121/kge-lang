#!/usr/bin/env python3
"""Multi-protein OpenFold fixture benchmark via KGE C++/ACLNN batch runner."""
import argparse, json, pickle, struct, subprocess, sys, tempfile, os, types
import numpy as np, torch, torch_npu  # noqa: F401

def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m=types.ModuleType('attn_core_inplace_cuda'); m.forward=1; m.backward=2; sys.modules['attn_core_inplace_cuda']=m

def fixture_base(fx, N, cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32)
    mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    base=np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),
                         np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz]
    return base.astype(np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--openfold-source',default=''); ap.add_argument('--fixture',required=True)
    ap.add_argument('--module',default='pair',choices=['pair','triangle'])
    ap.add_argument('--runner',default='./cpp/adapters/ai4s/kge_openfold_runner')
    ap.add_argument('--lengths',default='59,59,48,48,32,32')
    ap.add_argument('--c_z',type=int,default=16); ap.add_argument('--c_hidden',type=int,default=8)
    ap.add_argument('--device',default='npu'); ap.add_argument('--out-json',default='')
    a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub()
    fx=pickle.load(open(a.fixture,'rb')); Nfixture=int(fx['aatype'].shape[0])
    base=fixture_base(fx,Nfixture,a.c_z); cz=a.c_z
    lengths=[int(x) for x in a.lengths.split(',') if int(x)>0]; maxlen=max(lengths)
    if a.module=='triangle':
        from openfold.model.triangular_multiplicative_update import TriangleMultiplicationOutgoing
        torch.manual_seed(0); model=TriangleMultiplicationOutgoing(c_z=cz,c_hidden=a.c_hidden).eval()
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
        torch.manual_seed(0); model=PairTransition(c_z=cz,n=2).eval()
        with torch.no_grad():
            for p in model.parameters(): p.normal_(0,0.02)
        params=[model.layer_norm.weight, model.layer_norm.bias,
                model.linear_1.weight, model.linear_1.bias,
                model.linear_2.weight, model.linear_2.bias]
        typ=0; Ch=int(model.linear_1.weight.shape[0])
    # baseline outputs per protein and ground-truth z slices
    zs=[]; refs=[]
    with torch.no_grad():
        for L in lengths:
            z=torch.from_numpy(np.ascontiguousarray(base[:L,:L,:])).float().unsqueeze(0)
            out=model(z).detach().float().cpu()
            zs.append(z[0].numpy()); refs.append(out[0].numpy())
    def run_cpp(z_batch, mask_batch, L):
        B=z_batch.shape[0]
        tmpb=tempfile.mktemp(suffix='.bin'); tmpo=tempfile.mktemp(suffix='.bin')
        with open(tmpb,'wb') as f:
            f.write(struct.pack('<5i',typ,L,cz,Ch,B))
            f.write(np.ascontiguousarray(z_batch,dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(mask_batch,dtype=np.float32).tobytes())
            for p in params:
                f.write(np.ascontiguousarray(p.detach().float().cpu().numpy(),dtype=np.float32).tobytes())
        proc=subprocess.run([a.runner,'--bin',tmpb,'--out',tmpo],text=True,capture_output=True)
        if proc.returncode!=0: raise RuntimeError(proc.stdout[-400:]+proc.stderr[-800:])
        cj=json.loads(proc.stdout.strip().splitlines()[-1])
        got=np.fromfile(tmpo,dtype=np.float32).reshape(B,L,L,cz)
        os.unlink(tmpb); os.unlink(tmpo)
        return cj, got
    results={}
    strategies=['individual','grouped_by_length','padded_batch']
    for strat in strategies:
        groups=[]
        if strat=='individual':
            for i,L in enumerate(lengths): groups.append((L,[i]))
        elif strat=='grouped_by_length':
            by={}
            for i,L in enumerate(lengths): by.setdefault(L,[]).append(i)
            groups=[(L,ids) for L,ids in sorted(by.items())]
        else:
            groups=[(maxlen,list(range(len(lengths))))]
        total_ms=0.0; outputs=[None]*len(lengths); max_err=0.0
        for L,ids in groups:
            if strat=='padded_batch':
                zb=np.zeros((len(ids),L,L,cz),dtype=np.float32)
                mb=np.zeros((len(ids),L,L),dtype=np.float32)
                for j,i in enumerate(ids):
                    Li=lengths[i]; zb[j,:Li,:Li,:]=zs[i]; mb[j,:Li,:Li]=1.0
            else:
                zb=np.stack([zs[i] for i in ids],axis=0).astype(np.float32)
                mb=np.ones((len(ids),L,L),dtype=np.float32)
            cj,got=run_cpp(zb,mb,L)
            total_ms+=float(cj.get('e2e_ms',0.0))
            for j,i in enumerate(ids):
                Li=lengths[i]; out=got[j,:Li,:Li,:]
                outputs[i]=out
                err=float(np.abs(out-refs[i]).max()); max_err=max(max_err,err)
        res={'strategy':strat,'groups':len(groups),'proteins':len(lengths),
             'kge_cpp_e2e_ms_sum':round(total_ms,4),'max_abs_err':max_err,
             'validation_ok':int(max_err<=0.05)}
        results[strat]=res
    out={'library':'openfold/alphafold fixture','path':'KGE C++/ACLNN multi-protein batch runner',
         'module':a.module,'device':a.device,'precision':'fp32','residue_lengths':lengths,
         'results':results}
    if a.out_json: json.dump(out,open(a.out_json,'w'),indent=2)
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
