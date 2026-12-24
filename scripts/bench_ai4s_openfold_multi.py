#!/usr/bin/env python3
"""OpenFold fixture-derived multi-protein / variable residue length scenario.

Compares real OpenFold module calls across variable-length proteins:
  - individual: one module call per protein (unpadded)
  - padded_batch: pad all proteins to max residues, one batched call
  - grouped_by_length_prototype: relation groups by exact residue length, shared module weights,
                 one batched call per length group (no padding waste)
"""
import argparse, copy, hashlib, json, pickle, subprocess, sys, time, types
import numpy as np, torch, torch_npu  # noqa: F401

def stub_openfold():
    if "attn_core_inplace_cuda" not in sys.modules:
        m=types.ModuleType("attn_core_inplace_cuda"); m.forward=1; m.backward=2
        sys.modules["attn_core_inplace_cuda"]=m

def sync(dev):
    if dev=="npu": torch.npu.synchronize()

def measure(fn, dev, warmup, iters):
    for _ in range(warmup): fn(); sync(dev)
    ts=[]
    for _ in range(iters):
        sync(dev); t0=time.perf_counter(); fn(); sync(dev); ts.append((time.perf_counter()-t0)*1e3)
    return float(sorted(ts)[len(ts)//2])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--openfold-source',default=''); ap.add_argument('--fixture',required=True)
    ap.add_argument('--device',default='npu',choices=['cpu','npu']); ap.add_argument('--module',default='triangle',choices=['triangle','pair'])
    ap.add_argument('--lengths',default='59,59,48,48,32,32'); ap.add_argument('--c_hidden',type=int,default=8)
    ap.add_argument('--warmup',type=int,default=1); ap.add_argument('--iters',type=int,default=2)
    ap.add_argument('--plan-checker',default='./cpp/adapters/ai4s/ai4s_pair_plan_cli')
    ap.add_argument('--out-json',default='')
    a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub_openfold()
    raw=open(a.fixture,'rb').read(); fx_hash=hashlib.sha1(raw).hexdigest()[:16]
    fx=pickle.loads(raw); N=int(fx['aatype'].shape[0])
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32)
    mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    denom=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=(pos*mask[...,None]).sum(axis=2)/denom
    emb=emb.transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    Lft=emb[:,:8]; Rgt=emb[:,-8:]
    base=np.concatenate([np.broadcast_to(Lft[:,None,:],(N,N,8)),
                         np.broadcast_to(Rgt[None,:,:],(N,N,8))],axis=-1)[:,:,:16]
    lengths=[int(x) for x in a.lengths.split(',') if int(x)>0]
    maxlen=max(lengths)
    proteins=[]
    for i,L in enumerate(lengths):
        z=np.ascontiguousarray(base[:L,:L,:])
        proteins.append(torch.from_numpy(z).float().unsqueeze(0))
    dev=torch.device('npu:0') if a.device=='npu' else torch.device('cpu')
    torch.manual_seed(0)
    if a.module=='triangle':
        from openfold.model.triangular_multiplicative_update import TriangleMultiplicationOutgoing
        model=TriangleMultiplicationOutgoing(c_z=16,c_hidden=a.c_hidden).to(dev).eval()
    else:
        from openfold.model.pair_transition import PairTransition
        model=PairTransition(16,2).to(dev).eval()
    ms = {}
    def individual():
        outs=[]
        with torch.no_grad():
            for z in proteins:
                outs.append(model(z.to(dev)).cpu())
        return outs
    def padded_batch():
        B=len(proteins)
        z=torch.zeros(B,maxlen,maxlen,16)
        for i,p in enumerate(proteins): L=p.shape[1]; z[i,:L,:L,:]=p[0]
        with torch.no_grad(): return model(z.to(dev)).cpu()
    def grouped_by_length_prototype():
        groups={}
        with torch.no_grad():
            for i,L in enumerate(lengths): groups.setdefault(L,[]).append(i)
            outs=[None]*len(proteins)
            for L,ids in sorted(groups.items()):
                z=torch.cat([proteins[i] for i in ids],dim=0).to(dev)
                o=model(z).cpu()
                for j,i in enumerate(ids): outs[i]=o[j:j+1]
        return outs
    with torch.no_grad():
        ref=individual(); pad=padded_batch(); grp=grouped_by_length_prototype()
    def pad_maxerr():
        vals=[]
        for i,L in enumerate(lengths):
            vals.append(float((ref[i][0]-pad[i,:L,:L,:]).abs().max()))
        return max(vals)
    def grp_maxerr():
        return max(float((ref[i]-grp[i]).abs().max()) for i in range(len(proteins)))
    res={
        'library':'openfold/alphafold test fixture','fixture_sha1_16':fx_hash,
        'module':a.module,'device':a.device,'precision':'fp32',
        'residue_lengths':lengths,'max_residues':maxlen,'num_proteins':len(proteins),
        'relation_groups':len(set(lengths)),'baseline_individual_launches':len(proteins),
        'grouped_by_length_prototype_launches':len(set(lengths)),'padded_batch_launches':1,
        'padding_waste_rows':sum(maxlen*maxlen-L*L for L in lengths),
        'baseline_individual_ms':measure(individual,a.device,a.warmup,a.iters),
        'padded_batch_ms':measure(padded_batch,a.device,a.warmup,a.iters),
        'grouped_by_length_prototype_ms':measure(grouped_by_length_prototype,a.device,a.warmup,a.iters),
        'padded_validation_max_abs_err':pad_maxerr(),
        'kge_validation_max_abs_err':grp_maxerr(),
        'validation_ok':int(pad_maxerr()<=0.05 and grp_maxerr()<=0.05),
    }
    lens_arg = ",".join(str(x) for x in lengths)
    formal_plans = {}
    for label, strat in [("individual", "individual"), ("padded_batch", "padded"), ("grouped_by_length_prototype", "grouped")]:
        try:
            pr = subprocess.run([a.plan_checker, "--lengths", lens_arg, "--strategy", strat],
                                text=True, capture_output=True)
            formal_plans[label] = json.loads(pr.stdout.strip().splitlines()[-1]) if pr.returncode == 0 else {"formal_pair_plan_verified": 0, "error": pr.stderr[-300:]}
        except Exception as e:
            formal_plans[label] = {"formal_pair_plan_verified": 0, "error": str(e)}
    res["formal_pair_plans"] = formal_plans
    res["formal_plan_verified_all"] = int(all(v.get("formal_pair_plan_verified") == 1 for v in formal_plans.values()))
    if a.out_json: json.dump(res,open(a.out_json,'w'),indent=2)
    print(json.dumps(res,indent=2))
if __name__=='__main__': main()
