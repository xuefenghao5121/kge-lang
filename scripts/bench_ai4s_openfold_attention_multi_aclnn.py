#!/usr/bin/env python3
"""Slice 3: multi-protein OpenFold TriangleAttention via C++/ACLNN batch+mask runner."""
import argparse, copy, json, pathlib, pickle, struct, subprocess, sys, tempfile, types
import numpy as np, torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "cpp/adapters/ai4s/kge_openfold_attention_real_runner"

def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m=types.ModuleType('attn_core_inplace_cuda'); m.forward=1; m.backward=2
        sys.modules['attn_core_inplace_cuda']=m

def fixture_base(fx, N, cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32)
    mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    return np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),
                           np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz].astype(np.float32)

def f32(t): return np.ascontiguousarray(t.detach().to('cpu',dtype=torch.float32).numpy())

STRAT_MAP={"individual":"individual","grouped":"grouped_by_length","padded":"padded_batch"}
def choose_auto_strategy(module,lengths,planner_path):
    cmd=[planner_path,"--module",module,"--lengths",",".join(map(str,lengths)),"--repeat","100"]
    r=subprocess.run(cmd,capture_output=True,text=True)
    if r.returncode!=0:
        raise RuntimeError(f"planner failed: {r.stdout[-300:]} {r.stderr[-500:]}")
    d=json.loads(r.stdout.strip().splitlines()[-1])
    d["mapped_strategy"]=STRAT_MAP[d["strategy"]]
    return d

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--openfold-source',default='')
    ap.add_argument('--fixture',required=True);ap.add_argument('--warmup',type=int,default=2);ap.add_argument('--iters',type=int,default=5);ap.add_argument('--direct',action='store_true')
    ap.add_argument('--lengths',default='59,59,48,48,32,32')
    ap.add_argument('--auto',action='store_true'); ap.add_argument('--planner',default=str(ROOT/'cpp/adapters/ai4s/openfold_kge_planner_cli'))
    ap.add_argument('--manual-strategy',default='',choices=['','individual','grouped','grouped_by_length','padded','padded_batch'])
    a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub()
    fx=pickle.load(open(a.fixture,'rb')); Nf=int(fx['aatype'].shape[0])
    B,C,H,D=1,16,4,4
    base=fixture_base(fx,Nf,C)
    lengths=[int(x) for x in a.lengths.split(',') if int(x)>0]
    maxlen=max(lengths)
    planner_info=None; strategies=['individual','grouped_by_length','padded_batch']
    if a.manual_strategy:
        if a.auto: raise RuntimeError('--auto and --manual-strategy are mutually exclusive')
        strategies=[{'grouped':'grouped_by_length','padded':'padded_batch'}.get(a.manual_strategy,a.manual_strategy)]
    if a.auto:
        if a.direct: raise RuntimeError('--auto and --direct are mutually exclusive')
        planner_info=choose_auto_strategy('OpenFoldTriangleAttention',lengths,a.planner); strategies=[planner_info['mapped_strategy']]
    from openfold.model.triangular_attention import TriangleAttention
    torch.manual_seed(0)
    model=TriangleAttention(c_in=C,c_hidden=D,no_heads=H,starting=True).eval()
    with torch.no_grad():
        for p in model.parameters(): p.normal_(0,0.02)
    zs=[]; refs=[]
    with torch.no_grad():
        for L in lengths:
            z=np.ascontiguousarray(base[:L,:L,:])
            zs.append(z)
            m=torch.ones(1,L,L)
            refs.append(model(torch.from_numpy(z).unsqueeze(0),m).float().numpy().reshape(L,L,C))
    sd=model.state_dict()
    def w(n): return f32(sd[n]).reshape(-1)
    weights=[w('layer_norm.weight'),w('layer_norm.bias'),w('linear.weight'),
             w('mha.linear_q.weight'),w('mha.linear_k.weight'),w('mha.linear_v.weight'),
             w('mha.linear_g.weight'),w('mha.linear_g.bias'),
             w('mha.linear_o.weight'),w('mha.linear_o.bias')]
    def run_group(zb, mb, N):
        Bb=zb.shape[0]; hdr=struct.pack('<5i',Bb,N,C,H,D)
        blob=bytearray(hdr)
        for arr in [zb.reshape(-1), mb.reshape(-1)] + weights:
            blob.extend(np.ascontiguousarray(arr,dtype=np.float32).tobytes())
        with tempfile.TemporaryDirectory() as td:
            bp=pathlib.Path(td)/'in.bin'; op=pathlib.Path(td)/'out.bin'
            bp.write_bytes(blob)
            r=subprocess.run([str(RUNNER),'--bin',str(bp),'--out',str(op),'--warmup',str(a.warmup),'--iters',str(a.iters)] + (['--direct'] if (a.direct or bool(a.manual_strategy)) else []) ,capture_output=True,text=True)
            if r.returncode!=0:
                raise RuntimeError(f"runner rc={r.returncode} out={r.stdout[-300:]} err={r.stderr[-500:]}")
            meta=json.loads(r.stdout.strip().splitlines()[-1])
            got=np.frombuffer(op.read_bytes(),dtype=np.float32).reshape(Bb,N,N,C).copy()
        return meta, got
    results={}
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
        outs=[None]*len(lengths); max_err=0.0; total_ms=0.0; cold_ms=0.0; min_ms=0.0; used=[]
        for N,ids in groups:
            if strat=='padded_batch':
                zb=np.zeros((len(ids),N,N,C),dtype=np.float32)
                mb=np.zeros((len(ids),N,N),dtype=np.float32)
                for j,i in enumerate(ids):
                    L=lengths[i]; zb[j,:L,:L,:]=zs[i]; mb[j,:L,:L]=1.0
            else:
                zb=np.stack([zs[i] for i in ids],axis=0).astype(np.float32)
                mb=np.ones((len(ids),N,N),dtype=np.float32)
            meta,got=run_group(zb,mb,N)
            used.append({'N':N,'B':len(ids),'primitives':meta.get('interpreter_primitives'),'cold_ms':meta.get('cold_ms'),'steady_median_ms':meta.get('steady_median_ms')})
            total_ms+=float(meta.get('e2e_ms',0.0)); cold_ms+=float(meta.get('cold_ms',0.0)); min_ms+=float(meta.get('steady_min_ms',0.0))
            for j,i in enumerate(ids):
                L=lengths[i]; out=got[j,:L,:L,:]
                outs[i]=out
                max_err=max(max_err,float(np.abs(out-refs[i]).max()))
        results[strat]={'groups':len(groups),'proteins':len(lengths),'max_abs_err':max_err,
                        'validation_ok':int(max_err<=0.05),'group_details':used,
                        'e2e_ms_sum':round(total_ms,4),'steady_median_ms_sum':round(total_ms,4),'steady_min_ms_sum':round(min_ms,4),'cold_ms_sum':round(cold_ms,4)}
    out={'backend':'aclnn','path':('aclnn_manual_same_strategy_baseline' if a.manual_strategy else ('aclnn_direct_baseline' if a.direct else 'kge_aclnn_interpreter')),'module':'OpenFoldTriangleAttention','slice':3,'precision':'fp32',
         'fixture':'features.pkl','residue_lengths':lengths,'c_in':C,'c_hidden':D,'no_heads':H,
         'results':results,'kge_bound':int(bool(a.auto)),'manual_baseline':int(bool(a.manual_strategy)),'manual_strategy':strategies[0] if a.manual_strategy else None,'auto_selected_strategy':(strategies[0] if a.auto else None),'planner':planner_info,'plan_plus_steady_ms':(round(planner_info['cold_plan_ms']+results[strategies[0]]['steady_median_ms_sum'],4) if a.auto else None),'validation_ok':int(all(v['validation_ok'] for v in results.values()))}
    print(json.dumps(out,ensure_ascii=False,indent=2))
    sys.exit(0 if out['validation_ok'] else 1)
if __name__=='__main__': main()
