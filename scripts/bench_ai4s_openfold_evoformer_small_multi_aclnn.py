#!/usr/bin/env python3
"""EvoformerSmallStack multi-protein ACLNN validation with batch+mask."""
import argparse, json, pathlib, pickle, struct, subprocess, sys, tempfile, types
import numpy as np, torch
ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNNER=ROOT/"cpp/adapters/ai4s/kge_evoformer_small_runner"
def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m=types.ModuleType('attn_core_inplace_cuda');m.forward=1;m.backward=2;sys.modules['attn_core_inplace_cuda']=m
def fixture_base(fx,N,cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32);mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    return np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz].astype(np.float32)
def choose_auto_strategy(module,lengths,planner_path):
    cmd=[planner_path,"--module",module,"--lengths",",".join(map(str,lengths)),"--repeat","100"]
    r=subprocess.run(cmd,capture_output=True,text=True)
    if r.returncode!=0: raise RuntimeError(f"planner failed: {r.stdout[-300:]} {r.stderr[-500:]}")
    d=json.loads(r.stdout.strip().splitlines()[-1]); d["mapped_strategy"]={"individual":"individual","grouped":"grouped_by_length","padded":"padded_batch"}[d["strategy"]]; return d
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--openfold-source',default='');ap.add_argument('--fixture',required=True);ap.add_argument('--warmup',type=int,default=2);ap.add_argument('--iters',type=int,default=5);ap.add_argument('--direct',action='store_true');ap.add_argument('--lengths',default='59,59,48,48,32,32');ap.add_argument('--auto',action='store_true');ap.add_argument('--planner',default=str(ROOT/'cpp/adapters/ai4s/openfold_kge_planner_cli'));ap.add_argument('--manual-strategy',default='',choices=['','individual','grouped','grouped_by_length','padded','padded_batch']);a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub()
    from openfold.model.primitives import LayerNorm, Linear
    class SmallStack(torch.nn.Module):
        def __init__(self,C,Ch):
            super().__init__();self.ln0=LayerNorm(C);self.ln1=LayerNorm(C)
            self.q=Linear(C,C,bias=False);self.k=Linear(C,C,bias=False);self.v=Linear(C,C,bias=False)
            self.o=Linear(C,C,bias=True);self.fc1=Linear(C,Ch,bias=True);self.fc2=Linear(Ch,C,bias=True)
        def forward(self,z,mask=None):
            B,N,_,C=z.shape;x=self.ln0(z)
            q=self.q(x).reshape(B*N,N,C);k=self.k(x).reshape(B*N,N,C);v=self.v(x).reshape(B*N,N,C)
            sc=torch.matmul(q/(C**0.5),k.transpose(-1,-2))
            if mask is not None:
                # mask [B,N,N] -> bias per batch row i and key j, broadcast over query
                bias=(1e9*(mask-1.0)).reshape(B*N,1,N)
                sc=sc+bias
            pr=torch.softmax(sc,dim=-1);ctx=torch.matmul(pr,v).reshape(B,N,N,C)
            p1=z+self.o(ctx);y=self.ln1(p1);return p1+self.fc2(torch.relu(self.fc1(y)))
    fx=pickle.load(open(a.fixture,'rb'));Nf=int(fx['aatype'].shape[0]);C,Ch=16,8;base=fixture_base(fx,Nf,C)
    lengths=[int(x) for x in a.lengths.split(',') if int(x)>0];maxlen=max(lengths)
    planner_info=None; strategies=['individual','grouped_by_length','padded_batch']
    if a.manual_strategy:
        if a.auto: raise RuntimeError('--auto and --manual-strategy are mutually exclusive')
        strategies=[{'grouped':'grouped_by_length','padded':'padded_batch'}.get(a.manual_strategy,a.manual_strategy)]
    if a.auto:
        if a.direct: raise RuntimeError('--auto and --direct are mutually exclusive')
        planner_info=choose_auto_strategy('EvoformerSmallStack',lengths,a.planner); strategies=[planner_info['mapped_strategy']]
    torch.manual_seed(0);model=SmallStack(C,Ch).eval()
    with torch.no_grad():
        for p in model.parameters(): p.normal_(0,0.02)
    zs=[];refs=[]
    with torch.no_grad():
        for L in lengths:
            z=np.ascontiguousarray(base[:L,:L,:]);zs.append(z)
            refs.append(model(torch.from_numpy(z).unsqueeze(0),torch.ones(1,L,L)).float().numpy().reshape(L,L,C))
    sd=model.state_dict()
    def f32(t): return np.ascontiguousarray(t.detach().float().cpu().numpy(),dtype=np.float32).reshape(-1)
    weights=[f32(sd['ln0.weight']),f32(sd['ln0.bias']),f32(sd['ln1.weight']),f32(sd['ln1.bias']),
             f32(sd['q.weight']),f32(sd['k.weight']),f32(sd['v.weight']),f32(sd['o.weight']),f32(sd['o.bias']),
             f32(sd['fc1.weight']),f32(sd['fc1.bias']),f32(sd['fc2.weight']),f32(sd['fc2.bias'])]
    def run_group(zb,mb,N):
        B=zb.shape[0];blob=bytearray(struct.pack('<4i',B,N,C,Ch))
        for arr in [zb.reshape(-1),mb.reshape(-1)]+weights: blob.extend(np.ascontiguousarray(arr,dtype=np.float32).tobytes())
        with tempfile.TemporaryDirectory() as td:
            bp=pathlib.Path(td)/'in.bin';op=pathlib.Path(td)/'out.bin';bp.write_bytes(blob)
            r=subprocess.run([str(RUNNER),'--bin',str(bp),'--out',str(op),'--warmup',str(a.warmup),'--iters',str(a.iters)] + (['--direct'] if (a.direct or bool(a.manual_strategy)) else []) ,capture_output=True,text=True)
            if r.returncode!=0: raise RuntimeError(f"rc={r.returncode} {r.stdout[-300:]} {r.stderr[-500:]}")
            meta=json.loads(r.stdout.strip().splitlines()[-1]);got=np.frombuffer(op.read_bytes(),dtype=np.float32).reshape(B,N,N,C).copy()
        return meta,got
    results={}
    for strat in strategies:
        if strat=='individual': groups=[(L,[i]) for i,L in enumerate(lengths)]
        elif strat=='grouped_by_length':
            d={}
            for i,L in enumerate(lengths): d.setdefault(L,[]).append(i)
            groups=[(L,ids) for L,ids in sorted(d.items())]
        else: groups=[(maxlen,list(range(len(lengths))))]
        maxerr=0.0;total=0.0;cold=0.0;mint=0.0;used=[]
        for N,ids in groups:
            if strat=='padded_batch':
                zb=np.zeros((len(ids),N,N,C),dtype=np.float32);mb=np.zeros((len(ids),N,N),dtype=np.float32)
                for j,i in enumerate(ids):
                    L=lengths[i];zb[j,:L,:L,:]=zs[i];mb[j,:L,:L]=1.0
            else:
                zb=np.stack([zs[i] for i in ids],axis=0).astype(np.float32);mb=np.ones((len(ids),N,N),dtype=np.float32)
            meta,got=run_group(zb,mb,N);total+=float(meta.get('e2e_ms',0.0));cold+=float(meta.get('cold_ms',0.0));mint+=float(meta.get('steady_min_ms',0.0));used.append({'N':N,'B':len(ids),'primitives':meta.get('interpreter_primitives'),'cold_ms':meta.get('cold_ms'),'steady_median_ms':meta.get('steady_median_ms')})
            for j,i in enumerate(ids):
                L=lengths[i];maxerr=max(maxerr,float(np.abs(got[j,:L,:L,:]-refs[i]).max()))
        results[strat]={'groups':len(groups),'proteins':len(lengths),'max_abs_err':maxerr,'validation_ok':int(maxerr<=0.05),'group_details':used,'e2e_ms_sum':round(total,4),'steady_median_ms_sum':round(total,4),'steady_min_ms_sum':round(mint,4),'cold_ms_sum':round(cold,4)}
    out={'backend':'aclnn','path':('aclnn_manual_same_strategy_baseline' if a.manual_strategy else ('aclnn_direct_baseline' if a.direct else 'kge_aclnn_interpreter')),'module':'EvoformerSmallStack','precision':'fp32','fixture':'features.pkl','residue_lengths':lengths,'C':C,'Ch':Ch,'results':results,'kge_bound':int(bool(a.auto)),'manual_baseline':int(bool(a.manual_strategy)),'manual_strategy':strategies[0] if a.manual_strategy else None,'auto_selected_strategy':(strategies[0] if a.auto else None),'planner':planner_info,'plan_plus_steady_ms':(round(planner_info['cold_plan_ms']+results[strategies[0]]['steady_median_ms_sum'],4) if a.auto else None),'validation_ok':int(all(v['validation_ok'] for v in results.values()))}
    print(json.dumps(out,ensure_ascii=False,indent=2));sys.exit(0 if out['validation_ok'] else 1)
if __name__=='__main__': main()
