#!/usr/bin/env python3
"""Real OpenFold-primitive EvoformerSmallStack ACLNN validation (fixture N=59)."""
import argparse, json, pathlib, pickle, struct, subprocess, sys, tempfile, types
import numpy as np, torch

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNNER=ROOT/"cpp/adapters/ai4s/kge_evoformer_small_runner"

def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m=types.ModuleType('attn_core_inplace_cuda');m.forward=1;m.backward=2;sys.modules['attn_core_inplace_cuda']=m

def fixture_base(fx,N,cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32)
    mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    return np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),
                           np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz].astype(np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--openfold-source',default='')
    ap.add_argument('--fixture',required=True)
    ap.add_argument('--direct',action='store_true')
    ap.add_argument('--warmup',type=int,default=2)
    ap.add_argument('--iters',type=int,default=5)
    ap.add_argument('--out-json',default='')
    a=ap.parse_args()
    if a.openfold_source: sys.path.insert(0,a.openfold_source)
    stub()
    from openfold.model.primitives import LayerNorm, Linear
    class SmallStack(torch.nn.Module):
        def __init__(self,C,Ch):
            super().__init__()
            self.ln0=LayerNorm(C); self.ln1=LayerNorm(C)
            self.q=Linear(C,C,bias=False); self.k=Linear(C,C,bias=False); self.v=Linear(C,C,bias=False)
            self.o=Linear(C,C,bias=True); self.fc1=Linear(C,Ch,bias=True); self.fc2=Linear(Ch,C,bias=True)
        def forward(self,z):
            B,N,_,C=z.shape
            x=self.ln0(z)
            q=self.q(x).reshape(B*N,N,C); k=self.k(x).reshape(B*N,N,C); v=self.v(x).reshape(B*N,N,C)
            sc=torch.matmul(q/ (C**0.5), k.transpose(-1,-2))
            pr=torch.softmax(sc,dim=-1)
            ctx=torch.matmul(pr,v).reshape(B,N,N,C)
            a=self.o(ctx); p1=z+a
            y=self.ln1(p1); p5=self.fc2(torch.relu(self.fc1(y)))
            return p1+p5
    fx=pickle.load(open(a.fixture,'rb')); N=int(fx['aatype'].shape[0])
    B,C,Ch=1,16,8
    z=np.ascontiguousarray(fixture_base(fx,N,C))
    torch.manual_seed(0)
    model=SmallStack(C,Ch).eval()
    with torch.no_grad():
        for p in model.parameters(): p.normal_(0,0.02)
        ref=model(torch.from_numpy(z).unsqueeze(0)).float().numpy().reshape(-1)
    def f32(t): return np.ascontiguousarray(t.detach().float().cpu().numpy(),dtype=np.float32).reshape(-1)
    sd=model.state_dict()
    arrays=[z.reshape(-1),np.ones(B*N*N,dtype=np.float32),f32(sd['ln0.weight']),f32(sd['ln0.bias']),f32(sd['ln1.weight']),f32(sd['ln1.bias']),
            f32(sd['q.weight']),f32(sd['k.weight']),f32(sd['v.weight']),
            f32(sd['o.weight']),f32(sd['o.bias']),f32(sd['fc1.weight']),f32(sd['fc1.bias']),
            f32(sd['fc2.weight']),f32(sd['fc2.bias'])]
    blob=bytearray(struct.pack('<4i',B,N,C,Ch))
    for arr in arrays: blob.extend(np.ascontiguousarray(arr,dtype=np.float32).tobytes())
    with tempfile.TemporaryDirectory() as td:
        bp=pathlib.Path(td)/'in.bin'; op=pathlib.Path(td)/'out.bin'; bp.write_bytes(blob)
        r=subprocess.run([str(RUNNER),'--bin',str(bp),'--out',str(op),'--warmup',str(a.warmup),'--iters',str(a.iters)] + (['--direct'] if a.direct else []),capture_output=True,text=True)
        if r.returncode!=0:
            print(r.stdout); print(r.stderr); sys.exit(1)
        meta=json.loads(r.stdout.strip().splitlines()[-1])
        got=torch.frombuffer(op.read_bytes(),dtype=torch.float32).clone()
    exp=torch.from_numpy(ref)
    err=float((got-exp).abs().max())
    meta.update({'precision':'fp32','fixture':'features.pkl','residues':N,'C':C,'Ch':Ch,
                 'reference_max_abs_err':err,'validation_ok':int(err<=0.05),
                 'reference':'OpenFold-primitive SmallStack CPU'})
    if a.out_json: json.dump(meta,open(a.out_json,'w'),indent=2)
    print(json.dumps(meta,ensure_ascii=False))
    sys.exit(0 if meta['validation_ok'] else 1)
if __name__=='__main__': main()
