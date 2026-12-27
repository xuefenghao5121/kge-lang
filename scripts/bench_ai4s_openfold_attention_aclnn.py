#!/usr/bin/env python3
"""Slice 1: validate minimal TriangleAttention ScenarioPlan ACLNN runner vs PyTorch reference."""
import json, math, subprocess, sys, tempfile, pathlib
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "cpp/adapters/ai4s/kge_triangle_attention_runner"

def mat_w(n, s):
    return torch.tensor([[s*(i*n+j+1) for j in range(n)] for i in range(n)], dtype=torch.float32)

def ref():
    B=H=N=1; D=C=4
    z=torch.tensor([0.1*(i+1) for i in range(C)], dtype=torch.float32).reshape(B,N,N,C)
    gamma=torch.ones(C); beta=torch.zeros(C)
    x=torch.nn.functional.layer_norm(z,(C,),gamma,beta,1e-5)
    q=x@mat_w(C,0.01).T + torch.tensor([0.01]*C)
    k=x@mat_w(C,0.02).T + torch.tensor([0.02]*C)
    v=x@mat_w(C,0.03).T + torch.tensor([0.03]*C)
    qh=q.reshape(B,N,H,D).permute(0,2,1,3)
    kh=k.reshape(B,N,H,D).permute(0,2,3,1)
    vh=v.reshape(B,N,H,D).permute(0,2,1,3)
    scores=(qh@kh)/math.sqrt(D)
    attn=torch.softmax(scores,dim=-1)
    ctx=(attn@vh).permute(0,2,1,3).reshape(B,N,N,C)
    out=ctx@mat_w(C,0.01).T + torch.tensor([0.04]*C)
    return (out+z).reshape(-1)

def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        out=pathlib.Path(td)/"out.bin"
        r=subprocess.run([str(RUNNER),"--out",str(out)],capture_output=True,text=True)
        if r.returncode!=0:
            print(r.stdout); print(r.stderr); sys.exit(1)
        meta=json.loads(r.stdout.strip().splitlines()[-1])
        got=torch.frombuffer(out.read_bytes(),dtype=torch.float32).clone()
    exp=ref()
    err=(got-exp).abs().max().item()
    meta.update({"precision":"fp32","validation_max_err":err,"validation_ok":int(err<=1e-4),"reference":"torch_cpu_n1h1_simplified"})
    print(json.dumps(meta,ensure_ascii=False))
    sys.exit(0 if meta["validation_ok"] else 1)
if __name__=="__main__": main()
