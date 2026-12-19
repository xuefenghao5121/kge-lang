import json, os, numpy as np, torch, torch.nn.functional as F, torch_npu
from safetensors import safe_open
MODEL=os.environ.get("QWEN_MODEL_PATH","/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
BASE=os.environ.get("QWEN_SCENARIO_BASE","/mnt/workspace/models/qwen_scenario_workloads/base")
LONG=os.environ.get("SRC_LONG_ROOT","/mnt/workspace/models/qwen_moe_long_workload")
OUT=os.environ.get("QWEN_MULTITOWER_ROOT","/mnt/workspace/models/qwen_multitower_workload")
K=1536; INTER=8960; E=3; NE=2240; TOTAL=1048576; CHUNK=512; TOP_K=2048; KV_LEN=TOTAL; SHIFT=6; CORES=20

def main():
    os.makedirs(OUT, exist_ok=True)
    hb_np=np.fromfile(os.path.join(BASE,"input.bin"),dtype=np.uint16).reshape(-1,K)[:1024]
    sf=safe_open(os.path.join(MODEL,"model.safetensors"),framework="pt",device="cpu")
    qrows=sf.get_tensor("model.layers.0.self_attn.q_proj.weight").to(torch.bfloat16)[:E]
    layers=[]
    for t in range(E):
        layers.append((
            sf.get_tensor(f"model.layers.{t}.mlp.gate_proj.weight").to(torch.bfloat16),
            sf.get_tensor(f"model.layers.{t}.mlp.up_proj.weight").to(torch.bfloat16),
            sf.get_tensor(f"model.layers.{t}.mlp.down_proj.weight").to(torch.bfloat16),
        ))
    torch.npu.set_device(0)
    hb=torch.from_numpy(hb_np.astype(np.int16)).view(torch.bfloat16).to("npu:0")
    route_base=torch.argmax(torch.matmul(hb,qrows.to("npu:0").t()).float(),dim=-1).cpu().numpy().astype(np.int32)
    route=np.tile(route_base,TOTAL//1024)
    route.tofile(os.path.join(OUT,"route.bin"))
    counts=np.bincount(route,minlength=E).tolist()
    with open(os.path.join(OUT,"requests.txt"),"w") as f: f.write(str(TOTAL)+"\n")
    if os.path.lexists(os.path.join(OUT,"input.bin")): os.remove(os.path.join(OUT,"input.bin"))
    os.symlink(os.path.join(LONG,"input.bin"),os.path.join(OUT,"input.bin"))
    hidden=np.fromfile(os.path.join(LONG,"input.bin"),dtype=np.uint16).reshape(-1,K)
    # Relations chunk512 x towers
    rels=[]
    for start in range(0,TOTAL,CHUNK):
        rc=np.bincount(route[start:start+CHUNK],minlength=E)
        for e in range(E):
            if rc[e]>0: rels.append((start//CHUNK,e,int(rc[e])))
    Q=len(rels)
    rng=np.random.RandomState(404); desc=np.empty((Q,TOP_K),dtype=np.int32)
    for i in range(Q):
        vals=np.unique(rng.randint(0,KV_LEN,size=TOP_K+256,dtype=np.int32))
        while vals.size<TOP_K:
            vals=np.unique(np.concatenate([vals,rng.randint(0,KV_LEN,size=256,dtype=np.int32)]))
        desc[i]=vals[:TOP_K]
    desc.tofile(os.path.join(OUT,"desc_indices.bin"))
    with open(os.path.join(OUT,"desc_meta.txt"),"w") as f: f.write(f"{TOP_K} {KV_LEN} {SHIFT} {CORES} {CHUNK}\n")
    with torch.no_grad():
        for t in range(E):
            gate,up,down=layers[t]
            c0,c1=t*NE,(t+1)*NE
            wg=gate[c0:c1,:].to("npu:0"); wu=up[c0:c1,:].to("npu:0"); wd=down[:,c0:c1].to("npu:0")
            idx=np.where(route==t)[0]
            x=torch.from_numpy(hidden[idx].astype(np.int16)).view(torch.bfloat16).to("npu:0")
            g=F.linear(x,wg); u=F.linear(x,wu); act=F.silu(g)*u; y=F.linear(act,wd).to(torch.bfloat16).contiguous()
            torch.npu.synchronize()
            d=os.path.join(OUT,f"expert_{t}"); os.makedirs(d,exist_ok=True)
            wg.t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d,"gate.bin"))
            wu.t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d,"up.bin"))
            wd.t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d,"down.bin"))
            y.view(torch.uint16).cpu().numpy().tofile(os.path.join(d,"ref.bin"))
            print("tower",t,"count",counts[t],"done",flush=True)
            del x,g,u,act,y; torch.npu.empty_cache()
    meta={"component":"multi-tower MLP (3 towers, real Qwen layer0/1/2 weight slices)","E":E,"K":K,"NE":NE,"total_tokens":TOTAL,"chunk_tokens":CHUNK,"request_lengths":[TOTAL],"expert_counts":counts,"capacity":max(counts),"padding_waste_vs_exact":E*max(counts)/TOTAL,"num_relations":Q,"desc_topk":TOP_K,"desc_kv_len":KV_LEN}
    with open(os.path.join(OUT,"meta.json"),"w") as f: json.dump(meta,f,indent=2)
    print(json.dumps(meta),flush=True)
if __name__=="__main__": main()
