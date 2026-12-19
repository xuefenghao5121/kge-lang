import json, os, numpy as np, torch, torch_npu
from transformers import AutoTokenizer
from safetensors import safe_open
MODEL="/mnt/workspace/models/OpenOneRec--OneRec-1.7B"
OUT=os.environ.get("ONEREC_BEAM_ROOT","/mnt/workspace/models/onerec_beam_workload")
H=2048; Q=256; S=4
def main():
    os.makedirs(OUT,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(MODEL); vocab=tok.get_vocab()
    sa=sorted([i for t,i in vocab.items() if t.startswith("<s_a_")],key=lambda x:x); sa.sort()
    sb=sorted([i for t,i in vocab.items() if t.startswith("<s_b_")]); sc=sorted([i for t,i in vocab.items() if t.startswith("<s_c_")])
    edges=[]; children={}; next_node=1
    def add_edge(parent, tok_id):
        nonlocal next_node
        child=next_node; next_node+=1
        edges.append((parent, tok_id, child)); children.setdefault(parent,[]).append((tok_id,child))
        return child
    a_nodes=[]
    for i in range(64):
        an=add_edge(0,sa[i]); a_nodes.append((sa[i],an))
        for j in range(16):
            b_id=sb[(i*7+j)%len(sb)]; bn=add_edge(an,b_id)
            for k in range(8):
                c_id=sc[(i*11+j*3+k)%len(sc)]; add_edge(bn,c_id)
    # branches: mix depth 0/1/2 prefixes
    branches=[]; prefix_nodes=[]
    for q in range(Q):
        typ=q%3
        if typ==0: branches.append((q,[],0))
        elif typ==1:
            tokid,an=a_nodes[(q//3)%len(a_nodes)]; branches.append((q,[tokid],an))
        else:
            i=(q//3)%len(a_nodes); tokid,an=a_nodes[i]; bl=children[an]; bid,bn=bl[(q//5)%len(bl)]; branches.append((q,[tokid,bid],bn))
    with open(os.path.join(OUT,"trie_edges.txt"),"w") as f:
        for p,t,c in edges: f.write(f"{p} {t} {c}\n")
    with open(os.path.join(OUT,"branches.txt"),"w") as f:
        for q,pref,node in branches: f.write(f"{q} {node} "+" ".join(map(str,pref))+"\n")
    sf=safe_open(os.path.join(MODEL,"model-00000-of-00001.safetensors"),framework="pt",device="cpu")
    emb=sf.get_tensor("model.embed_tokens.weight")
    lmh=sf.get_tensor("lm_head.weight")
    idx=[sa[i%64] for i in range(Q)]
    hid=emb[torch.tensor(idx)].to(torch.bfloat16).contiguous()
    hid.view(torch.uint16).cpu().numpy().tofile(os.path.join(OUT,"hidden.bin"))
    wt=lmh.to(torch.bfloat16).t().contiguous()
    wt.view(torch.uint16).cpu().numpy().tofile(os.path.join(OUT,"weight.bin"))
    torch.npu.set_device(0)
    hs=hid[:S].to("npu:0"); w=lmh.to("npu:0")
    ref=torch.matmul(hs, w.t()).to(torch.bfloat16).contiguous()
    torch.npu.synchronize()
    ref.view(torch.uint16).cpu().numpy().tofile(os.path.join(OUT,"ref.bin"))
    meta={"Q":Q,"H":H,"V":int(lmh.shape[0]),"S":S,"num_edges":len(edges),"num_branches":Q}
    json.dump(meta,open(os.path.join(OUT,"meta.json"),"w"),indent=2)
    print(json.dumps(meta),flush=True)
if __name__=="__main__": main()
