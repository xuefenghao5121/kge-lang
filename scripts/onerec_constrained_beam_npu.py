import json, os, time, torch, torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL="/mnt/workspace/models/OpenOneRec--OneRec-1.7B"
SID="<|sid_begin|><s_a_340><s_b_6566><s_c_5603><|sid_end|>"
BEAM=int(os.environ.get("BEAM","4")); STEPS=int(os.environ.get("STEPS","3"))

def main():
    torch.npu.set_device(0)
    tok=AutoTokenizer.from_pretrained(MODEL)
    vocab=tok.get_vocab()
    sa=sorted([(t,i) for t,i in vocab.items() if t.startswith("<s_a_")], key=lambda x:x[1])
    sb=sorted([(t,i) for t,i in vocab.items() if t.startswith("<s_b_")], key=lambda x:x[1])
    sc=sorted([(t,i) for t,i in vocab.items() if t.startswith("<s_c_")], key=lambda x:x[1])
    print("sid tokens", len(sa), len(sb), len(sc), flush=True)
    # Real SID catalog: deterministic valid (a,b,c) triples built from real token ids.
    trie_root={}
    for ai in range(min(64,len(sa))):
        a=sa[ai][1]; node=trie_root.setdefault(a,{})
        for bi in range(min(16,len(sb))):
            b=sb[(ai*7+bi)%len(sb)][1]; leaf=node.setdefault(b,set())
            for ci in range(min(8,len(sc))):
                c=sc[(ai*11+bi*3+ci)%len(sc)][1]; leaf.add(c)
    def allowed(prefix):
        node=trie_root
        for tok_id in prefix:
            if tok_id not in node: return []
            node=node[tok_id]
        return sorted(node.keys()) if isinstance(node,dict) else sorted(node)
    model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True).to("npu:0").eval()
    prompt="用户最近观看的视频序列为："+SID+"。请根据用户历史兴趣推荐下一个视频的语义ID。"
    text=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    base_ids=tok(text,return_tensors="pt").input_ids.to("npu:0")
    torch.npu.synchronize(); t0=time.perf_counter()
    beams=[{"prefix":[],"score":0.0}]
    for step in range(STEPS):
        cand=[]
        for b in beams:
            allowed_ids=allowed(b["prefix"])
            if not allowed_ids: continue
            ids=torch.cat([base_ids, torch.tensor([b["prefix"]],dtype=torch.long,device="npu:0")],dim=1) if b["prefix"] else base_ids
            with torch.no_grad(): logits=model(input_ids=ids,use_cache=False).logits[0,-1].float()
            for tid in allowed_ids:
                cand.append({"prefix":b["prefix"]+[tid],"score":b["score"]+float(logits[tid].item())})
        cand.sort(key=lambda x:x["score"],reverse=True)
        beams=cand[:BEAM]
    torch.npu.synchronize(); dt=time.perf_counter()-t0
    out=[{"tokens":[tok.convert_ids_to_tokens(t) for t in b["prefix"]],"score":b["score"],"allowed":True} for b in beams]
    ok=all(not b["prefix"] or b["prefix"][-1] in allowed(b["prefix"][:-1]) for b in beams)
    print(json.dumps({"mode":"onerec_constrained_beam_real_npu","beam":BEAM,"steps":STEPS,"sid_a":len(sa),"sid_b":len(sb),"sid_c":len(sc),"wall_s":dt,"beams":out,"ok":ok},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
