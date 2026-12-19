import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
OUT_ROOT = os.environ.get("QWEN_SCENARIO_ROOT", "/mnt/workspace/models/qwen_scenario_workloads")
TOTAL = int(os.environ.get("TOTAL_TOKENS", "1024"))
DEVICE = "npu:0"


def normalize(raw, total):
    raw = np.asarray(raw, dtype=float)
    x = raw / raw.sum() * total
    s = np.maximum(1, np.floor(x).astype(int))
    diff = total - int(s.sum())
    frac = x - s
    order = np.argsort(-frac)
    i = 0
    while diff > 0:
        s[order[i % len(s)]] += 1
        diff -= 1
        i += 1
    while diff < 0:
        j = int(np.argmax(s))
        if s[j] <= 1:
            break
        dec = min(-diff, s[j] - 1)
        s[j] -= dec
        diff += dec
    return s.tolist()


def scenario_specs():
    rng = [np.random.RandomState(100 + i) for i in range(10)]
    raw_cb = np.concatenate([
        rng[2].randint(1, 8, 16),
        rng[2].randint(32, 96, 8),
        rng[2].randint(128, 257, 8),
    ])
    specs = [
        ("dsa_topk", 128, rng[0].choice([2, 4, 8, 16, 32, 64], size=128, p=[0.25, 0.25, 0.2, 0.15, 0.1, 0.05]),
         "稀疏注意力 DSA/Indexer：每个 query/head 的可变 TopK 关系大小"),
        ("moe_routing", 64, rng[1].choice([1, 2, 4, 8, 16, 32, 64], size=64, p=[0.22, 0.2, 0.18, 0.15, 0.12, 0.08, 0.05]),
         "MoE 动态路由：每个 expert 收到的 token 数不均"),
        ("continuous_batching", 32, raw_cb,
         "Continuous Batching：prefill/decode 混跑，请求长度动态变化"),
        ("speculative_decoding", 64, rng[3].randint(1, 33, 64),
         "投机解码/Beam/Best-of-N：各分支长度/树深度不同"),
        ("multimodal_varres", 16, rng[4].choice([16, 32, 64, 128, 256, 384], size=16, p=[0.2, 0.2, 0.2, 0.15, 0.15, 0.1]),
         "多模态/变分辨率：每张图/图块视觉 token 数不同"),
        ("rag_rerank", 64, rng[5].randint(2, 65, 64),
         "RAG/Embedding/Rerank：变长文档/chunk 批量推理"),
        ("multi_agent_cfg", 48, rng[6].randint(4, 65, 48),
         "多 Agent/工具调用/约束解码：会话/分支动态长度"),
        ("diffusion_dit", 32, rng[7].randint(8, 97, 32),
         "Diffusion/DiT/视频：每步 tile/CFG 分支大小不同"),
        ("recsys_sparse", 64, rng[8].randint(2, 49, 64),
         "推荐/多任务/稀疏特征：候选组/任务塔动态长度"),
        ("gnn_asr", 96, rng[9].randint(1, 65, 96),
         "GNN/不规则计算/流式 ASR：ragged 节点块/音频 chunk"),
    ]
    out = []
    for name, q, raw, desc in specs:
        sizes = normalize(raw, TOTAL)
        assert len(sizes) == q and sum(sizes) == TOTAL and min(sizes) >= 1
        max_m = max(sizes)
        out.append({
            "name": name,
            "description": desc,
            "Q": q,
            "sizes": sizes,
            "total_tokens": sum(sizes),
            "min_size": min(sizes),
            "max_size": max_m,
            "padded_rows": q * max_m,
            "padding_waste": q * max_m / sum(sizes),
        })
    return out


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    base_dir = os.path.join(OUT_ROOT, "base")
    os.makedirs(base_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    torch.npu.set_device(0)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
    ).to(DEVICE)
    model.eval()

    base_text = (
        "稀疏注意力通过选择 TopK 个最相关的历史 KV 块计算注意力以降低长上下文成本。"
        "MoE 动态路由中 token 到 expert 的分配随输入变化。"
        "关系级 Host 编排让每条独立关系并行完成 InferShape、Tiling、内存规划与异步下发。"
    )
    ids = []
    while len(ids) < TOTAL:
        ids.extend(tokenizer(base_text, add_special_tokens=False).input_ids)
    ids = ids[:TOTAL]
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    gate_mod = model.model.layers[0].mlp.gate_proj
    captured = {}

    def capture(module, inputs, output):
        captured["x"] = inputs[0].detach()

    handle = gate_mod.register_forward_hook(capture)
    with torch.no_grad():
        _ = model.model(input_ids=input_ids, use_cache=False)
    handle.remove()
    hidden = captured["x"][0].to(torch.bfloat16).contiguous()
    weight = gate_mod.weight.detach().to(torch.bfloat16).contiguous()
    weight_t = weight.t().contiguous()
    with torch.no_grad():
        ref = F.linear(hidden, weight).to(torch.bfloat16).contiguous()
    torch.npu.synchronize()

    def raw_u16(t):
        return t.detach().contiguous().view(torch.uint16).cpu().numpy()

    input_path = os.path.join(base_dir, "input.bin")
    weight_path = os.path.join(base_dir, "weight.bin")
    ref_path = os.path.join(base_dir, "ref.bin")
    raw_u16(hidden).tofile(input_path)
    raw_u16(weight_t).tofile(weight_path)
    raw_u16(ref).tofile(ref_path)
    base_meta = {
        "model": MODEL_PATH,
        "op": "model.layers[0].mlp.gate_proj",
        "dtype": "bfloat16",
        "total_tokens": TOTAL,
        "K": int(weight.shape[1]),
        "N": int(weight.shape[0]),
        "input_file": input_path,
        "weight_file": weight_path,
        "ref_file": ref_path,
    }
    with open(os.path.join(base_dir, "meta.json"), "w") as f:
        json.dump(base_meta, f, indent=2)

    all_meta = []
    for spec in scenario_specs():
        d = os.path.join(OUT_ROOT, spec["name"])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "sizes.txt"), "w") as f:
            f.write("\n".join(str(x) for x in spec["sizes"]) + "\n")
        for fn, src in (("input.bin", input_path), ("weight.bin", weight_path), ("ref.bin", ref_path)):
            dst = os.path.join(d, fn)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)
        meta = {k: v for k, v in spec.items() if k != "sizes"}
        meta["sizes_file"] = os.path.join(d, "sizes.txt")
        meta["workload_dir"] = d
        meta["K"] = base_meta["K"]
        meta["N"] = base_meta["N"]
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        all_meta.append(meta)
        print(f"{spec['name']:22s} Q={spec['Q']:3d} sum={spec['total_tokens']:4d} "
              f"min={spec['min_size']:3d} max={spec['max_size']:3d} "
              f"padded={spec['padded_rows']:5d} waste={spec['padding_waste']:.2f}x")
    with open(os.path.join(OUT_ROOT, "scenarios_meta.json"), "w") as f:
        json.dump(all_meta, f, indent=2)


if __name__ == "__main__":
    main()
