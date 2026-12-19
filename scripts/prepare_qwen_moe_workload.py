import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from safetensors import safe_open

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
BASE_DIR = os.environ.get("QWEN_SCENARIO_BASE", "/mnt/workspace/models/qwen_scenario_workloads/base")
OUT_ROOT = os.environ.get("QWEN_MOE_ROOT", "/mnt/workspace/models/qwen_moe_workload")
K = 1536
INTER = 8960
E = 4
NE = INTER // E
TOP_K = 2048
KV_LEN = 8192
BLOCK_SHIFT = 6
PLAN_CORES = 20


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
    return [int(v) for v in s]


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    rng_req = np.random.RandomState(400)
    raw_req = rng_req.lognormal(0.0, 1.1, 32)
    req_lengths = normalize(raw_req, 1024)
    print("request lengths", req_lengths, flush=True)
    total = sum(req_lengths)
    assert total == 1024
    # Real hidden states from previous Qwen workload preparation.
    hidden_np = np.fromfile(os.path.join(BASE_DIR, "input.bin"), dtype=np.uint16).reshape(-1, K)[:total]
    hidden = torch.from_numpy(hidden_np.astype(np.int16)).view(torch.bfloat16).to("npu:0")
    # Real Qwen2.5 layer0 MLP weights.
    sf = safe_open(os.path.join(MODEL_PATH, "model.safetensors"), framework="pt", device="cpu")
    gate = sf.get_tensor("model.layers.0.mlp.gate_proj.weight").to(torch.bfloat16)
    up = sf.get_tensor("model.layers.0.mlp.up_proj.weight").to(torch.bfloat16)
    down = sf.get_tensor("model.layers.0.mlp.down_proj.weight").to(torch.bfloat16)
    qproj = sf.get_tensor("model.layers.0.self_attn.q_proj.weight").to(torch.bfloat16)

    # Real-weight proxy router: first 4 rows of q_proj as dynamic token router.
    router = qproj[:E].to("npu:0")
    logits = torch.matmul(hidden, router.t()).float()
    route = torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int32)
    counts = [int((route == e).sum()) for e in range(E)]
    print("expert token counts", counts, "max", max(counts), flush=True)

    # Save routing and request layout.
    route.tofile(os.path.join(OUT_ROOT, "route.bin"))
    hidden_np.tofile(os.path.join(OUT_ROOT, "input.bin"))
    with open(os.path.join(OUT_ROOT, "requests.txt"), "w") as f:
        f.write("\n".join(str(x) for x in req_lengths) + "\n")

    # Request offsets and relation counts per (request, expert).
    req_offsets = [0]
    for l in req_lengths:
        req_offsets.append(req_offsets[-1] + l)
    rel_counts = [[0] * E for _ in range(len(req_lengths))]
    for r in range(len(req_lengths)):
        for t in range(req_offsets[r], req_offsets[r + 1]):
            rel_counts[r][int(route[t])] += 1
    rels = []
    for r in range(len(req_lengths)):
        for e in range(E):
            if rel_counts[r][e] > 0:
                rels.append({"req": r, "expert": e, "tokens": rel_counts[r][e], "relation_id": len(rels)})
    print("relations", len(rels), flush=True)

    # Realistic per-relation DSA/TopK sparse descriptor (topk sorted unique KV
    # indices) used by the Host planning layer (shape/tiling/mem planning).
    rng_desc = np.random.RandomState(401)
    desc = np.empty((len(rels), TOP_K), dtype=np.int32)
    for i in range(len(rels)):
        idxs = np.sort(rng_desc.choice(KV_LEN, size=TOP_K, replace=False)).astype(np.int32)
        desc[i] = idxs
    desc.tofile(os.path.join(OUT_ROOT, "desc_indices.bin"))
    with open(os.path.join(OUT_ROOT, "desc_meta.txt"), "w") as f:
        f.write(f"{TOP_K} {KV_LEN} {BLOCK_SHIFT} {PLAN_CORES}\n")

    # Split real MLP weights into E experts and compute per-expert reference
    # output in packed order (original token order filtered by expert).
    with torch.no_grad():
        for e in range(E):
            c0, c1 = e * NE, (e + 1) * NE
            wgate = gate[c0:c1, :]  # [NE, K]
            wup = up[c0:c1, :]
            wdown = down[:, c0:c1]  # [K, NE]
            idx = np.where(route == e)[0]
            x = hidden[torch.tensor(idx, dtype=torch.long, device="npu:0")]
            g = F.linear(x, wgate.to("npu:0"))
            u = F.linear(x, wup.to("npu:0"))
            act = F.silu(g) * u
            y = F.linear(act, wdown.to("npu:0"))
            torch.npu.synchronize()

            d = os.path.join(OUT_ROOT, f"expert_{e}")
            os.makedirs(d, exist_ok=True)
            wgate.t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d, "gate.bin"))
            wup.t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d, "up.bin"))
            wdown.t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d, "down.bin"))
            y.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d, "ref.bin"))
    meta = {
        "model": MODEL_PATH,
        "component": "MoE routed expert MLP (gate/up/SiLU-mul/down), top-1 routing",
        "E": E,
        "K": K,
        "NE": NE,
        "total_tokens": total,
        "request_lengths": req_lengths,
        "desc_topk": TOP_K,
        "desc_kv_len": KV_LEN,
        "desc_block_shift": BLOCK_SHIFT,
        "plan_cores": PLAN_CORES,
        "expert_counts": counts,
        "capacity": max(counts),
        "padding_waste_vs_exact": E * max(counts) / total,
        "relations": rels,
        "num_relations": len(rels),
    }
    with open(os.path.join(OUT_ROOT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: v for k, v in meta.items() if k != "relations"}, indent=2))


if __name__ == "__main__":
    main()
