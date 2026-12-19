import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from safetensors import safe_open

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "/mnt/workspace/models/Qwen2.5-1.5B-Instruct")
BASE_DIR = os.environ.get("QWEN_SCENARIO_BASE", "/mnt/workspace/models/qwen_scenario_workloads/base")
OUT_ROOT = os.environ.get("QWEN_MOE_LONG_ROOT", "/mnt/workspace/models/qwen_moe_long_workload")
TOTAL = int(os.environ.get("TOTAL_TOKENS", "1048576"))
BASE_TOKENS = 1024
CHUNK = int(os.environ.get("CHUNK_TOKENS", "2048"))
K = 1536
INTER = 8960
E = 4
NE = INTER // E
TOP_K = 2048
KV_LEN = TOTAL
BLOCK_SHIFT = 6
PLAN_CORES = 20


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    assert TOTAL % BASE_TOKENS == 0
    reps = TOTAL // BASE_TOKENS

    hidden_base_np = np.fromfile(os.path.join(BASE_DIR, "input.bin"), dtype=np.uint16).reshape(-1, K)[:BASE_TOKENS]

    # Real Qwen2.5 layer0 MLP weights.
    sf = safe_open(os.path.join(MODEL_PATH, "model.safetensors"), framework="pt", device="cpu")
    gate = sf.get_tensor("model.layers.0.mlp.gate_proj.weight").to(torch.bfloat16)
    up = sf.get_tensor("model.layers.0.mlp.up_proj.weight").to(torch.bfloat16)
    down = sf.get_tensor("model.layers.0.mlp.down_proj.weight").to(torch.bfloat16)
    qproj = sf.get_tensor("model.layers.0.self_attn.q_proj.weight").to(torch.bfloat16)

    # Routing for base 1024 tokens then replicate to long sequence.
    torch.npu.set_device(0)
    hb = torch.from_numpy(hidden_base_np.astype(np.int16)).view(torch.bfloat16).to("npu:0")
    router = qproj[:E].to("npu:0")
    route_base = torch.argmax(torch.matmul(hb, router.t()).float(), dim=-1).cpu().numpy().astype(np.int32)
    route_full = np.tile(route_base, reps)
    route_full.tofile(os.path.join(OUT_ROOT, "route.bin"))
    print("route counts", np.bincount(route_full, minlength=E).tolist(), flush=True)

    # Long hidden input: repeat real hidden states to TOTAL tokens.
    hidden_full = np.tile(hidden_base_np, (reps, 1))
    hidden_full.tofile(os.path.join(OUT_ROOT, "input.bin"))
    with open(os.path.join(OUT_ROOT, "requests.txt"), "w") as f:
        f.write(str(TOTAL) + "\n")

    # Chunked (chunk, expert) relations, same order as C++ runner.
    rels = []
    row_off = [0] * E
    for start in range(0, TOTAL, CHUNK):
        counts = np.bincount(route_full[start:start + CHUNK], minlength=E)
        for e in range(E):
            cnt = int(counts[e])
            if cnt > 0:
                rels.append({"chunk": start // CHUNK, "expert": e, "tokens": cnt, "row_off": row_off[e]})
                row_off[e] += cnt
    Q = len(rels)
    print("relations", Q, "row_off", row_off, flush=True)
    assert row_off == np.bincount(route_full, minlength=E).tolist()

    # Per-relation real-size TopK descriptors over 1M KV entries.
    rng = np.random.RandomState(402)
    desc = np.empty((Q, TOP_K), dtype=np.int32)
    for i in range(Q):
        vals = np.unique(rng.randint(0, KV_LEN, size=TOP_K + 256, dtype=np.int32))
        while vals.size < TOP_K:
            vals = np.unique(np.concatenate([vals, rng.randint(0, KV_LEN, size=256, dtype=np.int32)]))
        desc[i] = vals[:TOP_K]
    desc.tofile(os.path.join(OUT_ROOT, "desc_indices.bin"))
    with open(os.path.join(OUT_ROOT, "desc_meta.txt"), "w") as f:
        f.write(f"{TOP_K} {KV_LEN} {BLOCK_SHIFT} {PLAN_CORES} {CHUNK}\n")

    # Expert weights and full reference outputs (bf16 raw).
    counts = np.bincount(route_full, minlength=E).tolist()
    with torch.no_grad():
        for e in range(E):
            c0, c1 = e * NE, (e + 1) * NE
            wgate = gate[c0:c1, :].to("npu:0")
            wup = up[c0:c1, :].to("npu:0")
            wdown = down[:, c0:c1].to("npu:0")
            idx = np.where(route_full == e)[0]
            x_np = hidden_full[idx]
            x = torch.from_numpy(x_np.astype(np.int16)).view(torch.bfloat16).to("npu:0")
            g = F.linear(x, wgate)
            u = F.linear(x, wup)
            act = F.silu(g) * u
            y = F.linear(act, wdown).to(torch.bfloat16).contiguous()
            torch.npu.synchronize()
            d = os.path.join(OUT_ROOT, f"expert_{e}")
            os.makedirs(d, exist_ok=True)
            gate[c0:c1, :].t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d, "gate.bin"))
            up[c0:c1, :].t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d, "up.bin"))
            down[:, c0:c1].t().contiguous().view(torch.uint16).cpu().numpy().tofile(os.path.join(d, "down.bin"))
            y.view(torch.uint16).cpu().numpy().tofile(os.path.join(d, "ref.bin"))
            print(f"expert {e} count={counts[e]} done", flush=True)
            del x, g, u, act, y
            torch.npu.empty_cache()

    meta = {
        "model": MODEL_PATH,
        "component": "MoE long-sequence routed expert MLP + DSA TopK Host planning",
        "E": E,
        "K": K,
        "NE": NE,
        "total_tokens": TOTAL,
        "chunk_tokens": CHUNK,
        "request_lengths": [TOTAL],
        "expert_counts": counts,
        "capacity": max(counts),
        "padding_waste_vs_exact": E * max(counts) / TOTAL,
        "desc_topk": TOP_K,
        "desc_kv_len": KV_LEN,
        "desc_block_shift": BLOCK_SHIFT,
        "plan_cores": PLAN_CORES,
        "num_relations": Q,
    }
    with open(os.path.join(OUT_ROOT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
