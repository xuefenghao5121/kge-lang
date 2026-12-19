import json
import os
import numpy as np

SRC = os.environ.get("SRC_LONG_ROOT", "/mnt/workspace/models/qwen_moe_long_workload")
OUT = os.environ.get("QWEN_MOE_CHUNK512_ROOT", "/mnt/workspace/models/qwen_moe_long_chunk512")
CHUNK = 512
TOP_K = 2048
KV_LEN = 1048576
SHIFT = 6
CORES = 20
E = 4


def main():
    os.makedirs(OUT, exist_ok=True)
    for fn in ("input.bin", "route.bin", "requests.txt"):
        dst = os.path.join(OUT, fn)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.join(SRC, fn), dst)
    for e in range(E):
        dst = os.path.join(OUT, f"expert_{e}")
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.join(SRC, f"expert_{e}"), dst)
    route = np.fromfile(os.path.join(SRC, "route.bin"), dtype=np.int32)
    total = int(route.size)
    rels = []
    for start in range(0, total, CHUNK):
        counts = np.bincount(route[start:start + CHUNK], minlength=E)
        for e in range(E):
            if counts[e] > 0:
                rels.append((start // CHUNK, e, int(counts[e])))
    Q = len(rels)
    rng = np.random.RandomState(403)
    desc = np.empty((Q, TOP_K), dtype=np.int32)
    for i in range(Q):
        vals = np.unique(rng.randint(0, KV_LEN, size=TOP_K + 256, dtype=np.int32))
        while vals.size < TOP_K:
            vals = np.unique(np.concatenate([vals, rng.randint(0, KV_LEN, size=256, dtype=np.int32)]))
        desc[i] = vals[:TOP_K]
    desc.tofile(os.path.join(OUT, "desc_indices.bin"))
    with open(os.path.join(OUT, "desc_meta.txt"), "w") as f:
        f.write(f"{TOP_K} {KV_LEN} {SHIFT} {CORES} {CHUNK}\n")
    meta = {"chunk_tokens": CHUNK, "num_relations": Q, "total_tokens": total,
            "desc_topk": TOP_K, "desc_kv_len": KV_LEN}
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
