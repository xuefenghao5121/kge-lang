import json
import os

import numpy as np

BASE_DIR = os.environ.get("QWEN_SCENARIO_BASE", "/mnt/workspace/models/qwen_scenario_workloads/base")
OUT_ROOT = os.environ.get("QWEN_GROUPED_ROOT", "/mnt/workspace/models/qwen_grouped_workload")
K = 1536
FULL_N = 8960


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


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    inp = np.fromfile(os.path.join(BASE_DIR, "input.bin"), dtype=np.uint16).reshape(-1, K)
    weight = np.fromfile(os.path.join(BASE_DIR, "weight.bin"), dtype=np.uint16).reshape(K, FULL_N)
    ref = np.fromfile(os.path.join(BASE_DIR, "ref.bin"), dtype=np.uint16).reshape(-1, FULL_N)

    rng = [np.random.RandomState(300 + i) for i in range(3)]
    specs = [
        ("video_tower", 24, 512, 0, 4096,
         rng[0].choice([4, 8, 16, 32, 64], size=24, p=[0.2, 0.25, 0.25, 0.2, 0.1])),
        ("ad_tower", 16, 256, 4096, 6912,
         rng[1].randint(2, 33, 16)),
        ("product_tower", 8, 256, 6912, 8960,
         rng[2].choice([4, 8, 16, 32, 64, 128], size=8, p=[0.2, 0.2, 0.2, 0.15, 0.15, 0.1])),
    ]
    manifest_lines = []
    all_meta = []
    for name, q, total, c0, c1, raw in specs:
        n = c1 - c0
        sizes = normalize(raw, total)
        assert len(sizes) == q and sum(sizes) == total
        d = os.path.join(OUT_ROOT, name)
        os.makedirs(d, exist_ok=True)
        inp[:total].astype(np.uint16).tofile(os.path.join(d, "input.bin"))
        weight[:, c0:c1].astype(np.uint16).tofile(os.path.join(d, "weight.bin"))
        ref[:total, c0:c1].astype(np.uint16).tofile(os.path.join(d, "ref.bin"))
        with open(os.path.join(d, "sizes.txt"), "w") as f:
            f.write("\n".join(str(x) for x in sizes) + "\n")
        meta = {
            "name": name,
            "Q": q,
            "K": K,
            "N": n,
            "total_tokens": total,
            "min_size": min(sizes),
            "max_size": max(sizes),
            "padded_rows": q * max(sizes),
            "padding_waste": q * max(sizes) / total,
            "sizes": sizes,
            "dir": d,
            "col_range": [c0, c1],
        }
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        manifest_lines.append(f"{name} {q} {K} {n} {d}")
        all_meta.append(meta)
        print(f"{name:16s} Q={q:2d} N={n:4d} tokens={total:3d} max={max(sizes):3d} "
              f"padded={q*max(sizes):4d} waste={q*max(sizes)/total:.2f}x")
    with open(os.path.join(OUT_ROOT, "groups.txt"), "w") as f:
        f.write("\n".join(manifest_lines) + "\n")
    with open(os.path.join(OUT_ROOT, "meta.json"), "w") as f:
        json.dump(all_meta, f, indent=2)


if __name__ == "__main__":
    main()
