import json
import os

import numpy as np

OUT_ROOT = os.environ.get("QWEN_GENREC_ROOT", "/mnt/workspace/models/qwen_genrec_workloads")
BASE_DIR = os.environ.get("QWEN_SCENARIO_BASE", "/mnt/workspace/models/qwen_scenario_workloads/base")
TOTAL = int(os.environ.get("TOTAL_TOKENS", "1024"))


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
    rng = [np.random.RandomState(200 + i) for i in range(5)]
    specs = [
        (
            "genrec_user_history",
            32,
            rng[0].choice([1, 2, 4, 8, 16, 32, 64, 128, 256], size=32,
                          p=[0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.05, 0.03, 0.02]),
            "生成式推荐-用户行为序列：长尾变长历史序列",
        ),
        (
            "genrec_semantic_beam",
            64,
            rng[1].randint(2, 49, 64),
            "生成式推荐-语义ID约束生成/beam搜索：动态候选分支",
        ),
        (
            "genrec_sparse_recall",
            64,
            rng[2].choice([4, 8, 16, 32, 48, 64, 96], size=64,
                          p=[0.25, 0.22, 0.18, 0.15, 0.1, 0.07, 0.03]),
            "生成式推荐-稀疏召回/动态TopK候选评分",
        ),
        (
            "genrec_multitask",
            48,
            rng[3].randint(4, 65, 48),
            "生成式推荐-多任务塔/异构候选组",
        ),
        (
            "genrec_dense_decode",
            64,
            rng[4].randint(12, 21, 64),
            "生成式推荐-dense自回归decode（同构固定shape对照）",
        ),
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
    for fn in ("input.bin", "weight.bin", "ref.bin"):
        if not os.path.exists(os.path.join(BASE_DIR, fn)):
            raise RuntimeError(f"missing base workload {BASE_DIR}/{fn}; run prepare_qwen_scenarios.py first")
    all_meta = []
    for spec in scenario_specs():
        d = os.path.join(OUT_ROOT, spec["name"])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "sizes.txt"), "w") as f:
            f.write("\n".join(str(x) for x in spec["sizes"]) + "\n")
        for fn in ("input.bin", "weight.bin", "ref.bin"):
            dst = os.path.join(d, fn)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.join(BASE_DIR, fn), dst)
        meta = {k: v for k, v in spec.items() if k != "sizes"}
        meta["sizes_file"] = os.path.join(d, "sizes.txt")
        meta["workload_dir"] = d
        meta["K"] = 1536
        meta["N"] = 8960
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        all_meta.append(meta)
        print(f"{spec['name']:24s} Q={spec['Q']:3d} sum={spec['total_tokens']:4d} "
              f"min={spec['min_size']:3d} max={spec['max_size']:3d} "
              f"padded={spec['padded_rows']:5d} waste={spec['padding_waste']:.2f}x")
    with open(os.path.join(OUT_ROOT, "scenarios_meta.json"), "w") as f:
        json.dump(all_meta, f, indent=2)


if __name__ == "__main__":
    main()
