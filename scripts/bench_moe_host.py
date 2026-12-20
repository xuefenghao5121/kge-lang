"""Randomized, paired CPU plans on synthetic or existing MoE route files."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def generate(directory, size, skewed, seed):
    rng = np.random.default_rng(seed + size)
    if skewed:
        # Long-tail requests, 90:10 routing with two empty experts.
        lengths = []
        left = size
        while left:
            length = min(left, int(rng.choice([7, 63, 255, 2049, 8192])))
            lengths.append(length)
            left -= length
        route = (rng.random(size) < 0.1).astype("<i4")
    else:
        lengths = [size] if size > 1024 else [32] * 32
        route = rng.integers(0, 4, size=size, dtype="<i4")
    (directory / "requests.txt").write_text("\n".join(map(str, lengths)) + "\n")
    (directory / "desc_meta.txt").write_text("0 0 0 0 2048\n")
    route.tofile(directory / "route.bin")


def summarize(records):
    samples = {}
    for row in records:
        samples.setdefault(row["mode"], {})[row["rep"]] = row["ns"] / 1000
    reps = sorted(samples["D"])
    values = {m: np.array([runs[i] for i in reps]) for m, runs in samples.items()}
    times = {m: np.percentile(v, [50, 95]).round(3).tolist() for m, v in values.items()}
    # Resample complete pairs. Ratio medians need not equal ratios of medians.
    draws = np.random.default_rng(777).integers(len(reps), size=(4000, len(reps)))
    ratios = {}
    for x, y in (("C", "D"), ("A", "D"), ("B", "D"), ("D1", "D"), ("A", "B"), ("C", "auto")):
        v = values[x] / values[y]
        ci = np.percentile(np.median(v[draws], axis=1), [2.5, 97.5])
        ratios[f"{x}/{y}"] = np.round([np.median(v), *ci], 4).tolist()
    return dict(p50_p95_us=times, paired_median_ci95=ratios)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, default=Path("/tmp/kge-test-plan"))
    ap.add_argument("--workload-dir", type=Path)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--row-limit", type=int, default=0, help="row cap for workload-dir")
    ap.add_argument("--planner-min-tokens", type=int, default=0, help="target-specific auto threshold")
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--jsonl", required=True, type=Path)
    args = ap.parse_args()
    threads = [w for w in args.threads if 0 < w <= len(os.sched_getaffinity(0))]
    if not threads or args.repeats < 1 or args.row_limit < 0 or args.experts < 1 or args.planner_min_tokens < 0:
        ap.error("invalid benchmark limits or no requested worker count fits CPU affinity")
    if not args.workload_dir and args.experts != 4:
        ap.error("synthetic routes use four experts")
    with tempfile.TemporaryDirectory() as tmp, args.jsonl.open("w") as out:
        directory = args.workload_dir or Path(tmp)
        cases = [(directory.name, 0, args.row_limit)] if args.workload_dir else [
            (name, size, cap) for size in (1024, 16384, 65536, 262144, 1048576)
            for name, cap in (("uniform", 0), ("skewed", 128 if size == 1024 else 2048))
        ]
        for name, size, cap in cases:
            if not args.workload_dir:
                generate(directory, size, name == "skewed", args.seed)
            for w in threads:
                cmd = [args.binary.resolve(), "--host-bench", directory, str(args.experts),
                       str(w), str(cap), str(args.repeats), str(args.planner_min_tokens)]
                raw = subprocess.check_output(cmd, text=True)
                records = [json.loads(line) for line in raw.splitlines()]
                if len(records) != args.repeats * 6:
                    raise RuntimeError("incomplete trial")
                for row in records:
                    print(json.dumps(dict(case=name, seed=args.seed, **row)), file=out)
                out.flush()
                print(json.dumps(dict(case=name, tokens=records[0]["tokens"], threads=w,
                                      **summarize(records))), flush=True)


if __name__ == "__main__":
    main()
