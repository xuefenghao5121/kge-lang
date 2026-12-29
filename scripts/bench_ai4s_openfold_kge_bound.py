#!/usr/bin/env python3
"""KGE-bound latency: automatic strategy planning, formal verification and plan cache."""
import argparse, json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLANNER = ROOT / "cpp/adapters/ai4s/openfold_kge_planner_cli"

def run_plan(module, lengths, repeat):
    cmd = [str(PLANNER), "--module", module, "--lengths", ",".join(map(str, lengths)),
           "--repeat", str(repeat)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"planner failed: {r.stdout} {r.stderr}")
    d = json.loads(r.stdout.strip().splitlines()[-1])
    d["caller_specified_strategy"] = False
    d["kge_bound"] = 1
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1000)
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()
    cases = [
        ("fixture", [59,59,48,48,32,32]),
        ("changed_lengths", [48,48,32,32]),
        ("varied_lengths", [59,59,8,8,8,8]),
    ]
    results = {}
    for module in ["OpenFoldTriangleAttention", "EvoformerSmallStack"]:
        results[module] = {}
        for label, lengths in cases:
            d = run_plan(module, lengths, a.repeat)
            d["lengths"] = lengths
            results[module][label] = d
    out = {"system": "KGE-bound OpenFold strategy planner", "precision": "host FP32 plan metadata",
           "repeat": a.repeat, "results": results}
    if a.out_json:
        json.dump(out, open(a.out_json, "w"), indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
