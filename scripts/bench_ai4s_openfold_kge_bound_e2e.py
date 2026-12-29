#!/usr/bin/env python3
"""Dynamic-input KGE-bound end-to-end latency: planner sequence cache + measured runner steady execution."""
import argparse, json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLANNER = ROOT / "cpp/adapters/ai4s/openfold_kge_planner_cli"
SEQ = [
    [59,59,48,48,32,32],
    [59,59,48,48,32,32],
    [59,59,8,8,8,8],
    [59,59,8,8,8,8],
    [48,48,32,32],
    [48,48,32,32],
]
MODULES = [
    ("OpenFoldTriangleAttention", "attention", "OpenFoldTriangleAttention"),
    ("EvoformerSmallStack", "evoformer_small", "EvoformerSmallStack"),
]

def parse_json(text):
    i = text.find("{")
    if i < 0: raise RuntimeError("no JSON in output: " + text[-500:])
    return json.loads(text[i:])

def planner_sequence(module, lengths_seq):
    seq = ";".join(",".join(map(str, x)) for x in lengths_seq)
    r = subprocess.run([str(PLANNER), "--module", module, "--sequence", seq, "--epochs", "1"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"planner failed: {r.stdout} {r.stderr}")
    return parse_json(r.stdout)

def exec_measure(backend, module_key, module_name, lengths, args):
    lens = ",".join(map(str, lengths))
    if backend == "aclnn":
        script = "bench_ai4s_openfold_attention_multi_aclnn.py" if module_key == "attention" else "bench_ai4s_openfold_evoformer_small_multi_aclnn.py"
        cmd = [sys.executable, str(ROOT / "scripts" / script),
               "--openfold-source", args.openfold_source, "--fixture", args.fixture,
               "--lengths", lens, "--warmup", str(args.warmup), "--iters", str(args.iters), "--auto"]
    else:
        script = "ge_openfold_attention_adapter.py" if module_key == "attention" else "ge_openfold_evoformer_small_adapter.py"
        cmd = [sys.executable, str(ROOT / "scripts" / script),
               "--openfold-source", args.openfold_source, "--fixture", args.fixture,
               "--lengths", lens, "--iters", str(args.iters), "--auto"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"exec failed {script}: {r.stdout[-500:]} {r.stderr[-800:]}")
    return parse_json(r.stdout)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openfold-source", default="")
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--backends", default="aclnn,ge")
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()
    out = {"system": "KGE-bound dynamic-input end-to-end latency", "sequence": SEQ,
           "timing": "planner sequence in one process (plan/cache); execution steady median measured per unique input; e2e=plan_ms+exec_steady_ms",
           "results": {}}
    for module_name, module_key, _ in MODULES:
        p = planner_sequence(module_name, SEQ)
        for backend in [x.strip() for x in a.backends.split(",") if x.strip()]:
            key = f"{backend}/{module_name}"
            cache = {}
            requests = []
            for req in p["requests"]:
                lengths = req["lengths"]
                lk = tuple(lengths)
                if lk not in cache:
                    ex = exec_measure(backend, module_key, module_name, lengths, a)
                    st = ex["auto_selected_strategy"]
                    res = ex["results"].get(st, {})
                    cache[lk] = {
                        "auto_selected_strategy": st,
                        "exec_steady_ms": float(res.get("steady_median_ms_sum", res.get("e2e_ms_sum", 0.0))),
                        "validation_ok": int(ex.get("validation_ok", 0)),
                    }
                e = cache[lk]
                plan_ms = float(req["plan_ms"])
                total = plan_ms + e["exec_steady_ms"]
                requests.append({
                    "idx": req["idx"], "lengths": lengths, "strategy": req["strategy"],
                    "planner_strategy": req["strategy"],
                    "exec_selected_strategy": e["auto_selected_strategy"],
                    "cache_hit": req["cache_hit"], "verified": req["verified"],
                    "plan_ms": round(plan_ms, 5),
                    "exec_steady_ms": round(e["exec_steady_ms"], 4),
                    "e2e_ms": round(total, 4),
                    "validation_ok": e["validation_ok"],
                })
            total_plan = sum(r["plan_ms"] for r in requests)
            total_exec = sum(r["exec_steady_ms"] for r in requests)
            out["results"][key] = {
                "total_requests": len(requests),
                "cache_hits": sum(r["cache_hit"] for r in requests),
                "total_plan_ms": round(total_plan, 5),
                "total_exec_ms": round(total_exec, 4),
                "total_e2e_ms": round(total_plan + total_exec, 4),
                "avg_e2e_ms": round((total_plan + total_exec) / len(requests), 4),
                "all_validation_ok": int(all(r["validation_ok"] for r in requests)),
                "requests": requests,
            }
    if a.out_json:
        json.dump(out, open(a.out_json, "w"), indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    sys.exit(0 if all(v["all_validation_ok"] for v in out["results"].values()) else 1)
if __name__ == "__main__":
    main()
