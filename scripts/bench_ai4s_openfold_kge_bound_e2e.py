#!/usr/bin/env python3
"""Dynamic-input KGE-bound end-to-end latency: planner sequence cache + measured runner steady execution."""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import kge_ge_lowering as lowering  # noqa: E402

DEFAULT_PLANNER = ROOT / "cpp/adapters/ai4s/openfold_kge_planner_cli"
SEQ = [
    [59, 59, 48, 48, 32, 32],
    [59, 59, 48, 48, 32, 32],
    [59, 59, 8, 8, 8, 8],
    [59, 59, 8, 8, 8, 8],
    [48, 48, 32, 32],
    [48, 48, 32, 32],
]
MODULES = [
    ("OpenFoldTriangleAttention", "attention", "OpenFoldTriangleAttention"),
    ("EvoformerSmallStack", "evoformer_small", "EvoformerSmallStack"),
]

# Must stay aligned with ge_openfold_scenario_adapter._planner_params defaults.
GE_MODULE_PARAMS = {
    "attention": {"c_z": 16, "c_hidden": 16, "heads": 4, "head_dim": 4},
    "evoformer_small": {"c_z": 16, "c_hidden": 8},
}


def parse_json(text):
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start < 0:
            raise RuntimeError("no JSON in output: " + text[-500:])
        try:
            obj, _end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            return obj
        idx = start + 1


def planner_sequence(planner_path, module, lengths_seq):
    seq = ";".join(",".join(map(str, x)) for x in lengths_seq)
    r = subprocess.run(
        [str(planner_path), "--module", module, "--sequence", seq, "--epochs", "1"],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"planner failed: {r.stdout} {r.stderr}")
    return parse_json(r.stdout)


def ge_module_params(module_key):
    if module_key not in GE_MODULE_PARAMS:
        raise KeyError(f"unknown GE e2e module_key: {module_key!r}")
    return dict(GE_MODULE_PARAMS[module_key])


def build_aclnn_exec_command(module_key, lengths, args):
    lens = ",".join(map(str, lengths))
    script = (
        "bench_ai4s_openfold_attention_multi_aclnn.py"
        if module_key == "attention"
        else "bench_ai4s_openfold_evoformer_small_multi_aclnn.py"
    )
    return [
        sys.executable, str(SCRIPTS / script),
        "--openfold-source", str(args.openfold_source),
        "--fixture", str(args.fixture),
        "--lengths", lens,
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--auto",
    ]


def build_ge_exec_command(module_key, lengths, plan_json, result_json, args):
    lens = ",".join(map(str, lengths))
    return [
        sys.executable, str(SCRIPTS / "ge_openfold_scenario_adapter.py"),
        "--module", module_key,
        "--plan-json", str(plan_json),
        "--planner", str(args.planner),
        "--openfold-source", str(args.openfold_source),
        "--fixture", str(args.fixture),
        "--lengths", lens,
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--out-json", str(result_json),
    ]


def extract_ge_result_info(doc):
    st = (doc.get("planner") or {}).get("mapped_strategy")
    if st is None:
        st = doc.get("auto_selected_strategy")
    if st is None:
        raise RuntimeError("GE e2e result has no mapped/selected strategy")
    res = (doc.get("results") or {}).get(st)
    if not isinstance(res, dict):
        raise RuntimeError(f"GE e2e result missing results[{st!r}]")
    steady = res.get("steady_median_ms_sum")
    if steady is None:
        raise RuntimeError(f"GE e2e result missing steady_median_ms_sum for {st!r}")
    validation_ok = int(
        doc.get("validation_ok") == 1 and res.get("validation_ok") == 1
    )
    content_fp = (
        (doc.get("plan") or {}).get("content_fingerprint")
        or (doc.get("planner") or {}).get("content_fingerprint")
    )
    return {
        "mapped_strategy": st,
        "auto_selected_strategy": st,
        "exec_steady_ms": float(steady),
        "validation_ok": validation_ok,
        "content_fingerprint": content_fp,
        "adapter_path": doc.get("path"),
    }


def export_ge_plan(planner_path, module_key, lengths, plan_json):
    template = lowering.OPENFOLD_TEMPLATE_KEYS[module_key]
    summary = lowering.run_planner(
        str(planner_path),
        template,
        lengths,
        dump_plan_json=str(plan_json),
        module_params=ge_module_params(module_key),
    )
    return summary


def _load_result_json(result_json, stdout_text):
    if os.path.isfile(result_json):
        with open(result_json, encoding="utf-8") as fh:
            return json.load(fh)
    return parse_json(stdout_text)


def exec_measure(backend, module_key, module_name, lengths, args,
                 plan_dir, plan_cache):
    lens_key = tuple(int(x) for x in lengths)
    if backend == "aclnn":
        cmd = build_aclnn_exec_command(module_key, lengths, args)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"exec failed {cmd[1]}: {r.stdout[-500:]} {r.stderr[-800:]}")
        ex = parse_json(r.stdout)
        st = ex["auto_selected_strategy"]
        res = ex["results"].get(st, {})
        steady = res.get("steady_median_ms_sum", res.get("e2e_ms_sum", 0.0))
        return {
            "auto_selected_strategy": st,
            "mapped_strategy": st,
            "exec_steady_ms": float(steady),
            "validation_ok": int(ex.get("validation_ok", 0)),
            "plan_json": None,
            "content_fingerprint": None,
            "adapter_path": ex.get("path"),
        }

    if lens_key not in plan_cache:
        suffix = "_".join(str(x) for x in lengths)
        plan_json = os.path.join(plan_dir, f"{module_key}__L{suffix}.json")
        summary = export_ge_plan(args.planner, module_key, lengths, plan_json)
        plan_cache[lens_key] = {
            "plan_json": plan_json,
            "content_fingerprint": summary.get("content_fingerprint"),
        }
    pentry = plan_cache[lens_key]
    suffix = "_".join(str(x) for x in lengths)
    result_json = os.path.join(
        plan_dir, f"{module_key}__L{suffix}__result.json"
    )
    cmd = build_ge_exec_command(
        module_key, lengths, pentry["plan_json"], result_json, args
    )
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"exec failed {cmd[1]}: {r.stdout[-500:]} {r.stderr[-800:]}"
        )
    doc = _load_result_json(result_json, r.stdout)
    info = extract_ge_result_info(doc)
    return {
        "auto_selected_strategy": info["auto_selected_strategy"],
        "mapped_strategy": info["mapped_strategy"],
        "exec_steady_ms": info["exec_steady_ms"],
        "validation_ok": info["validation_ok"],
        "plan_json": pentry["plan_json"],
        "content_fingerprint": (
            pentry["content_fingerprint"] or info["content_fingerprint"]
        ),
        "adapter_path": info["adapter_path"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--openfold-source", default="")
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--planner", default=str(DEFAULT_PLANNER))
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--backends", default="aclnn,ge")
    ap.add_argument("--out-json", default="")
    a = ap.parse_args()
    a.planner = os.path.abspath(a.planner)
    if a.out_json:
        out_path = pathlib.Path(a.out_json).resolve()
        plan_dir = str(out_path.parent / (out_path.stem + "_e2e_plans"))
    else:
        plan_dir = tempfile.mkdtemp(prefix="of_e2e_plans_")
    os.makedirs(plan_dir, exist_ok=True)
    out = {
        "system": "KGE-bound dynamic-input end-to-end latency",
        "sequence": SEQ,
        "timing": "planner sequence in one process (plan/cache); execution steady median measured per unique input; e2e=plan_ms+exec_steady_ms",
        "plan_dir": plan_dir,
        "results": {},
    }
    for module_name, module_key, _ in MODULES:
        p = planner_sequence(a.planner, module_name, SEQ)
        for backend in [x.strip() for x in a.backends.split(",") if x.strip()]:
            key = f"{backend}/{module_name}"
            cache = {}
            plan_cache = {}
            requests = []
            for req in p["requests"]:
                lengths = req["lengths"]
                lk = tuple(lengths)
                if lk not in cache:
                    cache[lk] = exec_measure(
                        backend, module_key, module_name, lengths, a,
                        plan_dir, plan_cache,
                    )
                e = cache[lk]
                plan_ms = float(req["plan_ms"])
                total = plan_ms + e["exec_steady_ms"]
                requests.append({
                    "idx": req["idx"],
                    "lengths": lengths,
                    "strategy": req["strategy"],
                    "planner_strategy": req["strategy"],
                    "exec_selected_strategy": e["mapped_strategy"],
                    "cache_hit": req["cache_hit"],
                    "verified": req["verified"],
                    "plan_ms": round(plan_ms, 5),
                    "exec_steady_ms": round(e["exec_steady_ms"], 4),
                    "e2e_ms": round(total, 4),
                    "validation_ok": e["validation_ok"],
                    "plan_json": e.get("plan_json"),
                    "content_fingerprint": e.get("content_fingerprint"),
                    "mapped_strategy": e.get("mapped_strategy"),
                    "adapter_path": e.get("adapter_path"),
                    "path": e.get("adapter_path"),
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
        with open(a.out_json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    sys.exit(0 if all(v["all_validation_ok"] for v in out["results"].values()) else 1)


if __name__ == "__main__":
    main()
