#!/usr/bin/env python3
"""Before/after comparison on real Ascend NPU.

"Before" is a straightforward PyTorch/torch_npu user implementation of each
workload (the code a user would write without KGE-LANG). "After" is the
corresponding KGE-LANG runner on the same workload, dtype, and validation data.

All timings are reported per iteration in milliseconds. Baseline host_ms is the
time to enqueue the user code (Python routing/dispatch/op submission) before the
final device synchronize; baseline e2e_ms includes the final synchronize and
output D2H (or the component's normal call boundary). KGE host/e2e fields are
normalised from the runner JSON output.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu

DEVICE = "npu:0"
ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "cpp" / "adapters" / "qwen"
MODELS = Path(os.environ.get("KGE_MODELS", "/mnt/workspace/models"))
OUT_DEFAULT = ROOT / "data" / "before_after_user_baselines.json"
PRECISION = "bf16"


def sync():
    torch.npu.synchronize()


def load_bf16(path, shape):
    arr = np.fromfile(path, dtype=np.uint16)
    if arr.size != int(np.prod(shape)):
        raise RuntimeError(f"{path}: got {arr.size}, expected {int(np.prod(shape))}")
    t = torch.from_numpy(arr.astype(np.int16)).view(torch.bfloat16).reshape(shape)
    return t


def load_workload_cpu(path, shape):
    t = load_bf16(path, shape)
    return t.float() if PRECISION == "fp32" else t


def load_bf16_device(path, shape):
    t = load_bf16(path, shape)
    if PRECISION == "fp32":
        t = t.float()
    return t.to(DEVICE).contiguous()


def measure_baseline(step, warmup, iters, pre=None, post=None):
    def full():
        if pre is not None:
            pre()
        out = step()
        if post is not None:
            post(out)
        return out
    for _ in range(warmup):
        full()
        sync()
    host_samples = []
    e2e_samples = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        if pre is not None:
            pre()
        t1 = time.perf_counter()
        out = step()
        t2 = time.perf_counter()
        if post is not None:
            post(out)
        sync()
        t3 = time.perf_counter()
        host_samples.append((t2 - t1) * 1e3)
        e2e_samples.append((t3 - t0) * 1e3)
    return {
        "host_ms": float(np.median(host_samples)),
        "e2e_ms": float(np.median(e2e_samples)),
        "host_samples_ms": [round(x, 4) for x in host_samples],
        "e2e_samples_ms": [round(x, 4) for x in e2e_samples],
    }


def run_kge(cmd, iters, normalize_fields):
    fd, path = tempfile.mkstemp(prefix="kge_before_after_", suffix=".json")
    os.close(fd)
    full = [str(x) for x in cmd] + ["--json-out", path]
    p = subprocess.run(full, cwd=str(ROOT), text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"KGE command failed ({p.returncode}): {' '.join(full)}\n{p.stderr[-2000:]}")
    data = json.load(open(path))
    os.unlink(path)
    row = data[-1] if isinstance(data, list) else data
    out = {"cmd": full, "raw_last": row}
    for k in normalize_fields:
        if k in row and isinstance(row[k], (int, float)):
            out[k] = row[k] / iters
    for k in ("prepare_ms", "validation_total", "validation_ok", "max_abs_err", "checksum",
              "bad", "valid", "strategy", "kv_strategy_reason", "references"):
        if k in row:
            out[k] = row[k]
    return out


def validate_expert_outputs(y_dev, refs, idx_by_expert, chunk=8192, tol=0.05):
    total = 0
    ok = 0
    max_err = 0.0
    for e, idx in enumerate(idx_by_expert):
        if idx.numel() == 0:
            continue
        ref_path = refs[e]
        if not ref_path.exists():
            continue
        ref = load_bf16_device(ref_path, (int(idx.numel()), y_dev.shape[1]))
        n = int(idx.numel())
        for s in range(0, n, chunk):
            epos = min(n, s + chunk)
            got = y_dev.index_select(0, idx[s:epos]).float()
            exp = ref[s:epos].float()
            err = (got - exp).abs()
            max_err = max(max_err, float(err.max().item()))
            ok += int((err <= tol).all(dim=1).sum().item())
            total += epos - s
    return {"validation_total": total, "validation_ok": ok, "max_abs_err": max_err,
            "valid": int(total > 0 and total == ok)}


def baseline_moe_like(workdir, warmup, iters, experts=None, weight_groups=None):
    meta_path = workdir / "meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    route = np.fromfile(workdir / "route.bin", dtype=np.int32)
    total = int(route.size)
    K = int(meta.get("K", 1536))
    NE = int(meta.get("NE", 2240))
    E = int(experts or meta.get("E", 4))
    if weight_groups is None:
        wg_path = workdir / "weight_groups.txt"
        if wg_path.exists():
            weight_groups = [int(x) for x in wg_path.read_text().split()]
        else:
            weight_groups = list(range(E))
    assert len(weight_groups) == E
    wg = []
    wu = []
    wd = []
    for e in range(E):
        leader = weight_groups[e]
        d = workdir / f"expert_{leader}"
        wg.append(load_bf16_device(d / "gate.bin", (K, NE)))
        wu.append(load_bf16_device(d / "up.bin", (K, NE)))
        wd.append(load_bf16_device(d / "down.bin", (NE, K)))
    x_cpu = load_workload_cpu(workdir / "input.bin", (total, K)).contiguous()
    route_dev = torch.from_numpy(route).to(DEVICE)
    idx_dev = [torch.nonzero(route_dev == e, as_tuple=False).flatten().contiguous() for e in range(E)]
    sync()

    holder = {}

    def pre_input():
        holder["x"] = x_cpu.to(DEVICE)

    def step_hold():
        x = holder["x"]
        y = torch.empty_like(x)
        for e in range(E):
            idx = idx_dev[e]
            if idx.numel() == 0:
                continue
            xe = x.index_select(0, idx)
            g = torch.matmul(xe, wg[e])
            u = torch.matmul(xe, wu[e])
            act = F.silu(g) * u
            ye = torch.matmul(act, wd[e])
            y.index_copy_(0, idx, ye)
        holder["y"] = y
        return y

    res = measure_baseline(step_hold, warmup, iters, pre=pre_input,
                           post=lambda y: y.to("cpu"))
    # steady-state baseline: input already resident on device; output D2H remains
    x_dev = x_cpu.to(DEVICE)
    holder["x"] = x_dev
    sync()
    steady = measure_baseline(step_hold, warmup, iters, pre=None,
                              post=lambda y: y.to("cpu"))
    res["steady_host_ms"] = steady["host_ms"]
    res["steady_e2e_ms"] = steady["e2e_ms"]
    res["steady_e2e_samples_ms"] = steady["e2e_samples_ms"]
    y_last = holder["y"]
    refs = [workdir / f"expert_{e}" / "ref.bin" for e in range(E)]
    val = validate_expert_outputs(y_last, refs, idx_dev)
    res["validation"] = val
    res["name"] = "PyTorch/torch_npu eager per-expert loop (host input/output boundary)"
    return res


def meta_experts(workdir):
    meta_path = Path(workdir) / "meta.json"
    try:
        return int(json.load(open(meta_path)).get("E", 4))
    except Exception:
        return 4


def scenario_moe(workdir, warmup, iters, shared=False, name=None):
    res = {"scenario": name or ("moe_shared" if shared else "moe"), "workdir": str(workdir)}
    res["baseline"] = baseline_moe_like(workdir, warmup, iters)
    import gc
    gc.collect(); torch.npu.empty_cache()
    n = iters
    base_cmd = [
        BIN / "kge_moe_runner", "--workload-dir", workdir,
        "--mode", "relation_exec", "--planner", "decision",
        "--planner-threads", "8", "--prepared", "--repeat", "1", "--iters", n,
        "--reference-check", "off", "--experts", str(meta_experts(workdir)),
    ] + (["--precision", "fp32", "--backend", "aclnn"] if PRECISION == "fp32" else [])
    res["kge"] = run_kge(base_cmd, n, [
        "plan_ms_total", "select_ms", "decision_ms", "group_plan_ms", "pack_ms",
        "host_pre_npu_ms", "host_span_ms", "h2d_ms", "launch_ms_total", "sync_wait_ms",
        "d2h_ms", "scatter_ms", "e2e_ms",
    ])
    res["kge"]["validation_total"] = res["kge"].get("validation_total")
    return res


def scenario_moe_long(warmup, iters):
    workdir = MODELS / "qwen_moe_long_workload"
    res = {"scenario": "moe_long", "workdir": str(workdir)}
    res["baseline"] = baseline_moe_like(workdir, warmup, iters)
    import gc
    gc.collect(); torch.npu.empty_cache()
    n = iters
    cmd = [
        BIN / "kge_moe_runner", "--workload-dir", workdir,
        "--mode", "relation_exec", "--planner", "parallel", "--planner-threads", "8",
        "--prepared", "--repeat", "1", "--iters", n, "--reference-check", "off",
        "--experts", str(meta_experts(workdir)),
    ] + (["--precision", "fp32", "--backend", "aclnn"] if PRECISION == "fp32" else [])
    res["kge"] = run_kge(cmd, n, [
        "plan_ms_total", "pack_ms", "host_pre_npu_ms", "host_span_ms", "h2d_ms",
        "launch_ms_total", "sync_wait_ms", "d2h_ms", "scatter_ms", "e2e_ms",
    ])
    return res


def scenario_multitower(warmup, iters):
    workdir = MODELS / "qwen_multitower_workload"
    res = {"scenario": "multitower", "workdir": str(workdir)}
    res["baseline"] = baseline_moe_like(workdir, warmup, iters)
    import gc
    gc.collect(); torch.npu.empty_cache()
    n = iters
    cmd = [
        BIN / "kge_moe_runner", "--workload-dir", workdir,
        "--mode", "relation_exec", "--planner", "parallel", "--planner-threads", "8",
        "--prepared", "--repeat", "1", "--iters", n, "--reference-check", "off",
        "--experts", str(meta_experts(workdir)),
    ] + (["--precision", "fp32", "--backend", "aclnn"] if PRECISION == "fp32" else [])
    res["kge"] = run_kge(cmd, n, [
        "plan_ms_total", "pack_ms", "host_pre_npu_ms", "host_span_ms", "h2d_ms",
        "launch_ms_total", "sync_wait_ms", "d2h_ms", "scatter_ms", "e2e_ms",
    ])
    return res


def scenario_beam(warmup, iters):
    workdir = MODELS / "onerec_beam_workload"
    meta = json.load(open(workdir / "meta.json"))
    Q, H, V, S = int(meta["Q"]), int(meta["H"]), int(meta["V"]), int(meta["S"])
    hidden = load_bf16_device(workdir / "hidden.bin", (Q, H))
    weight = load_bf16_device(workdir / "weight.bin", (H, V))
    ref = load_bf16_device(workdir / "ref.bin", (S, V))
    adj = {}
    for line in open(workdir / "trie_edges.txt"):
        p, t, c = map(int, line.split())
        adj.setdefault(p, []).append((t, c))
    branches = []
    for line in open(workdir / "branches.txt"):
        parts = [int(x) for x in line.split()]
        q, node, pref = parts[0], parts[1], parts[2:]
        branches.append((q, node, pref))
    branches.sort()

    def plan_allowed():
        counts = []
        for _, node, pref in branches:
            cur = 0
            for tok in pref:
                nxt = -1
                for t, c in adj.get(cur, []):
                    if t == tok:
                        nxt = c
                        break
                if nxt < 0:
                    raise RuntimeError("invalid trie prefix")
                cur = nxt
            counts.append(len(adj.get(cur, [])))
        return counts

    def step():
        logits = torch.matmul(hidden, weight)
        counts = plan_allowed()
        return logits, counts

    holder = {}

    def step_hold():
        out = step()
        holder["logits"] = out[0]
        return out

    b = measure_baseline(step_hold, warmup, iters)
    logits = holder["logits"]
    got = logits[:S].float()
    exp = ref.float()
    maxerr = float((got - exp).abs().max().item())
    bad = int(((got - exp).abs() > 0.05).sum().item())
    b["validation"] = {"validation_total": S * V, "validation_ok": S * V - bad,
                       "max_abs_err": maxerr, "valid": int(bad == 0)}
    b["name"] = "PyTorch/torch_npu eager batched lm_head + Python trie traversal"
    import gc
    del holder, hidden, weight, ref, logits
    gc.collect(); torch.npu.empty_cache()
    n = iters
    cmd = [BIN / "kge_beam_runner", "--workload-dir", workdir, "--mode", "relation",
           "--iters", n, "--planner-threads", "8", "--repeat", "1"]
    if PRECISION == "fp32":
        cmd += ["--precision", "fp32"]
    kge = run_kge(cmd, n, ["plan_total_ms", "launch_total_ms", "host_span_ms",
                           "sync_wait_ms", "e2e_ms"])
    return {"scenario": "beam", "workdir": str(workdir), "baseline": b, "kge": kge}


def scenario_kv(warmup, iters, pattern="identical", op="sum"):
    R, topk, kv_len, width = 512, 256, 131072, 64
    rng = np.random.default_rng(123)
    kv_np = rng.uniform(-1.0, 1.0, size=(kv_len, width)).astype(np.float32)
    kv = torch.from_numpy(kv_np).to(DEVICE)
    if pattern == "identical":
        stride = max(1, min(8, kv_len // topk))
        idx0 = np.arange(topk, dtype=np.int32) * stride
        idx_np = np.tile(idx0, (R, 1))
    else:
        idx_np = np.arange(R * topk, dtype=np.int32).reshape(R, topk)
    indices = torch.from_numpy(idx_np.astype(np.int64)).to(DEVICE)
    sync()

    holder = {}

    def step_hold():
        out = torch.empty((R, width), dtype=torch.float32, device=DEVICE)
        for i in range(R):
            rows = kv.index_select(0, indices[i])
            if op == "sum":
                out[i] = torch.sum(rows, dim=0)
            else:
                out[i] = torch.amax(rows, dim=0)
        holder["out"] = out
        return out

    b = measure_baseline(step_hold, warmup, iters,
                         post=lambda out: out.to("cpu"))
    out_dev = holder["out"]
    # CPU reference on a subset/full: use torch CPU directly on the same tensors
    kv_cpu = torch.from_numpy(kv_np)
    maxerr = 0.0
    ok = 0
    for i in range(R):
        rows = kv_cpu.index_select(0, torch.from_numpy(idx_np[i].astype(np.int64)))
        exp = rows.sum(0) if op == "sum" else rows.amax(0)
        diff = (out_dev[i].cpu() - exp).abs()
        maxerr = max(maxerr, float(diff.max().item()))
        if bool((diff <= 0.05).all()):
            ok += 1
    b["validation"] = {"validation_total": R, "validation_ok": ok,
                       "max_abs_err": maxerr, "valid": int(ok == R)}
    b["name"] = "PyTorch/torch_npu eager per-relation index_select + reduce"
    import gc
    del holder, kv, indices, out_dev
    gc.collect(); torch.npu.empty_cache()
    n = iters
    cmd = [BIN / "kge_kv_runner", "--pattern", pattern, "--strategy", "auto",
           "--op", op, "--binding-mode", "prepared", "--workers", "8",
           "--relations", str(R), "--topk", str(topk), "--kv-len", str(kv_len),
           "--width", str(width), "--iters", str(n), "--seed", "123"]
    kge = run_kge(cmd, n, ["plan_ms", "binding_ms", "launch_ms", "sync_wait_ms",
                           "d2h_ms", "e2e_ms"])
    kge["host_span_ms"] = kge.get("binding_ms", 0.0) + kge.get("launch_ms", 0.0)
    return {"scenario": f"kv_{pattern}_{op}", "pattern": pattern, "op": op,
            "baseline": b, "kge": kge}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all",
                    choices=["all", "moe", "moe_shared", "multitower_shared", "moe_long", "multitower",
                             "beam", "kv", "kv_disjoint", "kv_max"])
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args()
    global PRECISION
    PRECISION = args.precision
    torch.npu.set_device(0)
    results = []
    if args.scenario in ("all", "moe"):
        results.append(scenario_moe(MODELS / "qwen_moe_workload", args.warmup, args.iters))
    if args.scenario in ("all", "moe_shared"):
        results.append(scenario_moe(MODELS / "qwen_moe_shared_workload", args.warmup, args.iters, shared=True))
    if args.scenario in ("all", "multitower_shared"):
        results.append(scenario_moe(MODELS / "qwen_multitower_shared_workload", args.warmup, args.iters, shared=True, name="multitower_shared"))
    if args.scenario in ("all", "moe_long"):
        results.append(scenario_moe_long(max(1, args.warmup - 1), max(1, min(args.iters, 3))))
    if args.scenario in ("all", "multitower"):
        results.append(scenario_multitower(max(1, args.warmup - 1), max(1, min(args.iters, 3))))
    if args.scenario in ("all", "beam"):
        results.append(scenario_beam(args.warmup, args.iters))
    if args.scenario in ("all", "kv"):
        results.append(scenario_kv(args.warmup, args.iters, "identical", "sum"))
    if args.scenario in ("all", "kv_disjoint"):
        results.append(scenario_kv(args.warmup, args.iters, "disjoint", "sum"))
    if args.scenario in ("all", "kv_max"):
        results.append(scenario_kv(args.warmup, args.iters, "identical", "max"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)
    for r in results:
        b, k = r["baseline"], r["kge"]
        bh = b.get("host_ms")
        kh = k.get("host_span_ms")
        if r["scenario"].startswith("moe") or r["scenario"] == "multitower":
            if k.get("host_pre_npu_ms") is not None or k.get("launch_ms_total") is not None:
                kh = (k.get("host_pre_npu_ms") or 0.0) + (k.get("launch_ms_total") or 0.0)
        be = b.get("e2e_ms")
        ke = k.get("e2e_ms")
        print(json.dumps({
            "scenario": r["scenario"],
            "baseline_host_ms": bh, "kge_host_ms": kh,
            "baseline_e2e_ms": be, "kge_e2e_ms": ke,
            "speedup_host": (bh / kh) if bh and kh else None,
            "speedup_e2e": (be / ke) if be and ke else None,
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
