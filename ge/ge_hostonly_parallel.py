#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time


def merge_union(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    total += cur_e - cur_s
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("W", type=int)
    ap.add_argument("Q", type=int)
    ap.add_argument("N", type=int)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    base = args.out_dir or tempfile.mkdtemp(prefix="ge_hostonly_")
    os.makedirs(base, exist_ok=True)
    all_runs = []
    for rep in range(args.repeat):
        wd = os.path.join(base, f"rep{rep}")
        if os.path.exists(wd):
            shutil.rmtree(wd)
        os.makedirs(wd)
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hostonly_worker.py")
        procs = []
        for w in range(args.W):
            q_count = args.Q // args.W + (1 if w < args.Q % args.W else 0)
            wlog = open(os.path.join(wd, f"worker_{w}.log"), "w")
            p = subprocess.Popen([sys.executable, worker, str(w), str(q_count), str(args.N), wd], stdout=wlog, stderr=subprocess.STDOUT)
            p._logfile = wlog
            procs.append(p)
        # wait for all workers to warm up
        deadline = time.time() + 30
        while time.time() < deadline:
            if all(os.path.exists(os.path.join(wd, f"ready_{w}")) for w in range(args.W)):
                break
            time.sleep(0.01)
        start_at = time.perf_counter() + 0.2
        with open(os.path.join(wd, "start_at"), "w") as f:
            f.write(repr(start_at))
        for p in procs:
            p.wait()
            p._logfile.close()
        calls = []
        worker_spans = []
        for w in range(args.W):
            with open(os.path.join(wd, f"result_{w}.json")) as f:
                data = json.load(f)
            wc = data["calls"]
            calls.extend(wc)
            if wc:
                worker_spans.append((wc[-1]["end"] - wc[0]["start"]) * 1000.0)
        intervals = [(c["start"], c["end"]) for c in calls]
        makespan = (max(e for _, e in intervals) - min(s for s, _ in intervals)) * 1000.0
        union = merge_union(intervals) * 1000.0
        total = sum(c["ms"] for c in calls)
        all_runs.append({
            "W": args.W,
            "Q": args.Q,
            "N": args.N,
            "makespan_ms": round(makespan, 3),
            "host_union_ms": round(union, 3),
            "host_work_sum_ms": round(total, 3),
            "per_call_med_ms": round(sorted(c["ms"] for c in calls)[len(calls) // 2], 3),
            "worker_span_max_ms": round(max(worker_spans), 3) if worker_spans else 0,
            "worker_span_med_ms": round(sorted(worker_spans)[len(worker_spans) // 2], 3) if worker_spans else 0,
        })
        print(json.dumps(all_runs[-1]), flush=True)
    out_path = os.path.join(base, f"hostonly_W{args.W}_Q{args.Q}_N{args.N}.json")
    with open(out_path, "w") as f:
        json.dump(all_runs, f, indent=2)
    print("OUT", out_path, flush=True)


if __name__ == "__main__":
    main()
