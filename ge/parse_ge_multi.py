#!/usr/bin/env python3
import argparse
import csv
import datetime
import re
import sys


TS_RE = re.compile(
    r"\):(\d{4}-\d{2}-\d{2}-\d{2}:\d{2}:\d{2})\.(\d{3})\.(\d{3}) "
)
MULTI_RE = re.compile(r"^RUN (\d+) Q=(\d+) N=(\d+) ms=([0-9.]+)")
NODE_RE = re.compile(r"\[KernelTrace\]\[(?:InferShape|CacheableTiling|AllocMemHbm|AllocBatchHbm|LaunchKernelWithHandle)_(Heaviside_\d+)_")


def parse_ts(line):
    m = TS_RE.search(line)
    if not m:
        return None
    dt = datetime.datetime.strptime(m.group(1), "%Y-%m-%d-%H:%M:%S")
    return dt.timestamp() + int(m.group(2)) / 1000.0 + int(m.group(3)) / 1e6


def fmt_ms(a, b):
    if a is None or b is None:
        return ""
    return f"{(b - a) * 1000.0:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plog")
    ap.add_argument("--wall-log", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()

    wall = {}
    with open(args.wall_log, errors="ignore") as f:
        for line in f:
            m = MULTI_RE.match(line.strip())
            if m:
                wall[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), float(m.group(4)))

    runs = []
    cur = None
    with open(args.plog, errors="ignore") as f:
        for idx, line in enumerate(f):
            ts = parse_ts(line)
            if ts is None:
                continue
            if "Session RunGraph start" in line:
                cur = {"start": ts, "events": []}
                runs.append(cur)
            if cur is None:
                continue
            cur["events"].append((ts, idx, line))
            if "Session RunGraph finished" in line:
                cur["finish"] = ts
                cur = None

    rows = []
    for ri, r in enumerate(runs):
        ev = r["events"]
        # Only look at events from SyncExecuteModel onward for dynamic execution.
        sync_ts = next((ts for ts, _, l in ev if "SyncExecuteModel via dynamic shape model executor" in l), None)
        ex_ev = [(ts, l) for ts, _, l in ev if sync_ts is not None and ts >= sync_ts - 1e-6]
        trace_start = next((ts for ts, l in ex_ev if "Start model tracing" in l), None)
        trace_end = next((ts for ts, l in ex_ev if "End model tracing" in l), None)
        lm_begin = next((ts for ts, _, l in ev if "LoadModelOnline:Load model online begin" in l), None)
        lm_success = next((ts for ts, _, l in ev if "LoadModelOnline:Load model online success" in l), None)

        nodes = {}
        for ts, l in ex_ev:
            m = NODE_RE.search(l)
            if not m:
                continue
            node = m.group(1)
            nd = nodes.setdefault(node, {"infer": None, "tiling": None, "tiling_line": "", "alloc": None, "batch": None, "launch": None})
            if "InferShape_" in l and nd["infer"] is None:
                nd["infer"] = ts
            elif "CacheableTiling_" in l and nd["tiling"] is None:
                nd["tiling"] = ts
                nd["tiling_line"] = l
            elif "AllocMemHbm_" in l and nd["alloc"] is None:
                nd["alloc"] = ts
            elif "AllocBatchHbm_" in l and nd["batch"] is None:
                nd["batch"] = ts
            elif "LaunchKernelWithHandle_" in l and nd["launch"] is None:
                nd["launch"] = ts

        launch_ts = [nd["launch"] for nd in nodes.values() if nd["launch"] is not None]
        infer_ts = [nd["infer"] for nd in nodes.values() if nd["infer"] is not None]
        first_launch = min(launch_ts) if launch_ts else None
        last_launch = max(launch_ts) if launch_ts else None
        first_infer = min(infer_ts) if infer_ts else None
        tiling_lines = [nd["tiling_line"] for nd in nodes.values() if nd["tiling_line"]]
        hits = sum(1 for l in tiling_lines if "Tiling cache status: hit" in l)
        misses = sum(1 for l in tiling_lines if "Tiling cache status: missed" in l)
        bds = []
        for l in tiling_lines:
            mb = re.search(r"block_dim is (\d+)", l)
            if mb:
                bds.append(int(mb.group(1)))
        node_span_sum = sum((nd["launch"] - nd["infer"]) * 1000.0 for nd in nodes.values() if nd["launch"] and nd["infer"])

        q, n, wall_ms = wall.get(ri, ("", "", ""))
        rows.append({
            "run": ri,
            "Q": q,
            "N": n,
            "wall_ms": f"{wall_ms:.3f}" if wall_ms != "" else "",
            "session_ms": fmt_ms(r["start"], r["finish"]),
            "load_model_ms": fmt_ms(lm_begin, lm_success),
            "nodes": len(nodes),
            "block_dim_sum": sum(bds),
            "tiling_hits": hits,
            "tiling_misses": misses,
            "sync_to_first_infer_ms": fmt_ms(sync_ts, first_infer),
            "sync_to_trace_start_ms": fmt_ms(sync_ts, trace_start),
            "sync_to_first_launch_ms": fmt_ms(sync_ts, first_launch),
            "sync_to_last_launch_ms": fmt_ms(sync_ts, last_launch),
            "sync_to_endtrace_ms": fmt_ms(sync_ts, trace_end),
            "first_launch_to_endtrace_ms": fmt_ms(first_launch, trace_end),
            "endtrace_to_finish_ms": fmt_ms(trace_end, r["finish"]),
            "node_trace_sum_ms": f"{node_span_sum:.3f}",
        })

    out = open(args.out, "w", newline="") if args.out else sys.stdout
    if rows:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    if args.out:
        out.close()


if __name__ == "__main__":
    main()
