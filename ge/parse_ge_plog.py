#!/usr/bin/env python3
import argparse
import csv
import datetime
import re
import sys


TS_RE = re.compile(
    r"\):(\d{4}-\d{2}-\d{2}-\d{2}:\d{2}:\d{2})\.(\d{3})\.(\d{3}) "
)
WALL_RE = re.compile(r"^RUN (\d+) N=(\d+) ms=([0-9.]+)")


def parse_ts(line):
    m = TS_RE.search(line)
    if not m:
        return None
    dt = datetime.datetime.strptime(m.group(1), "%Y-%m-%d-%H:%M:%S")
    return dt.timestamp() + int(m.group(2)) / 1000.0 + int(m.group(3)) / 1e6


def ms(a, b):
    if a is None or b is None:
        return ""
    return f"{(b - a) * 1000.0:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plog")
    ap.add_argument("--wall-log")
    ap.add_argument("--out")
    args = ap.parse_args()

    wall = {}
    if args.wall_log:
        with open(args.wall_log, errors="ignore") as f:
            for line in f:
                m = WALL_RE.match(line.strip())
                if m:
                    wall[int(m.group(1))] = (int(m.group(2)), float(m.group(3)))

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

        def after(label, ts0, require=True):
            candidates = [
                (ts, line)
                for ts, _, line in ev
                if label in line and (ts0 is None or ts >= ts0 - 1e-6)
            ]
            if candidates:
                return candidates[0]
            if label == "Start model tracing":
                candidates = [(ts, line) for ts, _, line in ev if label in line]
                if candidates:
                    return candidates[0]
            return (None, None)

        def first(label):
            for ts, _, line in ev:
                if label in line:
                    return ts, line
            return None, None

        sync_ts, _ = first("SyncExecuteModel via dynamic shape model executor")
        trace_start, _ = after("Start model tracing", sync_ts if sync_ts is not None else r["start"])
        infer_ts, _ = after("[KernelTrace][InferShape_", trace_start)
        tiling_ts, tiling_line = after("[KernelTrace][CacheableTiling_", infer_ts)
        alloc_ts, _ = after("[KernelTrace][AllocMemHbm_", tiling_ts)
        batch_ts, _ = after("[KernelTrace][AllocBatchHbm_", alloc_ts)
        rtlaunch_ts, _ = after("StreamLaunchKernelWithHandle: kernel info", batch_ts)
        gelaunch_ts, _ = after("[KernelTrace][LaunchKernelWithHandle_", rtlaunch_ts)
        end_trace_ts, _ = after("End model tracing", gelaunch_ts)
        lm_begin, _ = first("LoadModelOnline:Load model online begin")
        lm_success, _ = first("LoadModelOnline:Load model online success")

        status = ""
        block_dim = ""
        if tiling_line:
            if "Tiling cache status: hit" in tiling_line:
                status = "hit"
            elif "Tiling cache status: missed" in tiling_line:
                status = "miss"
            m_bd = re.search(r"block_dim is (\d+)", tiling_line)
            if m_bd:
                block_dim = m_bd.group(1)

        n, wall_ms = wall.get(ri, ("", ""))
        host_total = ms(sync_ts, end_trace_ts)
        rows.append({
            "run": ri,
            "N": n,
            "wall_ms": f"{wall_ms:.3f}" if wall_ms != "" else "",
            "session_ms": ms(r["start"], r["finish"]),
            "load_model_ms": ms(lm_begin, lm_success),
            "start_to_sync_ms": ms(r["start"], sync_ts),
            "sync_to_trace_ms": ms(sync_ts, trace_start),
            "trace_to_infer_ms": ms(trace_start, infer_ts),
            "infer_to_tiling_ms": ms(infer_ts, tiling_ts),
            "tiling_to_alloc_ms": ms(tiling_ts, alloc_ts),
            "alloc_to_batch_ms": ms(alloc_ts, batch_ts),
            "batch_to_rtlaunch_ms": ms(batch_ts, rtlaunch_ts),
            "rt_to_gelaunch_ms": ms(rtlaunch_ts, gelaunch_ts),
            "gelaunch_to_endtrace_ms": ms(gelaunch_ts, end_trace_ts),
            "endtrace_to_finish_ms": ms(end_trace_ts, r["finish"]),
            "host_sync_to_endtrace_ms": host_total,
            "tiling_status": status,
            "block_dim": block_dim,
        })

    out = open(args.out, "w", newline="") if args.out else sys.stdout
    writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()) if rows else [])
    if rows:
        writer.writeheader()
        writer.writerows(rows)
    if args.out:
        out.close()


if __name__ == "__main__":
    main()
