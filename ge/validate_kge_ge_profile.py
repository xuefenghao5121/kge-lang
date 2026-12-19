#!/usr/bin/env python3
"""Validate kge-lang relation orchestration using real GE Host profiles and a fixed device model.

Host timelines:
- serial: one GE worker process handles Q relations sequentially (host-only run_graph).
- kge-parallel: W GE worker processes handle Q/W relations concurrently (host-only run_graph);
  each worker timeline is normalized to start at t=0 to remove cross-process barrier jitter.
- gemm-graph baseline: one GE dynamic graph containing Q independent relation nodes
  (steady host-only run_graph total), with per-node launch ordering/fractions taken from
  the instrumented GE steady run.
Device model:
- single FCFS server, fixed per-relation service time Td (ms), identical for all modes.
"""
import csv
import json
import re
import datetime
import os


Q = 128
N = 256
TD_MS = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.15, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
GE_GRAPH_HOST_MS = 15.689
GE_GRAPH_Q = 128
GE_LAUNCH_FRACTIONS_FILE = "data/ge_multi_q128_launch_fractions.json"


def load_worker_calls(rep_dir, W):
    normed = []
    for w in range(W):
        p = os.path.join(rep_dir, f"result_{w}.json")
        data = json.load(open(p))
        calls = data["calls"]
        t0 = calls[0]["start"]
        for c in calls:
            normed.append(((c["start"] - t0) * 1000.0, (c["end"] - t0) * 1000.0))
    # t=0 is the earliest worker start (each worker normalized to 0)
    return normed


def simulate_device(calls, td_ms):
    """calls: list of (host_start_ms, launch_ready_ms) relative to t=0."""
    # device arrival occurs when relation's Launch finishes (call end)
    arrivals = sorted(e for _, e in calls)
    server_free = 0.0
    for a in arrivals:
        start = max(a, server_free)
        server_free = start + td_ms
    e2e = server_free  # t=0 is first host start
    return e2e


def parse_ge_launch_fractions(path, q):
    data = json.load(open(path))
    return data["launch_fractions"]


def main():
    calls_serial = load_worker_calls("data/ge_hostonly_runs/W1_Q128", 1)
    calls_w2 = load_worker_calls("data/ge_hostonly_runs/W2_Q128", 2)
    calls_w4 = load_worker_calls("data/ge_hostonly_runs/W4_Q128", 4)
    fracs = parse_ge_launch_fractions(GE_LAUNCH_FRACTIONS_FILE, GE_GRAPH_Q)
    calls_ge = [(0.0, f * GE_GRAPH_HOST_MS) for f in fracs]

    modes = {
        "serial": calls_serial,
        "kge_w2": calls_w2,
        "kge_w4": calls_w4,
        "ge_single_graph": calls_ge,
    }
    host_span = {m: max(e for _, e in c) for m, c in modes.items()}
    rows = []
    for td in TD_MS:
        e2e = {}
        for m, c in modes.items():
            e2e[m] = simulate_device(c, td)
        device_total = Q * td
        for m in modes:
            rows.append({
                "mode": m,
                "Q": Q,
                "N": N,
                "Td_ms": f"{td:.3f}",
                "host_span_ms": f"{host_span[m]:.3f}",
                "device_exec_total_ms": f"{device_total:.3f}",
                "e2e_ms": f"{e2e[m]:.3f}",
                "e2e_vs_serial": f"{e2e[m] / e2e['serial']:.3f}",
                "e2e_vs_ge_graph": f"{e2e[m] / e2e['ge_single_graph']:.3f}",
                "device_util": f"{device_total / e2e[m]:.3f}",
            })
    with open("data/kge_ge_validation_e2e.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Td_cross: min Td where E2E <= 1.05 * DeviceExecTotal
    def td_cross(mode):
        for td in TD_MS:
            e = simulate_device(modes[mode], td)
            if e <= 1.05 * Q * td:
                return td
        return None

    summary = []
    for m in modes:
        summary.append({
            "mode": m,
            "Q": Q,
            "host_span_ms": f"{host_span[m]:.3f}",
            "host_compression_vs_serial": f"{host_span['serial'] / host_span[m]:.3f}",
            "td_cross_ms": td_cross(m),
        })
    with open("data/kge_ge_host_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("Host summary:")
    for r in summary:
        print(r)
    print("E2E at Td=0.05ms (50us):")
    for r in rows:
        if r["Td_ms"] == "0.050":
            print(r)


if __name__ == "__main__":
    main()
