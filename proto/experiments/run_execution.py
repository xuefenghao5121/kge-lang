"""Paired KV execution benchmark. Run as python -m proto.experiments.run_execution."""
from __future__ import annotations

import argparse
import json
import os
import random
from concurrent.futures import as_completed
from dataclasses import asdict
from time import perf_counter_ns as clock

import numpy as np

from proto.descriptors.generator import generate
from proto.execution.kv import ReadStats, execute, plan_kv
from proto.orchestrator.base import chunked
from proto.orchestrator.executors import HostPool

MODES = ("direct", "fixed", "chain", "tiled", "shared", "auto")
# HostPool uses fork. The immutable KV matrix is inherited, not sent per job.
KV: np.ndarray


def baseline(items, fixed):
    """Ordinary pool, no plan creation or planner validation."""
    stats = ReadStats()
    out = {}
    for r in items:
        step = 256 if fixed else len(r.topk_indices)
        value = None
        for start in range(0, len(r.topk_indices), step):
            t = clock()
            data = KV[r.topk_indices[start:start + step]]
            stats.move_ns += clock() - t
            stats.gather_rows += len(data)
            stats.gather_calls += 1
            stats.peak_row_bytes = max(stats.peak_row_bytes, data.nbytes)
            if r.reducer["op"] == "sum":
                v = data.sum(axis=0)
                value = v if value is None else value + v
            else:
                v = data.max(axis=0)
                value = v if value is None else np.maximum(value, v)
            del data
        out[r.query_id] = value
    return out, stats


def work(items, mode):
    start = clock()
    if mode in ("direct", "fixed"):
        planned = start
        out, stats = baseline(items, mode == "fixed")
        strategy, reason = mode, "baseline"
    else:
        # Ordinary whole-chain tasks: direct gather/reduce per relation, no sharing.
        plan = plan_kv(items, KV, "direct" if mode == "chain" else mode)
        planned = clock()
        out, stats = execute(plan, KV)
        strategy, reason = plan.strategy, plan.reason
    return out, dict(start_ns=start, planned_ns=planned, end_ns=clock(),
                     strategy=strategy, reason=reason, **asdict(stats))


def measure(pool, chunks, mode, reference):
    start = clock()
    pending = {}
    for items in chunks:
        submitted = clock()
        pending[pool.submit(work, items, mode)] = submitted
    events = []
    output = {}
    for future in as_completed(pending):
        results, event = future.result()
        output.update(results)
        event.update(submit_ns=pending[future], available_ns=clock())
        events.append(event)
    elapsed = clock() - start
    if output.keys() != reference.keys() or any(not np.array_equal(output[q], v) for q, v in reference.items()):
        raise AssertionError(f"{mode} output mismatch")
    for e in events:
        if not e["submit_ns"] <= e["start_ns"] <= e["planned_ns"] <= e["end_ns"] <= e["available_ns"]:
            raise AssertionError("non-causal worker timeline")
    return dict(mode=mode, wall_ms=elapsed / 1e6, submissions=len(events),
                plan_worker_ms=sum(e["planned_ns"] - e["start_ns"] for e in events) / 1e6,
                move_worker_ms=sum(e["move_ns"] for e in events) / 1e6,
                gather_rows=sum(e["gather_rows"] for e in events),
                gather_calls=sum(e["gather_calls"] for e in events),
                peak_row_bytes=max(e["peak_row_bytes"] for e in events), events=events)


def main():
    global KV
    ap = argparse.ArgumentParser(description=__doc__)
    cpus = sorted(os.sched_getaffinity(0))
    ap.add_argument("--workers", type=int, default=max(1, min(3, len(cpus) - 1)))
    ap.add_argument("--queries", type=int, default=32)
    ap.add_argument("--topk", type=int, default=512)
    ap.add_argument("--kv-len", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=24)
    ap.add_argument("--op", choices=["sum", "max"], default="sum")
    ap.add_argument("--jsonl", help="save per-run measurements and timestamps")
    args = ap.parse_args()
    if min(args.workers, args.queries, args.topk, args.chunk, args.repeats) <= 0 or args.topk > args.kv_len:
        ap.error("expected positive sizes and topk <= kv-len")
    KV = np.random.default_rng(44).integers(-10000, 10001, (args.kv_len, 96), dtype=np.int32)
    KV.flags.writeable = False
    rng = random.Random(101)
    pool = HostPool("process", args.workers, tuple(cpus[1:] or cpus), cpus[0]).start()
    records = []
    try:
        for rep in range(-2, args.repeats):
            for overlap in ("random", "identical"):
                rels = generate(args.queries, args.topk, args.kv_len, seed=rep + 300)
                for r in rels:
                    r.reducer["op"] = args.op
                    if overlap == "identical":
                        r.topk_indices = rels[0].topk_indices.copy()
                        r.kv_offsets = rels[0].kv_offsets.copy()
                ref = {r.query_id: getattr(KV[r.topk_indices], args.op)(axis=0) for r in rels}
                chunks = chunked(rels, args.chunk)
                for mode in rng.sample(MODES, len(MODES)):
                    row = measure(pool, chunks, mode, ref)
                    if rep >= 0:
                        records.append(dict(rep=rep, overlap=overlap, **row))
    finally:
        pool.shutdown()
    if args.jsonl:
        with open(args.jsonl, "w", encoding="utf8") as f:
            for row in records:
                print(json.dumps(row), file=f)
    print("overlap mode p50_ms p95_ms plan_worker_ms move_worker_ms gather_rows calls peak_row_bytes submits")
    for overlap in ("random", "identical"):
        for mode in MODES:
            rows = [r for r in records if r["mode"] == mode and r["overlap"] == overlap]
            times = np.percentile([r["wall_ms"] for r in rows], [50, 95])
            stats = [np.median([r[key] for r in rows]) for key in
                     ("plan_worker_ms", "move_worker_ms", "gather_rows", "gather_calls",
                      "peak_row_bytes", "submissions")]
            print(overlap, mode, *(round(float(v), 4) for v in (*times, *stats)))


if __name__ == "__main__":
    main()
