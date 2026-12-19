#!/usr/bin/env python3
import argparse
import csv
import io
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "cpp" / "build" / "host_pipeline_proto"
DATA_DIR = ROOT / "data"
METRIC_COLS = [
    "host_serial_us",
    "host_parallel_us",
    "host_drain_us",
    "host_wall_us",
    "host_compression",
    "device_exec_us",
    "e2e_us",
    "overlap_ratio",
    "host_bound_fraction",
    "first_launch_us",
    "dispatch_latency_us",
]
KEY_COLS = ["mode", "Q", "profile", "n_workers", "chunk_size", "lock_fraction", "td_us"]


class Runner:
    def __init__(self, binary: Path):
        self.binary = binary
        self.passes = {}

    def run_raw(self, args):
        proc = subprocess.run(
            [str(self.binary), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"binary failed ({proc.returncode}): {' '.join(args)}\n{proc.stderr}\n{proc.stdout}")
        return proc.stdout

    def calibrate(self, profile: str):
        if profile in self.passes:
            return self.passes[profile]
        out = self.run_raw(["--profile", profile, "--print-passes"])
        lines = dict(line.split() for line in out.strip().splitlines() if " " in line)
        if "passes" not in lines:
            raise RuntimeError(f"bad calibration output: {out!r}")
        passes = [int(x) for x in lines["passes"].split(",")]
        calib = [float(x) for x in lines.get("calib_us", "0,0,0").split(",")]
        self.passes[profile] = (passes, calib)
        print(f"[calib] {profile} passes={passes} actual_us={calib}", flush=True)
        return self.passes[profile]

    def run_config(self, experiment, mode, Q, profile, workers, chunk_size, repeats, warmup, td_us=0.0, lock_fraction=0.0):
        passes, _calib = self.calibrate(profile)
        args = [
            "--mode", mode,
            "--Q", str(Q),
            "--profile", profile,
            "--workers", str(workers),
            "--chunk-size", str(chunk_size),
            "--repeats", str(repeats),
            "--warmup", str(warmup),
            "--td-us", str(td_us),
            "--lock-fraction", str(lock_fraction),
            "--passes", ",".join(str(p) for p in passes),
            "--serial-cpu", "0",
            "--parent-cpu", "39",
        ]
        out = self.run_raw(args)
        reader = csv.DictReader(io.StringIO(out))
        rows = []
        for raw in reader:
            row = {"experiment": experiment}
            for k, v in raw.items():
                if k in ("mode", "profile"):
                    row[k] = v
                elif k in ("Q", "topk", "n_workers", "chunk_size", "repeat", "n_host_events", "n_device_events",
                           "passes_infer", "passes_tiling", "passes_mem"):
                    row[k] = int(float(v))
                elif k in ("checksum",):
                    row[k] = int(v)
                else:
                    row[k] = float(v)
            rows.append(row)
        return rows


def write_runs(name, rows):
    path = DATA_DIR / f"cpp_{name}_runs.csv"
    df = pd.DataFrame(rows)
    ordered = ["experiment", "mode", "Q", "topk", "profile", "n_workers", "chunk_size", "lock_fraction", "td_us",
               "repeat"] + [c for c in df.columns if c not in {
                   "experiment", "mode", "Q", "topk", "profile", "n_workers", "chunk_size", "lock_fraction", "td_us", "repeat"}]
    df = df[[c for c in ordered if c in df.columns]]
    df.to_csv(path, index=False)
    print(f"[write] {path} ({len(df)} rows)", flush=True)
    return df


def summarize(name, df):
    group_cols = [c for c in KEY_COLS if c in df.columns]
    agg = df.groupby(group_cols, dropna=False)[METRIC_COLS].median().reset_index()
    agg["n"] = df.groupby(group_cols, dropna=False).size().values
    agg["checksum"] = df.groupby(group_cols, dropna=False)["checksum"].first().values
    agg["n_host_events"] = df.groupby(group_cols, dropna=False)["n_host_events"].first().values
    agg["n_device_events"] = df.groupby(group_cols, dropna=False)["n_device_events"].first().values
    agg = agg.rename(columns={c: f"{c}_p50" for c in METRIC_COLS})
    if "serial" in set(agg["mode"]):
        serial = agg[agg["mode"] == "serial"].set_index(["Q", "profile", "td_us"] if "td_us" in agg.columns else ["Q", "profile"])
        sp = []
        sr = []
        for _, row in agg.iterrows():
            if row["mode"] == "serial":
                sp.append(1.0)
                sr.append(1.0)
                continue
            idx = (row["Q"], row["profile"], row["td_us"]) if "td_us" in agg.columns else (row["Q"], row["profile"])
            if idx in serial.index:
                base = serial.loc[idx]
                sp.append(float(base["host_parallel_us_p50"] / row["host_parallel_us_p50"]))
                sr.append(float(base["e2e_us_p50"] / row["e2e_us_p50"]))
            else:
                sp.append(float("nan"))
                sr.append(float("nan"))
        agg["speedup_vs_serial"] = sp
        agg["e2e_speedup_vs_serial"] = sr
    path = DATA_DIR / f"cpp_{name}.csv"
    agg.to_csv(path, index=False)
    print(f"[write] {path} ({len(agg)} rows)", flush=True)
    return agg


def suite_e1(runner, repeats=3, warmup=1):
    rows = []
    for profile in ("small", "medium", "large"):
        for q in (8, 32, 128):
            rows += runner.run_config("cpp_e1", "serial", q, profile, 0, 0, repeats, warmup)
            rows += runner.run_config("cpp_e1", "relation", q, profile, 27, 1, repeats, warmup)
            print(f"[e1] {profile} Q={q} done", flush=True)
    df = write_runs("e1", rows)
    return summarize("e1", df)


def suite_e1b(runner, repeats=3, warmup=1):
    rows = []
    rows += runner.run_config("cpp_e1b", "serial", 128, "medium", 0, 0, repeats, warmup)
    for n in (1, 2, 4, 8, 16, 27):
        rows += runner.run_config("cpp_e1b", "relation", 128, "medium", n, 1, repeats, warmup)
        print(f"[e1b] N={n} done", flush=True)
    df = write_runs("e1b", rows)
    return summarize("e1b", df)


def suite_chunks(runner, repeats=3, warmup=1):
    rows = []
    for q in (64, 128):
        rows += runner.run_config("cpp_chunks", "serial", q, "medium", 0, 0, repeats, warmup)
        for chunk in (1, 0):
            rows += runner.run_config("cpp_chunks", "relation", q, "medium", 27, chunk, repeats, warmup)
        print(f"[chunks] Q={q} done", flush=True)
    df = write_runs("chunks", rows)
    return summarize("chunks", df)


def suite_e3(runner, repeats=2, warmup=1):
    rows = []
    for profile in ("small", "medium"):
        for q in (1, 2, 4, 8, 16, 32, 64, 128):
            rows += runner.run_config("cpp_e3", "serial", q, profile, 0, 0, repeats, warmup, td_us=50.0)
            rows += runner.run_config("cpp_e3", "relation", q, profile, 27, 1, repeats, warmup, td_us=50.0)
        print(f"[e3] {profile} done", flush=True)
    df = write_runs("e3", rows)
    agg = summarize("e3", df)
    qrows = []
    for (profile,), group in agg.groupby(["profile"]):
        serial = group[group["mode"] == "serial"].set_index("Q")
        rel = group[group["mode"] == "relation"].sort_values("Q")
        qmin = None
        detail = []
        for _, row in rel.iterrows():
            q = int(row["Q"])
            if q in serial.index:
                ratio = float(row["e2e_us_p50"] / serial.loc[q, "e2e_us_p50"])
                detail.append((q, ratio))
                if qmin is None and ratio <= 0.95:
                    qmin = q
        for q, ratio in detail:
            qrows.append({"profile": profile, "Q": q, "e2e_ratio_vs_serial": ratio,
                          "q_min": qmin if qmin is not None else -1})
    qdf = pd.DataFrame(qrows)
    qdf.to_csv(DATA_DIR / "cpp_e3_qmin.csv", index=False)
    print(f"[write] {DATA_DIR / 'cpp_e3_qmin.csv'}", flush=True)
    return agg


def suite_e5(runner, repeats=3, warmup=1):
    rows = []
    rows += runner.run_config("cpp_e5", "serial", 128, "medium", 0, 0, repeats, warmup, lock_fraction=0.0)
    for lf in (0.0, 0.05, 0.1, 0.2, 0.5, 0.6, 0.7):
        rows += runner.run_config("cpp_e5", "relation", 128, "medium", 27, 1, repeats, warmup, lock_fraction=lf)
        print(f"[e5] lock={lf} done", flush=True)
    df = write_runs("e5", rows)
    agg = summarize("e5", df)
    serial = agg[agg["mode"] == "serial"].iloc[0]
    base = float(serial["host_parallel_us_p50"])
    rel = agg[agg["mode"] == "relation"].sort_values("lock_fraction")
    levels = []
    for _, row in rel.iterrows():
        levels.append((float(row["lock_fraction"]), base / float(row["host_parallel_us_p50"])))
    threshold = None
    for (f0, s0), (f1, s1) in zip(levels, levels[1:]):
        if s0 >= 1.5 > s1:
            threshold = f0 + (f1 - f0) * (s0 - 1.5) / (s0 - s1)
            break
    tdf = pd.DataFrame([{"mode": "relation", "level": 1.5,
                         "lock_fraction": threshold if threshold is not None else float("nan")}])
    tdf.to_csv(DATA_DIR / "cpp_e5_threshold.csv", index=False)
    print(f"[write] {DATA_DIR / 'cpp_e5_threshold.csv'} threshold={threshold}", flush=True)
    return agg


def suite_e2(runner, repeats=2, warmup=0):
    _passes, calib = runner.calibrate("medium")
    per_rel_us = sum(calib)
    rhos = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
    rows = []
    for rho in rhos:
        td_us = per_rel_us * rho
        rows += runner.run_config("cpp_e2", "serial", 128, "medium", 0, 0, repeats, warmup, td_us=td_us)
        rows += runner.run_config("cpp_e2", "relation", 128, "medium", 27, 1, repeats, warmup, td_us=td_us)
        print(f"[e2] rho={rho} td={td_us:.1f}us done", flush=True)
    df = write_runs("e2", rows)
    agg = summarize("e2", df)
    cross_rows = []
    for mode in ("serial", "relation"):
        sub = agg[(agg["mode"] == mode) & (agg["td_us"] > 0)].sort_values("td_us")
        pts = [(float(r["td_us"]), float(r["e2e_us_p50"]), float(r["device_exec_us_p50"])) for _, r in sub.iterrows()]
        ratios = [(td, e2e / dev if dev > 0 else float("inf")) for td, e2e, dev in pts]
        cross = None
        bracketed = False
        hit = None
        for i, (_td, ratio) in enumerate(ratios):
            if ratio <= 1.05:
                hit = i
                break
        if hit == 0:
            cross = ratios[0][0]
        elif hit is not None:
            td0, r0 = ratios[hit - 1]
            td1, r1 = ratios[hit]
            if r0 != r1:
                frac = (r0 - 1.05) / (r0 - r1)
                cross = math.exp(math.log(td0) + (math.log(td1) - math.log(td0)) * frac)
                bracketed = True
        for (td, ratio) in ratios:
            cross_rows.append({"mode": mode, "td_us": td, "e2e_ratio_to_device_exec": ratio,
                               "td_cross_us": cross if cross is not None else float("nan"), "bracketed": bracketed})
    cdf = pd.DataFrame(cross_rows)
    cdf.to_csv(DATA_DIR / "cpp_e2_crossing.csv", index=False)
    print(f"[write] {DATA_DIR / 'cpp_e2_crossing.csv'}", flush=True)
    return agg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["all", "e1", "e1b", "chunks", "e3", "e5", "e2"])
    ap.add_argument("--binary", default=str(DEFAULT_BIN))
    args = ap.parse_args()
    binary = Path(args.binary)
    if not binary.exists():
        print(f"missing binary: {binary}", file=sys.stderr)
        return 2
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    runner = Runner(binary)
    suites = ["e1b", "chunks", "e3", "e5", "e2", "e1"] if args.suite == "all" else [args.suite]
    for name in suites:
        print(f"=== suite {name} ===", flush=True)
        if name == "e1":
            agg = suite_e1(runner)
        elif name == "e1b":
            agg = suite_e1b(runner)
        elif name == "chunks":
            agg = suite_chunks(runner)
        elif name == "e3":
            agg = suite_e3(runner)
        elif name == "e5":
            agg = suite_e5(runner)
        elif name == "e2":
            agg = suite_e2(runner)
        print(agg.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
