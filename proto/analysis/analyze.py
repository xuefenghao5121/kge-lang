"""实验分析：逐次记录 → 按配置汇总 p50/p95 → 迁移点 / Q_min → 作图。

用法（在项目根目录执行）：
  python3 -m proto.analysis.analyze --runs data/e1_runs.csv --out data/e1.csv --kind e1
run_matrix.py 跑完一个实验后会自动调用这里的 run()。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from proto.recorder.recorder import METRIC_COLUMNS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONFIG_COLS = ["experiment", "mode", "Q", "topk", "profile", "td_us", "n_workers", "chunk_size", "lock_fraction"]
PROFILE_ORDER = {"small": 0, "medium": 1, "large": 2}
MODE_ORDER = ["serial", "stage_process", "relation_process", "stage_thread", "relation_thread"]
COLORS = {
    "serial": "black",
    "stage_process": "tab:blue",
    "relation_process": "tab:red",
    "stage_thread": "tab:green",
    "relation_thread": "tab:orange",
}
GO_LINE = 1.5  # Go：Host 压缩 ≥ 1.5×
NOGO_LINE = 1.3  # No-Go：Host 压缩 < 1.3×


def load_runs(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["repeat"] >= 1].copy()
    df["chunk_size"] = df["chunk_size"].fillna(0).astype(int)
    if "lock_fraction" not in df.columns:
        df["lock_fraction"] = 0.0
    return df


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """按配置汇总。每个指标给 p50 和 p95，再附上相对 serial 的倍数。"""
    metrics = [c for c in METRIC_COLUMNS if c in runs.columns]
    rows = []
    for key, grp in runs.groupby(CONFIG_COLS, dropna=False, sort=False):
        row = dict(zip(CONFIG_COLS, key))
        row["n"] = int(len(grp))
        for m in metrics:
            row[f"{m}_p50"] = float(grp[m].median())
            row[f"{m}_p95"] = float(grp[m].quantile(0.95))
        rows.append(row)
    agg = pd.DataFrame(rows)
    # serial 基线只按 Q/profile/Td/锁占比匹配：它没有 worker 数和分块的概念；E5 里串行也按同样的锁占比跑
    base_cols = [c for c in CONFIG_COLS if c not in ("mode", "n_workers", "chunk_size")]
    base = agg[agg["mode"] == "serial"][base_cols + ["host_parallel_us_p50", "host_parallel_us_p95", "e2e_us_p50"]]
    base = base.rename(
        columns={
            "host_parallel_us_p50": "serial_host_p50",
            "host_parallel_us_p95": "serial_host_p95",
            "e2e_us_p50": "serial_e2e_p50",
        }
    )
    agg = agg.merge(base, on=base_cols, how="left")
    agg["speedup_vs_serial"] = agg["serial_host_p50"] / agg["host_parallel_us_p50"]
    agg["e2e_ratio_vs_serial"] = agg["e2e_us_p50"] / agg["serial_e2e_p50"]
    agg["net_benefit_us"] = agg["serial_host_p50"] - agg["host_parallel_us_p50"]
    agg["p95_ratio_vs_serial"] = agg["host_parallel_us_p95"] / agg["serial_host_p95"]
    if "bg_overlap" in runs.columns:
        share = runs.groupby(CONFIG_COLS, dropna=False, sort=False)["bg_overlap"].mean()
        agg["bg_overlap_share"] = [float(share.get(tuple(r[c] for c in CONFIG_COLS), 0.0)) for _, r in agg.iterrows()]
    return agg.sort_values(["experiment", "profile", "td_us", "Q", "n_workers", "mode"]).reset_index(drop=True)


def select(df: pd.DataFrame, **filters) -> pd.DataFrame:
    out = df
    for col, value in filters.items():
        out = out[out[col] == value]
    return out


def td_cross(agg: pd.DataFrame, mode: str, ratio: float = 1.05, **sel) -> dict:
    """迁移点 Td_cross = min{Td | E2E ≤ ratio × DeviceExecTotal}，网格点之间按 log(Td) 线性插值。"""
    out = {"mode": mode, **sel, "ratio": ratio, "td_cross_us": None, "bracketed": False, "note": ""}
    rows = select(agg, mode=mode, **sel)
    rows = rows[rows["td_us"] > 0].sort_values("td_us")
    if rows.empty:
        out["note"] = "没有 Td > 0 的数据"
        return out
    tds = rows["td_us"].to_numpy(dtype=float)
    r = (rows["e2e_us_p50"] / rows["device_exec_us_p50"]).to_numpy(dtype=float)
    hit = np.nonzero(r <= ratio)[0]
    if hit.size == 0:
        out["note"] = "扫描范围内未达到迁移点，需要更大的 Td"
        return out
    i = int(hit[0])
    if i == 0:
        out["td_cross_us"] = float(tds[0])
        out["note"] = "第一个网格点已越过迁移点，实际迁移点更小"
        return out
    t0, t1, r0, r1 = tds[i - 1], tds[i], r[i - 1], r[i]
    frac = (r0 - ratio) / (r0 - r1) if r0 != r1 else 0.0
    out["td_cross_us"] = float(t0 * (t1 / t0) ** frac)
    out["bracketed"] = True
    return out


def q_min(agg: pd.DataFrame, mode: str, ratio: float = 0.95, **sel) -> dict:
    """净收益阈值 Q_min = min{Q | E2E_parallel ≤ ratio × E2E_serial}。"""
    out = {"mode": mode, **sel, "ratio": ratio, "q_min": None, "note": ""}
    rows = select(agg, mode=mode, **sel).sort_values("Q")
    if rows.empty:
        out["note"] = "没有数据"
        return out
    hit = rows[rows["e2e_ratio_vs_serial"] <= ratio]
    if hit.empty:
        out["note"] = "扫描范围内没有净收益"
        return out
    out["q_min"] = int(hit["Q"].iloc[0])
    return out


def drift_table(runs: pd.DataFrame, value_col: str = "host_parallel_us") -> pd.DataFrame:
    """同一配置在不同轮次之间的中位数漂移，用来判断测量期间机器状态是否稳定。"""
    rows = []
    for key, grp in runs.groupby(CONFIG_COLS, dropna=False, sort=False):
        med = grp.groupby("round")[value_col].median()
        lo, hi = float(med.min()), float(med.max())
        rows.append(
            {
                **dict(zip(CONFIG_COLS, key)),
                "n_rounds": int(len(med)),
                "p50_min": lo,
                "p50_max": hi,
                "drift_pct": (hi / lo - 1.0) * 100.0 if lo else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _ordered_modes(df: pd.DataFrame) -> list[str]:
    return [m for m in MODE_ORDER if m in set(df["mode"])]


def _finite(rows: pd.DataFrame, y: str) -> pd.DataFrame:
    """去掉 y 为空的行：没有 serial 基线时倍数算不出来。"""
    return rows[rows[y].notna()]


def _style(ax, xlabel, ylabel, title):
    ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8)


def plot_e1(agg: pd.DataFrame, path) -> None:
    """压缩比随 Q 的变化，每个 profile 一个子图。纵轴是 makespan 相对 serial 的倍数。"""
    profiles = sorted(agg["profile"].unique(), key=lambda p: PROFILE_ORDER.get(p, 99))
    n_main = int(agg.loc[agg["mode"] != "serial", "n_workers"].max())
    fig, axes = plt.subplots(1, len(profiles), figsize=(5.4 * len(profiles), 4.4), squeeze=False)
    for ax, prof in zip(axes[0], profiles):
        for mode in _ordered_modes(agg):
            rows = _finite(select(agg, profile=prof, mode=mode, n_workers=n_main), "speedup_vs_serial").sort_values("Q")
            if not rows.empty:
                ax.plot(rows["Q"], rows["speedup_vs_serial"], marker="o", color=COLORS.get(mode), label=mode)
        ax.axhline(GO_LINE, ls="--", color="tab:purple", lw=1)
        ax.axhline(NOGO_LINE, ls=":", color="gray", lw=1)
        _style(ax, "Q (relations per batch)", "host speedup vs serial (makespan)", f"profile = {prof}, workers = {n_main}")
    fig.suptitle("E1  Host dispatch speedup vs serial (p50; dashed = Go 1.5x, dotted = No-Go 1.3x)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _worker_counts(agg: pd.DataFrame) -> list[int]:
    """并行模式用过的 worker 数（serial 行的 n_workers 是 0，不算）。"""
    return sorted(int(n) for n in agg.loc[agg["mode"] != "serial", "n_workers"].unique())


def plot_e1b(agg: pd.DataFrame, path) -> None:
    """固定 Q 和 profile，压缩比随 worker 数的变化。"""
    n_vals = _worker_counts(agg)
    if len(n_vals) < 2:
        return
    ref = _finite(select(agg, mode="serial"), "host_parallel_us_p50")
    if ref.empty:
        return
    q_ref = int(ref["Q"].iloc[0])
    prof_ref = str(ref["profile"].iloc[0])
    serial = float(ref["host_parallel_us_p50"].iloc[0])
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(n_vals, n_vals, ls=":", color="gray", label="ideal (linear)")
    for mode in _ordered_modes(agg):
        rows = _finite(select(agg, mode=mode, Q=q_ref, profile=prof_ref), "speedup_vs_serial").sort_values("n_workers")
        if rows.empty:
            continue
        ax.plot(rows["n_workers"], serial / rows["host_parallel_us_p50"], marker="o", color=COLORS.get(mode), label=mode)
    _style(ax, "workers (P-cores)", "host speedup vs serial (makespan)", f"E1b  worker scaling, Q = {q_ref}, profile = {prof_ref}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_e2(agg: pd.DataFrame, path, cross: pd.DataFrame | None = None) -> None:
    """端到端随 Td 的变化，双对数；虚线是 Device Bound 的参考线 Q·Td，竖线是迁移点。"""
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    q = int(agg["Q"].iloc[0])
    td = sorted(float(t) for t in agg["td_us"].unique() if t > 0)
    ax.plot(td, [q * t for t in td], ls="--", color="gray", label=f"device bound: Q*Td (Q={q})")
    for mode in _ordered_modes(agg):
        rows = _finite(select(agg, mode=mode), "e2e_us_p50").sort_values("td_us")
        pos = rows[rows["td_us"] > 0]
        if pos.empty:
            continue
        ax.plot(pos["td_us"], pos["e2e_us_p50"], marker="o", color=COLORS.get(mode), label=mode)
        if cross is not None:
            c = select(cross, mode=mode)
            if not c.empty and pd.notna(c["td_cross_us"].iloc[0]):
                ax.axvline(float(c["td_cross_us"].iloc[0]), color=COLORS.get(mode), ls=":", lw=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Td (us per relation)")
    ax.set_ylabel("E2E (us, p50)")
    ax.set_title("E2  end-to-end vs device latency (dotted vertical = Td_cross per mode)")
    ax.grid(True, which="both", alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_e3(agg: pd.DataFrame, path, qmins: pd.DataFrame | None = None) -> None:
    """净收益阈值：左图是并行/串行的 E2E 比，右图是 Host makespan 的净收益。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    profiles = sorted(agg["profile"].unique(), key=lambda p: PROFILE_ORDER.get(p, 99))
    styles = {p: ("-s" if i == 0 else "--^") for i, p in enumerate(profiles)}
    plotted = False
    for prof in profiles:
        for mode in _ordered_modes(agg):
            if mode == "serial":
                continue
            rows = _finite(select(agg, mode=mode, profile=prof), "e2e_ratio_vs_serial").sort_values("Q")
            if rows.empty:
                continue
            plotted = True
            color = COLORS.get(mode)
            ax1.plot(rows["Q"], rows["e2e_ratio_vs_serial"], styles[prof], color=color, ms=5, label=f"{mode} / {prof}")
            ax2.plot(rows["Q"], rows["net_benefit_us"], styles[prof], color=color, ms=5, label=f"{mode} / {prof}")
            if qmins is not None:
                qm = select(qmins, mode=mode, profile=prof)
                if not qm.empty and pd.notna(qm["q_min"].iloc[0]):
                    ax1.axvline(float(qm["q_min"].iloc[0]), color=color, ls=":", lw=1.2)
    if not plotted:
        plt.close(fig)
        return
    ax1.axhline(0.95, ls="--", color="tab:purple", lw=1)
    _style(ax1, "Q (relations per batch)", "E2E parallel / E2E serial (p50)", "net benefit ratio (dotted vertical = Q_min)")
    _style(ax2, "Q (relations per batch)", "serial makespan - parallel makespan (us)", "net benefit (host dispatch)")
    fig.suptitle("E3  net benefit threshold (dashed line: ratio = 0.95)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def lock_threshold(agg: pd.DataFrame, mode: str, level: float = GO_LINE, **sel) -> dict:
    """压缩比降到 level 以下的临界锁占比，网格点之间线性插值。低于它的锁占比仍能保住这个压缩比。"""
    out = {"mode": mode, "level": level, "lock_fraction": None, "note": ""}
    rows = _finite(select(agg, mode=mode, **sel), "speedup_vs_serial").sort_values("lock_fraction")
    if rows.empty:
        out["note"] = "没有数据"
        return out
    frac = rows["lock_fraction"].to_numpy(dtype=float)
    speed = rows["speedup_vs_serial"].to_numpy(dtype=float)
    hit = np.nonzero(speed < level)[0]
    if hit.size == 0:
        out["note"] = "扫描范围内压缩比始终不低于阈值"
        return out
    i = int(hit[0])
    if i == 0:
        out["lock_fraction"] = float(frac[0])
        out["note"] = "无锁时就已经低于阈值"
        return out
    f0, f1, s0, s1 = frac[i - 1], frac[i], speed[i - 1], speed[i]
    out["lock_fraction"] = float(f0 + (f1 - f0) * (s0 - level) / (s0 - s1)) if s0 != s1 else float(f0)
    return out


def plot_e5(agg: pd.DataFrame, path) -> None:
    """压缩比随全局锁占比的变化；虚线是 Amdahl 上界 1 / (f + (1-f)/N)。"""
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    n_workers = _worker_counts(agg)
    n = max(n_workers) if n_workers else 1
    frac = np.linspace(0.0, max(0.5, float(agg["lock_fraction"].max())), 200)
    ax.plot(frac, 1.0 / (frac + (1.0 - frac) / n), ls="--", color="gray", label=f"Amdahl bound, N={n}")
    for mode in _ordered_modes(agg):
        if mode == "serial":
            continue
        rows = _finite(select(agg, mode=mode), "speedup_vs_serial").sort_values("lock_fraction")
        if rows.empty:
            continue
        ax.plot(rows["lock_fraction"], rows["speedup_vs_serial"], marker="o", color=COLORS.get(mode), label=mode)
    ax.axhline(GO_LINE, ls="--", color="tab:purple", lw=1, label="Go 1.5x")
    ax.axhline(NOGO_LINE, ls=":", color="gray", lw=1, label="No-Go 1.3x")
    ax.set_xlabel("lock fraction (share of host task under a global lock)")
    ax.set_ylabel("host speedup vs serial (makespan, p50)")
    ax.set_title("E5  sensitivity to global-lock fraction")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(kind: str, runs_path, out_path, plots_dir, quiet: bool = False) -> dict:
    """汇总一个实验：写汇总 CSV、派生表和图。返回汇总表和派生表。"""
    runs = load_runs(runs_path)
    agg = aggregate(runs)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_path, index=False)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    result = {"agg": agg, "runs": runs}
    drift = drift_table(runs)
    drift.to_csv(out_path.with_name(f"{out_path.stem}_drift.csv"), index=False)
    result["drift"] = drift
    prefix = out_path.stem

    if kind == "e1":
        plot_e1(agg, plots_dir / "e1_host_compression.png")
        if len(_worker_counts(agg)) > 1:
            plot_e1b(agg, plots_dir / "e1b_worker_scaling.png")
    elif kind == "e2":
        serial = select(agg, mode="serial")
        q = int(serial["Q"].iloc[0])
        prof = str(serial["profile"].iloc[0])
        cross = pd.DataFrame([td_cross(agg, m, Q=q, profile=prof) for m in _ordered_modes(agg)])
        s_cross = float(select(cross, mode="serial")["td_cross_us"].iloc[0]) if pd.notna(select(cross, mode="serial")["td_cross_us"].iloc[0]) else None
        if s_cross:
            cross["shift_vs_serial"] = [
                (s_cross - t) / s_cross * 100.0 if pd.notna(t) else float("nan") for t in cross["td_cross_us"]
            ]
        cross.to_csv(out_path.with_name(f"{prefix}_crossing.csv"), index=False)
        plot_e2(agg, plots_dir / "e2_e2e_vs_td.png", cross)
        result["cross"] = cross
    elif kind == "e3":
        qmins = pd.DataFrame(
            [q_min(agg, m, profile=p) for m in _ordered_modes(agg) if m != "serial" for p in sorted(agg["profile"].unique(), key=lambda p: PROFILE_ORDER.get(p, 99))]
        )
        qmins.to_csv(out_path.with_name(f"{prefix}_qmin.csv"), index=False)
        plot_e3(agg, plots_dir / "e3_net_benefit.png", qmins)
        result["qmin"] = qmins
    elif kind == "e1b":
        plot_e1b(agg, plots_dir / "e1b_worker_scaling.png")
    elif kind == "e5":
        ref = select(agg, mode="relation_process")
        q = int(ref["Q"].iloc[0]) if not ref.empty else int(agg["Q"].iloc[0])
        prof = str(ref["profile"].iloc[0]) if not ref.empty else str(agg["profile"].iloc[0])
        thr = pd.DataFrame([lock_threshold(agg, m, Q=q, profile=prof) for m in ("stage_process", "relation_process")])
        thr.to_csv(out_path.with_name(f"{prefix}_threshold.csv"), index=False)
        plot_e5(agg, plots_dir / "e5_lock_fraction.png")
        result["threshold"] = thr

    if not quiet:
        print(f"[analyze] {kind}: {len(runs)} runs -> {len(agg)} configs -> {out_path}")
        if "cross" in result:
            print(result["cross"].to_string(index=False))
        if "qmin" in result:
            print(result["qmin"].to_string(index=False))
        if "threshold" in result:
            print(result["threshold"].to_string(index=False))
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="汇总实验数据并作图")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", required=True, choices=["e1", "e1b", "e2", "e3", "e5"])
    ap.add_argument("--plots-dir", default="plots")
    args = ap.parse_args()
    run(args.kind, args.runs, args.out, args.plots_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
