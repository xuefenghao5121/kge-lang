"""Go/No-Go 判据评估：从各实验的汇总表里取出判据对应的数值，写 data/decision_summary.json。

用法（在项目根目录执行，先跑完实验）：
  python3 -m proto.analysis.decision [--actual-relations N]
--actual-relations 是算法团队估计的实际每批关系数；不给的话 Q_min 那条判据标为"待定"。

判据来自 task.md 第 7 节：
  Go    Q=128 medium 下 Host 压缩 ≥ 1.5×；
        E2 在 Td=50 µs 时端到端降低 ≥ 10%，或迁移点相对串行前移 ≥ 15%；
        Q_min ≤ 实际每批关系数
  No-Go Host 压缩 < 1.3×，或 Q_min 大于实际关系数
  M3    并行模式 p95 Host 耗时 ≤ 串行 p95 × 1.1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from proto.analysis.analyze import GO_LINE, NOGO_LINE, aggregate, drift_table, load_runs, select

ROOT = Path(__file__).resolve().parents[2]
PARALLEL_MODES = ["stage_process", "relation_process", "stage_thread", "relation_thread"]
E2_REFERENCE_TD_US = 50.0
SPEEDUP_NAME = "Host 压缩（makespan 口径，serial ÷ 并行）"


def _load(name: str, root: Path) -> pd.DataFrame | None:
    path = root / "data" / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def _load_table(name: str, root: Path) -> pd.DataFrame | None:
    path = root / "data" / name
    return pd.read_csv(path) if path.exists() else None


def _one(df: pd.DataFrame, **sel):
    rows = select(df, **sel)
    return None if rows.empty else rows.iloc[0]


def _num(value):
    return None if value is None or pd.isna(value) else float(value)


def _fmt(value, digits=2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def evaluate(root: Path = ROOT, actual_relations: int | None = None) -> dict:
    out = {"actual_relations_per_batch": actual_relations, "criteria": [], "data_quality": {}, "verdict": {}}

    def add(mode, name, value, threshold, ok, source) -> None:
        out["criteria"].append({"mode": mode, "name": name, "value": value, "threshold": threshold, "ok": ok, "source": source})

    e1 = _load("e1", root)
    if e1 is not None:
        n_main = int(e1.loc[e1["mode"] != "serial", "n_workers"].max())
        out["n_workers"] = n_main
        for mode in PARALLEL_MODES:
            row = _one(e1, mode=mode, Q=128, profile="medium", td_us=0.0, n_workers=n_main)
            if row is None:
                continue
            speedup = _num(row["speedup_vs_serial"])
            add(mode, SPEEDUP_NAME, speedup, f"≥ {GO_LINE}", speedup >= GO_LINE, "e1: Q=128, medium")
            add(mode, "Host 压缩（task.md 口径，Σ任务耗时 ÷ makespan）", _num(row["host_compression_p50"]), f"≥ {GO_LINE}", None, "e1: Q=128, medium（线程池下该口径被 GIL 等待撑大，仅供参考）")
            add(mode, "Host 压缩 < 1.3× 即 No-Go", speedup, f"< {NOGO_LINE} 为 No-Go", None if speedup is None else speedup >= NOGO_LINE, "e1: Q=128, medium")
            p95_ratio = _num(row["p95_ratio_vs_serial"])
            add(mode, "p95 Host 耗时 ÷ 串行 p95", p95_ratio, "≤ 1.1", None if p95_ratio is None else p95_ratio <= 1.1, "e1: Q=128, medium（M3 门槛）")

    e2 = _load("e2", root)
    cross = _load_table("e2_crossing.csv", root)
    if e2 is not None:
        serial_cross = None
        if cross is not None:
            srow = _one(cross, mode="serial")
            serial_cross = _num(srow["td_cross_us"]) if srow is not None else None
        for mode in PARALLEL_MODES[:2]:
            row = _one(e2, mode=mode, td_us=E2_REFERENCE_TD_US)
            crow = _one(cross, mode=mode) if cross is not None else None
            if row is None:
                continue
            ratio = _num(row["e2e_ratio_vs_serial"])
            reduction = None if ratio is None else 1.0 - ratio
            shift = _num(crow["shift_vs_serial"]) if crow is not None else None
            add(mode, f"E2：Td={E2_REFERENCE_TD_US:.0f} µs 时端到端降低", reduction, "≥ 0.10", None if reduction is None else reduction >= 0.10, "e2: td_us=50")
            add(mode, "E2：迁移点 Td_cross 相对串行前移", None if shift is None else shift / 100.0, "≥ 0.15", None if shift is None else shift >= 15.0, f"e2_crossing.csv（串行 Td_cross = {_fmt(serial_cross, 1)} µs）")
            add(mode, "E2：迁移点判据（前移 ≥15% 或 Td=50 µs 时降低 ≥10%）", None, "二者满足其一", (None if shift is None or reduction is None else (shift >= 15.0 or reduction >= 0.10)), "e2")

    e3 = _load("e3", root)
    qmins = _load_table("e3_qmin.csv", root)
    if qmins is not None:
        for _, qrow in qmins.iterrows():
            qmin = None if pd.isna(qrow["q_min"]) else int(qrow["q_min"])
            threshold = "≤ 实际每批关系数" if actual_relations is None else f"≤ {actual_relations}"
            ok = None
            if qmin is not None and actual_relations is not None:
                ok = qmin <= actual_relations
            add(qrow["mode"], f"Q_min（profile={qrow['profile']}）", qmin, threshold, ok, "e3_qmin.csv")
            if qmin is not None and actual_relations is not None:
                add(qrow["mode"], f"Q_min 大于实际关系数即 No-Go（profile={qrow['profile']}）", qmin, f"> {actual_relations} 为 No-Go", qmin <= actual_relations, "e3_qmin.csv")

    thr = _load_table("e5_threshold.csv", root)
    if thr is not None:
        for _, trow in thr.iterrows():
            add(trow["mode"], f"压缩比降到 {GO_LINE}× 以下的临界锁占比", _num(trow["lock_fraction"]), "仅供参考（E5 追加实验）", None, "e5_threshold.csv")

    key_cols = ["experiment", "mode", "Q", "profile", "td_us", "n_workers", "lock_fraction"]
    for name in ("e1", "e1b", "e2", "e3", "e5"):
        runs_path = root / "data" / f"{name}_runs.csv"
        if not runs_path.exists():
            continue
        runs = load_runs(runs_path)
        if runs.empty:
            continue
        drift = drift_table(runs)
        sizes = runs.groupby(key_cols).size()
        out["data_quality"][name] = {
            "runs": int(len(runs)),
            "configs": int(len(drift)),
            "repeats_min": int(sizes.min()),
            "repeats_max": int(sizes.max()),
            "bg_overlap_share": float(runs["bg_overlap"].mean()) if "bg_overlap" in runs.columns else None,
            "drift_pct_max": float(drift["drift_pct"].max()),
            "drift_pct_median": float(drift["drift_pct"].median()),
            "configs_drift_over_10pct": int((drift["drift_pct"] > 10.0).sum()),
        }

    # 判定按 task.md：三条都满足才是 Go；压缩比 < 1.3× 或 Q_min 超过实际关系数是 No-Go；其余是中间态
    for mode in PARALLEL_MODES:
        mine = [c for c in out["criteria"] if c["mode"] == mode]
        speedup = next((c for c in mine if c["name"] == SPEEDUP_NAME), None)
        if speedup is None:
            continue
        s = speedup["value"]
        qmin_nogo = [c for c in mine if c["name"].startswith("Q_min 大于实际关系数") and c["ok"] is False]
        qmin_pending = any(c["name"].startswith("Q_min（") and c["ok"] is None for c in mine)
        e2 = [c["ok"] for c in mine if c["name"].startswith("E2：迁移点判据")]
        if s < NOGO_LINE:
            out["verdict"][mode] = "No-Go：Host 压缩 < 1.3×"
        elif qmin_nogo:
            out["verdict"][mode] = "No-Go：Q_min 大于实际每批关系数"
        elif s < GO_LINE:
            out["verdict"][mode] = "中间态：Host 压缩在 1.3–1.5× 之间，先优化批处理/IPC 再复测"
        elif e2 and not any(e2):
            out["verdict"][mode] = "不满足 Go：E2 判据未通过"
        elif qmin_pending:
            out["verdict"][mode] = "压缩比与 E2 达标；Q_min 判据待定（需要实际每批关系数）"
        else:
            out["verdict"][mode] = "Go"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Go/No-Go 判据评估")
    ap.add_argument("--actual-relations", type=int, default=None, help="算法团队估计的实际每批关系数")
    args = ap.parse_args()
    out = evaluate(ROOT, args.actual_relations)
    path = ROOT / "data" / "decision_summary.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f"{'模式':<18} {'判据':<44} {'实测':>8}  {'门槛':<22} 结果   来源")
    for c in out["criteria"]:
        ok = {True: "满足", False: "不满足", None: "—"}[c["ok"]]
        value = c["value"]
        text = "—" if value is None else (f"{value:.2f}" if isinstance(value, float) else str(value))
        print(f"{c['mode']:<18} {c['name']:<44} {text:>8}  {str(c['threshold']):<22} {ok}   {c['source']}")
    print()
    for mode, verdict in out["verdict"].items():
        print(f"{mode}: {verdict}")
    print()
    for name, q in out["data_quality"].items():
        print(f"{name}: {q}")
    print(f"\n写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
