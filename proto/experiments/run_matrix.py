"""实验矩阵执行器。

用法（在项目根目录执行）：
  python3 -m proto.experiments.run_matrix --config proto/experiments/configs/e1.yaml [--dry-run]
  python3 -m proto.experiments.run_matrix --selfcheck
断点续跑：同一个 config 再执行一次即可，已完成的 repeat 会跳过。
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from proto.analysis import analyze
from proto.common import loadavg, now_ns, set_affinity, spin_ns
from proto.device.simulator import DeviceSimulator
from proto.orchestrator import ALL_MODES, make_orchestrator
from proto.orchestrator.base import default_chunk_size
from proto.recorder.recorder import METRIC_COLUMNS, RunRecord, compute_metrics
from proto.tasks.host_tasks import TASK_CHAIN
from proto.experiments.session import PlanShrunk, Session, load_calibration

ROOT = Path(__file__).resolve().parents[2]
TAG_COLUMNS = [
    "experiment",
    "run_id",
    "repeat",
    "round",
    "mode",
    "Q",
    "topk",
    "profile",
    "td_us",
    "rho",
    "n_workers",
    "chunk_size",
    "device_mode",
    "lock_fraction",
]
ROW_EXTRA = ["checksum", "bg_overlap", "load_before", "load_after", "wall_time"]
ROW_COLUMNS = TAG_COLUMNS + list(METRIC_COLUMNS) + ROW_EXTRA
DEFAULT_SPEC = {
    "seed": 0,
    "topk": 2048,
    "kv_len": 8192,
    "warmup": 5,
    "repeats": 20,
    "rounds": 4,
    "warm_spin_ms": 100,
    "device_mode": "logical",
    "device_jitter": 0.0,
    "td_us": [],
    "td_rho": [],
    "n_workers": ["max"],
    "lock_fraction": [0.0],
}
ANALYZE_KINDS = ("e1", "e1b", "e2", "e3", "e5")


@dataclass(frozen=True)
class RunConfig:
    mode: str
    Q: int
    profile: str
    td_us: float
    n_workers: int
    topk: int
    chunk_size: int
    rho: float
    lock_fraction: float = 0.0

    @property
    def kind(self) -> str | None:
        return None if self.mode == "serial" else self.mode.rsplit("_", 1)[1]

    @property
    def pool_key(self) -> tuple[str, int] | None:
        return None if self.kind is None else (self.kind, self.n_workers)

    @property
    def key(self) -> tuple:
        return (self.mode, self.Q, self.profile, round(self.td_us, 4), self.n_workers, self.lock_fraction)


def load_spec(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    spec = dict(DEFAULT_SPEC)
    spec.update(user)
    for required in ("name", "modes", "Q", "profiles"):
        if required not in spec:
            raise SystemExit(f"config 缺少字段: {required}")
    return spec


def resolve_n(values, max_n: int) -> list[int]:
    out = []
    for v in values:
        n = max_n if v == "max" else int(v)
        if n < 1 or n > max_n:
            raise SystemExit(f"n_workers={n} 超出范围，这台机器现在有 {max_n} 个可用 worker")
        out.append(n)
    return out


def build_configs(spec: dict, cal, max_n: int) -> list[RunConfig]:
    n_list = resolve_n(spec["n_workers"], max_n)
    locks = [float(f) for f in spec["lock_fraction"]]
    configs = []
    for mode in spec["modes"]:
        if mode not in ALL_MODES:
            raise SystemExit(f"未知的编排模式: {mode}")
        for n in ([0] if mode == "serial" else n_list):
            for q in spec["Q"]:
                chunk = 0 if mode == "serial" else default_chunk_size(q, n)
                for profile in spec["profiles"]:
                    per_rel = cal.host_per_relation_us(profile)
                    tds = [float(t) for t in spec["td_us"]]
                    tds += [float(rho) * per_rel for rho in spec["td_rho"]]
                    for lock in locks:
                        seen = set()
                        for td in sorted(tds):
                            if round(td, 4) in seen:
                                continue
                            seen.add(round(td, 4))
                            configs.append(
                                RunConfig(
                                    mode=mode,
                                    Q=q,
                                    profile=profile,
                                    td_us=td,
                                    n_workers=n,
                                    topk=spec["topk"],
                                    chunk_size=chunk,
                                    rho=td / per_rel if per_rel else 0.0,
                                    lock_fraction=lock,
                                )
                            )
    return configs


def round_of(repeat: int, repeats: int, rounds: int) -> int:
    return (repeat - 1) * rounds // repeats


def run_id(name: str, cfg: RunConfig, repeat: int) -> str:
    return f"{name}:{cfg.mode}:Q{cfg.Q}:{cfg.profile}:td{cfg.td_us:g}:N{cfg.n_workers}:r{repeat}"


def keep_plan(session: Session, retries: int = 10, wait_s: float = 60.0) -> None:
    """每次运行前调用：后台进程换核就重排绑核；可用核因此变少就等它挪走，等不到才停下。

    bg_moved() 和 refresh_plan() 各读一次 /proc，进程在两个核之间来回跳时两次读数可能不一致，
    所以只要重新采样后认为没变，就直接继续跑，不能当成"一直占着"。
    """
    if not session.bg_moved():
        return
    for attempt in range(1, retries + 1):
        try:
            if session.refresh_plan():
                print(f"[setup] 后台进程换核，已重排：worker CPUs {session.cpu_plan.worker_cpus[: session.max_workers]}，避开 {session.cpu_plan.avoided_cpus}", flush=True)
            return
        except PlanShrunk as exc:
            print(f"[setup] {exc}；{wait_s:.0f} s 后重试（{attempt}/{retries}）", flush=True)
            time.sleep(wait_s)
    raise SystemExit("后台进程一直占着实验核，先停下；等它挪走后用同一个命令续跑")


def execute_run(session: Session, spec: dict, cfg: RunConfig, repeat: int, round_idx: int):
    """跑一次，返回 (row, rec, device_events, relations)。"""
    relations = session.relations(cfg.Q)
    for r in relations:
        r.device_delay_us = cfg.td_us
    rec = RunRecord(
        tags={
            "experiment": spec["name"],
            "run_id": run_id(spec["name"], cfg, repeat),
            "repeat": repeat,
            "round": round_idx,
            "mode": cfg.mode,
            "Q": cfg.Q,
            "topk": cfg.topk,
            "profile": cfg.profile,
            "td_us": cfg.td_us,
            "rho": cfg.rho,
            "n_workers": cfg.n_workers,
            "chunk_size": cfg.chunk_size,
            "device_mode": spec["device_mode"],
            "lock_fraction": cfg.lock_fraction,
        }
    )
    warm_ns = int(spec["warm_spin_ms"] * 1e6)
    if cfg.mode == "serial":
        set_affinity({session.cpu_plan.serial_cpu})
        spin_ns(warm_ns)
        pool = None
    else:
        session.warm_parent()
        pool = session.pool(*cfg.pool_key)
        pool.warm_spin(warm_ns)
    bg_overlap = session.bg_overlap(cfg.kind, cfg.n_workers)
    load_before = loadavg()[0]
    device = DeviceSimulator(mode=spec["device_mode"], jitter=spec["device_jitter"], seed=spec["seed"], cpu=session.cpu_plan.parent_cpu).start()
    make_orchestrator(cfg.mode, pool).run(relations, session.calibration.cost(cfg.profile, cfg.lock_fraction), session.kernel_cfg, device, rec)
    device_events = device.finish()
    metrics = compute_metrics(rec, device_events)
    row = {**rec.tags, **metrics}
    row["checksum"] = rec.checksum
    row["bg_overlap"] = bg_overlap
    row["load_before"] = load_before
    row["load_after"] = loadavg()[0]
    row["wall_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return row, rec, device_events, relations


def done_repeats(path: Path) -> set[tuple]:
    """从已有的 runs CSV 里读出已完成的 (config key, repeat)。"""
    done = set()
    if not path.exists():
        return done
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                key = (row["mode"], int(row["Q"]), row["profile"], round(float(row["td_us"]), 4), int(row["n_workers"]), round(float(row.get("lock_fraction") or 0.0), 4))
                repeat = int(row["repeat"])
            except (KeyError, ValueError):
                continue
            done.add((key, repeat))
    return done


def estimate_minutes(configs: list[RunConfig], spec: dict, cal) -> float:
    """粗估矩阵耗时：按串行成本乘以各模式的经验系数。"""
    factor = {"serial": 1.0, "stage_thread": 1.3, "relation_thread": 1.3, "stage_process": 0.3, "relation_process": 0.25}
    total_s = 0.0
    for cfg in configs:
        n_runs = spec["warmup"] + spec["repeats"]
        n_chunk = max(1, -(-cfg.Q // cfg.chunk_size)) if cfg.chunk_size else 1
        # 持锁部分不能并行，粗略按 Amdahl 放大并行模式的系数
        f = factor[cfg.mode] / max(1e-9, 1.0 - cfg.lock_fraction) if cfg.mode != "serial" else factor[cfg.mode]
        work_s = cfg.Q * cal.host_per_relation_us(cfg.profile) / 1e6 * f
        real_wait_s = cfg.Q * cfg.td_us / 1e6 if spec["device_mode"] == "realtime" else 0.0
        total_s += n_runs * (work_s + real_wait_s + n_chunk * 0.0002 + spec["warm_spin_ms"] * 0.002)
    return total_s / 60.0


def prepare_session(spec: dict, quiet: bool = False, recalibrate: bool = False) -> tuple[Session, object]:
    """建池、拿到任务成本校准。默认复用 baseline_timing.py 落盘的校准，recalibrate=True 才重测。"""
    session = Session(topk=spec["topk"], kv_len=spec["kv_len"], seed=spec["seed"], max_workers=64, warm_spin_ns=int(spec["warm_spin_ms"] * 1e6))
    n_list = resolve_n(spec["n_workers"], session.stable_max_workers)
    keys = [(mode.rsplit("_", 1)[1], n) for mode in spec["modes"] if mode != "serial" for n in n_list]
    session.start_pools(keys)

    cal = None if recalibrate else load_calibration(ROOT / "data" / "baseline.json")
    if cal is not None and not set(spec["profiles"]) <= set(cal.profiles):
        cal = None
    measured = cal is None
    if measured:
        o_hot, o_cold = session.measure_overhead("process", max(n_list))
        cal = session.calibrate(o_hot, probes=3)
        cal.o_cold_ns = o_cold
        if any(k[0] == "thread" for k in keys):
            cal.thread_o_hot_ns, cal.thread_o_cold_ns = session.measure_overhead("thread", max(n_list))
    else:
        session.calibration = cal

    if not quiet:
        print(f"[setup] worker CPUs {session.cpu_plan.worker_cpus[: session.max_workers]}  parent CPU {session.cpu_plan.parent_cpu}  serial CPU {session.cpu_plan.serial_cpu}")
        source = "本次实测" if measured else "复用 data/baseline.json 的校准"
        print(
            f"[setup] O_hot {cal.o_hot_ns/1e3:.1f} us  O_cold {cal.o_cold_ns/1e3:.1f} us  (process, N={max(n_list)});  "
            f"thread O_hot {cal.thread_o_hot_ns/1e3:.1f} us  O_cold {cal.thread_o_cold_ns/1e3:.1f} us  [{source}]"
        )
        for name, p in cal.profiles.items():
            actual = "/".join(f"{p['actual_ns'][s]/1e3:.0f}" for s in ("infer_shape", "tiling", "mem_plan"))
            print(f"[setup] profile {name:<6} mult {p['overhead_mult']:>4.0f}x  passes {p['passes']['infer_shape']}/{p['passes']['tiling']}/{p['passes']['mem_plan']}  每任务回测 {actual} us")
    return session, cal


def write_meta(path: Path, spec: dict, session: Session, cal, configs: list[RunConfig]) -> None:
    meta = {
        "spec": spec,
        "python": platform.python_version(),
        "host": platform.node(),
        "cpu_plan": {
            "worker_cpus": list(session.cpu_plan.worker_cpus),
            "serial_cpu": session.cpu_plan.serial_cpu,
            "parent_cpu": session.cpu_plan.parent_cpu,
            "pcores": session.cpu_plan.pcores,
            "ecores": session.cpu_plan.ecores,
            "avoided_cpus": list(session.cpu_plan.avoided_cpus),
        },
        "busy_processes": session.busy,
        "calibration": cal.to_json(),
        "max_workers": session.max_workers,
        "n_configs": len(configs),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)


def run_experiment(args) -> int:
    spec = load_spec(args.config)
    name = spec["name"]
    session, cal = prepare_session(spec, recalibrate=args.recalibrate)
    configs = build_configs(spec, cal, session.max_workers)
    runs_path = ROOT / "data" / f"{name}_runs.csv"
    out_path = ROOT / "data" / f"{name}.csv"
    plots_dir = ROOT / spec.get("plots_dir", "plots")
    meta_path = ROOT / "data" / f"{name}_meta.json"

    done = done_repeats(runs_path)
    jobs = [(cfg, rep, round_of(rep, spec["repeats"], spec["rounds"])) for cfg in configs for rep in range(1, spec["repeats"] + 1) if (cfg.key, rep) not in done]
    total_runs = len(configs) * spec["repeats"]
    print(f"[plan] {len(configs)} 个配置 × {spec['repeats']} 次 = {total_runs} 次运行，已完成 {total_runs - len(jobs)}，待跑 {len(jobs)}，预计 {estimate_minutes(configs, spec, cal):.1f} 分钟")
    if args.dry_run:
        session.shutdown()
        return 0
    if meta_path.exists():
        # n_workers: max 随可用核数变化；续跑时数量变了就停下，不让两套配置混进同一份数据
        with open(meta_path, encoding="utf-8") as fh:
            prev_max = json.load(fh).get("max_workers")
        if prev_max not in (None, session.max_workers):
            raise SystemExit(f"上次运行用 N={prev_max}，现在只有 {session.max_workers} 个可用 worker；等后台进程挪走再续跑，或者改配置里的 n_workers")
    write_meta(meta_path, spec, session, cal, configs)
    if not jobs:
        print("[done] 没有待跑的运行")
    elif args.max_runs is not None:
        jobs = jobs[: args.max_runs]

    # 每轮内按执行器分组，组间、组内都随机；池常驻，不用反复建池
    rounds = sorted({j[2] for j in jobs})
    rng = random.Random(spec["seed"] + 1)
    write_header = not runs_path.exists()
    warmed: set[tuple] = set()
    t_start = time.time()
    n_done = 0
    with open(runs_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ROW_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for rnd in rounds:
            groups: dict[tuple, list] = defaultdict(list)
            for job in jobs:
                if job[2] == rnd:
                    groups[job[0].pool_key or ("serial", 0)].append(job)
            keys = list(groups)
            rng.shuffle(keys)
            ordered = []
            for key in keys:
                rng.shuffle(groups[key])
                ordered.extend(groups[key])
            for cfg, rep, _rnd in ordered:
                keep_plan(session)
                if cfg.key not in warmed:
                    for _ in range(spec["warmup"]):
                        execute_run(session, spec, cfg, 0, rnd)
                    warmed.add(cfg.key)
                row, rec, device_events, relations = execute_run(session, spec, cfg, rep, rnd)
                writer.writerow({k: row.get(k, "") for k in ROW_COLUMNS})
                fh.flush()
                n_done += 1
                if n_done % 20 == 0 or n_done == len(jobs):
                    elapsed = time.time() - t_start
                    eta = elapsed / n_done * (len(jobs) - n_done)
                    print(f"[run] {n_done}/{len(jobs)}  已用 {elapsed/60:.1f} 分  预计还要 {eta/60:.1f} 分  最新 {row['run_id']}  host_parallel {row['host_parallel_us']:.0f} us", flush=True)
    session.shutdown()

    if n_done and len(done_repeats(runs_path)) >= total_runs:
        analyze.run(spec.get("analyze_kind") or (name if name in ANALYZE_KINDS else "custom"), runs_path, out_path, plots_dir)
    return 0


def inspect(rec: RunRecord, device_events, relations) -> list[str]:
    """时间线不变量检查，返回问题列表。"""
    problems = []
    by_rel: dict[int, dict] = defaultdict(dict)
    for rid, task, start, end in rec.host_events:
        by_rel[rid][task] = (start, end)
    for r in relations:
        ev = by_rel.get(r.relation_id, {})
        if set(ev) != set(TASK_CHAIN):
            problems.append(f"relation {r.relation_id}: host 事件不全 {sorted(ev)}")
            continue
        s0, e0 = ev["infer_shape"]
        s1, e1 = ev["tiling"]
        s2, e2 = ev["mem_plan"]
        if not (s0 <= e0 <= s1 <= e1 <= s2 <= e2):
            problems.append(f"relation {r.relation_id}: 依赖链时间戳乱序")
    dev_by_rel: dict[int, list] = defaultdict(list)
    for d in device_events:
        dev_by_rel[d.relation_id].append(d)
    for r in relations:
        ds = dev_by_rel.get(r.relation_id, [])
        if len(ds) != 1:
            problems.append(f"relation {r.relation_id}: device 事件数 {len(ds)}")
            continue
        d = ds[0]
        ready = by_rel[r.relation_id]["mem_plan"][1]
        if d.submit_ns < ready or d.start_ns < d.submit_ns or d.end_ns < d.start_ns:
            problems.append(f"relation {r.relation_id}: device 时间线乱序")
    ordered = sorted(device_events, key=lambda d: d.start_ns)
    for a, b in zip(ordered, ordered[1:]):
        if b.start_ns < a.end_ns:
            problems.append("device 时间线区间重叠")
            break
    return problems


def selfcheck(args) -> int:
    """M1 验收：三模式可运行、100 次无异常、时间线事件完整、单次运行 <10 s、schema 校验通过。"""
    from proto.descriptors.generator import validate

    t_start = time.time()
    spec = dict(DEFAULT_SPEC, name="selfcheck", modes=list(ALL_MODES), profiles=["small", "medium", "large"], n_workers=["max"])
    session, cal = prepare_session(spec)
    n_main = session.max_workers
    session.start_pools([("process", 1)])
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)

    def run_cfg(mode, q, profile, td_us, n, device_mode="logical", lock_fraction=0.0):
        cfg = RunConfig(mode=mode, Q=q, profile=profile, td_us=td_us, n_workers=n, topk=spec["topk"], chunk_size=0 if mode == "serial" else default_chunk_size(q, n), rho=0.0, lock_fraction=lock_fraction)
        local = dict(spec, device_mode=device_mode)
        return execute_run(session, local, cfg, 0, 0)

    # 1. schema
    rels = session.relations(128)
    errors = validate(rels, session.topk, session.kv_len)
    check("描述符 schema 校验 (Q=128, TopK=2048)", not errors, "; ".join(errors[:3]))

    # 2. 每个模式 100 次：无异常、事件完整、时间线不变量成立；checksum 跨模式一致
    q_loop, prof_loop, td_loop = 16, "medium", 50.0
    checksums = {}
    for mode in ALL_MODES:
        n = 0 if mode == "serial" else n_main
        failures, problems, walls = 0, [], []
        for _ in range(args.selfcheck_runs):
            keep_plan(session)
            try:
                row, rec, device_events, relations = run_cfg(mode, q_loop, prof_loop, td_loop, n)
                found = inspect(rec, device_events, relations)
                if found:
                    problems.extend(found[:2])
                if row["n_host_events"] != 3 * q_loop or row["n_device_events"] != q_loop:
                    problems.append(f"事件数 host={row['n_host_events']} device={row['n_device_events']}")
                walls.append(row["host_wall_us"])
            except Exception as exc:  # noqa: BLE001 - 自检要把异常记下来
                failures += 1
                problems.append(f"{type(exc).__name__}: {exc}")
        checksums[mode] = row["checksum"] if walls else None
        check(
            f"{mode}: {args.selfcheck_runs} 次无异常、事件完整",
            failures == 0 and not problems,
            f"异常 {failures}，问题 {len(problems)}" + (f"，例如 {problems[0]}" if problems else "") + f"；单次 host_wall 最大 {max(walls, default=0)/1e6:.2f} s",
        )
    check("checksum 跨模式一致", len(set(checksums.values())) == 1, str({k: v for k, v in checksums.items()}))

    # 3. Q=128 单次运行 < 10 s
    for mode in ("serial", "stage_process", "relation_process"):
        walls = [run_cfg(mode, 128, "medium", 50.0, 0 if mode == "serial" else n_main)[0]["host_wall_us"] for _ in range(3)]
        check(f"Q=128 medium 单次运行 <10 s: {mode}", max(walls) < 10_000_000, f"最大 {max(walls)/1e6:.2f} s")

    # 4. Device 模拟按到达顺序服务：两个 worker 的关系交错到达，设备不应空转
    base = now_ns()
    dev = DeviceSimulator(cpu=session.cpu_plan.parent_cpu).start()
    for rid, arrive_ms in enumerate((10, 20, 30)):  # 分块 A：父进程先收到
        dev.submit(rid, 7000.0, arrive_ns=base + arrive_ms * 1_000_000)
    for rid, arrive_ms in enumerate((10, 20, 30), start=3):  # 分块 B：后收到，但到达时刻与 A 交错
        dev.submit(rid, 7000.0, arrive_ns=base + arrive_ms * 1_000_000)
    events = sorted(dev.finish(), key=lambda d: d.start_ns)
    gaps = [b.start_ns - a.end_ns for a, b in zip(events, events[1:])]
    last_end_ms = (events[-1].end_ns - base) / 1e6
    check(
        "Device 模拟按到达顺序服务（交错到达时设备不空转）",
        abs(last_end_ms - 52.0) < 0.01 and max(gaps, default=0) <= 0,
        f"最后结束 {last_end_ms:.1f} ms（按到达顺序应为 52，按分块顺序会是 58），最大空档 {max(gaps, default=0)/1e6:.2f} ms",
    )

    # 5. Device 模拟交叉验证：Td 足够大时 logical 与 realtime 的 E2E 应一致
    td_ms = 200.0
    e2e = {}
    for device_mode in ("logical", "realtime"):
        e2e[device_mode] = statistics.median(run_cfg("relation_process", 32, "small", td_ms * 1000.0, n_main, device_mode)[0]["e2e_us"] for _ in range(2))
    diff_pct = abs(e2e["logical"] - e2e["realtime"]) / e2e["realtime"] * 100.0
    check("Device 模拟 logical 与 realtime 交叉验证 (Td=200 ms)", diff_pct <= 5.0, f"E2E logical {e2e['logical']/1000:.1f} ms，realtime {e2e['realtime']/1000:.1f} ms，相差 {diff_pct:.1f}%")

    # 6. N=1 对照：并行模式只有一个 worker 时，makespan 应与 serial 相当，差值就是调度/IPC 开销。
    #    5% 以内的快慢都算噪声：各取 9 次的中位数，p50 本身就有百分之几的起伏。
    serial_med = statistics.median(run_cfg("serial", 32, "medium", 0.0, 0)[0]["host_parallel_us"] for _ in range(9))
    for mode in ("stage_process", "relation_process"):
        n1 = [run_cfg(mode, 32, "medium", 0.0, 1)[0] for _ in range(9)]
        med = statistics.median(r["host_parallel_us"] for r in n1)
        overhead = (med - serial_med) / serial_med * 100.0
        check(f"N=1 对照: {mode}", abs(overhead) <= 5.0, f"makespan {med/1000:.1f} ms vs serial {serial_med/1000:.1f} ms，差 {overhead:+.1f}%，ipc_latency_sum {statistics.median(r['ipc_latency_sum_us'] for r in n1)/1000:.1f} ms")

    # 7. E5 锁机制：整段任务都持锁时，并行不应该比串行快；checksum 不受影响
    locked_serial = [run_cfg("serial", 16, "small", 0.0, 0, lock_fraction=1.0)[0] for _ in range(3)]
    locked_par = [run_cfg("relation_process", 16, "small", 0.0, n_main, lock_fraction=1.0)[0] for _ in range(3)]
    ratio = statistics.median(r["host_parallel_us"] for r in locked_par) / statistics.median(r["host_parallel_us"] for r in locked_serial)
    check(
        "E5 锁机制: lock_fraction=1.0 时并行不超过串行的 1.3 倍",
        ratio <= 1.3 and len({r["checksum"] for r in locked_serial + locked_par}) == 1,
        f"并行/串行 = {ratio:.2f}，checksum 一致",
    )

    session.shutdown()
    summary = {"ok": all(c["ok"] for c in checks), "checks": checks, "calibration": cal.to_json(), "cpu_plan": session.cpu_plan.__dict__, "busy_processes": session.busy, "elapsed_s": time.time() - t_start}
    out = ROOT / "data" / "selfcheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False, default=str)
    print(f"[selfcheck] {'全部通过' if summary['ok'] else '有未通过项'}，用时 {(time.time() - t_start)/60:.1f} 分，结果写入 {out}")
    return 0 if summary["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="实验矩阵执行器")
    ap.add_argument("--config", help="实验配置 yaml")
    ap.add_argument("--dry-run", action="store_true", help="只打印矩阵规模和预计耗时")
    ap.add_argument("--max-runs", type=int, default=None, help="最多跑这么多次就停（调试用）")
    ap.add_argument("--recalibrate", action="store_true", help="不用 data/baseline.json 里的校准，重新测空任务开销并定标")
    ap.add_argument("--selfcheck", action="store_true", help="跑 M1 验收")
    ap.add_argument("--selfcheck-runs", type=int, default=100, help="M1 验收每个模式跑多少次")
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck(args)
    if not args.config:
        ap.error("需要 --config 或 --selfcheck")
    return run_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
