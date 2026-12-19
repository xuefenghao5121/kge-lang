"""T0：环境与基线校准。生成 env_report.md 和 data/baseline.json。

用法（在项目根目录执行）：
  python3 -m proto.experiments.baseline_timing                   测环境、空任务开销、任务成本校准，写报告
  python3 -m proto.experiments.baseline_timing --freq-probe      只测全核/单核任务耗时之比，追加到报告
  python3 -m proto.experiments.baseline_timing --rewrite-report  只按 data/baseline.json 重写报告，不重测、不重新定标
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from concurrent.futures import wait
from pathlib import Path

import matplotlib  # noqa: F401  (只确认能导入)
import numpy
import pandas
import yaml

from proto.common import WARM_SPIN_NS, busy_cpus, busy_processes, loadavg, now_ns, read_topology, spin_ns
from proto.device.simulator import sleep_until
from proto.descriptors.generator import generate
from proto.experiments.session import Session
from proto.tasks.host_tasks import KernelConfig, infer_shape

ROOT = Path(__file__).resolve().parents[2]
CPUFREQ = "/sys/devices/system/cpu/cpu0/cpufreq/"
FREQ_HEADER = "## 全核频率效应"


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def collect_env() -> dict:
    model = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    if not model:
        for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
            text = _read(path).rstrip("\x00").strip()
            if text:
                model = text
                break
    if not model:
        model = platform.processor() or platform.machine()
    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:3]:
        key, value = line.split(":", 1)
        meminfo[key] = int(value.split()[0]) // 1024  # MB
    idle = []
    state = 0
    while Path(f"/sys/devices/system/cpu/cpu0/cpuidle/state{state}/name").exists():
        base = f"/sys/devices/system/cpu/cpu0/cpuidle/state{state}/"
        idle.append({"name": _read(base + "name"), "latency_us": int(_read(base + "latency") or 0)})
        state += 1
    cores = read_topology()
    n_hyper = sum(1 for c in cores if c.hyperthreaded)
    return {
        "kernel": _read("/proc/sys/kernel/osrelease"),
        "cmdline": _read("/proc/cmdline"),
        "cpu_model": model,
        "logical_cpus": sum(len(c.cpus) for c in cores),
        "pcores": n_hyper,
        "ecores": sum(1 for c in cores if not c.hyperthreaded),
        "homogeneous": n_hyper == 0,
        "numa_nodes": len([p for p in Path("/sys/devices/system/node").glob("node[0-9]*")]),
        "governor": _read(CPUFREQ + "scaling_governor"),
        "scaling_driver": _read(CPUFREQ + "scaling_driver"),
        "epp": _read(CPUFREQ + "energy_performance_preference"),
        "freq_min_khz": int(_read(CPUFREQ + "cpuinfo_min_freq") or 0),
        "freq_max_khz": int(_read(CPUFREQ + "cpuinfo_max_freq") or 0),
        "isolcpus": _read("/sys/devices/system/cpu/isolated"),
        "nohz_full": _read("/sys/devices/system/cpu/nohz_full"),
        "timerslack_ns": int(_read("/proc/self/timerslack_ns") or 0),
        "cpuidle": idle,
        "mem_total_mb": meminfo.get("MemTotal", 0),
        "mem_available_mb": meminfo.get("MemAvailable", 0),
        "loadavg": loadavg(),
        "busy_processes": busy_processes(),
        "busy_cpus_avoided": sorted(busy_cpus()),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "yaml": yaml.__version__,
    }


def sleep_precision(targets_us=(10, 25, 50, 100, 1000, 5000), reps: int = 40) -> dict:
    """clock_nanosleep 睡到绝对时刻，实际多睡了多久。"""
    out = {}
    for target_us in targets_us:
        over = []
        for _ in range(reps):
            target = now_ns() + target_us * 1000
            sleep_until(target)
            over.append((now_ns() - target) / 1000.0)
        over.sort()
        out[str(target_us)] = {"p50_us": over[len(over) // 2], "p95_us": over[min(len(over) - 1, int(len(over) * 0.95))]}
    return out


def _speed_probe(indices, cfg) -> float:
    """worker 内跑固定负载，返回每个任务的中位耗时（微秒）。"""
    samples = []
    for _ in range(8):
        spin_ns(50_000_000)
        t0 = now_ns()
        for _ in range(5):
            infer_shape(indices, 5, cfg)
        samples.append((now_ns() - t0) / 5 / 1000.0)
        time.sleep(0.03)
    return statistics.median(samples)


def worker_speed(session: Session, n: int) -> list[float]:
    """每个 worker 跑同一个负载的耗时，用来看 worker 之间是否同构。返回值不对应固定的 worker 编号。"""
    pool = session.pool("process", n)
    session.warm_parent()
    pool.warm_spin(session.warm_spin_ns)
    indices = generate(1)[0].topk_indices.tolist()
    futs = [pool.submit(_speed_probe, indices, session.kernel_cfg) for _ in range(n)]
    wait(futs)
    return sorted(f.result() for f in futs)


def _probe_task(indices, cfg, rounds: int) -> list[float]:
    """worker 内：每轮先自旋 50 ms 再跑固定负载，返回每轮的单任务耗时（微秒）。"""
    out = []
    for _ in range(rounds):
        spin_ns(50_000_000)
        t0 = now_ns()
        for _ in range(5):
            infer_shape(indices, 5, cfg)
        out.append((now_ns() - t0) / 5 / 1000.0)
    return out


def frequency_effect(session: Session, n: int) -> dict:
    """同一个任务，只有 1 个 worker 在跑和 n 个 worker 同时满载时的耗时之比。

    全核那组持续跑 70 s 以上，分别取前 10 s 和最后 10 s，区分短时功耗上限下的高频和持续状态。
    """
    pool = session.pool("process", n)
    session.warm_parent()
    pool.warm_spin(session.warm_spin_ns)
    indices = generate(1)[0].topk_indices.tolist()

    def run(k: int, rounds: int) -> list[list[float]]:
        futs = [pool.submit(_probe_task, indices, session.kernel_cfg, rounds) for _ in range(k)]
        wait(futs)
        return [f.result() for f in futs]

    single_rows = run(1, 200)
    single = float(statistics.median([s for row in single_rows for s in row[100:]]))
    rounds = 1400
    all_rows = run(n, rounds)
    # 每个 worker 的轮次大致同步：按轮次序号取各 worker 的中位数，得到一条随时间变化的曲线
    series = [statistics.median(row[i] for row in all_rows) for i in range(rounds)]
    early = float(statistics.median(series[:190]))  # 约 10 s
    late = float(statistics.median(series[-190:]))
    return {
        "n_workers": n,
        "single_worker_us": single,
        "all_workers_early_us": early,
        "all_workers_late_us": late,
        "ratio_early": early / single,
        "ratio_late": late / single,
        "seconds_per_sample": (50.0 + single * 5 / 1000.0) / 1000.0,
    }


def governor_note() -> str:
    """测量时 governor 的来历。run_all.sh --perf 会把它要恢复到的原 governor 放在环境变量里。"""
    restored = os.environ.get("KGE_GOVERNOR_RESTORED_FROM")
    if restored:
        return f"测量时 governor 是经用户同意后用 sudo 切到 performance 的（run_all.sh --perf），实验结束后由脚本恢复为 {restored}。"
    return "没有切换 governor，按测量当时的设置记录。"


def fmt_overhead(overhead: dict) -> str:
    lines = ["| 执行器 | N | O_hot (µs) | O_cold (µs) |", "|---|---:|---:|---:|"]
    for key, v in overhead.items():
        kind, n = key.split("_N")
        lines.append(f"| {kind} | {n} | {v['o_hot_us']:.1f} | {v['o_cold_us']:.1f} |")
    return "\n".join(lines)


def build_report(data: dict, freq_section: str) -> str:
    env = data["env"]
    plan = data["cpu_plan"]
    calj = data["calibration"]
    sleep = data["sleep_precision"]
    speed = data["worker_speed_us"]
    n_max = plan["max_workers"]
    busy_lines = [
        f"- PID {p['pid']} `{p['comm']}`：占 CPU {p['cpu_pct']:.0f}%，"
        + (f"绑核 {p['affinity']}" if p["affinity"] else f"未绑核，当前在逻辑 CPU {p['cpu']}")
        for p in env["busy_processes"]
    ] or ["- 采样期间没有占 CPU 超过 50% 的其他进程"]
    prof_lines = []
    for name, p in calj["profiles"].items():
        acts = " / ".join(f"{p['actual_us'][s]:.0f}" for s in ("infer_shape", "tiling", "mem_plan"))
        prof_lines.append(
            f"| {name} | {p['overhead_mult']:.0f}× | {p['passes']['infer_shape']} / {p['passes']['tiling']} / {p['passes']['mem_plan']} | "
            f"{p['target_us']['infer_shape']:.0f} | {acts} | {sum(p['actual_us'].values()):.0f} |"
        )
    sleep_lines = [f"| {t} | {v['p50_us']:.1f} | {v['p95_us']:.1f} |" for t, v in sleep.items()]
    idle_text = "，".join(f"{s['name']} 退出延迟 {s['latency_us']} µs" for s in env["cpuidle"])
    if env.get("homogeneous"):
        cpu_desc = f"- CPU：{env['cpu_model']}，{env['logical_cpus']} 个同构核（无超线程），{env['numa_nodes']} 个 NUMA 节点"
        bind_lines = (
            f"- worker：逻辑 CPU {plan['worker_cpus'][:n_max]}，各占一个核；worker 数 N={n_max}\n"
            f"- serial 模式的主进程：逻辑 CPU {plan['serial_cpu']}\n"
            f"- 并行模式的主进程、进程池管理线程、Device 线程：逻辑 CPU {plan['parent_cpu']}（专用核，不与 worker 共用）"
        )
    else:
        cpu_desc = f"- CPU：{env['cpu_model']}，{env['pcores']} 个 P-core（带超线程）+ {env['ecores']} 个 E-core，共 {env['logical_cpus']} 个逻辑 CPU，{env['numa_nodes']} 个 NUMA 节点"
        bind_lines = (
            f"- worker：逻辑 CPU {plan['worker_cpus'][:n_max]}，各占一个 P-core 的主线程；同构 worker 数 N={n_max}\n"
            f"- serial 模式的主进程：逻辑 CPU {plan['serial_cpu']}\n"
            f"- 并行模式的主进程、进程池管理线程、Device 线程：逻辑 CPU {plan['parent_cpu']}（E-core）"
        )
    md = f"""# 环境与基线校准（T0）

测量时间：{data.get('generated_at', '（见 data/baseline.json 的修改时间）')}，脚本 `proto/experiments/baseline_timing.py`，原始数据 `data/baseline.json`。

## 机器

{cpu_desc}
- 内核 {env['kernel']}；`isolcpus`={env['isolcpus'] or '无'}，`nohz_full`={env['nohz_full'] or '无'}
- 调频：driver `{env['scaling_driver']}`，governor `{env['governor']}`，EPP `{env['epp']}`，频率范围 {env['freq_min_khz']/1000:.0f}–{env['freq_max_khz']/1000:.0f} MHz。{data.get('governor_note') or governor_note()}
- timer slack：{env['timerslack_ns']/1000:.0f} µs
- 空闲状态：{idle_text}
- 内存：{env['mem_total_mb']} MB，可用 {env['mem_available_mb']} MB；load average {env['loadavg'][0]:.2f} / {env['loadavg'][1]:.2f} / {env['loadavg'][2]:.2f}
- 软件：Python {env['python']}，numpy {env['numpy']}，pandas {env['pandas']}，PyYAML {env['yaml']}

## 后台负载

采样期间持续占用 CPU 超过 50% 的其他进程：

{chr(10).join(busy_lines)}

它没有绑核并且会换核。实验在每次运行前检查它的位置，把它所在的物理核整个排除；有这类进程时固定给它留一个核的余量，所以可用 worker 数不随它换核而变。每次运行还记录它当时是否压在实验核上（runs CSV 的 `bg_overlap` 列）。

## 绑核方案

{bind_lines}
- 避开的逻辑 CPU：{plan['avoided_cpus']}
- 每次计时前主进程和全部 worker 自旋 {data['warm_spin_ns']/1e6:.0f} ms

worker 同负载耗时（µs，越小越好）：最小 {speed[0]:.0f}，中位 {statistics.median(speed):.0f}，最大 {speed[-1]:.0f}。

## 空任务调度开销

O_hot：worker 连续被喂空任务时每个任务的平均下发成本。O_cold：worker 睡 2 ms 后单个空任务的往返延迟（中位数）。

{fmt_overhead(data['overhead'])}

三档任务成本按 **O_hot（process，N={n_max}）= {calj['o_hot_us']:.1f} µs** 定标。这个值是定标前紧接着重测的一次；O_hot 自身在各次测量间可差 ±20%，所以所有实验复用同一份定标（`data/baseline.json`），不各自重测。

## 任务成本校准

每个任务的成本 = 倍数 × O_hot。passes 是任务体遍历 TopK 数组的次数，只校准一次；回测耗时是 3 个 worker 的中位数。

| 档位 | 倍数 | passes（shape/tiling/mem） | 目标 (µs) | 回测 (µs) | 每关系合计 (µs) |
|---|---:|---|---:|---|---:|
{chr(10).join(prof_lines)}

回测是在单个 worker 上量的。全核满载时同一个任务会变慢，见下面的"全核频率效应"。

## sleep 精度

`clock_nanosleep` 睡到绝对时刻，实际多睡的量：

| 目标 (µs) | 超出 p50 (µs) | 超出 p95 (µs) |
|---:|---:|---:|
{chr(10).join(sleep_lines)}

10–100 µs 档的超出量与被测量同量级，所以 Device 模拟默认用逻辑时间，不真实 sleep。
"""
    if freq_section:
        md = md.rstrip() + "\n\n" + freq_section.rstrip() + "\n"
    return md


def existing_freq_section() -> str:
    path = ROOT / "env_report.md"
    if not path.exists():
        return ""
    _head, sep, rest = path.read_text(encoding="utf-8").partition(FREQ_HEADER)
    return (FREQ_HEADER + rest).strip() if sep else ""


def write_report(data: dict, freq_section: str) -> None:
    with open(ROOT / "env_report.md", "w", encoding="utf-8") as fh:
        fh.write(build_report(data, freq_section))


def build_freq_text(probe: dict | None) -> str:
    """频率探针结果 → 报告里的"全核频率效应"那一段；没有探针结果返回空串。"""
    if not probe:
        return ""
    seconds = probe["seconds_per_sample"] * 1400
    return (
        f"{FREQ_HEADER}\n\n"
        f"同一个任务（infer_shape 5 遍，TopK=2048）：只有 1 个 worker 在跑时 {probe['single_worker_us']:.0f} µs；"
        f"{probe['n_workers']} 个 worker 同时满载、持续约 {seconds:.0f} s 时，前 10 s 是单核的 {probe['ratio_early']:.2f} 倍，"
        f"最后 10 s 是 {probe['ratio_late']:.2f} 倍（{probe['all_workers_late_us']:.0f} µs）。测量时 governor = {probe['governor']}。\n\n"
        f"并行模式的 worker 处于全核满载，serial 只用一个核，同一个任务在并行模式下更慢。"
        f"并行效率（压缩比 ÷ worker 数）里要扣掉这一项。它是该机器的物理效应，不能直接外推。"
    )


def write_freq_section(result: dict, governor: str) -> None:
    probe = {**result, "governor": governor}
    with open(ROOT / "data" / "freq_probe.json", "w", encoding="utf-8") as fh:
        json.dump(probe, fh, indent=1, ensure_ascii=False)
    path = ROOT / "data/baseline.json"
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        data["freq_probe"] = probe
        write_report(data, build_freq_text(probe))
    else:
        with open(ROOT / "env_report.md", "w", encoding="utf-8") as fh:
            fh.write(build_freq_text(probe) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="环境与基线校准")
    parser.add_argument("--freq-probe", action="store_true", help="只测全核/单核任务耗时之比，不重做校准")
    parser.add_argument("--rewrite-report", action="store_true", help="只按 data/baseline.json 重写 env_report.md")
    parser.add_argument("--governor-note", default=None, help="配合 --rewrite-report：说明测量时 governor 的来历")
    args = parser.parse_args()

    if args.rewrite_report:
        with open(ROOT / "data" / "baseline.json", encoding="utf-8") as fh:
            data = json.load(fh)
        data["governor_note"] = args.governor_note or data.get("governor_note") or governor_note()
        write_report(data, existing_freq_section() or build_freq_text(data.get("freq_probe")))
        print(f"[baseline] 已按 data/baseline.json 重写 {ROOT / 'env_report.md'}")
        return 0

    if args.freq_probe:
        session = Session(max_workers=64)
        session.start_pools([("process", session.max_workers)])
        result = frequency_effect(session, session.max_workers)
        session.shutdown()
        write_freq_section(result, _read(CPUFREQ + "scaling_governor"))
        print(f"[baseline] 单核 {result['single_worker_us']:.0f} us，全核前 10 s {result['ratio_early']:.2f}×，最后 10 s {result['ratio_late']:.2f}×")
        return 0

    t_start = time.time()
    env = collect_env()
    session = Session(max_workers=64)
    n_max = session.max_workers
    ns = sorted({1, 2, 4, n_max})
    session.start_pools([("process", n) for n in ns] + [("thread", n) for n in ns])

    overhead = {}
    for kind in ("process", "thread"):
        for n in ns:
            o_hot, o_cold = session.measure_overhead(kind, n)
            overhead[f"{kind}_N{n}"] = {"o_hot_us": o_hot / 1000.0, "o_cold_us": o_cold / 1000.0}
            print(f"[baseline] {kind} N={n}: O_hot {o_hot/1000:.1f} us, O_cold {o_cold/1000:.1f} us", flush=True)

    o_hot, o_cold = session.measure_overhead("process", n_max)
    cal = session.calibrate(o_hot, probes=3)
    cal.o_cold_ns = o_cold
    cal.thread_o_hot_ns = overhead[f"thread_N{n_max}"]["o_hot_us"] * 1000.0
    cal.thread_o_cold_ns = overhead[f"thread_N{n_max}"]["o_cold_us"] * 1000.0

    sleep = sleep_precision()
    speed = worker_speed(session, n_max)
    session.shutdown()

    result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "governor_note": governor_note(),
        "env": env,
        "cpu_plan": {
            "worker_cpus": list(session.cpu_plan.worker_cpus),
            "serial_cpu": session.cpu_plan.serial_cpu,
            "parent_cpu": session.cpu_plan.parent_cpu,
            "pcores": session.cpu_plan.pcores,
            "ecores": session.cpu_plan.ecores,
            "avoided_cpus": list(session.cpu_plan.avoided_cpus),
            "max_workers": n_max,
        },
        "overhead": overhead,
        "calibration": cal.to_json(),
        "sleep_precision": sleep,
        "worker_speed_us": speed,
        "warm_spin_ns": session.warm_spin_ns,
        "elapsed_s": time.time() - t_start,
    }
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "data" / "baseline.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)
    write_report(result, "")
    print(f"[baseline] 写入 env_report.md 和 data/baseline.json，用时 {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
