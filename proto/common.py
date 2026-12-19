"""跨模块共用的小工具：时钟、忙等、绑核、CPU 拓扑、后台负载。"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

WARM_SPIN_NS = 100_000_000  # 计时前自旋 100 ms，把 HWP 频率拉起来


def now_ns() -> int:
    """单调时钟纳秒时间戳。Linux 下跨线程、跨进程一致，可以直接相互比较。"""
    return time.perf_counter_ns()


def spin_ns(duration_ns: int) -> None:
    """忙等指定时长。纯 Python 自旋，不释放 GIL，只在计时前的预热里用。"""
    end = now_ns() + duration_ns
    while now_ns() < end:
        pass


def set_affinity(cpus) -> None:
    """只改调用线程自己的亲和性（Linux 上 pid=0 指当前线程）。"""
    os.sched_setaffinity(0, set(cpus))


def loadavg() -> tuple[float, float, float]:
    return os.getloadavg()


def worker_id() -> str:
    """worker 的身份：进程池下每个进程不同，线程池下每个线程不同。"""
    return f"{os.getpid()}:{threading.get_ident()}"


@dataclass(frozen=True)
class Core:
    core_id: int
    cpus: tuple[int, ...]  # 该物理核上的逻辑 CPU，升序

    @property
    def primary(self) -> int:
        return self.cpus[0]

    @property
    def hyperthreaded(self) -> bool:
        return len(self.cpus) > 1


def read_topology() -> list[Core]:
    """从 /proc/cpuinfo 读逻辑 CPU 到物理核的映射，按最小逻辑 CPU 排序。

    在混合架构 CPU 上，带超线程的是 P-core，只有一个逻辑 CPU 的是 E-core。
    没有 core id 字段（如鲲鹏 / aarch64 容器）时，每个逻辑 CPU 自成一个物理核。
    """
    per_cpu: dict[int, int] = {}
    processors: list[int] = []
    current = -1
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        if key == "processor":
            current = int(value)
            processors.append(current)
        elif key == "core id" and current >= 0:
            per_cpu[current] = int(value)
    if not per_cpu:
        per_cpu = {cpu: cpu for cpu in processors}
    groups: dict[int, list[int]] = {}
    for cpu, core_id in per_cpu.items():
        groups.setdefault(core_id, []).append(cpu)
    return [Core(core_id, tuple(sorted(cpus))) for core_id, cpus in sorted(groups.items(), key=lambda kv: min(kv[1]))]


@dataclass(frozen=True)
class CpuPlan:
    worker_cpus: tuple[int, ...]  # 先是各 P-core 的主线程，再是超线程 sibling；按顺序取前 N 个给 worker
    serial_cpu: int  # serial 模式下主进程所在的 CPU
    parent_cpu: int  # 并行模式下主进程、管理线程、Device 线程所在的 CPU
    pcores: int  # 可用的 P-core 数，也是同构 worker 数的上限
    ecores: int
    avoided_cpus: tuple[int, ...]

    @property
    def max_workers(self) -> int:
        return self.pcores


def plan_cpus(avoid: set[int] = frozenset()) -> CpuPlan:
    """规划绑核。

    - 有超线程核（x86 混合架构）：worker 依次占 P-core 的主线程；主进程放 E-core，没有 E-core 时用 worker 之外的核。
    - 全部是无超线程的同构核（如鲲鹏）：最后一个可用核留给主进程，其余按核排序给 worker。

    avoid 里的逻辑 CPU 及其所在物理核都不会被使用。
    """
    cores = read_topology()
    free = [c for c in cores if not any(cpu in avoid for cpu in c.cpus)]
    if not free:
        raise RuntimeError("没有可用的 CPU")
    if not any(c.hyperthreaded for c in cores):
        if len(free) >= 2:
            workers, parent = free[:-1], free[-1]
        else:
            workers, parent = free, free[0]
        return CpuPlan(
            worker_cpus=tuple(c.primary for c in workers),
            serial_cpu=workers[0].primary,
            parent_cpu=parent.primary,
            pcores=len(workers),
            ecores=0,
            avoided_cpus=tuple(sorted(avoid)),
        )
    pc = [c for c in free if c.hyperthreaded]
    ec = [c for c in free if not c.hyperthreaded]
    slots = [c.primary for c in pc] + [c.cpus[1] for c in pc if len(c.cpus) > 1]
    if not pc:
        raise RuntimeError("没有找到可用的 P-core")
    serial_cpu = pc[0].primary
    if ec:
        parent_cpu = ec[0].primary
    elif len(slots) > len(pc):
        parent_cpu = slots[len(pc)]
    else:
        parent_cpu = slots[-1]  # 退化：与最后一个 worker 同核
    return CpuPlan(
        worker_cpus=tuple(slots),
        serial_cpu=serial_cpu,
        parent_cpu=parent_cpu,
        pcores=len(pc),
        ecores=len(ec),
        avoided_cpus=tuple(sorted(avoid)),
    )


def parse_cpu_list(text: str) -> set[int]:
    """解析 /proc/<pid>/status 里 Cpus_allowed_list 的格式，如 "0-3,8"。"""
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def _thread_snapshot() -> dict[int, dict[int, int]]:
    """{pid: {tid: CPU 时间}}，读 /proc/[pid]/task/[tid]/stat。"""
    out: dict[int, dict[int, int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            tasks = list((entry / "task").iterdir())
        except OSError:
            continue
        threads: dict[int, int] = {}
        for task in tasks:
            try:
                with open(task / "stat", "rb") as fh:
                    raw = fh.read()
                fields = raw[raw.rfind(b")") + 2:].split()
                threads[int(task.name)] = int(fields[11]) + int(fields[12])
            except (OSError, IndexError, ValueError):
                continue
        out[int(entry.name)] = threads
    return out


def _read_proc_stat(pid: int) -> tuple[str, int, float, float]:
    """返回 (comm, session, starttime 秒, 累计 CPU 秒)。"""
    with open(f"/proc/{pid}/stat", "rb") as fh:
        raw = fh.read()
    close = raw.rfind(b")")
    fields = raw[close + 2:].split()
    clk = os.sysconf("SC_CLK_TCK")
    return (
        raw[raw.find(b"(") + 1:close].decode(errors="replace"),
        int(fields[3]),
        int(fields[19]) / clk,
        (int(fields[11]) + int(fields[12])) / clk,
    )


def process_thread_cpus(pid: int) -> list[int]:
    """进程各线程当前所在的逻辑 CPU，读不到返回空列表。"""
    out: list[int] = []
    try:
        tasks = list(Path(f"/proc/{pid}/task").iterdir())
    except OSError:
        return out
    for task in tasks:
        try:
            with open(task / "stat", "rb") as fh:
                raw = fh.read()
            out.append(int(raw[raw.rfind(b")") + 2:].split()[36]))
        except (OSError, IndexError, ValueError):
            continue
    return out


def cpu_quota_cores() -> float | None:
    """cgroup 的 CPU 带宽上限（核数）。没有配额限制时返回 None。"""
    # cgroup v2: /sys/fs/cgroup/cpu.max = "<quota> <period>" 或 "max <period>"
    try:
        text = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if text and text[0] != "max":
            quota, period = float(text[0]), float(text[1])
            if quota > 0 and period > 0:
                return quota / period
    except (OSError, ValueError, IndexError):
        pass
    # cgroup v1: 容器里 /sys/fs/cgroup/cpu 直接是当前 cgroup 的视图
    for base in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"):
        try:
            quota = float(Path(base, "cpu.cfs_quota_us").read_text().strip())
            period = float(Path(base, "cpu.cfs_period_us").read_text().strip())
        except (OSError, ValueError):
            continue
        if quota > 0 and period > 0:
            return quota / period
    return None


def busy_processes(sample_s: float = 0.2, threshold_pct: float = 50.0) -> list[dict]:
    """采样一小段时间，返回持续占用 CPU 超过阈值、且不属于本会话的其他进程。

    - 不看本会话 fork 出来的进程（比如实验自己的 worker）。
    - 只认持续占 CPU 的进程：生命周期内 CPU 占比 ≥ 25%，或者刚启动不到 10 s。瞬时高峰不算。
    - cpus 是采样窗口里有 CPU 消耗的线程当前所在的逻辑 CPU。
    - affinity 为 None 表示没有显式绑核；没绑核的进程也可能长期停在一个核上，同样要避开。
    """
    ncpu = sum(len(c.cpus) for c in read_topology())
    my_pid = os.getpid()
    my_session = os.getsid(0)
    ignore_comms = {s.strip() for s in os.environ.get("KGE_BUSY_IGNORE_COMMS", "").split(",") if s.strip()}
    before = _thread_snapshot()
    t0 = time.monotonic()
    time.sleep(sample_s)
    elapsed = time.monotonic() - t0
    after = _thread_snapshot()
    with open("/proc/stat", encoding="utf-8") as fh:
        btime = next(float(line.split()[1]) for line in fh if line.startswith("btime"))
    now = time.time()

    procs: list[dict] = []
    for pid, threads in after.items():
        if pid == my_pid or pid not in before:
            continue
        try:
            comm, session, starttime, total_cpu_s = _read_proc_stat(pid)
        except (OSError, IndexError, ValueError):
            continue
        if session == my_session:
            continue
        if comm in ignore_comms:
            continue
        deltas = {tid: ticks - before[pid].get(tid, ticks) for tid, ticks in threads.items()}
        pct = sum(deltas.values()) / os.sysconf("SC_CLK_TCK") / elapsed * 100.0
        if pct < threshold_pct:
            continue
        age = now - (btime + starttime)
        if age >= 10.0 and total_cpu_s / age < 0.25:
            continue
        cpus: list[int] = []
        affinity = None
        try:
            for tid, delta in deltas.items():
                if delta > 0:
                    cpus.append(_read_thread_cpu(pid, tid))
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("Cpus_allowed_list:"):
                    mask = parse_cpu_list(line.split(":", 1)[1])
                    if len(mask) < ncpu:
                        affinity = sorted(mask)
        except OSError:
            pass
        procs.append({"pid": pid, "comm": comm, "cpu_pct": pct, "affinity": affinity, "cpus": sorted(set(cpus)), "cpu": min(cpus) if cpus else -1})
    procs.sort(key=lambda p: -p["cpu_pct"])
    return procs


def _read_thread_cpu(pid: int, tid: int) -> int:
    with open(f"/proc/{pid}/task/{tid}/stat", "rb") as fh:
        raw = fh.read()
    return int(raw[raw.rfind(b")") + 2:].split()[36])


def busy_cpus(procs: list[dict] | None = None) -> set[int]:
    """后台忙进程占着的逻辑 CPU：显式绑核的取其掩码，否则取它的忙线程当前所在的 CPU。"""
    if procs is None:
        procs = busy_processes()
    out: set[int] = set()
    for p in procs:
        out.update(p["affinity"] if p["affinity"] else p.get("cpus", []))
    return out
