"""一次实验会话的公共准备：CPU 规划、常驻执行器池、空任务开销测量、任务成本校准。"""
from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import wait
from dataclasses import dataclass, field
from pathlib import Path

from proto.common import WARM_SPIN_NS, busy_cpus, busy_processes, cpu_quota_cores, now_ns, plan_cpus, process_thread_cpus, read_topology, set_affinity, spin_ns
from proto.descriptors.generator import Relation, generate, validate
from proto.orchestrator.executors import HostPool, noop
from proto.tasks.host_tasks import TASK_CHAIN, KernelConfig, ProfileCost, kernel_config_from, load_profiles, measure_actual, measure_one_pass

PROFILES_PATH = Path(__file__).resolve().parents[1] / "tasks" / "profiles.yaml"


@dataclass
class Calibration:
    o_hot_ns: float  # 定标基准：进程池在最大 N 下的热态空任务开销
    o_cold_ns: float
    thread_o_hot_ns: float = 0.0
    thread_o_cold_ns: float = 0.0
    profiles: dict = field(default_factory=dict)  # profile -> {overhead_mult, passes, actual_ns, target_ns, one_pass_ns}

    def cost(self, profile: str, lock_fraction: float = 0.0) -> ProfileCost:
        p = self.profiles[profile]
        return ProfileCost(
            profile=profile,
            passes=tuple(p["passes"][s] for s in TASK_CHAIN),
            target_ns=tuple(p["target_ns"][s] for s in TASK_CHAIN),
            actual_ns=tuple(p["actual_ns"][s] for s in TASK_CHAIN),
            lock_fraction=float(lock_fraction),
        )

    def host_per_relation_us(self, profile: str) -> float:
        return self.cost(profile).host_per_relation_us

    def to_json(self) -> dict:
        return {
            "o_hot_us": self.o_hot_ns / 1000.0,
            "o_cold_us": self.o_cold_ns / 1000.0,
            "thread_o_hot_us": self.thread_o_hot_ns / 1000.0,
            "thread_o_cold_us": self.thread_o_cold_ns / 1000.0,
            "profiles": {
                name: {
                    "overhead_mult": p["overhead_mult"],
                    "passes": p["passes"],
                    "target_us": {s: p["target_ns"][s] / 1000.0 for s in TASK_CHAIN},
                    "actual_us": {s: p["actual_ns"][s] / 1000.0 for s in TASK_CHAIN},
                    "one_pass_us": {s: p["one_pass_ns"][s] / 1000.0 for s in TASK_CHAIN},
                }
                for name, p in self.profiles.items()
            },
        }


def load_calibration(path) -> Calibration | None:
    """读 baseline_timing.py 落盘的校准；文件不存在返回 None。

    O_hot 本身有 ±20% 的波动，各实验各测各的话任务成本就不一样，所以默认复用同一份。
    """
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)["calibration"]
    profiles = {
        name: {
            "overhead_mult": p["overhead_mult"],
            "passes": p["passes"],
            "target_ns": {s: p["target_us"][s] * 1000.0 for s in TASK_CHAIN},
            "actual_ns": {s: p["actual_us"][s] * 1000.0 for s in TASK_CHAIN},
            "one_pass_ns": {s: p["one_pass_us"][s] * 1000.0 for s in TASK_CHAIN},
        }
        for name, p in data["profiles"].items()
    }
    return Calibration(
        o_hot_ns=data["o_hot_us"] * 1000.0,
        o_cold_ns=data["o_cold_us"] * 1000.0,
        thread_o_hot_ns=data["thread_o_hot_us"] * 1000.0,
        thread_o_cold_ns=data["thread_o_cold_us"] * 1000.0,
        profiles=profiles,
    )


class PlanShrunk(RuntimeError):
    """后台进程换到了新的核，可用 P-core 少于已在用的 worker 数。"""


class Session:
    def __init__(
        self,
        topk: int = 2048,
        kv_len: int = 8192,
        seed: int = 0,
        max_workers: int = 8,
        warm_spin_ns: int = WARM_SPIN_NS,
        profiles_path: Path = PROFILES_PATH,
        avoid_cpus: tuple[int, ...] = (),
    ):
        self.topk = topk
        self.kv_len = kv_len
        self.seed = seed
        self.warm_spin_ns = warm_spin_ns
        self.spec = load_profiles(profiles_path)
        self.kernel_cfg = kernel_config_from(self.spec)
        topology = read_topology()
        self._core_of = {cpu: c.core_id for c in topology for cpu in c.cpus}
        self._cpus_of_core: dict[int, list[int]] = {}
        for cpu, core_id in self._core_of.items():
            self._cpus_of_core.setdefault(core_id, []).append(cpu)
        self._avoid_cpus = set(avoid_cpus)
        self._requested_workers = max_workers
        self.busy = busy_processes()
        self.cpu_plan = plan_cpus(self._whole_cores(self._avoid_cpus | busy_cpus(self.busy)))
        # 同构无超线程机器（如鲲鹏）给主进程留一个核，worker 上限是核数减 1；
        # 容器 cgroup 的 CPU 配额小于可见核数时，以配额为准
        quota = cpu_quota_cores()
        cap_cores = len(topology) if quota is None else min(len(topology), int(quota))
        n_hyper = sum(1 for c in topology if c.hyperthreaded)
        self.total_pcores = min(n_hyper, cap_cores) if n_hyper else max(1, cap_cores - 1)
        # 有后台占核进程时给它留一个核的余量：它换到哪里，可用 worker 数都不变
        self.stable_max_workers = max(1, min(max_workers, self.total_pcores - (1 if self.busy else 0)))
        self.max_workers = max(1, min(self.stable_max_workers, self.cpu_plan.max_workers))
        self._busy_pids = [p["pid"] for p in self.busy]
        self._pools: dict[tuple[str, int], HostPool] = {}
        self._relations: dict[int, list[Relation]] = {}
        self.calibration: Calibration | None = None

    def _whole_cores(self, cpus: set[int]) -> set[int]:
        """把要避开的逻辑 CPU 扩成它所在的整个物理核，这样后台进程在同一核的两个线程间挪动不算变化。"""
        out = set(cpus)
        for cpu in cpus:
            out.update(self._cpus_of_core.get(self._core_of.get(cpu), ()))
        return out

    def cpus_in_use(self, kind: str | None, n: int) -> set[int]:
        """一次运行会占用的逻辑 CPU：worker、主进程（串行模式下它自己跑任务）。"""
        if kind is None:
            return {self.cpu_plan.serial_cpu}
        return set(self.cpu_plan.worker_cpus[:n]) | {self.cpu_plan.parent_cpu}

    def bg_overlap(self, kind: str | None, n: int) -> int:
        """后台忙进程此刻是否压在实验用的物理核上（1/0）。它没有绑核、会换核，所以每次运行都查。"""
        cores = {self._core_of[c] for c in self.cpus_in_use(kind, n)}
        for pid in self._busy_pids:
            if any(self._core_of.get(cpu) in cores for cpu in process_thread_cpus(pid)):
                return 1
        return 0

    def start_pools(self, keys) -> None:
        """先建完全部进程池，再建线程池：避免带着活着的线程去 fork。"""
        for key in sorted(set(keys), key=lambda k: (k[0] != "process", k[1])):
            self.pool(*key)

    def pool(self, kind: str, n: int) -> HostPool:
        key = (kind, n)
        if key not in self._pools:
            self._pools[key] = HostPool(kind, n, self.cpu_plan.worker_cpus, self.cpu_plan.parent_cpu).start()
        return self._pools[key]

    def relations(self, q: int) -> list[Relation]:
        if q not in self._relations:
            rels = generate(q, topk=self.topk, kv_len=self.kv_len, seed=self.seed, kv_stride_bytes=self.kernel_cfg.kv_stride_bytes)
            errors = validate(rels, self.topk, self.kv_len)
            if errors:
                raise RuntimeError(f"生成的描述符未通过校验: {errors[:5]}")
            self._relations[q] = rels
        return self._relations[q]

    def warm_parent(self) -> None:
        set_affinity({self.cpu_plan.parent_cpu})
        spin_ns(self.warm_spin_ns)

    def measure_overhead(
        self,
        kind: str,
        n: int,
        hot_tasks: int = 2000,
        cold_reps: int = 100,
        cold_gap_ns: int = 2_000_000,
    ) -> tuple[float, float]:
        """返回 (O_hot, O_cold)，单位 ns。

        O_hot  热态：worker 连续被喂空任务时，每个任务的平均下发成本
        O_cold 冷态：worker 睡了 2 ms 之后，单个空任务的往返延迟（中位数）
        """
        pool = self.pool(kind, n)
        self.warm_parent()
        pool.warm_spin(self.warm_spin_ns)
        wait([pool.submit(noop) for _ in range(100)])
        t0 = now_ns()
        futs = [pool.submit(noop) for _ in range(hot_tasks)]
        wait(futs)
        o_hot = (now_ns() - t0) / hot_tasks
        samples = []
        for _ in range(cold_reps):
            time.sleep(cold_gap_ns / 1e9)
            t0 = now_ns()
            pool.submit(noop).result()
            samples.append(now_ns() - t0)
        return float(o_hot), float(statistics.median(samples))

    def calibrate(self, o_hot_ns: float, kind: str = "process", n: int | None = None, probes: int = 3) -> Calibration:
        """按 profiles.yaml 的 overhead_mult 定标三个档位的任务成本。

        passes 只在当前 topk 下算一次；换 topk 时沿用同一个 passes，成本随 topk 线性变化。
        单遍耗时和回测耗时都取 probes 个 worker 的中位数：单个 worker 可能因为后台进程或频率状态偏慢。
        """
        mult = {name: float(p["overhead_mult"]) for name, p in self.spec["profiles"].items()}
        targets = {name: {stage: m * o_hot_ns for stage in TASK_CHAIN} for name, m in mult.items()}
        pool = self.pool(kind, n or self.max_workers)
        probes = min(probes, pool.n_workers)

        self.warm_parent()
        pool.warm_spin(self.warm_spin_ns)
        futs = [pool.submit(measure_one_pass, self.topk, self.kernel_cfg) for _ in range(probes)]
        wait(futs)
        one_pass = {stage: statistics.median(f.result()[stage] for f in futs) for stage in TASK_CHAIN}

        passes = {name: {stage: max(1, round(targets[name][stage] / one_pass[stage])) for stage in TASK_CHAIN} for name in mult}

        self.warm_parent()
        pool.warm_spin(self.warm_spin_ns)
        futs = [pool.submit(measure_actual, passes, self.topk, self.kernel_cfg) for _ in range(probes)]
        wait(futs)
        results = [f.result() for f in futs]
        actual = {name: {stage: statistics.median(r[name][stage] for r in results) for stage in TASK_CHAIN} for name in mult}

        profiles = {
            name: {"overhead_mult": mult[name], "passes": passes[name], "target_ns": targets[name], "actual_ns": actual[name], "one_pass_ns": one_pass}
            for name in mult
        }
        self.calibration = Calibration(o_hot_ns=o_hot_ns, o_cold_ns=0.0, profiles=profiles)
        return self.calibration

    def bg_moved(self) -> bool:
        """已知后台忙进程是否挪到了没避开的物理核上。只读 /proc，可以每次运行前查。"""
        avoided = {self._core_of[c] for c in self.cpu_plan.avoided_cpus}
        for pid in self._busy_pids:
            for cpu in process_thread_cpus(pid):
                if self._core_of.get(cpu) not in avoided:
                    return True
        return False

    def refresh_plan(self) -> bool:
        """后台进程换了核：重排绑核、重建常驻池，返回 True；位置没变返回 False。

        可用 P-core 少于已在用的 worker 数时抛 PlanShrunk，调用方决定是等还是停。
        """
        avoid = self._whole_cores(self._avoid_cpus | busy_cpus())
        if avoid == set(self.cpu_plan.avoided_cpus):
            return False
        new_plan = plan_cpus(avoid)
        self.busy = busy_processes()
        stable = max(1, min(self._requested_workers, self.total_pcores - (1 if self.busy else 0)))
        new_max = min(stable, new_plan.max_workers)
        keys = list(self._pools)
        if any(n > new_max for _kind, n in keys):
            raise PlanShrunk(f"后台进程占用的核变多了，可用 P-core 只剩 {new_plan.max_workers} 个，少于已在用的 worker 数")
        self.cpu_plan = new_plan
        self.stable_max_workers = stable
        self.max_workers = new_max
        self._busy_pids = [p["pid"] for p in self.busy]
        self.shutdown()
        self.start_pools(keys)
        return True

    def shutdown(self) -> None:
        for pool in self._pools.values():
            pool.shutdown()
        self._pools.clear()
