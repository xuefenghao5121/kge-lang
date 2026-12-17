"""Host 执行器池：ProcessPoolExecutor（fork，主执行器）与 ThreadPoolExecutor（GIL 对照）。

worker 由 initializer 各绑一个 CPU，索引取自共享计数器。池在实验期间常驻。
E5 用的全局锁也由这里创建并交给 worker（见 host_tasks.GLOBAL_LOCK）。
"""
from __future__ import annotations

import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait

from proto.common import set_affinity, spin_ns
from proto.tasks.host_tasks import GLOBAL_LOCK, set_global_lock


def noop() -> None:
    """空任务：测调度开销用。"""


def spin_task(duration_ns: int) -> None:
    spin_ns(duration_ns)


def _process_worker_init(worker_cpus: tuple[int, ...], counter, lock) -> None:
    with counter.get_lock():
        idx = counter.value
        counter.value = idx + 1
    set_global_lock(lock)  # 本池全部 worker 共享的跨进程锁
    if worker_cpus:
        set_affinity([worker_cpus[idx % len(worker_cpus)]])


def _thread_worker_init(worker_cpus: tuple[int, ...], lock, box) -> None:
    with lock:
        idx = box[0]
        box[0] = idx + 1
    # 线程池的 worker 和主线程在同一个进程里，共用进程内的那把锁
    if not isinstance(GLOBAL_LOCK, type(threading.Lock())):
        set_global_lock(threading.Lock())
    if worker_cpus:
        set_affinity([worker_cpus[idx % len(worker_cpus)]])


class HostPool:
    def __init__(self, kind: str, n_workers: int, worker_cpus: tuple[int, ...], parent_cpu: int):
        if kind not in ("process", "thread"):
            raise ValueError(f"未知的执行器类型: {kind}")
        self.kind = kind
        self.n_workers = n_workers
        self._worker_cpus = tuple(worker_cpus)
        self._parent_cpu = parent_cpu
        self._pool = None

    def start(self) -> "HostPool":
        # 进程池的管理线程在首次 submit 时创建并继承主线程掩码，所以先把主线程绑到 parent_cpu
        set_affinity({self._parent_cpu})
        if self.kind == "process":
            ctx = multiprocessing.get_context("fork")
            self._pool = ProcessPoolExecutor(
                max_workers=self.n_workers,
                mp_context=ctx,
                initializer=_process_worker_init,
                initargs=(self._worker_cpus, ctx.Value("i", 0), ctx.Lock()),
            )
        else:
            self._pool = ThreadPoolExecutor(
                max_workers=self.n_workers,
                initializer=_thread_worker_init,
                initargs=(self._worker_cpus, threading.Lock(), [0]),
            )
        wait([self._pool.submit(noop) for _ in range(self.n_workers)])
        return self

    def submit(self, fn, *args):
        return self._pool.submit(fn, *args)

    def warm_spin(self, duration_ns: int) -> None:
        """让每个 worker 自旋一段时间再继续：把核心频率拉起来，并保证 worker 已经被唤醒。"""
        wait([self._pool.submit(spin_task, duration_ns) for _ in range(self.n_workers)])

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
