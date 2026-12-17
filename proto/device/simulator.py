"""异步 Device 模拟器：独立线程加队列，单设备流 FCFS。

logical 模式（实验默认）：不真实等待。提交时记下到达时刻，结束时按到达时刻排好，
  逐条推算 开始 = max(上一条结束, 到达)。相当于 worker 一算完就发起下发、设备按到达顺序服务。
  不能按父进程收到分块的顺序排：7 个 worker 的关系是交错到达的，按分块排会让设备凭空空转。
  真实 sleep 在 10–25 µs 档受 timer slack 和唤醒延迟影响，误差与被测量同量级，所以不这样做。
realtime 模式（交叉验证用）：真实睡到结束时刻再取时间戳，只适合 Td ≥ 1 ms。
"""
from __future__ import annotations

import ctypes
import queue
import random
import threading
import time
from dataclasses import dataclass

from proto.common import now_ns, set_affinity

_CLOCK_MONOTONIC = 1
_TIMER_ABSTIME = 1
_EINTR = 4


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


try:
    _libc = ctypes.CDLL("libc.so.6", use_errno=True)
    _libc.clock_nanosleep.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_Timespec),
        ctypes.POINTER(_Timespec),
    ]
    _libc.clock_nanosleep.restype = ctypes.c_int
except OSError:  # 没有 libc 可用时退回 time.sleep
    _libc = None


def sleep_until(target_ns: int) -> None:
    """睡到 perf_counter 时钟上的绝对时刻。clock_nanosleep 期间释放 GIL。"""
    if _libc is None:
        time.sleep(max(0.0, (target_ns - now_ns()) / 1e9))
        return
    ts = _Timespec(target_ns // 1_000_000_000, target_ns % 1_000_000_000)
    while True:
        rc = _libc.clock_nanosleep(_CLOCK_MONOTONIC, _TIMER_ABSTIME, ctypes.byref(ts), None)
        if rc == 0:
            return
        if rc != _EINTR:
            time.sleep(max(0.0, (target_ns - now_ns()) / 1e9))
            return


@dataclass(frozen=True)
class DeviceEvent:
    relation_id: int
    submit_ns: int  # 到达时刻
    start_ns: int
    end_ns: int
    delay_ns: int  # 实际注入的时长（含抖动）


class DeviceSimulator:
    def __init__(self, mode: str = "logical", jitter: float = 0.0, seed: int = 0, cpu: int | None = None):
        if mode not in ("logical", "realtime"):
            raise ValueError(f"未知的 device 模式: {mode}")
        self.mode = mode
        self._jitter = float(jitter)
        self._seed = int(seed)
        self._cpu = cpu
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._events: list[DeviceEvent] = []
        self._pending: list[tuple] = []  # logical 模式下攒着的 (到达时刻, 提交序号, relation_id, 时长)
        self._seq = 0
        self._thread = threading.Thread(target=self._loop, name="device-sim", daemon=True)

    def start(self) -> "DeviceSimulator":
        self._thread.start()
        return self

    def submit(self, relation_id: int, delay_us: float, arrive_ns: int | None = None) -> None:
        """非阻塞提交。时间戳在调用侧取，排队延迟不会污染时间线。"""
        self._seq += 1
        self._queue.put((relation_id, float(delay_us), now_ns() if arrive_ns is None else arrive_ns, self._seq))

    def finish(self) -> list[DeviceEvent]:
        """等队列里已有的提交全部处理完，返回时间线并结束线程。"""
        self._queue.put(None)
        self._thread.join()
        if self.mode == "logical":
            self._events = self._logical_timeline()
        return self._events

    def _logical_timeline(self) -> list[DeviceEvent]:
        """单设备流 FCFS：按到达时刻排（同一时刻按提交先后），开始 = max(上一条结束, 到达)。"""
        free_at = 0
        out: list[DeviceEvent] = []
        for arrive, _seq, rid, delay in sorted(self._pending):
            start = max(free_at, arrive)
            end = start + delay
            free_at = end
            out.append(DeviceEvent(rid, arrive, start, end, delay))
        return out

    def _loop(self) -> None:
        if self._cpu is not None:
            set_affinity([self._cpu])
        rng = random.Random(self._seed)
        free_at = 0
        while True:
            item = self._queue.get()
            if item is None:
                break
            rid, delay_us, arrive, seq = item
            delay = int(delay_us * 1000)
            if self._jitter > 0.0:
                delay = int(delay * (1.0 + self._jitter * (rng.random() * 2.0 - 1.0)))
            if self.mode == "logical":
                self._pending.append((arrive, seq, rid, delay))
            else:
                start = max(free_at, now_ns())
                sleep_until(start + delay)
                end = now_ns()
                free_at = end
                self._events.append(DeviceEvent(rid, arrive, start, end, delay))
