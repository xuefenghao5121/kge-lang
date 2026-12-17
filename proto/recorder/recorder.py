"""一次运行的记录与指标计算。所有模式共用同一套口径。

时间线（一条关系）：
  first_host_start ... infer_shape/tiling/mem_plan ... ready(mem_plan 结束) → device start → device end
"""
from __future__ import annotations

from dataclasses import dataclass, field

METRIC_COLUMNS = (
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
    "ipc_latency_sum_us",
    "n_host_events",
    "n_device_events",
)


@dataclass
class RunRecord:
    tags: dict
    host_events: list = field(default_factory=list)  # (relation_id, task, start_ns, end_ns)
    # (stage, chunk_idx, submit_ns, recv_ns, worker_first_start_ns, worker_last_end_ns, worker_free_ns)
    # worker_free_ns 是该 worker 上一块结束、可以开跑的时刻
    dispatch_events: list = field(default_factory=list)
    run_start_ns: int = 0
    run_end_ns: int = 0
    checksum: int = 0


def compute_metrics(rec: RunRecord, device_events) -> dict[str, float]:
    """按 task.md 第 6 节的指标定义计算，另加几个诊断量。

    host_serial_us      HostSerial = Σ(t_infer + t_tiling + t_mem)，纯任务耗时之和
    host_parallel_us    HostParallel = makespan，从第一个任务开始到最后一个 mem_plan 结束
    host_drain_us       到父进程收齐全部结果为止，与 host_parallel_us 之差是回传开销
    host_compression    HostSerial / HostParallel（task.md 的口径）
    device_exec_us      DeviceExecTotal
    e2e_us              last_device_end − first_host_start
    overlap_ratio       DeviceExecTotal / E2E
    host_bound_fraction HostDispatchTotal / E2E
    first_launch_us     第一个 device 任务开始相对 first_host_start 的延迟
    ipc_latency_sum_us  各分块"worker 空闲→开跑"与"worker 结束→父进程收到"延迟之和，不含排队等待。
                        只对进程池有意义；线程池下这里量到的是等 GIL 的时间
    """
    host = rec.host_events
    first = min(e[2] for e in host)
    host_serial_ns = sum(e[3] - e[2] for e in host)
    last_ready = max(e[3] for e in host if e[1] == "mem_plan")
    host_parallel_ns = last_ready - first
    host_drain_ns = rec.run_end_ns - first
    host_wall_ns = rec.run_end_ns - rec.run_start_ns
    ipc_ns = sum((fs - free) + (recv - le) for (_stage, _ci, _sub, recv, fs, le, free) in rec.dispatch_events)
    first_start = min(d.start_ns for d in device_events) if device_events else last_ready
    device_end = max(d.end_ns for d in device_events) if device_events else last_ready
    device_exec_ns = sum(d.end_ns - d.start_ns for d in device_events)
    e2e_ns = device_end - first
    return {
        "host_serial_us": host_serial_ns / 1000.0,
        "host_parallel_us": host_parallel_ns / 1000.0,
        "host_drain_us": host_drain_ns / 1000.0,
        "host_wall_us": host_wall_ns / 1000.0,
        "host_compression": host_serial_ns / host_parallel_ns if host_parallel_ns else float("nan"),
        "device_exec_us": device_exec_ns / 1000.0,
        "e2e_us": e2e_ns / 1000.0,
        "overlap_ratio": device_exec_ns / e2e_ns if e2e_ns else float("nan"),
        "host_bound_fraction": host_parallel_ns / e2e_ns if e2e_ns else float("nan"),
        "first_launch_us": (first_start - first) / 1000.0,
        "ipc_latency_sum_us": ipc_ns / 1000.0,
        "n_host_events": len(host),
        "n_device_events": len(device_events),
    }
