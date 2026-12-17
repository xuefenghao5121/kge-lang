"""编排器共用部分：分块、校验和折叠、并行编排器的分发骨架。"""
from __future__ import annotations

import math
from concurrent.futures import FIRST_COMPLETED, wait

from proto.common import now_ns
from proto.device.simulator import DeviceSimulator
from proto.recorder.recorder import RunRecord
from proto.tasks.host_tasks import TASK_CHAIN, KernelConfig, ProfileCost

CHECKSUM_MOD = (1 << 61) - 1


def chunked(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def default_chunk_size(q: int, n_workers: int) -> int:
    """默认每个 worker 两块：既能均衡负载，又不让 IPC 次数太多。"""
    return max(1, math.ceil(q / (2 * max(1, n_workers))))


def fold_checksum(mem_checksums: dict[int, int], relations) -> int:
    """按 relation_id 顺序折叠，结果与完成顺序无关。"""
    acc = 0
    for r in relations:
        acc = (acc * 1000003 + mem_checksums.get(r.relation_id, 0)) % CHECKSUM_MOD
    return acc


class Orchestrator:
    needs_pool = False

    @property
    def mode(self) -> str:
        raise NotImplementedError

    def run(self, relations, cost: ProfileCost, cfg: KernelConfig, device: DeviceSimulator, rec: RunRecord) -> None:
        raise NotImplementedError


class ParallelOrchestrator(Orchestrator):
    """并行编排器的分发骨架：把分块提交给执行器池，谁先完成就先处理谁。

    Device 的到达时刻取 worker 里 mem_plan 的结束时刻，相当于 worker 一算完就发起下发；
    父进程收到结果的时刻另外记在 dispatch_events 里，用来算 IPC 开销。
    """

    needs_pool = True
    strategy = ""

    def __init__(self, pool, chunk_size: int | None = None):
        self.pool = pool
        self.chunk_size = chunk_size

    @property
    def mode(self) -> str:
        return f"{self.strategy}_{self.pool.kind}"

    def _resolve_chunk_size(self, q: int) -> int:
        return self.chunk_size or default_chunk_size(q, self.pool.n_workers)

    def _extract_checksum(self, res):
        raise NotImplementedError

    def _begin(self) -> int:
        """每次运行开头调用：重置 worker 状态，返回运行开始的时间戳。"""
        self._last_end = {}
        return now_ns()

    def _map_chunks(self, tag, chunks, payload_of, worker_fn, rec, device, delays, mem_checksums, launch, sink):
        meta = {}
        futures = []
        for ci, chunk in enumerate(chunks):
            sub_ns = now_ns()
            fut = self.pool.submit(worker_fn, payload_of(chunk))
            meta[fut] = (ci, sub_ns)
            futures.append(fut)
        pending = set(futures)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                ci, sub_ns = meta[fut]
                out, events, worker_id = fut.result()
                recv_ns = now_ns()
                rec.host_events.extend(events)
                first = min(e[2] for e in events)
                last = max(e[3] for e in events)
                # 该 worker 上一块结束时才能开跑：排队等待不算 IPC 开销
                free_ns = max(sub_ns, self._last_end.get(worker_id, 0))
                self._last_end[worker_id] = last
                rec.dispatch_events.append((tag, ci, sub_ns, recv_ns, first, last, free_ns))
                if sink is not None:
                    sink.update(out)
                if launch:
                    ready = {rid: end for (rid, task, _start, end) in events if task == "mem_plan"}
                    for item in out:
                        mem_checksums[item[0]] = self._extract_checksum(item)
                        device.submit(item[0], delays[item[0]], arrive_ns=ready[item[0]])

    def _delays(self, relations) -> dict[int, float]:
        return {r.relation_id: r.device_delay_us for r in relations}
