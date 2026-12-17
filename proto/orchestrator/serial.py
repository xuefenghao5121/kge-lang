"""serial：逐关系、逐任务串行，在主进程内直接调用。"""
from __future__ import annotations

from proto.common import now_ns
from proto.device.simulator import DeviceSimulator
from proto.orchestrator.base import Orchestrator, fold_checksum
from proto.recorder.recorder import RunRecord
from proto.tasks.host_tasks import KERNEL_INFER_SHAPE, KERNEL_MEM_PLAN, KERNEL_TILING, KernelConfig, ProfileCost, run_task


class SerialOrchestrator(Orchestrator):
    @property
    def mode(self) -> str:
        return "serial"

    def run(self, relations, cost: ProfileCost, cfg: KernelConfig, device: DeviceSimulator, rec: RunRecord) -> None:
        rec.run_start_ns = now_ns()
        events = rec.host_events
        mem_checksums: dict[int, int] = {}
        for r in relations:
            indices = r.topk_indices.tolist()
            t0 = now_ns()
            shape = run_task(KERNEL_INFER_SHAPE, cost.passes[0], cost.lock_fraction, indices, cfg, None, r.reducer)
            t1 = now_ns()
            events.append((r.relation_id, "infer_shape", t0, t1))
            t0 = now_ns()
            tiles = run_task(KERNEL_TILING, cost.passes[1], cost.lock_fraction, indices, cfg, shape, r.reducer)
            t1 = now_ns()
            events.append((r.relation_id, "tiling", t0, t1))
            t0 = now_ns()
            _workspace, checksum = run_task(KERNEL_MEM_PLAN, cost.passes[2], cost.lock_fraction, indices, cfg, tiles, r.reducer)
            t1 = now_ns()
            events.append((r.relation_id, "mem_plan", t0, t1))
            device.submit(r.relation_id, r.device_delay_us, arrive_ns=t1)
            mem_checksums[r.relation_id] = checksum
        rec.checksum = fold_checksum(mem_checksums, relations)
        rec.run_end_ns = now_ns()
