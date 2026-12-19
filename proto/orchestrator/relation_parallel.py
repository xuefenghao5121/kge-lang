"""relation_parallel：关系间整条链并行，依赖链在 worker 内完成。每条关系一次往返。"""
from __future__ import annotations

from proto.common import now_ns
from proto.device.simulator import DeviceSimulator
from proto.orchestrator.base import ParallelOrchestrator, chunked, fold_checksum
from proto.recorder.recorder import RunRecord
from proto.tasks.host_tasks import KernelConfig, ProfileCost, run_chain


class RelationParallel(ParallelOrchestrator):
    strategy = "relation"

    def _extract_checksum(self, item):
        return item[1]  # 每项是 (relation_id, checksum, ready_ns)

    def run(self, relations, cost: ProfileCost, cfg: KernelConfig, device: DeviceSimulator, rec: RunRecord) -> None:
        rec.run_start_ns = self._begin()
        chunks = chunked(relations, self._resolve_chunk_size(len(relations)))
        delays = self._delays(relations)
        mem_checksums: dict[int, int] = {}

        def payload_of(chunk):
            return ([(r.relation_id, r.topk_indices, r.reducer) for r in chunk], cost, cfg)

        self._map_chunks("chain", chunks, payload_of, run_chain, rec, device, delays, mem_checksums, launch=True, sink=None)
        rec.checksum = fold_checksum(mem_checksums, relations)
        rec.run_end_ns = now_ns()
