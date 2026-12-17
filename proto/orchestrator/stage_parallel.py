"""stage_parallel：跨关系同名阶段并行，阶段间在父进程处设屏障。

每个阶段、每个分块一次往返，中间结果要回父进程再随下一阶段发下去。
"""
from __future__ import annotations

from proto.common import now_ns
from proto.device.simulator import DeviceSimulator
from proto.orchestrator.base import ParallelOrchestrator, chunked, fold_checksum
from proto.recorder.recorder import RunRecord
from proto.tasks.host_tasks import TASK_CHAIN, KernelConfig, ProfileCost, run_stage


class StageParallel(ParallelOrchestrator):
    strategy = "stage"

    def _extract_checksum(self, item):
        return item[1][1]  # 每项是 (relation_id, (workspace_bytes, checksum))

    def run(self, relations, cost: ProfileCost, cfg: KernelConfig, device: DeviceSimulator, rec: RunRecord) -> None:
        rec.run_start_ns = self._begin()
        chunks = chunked(relations, self._resolve_chunk_size(len(relations)))
        delays = self._delays(relations)
        upstream: dict[int, tuple] = {}
        mem_checksums: dict[int, int] = {}
        for stage in TASK_CHAIN:
            final = stage == TASK_CHAIN[-1]

            def payload_of(chunk, _stage=stage):
                items = [(r.relation_id, r.topk_indices, upstream.get(r.relation_id), r.reducer) for r in chunk]
                return (_stage, items, cost, cfg)

            self._map_chunks(stage, chunks, payload_of, run_stage, rec, device, delays, mem_checksums, launch=final, sink=upstream)
        rec.checksum = fold_checksum(mem_checksums, relations)
        rec.run_end_ns = now_ns()
