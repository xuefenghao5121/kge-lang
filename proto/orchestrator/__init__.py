"""三种 Host 编排模式：serial / stage_parallel / relation_parallel。

make_orchestrator(mode, pool, chunk_size) 按模式名构造：
  serial            不需要池
  stage_process     阶段并行 + 进程池
  relation_process  关系并行 + 进程池
  stage_thread      阶段并行 + 线程池（GIL 对照）
  relation_thread   关系并行 + 线程池（GIL 对照）
"""
from __future__ import annotations

from proto.orchestrator.base import Orchestrator
from proto.orchestrator.relation_parallel import RelationParallel
from proto.orchestrator.serial import SerialOrchestrator
from proto.orchestrator.stage_parallel import StageParallel

PARALLEL_MODES = ("stage_process", "relation_process", "stage_thread", "relation_thread")
ALL_MODES = ("serial",) + PARALLEL_MODES


def make_orchestrator(mode: str, pool=None, chunk_size: int | None = None) -> Orchestrator:
    if mode == "serial":
        return SerialOrchestrator()
    strategy, _sep, kind = mode.partition("_")
    if strategy not in ("stage", "relation") or kind not in ("process", "thread"):
        raise ValueError(f"未知的编排模式: {mode}")
    if pool is None or pool.kind != kind:
        raise ValueError(f"模式 {mode} 需要一个 {kind} 类型的执行器池")
    cls = StageParallel if strategy == "stage" else RelationParallel
    return cls(pool, chunk_size)
