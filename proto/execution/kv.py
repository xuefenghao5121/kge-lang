"""Plan and execute sparse integer or floating-point KV reductions on CPU."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from proto.descriptors.generator import Relation
from proto.execution.contract import ExecutionPlan, Group, Member, can_tile, check_inputs, check_mapping
from proto.tasks.host_tasks import KernelConfig, _tile_spans


def _snapshot(a: np.ndarray) -> np.ndarray:
    # Do not let a producer changing its descriptor mutate a validated plan.
    return np.frombuffer(a.tobytes(), dtype=a.dtype)


def plan_kv(relations: list[Relation], kv: np.ndarray, strategy: str = "auto", *,
            cfg: KernelConfig = KernelConfig(), shared_budget: int = 8 << 20,
            min_rows: int = 256, min_overlap: float = 0.25) -> ExecutionPlan:
    check_inputs(relations, kv)
    if strategy not in ("direct", "tiled", "shared", "auto"):
        raise ValueError("unknown KV strategy")
    if (cfg.tile_capacity_tokens <= 0 or cfg.block_shift < 0 or shared_budget < 0
            or min_rows < 0 or not 0 <= min_overlap <= 1):
        raise ValueError("invalid KV planning limits")
    reason = "requested"
    sizes = [len(r.topk_indices) for r in relations]
    total = sum(sizes)
    if strategy == "tiled" and not any(can_tile(r, kv.dtype) for r in relations):
        strategy, reason = "direct", "preserve_reduction"
    if strategy in ("auto", "shared"):
        # Budget covers shared gather, inverse map and largest local expansion.
        row_bytes = kv.dtype.itemsize * kv.shape[1]
        inverse_bytes = total * np.dtype(np.intp).itemsize
        if strategy == "auto" and (len(relations) == 1 or total < min_rows):
            strategy, reason = "direct", "small"
        elif 2 * max(sizes) * row_bytes + inverse_bytes > shared_budget:
            strategy, reason = "direct", "budget"
        else:
            rows, inv = np.unique(np.concatenate([r.topk_indices for r in relations]), return_inverse=True)
            if (len(rows) + max(sizes)) * row_bytes + inverse_bytes > shared_budget:
                strategy, reason = "direct", "budget"
            elif strategy == "auto" and 1 - len(rows) / total < min_overlap:
                strategy, reason = "direct", "low_overlap"
            else:
                reason = "overlap" if strategy == "auto" else reason
                strategy = "shared"

    members = []
    offset = 0
    for r, size in zip(relations, sizes):
        spans = ((0, size),)
        if strategy == "tiled" and can_tile(r, kv.dtype):
            spans = tuple(_tile_spans(r.topk_indices, size, cfg, r.reducer["commutative"]))
        inverse = _snapshot(inv[offset:offset + size]) if strategy == "shared" else None
        members.append(Member(r.relation_id, r.query_id, r.reducer["op"], inverse, spans))
        offset += size
    if strategy == "shared":
        groups = (Group(_snapshot(rows), tuple(members)),)
    else:
        groups = tuple(Group(_snapshot(r.topk_indices), (m,)) for r, m in zip(relations, members))
    plan = ExecutionPlan(strategy, reason, groups, kv.shape, kv.dtype, kv.strides[0])
    check_mapping(plan, relations)
    return plan


@dataclass
class ReadStats:
    gather_rows: int = 0
    gather_calls: int = 0
    move_ns: int = 0
    peak_row_bytes: int = 0


def execute(plan: ExecutionPlan, kv: np.ndarray) -> tuple[dict[int, np.ndarray], ReadStats]:
    """Only plan data selects rows, reduction operators and output locations."""
    if kv.flags.writeable or (kv.shape, kv.dtype, kv.strides[0]) != (plan.shape, plan.dtype, plan.stride):
        raise ValueError("KV layout differs from planned read-only snapshot")
    stats = ReadStats()
    outputs = {}

    def gather(indices):
        start = perf_counter_ns()
        data = kv[indices]
        stats.move_ns += perf_counter_ns() - start
        stats.gather_rows += len(data)
        stats.gather_calls += 1
        return data

    for group in plan.groups:
        shared = gather(group.rows) if plan.strategy == "shared" else None
        for m in group.members:
            partial = None
            for start, length in m.spans:
                span = slice(start, start + length)
                if shared is None:
                    data = gather(group.rows[span])
                    live_bytes = data.nbytes
                elif length == len(shared):
                    # Strictly increasing indices covering the union imply identity.
                    data = shared
                    live_bytes = shared.nbytes
                else:
                    t = perf_counter_ns()
                    data = shared[m.inverse[span]]
                    stats.move_ns += perf_counter_ns() - t
                    live_bytes = shared.nbytes + data.nbytes
                stats.peak_row_bytes = max(stats.peak_row_bytes, live_bytes)
                if m.op == "sum":
                    value = data.sum(axis=0)
                    partial = value if partial is None else partial + value
                elif m.op == "max":
                    value = data.max(axis=0)
                    partial = value if partial is None else np.maximum(partial, value)
                else:
                    raise ValueError("unknown reduction")
                del data
            outputs[m.query_id] = partial
    return outputs, stats
