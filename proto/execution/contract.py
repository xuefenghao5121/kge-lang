"""Logical KV relations -> checked physical reads. No simulator or worker state."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from proto.descriptors.generator import Relation, validate


@dataclass(frozen=True)
class Member:
    relation_id: int
    query_id: int
    op: str
    # Positions in the group's gathered rows, in logical reduction order.
    inverse: np.ndarray | None
    spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Group:
    rows: np.ndarray
    members: tuple[Member, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    strategy: str
    reason: str
    groups: tuple[Group, ...]
    shape: tuple[int, int]
    dtype: np.dtype
    stride: int


def check_inputs(relations: list[Relation], kv: np.ndarray) -> None:
    if kv.ndim != 2 or kv.flags.writeable or kv.strides[0] <= 0 or not kv.shape[1]:
        raise ValueError("expected a read-only KV matrix with positive row stride")
    if kv.dtype.kind not in "iuf":
        raise ValueError("expected numeric KV rows")
    if not relations or len({r.query_id for r in relations}) != len(relations):
        raise ValueError("expected one relation per output query")
    for r in relations:
        if (not isinstance(r.kv_offsets, np.ndarray) or r.kv_offsets.dtype != np.int32
                or r.kv_offsets.ndim != 1 or np.ndim(r.topk_indices) != 1):
            raise ValueError("expected 1-D int32 indices and offsets")
        if any(type(r.reducer.get(k)) is not bool for k in ("associative", "commutative")):
            raise ValueError("invalid reduction flags")
    errors = validate(relations, kv_len=len(kv))
    if errors:
        raise ValueError(errors[0])
    for r in relations:
        if not np.array_equal(r.kv_offsets, r.topk_indices.astype(np.int64) * kv.strides[0]):
            raise ValueError(f"incorrect byte offsets for relation {r.relation_id}")


def can_tile(r: Relation, dtype: np.dtype) -> bool:
    # Reassociating IEEE addition can change a finite result to infinity even
    # when the descriptor allows the mathematical sum to be regrouped.
    return r.reducer["associative"] and not (dtype.kind == "f" and r.reducer["op"] == "sum")


def check_mapping(plan: ExecutionPlan, relations: list[Relation]) -> None:
    """Compare with the logical inputs once at the planner/executor boundary."""
    remaining = {r.relation_id: r for r in relations}
    for group in plan.groups:
        rows = group.rows
        if (not group.members or rows.ndim != 1 or rows.dtype != np.int32 or not rows.size
                or rows[0] < 0 or rows[-1] >= plan.shape[0] or np.any(rows[1:] <= rows[:-1])):
            raise ValueError("invalid gather rows")
        shared = plan.strategy == "shared"
        used = np.zeros(rows.size, dtype=bool) if shared else None
        for m in group.members:
            r = remaining.pop(m.relation_id, None)
            if r is None or (m.query_id, m.op) != (r.query_id, r.reducer["op"]):
                raise ValueError("wrong member, output or operator")
            inv = m.inverse
            if shared != (inv is not None):
                raise ValueError("missing or unexpected inverse")
            if inv is not None:
                if inv.ndim != 1 or inv.dtype.kind not in "iu" or np.any(inv < 0) or np.any(inv >= rows.size):
                    raise ValueError("inverse out of bounds")
                used[inv] = True
            if not np.array_equal(rows if inv is None else rows[inv], r.topk_indices):
                raise ValueError("incorrect selection or reduction order")
            pos = 0
            for start, length in m.spans:
                if start != pos or length <= 0:
                    raise ValueError("overlapping or missing span")
                pos += length
            if pos != len(r.topk_indices) or (len(m.spans) > 1 and not can_tile(r, plan.dtype)):
                raise ValueError("incomplete or illegal reduction")
        if used is not None and not used.all():
            raise ValueError("unreferenced gather rows")
    if remaining:
        raise ValueError("missing relation")
