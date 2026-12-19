"""合成 DSA TopK 关系描述符：生成、校验、JSON 读写。字段定义见同目录 schema.md。

第 i 条关系只由 seed 和 i 决定，与 Q 无关：不同 Q 下的前缀关系完全相同，Q 之间可以直接比较。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TASK_CHAIN = ("infer_shape", "tiling", "mem_plan")
REDUCER_OPS = ("sum", "max")
DEFAULT_REDUCER = {"op": "sum", "associative": True, "commutative": True}


@dataclass(slots=True)
class Relation:
    relation_id: int
    query_id: int
    topk_indices: np.ndarray  # int32，升序，无重复
    kv_offsets: np.ndarray  # int32，与 topk_indices 等长
    reducer: dict = field(default_factory=lambda: dict(DEFAULT_REDUCER))
    tasks: tuple[str, ...] = TASK_CHAIN
    device_delay_us: float = 0.0


def generate(
    Q: int,
    topk: int = 2048,
    kv_len: int = 8192,
    seed: int = 0,
    kv_stride_bytes: int = 384,
    reducer: dict | None = None,
    device_delay_us: float = 0.0,
) -> list[Relation]:
    """生成 Q 条关系：每条从 [0, kv_len) 无放回抽 topk 个 KV 下标并升序排序。"""
    if topk > kv_len:
        raise ValueError(f"topk={topk} 大于 kv_len={kv_len}")
    if kv_len * kv_stride_bytes >= 2**31:
        raise ValueError("kv_offsets 会溢出 int32")
    rng = np.random.default_rng(seed)
    base = dict(reducer) if reducer else dict(DEFAULT_REDUCER)
    relations = []
    for i in range(Q):
        indices = np.sort(rng.permutation(kv_len)[:topk]).astype(np.int32)
        relations.append(
            Relation(
                relation_id=i,
                query_id=i,
                topk_indices=indices,
                kv_offsets=indices * np.int32(kv_stride_bytes),
                reducer=dict(base),
                tasks=TASK_CHAIN,
                device_delay_us=device_delay_us,
            )
        )
    return relations


def validate(relations: list[Relation], topk: int | None = None, kv_len: int | None = None) -> list[str]:
    """返回错误列表，空列表表示校验通过。"""
    errors: list[str] = []
    seen: set[int] = set()
    for r in relations:
        tag = f"relation {r.relation_id}"
        if r.relation_id in seen:
            errors.append(f"{tag}: relation_id 重复")
        seen.add(r.relation_id)
        idx = r.topk_indices
        if not isinstance(idx, np.ndarray) or idx.dtype != np.int32:
            errors.append(f"{tag}: topk_indices 必须是 int32 ndarray")
            continue
        if topk is not None and len(idx) != topk:
            errors.append(f"{tag}: 长度 {len(idx)} 不等于 topk={topk}")
        if len(r.kv_offsets) != len(idx):
            errors.append(f"{tag}: kv_offsets 与 topk_indices 长度不一致")
        if idx.size == 0:
            errors.append(f"{tag}: topk_indices 为空")
            continue
        if int(idx.min()) < 0 or (kv_len is not None and int(idx.max()) >= kv_len):
            errors.append(f"{tag}: 下标越界 [0, {kv_len})")
        if idx.size > 1 and not bool(np.all(idx[1:] > idx[:-1])):
            errors.append(f"{tag}: topk_indices 必须严格升序且无重复")
        for key in ("op", "associative", "commutative"):
            if key not in r.reducer:
                errors.append(f"{tag}: reducer 缺少字段 {key}")
        if r.reducer.get("op") not in REDUCER_OPS:
            errors.append(f"{tag}: reducer.op={r.reducer.get('op')!r} 不在 {REDUCER_OPS}")
        if tuple(r.tasks) != TASK_CHAIN:
            errors.append(f"{tag}: tasks 必须是 {TASK_CHAIN}")
        if not isinstance(r.device_delay_us, (int, float)) or r.device_delay_us < 0:
            errors.append(f"{tag}: device_delay_us 非法")
    return errors


def to_json(r: Relation) -> dict:
    return {
        "relation_id": r.relation_id,
        "query_id": r.query_id,
        "topk_indices": r.topk_indices.astype(int).tolist(),
        "kv_offsets": r.kv_offsets.astype(int).tolist(),
        "reducer": dict(r.reducer),
        "tasks": list(r.tasks),
        "device_delay_us": r.device_delay_us,
    }


def from_json(d: dict) -> Relation:
    return Relation(
        relation_id=int(d["relation_id"]),
        query_id=int(d["query_id"]),
        topk_indices=np.asarray(d["topk_indices"], dtype=np.int32),
        kv_offsets=np.asarray(d["kv_offsets"], dtype=np.int32),
        reducer=dict(d["reducer"]),
        tasks=tuple(d["tasks"]),
        device_delay_us=float(d["device_delay_us"]),
    )


def save_jsonl(relations: list[Relation], path: str | Path) -> int:
    """每行一条关系的 JSON，返回写入条数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in relations:
            fh.write(json.dumps(to_json(r), separators=(",", ":")) + "\n")
    return len(relations)


def load_jsonl(path: str | Path) -> list[Relation]:
    with open(path, encoding="utf-8") as fh:
        return [from_json(json.loads(line)) for line in fh if line.strip()]
