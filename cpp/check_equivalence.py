#!/usr/bin/env python3
import argparse
import struct
import subprocess
from pathlib import Path

from proto.descriptors.generator import generate, validate
from proto.orchestrator.base import fold_checksum
from proto.tasks.host_tasks import KernelConfig, infer_shape, mem_plan, tiling


def write_batch(path: Path, relations, topk: int, kv_len: int) -> None:
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Iiii", 0x5245474B, len(relations), topk, kv_len))
        for rel in relations:
            fh.write(struct.pack("<ii", int(rel.relation_id), 1 if rel.reducer.get("commutative", True) else 0))
            fh.write(rel.topk_indices.astype("<i4").tobytes())
            fh.write(rel.kv_offsets.astype("<i4").tobytes())


def python_checksum(relations, cfg: KernelConfig) -> int:
    mem = {}
    for rel in relations:
        indices = rel.topk_indices.tolist()
        shape = infer_shape(indices, 1, cfg)
        tiles, _, _ = tiling(indices, shape, 1, cfg, rel.reducer)
        _, checksum = mem_plan(indices, tiles, 1, cfg)
        mem[rel.relation_id] = checksum
    return fold_checksum(mem, relations)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpp", default=str(Path(__file__).resolve().parent / "build" / "host_pipeline_proto"))
    ap.add_argument("--Q", type=int, default=128)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--kv-len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", default="/tmp/kp_relations.bin")
    args = ap.parse_args()

    relations = generate(args.Q, args.topk, args.kv_len, args.seed)
    errors = validate(relations, args.topk, args.kv_len)
    if errors:
        print("relation validation failed:", errors[:3])
        return 1
    batch = Path(args.batch)
    write_batch(batch, relations, args.topk, args.kv_len)
    expected = python_checksum(relations, KernelConfig())
    print(f"python relations={len(relations)} checksum={expected} batch={batch}")
    cmd = [
        args.cpp,
        "--selfcheck",
        "--relations-file",
        str(batch),
        "--Q",
        str(args.Q),
        "--topk",
        str(args.topk),
        "--kv-len",
        str(args.kv_len),
        "--workers",
        "4",
        "--chunk-size",
        "1",
        "--passes",
        "1,1,1",
        "--expected-checksum",
        str(expected),
    ]
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
