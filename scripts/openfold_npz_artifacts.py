#!/usr/bin/env python3
"""Per-instance NPZ artifacts for OpenFold GE direct/lowered differential checks.

This module only handles artifact naming, NPZ writing and index.json
serialization. It deliberately contains no graph construction or GE runtime
code so both the legacy direct adapters and the KGE+GE lowered adapter can
share the exact same on-disk schema.
"""
import json
import os

import numpy as np

INDEX_FILENAME = "index.json"
NPZ_KEYS = (
    "output",
    "reference",
    "abs_err",
    "max_abs_err",
    "instance_id",
    "length",
    "batch_index",
    "strategy",
)
INDEX_KEYS = (
    "strategy",
    "group_id",
    "batch_id",
    "instance_id",
    "length",
    "file",
    "max_abs_err",
    "validation_ok",
)


def artifact_filename(strategy, group_id, instance_id, length):
    strategy = str(strategy)
    if not strategy or "/" in strategy or "\\" in strategy:
        raise ValueError(f"invalid artifact strategy name {strategy!r}")
    return (
        f"{strategy}__group{int(group_id):03d}"
        f"__instance{int(instance_id):03d}__L{int(length)}.npz"
    )


def save_instance_npz(
    out_dir,
    strategy,
    group_id,
    batch_id,
    batch_index,
    instance_id,
    length,
    output,
    reference,
    validation_ok,
    max_abs_err=None,
):
    """Write one per-instance NPZ and return its index entry."""
    if not out_dir:
        raise ValueError("out_dir is required")
    out_arr = np.ascontiguousarray(output, dtype=np.float32)
    ref_arr = np.ascontiguousarray(reference, dtype=np.float32)
    if out_arr.shape != ref_arr.shape:
        raise ValueError(
            f"output shape {out_arr.shape} != reference shape {ref_arr.shape}"
        )
    length = int(length)
    if len(out_arr.shape) != 3 or out_arr.shape[:2] != (length, length):
        raise ValueError(
            f"expected [L,L,C] with L={length}, got shape {out_arr.shape}"
        )
    abs_err = np.asarray(np.abs(out_arr - ref_arr), dtype=np.float32)
    computed_max = np.float32(abs_err.max())
    if max_abs_err is not None:
        observed = float(max_abs_err)
        expected = float(computed_max)
        if abs(observed - expected) > 1e-6 * max(1.0, abs(expected)):
            raise ValueError(
                f"max_abs_err {observed} does not match recomputed {expected}"
            )
    max_scalar = np.asarray(computed_max, dtype=np.float32)
    os.makedirs(out_dir, exist_ok=True)
    filename = artifact_filename(strategy, group_id, instance_id, length)
    path = os.path.join(out_dir, filename)
    np.savez(
        path,
        output=out_arr,
        reference=ref_arr,
        abs_err=abs_err,
        max_abs_err=max_scalar,
        instance_id=np.asarray(int(instance_id), dtype=np.int64),
        length=np.asarray(length, dtype=np.int64),
        batch_index=np.asarray(int(batch_index), dtype=np.int64),
        strategy=np.asarray(str(strategy)),
    )
    return {
        "strategy": str(strategy),
        "group_id": int(group_id),
        "batch_id": int(batch_id),
        "instance_id": int(instance_id),
        "length": length,
        "file": filename,
        "max_abs_err": float(computed_max),
        "validation_ok": int(bool(validation_ok)),
    }


def write_index(out_dir, entries):
    """Rewrite <out_dir>/index.json with the current process artifact list."""
    if not out_dir:
        raise ValueError("out_dir is required")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, INDEX_FILENAME)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(list(entries), fh, ensure_ascii=False, indent=2)
    return path


def load_index(out_dir):
    with open(os.path.join(out_dir, INDEX_FILENAME), encoding="utf-8") as fh:
        return json.load(fh)
