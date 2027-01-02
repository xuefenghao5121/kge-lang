#!/usr/bin/env python3
"""Small stdlib timing/padding helpers shared by OpenFold GE adapters.

This module deliberately contains no GE graph construction, grouping or
numerical code so it stays importable on hosts without CANN/GE.
"""
import time


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1000.0


def median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise ValueError("median of empty timing list")
    if count % 2:
        return ordered[count // 2]
    return 0.5 * (ordered[count // 2 - 1] + ordered[count // 2])


def padding_fields(lengths, B=None, N=None):
    """Return N^2 space-element padding counters for one execution group."""
    lengths = [int(length) for length in lengths]
    if B is None:
        B = len(lengths)
    B = int(B)
    if N is None:
        N = max(lengths) if lengths else 0
    N = int(N)
    valid_elements = sum(length * length for length in lengths)
    total_elements = B * N * N
    padding_elements = total_elements - valid_elements
    ratio = (padding_elements / total_elements) if total_elements else 0.0
    return {
        "valid_elements": valid_elements,
        "padding_elements": padding_elements,
        "padding_ratio": ratio,
    }


def aggregate_padding(groups):
    valid = sum(int(g.get("valid_elements") or 0) for g in groups)
    padding = sum(int(g.get("padding_elements") or 0) for g in groups)
    total = valid + padding
    return {
        "valid_elements": valid,
        "padding_elements": padding,
        "padding_ratio": (padding / total) if total else 0.0,
    }
