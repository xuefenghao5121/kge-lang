"""Host 任务模拟库。

三个任务串成一条依赖链：infer_shape → tiling → mem_plan。
任务体是纯 Python 整数循环，成本 ≈ passes × TopK；passes 由 Session.calibrate 按目标耗时换算，
本模块只提供在 worker 内跑的两个测量：measure_one_pass 和 measure_actual。
worker 入口 run_stage / run_chain 返回 (结果, 事件)，事件时间戳在 worker 内取，随结果一起回来。
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import numpy as np
import yaml

from proto.common import now_ns, worker_id

TASK_CHAIN = ("infer_shape", "tiling", "mem_plan")
SEGMENTS = 4  # 每个 tile 的 q/k/v/o 四段 workspace
_COMMUTATIVE = {"commutative": True}


@dataclass(frozen=True)
class KernelConfig:
    block_shift: int = 6  # KV block = 64 token
    kv_stride_bytes: int = 384  # head_dim 192 × fp16
    page_shift: int = 6
    n_cores: int = 8  # 模拟的 device core 数，tiling 按它分配
    tile_capacity_tokens: int = 256
    align_bytes: int = 512


@dataclass(frozen=True)
class ProfileCost:
    profile: str
    passes: tuple[int, int, int]  # infer_shape / tiling / mem_plan 各自的遍数
    target_ns: tuple[float, float, float]  # 定标目标
    actual_ns: tuple[float, float, float]  # 校准时回测到的单任务耗时
    lock_fraction: float = 0.0  # E5：任务里持全局锁执行的工作占比

    @property
    def host_per_relation_us(self) -> float:
        """一条关系三个任务的串行 Host 成本（微秒）。"""
        return sum(self.actual_ns) / 1000.0


def load_profiles(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def kernel_config_from(spec: dict) -> KernelConfig:
    return KernelConfig(**spec.get("kernel", {}))


def infer_shape(indices: list[int], passes: int, cfg: KernelConfig) -> tuple[int, int, int]:
    """输出 (n_tokens, n_blocks, checksum)。n_blocks 是命中的 KV block 数。"""
    shift = cfg.block_shift
    n_tokens = len(indices)
    n_blocks = 0
    acc = 0
    for _ in range(passes):
        n_blocks = 0
        acc = 0
        prev = -1
        for idx in indices:
            blk = idx >> shift
            if blk != prev:
                n_blocks += 1
                prev = blk
            acc += idx
    return n_tokens, n_blocks, acc ^ (n_blocks << 20)


def _append_capped(spans: list[tuple[int, int]], start: int, length: int, cap: int) -> None:
    while length > 0:
        take = min(cap, length)
        spans.append((start, take))
        start += take
        length -= take


def _tile_spans(indices: list[int], n_tokens: int, cfg: KernelConfig, commutative: bool) -> list[tuple[int, int]]:
    """把 [0, n_tokens) 切成若干 (起点, 长度)。"""
    cap = cfg.tile_capacity_tokens
    spans: list[tuple[int, int]] = []
    if commutative:
        for start in range(0, n_tokens, cap):
            spans.append((start, min(cap, n_tokens - start)))
        return spans
    shift = cfg.block_shift
    start = 0
    run = 0
    prev = -1
    for k in range(n_tokens):
        blk = indices[k] >> shift
        if blk != prev:
            _append_capped(spans, start, run, cap)
            start = k
            run = 0
        run += 1
        prev = blk
    _append_capped(spans, start, run, cap)
    return spans


def tiling(indices: list[int], shape: tuple, passes: int, cfg: KernelConfig, reducer: dict) -> tuple[tuple, int, int]:
    """输出 (tiles, imbalance, checksum)。tiles 每项为 (core, start, n_tokens)。

    reducer.commutative 决定非相邻的 KV block 能否打进同一个 tile。
    """
    n_tokens, n_blocks, _ = shape
    spans = _tile_spans(indices, n_tokens, cfg, bool(reducer.get("commutative", True)))
    if not spans:
        return (), 0, 0
    shift = cfg.block_shift
    nc = cfg.n_cores
    cores = [0] * len(spans)
    core_tokens = [0] * nc
    acc = 0
    for _ in range(passes):
        acc = 0
        core_tokens = [0] * nc
        for i, (start, length) in enumerate(spans):
            hits = 0
            prev = -1
            for k in range(start, start + length):
                blk = indices[k] >> shift
                if blk != prev:
                    hits += 1
                    prev = blk
            core = (i + hits) % nc
            cores[i] = core
            core_tokens[core] += length
            acc += hits * 131 + core
    tiles = tuple((cores[i], start, length) for i, (start, length) in enumerate(spans))
    imbalance = max(core_tokens) - (n_tokens // nc)
    return tiles, imbalance, acc ^ n_blocks


def mem_plan(indices: list[int], tiles: tuple, passes: int, cfg: KernelConfig) -> tuple[int, int]:
    """输出 (workspace_bytes, checksum)。每个 tile 的 q/k/v/o 四段按 align_bytes 对齐。"""
    align = cfg.align_bytes
    mask = (1 << cfg.page_shift) - 1
    stride = cfg.kv_stride_bytes
    workspace = 0
    acc = 0
    for _ in range(passes):
        workspace = 0
        acc = 0
        for core, start, length in tiles:
            seg = 0
            for k in range(start, start + length):
                seg += (indices[k] & mask) * stride
            tile_bytes = 0
            for _seg in range(SEGMENTS):
                seg = (seg + align - 1) // align * align
                tile_bytes += seg
                acc ^= tile_bytes + core
                seg = (seg * 3 + 1) % 9973
            workspace += tile_bytes
    return workspace, acc


def run_stage(payload):
    """stage 模式的一个分块：对若干关系执行同一个阶段。

    payload = (stage, items, cost, cfg)，items 每项为 (relation_id, indices_int32, 上游结果, reducer)。
    索引数组先转成 list：这一步不计入任务耗时，但计入 makespan。
    返回 ([(relation_id, 该阶段结果)], [(relation_id, stage, start_ns, end_ns)], worker_id)。
    """
    stage, items, cost, cfg = payload
    idx = TASK_CHAIN.index(stage)
    kernel = KERNELS[idx]
    out = []
    events = []
    for rid, arr, upstream, reducer in items:
        indices = arr.tolist()
        t0 = now_ns()
        res = run_task(kernel, cost.passes[idx], cost.lock_fraction, indices, cfg, upstream, reducer)
        t1 = now_ns()
        out.append((rid, res))
        events.append((rid, stage, t0, t1))
    return out, events, worker_id()


def run_chain(payload):
    """relation 模式的一个分块：对若干关系在 worker 内跑完整条依赖链。

    payload = (items, cost, cfg)，items 每项为 (relation_id, indices_int32, reducer)。
    返回 ([(relation_id, mem_plan_checksum, ready_ns)], events, worker_id)，ready_ns 是 mem_plan 的结束时刻。
    """
    items, cost, cfg = payload
    out = []
    events = []
    for rid, arr, reducer in items:
        indices = arr.tolist()
        t0 = now_ns()
        shape = run_task(KERNEL_INFER_SHAPE, cost.passes[0], cost.lock_fraction, indices, cfg, None, reducer)
        t1 = now_ns()
        events.append((rid, "infer_shape", t0, t1))
        t0 = now_ns()
        tiles = run_task(KERNEL_TILING, cost.passes[1], cost.lock_fraction, indices, cfg, shape, reducer)
        t1 = now_ns()
        events.append((rid, "tiling", t0, t1))
        t0 = now_ns()
        _workspace, checksum = run_task(KERNEL_MEM_PLAN, cost.passes[2], cost.lock_fraction, indices, cfg, tiles, reducer)
        t1 = now_ns()
        events.append((rid, "mem_plan", t0, t1))
        out.append((rid, checksum, t1))
    return out, events, worker_id()


# E5 用：模拟 Host 任务里必须持全局锁的那部分工作（比如内存分配器、下发队列的锁）。
# 执行器池的 initializer 把锁放进 GLOBAL_LOCK：进程池下是 multiprocessing.Lock，线程池下是 threading.Lock。
GLOBAL_LOCK = None


def set_global_lock(lock) -> None:
    global GLOBAL_LOCK
    GLOBAL_LOCK = lock


def KERNEL_INFER_SHAPE(indices, passes, cfg, upstream, reducer):
    return infer_shape(indices, passes, cfg)


def KERNEL_TILING(indices, passes, cfg, upstream, reducer):
    return tiling(indices, upstream, passes, cfg, reducer)


def KERNEL_MEM_PLAN(indices, passes, cfg, upstream, reducer):
    return mem_plan(indices, upstream[0], passes, cfg)  # 上游是 tiling 的 (tiles, imbalance, checksum)


KERNELS = (KERNEL_INFER_SHAPE, KERNEL_TILING, KERNEL_MEM_PLAN)


def run_task(kernel, passes: int, lock_fraction: float, indices, cfg, upstream, reducer):
    """跑一个任务。lock_fraction > 0 时，这部分遍数在全局锁内执行。

    先跑不持锁的遍数，再一次性持锁跑完剩下的遍数。任务结果与遍数无关，所以最后一遍的结果就是结果。
    lock_fraction = 0 时和直接调用任务体完全一样，没有额外开销。
    """
    locked = int(round(passes * lock_fraction))
    res = None
    if passes - locked > 0:
        res = kernel(indices, passes - locked, cfg, upstream, reducer)
    if locked > 0:
        lock = GLOBAL_LOCK
        if lock is None:
            res = kernel(indices, locked, cfg, upstream, reducer)
        else:
            with lock:
                res = kernel(indices, locked, cfg, upstream, reducer)
    return res


def _time_ns(fn, trials: int) -> float:
    samples = []
    for _ in range(trials):
        t0 = now_ns()
        fn()
        samples.append(now_ns() - t0)
    return float(median(samples))


def _run_stage_task(stage: str, indices, shape, tiles, passes: int, cfg: KernelConfig):
    if stage == "infer_shape":
        return infer_shape(indices, passes, cfg)
    if stage == "tiling":
        return tiling(indices, shape, passes, cfg, _COMMUTATIVE)
    return mem_plan(indices, tiles, passes, cfg)


def _reference_input(topk: int, cfg: KernelConfig, seed: int):
    """校准用的参考关系：固定 seed，和实验用的描述符无关。"""
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.permutation(8192)[:topk]).astype(np.int64).tolist()
    shape = infer_shape(indices, 1, cfg)
    tiles, _, _ = tiling(indices, shape, 1, cfg, _COMMUTATIVE)
    return indices, shape, tiles


def measure_one_pass(topk: int = 2048, cfg: KernelConfig | None = None, seed: int = 2024, trials: int = 5) -> dict[str, float]:
    """在 worker 内运行：测三个任务各跑一遍的耗时（纳秒）。"""
    cfg = cfg or KernelConfig()
    indices, shape, tiles = _reference_input(topk, cfg, seed)
    return {stage: _time_ns(lambda: _run_stage_task(stage, indices, shape, tiles, 1, cfg), trials) for stage in TASK_CHAIN}


def measure_actual(
    passes_by_profile: dict[str, dict[str, int]],
    topk: int = 2048,
    cfg: KernelConfig | None = None,
    seed: int = 2024,
    trials: int = 3,
) -> dict[str, dict[str, float]]:
    """在 worker 内运行：按给定的 passes 回测每个任务的实际耗时（纳秒）。"""
    cfg = cfg or KernelConfig()
    indices, shape, tiles = _reference_input(topk, cfg, seed)
    return {
        profile: {
            stage: _time_ns(lambda: _run_stage_task(stage, indices, shape, tiles, passes[stage], cfg), trials)
            for stage in TASK_CHAIN
        }
        for profile, passes in passes_by_profile.items()
    }
