#!/usr/bin/env python3
import json
import os
import sys
import time

import acl
import gc


def main():
    gc.disable()
    idx = int(sys.argv[1])
    q_count = int(sys.argv[2])
    N = int(sys.argv[3])
    workdir = sys.argv[4]
    ready_file = os.path.join(workdir, f"ready_{idx}")
    start_file = os.path.join(workdir, "start_at")
    result_file = os.path.join(workdir, f"result_{idx}.json")

    acl.init()
    acl.rt.set_device(0)
    from ge.ge_global import GeApi
    from ge.es import GraphBuilder
    from ge.es import nn as es_nn
    from ge.graph import Tensor, DataType, Format, Placement
    from ge.session import Session

    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    b = GraphBuilder(f"heaviside_hw{idx}")
    x = b.create_input(0, name="input", data_type=DataType.DT_FLOAT, shape=[-1])
    y = b.create_input(1, name="values", data_type=DataType.DT_FLOAT, shape=[-1])
    z = es_nn.Heaviside(x, y)
    graph = b.build_and_reset([z])
    s = Session({"ge.exec.deviceId": "0"})
    s.add_graph(0, graph)

    def make_inputs():
        return [
            Tensor(data=[0.0] * N, data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND, shape=[N], placement=Placement.PLACEMENT_HOST),
            Tensor(data=[0.5] * N, data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND, shape=[N], placement=Placement.PLACEMENT_HOST),
        ]

    # Warm up model load / lazy init outside measured host intervals.
    s.run_graph(0, make_inputs())
    s.run_graph(0, make_inputs())
    # Prepare all host tensors before the barrier so measured host intervals
    # contain only GE run_graph host work.
    pending = [make_inputs() for _ in range(q_count)]
    with open(ready_file, "w") as f:
        f.write(str(os.getpid()))

    while not os.path.exists(start_file):
        time.sleep(0.001)
    while True:
        try:
            with open(start_file) as f:
                txt = f.read().strip()
            if txt:
                start_at = float(txt)
                break
        except (FileNotFoundError, ValueError):
            pass
        time.sleep(0.0005)
    while True:
        now = time.perf_counter()
        if now >= start_at:
            break
        if start_at - now > 0.020:
            time.sleep(0.001)

    calls = []
    for q, (tx, ty) in enumerate(pending):
        a = time.perf_counter()
        outs = s.run_graph(0, [tx, ty])
        b_ = time.perf_counter()
        calls.append({"q": q, "start": a, "end": b_, "ms": (b_ - a) * 1000.0})
        _ = outs
    with open(result_file, "w") as f:
        json.dump({"idx": idx, "pid": os.getpid(), "calls": calls}, f)
    os._exit(0)


if __name__ == "__main__":
    main()
