#!/usr/bin/env python3
import os
import sys
import time

import acl


def main():
    Q = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    acl.init()
    acl.rt.set_device(0)
    from ge.ge_global import GeApi
    from ge.es import GraphBuilder
    from ge.es import nn as es_nn
    from ge.graph import Tensor, DataType, Format, Placement
    from ge.session import Session

    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    b = GraphBuilder("heaviside_serial")
    x = b.create_input(0, name="input", data_type=DataType.DT_FLOAT, shape=[-1])
    y = b.create_input(1, name="values", data_type=DataType.DT_FLOAT, shape=[-1])
    z = es_nn.Heaviside(x, y)
    graph = b.build_and_reset([z])
    s = Session({"ge.exec.deviceId": "0"})
    s.add_graph(0, graph)
    global_idx = 0
    for rep in range(reps):
        run_ms = []
        ok_all = True
        t0 = time.perf_counter()
        for q in range(Q):
            tx = Tensor(data=[0.0] * N, data_type=DataType.DT_FLOAT,
                        format=Format.FORMAT_ND, shape=[N], placement=Placement.PLACEMENT_HOST)
            ty = Tensor(data=[0.5] * N, data_type=DataType.DT_FLOAT,
                        format=Format.FORMAT_ND, shape=[N], placement=Placement.PLACEMENT_HOST)
            a = time.perf_counter()
            outs = s.run_graph(0, [tx, ty])
            b_ = time.perf_counter()
            ms_ = (b_ - a) * 1000.0
            run_ms.append(ms_)
            d = outs[0].data
            ok = abs(float(d[0]) - 0.5) < 1e-6 and abs(float(d[-1]) - 0.5) < 1e-6
            ok_all = ok_all and ok
            print(f"RUN {global_idx} N={N} ms={ms_:.3f} q={q} rep={rep} ok={ok}", flush=True)
            global_idx += 1
        total_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"SUMMARY rep={rep} Q={Q} N={N} total_ms={total_ms:.3f} per_run_ms={','.join(f'{v:.3f}' for v in run_ms)} ok={ok_all}",
            flush=True,
        )
    ff = os.environ.get("FLUSH_SLEEP")
    if ff:
        time.sleep(float(ff))
    os._exit(0)


if __name__ == "__main__":
    main()
