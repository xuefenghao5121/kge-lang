import os, sys, time
import acl

def main():
    Q = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    acl.init(); acl.rt.set_device(0)
    from ge.ge_global import GeApi
    from ge.es import GraphBuilder
    from ge.es import nn as es_nn
    from ge.graph import Tensor, DataType, Format, Placement
    from ge.session import Session
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    b = GraphBuilder(f"heaviside_rel_Q{Q}")
    outs_nodes = []
    for i in range(Q):
        x = b.create_input(2*i, name=f"input_{i}", data_type=DataType.DT_FLOAT, shape=[-1])
        y = b.create_input(2*i+1, name=f"values_{i}", data_type=DataType.DT_FLOAT, shape=[-1])
        z = es_nn.Heaviside(x, y)
        outs_nodes.append(z)
    graph = b.build_and_reset(outs_nodes)
    print("graph built", graph.name, "Q", Q, flush=True)
    s = Session({"ge.exec.deviceId": "0"}); s.add_graph(0, graph)
    for r in range(reps):
        tensors = []
        for i in range(Q):
            tensors.append(Tensor(data=[0.0]*N, data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND, shape=[N], placement=Placement.PLACEMENT_HOST))
            tensors.append(Tensor(data=[0.5]*N, data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND, shape=[N], placement=Placement.PLACEMENT_HOST))
        t0 = time.perf_counter(); outs = s.run_graph(0, tensors); t1 = time.perf_counter()
        ok = all(abs(float(o.data[0]) - 0.5) < 1e-6 and abs(float(o.data[-1]) - 0.5) < 1e-6 for o in outs)
        print(f"RUN {r} Q={Q} N={N} ms={(t1-t0)*1000:.3f} nout={len(outs)} ok={ok}", flush=True)
    ff = os.environ.get("FLUSH_SLEEP")
    if ff: time.sleep(float(ff))
    os._exit(0)

if __name__ == "__main__":
    main()
