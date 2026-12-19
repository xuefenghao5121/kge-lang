import os, sys, time
import acl

def main():
    acl.init(); acl.rt.set_device(0)
    from ge.ge_global import GeApi
    from ge.es import GraphBuilder
    from ge.es import nn as es_nn
    from ge.graph import Tensor, DataType, Format, Placement
    from ge.session import Session
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    b = GraphBuilder("heaviside_dyn")
    x = b.create_input(0, name="input", data_type=DataType.DT_FLOAT, shape=[-1])
    y = b.create_input(1, name="values", data_type=DataType.DT_FLOAT, shape=[-1])
    z = es_nn.Heaviside(x, y)
    graph = b.build_and_reset([z])
    s = Session({"ge.exec.deviceId": "0"}); s.add_graph(0, graph)
    shapes = [int(v) for v in sys.argv[1:]] or [4096, 4096, 8192]
    for i, N in enumerate(shapes):
        tx = Tensor(data=[0.0]*N, data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND, shape=[N], placement=Placement.PLACEMENT_HOST)
        ty = Tensor(data=[0.5]*N, data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND, shape=[N], placement=Placement.PLACEMENT_HOST)
        t0 = time.perf_counter(); outs = s.run_graph(0, [tx, ty]); t1 = time.perf_counter()
        d = outs[0].data
        print(f"RUN {i} N={N} ms={(t1-t0)*1000:.3f} out_shape={outs[0].shape} first={d[:1]} last={d[-1:]}", flush=True)
    ff = os.environ.get("FLUSH_SLEEP")
    if ff: time.sleep(float(ff))
    os._exit(0)

if __name__ == "__main__":
    main()
