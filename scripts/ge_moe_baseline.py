import json, os, time, numpy as np, torch, torch_npu, acl
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn, math as es_math
from ge.graph import Tensor, DataType, Format, Placement
from ge.session import Session

D = os.environ.get("MOE_WORKLOAD", "/mnt/workspace/models/qwen_moe_workload")
E, K, NE = 4, 1536, 2240

def bf16_to_f32(u16):
    return torch.from_numpy(u16.astype(np.int16)).view(torch.bfloat16).float().numpy()

def host_tensor(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    t = Tensor(data=a.reshape(-1).tolist(), data_type=DataType.DT_FLOAT, format=Format.FORMAT_ND,
               shape=list(a.shape), placement=Placement.PLACEMENT_HOST)
    return t.to_device()

def main():
    acl.init(); acl.rt.set_device(0)
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    route = np.fromfile(os.path.join(D, "route.bin"), dtype=np.int32)
    inp = bf16_to_f32(np.fromfile(os.path.join(D, "input.bin"), dtype=np.uint16).reshape(-1, K))
    b = GraphBuilder("moe_ge")
    xs, wgs, wus, wds, outs, refs = [], [], [], [], [], []
    for e in range(E):
        idx = np.where(route == e)[0]
        x = inp[idx]
        ed = os.path.join(D, f"expert_{e}")
        wg = bf16_to_f32(np.fromfile(os.path.join(ed, "gate.bin"), dtype=np.uint16).reshape(K, NE))
        wu = bf16_to_f32(np.fromfile(os.path.join(ed, "up.bin"), dtype=np.uint16).reshape(K, NE))
        wd = bf16_to_f32(np.fromfile(os.path.join(ed, "down.bin"), dtype=np.uint16).reshape(NE, K))
        ref = bf16_to_f32(np.fromfile(os.path.join(ed, "ref.bin"), dtype=np.uint16).reshape(-1, K))
        refs.append(ref)
        tx = b.create_input(e * 4 + 0, name=f"x{e}", data_type=DataType.DT_FLOAT, shape=[len(idx), K])
        twg = b.create_input(e * 4 + 1, name=f"wg{e}", data_type=DataType.DT_FLOAT, shape=[K, NE])
        twu = b.create_input(e * 4 + 2, name=f"wu{e}", data_type=DataType.DT_FLOAT, shape=[K, NE])
        twd = b.create_input(e * 4 + 3, name=f"wd{e}", data_type=DataType.DT_FLOAT, shape=[NE, K])
        g = es_nn.MatMulV2(tx, twg)
        u = es_nn.MatMulV2(tx, twu)
        s = es_nn.Swish(g)
        act = es_math.Mul(s, u)
        y = es_nn.MatMulV2(act, twd)
        outs.append(y)
        xs.append((tx, len(idx)))
        wgs.append(wg); wus.append(wu); wds.append(wd)
    graph = b.build_and_reset(outs)
    s = Session({"ge.exec.deviceId": "0"})
    s.add_graph(0, graph)
    t_load = time.perf_counter()
    dev_inputs = []
    for e in range(E):
        dev_inputs.append(host_tensor(inp[np.where(route == e)[0]]))
        dev_inputs.append(host_tensor(wgs[e]))
        dev_inputs.append(host_tensor(wus[e]))
        dev_inputs.append(host_tensor(wds[e]))
    load_ms = (time.perf_counter() - t_load) * 1e3
    # warmup
    st = torch.npu.Stream()
    # Warmup async path
    try:
        out = s.run_graph_with_stream_async(0, st.npu_stream, dev_inputs)
        st.synchronize()
    except Exception as e:
        print("async warmup fail", e)
    times = []; host_times = []; sync_times = []
    ok = True; max_err = 0.0
    for i in range(5):
        t0 = time.perf_counter()
        out = s.run_graph_with_stream_async(0, st.npu_stream, dev_inputs)
        t1 = time.perf_counter()
        st.synchronize()
        t2 = time.perf_counter()
        host_times.append((t1 - t0) * 1e3)
        sync_times.append((t2 - t1) * 1e3)
        times.append((t2 - t0) * 1e3)
        for e in range(E):
            ov = out[e]
            if hasattr(ov, "to_host"):
                try: ov = ov.to_host()
                except Exception: pass
            arr = np.asarray(ov.data if hasattr(ov, "data") else ov, dtype=np.float32)
            if arr.ndim == 1 and arr.size == refs[e].size:
                arr = arr.reshape(refs[e].shape)
            err = np.abs(arr - refs[e]).max()
            max_err = max(max_err, float(err))
            if err > 5e-2:
                ok = False
    hs = sorted(host_times); ss = sorted(sync_times); ts = sorted(times)
    print(json.dumps({"mode": "ge_graph_baseline_async_host_isolated", "E": E, "tokens": int(route.size),
                      "relations": 111,
                      "load_ms": load_ms,
                      "host_submit_ms_median": hs[2], "host_submit_ms_all": host_times,
                      "sync_wait_ms_median": ss[2],
                      "e2e_ms_median": ts[2],
                      "max_abs_err": max_err, "ok": ok}, indent=2))

if __name__ == "__main__":
    main()
