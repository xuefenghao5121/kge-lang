#!/usr/bin/env python3
"""GE backend adapter for constrained-beam lm_head BackendPlan."""
import argparse, json, os, time
import numpy as np, torch, torch_npu, acl
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn
from ge.graph import Tensor, DataType, Format, Placement
from ge.session import Session
from ge_host_tensor import host_tensor_fast
from kge_ge_lowering import lower_beam_plan


def load_bf16_f32(path, shape):
    a = np.fromfile(path, dtype=np.uint16).reshape(shape)
    return torch.from_numpy(a.astype(np.int16)).view(torch.bfloat16).float().numpy()


def host_tensor(arr, dtype=np.float32):
    return host_tensor_fast(arr, dtype)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload-dir", required=True)
    ap.add_argument("--backend-plan", default="")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.workload_dir, "meta.json")))
    Q, H, V, S = int(meta["Q"]), int(meta["H"]), int(meta["V"]), int(meta["S"])
    hidden = load_bf16_f32(os.path.join(args.workload_dir, "hidden.bin"), (Q, H))
    weight = load_bf16_f32(os.path.join(args.workload_dir, "weight.bin"), (H, V))
    ref = load_bf16_f32(os.path.join(args.workload_dir, "ref.bin"), (S, V))
    plan = json.load(open(args.backend_plan)) if args.backend_plan else {}
    if plan and int(plan.get("progressive_plan_verified", 0)) != 1:
        raise RuntimeError("Beam backend plan missing verified progressive ScenarioPlan")
    lowering = lower_beam_plan(plan if plan else None, Q, H, V)
    plan_driven = lowering["plan_driven"]
    acl.init(); acl.rt.set_device(0)
    GeApi.ge_initialize({"ge.exec.deviceId": "0"})
    b = GraphBuilder("kge_beam_ge_backend")
    in_t = []
    for idx, spec in enumerate(lowering["graph_inputs"]):
        in_t.append(b.create_input(idx, name=spec["name"], data_type=DataType.DT_FLOAT,
                                   shape=list(spec["shape"])))
    gm = lowering["grouped_matmul"]
    y = es_nn.MatMulV2(in_t[0], in_t[1])
    graph = b.build_and_reset([y])
    sess = Session({"ge.exec.deviceId": "0"})
    assert sess.add_graph(0, graph) == 0
    t0 = time.perf_counter(); dh = host_tensor(hidden); dw = host_tensor(weight)
    load_ms = (time.perf_counter() - t0) * 1e3
    stream = torch.npu.Stream(); out = sess.run_graph_with_stream_async(0, stream.npu_stream, [dh, dw]); stream.synchronize()
    hs, ss, es = [], [], []
    for _ in range(args.iters):
        s0 = time.perf_counter(); out = sess.run_graph_with_stream_async(0, stream.npu_stream, [dh, dw]); s1 = time.perf_counter(); stream.synchronize(); s2 = time.perf_counter()
        hs.append((s1-s0)*1e3); ss.append((s2-s1)*1e3); es.append((s2-s0)*1e3)
    ov = out[0]
    if hasattr(ov, "to_host"):
        try: ov = ov.to_host()
        except Exception: pass
    got = np.asarray(ov.data if hasattr(ov, "data") else ov, dtype=np.float32).reshape(Q, V)
    err = np.abs(got[:S] - ref); maxerr = float(err.max()); bad = int((err > 0.05).sum())
    res = {"backend": "ge", "backend_capability": "fp32_matmulv2", "plan_fingerprint": plan.get("plan_fingerprint"),
           "commands": len(plan.get("commands", [])), "plan_driven": int(plan_driven), "branches": Q, "load_ms": load_ms,
           "lowering_version": lowering["version"],
           "progressive_plan_verified": int(plan.get("progressive_plan_verified", 0)),
           "progressive_plan_fingerprint": plan.get("progressive_plan_fingerprint"), "lowering_single_graph": lowering["single_graph"],
           "lowering_shared_weight_input": lowering["reuse"]["shared_weight_input"],
           "lowering_branches_bound": lowering["reuse"]["branch_commands_bound"],
           "host_submit_ms_median": float(np.median(hs)), "sync_wait_ms_median": float(np.median(ss)),
           "e2e_ms_median": float(np.median(es)), "validation_total": S*V, "validation_ok": S*V-bad,
           "max_abs_err": maxerr, "bad": bad, "valid": int(bad == 0)}
    if args.out_json: json.dump(res, open(args.out_json, "w"), indent=2)
    print(json.dumps(res, indent=2)); GeApi.ge_finalize()


if __name__ == "__main__":
    main()
