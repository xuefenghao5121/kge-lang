#!/usr/bin/env python3
"""GE ES GraphBuilder adapter for EvoformerSmallStack (single/multi-protein batch+mask)."""
import argparse, json, pickle, sys, time, types
import numpy as np, torch, torch_npu, acl  # noqa: F401
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn, math as es_math
from ge.graph import DataType
from ge.session import Session
from ge_host_tensor import host_tensor_fast
import openfold_npz_artifacts as npz_artifacts


def _nonneg_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}")
    return parsed


def _positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def _out_npz_dir(value):
    if value == "":
        return ""
    lowered = str(value).lower()
    if lowered.endswith(".npz"):
        raise argparse.ArgumentTypeError(
            "--out-npz is an output DIRECTORY for per-instance .npz files "
            "(it must not end with .npz)"
        )
    return str(value)


def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m=types.ModuleType('attn_core_inplace_cuda');m.forward=1;m.backward=2;sys.modules['attn_core_inplace_cuda']=m
def fixture_base(fx,N,cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32);mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    return np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz].astype(np.float32)

def build_graph(B,N,C,Ch):
    b=GraphBuilder('of_evo_small_ge');specs=[];idx=[0]
    def add(name,shape):
        specs.append((name,list(shape)))
        t=b.create_input(idx[0],name=name,data_type=DataType.DT_FLOAT,shape=list(shape));idx[0]+=1;return t
    z=add('z',[B,N,N,C]); mb=add('mask_bias',[B*N,N,N])
    l0g=add('ln0_g',[C]);l0b=add('ln0_b',[C]);l1g=add('ln1_g',[C]);l1b=add('ln1_b',[C])
    qw=add('q_w',[C,C]);kw=add('k_w',[C,C]);vw=add('v_w',[C,C]);qz=add('qz',[C])
    ow=add('o_w',[C,C]);ob=add('o_b',[C])
    f1w=add('fc1_w',[C,Ch]);f1b=add('fc1_b',[Ch]);f2w=add('fc2_w',[Ch,C]);f2b=add('fc2_b',[C])
    def lin(x,W,Bb,in_d,out_d):
        xf=es_math.Reshape(x,[B*N*N,in_d]);y=es_nn.MatMulV2(xf,W,Bb);return es_math.Reshape(y,[B,N,N,out_d])
    x=es_nn.LayerNorm(z,l0g,l0b,begin_norm_axis=3,begin_params_axis=3,epsilon=1e-5).y
    q=lin(x,qw,qz,C,C);k=lin(x,kw,qz,C,C);v=lin(x,vw,qz,C,C)
    qf=es_math.Reshape(q,[B*N,N,C]);kf=es_math.Reshape(k,[B*N,N,C]);vf=es_math.Reshape(v,[B*N,N,C])
    kt=es_math.Permute(kf,order=[0,2,1])
    sc=es_nn.BatchMatMulV2(qf,kt)
    sc=es_math.Add(sc,mb)
    pr=es_nn.SoftmaxV2(sc,axes=[-1])
    ctxf=es_nn.BatchMatMulV2(pr,vf)
    ctx=es_math.Reshape(ctxf,[B,N,N,C])
    a=lin(ctx,ow,ob,C,C)
    p1=es_math.Add(z,a)
    ln1=es_nn.LayerNorm(p1,l1g,l1b,begin_norm_axis=3,begin_params_axis=3,epsilon=1e-5).y
    h=lin(ln1,f1w,f1b,C,Ch); hr=es_nn.Relu(h); p5=lin(hr,f2w,f2b,Ch,C)
    out=es_math.Add(p1,p5)
    graph=b.build_and_reset([out]);return graph,specs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--openfold-source', default='')
    ap.add_argument('--fixture', required=True)
    ap.add_argument('--lengths', default='59,59,48,48,32,32')
    ap.add_argument('--iters', type=_positive_int, default=2)
    ap.add_argument('--warmup', type=_nonneg_int, default=0)
    ap.add_argument('--out-json', default='')
    ap.add_argument(
        '--out-npz', type=_out_npz_dir, default='',
        help='Output DIRECTORY for per-instance .npz artifacts and index.json '
             '(must not end with .npz)',
    )
    ap.add_argument('--manual-strategy', default=None,
                    choices=['individual', 'grouped_by_length', 'padded_batch'])
    a = ap.parse_args()
    if a.openfold_source:
        sys.path.insert(0, a.openfold_source)
    stub()
    from openfold.model.primitives import LayerNorm, Linear

    class SmallStack(torch.nn.Module):
        def __init__(self, C, Ch):
            super().__init__()
            self.ln0 = LayerNorm(C)
            self.ln1 = LayerNorm(C)
            self.q = Linear(C, C, bias=False)
            self.k = Linear(C, C, bias=False)
            self.v = Linear(C, C, bias=False)
            self.o = Linear(C, C, bias=True)
            self.fc1 = Linear(C, Ch, bias=True)
            self.fc2 = Linear(Ch, C, bias=True)

        def forward(self, z, mask=None):
            B, N, _, C = z.shape
            x = self.ln0(z)
            q = self.q(x).reshape(B * N, N, C)
            k = self.k(x).reshape(B * N, N, C)
            v = self.v(x).reshape(B * N, N, C)
            sc = torch.matmul(q / (C ** 0.5), k.transpose(-1, -2))
            if mask is not None:
                sc = sc + (1e9 * (mask - 1.0)).reshape(B * N, 1, N)
            pr = torch.softmax(sc, dim=-1)
            ctx = torch.matmul(pr, v).reshape(B, N, N, C)
            p1 = z + self.o(ctx)
            return p1 + self.fc2(torch.relu(self.fc1(self.ln1(p1))))

    fx = pickle.load(open(a.fixture, 'rb'))
    Nf = int(fx['aatype'].shape[0])
    C, Ch = 16, 8
    base = fixture_base(fx, Nf, C)
    lengths = [int(x) for x in a.lengths.split(',') if int(x) > 0]
    maxlen = max(lengths)
    strategies = [a.manual_strategy] if a.manual_strategy else [
        'individual', 'grouped_by_length', 'padded_batch'
    ]
    torch.manual_seed(0)
    model = SmallStack(C, Ch).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.02)
    zs = []
    refs = []
    with torch.no_grad():
        for L in lengths:
            z = np.ascontiguousarray(base[:L, :L, :])
            zs.append(z)
            refs.append(model(torch.from_numpy(z).unsqueeze(0), torch.ones(1, L, L)).float().numpy().reshape(L, L, C))
    sd = model.state_dict()

    def f32(t):
        return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)

    def T(n):
        return f32(sd[n]).T

    params = {
        'ln0_g': f32(sd['ln0.weight']), 'ln0_b': f32(sd['ln0.bias']),
        'ln1_g': f32(sd['ln1.weight']), 'ln1_b': f32(sd['ln1.bias']),
        'q_w': T('q.weight') / np.sqrt(C), 'k_w': T('k.weight'), 'v_w': T('v.weight'),
        'qz': np.zeros(C, dtype=np.float32),
        'o_w': T('o.weight'), 'o_b': f32(sd['o.bias']),
        'fc1_w': T('fc1.weight'), 'fc1_b': f32(sd['fc1.bias']),
        'fc2_w': T('fc2.weight'), 'fc2_b': f32(sd['fc2.bias']),
    }
    acl.init()
    acl.rt.set_device(0)
    GeApi.ge_initialize({'ge.exec.deviceId': '0'})

    def run_group(L, ids, strat):
        B = len(ids)
        tgc0 = time.perf_counter()
        graph, specs = build_graph(B, L, C, Ch)
        graph_construct_ms = (time.perf_counter() - tgc0) * 1e3
        ge_nodes = sum(
            1 for n in graph.get_all_nodes()
            if getattr(n, 'type', type(n).__name__) not in ('Data', 'Const', 'NetOutput')
        )
        tg0 = time.perf_counter()
        sess = Session({'ge.exec.deviceId': '0'})
        assert sess.add_graph(0, graph) == 0
        graph_build_ms = (time.perf_counter() - tg0) * 1e3
        N = L
        if strat == 'padded_batch':
            zb = np.zeros((B, N, N, C), dtype=np.float32)
            m = np.zeros((B, N, N), dtype=np.float32)
            for j, i in enumerate(ids):
                Li = lengths[i]
                zb[j, :Li, :Li, :] = zs[i]
                m[j, :Li, :Li] = 1.0
        else:
            zb = np.stack([zs[i] for i in ids], axis=0).astype(np.float32)
            m = np.ones((B, N, N), dtype=np.float32)
        mb = np.repeat((1e9 * (m - 1.0)).reshape(B * N, 1, N), N, axis=1).astype(np.float32)
        dev = []
        for name, sh in specs:
            arr = zb if name == 'z' else (mb if name == 'mask_bias' else params[name])
            dev.append(host_tensor_fast(arr))
        st = torch.npu.Stream()
        tc0 = time.perf_counter()
        out = sess.run_graph_with_stream_async(0, st.npu_stream, dev)
        st.synchronize()
        cold_ms = (time.perf_counter() - tc0) * 1e3
        for _ in range(a.warmup):
            out = sess.run_graph_with_stream_async(0, st.npu_stream, dev)
            st.synchronize()
        ts = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            out = sess.run_graph_with_stream_async(0, st.npu_stream, dev)
            st.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ov = out[0]
        if hasattr(ov, 'to_host'):
            try:
                ov = ov.to_host()
            except Exception:
                pass
        arr = np.asarray(ov.data if hasattr(ov, 'data') else ov, dtype=np.float32).reshape(B, N, N, C)
        ts.sort()
        med = ts[len(ts) // 2] if len(ts) % 2 else 0.5 * (ts[len(ts) // 2 - 1] + ts[len(ts) // 2])
        return (arr, float(med), float(ts[0]), float(cold_ms),
                float(graph_build_ms), int(ge_nodes),
                float(graph_construct_ms))

    def legacy_groups(strat):
        if strat == 'individual':
            return [(L, [i]) for i, L in enumerate(lengths)]
        if strat == 'grouped_by_length':
            d = {}
            for i, L in enumerate(lengths):
                d.setdefault(L, []).append(i)
            return [(L, ids) for L, ids in sorted(d.items())]
        return [(maxlen, list(range(len(lengths))))]

    results = {}
    artifact_entries = []
    for strat in strategies:
        groups = legacy_groups(strat)
        total = 0.0
        mint = 0.0
        coldt = 0.0
        grapht = 0.0
        constructt = 0.0
        maxerr = 0.0
        details = []
        for gidx, (L, ids) in enumerate(groups):
            arr, ms, mn, cd, gb, gn, gcm = run_group(L, ids, strat)
            total += ms
            mint += mn
            coldt += cd
            grapht += gb
            constructt += gcm
            group_maxerr = 0.0
            for j, i in enumerate(ids):
                Li = lengths[i]
                outv = arr[j, :Li, :Li, :]
                err = float(np.abs(outv - refs[i]).max())
                group_maxerr = max(group_maxerr, err)
                if a.out_npz:
                    artifact_entries.append(npz_artifacts.save_instance_npz(
                        a.out_npz, strat, gidx, gidx, j, i + 1, Li,
                        outv, refs[i], validation_ok=int(err <= 0.05),
                        max_abs_err=err,
                    ))
            maxerr = max(maxerr, group_maxerr)
            details.append({
                'group_id': gidx,
                'batch_id': gidx,
                'strategy': strat,
                'N': L,
                'B': len(ids),
                'instance_ids': [i + 1 for i in ids],
                'lengths': [lengths[i] for i in ids],
                'lowering_ms': None,
                'graph_construct_ms': round(gcm, 4),
                'graph_build_ms': round(gb, 4),
                'input_h2d_ms': None,
                'cold_ms': round(cd, 4),
                'steady_median_ms': round(ms, 4),
                'steady_min_ms': round(mn, 4),
                'host_submit_ms_median': None,
                'sync_wait_ms_median': None,
                'd2h_ms': None,
                'validation_ms': None,
                'max_abs_err': group_maxerr,
                'validation_ok': int(group_maxerr <= 0.05),
                'ge_nodes': gn,
            })
        results[strat] = {
            'groups': len(groups),
            'e2e_ms_sum': round(total, 4),
            'steady_median_ms_sum': round(total, 4),
            'steady_min_ms_sum': round(mint, 4),
            'cold_ms_sum': round(coldt, 4),
            'graph_build_ms_sum': round(grapht, 4),
            'max_abs_err': maxerr,
            'validation_ok': int(maxerr <= 0.05),
            'host_submit_ms_median_sum': None,
            'sync_wait_ms_median_sum': None,
            'lowering_ms_sum': None,
            'graph_construct_ms_sum': round(constructt, 4),
            'input_h2d_ms_sum': None,
            'd2h_ms_sum': None,
            'validation_ms_sum': None,
            'group_details': details,
        }
    if a.out_npz:
        npz_artifacts.write_index(a.out_npz, artifact_entries)
    res = {
        'library': 'openfold/alphafold fixture',
        'backend': 'ge',
        'path': 'ge_direct_baseline',
        'module': 'EvoformerSmallStack',
        'module_key': 'evoformer_small',
        'precision': 'fp32',
        'residue_lengths': lengths,
        'module_params': {'c_z': C, 'c_hidden': Ch},
        'mode': 'manual_strategy' if a.manual_strategy else 'direct',
        'kge_bound': 0,
        'manual_baseline': 1,
        'progressive_plan_verified': 0,
        'manual_strategy': a.manual_strategy,
        'auto_selected_strategy': None,
        'planner': None,
        'plan': None,
        'lowering': None,
        'C': C,
        'Ch': Ch,
        'results': results,
        'plan_plus_steady_ms': None,
        'validation_ok': int(all(v['validation_ok'] for v in results.values())),
        'timing_scope': 'input/weight prep, graph build, H2D, D2H and validation are outside steady; steady = run_graph_with_stream_async + synchronize',
    }
    if a.out_json:
        json.dump(res, open(a.out_json, 'w'), indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    GeApi.ge_finalize()
    sys.exit(0 if res['validation_ok'] else 1)


if __name__ == '__main__':
    main()
