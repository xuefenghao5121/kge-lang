#!/usr/bin/env python3
"""Slice 4: OpenFold TriangleAttention GE ES graph adapter (GE baseline + KGE+GE strategies)."""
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
        m=types.ModuleType('attn_core_inplace_cuda'); m.forward=1; m.backward=2; sys.modules['attn_core_inplace_cuda']=m

def fixture_base(fx,N,cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32)
    mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    return np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),
                           np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz].astype(np.float32)

def build_graph(B,N,C,H,D):
    b=GraphBuilder('of_attn_ge'); specs=[]; idx=[0]
    def add(name,shape):
        specs.append((name,list(shape)))
        t=b.create_input(idx[0],name=name,data_type=DataType.DT_FLOAT,shape=list(shape)); idx[0]+=1; return t
    z=add('z',[B,N,N,C])
    mb=add('mask_bias',[B,N,1,1,N])
    ln_g=add('ln_g',[C]); ln_b=add('ln_b',[C])
    tri_w=add('tri_w',[C,H]); tri_z=add('tri_z',[H])
    q_w=add('q_w',[C,H*D]); k_w=add('k_w',[C,H*D]); v_w=add('v_w',[C,H*D]); v_z=add('v_z',[H*D])
    g_w=add('g_w',[C,H*D]); g_b=add('g_b',[H*D])
    o_w=add('o_w',[H*D,C]); o_b=add('o_b',[C])
    def lin(x,W,Bb,in_d,out_d):
        xf=es_math.Reshape(x,[B*N*N,in_d])
        y=es_nn.MatMulV2(xf,W,Bb)
        return es_math.Reshape(y,[B,N,N,out_d])
    xn=es_nn.LayerNorm(z,ln_g,ln_b,begin_norm_axis=3,begin_params_axis=3,epsilon=1e-5).y
    tri=lin(xn,tri_w,tri_z,C,H)
    tri_b=es_math.Permute(tri,order=[0,3,1,2])            # [B,H,N,N]
    tri_b=es_math.Reshape(tri_b,[B,1,H,N,N])               # [B,1,H,N,N]
    q=lin(xn,q_w,v_z,C,H*D); k=lin(xn,k_w,v_z,C,H*D); v=lin(xn,v_w,v_z,C,H*D)
    qh=es_math.Reshape(q,[B,N,N,H,D]); kh=es_math.Reshape(k,[B,N,N,H,D]); vh=es_math.Reshape(v,[B,N,N,H,D])
    qt=es_math.Permute(qh,order=[0,1,3,2,4])               # [B,N,H,N,D]
    kt=es_math.Permute(kh,order=[0,1,3,2,4]); ktt=es_math.Permute(kt,order=[0,1,2,4,3])  # [B,N,H,D,N]
    vt=es_math.Permute(vh,order=[0,1,3,2,4])               # [B,N,H,N,D]
    qf=es_math.Reshape(qt,[B*N*H,N,D]); kf=es_math.Reshape(ktt,[B*N*H,D,N])
    sc=es_nn.BatchMatMulV2(qf,kf)
    sc=es_math.Reshape(sc,[B,N,H,N,N])
    mb_b=es_math.BroadcastTo(mb,[B,N,H,N,N])
    tri_bb=es_math.BroadcastTo(tri_b,[B,N,H,N,N])
    sc=es_math.Add(sc,mb_b); sc=es_math.Add(sc,tri_bb)
    attn=es_nn.SoftmaxV2(sc,axes=[-1])
    af=es_math.Reshape(attn,[B*N*H,N,N]); vf=es_math.Reshape(vt,[B*N*H,N,D])
    ctx=es_nn.BatchMatMulV2(af,vf)
    ctx=es_math.Reshape(ctx,[B,N,H,N,D])
    ctx_t=es_math.Permute(ctx,order=[0,1,3,2,4])           # [B,N,N,H,D]
    g=lin(xn,g_w,g_b,C,H*D); gh=es_math.Reshape(g,[B,N,N,H,D]); gs=es_nn.Sigmoid(gh)
    gated=es_math.Mul(ctx_t,gs)
    gf=es_math.Reshape(gated,[B*N*N,H*D]); out=es_nn.MatMulV2(gf,o_w,o_b)
    out=es_math.Reshape(out,[B,N,N,C])
    graph=b.build_and_reset([out])
    return graph,specs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--openfold-source', default='')
    ap.add_argument('--fixture', required=True)
    ap.add_argument('--lengths', default='59')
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
    fx = pickle.load(open(a.fixture, 'rb'))
    Nf = int(fx['aatype'].shape[0])
    C, H, D = 16, 4, 4
    base = fixture_base(fx, Nf, C)
    lengths = [int(x) for x in a.lengths.split(',') if int(x) > 0]
    strategies = [a.manual_strategy] if a.manual_strategy else [
        'individual', 'grouped_by_length', 'padded_batch'
    ]
    from openfold.model.triangular_attention import TriangleAttention
    torch.manual_seed(0)
    model = TriangleAttention(c_in=C, c_hidden=D, no_heads=H, starting=True).eval()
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

    params = {
        'ln_g': f32(sd['layer_norm.weight']), 'ln_b': f32(sd['layer_norm.bias']),
        'tri_w': f32(sd['linear.weight']).T, 'tri_z': np.zeros(H, dtype=np.float32),
        'q_w': f32(sd['mha.linear_q.weight']).T / np.sqrt(D), 'k_w': f32(sd['mha.linear_k.weight']).T,
        'v_w': f32(sd['mha.linear_v.weight']).T, 'v_z': np.zeros(H * D, dtype=np.float32),
        'g_w': f32(sd['mha.linear_g.weight']).T, 'g_b': f32(sd['mha.linear_g.bias']),
        'o_w': f32(sd['mha.linear_o.weight']).T, 'o_b': f32(sd['mha.linear_o.bias']),
    }
    acl.init()
    acl.rt.set_device(0)
    GeApi.ge_initialize({'ge.exec.deviceId': '0'})

    def run_group(L, ids, strategy):
        B = len(ids)
        tgc0 = time.perf_counter()
        graph, specs = build_graph(B, L, C, H, D)
        graph_construct_ms = (time.perf_counter() - tgc0) * 1e3
        ge_nodes = sum(
            1 for n in graph.get_all_nodes()
            if getattr(n, 'type', type(n).__name__) not in ('Data', 'Const', 'NetOutput')
        )
        tg0 = time.perf_counter()
        sess = Session({'ge.exec.deviceId': '0'})
        assert sess.add_graph(0, graph) == 0
        graph_build_ms = (time.perf_counter() - tg0) * 1e3
        if strategy == 'padded_batch':
            N = L
            zb = np.zeros((B, L, L, C), dtype=np.float32)
            m = np.zeros((B, L, L), dtype=np.float32)
            for j, i in enumerate(ids):
                Li = lengths[i]
                zb[j, :Li, :Li, :] = zs[i]
                m[j, :Li, :Li] = 1.0
        else:
            zb = np.stack([zs[i] for i in ids], axis=0).astype(np.float32)
            m = np.ones((B, L, L), dtype=np.float32)
        N = L
        mb = (1e9 * (m - 1.0)).reshape(B, N, 1, 1, N).astype(np.float32)
        dev = []
        for name, sh in specs:
            if name == 'z':
                arr = zb
            elif name == 'mask_bias':
                arr = mb
            else:
                arr = params[name]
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
        arr = np.asarray(ov.data if hasattr(ov, 'data') else ov, dtype=np.float32).reshape(B, L, L, C)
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
        return [(max(lengths), list(range(len(lengths))))]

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
        'module': 'OpenFoldTriangleAttention',
        'module_key': 'attention',
        'slice': 4,
        'precision': 'fp32',
        'residue_lengths': lengths,
        'module_params': {'c_z': C, 'heads': H, 'head_dim': D, 'c_hidden': D},
        'mode': 'manual_strategy' if a.manual_strategy else 'direct',
        'kge_bound': 0,
        'manual_baseline': 1,
        'progressive_plan_verified': 0,
        'manual_strategy': a.manual_strategy,
        'auto_selected_strategy': None,
        'planner': None,
        'plan': None,
        'lowering': None,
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
