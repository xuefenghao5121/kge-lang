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
from ge_openfold_timing import (
    aggregate_padding,
    median as _timing_median,
    padding_fields,
)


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


def _validation_failed(res):
    if not isinstance(res, dict):
        return False
    value = res.get("validation_ok")
    if value is None:
        return False
    if isinstance(value, bool):
        return value is False
    if isinstance(value, (int, float)):
        return float(value) == 0.0
    return False


def _validation_exit(res, module_name):
    if not _validation_failed(res):
        return 0
    details = []
    results = res.get("results") if isinstance(res, dict) else None
    if isinstance(results, dict):
        for strategy in sorted(results):
            block = results.get(strategy)
            if isinstance(block, dict):
                details.append(
                    f"{strategy}:max_abs_err={block.get('max_abs_err')!r}"
                    f",validation_ok={block.get('validation_ok')!r}"
                )
    detail_text = ("; " + "; ".join(details)) if details else ""
    print(
        f"validation failed: module={module_name} "
        f"validation_ok={res.get('validation_ok')!r}{detail_text}",
        file=sys.stderr,
    )
    return 1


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


def _graph_details(graph, specs):
    counts = {}
    for node in graph.get_all_nodes():
        node_type = getattr(node, 'type', type(node).__name__)
        counts[node_type] = counts.get(node_type, 0) + 1
    ge_nodes = sum(
        count for node_type, count in counts.items()
        if node_type not in ('Data', 'Const', 'NetOutput')
    )
    output_names = None
    try:
        names = []
        for node in graph.get_all_nodes():
            if getattr(node, 'type', None) != 'NetOutput':
                continue
            src, _port = node.get_in_data_nodes_and_port_indexes(0)
            name = getattr(src, 'name', None)
            if name:
                names.append(name)
        if names:
            output_names = names
    except Exception:  # noqa: BLE001
        output_names = None
    return ge_nodes, counts, [name for name, _shape in specs], output_names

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
        ge_nodes, node_types, graph_input_names, graph_output_names = (
            _graph_details(graph, specs)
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
        host_feeds = []
        for name, sh in specs:
            if name == 'z':
                arr = zb
            elif name == 'mask_bias':
                arr = mb
            else:
                arr = params[name]
            host_feeds.append(arr)
        th0 = time.perf_counter()
        dev = [host_tensor_fast(arr) for arr in host_feeds]
        input_h2d_ms = (time.perf_counter() - th0) * 1e3
        st = torch.npu.Stream()
        tc0 = time.perf_counter()
        out = sess.run_graph_with_stream_async(0, st.npu_stream, dev)
        st.synchronize()
        cold_ms = (time.perf_counter() - tc0) * 1e3
        for _ in range(a.warmup):
            out = sess.run_graph_with_stream_async(0, st.npu_stream, dev)
            st.synchronize()
        ts = []
        submit_times = []
        sync_times = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            out = sess.run_graph_with_stream_async(0, st.npu_stream, dev)
            t1 = time.perf_counter()
            st.synchronize()
            t2 = time.perf_counter()
            submit_times.append((t1 - t0) * 1e3)
            sync_times.append((t2 - t1) * 1e3)
            ts.append((t2 - t0) * 1e3)
        td0 = time.perf_counter()
        ov = out[0]
        if hasattr(ov, 'to_host'):
            try:
                ov = ov.to_host()
            except Exception:
                pass
        arr = np.asarray(ov.data if hasattr(ov, 'data') else ov, dtype=np.float32).reshape(B, L, L, C)
        d2h_ms = (time.perf_counter() - td0) * 1e3
        ts.sort()
        med = ts[len(ts) // 2] if len(ts) % 2 else 0.5 * (ts[len(ts) // 2 - 1] + ts[len(ts) // 2])
        host_submit_ms_median = _timing_median(submit_times)
        sync_wait_ms_median = _timing_median(sync_times)
        tt0 = time.perf_counter()
        del out, ov, dev, st, sess
        session_teardown_ms = (time.perf_counter() - tt0) * 1e3
        return {
            'arr': arr,
            'steady_median_ms': float(med),
            'steady_min_ms': float(ts[0]),
            'cold_ms': float(cold_ms),
            'graph_build_ms': float(graph_build_ms),
            'ge_nodes': int(ge_nodes),
            'graph_construct_ms': float(graph_construct_ms),
            'input_h2d_ms': float(input_h2d_ms),
            'd2h_ms': float(d2h_ms),
            'host_submit_ms_median': float(host_submit_ms_median),
            'sync_wait_ms_median': float(sync_wait_ms_median),
            'session_teardown_ms': float(session_teardown_ms),
            'node_types': node_types,
            'graph_input_names': graph_input_names,
            'graph_output_names': graph_output_names,
        }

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
        strategy_start = time.perf_counter()
        groups = legacy_groups(strat)
        total = 0.0
        mint = 0.0
        coldt = 0.0
        grapht = 0.0
        constructt = 0.0
        input_h2d_total = 0.0
        d2h_total = 0.0
        validation_total = 0.0
        npz_write_total = 0.0
        teardown_total = 0.0
        submit_total = 0.0
        sync_total = 0.0
        maxerr = 0.0
        details = []
        for gidx, (L, ids) in enumerate(groups):
            rg = run_group(L, ids, strat)
            arr = rg['arr']
            ms = rg['steady_median_ms']
            mn = rg['steady_min_ms']
            cd = rg['cold_ms']
            gb = rg['graph_build_ms']
            gn = rg['ge_nodes']
            gcm = rg['graph_construct_ms']
            total += ms
            mint += mn
            coldt += cd
            grapht += gb
            constructt += gcm
            input_h2d_total += rg['input_h2d_ms']
            d2h_total += rg['d2h_ms']
            teardown_total += rg['session_teardown_ms']
            submit_total += rg['host_submit_ms_median']
            sync_total += rg['sync_wait_ms_median']
            group_maxerr = 0.0
            tv0 = time.perf_counter()
            member_results = []
            for j, i in enumerate(ids):
                Li = lengths[i]
                outv = arr[j, :Li, :Li, :]
                err = float(np.abs(outv - refs[i]).max())
                group_maxerr = max(group_maxerr, err)
                member_results.append((j, i, Li, outv, err))
            validation_ms = (time.perf_counter() - tv0) * 1e3
            validation_total += validation_ms
            tn0 = time.perf_counter()
            if a.out_npz:
                for (j, i, Li, outv, err) in member_results:
                    artifact_entries.append(npz_artifacts.save_instance_npz(
                        a.out_npz, strat, gidx, gidx, j, i + 1, Li,
                        outv, refs[i], validation_ok=int(err <= 0.05),
                        max_abs_err=err,
                    ))
            npz_write_ms = (time.perf_counter() - tn0) * 1e3
            npz_write_total += npz_write_ms
            maxerr = max(maxerr, group_maxerr)
            detail_lengths = [lengths[i] for i in ids]
            padding = padding_fields(detail_lengths, len(ids), L)
            details.append({
                'group_id': gidx,
                'batch_id': gidx,
                'strategy': strat,
                'N': L,
                'B': len(ids),
                'instance_ids': [i + 1 for i in ids],
                'lengths': detail_lengths,
                'lowering_ms': None,
                'graph_construct_ms': round(gcm, 4),
                'graph_build_ms': round(gb, 4),
                'input_h2d_ms': round(rg['input_h2d_ms'], 4),
                'cold_ms': round(cd, 4),
                'steady_median_ms': round(ms, 4),
                'steady_min_ms': round(mn, 4),
                'host_submit_ms_median': round(
                    rg['host_submit_ms_median'], 4
                ),
                'sync_wait_ms_median': round(rg['sync_wait_ms_median'], 4),
                'd2h_ms': round(rg['d2h_ms'], 4),
                'validation_ms': round(validation_ms, 4),
                'npz_write_ms': round(npz_write_ms, 4),
                'session_teardown_ms': round(
                    rg['session_teardown_ms'], 4
                ),
                'max_abs_err': group_maxerr,
                'validation_ok': int(group_maxerr <= 0.05),
                'ge_nodes': gn,
                'node_types': rg['node_types'],
                'graph_input_names': rg['graph_input_names'],
                'graph_output_names': rg['graph_output_names'],
                'padding_elements': padding['padding_elements'],
                'valid_elements': padding['valid_elements'],
                'padding_ratio': padding['padding_ratio'],
            })
        adapter_e2e_ms = (time.perf_counter() - strategy_start) * 1e3
        padding_totals = aggregate_padding(details)
        results[strat] = {
            'groups': len(groups),
            'e2e_ms_sum': round(total, 4),
            'steady_median_ms_sum': round(total, 4),
            'steady_min_ms_sum': round(mint, 4),
            'cold_ms_sum': round(coldt, 4),
            'graph_build_ms_sum': round(grapht, 4),
            'max_abs_err': maxerr,
            'validation_ok': int(maxerr <= 0.05),
            'host_submit_ms_median_sum': round(submit_total, 4),
            'sync_wait_ms_median_sum': round(sync_total, 4),
            'lowering_ms_sum': None,
            'graph_construct_ms_sum': round(constructt, 4),
            'input_h2d_ms_sum': round(input_h2d_total, 4),
            'd2h_ms_sum': round(d2h_total, 4),
            'validation_ms_sum': round(validation_total, 4),
            'npz_write_ms_sum': round(npz_write_total, 4),
            'session_teardown_ms_sum': round(teardown_total, 4),
            'padding_elements': padding_totals['padding_elements'],
            'valid_elements': padding_totals['valid_elements'],
            'padding_ratio': padding_totals['padding_ratio'],
            'adapter_e2e_ms': round(adapter_e2e_ms, 4),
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
        'adapter_e2e_ms': round(
            sum(v['adapter_e2e_ms'] for v in results.values()), 4
        ),
        'timing_scope': 'input/weight prep, graph build, H2D, D2H and validation are outside steady; steady = run_graph_with_stream_async + synchronize',
    }
    if a.out_json:
        json.dump(res, open(a.out_json, 'w'), indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    GeApi.ge_finalize()
    return _validation_exit(res, 'OpenFoldTriangleAttention')


if __name__ == '__main__':
    sys.exit(main())
