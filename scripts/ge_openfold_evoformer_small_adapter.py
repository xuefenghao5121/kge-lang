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
        ge_nodes, node_types, graph_input_names, graph_output_names = (
            _graph_details(graph, specs)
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
        host_feeds = []
        for name, sh in specs:
            arr = zb if name == 'z' else (mb if name == 'mask_bias' else params[name])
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
        arr = np.asarray(ov.data if hasattr(ov, 'data') else ov, dtype=np.float32).reshape(B, N, N, C)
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
        return [(maxlen, list(range(len(lengths))))]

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
        'adapter_e2e_ms': round(
            sum(v['adapter_e2e_ms'] for v in results.values()), 4
        ),
        'timing_scope': 'input/weight prep, graph build, H2D, D2H and validation are outside steady; steady = run_graph_with_stream_async + synchronize',
    }
    if a.out_json:
        json.dump(res, open(a.out_json, 'w'), indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    GeApi.ge_finalize()
    return _validation_exit(res, 'EvoformerSmallStack')


if __name__ == '__main__':
    sys.exit(main())
