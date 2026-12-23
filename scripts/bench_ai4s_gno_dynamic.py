#!/usr/bin/env python3
"""Dynamic-topology GNO benchmark: per-snapshot Host relation plan + NPU execution."""
import argparse, json, os, struct, subprocess, sys, tempfile, time
import numpy as np, torch, torch.nn.functional as F, torch_npu

def sync():
    torch.npu.synchronize()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--neuralop-source',default=''); ap.add_argument('--runner',default='./cpp/qwen_host_orch/kge_gno_runner')
    ap.add_argument('--device',default='npu'); ap.add_argument('--points',type=int,default=128)
    ap.add_argument('--queries',type=int,default=64); ap.add_argument('--channels',type=int,default=3)
    ap.add_argument('--hidden',type=int,default=16); ap.add_argument('--radius',type=float,default=0.25)
    ap.add_argument('--batch',type=int,default=2); ap.add_argument('--snapshots',type=int,default=2)
    ap.add_argument('--iters',type=int,default=2); ap.add_argument('--out-json',default='')
    a=ap.parse_args()
    if a.neuralop_source: sys.path.insert(0,a.neuralop_source)
    from neuralop.layers.gno_block import GNOBlock
    torch.manual_seed(0); dev=torch.device('npu:0') if a.device=='npu' else torch.device('cpu')
    model=GNOBlock(in_channels=a.channels,out_channels=a.channels,coord_dim=2,radius=a.radius,
                   transform_type='nonlinear',pos_embedding_type=None,
                   channel_mlp_layers=[a.hidden,a.hidden],channel_mlp_non_linearity=F.silu,
                   use_open3d_neighbor_search=False,use_torch_scatter_reduce=False).eval().to(dev)
    fcs=model.integral_transform.channel_mlp.fcs
    rows=[]; prev_neigh=None
    for s in range(a.snapshots):
        torch.manual_seed(100+s)
        y_cpu=torch.rand(a.points,2); x_cpu=torch.rand(a.queries,2); fy_cpu=torch.rand(a.batch,a.points,a.channels)
        pt0=time.perf_counter()
        with torch.no_grad(): nbrs=model.neighbor_search(data=y_cpu,queries=x_cpu,radius=a.radius)
        plan_ms=(time.perf_counter()-pt0)*1e3
        neigh=nbrs['neighbors_index'].to(torch.int32).cpu().numpy(); splits=nbrs['neighbors_row_splits'].to(torch.int32).cpu().numpy()
        E=int(neigh.size)
        # neighbor-set change vs previous snapshot (per query row)
        changed = a.queries if prev_neigh is None else int((prev_neigh.shape != neigh.shape) or 0)
        if prev_neigh is not None and prev_neigh.shape==neigh.shape:
            changed=int((prev_neigh!=neigh).sum()>0)*a.queries
        prev_neigh=neigh.copy()
        # strong baseline: CPU plan cached for this snapshot + vectorized PyTorch on NPU, CPU input path
        nbr_t=torch.from_numpy(neigh.astype(np.int64)).to(dev)
        counts=splits[1:]-splits[:-1]; q_idx=torch.from_numpy(np.repeat(np.arange(a.queries),counts)).to(dev)
        def bstep():
            yd,xd,fyd=y_cpu.to(dev),x_cpu.to(dev),fy_cpu.to(dev)
            agg=torch.cat([yd[nbr_t],xd[q_idx]],dim=-1).unsqueeze(0).expand(a.batch,-1,-1)
            in_f=fyd[:,nbr_t,:]; agg=torch.cat([agg,in_f],dim=-1)
            k=model.integral_transform.channel_mlp(agg.reshape(-1,agg.shape[-1])).reshape(a.batch,E,a.channels)*in_f
            out=torch.zeros(a.batch,a.queries,a.channels,device=dev); out.index_add_(1,q_idx,k); return out
        with torch.no_grad():
            for _ in range(1): _=bstep(); sync()
            ts=[]
            for _ in range(a.iters):
                sync(); t0=time.perf_counter(); o=bstep(); sync(); _=o.cpu(); ts.append((time.perf_counter()-t0)*1e3)
            base_e=float(sorted(ts)[len(ts)//2]); base_out=o.detach().float().cpu()
        tmpb=tempfile.mktemp(suffix='.bin'); tmpo=tempfile.mktemp(suffix='.bin')
        with open(tmpb,'wb') as f:
            f.write(struct.pack('<6i',a.points,a.queries,a.channels,a.batch,E,a.hidden))
            for arr in [y_cpu.numpy(),x_cpu.numpy(),fy_cpu.numpy(),neigh,splits]: f.write(np.ascontiguousarray(arr).tobytes())
            for fc in fcs:
                f.write(np.ascontiguousarray(fc.weight.detach().float().cpu().numpy(),dtype=np.float32).tobytes())
                f.write(np.ascontiguousarray(fc.bias.detach().float().cpu().numpy(),dtype=np.float32).tobytes())
        proc=subprocess.run([a.runner,'--bin',tmpb,'--out',tmpo,'--warmup','1','--iters',str(a.iters)],text=True,capture_output=True)
        if proc.returncode!=0: raise RuntimeError(proc.stderr[-1000:])
        cj=json.loads(proc.stdout.strip().splitlines()[-1])
        cpp=torch.from_numpy(np.fromfile(tmpo,dtype=np.float32).reshape(a.batch,a.queries,a.channels))
        err=float((base_out-cpp).abs().max())
        rows.append({'snapshot':s,'edges':E,'plan_ms':plan_ms,'changed_edge_rows':changed,
                     'baseline_e2e_ms':base_e,'kge_cold_ms':cj['cold_e2e_ms'],'kge_steady_ms':cj['steady_e2e_ms'],
                     'device_ms':cj.get('device_ms'),'d2h_ms':cj.get('d2h_ms'),'reduce_ms':cj.get('reduce_ms'),
                     'max_abs_err':err,'validation_ok':int(err<=0.05)})
        for p in (tmpb,tmpo):
            try: os.unlink(p)
            except OSError: pass
    avg=lambda k: float(sum(r[k] for r in rows)/len(rows))
    res={'library':'neuraloperator','model':'GNOBlock','mode':'dynamic_topology','device':a.device,
         'snapshots':rows,'avg_plan_ms':avg('plan_ms'),'avg_baseline_e2e_ms':avg('baseline_e2e_ms'),
         'avg_kge_cold_ms':avg('kge_cold_ms'),'avg_kge_steady_ms':avg('kge_steady_ms'),
         'avg_kge_total_cold_ms':avg('plan_ms')+avg('kge_cold_ms'),
         'avg_kge_total_steady_ms':avg('plan_ms')+avg('kge_steady_ms'),
         'validation_ok':int(all(r['validation_ok'] for r in rows)),
         'max_abs_err':max(r['max_abs_err'] for r in rows)}
    if a.out_json: json.dump(res,open(a.out_json,'w'),indent=2)
    print(json.dumps(res,indent=2))
if __name__=='__main__': main()
