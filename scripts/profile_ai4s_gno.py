#!/usr/bin/env python3
import argparse, json, sys, time
import torch, torch.nn.functional as F, torch_npu

def sync():
    torch.npu.synchronize()

def bench(fn, warmup=2, iters=5):
    for _ in range(warmup): fn(); sync()
    es=[]
    for _ in range(iters):
        sync(); t0=time.perf_counter(); fn(); sync(); es.append((time.perf_counter()-t0)*1e3)
    return float(sorted(es)[len(es)//2])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--neuralop-source',default='')
    ap.add_argument('--points',type=int,default=512); ap.add_argument('--queries',type=int,default=256)
    ap.add_argument('--channels',type=int,default=3); ap.add_argument('--hidden',type=int,default=32)
    ap.add_argument('--batch',type=int,default=2); ap.add_argument('--radius',type=float,default=0.25)
    a=ap.parse_args()
    if a.neuralop_source: sys.path.insert(0,a.neuralop_source)
    from neuralop.layers.gno_block import GNOBlock
    torch.manual_seed(0); dev=torch.device('npu:0')
    m=GNOBlock(in_channels=a.channels,out_channels=a.channels,coord_dim=2,radius=a.radius,
               transform_type='nonlinear',pos_embedding_type=None,
               channel_mlp_layers=[a.hidden,a.hidden],channel_mlp_non_linearity=F.silu,
               use_open3d_neighbor_search=False,use_torch_scatter_reduce=False).eval().to(dev)
    y_cpu,x_cpu,fy_cpu=torch.rand(a.points,2),torch.rand(a.queries,2),torch.rand(a.batch,a.points,a.channels)
    y,x,fy=y_cpu.to(dev),x_cpu.to(dev),fy_cpu.to(dev)
    with torch.no_grad():
        nbrs_cpu=m.neighbor_search(data=y_cpu,queries=x_cpu,radius=a.radius)
        nbrs_npu={k:(v.to(dev) if torch.is_tensor(v) else v) for k,v in nbrs_cpu.items()}
        nbrs_local=m.neighbor_search(data=y,queries=x,radius=a.radius)
    out={}
    out['full_forward_ms']=bench(lambda: m(y,x,fy))
    out['neighbor_search_npu_ms']=bench(lambda: m.neighbor_search(data=y,queries=x,radius=a.radius))
    out['integral_transform_cached_nbrs_ms']=bench(lambda: m.integral_transform(y=y,x=x,neighbors=nbrs_npu,f_y=fy))
    out['input_h2d_ms']=bench(lambda: (y_cpu.to(dev),x_cpu.to(dev),fy_cpu.to(dev)))
    out['output_d2h_ms']=bench(lambda: m.integral_transform(y=y,x=x,neighbors=nbrs_npu,f_y=fy).cpu())
    out['edges']=int(nbrs_cpu['neighbors_index'].numel())
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
