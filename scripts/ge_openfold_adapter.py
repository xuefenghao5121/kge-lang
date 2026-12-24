#!/usr/bin/env python3
"""OpenFold PairTransition/Triangle GE backend adapter (GE baseline + KGE+GE strategies)."""
import argparse, json, pickle, sys, time, types
import numpy as np, torch, torch_npu, acl  # noqa: F401
from ge.ge_global import GeApi
from ge.es import GraphBuilder, nn as es_nn, math as es_math
from ge.graph import DataType, Tensor, Format, Placement
from ge.session import Session
from ge_host_tensor import host_tensor_fast

def stub():
    if 'attn_core_inplace_cuda' not in sys.modules:
        m=types.ModuleType('attn_core_inplace_cuda'); m.forward=1; m.backward=2; sys.modules['attn_core_inplace_cuda']=m

def fixture_base(fx,N,cz):
    pos=np.asarray(fx['template_all_atom_positions'],dtype=np.float32); mask=np.asarray(fx['template_all_atom_mask'],dtype=np.float32)
    den=np.maximum(mask.sum(axis=2,keepdims=True),1.0)
    emb=((pos*mask[...,None]).sum(axis=2)/den).transpose(1,0,2).reshape(N,-1)
    if emb.shape[1]<8: emb=np.pad(emb,((0,0),(0,8-emb.shape[1])))
    return np.concatenate([np.broadcast_to(emb[:,:8][:,None,:],(N,N,8)),np.broadcast_to(emb[:,-8:][None,:,:],(N,N,8))],axis=-1)[:,:,:cz].astype(np.float32)

def build_graph(typ,B,N,Cz,Ch):
    b=GraphBuilder('of_ge'); specs=[]; idx=[0]
    def add(name,shape):
        specs.append((name,list(shape)))
        t=b.create_input(idx[0],name=name,data_type=DataType.DT_FLOAT,shape=list(shape)); idx[0]+=1; return t
    z=add('z',[B,N,N,Cz]); mcz=add('mcz',[B,N,N,Cz]); mch=add('mch',[B,N,N,Ch]) if typ==1 else z
    wts=[]; bi=[]
    def lin(x,in_d,out_d,tag):
        W=add('W_'+tag,[in_d,out_d]); Bb=add('B_'+tag,[out_d]); wts.append((tag,W)); bi.append((tag,Bb))
        xf=es_math.Reshape(x,[B*N*N,in_d]); y=es_nn.MatMulV2(xf,W,Bb); return es_math.Reshape(y,[B,N,N,out_d])
    if typ==0:
        g=add('ln_g',[Cz]); be=add('ln_b',[Cz]); wts.append(('ln_g',g)); bi.append(('ln_b',be))
        zn=es_nn.LayerNorm(z,g,be,begin_norm_axis=3,begin_params_axis=3,epsilon=1e-5).y
        h=lin(zn,Cz,Ch,'l1'); hr=es_nn.Relu(h); o=lin(hr,Ch,Cz,'l2'); y=es_math.Mul(o,mcz)
    else:
        gi=add('ln_in_g',[Cz]); bii=add('ln_in_b',[Cz]); go=add('ln_out_g',[Ch]); bo=add('ln_out_b',[Ch])
        wts += [('ln_in_g',gi),('ln_out_g',go)]; bi += [('ln_in_b',bii),('ln_out_b',bo)]
        zn=es_nn.LayerNorm(z,gi,bii,begin_norm_axis=3,begin_params_axis=3,epsilon=1e-5).y
        def proj(gw,gb,pw,pb,tag,order):
            g=lin(zn,Cz,Ch,tag+'_g_w'); gs=es_nn.Sigmoid(g); gs=es_math.Mul(gs,mch)
            p=lin(zn,Cz,Ch,tag+'_p_w'); pv=es_math.Mul(gs,p)
            return es_math.Permute(pv,order=order)
        # weight input order must match helper params; we'll append weights manually inside lin above; biases below
        a=proj(None,None,None,None,'a',[0,3,1,2]); b2=proj(None,None,None,None,'b',[0,3,2,1])
        # combine batched matmul over B,Ch
        af=es_math.Reshape(a,[B*Ch,N,N]); bf=es_math.Reshape(b2,[B*Ch,N,N]); pmm=es_nn.BatchMatMulV2(af,bf)
        pp=es_math.Reshape(pmm,[B,Ch,N,N]); pp=es_math.Permute(pp,order=[0,2,3,1])
        ln_o=es_nn.LayerNorm(pp,go,bo,begin_norm_axis=3,begin_params_axis=3,epsilon=1e-5).y
        x=lin(ln_o,Ch,Cz,'lz'); glin=lin(zn,Cz,Cz,'lg'); gs=es_nn.Sigmoid(glin); y=es_math.Mul(x,gs)
    graph=b.build_and_reset([y])
    return graph,specs

def load_model(openfold_source,module,cz,ch):
    if openfold_source: sys.path.insert(0,openfold_source)
    stub(); torch.manual_seed(0)
    if module=='triangle':
        from openfold.model.triangular_multiplicative_update import TriangleMultiplicationOutgoing
        m=TriangleMultiplicationOutgoing(c_z=cz,c_hidden=ch).eval()
        with torch.no_grad():
            for p in m.parameters(): p.normal_(0,0.02)
        return m,1
    else:
        from openfold.model.pair_transition import PairTransition
        m=PairTransition(c_z=cz,n=2).eval()
        with torch.no_grad():
            for p in m.parameters(): p.normal_(0,0.02)
        return m,0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--openfold-source',default=''); ap.add_argument('--fixture',required=True)
    ap.add_argument('--module',default='pair',choices=['pair','triangle']); ap.add_argument('--lengths',default='59,59,48,48,32,32')
    ap.add_argument('--c_z',type=int,default=16); ap.add_argument('--c_hidden',type=int,default=8)
    ap.add_argument('--iters',type=int,default=2); ap.add_argument('--out-json',default='')
    a=ap.parse_args(); fx=pickle.load(open(a.fixture,'rb')); Nfx=int(fx['aatype'].shape[0])
    base=fixture_base(fx,Nfx,a.c_z); lengths=[int(x) for x in a.lengths.split(',') if int(x)>0]
    model,typ=load_model(a.openfold_source,a.module,a.c_z,a.c_hidden)
    zs=[]; refs=[]
    with torch.no_grad():
        for L in lengths:
            z=torch.from_numpy(np.ascontiguousarray(base[:L,:L,:])).float().unsqueeze(0); zs.append(z[0].numpy())
            refs.append(model(z).detach().float().cpu()[0].numpy())
    acl.init(); acl.rt.set_device(0); GeApi.ge_initialize({'ge.exec.deviceId':'0'})
    def params_for():
        if typ==0:
            W1=model.linear_1.weight.detach().float().cpu().numpy().T; W2=model.linear_2.weight.detach().float().cpu().numpy().T
            return {'ln_g':model.layer_norm.weight.detach().cpu().numpy(),'ln_b':model.layer_norm.bias.detach().cpu().numpy(),
                    'W_l1':W1,'B_l1':model.linear_1.bias.detach().cpu().numpy(),'W_l2':W2,'B_l2':model.linear_2.bias.detach().cpu().numpy()}
        vals={'ln_in_g':model.layer_norm_in.weight.detach().cpu().numpy(),'ln_in_b':model.layer_norm_in.bias.detach().cpu().numpy(),
              'ln_out_g':model.layer_norm_out.weight.detach().cpu().numpy(),'ln_out_b':model.layer_norm_out.bias.detach().cpu().numpy()}
        for nm,obj in [('a_g',model.linear_a_g),('a_p',model.linear_a_p),('b_g',model.linear_b_g),('b_p',model.linear_b_p)]:
            vals['W_'+nm+'_w']=obj.weight.detach().cpu().numpy().T
            vals['B_'+nm+'_w']=obj.bias.detach().cpu().numpy()
        for nm,obj in [('lz',model.linear_z),('lg',model.linear_g)]:
            vals['W_'+nm]=obj.weight.detach().cpu().numpy().T
            vals['B_'+nm]=obj.bias.detach().cpu().numpy()
        return vals
    def run_group(L,ids,strategy):
        B=len(ids); graph,specs=build_graph(typ,B,L,a.c_z,a.c_hidden)
        sess=Session({'ge.exec.deviceId':'0'}); assert sess.add_graph(0,graph)==0
        if strategy=='padded_batch':
            N=L; zb=np.zeros((B,L,L,a.c_z),dtype=np.float32); m=np.zeros((B,L,L),dtype=np.float32)
            for j,i in enumerate(ids): Li=lengths[i]; zb[j,:Li,:Li,:]=zs[i]; m[j,:Li,:Li]=1.0
        else:
            zb=np.stack([zs[i] for i in ids],axis=0).astype(np.float32); m=np.ones((B,L,L),dtype=np.float32)
        vals=params_for(); dev=[]
        for name,sh in specs:
            if name=='z': arr=zb
            elif name=='mcz': arr=np.broadcast_to(m[...,None],(B,L,L,a.c_z)); arr=np.ascontiguousarray(arr)
            elif name=='mch': arr=np.broadcast_to(m[...,None],(B,L,L,a.c_hidden)); arr=np.ascontiguousarray(arr)
            elif name=='mcz' or name=='mch': arr=m
            else: arr=vals[name]
            dev.append(host_tensor_fast(arr))
        st=torch.npu.Stream(); out=sess.run_graph_with_stream_async(0,st.npu_stream,dev); st.synchronize()
        ts=[]
        for _ in range(a.iters):
            t0=time.perf_counter(); out=sess.run_graph_with_stream_async(0,st.npu_stream,dev); st.synchronize(); ts.append((time.perf_counter()-t0)*1e3)
        ov=out[0]
        if hasattr(ov,'to_host'):
            try: ov=ov.to_host()
            except Exception: pass
        arr=np.asarray(ov.data if hasattr(ov,'data') else ov,dtype=np.float32).reshape(B,L,L,a.c_z)
        return arr, float(sorted(ts)[len(ts)//2])
    results={}
    for strat in ['individual','grouped_by_length','padded_batch']:
        if strat=='individual': groups=[(L,[i]) for i,L in enumerate(lengths)]
        elif strat=='grouped_by_length':
            d={}
            for i,L in enumerate(lengths): d.setdefault(L,[]).append(i)
            groups=[(L,ids) for L,ids in sorted(d.items())]
        else: groups=[(max(lengths),list(range(len(lengths))))]
        total=0.0; maxerr=0.0; outputs=[None]*len(lengths)
        for L,ids in groups:
            arr,ms=run_group(L,ids,strat); total+=ms
            for j,i in enumerate(ids):
                Li=lengths[i]; out=arr[j,:Li,:Li,:]; outputs[i]=out
                maxerr=max(maxerr,float(np.abs(out-refs[i]).max()))
        results[strat]={'groups':len(groups),'e2e_ms_sum':round(total,4),'max_abs_err':maxerr,'validation_ok':int(maxerr<=0.05)}
    res={'library':'openfold/alphafold fixture','backend':'ge','path':'OpenFold GE adapter','module':a.module,'precision':'fp32','residue_lengths':lengths,'results':results}
    if a.out_json: json.dump(res,open(a.out_json,'w'),indent=2)
    print(json.dumps(res,indent=2)); GeApi.ge_finalize()
if __name__=='__main__': main()
