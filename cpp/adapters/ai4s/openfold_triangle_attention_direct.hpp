#pragma once
// Same-backend ACLNN direct baseline for TriangleAttention (no ScenarioPlan/interpreter).
#include "openfold_triangle_attention_real_handlers.hpp"
#include <vector>

namespace kge::aclnn {
inline MTensor* run_direct_triangle_attention(RealTriangleAttentionContext& c) {
  auto hold=[&](MTensor&& m)->MTensor*{c.pool.push_back(std::make_unique<MTensor>(std::move(m)));return c.pool.back().get();};
  auto view=[&](MTensor* in,const std::vector<int64_t>& sh){MTensor o=*in;o.sh=sh;o.t=Eng::mk(o.d,sh);return hold(std::move(o));};
  auto lin=[&](Lin* lp,MTensor* x,std::vector<int64_t> sh){return hold(lp->run(c.e,*x,std::move(sh)));};
  auto perm=[&](MTensor* in,std::vector<int64_t> dims){std::vector<int64_t> sh(in->sh.size());for(size_t i=0;i<dims.size();++i)sh[i]=in->sh[dims[i]];MTensor o=alloc_t(c.e,sh);c.e.permute(in->t,dims,o.t);return hold(std::move(o));};
  MTensor ln=alloc_t(c.e,{c.B,c.N,c.N,c.C}); c.e.layernorm(c.pair_input.t,c.ln_gamma.t,c.ln_beta.t,c.C,ln.t); MTensor* xn=hold(std::move(ln));
  MTensor* tri=lin(&c.tri_lin,xn,{c.B,c.N,c.N,c.H});
  MTensor* q=lin(&c.q_lin,xn,{c.B,c.N,c.N,c.H*c.D});
  MTensor* k=lin(&c.k_lin,xn,{c.B,c.N,c.N,c.H*c.D});
  MTensor* v=lin(&c.v_lin,xn,{c.B,c.N,c.N,c.H*c.D});
  MTensor* g=lin(&c.g_lin,xn,{c.B,c.N,c.N,c.H*c.D});
  MTensor* qh=view(q,{c.B,c.N,c.N,c.H,c.D});
  MTensor* kh=view(k,{c.B,c.N,c.N,c.H,c.D});
  MTensor* vh=view(v,{c.B,c.N,c.N,c.H,c.D});
  MTensor* qt=perm(qh,{0,1,3,2,4});
  MTensor* kt=perm(kh,{0,1,3,2,4});
  MTensor* ktt=perm(kt,{0,1,2,4,3});
  MTensor* vt=perm(vh,{0,1,3,2,4});
  MTensor* tb=perm(tri,{0,3,1,2});
  MTensor* tbv=view(tb,{c.B,1,c.H,c.N,c.N});
  MTensor* sc=hold(attention_batch_matmul(c.e,qt,ktt));
  MTensor scm=alloc_t(c.e,sc->sh); c.e.add(sc->t,c.triangle_bias_mask->t,scm.t); MTensor* scmask=hold(std::move(scm));
  MTensor scb=alloc_t(c.e,sc->sh); c.e.add(scmask->t,tbv->t,scb.t); MTensor* scbias=hold(std::move(scb));
  MTensor att=alloc_t(c.e,sc->sh); c.e.softmax(scbias->t,-1,att.t); MTensor* attn=hold(std::move(att));
  MTensor* ctx=hold(attention_batch_matmul(c.e,attn,vt));
  MTensor* outt=perm(ctx,{0,1,3,2,4});
  MTensor* oflat=view(outt,{c.B,c.N,c.N,c.H*c.D});
  MTensor* gh=view(g,{c.B,c.N,c.N,c.H,c.D});
  MTensor gs=alloc_t(c.e,gh->sh);
  size_t n=1; for(int64_t d:gh->sh) n*=size_t(d);
  aclTensor* gta=Eng::mk(gh->d,{1,(int64_t)n}); aclTensor* gto=Eng::mk(gs.d,{1,(int64_t)n});
  c.e.sig(gta,gto); MTensor* gsig=hold(std::move(gs));
  MTensor gated=alloc_t(c.e,gh->sh);
  size_t m=1; for(int64_t d:oflat->sh) m*=size_t(d);
  aclTensor* oa=Eng::mk(oflat->d,{1,(int64_t)m}); aclTensor* ga=Eng::mk(gsig->d,{1,(int64_t)m}); aclTensor* go=Eng::mk(gated.d,{1,(int64_t)m});
  c.e.mul(oa,ga,go); MTensor* gd=hold(std::move(gated));
  MTensor* gflat=view(gd,{c.B,c.N,c.N,c.H*c.D});
  return lin(&c.out_lin,gflat,{c.B,c.N,c.N,c.C});
}
}  // namespace kge::aclnn
