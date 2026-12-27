#pragma once
// Same-backend ACLNN direct baseline for EvoformerSmallStack (no ScenarioPlan/interpreter).
#include "openfold_evoformer_small_handlers.hpp"
#include <vector>

namespace kge::aclnn {
inline MTensor* run_direct_evoformer_small(EvoformerSmallContext& c) {
  auto hold=[&](MTensor&& m)->MTensor*{c.pool.push_back(std::make_unique<MTensor>(std::move(m)));return c.pool.back().get();};
  auto view=[&](MTensor* in,const std::vector<int64_t>& sh){MTensor o=*in;o.sh=sh;o.t=Eng::mk(o.d,sh);return hold(std::move(o));};
  auto lin=[&](Lin* lp,MTensor* x,std::vector<int64_t> sh){return hold(lp->run(c.e,*x,std::move(sh)));};
  auto perm=[&](MTensor* in,std::vector<int64_t> dims){std::vector<int64_t> sh(in->sh.size());for(size_t i=0;i<dims.size();++i)sh[i]=in->sh[dims[i]];MTensor o=alloc_t(c.e,sh);c.e.permute(in->t,dims,o.t);return hold(std::move(o));};
  MTensor ln0=alloc_t(c.e,{c.B,c.N,c.N,c.C}); c.e.layernorm(c.pair_input.t,c.ln0_g.t,c.ln0_b.t,c.C,ln0.t); MTensor* xn=hold(std::move(ln0));
  MTensor* q=lin(&c.q_lin,xn,{c.B,c.N,c.N,c.C});
  MTensor* k=lin(&c.k_lin,xn,{c.B,c.N,c.N,c.C});
  MTensor* v=lin(&c.v_lin,xn,{c.B,c.N,c.N,c.C});
  MTensor* qs=view(q,{c.B*c.N,c.N,c.C});
  MTensor* ks=view(k,{c.B*c.N,c.N,c.C});
  MTensor* vs=view(v,{c.B*c.N,c.N,c.C});
  MTensor* kt=perm(ks,{0,2,1});
  MTensor* sc=hold(attention_batch_matmul(c.e,qs,kt));
  MTensor sm=alloc_t(c.e,sc->sh); c.e.add(sc->t,c.mask_bias->t,sm.t); MTensor* scm=hold(std::move(sm));
  MTensor pr=alloc_t(c.e,sc->sh); c.e.softmax(scm->t,-1,pr.t); MTensor* prob=hold(std::move(pr));
  MTensor* cf=hold(attention_batch_matmul(c.e,prob,vs));
  MTensor* ctx=view(cf,{c.B,c.N,c.N,c.C});
  MTensor* a=lin(&c.o_lin,ctx,{c.B,c.N,c.N,c.C});
  MTensor p1=alloc_t(c.e,{c.B,c.N,c.N,c.C}); c.e.add(a->t,c.pair_input.t,p1.t); MTensor* p1h=hold(std::move(p1));
  MTensor ln1=alloc_t(c.e,{c.B,c.N,c.N,c.C}); c.e.layernorm(p1h->t,c.ln1_g.t,c.ln1_b.t,c.C,ln1.t); MTensor* p2=hold(std::move(ln1));
  MTensor* h=lin(&c.fc1,p2,{c.B,c.N,c.N,c.Ch});
  MTensor hr=alloc_t(c.e,h->sh); c.e.relu(h->t,hr.t); MTensor* p4=hold(std::move(hr));
  MTensor* p5=lin(&c.fc2,p4,{c.B,c.N,c.N,c.C});
  MTensor out=alloc_t(c.e,{c.B,c.N,c.N,c.C}); c.e.add(p5->t,p1h->t,out.t); return hold(std::move(out));
}
}  // namespace kge::aclnn
