#pragma once
// Real OpenFold EvoformerSmallStack ACLNN handlers (19 primitives).
#include "aclnn_handler_registry.hpp"
#include "openfold_attention_shape_handlers.hpp"
#include "openfold_attention_matmul_handlers.hpp"
#include <memory>
#include <vector>

namespace kge::aclnn {

struct EvoformerSmallContext {
  Eng& e;
  MTensor& pair_input;
  MTensor* mask_bias = nullptr;
  MTensor& ln0_g, ln0_b, ln1_g, ln1_b;
  Lin& q_lin; Lin& k_lin; Lin& v_lin; Lin& o_lin; Lin& fc1; Lin& fc2;
  int B, N, C, Ch;
  std::vector<std::unique_ptr<MTensor>>& pool;
};

inline void bind_evoformer_small_handlers(kge::progressive::HandlerRegistry& reg,
                                          EvoformerSmallContext& c) {
  auto hold=[&](MTensor&& m)->void*{c.pool.push_back(std::make_unique<MTensor>(std::move(m)));return c.pool.back().get();};
  auto arg=[](const std::vector<kge::progressive::ExecValue>& a,size_t i){return static_cast<MTensor*>(a[i].data);};
  auto ln=[&](const std::string& key, MTensor* gin, MTensor* bin, bool use_args) {
    reg.register_key(key,[&c,hold,arg,gin,bin,use_args](
        const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args,
        kge::progressive::ExecContext&){
      MTensor* x=use_args?arg(args,0):&c.pair_input;
      MTensor o=alloc_t(c.e,{c.B,c.N,c.N,c.C});
      c.e.layernorm(x->t,gin->t,bin->t,c.C,o.t);
      kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;
    });
  };
  ln("LayerNorm:ln0",&c.ln0_g,&c.ln0_b,false);
  ln("LayerNorm:ln1",&c.ln1_g,&c.ln1_b,true);
  auto lin=[&](const std::string& key,Lin* lp,std::vector<int64_t> sh){
    reg.register_key(key,[&c,hold,arg,lp,sh](
        const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args,
        kge::progressive::ExecContext&){
      auto out=lp->run(c.e,*arg(args,0),sh);
      kge::progressive::ExecValue v;v.data=hold(std::move(out));return v;
    });
  };
  lin("MatMul:q",&c.q_lin,{c.B,c.N,c.N,c.C});
  lin("MatMul:k",&c.k_lin,{c.B,c.N,c.N,c.C});
  lin("MatMul:v",&c.v_lin,{c.B,c.N,c.N,c.C});
  lin("MatMul:attn_out",&c.o_lin,{c.B,c.N,c.N,c.C});
  lin("MatMul:fc1",&c.fc1,{c.B,c.N,c.N,c.Ch});
  lin("MatMul:fc2",&c.fc2,{c.B,c.N,c.N,c.C});
  auto view=[&](MTensor* in,std::vector<int64_t> sh){MTensor o=*in;o.sh=sh;o.t=Eng::mk(o.d,sh);return o;};
  reg.register_key("Reshape:q_seq",[&c,hold,arg,view](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){MTensor o=view(arg(args,0),{c.B*c.N,c.N,c.C});kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;});
  reg.register_key("Reshape:k_seq",[&c,hold,arg,view](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){MTensor o=view(arg(args,0),{c.B*c.N,c.N,c.C});kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;});
  reg.register_key("Reshape:v_seq",[&c,hold,arg,view](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){MTensor o=view(arg(args,0),{c.B*c.N,c.N,c.C});kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;});
  reg.register_key("Reshape:ctx",[&c,hold,arg,view](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){MTensor o=view(arg(args,0),{c.B,c.N,c.N,c.C});kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;});
  reg.register_key("Transpose:k_t",[&c,hold,arg](const kge::progressive::PrimitiveRelation& p,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
    MTensor* in=arg(args,0); auto dims=parse_dims_attr(p.attrs.at("dims")); std::vector<int64_t> sh(in->sh.size());
    for(size_t i=0;i<dims.size();++i) sh[i]=in->sh[dims[i]];
    MTensor o=alloc_t(c.e,sh); c.e.permute(in->t,dims,o.t); kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;
  });
  auto bmm=[&](const std::string& key){
    reg.register_key(key,[&c,hold,arg](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
      MTensor out=attention_batch_matmul(c.e,arg(args,0),arg(args,1)); kge::progressive::ExecValue v;v.data=hold(std::move(out));return v;
    });
  };
  bmm("BatchMatMul:qk"); bmm("BatchMatMul:pv");
  reg.register_key("Elementwise:mask_input",[&c](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>&,
      kge::progressive::ExecContext&){
    if(!c.mask_bias) throw std::runtime_error("missing evoformer mask_bias");
    kge::progressive::ExecValue v;v.data=c.mask_bias;v.shape=c.mask_bias->sh;return v;
  });
  reg.register_key("Add:mask_add",[&c,hold,arg](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&){
    MTensor* a=arg(args,0);MTensor* b=arg(args,1);MTensor o=alloc_t(c.e,a->sh);c.e.add(a->t,b->t,o.t);
    kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;
  });
  reg.register_key("Softmax:softmax",[&c,hold,arg](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
    MTensor* x=arg(args,0);MTensor o=alloc_t(c.e,x->sh);c.e.softmax(x->t,-1,o.t);kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;
  });
  reg.register_key("Add:res1",[&c,hold,arg](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
    MTensor* a=arg(args,0);MTensor o=alloc_t(c.e,a->sh);c.e.add(a->t,c.pair_input.t,o.t);kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;
  });
  reg.register_key("Add:res2",[&c,hold,arg](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
    MTensor* a=arg(args,0);MTensor* b=arg(args,1);MTensor o=alloc_t(c.e,a->sh);c.e.add(a->t,b->t,o.t);kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;
  });
  reg.register_key("Elementwise:relu",[&c,hold,arg](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
    MTensor* x=arg(args,0);MTensor o=alloc_t(c.e,x->sh);c.e.relu(x->t,o.t);kge::progressive::ExecValue v;v.data=hold(std::move(o));return v;
  });
}
}  // namespace kge::aclnn
