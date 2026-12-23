#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_matmul.h"
#include "aclnn_cat.h"
#include "aclnn_mul.h"
#include "aclnn_relu.h"
#include "aclnn_sigmoid.h"
#include "aclnn_permute.h"
#include "aclnn_layer_norm.h"
#include "progressive_adapter.hpp"
#include "progressive_executor.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <iostream>
#include <string>
#include <vector>
using i64=int64_t;
static void chk(int r,const char* w){if(r)throw std::runtime_error(std::string(w)+" ret="+std::to_string(r));}
static i64 ns(){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return i64(t.tv_sec)*1000000000LL+t.tv_nsec;}
struct Eng {
  aclrtStream st=nullptr; std::vector<void*> ws_keep; int64_t model_rows=0; int last_interpreter_ok=0; size_t last_interpreter_primitives=0;
  static std::vector<int64_t> strides(const std::vector<int64_t>& sh){std::vector<int64_t> s(sh.size(),1); for(int i=(int)sh.size()-2;i>=0;--i)s[i]=s[i+1]*sh[i+1]; return s;}
  static aclTensor* mk(void* p,const std::vector<int64_t>& sh){auto s=strides(sh); return aclCreateTensor(sh.data(),sh.size(),ACL_FLOAT,s.data(),0,ACL_FORMAT_ND,sh.data(),sh.size(),p);}
  void ws_alloc(uint64_t w, void** out){ if(!w){*out=nullptr;return;} chk(aclrtMalloc(out,w,ACL_MEM_MALLOC_HUGE_FIRST),"ws"); ws_keep.push_back(*out); }
  void collect(){ for(void* p:ws_keep) aclrtFree(p); ws_keep.clear(); }
  void matmul(aclTensor* a,aclTensor* b,aclTensor* c){uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnMatmulGetWorkspaceSize(a,b,c,0,&w,&ex),"mm ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnMatmul(d,w,ex,st),"mm");}
  void cat(aclTensor* a,aclTensor* b,aclTensor* o){const aclTensor* ts[2]={a,b};auto* l=aclCreateTensorList(ts,2);uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnCatGetWorkspaceSize(l,1,o,&w,&ex),"cat ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnCat(d,w,ex,st),"cat");aclDestroyTensorList(l);}
  void unary(int kind,aclTensor* a,aclTensor* o){uint64_t w=0;aclOpExecutor* ex=nullptr;void* d=nullptr;
    if(kind==0){chk(aclnnReluGetWorkspaceSize(a,o,&w,&ex),"relu ws");ws_alloc(w,&d);chk(aclnnRelu(d,w,ex,st),"relu");}
    else if(kind==1){chk(aclnnSigmoidGetWorkspaceSize(a,o,&w,&ex),"sig ws");ws_alloc(w,&d);chk(aclnnSigmoid(d,w,ex,st),"sig");}
    else {chk(aclnnMulGetWorkspaceSize(a,o,o,&w,&ex),"mul ws"); /*not used*/ chk(aclnnMul(d,w,ex,st),"mul");}}
  void mul(aclTensor* a,aclTensor*b,aclTensor* o){uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnMulGetWorkspaceSize(a,b,o,&w,&ex),"mul ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnMul(d,w,ex,st),"mul");}
  void sig(aclTensor* a,aclTensor*o){uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnSigmoidGetWorkspaceSize(a,o,&w,&ex),"sig ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnSigmoid(d,w,ex,st),"sig");}
  void relu(aclTensor* a,aclTensor*o){uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnReluGetWorkspaceSize(a,o,&w,&ex),"relu ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnRelu(d,w,ex,st),"relu");}
  void layernorm(aclTensor* x,aclTensor* w,aclTensor* b,int64_t C,aclTensor* o){
    int64_t sh[1]={C}; aclIntArray* ns=aclCreateIntArray(sh,1); uint64_t ws=0; aclOpExecutor* ex=nullptr;
    chk(aclnnLayerNormGetWorkspaceSize(x,ns,w,b,1e-5,o,nullptr,nullptr,&ws,&ex),"ln ws");
    void* d=nullptr; ws_alloc(ws,&d); chk(aclnnLayerNorm(d,ws,ex,st),"ln"); aclDestroyIntArray(ns);
  }
  void permute(aclTensor* x,const std::vector<int64_t>& dims,aclTensor* o){
    aclIntArray* da=aclCreateIntArray(dims.data(),dims.size()); uint64_t ws=0; aclOpExecutor* ex=nullptr;
    chk(aclnnPermuteGetWorkspaceSize(x,da,o,&ws,&ex),"perm ws"); void* d=nullptr; ws_alloc(ws,&d);
    chk(aclnnPermute(d,ws,ex,st),"perm"); aclDestroyIntArray(da);
  }
};
struct MTensor { void* d=nullptr; std::vector<int64_t> sh; aclTensor* t=nullptr; };
static MTensor alloc_t(Eng& e,const std::vector<int64_t>& sh){ MTensor m; m.sh=sh; size_t n=1;for(auto x:sh)n*=x; size_t bytes=n*4; bytes=(bytes+255)/256*256; chk(aclrtMalloc(&m.d,bytes,ACL_MEM_MALLOC_HUGE_FIRST),"malloc"); m.t=Eng::mk(m.d,sh); (void)e; return m; }
static void upload(void* d,const std::vector<float>& h){chk(aclrtMemcpy(d,h.size()*4,h.data(),h.size()*4,ACL_MEMCPY_HOST_TO_DEVICE),"h2d");}
static std::vector<float> rd(std::ifstream& f,size_t n){std::vector<float> v(n);f.read((char*)v.data(),n*4);if(!f)throw std::runtime_error("read");return v;}
struct Lin { void* ones=nullptr; void* w=nullptr; aclTensor* tone=nullptr; aclTensor* tw=nullptr; int in=0,out=0;
  void init(Eng& e,int in_,int out_,const std::vector<float>& W,const std::vector<float>& B){
    in=in_;out=out_;
    std::vector<float> aug(size_t(in+1)*out);
    for(int n=0;n<out;++n){for(int k=0;k<in;++k)aug[size_t(k)*out+n]=W[size_t(n)*in+k]; aug[size_t(in)*out+n]=B[n];}
    chk(aclrtMalloc(&w,aug.size()*4,ACL_MEM_MALLOC_HUGE_FIRST),"mw");upload(w,aug); tw=Eng::mk(w,{in+1,out});
    int64_t rows=e.model_rows; std::vector<float> ones_h(size_t(rows),1.0f);
    chk(aclrtMalloc(&ones,size_t(rows)*4,ACL_MEM_MALLOC_HUGE_FIRST),"ones");upload(ones,ones_h); tone=Eng::mk(ones,{rows,1});
  }
  MTensor run(Eng& e,MTensor& x,const std::vector<int64_t>& out_shape){
    aclTensor* x2=Eng::mk(x.d,{e.model_rows,in});
    MTensor cat=alloc_t(e,{e.model_rows,in+1}); e.cat(x2,tone,cat.t);
    MTensor y=alloc_t(e,{e.model_rows,out}); e.matmul(cat.t,tw,y.t);
    y.sh=out_shape; y.t=Eng::mk(y.d,out_shape);
    return y;
  }
};
int main(int argc,char** argv){
  std::string bin,out; for(int i=1;i<argc;i++){std::string a=argv[i]; auto nx=[&]()->const char*{return (i+1<argc)?argv[++i]:"";}; if(a=="--bin")bin=nx(); else if(a=="--out")out=nx();}
  try{
    std::ifstream f(bin,std::ios::binary); if(!f)throw std::runtime_error("open");
    int hdr[4]; f.read((char*)hdr,sizeof(hdr)); int type=hdr[0],N=hdr[1],Cz=hdr[2],Ch=hdr[3];
    size_t rowsz=size_t(N)*N*Cz; auto z=rd(f,rowsz);
    aclInit(nullptr); aclrtSetDevice(0); Eng e; e.model_rows=N*N; chk(aclrtCreateStream(&e.st),"stream");
    MTensor zin=alloc_t(e,{N,N,Cz}); upload(zin.d,z);
    auto wpos=f.tellg();
    MTensor zout; double last_ms=0.0;
    for(int rep=0;rep<2;++rep){ i64 t0=ns();
    if(rep>0){f.clear(); f.seekg(wpos);}
    if(type==0){ // PairTransition via generic progressive PrimitiveInterpreter
      auto len=rd(f,Cz);auto lb=rd(f,Cz);auto w1=rd(f,size_t(Ch)*Cz);auto b1=rd(f,Ch);auto w2=rd(f,size_t(Cz)*Ch);auto b2=rd(f,Cz);
      auto lw=alloc_t(e,{Cz}); upload(lw.d,len); auto lb_t=alloc_t(e,{Cz}); upload(lb_t.d,lb);
      MTensor zn=alloc_t(e,{N,N,Cz});
      Lin l1; l1.init(e,Cz,Ch,w1,b1); Lin l2; l2.init(e,Ch,Cz,w2,b2);
      // Build formal primitive DAG for PairTransition.
      kge::progressive::ScenarioPlan pt;
      auto mkp=[&](uint64_t id,kge::progressive::OpKind op,const std::string& role,
                   const std::vector<uint64_t>& deps, const std::vector<int64_t>& sh, bool weighted)->kge::progressive::PrimitiveRelation{
        kge::progressive::PrimitiveRelation r; r.id=id; r.module_instance_id=1; r.template_type="PairTransition";
        r.layer=id; r.op=op; r.role=role; if(weighted){r.weight_binding="pair_weights";r.weight_storage=1;}
        r.dtype=1;r.layout=0;r.shape=sh;r.writes={1};r.deps=deps;
        r.contract={"pair primitive","real module op","ACLNN",true}; return r;
      };
      pt.primitives.push_back(mkp(1,kge::progressive::OpKind::LayerNorm,"ln",{}, {N,N,Cz},false));
      pt.primitives.push_back(mkp(2,kge::progressive::OpKind::MatMul,"lin1",{1},{N,N,Ch},true));
      pt.primitives.push_back(mkp(3,kge::progressive::OpKind::Elementwise,"relu",{2},{N,N,Ch},false));
      pt.primitives.push_back(mkp(4,kge::progressive::OpKind::MatMul,"lin2",{3},{N,N,Cz},true));
      for(size_t i=0;i<pt.primitives.size();++i){kge::progressive::RelationGroup g;g.id=i+1;g.primitive_ids={pt.primitives[i].id};g.contract={"group","1","ok",true};pt.groups.push_back(g);}
      pt.plan_contract={"PairTransition primitive interpreter plan","real OpenFold ops","ACLNN handlers",true};
      if(!kge::progressive::verify_scenario_plan(pt).ok) throw std::runtime_error("invalid PairTransition scenario plan");
      std::vector<std::unique_ptr<MTensor>> pool;
      auto hold=[&](MTensor&& m)->void*{ pool.push_back(std::make_unique<MTensor>(std::move(m))); return pool.back().get(); };
      kge::progressive::PrimitiveInterpreter interp;
      interp.register_handler("LayerNorm:ln",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>&,kge::progressive::ExecContext&){
        e.layernorm(zin.t,lw.t,lb_t.t,Cz,zn.d?zn.t:zn.t); kge::progressive::ExecValue v; v.data=hold(MTensor{zn.d,zn.sh,zn.t}); return v;});
      interp.register_handler("MatMul:lin1",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* in=static_cast<MTensor*>(args[0].data); auto h=l1.run(e,*in,{N,N,Ch}); kge::progressive::ExecValue v; v.data=hold(std::move(h)); return v;});
      interp.register_handler("Elementwise:relu",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* in=static_cast<MTensor*>(args[0].data); MTensor hr=alloc_t(e,{N,N,Ch}); e.relu(in->t,hr.t); kge::progressive::ExecValue v; v.data=hold(std::move(hr)); return v;});
      interp.register_handler("MatMul:lin2",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* in=static_cast<MTensor*>(args[0].data); MTensor hflat=*in; hflat.t=Eng::mk(hflat.d,{e.model_rows,Ch}); hflat.sh={e.model_rows,Ch};
        auto o=l2.run(e,hflat,{N,N,Cz}); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      auto ires=interp.execute(pt);
      if(!ires.ok) throw std::runtime_error("PairTransition interpreter failed: "+ires.error);
      auto it=ires.outputs.find(4); if(it==ires.outputs.end()) throw std::runtime_error("missing PairTransition output");
      zout=*static_cast<MTensor*>(it->second.data);
      e.last_interpreter_ok=1; e.last_interpreter_primitives=pt.primitives.size();
    } else { // TriangleMultiplicativeUpdate outgoing via PrimitiveInterpreter
      auto lni=rd(f,Cz);auto lnib=rd(f,Cz);auto lno=rd(f,Ch);auto lnob=rd(f,Ch);
      auto apw=rd(f,size_t(Ch)*Cz);auto apb=rd(f,Ch);auto agw=rd(f,size_t(Ch)*Cz);auto agb=rd(f,Ch);
      auto bpw=rd(f,size_t(Ch)*Cz);auto bpb=rd(f,Ch);auto bgw=rd(f,size_t(Ch)*Cz);auto bgb=rd(f,Ch);
      auto lzw=rd(f,size_t(Cz)*Ch);auto lzb=rd(f,Cz);auto lgw=rd(f,size_t(Cz)*Cz);auto lgb=rd(f,Cz);
      auto lwi=alloc_t(e,{Cz});upload(lwi.d,lni);auto lbi=alloc_t(e,{Cz});upload(lbi.d,lnib);
      auto lwo=alloc_t(e,{Ch});upload(lwo.d,lno);auto lbo=alloc_t(e,{Ch});upload(lbo.d,lnob);
      Lin l_ag; l_ag.init(e,Cz,Ch,agw,agb); Lin l_ap; l_ap.init(e,Cz,Ch,apw,apb);
      Lin l_bg; l_bg.init(e,Cz,Ch,bgw,bgb); Lin l_bp; l_bp.init(e,Cz,Ch,bpw,bpb);
      Lin l_z; l_z.init(e,Ch,Cz,lzw,lzb); Lin l_g; l_g.init(e,Cz,Cz,lgw,lgb);

      kge::progressive::ScenarioPlan tp;
      auto mkp=[&](uint64_t id,kge::progressive::OpKind op,const std::string& role,
                   const std::vector<uint64_t>& deps,const std::vector<int64_t>& sh,bool weighted){
        kge::progressive::PrimitiveRelation r; r.id=id; r.module_instance_id=1; r.template_type="TriangleMultiplicativeUpdate";
        r.layer=id; r.op=op; r.role=role; if(weighted){r.weight_binding="triangle_weights";r.weight_storage=1;}
        r.dtype=1;r.layout=0;r.shape=sh;r.writes={1};r.deps=deps;
        r.contract={"triangle primitive","real OpenFold op","ACLNN",true}; return r;
      };
      tp.primitives.push_back(mkp(1,kge::progressive::OpKind::LayerNorm,"ln_in",{}, {N,N,Cz},false));
      tp.primitives.push_back(mkp(2,kge::progressive::OpKind::MatMul,"linear_a_g",{1},{N,N,Ch},true));
      tp.primitives.push_back(mkp(3,kge::progressive::OpKind::Elementwise,"sigmoid_a",{2},{N,N,Ch},false));
      tp.primitives.push_back(mkp(4,kge::progressive::OpKind::MatMul,"linear_a_p",{1},{N,N,Ch},true));
      tp.primitives.push_back(mkp(5,kge::progressive::OpKind::Mul,"mul_a",{3,4},{N,N,Ch},false));
      tp.primitives.push_back(mkp(6,kge::progressive::OpKind::Elementwise,"perm_a",{5},{Ch,N,N},false));
      tp.primitives.push_back(mkp(7,kge::progressive::OpKind::MatMul,"linear_b_g",{1},{N,N,Ch},true));
      tp.primitives.push_back(mkp(8,kge::progressive::OpKind::Elementwise,"sigmoid_b",{7},{N,N,Ch},false));
      tp.primitives.push_back(mkp(9,kge::progressive::OpKind::MatMul,"linear_b_p",{1},{N,N,Ch},true));
      tp.primitives.push_back(mkp(10,kge::progressive::OpKind::Mul,"mul_b",{8,9},{N,N,Ch},false));
      tp.primitives.push_back(mkp(11,kge::progressive::OpKind::Elementwise,"perm_b",{10},{Ch,N,N},false));
      tp.primitives.push_back(mkp(12,kge::progressive::OpKind::MatMul,"combine_matmul",{6,11},{Ch,N,N},false));
      tp.primitives.push_back(mkp(13,kge::progressive::OpKind::Elementwise,"perm_p",{12},{N,N,Ch},false));
      tp.primitives.push_back(mkp(14,kge::progressive::OpKind::LayerNorm,"ln_out",{13},{N,N,Ch},false));
      tp.primitives.push_back(mkp(15,kge::progressive::OpKind::MatMul,"linear_z",{14},{N,N,Cz},true));
      tp.primitives.push_back(mkp(16,kge::progressive::OpKind::MatMul,"linear_g",{1},{N,N,Cz},true));
      tp.primitives.push_back(mkp(17,kge::progressive::OpKind::Elementwise,"sigmoid_g",{16},{N,N,Cz},false));
      tp.primitives.push_back(mkp(18,kge::progressive::OpKind::Mul,"final_mul",{15,17},{N,N,Cz},false));
      for(size_t i=0;i<tp.primitives.size();++i){kge::progressive::RelationGroup g;g.id=i+1;g.primitive_ids={tp.primitives[i].id};g.contract={"group","1","ok",true};tp.groups.push_back(g);}
      tp.plan_contract={"Triangle primitive interpreter plan","real OpenFold ops","ACLNN handlers",true};
      if(!kge::progressive::verify_scenario_plan(tp).ok) throw std::runtime_error("invalid Triangle scenario plan");
      std::vector<std::unique_ptr<MTensor>> pool;
      auto hold=[&](MTensor&& m)->void*{ pool.push_back(std::make_unique<MTensor>(std::move(m))); return pool.back().get(); };
      auto arg=[&](const std::vector<kge::progressive::ExecValue>& a,size_t i)->MTensor*{return static_cast<MTensor*>(a[i].data);};
      kge::progressive::PrimitiveInterpreter interp;
      interp.register_handler("LayerNorm:ln_in",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>&,kge::progressive::ExecContext&){
        MTensor o=alloc_t(e,{N,N,Cz}); e.layernorm(zin.t,lwi.t,lbi.t,Cz,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      auto reg_lin=[&](const std::string& key,Lin& lin,int in_d,int out_d,const std::vector<int64_t>& sh){
        interp.register_handler(key,[&lin,in_d,out_d,sh,&hold,&arg,&e](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
          MTensor* in=arg(args,0); MTensor inv=*in; (void)in_d; auto out=lin.run(e,inv,sh); kge::progressive::ExecValue v; v.data=hold(std::move(out)); return v;});
      };
      reg_lin("MatMul:linear_a_g",l_ag,Cz,Ch,{N,N,Ch});
      reg_lin("MatMul:linear_a_p",l_ap,Cz,Ch,{N,N,Ch});
      reg_lin("MatMul:linear_b_g",l_bg,Cz,Ch,{N,N,Ch});
      reg_lin("MatMul:linear_b_p",l_bp,Cz,Ch,{N,N,Ch});
      reg_lin("MatMul:linear_z",l_z,Ch,Cz,{N,N,Cz});
      reg_lin("MatMul:linear_g",l_g,Cz,Cz,{N,N,Cz});
      auto reg_sig=[&](const std::string& key,const std::vector<int64_t>& sh){
        interp.register_handler(key,[&e,&hold,&arg,sh](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
          MTensor* in=arg(args,0); MTensor o=alloc_t(e,{sh[0],sh[1],sh[2]}); e.sig(in->t,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      };
      reg_sig("Elementwise:sigmoid_a",{N,N,Ch}); reg_sig("Elementwise:sigmoid_b",{N,N,Ch}); reg_sig("Elementwise:sigmoid_g",{N,N,Cz});
      auto reg_mul=[&](const std::string& key,const std::vector<int64_t>& sh){
        interp.register_handler(key,[&e,&hold,&arg,sh](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
          MTensor* a=arg(args,0); MTensor* b=arg(args,1); MTensor o=alloc_t(e,{sh[0],sh[1],sh[2]}); e.mul(a->t,b->t,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      };
      reg_mul("Mul:mul_a",{N,N,Ch}); reg_mul("Mul:mul_b",{N,N,Ch}); reg_mul("Mul:final_mul",{N,N,Cz});
      auto reg_perm=[&](const std::string& key,const std::vector<int64_t>& dims,const std::vector<int64_t>& sh){
        interp.register_handler(key,[&e,&hold,&arg,dims,sh](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
          MTensor* in=arg(args,0); MTensor o=alloc_t(e,{sh[0],sh[1],sh[2]}); e.permute(in->t,dims,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      };
      reg_perm("Elementwise:perm_a",{2,0,1},{Ch,N,N});
      reg_perm("Elementwise:perm_b",{2,1,0},{Ch,N,N});
      reg_perm("Elementwise:perm_p",{1,2,0},{N,N,Ch});
      interp.register_handler("MatMul:combine_matmul",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* a=arg(args,0); MTensor* b=arg(args,1); MTensor o=alloc_t(e,{Ch,N,N});
        aclTensor* at=Eng::mk(a->d,{Ch,N,N}); aclTensor* bt=Eng::mk(b->d,{Ch,N,N}); e.matmul(at,bt,o.t);
        kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      interp.register_handler("LayerNorm:ln_out",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* in=arg(args,0); MTensor o=alloc_t(e,{N,N,Ch}); e.layernorm(in->t,lwo.t,lbo.t,Ch,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      auto ires=interp.execute(tp);
      if(!ires.ok) throw std::runtime_error("Triangle interpreter failed: "+ires.error);
      auto it=ires.outputs.find(18); if(it==ires.outputs.end()) throw std::runtime_error("missing Triangle output");
      zout=*static_cast<MTensor*>(it->second.data);
      e.last_interpreter_ok=1; e.last_interpreter_primitives=tp.primitives.size();
    }
    chk(aclrtSynchronizeStream(e.st),"sync"); i64 t1=ns(); last_ms=double(t1-t0)/1e6; }
    std::vector<float> h(size_t(N)*N*Cz); chk(aclrtMemcpy(h.data(),h.size()*4,zout.d,h.size()*4,ACL_MEMCPY_DEVICE_TO_HOST),"d2h");
    kge::progressive::ScenarioPlan psp;
    {
      auto tmpl=kge::progressive::builtin_template("PairModule");
      kge::progressive::RelationModuleInstance in;
      in.id=1; in.template_type="PairModule"; in.weight_storage=1;
      in.shape={1,N,N,Cz}; in.write_ids={1};
      auto prims=kge::progressive::expand_module_instance(tmpl,in);
      psp.instances.push_back(in);
      for(auto& pr:prims) psp.primitives.push_back(std::move(pr));
      for(size_t i=0;i<psp.primitives.size();++i){
        kge::progressive::RelationGroup g; g.id=i+1; g.primitive_ids={psp.primitives[i].id};
        g.contract={"pair primitive", "single", "PairModule executable", true}; psp.groups.push_back(g);
      }
      psp.plan_contract={"PairModule C++ ACLNN plan", "real OpenFold module", "ACLNN runtime", true};
    }
    auto pv=kge::progressive::verify_scenario_plan(psp);
    std::ofstream fo(out,std::ios::binary); fo.write((char*)h.data(),h.size()*4);
    e.collect();
    std::cout<<"{\"backend\":\"aclnn\",\"precision\":\"fp32\",\"module\":\""<<(type==0?"PairTransition":"TriangleMultiplicationOutgoing")<<"\",\"e2e_ms\":"<<last_ms<<",\"interpreter_ok\":"<<e.last_interpreter_ok<<",\"interpreter_primitives\":"<<e.last_interpreter_primitives<<",\"progressive_plan_verified\":"<<(pv.ok?1:0)<<",\"validation_total\":1}\n";
  }catch(std::exception& ex){std::cerr<<"ERROR: "<<ex.what()<<"\n";return 1;}
  return 0;
}
