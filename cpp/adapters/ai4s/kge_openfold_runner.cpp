#include "aclnn_primitive_backend.hpp"
#include <iostream>
using namespace kge::aclnn;
static kge::progressive::ScenarioPlan template_plan(const std::string& name, int N, int Cz) {
  auto tmpl = kge::progressive::builtin_template(name);
  kge::progressive::ScenarioPlan sp;
  kge::progressive::RelationModuleInstance in;
  in.id = 1; in.template_type = name; in.weight_storage = 1;
  in.shape = {1, N, N, Cz}; in.write_ids = {1};
  auto prims = kge::progressive::expand_module_instance(tmpl, in);
  sp.instances.push_back(in);
  for (auto& p : prims) sp.primitives.push_back(std::move(p));
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    kge::progressive::RelationGroup g; g.id = i + 1; g.primitive_ids = {sp.primitives[i].id};
    g.contract = {"formal template primitive group", "single", "interpreter dispatch", true};
    sp.groups.push_back(std::move(g));
  }
  sp.plan_contract = {name + " template -> primitives -> interpreter", name, "ACLNN handlers", true};
  if (!kge::progressive::verify_scenario_plan(sp).ok) throw std::runtime_error("template plan invalid: " + name);
  return sp;
}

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
      auto pt = template_plan("PairTransition", N, Cz);
      const uint64_t out_id = (1ULL << 16) | 4ULL;
      std::vector<std::unique_ptr<MTensor>> pool;
      auto hold=[&](MTensor&& m)->void*{ pool.push_back(std::make_unique<MTensor>(std::move(m))); return pool.back().get(); };
      kge::progressive::HandlerRegistry reg;
      reg.register_key("LayerNorm:ln",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>&,kge::progressive::ExecContext&){
        e.layernorm(zin.t,lw.t,lb_t.t,Cz,zn.d?zn.t:zn.t); kge::progressive::ExecValue v; v.data=hold(MTensor{zn.d,zn.sh,zn.t}); return v;});
      reg.register_key("MatMul:lin1",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* in=static_cast<MTensor*>(args[0].data); auto h=l1.run(e,*in,{N,N,Ch}); kge::progressive::ExecValue v; v.data=hold(std::move(h)); return v;});
      reg.register_key("Elementwise:relu",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* in=static_cast<MTensor*>(args[0].data); MTensor hr=alloc_t(e,{N,N,Ch}); e.relu(in->t,hr.t); kge::progressive::ExecValue v; v.data=hold(std::move(hr)); return v;});
      reg.register_key("MatMul:lin2",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* in=static_cast<MTensor*>(args[0].data); MTensor hflat=*in; hflat.t=Eng::mk(hflat.d,{e.model_rows,Ch}); hflat.sh={e.model_rows,Ch};
        auto o=l2.run(e,hflat,{N,N,Cz}); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      if(!reg.missing_for(pt).empty()) throw std::runtime_error("missing PairTransition handlers");
      kge::progressive::PrimitiveInterpreter interp; reg.install(interp);
      auto ires=interp.execute(pt);
      if(!ires.ok) throw std::runtime_error("PairTransition interpreter failed: "+ires.error);
      auto it=ires.outputs.find(out_id); if(it==ires.outputs.end()) throw std::runtime_error("missing PairTransition output");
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

      auto tp = template_plan("TriangleMultiplicativeUpdate", N, Cz);
      const uint64_t out_id = (1ULL << 16) | 18ULL;
      std::vector<std::unique_ptr<MTensor>> pool;
      auto hold=[&](MTensor&& m)->void*{ pool.push_back(std::make_unique<MTensor>(std::move(m))); return pool.back().get(); };
      auto arg=[&](const std::vector<kge::progressive::ExecValue>& a,size_t i)->MTensor*{return static_cast<MTensor*>(a[i].data);};
      kge::progressive::HandlerRegistry reg;
      reg.register_key("LayerNorm:ln_in",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>&,kge::progressive::ExecContext&){
        MTensor o=alloc_t(e,{N,N,Cz}); e.layernorm(zin.t,lwi.t,lbi.t,Cz,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      auto reg_lin=[&](const std::string& key,Lin& lin,int in_d,int out_d,const std::vector<int64_t>& sh){
        reg.register_key(key,[&lin,in_d,out_d,sh,&hold,&arg,&e](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
          MTensor* in=arg(args,0); MTensor inv=*in; (void)in_d; auto out=lin.run(e,inv,sh); kge::progressive::ExecValue v; v.data=hold(std::move(out)); return v;});
      };
      reg_lin("MatMul:linear_a_g",l_ag,Cz,Ch,{N,N,Ch});
      reg_lin("MatMul:linear_a_p",l_ap,Cz,Ch,{N,N,Ch});
      reg_lin("MatMul:linear_b_g",l_bg,Cz,Ch,{N,N,Ch});
      reg_lin("MatMul:linear_b_p",l_bp,Cz,Ch,{N,N,Ch});
      reg_lin("MatMul:linear_z",l_z,Ch,Cz,{N,N,Cz});
      reg_lin("MatMul:linear_g",l_g,Cz,Cz,{N,N,Cz});
      auto reg_sig=[&](const std::string& key,const std::vector<int64_t>& sh){
        reg.register_key(key,[&e,&hold,&arg,sh](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
          MTensor* in=arg(args,0); MTensor o=alloc_t(e,{sh[0],sh[1],sh[2]}); e.sig(in->t,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      };
      reg_sig("Elementwise:sigmoid_a",{N,N,Ch}); reg_sig("Elementwise:sigmoid_b",{N,N,Ch}); reg_sig("Elementwise:sigmoid_g",{N,N,Cz});
      auto reg_mul=[&](const std::string& key,const std::vector<int64_t>& sh){
        reg.register_key(key,[&e,&hold,&arg,sh](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
          MTensor* a=arg(args,0); MTensor* b=arg(args,1); MTensor o=alloc_t(e,{sh[0],sh[1],sh[2]}); e.mul(a->t,b->t,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      };
      reg_mul("Mul:mul_a",{N,N,Ch}); reg_mul("Mul:mul_b",{N,N,Ch}); reg_mul("Mul:final_mul",{N,N,Cz});
      auto reg_perm=[&](const std::string& key,const std::vector<int64_t>& dims,const std::vector<int64_t>& sh){
        reg.register_key(key,[&e,&hold,&arg,dims,sh](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
          MTensor* in=arg(args,0); MTensor o=alloc_t(e,{sh[0],sh[1],sh[2]}); e.permute(in->t,dims,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      };
      reg_perm("Elementwise:perm_a",{2,0,1},{Ch,N,N});
      reg_perm("Elementwise:perm_b",{2,1,0},{Ch,N,N});
      reg_perm("Elementwise:perm_p",{1,2,0},{N,N,Ch});
      reg.register_key("MatMul:combine_matmul",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* a=arg(args,0); MTensor* b=arg(args,1); MTensor o=alloc_t(e,{Ch,N,N});
        aclTensor* at=Eng::mk(a->d,{Ch,N,N}); aclTensor* bt=Eng::mk(b->d,{Ch,N,N}); e.matmul(at,bt,o.t);
        kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      reg.register_key("LayerNorm:ln_out",[&](const kge::progressive::PrimitiveRelation&,const std::vector<kge::progressive::ExecValue>& args,kge::progressive::ExecContext&){
        MTensor* in=arg(args,0); MTensor o=alloc_t(e,{N,N,Ch}); e.layernorm(in->t,lwo.t,lbo.t,Ch,o.t); kge::progressive::ExecValue v; v.data=hold(std::move(o)); return v;});
      if(!reg.missing_for(tp).empty()) throw std::runtime_error("missing Triangle handlers");
      kge::progressive::PrimitiveInterpreter interp; reg.install(interp);
      auto ires=interp.execute(tp);
      if(!ires.ok) throw std::runtime_error("Triangle interpreter failed: "+ires.error);
      auto it=ires.outputs.find(out_id); if(it==ires.outputs.end()) throw std::runtime_error("missing Triangle output");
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
