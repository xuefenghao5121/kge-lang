#include "aclnn_primitive_backend.hpp"
#include "openfold_evoformer_small_handlers.hpp"
#include "openfold_attention_plan.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
using namespace kge::aclnn;

int main(int argc,char**argv){
  std::string bin,out; for(int i=1;i<argc;++i){std::string a=argv[i];auto nx=[&]()->const char*{return(i+1<argc)?argv[++i]:"";};if(a=="--bin")bin=nx();else if(a=="--out")out=nx();}
  if(bin.empty()||out.empty()){std::cerr<<"usage: --bin in --out out\n";return 2;}
  try{
    std::ifstream f(bin,std::ios::binary); if(!f) throw std::runtime_error("open bin");
    int hdr[4]; f.read((char*)hdr,sizeof(hdr)); int B=hdr[0],N=hdr[1],C=hdr[2],Ch=hdr[3];
    auto z=rd(f,size_t(B)*N*N*C);
    auto mask=rd(f,size_t(B)*N*N);
    auto l0g=rd(f,C); auto l0b=rd(f,C); auto l1g=rd(f,C); auto l1b=rd(f,C);
    auto qw=rd(f,size_t(C)*C); auto kw=rd(f,size_t(C)*C); auto vw=rd(f,size_t(C)*C);
    auto ow=rd(f,size_t(C)*C); auto ob=rd(f,C);
    auto f1w=rd(f,size_t(Ch)*C); auto f1b=rd(f,Ch);
    auto f2w=rd(f,size_t(C)*Ch); auto f2b=rd(f,C);
    for(auto& v:qw) v*=1.0f/std::sqrt(float(C));
    aclInit(nullptr); aclrtSetDevice(0);
    Eng e; e.model_rows=size_t(B)*N*N; chk(aclrtCreateStream(&e.st),"stream");
    MTensor zin=alloc_t(e,{B,N,N,C}); upload(zin.d,z);
    MTensor g0=alloc_t(e,{C}); upload(g0.d,l0g); MTensor b0=alloc_t(e,{C}); upload(b0.d,l0b);
    MTensor g1=alloc_t(e,{C}); upload(g1.d,l1g); MTensor b1=alloc_t(e,{C}); upload(b1.d,l1b);
    std::vector<float> zero_h(size_t(C),0.0f);
    Lin q,k,v,o,fc1,fc2;
    q.init(e,C,C,qw,zero_h); k.init(e,C,C,kw,zero_h); v.init(e,C,C,vw,zero_h);
    o.init(e,C,C,ow,ob); fc1.init(e,C,Ch,f1w,f1b); fc2.init(e,Ch,C,f2w,f2b);
    std::vector<float> mb_h(size_t(B)*N*N*N, 0.0f);
    for(int b=0;b<B;++b) for(int i=0;i<N;++i) for(int j=0;j<N;++j) {
      float bias=1e9f*(mask[(size_t(b)*N+i)*N+j]-1.0f);
      for(int q=0;q<N;++q) mb_h[((size_t(b)*N+i)*N+q)*N+j]=bias;
    }
    MTensor mask_bias=alloc_t(e,{B*N,N,N}); upload(mask_bias.d,mb_h);
    std::vector<std::unique_ptr<MTensor>> pool;
    kge::progressive::HandlerRegistry reg;
    EvoformerSmallContext ctx{e,zin,&mask_bias,g0,b0,g1,b1,q,k,v,o,fc1,fc2,B,N,C,Ch,pool};
    bind_evoformer_small_handlers(reg,ctx);
    auto t0=std::chrono::high_resolution_clock::now();
    auto sp=kge::ai4s::build_evoformer_small_stack_scenario(B,N,C,Ch);
    auto miss=reg.missing_for(sp);
    if(!miss.empty()) throw std::runtime_error("missing handler: "+miss[0]);
    kge::progressive::PrimitiveInterpreter interp; reg.install(interp);
    auto ir=interp.execute(sp);
    if(!ir.ok) throw std::runtime_error("interpreter failed: "+ir.error);
    uint64_t out_id=0; for(size_t i=0;i<sp.primitives.size();++i) if(sp.primitives[i].role=="res2") out_id=(1ULL<<16)|(i+1);
    auto it=ir.outputs.find(out_id); if(it==ir.outputs.end()) throw std::runtime_error("missing res2 output");
    MTensor zout=*static_cast<MTensor*>(it->second.data);
    chk(aclrtSynchronizeStream(e.st),"sync");
    auto t1=std::chrono::high_resolution_clock::now();
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    size_t n=size_t(B)*N*N*C; std::vector<float> h(n);
    chk(aclrtMemcpy(h.data(),n*4,zout.d,n*4,ACL_MEMCPY_DEVICE_TO_HOST),"d2h");
    std::ofstream fo(out,std::ios::binary); fo.write((char*)h.data(),h.size()*4);
    std::cout<<"{\"backend\":\"aclnn\",\"module\":\"EvoformerSmallStack\",\"B\":"<<B<<",\"N\":"<<N<<",\"C\":"<<C<<",\"Ch\":"<<Ch<<",\"interpreter_ok\":1,\"interpreter_primitives\":"<<sp.primitives.size()<<",\"registered_handlers\":"<<reg.size()<<",\"e2e_ms\":"<<ms<<"}\n";
    e.collect();
  }catch(std::exception& ex){std::cerr<<"ERROR: "<<ex.what()<<"\n";return 1;}
  return 0;
}
