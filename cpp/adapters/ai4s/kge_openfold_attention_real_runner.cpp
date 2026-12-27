#include "aclnn_primitive_backend.hpp"
#include "openfold_triangle_attention_real_handlers.hpp"
#include "openfold_attention_plan.hpp"
#include "openfold_triangle_attention_direct.hpp"
#include <fstream>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <vector>
using namespace kge::aclnn;

int main(int argc, char** argv) {
  std::string bin, out; int warmup=2, iters=5; bool direct=false;
  for (int i=1;i<argc;++i) {
    std::string a=argv[i]; auto nx=[&]()->const char*{return (i+1<argc)?argv[++i]:"";};
    if (a=="--bin") bin=nx(); else if (a=="--out") out=nx();
    else if (a=="--warmup") warmup=std::stoi(nx());
    else if (a=="--iters") iters=std::stoi(nx());
    else if (a=="--direct") direct=true;
  }
  if (bin.empty()||out.empty()) { std::cerr<<"usage: --bin in --out out\n"; return 2; }
  try {
    std::ifstream f(bin,std::ios::binary); if(!f) throw std::runtime_error("open bin");
    int hdr[5]; f.read((char*)hdr,sizeof(hdr));
    int B=hdr[0],N=hdr[1],C=hdr[2],H=hdr[3],D=hdr[4];
    auto z=rd(f,size_t(B)*N*N*C);
    auto mask=rd(f,size_t(B)*N*N);
    auto lng=rd(f,C); auto lnb=rd(f,C);
    auto tw=rd(f,size_t(H)*C);
    auto qw=rd(f,size_t(H*D)*C); auto kw=rd(f,size_t(H*D)*C); auto vw=rd(f,size_t(H*D)*C);
    for (auto& v : qw) v *= 1.0f / std::sqrt(float(D));
    auto gw=rd(f,size_t(H*D)*C); auto gb=rd(f,H*D);
    auto ow=rd(f,size_t(C)*H*D); auto ob=rd(f,C);
    aclInit(nullptr); aclrtSetDevice(0);
    Eng e; e.model_rows=size_t(B)*N*N; chk(aclrtCreateStream(&e.st),"stream");
    MTensor zin=alloc_t(e,{B,N,N,C}); upload(zin.d,z);
    MTensor lg=alloc_t(e,{C}); upload(lg.d,lng);
    MTensor lb=alloc_t(e,{C}); upload(lb.d,lnb);
    std::vector<float> zero_h(size_t(H*D),0.0f), zero_t(size_t(H),0.0f);
    Lin tri,q,k,v,g,o;
    tri.init(e,C,H,tw,zero_t);
    q.init(e,C,H*D,qw,zero_h); k.init(e,C,H*D,kw,zero_h); v.init(e,C,H*D,vw,zero_h);
    g.init(e,C,H*D,gw,gb); o.init(e,H*D,C,ow,ob);
    MTensor mask_bias=make_openfold_mask_bias(e,mask,B,N);
    std::vector<std::unique_ptr<MTensor>> pool;
    kge::progressive::HandlerRegistry reg;
    RealTriangleAttentionContext ctx{e,zin,lg,lb,&mask_bias,tri,q,k,v,g,o,B,H,N,D,C,pool};
    bind_real_triangle_attention_handlers(reg,ctx);
    auto sp=kge::ai4s::build_openfold_triangle_attention_scenario(B,H,N,D,C);
    auto miss=reg.missing_for(sp);
    if(!miss.empty()) throw std::runtime_error("missing handler: "+miss[0]);
    uint64_t out_id=0;
    for(size_t i=0;i<sp.primitives.size();++i) if(sp.primitives[i].role=="out") out_id=(1ULL<<16)|(i+1);
    kge::progressive::PrimitiveInterpreter interp; if(!direct) reg.install(interp);
    struct RunStat{double exec=0,sync=0,total=0;MTensor* out=nullptr;};
    auto run_once=[&]()->RunStat{
      auto t0=std::chrono::high_resolution_clock::now();
      MTensor* out_ptr=nullptr;
      if(direct) { out_ptr=run_direct_triangle_attention(ctx); }
      else {
        auto ir=interp.execute(sp);
        if(!ir.ok) throw std::runtime_error("interpreter failed: "+ir.error);
        auto it=ir.outputs.find(out_id);
        if(it==ir.outputs.end()) throw std::runtime_error("missing out output");
        out_ptr=static_cast<MTensor*>(it->second.data);
      }
      auto t1=std::chrono::high_resolution_clock::now();
      chk(aclrtSynchronizeStream(e.st),"sync");
      auto t2=std::chrono::high_resolution_clock::now();
      e.collect();
      RunStat rs; rs.exec=std::chrono::duration<double,std::milli>(t1-t0).count();
      rs.sync=std::chrono::duration<double,std::milli>(t2-t1).count();
      rs.total=rs.exec+rs.sync; rs.out=out_ptr; return rs;
    };
    auto cold=run_once();
    MTensor* last_out=cold.out;
    for(int w=0;w<warmup;++w) last_out=run_once().out;
    std::vector<double> steady,steady_exec,steady_sync;
    for(int it=0;it<iters;++it){auto r=run_once();last_out=r.out;steady.push_back(r.total);steady_exec.push_back(r.exec);steady_sync.push_back(r.sync);}
    std::sort(steady.begin(),steady.end()); std::sort(steady_exec.begin(),steady_exec.end()); std::sort(steady_sync.begin(),steady_sync.end());
    auto medv=[](const std::vector<double>& v){return v.size()%2?v[v.size()/2]:0.5*(v[v.size()/2-1]+v[v.size()/2]);};
    double min_ms=steady.front(); double med_ms=medv(steady);
    double med_exec=medv(steady_exec), med_sync=medv(steady_sync);
    MTensor zout=*last_out;
    size_t n=size_t(B)*N*N*C; std::vector<float> h(n);
    chk(aclrtMemcpy(h.data(),n*4,zout.d,n*4,ACL_MEMCPY_DEVICE_TO_HOST),"d2h");
    std::ofstream fo(out,std::ios::binary); fo.write((char*)h.data(),h.size()*4);
    std::cout<<"{\"backend\":\"aclnn\",\"module\":\"OpenFoldTriangleAttention\",\"slice\":2,\"B\":"<<B<<",\"H\":"<<H<<",\"N\":"<<N<<",\"D\":"<<D<<",\"C\":"<<C
    <<",\"interpreter_ok\":1,\"interpreter_primitives\":"<<sp.primitives.size()<<",\"registered_handlers\":"<<(direct?0:reg.size())
    <<",\"path\":\""<<(direct?"aclnn_direct_baseline":"kge_aclnn_interpreter")<<"\""
    <<",\"cold_ms\":"<<cold.total<<",\"cold_execute_ms\":"<<cold.exec<<",\"cold_sync_ms\":"<<cold.sync
    <<",\"steady_execute_median_ms\":"<<med_exec<<",\"steady_sync_median_ms\":"<<med_sync<<",\"steady_median_ms\":"<<med_ms<<",\"steady_min_ms\":"<<min_ms
    <<",\"warmup_iters\":"<<warmup<<",\"steady_iters\":"<<iters<<",\"e2e_ms\":"<<med_ms<<"}\n";
    e.collect();
  } catch(std::exception& ex) { std::cerr<<"ERROR: "<<ex.what()<<"\n"; return 1; }
  return 0;
}
