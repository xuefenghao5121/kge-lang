#include "aclnn_primitive_backend.hpp"
#include "openfold_attention_handlers.hpp"
#include "openfold_attention_linear_handlers.hpp"
#include "openfold_attention_shape_handlers.hpp"
#include "openfold_attention_matmul_handlers.hpp"
#include "openfold_attention_mask_input.hpp"
#include "openfold_attention_plan.hpp"
#include <fstream>
#include <iostream>
using namespace kge::aclnn;

static std::vector<float> mat_w(int n, float s) {
  std::vector<float> w(size_t(n)*n);
  for (int i=0;i<n;++i) for (int j=0;j<n;++j) w[size_t(i)*n+j]=s*(i*n+j+1);
  return w;
}

int main(int argc, char** argv) {
  std::string out;
  for (int i=1;i<argc;++i) if (std::string(argv[i])=="--out" && i+1<argc) out=argv[++i];
  if (out.empty()) { std::cerr<<"usage: --out file\n"; return 2; }
  const int B=1,H=1,N=1,D=4,C=4;
  try {
    aclInit(nullptr); aclrtSetDevice(0);
    Eng e; e.model_rows=B*N*N; chk(aclrtCreateStream(&e.st),"stream");
    std::vector<float> z(C);
    for (int i=0;i<C;++i) z[i]=0.1f*(i+1);
    MTensor zin=alloc_t(e,{B,N,N,C}); upload(zin.d,z);
    std::vector<float> gamma(C,1.0f), beta(C,0.0f);
    MTensor lg=alloc_t(e,{C}); upload(lg.d,gamma);
    MTensor lb=alloc_t(e,{C}); upload(lb.d,beta);
    auto qw=mat_w(C,0.01f), kw=mat_w(C,0.02f), vw=mat_w(C,0.03f), ow=mat_w(C,0.01f);
    std::vector<float> qb(C,0.01f), kb(C,0.02f), vb(C,0.03f), ob(C,0.04f);
    Lin qlin,klin,vlin,olin;
    qlin.init(e,C,C,qw,qb); klin.init(e,C,C,kw,kb);
    vlin.init(e,C,C,vw,vb); olin.init(e,C,C,ow,ob);
    std::vector<float> maskh=std::vector<float>(B*N*N,1.0f);
    MTensor mask=alloc_t(e,{B,N,N}); upload(mask.d,maskh);
    std::vector<std::unique_ptr<MTensor>> pool;
    kge::progressive::HandlerRegistry reg;
    AttentionLinearContext lc{e,zin,lg,lb,qlin,klin,vlin,olin,B,H,N,D,C,pool};
    AttentionShapeContext sc{e,B,H,N,D,C,pool};
    AttentionMatmulContext mc{e,1.0f/std::sqrt(float(D)),pool};
    AttentionMaskInputContext mic; mic.mask=&mask;
    bind_attention_linear_handlers(reg,lc);
    bind_attention_shape_handlers(reg,sc);
    bind_attention_matmul_handlers(reg,mc);
    bind_triangle_attention_mask_handler(reg,e,B,H,N,maskh,-1e30f,pool);
    bind_attention_mask_input_handler(reg,mic);
    auto sp=kge::ai4s::build_triangle_attention_scenario(B,H,N,D,C);
    auto miss=reg.missing_for(sp);
    if (!miss.empty()) throw std::runtime_error("missing handler: "+miss[0]);
    kge::progressive::PrimitiveInterpreter interp; reg.install(interp);
    auto ir=interp.execute(sp);
    if (!ir.ok) throw std::runtime_error("interpreter failed: "+ir.error);
    auto it=ir.outputs.find((1ULL<<16)|16ULL);
    if (it==ir.outputs.end()) throw std::runtime_error("missing output");
    MTensor zout=*static_cast<MTensor*>(it->second.data);
    chk(aclrtSynchronizeStream(e.st),"sync");
    std::vector<float> h(C); chk(aclrtMemcpy(h.data(),C*4,zout.d,C*4,ACL_MEMCPY_DEVICE_TO_HOST),"d2h");
    std::ofstream fo(out,std::ios::binary); fo.write((char*)h.data(),h.size()*4);
    std::cout<<"{\"backend\":\"aclnn\",\"module\":\"TriangleAttention\",\"slice\":1,\"B\":"<<B<<",\"H\":"<<H<<",\"N\":"<<N<<",\"D\":"<<D<<",\"C\":"<<C<<",\"interpreter_ok\":1,\"interpreter_primitives\":"<<sp.primitives.size()<<",\"registered_handlers\":"<<reg.size()<<"}\n";
    e.collect();
  } catch(std::exception& ex) { std::cerr<<"ERROR: "<<ex.what()<<"\n"; return 1; }
  return 0;
}
