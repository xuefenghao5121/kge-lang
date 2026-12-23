#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_matmul.h"
#include "aclnn_silu.h"
#include "aclnn_cat.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "progressive_adapter.hpp"
using i64 = int64_t;
static void chk(int r, const char* w) { if (r) throw std::runtime_error(std::string(w) + " ret=" + std::to_string(r)); }
static i64 ns() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return i64(t.tv_sec) * 1000000000LL + t.tv_nsec; }
static aclTensor* mk(void* p, i64 r, i64 c) {
  int64_t sh[2] = {r, c}; int64_t st[2] = {c, 1};
  return aclCreateTensor(sh, 2, ACL_FLOAT, st, 0, ACL_FORMAT_ND, sh, 2, p);
}
static void matmul_async(aclrtStream stream, aclTensor* a, aclTensor* b, aclTensor* c,
                         std::vector<void*>& ws_bufs) {
  uint64_t ws = 0; aclOpExecutor* ex = nullptr;
  chk(aclnnMatmulGetWorkspaceSize(a, b, c, 0, &ws, &ex), "matmul ws");
  void* dws = nullptr;
  if (ws) { chk(aclrtMalloc(&dws, ws, ACL_MEM_MALLOC_HUGE_FIRST), "matmul malloc ws"); ws_bufs.push_back(dws); }
  chk(aclnnMatmul(dws, ws, ex, stream), "matmul");
}
static void silu_async(aclrtStream stream, aclTensor* a, aclTensor* c, std::vector<void*>& ws_bufs) {
  uint64_t ws = 0; aclOpExecutor* ex = nullptr;
  chk(aclnnSiluGetWorkspaceSize(a, c, &ws, &ex), "silu ws");
  void* dws = nullptr;
  if (ws) { chk(aclrtMalloc(&dws, ws, ACL_MEM_MALLOC_HUGE_FIRST), "silu malloc ws"); ws_bufs.push_back(dws); }
  chk(aclnnSilu(dws, ws, ex, stream), "silu");
}
static void cat_async(aclrtStream stream, aclTensorList* list, aclTensor* out,
                      std::vector<void*>& ws_bufs) {
  uint64_t ws = 0; aclOpExecutor* ex = nullptr;
  chk(aclnnCatGetWorkspaceSize(list, 1, out, &ws, &ex), "cat ws");
  void* dws = nullptr;
  if (ws) { chk(aclrtMalloc(&dws, ws, ACL_MEM_MALLOC_HUGE_FIRST), "cat malloc ws"); ws_bufs.push_back(dws); }
  chk(aclnnCat(dws, ws, ex, stream), "cat");
}

struct Work {
  int N=0,Q=0,C=0,B=0,E=0,H=0;
  std::vector<float> y,x,fy;
  std::vector<int32_t> neigh,splits;
  std::vector<float> w0,b0,w1,b1,w2,b2;
};
static void readv(std::ifstream& f, void* p, size_t b) { f.read((char*)p, b); if (!f) throw std::runtime_error("read bin"); }
static Work load(const std::string& path) {
  std::ifstream f(path, std::ios::binary); if (!f) throw std::runtime_error("open " + path);
  Work w;
  int hdr[6]; readv(f, hdr, sizeof(hdr));
  w.N=hdr[0]; w.Q=hdr[1]; w.C=hdr[2]; w.B=hdr[3]; w.E=hdr[4]; w.H=hdr[5];
  w.y.resize(size_t(w.N)*2); w.x.resize(size_t(w.Q)*2); w.fy.resize(size_t(w.B)*w.N*w.C);
  w.neigh.resize(w.E); w.splits.resize(w.Q+1);
  readv(f, w.y.data(), w.y.size()*4); readv(f, w.x.data(), w.x.size()*4);
  readv(f, w.fy.data(), w.fy.size()*4);
  readv(f, w.neigh.data(), w.neigh.size()*4); readv(f, w.splits.data(), w.splits.size()*4);
  int in_dim = 4 + w.C;
  w.w0.resize(size_t(w.H)*in_dim); w.b0.resize(w.H);
  w.w1.resize(size_t(w.H)*w.H); w.b1.resize(w.H);
  w.w2.resize(size_t(w.C)*w.H); w.b2.resize(w.C);
  readv(f, w.w0.data(), w.w0.size()*4); readv(f, w.b0.data(), w.b0.size()*4);
  readv(f, w.w1.data(), w.w1.size()*4); readv(f, w.b1.data(), w.b1.size()*4);
  readv(f, w.w2.data(), w.w2.size()*4); readv(f, w.b2.data(), w.b2.size()*4);
  return w;
}
int main(int argc, char** argv) {
  std::string bin, out; int iters=3, warmup=1;
  for (int i=1;i<argc;i++) { std::string a=argv[i];
    auto nx=[&]()->const char*{ if(i+1>=argc) std::exit(2); return argv[++i]; };
    if(a=="--bin") bin=nx(); else if(a=="--out") out=nx();
    else if(a=="--iters") iters=atoi(nx()); else if(a=="--warmup") warmup=atoi(nx());
  }
  try {
    Work w = load(bin);
    const int rows = w.B * w.E;
    const int in_dim = 4 + w.C;
    std::vector<int> edge_q(w.E);
    for (int q=0; q<w.Q; ++q) for (int e=w.splits[q]; e<w.splits[q+1]; ++e) edge_q[e]=q;
    std::vector<float> xin(size_t(rows)*(in_dim+1), 0.0f);
    std::vector<float> infe(size_t(rows)*w.C, 0.0f);
    for (int b=0;b<w.B;++b) for (int e=0;e<w.E;++e) {
      int r=b*w.E+e; int q=edge_q[e]; int nb=w.neigh[e];
      float* dst=&xin[size_t(r)*(in_dim+1)];
      dst[0]=w.y[nb*2]; dst[1]=w.y[nb*2+1]; dst[2]=w.x[q*2]; dst[3]=w.x[q*2+1];
      for (int c=0;c<w.C;++c) { float v=w.fy[(size_t(b)*w.N+nb)*w.C+c]; dst[4+c]=v; infe[size_t(r)*w.C+c]=v; }
      dst[in_dim]=1.0f;
    }
    auto augW=[&](const std::vector<float>& W, const std::vector<float>& bias, int K, int N){
      std::vector<float> out(size_t(K+1)*N, 0.0f);
      for (int n=0;n<N;++n) { for (int k=0;k<K;++k) out[size_t(k)*N+n]=W[size_t(n)*K+k]; out[size_t(K)*N+n]=bias[n]; }
      return out;
    };
    auto w0a=augW(w.w0,w.b0,in_dim,w.H);
    auto w1a=augW(w.w1,w.b1,w.H,w.H);
    auto w2a=augW(w.w2,w.b2,w.H,w.C);
    aclInit(nullptr); aclrtSetDevice(0);
    aclrtStream st=nullptr; chk(aclrtCreateStream(&st), "stream");
    auto upload=[&](const std::vector<float>& h){ void* d=nullptr; chk(aclrtMalloc(&d,h.size()*4,ACL_MEM_MALLOC_HUGE_FIRST),"malloc"); chk(aclrtMemcpy(d,h.size()*4,h.data(),h.size()*4,ACL_MEMCPY_HOST_TO_DEVICE),"h2d"); return d; };
    void *dx0=upload(xin), *dw0=upload(w0a), *dw1=upload(w1a), *dw2=upload(w2a);
    std::vector<float> one_col(size_t(rows), 1.0f);
    void* done=upload(one_col);
    std::vector<float> hc(size_t(rows)*w.C);
    auto mkbuf=[&](size_t n, const char* tag){ void* p=nullptr; chk(aclrtMalloc(&p,n*4,ACL_MEM_MALLOC_HUGE_FIRST),tag); return p; };
    void* d01=mkbuf(size_t(rows)*w.H,"m01"); void* d1=mkbuf(size_t(rows)*w.H,"m1");
    void* dx1=mkbuf(size_t(rows)*(w.H+1),"mx1"); void* d12=mkbuf(size_t(rows)*w.H,"m12");
    void* d2=mkbuf(size_t(rows)*w.H,"m2"); void* dx2=mkbuf(size_t(rows)*(w.H+1),"mx2");
    void* dout=mkbuf(size_t(rows)*w.C,"mout");
    aclTensor *tx0=mk(dx0,rows,in_dim+1), *tw0=mk(dw0,in_dim+1,w.H), *t01=mk(d01,rows,w.H), *t1=mk(d1,rows,w.H);
    aclTensor *tone=mk(done,rows,1), *tx1=mk(dx1,rows,w.H+1), *tw1=mk(dw1,w.H+1,w.H),
              *t12=mk(d12,rows,w.H), *t2=mk(d2,rows,w.H), *tx2=mk(dx2,rows,w.H+1),
              *tw2=mk(dw2,w.H+1,w.C), *tout=mk(dout,rows,w.C);
    const aclTensor* l1_ts[2] = {t1, tone};
    const aclTensor* l2_ts[2] = {t2, tone};
    aclTensorList* l1 = aclCreateTensorList(l1_ts, 2);
    aclTensorList* l2 = aclCreateTensorList(l2_ts, 2);
    std::vector<float> y(size_t(w.B)*w.Q*w.C,0.0f);
    double last_dev_ms=0, last_d2h_ms=0, last_reduce_ms=0;
    auto run=[&](){
      i64 ts0=ns();
      std::vector<void*> wsb;
      matmul_async(st,tx0,tw0,t01,wsb); silu_async(st,t01,t1,wsb);
      cat_async(st,l1,tx1,wsb);
      matmul_async(st,tx1,tw1,t12,wsb); silu_async(st,t12,t2,wsb);
      cat_async(st,l2,tx2,wsb);
      matmul_async(st,tx2,tw2,tout,wsb);
      chk(aclrtSynchronizeStream(st),"sync");
      i64 ts1=ns();
      chk(aclrtMemcpy(hc.data(),hc.size()*4,dout,hc.size()*4,ACL_MEMCPY_DEVICE_TO_HOST),"d2h3");
      i64 ts2=ns();
      for (void* p : wsb) aclrtFree(p);
      std::fill(y.begin(),y.end(),0.0f);
      for(int b=0;b<w.B;++b) for(int e=0;e<w.E;++e){
        int r=b*w.E+e; int q=edge_q[e];
        for(int c=0;c<w.C;++c) y[(size_t(b)*w.Q+q)*w.C+c]+=hc[size_t(r)*w.C+c]*infe[size_t(r)*w.C+c];
      }
      i64 ts3=ns();
      last_dev_ms=double(ts1-ts0)/1e6; last_d2h_ms=double(ts2-ts1)/1e6; last_reduce_ms=double(ts3-ts2)/1e6;
    };
    auto cold_prep=[&](){
      for (int b=0;b<w.B;++b) for (int e=0;e<w.E;++e) {
        int r=b*w.E+e; int q=edge_q[e]; int nb=w.neigh[e];
        float* dst=&xin[size_t(r)*(in_dim+1)];
        dst[0]=w.y[nb*2]; dst[1]=w.y[nb*2+1]; dst[2]=w.x[q*2]; dst[3]=w.x[q*2+1];
        for (int c=0;c<w.C;++c) { float v=w.fy[(size_t(b)*w.N+nb)*w.C+c]; dst[4+c]=v; infe[size_t(r)*w.C+c]=v; }
        dst[in_dim]=1.0f;
      }
      chk(aclrtMemcpy(dx0,xin.size()*4,xin.data(),xin.size()*4,ACL_MEMCPY_HOST_TO_DEVICE),"h2d cold");
    };
    for(int i=0;i<warmup;i++) run();
    i64 steady=0, cold=0;
    for(int i=0;i<iters;i++){ i64 t0=ns(); run(); steady+=ns()-t0; }
    for(int i=0;i<iters;i++){ i64 t0=ns(); cold_prep(); run(); cold+=ns()-t0; }
    kge::progressive::ScenarioPlan psp;
    {
      auto tmpl = kge::progressive::builtin_template("GNOBlock");
      kge::progressive::RelationModuleInstance in;
      in.id = 1; in.template_type = "GNOBlock"; in.weight_storage = 1;
      in.shape = {static_cast<int64_t>(rows), static_cast<int64_t>(w.C)};
      in.write_ids = {1};
      in.reducer = "sum";
      auto prims = kge::progressive::expand_module_instance(tmpl, in);
      psp.instances.push_back(in);
      for (auto& pr : prims) psp.primitives.push_back(std::move(pr));
      for (size_t i = 0; i < psp.primitives.size(); ++i) {
        kge::progressive::RelationGroup grp;
        grp.id = i + 1; grp.primitive_ids = {psp.primitives[i].id};
        grp.group_key = psp.primitives[i].template_type + ":" + psp.primitives[i].role;
        grp.contract = {"primitive group contract", "single primitive", "GNO compatibility path", true};
        psp.groups.push_back(std::move(grp));
      }
      psp.plan_contract = {"progressive GNO scenario plan", "GNOBlock template expanded", "ACLNN runtime", true};
    }
    kge::progressive::ProgressiveRewriteStats prw;
    kge::progressive::rewrite_progressive_groups(psp, &prw);
    auto pver = kge::progressive::verify_scenario_plan(psp);
    std::ofstream fo(out, std::ios::binary); fo.write((char*)y.data(), y.size()*4);
    std::cout << "{\"backend\":\"aclnn\",\"precision\":\"fp32\",\"groups\":1,\"rows\":"<<rows
              <<",\"steady_e2e_ms\":"<<double(steady)/1e6/iters
              <<",\"cold_e2e_ms\":"<<double(cold)/1e6/iters
              <<",\"e2e_ms_per_iter\":"<<double(cold)/1e6/iters
              <<",\"host_ms_per_iter\":"<<double(cold)/1e6/iters
              <<",\"device_ms\":"<<last_dev_ms
              <<",\"d2h_ms\":"<<last_d2h_ms
              <<",\"progressive_plan_verified\":"<<(pver.ok?1:0)
              <<",\"progressive_primitives\":"<<psp.primitives.size()
              <<",\"progressive_groups\":"<<psp.groups.size()
              <<",\"progressive_rewritten_groups\":"<<prw.groups_after
              <<",\"progressive_fused_pairs\":"<<prw.fused_pairs
              <<",\"reduce_ms\":"<<last_reduce_ms
              <<",\"iters\":"<<iters<<"}\n";
  } catch (std::exception& e) { std::cerr << "ERROR: " << e.what() << "\n"; return 1; }
  return 0;
}
