#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_matmul.h"
#include "aclnn_silu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using i64 = int64_t;
static void chk(int r, const char* w) { if (r) throw std::runtime_error(std::string(w) + " ret=" + std::to_string(r)); }
static i64 ns() { timespec t{}; clock_gettime(CLOCK_MONOTONIC, &t); return i64(t.tv_sec) * 1000000000LL + t.tv_nsec; }
static aclTensor* mk(void* p, i64 r, i64 c) {
  int64_t sh[2] = {r, c}; int64_t st[2] = {c, 1};
  return aclCreateTensor(sh, 2, ACL_FLOAT, st, 0, ACL_FORMAT_ND, sh, 2, p);
}
static void matmul(aclrtStream stream, aclTensor* a, aclTensor* b, aclTensor* c) {
  uint64_t ws = 0; aclOpExecutor* ex = nullptr;
  chk(aclnnMatmulGetWorkspaceSize(a, b, c, 0, &ws, &ex), "matmul ws");
  void* dws = nullptr;
  if (ws) { chk(aclrtMalloc(&dws, ws, ACL_MEM_MALLOC_HUGE_FIRST), "matmul malloc ws"); }
  chk(aclnnMatmul(dws, ws, ex, stream), "matmul");
  if (dws) { aclrtSynchronizeStream(stream); aclrtFree(dws); }
}
static void silu(aclrtStream stream, aclTensor* a, aclTensor* c) {
  uint64_t ws = 0; aclOpExecutor* ex = nullptr;
  chk(aclnnSiluGetWorkspaceSize(a, c, &ws, &ex), "silu ws");
  void* dws = nullptr;
  if (ws) { chk(aclrtMalloc(&dws, ws, ACL_MEM_MALLOC_HUGE_FIRST), "silu malloc ws"); }
  chk(aclnnSilu(dws, ws, ex, stream), "silu");
  if (dws) { aclrtSynchronizeStream(stream); aclrtFree(dws); }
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
    std::vector<float> hh(size_t(rows)*w.H), hc(size_t(rows)*w.C);
    void *d01=nullptr,*d1=nullptr,*d12=nullptr,*d2=nullptr,*dout=nullptr;
    chk(aclrtMalloc(&d01,hh.size()*4,ACL_MEM_MALLOC_HUGE_FIRST),"m1");
    chk(aclrtMalloc(&d1,hh.size()*4,ACL_MEM_MALLOC_HUGE_FIRST),"m2");
    chk(aclrtMalloc(&d12,hh.size()*4,ACL_MEM_MALLOC_HUGE_FIRST),"m3");
    chk(aclrtMalloc(&d2,hh.size()*4,ACL_MEM_MALLOC_HUGE_FIRST),"m4");
    chk(aclrtMalloc(&dout,hc.size()*4,ACL_MEM_MALLOC_HUGE_FIRST),"m5");
    // device buffers for augmented hidden inputs: x1 [rows,H+1], x2 [rows,H+1]
    std::vector<float> ones1(size_t(rows)*(w.H+1),1.0f);
    void* dx1=upload(ones1); void* dx2=upload(ones1);
    aclTensor *tx0=mk(dx0,rows,in_dim+1), *tw0=mk(dw0,in_dim+1,w.H), *t01=mk(d01,rows,w.H), *t1=mk(d1,rows,w.H);
    aclTensor *tx1=mk(dx1,rows,w.H+1), *tw1=mk(dw1,w.H+1,w.H), *t12=mk(d12,rows,w.H), *t2=mk(d2,rows,w.H);
    aclTensor *tx2=mk(dx2,rows,w.H+1), *tw2=mk(dw2,w.H+1,w.C), *tout=mk(dout,rows,w.C);
    std::vector<float> y(size_t(w.B)*w.Q*w.C,0.0f);
    auto run=[&](){
      matmul(st,tx0,tw0,t01); silu(st,t01,t1);
      // copy t1 [rows,H] into dx1 first H cols with last col 1
      // host roundtrip for augmented hidden (small benchmark): copy hidden to host, append ones, upload
      aclrtSynchronizeStream(st);
      chk(aclrtMemcpy(hh.data(),hh.size()*4,d1,hh.size()*4,ACL_MEMCPY_DEVICE_TO_HOST),"d2h1");
      std::vector<float> aug1(size_t(rows)*(w.H+1),1.0f);
      for(int r=0;r<rows;++r) memcpy(&aug1[size_t(r)*(w.H+1)],&hh[size_t(r)*w.H],size_t(w.H)*4);
      chk(aclrtMemcpy(dx1,aug1.size()*4,aug1.data(),aug1.size()*4,ACL_MEMCPY_HOST_TO_DEVICE),"h2d1");
      matmul(st,tx1,tw1,t12); silu(st,t12,t2);
      aclrtSynchronizeStream(st);
      chk(aclrtMemcpy(hh.data(),hh.size()*4,d2,hh.size()*4,ACL_MEMCPY_DEVICE_TO_HOST),"d2h2");
      std::vector<float> aug2(size_t(rows)*(w.H+1),1.0f);
      for(int r=0;r<rows;++r) memcpy(&aug2[size_t(r)*(w.H+1)],&hh[size_t(r)*w.H],size_t(w.H)*4);
      chk(aclrtMemcpy(dx2,aug2.size()*4,aug2.data(),aug2.size()*4,ACL_MEMCPY_HOST_TO_DEVICE),"h2d2");
      matmul(st,tx2,tw2,tout);
      aclrtSynchronizeStream(st);
      chk(aclrtMemcpy(hc.data(),hc.size()*4,dout,hc.size()*4,ACL_MEMCPY_DEVICE_TO_HOST),"d2h3");
      std::fill(y.begin(),y.end(),0.0f);
      for(int b=0;b<w.B;++b) for(int e=0;e<w.E;++e){
        int r=b*w.E+e; int q=edge_q[e];
        for(int c=0;c<w.C;++c) y[(size_t(b)*w.Q+q)*w.C+c]+=hc[size_t(r)*w.C+c]*infe[size_t(r)*w.C+c];
      }
    };
    for(int i=0;i<warmup;i++) run();
    std::vector<double> es; i64 e2e=0;
    for(int i=0;i<iters;i++){ i64 t0=ns(); run(); i64 t1=ns(); e2e+=t1-t0; es.push_back(double(t1-t0)/1e6); }
    std::ofstream fo(out, std::ios::binary); fo.write((char*)y.data(), y.size()*4);
    std::cout << "{\"backend\":\"aclnn\",\"precision\":\"fp32\",\"groups\":1,\"rows\":"<<rows
              <<",\"e2e_ms_per_iter\":"<<double(e2e)/1e6/iters<<",\"host_ms_per_iter\":"<<double(e2e)/1e6/iters
              <<",\"iters\":"<<iters<<"}\n";
  } catch (std::exception& e) { std::cerr << "ERROR: " << e.what() << "\n"; return 1; }
  return 0;
}
