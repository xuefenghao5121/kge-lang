#pragma once
// Shared ACLNN primitive execution backend helpers for progressive ScenarioPlans.
// Backends/runners register handlers through progressive_handler_registry.hpp and
// use these tensor/op helpers instead of duplicating ACLNN plumbing per model.
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_matmul.h"
#include "aclnn_cat.h"
#include "aclnn_mul.h"
#include "aclnn_relu.h"
#include "aclnn_sigmoid.h"
#include "aclnn_permute.h"
#include "aclnn_layer_norm.h"
#include "aclnn_softmax.h"
#include "aclnn_add.h"
#include "progressive_adapter.hpp"
#include "progressive_executor.hpp"
#include "progressive_handler_registry.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
namespace kge::aclnn {
using i64=int64_t;
static void chk(int r,const char* w){if(r)throw std::runtime_error(std::string(w)+" ret="+std::to_string(r));}
static i64 ns(){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return i64(t.tv_sec)*1000000000LL+t.tv_nsec;}
struct Eng {
  aclrtStream st=nullptr; std::vector<void*> ws_keep; std::vector<aclOpExecutor*> ex_keep; int64_t model_rows=0; int last_interpreter_ok=0; size_t last_interpreter_primitives=0;
  static std::vector<int64_t> strides(const std::vector<int64_t>& sh){std::vector<int64_t> s(sh.size(),1); for(int i=(int)sh.size()-2;i>=0;--i)s[i]=s[i+1]*sh[i+1]; return s;}
  static aclTensor* mk(void* p,const std::vector<int64_t>& sh){
    // Keep shape/stride metadata alive for the descriptor lifetime (repeated execute safety).
    auto* meta = new std::pair<std::vector<int64_t>,std::vector<int64_t>>(sh, strides(sh));
    return aclCreateTensor(meta->first.data(), sh.size(), ACL_FLOAT, meta->second.data(), 0, ACL_FORMAT_ND,
                           meta->first.data(), sh.size(), p);
  }
  void ws_alloc(uint64_t w, void** out){ if(!w){*out=nullptr;return;} chk(aclrtMalloc(out,w,ACL_MEM_MALLOC_HUGE_FIRST),"ws"); ws_keep.push_back(*out); }
  void collect(){ for(auto* e:ex_keep) aclDestroyAclOpExecutor(e); ex_keep.clear(); for(void* p:ws_keep) aclrtFree(p); ws_keep.clear(); }
  void matmul(aclTensor* a,aclTensor* b,aclTensor* c){uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnMatmulGetWorkspaceSize(a,b,c,0,&w,&ex),"mm ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnMatmul(d,w,ex,st),"mm"); ex_keep.push_back(ex);}
  void cat(aclTensor* a,aclTensor* b,aclTensor* o){const aclTensor* ts[2]={a,b};auto* l=aclCreateTensorList(ts,2);uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnCatGetWorkspaceSize(l,1,o,&w,&ex),"cat ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnCat(d,w,ex,st),"cat"); ex_keep.push_back(ex); (void)l;}
  void unary(int kind,aclTensor* a,aclTensor* o){uint64_t w=0;aclOpExecutor* ex=nullptr;void* d=nullptr;
    if(kind==0){chk(aclnnReluGetWorkspaceSize(a,o,&w,&ex),"relu ws");ws_alloc(w,&d);chk(aclnnRelu(d,w,ex,st),"relu");ex_keep.push_back(ex);}
    else if(kind==1){chk(aclnnSigmoidGetWorkspaceSize(a,o,&w,&ex),"sig ws");ws_alloc(w,&d);chk(aclnnSigmoid(d,w,ex,st),"sig");ex_keep.push_back(ex);}
    else {chk(aclnnMulGetWorkspaceSize(a,o,o,&w,&ex),"mul ws"); /*not used*/ chk(aclnnMul(d,w,ex,st),"mul");ex_keep.push_back(ex);}}
  void mul(aclTensor* a,aclTensor*b,aclTensor* o){uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnMulGetWorkspaceSize(a,b,o,&w,&ex),"mul ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnMul(d,w,ex,st),"mul");ex_keep.push_back(ex);}
  void sig(aclTensor* a,aclTensor*o){uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnSigmoidGetWorkspaceSize(a,o,&w,&ex),"sig ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnSigmoid(d,w,ex,st),"sig");ex_keep.push_back(ex);}
  void relu(aclTensor* a,aclTensor*o){uint64_t w=0;aclOpExecutor* ex=nullptr;chk(aclnnReluGetWorkspaceSize(a,o,&w,&ex),"relu ws");void* d=nullptr;ws_alloc(w,&d);chk(aclnnRelu(d,w,ex,st),"relu");ex_keep.push_back(ex);}
  void layernorm(aclTensor* x,aclTensor* w,aclTensor* b,int64_t C,aclTensor* o){
    int64_t sh[1]={C}; aclIntArray* ns=aclCreateIntArray(sh,1); uint64_t ws=0; aclOpExecutor* ex=nullptr;
    chk(aclnnLayerNormGetWorkspaceSize(x,ns,w,b,1e-5,o,nullptr,nullptr,&ws,&ex),"ln ws");
    void* d=nullptr; ws_alloc(ws,&d); chk(aclnnLayerNorm(d,ws,ex,st),"ln"); ex_keep.push_back(ex); aclDestroyIntArray(ns);
  }
  void softmax(aclTensor* x,int64_t dim,aclTensor* o){
    uint64_t ws=0; aclOpExecutor* ex=nullptr;
    chk(aclnnSoftmaxGetWorkspaceSize(x,dim,o,&ws,&ex),"softmax ws");
    void* d=nullptr; ws_alloc(ws,&d); chk(aclnnSoftmax(d,ws,ex,st),"softmax"); ex_keep.push_back(ex);
  }
  // Masked softmax over last dim: mask_bias must have masked entries at
  // mask_fill (e.g. -1e30) and 0 for valid entries, broadcastable to scores.
  void masked_softmax(aclTensor* scores, aclTensor* mask_bias, int64_t dim,
                      aclTensor* tmp, aclTensor* out) {
    add(scores, mask_bias, tmp);
    softmax(tmp, dim, out);
  }
  void add(aclTensor* a,aclTensor* b,aclTensor* o){
    uint64_t ws=0; aclOpExecutor* ex=nullptr; float alpha_v=1.0f;
    aclScalar* alpha=aclCreateScalar(&alpha_v,ACL_FLOAT);
    chk(aclnnAddGetWorkspaceSize(a,b,alpha,o,&ws,&ex),"add ws");
    void* d=nullptr; ws_alloc(ws,&d); chk(aclnnAdd(d,ws,ex,st),"add"); ex_keep.push_back(ex);
    aclrtSynchronizeStream(st); aclDestroyScalar(alpha);
  }
  void permute(aclTensor* x,const std::vector<int64_t>& dims,aclTensor* o){
    aclIntArray* da=aclCreateIntArray(dims.data(),dims.size()); uint64_t ws=0; aclOpExecutor* ex=nullptr;
    chk(aclnnPermuteGetWorkspaceSize(x,da,o,&ws,&ex),"perm ws"); void* d=nullptr; ws_alloc(ws,&d);
    chk(aclnnPermute(d,ws,ex,st),"perm"); ex_keep.push_back(ex); aclDestroyIntArray(da);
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
}  // namespace kge::aclnn
