#pragma once
// Work package 2c: real batched matmul handlers + attention score scale.
#include "aclnn_handler_registry.hpp"
#include <cmath>
#include <memory>
#include <vector>

namespace kge::aclnn {

struct AttentionMatmulContext {
  Eng& e;
  float score_scale = 1.0f;
  std::vector<std::unique_ptr<MTensor>>& pool;
};

inline MTensor attention_batch_matmul(Eng& e, MTensor* a, MTensor* b) {
  if (a->sh.size() < 2 || b->sh.size() < 2) throw std::runtime_error("BatchMatMul requires rank>=2");
  size_t ar = a->sh.size(), br = b->sh.size();
  int64_t M = a->sh[ar-2], K = a->sh[ar-1];
  int64_t K2 = b->sh[br-2], N = b->sh[br-1];
  if (K != K2 || ar != br) throw std::runtime_error("BatchMatMul shape mismatch");
  size_t batch = 1;
  for (size_t i=0; i+2 < ar; ++i) {
    if (a->sh[i] != b->sh[i]) throw std::runtime_error("BatchMatMul batch mismatch");
    batch *= static_cast<size_t>(a->sh[i]);
  }
  MTensor out;
  out.sh.assign(a->sh.begin(), a->sh.end() - 2);
  out.sh.push_back(M); out.sh.push_back(N);
  size_t elems = batch * static_cast<size_t>(M) * static_cast<size_t>(N);
  out.d = nullptr; chk(aclrtMalloc(&out.d, elems * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc bmm");
  // Use explicit 2D batched matmul slices (aclnnMatmul 2D is stable FP32 on A3).
  for (size_t bi = 0; bi < batch; ++bi) {
    aclTensor* ta = Eng::mk(static_cast<char*>(a->d) + bi * static_cast<size_t>(M) * K * 4, {M, K});
    aclTensor* tb = Eng::mk(static_cast<char*>(b->d) + bi * static_cast<size_t>(K) * N * 4, {K, N});
    aclTensor* to = Eng::mk(static_cast<char*>(out.d) + bi * static_cast<size_t>(M) * N * 4, {M, N});
    e.matmul(ta, tb, to);
  }
  out.t = Eng::mk(out.d, out.sh);
  return out;
}

inline void bind_attention_matmul_handlers(kge::progressive::HandlerRegistry& reg,
                                           AttentionMatmulContext& c) {
  Eng* ep = &c.e;
  float score_scale = c.score_scale;
  auto* pool = &c.pool;
  auto arg = [](const std::vector<kge::progressive::ExecValue>& a, size_t i) {
    return static_cast<MTensor*>(a[i].data);
  };
  auto store = [pool](MTensor&& m) -> void* {
    pool->push_back(std::make_unique<MTensor>(std::move(m)));
    return pool->back().get();
  };
  reg.register_key("BatchMatMul:qk", [ep, score_scale, arg, store](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* q = arg(args,0); MTensor* k = arg(args,1);
    MTensor out = attention_batch_matmul(*ep, q, k);
    if (score_scale != 1.0f) {
      size_t n = 1; for (int64_t d : out.sh) n *= static_cast<size_t>(d);
      std::vector<float> sv(n, score_scale);
      MTensor scaled = alloc_t(*ep, out.sh);
      aclTensor* st = Eng::mk(scaled.d, out.sh);
      upload(scaled.d, sv);
      ep->mul(out.t, st, scaled.t);
      out = std::move(scaled);
    }
    kge::progressive::ExecValue v; v.data = store(std::move(out)); return v;
  });
  reg.register_key("BatchMatMul:av", [ep, arg, store](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* attn = arg(args,0); MTensor* v = arg(args,1);
    MTensor out = attention_batch_matmul(*ep, attn, v);
    kge::progressive::ExecValue vout; vout.data = store(std::move(out)); return vout;
  });
}

}  // namespace kge::aclnn
