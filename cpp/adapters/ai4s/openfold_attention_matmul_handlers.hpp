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
  // ACLNN MatMulV2 handles 3D [batch,M,K] x [batch,K,N] via MatMul API.
  aclTensor* ta = Eng::mk(a->d, {static_cast<int64_t>(batch), M, K});
  aclTensor* tb = Eng::mk(b->d, {static_cast<int64_t>(batch), K, N});
  aclTensor* to = Eng::mk(out.d, {static_cast<int64_t>(batch), M, N});
  e.matmul(ta, tb, to);
  out.t = Eng::mk(out.d, out.sh);
  return out;
}

inline void bind_attention_matmul_handlers(kge::progressive::HandlerRegistry& reg,
                                           AttentionMatmulContext& c) {
  auto arg = [](const std::vector<kge::progressive::ExecValue>& a, size_t i) {
    return static_cast<MTensor*>(a[i].data);
  };
  auto store = [&](MTensor&& m) -> void* {
    c.pool.push_back(std::make_unique<MTensor>(std::move(m)));
    return c.pool.back().get();
  };
  reg.register_key("BatchMatMul:qk", [&c, arg, store](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* q = arg(args,0); MTensor* k = arg(args,1);
    MTensor out = attention_batch_matmul(c.e, q, k);
    if (c.score_scale != 1.0f) {
      size_t n = 1; for (int64_t d : out.sh) n *= static_cast<size_t>(d);
      std::vector<float> sv(n, c.score_scale);
      MTensor scaled = alloc_t(c.e, out.sh);
      aclTensor* st = Eng::mk(scaled.d, out.sh);
      upload(scaled.d, sv);
      c.e.mul(out.t, st, scaled.t);
      out = std::move(scaled);
    }
    kge::progressive::ExecValue v; v.data = store(std::move(out)); return v;
  });
  reg.register_key("BatchMatMul:av", [&c, arg, store](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* attn = arg(args,0); MTensor* v = arg(args,1);
    MTensor out = attention_batch_matmul(c.e, attn, v);
    kge::progressive::ExecValue vout; vout.data = store(std::move(out)); return vout;
  });
}

}  // namespace kge::aclnn
