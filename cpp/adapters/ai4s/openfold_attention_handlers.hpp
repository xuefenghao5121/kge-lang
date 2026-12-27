#pragma once
// Minimal real attention handlers (masked softmax first) wired to shared ACLNN backend.
#include "aclnn_handler_registry.hpp"
#include <memory>
#include <vector>

namespace kge::aclnn {

// Convert a pair mask [B,N,N2] into attention mask bias [B,H,N,N2]:
// valid entries -> 0, masked entries -> mask_fill (broadcast across heads).
inline std::vector<float> build_mask_bias(const std::vector<float>& mask,
                                          int B, int H, int N, int N2,
                                          float mask_fill = -1e30f) {
  if (mask.size() != static_cast<size_t>(B) * N * N2)
    throw std::invalid_argument("mask_bias: mask size mismatch");
  std::vector<float> out(static_cast<size_t>(B) * H * N * N2);
  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N2; ++j) {
          float m = mask[(static_cast<size_t>(b) * N + i) * N2 + j];
          out[((static_cast<size_t>(b) * H + h) * N + i) * N2 + j] =
              (m > 0.5f) ? 0.0f : mask_fill;
        }
      }
    }
  }
  return out;
}

inline void bind_masked_softmax_handler(kge::progressive::HandlerRegistry& reg,
                                        Eng& e, int64_t axis, int64_t B, int64_t H,
                                        int64_t N, int64_t N2,
                                        std::vector<std::unique_ptr<MTensor>>& pool) {
  reg.register_key("MaskedSoftmax:softmax",
      [&e, axis, B, H, N, N2, &pool](
          const kge::progressive::PrimitiveRelation&,
          const std::vector<kge::progressive::ExecValue>& args,
          kge::progressive::ExecContext&) {
        if (args.size() < 2) throw std::runtime_error("MaskedSoftmax requires scores and mask_bias inputs");
        MTensor* scores = static_cast<MTensor*>(args[0].data);
        MTensor* mask_bias = static_cast<MTensor*>(args[1].data);
        MTensor tmp = alloc_t(e, {B, H, N, N2});
        MTensor out = alloc_t(e, {B, H, N, N2});
        // mask_bias must be broadcast-compatible with scores (0 valid, mask_fill masked).
        e.masked_softmax(scores->t, mask_bias->t, axis, tmp.t, out.t);
        pool.push_back(std::make_unique<MTensor>(std::move(out)));
        kge::progressive::ExecValue v;
        v.data = pool.back().get();
        return v;
      });
}


inline void bind_masked_softmax_from_host_mask(
    kge::progressive::HandlerRegistry& reg, Eng& e, int64_t axis,
    int B, int H, int N, int N2, const std::vector<float>& host_mask,
    float mask_fill, std::vector<std::unique_ptr<MTensor>>& pool) {
  auto host_bias = build_mask_bias(host_mask, B, H, N, N2, mask_fill);
  MTensor bias = alloc_t(e, {B, H, N, N2});
  upload(bias.d, host_bias);
  reg.register_key("MaskedSoftmax:softmax",
      [&e, axis, B, H, N, N2, bias, &pool](
          const kge::progressive::PrimitiveRelation&,
          const std::vector<kge::progressive::ExecValue>& args,
          kge::progressive::ExecContext&) {
        if (args.empty()) throw std::runtime_error("MaskedSoftmax missing scores");
        MTensor* scores = static_cast<MTensor*>(args[0].data);
        MTensor tmp = alloc_t(e, {B,H,N,N2});
        MTensor out = alloc_t(e, {B,H,N,N2});
        aclTensor* bcast = Eng::mk(bias.d, {B,H,N,N2});
        e.masked_softmax(scores->t, bcast, axis, tmp.t, out.t);
        pool.push_back(std::make_unique<MTensor>(std::move(out)));
        kge::progressive::ExecValue v; v.data = pool.back().get(); return v;
      });
}

// Work package 2d: bind TriangleAttention instance mask into MaskedSoftmax handler.
inline void bind_triangle_attention_mask_handler(
    kge::progressive::HandlerRegistry& reg, Eng& e,
    int B, int H, int N, const std::vector<float>& host_mask,
    float mask_fill, std::vector<std::unique_ptr<MTensor>>& pool) {
  bind_masked_softmax_from_host_mask(reg, e, -1, B, H, N, N, host_mask,
                                     mask_fill, pool);
}
}  // namespace kge::aclnn
