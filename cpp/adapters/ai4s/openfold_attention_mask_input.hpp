#pragma once
// Minimal mask_input handler completing 17/17 TriangleAttention primitives.
#include "aclnn_handler_registry.hpp"
namespace kge::aclnn {
struct AttentionMaskInputContext { MTensor* mask = nullptr; };
inline void bind_attention_mask_input_handler(
    kge::progressive::HandlerRegistry& reg, AttentionMaskInputContext& c) {
  reg.register_key("Elementwise:mask_input",
      [&c](const kge::progressive::PrimitiveRelation&,
           const std::vector<kge::progressive::ExecValue>&,
           kge::progressive::ExecContext&) {
        if (!c.mask) throw std::runtime_error("mask_input: null mask");
        kge::progressive::ExecValue v;
        v.data = c.mask;
        v.shape = c.mask->sh;
        return v;
      });
}
}  // namespace kge::aclnn
