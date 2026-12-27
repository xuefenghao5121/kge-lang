#pragma once
// Work package 2a: real ACLNN LayerNorm / QKV / out Linear / residual Add handlers.
#include "aclnn_handler_registry.hpp"
#include <memory>
#include <vector>

namespace kge::aclnn {

struct AttentionLinearContext {
  Eng& e;
  MTensor& pair_input;
  MTensor& ln_gamma;
  MTensor& ln_beta;
  Lin& q_lin;
  Lin& k_lin;
  Lin& v_lin;
  Lin& out_lin;
  int B, H, N, D, C;
  std::vector<std::unique_ptr<MTensor>>& pool;
};

inline void bind_attention_linear_handlers(kge::progressive::HandlerRegistry& reg,
                                           AttentionLinearContext& c) {
  auto hold = [&](MTensor&& m) -> void* {
    c.pool.push_back(std::make_unique<MTensor>(std::move(m)));
    return c.pool.back().get();
  };
  auto arg = [](const std::vector<kge::progressive::ExecValue>& a, size_t i) {
    return static_cast<MTensor*>(a[i].data);
  };
  reg.register_key("LayerNorm:ln", [&c, hold](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>&,
      kge::progressive::ExecContext&) {
    MTensor o = alloc_t(c.e, {c.B, c.N, c.N, c.C});
    c.e.layernorm(c.pair_input.t, c.ln_gamma.t, c.ln_beta.t, c.C, o.t);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  auto reg_lin = [&](const std::string& key, Lin* lin) {
    reg.register_key(key, [&c, hold, arg, lin](
        const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args,
        kge::progressive::ExecContext&) {
      MTensor* in = arg(args, 0);
      auto out = lin->run(c.e, *in, {c.B, c.N, c.N, c.C});
      kge::progressive::ExecValue v; v.data = hold(std::move(out)); return v;
    });
  };
  reg_lin("MatMul:q", &c.q_lin);
  reg_lin("MatMul:k", &c.k_lin);
  reg_lin("MatMul:v", &c.v_lin);
  reg_lin("MatMul:out", &c.out_lin);
  reg.register_key("Add:residual", [&c, hold, arg](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* x = arg(args, 0);
    MTensor* residual = args.size() > 1 ? arg(args, 1) : &c.pair_input;
    MTensor o = alloc_t(c.e, {c.B, c.N, c.N, c.C});
    c.e.add(x->t, residual->t, o.t);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
}

}  // namespace kge::aclnn
