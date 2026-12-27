#pragma once
// Work package 2b: real Reshape / Transpose handlers for TriangleAttention heads.
#include "aclnn_handler_registry.hpp"
#include <memory>
#include <sstream>
#include <vector>

namespace kge::aclnn {

struct AttentionShapeContext {
  Eng& e;
  int B, H, N, D, C;
  std::vector<std::unique_ptr<MTensor>>& pool;
};

inline std::vector<int64_t> parse_dims_attr(const std::string& s) {
  std::vector<int64_t> out; std::stringstream ss(s); std::string tok;
  while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(std::stoll(tok));
  return out;
}

inline void bind_attention_shape_handlers(kge::progressive::HandlerRegistry& reg,
                                          AttentionShapeContext& c) {
  auto hold = [&](MTensor&& m) -> void* {
    c.pool.push_back(std::make_unique<MTensor>(std::move(m)));
    return c.pool.back().get();
  };
  auto arg = [](const std::vector<kge::progressive::ExecValue>& a, size_t i) {
    return static_cast<MTensor*>(a[i].data);
  };
  auto view = [&](MTensor* in, const std::vector<int64_t>& sh) {
    MTensor o = *in; o.sh = sh; o.t = Eng::mk(o.d, sh);
    return o;
  };
  reg.register_key("Reshape:q_heads", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.H, c.N, c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:k_heads", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.H, c.N, c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:v_heads", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.H, c.N, c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:merge", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.N, c.N, c.C});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  // real transpose handlers
  auto make_transpose = [&](const std::string& key, std::vector<int64_t> dims) {
    reg.register_key(key, [&c, hold, arg, dims](
        const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args,
        kge::progressive::ExecContext&) {
      MTensor* in = arg(args,0);
      std::vector<int64_t> out_sh(in->sh.size());
      for (size_t i=0;i<dims.size();++i) out_sh[i] = in->sh[dims[i]];
      MTensor o = alloc_t(c.e, out_sh);
      c.e.permute(in->t, dims, o.t);
      kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
    });
  };
  make_transpose("Transpose:q_t", {0,2,1,3});
  make_transpose("Transpose:k_t", {0,2,3,1});
  make_transpose("Transpose:v_t", {0,2,1,3});
}

}  // namespace kge::aclnn
