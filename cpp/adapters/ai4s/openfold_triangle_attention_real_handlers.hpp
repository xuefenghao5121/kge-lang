#pragma once
// Slice 2: real OpenFold TriangleAttention primitive handlers (ACLNN/FP32).
#include "aclnn_handler_registry.hpp"
#include "openfold_attention_shape_handlers.hpp"
#include "openfold_attention_matmul_handlers.hpp"
#include <memory>
#include <stdexcept>
#include <vector>

namespace kge::aclnn {

struct RealTriangleAttentionContext {
  Eng& e;
  MTensor& pair_input;
  MTensor& ln_gamma;
  MTensor& ln_beta;
  MTensor* triangle_bias_mask = nullptr;
  Lin& tri_lin;
  Lin& q_lin;
  Lin& k_lin;
  Lin& v_lin;
  Lin& g_lin;
  Lin& out_lin;
  int B, H, N, D, C;
  std::vector<std::unique_ptr<MTensor>>& pool;
};

inline void bind_real_triangle_attention_handlers(
    kge::progressive::HandlerRegistry& reg, RealTriangleAttentionContext& c) {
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
  auto reg_lin = [&](const std::string& key, Lin* lin, std::vector<int64_t> out_sh) {
    reg.register_key(key, [&c, hold, arg, lin, out_sh](
        const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args,
        kge::progressive::ExecContext&) {
      MTensor* in = arg(args, 0);
      auto out = lin->run(c.e, *in, out_sh);
      kge::progressive::ExecValue v; v.data = hold(std::move(out)); return v;
    });
  };
  reg_lin("MatMul:tri", &c.tri_lin, {c.B, c.N, c.N, c.H});
  reg_lin("MatMul:q", &c.q_lin, {c.B, c.N, c.N, c.H * c.D});
  reg_lin("MatMul:k", &c.k_lin, {c.B, c.N, c.N, c.H * c.D});
  reg_lin("MatMul:v", &c.v_lin, {c.B, c.N, c.N, c.H * c.D});
  reg_lin("MatMul:g", &c.g_lin, {c.B, c.N, c.N, c.H * c.D});
  reg_lin("MatMul:out", &c.out_lin, {c.B, c.N, c.N, c.C});

  auto view = [&](MTensor* in, const std::vector<int64_t>& sh) {
    MTensor o = *in; o.sh = sh; o.t = Eng::mk(o.d, sh); return o;
  };
  reg.register_key("Reshape:q_heads", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.N, c.N, c.H, c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:k_heads", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.N, c.N, c.H, c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:v_heads", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.N, c.N, c.H, c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:g_heads", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.N, c.N, c.H, c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:tri_bias_view", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, 1, c.H, c.N, c.N});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:out_flat", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.N, c.N, c.H * c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Reshape:gated_flat", [&c, hold, arg, view](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor o = view(arg(args,0), {c.B, c.N, c.N, c.H * c.D});
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });

  reg.register_key("Transpose", [&c, hold, arg](
      const kge::progressive::PrimitiveRelation& p,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* in = arg(args,0);
    auto dims = parse_dims_attr(p.attrs.at("dims"));
    if (dims.size() != in->sh.size()) throw std::runtime_error("transpose rank mismatch");
    std::vector<int64_t> out_sh(in->sh.size());
    for (size_t i=0;i<dims.size();++i) out_sh[i] = in->sh[dims[i]];
    MTensor o = alloc_t(c.e, out_sh);
    c.e.permute(in->t, dims, o.t);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  // Individual role keys delegate to the generic transpose handler via registry install order:
  for (const char* role : {"q_t", "k_t", "k_tt", "v_t", "tri_bias", "out_t"}) {
    std::string key = std::string("Transpose:") + role;
    reg.register_key(key, [&c, hold, arg](const kge::progressive::PrimitiveRelation& p,
        const std::vector<kge::progressive::ExecValue>& args,
        kge::progressive::ExecContext&) {
      MTensor* in = arg(args,0);
      auto dims = parse_dims_attr(p.attrs.at("dims"));
      std::vector<int64_t> out_sh(in->sh.size());
      for (size_t i=0;i<dims.size();++i) out_sh[i] = in->sh[dims[i]];
      MTensor o = alloc_t(c.e, out_sh);
      c.e.permute(in->t, dims, o.t);
      kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
    });
  }

  // Scaled batch matmuls (qk scaled, av unscaled).
  AttentionMatmulContext mc{c.e, 1.0f, c.pool};
  bind_attention_matmul_handlers(reg, mc);

  auto reg_add_bias = [&](const std::string& key) {
    reg.register_key(key, [&c, hold, arg](
        const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args,
        kge::progressive::ExecContext&) {
      MTensor* a = arg(args,0); MTensor* b = arg(args,1);
      MTensor o = alloc_t(c.e, a->sh);
      c.e.add(a->t, b->t, o.t);
      kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
    });
  };
  reg_add_bias("Add:mask_add");
  reg_add_bias("Add:tri_add");
  reg.register_key("Softmax:softmax", [&c, hold, arg](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* x = arg(args,0);
    MTensor o = alloc_t(c.e, x->sh);
    c.e.softmax(x->t, -1, o.t);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Elementwise:mask_input", [&c](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>&,
      kge::progressive::ExecContext&) {
    if (!c.triangle_bias_mask) throw std::runtime_error("missing mask_bias tensor");
    kge::progressive::ExecValue v; v.data = c.triangle_bias_mask; v.shape = c.triangle_bias_mask->sh; return v;
  });
  reg.register_key("Elementwise:sigmoid_g", [&c, hold, arg](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* x = arg(args,0);
    size_t n=1; for(int64_t d:x->sh) n*=static_cast<size_t>(d);
    MTensor o = alloc_t(c.e, x->sh);
    aclTensor* ta = Eng::mk(x->d, {1, static_cast<int64_t>(n)});
    aclTensor* to = Eng::mk(o.d, {1, static_cast<int64_t>(n)});
    c.e.sig(ta, to);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("Mul:gate", [&c, hold, arg](
      const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args,
      kge::progressive::ExecContext&) {
    MTensor* a = arg(args,0); MTensor* b = arg(args,1);
    size_t n=1; for(int64_t d:a->sh) n*=static_cast<size_t>(d);
    MTensor o = alloc_t(c.e, a->sh);
    aclTensor* ta = Eng::mk(a->d, {1, static_cast<int64_t>(n)});
    aclTensor* tb = Eng::mk(b->d, {1, static_cast<int64_t>(n)});
    aclTensor* to = Eng::mk(o.d, {1, static_cast<int64_t>(n)});
    c.e.mul(ta, tb, to);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
}

inline MTensor make_openfold_mask_bias(Eng& e, const std::vector<float>& mask,
                                       int B, int N) {
  std::vector<float> h(static_cast<size_t>(B) * N * N);
  for (int b=0;b<B;++b) for (int i=0;i<N;++i) for (int j=0;j<N;++j) {
    float m = mask[(static_cast<size_t>(b)*N+i)*N+j];
    h[(static_cast<size_t>(b)*N+i)*N+j] = 1e9f*(m-1.0f);
  }
  MTensor t=alloc_t(e,{B,N,1,1,N}); upload(t.d,h); return t;
}

}  // namespace kge::aclnn
