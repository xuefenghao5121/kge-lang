#pragma once
// OpenFold module handler bindings: all handler lambdas/key registration live
// here; the runner only prepares contexts and invokes the shared backend.
#include "aclnn_handler_registry.hpp"
#include <memory>
#include <vector>

namespace kge::aclnn {

struct OpenFoldModuleContext {
  Eng& e;
  MTensor& zin;
  int N, Cz, Ch, B;
  MTensor* mask = nullptr;
  MTensor* lwi = nullptr; MTensor* lbi = nullptr;
  MTensor* lwo = nullptr; MTensor* lbo = nullptr;
  Lin* l1 = nullptr; Lin* l2 = nullptr;
  Lin* l_ag = nullptr; Lin* l_ap = nullptr;
  Lin* l_bg = nullptr; Lin* l_bp = nullptr;
  Lin* l_z = nullptr; Lin* l_g = nullptr;
  std::vector<std::unique_ptr<MTensor>>& pool;
  OpenFoldModuleContext(Eng& e_, MTensor& zin_, int N_, int Cz_, int Ch_, int B_,
                        std::vector<std::unique_ptr<MTensor>>& pool_)
      : e(e_), zin(zin_), N(N_), Cz(Cz_), Ch(Ch_), B(B_), pool(pool_) {}
};

inline void bind_openfold_pair_handlers(HandlerRegistry& reg, OpenFoldModuleContext& c) {
  auto hold = [&](MTensor&& m) -> void* {
    c.pool.push_back(std::make_unique<MTensor>(std::move(m)));
    return c.pool.back().get();
  };
  auto arg = [](const std::vector<kge::progressive::ExecValue>& a, size_t i) {
    return static_cast<MTensor*>(a[i].data);
  };
  reg.register_key("LayerNorm:ln", [&c, hold](const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>&, kge::progressive::ExecContext&) {
    MTensor o = alloc_t(c.e, {c.B, c.N, c.N, c.Cz});
    c.e.layernorm(c.zin.t, c.lwi->t, c.lbi->t, c.Cz, o.t);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("MatMul:lin1", [&c, hold, arg](const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
    MTensor* in = arg(args, 0); auto out = c.l1->run(c.e, *in, {c.B, c.N, c.N, c.Ch});
    kge::progressive::ExecValue v; v.data = hold(std::move(out)); return v;
  });
  reg.register_key("Elementwise:relu", [&c, hold, arg](const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
    MTensor* in = arg(args, 0); MTensor o = alloc_t(c.e, {c.B, c.N, c.N, c.Ch});
    c.e.relu(in->t, o.t); kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("MatMul:lin2", [&c, hold, arg](const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
    MTensor* in = arg(args, 0); MTensor flat = *in;
    flat.t = Eng::mk(flat.d, {c.e.model_rows, c.Ch}); flat.sh = {c.e.model_rows, c.Ch};
    auto out = c.l2->run(c.e, flat, {c.B, c.N, c.N, c.Cz});
    MTensor masked = alloc_t(c.e, {c.B, c.N, c.N, c.Cz});
    c.e.mul(out.t, c.mask->t, masked.t); out = masked;
    kge::progressive::ExecValue v; v.data = hold(std::move(out)); return v;
  });
}

inline void bind_openfold_triangle_handlers(HandlerRegistry& reg, OpenFoldModuleContext& c) {
  auto hold = [&](MTensor&& m) -> void* {
    c.pool.push_back(std::make_unique<MTensor>(std::move(m)));
    return c.pool.back().get();
  };
  auto arg = [](const std::vector<kge::progressive::ExecValue>& a, size_t i) {
    return static_cast<MTensor*>(a[i].data);
  };
  auto reg_lin = [&](const std::string& key, Lin* lin, int out_dim, const std::vector<int64_t>& sh) {
    reg.register_key(key, [&c, hold, arg, lin, out_dim, sh](const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
      (void)out_dim; MTensor* in = arg(args, 0); auto out = lin->run(c.e, *in, sh);
      kge::progressive::ExecValue v; v.data = hold(std::move(out)); return v;
    });
  };
  auto reg_unary = [&](const std::string& key, bool is_sig, const std::vector<int64_t>& sh) {
    reg.register_key(key, [&c, hold, arg, is_sig, sh](const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
      MTensor* in = arg(args, 0); MTensor o = alloc_t(c.e, {sh[0], sh[1], sh[2], sh[3]});
      if (is_sig) { c.e.sig(in->t, o.t); MTensor m=alloc_t(c.e,{sh[0],sh[1],sh[2],sh[3]}); c.e.mul(o.t,c.mask->t,m.t); o=m; } else c.e.relu(in->t, o.t);
      kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
    });
  };
  auto reg_mul = [&](const std::string& key, const std::vector<int64_t>& sh) {
    reg.register_key(key, [&c, hold, arg, sh](const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
      MTensor* a = arg(args, 0); MTensor* b = arg(args, 1);
      MTensor o = alloc_t(c.e, {sh[0], sh[1], sh[2], sh[3]}); c.e.mul(a->t, b->t, o.t);
      kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
    });
  };
  auto reg_perm = [&](const std::string& key, const std::vector<int64_t>& dims,
                      const std::vector<int64_t>& sh) {
    reg.register_key(key, [&c, hold, arg, dims, sh](const kge::progressive::PrimitiveRelation&,
        const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
      MTensor* in = arg(args, 0); MTensor o = alloc_t(c.e, {sh[0], sh[1], sh[2], sh[3]});
      c.e.permute(in->t, dims, o.t); kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
    });
  };
  reg.register_key("LayerNorm:ln_in", [&c, hold](const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>&, kge::progressive::ExecContext&) {
    MTensor o = alloc_t(c.e, {c.B, c.N, c.N, c.Cz});
    c.e.layernorm(c.zin.t, c.lwi->t, c.lbi->t, c.Cz, o.t);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg.register_key("LayerNorm:ln_out", [&c, hold, arg](const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
    MTensor* in = arg(args, 0); MTensor o = alloc_t(c.e, {c.B, c.N, c.N, c.Ch});
    c.e.layernorm(in->t, c.lwo->t, c.lbo->t, c.Ch, o.t);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
  reg_lin("MatMul:linear_a_g", c.l_ag, c.Ch, {c.B, c.N, c.N, c.Ch});
  reg_lin("MatMul:linear_a_p", c.l_ap, c.Ch, {c.B, c.N, c.N, c.Ch});
  reg_lin("MatMul:linear_b_g", c.l_bg, c.Ch, {c.B, c.N, c.N, c.Ch});
  reg_lin("MatMul:linear_b_p", c.l_bp, c.Ch, {c.B, c.N, c.N, c.Ch});
  reg_lin("MatMul:linear_z", c.l_z, c.Cz, {c.B, c.N, c.N, c.Cz});
  reg_lin("MatMul:linear_g", c.l_g, c.Cz, {c.B, c.N, c.N, c.Cz});
  reg_unary("Elementwise:sigmoid_a", true, {c.B, c.N, c.N, c.Ch});
  reg_unary("Elementwise:sigmoid_b", true, {c.B, c.N, c.N, c.Ch});
  reg_unary("Elementwise:sigmoid_g", true, {c.B, c.N, c.N, c.Cz});
  reg_mul("Mul:mul_a", {c.B, c.N, c.N, c.Ch});
  reg_mul("Mul:mul_b", {c.B, c.N, c.N, c.Ch});
  reg_mul("Mul:final_mul", {c.B, c.N, c.N, c.Cz});
  reg_perm("Elementwise:perm_a", {0, 3, 1, 2}, {c.B, c.Ch, c.N, c.N});
  reg_perm("Elementwise:perm_b", {0, 3, 2, 1}, {c.B, c.Ch, c.N, c.N});
  reg_perm("Elementwise:perm_p", {0, 2, 3, 1}, {c.B, c.N, c.N, c.Ch});
  reg.register_key("MatMul:combine_matmul", [&c, hold, arg](const kge::progressive::PrimitiveRelation&,
      const std::vector<kge::progressive::ExecValue>& args, kge::progressive::ExecContext&) {
    MTensor* a = arg(args, 0); MTensor* b = arg(args, 1);
    MTensor o = alloc_t(c.e, {c.B, c.Ch, c.N, c.N});
    aclTensor* at = Eng::mk(a->d, {c.B * c.Ch, c.N, c.N});
    aclTensor* bt = Eng::mk(b->d, {c.B * c.Ch, c.N, c.N});
    aclTensor* ot = Eng::mk(o.d, {c.B * c.Ch, c.N, c.N});
    c.e.matmul(at, bt, ot);
    kge::progressive::ExecValue v; v.data = hold(std::move(o)); return v;
  });
}

}  // namespace kge::aclnn
