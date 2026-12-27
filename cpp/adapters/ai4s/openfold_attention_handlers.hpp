#pragma once
// Minimal real attention handlers (masked softmax first) wired to shared ACLNN backend.
#include "aclnn_handler_registry.hpp"
#include <memory>
#include <vector>

namespace kge::aclnn {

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

}  // namespace kge::aclnn
