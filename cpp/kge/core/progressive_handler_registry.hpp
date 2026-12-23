#pragma once
// Shared declarative handler registry for progressive primitive interpreters.
// Backends register handler groups by op/roles once; model runners install the
// registry instead of duplicating per-op lambdas and key naming.
#include "progressive_executor.hpp"
#include <set>
#include <string>
#include <vector>

namespace kge::progressive {

class HandlerRegistry {
 public:
  void register_role(OpKind op, const std::string& role, PrimitiveHandler handler) {
    entries_[std::string(op_name(op)) + ":" + role] = std::move(handler);
  }
  void register_key(const std::string& key, PrimitiveHandler handler) {
    entries_[key] = std::move(handler);
  }
  void register_roles(OpKind op, const std::vector<std::string>& roles,
                      PrimitiveHandler handler) {
    for (const auto& r : roles) register_role(op, r, handler);
  }
  void register_op(OpKind op, PrimitiveHandler handler) {
    entries_[op_name(op)] = std::move(handler);
  }
  void register_wildcard(OpKind op, PrimitiveHandler handler) {
    entries_[std::string(op_name(op)) + ":*"] = std::move(handler);
  }
  void install(PrimitiveInterpreter& interp) const {
    for (const auto& kv : entries_) interp.register_handler(kv.first, kv.second);
  }
  std::vector<std::string> missing_for(const ScenarioPlan& plan) const {
    std::vector<std::string> out;
    PrimitiveInterpreter probe;
    install(probe);
    for (const auto& p : plan.primitives) {
      if (!probe.has_handler(p)) out.push_back(std::string(op_name(p.op)) + ":" + p.role);
    }
    return out;
  }
  size_t size() const { return entries_.size(); }

 private:
  std::unordered_map<std::string, PrimitiveHandler> entries_;
};

}  // namespace kge::progressive
