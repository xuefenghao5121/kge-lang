#pragma once
// Model/scenario-agnostic module template registry. Adapters register their
// RelationModuleTemplate definitions here; core planner/interpreter look up by
// template type without hardcoding AI4S/MoE/KV/Beam templates.
#include "progressive_relation.hpp"
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace kge::progressive {

class ModuleTemplateRegistry {
 public:
  void register_template(RelationModuleTemplate t) {
    if (t.type.empty()) throw std::invalid_argument("empty template type");
    templates_[t.type] = std::move(t);
  }
  bool contains(const std::string& type) const { return templates_.count(type) != 0; }
  const RelationModuleTemplate& get(const std::string& type) const {
    auto it = templates_.find(type);
    if (it == templates_.end()) throw std::invalid_argument("unknown module template: " + type);
    return it->second;
  }
  std::vector<std::string> types() const {
    std::vector<std::string> out;
    for (const auto& kv : templates_) out.push_back(kv.first);
    return out;
  }
  size_t size() const { return templates_.size(); }
 private:
  std::unordered_map<std::string, RelationModuleTemplate> templates_;
};

}  // namespace kge::progressive
