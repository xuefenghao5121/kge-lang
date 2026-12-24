#pragma once
#include "progressive_relation.hpp"
#include "module_template_registry.hpp"
#include <stdexcept>
#include <string>
namespace kge::qwen {
inline kge::progressive::RelationModuleTemplate qwen_template(const std::string& type) {
  using namespace kge::progressive;
  RelationModuleTemplate t; t.type = type; t.version = "1";
  if (type == "MoEExpertMLP") {
    t.weight_bindings = {"gate_up_down"};
    t.inputs = {"token_rows"}; t.outputs = {"token_rows_out"};
    t.primitives = {
      {OpKind::MatMul, "gate", "gate_up_down", "", {}, {"token_rows"}, "gate"},
      {OpKind::MatMul, "up", "gate_up_down", "", {}, {"token_rows"}, "up"},
      {OpKind::Silu, "silu", "", "", {0}, {"gate"}, "silu"},
      {OpKind::Mul, "act", "", "", {2, 1}, {"silu", "up"}, "act"},
      {OpKind::MatMul, "down", "gate_up_down", "", {3}, {"act"}, "token_rows_out"}};
  }
  else   if (type == "KVUnionReduce") {
    t.weight_bindings = {};
    t.inputs = {"kv_table", "indices"}; t.outputs = {"reduced_rows"};
    t.primitives = {
      {OpKind::Gather, "gather_kv", "", "", {}, {"kv_table", "indices"}, "gathered"},
      {OpKind::SegmentReduce, "reduce", "", "sum", {0}, {"gathered"}, "reduced_rows", {{"axis","0"}}}};
  }
  else   if (type == "BeamLMHead") {
    t.weight_bindings = {"lm_head"};
    t.inputs = {"hidden"}; t.outputs = {"logits"};
    t.primitives = {{OpKind::MatMul, "lm_head", "lm_head", "", {}, {"hidden"}, "logits"}};
  }
  else {
    throw std::invalid_argument("unknown module template: " + type);
  }
  t.layer_contract = {"template DAG/dependencies/weight bindings valid",
                      "template type/version/primitives", "expand to primitive relations", true};
  return t;
}
}  // namespace kge::qwen

namespace kge::qwen {
inline void register_qwen_templates(kge::progressive::ModuleTemplateRegistry& reg) {
  reg.register_template(qwen_template("MoEExpertMLP"));
  reg.register_template(qwen_template("KVUnionReduce"));
  reg.register_template(qwen_template("BeamLMHead"));
}
}  // namespace kge::qwen
