#pragma once
// Qwen/MoE/KV/Beam adapter template registration entry point.
#include "module_template_registry.hpp"
namespace kge::qwen {
inline void register_qwen_templates(kge::progressive::ModuleTemplateRegistry& reg) {
  using namespace kge::progressive;
  reg.register_template(builtin_template("MoEExpertMLP"));
  reg.register_template(builtin_template("KVUnionReduce"));
  reg.register_template(builtin_template("BeamLMHead"));
}
}
