#pragma once
// AI4S adapter template registration entry point.
#include "module_template_registry.hpp"
namespace kge::ai4s {
inline void register_ai4s_templates(kge::progressive::ModuleTemplateRegistry& reg) {
  using namespace kge::progressive;
  // Compatibility bridge: templates are still defined in core builtin_template
  // during migration; ownership/registration now lives in the AI4S adapter.
  reg.register_template(builtin_template("GNOBlock"));
  reg.register_template(builtin_template("PairModule"));
  reg.register_template(builtin_template("PairTransition"));
  reg.register_template(builtin_template("TriangleMultiplicativeUpdate"));
}
}
