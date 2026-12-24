#include "module_template_registry.hpp"
#include "ai4s_templates.hpp"
#include <iostream>
int main() {
  using namespace kge::progressive;
  ModuleTemplateRegistry reg;
  reg.register_template(kge::ai4s::ai4s_template("PairTransition"));
  if (!reg.contains("PairTransition") || reg.size() != 1) return 1;
  auto& t = reg.get("PairTransition");
  if (t.primitives.size() != 4) return 2;
  bool threw = false;
  try { reg.get("does_not_exist"); } catch (const std::invalid_argument&) { threw = true; }
  if (!threw) return 3;
  std::cout << "PASS module template registry: types=" << reg.size()
            << " PairTransition_primitives=" << t.primitives.size() << " unknown_fail_closed=1\n";
  return 0;
}
