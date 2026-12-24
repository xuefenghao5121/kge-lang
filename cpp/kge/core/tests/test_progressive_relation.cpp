#include "progressive_relation.hpp"
#include "ai4s_templates.hpp"
#include <iostream>
int main() {
  using namespace kge::progressive;
  RelationModuleInstance mi{1, "GNOBlock", 7, 1, 0, {42282, 32}, {1, 2}, "sum", false};
  auto t = kge::ai4s::ai4s_template("GNOBlock");
  auto prims = expand_module_instance(t, mi);
  if (prims.size() != 7) return 1;
  ScenarioPlan plan;
  plan.instances.push_back(mi);
  plan.primitives = prims;
  plan.groups.push_back({1, {prims[0].id}, "op:Gather", {"group contract", "1 primitive", "single launch", true}});
  for (size_t i = 1; i < prims.size(); ++i)
    plan.groups.push_back({static_cast<uint64_t>(i+1), {prims[i].id}, "single", {"group contract","1 primitive","single launch",true}});
  plan.plan_contract = {"scenario plan contract","module expansion/groups","ACLNN/GE lowering",true};
  auto res = verify_scenario_plan(plan);
  if (!res.ok) { std::cerr << res.reason << "\n"; return 2; }
  RelationModuleInstance p1{2, "PairModule", 9, 1, 0, {1, 59, 59, 16}, {10}, "sum", false};
  auto pt = kge::ai4s::ai4s_template("PairModule");
  auto pp = expand_module_instance(pt, p1);
  if (pp.size() != 5) return 3;
  // same op/shape pair primitives with different writes can group; different writes same weight legal
  RelationModuleInstance p2 = p1; p2.id = 3; p2.write_ids = {11};
  auto pp2 = expand_module_instance(pt, p2);
  auto g = can_group_primitives(pp[0], pp2[0]);
  if (!g.ok) return 4;
  std::cout << "PASS progressive relation hierarchy: GNO primitives=" << prims.size()
            << " Pair primitives=" << pp.size() << " scenario_verified=1\n";
  return 0;
}
