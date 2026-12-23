#pragma once
// Compatibility layer: adapt legacy coarse relation/decision/execution plans
// into progressive RelationModuleInstance -> PrimitiveRelation -> ScenarioPlan.
// Legacy execution paths remain unchanged while the canonical relation plan is
// progressively verified and migrated.
#include "progressive_relation.hpp"
#include "relation_plan.hpp"
#include <string>
#include <vector>

namespace kge::progressive {

inline std::string json_escape_simple(const std::string& s) { return s; }

inline ScenarioPlan moe_scenario_from_execution(const kge::moe::ExecutionPlan& ep,
                                                int64_t K, int64_t N) {
  ScenarioPlan sp;
  auto tmpl = builtin_template("MoEExpertMLP");
  for (size_t gi = 0; gi < ep.groups.size(); ++gi) {
    const auto& g = ep.groups[gi];
    RelationModuleInstance in;
    in.id = gi + 1;
    in.template_type = tmpl.type;
    in.weight_storage = static_cast<uint64_t>(g.expert + 1);
    in.dtype = 1; in.layout = 0;
    in.shape = {static_cast<int64_t>(g.reads.size()), K, N};
    in.write_ids = g.writes;
    auto prims = expand_module_instance(tmpl, in);
    sp.instances.push_back(in);
    for (auto& p : prims) sp.primitives.push_back(std::move(p));
  }
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    RelationGroup grp;
    grp.id = i + 1;
    grp.primitive_ids = {sp.primitives[i].id};
    grp.group_key = sp.primitives[i].template_type + ":" + sp.primitives[i].role;
    grp.contract = {"primitive group contract", "single primitive", "compatibility path", true};
    sp.groups.push_back(std::move(grp));
  }
  sp.plan_contract = {"progressive compatibility scenario plan",
                      "module instances expanded to primitives",
                      "verified canonical plan before backend lowering", true};
  return sp;
}

inline ScenarioPlan kv_scenario_from_groups(size_t num_groups, size_t relations,
                                            int64_t rows, int64_t width) {
  ScenarioPlan sp;
  auto tmpl = builtin_template("KVUnionReduce");
  for (size_t gi = 0; gi < num_groups; ++gi) {
    RelationModuleInstance in;
    in.id = gi + 1; in.template_type = tmpl.type; in.weight_storage = 0;
    in.shape = {rows, width}; in.reducer = "sum";
    in.write_ids = {static_cast<uint64_t>(gi + 1)};
    auto prims = expand_module_instance(tmpl, in);
    sp.instances.push_back(in);
    for (auto& p : prims) sp.primitives.push_back(std::move(p));
  }
  (void)relations;
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    RelationGroup grp; grp.id = i + 1; grp.primitive_ids = {sp.primitives[i].id};
    grp.group_key = sp.primitives[i].template_type + ":" + sp.primitives[i].role;
    grp.contract = {"primitive group contract", "single primitive", "compatibility path", true};
    sp.groups.push_back(std::move(grp));
  }
  sp.plan_contract = {"progressive KV scenario plan", "KV groups -> gather+reduce primitives",
                      "verified canonical plan before backend lowering", true};
  return sp;
}

inline ScenarioPlan beam_scenario_from_branches(size_t branches, int64_t H, int64_t V) {
  ScenarioPlan sp;
  auto tmpl = builtin_template("BeamLMHead");
  RelationModuleInstance in;
  in.id = 1; in.template_type = tmpl.type; in.weight_storage = 1;
  in.shape = {static_cast<int64_t>(branches), H, V};
  in.write_ids = {1};
  auto prims = expand_module_instance(tmpl, in);
  sp.instances.push_back(in);
  for (auto& p : prims) sp.primitives.push_back(std::move(p));
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    RelationGroup grp; grp.id = i + 1; grp.primitive_ids = {sp.primitives[i].id};
    grp.group_key = sp.primitives[i].template_type + ":" + sp.primitives[i].role;
    grp.contract = {"primitive group contract", "single primitive", "compatibility path", true};
    sp.groups.push_back(std::move(grp));
  }
  sp.plan_contract = {"progressive Beam scenario plan", "bounded branches -> lm_head primitive",
                      "verified canonical plan before backend lowering", true};
  return sp;
}

inline bool verify_and_count(const ScenarioPlan& sp, size_t* primitives, size_t* groups) {
  auto res = verify_scenario_plan(sp);
  if (!res.ok) return false;
  if (primitives) *primitives = sp.primitives.size();
  if (groups) *groups = sp.groups.size();
  return true;
}

}  // namespace kge::progressive
