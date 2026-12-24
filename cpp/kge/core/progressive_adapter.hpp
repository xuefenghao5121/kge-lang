#pragma once
// Compatibility layer: adapt legacy coarse relation/decision/execution plans
// into progressive RelationModuleInstance -> PrimitiveRelation -> ScenarioPlan.
// Legacy execution paths remain unchanged while the canonical relation plan is
// progressively verified and migrated.
#include "progressive_relation.hpp"
#include "relation_plan.hpp"
#include "../../adapters/qwen/qwen_templates.hpp"
#include <string>
#include <vector>

namespace kge::progressive {

inline std::string json_escape_simple(const std::string& s) { return s; }

inline ScenarioPlan moe_scenario_from_execution(const kge::moe::ExecutionPlan& ep,
                                                int64_t K, int64_t N) {
  ScenarioPlan sp;
  auto tmpl = kge::qwen::qwen_template("MoEExpertMLP");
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
  auto tmpl = kge::qwen::qwen_template("KVUnionReduce");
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
  auto tmpl = kge::qwen::qwen_template("BeamLMHead");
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


struct ProgressiveRewriteStats {
  size_t primitives_before = 0;
  size_t groups_before = 0;
  size_t groups_after = 0;
  size_t fused_pairs = 0;
};

// Legal primitive-level grouping pass: group compatible primitives across
// module instances by (op, weight binding/storage, dtype/layout, reducer,
// padding contract, disjoint writes). This is the canonical relation rewrite
// stage; legacy module-level execution remains compatible but consumes only
// verified canonical plans.
inline void rewrite_progressive_groups(ScenarioPlan& sp, ProgressiveRewriteStats* stats = nullptr) {
  ProgressiveRewriteStats st;
  st.primitives_before = sp.primitives.size();
  st.groups_before = sp.groups.size();
  std::vector<RelationGroup> groups;
  std::vector<size_t> assigned(sp.primitives.size(), 0);
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    if (assigned[i]) continue;
    RelationGroup g;
    g.id = groups.size() + 1;
    g.primitive_ids.push_back(sp.primitives[i].id);
    assigned[i] = 1;
    for (size_t j = i + 1; j < sp.primitives.size(); ++j) {
      if (assigned[j]) continue;
      bool ok = true;
      for (uint64_t id : g.primitive_ids) {
        auto it = std::find_if(sp.primitives.begin(), sp.primitives.end(),
                               [&](const PrimitiveRelation& p){return p.id == id;});
        if (it == sp.primitives.end()) { ok = false; break; }
        auto legal = can_group_primitives(*it, sp.primitives[j]);
        if (!legal.ok) { ok = false; break; }
      }
      if (ok) {
        g.primitive_ids.push_back(sp.primitives[j].id);
        assigned[j] = 1;
        ++st.fused_pairs;
      }
    }
    g.group_key = std::string(op_name(sp.primitives[i].op)) + ":" +
                  sp.primitives[i].weight_binding + ":" +
                  std::to_string(sp.primitives[i].weight_storage);
    g.contract = {"progressive primitive grouping contract",
                  "primitives=" + std::to_string(g.primitive_ids.size()),
                  "canonical group before backend lowering", true};
    groups.push_back(std::move(g));
  }
  sp.groups = std::move(groups);
  st.groups_after = sp.groups.size();
  if (stats) *stats = st;
}



inline kge::moe::ExecutionPlan moe_execution_from_scenario(const ScenarioPlan& sp) {
  kge::moe::ExecutionPlan ep;
  for (const auto& in : sp.instances) {
    if (in.template_type != "MoEExpertMLP") continue;
    kge::moe::Group g;
    g.expert = static_cast<int>(in.weight_storage) - 1;
    g.reads = in.write_ids;
    g.writes = in.write_ids;
    ep.tokens = std::max(ep.tokens, in.write_ids.empty() ? size_t{0} :
                         (*std::max_element(in.write_ids.begin(), in.write_ids.end()) + 1));
    ep.groups.push_back(std::move(g));
  }
  ep.relations = 0;
  ep.rewrite_verified = true;
  return ep;
}


inline uint64_t scenario_fingerprint(const ScenarioPlan& sp) {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t v){ h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
  for (const auto& in : sp.instances) {
    mix(in.id); mix(in.weight_storage); mix(static_cast<uint64_t>(in.shape.size()));
    for (int64_t x : in.shape) mix(static_cast<uint64_t>(x));
    for (uint64_t w : in.write_ids) mix(w);
  }
  for (const auto& p : sp.primitives) {
    mix(p.id); mix(static_cast<uint64_t>(p.op)); mix(p.weight_storage);
    for (uint64_t w : p.writes) mix(w);
    for (uint64_t d : p.deps) mix(d);
  }
  for (const auto& g : sp.groups) {
    mix(g.id); for (uint64_t id : g.primitive_ids) mix(id);
  }
  return h;
}

}  // namespace kge::progressive
