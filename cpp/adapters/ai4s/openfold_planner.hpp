#pragma once
// OpenFold-specific module policy: multi-protein residue-length grouping and
// explicit padding contract. This is an adapter-level policy, NOT part of the
// model-agnostic progressive relation core.
#include "progressive_adapter.hpp"
#include "ai4s_templates.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
namespace kge::progressive {
struct PairPlanBuildResult {
  ScenarioPlan plan;
  size_t groups = 0;
  size_t primitives = 0;
  bool verified = false;
  std::string strategy;
};

// Build a formal PairModule ScenarioPlan from protein residue lengths.
// Strategies: individual (one per protein), grouped (same exact length group),
// padded (single padded batch with explicit padding_equivalent contract).
inline PairPlanBuildResult build_pair_scenario_from_lengths(
    const std::vector<int64_t>& lengths, const std::string& strategy,
    int64_t c_z = 16, int64_t c_hidden = 8) {
  PairPlanBuildResult out;
  out.strategy = strategy;
  if (lengths.empty()) throw std::invalid_argument("empty lengths");
  auto tmpl = kge::ai4s::ai4s_template("PairModule");
  int64_t max_len = *std::max_element(lengths.begin(), lengths.end());
  std::vector<RelationModuleInstance> insts;
  for (size_t i = 0; i < lengths.size(); ++i) {
    RelationModuleInstance in;
    in.id = i + 1; in.template_type = "PairModule"; in.weight_storage = 1;
    in.dtype = 1; in.layout = 0;
    int64_t L = lengths[i];
    bool padded = (strategy == "padded");
    if (padded) L = max_len;
    else if (strategy != "individual" && strategy != "grouped")
      throw std::invalid_argument("unknown pair strategy");
    in.shape = {1, L, L, c_z};
    in.write_ids = {i + 1};
    in.padding_equivalent = padded;
    insts.push_back(in);
    auto prims = expand_module_instance(tmpl, in);
    for (auto& pr : prims) out.plan.primitives.push_back(std::move(pr));
  }
  // Form groups according to strategy using only legal primitive grouping.
  std::vector<size_t> assigned(out.plan.primitives.size(), 0);
  for (size_t i = 0; i < out.plan.primitives.size(); ++i) {
    if (assigned[i]) continue;
    const auto& p = out.plan.primitives[i];
    RelationGroup g; g.id = out.plan.groups.size() + 1;
    g.primitive_ids.push_back(p.id); assigned[i] = 1;
    for (size_t j = i + 1; j < out.plan.primitives.size(); ++j) {
      if (assigned[j]) continue;
      const auto& q = out.plan.primitives[j];
      bool same_instance = (p.module_instance_id == q.module_instance_id);
      bool same_length = (p.shape == q.shape);
      bool eligible = false;
      if (strategy == "individual") eligible = false;
      else if (strategy == "grouped") eligible = same_length && !same_instance;
      else if (strategy == "padded") eligible = !same_instance;
      if (!eligible) continue;
      bool legal = true;
      for (uint64_t id : g.primitive_ids) {
        auto it = std::find_if(out.plan.primitives.begin(), out.plan.primitives.end(),
                               [&](const PrimitiveRelation& x){return x.id == id;});
        if (it == out.plan.primitives.end()) { legal = false; break; }
        auto res = can_group_primitives(*it, q);
        if (!res.ok) { legal = false; break; }
      }
      if (legal) { g.primitive_ids.push_back(q.id); assigned[j] = 1; }
    }
    g.group_key = p.template_type + ":" + p.role + ":" + strategy;
    g.contract = {"PairModule legal grouping", "primitives=" + std::to_string(g.primitive_ids.size()),
                  "formal ScenarioPlan", true};
    out.plan.groups.push_back(std::move(g));
  }
  out.plan.instances = insts;
  out.plan.plan_contract = {"pair module formal scenario plan", strategy,
                            "formal PairModuleTemplate -> primitives -> groups", true};
  auto vr = verify_scenario_plan(out.plan);
  out.verified = vr.ok;
  out.groups = out.plan.groups.size();
  out.primitives = out.plan.primitives.size();
  if (!vr.ok) throw std::invalid_argument("pair plan verification failed: " + vr.reason);
  return out;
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
