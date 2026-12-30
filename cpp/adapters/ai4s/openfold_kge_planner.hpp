#pragma once
// KGE-bound strategy planner: builds and verifies formal multi-protein ScenarioPlans
// and selects a strategy via an adapter cost model + in-process plan cache.
#include "openfold_attention_plan.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace kge::progressive {

struct OpenFoldPlanChoice {
  std::string module;
  std::string strategy;
  size_t groups = 0;
  size_t primitives = 0;
  size_t instances = 0;
  bool verified = false;
  double estimated_ms = 0.0;
  std::map<std::string, double> estimated_by_strategy;
  double cold_plan_ms = 0.0;
  double cache_hit_ms = 0.0;
  bool cache_hit = false;
  size_t candidates_verified = 0;
  std::map<std::string, double> build_ms_by_strategy;
  std::map<std::string, double> verify_ms_by_strategy;
  double select_ms = 0.0;
  bool forced = false;
  std::shared_ptr<const ScenarioPlan> plan;
};

struct OpenFoldBuiltPlan {
  ScenarioPlan plan;
  double build_ms = 0.0;
  double verify_ms = 0.0;
  bool verified = false;
};

inline OpenFoldBuiltPlan build_openfold_strategy_plan_timed(
    const std::string& module, const std::vector<int64_t>& lengths,
    const std::string& strategy, int64_t c_z = 16, int64_t c_hidden = 4) {
  if (lengths.empty()) throw std::invalid_argument("empty lengths");
  auto t0 = std::chrono::high_resolution_clock::now();
  auto tmpl = kge::ai4s::ai4s_template(module);
  int64_t max_len = *std::max_element(lengths.begin(), lengths.end());
  std::vector<RelationModuleInstance> insts;
  for (size_t i = 0; i < lengths.size(); ++i) {
    RelationModuleInstance in;
    in.id = i + 1; in.template_type = module; in.weight_storage = 1;
    in.dtype = 1; in.layout = 0;
    int64_t L = (strategy == "padded") ? max_len : lengths[i];
    in.shape = {1, L, L, c_z};
    in.write_ids = {i + 1};
    in.padding_equivalent = (strategy == "padded");
    insts.push_back(in);
  }
  ScenarioPlan sp;
  sp.instances = insts;
  for (auto& in : insts) {
    auto prims = expand_module_instance(tmpl, in);
    for (auto& p : prims) sp.primitives.push_back(std::move(p));
  }
  std::vector<size_t> assigned(sp.primitives.size(), 0);
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    if (assigned[i]) continue;
    const auto& p = sp.primitives[i];
    RelationGroup g; g.id = sp.groups.size() + 1;
    g.primitive_ids.push_back(p.id); assigned[i] = 1;
    for (size_t j = i + 1; j < sp.primitives.size(); ++j) {
      if (assigned[j]) continue;
      const auto& q = sp.primitives[j];
      if (strategy == "individual") continue;
      if (p.role != q.role || p.module_instance_id == q.module_instance_id) continue;
      if (strategy == "grouped" && p.shape != q.shape) continue;
      if (strategy == "padded" && !p.padding_equivalent) continue;
      bool legal = true;
      for (uint64_t id : g.primitive_ids) {
        auto it = std::find_if(sp.primitives.begin(), sp.primitives.end(),
                               [&](const PrimitiveRelation& x){return x.id == id;});
        if (it == sp.primitives.end() || !can_group_primitives(*it, q).ok) { legal = false; break; }
      }
      if (legal) { g.primitive_ids.push_back(q.id); assigned[j] = 1; }
    }
    g.group_key = p.template_type + ":" + p.role + ":" + strategy;
    g.contract = {"OpenFold legal grouping", "primitives=" + std::to_string(g.primitive_ids.size()), strategy, true};
    sp.groups.push_back(std::move(g));
  }
  sp.plan_contract = {"OpenFold KGE strategy plan", strategy, "formal template -> primitives -> groups", true};
  auto t1 = std::chrono::high_resolution_clock::now();
  auto vr = verify_scenario_plan(sp);
  auto t2 = std::chrono::high_resolution_clock::now();
  if (!vr.ok) throw std::invalid_argument("openfold strategy plan invalid: " + vr.reason);
  OpenFoldBuiltPlan out;
  out.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  out.verify_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  out.verified = vr.ok;
  out.plan = std::move(sp);
  return out;
}

inline ScenarioPlan build_openfold_strategy_plan(
    const std::string& module, const std::vector<int64_t>& lengths,
    const std::string& strategy, int64_t c_z = 16, int64_t c_hidden = 4) {
  return build_openfold_strategy_plan_timed(module, lengths, strategy, c_z, c_hidden).plan;
}

inline double estimate_openfold_strategy_ms(
    const std::string& module, const std::vector<int64_t>& lengths, const std::string& strategy) {
  // Adapter cost-profile constants calibrated from measured ACLNN multi-protein runs.
  // cost = launch_ms * groups + compute_unit * sum(L^3 * count * batch_efficiency)
  double launch_ms = 0.0, compute_unit = 0.0;
  if (module == "OpenFoldTriangleAttention") { launch_ms = 2.58; compute_unit = 40.5e-6; }
  else { launch_ms = 1.643; compute_unit = 17.94e-6; }
  auto eff = [](size_t b) { return 1.0 / (1.0 + 0.2 * static_cast<double>(b > 0 ? b - 1 : 0)); };
  double cost = 0.0; size_t groups = 0;
  if (strategy == "individual") {
    for (int64_t L : lengths) cost += compute_unit * std::pow(double(L), 3.0);
    groups = lengths.size();
  } else if (strategy == "grouped") {
    std::map<int64_t, size_t> counts;
    for (int64_t L : lengths) counts[L]++;
    for (auto& kv : counts) {
      groups++;
      double L3 = std::pow(double(kv.first), 3.0);
      cost += compute_unit * L3 * kv.second * eff(kv.second);
    }
  } else if (strategy == "padded") {
    int64_t maxL = *std::max_element(lengths.begin(), lengths.end());
    groups = 1;
    cost += compute_unit * std::pow(double(maxL), 3.0) * lengths.size() * eff(lengths.size());
  } else throw std::invalid_argument("unknown strategy: " + strategy);
  cost += launch_ms * groups;
  return cost;
}

inline OpenFoldPlanChoice select_openfold_kge_plan(
    const std::string& module, const std::vector<int64_t>& lengths,
    int64_t c_z = 16, int64_t c_hidden = 4,
    const std::string& forced_strategy = "",
    int64_t heads = 4, int64_t head_dim = 4) {
  if (!forced_strategy.empty() && forced_strategy != "individual" &&
      forced_strategy != "grouped" && forced_strategy != "padded")
    throw std::invalid_argument("unknown strategy: " + forced_strategy);
  static std::unordered_map<std::string, OpenFoldPlanChoice> cache;
  std::ostringstream key;
  key << module << "|" << c_z << "|" << c_hidden;
  for (int64_t L : lengths) key << "|" << L;
  key << "|heads=" << heads << "|head_dim=" << head_dim;
  if (!forced_strategy.empty()) key << "|forced:" << forced_strategy;
  OpenFoldPlanChoice out; out.module = module; out.instances = lengths.size();
  auto t0 = std::chrono::high_resolution_clock::now();
  auto it = cache.find(key.str());
  if (it != cache.end()) {
    out = it->second; out.cache_hit = true;
    auto t1 = std::chrono::high_resolution_clock::now();
    out.cache_hit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.cold_plan_ms = 0.0;
    return out;
  }
  if (!forced_strategy.empty()) {
    out.forced = true;
    auto built = build_openfold_strategy_plan_timed(module, lengths, forced_strategy,
                                                    c_z, c_hidden);
    out.build_ms_by_strategy[forced_strategy] = built.build_ms;
    out.verify_ms_by_strategy[forced_strategy] = built.verify_ms;
    auto ts0 = std::chrono::high_resolution_clock::now();
    double est = estimate_openfold_strategy_ms(module, lengths, forced_strategy);
    out.estimated_by_strategy[forced_strategy] = est;
    out.strategy = forced_strategy;
    out.groups = built.plan.groups.size();
    out.primitives = built.plan.primitives.size();
    out.verified = built.verified;
    out.candidates_verified = 1;
    out.estimated_ms = est;
    out.plan = std::make_shared<const ScenarioPlan>(std::move(built.plan));
    auto ts1 = std::chrono::high_resolution_clock::now();
    out.select_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
  } else {
    const std::vector<std::string> strategies = {"individual", "grouped", "padded"};
    std::string best; double best_cost = 1e300;
    for (const auto& s : strategies) {
      auto built = build_openfold_strategy_plan_timed(module, lengths, s, c_z, c_hidden);
      out.build_ms_by_strategy[s] = built.build_ms;
      out.verify_ms_by_strategy[s] = built.verify_ms;
      out.candidates_verified++;
      auto ts0 = std::chrono::high_resolution_clock::now();
      double est = estimate_openfold_strategy_ms(module, lengths, s);
      out.estimated_by_strategy[s] = est;
      if (est < best_cost) {
        best_cost = est; best = s;
        out.groups = built.plan.groups.size();
        out.primitives = built.plan.primitives.size();
        out.verified = built.verified;
        out.plan = std::make_shared<const ScenarioPlan>(std::move(built.plan));
      }
      auto ts1 = std::chrono::high_resolution_clock::now();
      out.select_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    }
    out.strategy = best; out.estimated_ms = best_cost;
    out.forced = false;
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  out.cold_plan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  cache[key.str()] = out;
  return out;
}

}  // namespace kge::progressive
