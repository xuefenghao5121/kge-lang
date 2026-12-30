// Host-only tests for the OpenFold KGE-bound strategy planner.
#include "openfold_kge_planner.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace kge::progressive;

static void check(bool ok, const char* what, int line) {
  if (!ok)
    throw std::runtime_error("test_openfold_kge_planner failed at line " +
                             std::to_string(line) + ": " + what);
}
#define CHECK(x) check((x), #x, __LINE__)

static bool approx(double a, double b, double tol = 1e-3) {
  return std::fabs(a - b) <= tol;
}

static const PrimitiveRelation& role_prim(const ScenarioPlan& sp,
                                          const std::string& role) {
  for (const auto& p : sp.primitives)
    if (p.role == role) return p;
  throw std::runtime_error("primitive role not found: " + role);
}

static std::string attr_of(const PrimitiveRelation& p, const std::string& key) {
  auto it = p.attrs.find(key);
  if (it == p.attrs.end())
    throw std::runtime_error("missing attr " + key + " on role " + p.role);
  return it->second;
}

static void test_t0_template_semantics_locked() {
  auto pair = build_openfold_strategy_plan("PairTransition", {59}, "individual",
                                           16, 32);
  CHECK(attr_of(role_prim(pair, "ln"), "normalized_shape") == "C");
  CHECK(attr_of(role_prim(pair, "lin1"), "out_dim") == "Ch");
  CHECK(attr_of(role_prim(pair, "lin1"), "bias") == "1");
  CHECK(role_prim(pair, "relu").op == OpKind::Elementwise);
  CHECK(attr_of(role_prim(pair, "relu"), "fn") == "relu");
  CHECK(role_prim(pair, "lin2").input_roles ==
        (std::vector<std::string>{"hidden_relu", "mask"}));
  CHECK(role_prim(pair, "lin2").deps.size() == 1);

  auto tri = build_openfold_strategy_plan("TriangleMultiplicativeUpdate", {59},
                                          "individual", 16, 8);
  CHECK(attr_of(role_prim(tri, "ln_in"), "normalized_shape") == "C");
  CHECK(attr_of(role_prim(tri, "ln_out"), "normalized_shape") == "Ch");
  CHECK(role_prim(tri, "perm_a").op == OpKind::Transpose);
  CHECK(attr_of(role_prim(tri, "perm_a"), "dims") == "0,3,1,2");
  CHECK(role_prim(tri, "perm_b").op == OpKind::Transpose);
  CHECK(attr_of(role_prim(tri, "perm_b"), "dims") == "0,3,2,1");
  CHECK(role_prim(tri, "perm_p").op == OpKind::Transpose);
  CHECK(attr_of(role_prim(tri, "perm_p"), "dims") == "0,2,3,1");
  CHECK(attr_of(role_prim(tri, "combine_matmul"), "bmm") == "1");
  CHECK(attr_of(role_prim(tri, "sigmoid_a"), "fn") == "sigmoid");
  CHECK(role_prim(tri, "sigmoid_a").input_roles ==
        (std::vector<std::string>{"a_g", "mask"}));
  CHECK(attr_of(role_prim(tri, "linear_a_g"), "out_dim") == "Ch");
  CHECK(attr_of(role_prim(tri, "linear_a_g"), "bias") == "1");
  CHECK(attr_of(role_prim(tri, "linear_z"), "out_dim") == "C");

  auto attn = build_openfold_strategy_plan("OpenFoldTriangleAttention", {59},
                                           "individual", 16, 4);
  CHECK(attr_of(role_prim(attn, "q"), "bias") == "0");
  CHECK(attr_of(role_prim(attn, "q"), "out_dim") == "H*D");
  CHECK(attr_of(role_prim(attn, "g"), "bias") == "1");
  CHECK(attr_of(role_prim(attn, "mask_input"), "mask_shape") == "B,N,1,1,N");
  CHECK(attr_of(role_prim(attn, "mask_input"), "mask_fill") == "1e9");
  CHECK(attr_of(role_prim(attn, "softmax"), "axis") == "-1");
  CHECK(attr_of(role_prim(attn, "sigmoid_g"), "fn") == "sigmoid");
  CHECK(role_prim(attn, "out").output == "pair_tensor_out");

  auto evo = build_openfold_strategy_plan("EvoformerSmallStack", {59},
                                          "individual", 16, 8);
  for (const char* role : {"q", "k", "v"}) {
    CHECK(attr_of(role_prim(evo, role), "bias") == "0");
    CHECK(attr_of(role_prim(evo, role), "out_dim") == "C");
  }
  CHECK(attr_of(role_prim(evo, "mask_input"), "mask_shape") == "B*N,N,N");
  CHECK(role_prim(evo, "res1").op == OpKind::Add);
  CHECK(role_prim(evo, "res1").input_roles ==
        (std::vector<std::string>{"a_out", "pair_tensor"}));
  CHECK(role_prim(evo, "res1").deps.size() == 1);
  CHECK(attr_of(role_prim(evo, "relu"), "fn") == "relu");
  CHECK(attr_of(role_prim(evo, "attn_out"), "bias") == "1");
  CHECK(attr_of(role_prim(evo, "fc1"), "out_dim") == "Ch");
  CHECK(attr_of(role_prim(evo, "fc2"), "bias") == "1");
  std::cout << "PASS openfold planner t0 semantics locked: modules=4\n";
}

struct ModuleSpec {
  const char* module;
  size_t primitives;
  int64_t c_hidden;
};

static void test_template_counts_and_fixtures() {
  const std::vector<ModuleSpec> specs = {
      {"PairTransition", 4, 32},
      {"TriangleMultiplicativeUpdate", 18, 8},
      {"OpenFoldTriangleAttention", 28, 4},
      {"EvoformerSmallStack", 21, 8}};
  const std::vector<std::string> strategies = {"individual", "grouped", "padded"};
  const std::vector<int64_t> fixture = {59, 59, 48, 48, 32, 32};
  const std::vector<int64_t> occurrence = {59, 59, 8, 8, 8, 8};
  const std::vector<int64_t> single = {59};

  for (const auto& spec : specs) {
    const size_t L = spec.primitives;
    // fixture-like lengths
    for (const auto& s : strategies) {
      auto sp = build_openfold_strategy_plan(spec.module, fixture, s, 16,
                                             spec.c_hidden);
      size_t expected_groups = (s == "individual") ? 6 * L
                              : (s == "grouped")    ? 3 * L
                                                    : L;
      CHECK(sp.primitives.size() == 6 * L);
      CHECK(sp.groups.size() == expected_groups);
      auto vr = verify_scenario_plan(sp);
      CHECK(vr.ok);
      std::cout << "SUMMARY " << spec.module << " " << s << " lengths=59,59,48,48,32,32"
                << " primitives=" << sp.primitives.size()
                << " groups=" << sp.groups.size()
                << " estimated_ms="
                << estimate_openfold_strategy_ms(spec.module, fixture, s) << "\n";
    }
    // repeated-shape lengths
    for (const auto& s : strategies) {
      auto sp = build_openfold_strategy_plan(spec.module, occurrence, s, 16,
                                             spec.c_hidden);
      size_t expected_groups = (s == "individual") ? 6 * L
                              : (s == "grouped")    ? 2 * L
                                                    : L;
      CHECK(sp.primitives.size() == 6 * L);
      CHECK(sp.groups.size() == expected_groups);
      CHECK(verify_scenario_plan(sp).ok);
    }
    // single instance
    for (const auto& s : strategies) {
      auto sp = build_openfold_strategy_plan(spec.module, single, s, 16,
                                             spec.c_hidden);
      CHECK(sp.primitives.size() == L);
      CHECK(sp.groups.size() == L);
      CHECK(verify_scenario_plan(sp).ok);
    }
  }

  // Appendix B.1 explicit values.
  auto attn_fixture_pad = build_openfold_strategy_plan(
      "OpenFoldTriangleAttention", fixture, "padded", 16, 4);
  CHECK(attn_fixture_pad.primitives.size() == 168 &&
        attn_fixture_pad.groups.size() == 28);
  auto attn_occ_grouped = build_openfold_strategy_plan(
      "OpenFoldTriangleAttention", occurrence, "grouped", 16, 4);
  CHECK(attn_occ_grouped.primitives.size() == 168 &&
        attn_occ_grouped.groups.size() == 56);
  auto attn_4_pad = build_openfold_strategy_plan(
      "OpenFoldTriangleAttention", {48, 48, 32, 32}, "padded", 16, 4);
  CHECK(attn_4_pad.primitives.size() == 112 && attn_4_pad.groups.size() == 28);
  auto attn_single = build_openfold_strategy_plan(
      "OpenFoldTriangleAttention", {59}, "individual", 16, 4);
  CHECK(attn_single.primitives.size() == 28 && attn_single.groups.size() == 28);

  auto evo_fixture_pad = build_openfold_strategy_plan(
      "EvoformerSmallStack", fixture, "padded", 16, 8);
  CHECK(evo_fixture_pad.primitives.size() == 126 &&
        evo_fixture_pad.groups.size() == 21);
  auto evo_occ_grouped = build_openfold_strategy_plan(
      "EvoformerSmallStack", occurrence, "grouped", 16, 8);
  CHECK(evo_occ_grouped.primitives.size() == 126 &&
        evo_occ_grouped.groups.size() == 42);
  auto evo_3_pad = build_openfold_strategy_plan(
      "EvoformerSmallStack", {48, 48, 32, 32}, "padded", 16, 8);
  CHECK(evo_3_pad.primitives.size() == 84 && evo_3_pad.groups.size() == 21);

  // T0 regression fix: PairTransition / TriangleMultiplicativeUpdate plans verify.
  for (const ModuleSpec& spec :
       std::vector<ModuleSpec>{{"PairTransition", 4, 32},
                               {"TriangleMultiplicativeUpdate", 18, 8}}) {
    for (const auto& s : strategies) {
      auto sp = build_openfold_strategy_plan(spec.module, {59, 59, 48}, s, 16,
                                             spec.c_hidden);
      CHECK(verify_scenario_plan(sp).ok);
      CHECK(sp.primitives.size() == 3 * spec.primitives);
    }
  }
  std::cout << "PASS openfold planner templates: modules=4 strategies=3 "
               "fixture_and_B1_counts=1 pair_triangle_verified=1\n";
}

static void test_auto_selection_and_cache() {
  const std::vector<int64_t> fixture = {59, 59, 48, 48, 32, 32};
  const std::vector<int64_t> varied = {59, 59, 8, 8, 8, 8};
  const std::vector<ModuleSpec> specs = {
      {"PairTransition", 4, 32},
      {"TriangleMultiplicativeUpdate", 18, 8},
      {"OpenFoldTriangleAttention", 28, 4},
      {"EvoformerSmallStack", 21, 8}};

  for (const auto& spec : specs) {
    auto a = select_openfold_kge_plan(spec.module, fixture, 16, spec.c_hidden);
    CHECK(a.strategy == "padded");
    CHECK(a.verified);
    CHECK(!a.forced);
    CHECK(a.candidates_verified == 3);
    CHECK(a.plan != nullptr);
    CHECK(a.build_ms_by_strategy.size() == 3);
    CHECK(a.verify_ms_by_strategy.size() == 3);
    for (const auto& kv : a.build_ms_by_strategy) CHECK(kv.second >= 0.0);
    for (const auto& kv : a.verify_ms_by_strategy) CHECK(kv.second >= 0.0);
    CHECK(a.select_ms >= 0.0);
    double eg = estimate_openfold_strategy_ms(spec.module, fixture, "grouped");
    double ei = estimate_openfold_strategy_ms(spec.module, fixture, "individual");
    double ep = estimate_openfold_strategy_ms(spec.module, fixture, "padded");
    CHECK(approx(a.estimated_by_strategy.at("grouped"), eg));
    CHECK(approx(a.estimated_by_strategy.at("individual"), ei));
    CHECK(approx(a.estimated_by_strategy.at("padded"), ep));
    CHECK(approx(a.estimated_ms, ep));
    CHECK(a.groups == spec.primitives);
    bool attn = std::string(spec.module) == "OpenFoldTriangleAttention";
    CHECK(approx(a.estimated_by_strategy.at("grouped"), attn ? 31.2799 : 15.3563));
    CHECK(approx(a.estimated_by_strategy.at("individual"), attn ? 43.7279 : 22.3708));
    CHECK(approx(a.estimated_by_strategy.at("padded"), attn ? 27.5335 : 12.6965));

    auto b = select_openfold_kge_plan(spec.module, varied, 16, spec.c_hidden);
    CHECK(b.strategy == "grouped");
    CHECK(b.verified);
    CHECK(!b.forced);
    CHECK(b.plan != nullptr);
    CHECK(b.candidates_verified == 3);
    CHECK(b.groups == 2 * spec.primitives);
    CHECK(approx(b.estimated_by_strategy.at("grouped"), attn ? 19.0749 : 9.4498));
    CHECK(approx(b.estimated_by_strategy.at("individual"), attn ? 32.1986 : 17.2637));
    CHECK(approx(b.estimated_by_strategy.at("padded"), attn ? 27.5335 : 12.6965));
  }

  // Cache hit on the second select for an otherwise fresh input.
  const std::vector<int64_t> fresh = {57, 57, 43};
  auto first = select_openfold_kge_plan("EvoformerSmallStack", fresh, 16, 8);
  CHECK(!first.cache_hit);
  CHECK(first.plan != nullptr);
  CHECK(first.verified);
  auto second = select_openfold_kge_plan("EvoformerSmallStack", fresh, 16, 8);
  CHECK(second.cache_hit);
  CHECK(second.plan != nullptr);
  CHECK(second.plan == first.plan);
  CHECK(second.cold_plan_ms == 0.0);
  std::cout << "PASS openfold planner auto: fixture=padded varied=grouped "
               "cache_hit=1 plan_ptr_nonnull=1\n";
}

static void test_cost_model_and_forced() {
  // individual cost is linear in the number of instances.
  double one = estimate_openfold_strategy_ms("EvoformerSmallStack", {37}, "individual");
  double four = estimate_openfold_strategy_ms("EvoformerSmallStack",
                                              {37, 37, 37, 37}, "individual");
  CHECK(approx(four, 4.0 * one, 1e-9));
  std::vector<int64_t> eight59(8, 59);
  double a1 = estimate_openfold_strategy_ms("OpenFoldTriangleAttention", {59},
                                            "individual");
  double a8 = estimate_openfold_strategy_ms("OpenFoldTriangleAttention", eight59,
                                            "individual");
  CHECK(approx(a8, 8.0 * a1, 1e-9));

  bool threw = false;
  try {
    (void)estimate_openfold_strategy_ms("EvoformerSmallStack", {59}, "unknown");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  // Forced strategy: only one candidate is built/verified.
  const std::vector<int64_t> lengths = {59, 59, 8, 8, 8, 8};
  auto forced = select_openfold_kge_plan("OpenFoldTriangleAttention", lengths, 16, 4,
                                         "individual");
  CHECK(forced.forced);
  CHECK(forced.strategy == "individual");
  CHECK(forced.candidates_verified == 1);
  CHECK(forced.groups == 6 * 28);
  CHECK(forced.primitives == 6 * 28);
  CHECK(forced.verified);
  CHECK(forced.plan != nullptr);
  CHECK(forced.build_ms_by_strategy.size() == 1);
  CHECK(forced.build_ms_by_strategy.count("individual") == 1);
  CHECK(forced.verify_ms_by_strategy.size() == 1);
  CHECK(forced.verify_ms_by_strategy.count("individual") == 1);
  CHECK(forced.estimated_by_strategy.size() == 1);
  CHECK(forced.estimated_by_strategy.count("individual") == 1);
  CHECK(forced.plan->groups.size() == forced.groups);

  auto forced_pair = select_openfold_kge_plan("PairTransition", {59, 48}, 16, 32,
                                             "padded");
  CHECK(forced_pair.forced);
  CHECK(forced_pair.strategy == "padded");
  CHECK(forced_pair.groups == 4);
  CHECK(forced_pair.primitives == 8);
  CHECK(forced_pair.plan != nullptr);
  CHECK(verify_scenario_plan(*forced_pair.plan).ok);

  threw = false;
  try {
    (void)select_openfold_kge_plan("OpenFoldTriangleAttention", {59}, 16, 4,
                                   "bogus");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  std::cout << "PASS openfold planner cost: individual_linear=1 "
               "unknown_strategy_fail_closed=1 forced=1 forced_pair_verified=1\n";
}

static void test_heads_cache_key() {
  const std::vector<int64_t> lens = {51, 51};
  auto a = select_openfold_kge_plan("OpenFoldTriangleAttention", lens, 16, 4, "", 4, 4);
  CHECK(!a.cache_hit);
  CHECK(a.plan != nullptr);
  auto b = select_openfold_kge_plan("OpenFoldTriangleAttention", lens, 16, 4, "", 8, 2);
  CHECK(!b.cache_hit);
  CHECK(b.plan != nullptr);
  auto c = select_openfold_kge_plan("OpenFoldTriangleAttention", lens, 16, 4, "", 4, 4);
  CHECK(c.cache_hit);
  CHECK(c.plan != nullptr);
  std::cout << "PASS openfold planner heads cache key: distinct_heads_miss=1 "
               "same_heads_hit=1\n";
}

int main() {
  try {
    test_t0_template_semantics_locked();
    test_template_counts_and_fixtures();
    test_auto_selection_and_cache();
    test_cost_model_and_forced();
    test_heads_cache_key();
    std::cout << "PASS openfold kge planner: all host checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL openfold kge planner: " << e.what() << "\n";
    return 1;
  }
}
