// Host-only ScenarioPlan JSON v1 contract tests (J1-J8).
#include "scenario_plan_json.hpp"
#include "openfold_kge_planner.hpp"
#include "openfold_attention_plan.hpp"
#include "ai4s_templates.hpp"
#include "progressive_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace kge::progressive;
using namespace kge::progressive::plan_json;

static void check(bool ok, const char* what, int line) {
  if (!ok)
    throw std::runtime_error("test_scenario_plan_json failed at line " +
                             std::to_string(line) + ": " + what);
}
#define CHECK(x) check((x), #x, __LINE__)

static void expect_invalid(const std::string& text, const std::string& fragment,
                           const std::string& label) {
  try {
    (void)scenario_plan_from_json(text);
  } catch (const std::invalid_argument& e) {
    std::string msg = e.what();
    if (!fragment.empty() && msg.find(fragment) == std::string::npos)
      throw std::runtime_error(label + ": message missing '" + fragment + "': " + msg);
    return;
  }
  throw std::runtime_error(label + ": expected std::invalid_argument");
}

static std::string replace_first(std::string text, const std::string& from,
                                 const std::string& to) {
  size_t pos = text.find(from);
  if (pos == std::string::npos)
    throw std::runtime_error("replace_first pattern not found: " + from);
  text.replace(pos, from.size(), to);
  return text;
}

static std::string recompute_content_fp_text(const std::string& text) {
  plan_json::detail::Parser parser(text);
  auto root = parser.parse();
  auto core = root;
  core.obj.erase("source");
  core.obj.erase("fingerprints");
  core.obj.erase("timing_ms");
  core.obj.erase("progressive_plan_verified");
  plan_json::detail::check_core_value(core, "");
  std::string core_text = plan_json::detail::serialize_to_string(core);
  uint64_t h = kge::cache::fnv1a64(core_text.data(), core_text.size());
  const auto& fp = root.obj.at("fingerprints").obj.at("content");
  std::string needle = "\"content\":\"" + fp.s + "\"";
  size_t pos = text.find(needle);
  if (pos == std::string::npos)
    throw std::runtime_error("recompute_content_fp_text: content field not found");
  std::string out = text;
  out.replace(pos, needle.size(), "\"content\":\"" + std::to_string(h) + "\"");
  return out;
}

static std::string tamper_and_rehash(const std::string& text, const std::string& from,
                                     const std::string& to) {
  return recompute_content_fp_text(replace_first(text, from, to));
}

static void write_file(const std::string& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot open for write: " + path);
  out << text;
  if (!out) throw std::runtime_error("write failed: " + path);
}

static bool same_contract(const ContractDescriptor& a, const ContractDescriptor& b) {
  return a.contract == b.contract && a.observation == b.observation &&
         a.impact == b.impact && a.verified == b.verified;
}

static void compare_plans(const ScenarioPlan& a, const ScenarioPlan& b) {
  CHECK(a.instances.size() == b.instances.size());
  for (size_t i = 0; i < a.instances.size(); ++i) {
    const auto& x = a.instances[i];
    const auto& y = b.instances[i];
    CHECK(x.id == y.id);
    CHECK(x.template_type == y.template_type);
    CHECK(x.weight_storage == y.weight_storage);
    CHECK(x.dtype == y.dtype);
    CHECK(x.layout == y.layout);
    CHECK(x.shape == y.shape);
    CHECK(x.write_ids == y.write_ids);
    CHECK(x.reducer == y.reducer);
    CHECK(x.padding_equivalent == y.padding_equivalent);
  }
  CHECK(a.primitives.size() == b.primitives.size());
  for (size_t i = 0; i < a.primitives.size(); ++i) {
    const auto& x = a.primitives[i];
    const auto& y = b.primitives[i];
    CHECK(x.id == y.id);
    CHECK(x.module_instance_id == y.module_instance_id);
    CHECK(x.template_type == y.template_type);
    CHECK(x.layer == y.layer);
    CHECK(x.op == y.op);
    CHECK(x.role == y.role);
    CHECK(x.output == y.output);
    CHECK(x.weight_storage == y.weight_storage);
    CHECK(x.weight_binding == y.weight_binding);
    CHECK(x.dtype == y.dtype);
    CHECK(x.layout == y.layout);
    CHECK(x.shape == y.shape);
    CHECK(x.reads == y.reads);
    CHECK(x.writes == y.writes);
    CHECK(x.reducer == y.reducer);
    CHECK(x.deps == y.deps);
    CHECK(x.padding_equivalent == y.padding_equivalent);
    CHECK(same_contract(x.contract, y.contract));
    CHECK(x.input_roles == y.input_roles);
    CHECK(x.attrs == y.attrs);
  }
  CHECK(a.groups.size() == b.groups.size());
  for (size_t i = 0; i < a.groups.size(); ++i) {
    const auto& x = a.groups[i];
    const auto& y = b.groups[i];
    CHECK(x.id == y.id);
    CHECK(x.primitive_ids == y.primitive_ids);
    CHECK(x.group_key == y.group_key);
    CHECK(same_contract(x.contract, y.contract));
  }
  CHECK(same_contract(a.plan_contract, b.plan_contract));
}

static void compare_meta(const PlanJsonMeta& a, const PlanJsonMeta& b) {
  CHECK(a.module == b.module);
  CHECK(a.strategy == b.strategy);
  CHECK(a.module_params == b.module_params);
  CHECK(a.residue_lengths == b.residue_lengths);
  CHECK(a.source_tool == b.source_tool);
  CHECK(a.source_tool_version == b.source_tool_version);
  CHECK(a.timing_ms.size() == b.timing_ms.size());
  for (const auto& kv : a.timing_ms) {
    auto it = b.timing_ms.find(kv.first);
    CHECK(it != b.timing_ms.end());
    CHECK(std::fabs(it->second - kv.second) <= 1e-12);
  }
}

static const PrimitiveRelation& prim_by_role(const ScenarioPlan& sp,
                                             const std::string& role, int line) {
  for (const auto& p : sp.primitives)
    if (p.role == role) return p;
  throw std::runtime_error("test_scenario_plan_json failed at line " +
                           std::to_string(line) + ": primitive role not found: " + role);
}
#define PRIM(sp, role) prim_by_role((sp), (role), __LINE__)

static const PrimitiveRelation& prim_by_id(const ScenarioPlan& sp, uint64_t id, int line) {
  for (const auto& p : sp.primitives)
    if (p.id == id) return p;
  throw std::runtime_error("test_scenario_plan_json failed at line " +
                           std::to_string(line) + ": primitive id not found: " +
                           std::to_string(id));
}
#define PRIM_ID(sp, id) prim_by_id((sp), (id), __LINE__)

static void expect_attr(const PrimitiveRelation& p, const std::string& key,
                        const std::string& expected, int line) {
  auto it = p.attrs.find(key);
  if (it == p.attrs.end())
    throw std::runtime_error("test_scenario_plan_json failed at line " +
                             std::to_string(line) + ": primitive role=" + p.role +
                             " missing attr " + key);
  if (it->second != expected)
    throw std::runtime_error("test_scenario_plan_json failed at line " +
                             std::to_string(line) + ": primitive role=" + p.role +
                             " attr " + key + " expected '" + expected + "' got '" +
                             it->second + "'");
}
#define EXPECT_ATTR(p, k, v) expect_attr((p), (k), (v), __LINE__)

static void expect_inputs(const PrimitiveRelation& p,
                          std::initializer_list<const char*> expected, int line) {
  std::vector<std::string> exp;
  for (const char* s : expected) exp.push_back(s);
  if (p.input_roles != exp) {
    std::string got;
    for (const auto& s : p.input_roles) {
      if (!got.empty()) got += ",";
      got += s;
    }
    throw std::runtime_error("test_scenario_plan_json failed at line " +
                             std::to_string(line) + ": primitive role=" + p.role +
                             " inputs mismatch, got [" + got + "]");
  }
}
#define EXPECT_INPUTS(p, ...) expect_inputs((p), {__VA_ARGS__}, __LINE__)

static PlanJsonMeta make_meta(const std::string& module, const std::string& strategy,
                              const std::vector<int64_t>& lengths) {
  PlanJsonMeta meta;
  meta.module = module;
  meta.strategy = strategy;
  meta.residue_lengths = lengths;
  meta.source_tool = "test_scenario_plan_json";
  meta.source_tool_version = 1;
  if (module == "OpenFoldTriangleAttention") {
    meta.module_params = {{"c_z", 16}, {"heads", 4}, {"head_dim", 4}};
  } else if (module == "PairTransition") {
    meta.module_params = {{"c_z", 16}, {"c_hidden", 32}};
  } else if (module == "EvoformerSmallStack") {
    meta.module_params = {{"c_z", 16}, {"c_hidden", 8}};
  } else {
    meta.module_params = {{"c_z", 16}, {"c_hidden", 8}};
  }
  meta.timing_ms = {{"cold_plan", 1.5},
                    {"build.individual", 0.5},
                    {"build.grouped", 0.6},
                    {"build.padded", 0.7},
                    {"verify.individual", 0.1},
                    {"verify.grouped", 0.2},
                    {"verify.padded", 0.3},
                    {"select", 0.05}};
  return meta;
}

static int64_t meta_c_hidden(const PlanJsonMeta& meta) {
  auto it = meta.module_params.find("c_hidden");
  return it == meta.module_params.end() ? 4 : it->second;
}

static bool has_string(const std::vector<std::string>& v, const std::string& s) {
  return std::find(v.begin(), v.end(), s) != v.end();
}

static void assert_t0_semantics(const std::string& module, const ScenarioPlan& sp,
                                const std::string& ctx) {
  auto tmpl = kge::ai4s::ai4s_template(module);
  (void)ctx;
  CHECK(has_string(tmpl.inputs, "mask"));  // template declares mask input
  CHECK(verify_scenario_plan(sp).ok);
  if (module == "PairTransition") {
    const auto& ln = PRIM(sp, "ln");
    CHECK(ln.op == OpKind::LayerNorm);
    EXPECT_ATTR(ln, "normalized_shape", "C");
    CHECK(ln.output == "normed");
    EXPECT_INPUTS(ln, "pair_tensor");
    const auto& lin1 = PRIM(sp, "lin1");
    CHECK(lin1.op == OpKind::MatMul);
    EXPECT_ATTR(lin1, "out_dim", "Ch");
    EXPECT_ATTR(lin1, "bias", "1");
    CHECK(lin1.output == "hidden");
    const auto& relu = PRIM(sp, "relu");
    CHECK(relu.op == OpKind::Elementwise);
    EXPECT_ATTR(relu, "fn", "relu");
    CHECK(relu.output == "hidden_relu");
    EXPECT_INPUTS(relu, "hidden");
    const auto& lin2 = PRIM(sp, "lin2");
    CHECK(lin2.op == OpKind::MatMul);
    EXPECT_ATTR(lin2, "out_dim", "C");
    EXPECT_ATTR(lin2, "bias", "1");
    CHECK(lin2.output == "pair_tensor_out");
    EXPECT_INPUTS(lin2, "hidden_relu", "mask");
    CHECK(lin2.deps.size() == 1);
    const auto& dep = PRIM_ID(sp, lin2.deps[0]);
    CHECK(dep.role == "relu");
    CHECK(dep.output == "hidden_relu");
  } else if (module == "TriangleMultiplicativeUpdate") {
    const auto& ln_in = PRIM(sp, "ln_in");
    CHECK(ln_in.op == OpKind::LayerNorm);
    EXPECT_ATTR(ln_in, "normalized_shape", "C");
    CHECK(ln_in.output == "z_norm");
    EXPECT_INPUTS(ln_in, "pair_tensor");
    const auto& ln_out = PRIM(sp, "ln_out");
    CHECK(ln_out.op == OpKind::LayerNorm);
    EXPECT_ATTR(ln_out, "normalized_shape", "Ch");
    CHECK(ln_out.output == "combined_norm");
    EXPECT_INPUTS(ln_out, "combined");
    const auto& perm_a = PRIM(sp, "perm_a");
    CHECK(perm_a.op == OpKind::Transpose);
    EXPECT_ATTR(perm_a, "dims", "0,3,1,2");
    CHECK(perm_a.output == "a_perm");
    EXPECT_INPUTS(perm_a, "a");
    const auto& perm_b = PRIM(sp, "perm_b");
    CHECK(perm_b.op == OpKind::Transpose);
    EXPECT_ATTR(perm_b, "dims", "0,3,2,1");
    CHECK(perm_b.output == "b_perm");
    EXPECT_INPUTS(perm_b, "b");
    const auto& perm_p = PRIM(sp, "perm_p");
    CHECK(perm_p.op == OpKind::Transpose);
    EXPECT_ATTR(perm_p, "dims", "0,2,3,1");
    CHECK(perm_p.output == "combined");
    EXPECT_INPUTS(perm_p, "combined_bmm");
    const auto& combine = PRIM(sp, "combine_matmul");
    CHECK(combine.op == OpKind::MatMul);
    EXPECT_ATTR(combine, "bmm", "1");
    CHECK(combine.deps.size() == 2);
    EXPECT_INPUTS(combine, "a_perm", "b_perm");
    CHECK(combine.output == "combined_bmm");
    const auto& sig_a = PRIM(sp, "sigmoid_a");
    CHECK(sig_a.op == OpKind::Elementwise);
    EXPECT_ATTR(sig_a, "fn", "sigmoid");
    EXPECT_INPUTS(sig_a, "a_g", "mask");
    CHECK(sig_a.deps.size() == 1);
    CHECK(sig_a.output == "a_g_sig");
    const auto& sig_b = PRIM(sp, "sigmoid_b");
    CHECK(sig_b.op == OpKind::Elementwise);
    EXPECT_ATTR(sig_b, "fn", "sigmoid");
    EXPECT_INPUTS(sig_b, "b_g", "mask");
    CHECK(sig_b.deps.size() == 1);
    CHECK(sig_b.output == "b_g_sig");
    EXPECT_ATTR(PRIM(sp, "sigmoid_g"), "fn", "sigmoid");
    struct LinearExpect {
      const char* role;
      const char* out_dim;
      const char* bias;
    };
    const std::vector<LinearExpect> linears = {
        {"linear_a_g", "Ch", "1"}, {"linear_a_p", "Ch", "1"},
        {"linear_b_g", "Ch", "1"}, {"linear_b_p", "Ch", "1"},
        {"linear_z", "C", "1"},    {"linear_g", "C", "1"}};
    for (const auto& exp : linears) {
      const auto& p = PRIM(sp, exp.role);
      CHECK(p.op == OpKind::MatMul);
      EXPECT_ATTR(p, "out_dim", exp.out_dim);
      EXPECT_ATTR(p, "bias", exp.bias);
    }
  } else if (module == "OpenFoldTriangleAttention") {
    const auto& ln = PRIM(sp, "ln");
    CHECK(ln.op == OpKind::LayerNorm);
    EXPECT_ATTR(ln, "normalized_shape", "C");
    CHECK(ln.output == "x_norm");
    const auto& tri = PRIM(sp, "tri");
    CHECK(tri.op == OpKind::MatMul);
    EXPECT_ATTR(tri, "out_dim", "H");
    EXPECT_ATTR(tri, "bias", "0");
    for (const char* role : {"q", "k", "v"}) {
      const auto& p = PRIM(sp, role);
      CHECK(p.op == OpKind::MatMul);
      EXPECT_ATTR(p, "out_dim", "H*D");
      EXPECT_ATTR(p, "bias", "0");
    }
    const auto& g = PRIM(sp, "g");
    CHECK(g.op == OpKind::MatMul);
    EXPECT_ATTR(g, "out_dim", "H*D");
    EXPECT_ATTR(g, "bias", "1");
    const auto& out = PRIM(sp, "out");
    CHECK(out.op == OpKind::MatMul);
    EXPECT_ATTR(out, "out_dim", "C");
    EXPECT_ATTR(out, "bias", "1");
    CHECK(out.output == "pair_tensor_out");
    const auto& mask_input = PRIM(sp, "mask_input");
    CHECK(mask_input.op == OpKind::Elementwise);
    EXPECT_ATTR(mask_input, "mask_shape", "B,N,1,1,N");
    EXPECT_ATTR(mask_input, "mask_fill", "1e9");
    EXPECT_INPUTS(mask_input, "mask");
    CHECK(mask_input.output == "mask_bias");
    const auto& softmax = PRIM(sp, "softmax");
    CHECK(softmax.op == OpKind::Softmax);
    EXPECT_ATTR(softmax, "axis", "-1");
    EXPECT_INPUTS(softmax, "scores_bias");
    CHECK(softmax.output == "attn");
    const auto& sig_g = PRIM(sp, "sigmoid_g");
    CHECK(sig_g.op == OpKind::Elementwise);
    EXPECT_ATTR(sig_g, "fn", "sigmoid");
    EXPECT_INPUTS(sig_g, "g_h");
    CHECK(sig_g.output == "g_sig");
    const std::vector<std::pair<std::string, std::string>> outputs = {
        {"ln", "x_norm"},
        {"tri", "tri"},
        {"q", "q"},
        {"k", "k"},
        {"v", "v"},
        {"g", "g"},
        {"q_heads", "q_h"},
        {"k_heads", "k_h"},
        {"v_heads", "v_h"},
        {"q_t", "q_t"},
        {"k_t", "k_t"},
        {"k_tt", "k_tt"},
        {"qk", "scores"},
        {"tri_bias", "tri_bias"},
        {"tri_bias_view", "tri_bias_v"},
        {"mask_input", "mask_bias"},
        {"mask_add", "scores_mask"},
        {"tri_add", "scores_bias"},
        {"softmax", "attn"},
        {"v_t", "v_t"},
        {"av", "ctx"},
        {"out_t", "ctx_t"},
        {"out_flat", "ctx_flat"},
        {"g_heads", "g_h"},
        {"sigmoid_g", "g_sig"},
        {"gate", "gated"},
        {"gated_flat", "gated_flat"},
        {"out", "pair_tensor_out"}};
    CHECK(sp.primitives.size() == outputs.size());
    for (const auto& kv : outputs)
      CHECK(PRIM(sp, kv.first).output == kv.second);
    CHECK(tmpl.outputs == std::vector<std::string>{"pair_tensor_out"});
  } else if (module == "EvoformerSmallStack") {
    for (const char* role : {"q", "k", "v"}) {
      const auto& p = PRIM(sp, role);
      CHECK(p.op == OpKind::MatMul);
      EXPECT_ATTR(p, "out_dim", "C");
      EXPECT_ATTR(p, "bias", "0");
    }
    const auto& mask_input = PRIM(sp, "mask_input");
    CHECK(mask_input.op == OpKind::Elementwise);
    EXPECT_ATTR(mask_input, "mask_shape", "B*N,N,N");
    EXPECT_ATTR(mask_input, "mask_fill", "1e9");
    EXPECT_INPUTS(mask_input, "mask");
    CHECK(mask_input.output == "mask_bias");
    const auto& res1 = PRIM(sp, "res1");
    CHECK(res1.op == OpKind::Add);
    EXPECT_INPUTS(res1, "a_out", "pair_tensor");
    CHECK(res1.deps.size() == 1);
    const auto& res1_dep = PRIM_ID(sp, res1.deps[0]);
    CHECK(res1_dep.role == "attn_out");
    CHECK(res1_dep.output == "a_out");
    CHECK(res1.output == "p1");
    const auto& relu = PRIM(sp, "relu");
    CHECK(relu.op == OpKind::Elementwise);
    EXPECT_ATTR(relu, "fn", "relu");
    EXPECT_INPUTS(relu, "p3");
    CHECK(relu.output == "p4");
    struct LinearExpect {
      const char* role;
      const char* out_dim;
      const char* bias;
      const char* output;
    };
    const std::vector<LinearExpect> linears = {
        {"attn_out", "C", "1", "a_out"},
        {"fc1", "Ch", "1", "p3"},
        {"fc2", "C", "1", "p5"}};
    for (const auto& exp : linears) {
      const auto& p = PRIM(sp, exp.role);
      CHECK(p.op == OpKind::MatMul);
      EXPECT_ATTR(p, "out_dim", exp.out_dim);
      EXPECT_ATTR(p, "bias", exp.bias);
      CHECK(p.output == exp.output);
    }
    EXPECT_ATTR(PRIM(sp, "ln0"), "normalized_shape", "C");
    EXPECT_ATTR(PRIM(sp, "ln1"), "normalized_shape", "C");
  } else {
    throw std::runtime_error("assert_t0_semantics: unexpected module " + module);
  }
}

static void test_t0_template_semantics() {
  const std::vector<std::pair<std::string, std::string>> modules = {
      {"PairTransition", "pair_weights"},
      {"TriangleMultiplicativeUpdate", "triangle_weights"},
      {"OpenFoldTriangleAttention", "attention_weights"},
      {"EvoformerSmallStack", "evoformer_weights"}};
  for (const auto& item : modules) {
    const std::string& module = item.first;
    const std::string& weight_binding = item.second;
    PlanJsonMeta meta = make_meta(module, "individual", {59});
    auto sp = build_openfold_strategy_plan(module, {59}, "individual", 16,
                                           meta_c_hidden(meta));
    assert_t0_semantics(module, sp, "direct");
    auto vr = verify_scenario_plan(sp);
    CHECK(vr.ok);
    std::string text = scenario_plan_to_json(sp, meta, vr);
    std::string tmpl_expected =
        "\"template\":{\"inputs\":[\"pair_tensor\",\"mask\"],"
        "\"outputs\":[\"pair_tensor_out\"],\"type\":\"" +
        module + "\",\"version\":\"1\",\"weight_bindings\":[\"" + weight_binding +
        "\"]}";
    CHECK(text.find(tmpl_expected) != std::string::npos);
    auto loaded = scenario_plan_from_json(text);
    CHECK(loaded.verified);
    assert_t0_semantics(module, loaded.plan, "json_roundtrip");
  }
  std::cout << "PASS t0 template semantics: modules=4 pair_triangle_attention_evo=1\n";
}

static void test_j1_j2_j7_j8() {
  const std::vector<std::string> modules = {
      "PairTransition", "TriangleMultiplicativeUpdate",
      "OpenFoldTriangleAttention", "EvoformerSmallStack"};
  const std::vector<std::string> strategies = {"individual", "grouped", "padded"};
  const std::vector<int64_t> lengths = {59, 59, 48, 48, 32, 32};
  std::ofstream fp_out("/tmp/kge_plan_fp.txt", std::ios::binary);
  CHECK(static_cast<bool>(fp_out));
  int roundtrips = 0;
  for (const auto& module : modules) {
    for (const auto& strategy : strategies) {
      PlanJsonMeta meta = make_meta(module, strategy, lengths);
      auto sp = build_openfold_strategy_plan(module, lengths, strategy, 16,
                                             meta_c_hidden(meta));
      auto vr = verify_scenario_plan(sp);
      CHECK(vr.ok);
      std::string text = scenario_plan_to_json(sp, meta, vr);
      std::string text2 = scenario_plan_to_json(sp, meta, vr);
      CHECK(text == text2);  // J2 deterministic canonical serialization
      auto loaded = scenario_plan_from_json(text);
      CHECK(loaded.verified);
      compare_plans(sp, loaded.plan);
      compare_meta(meta, loaded.meta);
      CHECK(loaded.legacy_fingerprint == scenario_fingerprint(sp));
      CHECK(loaded.legacy_fingerprint == legacy_scenario_fingerprint(sp));
      std::string recomputed = content_fingerprint(loaded.plan, loaded.meta, vr);
      CHECK(recomputed == loaded.content_fingerprint);
      CHECK(recomputed == content_fingerprint(sp, meta, vr));
      CHECK(scenario_plan_to_json(loaded.plan, loaded.meta, vr) == text);
      std::string path = "/tmp/kge_plan_" + module + "_" + strategy + ".json";
      write_file(path, text);
      fp_out << path << "\t" << loaded.content_fingerprint << "\t"
             << loaded.legacy_fingerprint << "\n";
      std::cout << "FP " << module << " " << strategy << " legacy="
                << loaded.legacy_fingerprint << " content="
                << loaded.content_fingerprint << "\n";
      ++roundtrips;
    }
  }
  fp_out.close();
  CHECK(roundtrips == 12);

  // J2: independently rebuilt plan with the same input yields identical text.
  PlanJsonMeta meta = make_meta("OpenFoldTriangleAttention", "padded", lengths);
  auto sp_a = build_openfold_strategy_plan("OpenFoldTriangleAttention", lengths,
                                           "padded", 16, 4);
  auto sp_b = build_openfold_strategy_plan("OpenFoldTriangleAttention", lengths,
                                           "padded", 16, 4);
  auto vr_a = verify_scenario_plan(sp_a);
  auto vr_b = verify_scenario_plan(sp_b);
  CHECK(scenario_plan_to_json(sp_a, meta, vr_a) ==
        scenario_plan_to_json(sp_b, meta, vr_b));

  // J7: primitive counts per template and the padded [59,48] attention case.
  CHECK(build_openfold_strategy_plan("PairTransition", {59}, "individual")
            .primitives.size() == 4);
  CHECK(build_openfold_strategy_plan("TriangleMultiplicativeUpdate", {59},
                                     "individual")
            .primitives.size() == 18);
  CHECK(build_openfold_strategy_plan("OpenFoldTriangleAttention", {59},
                                     "individual")
            .primitives.size() == 28);
  CHECK(build_openfold_strategy_plan("EvoformerSmallStack", {59}, "individual")
            .primitives.size() == 21);
  auto attn_pad = build_openfold_strategy_plan("OpenFoldTriangleAttention",
                                               {59, 48}, "padded", 16, 4);
  CHECK(attn_pad.primitives.size() == 56);
  CHECK(attn_pad.groups.size() == 28);
  std::cout << "PASS j7 primitive counts: Pair=4 Triangle=18 Attention=28 "
               "Evo=21 padded59_48_attention=56_28\n";
}

static void test_j3_oracles() {
  {
    auto sp = kge::ai4s::build_openfold_triangle_attention_scenario(1, 4, 59, 4, 16);
    CHECK(verify_scenario_plan(sp).ok);
    CHECK(sp.primitives.size() == 28);
    PlanJsonMeta meta;
    meta.module = "OpenFoldTriangleAttention";
    meta.strategy = "individual";
    meta.module_params = {{"c_z", 16}, {"heads", 4}, {"head_dim", 4}};
    meta.residue_lengths = {59};
    meta.source_tool = "test_oracle";
    meta.source_tool_version = 1;
    auto vr = verify_scenario_plan(sp);
    std::string text = scenario_plan_to_json(sp, meta, vr);
    write_file("/tmp/kge_oracle_attn.json", text);
    auto loaded = scenario_plan_from_json(text);
    compare_plans(sp, loaded.plan);
    CHECK(loaded.verified);
    CHECK(loaded.content_fingerprint == content_fingerprint(sp, meta, vr));
  }
  {
    auto sp = kge::ai4s::build_evoformer_small_stack_scenario(1, 59, 16, 8);
    CHECK(verify_scenario_plan(sp).ok);
    CHECK(sp.primitives.size() == 21);
    PlanJsonMeta meta;
    meta.module = "EvoformerSmallStack";
    meta.strategy = "individual";
    meta.module_params = {{"c_z", 16}, {"c_hidden", 8}};
    meta.residue_lengths = {59};
    meta.source_tool = "test_oracle";
    meta.source_tool_version = 1;
    auto vr = verify_scenario_plan(sp);
    std::string text = scenario_plan_to_json(sp, meta, vr);
    write_file("/tmp/kge_oracle_evo.json", text);
    auto loaded = scenario_plan_from_json(text);
    compare_plans(sp, loaded.plan);
    CHECK(loaded.verified);
    CHECK(loaded.content_fingerprint == content_fingerprint(sp, meta, vr));
  }
  std::cout << "PASS j3 oracles: /tmp/kge_oracle_attn.json "
               "/tmp/kge_oracle_evo.json\n";
}

static int test_j4_tamper() {
  PlanJsonMeta meta = make_meta("OpenFoldTriangleAttention", "individual", {59});
  auto sp = build_openfold_strategy_plan("OpenFoldTriangleAttention", {59},
                                         "individual", 16, 4);
  auto vr = verify_scenario_plan(sp);
  std::string base = scenario_plan_to_json(sp, meta, vr);
  uint64_t old_legacy = legacy_scenario_fingerprint(sp);
  PlanJsonMeta pair_meta = make_meta("PairTransition", "individual", {59});
  auto pair_sp = build_openfold_strategy_plan("PairTransition", {59},
                                              "individual", 16, 32);
  auto pair_vr = verify_scenario_plan(pair_sp);
  std::string pair_base = scenario_plan_to_json(pair_sp, pair_meta, pair_vr);
  int rejected = 0;

  expect_invalid(replace_first(base, "\"module\":\"OpenFoldTriangleAttention\",", ""),
                 "module", "missing module");
  ++rejected;
  expect_invalid(replace_first(base, "\"role\":\"ln\",", ""),
                 "primitives[0].role", "missing primitive role");
  ++rejected;
  expect_invalid(replace_first(base, "\"schema_version\":1", "\"schema_version\":0"),
                 "schema_version", "schema version 0");
  ++rejected;
  expect_invalid(replace_first(base, "\"schema_version\":1", "\"schema_version\":2"),
                 "schema_version", "schema version 2");
  ++rejected;
  expect_invalid(replace_first(base, "\"op\":\"LayerNorm\"", "\"op\":\"Foo\""),
                 "primitives[0].op", "unknown op");
  ++rejected;
  expect_invalid(replace_first(base, "\"deps\":[0]", "\"deps\":[999]"),
                 "deps[0]: out of range", "deps out of range");
  ++rejected;
  expect_invalid(replace_first(base, "\"id\":65538", "\"id\":65537"),
                 "duplicate primitive id", "duplicate primitive id");
  ++rejected;
  expect_invalid(replace_first(base, "\"deps\":[]", "\"deps\":[1]"),
                 "dependency cycle", "dependency cycle");
  ++rejected;
  expect_invalid(replace_first(base, "\"primitives\":[0]", "\"primitives\":[999]"),
                 "groups[0].primitives[0]: out of range", "group unknown primitive");
  ++rejected;
  expect_invalid(replace_first(base, "\"axis\":\"-1\"", "\"axis\":\"-2\""),
                 "fingerprints.content", "content fingerprint mismatch");
  ++rejected;
  expect_invalid(replace_first(base, "\"legacy_scenario\":" + std::to_string(old_legacy),
                               "\"legacy_scenario\":1"),
                 "fingerprints.legacy_scenario", "legacy fingerprint mismatch");
  ++rejected;
  expect_invalid(
      replace_first(base, "\"verify\":{\"ok\":true,\"reason\":\"scenario_plan_valid\"}",
                    "\"verify\":{\"ok\":false,\"reason\":\"scenario_plan_valid\"}"),
      "verify.ok", "verify.ok mismatch");
  ++rejected;
  expect_invalid(replace_first(base, "\"reason\":\"scenario_plan_valid\"",
                               "\"reason\":\"other\""),
                 "verify.reason", "verify.reason mismatch");
  ++rejected;
  expect_invalid(replace_first(base, "\"progressive_plan_verified\":1",
                               "\"progressive_plan_verified\":0"),
                 "progressive_plan_verified", "progressive_plan_verified mismatch");
  ++rejected;
  expect_invalid(replace_first(base, "\"role\":\"ln\",",
                               "\"role\":\"ln\",\"role\":\"ln\","),
                 "primitives[0].role", "duplicate key");
  ++rejected;
  expect_invalid(replace_first(base, "\"attrs\":{\"normalized_shape\":\"C\"},", ""),
                 "primitives[0].attrs", "missing primitive attrs");
  ++rejected;
  {
    ScenarioPlan wrong = sp;
    wrong.primitives[1].input_roles[0] = "not_x_norm";
    auto wrong_vr = verify_scenario_plan(wrong);
    CHECK(wrong_vr.ok);
    expect_invalid(scenario_plan_to_json(wrong, meta, wrong_vr),
                   "primitives[1].inputs[0]", "operand name mismatch");
    ++rejected;
  }
  expect_invalid(tamper_and_rehash(pair_base,
                                   "\"inputs\":[\"hidden_relu\",\"mask\"]",
                                   "\"inputs\":[\"hidden_relu\",\"bogus\"]"),
                 "primitives[3].inputs[1]", "unknown template input");
  ++rejected;

  // Parser-level rejection of non-JSON constructs.
  expect_invalid("{\"a\":1,}", "", "trailing comma object");
  expect_invalid("{\"a\":[1,]}", "", "trailing comma array");
  expect_invalid("// comment\n{}", "", "comment");
  expect_invalid("{\"a\":NaN}", "", "NaN");
  expect_invalid("{\"a\":Infinity}", "", "Infinity");
  expect_invalid("{\"a\":1,\"a\":2}", "duplicate key", "duplicate object key");
  expect_invalid("{\"a\":1", "", "truncated object");
  expect_invalid("", "", "empty input");
  expect_invalid("{\"a\":1} trailing", "", "trailing characters");
  rejected += 9;
  std::string deep;
  for (int i = 0; i < 300; ++i) deep += "{\"a\":";
  deep += "1";
  for (int i = 0; i < 300; ++i) deep += "}";
  expect_invalid(deep, "nesting depth", "deep JSON depth limit");
  ++rejected;

  std::cout << "PASS j4 tamper: rejected=" << rejected << "\n";
  return rejected;
}

static void test_j5_fingerprint_sensitivity() {
  PlanJsonMeta meta = make_meta("OpenFoldTriangleAttention", "individual", {59});
  auto sp = build_openfold_strategy_plan("OpenFoldTriangleAttention", {59},
                                         "individual", 16, 4);
  auto vr = verify_scenario_plan(sp);
  std::string base_fp = content_fingerprint(sp, meta, vr);
  uint64_t base_legacy = scenario_fingerprint(sp);

  {
    ScenarioPlan mut = sp;
    mut.primitives[0].attrs["normalized_shape"] = "Ch";
    auto mvr = verify_scenario_plan(mut);
    CHECK(mvr.ok);
    CHECK(content_fingerprint(mut, meta, mvr) != base_fp);
    CHECK(scenario_fingerprint(mut) == base_legacy);
  }
  {
    ScenarioPlan mut = sp;
    mut.primitives[0].role = "ln_changed";
    auto mvr = verify_scenario_plan(mut);
    CHECK(mvr.ok);
    CHECK(content_fingerprint(mut, meta, mvr) != base_fp);
    CHECK(scenario_fingerprint(mut) == base_legacy);
  }
  {
    PlanJsonMeta mut_meta = meta;
    mut_meta.strategy = "grouped";
    CHECK(content_fingerprint(sp, mut_meta, vr) != base_fp);
    CHECK(scenario_fingerprint(sp) == base_legacy);
  }
  {
    ScenarioPlan mut = sp;
    mut.instances[0].padding_equivalent = true;
    for (auto& p : mut.primitives) p.padding_equivalent = true;
    auto mvr = verify_scenario_plan(mut);
    CHECK(mvr.ok);
    CHECK(content_fingerprint(mut, meta, mvr) != base_fp);
    CHECK(scenario_fingerprint(mut) == base_legacy);
  }
  {
    PlanJsonMeta mut_meta = meta;
    mut_meta.module_params["heads"] = 2;
    CHECK(content_fingerprint(sp, mut_meta, vr) != base_fp);
    CHECK(scenario_fingerprint(sp) == base_legacy);
  }
  {
    ScenarioPlan mut = sp;
    mut.primitives[0].output = "x_norm_renamed";
    auto mvr = verify_scenario_plan(mut);
    CHECK(mvr.ok);
    CHECK(content_fingerprint(mut, meta, mvr) != base_fp);
    CHECK(scenario_fingerprint(mut) == base_legacy);
  }
  std::cout << "PASS j5 fingerprint sensitivity: attrs role strategy "
               "padding_equivalent module_params output\n";
}

static void test_j6_escape() {
  PlanJsonMeta meta = make_meta("OpenFoldTriangleAttention", "individual", {59});
  auto sp = build_openfold_strategy_plan("OpenFoldTriangleAttention", {59},
                                         "individual", 16, 4);
  std::string special = std::string("q\"b\\s/ ") + "\xE4\xB8\xAD\xE6\x96\x87" +
                        " \xF0\x9F\x98\x80" + " \x01\x1f\x7f\n\t\b\f\r";
  sp.primitives[0].attrs["escape_test"] = special;
  auto vr = verify_scenario_plan(sp);
  CHECK(vr.ok);
  std::string text = scenario_plan_to_json(sp, meta, vr);
  CHECK(text.find("\\u4e2d") != std::string::npos);
  CHECK(text.find("\\u6587") != std::string::npos);
  CHECK(text.find("\\ud83d\\ude00") != std::string::npos);
  CHECK(text.find("\\u0001") != std::string::npos);
  CHECK(text.find("\\u001f") != std::string::npos);
  CHECK(text.find("\\u007f") != std::string::npos);
  CHECK(text.find("\\b") != std::string::npos);
  CHECK(text.find("\\f") != std::string::npos);
  CHECK(text.find("\\n") != std::string::npos);
  CHECK(text.find("\\r") != std::string::npos);
  CHECK(text.find("\\t") != std::string::npos);
  CHECK(text.find("\\\"") != std::string::npos);
  CHECK(text.find("\\\\") != std::string::npos);
  CHECK(text.find("s/ ") != std::string::npos);  // '/' is not escaped
  for (unsigned char c : text)
    CHECK(c < 0x80);

  auto loaded = scenario_plan_from_json(text);
  CHECK(loaded.plan.primitives[0].attrs.at("escape_test") == special);
  write_file("/tmp/kge_escape_test.json", text);

  std::string cmd =
      "python3 -c \"import json; s=open('/tmp/kge_escape_test.json','rb').read(); "
      "assert all(b < 128 for b in s); d=json.loads(s); "
      "t=d['primitives'][0]['attrs']['escape_test']; "
      "assert len(t) > 0\"";
  int rc = std::system(cmd.c_str());
  CHECK(rc == 0);
  std::cout << "PASS j6 escape: python_json_loads=1 non_ascii_escaped=1 "
               "file=/tmp/kge_escape_test.json\n";
}

int main() {
  try {
    test_t0_template_semantics();
    test_j1_j2_j7_j8();
    test_j3_oracles();
    int tamper_rejected = test_j4_tamper();
    test_j5_fingerprint_sensitivity();
    test_j6_escape();
    std::cout << "PASS scenario plan json: roundtrips=12 deterministic=1 "
                 "oracles=2 tamper_cases=" << tamper_rejected
              << " counts_ok=1 escape_ok=1 t0_semantics=1 "
                 "fp_file=/tmp/kge_plan_fp.txt\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL scenario plan json: " << e.what() << "\n";
    return 1;
  }
}
