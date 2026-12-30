// Host-only ScenarioPlan JSON v1 contract tests (J1-J8).
#include "scenario_plan_json.hpp"
#include "openfold_kge_planner.hpp"
#include "openfold_attention_plan.hpp"
#include "progressive_adapter.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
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

static void test_j4_tamper() {
  PlanJsonMeta meta = make_meta("OpenFoldTriangleAttention", "individual", {59});
  auto sp = build_openfold_strategy_plan("OpenFoldTriangleAttention", {59},
                                         "individual", 16, 4);
  auto vr = verify_scenario_plan(sp);
  std::string base = scenario_plan_to_json(sp, meta, vr);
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

  std::cout << "PASS j4 tamper: rejected=" << rejected << "\n";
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
    test_j1_j2_j7_j8();
    test_j3_oracles();
    test_j4_tamper();
    test_j5_fingerprint_sensitivity();
    test_j6_escape();
    std::cout << "PASS scenario plan json: roundtrips=12 deterministic=1 "
                 "oracles=2 tamper_cases=24 counts_ok=1 escape_ok=1 "
                 "fp_file=/tmp/kge_plan_fp.txt\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL scenario plan json: " << e.what() << "\n";
    return 1;
  }
}
