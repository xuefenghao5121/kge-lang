#include "openfold_kge_planner.hpp"
#include "scenario_plan_json.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
namespace {

using Clock = std::chrono::high_resolution_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string json_quote(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\b') out += "\\b";
    else if (c == '\f') out += "\\f";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
      out += buf;
    } else out.push_back(static_cast<char>(c));
  }
  out += "\"";
  return out;
}

std::string int_array_json(const std::vector<int64_t>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(v[i]);
  }
  out += "]";
  return out;
}

std::string double_map_json(const std::map<std::string, double>& m) {
  std::ostringstream oss;
  oss << "{";
  bool first = true;
  for (const auto& kv : m) {
    if (!first) oss << ",";
    first = false;
    oss << json_quote(kv.first) << ":" << kv.second;
  }
  oss << "}";
  return oss.str();
}

void fill_module_params(kge::progressive::plan_json::PlanJsonMeta& meta,
                        const std::string& module, int64_t c_z, int64_t c_hidden,
                        int64_t heads, int64_t head_dim) {
  if (module == "OpenFoldTriangleAttention") {
    meta.module_params["c_z"] = c_z;
    meta.module_params["heads"] = heads;
    meta.module_params["head_dim"] = head_dim;
  } else if (module == "EvoformerSmallStack" || module == "PairTransition" ||
             module == "TriangleMultiplicativeUpdate") {
    meta.module_params["c_z"] = c_z;
    meta.module_params["c_hidden"] = c_hidden;
  } else {
    meta.module_params["c_z"] = c_z;
    meta.module_params["c_hidden"] = c_hidden;
    meta.module_params["heads"] = heads;
    meta.module_params["head_dim"] = head_dim;
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string module = "OpenFoldTriangleAttention", lengths_s, strategy = "auto", sequence_s;
  std::string dump_plan_json, plan_json_path;
  int repeat = 100, epochs = 1;
  int64_t c_z = 16, c_hidden = 4, heads = 4, head_dim = 4;
  bool c_hidden_given = false;
  try {
    auto nx = [&](int& i, const std::string& flag) -> std::string {
      if (i + 1 >= argc)
        throw std::invalid_argument(flag + " requires a value");
      std::string v = argv[++i];
      if (v.empty())
        throw std::invalid_argument(flag + " requires a value");
      return v;
    };
    auto parse_i64 = [](const std::string& flag, const std::string& s) -> int64_t {
      try {
        size_t pos = 0;
        long long v = std::stoll(s, &pos, 10);
        if (pos != s.size()) throw std::invalid_argument("trailing characters");
        return static_cast<int64_t>(v);
      } catch (const std::exception&) {
        throw std::invalid_argument(flag + " expects an integer, got '" + s + "'");
      }
    };
    auto parse_int = [&](const std::string& flag, const std::string& s) -> int {
      int64_t v = parse_i64(flag, s);
      if (v < static_cast<int64_t>(std::numeric_limits<int>::min()) ||
          v > static_cast<int64_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument(flag + " is out of int range");
      return static_cast<int>(v);
    };
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--module") module = nx(i, a);
      else if (a == "--lengths") lengths_s = nx(i, a);
      else if (a == "--repeat") repeat = parse_int(a, nx(i, a));
      else if (a == "--strategy") strategy = nx(i, a);
      else if (a == "--sequence") sequence_s = nx(i, a);
      else if (a == "--epochs") epochs = parse_int(a, nx(i, a));
      else if (a == "--dump-plan-json") dump_plan_json = nx(i, a);
      else if (a == "--plan-json") plan_json_path = nx(i, a);
      else if (a == "--c-z") c_z = parse_i64(a, nx(i, a));
      else if (a == "--c-hidden") {
        c_hidden = parse_i64(a, nx(i, a));
        c_hidden_given = true;
      }
      else if (a == "--heads") heads = parse_i64(a, nx(i, a));
      else if (a == "--head-dim") head_dim = parse_i64(a, nx(i, a));
    }
    if (!c_hidden_given && module == "PairTransition") c_hidden = 32;
    if (!plan_json_path.empty()) {
      if (!sequence_s.empty() || !dump_plan_json.empty())
        throw std::invalid_argument(
            "--plan-json is only supported in single-request consume mode");
      std::ifstream in(plan_json_path, std::ios::binary);
      if (!in) throw std::runtime_error("cannot open plan json: " + plan_json_path);
      std::ostringstream ss;
      ss << in.rdbuf();
      std::string text = ss.str();
      auto t0 = Clock::now();
      auto loaded = kge::progressive::plan_json::scenario_plan_from_json(text);
      double load_ms = elapsed_ms(t0, Clock::now());
      std::cout << "{\"module\":" << json_quote(loaded.meta.module)
                << ",\"strategy\":" << json_quote(loaded.meta.strategy)
                << ",\"instances\":" << loaded.plan.instances.size()
                << ",\"primitives\":" << loaded.plan.primitives.size()
                << ",\"groups\":" << loaded.plan.groups.size()
                << ",\"verified\":" << (loaded.verified ? 1 : 0)
                << ",\"candidates_verified\":0"
                << ",\"cold_plan_ms\":0"
                << ",\"cache_hit_median_ms\":0"
                << ",\"cache_hits\":0"
                << ",\"estimated_ms\":0"
                << ",\"estimated_by_strategy\":{}"
                << ",\"lengths\":" << int_array_json(loaded.meta.residue_lengths)
                << ",\"forced\":0"
                << ",\"content_fingerprint\":" << json_quote(loaded.content_fingerprint)
                << ",\"legacy_fingerprint\":" << loaded.legacy_fingerprint
                << ",\"plan_json_path\":" << json_quote(plan_json_path)
                << ",\"build_ms_by_strategy\":{}"
                << ",\"verify_ms_by_strategy\":{}"
                << ",\"select_ms\":0"
                << ",\"loaded_from_json\":1"
                << ",\"load_ms\":" << load_ms << "}\n";
      return 0;
    }
    std::string forced = (strategy == "auto" || strategy.empty()) ? "" : strategy;
    if (!sequence_s.empty()) {
      if (!dump_plan_json.empty())
        throw std::invalid_argument(
            "--dump-plan-json is only supported in single-request mode");
      std::vector<std::vector<int64_t>> seq; std::stringstream ss(sequence_s); std::string part;
      while (std::getline(ss, part, ';')) {
        if (part.empty()) continue; std::vector<int64_t> lens; std::stringstream ls(part); std::string tok;
        while (std::getline(ls, tok, ',')) if (!tok.empty()) lens.push_back(std::stoll(tok));
        if (!lens.empty()) seq.push_back(lens);
      }
      if (seq.empty()) throw std::invalid_argument("empty --sequence");
      std::cout << "{\"module\":\"" << module << "\",\"epochs\":" << epochs << ",\"requests\":[";
      bool first_req = true; int hits = 0, idx = 0;
      for (int ep = 0; ep < epochs; ++ep) for (auto& lens : seq) {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto c = kge::progressive::select_openfold_kge_plan(
            module, lens, c_z, c_hidden, forced, heads, head_dim);
        auto plan_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        if (c.cache_hit) hits++;
        if (!first_req) std::cout << ","; first_req = false;
        std::cout << "{\"idx\":" << idx++ << ",\"epoch\":" << ep << ",\"lengths\":[";
        for (size_t k = 0; k < lens.size(); ++k) { if (k) std::cout << ","; std::cout << lens[k]; }
        std::cout << "],\"strategy\":\"" << c.strategy << "\",\"cache_hit\":" << (c.cache_hit ? 1 : 0)
                  << ",\"plan_ms\":" << plan_ms << ",\"verified\":" << (c.verified ? 1 : 0)
                  << ",\"estimated_ms\":" << c.estimated_ms << "}";
      }
      std::cout << "],\"cache_hits\":" << hits << ",\"total_requests\":" << (epochs * int(seq.size())) << "}\n";
      return 0;
    }
    std::vector<int64_t> lengths; std::stringstream ss(lengths_s); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) lengths.push_back(std::stoll(tok));
    if (lengths.empty()) throw std::invalid_argument("missing --lengths");
    auto t0 = std::chrono::high_resolution_clock::now();
    auto first = kge::progressive::select_openfold_kge_plan(
        module, lengths, c_z, c_hidden, forced, heads, head_dim);
    auto cold_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    std::vector<double> hits;
    for (int r = 0; r < repeat; ++r) {
      auto t = std::chrono::high_resolution_clock::now();
      auto hit = kge::progressive::select_openfold_kge_plan(
          module, lengths, c_z, c_hidden, forced, heads, head_dim);
      hits.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t).count());
      if (!hit.cache_hit) throw std::runtime_error("expected cache hit");
    }
    if (!first.plan) throw std::runtime_error("planner did not retain selected plan");
    kge::progressive::plan_json::PlanJsonMeta meta;
    meta.module = module;
    meta.strategy = first.strategy;
    meta.residue_lengths = lengths;
    meta.source_tool = "openfold_kge_planner_cli";
    meta.source_tool_version = 1;
    fill_module_params(meta, module, c_z, c_hidden, heads, head_dim);
    meta.timing_ms["cold_plan"] = cold_ms;
    for (const auto& kv : first.build_ms_by_strategy)
      meta.timing_ms["build." + kv.first] = kv.second;
    for (const auto& kv : first.verify_ms_by_strategy)
      meta.timing_ms["verify." + kv.first] = kv.second;
    meta.timing_ms["select"] = first.select_ms;
    auto vr = kge::progressive::verify_scenario_plan(*first.plan);
    if (!vr.ok) throw std::runtime_error("selected plan invalid: " + vr.reason);
    std::string content_fp =
        kge::progressive::plan_json::content_fingerprint(*first.plan, meta, vr);
    uint64_t legacy_fp =
        kge::progressive::plan_json::legacy_scenario_fingerprint(*first.plan);
    if (!dump_plan_json.empty()) {
      std::string plan_text =
          kge::progressive::plan_json::scenario_plan_to_json(*first.plan, meta, vr);
      std::ofstream out(dump_plan_json, std::ios::binary);
      if (!out) throw std::runtime_error("cannot open plan json output: " + dump_plan_json);
      out << plan_text;
      if (!out) throw std::runtime_error("failed writing plan json: " + dump_plan_json);
    }
    std::sort(hits.begin(), hits.end());
    double hit_med = hits.empty() ? 0.0 : hits[hits.size() / 2];
    std::cout << "{\"module\":\"" << first.module << "\",\"strategy\":\"" << first.strategy
              << "\",\"instances\":" << first.instances << ",\"primitives\":" << first.primitives
              << ",\"groups\":" << first.groups << ",\"verified\":" << (first.verified ? 1 : 0)
              << ",\"candidates_verified\":" << first.candidates_verified
              << ",\"cold_plan_ms\":" << cold_ms << ",\"cache_hit_median_ms\":" << hit_med
              << ",\"cache_hits\":" << repeat << ",\"estimated_ms\":" << first.estimated_ms;
    std::cout << ",\"estimated_by_strategy\":{";
    bool first_kv = true;
    for (auto& kv : first.estimated_by_strategy) {
      if (!first_kv) std::cout << ",";
      first_kv = false;
      std::cout << "\"" << kv.first << "\":" << kv.second;
    }
    std::cout << "}";
    std::cout << ",\"lengths\":" << int_array_json(lengths)
              << ",\"forced\":" << (first.forced ? 1 : 0)
              << ",\"content_fingerprint\":" << json_quote(content_fp)
              << ",\"legacy_fingerprint\":" << legacy_fp
              << ",\"plan_json_path\":" << json_quote(dump_plan_json)
              << ",\"build_ms_by_strategy\":"
              << double_map_json(first.build_ms_by_strategy)
              << ",\"verify_ms_by_strategy\":"
              << double_map_json(first.verify_ms_by_strategy)
              << ",\"select_ms\":" << first.select_ms
              << ",\"loaded_from_json\":0"
              << ",\"load_ms\":0}\n";
  } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << "\n"; return 1; }
  return 0;
}
