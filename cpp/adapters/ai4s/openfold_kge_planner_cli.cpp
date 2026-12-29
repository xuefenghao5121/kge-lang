#include "openfold_kge_planner.hpp"
#include <iostream>
#include <sstream>
int main(int argc, char** argv) {
  std::string module = "OpenFoldTriangleAttention", lengths_s, strategy = "auto", sequence_s;
  int repeat = 100, epochs = 1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--module") module = nx();
    else if (a == "--lengths") lengths_s = nx();
    else if (a == "--repeat") repeat = std::stoi(nx());
    else if (a == "--strategy") strategy = nx();
    else if (a == "--sequence") sequence_s = nx();
    else if (a == "--epochs") epochs = std::stoi(nx());
  }
  try {
    if (!sequence_s.empty()) {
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
        auto c = kge::progressive::select_openfold_kge_plan(module, lens);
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
    auto first = kge::progressive::select_openfold_kge_plan(module, lengths);
    auto cold_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    std::vector<double> hits;
    for (int r = 0; r < repeat; ++r) {
      auto t = std::chrono::high_resolution_clock::now();
      auto hit = kge::progressive::select_openfold_kge_plan(module, lengths);
      hits.push_back(std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t).count());
      if (!hit.cache_hit) throw std::runtime_error("expected cache hit");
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
    std::cout << "}}\n";
  } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << "\n"; return 1; }
  return 0;
}
