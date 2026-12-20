// Standalone C++17 CPU checks and paired benchmark; no ACL headers or model files.
#include "relation_plan.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string>

using namespace kge::moe;

static void require(bool ok) {
  if (!ok) throw std::runtime_error("relation execution test failed");
}

template<class F>
void rejects(F test) {
  try { test(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("bad plan accepted");
}

static void mapping_tests() {
  const std::vector<int32_t> route{1, 0, 1, 0};
  auto rels = select({4}, route, 3, 4);
  auto plan = plan_relations({4}, route, 3, 4);
  require(plan.groups.size() == 2 && plan.groups[0].reads == std::vector<size_t>{1, 3}
          && plan.groups[1].reads == std::vector<size_t>{0, 2});
  const std::vector<int> input{0, 1, 2, 3};
  std::vector<int> trace;
  ExecutionStats stats;
  auto result = execute(plan, input, 1, [&](int e, size_t n, const int* x, int* y) {
    require(e == static_cast<int>(trace.size() / 2));
    trace.insert(trace.end(), x, x + n);
    std::copy_n(x, n, y);
  }, stats);
  require(input == result && trace == std::vector<int>{1, 3, 0, 2});
  auto swapped = plan_relations({4}, {0, 1, 1, 0}, 3, 4);
  require(swapped.groups[0].reads == std::vector<size_t>{0, 3});
  rejects([&] { check_mapping(swapped, route, 3, 0); });
  for (int fault = 0; fault < 5; ++fault) {
    auto bad = plan;
    auto& g = bad.groups[0];
    if (fault == 0) bad.groups.pop_back();
    if (fault == 1) g.reads[1] = g.writes[1] = g.reads[0];
    if (fault == 2) std::swap(g.writes[0], g.writes[1]);
    if (fault == 3) g.members[0].start++;
    if (fault == 4) g.members[0].relation_id++;
    rejects([&] { check_mapping(bad, route, 3, 0); check_members(bad, rels); });
  }
  rejects([&] { plan_relations({3}, route, 3, 2); });
  rejects([&] { plan_relations({4}, route, 3, 0); });
  rejects([&] { plan_grouped({-1}, 3); });
  rejects([&] { plan_relations({1}, {3}, 3, 1); });
  auto split = plan_relations({3, 4}, {0, 0, 0, 0, 0, 0, 0}, 3, 3, 2);
  require(split.relations == 3 && split.groups.size() == 4 && split.groups[1].members.size() == 2);
}

// Small, distinct 2x2 expert matrices. The reference below never sees the plan.
static void expert(int e, size_t rows, const int* x, int* y) {
  const int w[2][2] = {{e + 1, -1}, {2, e + 2}};
  for (size_t i = 0; i < rows; ++i)
    for (int j = 0; j < 2; ++j)
      y[i * 2 + j] = x[i * 2] * w[0][j] + x[i * 2 + 1] * w[1][j];
}

struct Sample {
  double wall_us, plan_us;
  ExecutionStats stats;
};

static double percentile(std::vector<double> values, double p) {
  std::sort(values.begin(), values.end());
  return values.at(static_cast<size_t>(std::ceil(p * values.size())) - 1);
}

static void paired_test(size_t tokens, size_t cap, int repeats, bool skewed) {
  std::mt19937 rng(12345);
  std::array<std::vector<Sample>, 2> measurements;
  for (int rep = -2; rep < repeats; ++rep) {
    std::vector<int32_t> route(tokens);
    std::vector<int> x(tokens * 2), reference(tokens * 2);
    for (size_t i = 0; i < tokens; ++i) {
      int e = route[i] = skewed ? (rng() % 10 == 0) : (rng() % 4);
      int a = x[2 * i] = rng() % 100;
      int b = x[2 * i + 1] = rng() % 100;
      reference[2 * i] = (e + 1) * a + 2 * b;
      reference[2 * i + 1] = (e + 2) * b - a;
    }
    const int64_t first = tokens / 3;
    const std::vector<int64_t> requests{first, static_cast<int64_t>(tokens) - first};
    int order = rng() % 2;
    for (int mode : {order, 1 - order}) {
      ExecutionStats stats;
      auto start = clock_ns();
      auto plan = mode ? plan_relations(requests, route, 4, 128, cap) : plan_grouped(route, 4, cap);
      auto planned = clock_ns();
      auto actual = execute(plan, x, 2, expert, stats);
      auto end = clock_ns();
      require(actual == reference && stats.rows == tokens && stats.submissions == plan.groups.size());
      if (rep >= 0) measurements[mode].push_back({(end - start) / 1e3, (planned - start) / 1e3, stats});
    }
  }
  if (repeats < 2) return;
  for (int mode : {0, 1}) {
    std::vector<double> wall, planning, packing, scatter, peak, submits;
    for (const auto& s : measurements[mode]) {
      wall.push_back(s.wall_us);
      planning.push_back(s.plan_us);
      packing.push_back(s.stats.pack_ns / 1e3);
      scatter.push_back(s.stats.scatter_ns / 1e3);
      peak.push_back(s.stats.peak_row_bytes);
      submits.push_back(s.stats.submissions);
    }
    std::cout << (skewed ? "skewed" : "uniform") << ' ' << cap << ' '
              << (mode ? "relation_exec" : "grouped_exec") << ' '
              << percentile(wall, .5) << ' ' << percentile(wall, .95) << ' '
              << percentile(planning, .5) << ' ' << percentile(packing, .5) << ' '
              << percentile(scatter, .5) << ' ' << tokens << ' ' << percentile(peak, .5)
              << ' ' << percentile(submits, .5) << '\n';
  }
}

int main(int argc, char** argv) {
  mapping_tests();
  for (size_t n : {1, 4, 127, 128, 129, 1024})
    for (size_t cap : {0, 1, 7, 128})
      for (bool skewed : {false, true}) paired_test(n, cap, 1, skewed);
  std::cout << "PASS: mapping, corruption, CPU expert outputs\n";
  if (argc == 2 && std::string(argv[1]) == "--bench") {
    std::cout << "route cap mode p50_us p95_us plan_us pack_us scatter_us rows peak_row_bytes submits\n";
    for (bool skewed : {false, true})
      for (size_t cap : {0, 512}) paired_test(32768, cap, 50, skewed);
  }
}
