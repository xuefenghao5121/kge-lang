// Standalone C++17 CPU checks and paired benchmark; no ACL headers or model files.
#include "parallel_plan.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <fstream>
#include <future>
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
  require(execution_plan_equivalent(plan, plan));
  {
    auto eq_bad = plan;
    eq_bad.groups[0].reads[0]++;
    require(!execution_plan_equivalent(plan, eq_bad));
  }
  {
    ExecutionStats ws_stats;
    ExecutionWorkspace<int> workspace;
    const auto& ws_out = execute_with_workspace(plan, input, 1,
        [&](int e, size_t n, const int* x, int* y) {
          (void)e;
          std::copy_n(x, n, y);
        }, ws_stats, workspace);
    require(ws_out == input);
    workspace.prepare(plan, 1);
    require(workspace.output.size() == input.size());
    require(workspace.packed.size() >= 2 && workspace.result.size() >= 2);
    const size_t cap = workspace.packed.capacity();
    const auto& ws_out2 = execute_with_workspace(plan, input, 1,
        [&](int e, size_t n, const int* x, int* y) {
          (void)e;
          std::copy_n(x, n, y);
        }, ws_stats, workspace);
    require(ws_out2 == input && workspace.packed.capacity() >= cap);
  }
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

static void equivalent(const ExecutionPlan& ref, const ExecutionPlan& got, bool relations) {
  require(ref.tokens == got.tokens && ref.groups.size() == got.groups.size());
  require(got.relations == (relations ? ref.relations : 0));
  for (size_t i = 0; i < ref.groups.size(); ++i) {
    const auto& a = ref.groups[i];
    const auto& b = got.groups[i];
    require(a.expert == b.expert && a.reads == b.reads && a.writes == b.writes);
    require(b.members.size() == (relations ? a.members.size() : 0));
    for (size_t j = 0; j < b.members.size(); ++j) {
      const auto& x = a.members[j];
      const auto& y = b.members[j];
      require(x.relation_id == y.relation_id && x.start == y.start && x.length == y.length);
    }
  }
}

static void parallel_tests() {
  ThreadPool pool(2);
  std::atomic<int> completed{0};
  std::promise<void> second;
  auto ready = second.get_future();
  rejects([&] {
    pool.run(4, [&](size_t i) {
      if (i == 0) {
        ready.wait();  // Force a later task to finish its work first.
        throw std::invalid_argument("worker failure");
      }
      ++completed;
      if (i == 1) second.set_value();
    });
  });
  require(completed == 3);
  pool.run(2, [&](size_t) { ++completed; });
  require(completed == 5);

  for (bool has_relations : {false, true}) {
    Planner automatic(has_relations, "auto", 2);
    PlanStats s;
    const std::vector<int32_t> large(65536, 1);
    automatic.build({65536}, large, {4, 2048, 0}, s);
#if defined(__x86_64__)
    require(s.tasks && std::string(s.reason) == "above_threshold");
#else
    require(!s.tasks && std::string(s.reason) == "uncalibrated");
#endif
    automatic.build({65536}, large, {4, 2048, 128}, s);
    require(!s.tasks && std::string(s.reason) == "uncalibrated");
    Planner single(has_relations, "auto", 1);
    single.build({1}, {0}, {1, 1, 0, 1}, s);
    require(!s.tasks && std::string(s.reason) == "single_worker");
    for (const std::vector<int32_t>& ids : {std::vector<int32_t>{0, 1, 1, 0}, {1, 0, 1, 0}}) {
      const auto ref = plan_relations({4}, ids, 2, 2);
      equivalent(ref, automatic.build({4}, ids, {2, 2, 0, 5}, s), has_relations);
      require(!s.tasks && !s.workers);
      equivalent(ref, automatic.build({4}, ids, {2, 2, 0, 4}, s), has_relations);
      require(s.tasks && s.workers);
    }
  }

  std::mt19937 rng(701);
  for (int workers : {1, 2, 4}) {
    Planner grouped(false, "parallel", workers), relations(true, "parallel", workers);
    PlanStats stats;
    rejects([&] { relations.build({2}, {0, 2}, {2, 1, 0}, stats); });
    rejects([&] { grouped.build({2}, {0, -1}, {2, 1, 0}, stats); });
    rejects([&] { relations.build({-1}, {0}, {2, 1, 0}, stats); });
    rejects([&] { relations.build({1}, {0}, {2, 0, 0}, stats); });
    for (size_t n : {1, 3, 7, 32, 257, 1025, 4099}) {
      for (size_t chunk : {1, 19, 2048, 10000}) {
        for (size_t cap : {0, 1, 37, 128}) {
          std::vector<int64_t> requests{0, 1, static_cast<int64_t>(n - 1), 0};
          std::vector<int32_t> route(n);
          std::vector<int> input(2 * n), expected(2 * n);
          for (size_t t = 0; t < n; ++t) {
            int e = route[t] = cap == 37 ? 2 : rng() % 3;  // Always leave expert 3 empty.
            int a = input[2 * t] = t + 1, b = input[2 * t + 1] = t % 5;
            expected[2 * t] = (e + 1) * a + 2 * b;
            expected[2 * t + 1] = (e + 2) * b - a;
          }
          auto ref = plan_relations(requests, route, 4, chunk, cap);
          auto logical = select(requests, route, 4, chunk);
          for (Planner* planner : {&grouped, &relations}) {
            auto plan = planner->build(requests, route, {4, chunk, cap}, stats);
            require(stats.workers > 0 && stats.workers <= static_cast<size_t>(workers));
            equivalent(ref, plan, planner == &relations);
            check_mapping(plan, route, 4, cap);
            if (planner == &relations) check_members(plan, logical);
            ExecutionStats exec;
            require(execute(plan, input, 2, expert, exec) == expected);
          }
        }
      }
    }
  }
  // Inject faults at a shard boundary, independent of numerical coincidences.
  std::vector<detail::Shard> shards{{0, 2, {}, {}, {}}, {2, 4, {}, {}, {}}};
  const std::vector<int32_t> route{0, 0, 0, 0};
  detail::split_requests(shards, {4}, 4, {1, 4, 0});
  pool.run(2, [&](size_t i) { detail::scan(shards[i], route, 1); });
  ExecutionPlan plan{4, {}};
  auto layout = detail::prefix(shards, 1, 4, plan);
  auto& g = plan.groups[0];
  g.reads = g.writes = {0, 1, 2, 3};
  g.members = {{0, 0, 4}};
  detail::check_group_members(g, layout[0], 0);
  for (Member bad : {Member{1, 0, 4}, Member{0, 0, 3}, Member{0, 1, 4}}) {
    g.members[0] = bad;
    rejects([&] { detail::check_group_members(g, layout[0], 0); });
  }
  g.writes[2] = 1;
  rejects([&] { detail::check_shard(plan, shards[1], layout, 4, route); });
  g.reads[2] = 1;
  rejects([&] { detail::check_shard(plan, shards[1], layout, 4, route); });
}

// Input files match the online runner. No weights, ACL runtime or mock device.
static int host_bench(int argc, char** argv) {
  if (argc != 7 && argc != 8)
    throw std::invalid_argument("--host-bench DIR EXPERTS THREADS ROW_LIMIT REPEATS [MIN_TOKENS]");
  const std::string dir = argv[2];
  const int experts = std::stoi(argv[3]), threads = std::stoi(argv[4]), repeats = std::stoi(argv[6]);
  if (threads < 1 || repeats < 1) throw std::invalid_argument("invalid benchmark size");
  Limits limits{experts, size_t{1} << 30, std::stoull(argv[5])};
  if (argc == 8) limits.min_tokens = std::stoull(argv[7]);
  std::ifstream meta(dir + "/desc_meta.txt"), req(dir + "/requests.txt");
  int64_t n;
  if (meta >> n >> n >> n >> n >> n) {
    if (n <= 0) throw std::invalid_argument("invalid chunk size");
    limits.chunk = n;
  }
  std::vector<int64_t> requests;
  while (req >> n) requests.push_back(n);
  if (!req.eof() || requests.empty()) throw std::invalid_argument("invalid requests.txt");
  std::ifstream file(dir + "/route.bin", std::ios::binary | std::ios::ate);
  const std::streamoff bytes = file.tellg();
  if (bytes <= 0 || bytes % sizeof(int32_t)) throw std::invalid_argument("invalid route.bin size");
  std::vector<int32_t> route(bytes / sizeof(int32_t));
  if (!file.seekg(0).read(reinterpret_cast<char*>(route.data()), bytes))
    throw std::runtime_error("short route.bin read");
  auto ref = plan_relations(requests, route, experts, limits.chunk, limits.row_limit);
  struct Case {
    const char* name;
    bool relations;
    Planner planner;
  };
  std::vector<Case> cases;
  auto pool = std::make_shared<ThreadPool>(threads);
  auto single = threads == 1 ? pool : std::make_shared<ThreadPool>(1);
  cases.push_back({"A", false, Planner(false, "serial", threads)});
  cases.push_back({"B", false, Planner(false, "parallel", pool)});
  cases.push_back({"C", true, Planner(true, "serial", threads)});
  cases.push_back({"D", true, Planner(true, "parallel", pool)});
  cases.push_back({"D1", true, Planner(true, "parallel", single)});
  cases.push_back({"auto", true, Planner(true, "auto", pool)});
  std::mt19937 rng(401);
  for (int rep = -3; rep < repeats; ++rep) {
    std::shuffle(cases.begin(), cases.end(), rng);
    for (auto& c : cases) {
      PlanStats s;
      auto start = clock_ns();
      auto plan = c.planner.build(requests, route, limits, s);
      auto elapsed = clock_ns() - start;
      equivalent(ref, plan, c.relations);  // Independent audit, outside the measured interval.
      if (rep < 0) continue;
      std::cout << "{\"rep\":" << rep << ",\"mode\":\"" << c.name << "\",\"ns\":" << elapsed
                << ",\"tokens\":" << route.size() << ",\"requests\":" << requests.size()
                << ",\"chunk\":" << limits.chunk << ",\"experts\":" << experts
                << ",\"row_limit\":" << limits.row_limit << ",\"threads\":" << threads
                << ",\"min_tokens_override\":" << limits.min_tokens
                << ",\"reason\":\"" << s.reason << "\",\"workers\":" << s.workers
                << ",\"tasks\":" << s.tasks << ",\"relations\":" << plan.relations
                << ",\"groups\":" << plan.groups.size() << ",\"local_ns\":" << s.local_ns
                << ",\"prefix_ns\":" << s.prefix_ns << ",\"fill_ns\":" << s.fill_ns
                << ",\"mapping_ns\":" << s.mapping_ns << ",\"members_ns\":" << s.members_ns << "}\n";
    }
  }
  return 0;
}

int main(int argc, char** argv) try {
  if (argc > 1 && std::string(argv[1]) == "--host-bench") return host_bench(argc, argv);
  mapping_tests();
  parallel_tests();
  for (size_t n : {1, 4, 127, 128, 129, 1024})
    for (size_t cap : {0, 1, 7, 128})
      for (bool skewed : {false, true}) paired_test(n, cap, 1, skewed);
  std::cout << "PASS: mapping, corruption, CPU expert outputs\n";
  if (argc == 2 && std::string(argv[1]) == "--bench") {
    std::cout << "route cap mode p50_us p95_us plan_us pack_us scatter_us rows peak_row_bytes submits\n";
    for (bool skewed : {false, true})
      for (size_t cap : {0, 512}) paired_test(32768, cap, 50, skewed);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
