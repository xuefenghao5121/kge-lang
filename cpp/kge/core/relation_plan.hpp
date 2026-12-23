#pragma once

// CPU-only contract. The ACL adapter never needs the route or the logical relations.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kge::moe {

struct Relation {
  size_t id, request, chunk;
  int expert;
  std::vector<size_t> tokens;
};

struct Member {
  size_t relation_id, start, length;  // span within the packed group
};

struct Group {
  int expert;
  std::vector<Member> members;
  std::vector<size_t> reads, writes;
};

struct ExecutionPlan {
  size_t tokens;
  std::vector<Group> groups;
  size_t relations = 0;  // zero for the ordinary grouped baseline
  bool rewrite_verified = false;
};

inline int64_t clock_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct PlanStats {
  int64_t local_ns = 0, prefix_ns = 0, fill_ns = 0, mapping_ns = 0, members_ns = 0;
  size_t tasks = 0, workers = 0;
  const char* reason = "serial";
};

// Top-1: the input and output token must agree, even if two rows have equal values.
inline void check_mapping(const ExecutionPlan& plan, const std::vector<int32_t>& route,
                          int experts, size_t row_limit) {
  if (experts <= 0 || route.empty() || plan.tokens != route.size())
    throw std::invalid_argument("bad route dimensions");
  std::vector<size_t> next(experts, 0);
  size_t total = 0;
  for (const auto& g : plan.groups) {
    if (g.expert < 0 || g.expert >= experts || g.reads.empty() ||
        g.reads.size() != g.writes.size() || (row_limit && g.reads.size() > row_limit))
      throw std::invalid_argument("bad expert group");
    for (size_t i = 0; i < g.reads.size(); ++i) {
      size_t t = g.reads[i];
      if (t >= route.size() || t < next[g.expert] || route[t] != g.expert || t != g.writes[i])
        throw std::invalid_argument("wrong expert, token order or scatter map");
      next[g.expert] = t + 1;
      ++total;
    }
  }
  if (total != route.size()) throw std::invalid_argument("missing tokens");
}

inline void check_members(const ExecutionPlan& plan, const std::vector<Relation>& relations) {
  if (plan.relations != relations.size()) throw std::invalid_argument("bad relation count");
  std::vector<size_t> consumed(relations.size());
  for (const auto& g : plan.groups) {
    size_t pos = 0;
    for (const auto& m : g.members) {
      if (m.relation_id >= relations.size() || m.start != pos || !m.length ||
          m.length > g.reads.size() - pos)
        throw std::invalid_argument("bad member span");
      const auto& r = relations[m.relation_id];
      auto& off = consumed[m.relation_id];
      if (r.id != m.relation_id || r.expert != g.expert || m.length > r.tokens.size() - off ||
          !std::equal(r.tokens.begin() + off, r.tokens.begin() + off + m.length, g.reads.begin() + pos))
        throw std::invalid_argument("wrong member selection");
      off += m.length;
      pos += m.length;
    }
    if (pos != g.reads.size()) throw std::invalid_argument("missing member");
  }
  for (size_t i = 0; i < relations.size(); ++i)
    if (consumed[i] != relations[i].tokens.size()) throw std::invalid_argument("missing relation");
}

namespace flat_relation_detail {

struct FlatRelation {
  size_t id, request, chunk;
  int expert;
  size_t offset, count;
};

struct FlatRelations {
  std::vector<FlatRelation> relations;
  std::vector<size_t> tokens;
  size_t total_tokens = 0;
};

inline FlatRelations build_flat_relations(const std::vector<int64_t>& requests,
                                          const std::vector<int32_t>& route,
                                          int experts, size_t chunk) {
  if (!chunk || experts <= 0 || route.empty()) throw std::invalid_argument("bad input dimensions");
  size_t total_chunks = 0;
  size_t expected = 0;
  for (int64_t len : requests) {
    if (len < 0 || static_cast<size_t>(len) > route.size() - expected)
      throw std::invalid_argument("invalid request length");
    expected += static_cast<size_t>(len);
    if (len > 0)
      total_chunks += (static_cast<size_t>(len) + chunk - 1) / chunk;
  }
  if (expected != route.size()) throw std::invalid_argument("request lengths do not cover route");
  FlatRelations out;
  out.total_tokens = route.size();
  out.tokens.resize(route.size());
  out.relations.reserve(std::min<size_t>(
      std::min<size_t>(total_chunks * static_cast<size_t>(experts), route.size()), 65536));
  std::vector<size_t> counts(static_cast<size_t>(experts), 0);
  std::vector<size_t> starts(static_cast<size_t>(experts), 0);
  std::vector<size_t> cursors(static_cast<size_t>(experts), 0);
  size_t base = 0;
  size_t token_cursor = 0;
  for (size_t req = 0; req < requests.size(); ++req) {
    const size_t end = base + static_cast<size_t>(requests[req]);
    for (size_t part = 0; base < end; ++part) {
      const size_t stop = base + std::min(chunk, end - base);
      std::fill(counts.begin(), counts.end(), size_t{0});
      for (size_t t = base; t < stop; ++t) {
        const int e = route[t];
        if (e < 0 || e >= experts) throw std::invalid_argument("invalid expert");
        ++counts[static_cast<size_t>(e)];
      }
      size_t running = 0;
      for (int e = 0; e < experts; ++e) {
        starts[static_cast<size_t>(e)] = token_cursor + running;
        cursors[static_cast<size_t>(e)] = starts[static_cast<size_t>(e)];
        running += counts[static_cast<size_t>(e)];
      }
      for (size_t t = base; t < stop; ++t) {
        const int e = route[t];
        out.tokens[cursors[static_cast<size_t>(e)]++] = t;
      }
      for (int e = 0; e < experts; ++e) {
        const size_t count = counts[static_cast<size_t>(e)];
        if (!count) continue;
        const size_t id = out.relations.size();
        out.relations.push_back({id, req, part, e, starts[static_cast<size_t>(e)], count});
      }
      token_cursor += running;
      base = stop;
    }
  }
  if (base != route.size()) throw std::invalid_argument("request lengths do not cover route");
  return out;
}

}  // namespace flat_relation_detail

inline std::vector<Relation> select(const std::vector<int64_t>& requests,
                                    const std::vector<int32_t>& route, int experts, size_t chunk) {
  auto flat = flat_relation_detail::build_flat_relations(requests, route, experts, chunk);
  std::vector<Relation> result;
  result.reserve(flat.relations.size());
  for (const auto& fr : flat.relations) {
    Relation rel;
    rel.id = fr.id;
    rel.request = fr.request;
    rel.chunk = fr.chunk;
    rel.expert = fr.expert;
    rel.tokens.assign(flat.tokens.begin() + static_cast<std::ptrdiff_t>(fr.offset),
                      flat.tokens.begin() + static_cast<std::ptrdiff_t>(fr.offset + fr.count));
    result.push_back(std::move(rel));
  }
  return result;
}

inline void check_members(const ExecutionPlan& plan,
                          const flat_relation_detail::FlatRelations& relations) {
  if (plan.relations != relations.relations.size()) throw std::invalid_argument("bad relation count");
  std::vector<size_t> consumed(relations.relations.size());
  for (const auto& g : plan.groups) {
    size_t pos = 0;
    for (const auto& m : g.members) {
      if (m.relation_id >= relations.relations.size() || m.start != pos || !m.length ||
          m.length > g.reads.size() - pos)
        throw std::invalid_argument("bad member span");
      const auto& r = relations.relations[m.relation_id];
      auto& off = consumed[m.relation_id];
      if (r.id != m.relation_id || r.expert != g.expert || m.length > r.count - off ||
          !std::equal(relations.tokens.begin() + static_cast<std::ptrdiff_t>(r.offset + off),
                      relations.tokens.begin() + static_cast<std::ptrdiff_t>(r.offset + off + m.length),
                      g.reads.begin() + static_cast<std::ptrdiff_t>(pos)))
        throw std::invalid_argument("wrong member selection");
      off += m.length;
      pos += m.length;
    }
    if (pos != g.reads.size()) throw std::invalid_argument("missing member");
  }
  for (size_t i = 0; i < relations.relations.size(); ++i)
    if (consumed[i] != relations.relations[i].count)
      throw std::invalid_argument("missing relation");
}

inline ExecutionPlan plan_relations(const std::vector<int64_t>& requests,
                                    const std::vector<int32_t>& route, int experts,
                                    size_t chunk, size_t row_limit = 0, PlanStats* stats = nullptr) {
  auto start = clock_ns();
  const auto flat = flat_relation_detail::build_flat_relations(requests, route, experts, chunk);
  auto selected = clock_ns();
  ExecutionPlan plan{route.size(), {}, flat.relations.size()};
  const size_t cap = row_limit ? row_limit : route.size();
  std::vector<size_t> expert_rows(static_cast<size_t>(experts), 0);
  std::vector<size_t> expert_rel_counts(static_cast<size_t>(experts), 0);
  for (const auto& r : flat.relations) {
    expert_rows[static_cast<size_t>(r.expert)] += r.count;
    ++expert_rel_counts[static_cast<size_t>(r.expert)];
  }
  std::vector<size_t> first_group(static_cast<size_t>(experts),
                                  std::numeric_limits<size_t>::max());
  std::vector<size_t> groups_in_expert(static_cast<size_t>(experts), 0);
  size_t total_groups = 0;
  for (int e = 0; e < experts; ++e) {
    const size_t rows = expert_rows[static_cast<size_t>(e)];
    if (!rows) continue;
    groups_in_expert[static_cast<size_t>(e)] = (rows + cap - 1) / cap;
    total_groups += groups_in_expert[static_cast<size_t>(e)];
  }
  plan.groups.reserve(total_groups);
  for (int e = 0; e < experts; ++e) {
    const size_t gcount = groups_in_expert[static_cast<size_t>(e)];
    if (!gcount) continue;
    first_group[static_cast<size_t>(e)] = plan.groups.size();
    const size_t rows = expert_rows[static_cast<size_t>(e)];
    const size_t rel_count = expert_rel_counts[static_cast<size_t>(e)];
    for (size_t k = 0; k < gcount; ++k) {
      Group g;
      g.expert = e;
      const size_t gcap = std::min(cap, rows - k * cap);
      g.reads.reserve(gcap);
      g.members.reserve(std::min(rel_count, cap));
      plan.groups.push_back(std::move(g));
    }
  }
  std::vector<size_t> rel_offsets(static_cast<size_t>(experts) + 1, 0);
  for (const auto& r : flat.relations) ++rel_offsets[static_cast<size_t>(r.expert) + 1];
  for (int e = 0; e < experts; ++e)
    rel_offsets[static_cast<size_t>(e) + 1] += rel_offsets[static_cast<size_t>(e)];
  std::vector<size_t> by_expert(flat.relations.size());
  std::vector<size_t> rel_cursor = rel_offsets;
  for (size_t i = 0; i < flat.relations.size(); ++i)
    by_expert[rel_cursor[static_cast<size_t>(flat.relations[i].expert)]++] = i;
  for (int e = 0; e < experts; ++e) {
    if (!groups_in_expert[static_cast<size_t>(e)]) continue;
    size_t group_index = first_group[static_cast<size_t>(e)];
    for (size_t k = rel_offsets[static_cast<size_t>(e)];
         k < rel_offsets[static_cast<size_t>(e) + 1]; ++k) {
      const auto& r = flat.relations[by_expert[k]];
      size_t off = 0;
      while (off < r.count) {
        if (plan.groups[group_index].reads.size() == cap) ++group_index;
        auto& g = plan.groups[group_index];
        const size_t n = std::min(cap - g.reads.size(), r.count - off);
        g.members.push_back({r.id, g.reads.size(), n});
        const auto* src = flat.tokens.data() + r.offset + off;
        g.reads.insert(g.reads.end(), src, src + n);
        off += n;
      }
    }
  }
  for (auto& g : plan.groups) g.writes = g.reads;
  auto filled = clock_ns();
  check_mapping(plan, route, experts, row_limit);
  auto checked = clock_ns();
  check_members(plan, flat);
  if (stats) {
    stats->local_ns = selected - start;
    stats->fill_ns = filled - selected;
    stats->mapping_ns = checked - filled;
    stats->members_ns = clock_ns() - checked;
  }
  return plan;
}

inline ExecutionPlan plan_grouped(const std::vector<int32_t>& route, int experts,
                                  size_t row_limit = 0, PlanStats* stats = nullptr) {
  auto start = clock_ns();
  if (experts <= 0 || route.empty()) throw std::invalid_argument("bad input dimensions");
  std::vector<std::vector<size_t>> buckets(experts);
  for (size_t t = 0; t < route.size(); ++t) {
    if (route[t] < 0 || route[t] >= experts) throw std::invalid_argument("invalid expert");
    buckets[route[t]].push_back(t);
  }
  auto selected = clock_ns();
  ExecutionPlan plan{route.size(), {}};
  const size_t cap = row_limit ? row_limit : route.size();
  for (int e = 0; e < experts; ++e) {
    const auto& ids = buckets[e];
    for (size_t i = 0; i < ids.size();) {
      size_t stop = i + std::min(cap, ids.size() - i);
      std::vector<size_t> rows(ids.begin() + i, ids.begin() + stop);
      plan.groups.push_back({e, {}, rows, rows});
      i = stop;
    }
  }
  auto filled = clock_ns();
  check_mapping(plan, route, experts, row_limit);
  if (stats) {
    stats->local_ns = selected - start;
    stats->fill_ns = filled - selected;
    stats->mapping_ns = clock_ns() - filled;
  }
  return plan;
}

inline bool execution_plan_equivalent(const ExecutionPlan& a, const ExecutionPlan& b,
                                        std::string* reason = nullptr) {
  auto fail = [&](const char* msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (a.tokens != b.tokens || a.relations != b.relations)
    return fail("plan tokens/relations differ");
  if (a.groups.size() != b.groups.size()) return fail("execution group count differs");
  for (size_t i = 0; i < a.groups.size(); ++i) {
    const auto& x = a.groups[i];
    const auto& y = b.groups[i];
    if (x.expert != y.expert || x.reads != y.reads || x.writes != y.writes)
      return fail("group expert/reads/writes differ");
    if (x.members.size() != y.members.size()) return fail("execution member count differs");
    for (size_t j = 0; j < x.members.size(); ++j) {
      const auto& m = x.members[j];
      const auto& n = y.members[j];
      if (m.relation_id != n.relation_id || m.start != n.start ||
          m.length != n.length)
        return fail("execution member span differs");
    }
  }
  return true;
}

struct ExecutionStats {
  int64_t pack_ns = 0, scatter_ns = 0;
  size_t submissions = 0, rows = 0, peak_row_bytes = 0;
};

// The callback must finish all reads/writes before returning (including async device work).
template <class T>
struct ExecutionWorkspace {
  std::vector<T> output;
  std::vector<T> packed;
  std::vector<T> result;

  void prepare(const ExecutionPlan& plan, size_t width) {
    if (!width) throw std::invalid_argument("zero width");
    size_t max_rows = 0;
    for (const auto& g : plan.groups) max_rows = std::max(max_rows, g.reads.size());
    output.resize(plan.tokens * width);
    packed.resize(max_rows * width);
    result.resize(max_rows * width);
  }
};

template<class T, class Compute>
const std::vector<T>& execute_with_workspace(const ExecutionPlan& plan,
                                             const std::vector<T>& input,
                                             size_t width, Compute compute,
                                             ExecutionStats& stats,
                                             ExecutionWorkspace<T>& workspace) {
  if (!width || input.size() % width || input.size() / width != plan.tokens)
    throw std::invalid_argument("bad input buffer");
  workspace.output.resize(input.size());
  for (const auto& g : plan.groups) {
    auto t = clock_ns();
    const size_t n = g.reads.size();
    if (!n || n > plan.tokens || n != g.writes.size())
      throw std::invalid_argument("bad group size");
    workspace.packed.resize(n * width);
    workspace.result.resize(n * width);
    for (size_t i = 0; i < n; ++i) {
      if (g.reads[i] >= plan.tokens || g.writes[i] >= plan.tokens)
        throw std::invalid_argument("out of range token");
    }
    auto copy_rows = [](const T* src, T* dst, size_t rows, size_t width,
                        const size_t* idx, bool gather) {
      const size_t bytes = width * sizeof(T);
      auto run = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
          if (gather)
            std::memcpy(dst + i * width, src + idx[i] * width, bytes);
          else
            std::memcpy(dst + idx[i] * width, src + i * width, bytes);
        }
      };
      unsigned hw = std::thread::hardware_concurrency();
      size_t threads = std::min<size_t>(16, hw ? hw : 1);
      if (rows < 4096 || width < 64) threads = 1;
      if (threads <= 1) {
        run(0, rows);
        return;
      }
      std::vector<std::thread> workers;
      workers.reserve(threads - 1);
      for (size_t k = 1; k < threads; ++k) {
        const size_t begin = rows * k / threads;
        const size_t end = rows * (k + 1) / threads;
        workers.emplace_back(run, begin, end);
      }
      run(0, rows / threads);
      for (auto& w : workers) w.join();
    };
    copy_rows(input.data(), workspace.packed.data(), n, width, g.reads.data(), true);
    stats.pack_ns += clock_ns() - t;
    stats.peak_row_bytes = std::max(stats.peak_row_bytes, 2 * n * width * sizeof(T));
    stats.rows += n;
    ++stats.submissions;
    compute(g.expert, n, workspace.packed.data(), workspace.result.data());
    t = clock_ns();
    copy_rows(workspace.result.data(), workspace.output.data(), n, width, g.writes.data(), false);
    stats.scatter_ns += clock_ns() - t;
  }
  return workspace.output;
}

// Plan-level async execution: launch() may enqueue H2D + device work without
// synchronizing; sync_once() is called once after all group launches; finish()
// performs D2H for one group. The caller must only use this when groups do not
// reuse the same device buffer (e.g. distinct expert slots).
template<class T, class Launch, class SyncOnce, class Finish>
const std::vector<T>& execute_with_workspace_async(
    const ExecutionPlan& plan, const std::vector<T>& input, size_t width,
    Launch launch, SyncOnce sync_once, Finish finish, ExecutionStats& stats,
    ExecutionWorkspace<T>& workspace) {
  if (!width || input.size() % width || input.size() / width != plan.tokens)
    throw std::invalid_argument("bad input buffer");
  workspace.output.resize(input.size());
  auto copy_rows = [](const T* src, T* dst, size_t rows, size_t width,
                      const size_t* idx, bool gather) {
    const size_t bytes = width * sizeof(T);
    auto run = [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i) {
        if (gather) std::memcpy(dst + i * width, src + idx[i] * width, bytes);
        else std::memcpy(dst + idx[i] * width, src + i * width, bytes);
      }
    };
    unsigned hw = std::thread::hardware_concurrency();
    size_t threads = std::min<size_t>(16, hw ? hw : 1);
    if (rows < 4096 || width < 64) threads = 1;
    if (threads <= 1) { run(0, rows); return; }
    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    for (size_t k = 1; k < threads; ++k) {
      workers.emplace_back(run, rows * k / threads, rows * (k + 1) / threads);
    }
    run(0, rows / threads);
    for (auto& w : workers) w.join();
  };
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto& g = plan.groups[gi];
    auto t = clock_ns();
    const size_t n = g.reads.size();
    if (!n || n > plan.tokens || n != g.writes.size())
      throw std::invalid_argument("bad group size");
    workspace.packed.resize(n * width);
    for (size_t i = 0; i < n; ++i) {
      if (g.reads[i] >= plan.tokens || g.writes[i] >= plan.tokens)
        throw std::invalid_argument("out of range token");
    }
    copy_rows(input.data(), workspace.packed.data(), n, width, g.reads.data(), true);
    stats.pack_ns += clock_ns() - t;
    stats.peak_row_bytes = std::max(stats.peak_row_bytes, 2 * n * width * sizeof(T));
    stats.rows += n;
    ++stats.submissions;
    launch(gi, g.expert, n, workspace.packed.data());
  }
  sync_once();
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto& g = plan.groups[gi];
    const size_t n = g.reads.size();
    workspace.result.resize(n * width);
    finish(gi, g.expert, n, workspace.result.data());
    auto t = clock_ns();
    copy_rows(workspace.result.data(), workspace.output.data(), n, width, g.writes.data(), false);
    stats.scatter_ns += clock_ns() - t;
  }
  return workspace.output;
}

template<class T, class Compute>
std::vector<T> execute(const ExecutionPlan& plan, const std::vector<T>& input,
                       size_t width, Compute compute, ExecutionStats& stats) {
  ExecutionWorkspace<T> workspace;
  (void)execute_with_workspace(plan, input, width, compute, stats, workspace);
  return std::move(workspace.output);
}

}  // namespace kge::moe
