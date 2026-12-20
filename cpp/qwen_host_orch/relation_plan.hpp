#pragma once

// CPU-only contract. The ACL adapter never needs the route or the logical relations.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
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

inline std::vector<Relation> select(const std::vector<int64_t>& requests,
                                    const std::vector<int32_t>& route, int experts, size_t chunk) {
  if (!chunk || experts <= 0 || route.empty()) throw std::invalid_argument("bad input dimensions");
  std::vector<Relation> result;
  size_t base = 0;
  for (size_t req = 0; req < requests.size(); ++req) {
    if (requests[req] < 0 || static_cast<size_t>(requests[req]) > route.size() - base)
      throw std::invalid_argument("invalid request length");
    size_t end = base + requests[req];
    for (size_t part = 0; base < end; ++part) {
      size_t stop = base + std::min(chunk, end - base);
      std::vector<std::vector<size_t>> buckets(experts);
      for (; base < stop; ++base) {
        int e = route[base];
        if (e < 0 || e >= experts) throw std::invalid_argument("invalid expert");
        buckets[e].push_back(base);
      }
      for (int e = 0; e < experts; ++e)
        if (!buckets[e].empty())
          result.push_back({result.size(), req, part, e, std::move(buckets[e])});
    }
  }
  if (base != route.size()) throw std::invalid_argument("request lengths do not cover route");
  return result;
}

inline ExecutionPlan plan_relations(const std::vector<int64_t>& requests,
                                    const std::vector<int32_t>& route, int experts,
                                    size_t chunk, size_t row_limit = 0, PlanStats* stats = nullptr) {
  auto start = clock_ns();
  const auto relations = select(requests, route, experts, chunk);
  auto selected = clock_ns();
  ExecutionPlan plan{route.size(), {}, relations.size()};
  std::vector<std::vector<const Relation*>> by_expert(experts);
  for (const auto& r : relations) by_expert[r.expert].push_back(&r);
  const size_t cap = row_limit ? row_limit : route.size();
  for (int e = 0; e < experts; ++e) {
    for (const auto* r : by_expert[e]) {
      size_t off = 0;
      while (off < r->tokens.size()) {
        if (plan.groups.empty() || plan.groups.back().expert != e || plan.groups.back().reads.size() == cap)
          plan.groups.push_back({e, {}, {}, {}});
        auto& g = plan.groups.back();
        size_t n = std::min(cap - g.reads.size(), r->tokens.size() - off);
        g.members.push_back({r->id, g.reads.size(), n});
        g.reads.insert(g.reads.end(), r->tokens.begin() + off, r->tokens.begin() + off + n);
        off += n;
      }
    }
  }
  for (auto& g : plan.groups) g.writes = g.reads;
  auto filled = clock_ns();
  check_mapping(plan, route, experts, row_limit);
  auto checked = clock_ns();
  check_members(plan, relations);
  if (stats) {
    stats->local_ns = selected - start;
    stats->fill_ns = filled - selected;
    stats->mapping_ns = checked - filled;
    stats->members_ns = clock_ns() - checked;
  }
  return plan;
}

// No relation construction or descriptor cost. Identical row cap and execution path.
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

struct ExecutionStats {
  int64_t pack_ns = 0, scatter_ns = 0;
  size_t submissions = 0, rows = 0, peak_row_bytes = 0;
};

// The callback must finish all reads/writes before returning (including async device work).
template<class T, class Compute>
std::vector<T> execute(const ExecutionPlan& plan, const std::vector<T>& input,
                       size_t width, Compute compute, ExecutionStats& stats) {
  if (!width || input.size() % width || input.size() / width != plan.tokens)
    throw std::invalid_argument("bad input buffer");
  std::vector<T> output(input.size());
  for (const auto& g : plan.groups) {
    auto t = clock_ns();
    const size_t n = g.reads.size();
    if (!n || n > plan.tokens || n != g.writes.size()) throw std::invalid_argument("bad group size");
    std::vector<T> packed(n * width), result(n * width);
    for (size_t i = 0; i < n; ++i) {
      if (g.reads[i] >= plan.tokens || g.writes[i] >= plan.tokens)
        throw std::invalid_argument("out of range token");
      std::copy_n(input.data() + g.reads[i] * width, width, packed.data() + i * width);
    }
    stats.pack_ns += clock_ns() - t;
    stats.peak_row_bytes = std::max(stats.peak_row_bytes, 2 * n * width * sizeof(T));
    stats.rows += n;
    ++stats.submissions;
    compute(g.expert, n, packed.data(), result.data());
    t = clock_ns();
    for (size_t i = 0; i < n; ++i)
      std::copy_n(result.data() + i * width, width, output.data() + g.writes[i] * width);
    stats.scatter_ns += clock_ns() - t;
  }
  return output;
}

}  // namespace kge::moe
