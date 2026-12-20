#pragma once

#include "planner_pool.hpp"
#include "relation_plan.hpp"

#include <memory>
#include <string>

namespace kge::moe {

struct Limits {
  int experts;
  size_t chunk, row_limit;
  size_t min_tokens = 0;  // Optional target-specific calibration for auto.
};

namespace detail {

// Token shards are scheduling units, not relation boundaries. A logical
// chunk can cross several shards, and one shard can contain many chunks.
struct Fragment {
  size_t begin, end, chunk_end;
  std::vector<size_t> counts;
};

struct Shard {
  size_t begin, end;
  std::vector<Fragment> fragments;
  std::vector<std::vector<size_t>> selected;
  std::vector<size_t> offsets;
};

struct Span {
  size_t id, begin, end;  // unique logical chunk interval, shared by its experts
  size_t row, length;     // within the expert, before applying row_limit
};

struct ExpertLayout {
  size_t rows = 0, first_group = 0;
  std::vector<Span> spans;
};

inline void split_requests(std::vector<Shard>& shards, const std::vector<int64_t>& requests,
                           size_t tokens, Limits limits) {
  if (!limits.chunk) throw std::invalid_argument("zero chunk");
  size_t pos = 0, shard = 0;
  for (int64_t length : requests) {
    if (length < 0 || static_cast<size_t>(length) > tokens - pos)
      throw std::invalid_argument("invalid request length");
    const size_t end = pos + length;
    while (pos < end) {
      const size_t stop = pos + std::min(limits.chunk, end - pos);
      while (pos < stop) {
        auto& s = shards[shard];
        const size_t cut = std::min(stop, s.end);
        s.fragments.push_back({pos, cut, stop, {}});
        pos = cut;
        if (pos == s.end) ++shard;
      }
    }
  }
  if (pos != tokens) throw std::invalid_argument("incomplete request lengths");
}

inline void scan(Shard& s, const std::vector<int32_t>& route, int experts) {
  s.selected.resize(experts);
  for (auto& rows : s.selected) rows.reserve((s.end - s.begin) / experts);
  auto select_row = [&](size_t t) {
    const int e = route[t];
    if (e < 0 || e >= experts) throw std::invalid_argument("invalid expert");
    s.selected[e].push_back(t);
    return e;
  };
  if (s.fragments.empty()) {
    // Grouped baseline: no per-request/chunk structures or relation checks.
    for (size_t t = s.begin; t < s.end; ++t) select_row(t);
  } else {
    for (auto& f : s.fragments) {
      f.counts.resize(experts);
      for (size_t t = f.begin; t < f.end; ++t) ++f.counts[select_row(t)];
    }
  }
}

// Only counts and intervals are visited here. IDs are assigned in the same
// request/chunk/expert order as select(), never in worker completion order.
inline std::vector<ExpertLayout> prefix(std::vector<Shard>& shards, int experts,
                                        size_t cap, ExecutionPlan& plan) {
  std::vector<ExpertLayout> layout(experts);
  std::vector<size_t> counts(experts), rows(experts);
  size_t begin = 0;
  for (auto& s : shards) {
    for (int e = 0; e < experts; ++e) {
      s.offsets.push_back(layout[e].rows);
      layout[e].rows += s.selected[e].size();
    }
    for (const auto& f : s.fragments) {
      for (int e = 0; e < experts; ++e) counts[e] += f.counts[e];
      if (f.end != f.chunk_end) continue;
      for (int e = 0; e < experts; ++e) {
        if (!counts[e]) continue;
        layout[e].spans.push_back({plan.relations++, begin, f.end, rows[e], counts[e]});
        rows[e] += counts[e];
        counts[e] = 0;
      }
      begin = f.end;
    }
  }
  for (int e = 0; e < experts; ++e) {
    auto& l = layout[e];
    if (plan.relations && l.rows != rows[e]) throw std::logic_error("missing relation rows");
    l.first_group = plan.groups.size();
    for (size_t off = 0; off < l.rows; off += std::min(l.rows - off, cap))
      plan.groups.push_back({e, {}, {}, {}});
  }
  return layout;
}

// Intersect logical spans with an expert's physical batch. In particular a
// split inside a relation must not create a new relation ID.
inline void allocate_group(Group& g, const ExpertLayout& l, size_t start, size_t cap) {
  const size_t n = std::min(cap, l.rows - start);
  g.reads.resize(n);
  g.writes.resize(n);
  if (l.spans.empty()) return;
  auto first = std::partition_point(l.spans.begin(), l.spans.end(),
                                    [=](const Span& s) { return s.row + s.length <= start; });
  auto last = std::partition_point(first, l.spans.end(),
                                   [=](const Span& s) { return s.row < start + n; });
  g.members.resize(last - first);
  for (auto it = first; it != last; ++it) {
    const size_t lo = std::max(it->row, start);
    g.members[it - first] = {it->id, lo - start, std::min(it->row + it->length, start + n) - lo};
  }
}

// Prefix offsets partition each expert into disjoint writable intervals.
template<class F>
void slices(const Shard& s, const std::vector<ExpertLayout>& layout, size_t cap, F visit) {
  for (size_t e = 0; e < layout.size(); ++e) {
    for (size_t i = 0; i < s.selected[e].size();) {
      size_t row = s.offsets[e] + i;
      size_t n = std::min(cap - row % cap, s.selected[e].size() - i);
      visit(e, layout[e].first_group + row / cap, row % cap, i, n);
      i += n;
    }
  }
}

inline void check_shard(const ExecutionPlan& plan, const Shard& s,
                        const std::vector<ExpertLayout>& layout, size_t cap,
                        const std::vector<int32_t>& route) {
  size_t covered = 0;
  slices(s, layout, cap, [&](size_t e, size_t gi, size_t pos, size_t local, size_t n) {
    const auto& g = plan.groups.at(gi);
    const size_t base = (gi - layout[e].first_group) * cap;
    if (g.expert != static_cast<int>(e) || g.reads.size() != g.writes.size() ||
        g.reads.size() != std::min(cap, layout[e].rows - base) || pos + n > g.reads.size())
      throw std::invalid_argument("bad expert group");
    // The predecessor may belong to another shard or the preceding group.
    size_t next = 0;
    if (pos) next = g.reads[pos - 1] + 1;
    else if (gi != layout[e].first_group) next = plan.groups[gi - 1].reads.at(cap - 1) + 1;
    for (size_t j = pos; j < pos + n; ++j) {
      size_t t = g.reads[j];
      if (t < next || t < s.begin || t >= s.end || route[t] != g.expert ||
          t != g.writes[j] || t != s.selected[e][local + j - pos])
        throw std::invalid_argument("bad expert, order or scatter map");
      next = t + 1;
    }
    covered += n;
  });
  if (covered != s.end - s.begin) throw std::invalid_argument("incomplete token coverage");
}

// Given complete, ordered top-1 coverage, the endpoints of a contiguous
// member suffice to prove every row belongs to its original chunk.
inline void check_group_members(const Group& g, const ExpertLayout& l, size_t base) {
  auto span = std::partition_point(l.spans.begin(), l.spans.end(),
                                  [=](const Span& s) { return s.row + s.length <= base; });
  size_t pos = 0;
  for (const auto& m : g.members) {
    if (span == l.spans.end() || m.relation_id != span->id || m.start != pos || !m.length ||
        m.length > g.reads.size() - pos || base + pos < span->row ||
        base + pos + m.length > span->row + span->length ||
        g.reads[pos] < span->begin || g.reads[pos + m.length - 1] >= span->end)
      throw std::invalid_argument("incorrect relation span");
    pos += m.length;
    ++span;
  }
  if (pos != g.reads.size()) throw std::invalid_argument("missing member");
}

inline ExecutionPlan parallel(ThreadPool& pool, std::vector<Shard>& shards, bool relations,
                              const std::vector<int64_t>& requests,
                              const std::vector<int32_t>& route, Limits limits, PlanStats& stats) {
  const auto start = clock_ns();
  if (route.empty() || limits.experts <= 0) throw std::invalid_argument("bad route dimensions");
  const size_t cap = limits.row_limit ? limits.row_limit : route.size();
  const size_t count = std::min(pool.size(), route.size());
  pool.reset_usage();
  // Reuse only scratch capacity. Counts, membership and rows are rebuilt
  // even when successive requests happen to have the same shape.
  shards.resize(count);
  for (size_t i = 0; i < count; ++i) {
    shards[i].fragments.clear();
    shards[i].offsets.clear();
    for (auto& bucket : shards[i].selected) bucket.clear();
    shards[i].begin = i * route.size() / count;
    shards[i].end = (i + 1) * route.size() / count;
  }
  if (relations) split_requests(shards, requests, route.size(), limits);
  pool.run(count, [&](size_t i) { scan(shards[i], route, limits.experts); });
  const auto scanned = clock_ns();
  ExecutionPlan plan{route.size(), {}};
  auto layout = prefix(shards, limits.experts, cap, plan);
  const auto prefixed = clock_ns();
  const size_t group_jobs = std::min(count, plan.groups.size());
  auto groups = [&](auto visit) {
    pool.run(group_jobs, [&](size_t i) {
      for (size_t gi = i; gi < plan.groups.size(); gi += group_jobs) {
        auto& g = plan.groups[gi];
        const auto& l = layout[g.expert];
        visit(g, l, (gi - l.first_group) * cap);
      }
    });
  };
  groups([&](Group& g, const ExpertLayout& l, size_t base) { allocate_group(g, l, base, cap); });
  pool.run(count, [&](size_t i) {
    const auto& s = shards[i];
    slices(s, layout, cap, [&](size_t e, size_t gi, size_t pos, size_t local, size_t n) {
      auto& g = plan.groups[gi];
      const auto* src = s.selected[e].data() + local;
      std::copy_n(src, n, g.reads.data() + pos);
      std::copy_n(src, n, g.writes.data() + pos);
    });
  });
  const auto filled = clock_ns();
  pool.run(count, [&](size_t i) { check_shard(plan, shards[i], layout, cap, route); });
  const auto checked = clock_ns();
  if (relations) groups(check_group_members);
  stats.local_ns = scanned - start;
  stats.prefix_ns = prefixed - scanned;
  stats.fill_ns = filled - prefixed;
  stats.mapping_ns = checked - filled;
  stats.members_ns = relations ? clock_ns() - checked : 0;
  stats.tasks = count * 3 + group_jobs * (relations ? 2 : 1);
  stats.workers = pool.workers_used();
  return plan;
}

}  // namespace detail

class Planner {
 public:
  Planner(bool relations, const std::string& policy, int threads)
      : Planner(relations, policy, policy == "serial" ? nullptr : std::make_shared<ThreadPool>(threads)) {}

  // Paired benchmarks share the same worker threads between strategies.
  // As with the pool, build() is synchronous and has one coordinator.
  Planner(bool relations, const std::string& policy, std::shared_ptr<ThreadPool> pool)
      : relations_(relations), policy_(policy), pool_(std::move(pool)) {
    if (policy != "serial" && policy != "parallel" && policy != "auto")
      throw std::invalid_argument("invalid planner policy");
    if (policy != "serial" && !pool_) throw std::invalid_argument("missing planner pool");
  }

  ExecutionPlan build(const std::vector<int64_t>& requests, const std::vector<int32_t>& route,
                      Limits limits, PlanStats& stats) {
    stats = {};
    if (policy_ == "parallel" || (policy_ == "auto" && choose_parallel(requests.size(), route.size(), limits, stats))) {
      if (policy_ == "parallel") stats.reason = "parallel";
      return detail::parallel(*pool_, scratch_, relations_, requests, route, limits, stats);
    }
    return relations_ ? plan_relations(requests, route, limits.experts, limits.chunk, limits.row_limit, &stats)
                      : plan_grouped(route, limits.experts, limits.row_limit, &stats);
  }

 private:
  bool choose_parallel([[maybe_unused]] size_t requests, size_t tokens, Limits limits, PlanStats& stats) const {
    const size_t workers = pool_->size();
    size_t threshold = limits.min_tokens;
#if defined(__x86_64__)
    // Conservative crossover measured for four experts on 2/4 worker CPUs.
    // Do not extrapolate to unmeasured architectures or highly fragmented inputs.
    if (!threshold && (workers == 2 || workers == 4) && limits.experts == 4 &&
        limits.chunk >= 2048 && requests <= tokens / 32 &&
        (!limits.row_limit || limits.row_limit >= 2048))
      threshold = 65536;
#endif
    if (workers < 2) stats.reason = "single_worker";
    else if (!threshold) stats.reason = "uncalibrated";
    else if (tokens < threshold) stats.reason = "below_threshold";
    else {
      stats.reason = "above_threshold";
      return true;
    }
    return false;
  }

  bool relations_;
  std::string policy_;
  std::shared_ptr<ThreadPool> pool_;
  std::vector<detail::Shard> scratch_;
};

}  // namespace kge::moe
