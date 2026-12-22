#pragma once

#include "relation_plan.hpp"
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace kge::moe {

struct RewriteOptions {
  bool canonicalize = true;
  bool fuse_same_expert = true;
  bool sort_groups_by_expert = true;
};

struct RewriteStats {
  size_t groups_before = 0;
  size_t groups_after = 0;
  size_t groups_fused = 0;
  size_t canonicalized_groups = 0;
  size_t shared_weight_groups = 0;
  std::vector<std::string> passes;
};

inline uint64_t group_content_fingerprint(const Group& g) {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
  mix(static_cast<uint64_t>(g.expert + 1));
  mix(g.reads.size()); mix(g.writes.size()); mix(g.members.size());
  for (size_t v : g.reads) mix(v);
  for (size_t v : g.writes) mix(v);
  for (const auto& m : g.members) { mix(m.relation_id); mix(m.start); mix(m.length); }
  return h;
}

// Incremental snapshot cache: unchanged relation groups can be reused directly
// when a route/KV/weight snapshot changes only a subset of relations/groups.
class IncrementalGroupCache {
 public:
  struct Stats { size_t reused_groups = 0; size_t new_groups = 0; };
  ExecutionPlan reuse(const ExecutionPlan& plan, Stats* out = nullptr) {
    ExecutionPlan next;
    next.tokens = plan.tokens;
    next.relations = plan.relations;
    next.groups.reserve(plan.groups.size());
    Stats st;
    for (const auto& g : plan.groups) {
      uint64_t fp = group_content_fingerprint(g);
      auto it = cache_.find(fp);
      if (it != cache_.end()) {
        next.groups.push_back(it->second);
        ++st.reused_groups;
      } else {
        next.groups.push_back(g);
        cache_.emplace(fp, g);
        ++st.new_groups;
      }
    }
    if (out) *out = st;
    return next;
  }
  void clear() { cache_.clear(); }
  size_t entries() const { return cache_.size(); }
 private:
  std::unordered_map<uint64_t, Group> cache_;
};

inline ExecutionPlan rewrite_execution_plan(const ExecutionPlan& in,
                                            const RewriteOptions& opt = {},
                                            RewriteStats* stats_out = nullptr) {
  RewriteStats st;
  st.groups_before = in.groups.size();
  ExecutionPlan out;
  out.tokens = in.tokens;
  out.relations = in.relations;

  // Pass 1: canonicalize read/write pairs so group rows are deterministic.
  std::vector<Group> canonical;
  canonical.reserve(in.groups.size());
  for (const auto& src : in.groups) {
    Group g = src;
    if (g.reads.size() != g.writes.size())
      throw std::invalid_argument("rewrite: reads/writes mismatch");
    if (opt.canonicalize && g.members.empty() && g.reads.size() > 1) {
      std::vector<std::pair<size_t, size_t>> rw;
      rw.reserve(g.reads.size());
      for (size_t i = 0; i < g.reads.size(); ++i) rw.emplace_back(g.reads[i], g.writes[i]);
      if (!std::is_sorted(rw.begin(), rw.end())) {
        std::sort(rw.begin(), rw.end());
        for (size_t i = 0; i < rw.size(); ++i) {
          g.reads[i] = rw[i].first;
          g.writes[i] = rw[i].second;
        }
        ++st.canonicalized_groups;
      }
    }
    canonical.push_back(std::move(g));
  }
  if (opt.canonicalize) st.passes.push_back("canonicalize");

  // Pass 2: backend-agnostic same-expert/shared-weight relation-group fusion.
  if (opt.fuse_same_expert) {
    std::map<int, Group> merged;
    for (auto& g : canonical) {
      auto it = merged.find(g.expert);
      if (it == merged.end()) {
        merged.emplace(g.expert, std::move(g));
        continue;
      }
      Group& dst = it->second;
      const size_t base = dst.reads.size();
      dst.reads.insert(dst.reads.end(), g.reads.begin(), g.reads.end());
      dst.writes.insert(dst.writes.end(), g.writes.begin(), g.writes.end());
      for (auto m : g.members) {
        m.start += base;
        dst.members.push_back(m);
      }
      ++st.groups_fused;
    }
    out.groups.clear();
    out.groups.reserve(merged.size());
    for (auto& kv : merged) {
      if (!kv.second.members.empty() || kv.second.reads.size() > 1)
        ++st.shared_weight_groups;
      out.groups.push_back(std::move(kv.second));
    }
    st.passes.push_back("fuse_same_expert");
  } else {
    out.groups = std::move(canonical);
  }
  if (opt.sort_groups_by_expert)
    std::sort(out.groups.begin(), out.groups.end(),
              [](const Group& a, const Group& b) { return a.expert < b.expert; });
  st.groups_after = out.groups.size();
  if (stats_out) *stats_out = st;
  return out;
}

}  // namespace kge::moe
