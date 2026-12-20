#pragma once

// CPU-only contract. The ACL adapter never needs the route or the logical relations.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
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

}  // namespace kge::moe
