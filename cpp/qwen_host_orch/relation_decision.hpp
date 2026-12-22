#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "planner_pool.hpp"

namespace kge::decision {

enum class Kind { Dense = 0, SparseKV = 1 };
enum class ReduceOp { Sum = 0, Max = 1 };

struct WeightKey {
  uint64_t storage = 0;
  int64_t offset = 0;
  int64_t K = 0;
  int64_t N = 0;
  int dtype = 0;
  int layout = 0;

  bool operator==(const WeightKey& o) const {
    return storage == o.storage && offset == o.offset && K == o.K && N == o.N &&
           dtype == o.dtype && layout == o.layout;
  }
  bool operator<(const WeightKey& o) const {
    if (storage != o.storage) return storage < o.storage;
    if (offset != o.offset) return offset < o.offset;
    if (K != o.K) return K < o.K;
    if (N != o.N) return N < o.N;
    if (dtype != o.dtype) return dtype < o.dtype;
    return layout < o.layout;
  }
};

struct KVKey {
  uint64_t storage = 0;
  int64_t rows = 0;
  int64_t width = 0;
  int64_t row_bytes = 0;
  int dtype = 0;
  int stride = 0;
  ReduceOp reducer = ReduceOp::Sum;
  bool associative = true;
  bool commutative = true;
  bool deterministic = true;
  uint64_t snapshot_id = 0;
  uint64_t snapshot_version = 0;

  bool operator==(const KVKey& o) const {
    return storage == o.storage && rows == o.rows && width == o.width &&
           row_bytes == o.row_bytes && dtype == o.dtype && stride == o.stride &&
           reducer == o.reducer && associative == o.associative &&
           commutative == o.commutative && deterministic == o.deterministic &&
           snapshot_id == o.snapshot_id && snapshot_version == o.snapshot_version;
  }
  bool operator<(const KVKey& o) const {
    if (storage != o.storage) return storage < o.storage;
    if (rows != o.rows) return rows < o.rows;
    if (width != o.width) return width < o.width;
    if (row_bytes != o.row_bytes) return row_bytes < o.row_bytes;
    if (dtype != o.dtype) return dtype < o.dtype;
    if (stride != o.stride) return stride < o.stride;
    if (reducer != o.reducer) return reducer < o.reducer;
    if (associative != o.associative) return associative < o.associative;
    if (commutative != o.commutative) return commutative < o.commutative;
    if (deterministic != o.deterministic) return deterministic < o.deterministic;
    if (snapshot_id != o.snapshot_id) return snapshot_id < o.snapshot_id;
    return snapshot_version < o.snapshot_version;
  }
};

struct ExecutionKey {
  Kind kind = Kind::Dense;
  int64_t stage = 0;
  int op = 0;
  WeightKey weight;
  KVKey kv;

  bool operator==(const ExecutionKey& o) const {
    if (kind != o.kind || stage != o.stage || op != o.op) return false;
    return kind == Kind::Dense ? weight == o.weight : kv == o.kv;
  }
  bool operator<(const ExecutionKey& o) const {
    if (kind != o.kind) return kind < o.kind;
    if (stage != o.stage) return stage < o.stage;
    if (op != o.op) return op < o.op;
    return kind == Kind::Dense ? weight < o.weight : kv < o.kv;
  }
};

struct Relation {
  size_t id = 0;
  Kind kind = Kind::Dense;
  int op = 0;
  WeightKey weight;
  KVKey kv;
  int64_t rows = 0;
  std::vector<int32_t> indices;
  uint64_t output_id = 0;
  std::vector<size_t> deps;
};

enum class Strategy { Auto = 0, Serial = 1, Parallel = 2 };
enum class KvStrategy { Auto = 0, SharedUnion = 1, TiledUnion = 2, Direct = 3 };

struct CostModel {
  double serial_ns_per_relation = 30.0;
  double parallel_fixed_ns = 100000.0;
  double parallel_serial_fraction = 0.20;
  double parallel_gain_margin = 0.95;
  size_t sample_relations = 64;
  size_t shared_group_rows = 256;
};

struct Options {
  size_t row_limit = 0;
  size_t physical_group_rows = 0;
  size_t min_kv_rows = 256;
  double min_overlap = 0.25;
  size_t shared_budget = 8u << 20;
  int workers = 1;
  kge::moe::ThreadPool* pool = nullptr;
  Strategy strategy = Strategy::Auto;
  CostModel cost_model;
  KvStrategy kv_strategy = KvStrategy::Auto;
  size_t kv_tile_relations = 32;
  size_t kv_tile_rows = 0;
  size_t memory_budget_bytes = 0;
  bool collect_diagnostics = false;
};

inline size_t dense_group_cap(const Options& options) {
  size_t cap = std::numeric_limits<size_t>::max();
  if (options.row_limit) cap = std::min(cap, options.row_limit);
  if (options.physical_group_rows) cap = std::min(cap, options.physical_group_rows);
  return cap;
}

struct MemberDecision {
  size_t relation_id = 0;
  size_t start = 0;
  size_t length = 0;
  size_t group_offset = 0;
  size_t inverse_offset = 0;
};

enum class GroupReason {
  Single = 0,
  Merged = 1,
  WeightShared = 2,
  RowLimitSplit = 3,
  KvSharedUnion = 4,
  KvDirectSingle = 5,
  KvFallbackSmall = 6,
  KvFallbackBudget = 7,
  KvFallbackLowOverlap = 8,
  KvFallbackNonAssociative = 9,
  KvFallbackNonDeterministic = 10,
  KvTiledUnion = 11,
  KvDirectForced = 12
};

inline const char* group_reason_name(GroupReason r) {
  switch (r) {
    case GroupReason::Single: return "single";
    case GroupReason::Merged: return "merged";
    case GroupReason::WeightShared: return "weight_shared";
    case GroupReason::RowLimitSplit: return "row_limit_split";
    case GroupReason::KvSharedUnion: return "kv_shared_union";
    case GroupReason::KvDirectSingle: return "kv_direct_single";
    case GroupReason::KvFallbackSmall: return "kv_fallback_small";
    case GroupReason::KvFallbackBudget: return "kv_fallback_budget";
    case GroupReason::KvFallbackLowOverlap: return "kv_fallback_low_overlap";
    case GroupReason::KvFallbackNonAssociative: return "kv_fallback_non_associative";
    case GroupReason::KvFallbackNonDeterministic: return "kv_fallback_non_deterministic";
    case GroupReason::KvTiledUnion: return "kv_tiled_union";
    case GroupReason::KvDirectForced: return "kv_direct_forced";
  }
  return "unknown";
}

struct GroupDecision {
  ExecutionKey key;
  std::vector<MemberDecision> members;
  size_t rows = 0;
  size_t read_rows = 0;
  bool kv_shared = false;
  std::vector<int32_t> kv_rows;
  std::vector<size_t> inverse;
  GroupReason reason = GroupReason::Single;
};

struct WeightResource {
  WeightKey key;
  std::vector<size_t> relation_ids;
};

struct DecisionStats {
  size_t relations = 0;
  size_t groups = 0;
  size_t dense_relations = 0;
  size_t dense_groups = 0;
  size_t kv_relations = 0;
  size_t kv_shared_groups = 0;
  size_t kv_direct_groups = 0;
  size_t kv_tiled_groups = 0;
  size_t kv_direct_rows = 0;
  size_t kv_shared_rows = 0;
  size_t kv_output_rows = 0;
  size_t weight_views = 0;
  size_t weight_storages = 0;
  size_t weight_reuses = 0;
  size_t workers = 0;
  size_t tasks = 0;
  int64_t classify_ns = 0;
  int64_t group_ns = 0;
  size_t merged_groups = 0;
  size_t fallback_small = 0;
  size_t fallback_budget = 0;
  size_t fallback_low_overlap = 0;
  size_t fallback_non_associative = 0;
  size_t fallback_non_deterministic = 0;
  size_t load_imbalance = 0;
  size_t resource_total_metadata_bytes = 0;
  size_t resource_max_group_rows = 0;
  size_t resource_budget_bytes = 0;
  bool resource_within_budget = true;
  size_t mapping_forward_rows = 0;
  size_t mapping_adjoint_rows = 0;
  size_t mapping_inverse_entries = 0;
  bool mapping_verified = false;
  const char* strategy_reason = "serial";
  const char* kv_strategy_reason = "kv_auto";
  const char* reducer_lowering = "unspecified";
  double estimated_work_units = 0.0;
  double cost_serial_ns = 0.0;
  double cost_parallel_ns = 0.0;
  bool collect_diagnostics = false;
  int64_t plan_ns = 0;
};

struct PassDiagnostic {
  std::string name;
  int64_t ns = 0;
  size_t relations_in = 0;
  size_t relations_out = 0;
  size_t classes = 0;
  size_t groups = 0;
  size_t members = 0;
  size_t rows = 0;
  size_t storages = 0;
  size_t tasks = 0;
  size_t workers = 0;
  size_t load_imbalance = 0;
  size_t merged_groups = 0;
  size_t dense_relations = 0;
  size_t kv_relations = 0;
  size_t kv_shared_groups = 0;
  size_t kv_direct_groups = 0;
  size_t kv_tiled_groups = 0;
  size_t fallback_small = 0;
  size_t fallback_budget = 0;
  size_t fallback_low_overlap = 0;
  size_t fallback_non_associative = 0;
  size_t fallback_non_deterministic = 0;
  size_t weight_reuses = 0;
  bool verified = false;
};

struct GroupDiagnostic {
  size_t index = 0;
  Kind kind = Kind::Dense;
  int op = 0;
  int expert = -1;
  size_t rows = 0;
  size_t read_rows = 0;
  size_t members = 0;
  GroupReason reason = GroupReason::Single;
};

struct DecisionDiagnostics {
  std::string mode;
  DecisionStats stats;
  std::vector<PassDiagnostic> passes;
  std::vector<GroupDiagnostic> groups;
  size_t groups_omitted = 0;
  std::vector<std::string> findings;

  std::string to_json() const {
    std::ostringstream os;
    os << "{\n  \"mode\":\"" << mode << "\",\n  \"stats\":{";
    os << "\"relations\":" << stats.relations
       << ",\"groups\":" << stats.groups
       << ",\"dense_relations\":" << stats.dense_relations
       << ",\"dense_groups\":" << stats.dense_groups
       << ",\"kv_relations\":" << stats.kv_relations
       << ",\"kv_shared_groups\":" << stats.kv_shared_groups
       << ",\"kv_direct_groups\":" << stats.kv_direct_groups
       << ",\"kv_tiled_groups\":" << stats.kv_tiled_groups
       << ",\"kv_strategy_reason\":\"" << stats.kv_strategy_reason << "\""
       << ",\"kv_direct_rows\":" << stats.kv_direct_rows
       << ",\"kv_shared_rows\":" << stats.kv_shared_rows
       << ",\"kv_output_rows\":" << stats.kv_output_rows
       << ",\"weight_views\":" << stats.weight_views
       << ",\"weight_storages\":" << stats.weight_storages
       << ",\"weight_reuses\":" << stats.weight_reuses
       << ",\"merged_groups\":" << stats.merged_groups
       << ",\"fallback_small\":" << stats.fallback_small
       << ",\"fallback_budget\":" << stats.fallback_budget
       << ",\"fallback_low_overlap\":" << stats.fallback_low_overlap
       << ",\"fallback_non_associative\":" << stats.fallback_non_associative
       << ",\"fallback_non_deterministic\":" << stats.fallback_non_deterministic
       << ",\"workers\":" << stats.workers
       << ",\"tasks\":" << stats.tasks
       << ",\"load_imbalance\":" << stats.load_imbalance
       << ",\"classify_ns\":" << stats.classify_ns
       << ",\"group_ns\":" << stats.group_ns
       << ",\"strategy_reason\":\"" << stats.strategy_reason << "\""
       << ",\"reducer_lowering\":\"" << stats.reducer_lowering << "\""
       << ",\"estimated_work_units\":" << stats.estimated_work_units
       << ",\"cost_serial_ns\":" << stats.cost_serial_ns
       << ",\"cost_parallel_ns\":" << stats.cost_parallel_ns
       << ",\"collect_diagnostics\":" << (stats.collect_diagnostics ? 1 : 0)
       << ",\"plan_ns\":" << stats.plan_ns << "},\n  \"passes\":[\n";
    for (size_t i = 0; i < passes.size(); ++i) {
      const auto& p = passes[i];
      if (i) os << ",\n";
      os << "    {\"name\":\"" << p.name << "\",\"ns\":" << p.ns
         << ",\"relations_in\":" << p.relations_in
         << ",\"relations_out\":" << p.relations_out
         << ",\"classes\":" << p.classes << ",\"groups\":" << p.groups
         << ",\"members\":" << p.members << ",\"rows\":" << p.rows
         << ",\"storages\":" << p.storages << ",\"tasks\":" << p.tasks
         << ",\"workers\":" << p.workers
         << ",\"load_imbalance\":" << p.load_imbalance
         << ",\"merged_groups\":" << p.merged_groups
         << ",\"dense_relations\":" << p.dense_relations
         << ",\"kv_relations\":" << p.kv_relations
         << ",\"kv_shared_groups\":" << p.kv_shared_groups
         << ",\"kv_direct_groups\":" << p.kv_direct_groups
         << ",\"kv_tiled_groups\":" << p.kv_tiled_groups
         << ",\"fallback_small\":" << p.fallback_small
         << ",\"fallback_budget\":" << p.fallback_budget
         << ",\"fallback_low_overlap\":" << p.fallback_low_overlap
         << ",\"fallback_non_associative\":" << p.fallback_non_associative
         << ",\"fallback_non_deterministic\":" << p.fallback_non_deterministic
         << ",\"weight_reuses\":" << p.weight_reuses
         << ",\"verified\":" << (p.verified ? "true" : "false") << "}";
    }
    os << "\n  ],\n  \"groups\":[\n";
    for (size_t i = 0; i < groups.size(); ++i) {
      const auto& g = groups[i];
      if (i) os << ",\n";
      os << "    {\"index\":" << g.index
         << ",\"kind\":\"" << (g.kind == Kind::Dense ? "dense" : "kv")
         << "\",\"op\":" << g.op << ",\"expert\":" << g.expert
         << ",\"rows\":" << g.rows << ",\"read_rows\":" << g.read_rows
         << ",\"members\":" << g.members
         << ",\"reason\":\"" << group_reason_name(g.reason) << "\"}";
    }
    os << "\n  ],\n  \"groups_omitted\":" << groups_omitted << ",\n";
    os << "  \"resources\":{\"total_metadata_bytes\":" << stats.resource_total_metadata_bytes
       << ",\"max_group_rows\":" << stats.resource_max_group_rows
       << ",\"budget_bytes\":" << stats.resource_budget_bytes
       << ",\"within_budget\":" << (stats.resource_within_budget ? "true" : "false") << "},\n";
    os << "  \"mapping\":{\"forward_rows\":" << stats.mapping_forward_rows
       << ",\"adjoint_rows\":" << stats.mapping_adjoint_rows
       << ",\"inverse_entries\":" << stats.mapping_inverse_entries
       << ",\"verified\":" << (stats.mapping_verified ? "true" : "false") << "},\n";
    os << "  \"schedule\":{\"workers\":" << stats.workers << ",\"tasks\":" << stats.tasks
       << ",\"load_imbalance\":" << stats.load_imbalance << ",\"strategy_reason\":\""
       << stats.strategy_reason << "\"},\n";
    os << "  \"findings\":[";
    for (size_t i = 0; i < findings.size(); ++i) {
      if (i) os << ",";
      os << "\"" << findings[i] << "\"";
    }
    os << "]\n}\n";
    return os.str();
  }
};

enum class ReducerKind {
  Additive = 0,
  Extremum = 1,
  Product = 2,
  StableWeighted = 3,
  General = 4
};

struct ReducerContract {
  ReducerKind kind = ReducerKind::General;
  bool associative = false;
  bool commutative = false;
  bool deterministic = true;
  double identity = 0.0;
  const char* combine = "custom";
  const char* finalize = "identity";
  const char* lowering = "explicit_ordered_reduce";
};

struct ResourcePlan {
  size_t group_bytes = 0;
  size_t member_bytes = 0;
  size_t kv_rows_bytes = 0;
  size_t kv_inverse_bytes = 0;
  size_t weight_resource_bytes = 0;
  size_t relation_index_bytes = 0;
  size_t total_metadata_bytes = 0;
  size_t max_group_rows = 0;
  size_t buffer_slots = 1;
  size_t budget_bytes = 0;
  bool within_budget = true;
  const char* budget_reason = "not_collected";
};

struct MappingContract {
  size_t forward_rows = 0;
  size_t adjoint_rows = 0;
  size_t inverse_entries = 0;
  size_t shared_groups = 0;
  size_t direct_groups = 0;
  bool verified = false;
};

struct DecisionPlan {
  std::vector<GroupDecision> groups;
  std::vector<WeightResource> weights;
  std::vector<size_t> relation_first_group;
  std::vector<size_t> relation_last_group;
  DecisionStats stats;
  ResourcePlan resources;
  MappingContract mapping;
};

namespace detail {

inline int64_t clock_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline size_t relation_rows(const Relation& r) {
  return r.kind == Kind::Dense ? static_cast<size_t>(r.rows) : r.indices.size();
}

inline void validate_relation(const Relation& r) {
  if (r.kind == Kind::Dense) {
    if (r.rows <= 0) throw std::invalid_argument("dense relation rows must be positive");
    if (r.weight.K <= 0 || r.weight.N <= 0)
      throw std::invalid_argument("dense relation shape must be positive");
    if (!r.indices.empty()) throw std::invalid_argument("dense relation has kv indices");
  } else {
    if (r.rows < 0 || (r.rows > 0 && static_cast<size_t>(r.rows) != r.indices.size()))
      throw std::invalid_argument("kv relation rows mismatch");
    if (r.indices.empty()) throw std::invalid_argument("kv relation has no indices");
    if (r.kv.rows <= 0) throw std::invalid_argument("kv length must be positive");
    if (r.kv.row_bytes < 0) throw std::invalid_argument("negative kv row bytes");
    int32_t prev = -1;
    for (int32_t v : r.indices) {
      if (v < 0 || v >= r.kv.rows) throw std::invalid_argument("kv index out of range");
      if (v <= prev) throw std::invalid_argument("kv indices must be strictly increasing");
      prev = v;
    }
  }
}

inline void hash_mix(size_t& seed, size_t v) {
  seed ^= v + size_t{0x9e3779b97f4a7c15ULL} + (seed << 6) + (seed >> 2);
}

struct WeightKeyHash {
  size_t operator()(const WeightKey& w) const {
    size_t h = static_cast<size_t>(w.storage) * size_t{0x9e3779b97f4a7c15ULL};
    h ^= static_cast<size_t>(w.offset) * size_t{0xbf58476d1ce4e5b9ULL};
    h ^= static_cast<size_t>(w.K) * size_t{0x94d049bb133111ebULL};
    h ^= static_cast<size_t>(w.N);
    h ^= static_cast<size_t>(w.dtype) * size_t{31} + static_cast<size_t>(w.layout);
    return h;
  }
};

struct KVKeyHash {
  size_t operator()(const KVKey& k) const {
    size_t h = 0;
    hash_mix(h, static_cast<size_t>(k.storage));
    hash_mix(h, static_cast<size_t>(k.rows));
    hash_mix(h, static_cast<size_t>(k.width));
    hash_mix(h, static_cast<size_t>(k.row_bytes));
    hash_mix(h, static_cast<size_t>(k.dtype));
    hash_mix(h, static_cast<size_t>(k.stride));
    hash_mix(h, static_cast<size_t>(k.reducer));
    hash_mix(h, static_cast<size_t>(k.associative));
    hash_mix(h, static_cast<size_t>(k.commutative));
    hash_mix(h, static_cast<size_t>(k.deterministic));
    hash_mix(h, static_cast<size_t>(k.snapshot_id));
    hash_mix(h, static_cast<size_t>(k.snapshot_version));
    return h;
  }
};

struct ExecutionKeyHash {
  size_t operator()(const ExecutionKey& e) const {
    size_t h = 0;
    hash_mix(h, static_cast<size_t>(e.kind));
    hash_mix(h, static_cast<size_t>(e.stage));
    hash_mix(h, static_cast<size_t>(e.op));
    if (e.kind == Kind::Dense) {
      hash_mix(h, WeightKeyHash{}(e.weight));
    } else {
      hash_mix(h, KVKeyHash{}(e.kv));
    }
    return h;
  }
};

struct IdIndex {
  bool dense = false;
  size_t base = 0;
  std::vector<size_t> dense_values;
  std::unordered_map<size_t, size_t> sparse;

  void build(const std::vector<Relation>& rels) {
    dense_values.clear();
    sparse.clear();
    const size_t n = rels.size();
    if (!n) {
      dense = true;
      base = 0;
      return;
    }
    size_t mn = rels[0].id, mx = rels[0].id;
    for (const auto& r : rels) {
      mn = std::min(mn, r.id);
      mx = std::max(mx, r.id);
    }
    if (mx >= mn && mx - mn + 1 == n) {
      dense = true;
      base = mn;
      dense_values.assign(n, std::numeric_limits<size_t>::max());
      for (size_t i = 0; i < n; ++i) {
        const size_t off = rels[i].id - base;
        if (dense_values[off] != std::numeric_limits<size_t>::max())
          throw std::invalid_argument("duplicate relation id");
        dense_values[off] = i;
      }
    } else {
      dense = false;
      sparse.reserve(n * 2);
      for (size_t i = 0; i < n; ++i)
        if (!sparse.emplace(rels[i].id, i).second)
          throw std::invalid_argument("duplicate relation id");
    }
  }

  bool find(size_t id, size_t& out) const {
    if (dense) {
      if (id < base || id - base >= dense_values.size()) return false;
      const size_t v = dense_values[id - base];
      if (v == std::numeric_limits<size_t>::max()) return false;
      out = v;
      return true;
    }
    auto it = sparse.find(id);
    if (it == sparse.end()) return false;
    out = it->second;
    return true;
  }
};

inline bool has_dependencies(const std::vector<Relation>& rels) {
  for (const auto& r : rels)
    if (!r.deps.empty()) return true;
  return false;
}

inline std::vector<int64_t> stages(const std::vector<Relation>& rels,
                                   const IdIndex& id_index) {
  const size_t n = rels.size();
  std::vector<int64_t> stage(n, 0);
  if (!has_dependencies(rels)) return stage;
  std::vector<size_t> indegree(n, 0);
  std::vector<std::vector<size_t>> next(n);
  std::vector<size_t> deps;
  for (size_t i = 0; i < n; ++i) {
    if (rels[i].deps.empty()) continue;
    deps.clear();
    deps.reserve(rels[i].deps.size());
    for (size_t dep_id : rels[i].deps) {
      size_t d = 0;
      if (!id_index.find(dep_id, d))
        throw std::invalid_argument("unknown relation dependency");
      if (d == i) throw std::invalid_argument("self relation dependency");
      deps.push_back(d);
    }
    std::sort(deps.begin(), deps.end());
    deps.erase(std::unique(deps.begin(), deps.end()), deps.end());
    for (size_t d : deps) {
      next[d].push_back(i);
      ++indegree[i];
    }
  }
  std::vector<size_t> queue;
  queue.reserve(n);
  for (size_t i = 0; i < n; ++i)
    if (!indegree[i]) queue.push_back(i);
  size_t head = 0;
  while (head < queue.size()) {
    size_t u = queue[head++];
    for (size_t v : next[u]) {
      stage[v] = std::max(stage[v], stage[u] + 1);
      if (--indegree[v] == 0) queue.push_back(v);
    }
  }
  if (queue.size() != n) throw std::invalid_argument("cyclic relation dependency");
  return stage;
}

inline std::vector<int32_t> merge_union(const std::vector<int32_t>& a,
                                        const std::vector<int32_t>& b) {
  std::vector<int32_t> out;
  out.reserve(a.size() + b.size());
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
  return out;
}

inline size_t estimate_shared_bytes(const std::vector<int32_t>& union_rows,
                                    size_t total_rows, size_t max_relation_rows,
                                    const KVKey& key) {
  const size_t row_bytes = static_cast<size_t>(std::max<int64_t>(0, key.row_bytes));
  return (union_rows.size() + max_relation_rows) * row_bytes +
         total_rows * sizeof(size_t);
}

inline double estimate_dense_work(const std::vector<Relation>& relations,
                                  const Options& options) {
  const size_t n = relations.size();
  if (!n) return 0.0;
  const size_t take = std::min(n, std::max<size_t>(options.cost_model.sample_relations, 1));
  double sum = 0.0;
  for (size_t i = 0; i < take; ++i) {
    const size_t idx = take > 1 ? (i * (n - 1)) / (take - 1) : 0;
    const auto& r = relations[idx];
    double cost = 1.0;
    if (options.row_limit) {
      const double rows = static_cast<double>(relation_rows(r));
      cost += rows / static_cast<double>(options.row_limit);
    }
    sum += cost;
  }
  return (sum / static_cast<double>(take)) * static_cast<double>(n);
}

struct StrategyChoice {
  bool parallel = false;
  const char* reason = "single_worker";
  double work_units = 0.0;
  double serial_ns = 0.0;
  double parallel_ns = 0.0;
};

inline StrategyChoice choose_dense_strategy(const std::vector<Relation>& relations,
                                            const Options& options) {
  StrategyChoice choice;
  if (relations.empty()) {
    choice.reason = "empty";
    return choice;
  }
  if (options.workers <= 1) {
    choice.reason = "single_worker";
    return choice;
  }
  if (options.strategy == Strategy::Serial) {
    choice.reason = "forced_serial";
    return choice;
  }
  if (options.strategy == Strategy::Parallel) {
    choice.parallel = true;
    choice.reason = "forced_parallel";
    return choice;
  }
  choice.work_units = estimate_dense_work(relations, options);
  choice.serial_ns = choice.work_units * options.cost_model.serial_ns_per_relation;
  choice.parallel_ns = options.cost_model.parallel_fixed_ns +
                       choice.serial_ns *
                           (1.0 / static_cast<double>(options.workers) +
                            options.cost_model.parallel_serial_fraction);
  if (!options.pool) choice.parallel_ns += options.cost_model.parallel_fixed_ns;
  choice.parallel =
      choice.parallel_ns <= choice.serial_ns * options.cost_model.parallel_gain_margin;
  choice.reason = choice.parallel ? "auto_parallel_cost" : "auto_serial_cost";
  return choice;
}

inline bool kv_parallel_allowed(const Options& options, size_t work) {
  return options.workers > 1 && options.pool && work >= 2048;
}

inline void count_kv_fallback(DecisionStats& stats, GroupReason reason) {
  switch (reason) {
    case GroupReason::KvFallbackSmall: ++stats.fallback_small; break;
    case GroupReason::KvFallbackBudget: ++stats.fallback_budget; break;
    case GroupReason::KvFallbackLowOverlap: ++stats.fallback_low_overlap; break;
    case GroupReason::KvFallbackNonAssociative: ++stats.fallback_non_associative; break;
    case GroupReason::KvFallbackNonDeterministic: ++stats.fallback_non_deterministic; break;
    default: break;
  }
}

inline GroupDecision build_shared_kv_group(const ExecutionKey& key,
                                           const std::vector<Relation>& relations,
                                           const std::vector<size_t>& rel_ids,
                                           const std::vector<int32_t>& union_rows,
                                           GroupReason reason, const Options& options) {
  GroupDecision g;
  g.key = key;
  if (options.collect_diagnostics) g.reason = reason;
  g.kv_shared = true;
  g.kv_rows = union_rows;
  size_t total_rows = 0;
  std::vector<size_t> offsets(rel_ids.size() + 1, 0);
  for (size_t i = 0; i < rel_ids.size(); ++i) {
    offsets[i + 1] = offsets[i] + relation_rows(relations[rel_ids[i]]);
  }
  total_rows = offsets.back();
  g.rows = total_rows;
  g.read_rows = union_rows.size();
  g.inverse.resize(total_rows);
  g.members.resize(rel_ids.size());
  auto fill = [&](size_t i) {
    const auto& r = relations[rel_ids[i]];
    const size_t len = relation_rows(r);
    const size_t off = offsets[i];
    MemberDecision m;
    m.relation_id = r.id;
    m.start = 0;
    m.length = len;
    m.group_offset = off;
    m.inverse_offset = off;
    if (len == g.kv_rows.size()) {
      for (size_t j = 0; j < len; ++j) g.inverse[off + j] = j;
    } else {
      for (size_t j = 0; j < len; ++j) {
        auto it = std::lower_bound(g.kv_rows.begin(), g.kv_rows.end(), r.indices[j]);
        if (it == g.kv_rows.end() || *it != r.indices[j])
          throw std::logic_error("kv union missing relation index");
        g.inverse[off + j] = static_cast<size_t>(it - g.kv_rows.begin());
      }
    }
    g.members[i] = m;
  };
  if (kv_parallel_allowed(options, total_rows) && rel_ids.size() > 1) {
    const size_t tasks = std::min<size_t>(static_cast<size_t>(options.workers), rel_ids.size());
    options.pool->reset_usage();
    options.pool->run(tasks, [&](size_t t) {
      const size_t begin = t * rel_ids.size() / tasks;
      const size_t end = (t + 1) * rel_ids.size() / tasks;
      for (size_t i = begin; i < end; ++i) fill(i);
    });
  } else {
    for (size_t i = 0; i < rel_ids.size(); ++i) fill(i);
  }
  return g;
}

inline std::vector<GroupDecision> build_direct_kv_groups(const ExecutionKey& key,
                                                         const std::vector<Relation>& relations,
                                                         const std::vector<size_t>& rel_ids,
                                                         GroupReason reason,
                                                         const Options& options) {
  std::vector<GroupDecision> groups(rel_ids.size());
  size_t total_rows = 0;
  for (size_t idx : rel_ids) total_rows += relation_rows(relations[idx]);
  auto fill = [&](size_t i) {
    const auto& r = relations[rel_ids[i]];
    GroupDecision& g = groups[i];
    g.key = key;
    if (options.collect_diagnostics) g.reason = reason;
    g.kv_shared = false;
    g.kv_rows = r.indices;
    g.rows = detail::relation_rows(r);
    g.read_rows = g.rows;
    g.members.resize(1);
    g.members[0] = MemberDecision{r.id, 0, g.rows, 0, 0};
  };
  if (kv_parallel_allowed(options, total_rows) && rel_ids.size() > 1) {
    const size_t tasks = std::min<size_t>(static_cast<size_t>(options.workers), rel_ids.size());
    options.pool->reset_usage();
    options.pool->run(tasks, [&](size_t t) {
      const size_t begin = t * rel_ids.size() / tasks;
      const size_t end = (t + 1) * rel_ids.size() / tasks;
      for (size_t i = begin; i < end; ++i) fill(i);
    });
  } else {
    for (size_t i = 0; i < rel_ids.size(); ++i) fill(i);
  }
  return groups;
}

inline bool kv_ranges_ordered_disjoint(const std::vector<Relation>& relations,
                                       const std::vector<size_t>& rel_ids) {
  if (rel_ids.size() <= 1) return true;
  int32_t last = relations[rel_ids[0]].indices.back();
  for (size_t i = 1; i < rel_ids.size(); ++i) {
    const auto& r = relations[rel_ids[i]];
    if (r.indices.empty() || r.indices.front() <= last) return false;
    last = r.indices.back();
  }
  return true;
}

inline std::vector<int32_t> union_kv_relations_serial(
    const std::vector<Relation>& relations, const std::vector<size_t>& rel_ids,
    int64_t kv_rows = 0) {
  std::vector<int32_t> out;
  if (rel_ids.empty()) return out;
  size_t total = 0;
  for (size_t idx : rel_ids) total += relations[idx].indices.size();
  if (kv_ranges_ordered_disjoint(relations, rel_ids)) {
    out.reserve(total);
    for (size_t idx : rel_ids) {
      const auto& v = relations[idx].indices;
      out.insert(out.end(), v.begin(), v.end());
    }
    return out;
  }
  constexpr int64_t dense_limit = 1 << 20;
  if (kv_rows > 0 && kv_rows <= dense_limit &&
      total >= static_cast<size_t>(kv_rows) / 8) {
    std::vector<uint8_t> seen(static_cast<size_t>(kv_rows), 0);
    for (size_t idx : rel_ids)
      for (int32_t v : relations[idx].indices) seen[static_cast<size_t>(v)] = 1;
    out.reserve(total);
    for (int64_t i = 0; i < kv_rows; ++i)
      if (seen[static_cast<size_t>(i)]) out.push_back(static_cast<int32_t>(i));
    return out;
  }
  out = relations[rel_ids[0]].indices;
  for (size_t i = 1; i < rel_ids.size(); ++i)
    out = merge_union(out, relations[rel_ids[i]].indices);
  return out;
}

inline std::vector<int32_t> union_kv_relations(const std::vector<Relation>& relations,
                                               const std::vector<size_t>& rel_ids,
                                               const Options& options,
                                               int64_t kv_rows = 0) {
  size_t work = 0;
  for (size_t idx : rel_ids) work += relations[idx].indices.size();
  constexpr int64_t dense_limit = 1 << 20;
  if (kv_ranges_ordered_disjoint(relations, rel_ids) ||
      (kv_rows > 0 && kv_rows <= dense_limit &&
       work >= static_cast<size_t>(kv_rows) / 8) ||
      !kv_parallel_allowed(options, work) || rel_ids.size() < 2)
    return union_kv_relations_serial(relations, rel_ids, kv_rows);
  const size_t parts = std::min<size_t>(
      static_cast<size_t>(options.workers), rel_ids.size());
  std::vector<std::vector<int32_t>> local(parts);
  options.pool->reset_usage();
  options.pool->run(parts, [&](size_t p) {
    const size_t begin = p * rel_ids.size() / parts;
    const size_t end = (p + 1) * rel_ids.size() / parts;
    if (begin >= end) return;
    local[p] = relations[rel_ids[begin]].indices;
    for (size_t i = begin + 1; i < end; ++i)
      local[p] = merge_union(local[p], relations[rel_ids[i]].indices);
  });
  std::vector<int32_t> out = local[0];
  for (size_t p = 1; p < parts; ++p) out = merge_union(out, local[p]);
  return out;
}

inline std::vector<std::vector<size_t>> partition_kv_tiles(
    const std::vector<Relation>& relations, const std::vector<size_t>& rel_ids,
    const Options& options) {
  const size_t max_rel = options.kv_tile_relations ? options.kv_tile_relations : 32;
  std::vector<std::vector<size_t>> tiles;
  std::vector<size_t> cur;
  std::vector<int32_t> cur_union;
  auto flush = [&]() {
    if (!cur.empty()) {
      tiles.push_back(std::move(cur));
      cur.clear();
      cur_union.clear();
    }
  };
  for (size_t idx : rel_ids) {
    const auto& r = relations[idx];
    if (!cur.empty() && cur.size() >= max_rel) flush();
    if (!cur.empty() && options.kv_tile_rows > 0) {
      auto merged = merge_union(cur_union, r.indices);
      if (merged.size() > options.kv_tile_rows) {
        flush();
        cur_union = r.indices;
      } else {
        cur_union = std::move(merged);
      }
    } else if (cur.empty()) {
      cur_union = r.indices;
    } else if (options.kv_tile_rows > 0) {
      cur_union = merge_union(cur_union, r.indices);
    }
    cur.push_back(idx);
  }
  flush();
  return tiles;
}

struct TileBuildResult {
  std::vector<GroupDecision> groups;
  size_t tiled_groups = 0;
  size_t direct_groups = 0;
  size_t direct_rows = 0;
  size_t total_read_rows = 0;
  size_t fallback_small = 0;
  size_t fallback_budget = 0;
  size_t fallback_low_overlap = 0;
  size_t fallback_non_associative = 0;
  size_t fallback_non_deterministic = 0;
};

inline TileBuildResult build_tiled_result(const ExecutionKey& key,
                                          const std::vector<Relation>& relations,
                                          const std::vector<size_t>& tile_ids,
                                          const Options& options) {
  TileBuildResult result;
  const auto union_rows = union_kv_relations_serial(relations, tile_ids, key.kv.rows);
  size_t total_rows = 0;
  size_t max_rel = 0;
  for (size_t idx : tile_ids) {
    const size_t rows = relation_rows(relations[idx]);
    total_rows += rows;
    max_rel = std::max(max_rel, rows);
  }
  result.total_read_rows = total_rows;
  GroupReason direct_reason = GroupReason::KvDirectSingle;
  bool shared = false;
  if (tile_ids.size() <= 1) {
    direct_reason = GroupReason::KvDirectSingle;
  } else if (!key.kv.associative) {
    direct_reason = GroupReason::KvFallbackNonAssociative;
  } else if (!key.kv.deterministic) {
    direct_reason = GroupReason::KvFallbackNonDeterministic;
  } else if (estimate_shared_bytes(union_rows, total_rows, max_rel, key.kv) >
             options.shared_budget) {
    direct_reason = GroupReason::KvFallbackBudget;
  } else if (total_rows == union_rows.size() ||
             static_cast<double>(total_rows - union_rows.size()) /
                     static_cast<double>(total_rows) < options.min_overlap) {
    direct_reason = GroupReason::KvFallbackLowOverlap;
  } else {
    shared = true;
  }
  Options serial_opt = options;
  serial_opt.pool = nullptr;
  if (shared) {
    result.groups.push_back(build_shared_kv_group(
        key, relations, tile_ids, union_rows, GroupReason::KvTiledUnion, serial_opt));
    result.tiled_groups = 1;
    result.total_read_rows = union_rows.size();
  } else {
    result.groups = build_direct_kv_groups(key, relations, tile_ids, direct_reason, serial_opt);
    result.direct_groups = result.groups.size();
    result.direct_rows = total_rows;
    result.total_read_rows = total_rows;
    switch (direct_reason) {
      case GroupReason::KvFallbackSmall: result.fallback_small = 1; break;
      case GroupReason::KvFallbackBudget: result.fallback_budget = 1; break;
      case GroupReason::KvFallbackLowOverlap: result.fallback_low_overlap = 1; break;
      case GroupReason::KvFallbackNonAssociative: result.fallback_non_associative = 1; break;
      case GroupReason::KvFallbackNonDeterministic: result.fallback_non_deterministic = 1; break;
      default: break;
    }
  }
  return result;
}

struct KVState {
  std::vector<size_t> relation_indexes;
  std::vector<int32_t> union_rows;
  size_t total_rows = 0;
  size_t max_relation_rows = 0;
};

inline ReducerContract make_reducer_contract(const KVKey& key) {
  ReducerContract c;
  c.associative = key.associative;
  c.commutative = key.commutative;
  c.deterministic = key.deterministic;
  if (key.reducer == ReduceOp::Sum) {
    c.kind = ReducerKind::Additive;
    c.identity = 0.0;
    c.combine = "add";
    c.finalize = "identity";
  } else {
    c.kind = ReducerKind::Extremum;
    c.identity = -std::numeric_limits<double>::infinity();
    c.combine = "max";
    c.finalize = "identity";
  }
  if (!key.associative) c.lowering = "explicit_ordered_reduce";
  else if (!key.deterministic) c.lowering = "balanced_tree_reduce";
  else if (c.kind == ReducerKind::Additive) c.lowering = "aclnn.reducesum.segment";
  else if (c.kind == ReducerKind::Extremum) c.lowering = "aclnn.amax";
  else c.lowering = "explicit_reduce";
  return c;
}

inline bool verify_mapping_contract(const std::vector<Relation>& relations,
                                    const DecisionPlan& plan,
                                    std::string* reason = nullptr) {
  auto fail = [&](const char* msg) {
    if (reason) *reason = msg;
    return false;
  };
  const size_t n = relations.size();
  std::unordered_map<size_t, size_t> id_index;
  id_index.reserve(n * 2 + 1);
  for (size_t i = 0; i < n; ++i) id_index.emplace(relations[i].id, i);
  std::vector<std::vector<std::pair<size_t, size_t>>> spans(n);
  std::vector<size_t> kv_seen(n, 0);
  for (const auto& g : plan.groups) {
    size_t offset = 0;
    if (g.key.kind == Kind::Dense) {
      for (const auto& m : g.members) {
        auto it = id_index.find(m.relation_id);
        if (it == id_index.end()) return fail("unknown dense member");
        const auto& r = relations[it->second];
        if (r.kind != Kind::Dense) return fail("dense group member kind");
        if (m.group_offset != offset) return fail("dense member offset");
        const size_t rows = relation_rows(r);
        if (m.start > rows || m.length > rows - m.start)
          return fail("dense member span");
        spans[it->second].push_back({m.start, m.length});
        offset += m.length;
      }
      if (offset != g.rows) return fail("dense group coverage");
    } else if (g.kv_shared) {
      if (g.kv_rows.empty() || g.inverse.size() != g.rows)
        return fail("shared kv mapping size");
      std::vector<uint8_t> used(g.kv_rows.size(), 0);
      for (const auto& m : g.members) {
        auto it = id_index.find(m.relation_id);
        if (it == id_index.end()) return fail("unknown kv member");
        const auto& r = relations[it->second];
        if (r.kind != Kind::SparseKV) return fail("kv member kind");
        if (m.start != 0 || m.length != relation_rows(r) || m.group_offset != offset ||
            m.inverse_offset != offset)
          return fail("kv member mapping");
        for (size_t j = 0; j < m.length; ++j) {
          const size_t pos = g.inverse[m.inverse_offset + j];
          if (pos >= g.kv_rows.size() || g.kv_rows[pos] != r.indices[j])
            return fail("kv inverse forward map");
          used[pos] = 1;
        }
        ++kv_seen[it->second];
        offset += m.length;
      }
      if (offset != g.rows) return fail("shared kv coverage");
      for (uint8_t u : used)
        if (!u) return fail("kv union row unused in adjoint");
    } else {
      if (g.members.size() != 1) return fail("direct kv members");
      const auto& m = g.members[0];
      auto it = id_index.find(m.relation_id);
      if (it == id_index.end()) return fail("unknown direct kv member");
      const auto& r = relations[it->second];
      if (r.kind != Kind::SparseKV) return fail("direct kv kind");
      if (m.start != 0 || m.length != relation_rows(r) || g.kv_rows != r.indices ||
          !g.inverse.empty())
        return fail("direct kv mapping");
      ++kv_seen[it->second];
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (relations[i].kind == Kind::Dense) {
      auto v = spans[i];
      std::sort(v.begin(), v.end());
      size_t pos = 0;
      for (const auto& sp : v) {
        if (sp.first != pos) return fail("dense relation coverage gap");
        pos += sp.second;
      }
      if (pos != relation_rows(relations[i]))
        return fail("dense relation coverage incomplete");
    } else if (kv_seen[i] != 1) {
      return fail("kv relation coverage mismatch");
    }
  }
  return true;
}

inline void finalize_resources(DecisionPlan& plan, const std::vector<Relation>& relations,
                               const Options& options) {
  MappingContract mc;
  size_t max_group_rows = 0;
  for (const auto& g : plan.groups) {
    mc.forward_rows += g.rows;
    mc.adjoint_rows += g.rows;
    mc.inverse_entries += g.inverse.size();
    max_group_rows = std::max(max_group_rows, g.rows);
    if (g.key.kind == Kind::SparseKV) {
      if (g.kv_shared) ++mc.shared_groups;
      else ++mc.direct_groups;
    }
  }
  if (options.collect_diagnostics)
    mc.verified = verify_mapping_contract(relations, plan, nullptr);
  plan.mapping = mc;
  bool has_kv = false;
  if (plan.stats.kv_relations > 0) {
    for (const auto& r : relations) {
      if (r.kind == Kind::SparseKV) {
        plan.stats.reducer_lowering = make_reducer_contract(r.kv).lowering;
        has_kv = true;
        break;
      }
    }
  }
  if (!has_kv) plan.stats.reducer_lowering = "none";

  ResourcePlan rp;
  if (options.collect_diagnostics || options.memory_budget_bytes > 0) {
    rp.group_bytes = plan.groups.size() * sizeof(GroupDecision);
    for (const auto& g : plan.groups) {
      rp.member_bytes += g.members.size() * sizeof(MemberDecision);
      rp.kv_rows_bytes += g.kv_rows.size() * sizeof(int32_t);
      rp.kv_inverse_bytes += g.inverse.size() * sizeof(size_t);
    }
    rp.weight_resource_bytes = plan.weights.size() * sizeof(WeightResource);
    for (const auto& w : plan.weights)
      rp.weight_resource_bytes += w.relation_ids.size() * sizeof(size_t);
    rp.relation_index_bytes =
        (plan.relation_first_group.size() + plan.relation_last_group.size()) * sizeof(size_t);
    rp.total_metadata_bytes = rp.group_bytes + rp.member_bytes + rp.kv_rows_bytes +
                              rp.kv_inverse_bytes + rp.weight_resource_bytes +
                              rp.relation_index_bytes;
    rp.max_group_rows = max_group_rows;
    rp.buffer_slots = 1;
    rp.budget_bytes = options.memory_budget_bytes;
    if (rp.budget_bytes > 0 && rp.total_metadata_bytes > rp.budget_bytes) {
      rp.within_budget = false;
      rp.budget_reason = "metadata_budget_exceeded";
      plan.resources = rp;
      plan.stats.resource_total_metadata_bytes = rp.total_metadata_bytes;
      plan.stats.resource_max_group_rows = rp.max_group_rows;
      plan.stats.resource_budget_bytes = rp.budget_bytes;
      plan.stats.resource_within_budget = false;
      throw std::runtime_error("decision metadata memory budget exceeded");
    }
    rp.within_budget = true;
    rp.budget_reason = rp.budget_bytes ? "within_budget" : "unlimited";
  } else {
    rp.budget_reason = "not_collected";
  }
  plan.resources = rp;
  plan.stats.resource_total_metadata_bytes = rp.total_metadata_bytes;
  plan.stats.resource_max_group_rows = rp.max_group_rows;
  plan.stats.resource_budget_bytes = rp.budget_bytes;
  plan.stats.resource_within_budget = rp.within_budget;
  plan.stats.mapping_forward_rows = mc.forward_rows;
  plan.stats.mapping_adjoint_rows = mc.adjoint_rows;
  plan.stats.mapping_inverse_entries = mc.inverse_entries;
  plan.stats.mapping_verified = mc.verified;
}

}  // namespace detail

namespace detail {

struct DenseClassKey {
  int64_t stage = 0;
  int op = 0;
  WeightKey weight;
  bool operator==(const DenseClassKey& o) const {
    return stage == o.stage && op == o.op && weight == o.weight;
  }
};

struct DenseClassKeyHash {
  size_t operator()(const DenseClassKey& k) const {
    size_t h = 0;
    hash_mix(h, static_cast<size_t>(k.stage));
    hash_mix(h, static_cast<size_t>(k.op));
    hash_mix(h, WeightKeyHash{}(k.weight));
    return h;
  }
};

struct KVClassKey {
  int64_t stage = 0;
  int op = 0;
  KVKey kv;
  bool operator==(const KVClassKey& o) const {
    return stage == o.stage && op == o.op && kv == o.kv;
  }
};

struct KVClassKeyHash {
  size_t operator()(const KVClassKey& k) const {
    size_t h = 0;
    hash_mix(h, static_cast<size_t>(k.stage));
    hash_mix(h, static_cast<size_t>(k.op));
    hash_mix(h, KVKeyHash{}(k.kv));
    return h;
  }
};

}  // namespace detail

inline DecisionPlan decide_dense_parallel(const std::vector<Relation>& relations,
                                           const Options& options,
                                           kge::moe::ThreadPool& pool) {
  const int64_t t0 = detail::clock_ns();
  DecisionPlan plan;
  const size_t n = relations.size();
  plan.stats.relations = n;
  plan.stats.dense_relations = n;
  plan.relation_first_group.assign(n, std::numeric_limits<size_t>::max());
  plan.relation_last_group.assign(n, 0);

  struct LocalClass {
    detail::DenseClassKey key;
    size_t count = 0;
    size_t total_rows = 0;
    size_t first_relation_id = 0;
  };
  struct ShardResult {
    size_t begin = 0, end = 0;
    size_t work_cost = 0;
    std::vector<LocalClass> classes;
    std::vector<uint32_t> local_class;
    std::vector<uint32_t> local_global;
    std::vector<size_t> local_member_start;
    std::vector<size_t> local_row_start;
    std::vector<size_t> weight_cursor;
  };
  const size_t shard_count = std::min<size_t>(
      static_cast<size_t>(std::max(1, options.workers)), std::max<size_t>(pool.size(), 1));
  const size_t workers = std::min(shard_count, n ? n : size_t{1});
  std::vector<ShardResult> shards(workers);
  pool.reset_usage();
  pool.run(workers, [&](size_t w) {
    auto& sh = shards[w];
    sh.begin = w * n / workers;
    sh.end = (w + 1) * n / workers;
    const size_t m = sh.end - sh.begin;
    sh.local_class.resize(m);
    sh.classes.reserve(std::min<size_t>(m, 32));
    std::unordered_map<detail::DenseClassKey, size_t, detail::DenseClassKeyHash> index;
    index.reserve(std::min<size_t>(m, 32) * 2 + 1);
    std::vector<int32_t> cache(64, -1);
    for (size_t k = 0; k < m; ++k) {
      const size_t i = sh.begin + k;
      const auto& r = relations[i];
      detail::validate_relation(r);
      if (options.collect_diagnostics)
        sh.work_cost += 1 + static_cast<size_t>(std::max<int64_t>(0, r.rows)) / 8;
      const size_t wh = detail::WeightKeyHash{}(r.weight);
      size_t dh = wh;
      detail::hash_mix(dh, static_cast<size_t>(r.op));
      int32_t& slot = cache[dh & 63];
      if (slot >= 0) {
        const size_t cand = static_cast<size_t>(slot);
        const auto& ck = sh.classes[cand].key;
        if (ck.op == r.op && ck.weight == r.weight) {
          ++sh.classes[cand].count;
          sh.classes[cand].total_rows += static_cast<size_t>(r.rows);
          sh.local_class[k] = static_cast<uint32_t>(cand);
          continue;
        }
      }
      detail::DenseClassKey key{0, r.op, r.weight};
      auto it = index.find(key);
      size_t ci = 0;
      if (it == index.end()) {
        ci = sh.classes.size();
        index.emplace(key, ci);
        LocalClass lc;
        lc.key = key;
        lc.count = 1;
        lc.total_rows = static_cast<size_t>(r.rows);
        lc.first_relation_id = r.id;
        sh.classes.push_back(lc);
      } else {
        ci = it->second;
        ++sh.classes[ci].count;
        sh.classes[ci].total_rows += static_cast<size_t>(r.rows);
      }
      slot = static_cast<int32_t>(ci);
      sh.local_class[k] = static_cast<uint32_t>(ci);
    }
  });
  if (workers > 1 && options.collect_diagnostics) {
    size_t min_cost = std::numeric_limits<size_t>::max();
    size_t max_cost = 0;
    for (const auto& sh : shards) {
      min_cost = std::min(min_cost, sh.work_cost);
      max_cost = std::max(max_cost, sh.work_cost);
    }
    plan.stats.load_imbalance = max_cost - min_cost;
  }

  struct DenseClass {
    detail::DenseClassKey key;
    size_t count = 0;
    size_t total_rows = 0;
    size_t first_relation_id = 0;
    size_t weight_index = 0;
    size_t group_index = 0;
  };
  std::unordered_map<detail::DenseClassKey, size_t, detail::DenseClassKeyHash> global_index;
  global_index.reserve(64);
  std::vector<DenseClass> dense_classes;
  dense_classes.reserve(16);
  std::vector<int32_t> global_cache(64, -1);
  for (auto& sh : shards) {
    sh.local_global.resize(sh.classes.size(), 0);
    for (size_t lc = 0; lc < sh.classes.size(); ++lc) {
      const auto& src = sh.classes[lc];
      const size_t wh = detail::WeightKeyHash{}(src.key.weight);
      size_t dh = wh;
      detail::hash_mix(dh, static_cast<size_t>(src.key.op));
      int32_t& slot = global_cache[dh & 63];
      size_t gi = std::numeric_limits<size_t>::max();
      if (slot >= 0) {
        const size_t cand = static_cast<size_t>(slot);
        const auto& ck = dense_classes[cand].key;
        if (ck.op == src.key.op && ck.weight == src.key.weight) gi = cand;
      }
      if (gi == std::numeric_limits<size_t>::max()) {
        auto it = global_index.find(src.key);
        if (it == global_index.end()) {
          gi = dense_classes.size();
          global_index.emplace(src.key, gi);
          DenseClass dc;
          dc.key = src.key;
          dc.count = src.count;
          dc.total_rows = src.total_rows;
          dc.first_relation_id = src.first_relation_id;
          dense_classes.push_back(dc);
        } else {
          gi = it->second;
          dense_classes[gi].count += src.count;
          dense_classes[gi].total_rows += src.total_rows;
        }
      } else {
        dense_classes[gi].count += src.count;
        dense_classes[gi].total_rows += src.total_rows;
      }
      slot = static_cast<int32_t>(gi);
      sh.local_global[lc] = static_cast<uint32_t>(gi);
    }
  }

  struct WeightEntry {
    WeightKey key;
    size_t count = 0;
  };
  std::unordered_map<WeightKey, size_t, detail::WeightKeyHash> weight_index;
  weight_index.reserve(16);
  std::vector<WeightEntry> weight_entries;
  weight_entries.reserve(8);
  std::unordered_set<uint64_t> storages;
  storages.reserve(16);
  for (auto& c : dense_classes) {
    auto it = weight_index.find(c.key.weight);
    if (it == weight_index.end()) {
      const size_t wi = weight_entries.size();
      weight_index.emplace(c.key.weight, wi);
      WeightEntry we;
      we.key = c.key.weight;
      we.count = c.count;
      weight_entries.push_back(we);
      c.weight_index = wi;
      storages.insert(c.key.weight.storage);
    } else {
      c.weight_index = it->second;
      weight_entries[it->second].count += c.count;
    }
  }

  const size_t class_count = dense_classes.size();
  std::vector<size_t> order(class_count);
  for (size_t i = 0; i < class_count; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const auto& ca = dense_classes[a].key;
    const auto& cb = dense_classes[b].key;
    if (ca.op != cb.op) return ca.op < cb.op;
    if (!(ca.weight == cb.weight)) return ca.weight < cb.weight;
    return dense_classes[a].first_relation_id < dense_classes[b].first_relation_id;
  });
  const int64_t classify_done = detail::clock_ns();

  std::vector<WeightResource> weights(weight_entries.size());
  for (size_t w = 0; w < weight_entries.size(); ++w) weights[w].key = weight_entries[w].key;
  const size_t dense_cap = dense_group_cap(options);
  size_t total_groups = 0;
  if (dense_cap == std::numeric_limits<size_t>::max()) {
    total_groups = class_count;
  } else {
    for (const auto& c : dense_classes)
      total_groups += (c.total_rows + dense_cap - 1) / dense_cap;
  }
  plan.groups.resize(total_groups);
  size_t group_cursor = 0;
  for (size_t ci : order) {
    auto& c = dense_classes[ci];
    c.group_index = group_cursor;
    const size_t groups = dense_cap == std::numeric_limits<size_t>::max()
                              ? size_t{1}
                              : (c.total_rows + dense_cap - 1) / dense_cap;
    const size_t reserve_members =
        dense_cap == std::numeric_limits<size_t>::max()
            ? c.count
            : std::min(c.count, dense_cap);
    for (size_t k = 0; k < groups; ++k) {
      auto& g = plan.groups[group_cursor++];
      g.key.kind = Kind::Dense;
      g.key.stage = 0;
      g.key.op = c.key.op;
      g.key.weight = c.key.weight;
      g.members.reserve(reserve_members);
    }
  }
  plan.stats.dense_groups = total_groups;

  if (dense_cap == std::numeric_limits<size_t>::max()) {
    for (size_t w = 0; w < weight_entries.size(); ++w)
      weights[w].relation_ids.resize(weight_entries[w].count);
    for (size_t ci : order) {
      auto& c = dense_classes[ci];
      auto& g = plan.groups[c.group_index];
      g.members.resize(c.count);
      g.rows = c.total_rows;
      g.read_rows = c.total_rows;
    }
    std::vector<size_t> class_member_cursor(class_count, 0);
    std::vector<size_t> class_row_cursor(class_count, 0);
    std::vector<size_t> weight_cursor_global(weights.size(), 0);
    for (auto& sh : shards) {
      const size_t lc_count = sh.classes.size();
      sh.local_member_start.resize(lc_count);
      sh.local_row_start.resize(lc_count);
      for (size_t lc = 0; lc < lc_count; ++lc) {
        const size_t gi = sh.local_global[lc];
        sh.local_member_start[lc] = class_member_cursor[gi];
        class_member_cursor[gi] += sh.classes[lc].count;
        sh.local_row_start[lc] = class_row_cursor[gi];
        class_row_cursor[gi] += sh.classes[lc].total_rows;
      }
      std::vector<size_t> wcount(weights.size(), 0);
      for (size_t lc = 0; lc < lc_count; ++lc) {
        const size_t wi = dense_classes[sh.local_global[lc]].weight_index;
        wcount[wi] += sh.classes[lc].count;
      }
      sh.weight_cursor.assign(weights.size(), 0);
      for (size_t wi = 0; wi < weights.size(); ++wi) {
        if (!wcount[wi]) continue;
        sh.weight_cursor[wi] = weight_cursor_global[wi];
        weight_cursor_global[wi] += wcount[wi];
      }
    }
    pool.reset_usage();
    pool.run(workers, [&](size_t w) {
      auto& sh = shards[w];
      auto member_cursor = sh.local_member_start;
      auto row_cursor = sh.local_row_start;
      auto wcur = sh.weight_cursor;
      for (size_t k = 0; k < sh.local_class.size(); ++k) {
        const size_t i = sh.begin + k;
        const size_t lc = sh.local_class[k];
        const size_t gi = sh.local_global[lc];
        const auto& r = relations[i];
        const size_t rows = detail::relation_rows(r);
        const size_t wi = dense_classes[gi].weight_index;
        weights[wi].relation_ids[wcur[wi]++] = r.id;
        const size_t group_index = dense_classes[gi].group_index;
        auto& g = plan.groups[group_index];
        const size_t mi = member_cursor[lc]++;
        g.members[mi] = MemberDecision{r.id, 0, rows, row_cursor[lc], 0};
        row_cursor[lc] += rows;
        plan.relation_first_group[i] = group_index;
        plan.relation_last_group[i] = group_index;
      }
    });
    plan.stats.tasks = workers * 2;
  } else {
    for (size_t w = 0; w < weight_entries.size(); ++w) {
      weights[w].relation_ids.reserve(weight_entries[w].count);
    }
    std::vector<size_t> class_offsets(class_count + 1, 0);
    for (size_t c = 0; c < class_count; ++c)
      class_offsets[c + 1] = class_offsets[c] + dense_classes[c].count;
    std::vector<size_t> class_relations(n);
    std::vector<size_t> class_cursor = class_offsets;
    for (const auto& sh : shards) {
      for (size_t k = 0; k < sh.local_class.size(); ++k) {
        const size_t i = sh.begin + k;
        const size_t gi = sh.local_global[sh.local_class[k]];
        class_relations[class_cursor[gi]++] = i;
        weights[dense_classes[gi].weight_index].relation_ids.push_back(relations[i].id);
      }
    }
    pool.reset_usage();
    pool.run(class_count, [&](size_t pos) {
      const size_t ci = order[pos];
      const auto& c = dense_classes[ci];
      const size_t begin = class_offsets[ci];
      const size_t stop = class_offsets[ci + 1];
      size_t gi = c.group_index;
      size_t rows_current = 0;
      for (size_t k = begin; k < stop; ++k) {
        const size_t idx = class_relations[k];
        const auto& r = relations[idx];
        size_t remaining = detail::relation_rows(r);
        size_t start = 0;
        while (remaining > 0) {
          if (rows_current == dense_cap) {
            ++gi;
            rows_current = 0;
          }
          auto& g = plan.groups[gi];
          const size_t take = std::min(remaining, dense_cap - rows_current);
          g.members.push_back(MemberDecision{r.id, start, take, rows_current, 0});
          g.rows += take;
          g.read_rows = g.rows;
          rows_current += take;
          if (plan.relation_first_group[idx] == std::numeric_limits<size_t>::max())
            plan.relation_first_group[idx] = gi;
          plan.relation_last_group[idx] = gi;
          remaining -= take;
          start += take;
        }
      }
    });
    plan.stats.tasks = workers + class_count;
  }

  plan.stats.groups = plan.groups.size();
  plan.stats.workers = pool.workers_used();
  plan.weights = std::move(weights);
  for (const auto& w : plan.weights)
    if (w.relation_ids.size() > 1)
      plan.stats.weight_reuses += w.relation_ids.size() - 1;
  plan.stats.weight_views = plan.weights.size();
  plan.stats.weight_storages = storages.size();
  plan.stats.collect_diagnostics = options.collect_diagnostics;
  if (options.collect_diagnostics) {
    for (auto& g : plan.groups) {
      if (g.members.size() > 1) {
        g.reason = GroupReason::Merged;
        ++plan.stats.merged_groups;
      } else {
        g.reason = GroupReason::Single;
      }
    }
  }
  const int64_t end_time = detail::clock_ns();
  plan.stats.classify_ns = classify_done - t0;
  plan.stats.group_ns = end_time - classify_done;
  plan.stats.plan_ns = end_time - t0;
  return plan;
}

inline DecisionPlan decide_dense_fast(const std::vector<Relation>& relations,
                                      const Options& options) {
  const int64_t t0 = detail::clock_ns();
  DecisionPlan plan;
  const size_t n = relations.size();
  plan.stats.relations = n;
  plan.stats.dense_relations = n;
  plan.relation_first_group.assign(n, std::numeric_limits<size_t>::max());
  plan.relation_last_group.assign(n, 0);
  struct DenseClass {
    detail::DenseClassKey key;
    size_t count = 0;
    size_t offset = 0;
    size_t first_relation_id = 0;
    size_t weight_index = 0;
    size_t total_rows = 0;
    size_t group_index = 0;
    size_t group_current = 0;
    size_t rows_current = 0;
    size_t original_index = 0;
  };
  struct WeightEntry {
    WeightKey key;
    size_t count = 0;
  };
  std::unordered_map<detail::DenseClassKey, size_t, detail::DenseClassKeyHash> dense_index;
  dense_index.reserve(std::min<size_t>(n, 32) * 2 + 1);
  std::vector<DenseClass> dense_classes;
  dense_classes.reserve(8);
  std::unordered_map<WeightKey, size_t, detail::WeightKeyHash> weight_index;
  weight_index.reserve(16);
  std::vector<WeightEntry> weight_entries;
  weight_entries.reserve(8);
  std::unordered_set<uint64_t> storages;
  storages.reserve(16);
  std::vector<uint32_t> rel_class(n, 0);
  std::vector<int32_t> dense_cache(64, -1);
  std::vector<int32_t> weight_cache(64, -1);
  for (size_t i = 0; i < n; ++i) {
    const auto& r = relations[i];
    detail::validate_relation(r);
    const size_t wh = detail::WeightKeyHash{}(r.weight);
    size_t dh = wh;
    detail::hash_mix(dh, static_cast<size_t>(r.op));
    int32_t& dslot = dense_cache[dh & 63];
    if (dslot >= 0) {
      const size_t ci = static_cast<size_t>(dslot);
      const auto& cached = dense_classes[ci].key;
      if (cached.op == r.op && cached.weight == r.weight) {
        ++dense_classes[ci].count;
        dense_classes[ci].total_rows += static_cast<size_t>(r.rows);
        ++weight_entries[dense_classes[ci].weight_index].count;
        rel_class[i] = static_cast<uint32_t>(ci);
        continue;
      }
    }
    detail::DenseClassKey key{0, r.op, r.weight};
    auto it = dense_index.find(key);
    size_t ci = 0;
    if (it == dense_index.end()) {
      int32_t& wslot = weight_cache[wh & 63];
      size_t wi = 0;
      if (wslot >= 0 && weight_entries[static_cast<size_t>(wslot)].key == r.weight) {
        wi = static_cast<size_t>(wslot);
      } else {
        auto wit = weight_index.find(r.weight);
        if (wit == weight_index.end()) {
          wi = weight_entries.size();
          weight_index.emplace(r.weight, wi);
          WeightEntry we;
          we.key = r.weight;
          we.count = 0;
          weight_entries.push_back(we);
          storages.insert(r.weight.storage);
        } else {
          wi = wit->second;
        }
        wslot = static_cast<int32_t>(wi);
      }
      ci = dense_classes.size();
      dense_index.emplace(key, ci);
      DenseClass dc;
      dc.key = key;
      dc.count = 1;
      dc.first_relation_id = r.id;
      dc.weight_index = wi;
      dc.total_rows = static_cast<size_t>(r.rows);
      dc.original_index = dense_classes.size();
      dense_classes.push_back(dc);
      ++weight_entries[wi].count;
    } else {
      ci = it->second;
      ++dense_classes[ci].count;
      dense_classes[ci].total_rows += static_cast<size_t>(r.rows);
      ++weight_entries[dense_classes[ci].weight_index].count;
    }
    dslot = static_cast<int32_t>(ci);
    rel_class[i] = static_cast<uint32_t>(ci);
  }
  const int64_t classify_done = detail::clock_ns();

  std::stable_sort(dense_classes.begin(), dense_classes.end(),
                   [](const DenseClass& a, const DenseClass& b) {
                     if (a.key.op != b.key.op) return a.key.op < b.key.op;
                     if (!(a.key.weight == b.key.weight)) return a.key.weight < b.key.weight;
                     return a.first_relation_id < b.first_relation_id;
                   });
  std::vector<uint32_t> old_to_new(dense_classes.size(), 0);
  for (size_t j = 0; j < dense_classes.size(); ++j)
    old_to_new[dense_classes[j].original_index] = static_cast<uint32_t>(j);
  std::vector<WeightResource> weights(weight_entries.size());
  for (size_t w = 0; w < weight_entries.size(); ++w) {
    weights[w].key = weight_entries[w].key;
    weights[w].relation_ids.reserve(weight_entries[w].count);
  }
  const size_t dense_cap = dense_group_cap(options);
  if (dense_cap == std::numeric_limits<size_t>::max()) {
    plan.groups.resize(dense_classes.size());
    for (size_t j = 0; j < dense_classes.size(); ++j) {
      auto& c = dense_classes[j];
      c.group_index = j;
      auto& g = plan.groups[j];
      g.key.kind = Kind::Dense;
      g.key.stage = 0;
      g.key.op = c.key.op;
      g.key.weight = c.key.weight;
      g.members.reserve(c.count);
    }
    plan.stats.dense_groups = dense_classes.size();
    for (size_t i = 0; i < n; ++i) {
      const size_t ci = old_to_new[rel_class[i]];
      const auto& r = relations[i];
      auto& c = dense_classes[ci];
      weights[c.weight_index].relation_ids.push_back(r.id);
      auto& g = plan.groups[c.group_index];
      const size_t rows = detail::relation_rows(r);
      g.members.push_back(MemberDecision{r.id, 0, rows, g.rows, 0});
      g.rows += rows;
      g.read_rows = g.rows;
      plan.relation_first_group[i] = c.group_index;
      plan.relation_last_group[i] = c.group_index;
    }
  } else {
    size_t total_groups = 0;
    for (const auto& c : dense_classes)
      total_groups += (c.total_rows + dense_cap - 1) / dense_cap;
    plan.groups.resize(total_groups);
    size_t group_cursor = 0;
    for (auto& c : dense_classes) {
      const size_t groups = (c.total_rows + dense_cap - 1) / dense_cap;
      c.group_index = group_cursor;
      c.group_current = group_cursor;
      c.rows_current = 0;
      const size_t reserve_members = std::min(c.count, dense_cap);
      for (size_t k = 0; k < groups; ++k) {
        auto& g = plan.groups[group_cursor++];
        g.key.kind = Kind::Dense;
        g.key.stage = 0;
        g.key.op = c.key.op;
        g.key.weight = c.key.weight;
        g.members.reserve(reserve_members);
      }
    }
    plan.stats.dense_groups = total_groups;
    for (size_t i = 0; i < n; ++i) {
      const size_t ci = old_to_new[rel_class[i]];
      const auto& r = relations[i];
      auto& c = dense_classes[ci];
      weights[c.weight_index].relation_ids.push_back(r.id);
      size_t remaining = detail::relation_rows(r);
      size_t start = 0;
      while (remaining > 0) {
        if (c.rows_current == dense_cap) {
          ++c.group_current;
          c.rows_current = 0;
        }
        auto& g = plan.groups[c.group_current];
        const size_t take = std::min(remaining, dense_cap - c.rows_current);
        g.members.push_back(MemberDecision{r.id, start, take, c.rows_current, 0});
        g.rows += take;
        g.read_rows = g.rows;
        c.rows_current += take;
        if (plan.relation_first_group[i] == std::numeric_limits<size_t>::max())
          plan.relation_first_group[i] = c.group_current;
        plan.relation_last_group[i] = c.group_current;
        remaining -= take;
        start += take;
      }
    }
  }
  plan.stats.groups = plan.groups.size();
  plan.weights = std::move(weights);
  for (const auto& w : plan.weights)
    if (w.relation_ids.size() > 1)
      plan.stats.weight_reuses += w.relation_ids.size() - 1;
  plan.stats.weight_views = plan.weights.size();
  plan.stats.weight_storages = storages.size();
  plan.stats.collect_diagnostics = options.collect_diagnostics;
  if (options.collect_diagnostics) {
    for (auto& g : plan.groups) {
      if (g.members.size() > 1) {
        g.reason = GroupReason::Merged;
        ++plan.stats.merged_groups;
      } else {
        g.reason = GroupReason::Single;
      }
    }
  }
  const int64_t end_time = detail::clock_ns();
  plan.stats.classify_ns = classify_done - t0;
  plan.stats.group_ns = end_time - classify_done;
  plan.stats.plan_ns = end_time - t0;
  return plan;
}

inline DecisionPlan decide(const std::vector<Relation>& relations, const Options& options) {
  const int64_t t0 = detail::clock_ns();
  const size_t n = relations.size();
  bool all_dense = true;
  bool any_deps = false;
  for (const auto& r : relations) {
    if (r.kind != Kind::Dense) all_dense = false;
    if (!r.deps.empty()) any_deps = true;
  }
  if (all_dense && !any_deps) {
    const auto choice = detail::choose_dense_strategy(relations, options);
    DecisionPlan out;
    if (choice.parallel) {
      if (options.pool) out = decide_dense_parallel(relations, options, *options.pool);
      else {
        kge::moe::ThreadPool local_pool(options.workers);
        out = decide_dense_parallel(relations, options, local_pool);
      }
    } else {
      out = decide_dense_fast(relations, options);
    }
    out.stats.strategy_reason = choice.reason;
    out.stats.estimated_work_units = choice.work_units;
    out.stats.cost_serial_ns = choice.serial_ns;
    out.stats.cost_parallel_ns = choice.parallel_ns;
    switch (options.kv_strategy) {
      case KvStrategy::SharedUnion: out.stats.kv_strategy_reason = "kv_shared_union"; break;
      case KvStrategy::TiledUnion: out.stats.kv_strategy_reason = "kv_tiled_union"; break;
      case KvStrategy::Direct: out.stats.kv_strategy_reason = "kv_direct"; break;
      default: out.stats.kv_strategy_reason = "kv_auto"; break;
    }
    detail::finalize_resources(out, relations, options);
    return out;
  }
  DecisionPlan plan;
  plan.stats.relations = n;
  switch (options.kv_strategy) {
    case KvStrategy::SharedUnion: plan.stats.kv_strategy_reason = "kv_shared_union"; break;
    case KvStrategy::TiledUnion: plan.stats.kv_strategy_reason = "kv_tiled_union"; break;
    case KvStrategy::Direct: plan.stats.kv_strategy_reason = "kv_direct"; break;
    default: plan.stats.kv_strategy_reason = "kv_auto"; break;
  }
  detail::IdIndex id_index;
  id_index.build(relations);
  const std::vector<int64_t> stage = detail::stages(relations, id_index);
  plan.relation_first_group.assign(n, std::numeric_limits<size_t>::max());
  plan.relation_last_group.assign(n, 0);

  struct DenseClass {
    detail::DenseClassKey key;
    std::vector<size_t> ids;
  };
  struct KVClass {
    detail::KVClassKey key;
    std::vector<size_t> ids;
  };
  std::unordered_map<detail::DenseClassKey, size_t, detail::DenseClassKeyHash> dense_index;
  dense_index.reserve(std::min<size_t>(n, 32) * 2 + 1);
  std::vector<DenseClass> dense_classes;
  dense_classes.reserve(8);
  std::unordered_map<detail::KVClassKey, size_t, detail::KVClassKeyHash> kv_index;
  kv_index.reserve(std::min<size_t>(n, 32) * 2 + 1);
  std::vector<KVClass> kv_classes;
  kv_classes.reserve(8);
  std::vector<WeightResource> weights;
  std::unordered_map<WeightKey, size_t, detail::WeightKeyHash> weight_index;
  weight_index.reserve(16);
  std::unordered_set<uint64_t> storages;
  storages.reserve(16);

  std::vector<int32_t> dense_cache(64, -1);
  std::vector<int32_t> weight_cache(64, -1);
  for (size_t i = 0; i < n; ++i) {
    const auto& r = relations[i];
    detail::validate_relation(r);
    if (r.kind == Kind::Dense) {
      ++plan.stats.dense_relations;
      const size_t wh = detail::WeightKeyHash{}(r.weight);
      detail::DenseClassKey key{stage[i], r.op, r.weight};
      size_t dh = wh;
      detail::hash_mix(dh, static_cast<size_t>(stage[i]));
      detail::hash_mix(dh, static_cast<size_t>(r.op));
      int32_t& dslot = dense_cache[dh & 63];
      size_t ci = 0;
      if (dslot >= 0 && dense_classes[static_cast<size_t>(dslot)].key == key) {
        ci = static_cast<size_t>(dslot);
        dense_classes[ci].ids.push_back(i);
      } else {
        auto it = dense_index.find(key);
        if (it == dense_index.end()) {
          ci = dense_classes.size();
          dense_index.emplace(key, ci);
          dense_classes.push_back(DenseClass{key, {i}});
        } else {
          ci = it->second;
          dense_classes[ci].ids.push_back(i);
        }
        dslot = static_cast<int32_t>(ci);
      }
      int32_t& wslot = weight_cache[wh & 63];
      if (wslot >= 0 && weights[static_cast<size_t>(wslot)].key == r.weight) {
        weights[static_cast<size_t>(wslot)].relation_ids.push_back(r.id);
      } else {
        size_t wi = 0;
        auto wit = weight_index.find(r.weight);
        if (wit == weight_index.end()) {
          wi = weights.size();
          weight_index.emplace(r.weight, wi);
          WeightResource wr;
          wr.key = r.weight;
          wr.relation_ids.push_back(r.id);
          weights.push_back(std::move(wr));
          storages.insert(r.weight.storage);
        } else {
          wi = wit->second;
          weights[wi].relation_ids.push_back(r.id);
        }
        wslot = static_cast<int32_t>(wi);
      }
    } else {
      ++plan.stats.kv_relations;
      plan.stats.kv_output_rows += detail::relation_rows(r);
      detail::KVClassKey key{stage[i], r.op, r.kv};
      auto it = kv_index.find(key);
      if (it == kv_index.end()) {
        const size_t ci = kv_classes.size();
        kv_index.emplace(key, ci);
        kv_classes.push_back(KVClass{key, {i}});
      } else {
        kv_classes[it->second].ids.push_back(i);
      }
    }
  }

  const int64_t classify_done = detail::clock_ns();
  const size_t dense_cap = dense_group_cap(options);
  plan.groups.reserve(dense_classes.size() + kv_classes.size());
  for (const auto& entry : dense_classes) {
    ExecutionKey key;
    key.kind = Kind::Dense;
    key.stage = entry.key.stage;
    key.op = entry.key.op;
    key.weight = entry.key.weight;
    if (dense_cap == std::numeric_limits<size_t>::max()) {
      plan.groups.push_back(GroupDecision{});
      auto& g = plan.groups.back();
      g.key = key;
      g.members.reserve(entry.ids.size());
      size_t offset = 0;
      for (size_t idx : entry.ids) {
        const auto& r = relations[idx];
        const size_t rows = detail::relation_rows(r);
        g.members.push_back(MemberDecision{r.id, 0, rows, offset, 0});
        offset += rows;
      }
      g.rows = offset;
      g.read_rows = offset;
      continue;
    }
    size_t current_group = std::numeric_limits<size_t>::max();
    size_t current_rows = 0;
    for (size_t idx : entry.ids) {
      const auto& r = relations[idx];
      size_t remaining = detail::relation_rows(r);
      size_t start = 0;
      while (remaining > 0) {
        if (current_group == std::numeric_limits<size_t>::max() || current_rows == dense_cap) {
          plan.groups.push_back(GroupDecision{});
          current_group = plan.groups.size() - 1;
          plan.groups.back().key = key;
          current_rows = 0;
        }
        auto& current = plan.groups[current_group];
        const size_t take = std::min(remaining, dense_cap - current_rows);
        MemberDecision m;
        m.relation_id = r.id;
        m.start = start;
        m.length = take;
        m.group_offset = current_rows;
        m.inverse_offset = 0;
        current.members.push_back(m);
        current.rows += take;
        current.read_rows = current.rows;
        current_rows += take;
        remaining -= take;
        start += take;
      }
    }
  }

  for (const auto& entry : kv_classes) {
    ExecutionKey key;
    key.kind = Kind::SparseKV;
    key.stage = entry.key.stage;
    key.op = entry.key.op;
    key.kv = entry.key.kv;
    const auto& ids = entry.ids;
    if (options.kv_strategy == KvStrategy::Direct) {
      auto groups = detail::build_direct_kv_groups(
          key, relations, ids, GroupReason::KvDirectForced, options);
      for (auto& g : groups) {
        ++plan.stats.kv_direct_groups;
        plan.stats.kv_direct_rows += g.rows;
        plan.groups.push_back(std::move(g));
      }
      continue;
    }
    if (options.kv_strategy == KvStrategy::SharedUnion) {
      const auto union_rows = detail::union_kv_relations(relations, ids, options, key.kv.rows);
      size_t total_rows = 0;
      size_t max_rel = 0;
      for (size_t idx : ids) {
        const size_t rows = detail::relation_rows(relations[idx]);
        total_rows += rows;
        max_rel = std::max(max_rel, rows);
      }
      GroupReason direct_reason = GroupReason::KvDirectSingle;
      bool shared = false;
      if (ids.size() <= 1) {
        direct_reason = GroupReason::KvDirectSingle;
      } else if (!key.kv.associative) {
        direct_reason = GroupReason::KvFallbackNonAssociative;
      } else if (!key.kv.deterministic) {
        direct_reason = GroupReason::KvFallbackNonDeterministic;
      } else if (detail::estimate_shared_bytes(union_rows, total_rows, max_rel, key.kv) >
                 options.shared_budget) {
        direct_reason = GroupReason::KvFallbackBudget;
      } else if (total_rows >= union_rows.size() &&
                 (total_rows == union_rows.size() ||
                  static_cast<double>(total_rows - union_rows.size()) /
                          static_cast<double>(total_rows) < options.min_overlap)) {
        direct_reason = GroupReason::KvFallbackLowOverlap;
      } else {
        shared = true;
      }
      if (shared) {
        auto g = detail::build_shared_kv_group(key, relations, ids, union_rows,
                                               GroupReason::KvSharedUnion, options);
        ++plan.stats.kv_shared_groups;
        plan.stats.kv_shared_rows += g.read_rows;
        plan.groups.push_back(std::move(g));
      } else {
        if (options.collect_diagnostics) detail::count_kv_fallback(plan.stats, direct_reason);
        auto groups = detail::build_direct_kv_groups(key, relations, ids, direct_reason, options);
        for (auto& g : groups) {
          ++plan.stats.kv_direct_groups;
          plan.stats.kv_direct_rows += g.rows;
          plan.groups.push_back(std::move(g));
        }
      }
      continue;
    }
    if (options.kv_strategy == KvStrategy::TiledUnion) {
      const auto tiles = detail::partition_kv_tiles(relations, ids, options);
      std::vector<detail::TileBuildResult> results(tiles.size());
      const bool parallel_tiles =
          options.workers > 1 && options.pool && tiles.size() > 1;
      if (parallel_tiles) {
        options.pool->reset_usage();
        options.pool->run(tiles.size(), [&](size_t ti) {
          results[ti] = detail::build_tiled_result(key, relations, tiles[ti], options);
        });
      } else {
        for (size_t ti = 0; ti < tiles.size(); ++ti)
          results[ti] = detail::build_tiled_result(key, relations, tiles[ti], options);
      }
      for (auto& r : results) {
        plan.stats.kv_tiled_groups += r.tiled_groups;
        plan.stats.kv_direct_groups += r.direct_groups;
        plan.stats.kv_direct_rows += r.direct_rows;
        if (options.collect_diagnostics) {
          plan.stats.fallback_small += r.fallback_small;
          plan.stats.fallback_budget += r.fallback_budget;
          plan.stats.fallback_low_overlap += r.fallback_low_overlap;
          plan.stats.fallback_non_associative += r.fallback_non_associative;
          plan.stats.fallback_non_deterministic += r.fallback_non_deterministic;
        }
        for (auto& g : r.groups) plan.groups.push_back(std::move(g));
      }
      continue;
    }
    std::vector<detail::KVState> buckets;
    constexpr int64_t dense_owner_limit = 1 << 20;
    const bool use_dense_owner = key.kv.rows > 0 && key.kv.rows <= dense_owner_limit;
    std::vector<int32_t> row_owner_vec;
    if (use_dense_owner) row_owner_vec.assign(static_cast<size_t>(key.kv.rows), -1);
    std::unordered_map<int32_t, size_t> row_owner_sparse;
    std::unordered_map<int32_t, std::vector<size_t>> row_extra;
    bool row_has_extra = false;
    std::vector<uint32_t> seen_bucket(ids.size(), 0);
    uint32_t bucket_stamp = 0;
    size_t total_index_rows = 0;
    for (size_t idx : ids) total_index_rows += relations[idx].indices.size();
    if (!use_dense_owner) row_owner_sparse.reserve(total_index_rows * 2 + 1);
    auto add_row_bucket = [&](int32_t row, size_t bucket) {
      if (use_dense_owner) {
        int32_t& owner = row_owner_vec[static_cast<size_t>(row)];
        if (owner < 0) {
          owner = static_cast<int32_t>(bucket);
          return;
        }
        if (owner == static_cast<int32_t>(bucket)) return;
        auto& extra = row_extra[row];
        if (extra.empty()) extra.push_back(static_cast<size_t>(owner));
        if (std::find(extra.begin(), extra.end(), bucket) == extra.end())
          extra.push_back(bucket);
        row_has_extra = true;
        return;
      }
      auto it = row_owner_sparse.find(row);
      if (it == row_owner_sparse.end()) {
        row_owner_sparse.emplace(row, bucket);
        return;
      }
      if (it->second == bucket) return;
      auto& extra = row_extra[row];
      if (extra.empty()) extra.push_back(it->second);
      if (std::find(extra.begin(), extra.end(), bucket) == extra.end())
        extra.push_back(bucket);
      row_has_extra = true;
    };
    for (size_t idx : ids) {
      const auto& r = relations[idx];
      const size_t rel_rows = detail::relation_rows(r);
      std::vector<size_t> candidates;
      ++bucket_stamp;
      auto add_candidate = [&](size_t b) {
        if (seen_bucket[b] == bucket_stamp) return;
        seen_bucket[b] = bucket_stamp;
        candidates.push_back(b);
      };
      for (int32_t row : r.indices) {
        if (use_dense_owner) {
          int32_t owner = row_owner_vec[static_cast<size_t>(row)];
          if (owner >= 0) add_candidate(static_cast<size_t>(owner));
        } else {
          auto it = row_owner_sparse.find(row);
          if (it != row_owner_sparse.end()) add_candidate(it->second);
        }
        if (row_has_extra) {
          auto extra = row_extra.find(row);
          if (extra != row_extra.end())
            for (size_t b : extra->second) add_candidate(b);
        }
      }
      size_t best = std::numeric_limits<size_t>::max();
      std::vector<int32_t> best_union;
      size_t best_saved = 0;
      bool best_unchanged = false;
      for (size_t b : candidates) {
        if (buckets[b].union_rows.size() == r.indices.size() &&
            buckets[b].union_rows == r.indices) {
          const size_t total = buckets[b].total_rows + rel_rows;
          const size_t max_rel = std::max(buckets[b].max_relation_rows, rel_rows);
          if (detail::estimate_shared_bytes(buckets[b].union_rows, total, max_rel, key.kv) <=
              options.shared_budget) {
            best = b;
            best_union.clear();
            best_saved = rel_rows;
            best_unchanged = true;
            break;
          }
        }
        auto merged = detail::merge_union(buckets[b].union_rows, r.indices);
        const size_t total = buckets[b].total_rows + rel_rows;
        const size_t max_rel = std::max(buckets[b].max_relation_rows, rel_rows);
        if (detail::estimate_shared_bytes(merged, total, max_rel, key.kv) >
            options.shared_budget)
          continue;
        if (merged.size() >= buckets[b].union_rows.size() + rel_rows) continue;
        const size_t added = merged.size() - buckets[b].union_rows.size();
        const size_t saved_rows = rel_rows - added;
        if (best == std::numeric_limits<size_t>::max() || saved_rows > best_saved ||
            (saved_rows == best_saved && merged.size() < best_union.size())) {
          best = b;
          best_union = std::move(merged);
          best_saved = saved_rows;
          best_unchanged = false;
        }
      }
      if (best == std::numeric_limits<size_t>::max()) {
        detail::KVState s;
        s.relation_indexes.push_back(idx);
        s.union_rows = r.indices;
        s.total_rows = rel_rows;
        s.max_relation_rows = rel_rows;
        buckets.push_back(std::move(s));
        const size_t b = buckets.size() - 1;
        for (int32_t row : r.indices) add_row_bucket(row, b);
      } else {
        auto& s = buckets[best];
        if (best_unchanged) {
          s.relation_indexes.push_back(idx);
          s.total_rows += rel_rows;
          s.max_relation_rows = std::max(s.max_relation_rows, rel_rows);
        } else {
          std::vector<int32_t> added_rows;
          std::set_difference(best_union.begin(), best_union.end(),
                              s.union_rows.begin(), s.union_rows.end(),
                              std::back_inserter(added_rows));
          s.relation_indexes.push_back(idx);
          s.union_rows = std::move(best_union);
          s.total_rows += rel_rows;
          s.max_relation_rows = std::max(s.max_relation_rows, rel_rows);
          for (int32_t row : added_rows) add_row_bucket(row, best);
        }
      }
    }

    for (auto& b : buckets) {
      std::sort(b.relation_indexes.begin(), b.relation_indexes.end());
      const size_t total_rows = b.total_rows;
      const size_t union_rows = b.union_rows.size();
      GroupReason direct_reason = GroupReason::KvDirectSingle;
      bool shared = false;
      if (b.relation_indexes.size() <= 1) {
        direct_reason = GroupReason::KvDirectSingle;
      } else if (!key.kv.associative) {
        direct_reason = GroupReason::KvFallbackNonAssociative;
      } else if (!key.kv.deterministic) {
        direct_reason = GroupReason::KvFallbackNonDeterministic;
      } else if (total_rows < options.min_kv_rows) {
        direct_reason = GroupReason::KvFallbackSmall;
      } else if (static_cast<double>(total_rows - union_rows) /
                     static_cast<double>(total_rows) < options.min_overlap) {
        direct_reason = GroupReason::KvFallbackLowOverlap;
      } else if (detail::estimate_shared_bytes(b.union_rows, total_rows,
                                               b.max_relation_rows, key.kv) >
                 options.shared_budget) {
        direct_reason = GroupReason::KvFallbackBudget;
      } else {
        shared = true;
      }
      if (shared) {
        auto g = detail::build_shared_kv_group(key, relations, b.relation_indexes,
                                               b.union_rows, GroupReason::KvSharedUnion, options);
        ++plan.stats.kv_shared_groups;
        plan.stats.kv_shared_rows += g.read_rows;
        plan.groups.push_back(std::move(g));
      } else {
        if (options.collect_diagnostics) {
          switch (direct_reason) {
            case GroupReason::KvFallbackSmall: ++plan.stats.fallback_small; break;
            case GroupReason::KvFallbackBudget: ++plan.stats.fallback_budget; break;
            case GroupReason::KvFallbackLowOverlap: ++plan.stats.fallback_low_overlap; break;
            case GroupReason::KvFallbackNonAssociative: ++plan.stats.fallback_non_associative; break;
            case GroupReason::KvFallbackNonDeterministic: ++plan.stats.fallback_non_deterministic; break;
            default: break;
          }
        }
        for (size_t idx : b.relation_indexes) {
          const auto& r = relations[idx];
          const size_t len = detail::relation_rows(r);
          GroupDecision g;
          g.key = key;
          if (options.collect_diagnostics) g.reason = direct_reason;
          g.kv_shared = false;
          g.kv_rows = r.indices;
          g.rows = len;
          g.read_rows = len;
          MemberDecision m;
          m.relation_id = r.id;
          m.start = 0;
          m.length = len;
          m.group_offset = 0;
          m.inverse_offset = 0;
          g.members.push_back(m);
          ++plan.stats.kv_direct_groups;
          plan.stats.kv_direct_rows += len;
          plan.groups.push_back(std::move(g));
        }
      }
    }
  }

  std::stable_sort(plan.groups.begin(), plan.groups.end(),
                   [](const GroupDecision& a, const GroupDecision& b) {
                     if (a.key.stage != b.key.stage) return a.key.stage < b.key.stage;
                     if (!(a.key == b.key)) {
                       if (a.key.kind != b.key.kind) return a.key.kind < b.key.kind;
                       if (a.key.op != b.key.op) return a.key.op < b.key.op;
                       if (a.key.kind == Kind::Dense) return a.key.weight < b.key.weight;
                       return a.key.kv < b.key.kv;
                     }
                     if (a.members.empty() || b.members.empty())
                       return a.members.size() < b.members.size();
                     return a.members.front().relation_id < b.members.front().relation_id;
                   });

  plan.stats.dense_groups = 0;
  plan.stats.groups = plan.groups.size();
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto& g = plan.groups[gi];
    if (g.key.kind == Kind::Dense) ++plan.stats.dense_groups;
    for (const auto& m : g.members) {
      size_t idx = 0;
      if (!id_index.find(m.relation_id, idx))
        throw std::logic_error("group references unknown relation");
      plan.relation_first_group[idx] = std::min(plan.relation_first_group[idx], gi);
      plan.relation_last_group[idx] = std::max(plan.relation_last_group[idx], gi);
    }
  }

  plan.weights = std::move(weights);
  for (const auto& w : plan.weights)
    if (w.relation_ids.size() > 1)
      plan.stats.weight_reuses += w.relation_ids.size() - 1;
  plan.stats.weight_views = plan.weights.size();
  plan.stats.weight_storages = storages.size();
  plan.stats.strategy_reason = "serial_general";
  plan.stats.collect_diagnostics = options.collect_diagnostics;
  if (options.collect_diagnostics) {
    for (auto& g : plan.groups) {
      if (g.key.kind == Kind::Dense) {
        if (g.members.size() > 1) {
          g.reason = GroupReason::Merged;
          ++plan.stats.merged_groups;
        } else {
          g.reason = GroupReason::Single;
        }
      }
    }
  }
  const int64_t end_time = detail::clock_ns();
  plan.stats.classify_ns = classify_done - t0;
  plan.stats.group_ns = end_time - classify_done;
  plan.stats.plan_ns = end_time - t0;
  detail::finalize_resources(plan, relations, options);
  return plan;
}

inline std::string explain_decision(const DecisionPlan& plan) {
  std::ostringstream os;
  const auto& s = plan.stats;
  os << "decision relations=" << s.relations << " groups=" << s.groups
     << " dense_groups=" << s.dense_groups << " workers=" << s.workers
     << " tasks=" << s.tasks << " load_imbalance=" << s.load_imbalance << "\n";
  os << "weights views=" << s.weight_views << " storages=" << s.weight_storages
     << " reuses=" << s.weight_reuses << " merged_groups=" << s.merged_groups
     << " kv_shared=" << s.kv_shared_groups << " kv_tiled=" << s.kv_tiled_groups
     << " kv_direct=" << s.kv_direct_groups << "\n";
  os << "fallbacks small=" << s.fallback_small << " budget=" << s.fallback_budget
     << " low_overlap=" << s.fallback_low_overlap
     << " non_associative=" << s.fallback_non_associative
     << " non_deterministic=" << s.fallback_non_deterministic << "\n";
  os << "strategy reason=" << s.strategy_reason
     << " estimated_work=" << s.estimated_work_units
     << " cost_serial_us=" << s.cost_serial_ns / 1000.0
     << " cost_parallel_us=" << s.cost_parallel_ns / 1000.0 << "\n";
  os << "timing classify_us=" << s.classify_ns / 1000.0
     << " group_us=" << s.group_ns / 1000.0 << " total_us=" << s.plan_ns / 1000.0 << "\n";
  const size_t limit = 64;
  for (size_t i = 0; i < plan.groups.size() && i < limit; ++i) {
    const auto& g = plan.groups[i];
    os << "group[" << i << "] kind=" << (g.key.kind == Kind::Dense ? "dense" : "kv")
       << " op=" << g.key.op;
    if (g.key.kind == Kind::Dense)
      os << " expert=" << (g.key.weight.storage > 0 ? g.key.weight.storage - 1 : 0);
    else
      os << " kv_snapshot=" << g.key.kv.snapshot_id << ":" << g.key.kv.snapshot_version;
    os << " rows=" << g.rows << " read_rows=" << g.read_rows
       << " members=" << g.members.size() << " reason=" << group_reason_name(g.reason) << "\n";
  }
  if (plan.groups.size() > limit)
    os << "groups omitted=" << (plan.groups.size() - limit) << "\n";
  return os.str();
}

inline bool decision_plan_equivalent(const DecisionPlan& a, const DecisionPlan& b,
                                      std::string* reason = nullptr) {
  auto fail = [&](const char* msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (a.groups.size() != b.groups.size()) return fail("group count differs");
  if (a.weights.size() != b.weights.size()) return fail("weight resource count differs");
  if (a.relation_first_group != b.relation_first_group) return fail("first group differs");
  if (a.relation_last_group != b.relation_last_group) return fail("last group differs");
  const auto& sa = a.stats;
  const auto& sb = b.stats;
  if (sa.relations != sb.relations || sa.dense_relations != sb.dense_relations ||
      sa.kv_relations != sb.kv_relations || sa.groups != sb.groups ||
      sa.dense_groups != sb.dense_groups ||
      sa.kv_shared_groups != sb.kv_shared_groups ||
      sa.kv_direct_groups != sb.kv_direct_groups ||
      sa.kv_tiled_groups != sb.kv_tiled_groups ||
      sa.kv_direct_rows != sb.kv_direct_rows ||
      sa.kv_shared_rows != sb.kv_shared_rows ||
      sa.kv_output_rows != sb.kv_output_rows ||
      sa.weight_views != sb.weight_views ||
      sa.weight_storages != sb.weight_storages ||
      sa.weight_reuses != sb.weight_reuses ||
      sa.merged_groups != sb.merged_groups ||
      sa.fallback_small != sb.fallback_small ||
      sa.fallback_budget != sb.fallback_budget ||
      sa.fallback_low_overlap != sb.fallback_low_overlap ||
      sa.fallback_non_associative != sb.fallback_non_associative ||
      sa.fallback_non_deterministic != sb.fallback_non_deterministic)
    return fail("decision stats differ");
  for (size_t i = 0; i < a.groups.size(); ++i) {
    const auto& x = a.groups[i];
    const auto& y = b.groups[i];
    if (!(x.key == y.key)) return fail("group key differs");
    if (x.rows != y.rows || x.read_rows != y.read_rows ||
        x.kv_shared != y.kv_shared || x.kv_rows != y.kv_rows ||
        x.inverse != y.inverse || x.reason != y.reason)
      return fail("group payload differs");
    if (x.members.size() != y.members.size()) return fail("group member count differs");
    for (size_t j = 0; j < x.members.size(); ++j) {
      const auto& m = x.members[j];
      const auto& n = y.members[j];
      if (m.relation_id != n.relation_id || m.start != n.start ||
          m.length != n.length || m.group_offset != n.group_offset ||
          m.inverse_offset != n.inverse_offset)
        return fail("member span differs");
    }
  }
  for (size_t i = 0; i < a.weights.size(); ++i) {
    if (!(a.weights[i].key == b.weights[i].key)) return fail("weight key differs");
    if (a.weights[i].relation_ids != b.weights[i].relation_ids)
      return fail("weight relation ids differ");
  }
  return true;
}

inline void verify_plan(const std::vector<Relation>& relations, const DecisionPlan& plan,
                        const Options& options) {
  const size_t n = relations.size();
  detail::IdIndex id_index;
  id_index.build(relations);
  for (const auto& r : relations) detail::validate_relation(r);
  const auto stages = detail::stages(relations, id_index);

  struct SpanRec {
    size_t ridx;
    size_t start;
    size_t len;
  };
  std::vector<SpanRec> spans;
  size_t member_total = 0;
  for (const auto& g : plan.groups) member_total += g.members.size();
  spans.reserve(member_total);
  std::vector<size_t> kv_seen(n, 0);
  std::unordered_set<uint64_t> kv_outputs;
  kv_outputs.reserve(n * 2 + 1);
  std::vector<size_t> first(n, std::numeric_limits<size_t>::max()), last(n, 0);

  std::unordered_map<WeightKey, size_t, detail::WeightKeyHash> weight_res_index;
  weight_res_index.reserve(plan.weights.size() * 2 + 1);
  std::vector<uint8_t> weight_rel_seen(n, 0);
  for (size_t wi = 0; wi < plan.weights.size(); ++wi) {
    const auto& w = plan.weights[wi];
    if (w.relation_ids.empty()) throw std::invalid_argument("empty weight resource");
    if (!weight_res_index.emplace(w.key, wi).second)
      throw std::invalid_argument("duplicate weight resource");
    for (size_t id : w.relation_ids) {
      size_t ri = 0;
      if (!id_index.find(id, ri)) throw std::invalid_argument("weight resource unknown relation");
      if (relations[ri].kind != Kind::Dense)
        throw std::invalid_argument("weight resource references kv relation");
      if (!(relations[ri].weight == w.key))
        throw std::invalid_argument("weight resource key mismatch");
      if (weight_rel_seen[ri]++) throw std::invalid_argument("duplicate weight resource relation");
    }
  }
  for (size_t i = 0; i < n; ++i)
    if (relations[i].kind == Kind::Dense && !weight_rel_seen[i])
      throw std::invalid_argument("missing weight resource");

  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto& g = plan.groups[gi];
    size_t expected_offset = 0;
    if (g.members.empty()) throw std::invalid_argument("empty group");
    if (g.key.kind == Kind::Dense) {
      if (g.kv_shared || !g.kv_rows.empty() || !g.inverse.empty())
        throw std::invalid_argument("dense group has kv fields");
      if (g.rows == 0 || g.read_rows != g.rows)
        throw std::invalid_argument("dense group row mismatch");
      if (options.row_limit && g.rows > options.row_limit)
        throw std::invalid_argument("dense group exceeds row limit");
      for (const auto& m : g.members) {
        size_t ri = 0;
        if (!id_index.find(m.relation_id, ri))
          throw std::invalid_argument("unknown member relation");
        const auto& r = relations[ri];
        if (r.kind != Kind::Dense) throw std::invalid_argument("dense group has kv member");
        if (!(g.key == ExecutionKey{r.kind, stages[ri], r.op, r.weight, r.kv}))
          throw std::invalid_argument("dense member key mismatch");
        if (m.group_offset != expected_offset)
          throw std::invalid_argument("bad member offset");
        const size_t rows = detail::relation_rows(r);
        if (!m.length || m.start > rows || m.length > rows - m.start)
          throw std::invalid_argument("bad member span");
        spans.push_back({ri, m.start, m.length});
        expected_offset += m.length;
        first[ri] = std::min(first[ri], gi);
        last[ri] = std::max(last[ri], gi);
      }
      if (expected_offset != g.rows) throw std::invalid_argument("dense group coverage mismatch");
    } else {
      if (!g.kv_shared) {
        if (g.members.size() != 1)
          throw std::invalid_argument("direct kv group must have one member");
        if (!g.inverse.empty()) throw std::invalid_argument("direct kv group has inverse");
      }
      if (g.kv_shared && g.members.size() < 2)
        throw std::invalid_argument("shared kv group needs multiple relations");
      if (g.kv_shared) {
        if (g.kv_rows.empty() || g.inverse.size() != g.rows)
          throw std::invalid_argument("bad shared kv arrays");
        if (!g.key.kv.associative)
          throw std::invalid_argument("shared kv with non-associative reducer");
        if (!g.key.kv.deterministic)
          throw std::invalid_argument("shared kv with non-deterministic reducer");
        int32_t prev = -1;
        for (int32_t v : g.kv_rows) {
          if (v < 0 || v >= g.key.kv.rows || v <= prev)
            throw std::invalid_argument("bad shared kv union rows");
          prev = v;
        }
        if (g.rows < g.kv_rows.size()) throw std::invalid_argument("shared kv row mismatch");
        if (g.read_rows != g.kv_rows.size())
          throw std::invalid_argument("shared kv read rows mismatch");
      } else {
        if (g.rows != g.read_rows || g.kv_rows.size() != g.rows)
          throw std::invalid_argument("bad direct kv rows");
        int32_t prev = -1;
        for (int32_t v : g.kv_rows) {
          if (v < 0 || v >= g.key.kv.rows || v <= prev)
            throw std::invalid_argument("bad direct kv rows");
          prev = v;
        }
      }
      for (const auto& m : g.members) {
        size_t ri = 0;
        if (!id_index.find(m.relation_id, ri))
          throw std::invalid_argument("unknown kv member relation");
        const auto& r = relations[ri];
        if (r.kind != Kind::SparseKV) throw std::invalid_argument("kv group has dense member");
        if (!(g.key == ExecutionKey{r.kind, stages[ri], r.op, r.weight, r.kv}))
          throw std::invalid_argument("kv member key mismatch");
        if (m.start != 0 || m.length != detail::relation_rows(r))
          throw std::invalid_argument("bad kv member span");
        if (!kv_outputs.insert(r.output_id).second)
          throw std::invalid_argument("duplicate kv output id");
        ++kv_seen[ri];
        first[ri] = std::min(first[ri], gi);
        last[ri] = std::max(last[ri], gi);
        if (g.kv_shared) {
          if (m.group_offset != expected_offset || m.inverse_offset != m.group_offset)
            throw std::invalid_argument("bad kv member offset");
          for (size_t j = 0; j < m.length; ++j) {
            const size_t pos = g.inverse[m.inverse_offset + j];
            if (pos >= g.kv_rows.size() || g.kv_rows[pos] != r.indices[j])
              throw std::invalid_argument("bad kv inverse map");
          }
          expected_offset += m.length;
        } else {
          if (m.group_offset != 0 || m.inverse_offset != 0)
            throw std::invalid_argument("bad direct kv member offset");
          if (g.kv_rows != r.indices) throw std::invalid_argument("bad direct kv rows");
        }
      }
      if (g.kv_shared && expected_offset != g.rows)
        throw std::invalid_argument("shared kv coverage mismatch");
    }
  }

  std::sort(spans.begin(), spans.end(), [](const SpanRec& a, const SpanRec& b) {
    if (a.ridx != b.ridx) return a.ridx < b.ridx;
    return a.start < b.start;
  });
  size_t si = 0;
  for (size_t i = 0; i < n; ++i) {
    if (first[i] == std::numeric_limits<size_t>::max())
      throw std::invalid_argument("uncovered relation");
    const size_t rows = detail::relation_rows(relations[i]);
    if (relations[i].kind == Kind::Dense) {
      size_t pos = 0;
      while (si < spans.size() && spans[si].ridx == i) {
        if (spans[si].start != pos)
          throw std::invalid_argument("dense relation coverage gap or overlap");
        pos += spans[si].len;
        ++si;
      }
      if (pos != rows) throw std::invalid_argument("dense relation coverage incomplete");
    } else if (kv_seen[i] != 1) {
      throw std::invalid_argument("kv relation coverage mismatch");
    }
  }
  if (si != spans.size()) throw std::invalid_argument("unexpected dense spans");

  for (size_t i = 0; i < n; ++i) {
    for (size_t dep_id : relations[i].deps) {
      size_t d = 0;
      if (!id_index.find(dep_id, d)) throw std::invalid_argument("unknown relation dependency");
      if (last[d] >= first[i]) throw std::invalid_argument("dependency order violated");
    }
  }

  {
    std::string mapping_reason;
    if (!detail::verify_mapping_contract(relations, plan, &mapping_reason))
      throw std::invalid_argument("mapping contract: " + mapping_reason);
  }
  if (plan.stats.groups != plan.groups.size())
    throw std::invalid_argument("group stats mismatch");
  if (plan.relation_first_group.size() != n || plan.relation_last_group.size() != n)
    throw std::invalid_argument("relation group index stats missing");
  for (size_t i = 0; i < n; ++i)
    if (plan.relation_first_group[i] != first[i] || plan.relation_last_group[i] != last[i])
      throw std::invalid_argument("relation group index stats mismatch");
}

inline DecisionDiagnostics diagnose_decision(const std::vector<Relation>& relations,
                                             const Options& options,
                                             const DecisionPlan& plan) {
  DecisionDiagnostics diag;
  diag.stats = plan.stats;
  bool all_dense = true, any_deps = false;
  for (const auto& r : relations) {
    if (r.kind != Kind::Dense) all_dense = false;
    if (!r.deps.empty()) any_deps = true;
  }
  if (plan.stats.workers > 0) diag.mode = "parallel";
  else if (all_dense && !any_deps) diag.mode = "serial_dense";
  else diag.mode = "serial_general";
  std::vector<ExecutionKey> keys;
  keys.reserve(relations.size());
  std::vector<int64_t> stage;
  size_t class_count = 0;
  auto push_pass = [&](PassDiagnostic p) { diag.passes.push_back(std::move(p)); };

  {
    PassDiagnostic p;
    p.name = "validate_relations";
    const auto t0 = detail::clock_ns();
    p.relations_in = relations.size();
    p.relations_out = relations.size();
    for (const auto& r : relations) {
      detail::validate_relation(r);
      if (r.kind == Kind::Dense) ++p.dense_relations;
      else ++p.kv_relations;
    }
    p.ns = detail::clock_ns() - t0;
    push_pass(std::move(p));
  }
  {
    PassDiagnostic p;
    p.name = "canonicalize_execution_keys";
    const auto t0 = detail::clock_ns();
    p.relations_in = relations.size();
    p.relations_out = relations.size();
    detail::IdIndex id_index;
    id_index.build(relations);
    stage = detail::stages(relations, id_index);
    keys.reserve(relations.size());
    for (size_t i = 0; i < relations.size(); ++i) {
      const auto& r = relations[i];
      ExecutionKey key;
      key.kind = r.kind;
      key.stage = stage[i];
      key.op = r.op;
      key.weight = r.weight;
      key.kv = r.kv;
      keys.push_back(key);
    }
    p.ns = detail::clock_ns() - t0;
    push_pass(std::move(p));
  }
  {
    PassDiagnostic p;
    p.name = "classify_and_merge";
    const auto t0 = detail::clock_ns();
    p.relations_in = relations.size();
    std::unordered_map<ExecutionKey, size_t, detail::ExecutionKeyHash> counts;
    counts.reserve(std::min<size_t>(relations.size(), 64) * 2 + 1);
    for (const auto& k : keys) ++counts[k];
    p.classes = counts.size();
    class_count = p.classes;
    p.relations_out = counts.size();
    for (const auto& kv : counts)
      if (kv.second > 1) ++p.merged_groups;
    p.ns = detail::clock_ns() - t0;
    push_pass(std::move(p));
  }
  {
    PassDiagnostic p;
    p.name = "plan_weight_resources";
    const auto t0 = detail::clock_ns();
    std::unordered_map<WeightKey, size_t, detail::WeightKeyHash> weights;
    std::unordered_set<uint64_t> storages;
    size_t dense = 0;
    for (const auto& r : relations) {
      if (r.kind != Kind::Dense) continue;
      ++dense;
      ++weights[r.weight];
      storages.insert(r.weight.storage);
    }
    p.relations_in = dense;
    p.relations_out = weights.size();
    p.classes = weights.size();
    p.dense_relations = dense;
    p.weight_reuses = dense >= weights.size() ? dense - weights.size() : 0;
    p.storages = storages.size();
    p.ns = detail::clock_ns() - t0;
    push_pass(std::move(p));
  }
  {
    PassDiagnostic p;
    p.name = "plan_kv";
    const auto t0 = detail::clock_ns();
    size_t kv_relations = 0;
    for (const auto& r : relations)
      if (r.kind == Kind::SparseKV) ++kv_relations;
    p.relations_in = kv_relations;
    p.relations_out = kv_relations;
    p.kv_relations = kv_relations;
    p.kv_shared_groups = plan.stats.kv_shared_groups;
    p.kv_direct_groups = plan.stats.kv_direct_groups;
    p.kv_tiled_groups = plan.stats.kv_tiled_groups;
    p.fallback_small = plan.stats.fallback_small;
    p.fallback_budget = plan.stats.fallback_budget;
    p.fallback_low_overlap = plan.stats.fallback_low_overlap;
    p.fallback_non_associative = plan.stats.fallback_non_associative;
    p.fallback_non_deterministic = plan.stats.fallback_non_deterministic;
    p.groups = plan.stats.kv_shared_groups + plan.stats.kv_direct_groups;
    p.ns = detail::clock_ns() - t0;
    push_pass(std::move(p));
  }
  {
    PassDiagnostic p;
    p.name = "schedule";
    const auto t0 = detail::clock_ns();
    p.relations_in = relations.size();
    p.relations_out = relations.size();
    p.classes = class_count;
    p.groups = plan.groups.size();
    p.tasks = plan.stats.tasks;
    p.workers = plan.stats.workers;
    p.load_imbalance = plan.stats.load_imbalance;
    for (const auto& g : plan.groups) {
      if (g.key.kind == Kind::Dense && g.members.size() > 1) ++p.merged_groups;
    }
    p.ns = detail::clock_ns() - t0;
    push_pass(std::move(p));
  }
  {
    PassDiagnostic p;
    p.name = "build_physical_plan";
    const auto t0 = detail::clock_ns();
    p.relations_in = relations.size();
    p.relations_out = relations.size();
    p.groups = plan.groups.size();
    size_t total_members = 0;
    size_t total_rows = 0;
    size_t dense_groups = 0;
    for (const auto& g : plan.groups) {
      if (g.key.kind == Kind::Dense) ++dense_groups;
      total_members += g.members.size();
      size_t sum = 0;
      for (const auto& m : g.members) sum += m.length;
      if (sum != g.rows) throw std::logic_error("diagnostic physical rows mismatch");
      total_rows += g.rows;
    }
    p.members = total_members;
    p.classes = dense_groups;
    p.rows = total_rows;
    p.ns = detail::clock_ns() - t0;
    push_pass(std::move(p));
  }
  {
    PassDiagnostic p;
    p.name = "verify_coverage";
    const auto t0 = detail::clock_ns();
    p.relations_in = relations.size();
    p.relations_out = relations.size();
    p.groups = plan.groups.size();
    verify_plan(relations, plan, options);
    p.verified = true;
    p.ns = detail::clock_ns() - t0;
    push_pass(std::move(p));
  }
  const size_t limit = 128;
  for (size_t i = 0; i < plan.groups.size() && i < limit; ++i) {
    const auto& g = plan.groups[i];
    GroupDiagnostic gd;
    gd.index = i;
    gd.kind = g.key.kind;
    gd.op = g.key.op;
    gd.expert = g.key.kind == Kind::Dense
                    ? static_cast<int>(g.key.weight.storage > 0 ? g.key.weight.storage - 1 : 0)
                    : -1;
    gd.rows = g.rows;
    gd.read_rows = g.read_rows;
    gd.members = g.members.size();
    gd.reason = g.reason;
    diag.groups.push_back(gd);
  }
  if (plan.groups.size() > limit) diag.groups_omitted = plan.groups.size() - limit;
  const std::string reason = plan.stats.strategy_reason;
  if (reason.find("serial") != std::string::npos)
    diag.findings.push_back("PARALLEL_SERIAL_SELECTED");
  if (plan.stats.kv_tiled_groups > 0)
    diag.findings.push_back("KV_TILED_CHOSEN");
  if (plan.stats.kv_shared_groups > 0)
    diag.findings.push_back("KV_SHARED_UNION_CHOSEN");
  if (plan.stats.fallback_budget > 0)
    diag.findings.push_back("KV_FALLBACK_BUDGET");
  if (plan.stats.fallback_small > 0)
    diag.findings.push_back("KV_FALLBACK_SMALL");
  if (plan.stats.fallback_low_overlap > 0)
    diag.findings.push_back("KV_FALLBACK_LOW_OVERLAP");
  if (plan.stats.fallback_non_associative > 0)
    diag.findings.push_back("KV_FALLBACK_NON_ASSOCIATIVE");
  if (plan.stats.fallback_non_deterministic > 0)
    diag.findings.push_back("KV_FALLBACK_NON_DETERMINISTIC");
  if (plan.stats.merged_groups > 0)
    diag.findings.push_back("MERGED_BY_EXECUTION_KEY");
  return diag;
}

inline DecisionDiagnostics diagnose_decision(const std::vector<Relation>& relations,
                                             const Options& options) {
  auto plan = decide(relations, options);
  return diagnose_decision(relations, options, plan);
}

}  // namespace kge::decision
