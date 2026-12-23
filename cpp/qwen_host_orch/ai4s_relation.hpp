#pragma once
// Formal relation schema/contracts for AI4S workloads (GNO neighbor relations
// and OpenFold/AlphaFold pair-module relations). Relations must be declared
// through these contracts before planning/fusion; scripts may not invent
// grouping semantics outside the contract/rewrite legality rules.
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace kge::ai4s {

enum class RelationKind { GraphNeighbor = 2, PairModule = 3 };

struct ContractResult {
  bool ok = false;
  std::string reason;
};

struct GraphNeighborRelation {
  uint64_t id = 0;
  std::string op;                   // e.g. gno_channel_mlp
  uint64_t weight_storage = 0;
  int64_t K = 0, N = 0;
  int dtype = 1;                    // FP32 contract code
  int layout = 0;
  int64_t points = 0, queries = 0, feature_dim = 0, batch = 0;
  std::vector<int32_t> neighbors_index;
  std::vector<int32_t> row_splits;  // size queries + 1
  std::string reducer;              // sum | mean
  bool padding_equivalent = false;  // padding must be explicit if used
};

struct PairModuleRelation {
  uint64_t id = 0;
  std::string module;               // triangle_multiplicative_update | pair_transition
  uint64_t weight_storage = 0;
  int64_t c_z = 0, c_hidden = 0, nres = 0, batch = 0;
  int dtype = 1;
  int layout = 0;
  std::vector<uint64_t> write_ids;  // batch/protein output write identifiers
  bool padding_equivalent = false;  // explicit padding contract if true
};

inline ContractResult validate_graph_relation(const GraphNeighborRelation& r) {
  if (r.id == 0) return {false, "missing relation id"};
  if (r.op.empty()) return {false, "missing op"};
  if (r.weight_storage == 0 || r.K <= 0 || r.N <= 0) return {false, "bad weight key"};
  if (r.dtype != 1 || r.layout != 0) return {false, "unsupported dtype/layout"};
  if (r.points <= 0 || r.queries <= 0 || r.feature_dim <= 0 || r.batch <= 0)
    return {false, "bad dimensions"};
  if (r.row_splits.size() != static_cast<size_t>(r.queries + 1))
    return {false, "row_splits size mismatch"};
  if (r.row_splits.front() != 0) return {false, "row_splits must start at 0"};
  for (int64_t q = 0; q < r.queries; ++q)
    if (r.row_splits[q + 1] < r.row_splits[q]) return {false, "row_splits not monotonic"};
  if (r.row_splits.back() != static_cast<int64_t>(r.neighbors_index.size()))
    return {false, "row_splits end mismatch"};
  for (int32_t idx : r.neighbors_index)
    if (idx < 0 || idx >= r.points) return {false, "neighbor index out of range"};
  if (r.reducer != "sum" && r.reducer != "mean")
    return {false, "unsupported reducer"};
  if (r.row_splits.back() != static_cast<int64_t>(r.neighbors_index.size()))
    return {false, "edge count mismatch"};
  return {true, "graph_relation_valid"};
}

inline ContractResult validate_pair_relation(const PairModuleRelation& r) {
  if (r.id == 0) return {false, "missing relation id"};
  if (r.module.empty()) return {false, "missing module op"};
  if (r.weight_storage == 0) return {false, "missing shared weight binding"};
  if (r.c_z <= 0 || r.c_hidden <= 0 || r.nres <= 0 || r.batch <= 0)
    return {false, "bad module dimensions"};
  if (r.dtype != 1 || r.layout != 0) return {false, "unsupported dtype/layout"};
  if (r.write_ids.empty()) return {false, "missing write ids"};
  std::vector<uint64_t> ws = r.write_ids;
  std::sort(ws.begin(), ws.end());
  if (std::adjacent_find(ws.begin(), ws.end()) != ws.end())
    return {false, "duplicate write id"};
  return {true, "pair_relation_valid"};
}

// Fusion legality is shape/weight/op based, never ad hoc by benchmark scripts.
inline ContractResult can_fuse_graph_relations(const GraphNeighborRelation& a,
                                               const GraphNeighborRelation& b) {
  auto va = validate_graph_relation(a); if (!va.ok) return va;
  auto vb = validate_graph_relation(b); if (!vb.ok) return vb;
  if (a.op != b.op) return {false, "op mismatch"};
  if (a.weight_storage != b.weight_storage || a.K != b.K || a.N != b.N ||
      a.dtype != b.dtype || a.layout != b.layout)
    return {false, "weight contract mismatch"};
  if (a.feature_dim != b.feature_dim || a.reducer != b.reducer)
    return {false, "feature/reducer mismatch"};
  return {true, "graph_relation_fusion_legal"};
}

inline ContractResult can_fuse_pair_relations(const PairModuleRelation& a,
                                             const PairModuleRelation& b) {
  auto va = validate_pair_relation(a); if (!va.ok) return va;
  auto vb = validate_pair_relation(b); if (!vb.ok) return vb;
  if (a.module != b.module) return {false, "module op mismatch"};
  if (a.weight_storage != b.weight_storage || a.c_z != b.c_z ||
      a.c_hidden != b.c_hidden || a.dtype != b.dtype || a.layout != b.layout)
    return {false, "weight/module contract mismatch"};
  if (a.nres != b.nres && !(a.padding_equivalent && b.padding_equivalent))
    return {false, "residue length differs without explicit padding contract"};
  for (uint64_t x : a.write_ids)
    for (uint64_t y : b.write_ids)
      if (x == y) return {false, "write id conflict"};
  return {true, "pair_relation_fusion_legal"};
}

}  // namespace kge::ai4s
