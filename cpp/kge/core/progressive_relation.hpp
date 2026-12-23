#pragma once
// Progressive relation hierarchy (inspired by POP / TIGA relation-centric IR):
//   L0 PrimitiveRelation       : minimal composable dynamic operation instance
//   L1 RelationGroup           : legality-checked grouping of compatible primitives
//   L2 RelationModuleTemplate  : reusable DAG of primitive operations
//   L2 RelationModuleInstance  : template bound to concrete weights/shapes/views
//   L3 ScenarioPlan            : expanded primitives + groups + backend lowering contract
// Each level carries an explicit contract / observation / impact descriptor.
#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_set>

namespace kge::progressive {

struct ContractDescriptor {
  std::string contract;
  std::string observation;
  std::string impact;
  bool verified = false;
};

struct ContractResult {
  bool ok = false;
  std::string reason;
};

enum class OpKind {
  MatMul = 0, Silu = 1, Mul = 2, Cat = 3, Gather = 4,
  SegmentReduce = 5, ScatterAdd = 6, LayerNorm = 7, Elementwise = 8
};

inline const char* op_name(OpKind k) {
  switch (k) {
    case OpKind::MatMul: return "MatMul";
    case OpKind::Silu: return "Silu";
    case OpKind::Mul: return "Mul";
    case OpKind::Cat: return "Cat";
    case OpKind::Gather: return "Gather";
    case OpKind::SegmentReduce: return "SegmentReduce";
    case OpKind::ScatterAdd: return "ScatterAdd";
    case OpKind::LayerNorm: return "LayerNorm";
    case OpKind::Elementwise: return "Elementwise";
  }
  return "Unknown";
}

struct PrimitiveTemplateOp {
  OpKind op = OpKind::Elementwise;
  std::string role;
  std::string weight_binding;  // empty = no weight
  std::string reducer;         // empty = none
  std::vector<size_t> deps;    // indices within template primitive list
  std::vector<std::string> inputs;
  std::string output;
  std::map<std::string,std::string> attrs; // eps, dims, reducer, axis...
};

struct RelationModuleTemplate {
  std::string type;
  std::string version;
  std::vector<PrimitiveTemplateOp> primitives;
  std::vector<std::string> weight_bindings;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  ContractDescriptor layer_contract;
};

struct RelationModuleInstance {
  uint64_t id = 0;
  std::string template_type;
  uint64_t weight_storage = 0;
  int dtype = 1;       // FP32 = 1
  int layout = 0;
  std::vector<int64_t> shape;       // e.g. [rows,K,N] or [batch,nres,c_z]
  std::vector<uint64_t> write_ids;  // concrete output row/batch ids
  std::string reducer = "sum";
  bool padding_equivalent = false;
};

struct PrimitiveRelation {
  uint64_t id = 0;
  uint64_t module_instance_id = 0;
  std::string template_type;
  size_t layer = 0;
  OpKind op = OpKind::Elementwise;
  std::string role;
  uint64_t weight_storage = 0;
  std::string weight_binding;
  int dtype = 1;
  int layout = 0;
  std::vector<int64_t> shape;
  std::vector<uint64_t> reads;
  std::vector<uint64_t> writes;
  std::string reducer;
  std::vector<uint64_t> deps;
  bool padding_equivalent = false;
  ContractDescriptor contract;
  std::vector<std::string> input_roles;
  std::map<std::string,std::string> attrs;
};

struct RelationGroup {
  uint64_t id = 0;
  std::vector<uint64_t> primitive_ids;
  std::string group_key;
  ContractDescriptor contract;
};

struct ScenarioPlan {
  std::vector<RelationModuleInstance> instances;
  std::vector<PrimitiveRelation> primitives;
  std::vector<RelationGroup> groups;
  ContractDescriptor plan_contract;
};

inline RelationModuleTemplate builtin_template(const std::string& type) {
  RelationModuleTemplate t; t.type = type; t.version = "1";
  if (type == "MoEExpertMLP") {
    t.weight_bindings = {"gate_up_down"};
    t.inputs = {"token_rows"}; t.outputs = {"token_rows_out"};
    t.primitives = {
      {OpKind::MatMul, "gate", "gate_up_down", "", {}, {"token_rows"}, "gate"},
      {OpKind::MatMul, "up", "gate_up_down", "", {}, {"token_rows"}, "up"},
      {OpKind::Silu, "silu", "", "", {0}, {"gate"}, "silu"},
      {OpKind::Mul, "act", "", "", {2, 1}, {"silu", "up"}, "act"},
      {OpKind::MatMul, "down", "gate_up_down", "", {3}, {"act"}, "token_rows_out"}};
  } else if (type == "KVUnionReduce") {
    t.weight_bindings = {};
    t.inputs = {"kv_table", "indices"}; t.outputs = {"reduced_rows"};
    t.primitives = {
      {OpKind::Gather, "gather_kv", "", "", {}, {"kv_table", "indices"}, "gathered"},
      {OpKind::SegmentReduce, "reduce", "", "sum", {0}, {"gathered"}, "reduced_rows", {{"axis","0"}}}};
  } else if (type == "GNOBlock") {
    t.weight_bindings = {"shared_channel_mlp"};
    t.inputs = {"node_coords", "node_features", "query_coords", "neighbor_indices"};
    t.outputs = {"query_features"};
    t.primitives = {
      {OpKind::Gather, "neighbor_gather", "", "", {}, {"node_features", "neighbor_indices"}, "edge_features"},
      {OpKind::MatMul, "mlp0", "shared_channel_mlp", "", {}, {"edge_features"}, "hidden0"},
      {OpKind::Silu, "silu0", "", "", {1}, {"hidden0"}, "hidden0_act"},
      {OpKind::MatMul, "mlp1", "shared_channel_mlp", "", {2}, {"hidden0_act"}, "hidden1"},
      {OpKind::Silu, "silu1", "", "", {3}, {"hidden1"}, "hidden1_act"},
      {OpKind::Mul, "gate", "", "", {4, 0}, {"hidden1_act", "edge_features"}, "weighted_edges"},
      {OpKind::SegmentReduce, "segment_reduce", "", "sum", {5}, {"weighted_edges"}, "query_features", {{"axis","0"}}}};
  } else if (type == "PairTransition") {
    t.weight_bindings = {"pair_weights"};
    t.inputs = {"pair_tensor"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::LayerNorm, "ln", "", "", {}, {"pair_tensor"}, "normed"},
      {OpKind::MatMul, "lin1", "pair_weights", "", {0}, {"normed"}, "hidden"},
      {OpKind::Elementwise, "relu", "", "", {1}, {"hidden"}, "hidden_relu"},
      {OpKind::MatMul, "lin2", "pair_weights", "", {2}, {"hidden_relu"}, "pair_tensor_out"}};
  } else if (type == "TriangleMultiplicativeUpdate") {
    t.weight_bindings = {"triangle_weights"};
    t.inputs = {"pair_tensor"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::LayerNorm, "ln_in", "", "", {}, {"pair_tensor"}, "z_norm"},
      {OpKind::MatMul, "linear_a_g", "triangle_weights", "", {0}, {"z_norm"}, "a_g"},
      {OpKind::Elementwise, "sigmoid_a", "", "", {1}, {"a_g"}, "a_g_sig"},
      {OpKind::MatMul, "linear_a_p", "triangle_weights", "", {0}, {"z_norm"}, "a_p"},
      {OpKind::Mul, "mul_a", "", "", {2, 3}, {"a_g_sig", "a_p"}, "a"},
      {OpKind::Elementwise, "perm_a", "", "", {4}, {"a"}, "a_perm", {{"dims", "2,0,1"}}},
      {OpKind::MatMul, "linear_b_g", "triangle_weights", "", {0}, {"z_norm"}, "b_g"},
      {OpKind::Elementwise, "sigmoid_b", "", "", {6}, {"b_g"}, "b_g_sig"},
      {OpKind::MatMul, "linear_b_p", "triangle_weights", "", {0}, {"z_norm"}, "b_p"},
      {OpKind::Mul, "mul_b", "", "", {7, 8}, {"b_g_sig", "b_p"}, "b"},
      {OpKind::Elementwise, "perm_b", "", "", {9}, {"b"}, "b_perm", {{"dims", "2,1,0"}}},
      {OpKind::MatMul, "combine_matmul", "", "", {5, 10}, {"a_perm", "b_perm"}, "combined_bmm"},
      {OpKind::Elementwise, "perm_p", "", "", {11}, {"combined_bmm"}, "combined", {{"dims", "1,2,0"}}},
      {OpKind::LayerNorm, "ln_out", "", "", {12}, {"combined"}, "combined_norm"},
      {OpKind::MatMul, "linear_z", "triangle_weights", "", {13}, {"combined_norm"}, "x_linear"},
      {OpKind::MatMul, "linear_g", "triangle_weights", "", {0}, {"z_norm"}, "g_linear"},
      {OpKind::Elementwise, "sigmoid_g", "", "", {15}, {"g_linear"}, "g_sig"},
      {OpKind::Mul, "final_mul", "", "", {14, 16}, {"x_linear", "g_sig"}, "pair_tensor_out"}};
  } else if (type == "PairModule") {
    t.weight_bindings = {"pair_module_weights"};
    t.inputs = {"pair_tensor"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::MatMul, "proj_a", "pair_module_weights", "", {}, {"pair_tensor"}, "a"},
      {OpKind::MatMul, "proj_b", "pair_module_weights", "", {}, {"pair_tensor"}, "b"},
      {OpKind::Mul, "combine", "", "", {0, 1}, {"a", "b"}, "combined"},
      {OpKind::LayerNorm, "norm", "", "", {2}, {"combined"}, "normed"},
      {OpKind::MatMul, "out_proj", "pair_module_weights", "", {3}, {"normed"}, "pair_tensor_out"}};
  } else if (type == "BeamLMHead") {
    t.weight_bindings = {"lm_head"};
    t.inputs = {"hidden"}; t.outputs = {"logits"};
    t.primitives = {{OpKind::MatMul, "lm_head", "lm_head", "", {}, {"hidden"}, "logits"}};
  } else {
    throw std::invalid_argument("unknown module template: " + type);
  }
  t.layer_contract = {"template DAG/dependencies/weight bindings valid",
                      "template type/version/primitives", "expand to primitive relations", true};
  return t;
}

inline ContractResult validate_module_instance(const RelationModuleTemplate& t,
                                               const RelationModuleInstance& in) {
  if (in.id == 0) return {false, "missing instance id"};
  if (in.template_type != t.type) return {false, "template type mismatch"};
  if (t.weight_bindings.size() > 1 || (!t.weight_bindings.empty() && in.weight_storage == 0))
    return {false, "missing shared weight binding"};
  if (t.weight_bindings.size() == 1 && in.weight_storage == 0)
    return {false, "missing shared weight storage"};
  if (in.dtype != 1 || in.layout != 0) return {false, "unsupported dtype/layout"};
  if (in.shape.empty() || std::any_of(in.shape.begin(), in.shape.end(), [](int64_t x){return x<=0;}))
    return {false, "bad shape"};
  if (in.write_ids.empty()) return {false, "missing write ids"};
  {
    std::unordered_set<uint64_t> seen;
    seen.reserve(in.write_ids.size() * 2 + 1);
    for (uint64_t x : in.write_ids) if (!seen.insert(x).second) return {false, "duplicate write id"};
  }
  return {true, "module_instance_valid"};
}

inline std::vector<PrimitiveRelation> expand_module_instance(
    const RelationModuleTemplate& t, const RelationModuleInstance& in) {
  auto valid = validate_module_instance(t, in);
  if (!valid.ok) throw std::invalid_argument("invalid module instance: " + valid.reason);
  std::vector<PrimitiveRelation> out;
  out.reserve(t.primitives.size());
  for (size_t i = 0; i < t.primitives.size(); ++i) {
    const auto& p = t.primitives[i];
    PrimitiveRelation r;
    r.id = (in.id << 16) | static_cast<uint64_t>(i + 1);
    r.module_instance_id = in.id;
    r.template_type = t.type;
    r.layer = i;
    r.op = p.op; r.role = p.role; r.weight_binding = p.weight_binding;
    r.weight_storage = p.weight_binding.empty() ? 0 : in.weight_storage;
    r.dtype = in.dtype; r.layout = in.layout; r.shape = in.shape;
    r.reducer = p.reducer.empty() ? "" : (in.reducer.empty() ? "sum" : in.reducer);
    r.padding_equivalent = in.padding_equivalent;
    r.input_roles = p.inputs;
    r.attrs = p.attrs;
    for (size_t d : p.deps) r.deps.push_back((in.id << 16) | static_cast<uint64_t>(d + 1));
    for (size_t k = 0; k < in.write_ids.size(); ++k)
      r.writes.push_back(in.write_ids[k]);
    r.contract = {
      "primitive operation/view/read-write/reducer contract",
      std::string("op=") + op_name(r.op) + ",role=" + r.role,
      "eligible for legality group/rewrite", true};
    out.push_back(std::move(r));
  }
  return out;
}

inline ContractResult validate_primitive_relation(const PrimitiveRelation& r) {
  if (r.id == 0 || r.module_instance_id == 0) return {false, "missing primitive/module id"};
  if (r.role.empty()) return {false, "missing role"};
  if (r.dtype != 1 || r.layout != 0) return {false, "unsupported dtype/layout"};
  if (r.shape.empty()) return {false, "missing shape"};
  if (r.writes.empty()) return {false, "missing writes"};
  if (r.op == OpKind::SegmentReduce && r.reducer != "sum" && r.reducer != "mean" && r.reducer != "max")
    return {false, "bad reducer"};
  if (!r.weight_binding.empty() && r.weight_storage == 0) return {false, "missing weight storage"};
  {
    std::unordered_set<uint64_t> seen;
    seen.reserve(r.writes.size() * 2 + 1);
    for (uint64_t x : r.writes) if (!seen.insert(x).second) return {false, "duplicate write"};
  }
  return {true, "primitive_relation_valid"};
}

inline ContractResult can_group_primitives(const PrimitiveRelation& a, const PrimitiveRelation& b) {
  auto va = validate_primitive_relation(a); if (!va.ok) return va;
  auto vb = validate_primitive_relation(b); if (!vb.ok) return vb;
  if (a.op != b.op) return {false, "op mismatch"};
  if (a.weight_storage != b.weight_storage || a.weight_binding != b.weight_binding)
    return {false, "weight binding mismatch"};
  if (a.dtype != b.dtype || a.layout != b.layout) return {false, "dtype/layout mismatch"};
  if (a.reducer != b.reducer) return {false, "reducer mismatch"};
  if (a.padding_equivalent != b.padding_equivalent && a.op != OpKind::SegmentReduce)
    return {false, "padding contract mismatch"};
  if (a.template_type == "PairModule" || b.template_type == "PairModule") {
    if (a.shape != b.shape && !(a.padding_equivalent && b.padding_equivalent))
      return {false, "pair shape/nres mismatch without explicit padding contract"};
  }
  if (!a.writes.empty() && !b.writes.empty()) {
    const auto& small = a.writes.size() <= b.writes.size() ? a.writes : b.writes;
    const auto& large = a.writes.size() <= b.writes.size() ? b.writes : a.writes;
    if (small.size() < 64) {
      for (uint64_t x : small)
        if (std::find(large.begin(), large.end(), x) != large.end()) return {false, "write conflict"};
    } else {
      std::unordered_set<uint64_t> large_set(large.begin(), large.end());
      for (uint64_t x : small) if (large_set.count(x)) return {false, "write conflict"};
    }
  }
  return {true, "primitive_group_legal"};
}

inline ContractResult verify_scenario_plan(const ScenarioPlan& plan) {
  if (plan.primitives.empty()) return {false, "empty primitive set"};
  std::set<uint64_t> prim_ids;
  for (const auto& p : plan.primitives) {
    auto v = validate_primitive_relation(p); if (!v.ok) return v;
    if (!prim_ids.insert(p.id).second) return {false, "duplicate primitive id"};
  }
  for (const auto& p : plan.primitives)
    for (uint64_t d : p.deps) if (!prim_ids.count(d)) return {false, "missing dependency"};
  std::vector<uint64_t> covered;
  for (const auto& g : plan.groups) {
    if (g.primitive_ids.empty()) return {false, "empty group"};
    for (size_t i = 0; i < g.primitive_ids.size(); ++i) {
      auto it = std::find_if(plan.primitives.begin(), plan.primitives.end(),
                             [&](const PrimitiveRelation& p){return p.id == g.primitive_ids[i];});
      if (it == plan.primitives.end()) return {false, "group references unknown primitive"};
      for (size_t j = i + 1; j < g.primitive_ids.size(); ++j) {
        auto jt = std::find_if(plan.primitives.begin(), plan.primitives.end(),
                               [&](const PrimitiveRelation& p){return p.id == g.primitive_ids[j];});
        if (jt == plan.primitives.end()) return {false, "group references unknown primitive"};
        auto legal = can_group_primitives(*it, *jt);
        if (!legal.ok) return legal;
      }
      covered.push_back(g.primitive_ids[i]);
    }
  }
  std::sort(covered.begin(), covered.end());
  if (covered.size() != prim_ids.size() || std::adjacent_find(covered.begin(), covered.end()) != covered.end())
    return {false, "primitive coverage mismatch"};
  return {true, "scenario_plan_valid"};
}

}  // namespace kge::progressive
