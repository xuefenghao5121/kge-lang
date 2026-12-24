#pragma once
#include "progressive_relation.hpp"
#include "module_template_registry.hpp"
#include <stdexcept>
#include <string>
namespace kge::ai4s {
inline kge::progressive::RelationModuleTemplate ai4s_template(const std::string& type) {
  using namespace kge::progressive;
  RelationModuleTemplate t; t.type = type; t.version = "1";
  if (type == "GNOBlock") {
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
  }
  else   if (type == "PairModule") {
    t.weight_bindings = {"pair_module_weights"};
    t.inputs = {"pair_tensor"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::MatMul, "proj_a", "pair_module_weights", "", {}, {"pair_tensor"}, "a"},
      {OpKind::MatMul, "proj_b", "pair_module_weights", "", {}, {"pair_tensor"}, "b"},
      {OpKind::Mul, "combine", "", "", {0, 1}, {"a", "b"}, "combined"},
      {OpKind::LayerNorm, "norm", "", "", {2}, {"combined"}, "normed"},
      {OpKind::MatMul, "out_proj", "pair_module_weights", "", {3}, {"normed"}, "pair_tensor_out"}};
  }
  else   if (type == "PairTransition") {
    t.weight_bindings = {"pair_weights"};
    t.inputs = {"pair_tensor"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::LayerNorm, "ln", "", "", {}, {"pair_tensor"}, "normed"},
      {OpKind::MatMul, "lin1", "pair_weights", "", {0}, {"normed"}, "hidden"},
      {OpKind::Elementwise, "relu", "", "", {1}, {"hidden"}, "hidden_relu"},
      {OpKind::MatMul, "lin2", "pair_weights", "", {2}, {"hidden_relu"}, "pair_tensor_out"}};
  }
  else   if (type == "TriangleMultiplicativeUpdate") {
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
  }
  else {
    throw std::invalid_argument("unknown module template: " + type);
  }
  t.layer_contract = {"template DAG/dependencies/weight bindings valid",
                      "template type/version/primitives", "expand to primitive relations", true};
  return t;
}
}  // namespace kge::ai4s

namespace kge::ai4s {
inline void register_ai4s_templates(kge::progressive::ModuleTemplateRegistry& reg) {
  reg.register_template(ai4s_template("GNOBlock"));
  reg.register_template(ai4s_template("PairModule"));
  reg.register_template(ai4s_template("PairTransition"));
  reg.register_template(ai4s_template("TriangleMultiplicativeUpdate"));
  reg.register_template(ai4s_template("TriangleAttention"));
  reg.register_template(ai4s_template("EvoformerSmallStack"));
}
}  // namespace kge::ai4s
