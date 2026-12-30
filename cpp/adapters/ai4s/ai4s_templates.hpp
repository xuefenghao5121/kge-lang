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
    t.inputs = {"pair_tensor", "mask"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::LayerNorm, "ln", "", "", {}, {"pair_tensor"}, "normed", {{"normalized_shape","C"}}},
      {OpKind::MatMul, "lin1", "pair_weights", "", {0}, {"normed"}, "hidden", {{"out_dim","Ch"},{"bias","1"}}},
      {OpKind::Elementwise, "relu", "", "", {1}, {"hidden"}, "hidden_relu", {{"fn","relu"}}},
      {OpKind::MatMul, "lin2", "pair_weights", "", {2}, {"hidden_relu", "mask"}, "pair_tensor_out", {{"out_dim","C"},{"bias","1"}}}};
  }
  else   if (type == "TriangleMultiplicativeUpdate") {
    t.weight_bindings = {"triangle_weights"};
    t.inputs = {"pair_tensor", "mask"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::LayerNorm, "ln_in", "", "", {}, {"pair_tensor"}, "z_norm", {{"normalized_shape","C"}}},
      {OpKind::MatMul, "linear_a_g", "triangle_weights", "", {0}, {"z_norm"}, "a_g", {{"out_dim","Ch"},{"bias","1"}}},
      {OpKind::Elementwise, "sigmoid_a", "", "", {1}, {"a_g", "mask"}, "a_g_sig", {{"fn","sigmoid"}}},
      {OpKind::MatMul, "linear_a_p", "triangle_weights", "", {0}, {"z_norm"}, "a_p", {{"out_dim","Ch"},{"bias","1"}}},
      {OpKind::Mul, "mul_a", "", "", {2, 3}, {"a_g_sig", "a_p"}, "a"},
      {OpKind::Transpose, "perm_a", "", "", {4}, {"a"}, "a_perm", {{"dims", "0,3,1,2"}}},
      {OpKind::MatMul, "linear_b_g", "triangle_weights", "", {0}, {"z_norm"}, "b_g", {{"out_dim","Ch"},{"bias","1"}}},
      {OpKind::Elementwise, "sigmoid_b", "", "", {6}, {"b_g", "mask"}, "b_g_sig", {{"fn","sigmoid"}}},
      {OpKind::MatMul, "linear_b_p", "triangle_weights", "", {0}, {"z_norm"}, "b_p", {{"out_dim","Ch"},{"bias","1"}}},
      {OpKind::Mul, "mul_b", "", "", {7, 8}, {"b_g_sig", "b_p"}, "b"},
      {OpKind::Transpose, "perm_b", "", "", {9}, {"b"}, "b_perm", {{"dims", "0,3,2,1"}}},
      {OpKind::MatMul, "combine_matmul", "", "", {5, 10}, {"a_perm", "b_perm"}, "combined_bmm", {{"bmm","1"}}},
      {OpKind::Transpose, "perm_p", "", "", {11}, {"combined_bmm"}, "combined", {{"dims", "0,2,3,1"}}},
      {OpKind::LayerNorm, "ln_out", "", "", {12}, {"combined"}, "combined_norm", {{"normalized_shape","Ch"}}},
      {OpKind::MatMul, "linear_z", "triangle_weights", "", {13}, {"combined_norm"}, "x_linear", {{"out_dim","C"},{"bias","1"}}},
      {OpKind::MatMul, "linear_g", "triangle_weights", "", {0}, {"z_norm"}, "g_linear", {{"out_dim","C"},{"bias","1"}}},
      {OpKind::Elementwise, "sigmoid_g", "", "", {15}, {"g_linear"}, "g_sig", {{"fn","sigmoid"}}},
      {OpKind::Mul, "final_mul", "", "", {14, 16}, {"x_linear", "g_sig"}, "pair_tensor_out"}};
  } else if (type == "TriangleAttention") {
    t.weight_bindings = {"attention_weights"};
    t.inputs = {"pair_tensor", "mask"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::LayerNorm, "ln", "", "", {}, {"pair_tensor"}, "x_norm", {{"normalized_shape","C"}}},
      {OpKind::MatMul, "q", "attention_weights", "", {0}, {"x_norm"}, "q", {}},
      {OpKind::MatMul, "k", "attention_weights", "", {0}, {"x_norm"}, "k", {}},
      {OpKind::MatMul, "v", "attention_weights", "", {0}, {"x_norm"}, "v", {}},
      {OpKind::Reshape, "q_heads", "", "", {1}, {"q"}, "q_h", {{"shape","B,N,H,D"}}},
      {OpKind::Reshape, "k_heads", "", "", {2}, {"k"}, "k_h", {{"shape","B,I,H,D"}}},
      {OpKind::Reshape, "v_heads", "", "", {3}, {"v"}, "v_h", {{"shape","B,I,H,D"}}},
      {OpKind::Transpose, "q_t", "", "", {4}, {"q_h"}, "q_t", {{"dims","0,2,1,3"}}},
      {OpKind::Transpose, "k_t", "", "", {5}, {"k_h"}, "k_t", {{"dims","0,2,3,1"}}},
      {OpKind::BatchMatMul, "qk", "", "", {7,8}, {"q_t","k_t"}, "scores", {}},
      {OpKind::MaskedSoftmax, "softmax", "", "", {9,16}, {"scores","mask_tensor"}, "attn", {{"axis","-1"},{"mask_fill","-1e30"}}},
      {OpKind::Transpose, "v_t", "", "", {6}, {"v_h"}, "v_t", {{"dims","0,2,1,3"}}},
      {OpKind::BatchMatMul, "av", "", "", {10,11}, {"attn","v_t"}, "ctx_h", {}},
      {OpKind::Reshape, "merge", "", "", {12}, {"ctx_h"}, "ctx", {{"shape","B,N,I,C"}}},
      {OpKind::MatMul, "out", "attention_weights", "", {13}, {"ctx"}, "out", {}},
      {OpKind::Add, "residual", "", "", {14}, {"out"}, "pair_tensor_out", {}},
      {OpKind::Elementwise, "mask_input", "", "", {}, {"mask"}, "mask_tensor", {{"mask_rank","2"}}}};
  } else if (type == "OpenFoldTriangleAttention") {
    t.weight_bindings = {"attention_weights"};
    t.inputs = {"pair_tensor", "mask"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::LayerNorm, "ln", "", "", {}, {"pair_tensor"}, "x_norm", {{"normalized_shape","C"}}},
      {OpKind::MatMul, "tri", "attention_weights", "", {0}, {"x_norm"}, "tri", {{"out_dim","H"},{"bias","0"}}},
      {OpKind::MatMul, "q", "attention_weights", "", {0}, {"x_norm"}, "q", {{"out_dim","H*D"},{"bias","0"}}},
      {OpKind::MatMul, "k", "attention_weights", "", {0}, {"x_norm"}, "k", {{"out_dim","H*D"},{"bias","0"}}},
      {OpKind::MatMul, "v", "attention_weights", "", {0}, {"x_norm"}, "v", {{"out_dim","H*D"},{"bias","0"}}},
      {OpKind::MatMul, "g", "attention_weights", "", {0}, {"x_norm"}, "g", {{"out_dim","H*D"},{"bias","1"}}},
      {OpKind::Reshape, "q_heads", "", "", {2}, {"q"}, "q_h", {{"shape","B,N,N,H,D"}}},
      {OpKind::Reshape, "k_heads", "", "", {3}, {"k"}, "k_h", {{"shape","B,N,N,H,D"}}},
      {OpKind::Reshape, "v_heads", "", "", {4}, {"v"}, "v_h", {{"shape","B,N,N,H,D"}}},
      {OpKind::Transpose, "q_t", "", "", {6}, {"q_h"}, "q_t", {{"dims","0,1,3,2,4"}}},
      {OpKind::Transpose, "k_t", "", "", {7}, {"k_h"}, "k_t", {{"dims","0,1,3,2,4"}}},
      {OpKind::Transpose, "k_tt", "", "", {10}, {"k_t"}, "k_tt", {{"dims","0,1,2,4,3"}}},
      {OpKind::BatchMatMul, "qk", "", "", {9,11}, {"q_t","k_tt"}, "scores", {}},
      {OpKind::Transpose, "tri_bias", "", "", {1}, {"tri"}, "tri_bias", {{"dims","0,3,1,2"}}},
      {OpKind::Reshape, "tri_bias_view", "", "", {13}, {"tri_bias"}, "tri_bias_v", {{"shape","B,1,H,N,N"}}},
      {OpKind::Elementwise, "mask_input", "", "", {}, {"mask"}, "mask_bias", {{"mask_fill","1e9"},{"mask_shape","B,N,1,1,N"}}},
      {OpKind::Add, "mask_add", "", "", {12,15}, {"scores","mask_bias"}, "scores_mask", {}},
      {OpKind::Add, "tri_add", "", "", {16,14}, {"scores_mask","tri_bias_v"}, "scores_bias", {}},
      {OpKind::Softmax, "softmax", "", "", {17}, {"scores_bias"}, "attn", {{"axis","-1"}}},
      {OpKind::Transpose, "v_t", "", "", {8}, {"v_h"}, "v_t", {{"dims","0,1,3,2,4"}}},
      {OpKind::BatchMatMul, "av", "", "", {18,19}, {"attn","v_t"}, "ctx", {}},
      {OpKind::Transpose, "out_t", "", "", {20}, {"ctx"}, "ctx_t", {{"dims","0,1,3,2,4"}}},
      {OpKind::Reshape, "out_flat", "", "", {21}, {"ctx_t"}, "ctx_flat", {{"shape","B,N,N,H*D"}}},
      {OpKind::Reshape, "g_heads", "", "", {5}, {"g"}, "g_h", {{"shape","B,N,N,H,D"}}},
      {OpKind::Elementwise, "sigmoid_g", "", "", {23}, {"g_h"}, "g_sig", {{"fn","sigmoid"}}},
      {OpKind::Mul, "gate", "", "", {22,24}, {"ctx_flat","g_sig"}, "gated", {}},
      {OpKind::Reshape, "gated_flat", "", "", {25}, {"gated"}, "gated_flat", {{"shape","B,N,N,H*D"}}},
      {OpKind::MatMul, "out", "attention_weights", "", {26}, {"gated_flat"}, "pair_tensor_out", {{"out_dim","C"},{"bias","1"}}}};
  } else if (type == "EvoformerSmallStack") {
    t.weight_bindings = {"evoformer_weights"};
    t.inputs = {"pair_tensor", "mask"}; t.outputs = {"pair_tensor_out"};
    t.primitives = {
      {OpKind::LayerNorm, "ln0", "", "", {}, {"pair_tensor"}, "x_norm", {{"normalized_shape","C"}}},
      {OpKind::MatMul, "q", "evoformer_weights", "", {0}, {"x_norm"}, "q", {{"out_dim","C"},{"bias","0"}}},
      {OpKind::MatMul, "k", "evoformer_weights", "", {0}, {"x_norm"}, "k", {{"out_dim","C"},{"bias","0"}}},
      {OpKind::MatMul, "v", "evoformer_weights", "", {0}, {"x_norm"}, "v", {{"out_dim","C"},{"bias","0"}}},
      {OpKind::Reshape, "q_seq", "", "", {1}, {"q"}, "q_seq", {{"shape","B*N,N,C"}}},
      {OpKind::Reshape, "k_seq", "", "", {2}, {"k"}, "k_seq", {{"shape","B*N,N,C"}}},
      {OpKind::Reshape, "v_seq", "", "", {3}, {"v"}, "v_seq", {{"shape","B*N,N,C"}}},
      {OpKind::Transpose, "k_t", "", "", {5}, {"k_seq"}, "k_t", {{"dims","0,2,1"}}},
      {OpKind::BatchMatMul, "qk", "", "", {4,7}, {"q_seq","k_t"}, "score", {}},
      {OpKind::Elementwise, "mask_input", "", "", {}, {"mask"}, "mask_bias", {{"mask_fill","1e9"},{"mask_shape","B*N,N,N"}}},
      {OpKind::Add, "mask_add", "", "", {8,9}, {"score","mask_bias"}, "score_masked", {}},
      {OpKind::Softmax, "softmax", "", "", {10}, {"score_masked"}, "prob", {{"axis","-1"}}},
      {OpKind::BatchMatMul, "pv", "", "", {11,6}, {"prob","v_seq"}, "ctx_flat", {}},
      {OpKind::Reshape, "ctx", "", "", {12}, {"ctx_flat"}, "ctx", {{"shape","B,N,N,C"}}},
      {OpKind::MatMul, "attn_out", "evoformer_weights", "", {13}, {"ctx"}, "a_out", {{"out_dim","C"},{"bias","1"}}},
      {OpKind::Add, "res1", "", "", {14}, {"a_out", "pair_tensor"}, "p1", {}},
      {OpKind::LayerNorm, "ln1", "", "", {15}, {"p1"}, "p2", {{"normalized_shape","C"}}},
      {OpKind::MatMul, "fc1", "evoformer_weights", "", {16}, {"p2"}, "p3", {{"out_dim","Ch"},{"bias","1"}}},
      {OpKind::Elementwise, "relu", "", "", {17}, {"p3"}, "p4", {{"fn","relu"}}},
      {OpKind::MatMul, "fc2", "evoformer_weights", "", {18}, {"p4"}, "p5", {{"out_dim","C"},{"bias","1"}}},
      {OpKind::Add, "res2", "", "", {19,15}, {"p5","p1"}, "pair_tensor_out", {}}};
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
