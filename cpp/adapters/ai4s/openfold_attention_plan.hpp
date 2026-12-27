#pragma once
// Work package 1: concrete TriangleAttention instance -> ScenarioPlan.
#include "ai4s_templates.hpp"
#include <stdexcept>
#include <string>
#include <vector>
namespace kge::ai4s {

inline kge::progressive::ScenarioPlan build_triangle_attention_scenario(
    int B, int H, int N, int D, int C, uint64_t weight_storage = 1) {
  using namespace kge::progressive;
  auto tmpl = ai4s_template("TriangleAttention");
  RelationModuleInstance in;
  in.id = 1;
  in.template_type = "TriangleAttention";
  in.weight_storage = weight_storage;
  in.dtype = 1; in.layout = 0;
  in.shape = {B, N, N, C};
  in.write_ids = {1};
  auto prims = expand_module_instance(tmpl, in);
  // Specialize shapes per primitive role for concrete attention instance.
  for (auto& p : prims) {
    if (p.role == "q_heads" || p.role == "k_heads" || p.role == "v_heads")
      p.shape = {B, H, N, D};
    else if (p.role == "q_t" || p.role == "v_t")
      p.shape = {B, H, N, D};
    else if (p.role == "k_t")
      p.shape = {B, H, D, N};
    else if (p.role == "qk" || p.role == "softmax" || p.role == "attn" || p.role == "av")
      p.shape = {B, H, N, N};
    else if (p.role == "ctx_h")
      p.shape = {B, H, N, D};
    else if (p.role == "mask_input" || p.role == "mask_tensor")
      p.shape = {B, N, N};
    else
      p.shape = {B, N, N, C};
  }
  ScenarioPlan sp;
  sp.instances.push_back(in);
  for (auto& p : prims) sp.primitives.push_back(std::move(p));
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    RelationGroup g; g.id = i + 1; g.primitive_ids = {sp.primitives[i].id};
    g.group_key = sp.primitives[i].template_type + ":" + sp.primitives[i].role;
    g.contract = {"attention primitive group", "single", "formed from TriangleAttentionTemplate", true};
    sp.groups.push_back(std::move(g));
  }
  sp.plan_contract = {"TriangleAttention concrete ScenarioPlan",
                      "B/H/N/D/C specialized primitive shapes",
                      "ready for interpreter handler binding", true};
  auto vr = verify_scenario_plan(sp);
  if (!vr.ok) throw std::invalid_argument("TriangleAttention plan invalid: " + vr.reason);
  return sp;
}


inline kge::progressive::ScenarioPlan build_openfold_triangle_attention_scenario(
    int B, int H, int N, int D, int C, uint64_t weight_storage = 1) {
  using namespace kge::progressive;
  auto tmpl = ai4s_template("OpenFoldTriangleAttention");
  RelationModuleInstance in;
  in.id = 1; in.template_type = "OpenFoldTriangleAttention";
  in.weight_storage = weight_storage; in.dtype = 1; in.layout = 0;
  in.shape = {B, N, N, C}; in.write_ids = {1};
  auto prims = expand_module_instance(tmpl, in);
  for (auto& p : prims) {
    if (p.role == "q_heads" || p.role == "k_heads" || p.role == "v_heads" || p.role == "g_heads")
      p.shape = {B, N, N, H, D};
    else if (p.role == "q_t" || p.role == "k_t" || p.role == "v_t" || p.role == "out_t")
      p.shape = {B, N, H, N, D};
    else if (p.role == "k_tt") p.shape = {B, N, H, D, N};
    else if (p.role == "qk" || p.role == "mask_add" || p.role == "tri_add" || p.role == "softmax" || p.role == "attn")
      p.shape = {B, N, H, N, N};
    else if (p.role == "av" || p.role == "ctx" || p.role == "ctx_t" || p.role == "gated" || p.role == "out_flat" || p.role == "gated_flat")
      p.shape = {B, N, H, N, D};
    else if (p.role == "tri") p.shape = {B, N, N, H};
    else if (p.role == "tri_bias") p.shape = {B, H, N, N};
    else if (p.role == "tri_bias_view") p.shape = {B, 1, H, N, N};
    else if (p.role == "mask_input") p.shape = {B, N, 1, 1, N};
    else if (p.role == "g_heads" || p.role == "g_sig")
      p.shape = {B, N, N, H, D};
    else if (p.role == "out") p.shape = {B, N, N, C};
    else p.shape = {B, N, N, C};
  }
  ScenarioPlan sp; sp.instances.push_back(in);
  for (auto& p : prims) sp.primitives.push_back(std::move(p));
  for (size_t i=0;i<sp.primitives.size();++i) {
    RelationGroup g; g.id=i+1; g.primitive_ids={sp.primitives[i].id};
    g.group_key=sp.primitives[i].template_type+":"+sp.primitives[i].role;
    g.contract={"attention primitive group","single","formed from OpenFoldTriangleAttentionTemplate",true};
    sp.groups.push_back(std::move(g));
  }
  sp.plan_contract={"OpenFold TriangleAttention concrete ScenarioPlan","B/H/N/D/C specialized shapes","ready for interpreter handler binding",true};
  auto vr=verify_scenario_plan(sp);
  if(!vr.ok) throw std::invalid_argument("OpenFold TriangleAttention plan invalid: "+vr.reason);
  return sp;
}


inline kge::progressive::ScenarioPlan build_evoformer_small_stack_scenario(
    int B, int N, int C, int Ch, uint64_t weight_storage = 1) {
  using namespace kge::progressive;
  auto tmpl = ai4s_template("EvoformerSmallStack");
  RelationModuleInstance in;
  in.id=1; in.template_type="EvoformerSmallStack"; in.weight_storage=weight_storage;
  in.dtype=1; in.layout=0; in.shape={B,N,N,C}; in.write_ids={1};
  auto prims=expand_module_instance(tmpl,in);
  for(auto& p:prims){
    const auto& r=p.role;
    if(r=="q_seq"||r=="k_seq"||r=="v_seq") p.shape={B*N,N,C};
    else if(r=="k_t") p.shape={B*N,C,N};
    else if(r=="qk"||r=="softmax"||r=="mask_input"||r=="mask_add") p.shape={B*N,N,N};
    else if(r=="pv") p.shape={B*N,N,C};
    else if(r=="fc1"||r=="fc2"||r=="relu") p.shape={B,N,N,Ch};
    else p.shape={B,N,N,C};
  }
  ScenarioPlan sp; sp.instances.push_back(in);
  for(auto& p:prims) sp.primitives.push_back(std::move(p));
  for(size_t i=0;i<sp.primitives.size();++i){
    RelationGroup g;g.id=i+1;g.primitive_ids={sp.primitives[i].id};
    g.group_key=sp.primitives[i].template_type+":"+sp.primitives[i].role;
    g.contract={"evoformer primitive group","single","formed from EvoformerSmallStack template",true};
    sp.groups.push_back(std::move(g));
  }
  sp.plan_contract={"EvoformerSmallStack concrete ScenarioPlan","B/N/C/Ch specialized shapes","ready for interpreter handler binding",true};
  auto vr=verify_scenario_plan(sp); if(!vr.ok) throw std::invalid_argument("EvoformerSmallStack plan invalid: "+vr.reason);
  return sp;
}

}  // namespace kge::ai4s
