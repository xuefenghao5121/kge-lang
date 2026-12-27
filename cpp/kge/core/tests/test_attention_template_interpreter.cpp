#include "progressive_executor.hpp"
#include "progressive_handler_registry.hpp"
#include "ai4s_templates.hpp"
#include <iostream>
int main(){
  using namespace kge::progressive;
  auto tmpl=kge::ai4s::ai4s_template("TriangleAttention");
  RelationModuleInstance in; in.id=1; in.template_type="TriangleAttention"; in.weight_storage=1;
  in.shape={1,59,59,16}; in.write_ids={1};
  ScenarioPlan sp; sp.instances.push_back(in);
  for(auto& p: expand_module_instance(tmpl,in)) sp.primitives.push_back(std::move(p));
  for(size_t i=0;i<sp.primitives.size();++i){RelationGroup g;g.id=i+1;g.primitive_ids={sp.primitives[i].id};g.contract={"t","1","ok",true};sp.groups.push_back(g);}
  HandlerRegistry reg;
  auto mock=[](const PrimitiveRelation& p,const std::vector<ExecValue>&,ExecContext&){ExecValue v;v.data=reinterpret_cast<void*>(static_cast<uintptr_t>(p.id));return v;};
  for(OpKind k:{OpKind::LayerNorm,OpKind::MatMul,OpKind::Reshape,OpKind::Transpose,OpKind::BatchMatMul,OpKind::MaskedSoftmax,OpKind::Add,OpKind::Elementwise}) reg.register_op(k,mock);
  if(!reg.missing_for(sp).empty()){std::cerr<<"missing\n";return 1;}
  PrimitiveInterpreter interp; reg.install(interp); auto res=interp.execute(sp);
  if(!res.ok||res.stats.executed!=17) return 2;
  auto evo=kge::ai4s::ai4s_template("EvoformerSmallStack");
  RelationModuleInstance ie;ie.id=1;ie.template_type="EvoformerSmallStack";ie.weight_storage=1;ie.shape={1,59,59,16};ie.write_ids={1};
  ScenarioPlan ep;ep.instances.push_back(ie);for(auto& p:expand_module_instance(evo,ie))ep.primitives.push_back(std::move(p));
  for(size_t i=0;i<ep.primitives.size();++i){RelationGroup g;g.id=i+1;g.primitive_ids={ep.primitives[i].id};g.contract={"t","1","ok",true};ep.groups.push_back(g);}
  HandlerRegistry reg2; for(OpKind k:{OpKind::LayerNorm,OpKind::MatMul,OpKind::Reshape,OpKind::Transpose,OpKind::Softmax,OpKind::BatchMatMul,OpKind::Add,OpKind::Elementwise}) reg2.register_op(k,mock);
  PrimitiveInterpreter interp2; reg2.install(interp2); auto r2=interp2.execute(ep);
  if(!r2.ok||r2.stats.executed!=19) return 3;
  std::cout<<"PASS attention template interpreter: TriangleAttention=17 EvoformerSmallStack=19\n";return 0;
}
