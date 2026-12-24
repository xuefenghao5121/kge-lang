#include "progressive_handler_registry.hpp"
#include "ai4s_templates.hpp"
#include <iostream>
int main() {
  using namespace kge::progressive;
  auto tmpl = kge::ai4s::ai4s_template("GNOBlock");
  RelationModuleInstance in;
  in.id = 1; in.template_type = "GNOBlock"; in.weight_storage = 1;
  in.shape = {8, 8}; in.write_ids = {1};
  ScenarioPlan sp; sp.instances.push_back(in);
  for (auto& p : expand_module_instance(tmpl, in)) sp.primitives.push_back(std::move(p));
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    RelationGroup g; g.id = i + 1; g.primitive_ids = {sp.primitives[i].id};
    g.contract = {"t", "1", "ok", true}; sp.groups.push_back(g);
  }
  HandlerRegistry reg;
  auto h = [](const PrimitiveRelation& p, const std::vector<ExecValue>&, ExecContext&) {
    ExecValue v; v.data = reinterpret_cast<void*>(static_cast<uintptr_t>(p.id)); return v;
  };
  reg.register_role(OpKind::Gather, "neighbor_gather", h);
  reg.register_role(OpKind::MatMul, "mlp0", h);
  reg.register_role(OpKind::Silu, "silu0", h);
  reg.register_role(OpKind::MatMul, "mlp1", h);
  reg.register_role(OpKind::Silu, "silu1", h);
  reg.register_role(OpKind::Mul, "gate", h);
  reg.register_role(OpKind::SegmentReduce, "segment_reduce", h);
  if (!reg.missing_for(sp).empty()) return 1;
  PrimitiveInterpreter interp; reg.install(interp);
  auto res = interp.execute(sp);
  if (!res.ok || res.stats.executed != 7) return 2;
  HandlerRegistry empty;
  if (empty.missing_for(sp).size() != 7) return 3;
  std::cout << "PASS handler registry: entries=" << reg.size()
            << " executed=" << res.stats.executed << " missing_detected=7\n";
  return 0;
}
