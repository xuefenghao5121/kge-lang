#include "progressive_executor.hpp"
#include "ai4s_templates.hpp"
#include <iostream>
int main() {
  using namespace kge::progressive;
  // GNO template ScenarioPlan with 7 primitives and dependency DAG.
  auto tmpl = kge::ai4s::ai4s_template("GNOBlock");
  RelationModuleInstance in;
  in.id = 1; in.template_type = "GNOBlock"; in.weight_storage = 1;
  in.shape = {16, 8}; in.write_ids = {1}; in.reducer = "sum";
  ScenarioPlan sp;
  sp.instances.push_back(in);
  for (auto& p : expand_module_instance(tmpl, in)) sp.primitives.push_back(std::move(p));
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    RelationGroup g; g.id = i + 1; g.primitive_ids = {sp.primitives[i].id};
    g.contract = {"test", "single", "ok", true}; sp.groups.push_back(g);
  }
  PrimitiveInterpreter interp;
  auto mock = [](const PrimitiveRelation& p, const std::vector<ExecValue>& args, ExecContext&) {
    ExecValue v; v.data = reinterpret_cast<void*>(static_cast<uintptr_t>(p.id + 0x1000));
    v.shape = p.shape; v.bytes = 8; (void)args; return v;
  };
  interp.register_handler("Gather:neighbor_gather", mock);
  interp.register_handler("MatMul:mlp0", mock);
  interp.register_handler("Silu:silu0", mock);
  interp.register_handler("MatMul:mlp1", mock);
  interp.register_handler("Silu:silu1", mock);
  interp.register_handler("Mul:gate", mock);
  interp.register_handler("SegmentReduce:segment_reduce", mock);
  auto res = interp.execute(sp);
  bool has_attrs = false;
  for (const auto& p : sp.primitives) if (p.op == OpKind::SegmentReduce && p.attrs.count("axis")) has_attrs = true;
  if (!has_attrs) { std::cerr << "primitive attrs missing\n"; return 5; }
  if (!res.ok || res.stats.executed != 7 || res.stats.order.size() != 7) {
    std::cerr << "execute failed: " << res.error << "\n"; return 1;
  }
  // Missing handler must fail closed.
  PrimitiveInterpreter empty;
  auto bad = empty.execute(sp);
  if (bad.ok || bad.stats.missing_handlers == 0) return 2;
  // Wildcard handler registration and per-primitive timing.
  PrimitiveInterpreter wild;
  auto mock2 = [](const PrimitiveRelation& p, const std::vector<ExecValue>&, ExecContext&) {
    ExecValue v; v.data = reinterpret_cast<void*>(static_cast<uintptr_t>(p.id)); return v;
  };
  wild.register_handler("MatMul:*", mock2);
  wild.register_handler("Silu:*", mock2);
  wild.register_handler("Mul:*", mock2);
  wild.register_handler("Gather:*", mock2);
  wild.register_handler("SegmentReduce:*", mock2);
  auto wr = wild.execute(sp);
  if (!wr.ok || wr.stats.per_primitive_ms.size() != 7) return 3;
  // Missing dependency must fail closed after plan verification (construct bad plan manually).
  ScenarioPlan badp = sp;
  badp.primitives[0].deps = {999999};
  PrimitiveInterpreter dummy;
  auto br = dummy.execute(badp);
  if (br.ok) return 4;
  std::cout << "PASS progressive primitive interpreter: executed=" << res.stats.executed
            << " order=" << res.stats.order.size() << " missing_handler_fail_closed=1 wildcard_ok=1\n";
  return 0;
}
