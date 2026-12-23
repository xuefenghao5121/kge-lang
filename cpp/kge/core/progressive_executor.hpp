#pragma once
// Generic progressive ScenarioPlan interpreter.
// Executes PrimitiveRelation DAGs through registered backend handlers without
// hardcoding a model/module loop. Backends (ACLNN/GE/custom) register handlers
// keyed by "op:role" (or "op"); the interpreter validates the ScenarioPlan,
// resolves dependencies, dispatches primitives in order, and collects outputs.
#include "progressive_relation.hpp"
#include <chrono>
#include <functional>
#include <unordered_map>
#include <vector>

namespace kge::progressive {

struct ExecValue {
  void* data = nullptr;
  std::vector<int64_t> shape;
  size_t bytes = 0;
};

struct ExecStats {
  size_t primitives = 0;
  size_t executed = 0;
  size_t missing_handlers = 0;
  std::vector<uint64_t> order;
  std::vector<std::pair<uint64_t, double>> per_primitive_ms;
};

struct ExecContext {
  std::unordered_map<uint64_t, ExecValue> values;
  const ExecValue* get(uint64_t id) const {
    auto it = values.find(id);
    return it == values.end() ? nullptr : &it->second;
  }
};

using PrimitiveHandler = std::function<ExecValue(const PrimitiveRelation&,
                                                 const std::vector<ExecValue>&,
                                                 ExecContext&)>;

struct ExecResult {
  bool ok = false;
  std::string error;
  ExecStats stats;
  std::unordered_map<uint64_t, ExecValue> outputs;
};

class PrimitiveInterpreter {
 public:
  void register_handler(const std::string& key, PrimitiveHandler h) {
    handlers_[key] = std::move(h);
  }
  void register_op_handler(OpKind op, PrimitiveHandler h) {
    handlers_[std::string(op_name(op))] = std::move(h);
  }
  bool has_handler(const PrimitiveRelation& p) const {
    return find_handler(p) != nullptr;
  }

  ExecResult execute(const ScenarioPlan& plan,
                     const std::unordered_map<uint64_t, ExecValue>& inputs = {}) const {
    ExecResult res;
    auto vr = verify_scenario_plan(plan);
    if (!vr.ok) { res.error = "scenario plan invalid: " + vr.reason; return res; }
    std::unordered_map<uint64_t, PrimitiveRelation> by_id;
    for (const auto& p : plan.primitives) by_id.emplace(p.id, p);
    // Topological order (deps first); cycles/missing deps fail closed.
    std::unordered_map<uint64_t, int> state;  // 0=unseen,1=visiting,2=done
    std::vector<uint64_t> order;
    std::function<bool(uint64_t)> visit = [&](uint64_t id) -> bool {
      auto it = by_id.find(id);
      if (it == by_id.end()) { res.error = "missing primitive dependency"; return false; }
      int& st = state[id];
      if (st == 2) return true;
      if (st == 1) { res.error = "dependency cycle in ScenarioPlan"; return false; }
      st = 1;
      for (uint64_t d : it->second.deps) if (!visit(d)) return false;
      st = 2;
      order.push_back(id);
      return true;
    };
    for (const auto& p : plan.primitives) if (!visit(p.id)) return res;

    ExecContext ctx;
    for (const auto& kv : inputs) ctx.values.emplace(kv.first, kv.second);
    res.stats.primitives = plan.primitives.size();
    res.stats.order = order;
    for (uint64_t id : order) {
      const auto& p = by_id[id];
      auto* handler = find_handler(p);
      if (!handler) {
        ++res.stats.missing_handlers;
        res.error = "missing primitive handler: " + std::string(op_name(p.op)) + ":" + p.role;
        return res;
      }
      std::vector<ExecValue> args;
      for (uint64_t d : p.deps) {
        const auto* v = ctx.get(d);
        if (!v) { res.error = "missing dependency value"; return res; }
        args.push_back(*v);
      }
      auto t0 = std::chrono::steady_clock::now();
      ExecValue out = (*handler)(p, args, ctx);
      auto t1 = std::chrono::steady_clock::now();
      res.stats.per_primitive_ms.emplace_back(
          p.id, std::chrono::duration<double, std::milli>(t1 - t0).count());
      if (!out.data) { res.error = "handler returned null output for " + p.role; return res; }
      out.shape = p.shape;
      ctx.values[id] = out;
      ++res.stats.executed;
    }
    res.ok = true;
    res.outputs = std::move(ctx.values);
    return res;
  }

 private:
  std::unordered_map<std::string, PrimitiveHandler> handlers_;
  const PrimitiveHandler* find_handler(const PrimitiveRelation& p) const {
    auto it = handlers_.find(std::string(op_name(p.op)) + ":" + p.role);
    if (it != handlers_.end()) return &it->second;
    it = handlers_.find(std::string(op_name(p.op)) + ":*");
    if (it != handlers_.end()) return &it->second;
    it = handlers_.find(op_name(p.op));
    return it == handlers_.end() ? nullptr : &it->second;
  }
};

}  // namespace kge::progressive
