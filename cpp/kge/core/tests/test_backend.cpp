#include "backend.hpp"
#include "execution_schedule.hpp"
#include "policy_profile.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main() {
  using namespace kge::backend;
  Registry reg;
  Request r;
  r.preferred = Kind::GE; r.op = "matmul"; r.dtype = "bf16"; r.rows = 1024;
  auto cap = reg.select(r, Kind::Aclnn);
  assert(cap.ok && cap.chosen == Kind::Aclnn);
  assert(cap.reason.find("fallback_aclnn") != std::string::npos);
  Request g; g.preferred = Kind::GE; g.op = "matmul"; g.dtype = "fp32";
  cap = reg.select(g, Kind::Aclnn);
  assert(cap.ok && cap.chosen == Kind::GE);
  Request bad; bad.preferred = Kind::Aclnn; bad.op = "unknown_op"; bad.dtype = "bf16";
  cap = reg.select(bad, Kind::GE);
  assert(!cap.ok && cap.reason.find("no_capable_backend") != std::string::npos);

  ArtifactCache<std::shared_ptr<int>> cache(true, 2, 128);
  auto mk = [](int v) { return std::make_shared<int>(v); };
  ArtifactKey k1; k1.plan_hash = 1; k1.route_version = 1;
  ArtifactKey k2; k2.plan_hash = 2;
  ArtifactKey k3; k3.plan_hash = 3;
  std::shared_ptr<int> out;
  cache.put(k1, mk(11), 32);
  cache.put(k2, mk(22), 32);
  assert(cache.get(k1, out) && *out == 11);
  cache.put(k3, mk(33), 32);
  assert(cache.stats().evictions == 1);
  assert(!cache.get(k2, out));
  assert(cache.stats().entries == 2 && cache.stats().bytes == 64);
  assert(cache.invalidate(k1));
  assert(cache.stats().invalidations == 1);
  cache.put(k3, mk(333), 256);
  assert(cache.stats().oversized == 1);

  std::vector<float> a{1.f, 2.f, 3.f}, b{1.f, 2.f, 3.0001f};
  auto d = differential_check(a.data(), b.data(), a.size(), 0.01f);
  assert(d.ok && d.compared == 3);
  b[2] = 9.f;
  d = differential_check(a.data(), b.data(), a.size(), 0.01f);
  assert(!d.ok && d.mismatches == 1);

  std::vector<uint16_t> ba{0x3f80, 0x4000}, bb{0x3f80, 0x4001};
  auto bd = differential_check(ba.data(), bb.data(), ba.size(), 0.05, true);
  assert(bd.ok);

  kge::moe::ExecutionPlan plan;
  plan.tokens = 8; plan.relations = 2;
  plan.groups.resize(2);
  plan.groups[0].expert = 0; plan.groups[0].reads = {0,1,2}; plan.groups[0].writes = {0,1,2};
  plan.groups[1].expert = 1; plan.groups[1].reads = {3,4}; plan.groups[1].writes = {3,4};
  auto sched = kge::moe::build_schedule(plan, 16, 2, true);
  assert(sched.slots.size() == 2);
  assert(sched.groups.size() == 2 && sched.groups[0].rows == 3 && sched.groups[1].rows == 2);
  assert(sched.peak_rows == 3);
  auto sched2 = kge::moe::build_schedule(plan, 16, 2, true);
  assert(sched.fingerprint == sched2.fingerprint);
  auto sched_ms = kge::moe::build_schedule(plan, 16, 2, true, 2);
  assert(sched_ms.stream_count == 2 && sched_ms.groups[1].stream == 1);
  auto sched_ms2 = kge::moe::build_schedule(plan, 16, 2, true, 2);
  assert(sched_ms.fingerprint == sched_ms2.fingerprint);
  auto dot = kge::moe::plan_to_dot(plan, &sched);
  assert(dot.find("group 0") != std::string::npos && dot.find("g0 -> g1") != std::string::npos);
  auto js = kge::moe::plan_to_json(plan, sched);
  assert(js.find("schedule") != std::string::npos && js.find("slot") != std::string::npos);

  // plan-level async executor: all launches before one sync, then D2H/scatter.
  kge::moe::ExecutionPlan ap;
  ap.tokens = 3; ap.relations = 2;
  ap.groups.resize(2);
  ap.groups[0].expert = 0; ap.groups[0].reads = {0, 2}; ap.groups[0].writes = {0, 2};
  ap.groups[1].expert = 1; ap.groups[1].reads = {1}; ap.groups[1].writes = {1};
  std::vector<uint16_t> in{1, 2, 3, 4, 5, 6};
  kge::moe::ExecutionWorkspace<uint16_t> ws;
  kge::moe::ExecutionStats st;
  std::vector<std::vector<uint16_t>> dev(2);
  int events = 0;
  auto& aout = kge::moe::execute_with_workspace_async(
      ap, in, 2,
      [&](size_t gi, int expert, size_t rows, const uint16_t* src) {
        assert(events == static_cast<int>(gi));
        dev[expert].assign(src, src + rows * 2);
        ++events;
      },
      [&]() { assert(events == 2); ++events; },
      [&](size_t, int expert, size_t rows, uint16_t* dst) {
        assert(events >= 3);
        for (size_t i = 0; i < rows * 2; ++i) dst[i] = static_cast<uint16_t>(dev[expert][i] + 10);
      },
      st, ws);
  assert(events == 3 && st.submissions == 2 && st.rows == 3);
  assert(aout == (std::vector<uint16_t>{11, 12, 13, 14, 15, 16}));

  // backend-aware cost model / lowering / budget / disk cache
  Request cm_req; cm_req.preferred = Kind::GE; cm_req.op = "matmul"; cm_req.dtype = "fp32";
  BackendCostModel cm;
  cm.reuse_count = 1;
  auto choice = choose_backend(reg, cm_req, cm, false);
  assert(choice.ok && choice.kind == Kind::Aclnn && choice.reason == "aclnn_cheaper");
  cm.reuse_count = 100000;
  auto choice2 = choose_backend(reg, cm_req, cm, true);
  assert(choice2.ok && choice2.kind == Kind::GE);
  auto budget = check_backend_budget(1024, 512, 512);
  assert(budget.within_budget);
  auto over = check_backend_budget(1024, 512, 513);
  assert(!over.within_budget && over.reason == "backend_artifacts_exceed_budget");
  auto bp = lower_backend_plan(plan, sched, Kind::Aclnn);
  assert(bp.version == 1 && bp.commands.size() == 2 && bp.commands[0].slot == sched.groups[0].buffer_slot);
  auto bpj = backend_plan_to_json(bp);
  auto bpd = backend_plan_to_dot(bp);
  assert(bpj.find("commands") != std::string::npos && bpd.find("BackendPlan") != std::string::npos);
  DiskArtifactCache dc("/tmp/kge_backend_cache_test");
  std::error_code ec; std::filesystem::remove_all("/tmp/kge_backend_cache_test", ec);
  ArtifactKey dk; dk.backend = Kind::GE; dk.plan_hash = 42;
  std::string got;
  assert(!dc.get(dk, got));
  assert(dc.put(dk, bpj));
  assert(dc.get(dk, got) && got == bpj);
  assert(dc.hits() == 1 && dc.misses() == 1);
  std::filesystem::remove_all("/tmp/kge_backend_cache_test", ec);
  {
    std::ofstream pf("/tmp/kge_policy_test.profile");
    pf << "# test profile\nplanner_threads = 4\ncost_shared_group_rows=128\nbackend=aclnn\ncost_parallel_gain_margin=0.9\n";
  }
  auto pm = kge::policy::load_profile("/tmp/kge_policy_test.profile");
  assert(kge::policy::get_i64(pm, "planner_threads", 8) == 4);
  assert(kge::policy::get_u64(pm, "cost_shared_group_rows", 256) == 128);
  assert(kge::policy::get_str(pm, "backend", "auto") == "aclnn");
  assert(std::abs(kge::policy::get_f64(pm, "cost_parallel_gain_margin", 0.95) - 0.9) < 1e-9);
  std::remove("/tmp/kge_policy_test.profile");
  std::cout << "PASS: backend capability, artifact cache, differential check, schedule, async executor, plan dump, cost/lowering/budget, policy profile\n";
  return 0;
}
