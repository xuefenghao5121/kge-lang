#include "relation_rewrite.hpp"
#include "execution_schedule.hpp"
#include <iostream>

int main() {
  kge::moe::ExecutionPlan p;
  p.tokens = 4; p.relations = 2;
  kge::moe::Group g0; g0.expert = 0; g0.reads = {0, 1}; g0.writes = {0, 1};
  kge::moe::Group g1; g1.expert = 0; g1.reads = {2, 3}; g1.writes = {2, 3};
  p.groups = {g0, g1};
  kge::moe::RewriteStats st;
  auto r = kge::moe::rewrite_execution_plan(p, {}, &st);
  if (r.groups.size() != 1 || r.groups[0].reads.size() != 4 || !st.verified || !r.rewrite_verified) {
    std::cerr << "rewrite verify failed\n"; return 1;
  }
  kge::moe::IncrementalGroupCache cache;
  kge::moe::IncrementalGroupCache::Stats ist;
  auto r2 = cache.reuse_with_previous(r, r, &ist);
  if (ist.reused_groups != 1 || ist.new_groups != 0 || r2.groups.size() != 1) {
    std::cerr << "incremental cache failed\n"; return 1;
  }
  auto sched = kge::moe::build_schedule(r, 1536, 4, true, 2);
  auto js = kge::moe::schedule_to_json(sched);
  if (!sched.verified || sched.workspace_bytes != sched.peak_bytes || js.find("workspace_bytes") == std::string::npos) {
    std::cerr << "schedule verification failed\n"; return 1;
  }
  kge::moe::ExecutionPlan pm; pm.tokens = 4; pm.relations = 2;
  kge::moe::Group a; a.expert = 0; a.reads = {0}; a.writes = {0};
  kge::moe::Group b; b.expert = 1; b.reads = {1}; b.writes = {1};
  pm.groups = {a, b};
  auto r3 = kge::moe::rewrite_execution_plan(pm);
  auto sm = kge::moe::build_schedule(r3, 1536, 4, true, 1);
  if (!sm.verified || sm.events.empty() || sm.join_events != 1) { std::cerr << "event schedule failed\n"; return 1; }
  std::cout << "PASS rewrite_verified=1 incremental_reused=1 schedule_verified=1 events="
            << sched.events.size() << " workspace_bytes=" << sched.workspace_bytes << "\n";
  return 0;
}
