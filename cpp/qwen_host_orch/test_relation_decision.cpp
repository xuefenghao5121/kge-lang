#include "relation_decision.hpp"
#include "plan_cache.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace kge::decision;

static void require(bool ok, int line) {
  if (!ok) throw std::runtime_error("relation decision test failed at line " + std::to_string(line));
}
#define require(x) require((x), __LINE__)

template <class F>
static void rejects_impl(F f, int line) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid plan or input accepted at line " + std::to_string(line));
}
#define rejects(x) rejects_impl((x), __LINE__)

static WeightKey weight(uint64_t storage, int64_t K, int64_t N, int64_t offset = 0) {
  WeightKey w;
  w.storage = storage;
  w.offset = offset;
  w.K = K;
  w.N = N;
  w.dtype = 1;
  w.layout = 0;
  return w;
}

static KVKey kvkey(uint64_t storage, int64_t len, int64_t row_bytes = 8,
                   bool associative = true, ReduceOp op = ReduceOp::Sum) {
  KVKey k;
  k.storage = storage;
  k.rows = len;
  k.width = 16;
  k.row_bytes = row_bytes;
  k.dtype = 1;
  k.stride = row_bytes;
  k.reducer = op;
  k.associative = associative;
  k.commutative = true;
  return k;
}

static Relation dense_rel(size_t id, WeightKey w, int64_t rows, int op = 0,
                          std::vector<size_t> deps = {}) {
  Relation r;
  r.id = id;
  r.kind = Kind::Dense;
  r.op = op;
  r.weight = w;
  r.rows = rows;
  r.deps = std::move(deps);
  return r;
}

static Relation kv_rel(size_t id, KVKey k, std::vector<int32_t> indices,
                       std::vector<size_t> deps = {}) {
  Relation r;
  r.id = id;
  r.kind = Kind::SparseKV;
  r.kv = k;
  r.indices = std::move(indices);
  r.output_id = id + 1000;
  r.deps = std::move(deps);
  return r;
}

static std::vector<int32_t> range_indices(int32_t start, int32_t count, int32_t stride = 1) {
  std::vector<int32_t> v(static_cast<size_t>(count));
  for (int32_t i = 0; i < count; ++i) v[static_cast<size_t>(i)] = start + i * stride;
  return v;
}

static void verify_rejects(const std::vector<Relation>& rels, const DecisionPlan& plan,
                           const Options& opt, const char* what) {
  try {
    verify_plan(rels, plan, opt);
  } catch (const std::invalid_argument&) {
    (void)what;
    return;
  }
  throw std::runtime_error(std::string("bad plan accepted: ") + what + " line " + std::to_string(__LINE__));
}

static void dense_tests() {
  Options opt;
  std::vector<Relation> rels;
  for (int e = 0; e < 4; ++e)
    for (size_t r = 0; r < 25; ++r)
      rels.push_back(dense_rel(static_cast<size_t>(e * 25 + r) + 1,
                               weight(static_cast<uint64_t>(e + 1), 16, 32), 40,
                               e));
  auto plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.dense_relations == 100);
  require(plan.stats.dense_groups == 4);
  require(plan.stats.weight_views == 4);
  require(plan.stats.weight_storages == 4);
  require(plan.stats.weight_reuses == 96);
  require(plan.groups.size() == 4);

  rels.clear();
  for (size_t i = 1; i <= 64; ++i)
    rels.push_back(dense_rel(i, weight(100, 16, 32), 8));
  plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.dense_groups == 1);
  require(plan.stats.weight_views == 1);
  require(plan.stats.weight_reuses == 63);
  require(plan.groups[0].rows == 512);

  Options capped;
  capped.row_limit = 128;
  plan = decide(rels, capped);
  verify_plan(rels, plan, capped);
  require(plan.stats.dense_groups == 4);
  require(plan.groups.size() == 4);
  for (const auto& g : plan.groups) require(g.rows <= 128);

  rels.clear();
  rels.push_back(dense_rel(1, weight(200, 16, 32, 0), 10));
  rels.push_back(dense_rel(2, weight(200, 16, 64, 0), 10));
  rels.push_back(dense_rel(3, weight(200, 8, 32, 1024), 10));
  plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.dense_groups == 3);
  require(plan.stats.weight_views == 3);
  require(plan.stats.weight_storages == 1);
  require(plan.stats.weight_reuses == 0);

  rels.clear();
  for (size_t i = 1; i <= 30; ++i)
    rels.push_back(dense_rel(i, weight(300, 16, 32), 10, static_cast<int>(i % 3)));
  plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.dense_groups == 3);
}

static void kv_tests() {
  Options opt;
  opt.min_kv_rows = 256;
  opt.min_overlap = 0.25;
  opt.shared_budget = 1u << 20;
  opt.collect_diagnostics = true;
  const auto k = kvkey(1, 8192, 8);

  std::vector<Relation> rels;
  auto ids = range_indices(0, 512, 2);
  for (size_t i = 1; i <= 8; ++i) rels.push_back(kv_rel(i, k, ids));
  auto plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.kv_shared_groups == 1 && plan.stats.kv_direct_groups == 0);
  require(plan.groups.size() == 1);
  require(plan.groups[0].kv_shared);
  require(plan.groups[0].read_rows == 512);
  require(plan.groups[0].rows == 4096);
  require(plan.groups[0].inverse.size() == 4096);

  rels.clear();
  for (size_t i = 1; i <= 4; ++i)
    rels.push_back(kv_rel(i, k, range_indices(static_cast<int32_t>((i - 1) * 512), 512)));
  plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.kv_shared_groups == 0 && plan.stats.kv_direct_groups == 4);
  require(plan.stats.kv_direct_rows == 2048);
  require(plan.groups.size() == 4);

  rels.clear();
  rels.push_back(kv_rel(1, k, range_indices(0, 512)));
  rels.push_back(kv_rel(2, k, range_indices(256, 512)));
  plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.kv_shared_groups == 1);
  require(plan.groups[0].read_rows == 768);
  Options strict = opt;
  strict.min_overlap = 0.30;
  plan = decide(rels, strict);
  verify_plan(rels, plan, strict);
  require(plan.stats.kv_shared_groups == 0);
  require(plan.stats.kv_direct_groups == 2);

  rels.clear();
  for (size_t i = 1; i <= 4; ++i) rels.push_back(kv_rel(i, k, ids));
  plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.kv_shared_groups == 1);
  Options tight = opt;
  tight.shared_budget = 4096;
  plan = decide(rels, tight);
  verify_plan(rels, plan, tight);
  require(plan.stats.kv_shared_groups == 0);

  plan = decide(rels, opt);
  auto non_assoc = rels;
  for (auto& r : non_assoc) r.kv.associative = false;
  auto non_assoc_plan = decide(non_assoc, opt);
  verify_plan(non_assoc, non_assoc_plan, opt);
  require(non_assoc_plan.stats.kv_shared_groups == 0);
  require(non_assoc_plan.stats.kv_direct_groups == 4);
  require(non_assoc_plan.stats.fallback_non_associative > 0);
  auto non_det = rels;
  for (auto& r : non_det) r.kv.deterministic = false;
  auto non_det_plan = decide(non_det, opt);
  verify_plan(non_det, non_det_plan, opt);
  require(non_det_plan.stats.kv_shared_groups == 0);
  require(non_det_plan.stats.kv_direct_groups == 4);
  require(non_det_plan.stats.fallback_non_deterministic > 0);
  auto explain = explain_decision(plan);
  require(explain.find("kv_shared") != std::string::npos &&
          explain.find("timing") != std::string::npos);
  auto snap_a = rels;
  auto snap_b = rels;
  for (auto& r : snap_a) r.kv.snapshot_version = 1;
  for (auto& r : snap_b) r.kv.snapshot_version = 2;
  snap_a.insert(snap_a.end(), snap_b.begin(), snap_b.end());
  for (size_t i = 0; i < snap_a.size(); ++i) {
    snap_a[i].id = i + 1;
    snap_a[i].output_id = 2000 + i;
  }
  auto snap_plan = decide(snap_a, opt);
  verify_plan(snap_a, snap_plan, opt);
  require(snap_plan.stats.kv_shared_groups == 2);
  require(snap_plan.groups.size() == 2);
  require(snap_plan.groups[0].key.kv.snapshot_version !=
          snap_plan.groups[1].key.kv.snapshot_version);

  rels.clear();
  for (size_t i = 1; i <= 4; ++i) rels.push_back(kv_rel(i, k, range_indices(0, 512)));
  for (size_t i = 5; i <= 8; ++i)
    rels.push_back(kv_rel(i, k, range_indices(2048, 512)));
  plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.kv_shared_groups == 2);
  require(plan.stats.kv_shared_rows == 1024);
  require(plan.stats.kv_output_rows == 4096);
}

static void kv_strategy_tests() {
  Options opt;
  opt.min_kv_rows = 256;
  opt.min_overlap = 0.25;
  opt.shared_budget = 4u << 20;
  opt.collect_diagnostics = true;
  const auto k = kvkey(11, 8192, 8);
  const auto ids = range_indices(0, 512, 2);
  std::vector<Relation> rels;
  for (size_t i = 1; i <= 8; ++i) rels.push_back(kv_rel(i, k, ids));

  Options direct_opt = opt;
  direct_opt.kv_strategy = KvStrategy::Direct;
  auto direct_plan = decide(rels, direct_opt);
  verify_plan(rels, direct_plan, direct_opt);
  require(direct_plan.stats.kv_direct_groups == 8);
  require(direct_plan.stats.kv_tiled_groups == 0);
  for (const auto& g : direct_plan.groups) {
    require(g.reason == GroupReason::KvDirectForced && !g.kv_shared);
  }
  require(std::string(direct_plan.stats.kv_strategy_reason) == "kv_direct");

  Options shared_opt = opt;
  shared_opt.kv_strategy = KvStrategy::SharedUnion;
  shared_opt.min_kv_rows = 1000000;
  auto shared_plan = decide(rels, shared_opt);
  verify_plan(rels, shared_plan, shared_opt);
  require(shared_plan.stats.kv_shared_groups == 1 && shared_plan.groups.size() == 1);
  require(shared_plan.groups[0].reason == GroupReason::KvSharedUnion);
  require(shared_plan.groups[0].read_rows == 512 && shared_plan.groups[0].rows == 4096);

  Options tiled_opt = opt;
  tiled_opt.kv_strategy = KvStrategy::TiledUnion;
  tiled_opt.kv_tile_relations = 2;
  auto tiled_plan = decide(rels, tiled_opt);
  verify_plan(rels, tiled_plan, tiled_opt);
  require(tiled_plan.stats.kv_tiled_groups == 4);
  require(tiled_plan.stats.kv_direct_groups == 0);
  require(tiled_plan.groups.size() == 4);
  size_t read_rows = 0;
  for (const auto& g : tiled_plan.groups) {
    require(g.reason == GroupReason::KvTiledUnion && g.kv_shared);
    require(g.read_rows == 512 && g.rows == 1024);
    read_rows += g.read_rows;
  }
  require(read_rows == 2048);
  require(std::string(tiled_plan.stats.kv_strategy_reason) == "kv_tiled_union");

  std::vector<Relation> disjoint;
  disjoint.push_back(kv_rel(1, k, range_indices(0, 512)));
  disjoint.push_back(kv_rel(2, k, range_indices(1024, 512)));
  Options tiled_disjoint = tiled_opt;
  auto disjoint_plan = decide(disjoint, tiled_disjoint);
  verify_plan(disjoint, disjoint_plan, tiled_disjoint);
  require(disjoint_plan.stats.kv_direct_groups == 2);
  require(disjoint_plan.stats.fallback_low_overlap > 0);

  auto non_assoc = rels;
  for (auto& r : non_assoc) r.kv.associative = false;
  auto non_assoc_plan = decide(non_assoc, shared_opt);
  verify_plan(non_assoc, non_assoc_plan, shared_opt);
  require(non_assoc_plan.stats.kv_direct_groups == 8);
  require(non_assoc_plan.stats.fallback_non_associative > 0);
  require(non_assoc_plan.groups[0].reason == GroupReason::KvFallbackNonAssociative);

  kge::moe::ThreadPool pool(4);
  Options ptiled = tiled_opt;
  ptiled.workers = 4;
  ptiled.pool = &pool;
  auto ptiled_plan = decide(rels, ptiled);
  verify_plan(rels, ptiled_plan, ptiled);
  require(decision_plan_equivalent(tiled_plan, ptiled_plan));
  Options pshared = shared_opt;
  pshared.workers = 4;
  pshared.pool = &pool;
  auto pshared_plan = decide(rels, pshared);
  verify_plan(rels, pshared_plan, pshared);
  require(decision_plan_equivalent(shared_plan, pshared_plan));
}

static void dependency_tests() {
  Options opt;
  const auto w = weight(400, 16, 32);
  std::vector<Relation> rels;
  rels.push_back(dense_rel(1, w, 8));
  rels.push_back(dense_rel(2, w, 8));
  rels.push_back(dense_rel(3, w, 8, 0, {1}));
  rels.push_back(dense_rel(4, w, 8, 0, {3}));
  auto plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.stats.dense_groups == 3);
  require(plan.relation_first_group[0] == plan.relation_first_group[1]);
  require(plan.relation_last_group[0] < plan.relation_first_group[2]);
  require(plan.relation_last_group[2] < plan.relation_first_group[3]);

  auto cyclic = rels;
  cyclic[0].deps = {4};
  rejects([&] { decide(cyclic, opt); });
  auto unknown = rels;
  unknown[0].deps = {99};
  rejects([&] { decide(unknown, opt); });
  auto self = rels;
  self[0].deps = {1};
  rejects([&] { decide(self, opt); });
  auto duplicate_id = rels;
  duplicate_id[1].id = duplicate_id[0].id;
  rejects([&] { decide(duplicate_id, opt); });
}

static void fault_tests() {
  Options opt;
  const auto w = weight(500, 16, 32);
  const auto k = kvkey(2, 8192, 8);
  std::vector<Relation> rels;
  rels.push_back(dense_rel(1, w, 8));
  rels.push_back(dense_rel(2, w, 8));
  rels.push_back(kv_rel(3, k, range_indices(0, 512)));
  rels.push_back(kv_rel(4, k, range_indices(0, 512)));
  auto plan = decide(rels, opt);
  verify_plan(rels, plan, opt);

  require(decision_plan_equivalent(plan, plan));
  {
    auto eq_bad = plan;
    eq_bad.groups[0].rows++;
    require(!decision_plan_equivalent(plan, eq_bad));
  }
  auto bad = plan;
  bad.groups.erase(bad.groups.begin());
  verify_rejects(rels, bad, opt, "uncovered relation");

  bad = plan;
  bad.groups[0].members[0].group_offset = 1;
  verify_rejects(rels, bad, opt, "member offset");

  bad = plan;
  bad.groups[0].members[0].length = 7;
  verify_rejects(rels, bad, opt, "member length");

  bad = plan;
  bad.groups[0].rows += 1;
  verify_rejects(rels, bad, opt, "group rows");

  bad = plan;
  for (auto& g : bad.groups)
    if (g.kv_shared) g.inverse[0] = (g.inverse[0] + 1) % g.kv_rows.size();
  verify_rejects(rels, bad, opt, "kv inverse");

  bad = plan;
  for (auto& g : bad.groups)
    if (g.kv_shared) g.kv_rows[1] = g.kv_rows[0];
  verify_rejects(rels, bad, opt, "kv union order");

  auto swapped = plan;
  std::swap(swapped.groups[0], swapped.groups[1]);
  verify_rejects(rels, swapped, opt, "group order stats");

  auto dep_rels = rels;
  dep_rels.push_back(dense_rel(5, w, 8, 0, {1}));
  auto dep_plan = decide(dep_rels, opt);
  verify_plan(dep_rels, dep_plan, opt);
  auto dep_bad = dep_plan;
  std::swap(dep_bad.groups[0], dep_bad.groups.back());
  verify_rejects(dep_rels, dep_bad, opt, "dependency order");

  auto invalid_kv = rels;
  invalid_kv[2].indices[1] = invalid_kv[2].indices[0];
  rejects([&] { decide(invalid_kv, opt); });
  auto out_of_range = rels;
  out_of_range[2].indices[1] = static_cast<int32_t>(k.rows);
  rejects([&] { decide(out_of_range, opt); });
  auto zero_dense = rels;
  zero_dense[0].rows = 0;
  rejects([&] { decide(zero_dense, opt); });
  auto duplicate_output = rels;
  duplicate_output[3].output_id = duplicate_output[2].output_id;
  auto dup_plan = decide(duplicate_output, opt);
  verify_rejects(duplicate_output, dup_plan, opt, "duplicate kv output");
}

static void require_same_plan(const DecisionPlan& a, const DecisionPlan& b) {
  require(a.groups.size() == b.groups.size());
  require(a.weights.size() == b.weights.size());
  require(a.relation_first_group == b.relation_first_group);
  require(a.relation_last_group == b.relation_last_group);
  for (size_t i = 0; i < a.groups.size(); ++i) {
    const auto& x = a.groups[i];
    const auto& y = b.groups[i];
    require(x.key == y.key);
    require(x.rows == y.rows && x.read_rows == y.read_rows);
    require(x.kv_shared == y.kv_shared && x.kv_rows == y.kv_rows && x.inverse == y.inverse);
    require(x.members.size() == y.members.size());
    for (size_t j = 0; j < x.members.size(); ++j) {
      const auto& m = x.members[j];
      const auto& n = y.members[j];
      require(m.relation_id == n.relation_id && m.start == n.start &&
              m.length == n.length && m.group_offset == n.group_offset &&
              m.inverse_offset == n.inverse_offset);
    }
  }
  for (size_t i = 0; i < a.weights.size(); ++i) {
    require(a.weights[i].key == b.weights[i].key);
    require(a.weights[i].relation_ids == b.weights[i].relation_ids);
  }
  require(a.stats.relations == b.stats.relations &&
          a.stats.groups == b.stats.groups &&
          a.stats.dense_relations == b.stats.dense_relations &&
          a.stats.dense_groups == b.stats.dense_groups &&
          a.stats.weight_views == b.stats.weight_views &&
          a.stats.weight_storages == b.stats.weight_storages &&
          a.stats.weight_reuses == b.stats.weight_reuses);
}

static kge::cache::PlanCacheKey make_cache_key(uint64_t rv, uint64_t wv,
                                               uint64_t kv) {
  kge::cache::PlanCacheKey k;
  k.row_limit = 0;
  k.config_hash = 7;
  k.route.token = {1, rv};
  k.route.tokens = 1024;
  k.route.requests = 32;
  k.route.chunk = 2048;
  k.route.fingerprint = 0x1111;
  k.weight.token = {1, wv};
  k.weight.experts = 4;
  k.weight.K = 1536;
  k.weight.N = 2240;
  k.weight.group_fingerprint = 0x2222;
  k.kv.token = {0, kv};
  return k;
}

static void cache_tests() {
  using namespace kge::cache;
  PlanCache<int> cache(true);
  auto k1 = make_cache_key(1, 1, 0);
  require(!cache.get(k1).hit);
  auto& stored = cache.put(k1, int{42});
  require(stored == 42);
  auto hit = cache.get(k1);
  require(hit.hit && hit.value && *hit.value == 42);
  auto k2 = make_cache_key(2, 1, 0);
  auto invalid = cache.get(k2);
  require(!invalid.hit && invalid.invalidated);
  require(cache.stats().hits == 1 && cache.stats().misses == 2 &&
          cache.stats().invalidations == 1);
  cache.put(k2, int{7});
  auto weight_changed = make_cache_key(2, 9, 0);
  require(!cache.get(weight_changed).hit);
  cache.put(weight_changed, int{8});
  auto kv_changed = make_cache_key(2, 9, 3);
  require(!cache.get(kv_changed).hit);
  PlanCache<int> disabled(false);
  require(!disabled.get(k1).hit);
  auto& unused = disabled.put(k1, int{1});
  require(unused == 1 && !disabled.get(k1).hit);

  // Multi-entry LRU: entry capacity evicts least recently used.
  PlanCache<int> lru(true, 2);
  auto a = k1;
  a.config_hash = 101;
  auto b = k1;
  b.config_hash = 102;
  auto c = k1;
  c.config_hash = 103;
  lru.put(a, int{1});
  lru.put(b, int{2});
  require(lru.get(a).hit);  // a becomes MRU, b is LRU
  lru.put(c, int{3});       // evicts b
  require(lru.stats().evictions == 1);
  require(lru.get(b).hit == false);
  require(lru.get(a).hit && lru.get(c).hit);
  require(lru.stats().entries == 2);

  // Byte capacity evicts entries until the new entry fits.
  PlanCache<int> byte_cache(true, 8, 24);
  byte_cache.put(a, int{1}, 10);
  byte_cache.put(b, int{2}, 10);
  require(byte_cache.stats().bytes == 20);
  byte_cache.put(c, int{3}, 10);  // evicts a
  require(byte_cache.stats().bytes <= 24 && byte_cache.stats().evictions >= 1);
  require(!byte_cache.get(a).hit);
  require(byte_cache.get(b).hit && byte_cache.get(c).hit);

  // Device binding guard: metadata compare, mismatch invalidation, rebind.
  DeviceBindingKey bk;
  bk.kv_version = 1;
  bk.data_ptr = 0x1234;
  bk.data_bytes = 4096;
  bk.rows = 16;
  bk.cols = 8;
  BindingGuard guard;
  require(!guard.validate(bk) && guard.stats().checks == 1);
  guard.bind(bk);
  require(guard.validate(bk) && guard.stats().hits == 1);
  auto bk2 = bk;
  bk2.kv_version = 2;
  require(!guard.validate(bk2));
  require(guard.stats().invalidations == 1 && !guard.bound());
  guard.bind(bk2);
  guard.invalidate();
  require(guard.stats().invalidations == 2 && !guard.validate(bk2));

  // Oversized entry is not cached but returns a valid fallback reference.
  PlanCache<int> small(true, 8, 4);
  const auto& over = small.put(a, int{99}, 8);
  require(over == 99 && small.stats().oversized == 1 && !small.get(a).hit);
  const uint64_t h = fnv1a64("abc", 3);
  require(h != 0 && h == fnv1a64("abc", 3) && h != fnv1a64("abd", 3));
}

static void strategy_tests() {
  kge::moe::ThreadPool pool(4);
  Options auto_opt;
  auto_opt.workers = 4;
  auto_opt.pool = &pool;
  std::vector<Relation> small;
  for (size_t i = 0; i < 256; ++i)
    small.push_back(dense_rel(i + 1, weight(static_cast<uint64_t>(i % 4 + 1), 16, 32), 4,
                              static_cast<int>(i % 3)));
  auto ps = decide(small, auto_opt);
  verify_plan(small, ps, auto_opt);
  require(std::string(ps.stats.strategy_reason) == "auto_serial_cost");
  require(ps.stats.workers == 0);
  require(ps.stats.cost_serial_ns > 0.0 && ps.stats.cost_parallel_ns > 0.0);

  std::vector<Relation> big;
  big.reserve(16384);
  for (size_t i = 0; i < 16384; ++i)
    big.push_back(dense_rel(i + 1, weight(static_cast<uint64_t>(i % 4 + 1), 16, 32), 4,
                            static_cast<int>(i % 3)));
  auto pb = decide(big, auto_opt);
  verify_plan(big, pb, auto_opt);
  require(std::string(pb.stats.strategy_reason) == "auto_parallel_cost");
  require(pb.stats.workers > 0);

  Options forced_serial = auto_opt;
  forced_serial.strategy = Strategy::Serial;
  auto psf = decide(big, forced_serial);
  require(std::string(psf.stats.strategy_reason) == "forced_serial");
  require(psf.stats.workers == 0);

  Options forced_parallel = auto_opt;
  forced_parallel.strategy = Strategy::Parallel;
  auto psp = decide(small, forced_parallel);
  verify_plan(small, psp, forced_parallel);
  require(std::string(psp.stats.strategy_reason) == "forced_parallel");
  require(psp.stats.workers > 0);

  Options calibrated;
  calibrated.workers = 2;
  calibrated.pool = &pool;
  calibrated.cost_model.parallel_fixed_ns = 0.0;
  auto pc = decide(small, calibrated);
  verify_plan(small, pc, calibrated);
  require(std::string(pc.stats.strategy_reason) == "auto_parallel_cost");
  require(pc.stats.workers > 0);
}

static void resource_mapping_tests() {
  Options opt;
  opt.collect_diagnostics = true;
  std::vector<Relation> rels;
  for (size_t i = 0; i < 64; ++i)
    rels.push_back(dense_rel(i + 1, weight(static_cast<uint64_t>(i % 4 + 1), 16, 32),
                             1 + static_cast<int64_t>(i % 5), static_cast<int>(i % 3)));
  auto plan = decide(rels, opt);
  verify_plan(rels, plan, opt);
  require(plan.resources.total_metadata_bytes > 0);
  require(plan.resources.max_group_rows > 0);
  require(plan.resources.within_budget);
  require(plan.mapping.forward_rows > 0 &&
          plan.mapping.forward_rows == plan.mapping.adjoint_rows);
  require(plan.mapping.verified);
  require(std::string(plan.stats.reducer_lowering) == "none");
  auto diag = diagnose_decision(rels, opt, plan);
  auto json = diag.to_json();
  require(json.find("\"resources\"") != std::string::npos &&
          json.find("\"mapping\"") != std::string::npos &&
          json.find("\"schedule\"") != std::string::npos &&
          json.find("\"findings\"") != std::string::npos &&
          json.find("MERGED_BY_EXECUTION_KEY") != std::string::npos);

  Options budget_ok = opt;
  budget_ok.memory_budget_bytes = plan.resources.total_metadata_bytes + 16;
  auto ok_plan = decide(rels, budget_ok);
  require(ok_plan.resources.within_budget &&
          ok_plan.resources.budget_bytes == budget_ok.memory_budget_bytes);
  Options budget_small = opt;
  budget_small.memory_budget_bytes = 1;
  bool threw = false;
  try { decide(rels, budget_small); } catch (const std::runtime_error&) { threw = true; }
  require(threw);

  const auto k = kvkey(21, 8192, 8);
  auto ids = range_indices(0, 512);
  std::vector<Relation> kv_rels;
  for (size_t i = 1; i <= 4; ++i) kv_rels.push_back(kv_rel(i, k, ids));
  auto kv_plan = decide(kv_rels, opt);
  verify_plan(kv_rels, kv_plan, opt);
  require(kv_plan.mapping.verified && kv_plan.mapping.inverse_entries > 0);
  require(kv_plan.mapping.shared_groups == 1);
  require(std::string(kv_plan.stats.reducer_lowering) == "aclnn.reducesum.segment");
  auto kv_diag = diagnose_decision(kv_rels, opt, kv_plan);
  require(kv_diag.to_json().find("KV_SHARED_UNION_CHOSEN") != std::string::npos);

  auto max_rels = kv_rels;
  for (auto& r : max_rels) r.kv.reducer = ReduceOp::Max;
  auto max_plan = decide(max_rels, opt);
  require(std::string(max_plan.stats.reducer_lowering) == "aclnn.amax");

  auto non_assoc = kv_rels;
  for (auto& r : non_assoc) r.kv.associative = false;
  auto na_plan = decide(non_assoc, opt);
  require(std::string(na_plan.stats.reducer_lowering) == "explicit_ordered_reduce");

  auto non_det = kv_rels;
  for (auto& r : non_det) r.kv.deterministic = false;
  auto nd_plan = decide(non_det, opt);
  require(std::string(nd_plan.stats.reducer_lowering) == "balanced_tree_reduce");

  Options tiled_opt = opt;
  tiled_opt.kv_strategy = KvStrategy::TiledUnion;
  tiled_opt.kv_tile_relations = 2;
  auto tiled_plan = decide(kv_rels, tiled_opt);
  auto tiled_diag = diagnose_decision(kv_rels, tiled_opt, tiled_plan);
  require(tiled_diag.to_json().find("KV_TILED_CHOSEN") != std::string::npos);
  auto bad_map = tiled_plan;
  bad_map.groups[0].inverse[0] = bad_map.groups[0].inverse[0] + 1;
  rejects([&] { verify_plan(kv_rels, bad_map, tiled_opt); });
}

static void diagnostics_tests() {
  Options opt;
  opt.collect_diagnostics = true;
  std::vector<Relation> rels;
  for (size_t i = 0; i < 64; ++i)
    rels.push_back(dense_rel(i + 1, weight(static_cast<uint64_t>(i % 4 + 1), 16, 32),
                             1 + static_cast<int64_t>(i % 5), static_cast<int>(i % 3)));
  auto plan = decide(rels, opt);
  auto diag = diagnose_decision(rels, opt, plan);
  require(diag.passes.size() == 8);
  require(diag.passes[0].name == "validate_relations");
  require(diag.passes[1].name == "canonicalize_execution_keys");
  require(diag.passes[2].name == "classify_and_merge");
  require(diag.passes[3].name == "plan_weight_resources");
  require(diag.passes[4].name == "plan_kv");
  require(diag.passes[5].name == "schedule");
  require(diag.passes[6].name == "build_physical_plan");
  require(diag.passes[7].name == "verify_coverage");
  require(diag.passes[7].verified);
  require(diag.mode == "serial_dense");
  require(diag.groups.size() == plan.groups.size());
  auto json = diag.to_json();
  require(json.find("\"passes\"") != std::string::npos &&
          json.find("\"validate_relations\"") != std::string::npos &&
          json.find("\"verify_coverage\"") != std::string::npos &&
          json.find("\"groups\"") != std::string::npos);
  auto kv = kv_rel(1, kvkey(7, 8192, 8), range_indices(0, 512));
  auto kv2 = kv_rel(2, kvkey(7, 8192, 8), range_indices(0, 512));
  std::vector<Relation> kv_rels{kv, kv2};
  Options kv_opt;
  kv_opt.collect_diagnostics = true;
  auto kv_plan = decide(kv_rels, kv_opt);
  auto kv_diag = diagnose_decision(kv_rels, kv_opt, kv_plan);
  require(kv_diag.passes[4].kv_shared_groups == 1);
  auto d = diagnose_decision(rels, opt);
  require(d.passes.size() == 8);
}

static void parallel_tests() {
  Options serial;
  for (size_t rl : {size_t{0}, size_t{128}}) {
    serial.row_limit = rl;
    std::vector<Relation> rels;
    for (size_t i = 0; i < 8192; ++i) {
      const int e = static_cast<int>(i % 4);
      const int op = static_cast<int>((i / 7) % 3);
      rels.push_back(dense_rel(i + 1, weight(static_cast<uint64_t>(e + 1), 16, 32),
                               static_cast<int64_t>(1 + (i % 7)), op));
    }
    auto ref = decide(rels, serial);
    verify_plan(rels, ref, serial);
    for (int workers : {2, 4}) {
      kge::moe::ThreadPool pool(workers);
      Options opt = serial;
      opt.workers = workers;
      opt.pool = &pool;
      opt.strategy = Strategy::Parallel;
      auto got = decide(rels, opt);
      verify_plan(rels, got, opt);
      require_same_plan(ref, got);
      require(got.stats.workers > 0 && got.stats.tasks > 0);
    }
    auto bad = rels;
    bad[8191].rows = 0;
    kge::moe::ThreadPool pool(4);
    Options opt = serial;
    opt.workers = 4;
    opt.pool = &pool;
    opt.strategy = Strategy::Parallel;
    rejects([&] { decide(bad, opt); });
  }
  std::vector<Relation> kv;
  const auto k = kvkey(9, 8192, 8);
  for (size_t i = 1; i <= 4; ++i) kv.push_back(kv_rel(i, k, range_indices(0, 512)));
  Options opt;
  opt.workers = 4;
  kge::moe::ThreadPool pool(4);
  opt.pool = &pool;
  auto serial_kv = decide(kv, Options{});
  auto parallel_kv = decide(kv, opt);
  verify_plan(kv, parallel_kv, opt);
  require_same_plan(serial_kv, parallel_kv);
}

struct BenchRow {
  std::string name;
  size_t relations = 0;
  size_t groups = 0;
  size_t launches = 0;
  size_t weight_views = 0;
  size_t weight_storages = 0;
  size_t kv_read_rows = 0;
  size_t kv_output_rows = 0;
  double plan_us = 0;
};

static BenchRow bench_case(const std::string& name, const std::vector<Relation>& rels,
                           const Options& opt) {
  const auto start = std::chrono::steady_clock::now();
  auto plan = decide(rels, opt);
  const auto end = std::chrono::steady_clock::now();
  verify_plan(rels, plan, opt);
  BenchRow row;
  row.name = name;
  row.relations = plan.stats.relations;
  row.groups = plan.stats.groups;
  row.launches = plan.stats.groups;
  row.weight_views = plan.stats.weight_views;
  row.weight_storages = plan.stats.weight_storages;
  row.kv_read_rows = plan.stats.kv_direct_rows + plan.stats.kv_shared_rows;
  row.kv_output_rows = plan.stats.kv_output_rows;
  row.plan_us = std::chrono::duration<double, std::micro>(end - start).count();
  require(plan.stats.plan_ns >= 0);
  return row;
}

static void bench() {
  Options opt;
  opt.min_kv_rows = 256;
  opt.min_overlap = 0.25;
  opt.shared_budget = 8u << 20;
  std::vector<BenchRow> rows;

  std::vector<Relation> rels;
  for (size_t i = 1; i <= 4096; ++i)
    rels.push_back(dense_rel(i, weight(10, 16, 32), 8));
  rows.push_back(bench_case("shared_weight", rels, opt));

  rels.clear();
  for (int e = 0; e < 4; ++e)
    for (size_t i = 0; i < 1024; ++i)
      rels.push_back(dense_rel(static_cast<size_t>(e * 1024 + i) + 1,
                               weight(static_cast<uint64_t>(e + 1), 16, 32), 8, e));
  rows.push_back(bench_case("homogeneous_moe", rels, opt));

  rels.clear();
  const auto k = kvkey(3, 131072, 8);
  auto ids = range_indices(0, 256, 8);
  for (size_t i = 1; i <= 512; ++i) rels.push_back(kv_rel(i, k, ids));
  rows.push_back(bench_case("kv_identical", rels, opt));

  rels.clear();
  for (size_t i = 1; i <= 512; ++i)
    rels.push_back(kv_rel(i, k, range_indices(static_cast<int32_t>((i - 1) * 256), 256)));
  rows.push_back(bench_case("kv_disjoint", rels, opt));

  std::cout << "BENCH name relations groups launches weight_views weight_storages kv_read_rows kv_output_rows plan_us\n";
  for (const auto& r : rows)
    std::cout << "BENCH " << r.name << ' ' << r.relations << ' ' << r.groups << ' '
              << r.launches << ' ' << r.weight_views << ' ' << r.weight_storages << ' '
              << r.kv_read_rows << ' ' << r.kv_output_rows << ' ' << r.plan_us << '\n';
}

int main() try {
  dense_tests();
  kv_tests();
  kv_strategy_tests();
  dependency_tests();
  fault_tests();
  parallel_tests();
  cache_tests();
  diagnostics_tests();
  resource_mapping_tests();
  strategy_tests();
  std::cout << "PASS: relation merge, weight sharing, kv union, scheduling, coverage, parallel, plan cache\n";
  bench();
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
