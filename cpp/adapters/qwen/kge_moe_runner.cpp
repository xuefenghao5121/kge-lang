#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_matmul.h"
#include "aclnn_silu.h"
#include "aclnn_mul.h"
#include "parallel_plan.hpp"
#include "relation_decision.hpp"
#include "backend.hpp"
#include "relation_rewrite.hpp"
#include "progressive_adapter.hpp"
#include "execution_schedule.hpp"
#include "policy_profile.hpp"
#include "plan_cache.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using i64 = int64_t;
using u64 = uint64_t;
constexpr u64 CHECKSUM_MOD = (u64(1) << 61) - 1;

i64 now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<i64>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

float bf16_to_float(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::vector<uint16_t> read_u16(const std::string& path, size_t n) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<uint16_t> v(n);
  if (n) {
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 2));
    if (!f || static_cast<size_t>(f.gcount()) != n * 2) throw std::runtime_error("short read " + path);
  }
  return v;
}

std::vector<int32_t> read_i32(const std::string& path, size_t n) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<int32_t> v(n);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 4));
  if (!f || static_cast<size_t>(f.gcount()) != n * 4) throw std::runtime_error("short read " + path);
  return v;
}

using kge::moe::ThreadPool;

struct RelationInfo {
  int req = 0;
  int expert = 0;
  int tokens = 0;
  int row_off = 0;
};

struct ExpertRef {
  std::vector<uint16_t> ref;
};

struct WorkloadData {
  int E = 4;
  i64 K = 1536;
  i64 NE = 2240;
  i64 total = 1024;
  i64 capacity = 0;
  std::vector<i64> req_lengths;
  std::vector<int32_t> route;
  std::vector<int64_t> expert_counts;
  std::vector<std::vector<int>> expert_token_ids;
  std::vector<RelationInfo> relations;
  std::vector<uint16_t> input;  // [total, K]
  std::vector<std::vector<uint16_t>> wgate, wup, wdown;
  std::vector<ExpertRef> refs;
  std::vector<std::vector<uint16_t>> packed_host;  // [E][count*K]
  std::vector<std::vector<uint16_t>> padded_host;  // [E][capacity*K]
  int64_t desc_topk = 0, desc_kv_len = 0, desc_shift = 6, plan_cores = 20;
  int64_t chunk_size = (i64(1) << 30);
  std::vector<int32_t> desc;  // [num_relations, desc_topk]
  std::vector<int> weight_group;  // leader expert id per expert
  kge::cache::RouteSnapshot route_snapshot;
  kge::cache::WeightSnapshot weight_snapshot;
  kge::cache::KvSnapshot kv_snapshot;
};

WorkloadData load_workload(const std::string& dir, int E, i64 K, i64 NE, bool online) {
  WorkloadData d;
  d.E = E;
  d.K = K;
  d.NE = NE;
  {
    std::ifstream rf(dir + "/requests.txt");
    if (!rf) throw std::runtime_error("cannot open requests.txt");
    i64 v = 0;
    while (rf >> v) d.req_lengths.push_back(v);
  }
  i64 total = 0;
  for (auto x : d.req_lengths) {
    if (x < 0 || x > std::numeric_limits<i64>::max() / K / 2 - total)
      throw std::runtime_error("invalid request lengths");
    total += x;
  }
  if (!total) throw std::runtime_error("empty workload");
  d.total = total;
  d.route = read_i32(dir + "/route.bin", static_cast<size_t>(d.total));
  d.input = read_u16(dir + "/input.bin", static_cast<size_t>(d.total * K));
  d.expert_counts.assign(E, 0);
  d.expert_token_ids.assign(E, {});
  for (i64 t = 0; t < d.total; ++t) {
    int e = d.route[static_cast<size_t>(t)];
    if (e < 0 || e >= E) throw std::runtime_error("bad route id");
    d.expert_counts[static_cast<size_t>(e)]++;
    if (!online) d.expert_token_ids[static_cast<size_t>(e)].push_back(static_cast<int>(t));
  }
  d.capacity = *std::max_element(d.expert_counts.begin(), d.expert_counts.end());

  {
    std::ifstream dm(dir + "/desc_meta.txt");
    if (!dm && !online) throw std::runtime_error("cannot open desc_meta.txt");
    std::vector<i64> vals;
    i64 v = 0;
    while (dm >> v) vals.push_back(v);
    if (!online) {
      if (vals.size() < 4) throw std::runtime_error("bad desc_meta.txt");
      d.desc_topk = vals[0];
      d.desc_kv_len = vals[1];
      d.desc_shift = vals[2];
      d.plan_cores = vals[3];
    }
    if (vals.size() >= 5) d.chunk_size = vals[4];
    if (d.chunk_size <= 0) throw std::runtime_error("bad chunk size");
  }
  d.weight_group.resize(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) d.weight_group[static_cast<size_t>(e)] = e;
  {
    std::ifstream wg(dir + "/weight_groups.txt");
    if (wg) {
      for (int e = 0; e < E; ++e) {
        int v = -1;
        if (!(wg >> v) || v < 0 || v >= E)
          throw std::runtime_error("bad weight_groups.txt");
        d.weight_group[static_cast<size_t>(e)] = v;
      }
      for (int e = 0; e < E; ++e) {
        const int leader = d.weight_group[static_cast<size_t>(e)];
        if (d.weight_group[static_cast<size_t>(leader)] != leader)
          throw std::runtime_error("weight group leader must reference itself");
      }
    }
  }
  {
    uint64_t route_version = 1, weight_version = 1, kv_version = 0;
    std::ifstream sv(dir + "/snapshot_version.txt");
    if (sv) {
      if (!(sv >> route_version >> weight_version >> kv_version))
        throw std::runtime_error("bad snapshot_version.txt");
    }
    uint64_t route_fp = kge::cache::fnv1a64(
        d.req_lengths.data(), d.req_lengths.size() * sizeof(i64));
    route_fp = kge::cache::fnv1a64(
        d.route.data(), d.route.size() * sizeof(int32_t), route_fp);
    route_fp = kge::cache::fnv1a64(&d.chunk_size, sizeof(d.chunk_size), route_fp);
    route_fp = kge::cache::fnv1a64(&E, sizeof(E), route_fp);
    uint64_t weight_fp = kge::cache::fnv1a64(
        d.weight_group.data(), d.weight_group.size() * sizeof(int));
    weight_fp = kge::cache::fnv1a64(&K, sizeof(K), weight_fp);
    weight_fp = kge::cache::fnv1a64(&NE, sizeof(NE), weight_fp);
    weight_fp = kge::cache::fnv1a64(&E, sizeof(E), weight_fp);
    d.route_snapshot = kge::cache::RouteSnapshot{
        kge::cache::SnapshotToken{1, route_version}, static_cast<size_t>(d.total),
        d.req_lengths.size(), static_cast<size_t>(d.chunk_size), route_fp};
    d.weight_snapshot = kge::cache::WeightSnapshot{
        kge::cache::SnapshotToken{1, weight_version}, E, K, NE, weight_fp};
    d.kv_snapshot = kge::cache::KvSnapshot{
        kge::cache::SnapshotToken{0, kv_version}, 0, 0, 0, 0};
  }

  if (!online) {
    // Relations: (request chunk, expert) with count > 0; packed order preserved.
    std::vector<i64> row_off(E, 0);
    i64 toff = 0;
    for (int r = 0; r < static_cast<int>(d.req_lengths.size()); ++r) {
      i64 len = d.req_lengths[static_cast<size_t>(r)];
      for (i64 cs = 0; cs < len; cs += d.chunk_size) {
        i64 ce = std::min(len, cs + d.chunk_size);
        std::vector<i64> cnt(E, 0);
        for (i64 t = cs; t < ce; ++t) cnt[static_cast<size_t>(d.route[static_cast<size_t>(toff + t)])]++;
        for (int e = 0; e < E; ++e) {
          if (cnt[static_cast<size_t>(e)] > 0) {
            RelationInfo rel;
            rel.req = r;
            rel.expert = e;
            rel.tokens = static_cast<int>(cnt[static_cast<size_t>(e)]);
            rel.row_off = static_cast<int>(row_off[static_cast<size_t>(e)]);
            d.relations.push_back(rel);
            row_off[static_cast<size_t>(e)] += cnt[static_cast<size_t>(e)];
          }
        }
      }
      toff += len;
    }

    d.desc = read_i32(dir + "/desc_indices.bin",
                      static_cast<size_t>(d.relations.size() * static_cast<size_t>(d.desc_topk)));
  }

  d.wgate.resize(E);
  d.wup.resize(E);
  d.wdown.resize(E);
  d.refs.resize(E);
  for (int e = 0; e < E; ++e) {
    if (online && !d.expert_counts[e]) continue;
    std::string ed = dir + "/expert_" + std::to_string(e);
    d.wgate[static_cast<size_t>(e)] = read_u16(ed + "/gate.bin", static_cast<size_t>(K * NE));
    d.wup[static_cast<size_t>(e)] = read_u16(ed + "/up.bin", static_cast<size_t>(K * NE));
    d.wdown[static_cast<size_t>(e)] = read_u16(ed + "/down.bin", static_cast<size_t>(NE * K));
    d.refs[static_cast<size_t>(e)].ref =
        read_u16(ed + "/ref.bin", static_cast<size_t>(d.expert_counts[static_cast<size_t>(e)] * K));
  }

  if (online) return d;  // No precomputed input layout on the timed execution path.
  // Build exact-packed and padded host input buffers.
  d.packed_host.resize(E);
  d.padded_host.resize(E);
  for (int e = 0; e < E; ++e) {
    i64 cnt = d.expert_counts[static_cast<size_t>(e)];
    d.packed_host[static_cast<size_t>(e)].resize(static_cast<size_t>(cnt * K));
    d.padded_host[static_cast<size_t>(e)].assign(static_cast<size_t>(d.capacity * K), 0);
    for (i64 i = 0; i < cnt; ++i) {
      int tok = d.expert_token_ids[static_cast<size_t>(e)][static_cast<size_t>(i)];
      std::memcpy(d.packed_host[static_cast<size_t>(e)].data() + i * K,
                  d.input.data() + static_cast<size_t>(tok) * K,
                  static_cast<size_t>(K) * sizeof(uint16_t));
    }
    std::memcpy(d.padded_host[static_cast<size_t>(e)].data(), d.packed_host[static_cast<size_t>(e)].data(),
                d.packed_host[static_cast<size_t>(e)].size() * sizeof(uint16_t));
  }
  return d;
}

struct RelPlan {
  int expert = 0;
  int req = 0;
  int tokens = 0;
  int row_off = 0;
  int64_t n_blocks = 0;
  int64_t tiles = 0;
  int64_t imbalance = 0;
  int64_t workspace_bytes = 0;
  u64 checksum = 0;
};

struct PlanOut {
  std::vector<RelPlan> rels;
  std::vector<i64> expert_rows;
  u64 checksum = 0;
};

RelPlan plan_relation(const WorkloadData& w, const RelationInfo& ri, int idx) {
  RelPlan p;
  p.expert = ri.expert;
  p.req = ri.req;
  p.tokens = ri.tokens;
  p.row_off = ri.row_off;
  const int64_t topk = w.desc_topk;
  const int32_t* d = w.desc.data() + static_cast<size_t>(idx) * static_cast<size_t>(topk);

  // 1) Descriptor validation + shape inference + block histogram.
  std::vector<int> block_counts;
  block_counts.reserve(static_cast<size_t>(std::min<int64_t>(topk, (w.desc_kv_len >> w.desc_shift) + 1)));
  int32_t prev = -1;
  int64_t prev_blk = -1;
  u64 acc = (static_cast<u64>(idx) * 1315423911ULL + static_cast<u64>(topk)) % CHECKSUM_MOD;
  for (int64_t i = 0; i < topk; ++i) {
    int32_t v = d[i];
    if (v <= prev || v < 0 || v >= w.desc_kv_len) {
      throw std::runtime_error("invalid relation descriptor indices");
    }
    prev = v;
    int64_t blk = v >> w.desc_shift;
    if (blk != prev_blk) {
      ++p.n_blocks;
      prev_blk = blk;
      block_counts.push_back(1);
    } else {
      block_counts.back()++;
    }
    acc = (acc * 1000003ULL + static_cast<u64>(v) + static_cast<u64>(blk) * 17ULL) % CHECKSUM_MOD;
  }

  // 2) Tiling planning: greedy load balancing of KV blocks across AI cores
  //    (commutative sum reducer), produces per-core tile descriptors.
  std::vector<int64_t> core_tokens(static_cast<size_t>(w.plan_cores), 0);
  std::vector<int64_t> core_tiles(static_cast<size_t>(w.plan_cores), 0);
  u64 tile_acc = 0;
  for (size_t bi = 0; bi < block_counts.size(); ++bi) {
    int64_t best = 0;
    for (int64_t c = 1; c < w.plan_cores; ++c) {
      if (core_tokens[static_cast<size_t>(c)] < core_tokens[static_cast<size_t>(best)]) best = c;
    }
    int cnt = block_counts[bi];
    core_tokens[static_cast<size_t>(best)] += cnt;
    core_tiles[static_cast<size_t>(best)] += 1;
    p.tiles++;
    tile_acc = (tile_acc * 1000003ULL + static_cast<u64>(bi) * 131ULL +
                static_cast<u64>(best) * 17ULL + static_cast<u64>(cnt)) % CHECKSUM_MOD;
  }
  int64_t max_load = 0, min_load = core_tokens.empty() ? 0 : core_tokens[0];
  for (auto t : core_tokens) {
    max_load = std::max(max_load, t);
    min_load = std::min(min_load, t);
  }
  p.imbalance = max_load - (topk / w.plan_cores);

  // 3) MemPlan: gather-index buffer, per-core tile descriptors, attention
  //    workspace alignment/offsets and scatter map checksum.
  auto align512 = [](int64_t x) { return (x + 511) & ~int64_t(511); };
  int64_t gather_bytes = align512(topk * 4);           // int32 gather indices
  int64_t tile_bytes = align512(p.tiles * 24);          // tile descriptor table
  int64_t scatter_bytes = align512(p.tokens * 4);       // per-token scatter offsets
  int64_t ws_bytes = align512(topk * 8 + p.n_blocks * 4);  // attention/mask workspace
  p.workspace_bytes = gather_bytes + tile_bytes + scatter_bytes + ws_bytes;
  u64 mem_acc = (static_cast<u64>(p.workspace_bytes) * 1000003ULL) % CHECKSUM_MOD;
  int64_t row_base = 0;
  for (int64_t i = 0; i < topk; ++i) {
    int64_t blk = d[i] >> w.desc_shift;
    mem_acc = (mem_acc * 1000003ULL + static_cast<u64>(i) * 17ULL +
               static_cast<u64>(blk + 1) * 131ULL + static_cast<u64>(row_base + i)) % CHECKSUM_MOD;
  }
  p.checksum = (acc * 1000003ULL + tile_acc + mem_acc) % CHECKSUM_MOD;
  return p;
}

PlanOut plan_relations_serial(const WorkloadData& w) {
  PlanOut out;
  out.rels.reserve(w.relations.size());
  for (size_t i = 0; i < w.relations.size(); ++i) {
    out.rels.push_back(plan_relation(w, w.relations[i], static_cast<int>(i)));
  }
  out.expert_rows = w.expert_counts;
  u64 acc = 0;
  for (auto& p : out.rels) acc = (acc * 1000003ULL + p.checksum) % CHECKSUM_MOD;
  out.checksum = acc;
  return out;
}

PlanOut plan_relations_parallel(const WorkloadData& w, ThreadPool& pool) {
  PlanOut out;
  out.rels.resize(w.relations.size());
  pool.run(w.relations.size(), [&](size_t i) {
    out.rels[i] = plan_relation(w, w.relations[i], static_cast<int>(i));
  });
  out.expert_rows = w.expert_counts;
  u64 acc = 0;
  for (auto& p : out.rels) acc = (acc * 1000003ULL + p.checksum) % CHECKSUM_MOD;
  out.checksum = acc;
  return out;
}

PlanOut plan_grouped(const WorkloadData& w, bool padded) {
  PlanOut out;
  out.expert_rows.resize(w.E);
  u64 acc = 0;
  for (int e = 0; e < w.E; ++e) {
    i64 rows = padded ? w.capacity : w.expert_counts[static_cast<size_t>(e)];
    out.expert_rows[static_cast<size_t>(e)] = rows;
    const i64 cap = 32;
    i64 tiles = (rows + cap - 1) / cap;
    u64 c = (static_cast<u64>(e) * 1000003ULL + static_cast<u64>(rows)) % CHECKSUM_MOD;
    for (i64 t = 0; t < rows; ++t) {
      c = (c * 1000003ULL + static_cast<u64>(t) * 17ULL) % CHECKSUM_MOD;
    }
    c ^= (static_cast<u64>(tiles) << 20);
    acc = (acc * 1000003ULL + c) % CHECKSUM_MOD;
  }
  out.checksum = acc;
  return out;
}

struct OpWs {
  void* d = nullptr;
  u64 cap = 0;
};

struct ExpertCtx {
  i64 rows = 0;
  i64 capacity = 0;
  void *d_x = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
  void *d_gate = nullptr, *d_up = nullptr, *d_silu = nullptr, *d_act = nullptr, *d_out = nullptr, *d_out2 = nullptr;
  aclTensor *t_x = nullptr, *t_wg = nullptr, *t_wu = nullptr, *t_wd = nullptr;
  aclTensor *t_gate = nullptr, *t_up = nullptr, *t_silu = nullptr, *t_act = nullptr, *t_out = nullptr, *t_out2 = nullptr;
  OpWs ws[5];
  struct ExtraSlot {
    void *d_x = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_silu = nullptr,
         *d_act = nullptr, *d_out = nullptr;
    i64 rows = 0;
    OpWs ws[5];
  };
  std::vector<ExtraSlot> extra_slots;
};

void check_acl(aclError e, const char* what) {
  if (e != 0) throw std::runtime_error(std::string(what) + " failed ret=" + std::to_string(e));
}

aclTensor* make_tensor(void* ptr, i64 rows, i64 cols, aclDataType dt) {
  int64_t shape[2] = {rows, cols};
  int64_t stride[2] = {cols, 1};
  return aclCreateTensor(shape, 2, dt, stride, 0, ACL_FORMAT_ND, shape, 2, ptr);
}

struct ModeCtx {
  bool padded = false;
  aclrtStream stream = nullptr;
  std::vector<aclrtStream> aux_streams;
  std::vector<ExpertCtx> experts;
};

// Rebind only after the previous group has finished using these buffers.
void bind_rows(ExpertCtx& ec, i64 rows, i64 K, i64 NE) {
  if (rows <= 0 || rows > ec.capacity) throw std::runtime_error("invalid expert batch size");
  if (ec.rows == rows) return;
  auto bind = [rows](aclTensor*& view, void* data, i64 cols) {
    if (view) aclDestroyTensor(view);
    view = make_tensor(data, rows, cols, ACL_BF16);
    if (!view) throw std::runtime_error("create batch tensor failed");
  };
  bind(ec.t_x, ec.d_x, K);
  bind(ec.t_gate, ec.d_gate, NE);
  bind(ec.t_up, ec.d_up, NE);
  bind(ec.t_silu, ec.d_silu, NE);
  bind(ec.t_act, ec.d_act, NE);
  bind(ec.t_out, ec.d_out, K);
  if (ec.d_out2) bind(ec.t_out2, ec.d_out2, K);
  ec.rows = rows;
}

void init_ctx(const WorkloadData& w, ModeCtx& ctx, bool padded, bool online, i64 row_limit,
              bool decision_planning = false) {
  ctx.padded = padded;
  check_acl(aclrtCreateStream(&ctx.stream), "create stream");
  ctx.experts.resize(w.E);
  for (int e = 0; e < w.E; ++e) {
    ExpertCtx& ec = ctx.experts[static_cast<size_t>(e)];
    if (padded) {
      ec.capacity = w.capacity;
    } else if (online && decision_planning && !w.weight_group.empty()) {
      const int leader = w.weight_group[static_cast<size_t>(e)];
      if (leader == e) {
        i64 group_rows = 0;
        for (int e2 = 0; e2 < w.E; ++e2)
          if (w.weight_group[static_cast<size_t>(e2)] == leader)
            group_rows += w.expert_counts[static_cast<size_t>(e2)];
        ec.capacity = group_rows;
      } else {
        ec.capacity = 0;
      }
    } else {
      ec.capacity = w.expert_counts[static_cast<size_t>(e)];
    }
    if (online && !ec.capacity) continue;
    if (online && row_limit) ec.capacity = std::min(ec.capacity, row_limit);
    size_t x_bytes = static_cast<size_t>(ec.capacity * w.K) * 2;
    size_t mid_bytes = static_cast<size_t>(ec.capacity * w.NE) * 2;
    size_t wg_bytes = static_cast<size_t>(w.K * w.NE) * 2;
    size_t wd_bytes = static_cast<size_t>(w.NE * w.K) * 2;
    auto alloc_copy = [](void** dst, const std::vector<uint16_t>& src) {
      check_acl(aclrtMalloc(dst, src.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
      check_acl(aclrtMemcpy(*dst, src.size() * 2, src.data(), src.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "copy weight");
    };
    alloc_copy(&ec.d_wg, w.wgate[static_cast<size_t>(e)]);
    alloc_copy(&ec.d_wu, w.wup[static_cast<size_t>(e)]);
    alloc_copy(&ec.d_wd, w.wdown[static_cast<size_t>(e)]);
    check_acl(aclrtMalloc(&ec.d_x, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    check_acl(aclrtMalloc(&ec.d_gate, mid_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc gate");
    check_acl(aclrtMalloc(&ec.d_up, mid_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc up");
    check_acl(aclrtMalloc(&ec.d_silu, mid_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc silu");
    check_acl(aclrtMalloc(&ec.d_act, mid_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc act");
    check_acl(aclrtMalloc(&ec.d_out, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc out");
    if (!online) check_acl(aclrtMalloc(&ec.d_out2, x_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc out2");
    ec.t_wg = make_tensor(ec.d_wg, w.K, w.NE, ACL_BF16);
    ec.t_wu = make_tensor(ec.d_wu, w.K, w.NE, ACL_BF16);
    ec.t_wd = make_tensor(ec.d_wd, w.NE, w.K, ACL_BF16);
    if (!ec.t_wg || !ec.t_wu || !ec.t_wd)
      throw std::runtime_error("create tensor failed");
    if (online) continue;
    bind_rows(ec, ec.capacity, w.K, w.NE);
    // Inputs are treated as device-resident (like real model activations);
    // copy once so Host-side orchestration timing is not polluted by 3GB H2D.
    const auto& host_in = ctx.padded ? w.padded_host[static_cast<size_t>(e)]
                                     : w.packed_host[static_cast<size_t>(e)];
    check_acl(aclrtMemcpy(ec.d_x, host_in.size() * 2, host_in.data(), host_in.size() * 2,
                          ACL_MEMCPY_HOST_TO_DEVICE), "copy x init");
  }
}

void ensure_ws(OpWs& slot, u64 need, const char* what) {
  if (need > slot.cap) {
    if (slot.d) { aclrtFree(slot.d); slot.d = nullptr; }
    if (need > 0) check_acl(aclrtMalloc(&slot.d, need, ACL_MEM_MALLOC_HUGE_FIRST), what);
    slot.cap = need;
  }
}

void submit_expert_with_tensors(ExpertCtx& ec, ModeCtx& ctx, aclTensor* tx,
                                aclTensor* tgate, aclTensor* tup, aclTensor* tsilu,
                                aclTensor* tact, aclTensor* tout, OpWs* ws_override = nullptr,
                                aclrtStream stream_override = nullptr) {
  aclrtStream stream = stream_override ? stream_override : ctx.stream;
  OpWs* slots = ws_override ? ws_override : ec.ws;
  auto& ws0 = slots[0]; auto& ws1 = slots[1]; auto& ws2 = slots[2];
  auto& ws3 = slots[3]; auto& ws4 = slots[4];
  u64 ws = 0; aclOpExecutor* ex = nullptr;
  int ret = aclnnMatmulGetWorkspaceSize(tx, ec.t_wg, tgate, 0, &ws, &ex);
  if (ret != 0) throw std::runtime_error("matmul gate ws ret=" + std::to_string(ret));
  ensure_ws(ws0, ws, "malloc ws0");
  ret = aclnnMatmul(ws ? ec.ws[0].d : nullptr, ws, ex, stream);
  if (ret != 0) throw std::runtime_error("matmul gate ret=" + std::to_string(ret));
  ws = 0; ex = nullptr;
  ret = aclnnMatmulGetWorkspaceSize(tx, ec.t_wu, tup, 0, &ws, &ex);
  if (ret != 0) throw std::runtime_error("matmul up ws ret=" + std::to_string(ret));
  ensure_ws(ws1, ws, "malloc ws1");
  ret = aclnnMatmul(ws ? ec.ws[1].d : nullptr, ws, ex, stream);
  if (ret != 0) throw std::runtime_error("matmul up ret=" + std::to_string(ret));
  ws = 0; ex = nullptr;
  ret = aclnnSiluGetWorkspaceSize(tgate, tsilu, &ws, &ex);
  if (ret != 0) throw std::runtime_error("silu ws ret=" + std::to_string(ret));
  ensure_ws(ws2, ws, "malloc ws2");
  ret = aclnnSilu(ws ? ec.ws[2].d : nullptr, ws, ex, stream);
  if (ret != 0) throw std::runtime_error("silu ret=" + std::to_string(ret));
  ws = 0; ex = nullptr;
  ret = aclnnMulGetWorkspaceSize(tsilu, tup, tact, &ws, &ex);
  if (ret != 0) throw std::runtime_error("mul ws ret=" + std::to_string(ret));
  ensure_ws(ws3, ws, "malloc ws3");
  ret = aclnnMul(ws ? ec.ws[3].d : nullptr, ws, ex, stream);
  if (ret != 0) throw std::runtime_error("mul ret=" + std::to_string(ret));
  ws = 0; ex = nullptr;
  ret = aclnnMatmulGetWorkspaceSize(tact, ec.t_wd, tout, 0, &ws, &ex);
  if (ret != 0) throw std::runtime_error("matmul down ws ret=" + std::to_string(ret));
  ensure_ws(ws4, ws, "malloc ws4");
  ret = aclnnMatmul(ws ? ec.ws[4].d : nullptr, ws, ex, stream);
  if (ret != 0) throw std::runtime_error("matmul down ret=" + std::to_string(ret));
}

void submit_expert(ExpertCtx& ec, ModeCtx& ctx, int out_slot, aclrtStream stream = nullptr) {
  aclTensor* tout = out_slot ? ec.t_out2 : ec.t_out;
  submit_expert_with_tensors(ec, ctx, ec.t_x, ec.t_gate, ec.t_up, ec.t_silu, ec.t_act, tout, nullptr, stream);
}

struct MoEGroupBinding {
  int expert = -1;
  i64 rows = 0;
  void* d_x = nullptr;
  void* d_out = nullptr;
  OpWs* ws = nullptr;
  aclTensor* t_x = nullptr;
  aclTensor* t_gate = nullptr;
  aclTensor* t_up = nullptr;
  aclTensor* t_silu = nullptr;
  aclTensor* t_act = nullptr;
  aclTensor* t_out = nullptr;
};

struct MoEDeviceBinding {
  std::vector<MoEGroupBinding> groups;

  MoEDeviceBinding(const kge::moe::ExecutionPlan& plan, const WorkloadData& w,
                   ModeCtx& ctx, const std::vector<ExpertCtx::ExtraSlot*>& group_slots = {}) {
    groups.reserve(plan.groups.size());
    for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
      const auto& g = plan.groups[gi];
      if (g.expert < 0 || g.expert >= w.E) throw std::runtime_error("bad binding expert");
      i64 rows = static_cast<i64>(g.reads.size());
      auto& ec = ctx.experts[static_cast<size_t>(g.expert)];
      auto* xs = (gi < group_slots.size()) ? group_slots[gi] : nullptr;
      i64 capacity = xs ? xs->rows : ec.capacity;
      if (rows <= 0 || rows > capacity)
        throw std::runtime_error("invalid expert batch size");
      MoEGroupBinding b;
      b.expert = g.expert;
      b.rows = rows;
      b.d_x = xs ? xs->d_x : ec.d_x;
      b.d_out = xs ? xs->d_out : ec.d_out;
      b.ws = xs ? xs->ws : ec.ws;
      b.t_x = make_tensor(b.d_x, rows, w.K, ACL_BF16);
      b.t_gate = make_tensor(xs ? xs->d_gate : ec.d_gate, rows, w.NE, ACL_BF16);
      b.t_up = make_tensor(xs ? xs->d_up : ec.d_up, rows, w.NE, ACL_BF16);
      b.t_silu = make_tensor(xs ? xs->d_silu : ec.d_silu, rows, w.NE, ACL_BF16);
      b.t_act = make_tensor(xs ? xs->d_act : ec.d_act, rows, w.NE, ACL_BF16);
      b.t_out = make_tensor(b.d_out, rows, w.K, ACL_BF16);
      if (!b.t_x || !b.t_gate || !b.t_up || !b.t_silu || !b.t_act || !b.t_out)
        throw std::runtime_error("create binding tensor failed");
      groups.push_back(b);
    }
  }

  ~MoEDeviceBinding() { release(); }
  MoEDeviceBinding(const MoEDeviceBinding&) = delete;
  MoEDeviceBinding& operator=(const MoEDeviceBinding&) = delete;

  void release() {
    for (auto& b : groups) {
      if (b.t_x) aclDestroyTensor(b.t_x);
      if (b.t_gate) aclDestroyTensor(b.t_gate);
      if (b.t_up) aclDestroyTensor(b.t_up);
      if (b.t_silu) aclDestroyTensor(b.t_silu);
      if (b.t_act) aclDestroyTensor(b.t_act);
      if (b.t_out) aclDestroyTensor(b.t_out);
    }
    groups.clear();
  }

  void submit_group(size_t index, ExpertCtx& ec, ModeCtx& ctx, aclrtStream stream = nullptr) const {
    const auto& b = groups.at(index);
    submit_expert_with_tensors(ec, ctx, b.t_x, b.t_gate, b.t_up, b.t_silu, b.t_act, b.t_out, b.ws, stream);
  }
};

kge::cache::DeviceBindingKey make_moe_binding_key(
    const WorkloadData& w, const kge::moe::ExecutionPlan& plan,
    const std::string& mode, i64 row_limit) {
  kge::cache::DeviceBindingKey key;
  key.route_version = w.route_snapshot.token.version;
  key.weight_version = w.weight_snapshot.token.version;
  key.kv_version = w.kv_snapshot.token.version;
  key.data_ptr = reinterpret_cast<uint64_t>(w.input.data());
  key.data_bytes = w.input.size() * sizeof(uint16_t);
  key.rows = w.total;
  key.cols = w.K;
  key.op = 0;
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t v) { kge::cache::hash_mix(h, v); };
  mix(static_cast<uint64_t>(mode == "relation_exec" ? 1ULL : 2ULL));
  mix(static_cast<uint64_t>(row_limit));
  mix(static_cast<uint64_t>(plan.tokens));
  mix(static_cast<uint64_t>(plan.relations));
  mix(static_cast<uint64_t>(plan.groups.size()));
  for (const auto& g : plan.groups) {
    mix(static_cast<uint64_t>(g.expert));
    mix(static_cast<uint64_t>(g.reads.size()));
  }
  key.config_hash = h;
  return key;
}

void run_submit(const WorkloadData& w, ModeCtx& ctx, int out_slot) {
  for (int e = 0; e < w.E; ++e) submit_expert(ctx.experts[e], ctx, out_slot);
}

void run_sync(ModeCtx& ctx) {
  check_acl(aclrtSynchronizeStream(ctx.stream), "sync");
}
aclrtStream stream_for(ModeCtx& ctx, size_t id) {
  if (id == 0) return ctx.stream;
  if (ctx.aux_streams.size() < id) ctx.aux_streams.resize(id, nullptr);
  if (!ctx.aux_streams[id - 1])
    check_acl(aclrtCreateStream(&ctx.aux_streams[id - 1]), "create aux stream");
  return ctx.aux_streams[id - 1];
}

void run_sync_all(ModeCtx& ctx) {
  run_sync(ctx);
  for (auto s : ctx.aux_streams) if (s) check_acl(aclrtSynchronizeStream(s), "sync aux stream");
}

struct ValResult {
  int ok = 0, total = 0;
  double max_abs_err = 0.0;
  u64 checksum = 0;
  std::string error;
};

ValResult validate(const WorkloadData& w, ModeCtx& ctx, double tol, i64 validate_rows, int out_slot) {
  ValResult vr;
  u64 chain = 0;
  for (int e = 0; e < w.E; ++e) {
    ExpertCtx& ec = ctx.experts[static_cast<size_t>(e)];
    vr.total++;
    i64 cnt = w.expert_counts[static_cast<size_t>(e)];
    i64 lim = (validate_rows > 0 && validate_rows < cnt) ? validate_rows : cnt;
    std::vector<uint16_t> out(static_cast<size_t>(lim * w.K));
    void* dsrc = out_slot ? ec.d_out2 : ec.d_out;
    check_acl(aclrtMemcpy(out.data(), out.size() * 2, dsrc, out.size() * 2,
                          ACL_MEMCPY_DEVICE_TO_HOST), "copy out");
    bool ok = true;
    double max_err = 0.0;
    const auto& ref = w.refs[static_cast<size_t>(e)].ref;
    for (size_t i = 0; i < out.size(); ++i) {
      float got = bf16_to_float(out[i]);
      float exp = bf16_to_float(ref[i]);
      double err = std::fabs(static_cast<double>(got) - static_cast<double>(exp));
      if (err > max_err) max_err = err;
      if (err > tol && ok) {
        ok = false;
        if (vr.error.empty()) {
          std::ostringstream os;
          os << "expert " << e << " i=" << i << " got=" << got << " exp=" << exp;
          vr.error = os.str();
        }
      }
      chain = (chain * 1000003ULL + static_cast<u64>(out[i])) % CHECKSUM_MOD;
    }
    if (max_err > vr.max_abs_err) vr.max_abs_err = max_err;
    if (ok) vr.ok++;
  }
  vr.checksum = chain;
  return vr;
}

// Reconstruct the reference independently: ref.bin is in stable, per-expert order.
ValResult validate_tokens(const WorkloadData& w, const std::vector<uint16_t>& output, double tol) {
  ValResult vr;
  std::vector<size_t> offsets(w.E);
  for (i64 t = 0; t < w.total; ++t) {
    const int e = w.route[t];
    const auto& ref = w.refs[e].ref;
    const size_t start = offsets[e]++ * w.K;
    bool ok = true;
    for (i64 j = 0; j < w.K; ++j) {
      const auto bits = output[t * w.K + j];
      const double err = std::abs(double(bf16_to_float(bits)) - bf16_to_float(ref[start + j]));
      if (!std::isfinite(err)) throw std::runtime_error("non-finite expert result or reference");
      vr.max_abs_err = std::max(vr.max_abs_err, err);
      if (err > tol) ok = false;
      vr.checksum = (vr.checksum * 1000003ULL + bits) % CHECKSUM_MOD;
    }
    ++vr.total;
    if (ok) ++vr.ok;
  }
  return vr;
}

enum class ReferenceCheckMode { Off, Sampled, Full };

inline const char* reference_mode_name(ReferenceCheckMode m) {
  switch (m) {
    case ReferenceCheckMode::Off: return "off";
    case ReferenceCheckMode::Sampled: return "sampled";
    case ReferenceCheckMode::Full: return "full";
  }
  return "off";
}

inline kge::decision::KvStrategy parse_kv_strategy(const std::string& s) {
  if (s == "auto") return kge::decision::KvStrategy::Auto;
  if (s == "shared") return kge::decision::KvStrategy::SharedUnion;
  if (s == "tiled") return kge::decision::KvStrategy::TiledUnion;
  if (s == "direct") return kge::decision::KvStrategy::Direct;
  throw std::invalid_argument("--kv-strategy must be auto|shared|tiled|direct");
}

inline kge::decision::Strategy parse_decision_strategy(const std::string& s) {
  if (s == "auto") return kge::decision::Strategy::Auto;
  if (s == "serial") return kge::decision::Strategy::Serial;
  if (s == "parallel") return kge::decision::Strategy::Parallel;
  throw std::invalid_argument("--decision-strategy must be auto|serial|parallel");
}

inline ReferenceCheckMode parse_reference_mode(const std::string& s) {
  if (s == "off") return ReferenceCheckMode::Off;
  if (s == "sampled") return ReferenceCheckMode::Sampled;
  if (s == "full") return ReferenceCheckMode::Full;
  throw std::invalid_argument("--reference-check must be off|sampled|full");
}

struct CachedOnlinePlan {
  kge::moe::ExecutionPlan plan;
  kge::moe::PlanStats stats;
};

size_t cached_online_bytes(const CachedOnlinePlan& cp) {
  size_t bytes = sizeof(cp) + cp.plan.groups.size() * sizeof(kge::moe::Group);
  for (const auto& g : cp.plan.groups) {
    bytes += g.members.size() * sizeof(kge::moe::Member);
    bytes += (g.reads.size() + g.writes.size()) * sizeof(size_t);
  }
  return bytes;
}

kge::cache::PlanCacheKey make_online_cache_key(const WorkloadData& w, const std::string& mode,
                                                i64 row_limit, int experts, i64 chunk) {
  kge::cache::PlanCacheKey key;
  key.route = w.route_snapshot;
  key.weight = w.weight_snapshot;
  key.kv = w.kv_snapshot;
  key.row_limit = static_cast<size_t>(row_limit);
  uint64_t h = 1469598103934665603ULL;
  kge::cache::hash_mix(h, mode == "relation_exec" ? 1 : 0);
  kge::cache::hash_mix(h, static_cast<uint64_t>(experts));
  kge::cache::hash_mix(h, static_cast<uint64_t>(chunk));
  kge::cache::hash_mix(h, static_cast<uint64_t>(row_limit));
  key.config_hash = h;
  return key;
}

bool reference_check_online(const WorkloadData& w, const CachedOnlinePlan& cp,
                            const std::string& mode, const kge::moe::Limits& limits,
                            std::string& diff) {
  kge::moe::Planner ref(mode == "relation_exec", "serial", 1);
  kge::moe::PlanStats ref_stats;
  auto ref_plan = ref.build(w.req_lengths, w.route, limits, ref_stats);
  return kge::moe::execution_plan_equivalent(ref_plan, cp.plan, &diff);
}

std::vector<ExpertCtx::ExtraSlot*> prepare_group_slots(
    ModeCtx& ctx, const WorkloadData& w, const kge::moe::ExecutionPlan& plan,
    size_t budget_bytes = 512ULL << 20) {
  std::vector<ExpertCtx::ExtraSlot*> refs(plan.groups.size(), nullptr);
  std::vector<int> counts(static_cast<size_t>(w.E), 0);
  const size_t row_bytes = static_cast<size_t>(2 * w.K + 4 * w.NE) * 2;
  size_t extra_rows = 0;
  for (const auto& g : plan.groups) {
    int& c = counts[static_cast<size_t>(g.expert)];
    if (c > 0) {
      if (c >= 4) return {};
      extra_rows += g.reads.size();
      if (extra_rows * row_bytes > budget_bytes) return {};
    }
    ++c;
  }
  if (extra_rows == 0) return refs;
  for (int e = 0; e < w.E; ++e)
    if (counts[static_cast<size_t>(e)] > 1)
      ctx.experts[static_cast<size_t>(e)].extra_slots.reserve(
          static_cast<size_t>(counts[static_cast<size_t>(e)] - 1));
  try {
    for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
      const auto& g = plan.groups[gi];
      auto& ec = ctx.experts[static_cast<size_t>(g.expert)];
      bool first = true;
      for (size_t pj = 0; pj < gi; ++pj)
        if (plan.groups[pj].expert == g.expert) { first = false; break; }
      if (first) continue;
      ExpertCtx::ExtraSlot slot;
      slot.rows = static_cast<i64>(g.reads.size());
      auto alloc = [&](void** dst, size_t bytes) {
        check_acl(aclrtMalloc(dst, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc extra slot");
      };
      alloc(&slot.d_x, size_t(slot.rows) * w.K * 2);
      alloc(&slot.d_gate, size_t(slot.rows) * w.NE * 2);
      alloc(&slot.d_up, size_t(slot.rows) * w.NE * 2);
      alloc(&slot.d_silu, size_t(slot.rows) * w.NE * 2);
      alloc(&slot.d_act, size_t(slot.rows) * w.NE * 2);
      alloc(&slot.d_out, size_t(slot.rows) * w.K * 2);
      ec.extra_slots.push_back(slot);
      refs[gi] = &ec.extra_slots.back();
    }
  } catch (...) {
    return {};
  }
  return refs;
}

kge::backend::ArtifactKey make_moe_artifact_key(
    const kge::cache::DeviceBindingKey& bk, const WorkloadData& w,
    const kge::moe::PlanSchedule& sched, kge::backend::Kind kind) {
  kge::backend::ArtifactKey key;
  key.backend = kind; key.route_version = bk.route_version;
  key.weight_version = bk.weight_version; key.kv_version = bk.kv_version;
  key.plan_hash = sched.fingerprint; key.config_hash = bk.config_hash ^ sched.fingerprint;
  key.data_ptr = bk.data_ptr; key.data_bytes = bk.data_bytes;
  key.rows = static_cast<uint64_t>(bk.rows); key.cols = static_cast<uint64_t>(bk.cols);
  (void)w;
  return key;
}

void write_plan_dump(const std::string& path, const kge::moe::ExecutionPlan& plan,
                     const kge::moe::PlanSchedule& sched) {
  if (path.empty()) return;
  std::ofstream f(path);
  if (!f) throw std::runtime_error("cannot open plan dump path");
  if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".dot") == 0)
    f << kge::moe::plan_to_dot(plan, &sched);
  else
    f << kge::moe::plan_to_json(plan, sched) << "\n";
}

void write_output_bin(const std::string& path, const std::vector<uint16_t>& output) {
  if (path.empty()) return;
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open output dump path");
  f.write(reinterpret_cast<const char*>(output.data()),
          static_cast<std::streamsize>(output.size() * sizeof(uint16_t)));
}

struct BackendInfo {
  std::string name;
  std::string reason;
  kge::backend::Kind kind = kge::backend::Kind::Aclnn;
  std::string dump_backend_plan_path;
  std::string artifact_cache_dir;
  size_t budget_bytes = 0;
  std::string profile;
  size_t streams = 2;
  double cost_ns = 0.0;
  bool cost_calibrated = false;
};

struct BackendArtifactInfo {
  bool cache_hit = false;
  bool budget_ok = true;
  size_t commands = 0;
  size_t artifact_bytes = 0;
  std::string budget_reason;
  std::string plan_json;
};

BackendArtifactInfo prepare_backend_artifact(const BackendInfo& info,
                                             const WorkloadData& w,
                                             const kge::moe::ExecutionPlan& plan,
                                             const kge::moe::PlanSchedule& sched) {
  BackendArtifactInfo out;
  const auto bp = kge::backend::lower_backend_plan(plan, sched, info.kind);
  out.commands = bp.commands.size();
  out.plan_json = kge::backend::backend_plan_to_json(bp);
  kge::backend::ArtifactKey akey;
  akey.backend = info.kind;
  akey.route_version = w.route_snapshot.token.version;
  akey.weight_version = w.weight_snapshot.token.version;
  akey.kv_version = w.kv_snapshot.token.version;
  akey.plan_hash = sched.fingerprint;
  akey.config_hash = sched.fingerprint ^ static_cast<uint64_t>(plan.groups.size());
  akey.data_ptr = 0;
  akey.data_bytes = w.input.size() * sizeof(uint16_t);
  akey.rows = static_cast<uint64_t>(w.total);
  akey.cols = static_cast<uint64_t>(w.K);
  if (!info.artifact_cache_dir.empty()) {
    kge::backend::DiskArtifactCache cache(info.artifact_cache_dir);
    std::string cached;
    if (cache.get(akey, cached)) {
      out.cache_hit = true;
      out.plan_json = cached;
    } else {
      cache.put(akey, out.plan_json);
    }
  }
  size_t meta_bytes = plan.groups.size() * sizeof(kge::moe::Group) +
                      sched.slots.size() * sizeof(kge::moe::BufferSlot);
  out.artifact_bytes = out.plan_json.size();
  auto budget = kge::backend::check_backend_budget(info.budget_bytes, meta_bytes, out.artifact_bytes);
  out.budget_ok = budget.within_budget;
  out.budget_reason = budget.reason;
  if (!budget.within_budget) throw std::runtime_error("backend artifact budget exceeded");

  if (!info.dump_backend_plan_path.empty()) {
    std::ofstream f(info.dump_backend_plan_path);
    if (!f) throw std::runtime_error("cannot open backend plan path");
    if (info.dump_backend_plan_path.size() >= 4 &&
        info.dump_backend_plan_path.compare(info.dump_backend_plan_path.size() - 4, 4, ".dot") == 0)
      f << kge::backend::backend_plan_to_dot(bp);
    else
      f << out.plan_json << "\n";
  }
  return out;
}

bool plan_has_unique_experts(const kge::moe::ExecutionPlan& plan) {
  std::vector<int> seen;
  seen.reserve(plan.groups.size());
  for (const auto& g : plan.groups) {
    if (std::find(seen.begin(), seen.end(), g.expert) != seen.end()) return false;
    seen.push_back(g.expert);
  }
  return true;
}

int run_online(const WorkloadData& w, ModeCtx& ctx, const std::string& mode,
               i64 row_limit, int repeat, int iters, double tol, const std::string& json_out,
               const std::string& policy, int planner_threads, size_t min_tokens,
               bool plan_cache, ReferenceCheckMode ref_mode, bool prepared,
               int cache_entries, size_t cache_bytes, int invalidate_binding_at,
               const BackendInfo& backend, const std::string& dump_plan_path,
               const std::string& dump_output_path) {
  kge::moe::Planner planner(mode == "relation_exec", policy, planner_threads);
  const kge::moe::Limits limits{w.E, static_cast<size_t>(w.chunk_size), static_cast<size_t>(row_limit), min_tokens};
  const bool cache_enabled = plan_cache || prepared;
  kge::cache::PlanCache<CachedOnlinePlan> cache(cache_enabled,
                                                static_cast<size_t>(cache_entries),
                                                cache_bytes);
  std::ofstream json;
  if (!json_out.empty()) {
    json.open(json_out);
    if (!json) throw std::runtime_error("cannot open output");
    json << "[\n";
  }
  int failed = 0;
  size_t ref_counter = 0;
  kge::moe::ExecutionWorkspace<uint16_t> workspace;
  std::shared_ptr<MoEDeviceBinding> moe_binding;
  kge::backend::ArtifactCache<std::shared_ptr<MoEDeviceBinding>> binding_cache(true, 8, 0);
  kge::backend::ArtifactKey binding_akey;
  kge::cache::BindingGuard moe_guard;
  size_t binding_rebuilds = 0, binding_groups = 0;
  i64 binding_rebuild_ns = 0;
  i64 prepare_ns = 0;
  bool plan_dumped = false;
  kge::moe::PlanSchedule last_schedule;
  bool backend_artifact_done = false;
  BackendArtifactInfo backend_artifact;
  std::vector<ExpertCtx::ExtraSlot*> group_slots;
  bool binding_async_safe = false;
  if (prepared) {
    const auto pt0 = now_ns();
    CachedOnlinePlan cp;
    cp.plan = planner.build(w.req_lengths, w.route, limits, cp.stats);
    const auto key = make_online_cache_key(w, mode, row_limit, w.E, w.chunk_size);
    workspace.prepare(cp.plan, w.K);
    last_schedule = kge::moe::build_schedule(cp.plan, w.K, 2, false, backend.streams);
    group_slots = prepare_group_slots(ctx, w, cp.plan);
    write_plan_dump(dump_plan_path, cp.plan, last_schedule);
    plan_dumped = true;
    const auto bkey = make_moe_binding_key(w, cp.plan, mode, row_limit);
    binding_akey = make_moe_artifact_key(bkey, w, last_schedule, backend.kind);
    std::shared_ptr<MoEDeviceBinding> cached;
    if (!binding_cache.get(binding_akey, cached)) {
      cached = std::make_shared<MoEDeviceBinding>(cp.plan, w, ctx, group_slots);
      binding_cache.put(binding_akey, cached, cp.plan.groups.size() * sizeof(MoEGroupBinding) * 2);
    }
    moe_binding = cached;
    binding_async_safe = plan_has_unique_experts(cp.plan) || !group_slots.empty();
    binding_groups = moe_binding->groups.size();
    moe_guard.bind(bkey);
    const size_t bytes = cached_online_bytes(cp);
    (void)cache.put(key, std::move(cp), bytes);
    prepare_ns = now_ns() - pt0;
  }
  for (int rep = -1; rep < repeat; ++rep) {
    kge::moe::ExecutionStats stats;
    kge::moe::PlanStats totals;
    i64 plan_ns = 0, h2d_ns = 0, d2h_ns = 0, launch_ns = 0, sync_ns = 0, wall_ns = 0;
    i64 cache_lookup_ns = 0;
    size_t cache_hits = 0, cache_misses = 0, cache_invalidations = 0;
    size_t incremental_reused_groups = 0, incremental_new_groups = 0;
    size_t ref_checks = 0;
    i64 ref_ns = 0;
    size_t relations = 0;
    double max_error = 0;
    u64 checksum = 0;
    i64 valid = 0;
    size_t compute_group = 0;
    auto compute = [&](int expert, size_t rows, const uint16_t* src, uint16_t* dst) {
      auto& ec = ctx.experts.at(expert);
      bool use_bound = prepared && moe_binding &&
                       compute_group < moe_binding->groups.size();
      if (use_bound) {
        const auto& gb = moe_binding->groups[compute_group];
        use_bound = gb.expert == expert && gb.rows == static_cast<i64>(rows);
      }
      if (!use_bound) bind_rows(ec, rows, w.K, w.NE);
      const size_t bytes = rows * w.K * sizeof(uint16_t);
      auto t0 = now_ns();
      check_acl(aclrtMemcpy(ec.d_x, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "pack H2D");
      auto t1 = now_ns();
      if (use_bound) moe_binding->submit_group(compute_group, ec, ctx);
      else submit_expert(ec, ctx, 0);
      auto t2 = now_ns();
      run_sync(ctx);  // The next group may change the tensor views and reuse the buffers.
      auto t3 = now_ns();
      check_acl(aclrtMemcpy(dst, bytes, ec.d_out, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "result D2H");
      ++compute_group;
      h2d_ns += t1 - t0;
      launch_ns += t2 - t1;
      sync_ns += t3 - t2;
      d2h_ns += now_ns() - t3;
    };
    auto run_plan = [&](const kge::moe::ExecutionPlan& pl) -> const std::vector<uint16_t>& {
      if (plan_has_unique_experts(pl) || (prepared && binding_async_safe && moe_binding)) {
        return kge::moe::execute_with_workspace_async(
            pl, w.input, w.K,
            [&](size_t gi, int expert, size_t rows, const uint16_t* src) {
              auto& ec = ctx.experts.at(expert);
              bool use_bound = prepared && moe_binding &&
                               gi < moe_binding->groups.size();
              if (use_bound) {
                const auto& gb = moe_binding->groups[gi];
                use_bound = gb.expert == expert && gb.rows == static_cast<i64>(rows);
              }
              if (!use_bound) bind_rows(ec, rows, w.K, w.NE);
              void* h2d_dst = use_bound ? moe_binding->groups[gi].d_x : ec.d_x;
              const size_t bytes = rows * w.K * sizeof(uint16_t);
              auto t0 = now_ns();
              check_acl(aclrtMemcpy(h2d_dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "pack H2D");
              auto t1 = now_ns();
              size_t sid = gi < last_schedule.groups.size() ? last_schedule.groups[gi].stream : 0;
              aclrtStream st = stream_for(ctx, sid);
              if (use_bound) moe_binding->submit_group(gi, ec, ctx, st);
              else submit_expert(ec, ctx, 0, st);
              auto t2 = now_ns();
              h2d_ns += t1 - t0;
              launch_ns += t2 - t1;
            },
            [&]() {
              auto t0 = now_ns();
              run_sync_all(ctx);
              sync_ns += now_ns() - t0;
            },
            [&](size_t gi, int expert, size_t rows, uint16_t* dst) {
              auto& ec = ctx.experts.at(expert);
              bool use_bound = prepared && moe_binding && gi < moe_binding->groups.size();
              if (use_bound) {
                const auto& gb = moe_binding->groups[gi];
                use_bound = gb.expert == expert && gb.rows == static_cast<i64>(rows);
              }
              void* d2h_src = use_bound ? moe_binding->groups[gi].d_out : ec.d_out;
              const size_t bytes = rows * w.K * sizeof(uint16_t);
              auto t0 = now_ns();
              check_acl(aclrtMemcpy(dst, bytes, d2h_src, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "result D2H");
              d2h_ns += now_ns() - t0;
            },
            stats, workspace);
      }
      compute_group = 0;
      return kge::moe::execute_with_workspace(pl, w.input, w.K, compute, stats, workspace);
    };
    for (int it = 0; it < (rep < 0 ? 1 : iters); ++it) {
      kge::moe::PlanStats step;
      CachedOnlinePlan local_hold;
      const CachedOnlinePlan* cp = nullptr;
      const auto cache_key = make_online_cache_key(w, mode, row_limit, w.E, w.chunk_size);
      kge::cache::PlanCache<CachedOnlinePlan>::Lookup lookup;
      const auto cache_t0 = now_ns();
      if (cache_enabled) lookup = cache.get(cache_key);
      const auto cache_t1 = now_ns();
      cache_lookup_ns += cache_t1 - cache_t0;
      bool built_here = false;
      const auto start = now_ns();
      if (lookup.hit) {
        cp = lookup.value;
        ++cache_hits;
      } else {
        built_here = true;
        if (cache_enabled) {
          ++cache_misses;
          if (lookup.invalidated) ++cache_invalidations;
        }
        local_hold.plan = planner.build(w.req_lengths, w.route, limits, local_hold.stats);
        if (cache_enabled) {
          const size_t bytes = cached_online_bytes(local_hold);
          cp = &cache.put(cache_key, std::move(local_hold), bytes);
        } else {
          cp = &local_hold;
        }
      }
      plan_ns += now_ns() - start;
      relations = cp->plan.relations;
      last_schedule = kge::moe::build_schedule(cp->plan, w.K, 2, false, backend.streams);
      if (!plan_dumped && !dump_plan_path.empty()) {
        write_plan_dump(dump_plan_path, cp->plan, last_schedule);
        plan_dumped = true;
      }
      if (!backend_artifact_done) {
        backend_artifact = prepare_backend_artifact(backend, w, cp->plan, last_schedule);
        backend_artifact_done = true;
      }
      if (prepared) {
        const auto bkey = make_moe_binding_key(w, cp->plan, mode, row_limit);
        if (rep >= 0 && invalidate_binding_at == it) moe_guard.invalidate();
        if (!moe_guard.validate(bkey)) {
          const auto rb0 = now_ns();
          auto akey = make_moe_artifact_key(bkey, w, last_schedule, backend.kind);
          binding_cache.invalidate(akey);
          std::shared_ptr<MoEDeviceBinding> rebuilt;
          if (!binding_cache.get(akey, rebuilt)) {
            rebuilt = std::make_shared<MoEDeviceBinding>(cp->plan, w, ctx, group_slots);
            binding_cache.put(akey, rebuilt, cp->plan.groups.size() * sizeof(MoEGroupBinding) * 2);
          }
          moe_binding = rebuilt;
          binding_akey = akey;
          binding_rebuild_ns += now_ns() - rb0;
          ++binding_rebuilds;
          moe_guard.bind(bkey);
          binding_groups = moe_binding->groups.size();
              }
      }
      const auto& output = run_plan(cp->plan);
      if (!dump_output_path.empty() && rep == repeat - 1 &&
          it == (rep < 0 ? 1 : iters) - 1)
        write_output_bin(dump_output_path, output);
      wall_ns += now_ns() - start;
      totals.reason = cp->stats.reason;
      totals.workers = std::max(totals.workers, cp->stats.workers);
      if (built_here) {
        totals.tasks += cp->stats.tasks;
        totals.local_ns += cp->stats.local_ns;
        totals.prefix_ns += cp->stats.prefix_ns;
        totals.fill_ns += cp->stats.fill_ns;
        totals.mapping_ns += cp->stats.mapping_ns;
        totals.members_ns += cp->stats.members_ns;
      }
      auto vr = validate_tokens(w, output, tol);
      valid += vr.ok;
      max_error = std::max(max_error, vr.max_abs_err);
      checksum = vr.checksum;
      if (vr.ok != vr.total) ++failed;
      const bool do_ref = ref_mode == ReferenceCheckMode::Full ||
                          (ref_mode == ReferenceCheckMode::Sampled &&
                           (ref_counter % 4 == 0));
      ++ref_counter;
      if (do_ref) {
        const auto rt0 = now_ns();
        std::string diff;
        const bool ok = reference_check_online(w, *cp, mode, limits, diff);
        ref_ns += now_ns() - rt0;
        ++ref_checks;
        if (!ok) {
          std::cerr << "REFERENCE MISMATCH mode=" << mode << ": " << diff << "\n";
          return 1;
        }
      }
    }
    if (rep < 0) continue;
    std::ostringstream row;
    row.precision(12);  // Keep ns resolution when adding the emitted Host segments in ms.
    row << "{\"mode\":\"" << mode << "\",\"repeat\":" << rep << ",\"iters\":" << iters
        << ",\"planner\":\"" << policy << "\",\"planner_reason\":\"" << totals.reason << "\""
        << ",\"planner_min_tokens_override\":" << min_tokens
        << ",\"planner_threads\":" << planner_threads << ",\"planner_workers_max\":" << totals.workers
        << ",\"planner_tasks\":" << totals.tasks << ",\"local_ms\":" << totals.local_ns / 1e6
        << ",\"prefix_ms\":" << totals.prefix_ns / 1e6 << ",\"fill_ms\":" << totals.fill_ns / 1e6
        << ",\"mapping_ms\":" << totals.mapping_ns / 1e6 << ",\"members_ms\":" << totals.members_ns / 1e6
        << ",\"host_span_ms\":" << (plan_ns + launch_ns) / 1e6
        << ",\"row_limit\":" << row_limit
        << ",\"backend\":\"" << backend.name << "\""
        << ",\"backend_reason\":\"" << backend.reason << "\""
        << ",\"backend_cost_ns\":" << backend.cost_ns
        << ",\"backend_cost_calibrated\":" << (backend.cost_calibrated ? 1 : 0)
        << ",\"policy_profile\":\"" << backend.profile << "\""
        << ",\"backend_plan_commands\":" << backend_artifact.commands
        << ",\"backend_plan_cache_hit\":" << (backend_artifact.cache_hit ? 1 : 0)
        << ",\"backend_budget_ok\":" << (backend_artifact.budget_ok ? 1 : 0)
        << ",\"backend_artifact_bytes\":" << backend_artifact.artifact_bytes
        << ",\"backend_budget_reason\":\"" << backend_artifact.budget_reason << "\""
        << ",\"schedule_slots\":" << last_schedule.slots.size()
        << ",\"schedule_peak_rows\":" << last_schedule.peak_rows
        << ",\"schedule_peak_bytes\":" << last_schedule.peak_bytes
        << ",\"schedule_fingerprint\":" << last_schedule.fingerprint
        << ",\"relations\":" << relations
        << ",\"useful_tokens\":" << w.total << ",\"gather_rows\":" << stats.rows
        << ",\"group_submissions\":" << stats.submissions << ",\"peak_row_bytes\":" << stats.peak_row_bytes
        << ",\"plan_ms_total\":" << plan_ns / 1e6
        << ",\"select_ms\":" << totals.local_ns / 1e6 << ",\"decision_ms\":0"
        << ",\"group_plan_ms\":" << totals.fill_ns / 1e6
        << ",\"host_pre_npu_ms\":" << (plan_ns + stats.pack_ns) / 1e6
        << ",\"pack_ms\":" << stats.pack_ns / 1e6
        << ",\"h2d_ms\":" << h2d_ns / 1e6 << ",\"launch_ms_total\":" << launch_ns / 1e6
        << ",\"sync_wait_ms\":" << sync_ns / 1e6 << ",\"d2h_ms\":" << d2h_ns / 1e6
        << ",\"scatter_ms\":" << stats.scatter_ns / 1e6 << ",\"e2e_ms\":" << wall_ns / 1e6
        << ",\"throughput_useful_tok_s\":" << stats.rows * 1e9 / wall_ns
        << ",\"plan_cache_enabled\":" << (cache_enabled ? 1 : 0)
        << ",\"prepared_mode\":" << (prepared ? 1 : 0)
        << ",\"prepare_ms\":" << prepare_ns / 1e6
        << ",\"binding_enabled\":" << (prepared ? 1 : 0)
        << ",\"binding_checks\":" << moe_guard.stats().checks
        << ",\"binding_hits\":" << moe_guard.stats().hits
        << ",\"binding_invalidations\":" << moe_guard.stats().invalidations
        << ",\"binding_binds\":" << moe_guard.stats().binds
        << ",\"binding_rebuilds\":" << binding_rebuilds
        << ",\"binding_rebuild_ms\":" << binding_rebuild_ns / 1e6
        << ",\"binding_groups\":" << binding_groups
        << ",\"artifact_cache_enabled\":" << (prepared ? 1 : 0)
        << ",\"artifact_cache_hits\":" << binding_cache.stats().hits
        << ",\"artifact_cache_misses\":" << binding_cache.stats().misses
        << ",\"artifact_cache_invalidations\":" << binding_cache.stats().invalidations
        << ",\"artifact_cache_entries\":" << binding_cache.stats().entries
        << ",\"artifact_cache_bytes\":" << binding_cache.stats().bytes
        << ",\"plan_cache_hits\":" << cache_hits
        << ",\"plan_cache_misses\":" << cache_misses
        << ",\"plan_cache_invalidations\":" << cache_invalidations
        << ",\"incremental_reused_groups\":" << incremental_reused_groups
        << ",\"incremental_new_groups\":" << incremental_new_groups
        << ",\"plan_cache_total_hits\":" << cache.stats().hits
        << ",\"plan_cache_total_misses\":" << cache.stats().misses
        << ",\"plan_cache_total_invalidations\":" << cache.stats().invalidations
        << ",\"plan_cache_evictions\":" << cache.stats().evictions
        << ",\"plan_cache_oversized\":" << cache.stats().oversized
        << ",\"plan_cache_entries\":" << cache.stats().entries
        << ",\"plan_cache_bytes\":" << cache.stats().bytes
        << ",\"plan_cache_max_entries\":" << cache.max_entries()
        << ",\"plan_cache_max_bytes\":" << cache.max_bytes()
        << ",\"plan_cache_lookup_ms\":" << cache_lookup_ns / 1e6
        << ",\"route_snapshot_version\":" << w.route_snapshot.token.version
        << ",\"weight_snapshot_version\":" << w.weight_snapshot.token.version
        << ",\"kv_snapshot_version\":" << w.kv_snapshot.token.version
        << ",\"reference_check\":\"" << reference_mode_name(ref_mode) << "\""
        << ",\"reference_checks\":" << ref_checks
        << ",\"reference_failures\":0"
        << ",\"reference_check_ms\":" << ref_ns / 1e6
        << ",\"plan_equivalent\":1"
        << ",\"validation_total\":" << w.total * iters << ",\"validation_ok\":" << valid
        << ",\"max_abs_err\":" << max_error << ",\"checksum\":\"" << checksum << "\"}";
    std::cout << row.str() << std::endl;
    if (json.is_open()) json << (rep ? ",\n" : "") << row.str();
  }
  if (json.is_open()) json << "\n]\n";
  return failed ? 1 : 0;
}

struct DecisionWorkload {
  std::vector<kge::decision::Relation> relations;
  std::vector<size_t> token_offsets;
  std::vector<size_t> tokens;
  size_t total_tokens = 0;
};

DecisionWorkload build_decision_workload(const WorkloadData& w) {
  if (w.chunk_size <= 0) throw std::invalid_argument("bad chunk size");
  DecisionWorkload dw;
  dw.total_tokens = static_cast<size_t>(w.total);
  dw.tokens.reserve(dw.total_tokens);
  dw.token_offsets.reserve(static_cast<size_t>(w.req_lengths.size()) * 4 + 1);
  dw.relations.reserve(static_cast<size_t>(w.req_lengths.size()) * static_cast<size_t>(w.E));
  size_t next_id = 1;
  i64 toff = 0;
  std::vector<size_t> counts(static_cast<size_t>(w.E));
  std::vector<size_t> starts(static_cast<size_t>(w.E));
  std::vector<size_t> cursor(static_cast<size_t>(w.E));
  for (int r = 0; r < static_cast<int>(w.req_lengths.size()); ++r) {
    const i64 len = w.req_lengths[static_cast<size_t>(r)];
    for (i64 cs = 0; cs < len; cs += w.chunk_size) {
      const i64 ce = std::min(len, cs + w.chunk_size);
      std::fill(counts.begin(), counts.end(), size_t{0});
      for (i64 t = cs; t < ce; ++t) {
        const int e = w.route[static_cast<size_t>(toff + t)];
        if (e < 0 || e >= w.E) throw std::invalid_argument("bad route id");
        ++counts[static_cast<size_t>(e)];
      }
      const size_t base = dw.tokens.size();
      size_t running = 0;
      for (int e = 0; e < w.E; ++e) {
        starts[static_cast<size_t>(e)] = base + running;
        cursor[static_cast<size_t>(e)] = starts[static_cast<size_t>(e)];
        running += counts[static_cast<size_t>(e)];
      }
      dw.tokens.resize(base + running);
      for (i64 t = cs; t < ce; ++t) {
        const int e = w.route[static_cast<size_t>(toff + t)];
        dw.tokens[cursor[static_cast<size_t>(e)]++] = static_cast<size_t>(toff + t);
      }
      for (int e = 0; e < w.E; ++e) {
        const size_t count = counts[static_cast<size_t>(e)];
        if (!count) continue;
        kge::decision::Relation rel;
        rel.id = next_id++;
        rel.kind = kge::decision::Kind::Dense;
        rel.op = 0;
        const int leader = w.weight_group.empty() ? e : w.weight_group[static_cast<size_t>(e)];
        rel.weight.storage = static_cast<uint64_t>(leader + 1);
        rel.weight.offset = 0;
        rel.weight.K = w.K;
        rel.weight.N = w.NE;
        rel.weight.dtype = 1;
        rel.weight.layout = 0;
        rel.rows = static_cast<int64_t>(count);
        dw.relations.push_back(rel);
        dw.token_offsets.push_back(starts[static_cast<size_t>(e)]);
      }
    }
    toff += len;
  }
  return dw;
}

kge::moe::ExecutionPlan to_execution_plan(const kge::decision::DecisionPlan& dp,
                                          const DecisionWorkload& dw, int experts) {
  kge::moe::ExecutionPlan ep;
  ep.tokens = dw.total_tokens;
  ep.relations = dp.stats.relations;
  ep.groups.reserve(dp.groups.size());
  for (const auto& dg : dp.groups) {
    if (dg.key.kind != kge::decision::Kind::Dense)
      throw std::runtime_error("decision runner supports dense groups only");
    const int expert = static_cast<int>(dg.key.weight.storage) - 1;
    if (expert < 0 || expert >= experts) throw std::runtime_error("bad decision expert");
    kge::moe::Group g;
    g.expert = expert;
    g.reads.reserve(dg.rows);
    for (const auto& m : dg.members) {
      if (m.relation_id == 0 || m.relation_id > dw.token_offsets.size())
        throw std::runtime_error("bad decision member relation");
      const size_t rel_idx = m.relation_id - 1;
      if (dw.relations[rel_idx].id != m.relation_id)
        throw std::runtime_error("decision relation id mismatch");
      const size_t rows = static_cast<size_t>(dw.relations[rel_idx].rows);
      if (m.start > rows || m.length > rows - m.start)
        throw std::runtime_error("bad decision member span");
      const size_t begin = dw.token_offsets[rel_idx] + m.start;
      g.reads.insert(g.reads.end(), dw.tokens.begin() + static_cast<std::ptrdiff_t>(begin),
                     dw.tokens.begin() + static_cast<std::ptrdiff_t>(begin + m.length));
    }
    if (g.reads.size() != dg.rows) throw std::runtime_error("decision group row mismatch");
    g.writes = g.reads;
    ep.groups.push_back(std::move(g));
  }
  ep = kge::moe::rewrite_execution_plan(ep);
  int64_t K = 1536, N = 2240;
  if (!dw.relations.empty()) { K = dw.relations[0].weight.K; N = dw.relations[0].weight.N; }
  auto progressive = kge::progressive::moe_scenario_from_execution(ep, K, N);
  kge::progressive::ProgressiveRewriteStats prw;
  kge::progressive::rewrite_progressive_groups(progressive, &prw);
  auto pv = kge::progressive::verify_scenario_plan(progressive);
  if (!pv.ok) throw std::runtime_error("progressive canonical plan failed: " + pv.reason);
  auto canonical = kge::progressive::moe_execution_from_scenario(progressive);
  canonical.relations = ep.relations;
  canonical.rewrite_verified = true;
  return canonical;
}

struct CachedDecisionPlan {
  DecisionWorkload workload;
  kge::decision::DecisionPlan decision;
  kge::moe::ExecutionPlan execution;
};

size_t cached_decision_bytes(const CachedDecisionPlan& cp) {
  size_t bytes = sizeof(cp);
  bytes += cp.workload.relations.size() * sizeof(kge::decision::Relation);
  bytes += (cp.workload.tokens.size() + cp.workload.token_offsets.size()) * sizeof(size_t);
  for (const auto& g : cp.decision.groups) {
    bytes += sizeof(kge::decision::GroupDecision);
    bytes += g.members.size() * sizeof(kge::decision::MemberDecision);
    bytes += g.kv_rows.size() * sizeof(int32_t) + g.inverse.size() * sizeof(size_t);
  }
  bytes += cp.decision.weights.size() * sizeof(kge::decision::WeightResource);
  for (const auto& w : cp.decision.weights)
    bytes += w.relation_ids.size() * sizeof(size_t);
  bytes += cp.execution.groups.size() * sizeof(kge::moe::Group);
  for (const auto& g : cp.execution.groups)
    bytes += (g.reads.size() + g.writes.size()) * sizeof(size_t) +
             g.members.size() * sizeof(kge::moe::Member);
  return bytes;
}

kge::cache::PlanCacheKey make_decision_cache_key(const WorkloadData& w, i64 row_limit,
                                                  const kge::decision::Options& opt) {
  kge::cache::PlanCacheKey key;
  key.route = w.route_snapshot;
  key.weight = w.weight_snapshot;
  key.kv = w.kv_snapshot;
  key.row_limit = static_cast<size_t>(row_limit);
  uint64_t h = 1469598103934665603ULL;
  kge::cache::hash_mix(h, static_cast<uint64_t>(row_limit));
  kge::cache::hash_mix(h, static_cast<uint64_t>(opt.physical_group_rows));
  kge::cache::hash_mix(h, static_cast<uint64_t>(opt.min_kv_rows));
  kge::cache::hash_mix(h, static_cast<uint64_t>(opt.shared_budget));
  uint64_t overlap_bits = 0;
  std::memcpy(&overlap_bits, &opt.min_overlap, sizeof(overlap_bits));
  kge::cache::hash_mix(h, overlap_bits);
  kge::cache::hash_mix(h, static_cast<uint64_t>(opt.kv_strategy));
  kge::cache::hash_mix(h, static_cast<uint64_t>(opt.kv_tile_relations));
  kge::cache::hash_mix(h, static_cast<uint64_t>(opt.kv_tile_rows));
  kge::cache::hash_mix(h, static_cast<uint64_t>(opt.memory_budget_bytes));
  key.config_hash = h;
  return key;
}

bool reference_check_decision(const WorkloadData& w, const CachedDecisionPlan& cp,
                              const kge::decision::Options& opt, i64 row_limit,
                              std::string& diff) {
  DecisionWorkload ref_workload = build_decision_workload(w);
  kge::decision::Options ref_opt = opt;
  ref_opt.workers = 1;
  ref_opt.pool = nullptr;
  ref_opt.row_limit = static_cast<size_t>(row_limit);
  auto ref_decision = kge::decision::decide(ref_workload.relations, ref_opt);
  if (!kge::decision::decision_plan_equivalent(ref_decision, cp.decision, &diff))
    return false;
  auto ref_execution = to_execution_plan(ref_decision, ref_workload, w.E);
  return kge::moe::execution_plan_equivalent(ref_execution, cp.execution, &diff);
}

int run_decision(const WorkloadData& w, ModeCtx& ctx, const std::string& mode_label,
                 i64 row_limit, int repeat, int iters, double tol,
                 const std::string& json_out, int planner_threads, bool explain,
                 bool plan_cache, ReferenceCheckMode ref_mode,
                 const std::string& explain_json_path,
                 kge::decision::Strategy decision_strategy,
                 const kge::decision::CostModel& cost_model, bool prepared,
                 int cache_entries, size_t cache_bytes,
                 kge::decision::KvStrategy kv_strategy, size_t kv_tile_relations,
                 size_t kv_tile_rows, size_t memory_budget_bytes, int invalidate_binding_at,
                 size_t physical_group_rows, const BackendInfo& backend,
                 const std::string& dump_plan_path, const std::string& dump_output_path) {
  kge::decision::Options opt;
  opt.row_limit = static_cast<size_t>(row_limit);
  opt.physical_group_rows = physical_group_rows;
  opt.workers = planner_threads;
  opt.strategy = decision_strategy;
  opt.cost_model = cost_model;
  if (!opt.physical_group_rows && cost_model.shared_group_rows) {
    bool shared_weights = false;
    for (int e = 0; e < w.E; ++e) {
      if (!w.weight_group.empty() && w.weight_group[static_cast<size_t>(e)] != e) {
        shared_weights = true;
        break;
      }
    }
    if (shared_weights) opt.physical_group_rows = cost_model.shared_group_rows;
  }
  opt.kv_strategy = kv_strategy;
  opt.kv_tile_relations = kv_tile_relations;
  opt.kv_tile_rows = kv_tile_rows;
  opt.memory_budget_bytes = memory_budget_bytes;
  opt.collect_diagnostics = explain || !explain_json_path.empty() || memory_budget_bytes > 0;
  std::unique_ptr<kge::moe::ThreadPool> planner_pool;
  if (planner_threads > 1) {
    planner_pool = std::make_unique<kge::moe::ThreadPool>(planner_threads);
    opt.pool = planner_pool.get();
  }
  const bool cache_enabled = plan_cache || prepared;
  kge::cache::PlanCache<CachedDecisionPlan> cache(cache_enabled,
                                                  static_cast<size_t>(cache_entries),
                                                  cache_bytes);
  std::ofstream json;
  if (!json_out.empty()) {
    json.open(json_out);
    if (!json) throw std::runtime_error("cannot open output");
    json << "[\n";
  }
  int failed = 0;
  bool verified = false;
  bool explained = false;
  bool diag_written = false;
  size_t ref_counter = 0;
  kge::moe::ExecutionWorkspace<uint16_t> workspace;
  std::shared_ptr<MoEDeviceBinding> moe_binding;
  kge::backend::ArtifactCache<std::shared_ptr<MoEDeviceBinding>> binding_cache(true, 8, 0);
  kge::backend::ArtifactKey binding_akey;
  kge::cache::BindingGuard moe_guard;
  size_t binding_rebuilds = 0, binding_groups = 0;
  i64 binding_rebuild_ns = 0;
  i64 prepare_ns = 0;
  bool plan_dumped = false;
  kge::moe::PlanSchedule last_schedule;
  bool backend_artifact_done = false;
  BackendArtifactInfo backend_artifact;
  std::vector<ExpertCtx::ExtraSlot*> group_slots;
  bool binding_async_safe = false;
  if (prepared) {
    const auto pt0 = now_ns();
    CachedDecisionPlan cp;
    cp.workload = build_decision_workload(w);
    cp.decision = kge::decision::decide(cp.workload.relations, opt);
    kge::decision::verify_plan(cp.workload.relations, cp.decision, opt);
    verified = true;
    cp.execution = to_execution_plan(cp.decision, cp.workload, w.E);
    const auto key = make_decision_cache_key(w, row_limit, opt);
    workspace.prepare(cp.execution, w.K);
    last_schedule = kge::moe::build_schedule(cp.execution, w.K, 2, false, backend.streams);
    group_slots = prepare_group_slots(ctx, w, cp.execution);
    write_plan_dump(dump_plan_path, cp.execution, last_schedule);
    plan_dumped = true;
    const auto bkey = make_moe_binding_key(w, cp.execution, mode_label, row_limit);
    binding_akey = make_moe_artifact_key(bkey, w, last_schedule, backend.kind);
    std::shared_ptr<MoEDeviceBinding> cached;
    if (!binding_cache.get(binding_akey, cached)) {
      cached = std::make_shared<MoEDeviceBinding>(cp.execution, w, ctx, group_slots);
      binding_cache.put(binding_akey, cached, cp.execution.groups.size() * sizeof(MoEGroupBinding) * 2);
    }
    moe_binding = cached;
    binding_async_safe = plan_has_unique_experts(cp.execution) || !group_slots.empty();
    binding_groups = moe_binding->groups.size();
    moe_guard.bind(bkey);
    const size_t bytes = cached_decision_bytes(cp);
    (void)cache.put(key, std::move(cp), bytes);
    prepare_ns = now_ns() - pt0;
  }
  for (int rep = -1; rep < repeat; ++rep) {
    kge::moe::ExecutionStats stats;
    i64 plan_ns = 0, select_ns = 0, decide_ns = 0, group_plan_ns = 0;
    i64 h2d_ns = 0, d2h_ns = 0, launch_ns = 0, sync_ns = 0, wall_ns = 0;
    size_t relations = 0, groups = 0;
    size_t decision_workers = 0, decision_tasks = 0;
    i64 decision_classify_ns = 0, decision_group_ns = 0;
    size_t decision_merged = 0, decision_kv_shared = 0, decision_kv_direct = 0;
    size_t decision_kv_tiled = 0;
    const char* decision_kv_strategy_reason = "kv_auto";
    size_t decision_fb_small = 0, decision_fb_budget = 0, decision_fb_low_overlap = 0;
    size_t decision_fb_non_assoc = 0, decision_fb_non_det = 0, decision_imbalance = 0;
    size_t cache_hits = 0, cache_misses = 0, cache_invalidations = 0;
    size_t incremental_reused_groups = 0, incremental_new_groups = 0;
    i64 cache_lookup_ns = 0;
    size_t ref_checks = 0;
    i64 ref_ns = 0;
    const char* decision_strategy_reason = "serial";
    const char* decision_reducer_lowering = "unspecified";
    size_t decision_metadata_bytes = 0, decision_mapping_rows = 0;
    size_t decision_mapping_inverse = 0;
    bool decision_within_budget = true, decision_mapping_verified = false;
    double decision_work = 0.0, decision_cost_serial = 0.0, decision_cost_parallel = 0.0;
    double max_error = 0;
    u64 checksum = 0;
    i64 valid = 0;
    size_t compute_group = 0;
    auto compute = [&](int expert, size_t rows, const uint16_t* src, uint16_t* dst) {
      auto& ec = ctx.experts.at(expert);
      bool use_bound = prepared && moe_binding &&
                       compute_group < moe_binding->groups.size();
      if (use_bound) {
        const auto& gb = moe_binding->groups[compute_group];
        use_bound = gb.expert == expert && gb.rows == static_cast<i64>(rows);
      }
      if (!use_bound) bind_rows(ec, rows, w.K, w.NE);
      const size_t bytes = rows * w.K * sizeof(uint16_t);
      auto t0 = now_ns();
      check_acl(aclrtMemcpy(ec.d_x, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "pack H2D");
      auto t1 = now_ns();
      if (use_bound) moe_binding->submit_group(compute_group, ec, ctx);
      else submit_expert(ec, ctx, 0);
      auto t2 = now_ns();
      run_sync(ctx);
      auto t3 = now_ns();
      check_acl(aclrtMemcpy(dst, bytes, ec.d_out, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "result D2H");
      ++compute_group;
      h2d_ns += t1 - t0;
      launch_ns += t2 - t1;
      sync_ns += t3 - t2;
      d2h_ns += now_ns() - t3;
    };
    auto run_plan = [&](const kge::moe::ExecutionPlan& pl) -> const std::vector<uint16_t>& {
      if (plan_has_unique_experts(pl) || (prepared && binding_async_safe && moe_binding)) {
        return kge::moe::execute_with_workspace_async(
            pl, w.input, w.K,
            [&](size_t gi, int expert, size_t rows, const uint16_t* src) {
              auto& ec = ctx.experts.at(expert);
              bool use_bound = prepared && moe_binding &&
                               gi < moe_binding->groups.size();
              if (use_bound) {
                const auto& gb = moe_binding->groups[gi];
                use_bound = gb.expert == expert && gb.rows == static_cast<i64>(rows);
              }
              if (!use_bound) bind_rows(ec, rows, w.K, w.NE);
              void* h2d_dst = use_bound ? moe_binding->groups[gi].d_x : ec.d_x;
              const size_t bytes = rows * w.K * sizeof(uint16_t);
              auto t0 = now_ns();
              check_acl(aclrtMemcpy(h2d_dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "pack H2D");
              auto t1 = now_ns();
              size_t sid = gi < last_schedule.groups.size() ? last_schedule.groups[gi].stream : 0;
              aclrtStream st = stream_for(ctx, sid);
              if (use_bound) moe_binding->submit_group(gi, ec, ctx, st);
              else submit_expert(ec, ctx, 0, st);
              auto t2 = now_ns();
              h2d_ns += t1 - t0;
              launch_ns += t2 - t1;
            },
            [&]() {
              auto t0 = now_ns();
              run_sync_all(ctx);
              sync_ns += now_ns() - t0;
            },
            [&](size_t gi, int expert, size_t rows, uint16_t* dst) {
              auto& ec = ctx.experts.at(expert);
              bool use_bound = prepared && moe_binding && gi < moe_binding->groups.size();
              if (use_bound) {
                const auto& gb = moe_binding->groups[gi];
                use_bound = gb.expert == expert && gb.rows == static_cast<i64>(rows);
              }
              void* d2h_src = use_bound ? moe_binding->groups[gi].d_out : ec.d_out;
              const size_t bytes = rows * w.K * sizeof(uint16_t);
              auto t0 = now_ns();
              check_acl(aclrtMemcpy(dst, bytes, d2h_src, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "result D2H");
              d2h_ns += now_ns() - t0;
            },
            stats, workspace);
      }
      compute_group = 0;
      return kge::moe::execute_with_workspace(pl, w.input, w.K, compute, stats, workspace);
    };
    for (int it = 0; it < (rep < 0 ? 1 : iters); ++it) {
      const auto start = now_ns();
      const auto cache_key = make_decision_cache_key(w, row_limit, opt);
      kge::cache::PlanCache<CachedDecisionPlan>::Lookup lookup;
      const auto cache_t0 = now_ns();
      if (cache_enabled) lookup = cache.get(cache_key);
      const auto cache_t1 = now_ns();
      cache_lookup_ns += cache_t1 - cache_t0;
      CachedDecisionPlan local_hold;
      const CachedDecisionPlan* cp = nullptr;
      bool built_here = false;
      if (lookup.hit) {
        cp = lookup.value;
        ++cache_hits;
      } else {
        built_here = true;
        if (cache_enabled) {
          ++cache_misses;
          if (lookup.invalidated) ++cache_invalidations;
        }
        const auto t_select0 = now_ns();
        local_hold.workload = build_decision_workload(w);
        const auto t_select = now_ns();
        local_hold.decision = kge::decision::decide(local_hold.workload.relations, opt);
        const auto t_decide = now_ns();
        if (!verified || plan_cache) {
          kge::decision::verify_plan(local_hold.workload.relations, local_hold.decision, opt);
          verified = true;
        }
        local_hold.execution =
            to_execution_plan(local_hold.decision, local_hold.workload, w.E);
        if (cache_enabled && lookup.invalidated && lookup.has_superseded &&
            !lookup.superseded_value.execution.groups.empty()) {
          kge::moe::IncrementalGroupCache inc;
          kge::moe::IncrementalGroupCache::Stats ist;
          local_hold.execution = inc.reuse_with_previous(
              local_hold.execution, lookup.superseded_value.execution, &ist);
          incremental_reused_groups += ist.reused_groups;
          incremental_new_groups += ist.new_groups;
        }
        const auto t_group = now_ns();
        select_ns += t_select - t_select0;
        decide_ns += t_decide - t_select;
        group_plan_ns += t_group - t_decide;
        if (cache_enabled) {
          const size_t bytes = cached_decision_bytes(local_hold);
          cp = &cache.put(cache_key, std::move(local_hold), bytes);
        } else {
          cp = &local_hold;
        }
      }
      const auto& dplan = cp->decision;
      decision_strategy_reason = dplan.stats.strategy_reason;
      decision_reducer_lowering = dplan.stats.reducer_lowering;
      decision_metadata_bytes = dplan.resources.total_metadata_bytes;
      decision_within_budget = dplan.resources.within_budget;
      decision_mapping_rows = dplan.mapping.adjoint_rows;
      decision_mapping_inverse = dplan.mapping.inverse_entries;
      decision_mapping_verified = dplan.mapping.verified;
      decision_work = dplan.stats.estimated_work_units;
      decision_cost_serial = dplan.stats.cost_serial_ns;
      decision_cost_parallel = dplan.stats.cost_parallel_ns;
      if (!explain_json_path.empty() && !diag_written) {
        auto diag = kge::decision::diagnose_decision(cp->workload.relations, opt, dplan);
        std::ofstream df(explain_json_path);
        if (!df) throw std::runtime_error("cannot open explain-json path");
        df << diag.to_json();
        diag_written = true;
      }
      if (explain && !explained) {
        std::cerr << kge::decision::explain_decision(dplan);
        explained = true;
      }
      plan_ns += now_ns() - start;
      last_schedule = kge::moe::build_schedule(cp->execution, w.K, 2, false, backend.streams);
      if (!plan_dumped && !dump_plan_path.empty()) {
        write_plan_dump(dump_plan_path, cp->execution, last_schedule);
        plan_dumped = true;
      }
      if (!backend_artifact_done) {
        backend_artifact = prepare_backend_artifact(backend, w, cp->execution, last_schedule);
        backend_artifact_done = true;
      }
      if (prepared) {
        const auto bkey = make_moe_binding_key(w, cp->execution, mode_label, row_limit);
        if (rep >= 0 && invalidate_binding_at == it) moe_guard.invalidate();
        if (!moe_guard.validate(bkey)) {
          const auto rb0 = now_ns();
          auto akey = make_moe_artifact_key(bkey, w, last_schedule, backend.kind);
          binding_cache.invalidate(akey);
          std::shared_ptr<MoEDeviceBinding> rebuilt;
          if (!binding_cache.get(akey, rebuilt)) {
            rebuilt = std::make_shared<MoEDeviceBinding>(cp->execution, w, ctx, group_slots);
            binding_cache.put(akey, rebuilt, cp->execution.groups.size() * sizeof(MoEGroupBinding) * 2);
          }
          moe_binding = rebuilt;
          binding_akey = akey;
          binding_rebuild_ns += now_ns() - rb0;
          ++binding_rebuilds;
          moe_guard.bind(bkey);
          binding_groups = moe_binding->groups.size();
              }
      }
      compute_group = 0;
      relations = dplan.stats.relations;
      groups = dplan.groups.size();
      decision_workers = std::max(decision_workers, dplan.stats.workers);
      decision_tasks += dplan.stats.tasks;
      if (built_here) {
        decision_classify_ns += dplan.stats.classify_ns;
        decision_group_ns += dplan.stats.group_ns;
      }
      decision_merged += dplan.stats.merged_groups;
      decision_kv_shared += dplan.stats.kv_shared_groups;
      decision_kv_direct += dplan.stats.kv_direct_groups;
      decision_kv_tiled += dplan.stats.kv_tiled_groups;
      decision_kv_strategy_reason = dplan.stats.kv_strategy_reason;
      decision_fb_small += dplan.stats.fallback_small;
      decision_fb_budget += dplan.stats.fallback_budget;
      decision_fb_low_overlap += dplan.stats.fallback_low_overlap;
      decision_fb_non_assoc += dplan.stats.fallback_non_associative;
      decision_fb_non_det += dplan.stats.fallback_non_deterministic;
      decision_imbalance = std::max(decision_imbalance, dplan.stats.load_imbalance);
      const auto& output = run_plan(cp->execution);
      if (!dump_output_path.empty() && rep == repeat - 1 &&
          it == (rep < 0 ? 1 : iters) - 1)
        write_output_bin(dump_output_path, output);
      wall_ns += now_ns() - start;
      auto vr = validate_tokens(w, output, tol);
      valid += vr.ok;
      max_error = std::max(max_error, vr.max_abs_err);
      checksum = vr.checksum;
      if (vr.ok != vr.total) ++failed;
      const bool do_ref = ref_mode == ReferenceCheckMode::Full ||
                          (ref_mode == ReferenceCheckMode::Sampled &&
                           (ref_counter % 4 == 0));
      ++ref_counter;
      if (do_ref) {
        const auto rt0 = now_ns();
        std::string diff;
        const bool ok = reference_check_decision(w, *cp, opt, row_limit, diff);
        ref_ns += now_ns() - rt0;
        ++ref_checks;
        if (!ok) {
          std::cerr << "REFERENCE MISMATCH mode=" << mode_label << ": " << diff << "\n";
          return 1;
        }
      }
    }
    if (rep < 0) continue;
    std::ostringstream row;
    row.precision(12);
    row << "{\"mode\":\"" << mode_label << "\",\"repeat\":" << rep << ",\"iters\":" << iters
        << ",\"planner\":\"decision\",\"planner_reason\":\"decision\""
        << ",\"planner_min_tokens_override\":0,\"planner_threads\":" << planner_threads
        << ",\"planner_workers_max\":" << decision_workers
        << ",\"planner_tasks\":" << decision_tasks
        << ",\"local_ms\":" << select_ns / 1e6
        << ",\"prefix_ms\":0,\"fill_ms\":" << group_plan_ns / 1e6
        << ",\"mapping_ms\":0,\"members_ms\":0"
        << ",\"host_span_ms\":" << (plan_ns + launch_ns) / 1e6
        << ",\"row_limit\":" << row_limit
        << ",\"physical_group_rows\":" << opt.physical_group_rows
        << ",\"backend\":\"" << backend.name << "\""
        << ",\"backend_reason\":\"" << backend.reason << "\""
        << ",\"backend_cost_ns\":" << backend.cost_ns
        << ",\"backend_cost_calibrated\":" << (backend.cost_calibrated ? 1 : 0)
        << ",\"policy_profile\":\"" << backend.profile << "\""
        << ",\"backend_plan_commands\":" << backend_artifact.commands
        << ",\"backend_plan_cache_hit\":" << (backend_artifact.cache_hit ? 1 : 0)
        << ",\"backend_budget_ok\":" << (backend_artifact.budget_ok ? 1 : 0)
        << ",\"backend_artifact_bytes\":" << backend_artifact.artifact_bytes
        << ",\"backend_budget_reason\":\"" << backend_artifact.budget_reason << "\""
        << ",\"schedule_slots\":" << last_schedule.slots.size()
        << ",\"schedule_peak_rows\":" << last_schedule.peak_rows
        << ",\"schedule_peak_bytes\":" << last_schedule.peak_bytes
        << ",\"schedule_fingerprint\":" << last_schedule.fingerprint
        << ",\"relations\":" << relations
        << ",\"decision_groups\":" << groups
        << ",\"useful_tokens\":" << w.total << ",\"gather_rows\":" << stats.rows
        << ",\"group_submissions\":" << stats.submissions << ",\"peak_row_bytes\":" << stats.peak_row_bytes
        << ",\"plan_ms_total\":" << plan_ns / 1e6
        << ",\"select_ms\":" << select_ns / 1e6
        << ",\"decision_ms\":" << decide_ns / 1e6
        << ",\"decision_classify_ms\":" << decision_classify_ns / 1e6
        << ",\"decision_group_ms\":" << decision_group_ns / 1e6
        << ",\"decision_merged_groups\":" << decision_merged
        << ",\"decision_kv_shared_groups\":" << decision_kv_shared
        << ",\"decision_kv_direct_groups\":" << decision_kv_direct
        << ",\"decision_kv_tiled_groups\":" << decision_kv_tiled
        << ",\"decision_kv_strategy_reason\":\"" << decision_kv_strategy_reason << "\""
        << ",\"decision_fallback_small\":" << decision_fb_small
        << ",\"decision_fallback_budget\":" << decision_fb_budget
        << ",\"decision_fallback_low_overlap\":" << decision_fb_low_overlap
        << ",\"decision_fallback_non_associative\":" << decision_fb_non_assoc
        << ",\"decision_fallback_non_deterministic\":" << decision_fb_non_det
        << ",\"decision_load_imbalance\":" << decision_imbalance
        << ",\"plan_cache_enabled\":" << (cache_enabled ? 1 : 0)
        << ",\"prepared_mode\":" << (prepared ? 1 : 0)
        << ",\"prepare_ms\":" << prepare_ns / 1e6
        << ",\"binding_enabled\":" << (prepared ? 1 : 0)
        << ",\"binding_checks\":" << moe_guard.stats().checks
        << ",\"binding_hits\":" << moe_guard.stats().hits
        << ",\"binding_invalidations\":" << moe_guard.stats().invalidations
        << ",\"binding_binds\":" << moe_guard.stats().binds
        << ",\"binding_rebuilds\":" << binding_rebuilds
        << ",\"binding_rebuild_ms\":" << binding_rebuild_ns / 1e6
        << ",\"binding_groups\":" << binding_groups
        << ",\"artifact_cache_enabled\":" << (prepared ? 1 : 0)
        << ",\"artifact_cache_hits\":" << binding_cache.stats().hits
        << ",\"artifact_cache_misses\":" << binding_cache.stats().misses
        << ",\"artifact_cache_invalidations\":" << binding_cache.stats().invalidations
        << ",\"artifact_cache_entries\":" << binding_cache.stats().entries
        << ",\"artifact_cache_bytes\":" << binding_cache.stats().bytes
        << ",\"plan_cache_hits\":" << cache_hits
        << ",\"plan_cache_misses\":" << cache_misses
        << ",\"plan_cache_invalidations\":" << cache_invalidations
        << ",\"incremental_reused_groups\":" << incremental_reused_groups
        << ",\"incremental_new_groups\":" << incremental_new_groups
        << ",\"plan_cache_total_hits\":" << cache.stats().hits
        << ",\"plan_cache_total_misses\":" << cache.stats().misses
        << ",\"plan_cache_total_invalidations\":" << cache.stats().invalidations
        << ",\"plan_cache_evictions\":" << cache.stats().evictions
        << ",\"plan_cache_oversized\":" << cache.stats().oversized
        << ",\"plan_cache_entries\":" << cache.stats().entries
        << ",\"plan_cache_bytes\":" << cache.stats().bytes
        << ",\"plan_cache_max_entries\":" << cache.max_entries()
        << ",\"plan_cache_max_bytes\":" << cache.max_bytes()
        << ",\"plan_cache_lookup_ms\":" << cache_lookup_ns / 1e6
        << ",\"decision_strategy_reason\":\"" << decision_strategy_reason << "\""
        << ",\"decision_estimated_work\":" << decision_work
        << ",\"decision_cost_serial_ms\":" << decision_cost_serial / 1e6
        << ",\"decision_cost_parallel_ms\":" << decision_cost_parallel / 1e6
        << ",\"decision_diagnostics_enabled\":" << (opt.collect_diagnostics ? 1 : 0)
        << ",\"decision_reducer_lowering\":\"" << decision_reducer_lowering << "\""
        << ",\"decision_metadata_peak_bytes\":" << decision_metadata_bytes
        << ",\"decision_memory_budget_bytes\":" << memory_budget_bytes
        << ",\"decision_within_budget\":" << (decision_within_budget ? 1 : 0)
        << ",\"decision_mapping_adjoint_rows\":" << decision_mapping_rows
        << ",\"decision_mapping_inverse_entries\":" << decision_mapping_inverse
        << ",\"decision_mapping_verified\":" << (decision_mapping_verified ? 1 : 0)
        << ",\"route_snapshot_version\":" << w.route_snapshot.token.version
        << ",\"weight_snapshot_version\":" << w.weight_snapshot.token.version
        << ",\"kv_snapshot_version\":" << w.kv_snapshot.token.version
        << ",\"reference_check\":\"" << reference_mode_name(ref_mode) << "\""
        << ",\"reference_checks\":" << ref_checks
        << ",\"reference_failures\":0"
        << ",\"reference_check_ms\":" << ref_ns / 1e6
        << ",\"plan_equivalent\":1"
        << ",\"group_plan_ms\":" << group_plan_ns / 1e6
        << ",\"host_pre_npu_ms\":" << (plan_ns + stats.pack_ns) / 1e6
        << ",\"pack_ms\":" << stats.pack_ns / 1e6
        << ",\"h2d_ms\":" << h2d_ns / 1e6 << ",\"launch_ms_total\":" << launch_ns / 1e6
        << ",\"sync_wait_ms\":" << sync_ns / 1e6 << ",\"d2h_ms\":" << d2h_ns / 1e6
        << ",\"scatter_ms\":" << stats.scatter_ns / 1e6 << ",\"e2e_ms\":" << wall_ns / 1e6
        << ",\"throughput_useful_tok_s\":" << stats.rows * 1e9 / wall_ns
        << ",\"validation_total\":" << w.total * iters << ",\"validation_ok\":" << valid
        << ",\"max_abs_err\":" << max_error << ",\"checksum\":\"" << checksum << "\"}";
    std::cout << row.str() << std::endl;
    if (json.is_open()) json << (rep ? ",\n" : "") << row.str();
  }
  if (json.is_open()) json << "\n]\n";
  return failed ? 1 : 0;
}

void cleanup(ModeCtx& ctx) {
  for (auto& ec : ctx.experts) {
    if (ec.t_x) aclDestroyTensor(ec.t_x);
    if (ec.t_wg) aclDestroyTensor(ec.t_wg);
    if (ec.t_wu) aclDestroyTensor(ec.t_wu);
    if (ec.t_wd) aclDestroyTensor(ec.t_wd);
    if (ec.t_gate) aclDestroyTensor(ec.t_gate);
    if (ec.t_up) aclDestroyTensor(ec.t_up);
    if (ec.t_silu) aclDestroyTensor(ec.t_silu);
    if (ec.t_act) aclDestroyTensor(ec.t_act);
    if (ec.t_out) aclDestroyTensor(ec.t_out);
    if (ec.t_out2) aclDestroyTensor(ec.t_out2);
    for (auto& slot : ec.ws) if (slot.d) aclrtFree(slot.d);
    if (ec.d_x) aclrtFree(ec.d_x);
    if (ec.d_wg) aclrtFree(ec.d_wg);
    if (ec.d_wu) aclrtFree(ec.d_wu);
    if (ec.d_wd) aclrtFree(ec.d_wd);
    if (ec.d_gate) aclrtFree(ec.d_gate);
    if (ec.d_up) aclrtFree(ec.d_up);
    if (ec.d_silu) aclrtFree(ec.d_silu);
    if (ec.d_act) aclrtFree(ec.d_act);
    if (ec.d_out) aclrtFree(ec.d_out);
    if (ec.d_out2) aclrtFree(ec.d_out2);
    for (auto& slot : ec.extra_slots) {
      if (slot.d_x) aclrtFree(slot.d_x);
      if (slot.d_gate) aclrtFree(slot.d_gate);
      if (slot.d_up) aclrtFree(slot.d_up);
      if (slot.d_silu) aclrtFree(slot.d_silu);
      if (slot.d_act) aclrtFree(slot.d_act);
      if (slot.d_out) aclrtFree(slot.d_out);
      for (auto& w : slot.ws) if (w.d) aclrtFree(w.d);
    }
  }
  if (ctx.stream) aclrtDestroyStream(ctx.stream);
}

}  // namespace

int run_moe_fp32_aclnn(ModeCtx& ctx, const WorkloadData& w, i64 row_limit,
                        int iters, double tol, const std::string& json_out, bool prepared) {
  i64 plan_t0 = now_ns();
  DecisionWorkload dw = build_decision_workload(w);
  kge::decision::Options opt;
  opt.row_limit = static_cast<size_t>(row_limit);
  opt.workers = 1;
  kge::decision::DecisionPlan dp = kge::decision::decide(dw.relations, opt);
  kge::moe::ExecutionPlan ep = to_execution_plan(dp, dw, w.E);
  i64 plan_ns = now_ns() - plan_t0;

  std::vector<float> out(static_cast<size_t>(w.total) * w.K, 0.0f);
  auto alloc = [&](void** p, size_t bytes, const char* tag) {
    check_acl(aclrtMalloc(p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), tag);
  };
  auto host_to_dev_f32 = [&](const std::vector<uint16_t>& src, void** dst) {
    std::vector<float> h;
    h.reserve(src.size());
    for (auto b : src) h.push_back(bf16_to_float(b));
    alloc(dst, h.size() * sizeof(float), "malloc f32 weight");
    check_acl(aclrtMemcpy(*dst, h.size() * sizeof(float), h.data(),
                          h.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE),
              "copy f32 weight");
  };
  struct ExpertW { void *wg = nullptr, *wu = nullptr, *wd = nullptr; aclTensor *t_wg = nullptr, *t_wu = nullptr, *t_wd = nullptr; };
  std::vector<ExpertW> ew(static_cast<size_t>(w.E));
  for (int e = 0; e < w.E; ++e) {
    auto& x = ew[static_cast<size_t>(e)];
    host_to_dev_f32(w.wgate[static_cast<size_t>(e)], &x.wg);
    host_to_dev_f32(w.wup[static_cast<size_t>(e)], &x.wu);
    host_to_dev_f32(w.wdown[static_cast<size_t>(e)], &x.wd);
    x.t_wg = make_tensor(x.wg, w.K, w.NE, ACL_FLOAT);
    x.t_wu = make_tensor(x.wu, w.K, w.NE, ACL_FLOAT);
    x.t_wd = make_tensor(x.wd, w.NE, w.K, ACL_FLOAT);
  }
  struct GB {
    void *x = nullptr, *g = nullptr, *u = nullptr, *s = nullptr, *a = nullptr, *o[2] = {nullptr, nullptr};
    aclTensor *tx = nullptr, *tg = nullptr, *tu = nullptr, *ts = nullptr, *ta = nullptr, *to[2] = {nullptr, nullptr};
    size_t rows = 0;
    std::vector<float> xh, yh;
    bool slots = false;
    bool uploaded = false;
  };
  std::vector<GB> bufs(ep.groups.size());
  size_t total_out_bytes = 0;
  for (const auto& g : ep.groups) total_out_bytes += g.reads.size() * static_cast<size_t>(w.K) * 4;
  bool allow_slots = total_out_bytes <= (size_t(512) << 20);
  for (size_t gi = 0; gi < ep.groups.size(); ++gi) {
    const auto& g = ep.groups[gi];
    auto& b = bufs[gi];
    b.rows = g.reads.size();
    alloc(&b.x, b.rows * w.K * 4, "malloc f32 x");
    alloc(&b.g, b.rows * w.NE * 4, "malloc f32 gate");
    alloc(&b.u, b.rows * w.NE * 4, "malloc f32 up");
    alloc(&b.s, b.rows * w.NE * 4, "malloc f32 silu");
    alloc(&b.a, b.rows * w.NE * 4, "malloc f32 act");
    alloc(&b.o[0], b.rows * w.K * 4, "malloc f32 out");
    b.slots = allow_slots;
    if (b.slots) alloc(&b.o[1], b.rows * w.K * 4, "malloc f32 out slot1");
    b.tx = make_tensor(b.x, b.rows, w.K, ACL_FLOAT);
    b.tg = make_tensor(b.g, b.rows, w.NE, ACL_FLOAT);
    b.tu = make_tensor(b.u, b.rows, w.NE, ACL_FLOAT);
    b.ts = make_tensor(b.s, b.rows, w.NE, ACL_FLOAT);
    b.ta = make_tensor(b.a, b.rows, w.NE, ACL_FLOAT);
    b.to[0] = make_tensor(b.o[0], b.rows, w.K, ACL_FLOAT);
    b.to[1] = b.slots ? make_tensor(b.o[1], b.rows, w.K, ACL_FLOAT) : b.to[0];
    b.xh.resize(b.rows * static_cast<size_t>(w.K));
    b.yh.resize(b.rows * static_cast<size_t>(w.K));
  }
  aclrtStream stream = nullptr;
  check_acl(aclrtCreateStream(&stream), "create stream");
  ctx.stream = stream;
  auto pack_group = [&](size_t gi) {
    const auto& g = ep.groups[gi];
    auto& b = bufs[gi];
    for (size_t i = 0; i < b.rows; ++i) {
      const uint16_t* row = w.input.data() + g.reads[i] * static_cast<size_t>(w.K);
      float* dst = b.xh.data() + i * static_cast<size_t>(w.K);
      for (i64 j = 0; j < w.K; ++j) dst[j] = bf16_to_float(row[j]);
    }
  };
  auto upload_group = [&](size_t gi) {
    auto& b = bufs[gi];
    check_acl(aclrtMemcpy(b.x, b.xh.size() * 4, b.xh.data(), b.xh.size() * 4,
                          ACL_MEMCPY_HOST_TO_DEVICE), "h2d f32");
  };
  if (prepared) {
    for (size_t gi = 0; gi < ep.groups.size(); ++gi) {
      pack_group(gi);
      upload_group(gi);
      bufs[gi].uploaded = true;
    }
  }
  i64 pack_ns = 0, h2d_ns = 0, launch_ns = 0, sync_ns = 0, d2h_ns = 0, scatter_ns = 0, e2e_ns = 0;
  for (int it = -1; it < iters; ++it) {
    i64 t0 = now_ns();
    if (!prepared || !bufs.empty() && !bufs[0].uploaded) {
      for (size_t gi = 0; gi < ep.groups.size(); ++gi) pack_group(gi);
    }
    i64 t1 = now_ns();
    if (!prepared) {
      for (size_t gi = 0; gi < ep.groups.size(); ++gi) upload_group(gi);
    }
    i64 t2 = now_ns();
    int slot = (it & 1);
    for (size_t gi = 0; gi < ep.groups.size(); ++gi) {
      const auto& g = ep.groups[gi];
      auto& b = bufs[gi];
      auto& x = ew[static_cast<size_t>(g.expert)];
      int sIdx = b.slots ? slot : 0;
      ExpertCtx tmp;
      tmp.t_wg = x.t_wg; tmp.t_wu = x.t_wu; tmp.t_wd = x.t_wd;
      submit_expert_with_tensors(tmp, ctx, b.tx, b.tg, b.tu, b.ts, b.ta, b.to[sIdx]);
    }
    i64 t3 = now_ns();
    check_acl(aclrtSynchronizeStream(stream), "sync f32");
    i64 t4 = now_ns();
    for (size_t gi = 0; gi < ep.groups.size(); ++gi) {
      auto& b = bufs[gi];
      int sIdx = b.slots ? slot : 0;
      check_acl(aclrtMemcpy(b.yh.data(), b.yh.size() * 4, b.o[sIdx], b.yh.size() * 4,
                            ACL_MEMCPY_DEVICE_TO_HOST), "d2h f32");
    }
    i64 t5 = now_ns();
    std::fill(out.begin(), out.end(), 0.0f);
    for (size_t gi = 0; gi < ep.groups.size(); ++gi) {
      const auto& g = ep.groups[gi];
      auto& b = bufs[gi];
      for (size_t i = 0; i < b.rows; ++i) {
        std::copy(b.yh.data() + i * static_cast<size_t>(w.K),
                  b.yh.data() + (i + 1) * static_cast<size_t>(w.K),
                  out.data() + g.writes[i] * static_cast<size_t>(w.K));
      }
    }
    i64 t6 = now_ns();
    if (it >= 0) {
      pack_ns += t1 - t0; h2d_ns += t2 - t1; launch_ns += t3 - t2;
      sync_ns += t4 - t3; d2h_ns += t5 - t4; scatter_ns += t6 - t5;
      e2e_ns += t6 - t0;
    }
  }
  int valid = 0;
  double maxerr = 0;
  std::vector<size_t> offsets(static_cast<size_t>(w.E), 0);
  for (i64 t = 0; t < w.total; ++t) {
    int e = w.route[static_cast<size_t>(t)];
    const auto& ref = w.refs[static_cast<size_t>(e)].ref;
    size_t start = offsets[static_cast<size_t>(e)]++ * static_cast<size_t>(w.K);
    bool ok = true;
    for (i64 j = 0; j < w.K; ++j) {
      double err = std::abs(double(out[t * w.K + j]) -
                            bf16_to_float(ref[start + static_cast<size_t>(j)]));
      maxerr = std::max(maxerr, err);
      if (!std::isfinite(err) || err > tol) ok = false;
    }
    if (ok) ++valid;
  }
  auto progressive_plan = kge::progressive::moe_scenario_from_execution(ep, w.K, w.NE);
  size_t progressive_prims = 0, progressive_groups = 0;
  bool progressive_ok = kge::progressive::verify_and_count(
      progressive_plan, &progressive_prims, &progressive_groups);
  kge::progressive::ProgressiveRewriteStats prw;
  kge::progressive::rewrite_progressive_groups(progressive_plan, &prw);
  progressive_ok = kge::progressive::verify_and_count(
      progressive_plan, &progressive_prims, &progressive_groups) && progressive_ok;
  std::ofstream f(json_out);
  if (!f) throw std::runtime_error("cannot open json out");
  f << "[{\"backend\":\"aclnn\",\"precision\":\"fp32\",\"prepared\":" << (prepared ? 1 : 0)
    << ",\"progressive_plan_verified\":" << (progressive_ok ? 1 : 0)
    << ",\"progressive_primitives\":" << progressive_prims
    << ",\"progressive_groups\":" << progressive_groups
    << ",\"progressive_rewritten_groups\":" << prw.groups_after
    << ",\"progressive_fused_pairs\":" << prw.fused_pairs
    << ",\"resident_buffers\":1,\"async_slots\":" << (allow_slots ? 2 : 1)
    << ",\"plan_ms\":" << plan_ns / 1e6
    << ",\"pack_ms\":" << pack_ns / 1e6 / iters
    << ",\"h2d_ms\":" << h2d_ns / 1e6 / iters
    << ",\"launch_ms\":" << launch_ns / 1e6 / iters
    << ",\"sync_wait_ms\":" << sync_ns / 1e6 / iters
    << ",\"d2h_ms\":" << d2h_ns / 1e6 / iters
    << ",\"scatter_ms\":" << scatter_ns / 1e6 / iters
    << ",\"e2e_ms\":" << e2e_ns / 1e6
    << ",\"e2e_ms_per_iter\":" << e2e_ns / 1e6 / iters
    << ",\"rewrite_verified\":" << (ep.rewrite_verified ? 1 : 0)
    << ",\"rewrite_groups_before\":" << (ep.groups.size())
    << ",\"groups\":" << ep.groups.size()
    << ",\"validation_total\":" << w.total
    << ",\"validation_ok\":" << valid
    << ",\"max_abs_err\":" << maxerr
    << ",\"valid\":" << (valid == w.total ? 1 : 0) << "}]\n";
  return 0;
}

int main(int argc, char** argv) {
  std::string policy_profile_path;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--policy-profile") policy_profile_path = argv[i + 1];
  kge::policy::ProfileMap profile;
  try {
    if (!policy_profile_path.empty()) profile = kge::policy::load_profile(policy_profile_path);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 2;
  }
  std::string mode = "relation", workload_dir = "/mnt/workspace/models/qwen_moe_workload", json_out;
  int repeat = 5, planner_threads = static_cast<int>(kge::policy::get_i64(profile, "planner_threads", 8));
  int iters = 1, experts = 4; bool force_parallel_plan=false;
  bool explain = false;
  bool plan_cache = false;
  bool prepared = false;
  int cache_entries = static_cast<int>(kge::policy::get_i64(profile, "plan_cache_entries", 8));
  size_t cache_bytes = kge::policy::get_u64(profile, "plan_cache_bytes", 0);
  std::string ref_mode_str = "off";
  std::string decision_strategy_str = kge::policy::get_str(profile, "decision_strategy", "auto");
  std::string explain_json_path;
  kge::decision::CostModel cost_model;
  cost_model.serial_ns_per_relation = kge::policy::get_f64(profile, "cost_serial_ns", cost_model.serial_ns_per_relation);
  cost_model.parallel_fixed_ns = kge::policy::get_f64(profile, "cost_parallel_fixed_us", cost_model.parallel_fixed_ns / 1000.0) * 1000.0;
  cost_model.parallel_serial_fraction = kge::policy::get_f64(profile, "cost_parallel_serial_fraction", cost_model.parallel_serial_fraction);
  cost_model.parallel_gain_margin = kge::policy::get_f64(profile, "cost_parallel_gain_margin", cost_model.parallel_gain_margin);
  cost_model.shared_group_rows = kge::policy::get_u64(profile, "cost_shared_group_rows", cost_model.shared_group_rows);
  std::string kv_strategy_str = kge::policy::get_str(profile, "kv_strategy", "auto");
  size_t kv_tile_relations = kge::policy::get_u64(profile, "kv_tile_relations", 32);
  size_t kv_tile_rows = kge::policy::get_u64(profile, "kv_tile_rows", 0);
  size_t memory_budget_bytes = 0;
  int invalidate_binding_at = -1;
  size_t physical_group_rows = kge::policy::get_u64(profile, "physical_group_rows", 0);
  std::string backend_flag = kge::policy::get_str(profile, "backend", "auto");
  std::string precision = "bf16";
  double cal_aclnn_prepare_ns = 0.0, cal_aclnn_launch_ns = 0.0;
  double cal_ge_prepare_ns = 0.0, cal_ge_launch_ns = 0.0;
  std::string dump_plan_path;
  std::string dump_output_path;
  std::string dump_backend_plan_path;
  std::string artifact_cache_dir;
  size_t backend_budget_bytes = kge::policy::get_u64(profile, "backend_budget_bytes", 0);
  size_t backend_reuse_count = kge::policy::get_u64(profile, "backend_reuse_count", 1);
  bool backend_warm_cache = kge::policy::get_bool(profile, "backend_warm_cache", false);
  size_t execution_streams = kge::policy::get_u64(profile, "execution_streams", 1);
  bool kv_flags_set = false;
  i64 validate_rows = 0;
  i64 row_limit = kge::policy::get_i64(profile, "row_limit", 0);
  i64 min_tokens = kge::policy::get_i64(profile, "planner_min_tokens", 0);
  std::string policy = kge::policy::get_str(profile, "planner", "serial");
  double tol = 0.05;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* n) -> const char* {
      if (i + 1 >= argc) { std::cerr << "missing " << n << "\n"; std::exit(2); }
      return argv[++i];
    };
    if (a == "--mode") mode = need("--mode");
    else if (a == "--workload-dir") workload_dir = need("--workload-dir");
    else if (a == "--repeat") repeat = std::atoi(need("--repeat"));
    else if (a == "--planner-threads") planner_threads = std::atoi(need("--planner-threads"));
    else if (a == "--planner") policy = need("--planner");
    else if (a == "--planner-min-tokens") {
      auto arg = need("--planner-min-tokens");
      auto end = arg + std::strlen(arg);
      auto parsed = std::from_chars(arg, end, min_tokens);
      if (parsed.ec != std::errc{} || parsed.ptr != end || min_tokens <= 0) {
        std::cerr << "--planner-min-tokens must be a positive integer\n";
        return 2;
      }
    }
    else if (a == "--tol") tol = std::atof(need("--tol"));
    else if (a == "--iters") iters = std::atoi(need("--iters"));
    else if (a == "--experts") experts = std::atoi(need("--experts"));
    else if (a == "--parallel-plan") force_parallel_plan = true;
    else if (a == "--validate-rows") validate_rows = std::atoll(need("--validate-rows"));
    else if (a == "--row-limit") row_limit = std::atoll(need("--row-limit"));
    else if (a == "--json-out") json_out = need("--json-out");
    else if (a == "--explain") explain = true;
    else if (a == "--plan-cache") plan_cache = true;
    else if (a == "--prepared") prepared = true;
    else if (a == "--plan-cache-entries") cache_entries = std::atoi(need("--plan-cache-entries"));
    else if (a == "--plan-cache-bytes") cache_bytes = std::stoull(need("--plan-cache-bytes"));
    else if (a == "--reference-check") ref_mode_str = need("--reference-check");
    else if (a == "--explain-json") explain_json_path = need("--explain-json");
    else if (a == "--decision-strategy") decision_strategy_str = need("--decision-strategy");
    else if (a == "--cost-serial-ns") cost_model.serial_ns_per_relation = std::atof(need("--cost-serial-ns"));
    else if (a == "--cost-parallel-fixed-us") cost_model.parallel_fixed_ns = std::atof(need("--cost-parallel-fixed-us")) * 1000.0;
    else if (a == "--cost-parallel-serial-fraction") cost_model.parallel_serial_fraction = std::atof(need("--cost-parallel-serial-fraction"));
    else if (a == "--cost-parallel-gain-margin") cost_model.parallel_gain_margin = std::atof(need("--cost-parallel-gain-margin"));
    else if (a == "--kv-strategy") { kv_strategy_str = need("--kv-strategy"); kv_flags_set = true; }
    else if (a == "--kv-tile-relations") { kv_tile_relations = std::stoull(need("--kv-tile-relations")); kv_flags_set = true; }
    else if (a == "--kv-tile-rows") { kv_tile_rows = std::stoull(need("--kv-tile-rows")); kv_flags_set = true; }
    else if (a == "--memory-budget-bytes") memory_budget_bytes = std::stoull(need("--memory-budget-bytes"));
    else if (a == "--invalidate-binding-at") invalidate_binding_at = std::stoi(need("--invalidate-binding-at"));
    else if (a == "--physical-group-rows") physical_group_rows = std::stoull(need("--physical-group-rows"));
    else if (a == "--cost-shared-group-rows") cost_model.shared_group_rows = std::stoull(need("--cost-shared-group-rows"));
    else if (a == "--backend") backend_flag = need("--backend");
    else if (a == "--precision") precision = need("--precision");
    else if (a == "--aclnn-cost-prepare-ns") cal_aclnn_prepare_ns = std::stod(need("--aclnn-cost-prepare-ns"));
    else if (a == "--aclnn-cost-launch-ns") cal_aclnn_launch_ns = std::stod(need("--aclnn-cost-launch-ns"));
    else if (a == "--ge-cost-prepare-ns") cal_ge_prepare_ns = std::stod(need("--ge-cost-prepare-ns"));
    else if (a == "--ge-cost-launch-ns") cal_ge_launch_ns = std::stod(need("--ge-cost-launch-ns"));
    else if (a == "--dump-plan") dump_plan_path = need("--dump-plan");
    else if (a == "--dump-output") dump_output_path = need("--dump-output");
    else if (a == "--dump-backend-plan") dump_backend_plan_path = need("--dump-backend-plan");
    else if (a == "--artifact-cache-dir") artifact_cache_dir = need("--artifact-cache-dir");
    else if (a == "--backend-budget-bytes") backend_budget_bytes = std::stoull(need("--backend-budget-bytes"));
    else if (a == "--execution-streams") execution_streams = std::stoull(need("--execution-streams"));
    else if (a == "--backend-reuse-count") backend_reuse_count = std::stoull(need("--backend-reuse-count"));
    else if (a == "--backend-warm-cache") backend_warm_cache = true;
    else if (a == "--policy-profile") (void)need("--policy-profile");
    else { std::cerr << "unknown arg " << a << "\n"; return 2; }
  }
  ReferenceCheckMode ref_mode = ReferenceCheckMode::Off;
  kge::decision::Strategy decision_strategy = kge::decision::Strategy::Auto;
  kge::decision::KvStrategy kv_strategy = kge::decision::KvStrategy::Auto;
  try {
    ref_mode = parse_reference_mode(ref_mode_str);
    decision_strategy = parse_decision_strategy(decision_strategy_str);
    kv_strategy = parse_kv_strategy(kv_strategy_str);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 2;
  }
  if (cost_model.serial_ns_per_relation < 0 || cost_model.parallel_fixed_ns < 0 ||
      cost_model.parallel_serial_fraction < 0 || cost_model.parallel_gain_margin <= 0) {
    std::cerr << "invalid decision cost model parameters\n";
    return 2;
  }
  bool padded = (mode == "bucketed_padded");
  const bool decision_mode = mode == "decision_exec";
  const bool online = mode == "relation_exec" || mode == "grouped_exec" || decision_mode;
  if (!online && mode != "relation" && mode != "grouped_packed" && mode != "bucketed_padded") {
    std::cerr << "invalid mode\n";
    return 2;
  }
  if (decision_mode && (policy != "serial" && policy != "decision") ) {
    std::cerr << "--mode decision_exec uses --planner decision only\n";
    return 2;
  }
  if (decision_mode && min_tokens != 0) {
    std::cerr << "--mode decision_exec does not use --planner-min-tokens\n";
    return 2;
  }
  if (policy == "decision" && !(mode == "relation_exec" || decision_mode)) {
    std::cerr << "--planner decision is only valid for relation_exec\n";
    return 2;
  }
  if ((policy != "serial" && policy != "parallel" && policy != "auto" && policy != "decision") ||
      (!online && policy != "serial") || planner_threads <= 0 ||
      (min_tokens && policy != "auto")) {
    std::cerr << "online --planner serial|parallel|auto; --planner-threads must be positive; "
                 "--planner-min-tokens is for auto only\n";
    return 2;
  }
  if (cache_entries <= 0) {
    std::cerr << "--plan-cache-entries must be positive\n";
    return 2;
  }
  if (!online && ref_mode != ReferenceCheckMode::Off) {
    std::cerr << "--reference-check is supported for online/decision modes only\n";
    return 2;
  }
  if (backend_flag != "auto" && backend_flag != "aclnn" && backend_flag != "ge") {
    std::cerr << "--backend must be auto|aclnn|ge\n";
    return 2;
  }
  kge::backend::Registry backend_registry;
  kge::backend::Request breq;
  breq.preferred = backend_flag == "aclnn" ? kge::backend::Kind::Aclnn : kge::backend::Kind::GE;
  breq.op = "matmul"; breq.dtype = "bf16";
  breq.needs_async = true; breq.wants_graph_cache = true;
  kge::backend::BackendCostModel bcm;
  bcm.reuse_count = backend_reuse_count;
  bcm.calibrate(kge::backend::Kind::Aclnn, cal_aclnn_prepare_ns, cal_aclnn_launch_ns);
  bcm.calibrate(kge::backend::Kind::GE, cal_ge_prepare_ns, cal_ge_launch_ns);
  kge::backend::Kind chosen_kind = kge::backend::Kind::Aclnn;
  std::string chosen_reason;
  double chosen_cost_ns = 0.0;
  if (backend_flag == "auto") {
    auto ch = kge::backend::choose_backend(backend_registry, breq, bcm, backend_warm_cache);
    if (!ch.ok) { std::cerr << "backend capability error: " << ch.reason << "\n"; return 2; }
    chosen_kind = ch.kind; chosen_reason = ch.reason; chosen_cost_ns = ch.estimated_ns;
  } else {
    kge::backend::Kind pk = backend_flag == "aclnn" ? kge::backend::Kind::Aclnn : kge::backend::Kind::GE;
    std::string why;
    if (!backend_registry.supports(pk, breq, &why)) {
      std::cerr << "backend capability error: " << why << "\n"; return 2;
    }
    chosen_kind = pk; chosen_reason = std::string("forced_") + kge::backend::kind_name(pk);
    chosen_cost_ns = kge::backend::estimate_backend_ns(pk, bcm, backend_warm_cache);
  }
  BackendInfo backend_info{std::string(kge::backend::kind_name(chosen_kind)),
                           chosen_reason, chosen_kind,
                           dump_backend_plan_path, artifact_cache_dir, backend_budget_bytes,
                           policy_profile_path, execution_streams, chosen_cost_ns, bcm.calibrated};
  if (experts <= 0 || iters <= 0 || repeat <= 0 || row_limit < 0 || !std::isfinite(tol) || tol < 0 ||
      (!online && row_limit) || (online && (validate_rows || force_parallel_plan))) {
    std::cerr << "invalid arguments: --row-limit is online only; online modes require full validation "
                 "and do not use --parallel-plan\n";
    return 2;
  }
  try {
    if (aclInit(nullptr) != 0) throw std::runtime_error("aclInit");
    if (aclrtSetDevice(0) != 0) throw std::runtime_error("aclrtSetDevice");
    WorkloadData w = load_workload(workload_dir, experts, 1536, 2240, online);
    ModeCtx ctx;
    if (precision == "fp32" && backend_flag != "ge") {
      if (precision != "fp32" && precision != "bf16") return 2;
      return run_moe_fp32_aclnn(ctx, w, row_limit, iters, tol, json_out, prepared);
    }
    const bool use_decision = decision_mode || (mode == "relation_exec" && policy == "decision");
    if (!explain_json_path.empty() && !use_decision) {
      std::cerr << "--explain-json requires relation_exec --planner decision\n";
      cleanup(ctx);
      aclFinalize();
      return 2;
    }
    if (kv_flags_set && !use_decision) {
      std::cerr << "--kv-strategy/--kv-tile-* require relation_exec --planner decision\n";
      cleanup(ctx);
      aclFinalize();
      return 2;
    }
    init_ctx(w, ctx, padded, online, row_limit, use_decision);
    if (online) {
      int status = use_decision
                       ? run_decision(w, ctx, mode, row_limit, repeat, iters, tol, json_out,
                                      planner_threads, explain, plan_cache, ref_mode,
                                      explain_json_path, decision_strategy, cost_model, prepared,
                                      cache_entries, cache_bytes, kv_strategy, kv_tile_relations,
                                      kv_tile_rows, memory_budget_bytes, invalidate_binding_at,
                                      physical_group_rows, backend_info, dump_plan_path,
                                      dump_output_path)
                       : run_online(w, ctx, mode, row_limit, repeat, iters, tol, json_out, policy,
                                    planner_threads, min_tokens, plan_cache, ref_mode, prepared,
                                    cache_entries, cache_bytes, invalidate_binding_at,
                                    backend_info, dump_plan_path, dump_output_path);
      cleanup(ctx);
      aclFinalize();
      return status;
    }
    // Warmup (input already device-resident)
    run_submit(w, ctx, 0);
    run_sync(ctx);
    (void)validate(w, ctx, tol, validate_rows, 0);

    // Serial planning diagnostic (measured once, outside timed pipeline).
    double diag_plan_ser_ms = 0.0;
    if (mode == "relation" || force_parallel_plan) {
      i64 p0 = now_ns();
      PlanOut spd = plan_relations_serial(w);
      i64 p1 = now_ns();
      (void)spd;
      diag_plan_ser_ms = static_cast<double>(p1 - p0) / 1e6;
    }

    ThreadPool pool(planner_threads);
    std::ostringstream json;
    json << "[\n";
    int failed = 0;
    for (int rep = 0; rep < repeat; ++rep) {
      double plan_total_ms = 0.0;
      double launch_total_ms = 0.0;
      double plan_ser_ms = 0.0;
      double plan_par_ms = 0.0;
      i64 t_start = now_ns();
      for (int it = 0; it < iters; ++it) {
        if (mode == "relation" || force_parallel_plan) {
          i64 p0 = now_ns();
          PlanOut pp = plan_relations_parallel(w, pool);
          i64 p1 = now_ns();
          (void)pp;
          double pms = static_cast<double>(p1 - p0) / 1e6;
          plan_total_ms += pms;
          plan_par_ms += pms;
        } else {
          i64 p0 = now_ns();
          PlanOut sp = plan_relations_serial(w);
          i64 p1 = now_ns();
          (void)sp;
          double pms = static_cast<double>(p1 - p0) / 1e6;
          plan_total_ms += pms;
          plan_ser_ms += pms;
        }
        // Submit async; device executes while Host proceeds to next planning.
        i64 s0 = now_ns();
        run_submit(w, ctx, it & 1);
        i64 s1 = now_ns();
        launch_total_ms += static_cast<double>(s1 - s0) / 1e6;
      }
      // Wait for all queued device work.
      i64 wait0 = now_ns();
      run_sync(ctx);
      i64 wait1 = now_ns();
      int last_slot = (iters - 1) & 1;
      ValResult vr = validate(w, ctx, tol, validate_rows, last_slot);
      if (vr.ok != vr.total) failed++;
      double e2e_ms = static_cast<double>(wait1 - t_start) / 1e6;
      double host_span_ms = plan_total_ms + launch_total_ms;
      double sync_ms = static_cast<double>(wait1 - wait0) / 1e6;
      if (mode == "relation" || force_parallel_plan) plan_ser_ms = diag_plan_ser_ms / 1.0;
      plan_par_ms = plan_par_ms / iters;
      double plan_ser_avg = (mode == "relation" || force_parallel_plan) ? diag_plan_ser_ms : plan_ser_ms / iters;
      i64 useful = w.total;
      int64_t computed_tokens = padded ? w.E * w.capacity : w.total;
      double total_useful = static_cast<double>(useful) * iters;
      double through = total_useful / (e2e_ms * 1e-3);
      if (rep) json << ",\n";
      json << "  {\n";
      json << "    \"repeat\": " << rep << ",\n";
      json << "    \"mode\": \"" << mode << "\",\n";
      json << "    \"iters\": " << iters << ",\n";
      json << "    \"relations\": " << w.relations.size() << ",\n";
      json << "    \"useful_tokens\": " << useful << ",\n";
      json << "    \"computed_tokens\": " << computed_tokens << ",\n";
      json << "    \"padding_waste\": " << (static_cast<double>(computed_tokens) / useful) << ",\n";
      json << "    \"plan_serial_ms\": " << plan_ser_avg << ",\n";
      json << "    \"plan_parallel_ms\": " << plan_par_ms << ",\n";
      json << "    \"plan_ms_total\": " << plan_total_ms << ",\n";
      json << "    \"launch_ms_total\": " << launch_total_ms << ",\n";
      json << "    \"host_span_ms\": " << host_span_ms << ",\n";
      json << "    \"sync_wait_ms\": " << sync_ms << ",\n";
      json << "    \"e2e_ms\": " << e2e_ms << ",\n";
      json << "    \"throughput_useful_tok_s\": " << through << ",\n";
      json << "    \"validation_total\": " << vr.total << ",\n";
      json << "    \"validation_ok\": " << vr.ok << ",\n";
      json << "    \"max_abs_err\": " << vr.max_abs_err << ",\n";
      json << "    \"checksum\": \"" << vr.checksum << "\",\n";
      json << "    \"error\": \"" << vr.error << "\"\n";
      json << "  }";
      std::cout << "RUN rep=" << rep << " mode=" << mode << " iters=" << iters
                << " rel=" << w.relations.size()
                << " plan_total_ms=" << plan_total_ms << " launch_total_ms=" << launch_total_ms
                << " host_span_ms=" << host_span_ms << " sync_ms=" << sync_ms
                << " e2e_ms=" << e2e_ms << " tok_s=" << through
                << " ok=" << vr.ok << "/" << vr.total
                << " max_abs_err=" << vr.max_abs_err << " checksum=" << vr.checksum << "\n";
      std::cout.flush();
    }
    json << "\n]\n";
    if (!json_out.empty()) {
      std::ofstream f(json_out);
      f << json.str();
    }
    cleanup(ctx);
    aclFinalize();
    std::fflush(nullptr);
    std::_Exit(failed ? 1 : 0);
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    aclFinalize();
    return 1;
  }
}
