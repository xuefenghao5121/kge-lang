#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_amax.h"
#include "aclnn_index_select.h"
#include "aclnn_reduce_sum.h"
#include "plan_cache.hpp"
#include "progressive_adapter.hpp"
#include "relation_decision.hpp"
#include "backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace kge::decision;

namespace {

using clk = std::chrono::steady_clock;

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      clk::now().time_since_epoch()).count();
}

void check_acl(aclError e, const char* what) {
  if (e != 0) throw std::runtime_error(std::string(what) + " ret=" + std::to_string(e));
}

struct WorkspaceArena {
  void* d = nullptr;
  uint64_t cap = 0;
  std::vector<void*> retired;

  void ensure(uint64_t need) {
    if (need <= cap) return;
    if (d) retired.push_back(d);
    d = nullptr;
    cap = need;
    if (need) check_acl(aclrtMalloc(&d, need, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
  }
  void release() {
    if (d) aclrtFree(d);
    for (void* p : retired) aclrtFree(p);
    d = nullptr;
    cap = 0;
    retired.clear();
  }
};

aclTensor* make_tensor_1d(void* ptr, int64_t n, aclDataType dtype) {
  int64_t shape[1] = {n};
  int64_t stride[1] = {1};
  return aclCreateTensor(shape, 1, dtype, stride, 0, ACL_FORMAT_ND, shape, 1, ptr);
}

aclTensor* make_tensor_2d(void* ptr, int64_t rows, int64_t cols, aclDataType dtype) {
  int64_t shape[2] = {rows, cols};
  int64_t stride[2] = {cols, 1};
  return aclCreateTensor(shape, 2, dtype, stride, 0, ACL_FORMAT_ND, shape, 2, ptr);
}

void launch_index_select(aclTensor* self, int64_t dim, aclTensor* index,
                         aclTensor* out, aclrtStream stream, WorkspaceArena& ws) {
  uint64_t ws_size = 0;
  aclOpExecutor* exec = nullptr;
  aclnnStatus ret = aclnnIndexSelectGetWorkspaceSize(self, dim, index, out, &ws_size, &exec);
  if (ret != ACL_SUCCESS)
    throw std::runtime_error("IndexSelectGetWorkspaceSize ret=" + std::to_string(ret));
  ws.ensure(ws_size);
  ret = aclnnIndexSelect(ws_size ? ws.d : nullptr, ws_size, exec, stream);
  if (ret != ACL_SUCCESS) throw std::runtime_error("IndexSelect ret=" + std::to_string(ret));
}

void launch_reduce(aclTensor* self, const aclIntArray* dims, bool is_max,
                   aclrtStream stream, aclTensor* out, WorkspaceArena& ws) {
  uint64_t ws_size = 0;
  aclOpExecutor* exec = nullptr;
  aclnnStatus ret;
  if (is_max) {
    ret = aclnnAmaxGetWorkspaceSize(self, dims, true, out, &ws_size, &exec);
    if (ret != ACL_SUCCESS)
      throw std::runtime_error("AmaxGetWorkspaceSize ret=" + std::to_string(ret));
  } else {
    ret = aclnnReduceSumGetWorkspaceSize(self, dims, true, ACL_FLOAT, out, &ws_size, &exec);
    if (ret != ACL_SUCCESS)
      throw std::runtime_error("ReduceSumGetWorkspaceSize ret=" + std::to_string(ret));
  }
  ws.ensure(ws_size);
  ret = is_max ? aclnnAmax(ws_size ? ws.d : nullptr, ws_size, exec, stream)
               : aclnnReduceSum(ws_size ? ws.d : nullptr, ws_size, exec, stream);
  if (ret != ACL_SUCCESS)
    throw std::runtime_error(std::string(is_max ? "Amax ret=" : "ReduceSum ret=") +
                             std::to_string(ret));
}

struct MemberCtx {
  size_t out_id = 0;
  aclTensor* out_tensor = nullptr;
  aclTensor* inv_tensor = nullptr;
  aclTensor* rows_tensor = nullptr;
  bool shared = false;
  bool direct_from_shared = false;
};

struct GroupCtx {
  bool shared = false;
  size_t read_rows = 0;
  void* d_index = nullptr;
  aclTensor* index_tensor = nullptr;
  void* d_gathered = nullptr;
  aclTensor* gathered_tensor = nullptr;
  std::vector<void*> buffers;
  std::vector<aclTensor*> tensors;
  std::vector<MemberCtx> members;
};

struct DeviceBinding {
  void* d_kv = nullptr;
  int64_t kv_len = 0;
  int64_t width = 0;
  int64_t relations_count = 0;
  void* d_out = nullptr;
  aclTensor* kv_tensor = nullptr;
  aclTensor* out_tensor_all = nullptr;
  bool is_max = false;
  const aclIntArray* dims = nullptr;
  std::vector<aclTensor*> out_tensors;
  std::vector<GroupCtx> groups;
  WorkspaceArena ws;

  DeviceBinding(const std::vector<Relation>& relations, const DecisionPlan& plan,
                void* d_kv_, int64_t kv_len_, int64_t width_,
                const aclIntArray* dims_, bool is_max_)
      : d_kv(d_kv_), kv_len(kv_len_), width(width_),
        relations_count(static_cast<int64_t>(relations.size())),
        is_max(is_max_), dims(dims_) {
    const size_t out_bytes =
        static_cast<size_t>(relations_count * width) * sizeof(float);
    check_acl(aclrtMalloc(&d_out, out_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc out");
    kv_tensor = make_tensor_2d(d_kv, kv_len, width, ACL_FLOAT);
    if (!kv_tensor) throw std::runtime_error("create kv tensor failed");
    out_tensors.resize(static_cast<size_t>(relations_count), nullptr);
    for (int64_t i = 0; i < relations_count; ++i) {
      auto* ptr = static_cast<float*>(d_out) + i * width;
      out_tensors[static_cast<size_t>(i)] = make_tensor_2d(ptr, 1, width, ACL_FLOAT);
      if (!out_tensors[static_cast<size_t>(i)])
        throw std::runtime_error("create out tensor failed");
    }
    groups.reserve(plan.groups.size());
    for (const auto& dg : plan.groups) {
      if (dg.key.kind != Kind::SparseKV)
        throw std::runtime_error("kv runner only supports KV plan");
      GroupCtx gc;
      gc.shared = dg.kv_shared;
      gc.read_rows = dg.kv_rows.size();
      const size_t idx_bytes = dg.kv_rows.size() * sizeof(int32_t);
      check_acl(aclrtMalloc(&gc.d_index, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc idx");
      check_acl(aclrtMemcpy(gc.d_index, idx_bytes, dg.kv_rows.data(), idx_bytes,
                            ACL_MEMCPY_HOST_TO_DEVICE), "copy idx");
      gc.index_tensor =
          make_tensor_1d(gc.d_index, static_cast<int64_t>(dg.kv_rows.size()), ACL_INT32);
      if (!gc.index_tensor) throw std::runtime_error("create idx tensor failed");
      const size_t gather_bytes = dg.read_rows * static_cast<size_t>(width) * sizeof(float);
      check_acl(aclrtMalloc(&gc.d_gathered, gather_bytes, ACL_MEM_MALLOC_HUGE_FIRST),
                "malloc gathered");
      gc.gathered_tensor =
          make_tensor_2d(gc.d_gathered, static_cast<int64_t>(dg.read_rows), width, ACL_FLOAT);
      if (!gc.gathered_tensor)
        throw std::runtime_error("create gathered tensor failed");
      if (dg.kv_shared) {
        const size_t inv_bytes = dg.inverse.size() * sizeof(int32_t);
        void* d_inv = nullptr;
        if (inv_bytes) {
          std::vector<int32_t> inv32(dg.inverse.begin(), dg.inverse.end());
          check_acl(aclrtMalloc(&d_inv, inv_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc inv");
          check_acl(aclrtMemcpy(d_inv, inv_bytes, inv32.data(), inv_bytes,
                                ACL_MEMCPY_HOST_TO_DEVICE), "copy inv");
          gc.buffers.push_back(d_inv);
        }
        size_t max_len = 0;
        for (const auto& m : dg.members) max_len = std::max(max_len, m.length);
        void* d_member_rows = nullptr;
        const size_t member_rows_bytes = max_len * static_cast<size_t>(width) * sizeof(float);
        if (member_rows_bytes) {
          check_acl(aclrtMalloc(&d_member_rows, member_rows_bytes,
                                ACL_MEM_MALLOC_HUGE_FIRST),
                    "malloc member rows");
          gc.buffers.push_back(d_member_rows);
        }
        for (const auto& m : dg.members) {
          const auto& rel = relations[m.relation_id];
          MemberCtx mc;
          mc.out_id = rel.output_id;
          mc.out_tensor = out_tensors[static_cast<size_t>(mc.out_id)];
          mc.shared = true;
          bool identity = m.length == dg.kv_rows.size();
          if (identity) {
            for (size_t j = 0; j < m.length; ++j) {
              if (dg.inverse[m.inverse_offset + j] != j) {
                identity = false;
                break;
              }
            }
          }
          mc.direct_from_shared = identity;
          if (!identity) {
            auto* inv_ptr = static_cast<int32_t*>(d_inv) + m.inverse_offset;
            mc.inv_tensor = make_tensor_1d(inv_ptr, static_cast<int64_t>(m.length), ACL_INT32);
            if (!mc.inv_tensor) throw std::runtime_error("create inv tensor failed");
            gc.tensors.push_back(mc.inv_tensor);
            auto* rows_ptr = static_cast<float*>(d_member_rows);
            mc.rows_tensor =
                make_tensor_2d(rows_ptr, static_cast<int64_t>(m.length), width, ACL_FLOAT);
            if (!mc.rows_tensor) throw std::runtime_error("create rows tensor failed");
            gc.tensors.push_back(mc.rows_tensor);
          }
          gc.members.push_back(mc);
        }
      } else {
        if (dg.members.size() != 1) throw std::runtime_error("direct group member count");
        const auto& m = dg.members[0];
        const auto& rel = relations[m.relation_id];
        MemberCtx mc;
        mc.out_id = rel.output_id;
        mc.out_tensor = out_tensors[static_cast<size_t>(mc.out_id)];
        mc.shared = false;
        mc.direct_from_shared = true;
        gc.members.push_back(mc);
      }
      groups.push_back(std::move(gc));
    }
  }

  ~DeviceBinding() { release(); }
  DeviceBinding(const DeviceBinding&) = delete;
  DeviceBinding& operator=(const DeviceBinding&) = delete;

  void release() {
    for (auto& g : groups) {
      if (g.index_tensor) aclDestroyTensor(g.index_tensor);
      if (g.gathered_tensor) aclDestroyTensor(g.gathered_tensor);
      for (auto* t : g.tensors) aclDestroyTensor(t);
      if (g.d_index) aclrtFree(g.d_index);
      if (g.d_gathered) aclrtFree(g.d_gathered);
      for (void* p : g.buffers) aclrtFree(p);
    }
    groups.clear();
    for (auto* t : out_tensors) aclDestroyTensor(t);
    out_tensors.clear();
    if (kv_tensor) aclDestroyTensor(kv_tensor);
    kv_tensor = nullptr;
    if (out_tensor_all) aclDestroyTensor(out_tensor_all);
    out_tensor_all = nullptr;
    if (d_out) aclrtFree(d_out);
    d_out = nullptr;
    ws.release();
  }

  void execute(aclrtStream stream) {
    for (auto& g : groups) {
      launch_index_select(kv_tensor, 0, g.index_tensor, g.gathered_tensor, stream, ws);
      for (auto& m : g.members) {
        aclTensor* src = g.gathered_tensor;
        if (m.shared && !m.direct_from_shared) {
          launch_index_select(g.gathered_tensor, 0, m.inv_tensor, m.rows_tensor, stream, ws);
          src = m.rows_tensor;
        }
        launch_reduce(src, dims, is_max, stream, m.out_tensor, ws);
      }
    }
  }

  size_t output_bytes() const {
    return static_cast<size_t>(relations_count * width) * sizeof(float);
  }
};

struct OptionsArgs {
  std::string pattern = "identical";
  std::string strategy = "auto";
  std::string op = "sum";
  std::string binding_mode = "prepared";
  int workers = 1;
  int plan_repeat = 1;
  double cal_aclnn_prepare_ns = 0.0, cal_aclnn_launch_ns = 0.0;
  double cal_ge_prepare_ns = 0.0, cal_ge_launch_ns = 0.0;
  size_t tile_relations = 32;
  size_t relations = 512;
  int topk = 256;
  int64_t kv_len = 131072;
  int64_t width = 64;
  int iters = 3;
  int seed = 123;
  int invalidate_binding_at = -1;
  std::string json_out;
  std::string backend = "auto";
  std::string dump_backend_plan;
  std::string dump_kv_plan;
  std::string artifact_cache_dir;
  size_t backend_budget_bytes = 0;
  size_t backend_reuse_count = 1;
  bool backend_warm_cache = false;
};

OptionsArgs parse_args(int argc, char** argv) {
  OptionsArgs a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + k);
      return argv[++i];
    };
    if (k == "--pattern") a.pattern = need();
    else if (k == "--strategy") a.strategy = need();
    else if (k == "--op") a.op = need();
    else if (k == "--binding-mode") a.binding_mode = need();
    else if (k == "--workers") a.workers = std::stoi(need());
    else if (k == "--plan-repeat") a.plan_repeat = std::max(1, std::stoi(need()));
    else if (k == "--aclnn-cost-prepare-ns") a.cal_aclnn_prepare_ns = std::stod(need());
    else if (k == "--aclnn-cost-launch-ns") a.cal_aclnn_launch_ns = std::stod(need());
    else if (k == "--ge-cost-prepare-ns") a.cal_ge_prepare_ns = std::stod(need());
    else if (k == "--ge-cost-launch-ns") a.cal_ge_launch_ns = std::stod(need());
    else if (k == "--tile-relations") a.tile_relations = std::stoull(need());
    else if (k == "--relations") a.relations = std::stoull(need());
    else if (k == "--topk") a.topk = std::stoi(need());
    else if (k == "--kv-len") a.kv_len = std::stoll(need());
    else if (k == "--width") a.width = std::stoll(need());
    else if (k == "--iters") a.iters = std::stoi(need());
    else if (k == "--seed") a.seed = std::stoi(need());
    else if (k == "--invalidate-binding-at") a.invalidate_binding_at = std::stoi(need());
    else if (k == "--json-out") a.json_out = need();
    else if (k == "--backend") a.backend = need();
    else if (k == "--dump-backend-plan") a.dump_backend_plan = need();
    else if (k == "--dump-kv-plan") a.dump_kv_plan = need();
    else if (k == "--artifact-cache-dir") a.artifact_cache_dir = need();
    else if (k == "--backend-budget-bytes") a.backend_budget_bytes = std::stoull(need());
    else if (k == "--backend-reuse-count") a.backend_reuse_count = std::stoull(need());
    else if (k == "--backend-warm-cache") a.backend_warm_cache = true;
    else throw std::invalid_argument("unknown argument " + k);
  }
  if (a.workers <= 0 || a.relations == 0 || a.topk <= 0 || a.kv_len <= 0 ||
      a.width <= 0 || a.iters <= 0)
    throw std::invalid_argument("invalid arguments");
  if (a.pattern != "identical" && a.pattern != "disjoint")
    throw std::invalid_argument("--pattern must be identical|disjoint");
  if (a.op != "sum" && a.op != "max")
    throw std::invalid_argument("--op must be sum|max");
  if (a.binding_mode != "prepared" && a.binding_mode != "regular")
    throw std::invalid_argument("--binding-mode must be prepared|regular");
  return a;
}

KvStrategy parse_strategy(const std::string& s) {
  if (s == "auto") return KvStrategy::Auto;
  if (s == "shared") return KvStrategy::SharedUnion;
  if (s == "tiled") return KvStrategy::TiledUnion;
  if (s == "direct") return KvStrategy::Direct;
  throw std::invalid_argument("--strategy must be auto|shared|tiled|direct");
}

kge::cache::DeviceBindingKey make_binding_key(
    const std::vector<Relation>& relations, const DecisionPlan& plan,
    const std::vector<float>& kv, int64_t kv_len, int64_t width,
    bool is_max, const OptionsArgs& args) {
  kge::cache::DeviceBindingKey key;
  if (!relations.empty()) {
    key.kv_version = relations[0].kv.snapshot_version;
    key.route_version = relations[0].kv.snapshot_id;
  }
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t v) { kge::cache::hash_mix(h, v); };
  mix(static_cast<uint64_t>(relations.size()));
  mix(static_cast<uint64_t>(args.topk));
  mix(static_cast<uint64_t>(kv_len));
  mix(static_cast<uint64_t>(width));
  mix(static_cast<uint64_t>(is_max ? 1 : 0));
  mix(static_cast<uint64_t>(plan.groups.size()));
  mix(static_cast<uint64_t>(args.workers));
  mix(static_cast<uint64_t>(args.tile_relations));
  size_t plan_read_rows = 0;
  for (const auto& g : plan.groups) plan_read_rows += g.kv_rows.size();
  mix(static_cast<uint64_t>(plan_read_rows));
  key.config_hash = h;
  key.data_ptr = reinterpret_cast<uint64_t>(kv.data());
  key.data_bytes = kv.size() * sizeof(float);
  key.rows = kv_len;
  key.cols = width;
  key.op = is_max ? 1 : 0;
  return key;
}

}  // namespace

static uint64_t plan_key_fingerprint(const OptionsArgs& a) {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
  mix(static_cast<uint64_t>(a.relations)); mix(a.kv_len); mix(a.width);
  mix(a.topk); mix(static_cast<uint64_t>(a.tile_relations));
  mix(static_cast<uint64_t>(a.pattern == "disjoint" ? 2 : 1));
  mix(static_cast<uint64_t>(a.op == "max" ? 2 : 1));
  mix(static_cast<uint64_t>(a.strategy == "shared" ? 3 :
      a.strategy == "direct" ? 4 : a.strategy == "tiled" ? 5 : 1));
  return h;
}

int main(int argc, char** argv) try {
  OptionsArgs args = parse_args(argc, argv);
  const bool is_max = args.op == "max";
  const ReduceOp reduce_op = is_max ? ReduceOp::Max : ReduceOp::Sum;
  const bool prepared_mode = args.binding_mode == "prepared";

  std::vector<Relation> relations;
  relations.reserve(args.relations);
  KVKey key;
  key.storage = 1;
  key.rows = args.kv_len;
  key.width = args.width;
  key.row_bytes = args.width * sizeof(float);
  key.dtype = 1;
  key.stride = static_cast<int>(key.row_bytes);
  key.reducer = reduce_op;
  key.associative = true;
  key.commutative = true;
  key.deterministic = true;
  key.snapshot_id = 1;
  key.snapshot_version = 1;
  if (args.pattern == "disjoint") {
    if (static_cast<int64_t>(args.relations) * args.topk > args.kv_len)
      throw std::invalid_argument("disjoint pattern exceeds kv_len");
    for (size_t i = 0; i < args.relations; ++i) {
      Relation r;
      r.id = i;
      r.kind = Kind::SparseKV;
      r.kv = key;
      r.output_id = i;
      r.indices.resize(static_cast<size_t>(args.topk));
      for (int j = 0; j < args.topk; ++j)
        r.indices[static_cast<size_t>(j)] = static_cast<int32_t>(i * args.topk + j);
      relations.push_back(std::move(r));
    }
  } else {
    const int64_t stride = std::max<int64_t>(1, std::min<int64_t>(8, args.kv_len / args.topk));
    if (static_cast<int64_t>(args.topk - 1) * stride >= args.kv_len)
      throw std::invalid_argument("identical pattern exceeds kv_len");
    std::vector<int32_t> indices(static_cast<size_t>(args.topk));
    for (int j = 0; j < args.topk; ++j)
      indices[static_cast<size_t>(j)] = static_cast<int32_t>(j * stride);
    for (size_t i = 0; i < args.relations; ++i) {
      Relation r;
      r.id = i;
      r.kind = Kind::SparseKV;
      r.kv = key;
      r.output_id = i;
      r.indices = indices;
      relations.push_back(std::move(r));
    }
  }

  Options opt;
  opt.kv_strategy = parse_strategy(args.strategy);
  opt.kv_tile_relations = args.tile_relations;
  opt.workers = args.workers;
  opt.collect_diagnostics = true;
  std::unique_ptr<kge::moe::ThreadPool> plan_pool;
  if (args.workers > 1) {
    plan_pool = std::make_unique<kge::moe::ThreadPool>(args.workers);
    opt.pool = plan_pool.get();
  }
  kge::cache::PlanCacheKey pkey;
  pkey.route.tokens = args.relations; pkey.route.requests = 1; pkey.route.chunk = 1;
  pkey.route.fingerprint = plan_key_fingerprint(args);
  pkey.weight.experts = 0; pkey.weight.K = args.kv_len; pkey.weight.N = args.width;
  pkey.kv.token.id = 1; pkey.kv.token.version = 1;
  pkey.kv.storage = key.storage; pkey.kv.rows = key.rows;
  pkey.kv.dtype = key.dtype; pkey.kv.stride = key.stride;
  pkey.config_hash = static_cast<uint64_t>(args.workers);
  kge::cache::PlanCache<DecisionPlan> plan_cache(true, 8, 0);
  DecisionPlan plan;
  int64_t plan_ns = 0;
  size_t plan_cache_hits = 0;
  for (int pr = 0; pr < args.plan_repeat; ++pr) {
    if (pr == 0) {
      const int64_t pt0 = now_ns();
      plan = decide(relations, opt);
      plan_ns = now_ns() - pt0;
      plan_cache.put(pkey, DecisionPlan(plan),
                     plan.groups.size() * sizeof(GroupDecision));
    } else {
      auto lk = plan_cache.get(pkey);
      if (lk.hit) {
        ++plan_cache_hits;
      } else {
        const int64_t pt0 = now_ns();
        plan = decide(relations, opt);
        plan_ns += now_ns() - pt0;
        plan_cache.put(pkey, DecisionPlan(plan),
                       plan.groups.size() * sizeof(GroupDecision));
      }
    }
  }
  verify_plan(relations, plan, opt);
  if (args.backend != "auto" && args.backend != "aclnn" && args.backend != "ge")
    throw std::invalid_argument("--backend must be auto|aclnn|ge");
  kge::backend::Registry backend_registry;
  kge::backend::Request breq;
  breq.preferred = args.backend == "aclnn" ? kge::backend::Kind::Aclnn : kge::backend::Kind::GE;
  breq.op = is_max ? "amax" : "reduce_sum";
  breq.dtype = "fp32";
  breq.rows = static_cast<size_t>(args.kv_len);
  breq.cols = static_cast<size_t>(args.width);
  breq.needs_async = true;
  breq.wants_graph_cache = true;
  kge::backend::BackendCostModel bcm;
  bcm.reuse_count = args.backend_reuse_count;
  if (args.cal_aclnn_prepare_ns > 0 || args.cal_aclnn_launch_ns > 0)
    bcm.calibrate(kge::backend::Kind::Aclnn, args.cal_aclnn_prepare_ns, args.cal_aclnn_launch_ns);
  if (args.cal_ge_prepare_ns > 0 || args.cal_ge_launch_ns > 0)
    bcm.calibrate(kge::backend::Kind::GE, args.cal_ge_prepare_ns, args.cal_ge_launch_ns);
  kge::backend::Kind chosen_kind = kge::backend::Kind::Aclnn;
  std::string backend_reason;
  double backend_cost_ns = 0.0;
  if (args.backend == "auto") {
    auto ch = kge::backend::choose_backend(backend_registry, breq, bcm, args.backend_warm_cache);
    if (!ch.ok) throw std::runtime_error("backend capability error: " + ch.reason);
    chosen_kind = ch.kind; backend_reason = ch.reason; backend_cost_ns = ch.estimated_ns;
  } else {
    kge::backend::Kind pk = args.backend == "aclnn" ? kge::backend::Kind::Aclnn : kge::backend::Kind::GE;
    std::string why;
    if (!backend_registry.supports(pk, breq, &why))
      throw std::runtime_error("backend capability error: " + why);
    chosen_kind = pk; backend_reason = std::string("forced_") + kge::backend::kind_name(pk);
    backend_cost_ns = kge::backend::estimate_backend_ns(pk, bcm, args.backend_warm_cache);
  }
  const std::string backend_name = kge::backend::kind_name(chosen_kind);
  struct BSel { kge::backend::Kind chosen; } bsel{chosen_kind};
  kge::backend::BackendPlan backend_plan;
  backend_plan.backend = bsel.chosen;
  backend_plan.version = 1;
  uint64_t plan_hash = 1469598103934665603ULL;
  auto mix = [&](uint64_t v) { plan_hash ^= v + 0x9e3779b97f4a7c15ULL + (plan_hash << 6) + (plan_hash >> 2); };
  mix(plan.groups.size()); mix(plan.stats.relations); mix(args.relations); mix(args.kv_len); mix(args.width);
  backend_plan.plan_fingerprint = plan_hash;
  backend_plan.schedule_fingerprint = plan_hash ^ static_cast<uint64_t>(plan.groups.size());
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto& g = plan.groups[gi];
    kge::backend::BackendPlanCommand c;
    c.group_index = gi; c.slot = gi & 1; c.expert = -1;
    c.rows = g.read_rows ? g.read_rows : g.rows;
    c.op = g.kv_shared ? "kv_shared_union" : "kv_direct";
    backend_plan.commands.push_back(c);
  }
  const std::string backend_plan_json = kge::backend::backend_plan_to_json(backend_plan);
  bool backend_plan_cache_hit = false;
  if (!args.artifact_cache_dir.empty()) {
    kge::backend::ArtifactKey akey;
    akey.backend = bsel.chosen; akey.route_version = 1; akey.weight_version = 0; akey.kv_version = 1;
    akey.plan_hash = plan_hash; akey.config_hash = plan_hash ^ static_cast<uint64_t>(args.workers);
    akey.data_ptr = 0; akey.data_bytes = static_cast<uint64_t>(args.kv_len) * static_cast<uint64_t>(args.width) * sizeof(float);
    akey.rows = static_cast<uint64_t>(args.kv_len); akey.cols = static_cast<uint64_t>(args.width);
    kge::backend::DiskArtifactCache cache(args.artifact_cache_dir);
    std::string cached;
    if (cache.get(akey, cached)) backend_plan_cache_hit = true;
    else cache.put(akey, backend_plan_json);
  }
  const size_t backend_artifact_bytes = backend_plan_json.size();
  auto backend_budget = kge::backend::check_backend_budget(
      args.backend_budget_bytes, plan.groups.size() * sizeof(kge::decision::GroupDecision),
      backend_artifact_bytes);
  if (!backend_budget.within_budget) throw std::runtime_error("backend artifact budget exceeded");
  if (!args.dump_backend_plan.empty()) {
    std::ofstream bf(args.dump_backend_plan);
    if (!bf) throw std::runtime_error("cannot open backend plan path");
    if (args.dump_backend_plan.size() >= 4 &&
        args.dump_backend_plan.compare(args.dump_backend_plan.size() - 4, 4, ".dot") == 0)
      bf << kge::backend::backend_plan_to_dot(backend_plan);
    else
      bf << backend_plan_json << "\n";
  }

  auto progressive_plan = kge::progressive::kv_scenario_from_groups(
      plan.groups.size(), relations.size(), args.kv_len, args.width);
  kge::progressive::ProgressiveRewriteStats progressive_rw;
  kge::progressive::rewrite_progressive_groups(progressive_plan, &progressive_rw);
  size_t progressive_prims = 0, progressive_groups = 0;
  bool progressive_ok = kge::progressive::verify_and_count(
      progressive_plan, &progressive_prims, &progressive_groups);
  uint64_t progressive_fp = kge::progressive::scenario_fingerprint(progressive_plan);
  if (!args.dump_kv_plan.empty()) {
    std::ofstream kf(args.dump_kv_plan);
    if (!kf) throw std::runtime_error("cannot open kv plan path");
    kf << "{\"op\":\"" << (is_max ? "max" : "sum") << "\",\"width\":" << args.width
       << ",\"kv_len\":" << args.kv_len << ",\"plan_ms\":" << double(plan_ns) / 1e6
       << ",\"relations\":[";
    for (size_t ri = 0; ri < relations.size(); ++ri) {
      const auto& r = relations[ri];
      if (ri) kf << ",";
      kf << "{\"id\":" << r.id << ",\"output_id\":" << r.output_id << ",\"indices\":[";
      for (size_t j = 0; j < r.indices.size(); ++j) { if (j) kf << ","; kf << r.indices[j]; }
      kf << "]}";
    }
    kf << "],\"groups\":[";
    for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
      const auto& g = plan.groups[gi];
      if (gi) kf << ",";
      kf << "{\"shared\":" << (g.kv_shared ? "true" : "false")
         << ",\"rows\":" << g.rows << ",\"read_rows\":" << g.read_rows
         << ",\"kv_rows\":[";
      for (size_t j = 0; j < g.kv_rows.size(); ++j) { if (j) kf << ","; kf << g.kv_rows[j]; }
      kf << "],\"inverse\":[";
      for (size_t j = 0; j < g.inverse.size(); ++j) { if (j) kf << ","; kf << g.inverse[j]; }
      kf << "],\"members\":[";
      for (size_t mi = 0; mi < g.members.size(); ++mi) {
        const auto& m = g.members[mi];
        if (mi) kf << ",";
        kf << "{\"relation_id\":" << m.relation_id << ",\"length\":" << m.length
           << ",\"inverse_offset\":" << m.inverse_offset << "}";
      }
      kf << "]}";
    }
    kf << "],\"progressive_plan_verified\":" << (progressive_ok ? 1 : 0)
       << ",\"progressive_plan_fingerprint\":" << progressive_fp
       << ",\"progressive_primitives\":" << progressive_prims
       << ",\"progressive_groups\":" << progressive_groups << "}\n";
  }

  const int64_t R = static_cast<int64_t>(args.relations);
  const int64_t F = args.width;
  const int64_t KV_LEN = args.kv_len;
  std::vector<float> kv(static_cast<size_t>(KV_LEN * F));
  std::mt19937 rng(static_cast<uint32_t>(args.seed));
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (float& v : kv) v = dist(rng);

  if (aclInit(nullptr) != 0) throw std::runtime_error("aclInit");
  if (aclrtSetDevice(0) != 0) throw std::runtime_error("aclrtSetDevice");
  aclrtStream stream = nullptr;
  check_acl(aclrtCreateStream(&stream), "aclrtCreateStream");

  void* d_kv = nullptr;
  const size_t kv_bytes = kv.size() * sizeof(float);
  check_acl(aclrtMalloc(&d_kv, kv_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc kv");
  const int64_t h2d_t0 = now_ns();
  check_acl(aclrtMemcpy(d_kv, kv_bytes, kv.data(), kv_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "copy kv");
  check_acl(aclrtSynchronizeStream(stream), "sync kv copy");
  const int64_t h2d_kv_ns = now_ns() - h2d_t0;

  const int64_t dim_value = 0;
  aclIntArray* dims = aclCreateIntArray(&dim_value, 1);
  if (!dims) throw std::runtime_error("create dims failed");

  const auto binding_key =
      make_binding_key(relations, plan, kv, args.kv_len, args.width, is_max, args);
  kge::backend::ArtifactKey artifact_key;
  artifact_key.backend = bsel.chosen;
  artifact_key.route_version = binding_key.route_version;
  artifact_key.weight_version = binding_key.weight_version;
  artifact_key.kv_version = binding_key.kv_version;
  artifact_key.plan_hash = plan_hash;
  artifact_key.config_hash = binding_key.config_hash;
  artifact_key.data_ptr = binding_key.data_ptr;
  artifact_key.data_bytes = binding_key.data_bytes;
  artifact_key.rows = static_cast<uint64_t>(binding_key.rows);
  artifact_key.cols = static_cast<uint64_t>(binding_key.cols);
  std::shared_ptr<DeviceBinding> binding;
  kge::backend::ArtifactCache<std::shared_ptr<DeviceBinding>> artifact_cache(prepared_mode, 8, 0);
  kge::cache::BindingGuard guard;
  int64_t prepare_ns = 0;
  int64_t binding_ns = 0;
  int64_t rebuild_ns = 0;
  size_t binding_rebuilds = 0;
  std::vector<float> host_out(static_cast<size_t>(R * F));

  auto build_binding = [&]() {
    return std::make_shared<DeviceBinding>(relations, plan, d_kv, args.kv_len,
                                           args.width, dims, is_max);
  };
  auto d2h_output = [&]() {
    check_acl(aclrtMemcpy(host_out.data(), binding->output_bytes(), binding->d_out,
                          binding->output_bytes(), ACL_MEMCPY_DEVICE_TO_HOST),
              "copy out");
  };

  if (prepared_mode) {
    const int64_t t0 = now_ns();
    std::shared_ptr<DeviceBinding> cached;
    if (!artifact_cache.get(artifact_key, cached)) {
      cached = build_binding();
      artifact_cache.put(artifact_key, cached, sizeof(DeviceBinding));
    }
    binding = cached;
    prepare_ns = now_ns() - t0;
    guard.bind(binding_key);
    if (guard.validate(binding_key)) {
      binding->execute(stream);
      check_acl(aclrtSynchronizeStream(stream), "warmup sync");
    }
  } else {
    auto warmup = build_binding();
    warmup->execute(stream);
    check_acl(aclrtSynchronizeStream(stream), "warmup sync");
  }

  int64_t launch_ns = 0, sync_ns = 0, d2h_ns = 0, e2e_ns = 0;
  for (int it = 0; it < args.iters; ++it) {
    const int64_t t0 = now_ns();
    if (prepared_mode) {
      if (args.invalidate_binding_at == it) guard.invalidate();
      if (!guard.validate(binding_key)) {
        const int64_t rb0 = now_ns();
        artifact_cache.invalidate(artifact_key);
        std::shared_ptr<DeviceBinding> rebuilt;
        if (!artifact_cache.get(artifact_key, rebuilt)) {
          rebuilt = build_binding();
          artifact_cache.put(artifact_key, rebuilt, sizeof(DeviceBinding));
        }
        binding = rebuilt;
        rebuild_ns += now_ns() - rb0;
        ++binding_rebuilds;
        guard.bind(binding_key);
      }
    } else {
      binding = build_binding();
    }
    const int64_t t1 = now_ns();
    binding->execute(stream);
    const int64_t t2 = now_ns();
    check_acl(aclrtSynchronizeStream(stream), "timed sync");
    const int64_t t3 = now_ns();
    d2h_output();
    const int64_t t4 = now_ns();
    binding_ns += t1 - t0;
    launch_ns += t2 - t1;
    sync_ns += t3 - t2;
    d2h_ns += t4 - t3;
    e2e_ns += t4 - t0;
    if (!prepared_mode) binding.reset();
  }
  if (!prepared_mode) {
    // host_out already contains the last D2H result.
  }

  int64_t validation_total = 0, validation_ok = 0;
  double max_abs_err = 0.0;
  uint64_t checksum = 1469598103934665603ULL;
  std::vector<float> expected(static_cast<size_t>(F));
  for (const auto& r : relations) {
    ++validation_total;
    std::fill(expected.begin(), expected.end(), is_max ? -INFINITY : 0.0f);
    for (int32_t idx : r.indices) {
      const float* row = kv.data() + static_cast<size_t>(idx) * F;
      for (int64_t c = 0; c < F; ++c) {
        if (is_max)
          expected[static_cast<size_t>(c)] =
              std::max(expected[static_cast<size_t>(c)], row[c]);
        else
          expected[static_cast<size_t>(c)] += row[c];
      }
    }
    bool ok = true;
    const float* got = host_out.data() + static_cast<size_t>(r.output_id) * F;
    for (int64_t c = 0; c < F; ++c) {
      if (!std::isfinite(got[c])) ok = false;
      max_abs_err = std::max(
          max_abs_err,
          std::fabs(static_cast<double>(got[c]) - expected[static_cast<size_t>(c)]));
      checksum ^= reinterpret_cast<const unsigned char*>(&got[c])[0];
      checksum *= 1099511628211ULL;
    }
    if (max_abs_err > 0.05) ok = false;
    if (ok) ++validation_ok;
  }
  const bool valid = validation_ok == validation_total && max_abs_err <= 0.05;

  size_t read_rows = 0;
  for (const auto& g : plan.groups) read_rows += g.kv_rows.size();
  size_t output_rows = 0;
  for (const auto& r : relations) output_rows += r.indices.size();

  std::ostringstream json;
  json.precision(10);
  json << "{\"scenario\":\"kv_device\""
       << ",\"pattern\":\"" << args.pattern << "\""
       << ",\"strategy\":\"" << args.strategy << "\""
       << ",\"kv_strategy_reason\":\"" << plan.stats.kv_strategy_reason << "\""
       << ",\"op\":\"" << args.op << "\""
       << ",\"binding_mode\":\"" << args.binding_mode << "\""
       << ",\"backend\":\"" << backend_name << "\""
       << ",\"backend_reason\":\"" << backend_reason << "\""
       << ",\"backend_cost_ns\":" << backend_cost_ns
       << ",\"backend_cost_calibrated\":" << (bcm.calibrated ? 1 : 0)
       << ",\"progressive_plan_verified\":" << (progressive_ok ? 1 : 0)
       << ",\"progressive_primitives\":" << progressive_prims
       << ",\"progressive_groups\":" << progressive_groups
       << ",\"progressive_rewritten_groups\":" << progressive_rw.groups_after
       << ",\"progressive_fused_pairs\":" << progressive_rw.fused_pairs
       << ",\"progressive_plan_fingerprint\":" << progressive_fp
       << ",\"backend_plan_commands\":" << backend_plan.commands.size()
       << ",\"backend_plan_cache_hit\":" << (backend_plan_cache_hit ? 1 : 0)
       << ",\"backend_budget_ok\":" << (backend_budget.within_budget ? 1 : 0)
       << ",\"backend_artifact_bytes\":" << backend_artifact_bytes
       << ",\"artifact_cache_enabled\":" << (prepared_mode ? 1 : 0)
       << ",\"artifact_cache_hits\":" << artifact_cache.stats().hits
       << ",\"artifact_cache_misses\":" << artifact_cache.stats().misses
       << ",\"artifact_cache_invalidations\":" << artifact_cache.stats().invalidations
       << ",\"artifact_cache_entries\":" << artifact_cache.stats().entries
       << ",\"artifact_cache_bytes\":" << artifact_cache.stats().bytes
       << ",\"workers\":" << args.workers
       << ",\"relations\":" << R
       << ",\"groups\":" << plan.groups.size()
       << ",\"shared_groups\":" << plan.stats.kv_shared_groups
       << ",\"tiled_groups\":" << plan.stats.kv_tiled_groups
       << ",\"direct_groups\":" << plan.stats.kv_direct_groups
       << ",\"read_rows\":" << read_rows
       << ",\"output_rows\":" << output_rows
       << ",\"plan_ms\":" << plan_ns / 1e6
       << ",\"plan_cache_enabled\":1,\"plan_cache_hits\":" << plan_cache_hits
       << ",\"plan_repeat\":" << args.plan_repeat
       << ",\"plan_ms_amortized\":" << (plan_ns / 1e6 / args.plan_repeat)
       << ",\"h2d_kv_ms\":" << h2d_kv_ns / 1e6
       << ",\"prepare_ms\":" << prepare_ns / 1e6
       << ",\"binding_ms\":" << binding_ns / 1e6 / args.iters
       << ",\"binding_rebuild_ms\":" << rebuild_ns / 1e6
       << ",\"binding_rebuilds\":" << binding_rebuilds
       << ",\"binding_checks\":" << guard.stats().checks
       << ",\"binding_hits\":" << guard.stats().hits
       << ",\"binding_invalidations\":" << guard.stats().invalidations
       << ",\"binding_binds\":" << guard.stats().binds
       << ",\"launch_ms\":" << launch_ns / 1e6 / args.iters
       << ",\"sync_wait_ms\":" << sync_ns / 1e6 / args.iters
       << ",\"d2h_ms\":" << d2h_ns / 1e6 / args.iters
       << ",\"e2e_ms\":" << e2e_ns / 1e6 / args.iters
       << ",\"validation_ok\":" << validation_ok
       << ",\"validation_total\":" << validation_total
       << ",\"max_abs_err\":" << max_abs_err
       << ",\"checksum\":\"" << checksum << "\""
       << ",\"valid\":" << (valid ? 1 : 0) << "}";
  std::cout << json.str() << std::endl;
  if (!args.json_out.empty()) {
    std::ofstream f(args.json_out);
    if (!f) throw std::runtime_error("cannot open json out");
    f << json.str() << "\n";
  }

  binding.reset();
  aclDestroyIntArray(dims);
  aclrtFree(d_kv);
  aclrtDestroyStream(stream);
  aclrtResetDevice(0);
  aclFinalize();
  return valid ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "ERROR: " << e.what() << '\n';
  return 1;
}
