#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_amax.h"
#include "aclnn_index_select.h"
#include "aclnn_reduce_sum.h"
#include "relation_decision.hpp"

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
                         aclTensor* out, aclrtStream stream,
                         WorkspaceArena& ws) {
  uint64_t ws_size = 0;
  aclOpExecutor* exec = nullptr;
  aclnnStatus ret = aclnnIndexSelectGetWorkspaceSize(self, dim, index, out,
                                                     &ws_size, &exec);
  if (ret != ACL_SUCCESS)
    throw std::runtime_error("IndexSelectGetWorkspaceSize ret=" + std::to_string(ret));
  ws.ensure(ws_size);
  ret = aclnnIndexSelect(ws_size ? ws.d : nullptr, ws_size, exec, stream);
  if (ret != ACL_SUCCESS)
    throw std::runtime_error("IndexSelect ret=" + std::to_string(ret));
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
    ret = aclnnReduceSumGetWorkspaceSize(self, dims, true, ACL_FLOAT, out,
                                         &ws_size, &exec);
    if (ret != ACL_SUCCESS)
      throw std::runtime_error("ReduceSumGetWorkspaceSize ret=" +
                               std::to_string(ret));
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

struct OptionsArgs {
  std::string pattern = "identical";
  std::string strategy = "auto";
  std::string op = "sum";
  int workers = 1;
  size_t tile_relations = 32;
  size_t relations = 512;
  int topk = 256;
  int64_t kv_len = 131072;
  int64_t width = 64;
  int iters = 3;
  int seed = 123;
  std::string json_out;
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
    else if (k == "--workers") a.workers = std::stoi(need());
    else if (k == "--tile-relations") a.tile_relations = std::stoull(need());
    else if (k == "--relations") a.relations = std::stoull(need());
    else if (k == "--topk") a.topk = std::stoi(need());
    else if (k == "--kv-len") a.kv_len = std::stoll(need());
    else if (k == "--width") a.width = std::stoll(need());
    else if (k == "--iters") a.iters = std::stoi(need());
    else if (k == "--seed") a.seed = std::stoi(need());
    else if (k == "--json-out") a.json_out = need();
    else throw std::invalid_argument("unknown argument " + k);
  }
  if (a.workers <= 0 || a.relations == 0 || a.topk <= 0 || a.kv_len <= 0 ||
      a.width <= 0 || a.iters <= 0)
    throw std::invalid_argument("invalid arguments");
  if (a.pattern != "identical" && a.pattern != "disjoint")
    throw std::invalid_argument("--pattern must be identical|disjoint");
  if (a.op != "sum" && a.op != "max")
    throw std::invalid_argument("--op must be sum|max");
  return a;
}

KvStrategy parse_strategy(const std::string& s) {
  if (s == "auto") return KvStrategy::Auto;
  if (s == "shared") return KvStrategy::SharedUnion;
  if (s == "tiled") return KvStrategy::TiledUnion;
  if (s == "direct") return KvStrategy::Direct;
  throw std::invalid_argument("--strategy must be auto|shared|tiled|direct");
}

}  // namespace

int main(int argc, char** argv) try {
  OptionsArgs args = parse_args(argc, argv);
  const bool is_max = args.op == "max";
  const ReduceOp reduce_op = is_max ? ReduceOp::Max : ReduceOp::Sum;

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
        r.indices[static_cast<size_t>(j)] =
            static_cast<int32_t>(i * args.topk + j);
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
  const int64_t plan_t0 = now_ns();
  DecisionPlan plan = decide(relations, opt);
  const int64_t plan_ns = now_ns() - plan_t0;
  verify_plan(relations, plan, opt);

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
  void* d_out = nullptr;
  const size_t kv_bytes = kv.size() * sizeof(float);
  const size_t out_bytes = static_cast<size_t>(R * F) * sizeof(float);
  check_acl(aclrtMalloc(&d_kv, kv_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc kv");
  check_acl(aclrtMalloc(&d_out, out_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc out");
  const int64_t h2d_t0 = now_ns();
  check_acl(aclrtMemcpy(d_kv, kv_bytes, kv.data(), kv_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "copy kv");
  check_acl(aclrtSynchronizeStream(stream), "sync kv copy");
  const int64_t h2d_kv_ns = now_ns() - h2d_t0;
  aclTensor* kv_tensor = make_tensor_2d(d_kv, KV_LEN, F, ACL_FLOAT);
  if (!kv_tensor) throw std::runtime_error("create kv tensor failed");

  std::vector<aclTensor*> out_tensors(static_cast<size_t>(R), nullptr);
  for (int64_t i = 0; i < R; ++i) {
    auto* ptr = static_cast<float*>(d_out) + i * F;
    out_tensors[static_cast<size_t>(i)] = make_tensor_2d(ptr, 1, F, ACL_FLOAT);
    if (!out_tensors[static_cast<size_t>(i)])
      throw std::runtime_error("create out tensor failed");
  }

  const int64_t dim_value = 0;
  aclIntArray* dims = aclCreateIntArray(&dim_value, 1);
  if (!dims) throw std::runtime_error("create dims failed");

  const int64_t prepare_t0 = now_ns();
  std::vector<GroupCtx> groups;
  groups.reserve(plan.groups.size());
  for (const auto& dg : plan.groups) {
    if (dg.key.kind != Kind::SparseKV)
      throw std::runtime_error("kv runner only supports KV plan");
    GroupCtx gc;
    gc.shared = dg.kv_shared;
    gc.read_rows = dg.kv_rows.size();
    gc.d_index = nullptr;
    const size_t idx_bytes = dg.kv_rows.size() * sizeof(int32_t);
    check_acl(aclrtMalloc(&gc.d_index, idx_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc idx");
    check_acl(aclrtMemcpy(gc.d_index, idx_bytes, dg.kv_rows.data(), idx_bytes,
                          ACL_MEMCPY_HOST_TO_DEVICE), "copy idx");
    gc.index_tensor = make_tensor_1d(gc.d_index, static_cast<int64_t>(dg.kv_rows.size()),
                                     ACL_INT32);
    if (!gc.index_tensor) throw std::runtime_error("create idx tensor failed");
    const size_t gather_bytes = dg.rows * static_cast<size_t>(F) * sizeof(float);
    check_acl(aclrtMalloc(&gc.d_gathered, gather_bytes, ACL_MEM_MALLOC_HUGE_FIRST),
              "malloc gathered");
    gc.gathered_tensor = make_tensor_2d(gc.d_gathered, static_cast<int64_t>(dg.read_rows),
                                        F, ACL_FLOAT);
    if (!gc.gathered_tensor) throw std::runtime_error("create gathered tensor failed");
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
      const size_t member_rows_bytes = max_len * static_cast<size_t>(F) * sizeof(float);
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
          mc.rows_tensor = make_tensor_2d(rows_ptr, static_cast<int64_t>(m.length),
                                          F, ACL_FLOAT);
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
  const int64_t prepare_ns = now_ns() - prepare_t0;

  WorkspaceArena ws;
  auto execute_once = [&]() {
    for (auto& g : groups) {
      launch_index_select(kv_tensor, 0, g.index_tensor, g.gathered_tensor, stream, ws);
      for (auto& m : g.members) {
        aclTensor* src = g.gathered_tensor;
        if (m.shared && !m.direct_from_shared) {
          launch_index_select(g.gathered_tensor, 0, m.inv_tensor, m.rows_tensor,
                              stream, ws);
          src = m.rows_tensor;
        }
        launch_reduce(src, dims, is_max, stream, m.out_tensor, ws);
      }
    }
  };

  execute_once();
  check_acl(aclrtSynchronizeStream(stream), "warmup sync");

  std::vector<float> host_out(static_cast<size_t>(R * F));
  int64_t launch_ns = 0, sync_ns = 0, d2h_ns = 0, e2e_ns = 0;
  for (int it = 0; it < args.iters; ++it) {
    const int64_t t0 = now_ns();
    execute_once();
    const int64_t t1 = now_ns();
    check_acl(aclrtSynchronizeStream(stream), "timed sync");
    const int64_t t2 = now_ns();
    check_acl(aclrtMemcpy(host_out.data(), out_bytes, d_out, out_bytes,
                          ACL_MEMCPY_DEVICE_TO_HOST), "copy out");
    const int64_t t3 = now_ns();
    launch_ns += t1 - t0;
    sync_ns += t2 - t1;
    d2h_ns += t3 - t2;
    e2e_ns += t3 - t0;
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
        if (is_max) expected[static_cast<size_t>(c)] =
                        std::max(expected[static_cast<size_t>(c)], row[c]);
        else expected[static_cast<size_t>(c)] += row[c];
      }
    }
    bool ok = true;
    const float* got = host_out.data() + static_cast<size_t>(r.output_id) * F;
    for (int64_t c = 0; c < F; ++c) {
      if (!std::isfinite(got[c])) ok = false;
      max_abs_err = std::max(max_abs_err,
                             std::fabs(static_cast<double>(got[c]) - expected[static_cast<size_t>(c)]));
      checksum ^= reinterpret_cast<const unsigned char*>(&got[c])[0];
      checksum *= 1099511628211ULL;
    }
    if (max_abs_err > 0.05) ok = false;
    if (ok) ++validation_ok;
  }
  const bool valid = validation_ok == validation_total && max_abs_err <= 0.05;

  size_t read_rows = 0, output_rows = 0;
  for (const auto& g : groups) {
    read_rows += g.read_rows;
    for (const auto& m : g.members) {
      const auto& rel = relations[static_cast<size_t>(m.out_id)];
      output_rows += rel.indices.size();
    }
  }
  const char* strategy_name = args.strategy.c_str();
  std::ostringstream json;
  json.precision(10);
  json << "{\"scenario\":\"kv_device\""
       << ",\"pattern\":\"" << args.pattern << "\""
       << ",\"strategy\":\"" << strategy_name << "\""
       << ",\"kv_strategy_reason\":\"" << plan.stats.kv_strategy_reason << "\""
       << ",\"op\":\"" << args.op << "\""
       << ",\"workers\":" << args.workers
       << ",\"relations\":" << R
       << ",\"groups\":" << plan.groups.size()
       << ",\"shared_groups\":" << plan.stats.kv_shared_groups
       << ",\"tiled_groups\":" << plan.stats.kv_tiled_groups
       << ",\"direct_groups\":" << plan.stats.kv_direct_groups
       << ",\"read_rows\":" << read_rows
       << ",\"output_rows\":" << output_rows
       << ",\"plan_ms\":" << plan_ns / 1e6
       << ",\"h2d_kv_ms\":" << h2d_kv_ns / 1e6
       << ",\"prepare_ms\":" << prepare_ns / 1e6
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

  for (auto& g : groups) {
    if (g.index_tensor) aclDestroyTensor(g.index_tensor);
    if (g.gathered_tensor) aclDestroyTensor(g.gathered_tensor);
    for (auto* t : g.tensors) aclDestroyTensor(t);
    if (g.d_index) aclrtFree(g.d_index);
    if (g.d_gathered) aclrtFree(g.d_gathered);
    for (void* p : g.buffers) aclrtFree(p);
  }
  for (auto* t : out_tensors) aclDestroyTensor(t);
  aclDestroyTensor(kv_tensor);
  aclDestroyIntArray(dims);
  ws.release();
  aclrtFree(d_kv);
  aclrtFree(d_out);
  aclrtDestroyStream(stream);
  aclrtResetDevice(0);
  aclFinalize();
  return valid ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "ERROR: " << e.what() << '\n';
  return 1;
}
