#include "kge_cann_backend.hpp"

#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_heaviside.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace kge {
namespace {

constexpr u64 CHECKSUM_MOD = (u64(1) << 61) - 1;

float relation_input_value(int32_t idx) {
  int m = idx % 3;
  if (m < 0) m += 3;
  if (m == 0) return 0.0f;
  if (m == 1) return 1.0f;
  return -1.0f;
}

float expected_heaviside(float x, float values) {
  if (x < 0.0f) return 0.0f;
  if (x > 0.0f) return 1.0f;
  return values;
}

u64 hash_float_bits(const std::vector<float>& v) {
  u64 acc = 1469598103934665603ULL;
  for (float x : v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    acc ^= static_cast<u64>(bits);
    acc *= 1099511628211ULL;
  }
  return acc % CHECKSUM_MOD;
}

std::string acl_error_text(const char* what, int err) {
  std::ostringstream os;
  os << what << " failed, ret=" << err;
  return os.str();
}

void check_acl(int err, const char* what) {
  if (err != 0) {
    throw std::runtime_error(acl_error_text(what, err));
  }
}

}  // namespace

struct CannHostPipeline::Impl {
  struct Context {
    Relation relation;
    int64_t n = 0;
    size_t bytes = 0;
    void* d_in = nullptr;
    void* d_val = nullptr;
    void* d_out = nullptr;
    void* d_ws = nullptr;
    uint64_t ws_size = 0;
    aclTensor* t_in = nullptr;
    aclTensor* t_val = nullptr;
    aclTensor* t_out = nullptr;
    aclOpExecutor* exec = nullptr;
    aclrtStream stream = nullptr;
    std::vector<float> expected;
    bool launched = false;
    bool cleaned = false;
  };

  explicit Impl(const BuildConfig& c) : cfg(c), main_thread_id(std::this_thread::get_id()) {}

  BuildConfig cfg;
  std::thread::id main_thread_id;
  std::mutex mu;
  std::mutex acl_mu;
  std::unordered_map<i64, std::unique_ptr<Context>> contexts;
  std::unordered_map<std::thread::id, aclrtStream> streams;
  std::vector<aclrtStream> prepared_streams;
  std::string last_error;

  void set_error(const std::string& e) {
    std::lock_guard<std::mutex> lock(mu);
    last_error = e;
  }

  aclrtStream get_stream() {
    static thread_local bool device_initialized = false;
    if (!device_initialized) {
      if (std::this_thread::get_id() != main_thread_id) {
        aclError e = aclrtSetDevice(0);
        if (e != 0) {
          throw std::runtime_error(acl_error_text("aclrtSetDevice", e));
        }
      }
      device_initialized = true;
    }
    const auto tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lock(mu);
    auto it = streams.find(tid);
    if (it != streams.end()) {
      return it->second;
    }
    if (!prepared_streams.empty()) {
      aclrtStream s = prepared_streams.back();
      prepared_streams.pop_back();
      streams.emplace(tid, s);
      return s;
    }
    aclrtStream s = nullptr;
    aclError e = aclrtCreateStream(&s);
    if (e != 0) {
      throw std::runtime_error(acl_error_text("aclrtCreateStream", e));
    }
    streams.emplace(tid, s);
    return s;
  }

  void cleanup_context(Context& ctx) {
    if (ctx.cleaned) return;
    ctx.cleaned = true;
    if (ctx.t_in) {
      aclDestroyTensor(ctx.t_in);
      ctx.t_in = nullptr;
    }
    if (ctx.t_val) {
      aclDestroyTensor(ctx.t_val);
      ctx.t_val = nullptr;
    }
    if (ctx.t_out) {
      aclDestroyTensor(ctx.t_out);
      ctx.t_out = nullptr;
    }
    if (ctx.d_ws) {
      aclrtFree(ctx.d_ws);
      ctx.d_ws = nullptr;
    }
    if (ctx.d_in) {
      aclrtFree(ctx.d_in);
      ctx.d_in = nullptr;
    }
    if (ctx.d_val) {
      aclrtFree(ctx.d_val);
      ctx.d_val = nullptr;
    }
    if (ctx.d_out) {
      aclrtFree(ctx.d_out);
      ctx.d_out = nullptr;
    }
    // Note: ACLNN owns/frees the executor after aclnnHeaviside in this CANN
    // version; calling aclDestroyAclOpExecutor again double-frees.
    ctx.exec = nullptr;
  }
};

CannHostPipeline::CannHostPipeline(const BuildConfig& cfg)
    : impl_(std::make_unique<Impl>(cfg)) {}

void CannHostPipeline::PrepareStreams(int n) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  for (int i = 0; i < n; ++i) {
    aclrtStream s = nullptr;
    aclError e = aclrtCreateStream(&s);
    if (e != 0) {
      throw std::runtime_error(acl_error_text("aclrtCreateStream(prepare)", e));
    }
    impl_->prepared_streams.push_back(s);
  }
}

CannHostPipeline::~CannHostPipeline() {
  try {
    Shutdown();
  } catch (...) {
  }
}

Shape CannHostPipeline::InferShape(const Relation& relation) {
  Shape shape;
  shape.n_tokens = static_cast<i64>(relation.topk_indices.size());
  if (shape.n_tokens == 0) {
    throw std::runtime_error("relation has empty topk_indices");
  }
  i64 prev = -1;
  i64 n_blocks = 0;
  u64 acc = 0;
  for (int32_t idx : relation.topk_indices) {
    i64 blk = static_cast<i64>(idx) >> impl_->cfg.block_shift;
    if (blk != prev) {
      ++n_blocks;
      prev = blk;
    }
    acc = (acc * 1315423911ULL + static_cast<u64>(static_cast<uint32_t>(idx))) % CHECKSUM_MOD;
  }
  shape.n_blocks = n_blocks;
  shape.checksum = acc ^ (static_cast<u64>(n_blocks) << 20);
  return shape;
}

TilingInfo CannHostPipeline::Tiling(const Relation& relation, const Shape& shape) {
  TilingInfo info;
  const int cap = std::max(1, impl_->cfg.tile_capacity_tokens);
  const int64_t n = shape.n_tokens;
  for (int64_t start = 0; start < n; start += cap) {
    Tile t;
    t.start = static_cast<int32_t>(start);
    t.length = static_cast<int32_t>(std::min<int64_t>(cap, n - start));
    t.core = static_cast<int32_t>((start / cap) % std::max(1, impl_->cfg.n_cores));
    info.tiles.push_back(t);
  }
  u64 acc = 0;
  for (const Tile& t : info.tiles) {
    acc = (acc * 1000003ULL + static_cast<u64>(t.core) * 131ULL +
           static_cast<u64>(t.start) * 17ULL + static_cast<u64>(t.length)) %
          CHECKSUM_MOD;
  }
  info.imbalance = 0;
  info.checksum = acc ^ static_cast<u64>(shape.n_blocks);
  (void)relation;
  return info;
}

MemAllocPlan CannHostPipeline::MemPlan(const Relation& relation, const TilingInfo& tiling) {
  (void)impl_->get_stream();
  auto ctx = std::make_unique<Impl::Context>();
  ctx->relation = relation;
  ctx->n = static_cast<int64_t>(relation.topk_indices.size());
  if (ctx->n <= 0) {
    throw std::runtime_error("relation has empty topk_indices");
  }
  ctx->bytes = static_cast<size_t>(ctx->n) * sizeof(float);
  const float values_scalar = 0.5f;
  std::vector<float> h_in(static_cast<size_t>(ctx->n));
  std::vector<float> h_val(static_cast<size_t>(ctx->n), values_scalar);
  ctx->expected.resize(static_cast<size_t>(ctx->n));
  for (size_t i = 0; i < h_in.size(); ++i) {
    h_in[i] = relation_input_value(relation.topk_indices[i]);
    ctx->expected[i] = expected_heaviside(h_in[i], values_scalar);
  }

  std::unique_lock<std::mutex> acl_lock(impl_->acl_mu, std::defer_lock);
  if (impl_->cfg.serialize_acl) acl_lock.lock();
  try {
    check_acl(aclrtMalloc(&ctx->d_in, ctx->bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(input)");
    check_acl(aclrtMalloc(&ctx->d_val, ctx->bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(values)");
    check_acl(aclrtMalloc(&ctx->d_out, ctx->bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(output)");
    check_acl(aclrtMemcpy(ctx->d_in, ctx->bytes, h_in.data(), ctx->bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(input)");
    check_acl(aclrtMemcpy(ctx->d_val, ctx->bytes, h_val.data(), ctx->bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(values)");

    int64_t shape[1] = {static_cast<int64_t>(ctx->n)};
    int64_t stride[1] = {1};
    ctx->t_in = aclCreateTensor(shape, 1, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 1, ctx->d_in);
    ctx->t_val = aclCreateTensor(shape, 1, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 1, ctx->d_val);
    ctx->t_out = aclCreateTensor(shape, 1, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 1, ctx->d_out);
    if (!ctx->t_in || !ctx->t_val || !ctx->t_out) {
      throw std::runtime_error("aclCreateTensor failed");
    }

    int ret = aclnnHeavisideGetWorkspaceSize(ctx->t_in, ctx->t_val, ctx->t_out,
                                             &ctx->ws_size, &ctx->exec);
    if (ret != 0) {
      throw std::runtime_error(acl_error_text("aclnnHeavisideGetWorkspaceSize", ret));
    }
    if (ctx->ws_size > 0) {
      check_acl(aclrtMalloc(&ctx->d_ws, ctx->ws_size, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(workspace)");
    }
  } catch (...) {
    impl_->cleanup_context(*ctx);
    throw;
  }

  MemAllocPlan plan;
  plan.workspace_bytes = static_cast<i64>(ctx->ws_size);
  plan.checksum = tiling.checksum;
  const i64 rid = relation.relation_id;
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->contexts.count(rid)) {
    throw std::runtime_error("duplicate relation_id in MemPlan");
  }
  impl_->contexts.emplace(rid, std::move(ctx));
  return plan;
}

void CannHostPipeline::Launch(const Relation& relation, const MemAllocPlan& plan) {
  (void)plan;
  Impl::Context* ctx = nullptr;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->contexts.find(relation.relation_id);
    if (it == impl_->contexts.end()) {
      throw std::runtime_error("relation context not found in Launch");
    }
    ctx = it->second.get();
  }
  if (ctx->launched) {
    throw std::runtime_error("relation launched twice");
  }
  ctx->stream = impl_->get_stream();
  std::unique_lock<std::mutex> acl_lock(impl_->acl_mu, std::defer_lock);
  if (impl_->cfg.serialize_acl) acl_lock.lock();
  int ret = aclnnHeaviside(ctx->ws_size > 0 ? ctx->d_ws : nullptr,
                          ctx->ws_size, ctx->exec, ctx->stream);
  if (ret != 0) {
    throw std::runtime_error(acl_error_text("aclnnHeaviside", ret));
  }
  ctx->launched = true;
}

ValidationSummary CannHostPipeline::SynchronizeAndValidate(bool release_resources) {
  ValidationSummary summary;
  try {
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      std::vector<aclrtStream> all;
      all.reserve(impl_->streams.size());
      for (const auto& kv : impl_->streams) {
        if (kv.second) all.push_back(kv.second);
      }
      for (aclrtStream s : all) {
        aclError e = aclrtSynchronizeStream(s);
        if (e != 0) {
          throw std::runtime_error(acl_error_text("aclrtSynchronizeStream", e));
        }
      }
      aclError de = aclrtSynchronizeDevice();
      if (de != 0) {
        throw std::runtime_error(acl_error_text("aclrtSynchronizeDevice", de));
      }
    }

    struct Item {
      i64 rid;
      Impl::Context* ctx;
    };
    std::vector<Item> items;
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      items.reserve(impl_->contexts.size());
      for (const auto& kv : impl_->contexts) {
        items.push_back(Item{kv.first, kv.second.get()});
      }
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.rid < b.rid; });
    u64 chain_checksum = 0;
    for (const Item& item : items) {
      Impl::Context& ctx = *item.ctx;
      summary.total++;
      if (!ctx.launched) {
        summary.failed++;
        if (summary.error.empty()) summary.error = "relation was not launched";
      } else {
        std::vector<float> h_out(static_cast<size_t>(ctx.n));
        aclError e = aclrtMemcpy(h_out.data(), ctx.bytes, ctx.d_out, ctx.bytes,
                                 ACL_MEMCPY_DEVICE_TO_HOST);
        if (e != 0) {
          summary.failed++;
          if (summary.error.empty()) summary.error = acl_error_text("aclrtMemcpy(output)", e);
        } else {
          bool ok = true;
          for (size_t i = 0; i < h_out.size(); ++i) {
            if (std::fabs(h_out[i] - ctx.expected[i]) > 1e-5f) {
              ok = false;
              break;
            }
          }
          if (ok) {
            summary.ok++;
          } else {
            summary.failed++;
            if (summary.error.empty()) {
              std::ostringstream os;
              os << "output mismatch in relation " << item.rid;
              for (size_t i = 0; i < h_out.size(); ++i) {
                if (std::fabs(h_out[i] - ctx.expected[i]) > 1e-5f) {
                  os << " idx=" << i << " got=" << h_out[i]
                     << " expected=" << ctx.expected[i];
                  break;
                }
              }
              summary.error = os.str();
            }
          }
          const u64 rel_hash = hash_float_bits(h_out);
          chain_checksum = (chain_checksum * 1000003ULL + rel_hash) % CHECKSUM_MOD;
        }
      }
      if (release_resources) {
        impl_->cleanup_context(ctx);
      }
    }
    summary.checksum = chain_checksum;
    if (release_resources) {
      std::lock_guard<std::mutex> lock(impl_->mu);
      impl_->contexts.clear();
    }
  } catch (const std::exception& e) {
    summary.error = e.what();
    summary.failed++;
    impl_->set_error(e.what());
  }
  return summary;
}

void CannHostPipeline::Shutdown() {
  std::vector<aclrtStream> streams;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    for (auto& kv : impl_->contexts) {
      impl_->cleanup_context(*kv.second);
    }
    impl_->contexts.clear();
    for (const auto& kv : impl_->streams) {
      if (kv.second) streams.push_back(kv.second);
    }
    impl_->streams.clear();
    for (aclrtStream s : impl_->prepared_streams) {
      if (s) streams.push_back(s);
    }
    impl_->prepared_streams.clear();
  }
  for (aclrtStream s : streams) {
    aclrtDestroyStream(s);
  }
}

std::string CannHostPipeline::LastError() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->last_error;
}

}  // namespace kge
