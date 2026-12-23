#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_matmul.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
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

float raw_to_float(uint16_t bits, bool bf16) {
  if (bf16) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  }
  __fp16 h;
  std::memcpy(&h, &bits, sizeof(h));
  return static_cast<float>(h);
}

u64 fnv1a_u16(const std::vector<uint16_t>& v) {
  u64 acc = 1469598103934665603ULL;
  for (uint16_t x : v) {
    acc ^= static_cast<u64>(x);
    acc *= 1099511628211ULL;
  }
  return acc % CHECKSUM_MOD;
}

struct Relation {
  i64 relation_id = 0;
  std::vector<int32_t> topk_indices;
  std::vector<int32_t> kv_offsets;
};

struct Shape {
  i64 n_tokens = 0;
  i64 n_blocks = 0;
  u64 checksum = 0;
};

struct Tile {
  int32_t core = 0;
  int32_t start = 0;
  int32_t length = 0;
};

struct TilingInfo {
  std::vector<Tile> tiles;
  i64 imbalance = 0;
  u64 checksum = 0;
};

struct MemAllocPlan {
  i64 workspace_bytes = 0;
  u64 checksum = 0;
};

class HostPipeline {
 public:
  virtual ~HostPipeline() = default;
  virtual Shape InferShape(const Relation& relation) = 0;
  virtual TilingInfo Tiling(const Relation& relation, const Shape& shape) = 0;
  virtual MemAllocPlan MemPlan(const Relation& relation, const TilingInfo& tiling) = 0;
  virtual void Launch(const Relation& relation, const MemAllocPlan& plan) = 0;
};

struct BuildConfig {
  int block_shift = 6;
  int n_cores = 8;
  int tile_capacity_tokens = 1;
  bool serialize_acl = false;
  bool use_bf16 = false;
  bool pooled = false;
};

struct QwenModelData {
  int64_t Q = 0;
  int64_t T = 0;
  int64_t K = 0;
  int64_t N = 0;
  bool ragged = false;
  int64_t total_tokens = 0;
  int64_t max_size = 0;
  std::vector<int64_t> sizes;
  std::vector<int64_t> offsets;
  std::vector<uint16_t> input;  // [total_tokens, K]
  std::vector<uint16_t> weight; // [K, N]
  std::vector<uint16_t> ref;    // [total_tokens, N]
};

QwenModelData load_qwen_data(const std::string& dir, int64_t Q, int64_t T, int64_t K, int64_t N,
                             const std::string& sizes_file = "") {
  QwenModelData d;
  d.Q = Q;
  d.T = T;
  d.K = K;
  d.N = N;
  d.sizes.assign(static_cast<size_t>(Q), T);
  if (!sizes_file.empty()) {
    d.ragged = true;
    std::ifstream sf(sizes_file);
    if (!sf) throw std::runtime_error("cannot open sizes file " + sizes_file);
    std::vector<int64_t> sizes;
    int64_t v = 0;
    while (sf >> v) sizes.push_back(v);
    if (static_cast<int64_t>(sizes.size()) != Q) {
      throw std::runtime_error("sizes count mismatch: have " + std::to_string(sizes.size()) +
                               " expected " + std::to_string(Q));
    }
    d.sizes = sizes;
  }
  d.offsets.resize(static_cast<size_t>(Q));
  int64_t acc = 0;
  for (int64_t i = 0; i < Q; ++i) {
    d.offsets[i] = acc;
    acc += d.sizes[i];
    d.max_size = std::max(d.max_size, d.sizes[i]);
  }
  d.total_tokens = acc;
  auto read = [](const std::string& path, size_t n_elems) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint16_t> v(n_elems);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n_elems * sizeof(uint16_t)));
    if (!f || static_cast<size_t>(f.gcount()) != n_elems * sizeof(uint16_t)) {
      throw std::runtime_error("short read " + path);
    }
    return v;
  };
  d.input = read(dir + "/input.bin", static_cast<size_t>(d.total_tokens * K));
  d.weight = read(dir + "/weight.bin", static_cast<size_t>(K * N));
  d.ref = read(dir + "/ref.bin", static_cast<size_t>(d.total_tokens * N));
  return d;
}

class QwenMatmulPipeline : public HostPipeline {
 public:
  QwenMatmulPipeline(const QwenModelData& data, const BuildConfig& cfg = {}) : data_(data), cfg_(cfg) {
    main_thread_id_ = std::this_thread::get_id();
    if (aclrtMalloc(&d_weight_, data_.weight.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != 0) {
      throw std::runtime_error("aclrtMalloc(weight) failed");
    }
    if (aclrtMemcpy(d_weight_, data_.weight.size() * sizeof(uint16_t), data_.weight.data(),
                    data_.weight.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE) != 0) {
      throw std::runtime_error("aclrtMemcpy(weight) failed");
    }
    int64_t wshape[2] = {data_.K, data_.N};
    int64_t wstride[2] = {data_.N, 1};
    dtype_ = cfg_.use_bf16 ? ACL_BF16 : ACL_FLOAT16;
    t_weight_ = aclCreateTensor(wshape, 2, dtype_, wstride, 0, ACL_FORMAT_ND, wshape, 2, d_weight_);
    if (!t_weight_) throw std::runtime_error("aclCreateTensor(weight) failed");
    if (cfg_.pooled) preplan_all();
  }

  ~QwenMatmulPipeline() override { Shutdown(); }

  Shape InferShape(const Relation& r) override {
    Shape s;
    s.n_tokens = static_cast<i64>(r.topk_indices.size());
    i64 prev = -1;
    u64 acc = 0;
    for (int32_t idx : r.topk_indices) {
      i64 blk = static_cast<i64>(idx) >> cfg_.block_shift;
      if (blk != prev) {
        ++s.n_blocks;
        prev = blk;
      }
      acc = (acc * 1315423911ULL + static_cast<u64>(static_cast<uint32_t>(idx))) % CHECKSUM_MOD;
    }
    s.checksum = acc ^ (static_cast<u64>(s.n_blocks) << 20);
    return s;
  }

  TilingInfo Tiling(const Relation& r, const Shape& shape) override {
    TilingInfo info;
    int cap = std::max(1, cfg_.tile_capacity_tokens);
    for (int64_t start = 0; start < shape.n_tokens; start += cap) {
      Tile t;
      t.start = static_cast<int32_t>(start);
      t.length = static_cast<int32_t>(std::min<int64_t>(cap, shape.n_tokens - start));
      t.core = static_cast<int32_t>((start / cap) % std::max(1, cfg_.n_cores));
      info.tiles.push_back(t);
    }
    u64 acc = 0;
    for (const Tile& t : info.tiles) {
      acc = (acc * 1000003ULL + static_cast<u64>(t.core) * 131ULL +
             static_cast<u64>(t.start) * 17ULL + static_cast<u64>(t.length)) %
            CHECKSUM_MOD;
    }
    info.checksum = acc ^ static_cast<u64>(shape.n_blocks);
    (void)r;
    return info;
  }

  MemAllocPlan MemPlan(const Relation& r, const TilingInfo& tiling) override {
    (void)get_stream();
    const int64_t M = data_.sizes[static_cast<size_t>(r.relation_id - 1)];
    const int64_t row_tokens = data_.offsets[static_cast<size_t>(r.relation_id - 1)];
    if (cfg_.pooled) {
      Context* ctx = nullptr;
      {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = contexts_.find(r.relation_id);
        if (it == contexts_.end()) throw std::runtime_error("pooled context not found");
        ctx = it->second.get();
      }
      const size_t row = static_cast<size_t>(row_tokens) * static_cast<size_t>(data_.K);
      if (aclrtMemcpy(ctx->d_in, ctx->in_bytes, data_.input.data() + row, ctx->in_bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE) != 0)
        throw std::runtime_error("aclrtMemcpy(input) failed");
      int ret = aclnnMatmulGetWorkspaceSize(ctx->t_in, t_weight_, ctx->t_out, 0, &ctx->ws_size, &ctx->exec);
      if (ret != 0) throw std::runtime_error("aclnnMatmulGetWorkspaceSize failed ret=" + std::to_string(ret));
      if (ctx->ws_size > ctx->ws_capacity) {
        throw std::runtime_error("pooled workspace too small: need " + std::to_string(ctx->ws_size) +
                                 " have " + std::to_string(ctx->ws_capacity));
      }
      MemAllocPlan plan;
      plan.workspace_bytes = static_cast<i64>(ctx->ws_size);
      plan.checksum = tiling.checksum;
      return plan;
    }
    auto ctx = std::make_unique<Context>();
    ctx->relation_id = r.relation_id;
    ctx->t = M;
    ctx->in_elems = static_cast<size_t>(M * data_.K);
    ctx->out_elems = static_cast<size_t>(M * data_.N);
    ctx->in_bytes = ctx->in_elems * sizeof(uint16_t);
    ctx->out_bytes = ctx->out_elems * sizeof(uint16_t);
    const size_t row = static_cast<size_t>(row_tokens) * static_cast<size_t>(data_.K);

    std::unique_lock<std::mutex> acl_lock(acl_mu_, std::defer_lock);
    if (cfg_.serialize_acl) acl_lock.lock();
    try {
      if (aclrtMalloc(&ctx->d_in, ctx->in_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0)
        throw std::runtime_error("aclrtMalloc(input) failed");
      if (aclrtMalloc(&ctx->d_out, ctx->out_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0)
        throw std::runtime_error("aclrtMalloc(output) failed");
      if (aclrtMemcpy(ctx->d_in, ctx->in_bytes, data_.input.data() + row, ctx->in_bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE) != 0)
        throw std::runtime_error("aclrtMemcpy(input) failed");

      int64_t ishape[2] = {M, data_.K};
      int64_t istride[2] = {data_.K, 1};
      int64_t oshape[2] = {M, data_.N};
      int64_t ostride[2] = {data_.N, 1};
      ctx->t_in = aclCreateTensor(ishape, 2, dtype_, istride, 0, ACL_FORMAT_ND, ishape, 2, ctx->d_in);
      ctx->t_out = aclCreateTensor(oshape, 2, dtype_, ostride, 0, ACL_FORMAT_ND, oshape, 2, ctx->d_out);
      if (!ctx->t_in || !ctx->t_out) throw std::runtime_error("aclCreateTensor failed");

      int ret = aclnnMatmulGetWorkspaceSize(ctx->t_in, t_weight_, ctx->t_out, 0, &ctx->ws_size, &ctx->exec);
      if (ret != 0) throw std::runtime_error("aclnnMatmulGetWorkspaceSize failed ret=" + std::to_string(ret));
      if (ctx->ws_size > 0) {
        if (aclrtMalloc(&ctx->d_ws, ctx->ws_size, ACL_MEM_MALLOC_HUGE_FIRST) != 0)
          throw std::runtime_error("aclrtMalloc(workspace) failed");
      }
    } catch (...) {
      cleanup(*ctx);
      throw;
    }

    MemAllocPlan plan;
    plan.workspace_bytes = static_cast<i64>(ctx->ws_size);
    plan.checksum = tiling.checksum;
    std::lock_guard<std::mutex> lock(mu_);
    contexts_.emplace(ctx->relation_id, std::move(ctx));
    return plan;
  }

  void Launch(const Relation& r, const MemAllocPlan& plan) override {
    (void)plan;
    Context* ctx = nullptr;
    {
      std::lock_guard<std::mutex> lock(mu_);
      auto it = contexts_.find(r.relation_id);
      if (it == contexts_.end()) throw std::runtime_error("context not found");
      ctx = it->second.get();
    }
    ctx->stream = get_stream();
    std::unique_lock<std::mutex> acl_lock(acl_mu_, std::defer_lock);
    if (cfg_.serialize_acl) acl_lock.lock();
    int ret = aclnnMatmul(ctx->ws_size > 0 ? ctx->d_ws : nullptr, ctx->ws_size, ctx->exec, ctx->stream);
    if (ret != 0) throw std::runtime_error("aclnnMatmul failed ret=" + std::to_string(ret));
    ctx->launched = true;
  }

  struct SyncResult {
    i64 sync_ns = 0;
  };

  SyncResult SynchronizeAll() {
    SyncResult res;
    i64 t0 = now_ns();
    {
      std::lock_guard<std::mutex> lock(mu_);
      std::vector<aclrtStream> streams;
      for (auto& kv : streams_) {
        if (kv.second) streams.push_back(kv.second);
      }
      for (aclrtStream s : streams) {
        if (aclrtSynchronizeStream(s) != 0) throw std::runtime_error("aclrtSynchronizeStream failed");
      }
    }
    if (aclrtSynchronizeDevice() != 0) throw std::runtime_error("aclrtSynchronizeDevice failed");
    res.sync_ns = now_ns() - t0;
    return res;
  }

  struct Validation {
    int total = 0;
    int ok = 0;
    int failed = 0;
    double max_abs_err = 0.0;
    u64 checksum = 0;
    std::string error;
  };

  Validation ValidateAndRelease(double tol, const std::string& out_bin = "") {
    Validation v;
    std::ofstream out_file;
    if (!out_bin.empty()) {
      out_file.open(out_bin, std::ios::binary | std::ios::trunc);
      if (!out_file) throw std::runtime_error("cannot open out-bin " + out_bin);
    }
    struct Item {
      i64 rid;
      Context* ctx;
    };
    std::vector<Item> items;
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto& kv : contexts_) items.push_back(Item{kv.first, kv.second.get()});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.rid < b.rid; });
    u64 chain = 0;
    for (auto& it : items) {
      Context& ctx = *it.ctx;
      v.total++;
      if (!ctx.launched) {
        v.failed++;
        v.error = "relation not launched";
      } else {
        std::vector<uint16_t> h_out(ctx.out_elems);
        aclError e = aclrtMemcpy(h_out.data(), ctx.out_bytes, ctx.d_out, ctx.out_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        if (e == 0 && out_file) {
          out_file.write(reinterpret_cast<const char*>(h_out.data()), static_cast<std::streamsize>(ctx.out_bytes));
        }
        if (e != 0) {
          v.failed++;
          v.error = "aclrtMemcpy(output) failed";
        } else {
          const size_t ref_row = static_cast<size_t>(data_.offsets[static_cast<size_t>(ctx.relation_id - 1)]) *
                                 static_cast<size_t>(data_.N);
          bool ok = true;
          double max_err = 0.0;
          for (size_t i = 0; i < h_out.size(); ++i) {
            float got = raw_to_float(h_out[i], cfg_.use_bf16);
            float exp = raw_to_float(data_.ref[ref_row + i], cfg_.use_bf16);
            double err = std::fabs(static_cast<double>(got) - static_cast<double>(exp));
            if (err > max_err) max_err = err;
            if (!(err <= tol) && ok) {
              ok = false;
              if (v.error.empty()) {
                std::ostringstream os;
                os << "mismatch rel=" << ctx.relation_id << " i=" << i << " got=" << got << " exp=" << exp;
                v.error = os.str();
              }
            }
          }
          if (max_err > v.max_abs_err) v.max_abs_err = max_err;
          if (ok) v.ok++; else v.failed++;
          chain = (chain * 1000003ULL + fnv1a_u16(h_out)) % CHECKSUM_MOD;
        }
      }
      cleanup(ctx);
    }
    v.checksum = chain;
    {
      std::lock_guard<std::mutex> lock(mu_);
      contexts_.clear();
    }
    return v;
  }

  void Shutdown() {
    std::vector<aclrtStream> streams;
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto& kv : contexts_) cleanup(*kv.second);
      contexts_.clear();
      for (auto& kv : streams_) {
        if (kv.second) streams.push_back(kv.second);
      }
      streams_.clear();
      for (aclrtStream s : prepared_streams_) {
        if (s) streams.push_back(s);
      }
      prepared_streams_.clear();
    }
    for (aclrtStream s : streams) aclrtDestroyStream(s);
    if (t_weight_) {
      aclDestroyTensor(t_weight_);
      t_weight_ = nullptr;
    }
    if (d_weight_) {
      aclrtFree(d_weight_);
      d_weight_ = nullptr;
    }
  }

  void PrepareStreams(int n) {
    std::lock_guard<std::mutex> lock(mu_);
    for (int i = 0; i < n; ++i) {
      aclrtStream s = nullptr;
      if (aclrtCreateStream(&s) != 0) throw std::runtime_error("aclrtCreateStream failed");
      prepared_streams_.push_back(s);
    }
  }

 private:
  struct Context {
    i64 relation_id = 0;
    int64_t t = 0;
    size_t in_elems = 0, out_elems = 0, in_bytes = 0, out_bytes = 0;
    void* d_in = nullptr;
    void* d_out = nullptr;
    void* d_ws = nullptr;
    uint64_t ws_size = 0;
    uint64_t ws_capacity = 0;
    aclTensor* t_in = nullptr;
    aclTensor* t_out = nullptr;
    aclOpExecutor* exec = nullptr;
    aclrtStream stream = nullptr;
    bool launched = false;
  };

  void cleanup(Context& ctx) {
    if (ctx.t_in) { aclDestroyTensor(ctx.t_in); ctx.t_in = nullptr; }
    if (ctx.t_out) { aclDestroyTensor(ctx.t_out); ctx.t_out = nullptr; }
    if (ctx.d_ws) { aclrtFree(ctx.d_ws); ctx.d_ws = nullptr; }
    if (ctx.d_in) { aclrtFree(ctx.d_in); ctx.d_in = nullptr; }
    if (ctx.d_out) { aclrtFree(ctx.d_out); ctx.d_out = nullptr; }
    ctx.exec = nullptr;
  }

  void preplan_all() {
    uint64_t template_ws = 0;
    for (i64 rid = 1; rid <= data_.Q; ++rid) {
      auto ctx = std::make_unique<Context>();
      const int64_t M = data_.sizes[static_cast<size_t>(rid - 1)];
      ctx->relation_id = rid;
      ctx->t = M;
      ctx->in_elems = static_cast<size_t>(M * data_.K);
      ctx->out_elems = static_cast<size_t>(M * data_.N);
      ctx->in_bytes = ctx->in_elems * sizeof(uint16_t);
      ctx->out_bytes = ctx->out_elems * sizeof(uint16_t);
      const size_t row = static_cast<size_t>(data_.offsets[static_cast<size_t>(rid - 1)]) *
                         static_cast<size_t>(data_.K);
      try {
        if (aclrtMalloc(&ctx->d_in, ctx->in_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0)
          throw std::runtime_error("aclrtMalloc(input) failed");
        if (aclrtMalloc(&ctx->d_out, ctx->out_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != 0)
          throw std::runtime_error("aclrtMalloc(output) failed");
        if (aclrtMemcpy(ctx->d_in, ctx->in_bytes, data_.input.data() + row, ctx->in_bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE) != 0)
          throw std::runtime_error("aclrtMemcpy(input) failed");
        int64_t ishape[2] = {M, data_.K};
        int64_t istride[2] = {data_.K, 1};
        int64_t oshape[2] = {M, data_.N};
        int64_t ostride[2] = {data_.N, 1};
        ctx->t_in = aclCreateTensor(ishape, 2, dtype_, istride, 0, ACL_FORMAT_ND, ishape, 2, ctx->d_in);
        ctx->t_out = aclCreateTensor(oshape, 2, dtype_, ostride, 0, ACL_FORMAT_ND, oshape, 2, ctx->d_out);
        if (!ctx->t_in || !ctx->t_out) throw std::runtime_error("aclCreateTensor failed");
        if (rid == 1) {
          uint64_t ws = 0;
          aclOpExecutor* tmpl = nullptr;
          int ret = aclnnMatmulGetWorkspaceSize(ctx->t_in, t_weight_, ctx->t_out, 0, &ws, &tmpl);
          if (ret != 0) throw std::runtime_error("template aclnnMatmulGetWorkspaceSize failed ret=" + std::to_string(ret));
          template_ws = ws;
          if (tmpl) aclDestroyAclOpExecutor(tmpl);
        }
        if (template_ws > 0) {
          if (aclrtMalloc(&ctx->d_ws, template_ws, ACL_MEM_MALLOC_HUGE_FIRST) != 0)
            throw std::runtime_error("aclrtMalloc(workspace) failed");
          ctx->ws_capacity = template_ws;
        }
      } catch (...) {
        cleanup(*ctx);
        throw;
      }
      std::lock_guard<std::mutex> lock(mu_);
      contexts_.emplace(rid, std::move(ctx));
    }
  }

  aclrtStream get_stream() {
    static thread_local bool device_initialized = false;
    if (!device_initialized) {
      if (std::this_thread::get_id() != main_thread_id_) {
        if (aclrtSetDevice(0) != 0) throw std::runtime_error("aclrtSetDevice failed");
      }
      device_initialized = true;
    }
    const auto tid = std::this_thread::get_id();
    std::lock_guard<std::mutex> lock(mu_);
    auto it = streams_.find(tid);
    if (it != streams_.end()) return it->second;
    if (!prepared_streams_.empty()) {
      aclrtStream s = prepared_streams_.back();
      prepared_streams_.pop_back();
      streams_.emplace(tid, s);
      return s;
    }
    aclrtStream s = nullptr;
    if (aclrtCreateStream(&s) != 0) throw std::runtime_error("aclrtCreateStream failed");
    streams_.emplace(tid, s);
    return s;
  }

  const QwenModelData& data_;
  BuildConfig cfg_;
  std::thread::id main_thread_id_;
  std::mutex mu_;
  std::mutex acl_mu_;
  std::unordered_map<i64, std::unique_ptr<Context>> contexts_;
  std::unordered_map<std::thread::id, aclrtStream> streams_;
  std::vector<aclrtStream> prepared_streams_;
  void* d_weight_ = nullptr;
  aclTensor* t_weight_ = nullptr;
  aclDataType dtype_ = ACL_FLOAT16;
};

struct HostEvent {
  i64 relation_id = 0;
  int stage = 0;
  i64 start_ns = 0;
  i64 end_ns = 0;
};
struct LaunchRecord {
  i64 relation_id = 0;
  i64 launch_ns = 0;
};
struct ExecutionResult {
  i64 run_start_ns = 0;
  i64 run_end_ns = 0;
  std::vector<HostEvent> events;
  std::vector<LaunchRecord> launches;
};

class ThreadPool {
 public:
  explicit ThreadPool(int n) : n_(std::max(1, n)) {
    for (int i = 0; i < n_; ++i) threads_.emplace_back([this] { loop(); });
    std::unique_lock<std::mutex> lock(mu_);
    ready_cv_.wait(lock, [&] { return ready_ == n_; });
  }
  ~ThreadPool() { shutdown(); }
  void submit(std::function<void()> fn) {
    { std::lock_guard<std::mutex> l(mu_); q_.push_back(std::move(fn)); ++submitted_; }
    cv_.notify_one();
  }
  void wait_all() {
    std::unique_lock<std::mutex> l(mu_);
    done_cv_.wait(l, [&] { return completed_ >= submitted_; });
  }
  void shutdown() {
    { std::lock_guard<std::mutex> l(mu_); if (stop_) return; stop_ = true; }
    cv_.notify_all();
    for (auto& t : threads_) if (t.joinable()) t.join();
  }

 private:
  void loop() {
    { std::lock_guard<std::mutex> l(mu_); ++ready_; }
    ready_cv_.notify_all();
    for (;;) {
      std::function<void()> fn;
      {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return stop_ || !q_.empty(); });
        if (stop_ && q_.empty()) return;
        fn = std::move(q_.front()); q_.pop_front();
      }
      fn();
      { std::lock_guard<std::mutex> l(mu_); ++completed_; }
      done_cv_.notify_all();
    }
  }
  int n_;
  std::vector<std::thread> threads_;
  std::deque<std::function<void()>> q_;
  std::mutex mu_;
  std::condition_variable cv_, done_cv_, ready_cv_;
  u64 submitted_ = 0, completed_ = 0;
  int ready_ = 0;
  bool stop_ = false;
};

MemAllocPlan chain(HostPipeline& p, const Relation& r, std::vector<HostEvent>& events,
                   std::vector<LaunchRecord>& launches) {
  i64 t0 = now_ns();
  Shape s = p.InferShape(r);
  i64 t1 = now_ns();
  events.push_back(HostEvent{r.relation_id, 0, t0, t1});
  t0 = now_ns();
  TilingInfo ti = p.Tiling(r, s);
  t1 = now_ns();
  events.push_back(HostEvent{r.relation_id, 1, t0, t1});
  t0 = now_ns();
  MemAllocPlan plan = p.MemPlan(r, ti);
  t1 = now_ns();
  events.push_back(HostEvent{r.relation_id, 2, t0, t1});
  p.Launch(r, plan);
  launches.push_back(LaunchRecord{r.relation_id, now_ns()});
  return plan;
}

ExecutionResult run_serial(const std::vector<Relation>& rels, HostPipeline& p) {
  ExecutionResult out;
  out.events.reserve(rels.size() * 3);
  out.launches.reserve(rels.size());
  out.run_start_ns = now_ns();
  for (const auto& r : rels) chain(p, r, out.events, out.launches);
  out.run_end_ns = now_ns();
  return out;
}

ExecutionResult run_parallel(const std::vector<Relation>& rels, HostPipeline& p, int workers, int chunk) {
  ExecutionResult out;
  out.events.reserve(rels.size() * 3);
  out.launches.reserve(rels.size());
  struct ChunkOut { std::vector<HostEvent> events; std::vector<LaunchRecord> launches; };
  std::vector<std::pair<size_t, size_t>> chunks;
  size_t step = static_cast<size_t>(std::max(1, chunk));
  for (size_t b = 0; b < rels.size(); b += step) chunks.emplace_back(b, std::min(rels.size(), b + step));
  std::vector<ChunkOut> results(chunks.size());
  ThreadPool pool(workers);
  out.run_start_ns = now_ns();
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    size_t b = chunks[ci].first, e = chunks[ci].second;
    pool.submit([&, ci, b, e] {
      ChunkOut local;
      local.events.reserve((e - b) * 3);
      local.launches.reserve(e - b);
      for (size_t i = b; i < e; ++i) chain(p, rels[i], local.events, local.launches);
      results[ci] = std::move(local);
    });
  }
  pool.wait_all();
  out.run_end_ns = now_ns();
  pool.shutdown();
  for (auto& r : results) {
    out.events.insert(out.events.end(), r.events.begin(), r.events.end());
    out.launches.insert(out.launches.end(), r.launches.begin(), r.launches.end());
  }
  return out;
}

std::vector<Relation> make_relations(int Q, int T, const std::vector<int64_t>* sizes = nullptr) {
  std::vector<Relation> rels;
  rels.reserve(Q);
  int32_t base = 0;
  for (int q = 0; q < Q; ++q) {
    Relation r;
    r.relation_id = q + 1;
    int64_t m = sizes ? (*sizes)[static_cast<size_t>(q)] : T;
    r.topk_indices.reserve(static_cast<size_t>(m));
    r.kv_offsets.reserve(static_cast<size_t>(m));
    for (int64_t t = 0; t < m; ++t) {
      int32_t idx = base + static_cast<int32_t>(t);
      r.topk_indices.push_back(idx);
      r.kv_offsets.push_back(idx);
    }
    base += static_cast<int32_t>(m);
    rels.push_back(std::move(r));
  }
  return rels;
}

struct PaddedResult {
  double host_ms = 0.0;
  double e2e_ms = 0.0;
};

PaddedResult run_padded_once(const QwenModelData& data, void* d_weight, bool use_bf16) {
  const int64_t max_m = data.max_size;
  const int64_t padded_rows = data.Q * max_m;
  const size_t in_elems = static_cast<size_t>(padded_rows * data.K);
  const size_t out_elems = static_cast<size_t>(padded_rows * data.N);
  std::vector<uint16_t> pad_input(in_elems, 0);
  for (int64_t q = 0; q < data.Q; ++q) {
    size_t src = static_cast<size_t>(data.offsets[static_cast<size_t>(q)]) * static_cast<size_t>(data.K);
    size_t dst = static_cast<size_t>(q * max_m) * static_cast<size_t>(data.K);
    std::memcpy(pad_input.data() + dst, data.input.data() + src,
                static_cast<size_t>(data.sizes[static_cast<size_t>(q)] * data.K) * sizeof(uint16_t));
  }
  i64 t0 = now_ns();
  aclrtStream stream = nullptr;
  if (aclrtCreateStream(&stream) != 0) throw std::runtime_error("padded aclrtCreateStream failed");
  void* d_in = nullptr;
  void* d_out = nullptr;
  void* d_ws = nullptr;
  uint64_t ws = 0;
  aclOpExecutor* exec = nullptr;
  aclDataType dt = use_bf16 ? ACL_BF16 : ACL_FLOAT16;
  int64_t ishape[2] = {padded_rows, data.K};
  int64_t istride[2] = {data.K, 1};
  int64_t wshape[2] = {data.K, data.N};
  int64_t wstride[2] = {data.N, 1};
  int64_t oshape[2] = {padded_rows, data.N};
  int64_t ostride[2] = {data.N, 1};
  aclTensor* t_in = nullptr;
  aclTensor* t_w = nullptr;
  aclTensor* t_out = nullptr;
  try {
    if (aclrtMalloc(&d_in, in_elems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != 0)
      throw std::runtime_error("padded malloc input");
    if (aclrtMalloc(&d_out, out_elems * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != 0)
      throw std::runtime_error("padded malloc output");
    if (aclrtMemcpy(d_in, in_elems * sizeof(uint16_t), pad_input.data(),
                    in_elems * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE) != 0)
      throw std::runtime_error("padded memcpy input");
    t_in = aclCreateTensor(ishape, 2, dt, istride, 0, ACL_FORMAT_ND, ishape, 2, d_in);
    t_w = aclCreateTensor(wshape, 2, dt, wstride, 0, ACL_FORMAT_ND, wshape, 2, d_weight);
    t_out = aclCreateTensor(oshape, 2, dt, ostride, 0, ACL_FORMAT_ND, oshape, 2, d_out);
    if (!t_in || !t_w || !t_out) throw std::runtime_error("padded create tensor");
    int ret = aclnnMatmulGetWorkspaceSize(t_in, t_w, t_out, 0, &ws, &exec);
    if (ret != 0) throw std::runtime_error("padded GetWorkspaceSize ret=" + std::to_string(ret));
    if (ws > 0 && aclrtMalloc(&d_ws, ws, ACL_MEM_MALLOC_HUGE_FIRST) != 0)
      throw std::runtime_error("padded malloc ws");
    i64 t_host = now_ns();
    ret = aclnnMatmul(d_ws, ws, exec, stream);
    if (ret != 0) throw std::runtime_error("padded aclnnMatmul ret=" + std::to_string(ret));
    if (aclrtSynchronizeStream(stream) != 0) throw std::runtime_error("padded sync");
    i64 t_end = now_ns();
    if (t_in) aclDestroyTensor(t_in);
    if (t_w) aclDestroyTensor(t_w);
    if (t_out) aclDestroyTensor(t_out);
    if (d_ws) aclrtFree(d_ws);
    if (d_in) aclrtFree(d_in);
    if (d_out) aclrtFree(d_out);
    aclrtDestroyStream(stream);
    return PaddedResult{static_cast<double>(t_host - t0) / 1e6,
                        static_cast<double>(t_end - t0) / 1e6};
  } catch (...) {
    if (t_in) aclDestroyTensor(t_in);
    if (t_w) aclDestroyTensor(t_w);
    if (t_out) aclDestroyTensor(t_out);
    if (d_ws) aclrtFree(d_ws);
    if (d_in) aclrtFree(d_in);
    if (d_out) aclrtFree(d_out);
    aclrtDestroyStream(stream);
    throw;
  }
}

struct Args {
  std::string mode = "serial";
  int workers = 2;
  int relations = 64;
  int tokens = 4;
  int kdim = 1536;
  int ndim = 8960;
  int chunk = 1;
  int repeat = 3;
  double tol = 5e-2;
  bool precreate_streams = false;
  bool use_bf16 = false;
  bool pooled = false;
  std::string workload_dir = "/mnt/workspace/models/qwen_relation_workload";
  std::string json_out;
  std::string out_bin;
  std::string sizes_file;
};

bool parse_args(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc) { std::cerr << "missing value for " << name << "\n"; std::exit(2); }
      return argv[++i];
    };
    if (k == "--mode") a.mode = need("--mode");
    else if (k == "--workers") a.workers = std::atoi(need("--workers"));
    else if (k == "--relations") a.relations = std::atoi(need("--relations"));
    else if (k == "--tokens") a.tokens = std::atoi(need("--tokens"));
    else if (k == "--kdim") a.kdim = std::atoi(need("--kdim"));
    else if (k == "--ndim") a.ndim = std::atoi(need("--ndim"));
    else if (k == "--chunk") a.chunk = std::atoi(need("--chunk"));
    else if (k == "--repeat") a.repeat = std::atoi(need("--repeat"));
    else if (k == "--tol") a.tol = std::atof(need("--tol"));
    else if (k == "--precreate-streams") a.precreate_streams = true;
    else if (k == "--bf16") a.use_bf16 = true;
    else if (k == "--pooled") a.pooled = true;
    else if (k == "--workload-dir") a.workload_dir = need("--workload-dir");
    else if (k == "--json-out") a.json_out = need("--json-out");
    else if (k == "--out-bin") a.out_bin = need("--out-bin");
    else if (k == "--sizes-file") a.sizes_file = need("--sizes-file");
    else if (k == "-h" || k == "--help") {
      std::cout << "usage: kge_qwen_runner --mode serial|relation --workers N --relations Q --tokens T "
                   "--kdim K --ndim N --workload-dir DIR [--repeat R] [--json-out FILE]\n";
      return false;
    } else { std::cerr << "unknown arg: " << k << "\n"; return false; }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  if (!parse_args(argc, argv, a)) return 2;
  if (aclInit(nullptr) != 0) { std::cerr << "aclInit failed\n"; return 1; }
  if (aclrtSetDevice(0) != 0) { std::cerr << "aclrtSetDevice failed\n"; aclFinalize(); return 1; }

  QwenModelData data;
  try {
    data = load_qwen_data(a.workload_dir, a.relations, a.tokens, a.kdim, a.ndim, a.sizes_file);
  } catch (const std::exception& e) {
    std::cerr << "load workload failed: " << e.what() << "\n";
    aclFinalize();
    return 1;
  }
  const std::vector<int64_t>* sizes_ptr = data.ragged ? &data.sizes : nullptr;

  if (a.mode == "padded") {
    void* d_weight = nullptr;
    if (aclrtMalloc(&d_weight, data.weight.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != 0 ||
        aclrtMemcpy(d_weight, data.weight.size() * sizeof(uint16_t), data.weight.data(),
                    data.weight.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE) != 0) {
      std::cerr << "padded weight init failed\n";
      aclFinalize();
      return 1;
    }
    try {
      (void)run_padded_once(data, d_weight, a.use_bf16);
    } catch (const std::exception& e) {
      std::cerr << "padded warmup failed: " << e.what() << "\n";
      aclrtFree(d_weight);
      aclFinalize();
      return 1;
    }
    std::ostringstream json;
    json << "[\n";
    for (int rep = 0; rep < a.repeat; ++rep) {
      auto r = run_padded_once(data, d_weight, a.use_bf16);
      const int64_t padded_rows = data.Q * data.max_size;
      double useful = static_cast<double>(data.total_tokens);
      double waste = static_cast<double>(padded_rows) / useful;
      double tp = useful / (r.e2e_ms * 1e-3);
      if (rep) json << ",\n";
      json << "  {\n";
      json << "    \"repeat\": " << rep << ",\n";
      json << "    \"mode\": \"padded\",\n";
      json << "    \"workers\": 0,\n";
      json << "    \"Q\": " << data.Q << ",\n";
      json << "    \"ragged\": " << (data.ragged ? "true" : "false") << ",\n";
      json << "    \"useful_tokens\": " << data.total_tokens << ",\n";
      json << "    \"total_computed_tokens\": " << padded_rows << ",\n";
      json << "    \"padding_waste\": " << waste << ",\n";
      json << "    \"host_span_ms\": " << r.host_ms << ",\n";
      json << "    \"e2e_ms\": " << r.e2e_ms << ",\n";
      json << "    \"throughput_useful_tok_s\": " << tp << "\n";
      json << "  }";
      std::cout << "RUN rep=" << rep << " mode=padded Q=" << data.Q
                << " useful_tokens=" << data.total_tokens
                << " padded_rows=" << padded_rows
                << " padding_waste=" << waste
                << " host_ms=" << r.host_ms << " e2e_ms=" << r.e2e_ms
                << " useful_tok_s=" << tp << "\n";
      std::cout.flush();
    }
    json << "\n]\n";
    if (!a.json_out.empty()) {
      std::ofstream f(a.json_out);
      f << json.str();
    }
    aclrtFree(d_weight);
    aclFinalize();
    std::fflush(nullptr);
    std::_Exit(0);
  }

  std::vector<Relation> rels = make_relations(a.relations, a.tokens, sizes_ptr);

  // Warmup: init ACLNN matmul and per-worker paths outside measured repeats.
  try {
    BuildConfig wcfg;
    wcfg.use_bf16 = a.use_bf16;
    QwenMatmulPipeline wp(data, wcfg);
    auto wrels = make_relations(1, a.tokens, sizes_ptr);
    auto wexec = run_serial(wrels, wp);
    (void)wexec;
    wp.SynchronizeAll();
    auto wval = wp.ValidateAndRelease(a.tol);
    wp.Shutdown();
    if (wval.failed != 0) { std::cerr << "warmup failed: " << wval.error << "\n"; aclFinalize(); return 1; }
    if (a.mode == "relation" && a.workers >= 2 && a.relations >= 2) {
      QwenMatmulPipeline pw(data, wcfg);
      if (a.precreate_streams) pw.PrepareStreams(a.workers);
      auto prels = make_relations(2, a.tokens, sizes_ptr);
      auto pexec = run_parallel(prels, pw, a.workers, 1);
      (void)pexec;
      pw.SynchronizeAll();
      auto pval = pw.ValidateAndRelease(a.tol);
      pw.Shutdown();
      if (pval.failed != 0) { std::cerr << "parallel warmup failed: " << pval.error << "\n"; aclFinalize(); return 1; }
    }
  } catch (const std::exception& e) {
    std::cerr << "warmup exception: " << e.what() << "\n";
    aclFinalize();
    return 1;
  }

  std::ostringstream json;
  json << "[\n";
  int failed_runs = 0;
  for (int rep = 0; rep < a.repeat; ++rep) {
    try {
      BuildConfig cfg;
      cfg.use_bf16 = a.use_bf16;
      cfg.pooled = a.pooled;
      QwenMatmulPipeline pipeline(data, cfg);
      ExecutionResult exec;
      if (a.mode == "serial") {
        exec = run_serial(rels, pipeline);
      } else {
        if (a.precreate_streams) pipeline.PrepareStreams(a.workers);
        exec = run_parallel(rels, pipeline, a.workers, a.chunk);
      }
      i64 host_end_ns = exec.run_end_ns;
      auto sync = pipeline.SynchronizeAll();
      i64 e2e_end_ns = now_ns();
      auto val = pipeline.ValidateAndRelease(a.tol, a.out_bin);
      pipeline.Shutdown();
      if (val.failed != 0) failed_runs++;
      double host_ms = static_cast<double>(host_end_ns - exec.run_start_ns) / 1e6;
      double e2e_ms = static_cast<double>(e2e_end_ns - exec.run_start_ns) / 1e6;
      double sync_ms = static_cast<double>(sync.sync_ns) / 1e6;
      double last_launch_ms = 0.0;
      if (!exec.launches.empty()) {
        i64 lmax = exec.launches.front().launch_ns;
        for (auto& lr : exec.launches) lmax = std::max(lmax, lr.launch_ns);
        last_launch_ms = static_cast<double>(lmax - exec.run_start_ns) / 1e6;
      }
      double stage_sum_ms[3] = {0.0, 0.0, 0.0};
      for (const auto& ev : exec.events) {
        if (ev.stage >= 0 && ev.stage < 3) {
          stage_sum_ms[ev.stage] += static_cast<double>(ev.end_ns - ev.start_ns) / 1e6;
        }
      }
      if (rep) json << ",\n";
      json << "  {\n";
      json << "    \"repeat\": " << rep << ",\n";
      json << "    \"mode\": \"" << a.mode << "\",\n";
      json << "    \"workers\": " << a.workers << ",\n";
      json << "    \"Q\": " << a.relations << ",\n";
      json << "    \"T\": " << a.tokens << ",\n";
      json << "    \"K\": " << a.kdim << ",\n";
      json << "    \"N\": " << a.ndim << ",\n";
      json << "    \"pooled\": " << (a.pooled ? "true" : "false") << ",\n";
      json << "    \"ragged\": " << (data.ragged ? "true" : "false") << ",\n";
      json << "    \"useful_tokens\": " << data.total_tokens << ",\n";
      json << "    \"total_computed_tokens\": " << data.total_tokens << ",\n";
      json << "    \"padding_waste\": 1.0,\n";
      json << "    \"throughput_useful_tok_s\": "
           << (static_cast<double>(data.total_tokens) / (e2e_ms * 1e-3)) << ",\n";
      json << "    \"host_span_ms\": " << host_ms << ",\n";
      json << "    \"e2e_ms\": " << e2e_ms << ",\n";
      json << "    \"sync_ms\": " << sync_ms << ",\n";
      json << "    \"last_launch_ms\": " << last_launch_ms << ",\n";
      json << "    \"stage0_infer_sum_ms\": " << stage_sum_ms[0] << ",\n";
      json << "    \"stage1_tiling_sum_ms\": " << stage_sum_ms[1] << ",\n";
      json << "    \"stage2_memplan_sum_ms\": " << stage_sum_ms[2] << ",\n";
      json << "    \"host_events\": " << exec.events.size() << ",\n";
      json << "    \"launches\": " << exec.launches.size() << ",\n";
      json << "    \"validation_total\": " << val.total << ",\n";
      json << "    \"validation_ok\": " << val.ok << ",\n";
      json << "    \"validation_failed\": " << val.failed << ",\n";
      json << "    \"max_abs_err\": " << val.max_abs_err << ",\n";
      json << "    \"checksum\": \"" << val.checksum << "\",\n";
      json << "    \"error\": \"" << val.error << "\"\n";
      json << "  }";
      std::cout << "RUN rep=" << rep << " mode=" << a.mode << " pooled=" << (a.pooled ? 1 : 0)
                << " Q=" << a.relations
                << " T=" << a.tokens << " W=" << a.workers
                << " host_ms=" << host_ms << " e2e_ms=" << e2e_ms
                << " last_launch_ms=" << last_launch_ms
                << " events=" << exec.events.size() << " launches=" << exec.launches.size()
                << " ok=" << val.ok << "/" << val.total
                << " max_abs_err=" << val.max_abs_err << " checksum=" << val.checksum
                << " err=\"" << val.error << "\"\n";
      std::cout.flush();
    } catch (const std::exception& e) {
      std::cerr << "execution failed: " << e.what() << "\n";
      failed_runs++;
      aclFinalize();
      return 1;
    }
  }
  json << "\n]\n";
  if (!a.json_out.empty()) {
    std::ofstream f(a.json_out);
    f << json.str();
  }
  aclFinalize();
  std::fflush(nullptr);
  std::_Exit(failed_runs ? 1 : 0);
}
