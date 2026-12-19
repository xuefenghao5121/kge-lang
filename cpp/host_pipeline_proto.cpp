#include <algorithm>
#include <array>
#include <atomic>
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
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <pthread.h>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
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

void set_current_thread_affinity(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
}

struct KernelConfig {
  int block_shift = 6;
  int kv_stride_bytes = 384;
  int page_shift = 6;
  int n_cores = 8;
  int tile_capacity_tokens = 256;
  int align_bytes = 512;
};

struct Reducer {
  std::string op = "sum";
  bool associative = true;
  bool commutative = true;
};

struct Relation {
  i64 relation_id = 0;
  i64 query_id = 0;
  std::vector<int32_t> topk_indices;
  std::vector<int32_t> kv_offsets;
  Reducer reducer;
  double device_delay_us = 0.0;
};

struct Shape {
  i64 n_tokens = 0;
  i64 n_blocks = 0;
  i64 checksum = 0;
};

struct Tile {
  int32_t core = 0;
  int32_t start = 0;
  int32_t length = 0;
};

struct TilingInfo {
  std::vector<Tile> tiles;
  i64 imbalance = 0;
  i64 checksum = 0;
};

struct MemAllocPlan {
  i64 workspace_bytes = 0;
  i64 checksum = 0;
};

struct LaunchRecord {
  i64 relation_id = 0;
  i64 arrive_ns = 0;
  i64 delay_ns = 0;
};

struct HostEvent {
  i64 relation_id = 0;
  int stage = 0;
  i64 start_ns = 0;
  i64 end_ns = 0;
};

class HostPipeline {
 public:
  virtual ~HostPipeline() = default;
  virtual Shape InferShape(const Relation& relation) = 0;
  virtual TilingInfo Tiling(const Relation& relation, const Shape& shape) = 0;
  virtual MemAllocPlan MemPlan(const Relation& relation, const TilingInfo& tiling) = 0;
  virtual void Launch(const Relation& relation, const MemAllocPlan& plan) = 0;
};

Shape infer_shape_impl(const std::vector<int32_t>& indices, int passes, const KernelConfig& cfg) {
  i64 n_tokens = static_cast<i64>(indices.size());
  i64 n_blocks = 0;
  i64 acc = 0;
  for (int p = 0; p < passes; ++p) {
    n_blocks = 0;
    acc = 0;
    i64 prev = -1;
    for (int32_t idx : indices) {
      i64 blk = (static_cast<i64>(idx) >> cfg.block_shift);
      if (blk != prev) {
        ++n_blocks;
        prev = blk;
      }
      acc += idx;
    }
  }
  return Shape{n_tokens, n_blocks, acc ^ (n_blocks << 20)};
}

void append_capped(std::vector<std::pair<int32_t, int32_t>>& spans, int32_t start, int32_t length, int cap) {
  while (length > 0) {
    int32_t take = std::min(cap, length);
    spans.emplace_back(start, take);
    start += take;
    length -= take;
  }
}

std::vector<std::pair<int32_t, int32_t>> tile_spans(const std::vector<int32_t>& indices, int n_tokens,
                                                    const KernelConfig& cfg, bool commutative) {
  int cap = cfg.tile_capacity_tokens;
  std::vector<std::pair<int32_t, int32_t>> spans;
  if (commutative) {
    for (int start = 0; start < n_tokens; start += cap) {
      spans.emplace_back(start, std::min(cap, n_tokens - start));
    }
    return spans;
  }
  int shift = cfg.block_shift;
  int32_t start = 0;
  int32_t run = 0;
  i64 prev = -1;
  for (int k = 0; k < n_tokens; ++k) {
    i64 blk = (static_cast<i64>(indices[k]) >> shift);
    if (blk != prev) {
      append_capped(spans, start, run, cap);
      start = k;
      run = 0;
    }
    ++run;
    prev = blk;
  }
  append_capped(spans, start, run, cap);
  return spans;
}

TilingInfo tiling_impl(const Relation& relation, const Shape& shape, int passes, const KernelConfig& cfg) {
  i64 n_tokens = shape.n_tokens;
  i64 n_blocks = shape.n_blocks;
  auto spans = tile_spans(relation.topk_indices, static_cast<int>(n_tokens), cfg, relation.reducer.commutative);
  if (spans.empty()) {
    return TilingInfo{};
  }
  int shift = cfg.block_shift;
  int nc = cfg.n_cores;
  std::vector<int32_t> cores(spans.size(), 0);
  std::vector<int64_t> core_tokens(static_cast<size_t>(nc), 0);
  i64 acc = 0;
  for (int p = 0; p < passes; ++p) {
    acc = 0;
    std::fill(core_tokens.begin(), core_tokens.end(), 0);
    for (size_t i = 0; i < spans.size(); ++i) {
      int64_t start = spans[i].first;
      int64_t length = spans[i].second;
      int64_t hits = 0;
      i64 prev = -1;
      for (int64_t k = start; k < start + length; ++k) {
        i64 blk = (static_cast<i64>(relation.topk_indices[static_cast<size_t>(k)]) >> shift);
        if (blk != prev) {
          ++hits;
          prev = blk;
        }
      }
      int32_t core = static_cast<int32_t>((static_cast<i64>(i) + hits) % nc);
      cores[i] = core;
      core_tokens[static_cast<size_t>(core)] += length;
      acc += hits * 131 + core;
    }
  }
  std::vector<Tile> tiles;
  tiles.reserve(spans.size());
  for (size_t i = 0; i < spans.size(); ++i) {
    tiles.push_back(Tile{cores[i], spans[i].first, spans[i].second});
  }
  i64 max_core = *std::max_element(core_tokens.begin(), core_tokens.end());
  i64 imbalance = max_core - (n_tokens / nc);
  return TilingInfo{std::move(tiles), imbalance, acc ^ n_blocks};
}

MemAllocPlan mem_plan_impl(const std::vector<int32_t>& indices, const TilingInfo& tiling, int passes, const KernelConfig& cfg) {
  i64 align = cfg.align_bytes;
  i64 mask = (i64(1) << cfg.page_shift) - 1;
  i64 stride = cfg.kv_stride_bytes;
  i64 workspace = 0;
  i64 acc = 0;
  for (int p = 0; p < passes; ++p) {
    workspace = 0;
    acc = 0;
    for (const Tile& tile : tiling.tiles) {
      i64 seg = 0;
      for (int32_t k = tile.start; k < tile.start + tile.length; ++k) {
        seg += (static_cast<i64>(indices[static_cast<size_t>(k)]) & mask) * stride;
      }
      i64 tile_bytes = 0;
      for (int s = 0; s < 4; ++s) {
        seg = (seg + align - 1) / align * align;
        tile_bytes += seg;
        acc ^= (tile_bytes + tile.core);
        seg = (seg * 3 + 1) % 9973;
      }
      workspace += tile_bytes;
    }
  }
  return MemAllocPlan{workspace, acc};
}

template <class Fn>
auto run_task_timed(int passes, double lock_fraction, std::mutex* lock, Fn&& fn) {
  int locked = static_cast<int>(std::nearbyint(static_cast<double>(passes) * lock_fraction));
  locked = std::clamp(locked, 0, passes);
  using R = decltype(fn(1));
  R result{};
  int unlocked = passes - locked;
  if (unlocked > 0) {
    result = fn(unlocked);
  }
  if (locked > 0) {
    if (lock != nullptr) {
      std::lock_guard<std::mutex> guard(*lock);
      result = fn(locked);
    } else {
      result = fn(locked);
    }
  }
  if (unlocked == 0 && locked == 0) {
    result = fn(1);
  }
  return result;
}

class StubHostPipeline : public HostPipeline {
 public:
  StubHostPipeline(KernelConfig cfg, std::array<int, 3> passes, double lock_fraction, std::mutex* lock)
      : cfg_(cfg), passes_(passes), lock_fraction_(lock_fraction), lock_(lock) {}

  Shape InferShape(const Relation& relation) override {
    return run_task_timed(passes_[0], lock_fraction_, lock_, [&](int p) {
      return infer_shape_impl(relation.topk_indices, p, cfg_);
    });
  }

  TilingInfo Tiling(const Relation& relation, const Shape& shape) override {
    return run_task_timed(passes_[1], lock_fraction_, lock_, [&](int p) {
      return tiling_impl(relation, shape, p, cfg_);
    });
  }

  MemAllocPlan MemPlan(const Relation& relation, const TilingInfo& tiling) override {
    return run_task_timed(passes_[2], lock_fraction_, lock_, [&](int p) {
      return mem_plan_impl(relation.topk_indices, tiling, p, cfg_);
    });
  }

  void Launch(const Relation& relation, const MemAllocPlan&) override {
    i64 delay_ns = static_cast<i64>(relation.device_delay_us * 1000.0);
    t_launches.push_back(LaunchRecord{relation.relation_id, now_ns(), delay_ns});
  }

  static thread_local std::vector<LaunchRecord> t_launches;

 private:
  KernelConfig cfg_;
  std::array<int, 3> passes_;
  double lock_fraction_;
  std::mutex* lock_;
};

thread_local std::vector<LaunchRecord> StubHostPipeline::t_launches;

MemAllocPlan execute_relation_chain(HostPipeline& pipeline, const Relation& relation, std::vector<HostEvent>& events) {
  i64 t0 = now_ns();
  Shape shape = pipeline.InferShape(relation);
  i64 t1 = now_ns();
  events.push_back(HostEvent{relation.relation_id, 0, t0, t1});

  t0 = now_ns();
  TilingInfo tiling = pipeline.Tiling(relation, shape);
  t1 = now_ns();
  events.push_back(HostEvent{relation.relation_id, 1, t0, t1});

  t0 = now_ns();
  MemAllocPlan plan = pipeline.MemPlan(relation, tiling);
  t1 = now_ns();
  events.push_back(HostEvent{relation.relation_id, 2, t0, t1});

  pipeline.Launch(relation, plan);
  return plan;
}

class ThreadPool {
 public:
  ThreadPool(int n_workers, const std::vector<int>& worker_cpus)
      : worker_cpus_(worker_cpus), n_workers_(n_workers) {
    threads_.reserve(static_cast<size_t>(n_workers));
    for (int i = 0; i < n_workers; ++i) {
      threads_.emplace_back([this, i] { loop(i); });
    }
    std::unique_lock<std::mutex> lock(mutex_);
    ready_cv_.wait(lock, [&] { return ready_ >= n_workers_; });
  }

  ~ThreadPool() { shutdown(); }

  void submit(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queue_.push_back(std::move(fn));
      ++submitted_;
    }
    work_cv_.notify_one();
  }

  u64 submitted() {
    std::lock_guard<std::mutex> lock(mutex_);
    return submitted_;
  }

  void wait_until(u64 target) {
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [&] { return completed_ >= target; });
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_) {
        return;
      }
      stop_ = true;
    }
    work_cv_.notify_all();
    for (auto& thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
  }

 private:
  void loop(int idx) {
    if (!worker_cpus_.empty()) {
      set_current_thread_affinity(worker_cpus_[static_cast<size_t>(idx) % worker_cpus_.size()]);
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++ready_;
    }
    ready_cv_.notify_all();
    for (;;) {
      std::function<void()> fn;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) {
          return;
        }
        fn = std::move(queue_.front());
        queue_.pop_front();
      }
      fn();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++completed_;
      }
      done_cv_.notify_all();
    }
  }

  std::vector<int> worker_cpus_;
  int n_workers_;
  std::vector<std::thread> threads_;
  std::deque<std::function<void()>> queue_;
  std::mutex mutex_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  std::condition_variable ready_cv_;
  u64 submitted_ = 0;
  u64 completed_ = 0;
  int ready_ = 0;
  bool stop_ = false;
};

struct ChunkResult {
  std::vector<HostEvent> events;
  std::vector<LaunchRecord> launches;
  std::vector<std::pair<size_t, u64>> checksums;
  i64 worker_start_ns = 0;
  i64 worker_end_ns = 0;
};

struct ExecutionResult {
  std::vector<HostEvent> events;
  std::vector<LaunchRecord> launches;
  std::vector<u64> relation_checksums;
  i64 run_start_ns = 0;
  i64 run_end_ns = 0;
  i64 dispatch_latency_ns = 0;
};

ExecutionResult execute_serial(const std::vector<Relation>& relations, HostPipeline& pipeline, int serial_cpu) {
  set_current_thread_affinity(serial_cpu);
  StubHostPipeline::t_launches.clear();
  ExecutionResult out;
  out.events.reserve(relations.size() * 3);
  out.relation_checksums.resize(relations.size());
  out.run_start_ns = now_ns();
  for (size_t i = 0; i < relations.size(); ++i) {
    MemAllocPlan plan = execute_relation_chain(pipeline, relations[i], out.events);
    out.relation_checksums[i] = static_cast<u64>(plan.checksum);
  }
  out.run_end_ns = now_ns();
  out.launches = StubHostPipeline::t_launches;
  StubHostPipeline::t_launches.clear();
  out.dispatch_latency_ns = 0;
  return out;
}

ExecutionResult execute_parallel(const std::vector<Relation>& relations, HostPipeline& pipeline, ThreadPool& pool,
                                 int chunk_size, int parent_cpu) {
  set_current_thread_affinity(parent_cpu);
  size_t q = relations.size();
  int n_workers = 1;
  int requested_chunk = chunk_size;
  if (requested_chunk <= 0) {
    requested_chunk = 1;
  }
  std::vector<std::pair<size_t, size_t>> chunks;
  for (size_t begin = 0; begin < q; begin += static_cast<size_t>(requested_chunk)) {
    size_t end = std::min(q, begin + static_cast<size_t>(requested_chunk));
    chunks.emplace_back(begin, end);
  }
  if (chunks.empty()) {
    ExecutionResult empty;
    empty.run_start_ns = now_ns();
    empty.run_end_ns = empty.run_start_ns;
    return empty;
  }
  (void)n_workers;
  std::vector<ChunkResult> results(chunks.size());
  std::vector<i64> submit_ns(chunks.size());
  i64 run_start = now_ns();
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    submit_ns[ci] = now_ns();
    size_t begin = chunks[ci].first;
    size_t end = chunks[ci].second;
    pool.submit([&, ci, begin, end] {
      i64 worker_start = now_ns();
      StubHostPipeline::t_launches.clear();
      ChunkResult local;
      local.events.reserve((end - begin) * 3);
      local.checksums.reserve(end - begin);
      for (size_t i = begin; i < end; ++i) {
        MemAllocPlan plan = execute_relation_chain(pipeline, relations[i], local.events);
        local.checksums.emplace_back(i, static_cast<u64>(plan.checksum));
      }
      local.launches = StubHostPipeline::t_launches;
      StubHostPipeline::t_launches.clear();
      local.worker_start_ns = worker_start;
      local.worker_end_ns = now_ns();
      results[ci] = std::move(local);
    });
  }
  u64 target = pool.submitted();
  pool.wait_until(target);
  i64 run_end = now_ns();

  ExecutionResult out;
  out.run_start_ns = run_start;
  out.run_end_ns = run_end;
  out.relation_checksums.resize(relations.size(), 0);
  i64 min_dispatch = std::numeric_limits<i64>::max();
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    auto& r = results[ci];
    out.events.insert(out.events.end(), r.events.begin(), r.events.end());
    out.launches.insert(out.launches.end(), r.launches.begin(), r.launches.end());
    for (auto& item : r.checksums) {
      out.relation_checksums[item.first] = item.second;
    }
    min_dispatch = std::min(min_dispatch, r.worker_start_ns - submit_ns[ci]);
  }
  out.dispatch_latency_ns = min_dispatch;
  return out;
}

struct Metrics {
  double host_serial_us = 0.0;
  double host_parallel_us = 0.0;
  double host_drain_us = 0.0;
  double host_wall_us = 0.0;
  double host_compression = 0.0;
  double device_exec_us = 0.0;
  double e2e_us = 0.0;
  double overlap_ratio = 0.0;
  double host_bound_fraction = 0.0;
  double first_launch_us = 0.0;
  double dispatch_latency_us = 0.0;
  u64 checksum = 0;
  int n_host_events = 0;
  int n_device_events = 0;
};

u64 fold_checksum(const std::vector<u64>& relation_checksums) {
  u64 acc = 0;
  for (u64 ck : relation_checksums) {
    acc = static_cast<u64>((static_cast<unsigned __int128>(acc) * 1000003ULL + ck) % CHECKSUM_MOD);
  }
  return acc;
}

Metrics compute_metrics(const ExecutionResult& exec) {
  Metrics m;
  m.checksum = fold_checksum(exec.relation_checksums);
  m.n_host_events = static_cast<int>(exec.events.size());
  m.n_device_events = static_cast<int>(exec.launches.size());
  if (exec.events.empty()) {
    return m;
  }
  i64 first_host_start = std::numeric_limits<i64>::max();
  i64 last_ready = std::numeric_limits<i64>::min();
  i64 serial_ns = 0;
  for (const auto& e : exec.events) {
    first_host_start = std::min(first_host_start, e.start_ns);
    serial_ns += (e.end_ns - e.start_ns);
    if (e.stage == 2) {
      last_ready = std::max(last_ready, e.end_ns);
    }
  }
  i64 parallel_ns = std::max<i64>(1, last_ready - first_host_start);
  m.host_serial_us = static_cast<double>(serial_ns) / 1000.0;
  m.host_parallel_us = static_cast<double>(parallel_ns) / 1000.0;
  m.host_drain_us = static_cast<double>(exec.run_end_ns - first_host_start) / 1000.0;
  m.host_wall_us = static_cast<double>(exec.run_end_ns - exec.run_start_ns) / 1000.0;
  m.host_compression = static_cast<double>(serial_ns) / static_cast<double>(parallel_ns);
  m.dispatch_latency_us = static_cast<double>(exec.dispatch_latency_ns) / 1000.0;

  std::vector<LaunchRecord> ordered = exec.launches;
  std::sort(ordered.begin(), ordered.end(), [](const LaunchRecord& a, const LaunchRecord& b) {
    if (a.arrive_ns != b.arrive_ns) {
      return a.arrive_ns < b.arrive_ns;
    }
    return a.relation_id < b.relation_id;
  });
  i64 free_at = 0;
  i64 device_exec_ns = 0;
  i64 first_device_start = std::numeric_limits<i64>::max();
  i64 last_device_end = std::numeric_limits<i64>::min();
  for (const auto& launch : ordered) {
    i64 start = std::max(free_at, launch.arrive_ns);
    i64 end = start + launch.delay_ns;
    free_at = end;
    device_exec_ns += launch.delay_ns;
    first_device_start = std::min(first_device_start, start);
    last_device_end = std::max(last_device_end, end);
  }
  if (!ordered.empty()) {
    i64 e2e_ns = std::max<i64>(1, last_device_end - first_host_start);
    m.device_exec_us = static_cast<double>(device_exec_ns) / 1000.0;
    m.e2e_us = static_cast<double>(e2e_ns) / 1000.0;
    m.overlap_ratio = static_cast<double>(device_exec_ns) / static_cast<double>(e2e_ns);
    m.host_bound_fraction = static_cast<double>(parallel_ns) / static_cast<double>(e2e_ns);
    m.first_launch_us = static_cast<double>(first_device_start - first_host_start) / 1000.0;
  }
  return m;
}

struct Args {
  std::string mode = "serial";
  int Q = 128;
  int topk = 2048;
  int kv_len = 8192;
  int seed = 0;
  std::string profile = "medium";
  int workers = 27;
  int chunk_size = -1;
  int repeats = 1;
  int warmup = 1;
  double td_us = 0.0;
  double lock_fraction = 0.0;
  int serial_cpu = 0;
  int parent_cpu = 39;
  bool print_passes = false;
  bool selfcheck = false;
  std::string relations_file;
  bool has_expected = false;
  u64 expected_checksum = 0;
  bool has_passes = false;
  std::array<int, 3> passes{1, 1, 1};
};

std::array<double, 3> profile_targets(const std::string& profile) {
  if (profile == "small") {
    return {1279.025, 1357.785, 1067.402};
  }
  if (profile == "medium") {
    return {6380.541, 6461.042, 5460.551};
  }
  if (profile == "large") {
    return {25371.233, 26080.551, 21884.304};
  }
  std::cerr << "unknown profile: " << profile << "\n";
  std::exit(2);
}

std::vector<Relation> generate_relations(int Q, int topk, int kv_len, int seed) {
  std::mt19937_64 rng(static_cast<u64>(seed));
  std::vector<Relation> relations;
  relations.reserve(static_cast<size_t>(Q));
  std::vector<int32_t> pool(static_cast<size_t>(kv_len));
  std::iota(pool.begin(), pool.end(), 0);
  for (int i = 0; i < Q; ++i) {
    std::shuffle(pool.begin(), pool.end(), rng);
    Relation r;
    r.relation_id = i;
    r.query_id = i;
    r.topk_indices.assign(pool.begin(), pool.begin() + topk);
    std::sort(r.topk_indices.begin(), r.topk_indices.end());
    r.kv_offsets.resize(static_cast<size_t>(topk));
    for (int k = 0; k < topk; ++k) {
      r.kv_offsets[static_cast<size_t>(k)] = r.topk_indices[static_cast<size_t>(k)] * 384;
    }
    r.reducer = Reducer{};
    relations.push_back(std::move(r));
  }
  return relations;
}

bool load_relations(const std::string& path, std::vector<Relation>& relations, std::string& err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err = "cannot open relations file";
    return false;
  }
  uint32_t magic = 0;
  int32_t Q = 0, topk = 0, kv_len = 0;
  in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  in.read(reinterpret_cast<char*>(&Q), sizeof(Q));
  in.read(reinterpret_cast<char*>(&topk), sizeof(topk));
  in.read(reinterpret_cast<char*>(&kv_len), sizeof(kv_len));
  if (!in || magic != 0x5245474BU || Q <= 0 || topk <= 0 || kv_len <= 0) {
    err = "bad relations header";
    return false;
  }
  relations.clear();
  relations.reserve(static_cast<size_t>(Q));
  for (int i = 0; i < Q; ++i) {
    int32_t rid = 0, commutative = 1;
    in.read(reinterpret_cast<char*>(&rid), sizeof(rid));
    in.read(reinterpret_cast<char*>(&commutative), sizeof(commutative));
    Relation r;
    r.relation_id = rid;
    r.query_id = rid;
    r.topk_indices.resize(static_cast<size_t>(topk));
    r.kv_offsets.resize(static_cast<size_t>(topk));
    in.read(reinterpret_cast<char*>(r.topk_indices.data()), static_cast<std::streamsize>(sizeof(int32_t) * topk));
    in.read(reinterpret_cast<char*>(r.kv_offsets.data()), static_cast<std::streamsize>(sizeof(int32_t) * topk));
    if (!in) {
      err = "truncated relations file";
      return false;
    }
    r.reducer = Reducer{"sum", true, commutative != 0};
    relations.push_back(std::move(r));
  }
  return true;
}

std::vector<std::string> validate_relations(const std::vector<Relation>& relations, int topk, int kv_len) {
  std::vector<std::string> errors;
  std::unordered_map<i64, bool> seen;
  for (const auto& r : relations) {
    if (seen[r.relation_id]) {
      errors.push_back("duplicate relation_id");
    }
    seen[r.relation_id] = true;
    if (static_cast<int>(r.topk_indices.size()) != topk) {
      errors.push_back("bad topk length");
      continue;
    }
    if (static_cast<int>(r.kv_offsets.size()) != topk) {
      errors.push_back("bad kv_offsets length");
    }
    for (size_t i = 0; i < r.topk_indices.size(); ++i) {
      int32_t v = r.topk_indices[i];
      if (v < 0 || v >= kv_len) {
        errors.push_back("index out of range");
        break;
      }
      if (i > 0 && r.topk_indices[i - 1] >= v) {
        errors.push_back("indices not strictly ascending");
        break;
      }
    }
  }
  return errors;
}

std::array<int, 3> calibrate_passes(const KernelConfig& cfg, const Relation& ref, const std::array<double, 3>& targets_us,
                                    std::array<double, 3>& actual_us) {
  set_current_thread_affinity(0);
  Shape shape1 = infer_shape_impl(ref.topk_indices, 1, cfg);
  TilingInfo tiling1 = tiling_impl(ref, shape1, 1, cfg);
  const int probe_passes = 50;

  volatile i64 sink = 0;
  auto calibrate_one = [&](auto&& fn, double target_us_val) {
    sink = fn(1).checksum;
    std::vector<double> per_pass;
    per_pass.reserve(7);
    for (int trial = 0; trial < 7; ++trial) {
      i64 t0 = now_ns();
      sink = fn(probe_passes).checksum;
      i64 t1 = now_ns();
      per_pass.push_back(static_cast<double>(t1 - t0) / probe_passes);
    }
    std::sort(per_pass.begin(), per_pass.end());
    double median_per_pass = per_pass[per_pass.size() / 2];
    int passes = std::max(1, static_cast<int>(std::llround(target_us_val * 1000.0 / median_per_pass)));
    i64 t0 = now_ns();
    sink = fn(passes).checksum;
    i64 t1 = now_ns();
    double actual = static_cast<double>(t1 - t0) / 1000.0;
    return std::pair<int, double>{passes, actual};
  };

  auto infer_pair = calibrate_one([&](int p) { return infer_shape_impl(ref.topk_indices, p, cfg); }, targets_us[0]);
  auto tiling_pair = calibrate_one([&](int p) { return tiling_impl(ref, shape1, p, cfg); }, targets_us[1]);
  auto mem_pair = calibrate_one([&](int p) { return mem_plan_impl(ref.topk_indices, tiling1, p, cfg); }, targets_us[2]);
  actual_us = {infer_pair.second, tiling_pair.second, mem_pair.second};
  return {infer_pair.first, tiling_pair.first, mem_pair.first};
}

void set_relation_delay(std::vector<Relation>& relations, double td_us) {
  for (auto& r : relations) {
    r.device_delay_us = td_us;
  }
}

void print_header() {
  std::cout << "mode,Q,topk,profile,n_workers,chunk_size,lock_fraction,td_us,repeat,"
               "host_serial_us,host_parallel_us,host_drain_us,host_wall_us,host_compression,"
               "device_exec_us,e2e_us,overlap_ratio,host_bound_fraction,first_launch_us,dispatch_latency_us,"
               "checksum,n_host_events,n_device_events,passes_infer,passes_tiling,passes_mem,"
               "calib_infer_us,calib_tiling_us,calib_mem_us\n";
}

void print_row(const Args& args, int repeat, int resolved_chunk, const Metrics& m, const std::array<int, 3>& passes,
               const std::array<double, 3>& actual_us) {
  std::cout << args.mode << "," << args.Q << "," << args.topk << "," << args.profile << "," << args.workers << ","
            << resolved_chunk << "," << std::fixed << std::setprecision(4) << args.lock_fraction << ","
            << std::setprecision(3) << args.td_us << "," << repeat << "," << std::setprecision(3) << m.host_serial_us
            << "," << m.host_parallel_us << "," << m.host_drain_us << "," << m.host_wall_us << ","
            << std::setprecision(4) << m.host_compression << "," << std::setprecision(3) << m.device_exec_us << ","
            << m.e2e_us << "," << std::setprecision(5) << m.overlap_ratio << "," << m.host_bound_fraction << ","
            << std::setprecision(3) << m.first_launch_us << "," << m.dispatch_latency_us << "," << m.checksum << ","
            << m.n_host_events << "," << m.n_device_events << "," << passes[0] << "," << passes[1] << ","
            << passes[2] << "," << std::setprecision(3) << actual_us[0] << "," << actual_us[1] << "," << actual_us[2]
            << "\n";
}

int selfcheck(const Args& args) {
  std::vector<Relation> relations;
  std::string err;
  if (!args.relations_file.empty()) {
    if (!load_relations(args.relations_file, relations, err)) {
      std::cerr << "FAIL load relations: " << err << "\n";
      return 1;
    }
  } else {
    relations = generate_relations(args.Q, args.topk, args.kv_len, args.seed);
  }
  auto errors = validate_relations(relations, args.topk, args.kv_len);
  if (!errors.empty()) {
    std::cerr << "FAIL validate relations: " << errors.front() << "\n";
    return 1;
  }
  int workers = args.workers > 0 ? args.workers : 4;
  if (workers > 38) {
    workers = 4;
  }
  KernelConfig cfg;
  std::array<int, 3> passes = args.has_passes ? args.passes : std::array<int, 3>{1, 1, 1};
  StubHostPipeline pipeline(cfg, passes, 0.0, nullptr);
  set_relation_delay(relations, args.td_us);

  std::vector<Relation> rel_copy = relations;
  ExecutionResult serial = execute_serial(rel_copy, pipeline, args.serial_cpu);
  Metrics sm = compute_metrics(serial);

  std::vector<int> worker_cpus;
  for (int i = 0; i < workers; ++i) {
    worker_cpus.push_back(i);
  }
  ThreadPool pool(workers, worker_cpus);
  ExecutionResult parallel = execute_parallel(relations, pipeline, pool, args.chunk_size <= 0 ? 1 : args.chunk_size,
                                              args.parent_cpu);
  Metrics pm = compute_metrics(parallel);

  bool ok = true;
  auto check = [&](const char* name, bool cond, const std::string& detail = "") {
    std::cout << (cond ? "[PASS] " : "[FAIL] ") << name;
    if (!detail.empty()) {
      std::cout << "  " << detail;
    }
    std::cout << "\n";
    if (!cond) {
      ok = false;
    }
  };
  check("serial checksum == parallel checksum", sm.checksum == pm.checksum,
        std::to_string(sm.checksum) + " vs " + std::to_string(pm.checksum));
  if (args.has_expected) {
    check("checksum == expected", sm.checksum == args.expected_checksum,
          std::to_string(sm.checksum) + " vs " + std::to_string(args.expected_checksum));
  }
  int expected_events = static_cast<int>(relations.size()) * 3;
  check("host event count", sm.n_host_events == expected_events && pm.n_host_events == expected_events);
  check("launch event count", sm.n_device_events == static_cast<int>(relations.size()) &&
                                  pm.n_device_events == static_cast<int>(relations.size()));

  auto validate_events = [&](const ExecutionResult& exec, const std::string& tag) {
    bool valid = true;
    std::unordered_map<i64, std::array<int, 3>> counts;
    std::unordered_map<i64, std::array<i64, 6>> spans;
    for (const auto& e : exec.events) {
      if (e.end_ns < e.start_ns || e.stage < 0 || e.stage > 2) {
        valid = false;
      }
      counts[e.relation_id][static_cast<size_t>(e.stage)]++;
      spans[e.relation_id][static_cast<size_t>(e.stage) * 2] = e.start_ns;
      spans[e.relation_id][static_cast<size_t>(e.stage) * 2 + 1] = e.end_ns;
    }
    if (counts.size() != relations.size()) {
      valid = false;
    }
    for (const auto& rel : relations) {
      auto it = counts.find(rel.relation_id);
      if (it == counts.end()) {
        valid = false;
        break;
      }
      auto c = it->second;
      if (c[0] != 1 || c[1] != 1 || c[2] != 1) {
        valid = false;
        break;
      }
      auto sp = spans[rel.relation_id];
      if (!(sp[0] <= sp[1] && sp[1] <= sp[2] && sp[2] <= sp[3] && sp[3] <= sp[4] && sp[4] <= sp[5])) {
        valid = false;
        break;
      }
    }
    check((tag + " event ordering/counts").c_str(), valid);
  };
  validate_events(serial, "serial");
  validate_events(parallel, "parallel");

  std::unordered_map<i64, i64> mem_end;
  for (const auto& e : parallel.events) {
    if (e.stage == 2) {
      mem_end[e.relation_id] = e.end_ns;
    }
  }
  bool launch_ok = true;
  std::unordered_map<i64, int> launch_counts;
  for (const auto& l : parallel.launches) {
    launch_counts[l.relation_id]++;
    auto it = mem_end.find(l.relation_id);
    if (it == mem_end.end() || l.arrive_ns < it->second) {
      launch_ok = false;
    }
  }
  for (const auto& rel : relations) {
    if (launch_counts[rel.relation_id] != 1) {
      launch_ok = false;
    }
  }
  check("launch in worker after mem_plan", launch_ok);
  std::cout << "serial host_parallel_us " << std::fixed << std::setprecision(3) << sm.host_parallel_us
            << " parallel host_parallel_us " << pm.host_parallel_us << " dispatch_latency_us "
            << pm.dispatch_latency_us << "\n";
  return ok ? 0 : 1;
}

int run_bench(const Args& args) {
  std::vector<Relation> relations = generate_relations(args.Q, args.topk, args.kv_len, args.seed);
  auto errors = validate_relations(relations, args.topk, args.kv_len);
  if (!errors.empty()) {
    std::cerr << "invalid generated relations: " << errors.front() << "\n";
    return 2;
  }
  set_relation_delay(relations, args.td_us);
  KernelConfig cfg;
  std::array<double, 3> actual_us{0.0, 0.0, 0.0};
  std::array<int, 3> passes = args.passes;
  if (!args.has_passes) {
    Relation ref = relations.empty() ? generate_relations(1, args.topk, args.kv_len, args.seed).front() : relations[0];
    passes = calibrate_passes(cfg, ref, profile_targets(args.profile), actual_us);
  }
  if (args.print_passes) {
    std::cout << "passes " << passes[0] << "," << passes[1] << "," << passes[2] << "\n";
    std::cout << "calib_us " << std::fixed << std::setprecision(3) << actual_us[0] << "," << actual_us[1] << ","
              << actual_us[2] << "\n";
    return 0;
  }
  std::mutex global_lock;
  StubHostPipeline pipeline(cfg, passes, args.lock_fraction, args.lock_fraction > 0.0 ? &global_lock : nullptr);
  print_header();
  int resolved_chunk = args.chunk_size;
  if (resolved_chunk <= 0) {
    resolved_chunk = std::max(1, static_cast<int>(std::ceil(static_cast<double>(args.Q) /
                                                               (2.0 * std::max(1, args.workers)))));
  }
  if (args.mode == "serial") {
    resolved_chunk = 0;
    for (int w = 0; w < args.warmup; ++w) {
      ExecutionResult warm = execute_serial(relations, pipeline, args.serial_cpu);
      (void)warm;
    }
    for (int repeat = 0; repeat < args.repeats; ++repeat) {
      ExecutionResult exec = execute_serial(relations, pipeline, args.serial_cpu);
      Metrics m = compute_metrics(exec);
      print_row(args, repeat, resolved_chunk, m, passes, actual_us);
    }
  } else if (args.mode == "relation") {
    std::vector<int> worker_cpus;
    for (int i = 0; i < args.workers; ++i) {
      worker_cpus.push_back(i);
    }
    ThreadPool pool(args.workers, worker_cpus);
    for (int w = 0; w < args.warmup; ++w) {
      ExecutionResult warm = execute_parallel(relations, pipeline, pool, resolved_chunk, args.parent_cpu);
      (void)warm;
    }
    for (int repeat = 0; repeat < args.repeats; ++repeat) {
      ExecutionResult exec = execute_parallel(relations, pipeline, pool, resolved_chunk, args.parent_cpu);
      Metrics m = compute_metrics(exec);
      print_row(args, repeat, resolved_chunk, m, passes, actual_us);
    }
    pool.shutdown();
  } else {
    std::cerr << "unknown mode: " << args.mode << "\n";
    return 2;
  }
  return 0;
}

bool parse_args(int argc, char** argv, Args& args) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--mode") {
      args.mode = need("--mode");
    } else if (a == "--Q") {
      args.Q = std::stoi(need("--Q"));
    } else if (a == "--topk") {
      args.topk = std::stoi(need("--topk"));
    } else if (a == "--kv-len") {
      args.kv_len = std::stoi(need("--kv-len"));
    } else if (a == "--seed") {
      args.seed = std::stoi(need("--seed"));
    } else if (a == "--profile") {
      args.profile = need("--profile");
    } else if (a == "--workers") {
      args.workers = std::stoi(need("--workers"));
    } else if (a == "--chunk-size") {
      std::string v = need("--chunk-size");
      if (v == "auto") {
        args.chunk_size = -1;
      } else {
        args.chunk_size = std::stoi(v);
      }
    } else if (a == "--repeats") {
      args.repeats = std::stoi(need("--repeats"));
    } else if (a == "--warmup") {
      args.warmup = std::stoi(need("--warmup"));
    } else if (a == "--td-us") {
      args.td_us = std::stod(need("--td-us"));
    } else if (a == "--lock-fraction") {
      args.lock_fraction = std::stod(need("--lock-fraction"));
    } else if (a == "--serial-cpu") {
      args.serial_cpu = std::stoi(need("--serial-cpu"));
    } else if (a == "--parent-cpu") {
      args.parent_cpu = std::stoi(need("--parent-cpu"));
    } else if (a == "--print-passes") {
      args.print_passes = true;
    } else if (a == "--selfcheck") {
      args.selfcheck = true;
    } else if (a == "--relations-file") {
      args.relations_file = need("--relations-file");
    } else if (a == "--expected-checksum") {
      args.expected_checksum = std::stoull(need("--expected-checksum"));
      args.has_expected = true;
    } else if (a == "--passes") {
      std::string v = need("--passes");
      std::replace(v.begin(), v.end(), ',', ' ');
      std::istringstream iss(v);
      int a0 = 0, a1 = 0, a2 = 0;
      if (!(iss >> a0 >> a1 >> a2)) {
        std::cerr << "bad --passes\n";
        return false;
      }
      args.passes = {a0, a1, a2};
      args.has_passes = true;
    } else {
      std::cerr << "unknown option: " << a << "\n";
      return false;
    }
  }
  return true;
}

}

int main(int argc, char** argv) {
  Args args;
  if (!parse_args(argc, argv, args)) {
    return 2;
  }
  if (args.selfcheck) {
    return selfcheck(args);
  }
  return run_bench(args);
}
