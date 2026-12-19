#include "kge_cann_backend.hpp"

#include <acl/acl.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace kge;

i64 now_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<i64>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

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
  explicit ThreadPool(int n_workers) : n_workers_(std::max(1, n_workers)) {
    for (int i = 0; i < n_workers_; ++i) {
      threads_.emplace_back([this] { loop(); });
    }
    std::unique_lock<std::mutex> lock(mu_);
    ready_cv_.wait(lock, [&] { return ready_ == n_workers_; });
  }

  ~ThreadPool() { shutdown(); }

  void submit(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_back(std::move(fn));
      ++submitted_;
    }
    cv_.notify_one();
  }

  void wait_all() {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [&] { return completed_ >= submitted_; });
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_) return;
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) {
      if (t.joinable()) t.join();
    }
  }

 private:
  void loop() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      ++ready_;
    }
    ready_cv_.notify_all();
    for (;;) {
      std::function<void()> fn;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) return;
        fn = std::move(queue_.front());
        queue_.pop_front();
      }
      fn();
      {
        std::lock_guard<std::mutex> lock(mu_);
        ++completed_;
      }
      done_cv_.notify_all();
    }
  }

  int n_workers_;
  std::vector<std::thread> threads_;
  std::deque<std::function<void()>> queue_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::condition_variable ready_cv_;
  u64 submitted_ = 0;
  u64 completed_ = 0;
  int ready_ = 0;
  bool stop_ = false;
};

MemAllocPlan execute_relation_chain(HostPipeline& pipeline, const Relation& relation,
                                    std::vector<HostEvent>& events,
                                    std::vector<LaunchRecord>& launches) {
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
  launches.push_back(LaunchRecord{relation.relation_id, now_ns()});
  return plan;
}

ExecutionResult execute_serial(const std::vector<Relation>& relations, HostPipeline& pipeline) {
  ExecutionResult out;
  out.events.reserve(relations.size() * 3);
  out.launches.reserve(relations.size());
  out.run_start_ns = now_ns();
  for (const Relation& r : relations) {
    execute_relation_chain(pipeline, r, out.events, out.launches);
  }
  out.run_end_ns = now_ns();
  return out;
}

ExecutionResult execute_parallel(const std::vector<Relation>& relations, HostPipeline& pipeline,
                                 int workers, int chunk_size) {
  ExecutionResult out;
  out.events.reserve(relations.size() * 3);
  out.launches.reserve(relations.size());
  std::vector<std::pair<size_t, size_t>> chunks;
  const size_t step = static_cast<size_t>(std::max(1, chunk_size));
  for (size_t b = 0; b < relations.size(); b += step) {
    chunks.emplace_back(b, std::min(relations.size(), b + step));
  }
  if (chunks.empty()) {
    out.run_start_ns = now_ns();
    out.run_end_ns = out.run_start_ns;
    return out;
  }

  struct ChunkOut {
    std::vector<HostEvent> events;
    std::vector<LaunchRecord> launches;
  };
  std::vector<ChunkOut> chunk_results(chunks.size());
  ThreadPool pool(workers);
  out.run_start_ns = now_ns();
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    const size_t begin = chunks[ci].first;
    const size_t end = chunks[ci].second;
    pool.submit([&, ci, begin, end] {
      ChunkOut local;
      local.events.reserve((end - begin) * 3);
      local.launches.reserve(end - begin);
      for (size_t i = begin; i < end; ++i) {
        execute_relation_chain(pipeline, relations[i], local.events, local.launches);
      }
      chunk_results[ci] = std::move(local);
    });
  }
  pool.wait_all();
  out.run_end_ns = now_ns();
  pool.shutdown();

  for (auto& r : chunk_results) {
    out.events.insert(out.events.end(), r.events.begin(), r.events.end());
    out.launches.insert(out.launches.end(), r.launches.begin(), r.launches.end());
  }
  std::sort(out.events.begin(), out.events.end(), [](const HostEvent& a, const HostEvent& b) {
    if (a.relation_id != b.relation_id) return a.relation_id < b.relation_id;
    return a.stage < b.stage;
  });
  std::sort(out.launches.begin(), out.launches.end(), [](const LaunchRecord& a, const LaunchRecord& b) {
    return a.relation_id < b.relation_id;
  });
  return out;
}

std::vector<Relation> generate_relations(int q, int topk) {
  std::vector<Relation> relations;
  relations.reserve(static_cast<size_t>(q));
  for (int qi = 0; qi < q; ++qi) {
    Relation r;
    r.relation_id = qi + 1;
    r.query_id = qi / 2;
    r.topk_indices.reserve(static_cast<size_t>(topk));
    r.kv_offsets.reserve(static_cast<size_t>(topk));
    // Sorted unique TopK-like indices. The CANN ACLNN validation adapter maps
    // index % 3 to {0, +1, -1} as input vector for the proxy Heaviside op.
    for (int i = 0; i < topk; ++i) {
      int32_t idx = i * 4 + (qi % 4);
      r.topk_indices.push_back(idx);
      r.kv_offsets.push_back(idx * 16);
    }
    r.reducer = Reducer{"sum", true, true};
    relations.push_back(std::move(r));
  }
  return relations;
}

struct Args {
  std::string mode = "serial";
  int workers = 4;
  int relations = 8;
  int topk = 256;
  int chunk = 1;
  int repeat = 1;
  std::string json_out;
  bool serialize_acl = false;
  bool precreate_streams = false;
};

bool parse_args(int argc, char** argv, Args& args) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--mode") args.mode = need("--mode");
    else if (a == "--workers") args.workers = std::atoi(need("--workers"));
    else if (a == "--relations") args.relations = std::atoi(need("--relations"));
    else if (a == "--topk") args.topk = std::atoi(need("--topk"));
    else if (a == "--chunk") args.chunk = std::atoi(need("--chunk"));
    else if (a == "--repeat") args.repeat = std::atoi(need("--repeat"));
    else if (a == "--json-out") args.json_out = need("--json-out");
    else if (a == "--serialize-acl") args.serialize_acl = true;
    else if (a == "--precreate-streams") args.precreate_streams = true;
    else if (a == "-h" || a == "--help") {
      std::cout << "usage: kge_cann_runner --mode serial|relation --workers N "
                   "--relations Q --topk TOPK [--chunk C] [--repeat R] [--json-out FILE]\n";
      return false;
    } else {
      std::cerr << "unknown arg: " << a << "\n";
      return false;
    }
  }
  if (args.mode != "serial" && args.mode != "relation") {
    std::cerr << "invalid mode: " << args.mode << "\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!parse_args(argc, argv, args)) return 2;

  aclError e = aclInit(nullptr);
  if (e != 0) {
    std::cerr << "aclInit failed: " << e << "\n";
    return 1;
  }
  e = aclrtSetDevice(0);
  if (e != 0) {
    std::cerr << "aclrtSetDevice failed: " << e << "\n";
    aclFinalize();
    return 1;
  }

  std::vector<Relation> relations = generate_relations(args.relations, args.topk);
  // Warm up ACLNN/runtime/kernel loading once before concurrent relation workers.
  try {
    BuildConfig warm_cfg;
    CannHostPipeline warm_pipeline(warm_cfg);
    std::vector<Relation> warm_rel = generate_relations(1, args.topk);
    ExecutionResult warm_exec = execute_serial(warm_rel, warm_pipeline);
    ValidationSummary warm_val = warm_pipeline.SynchronizeAndValidate(true);
    warm_pipeline.Shutdown();
    if (warm_val.failed != 0) {
      std::cerr << "warmup validation failed: " << warm_val.error << "\n";
      aclFinalize();
      std::_Exit(1);
    }
    (void)warm_exec;
    if (args.mode == "relation" && args.workers >= 2 && args.relations >= 2) {
      // One parallel warmup initializes runtime/ACLNN per-worker concurrency
      // paths (simulator lazy initialization). Its output is not part of the
      // measured/validated repeats below.
      CannHostPipeline p_warm(warm_cfg);
      std::vector<Relation> pr = generate_relations(2, args.topk);
      (void)execute_parallel(pr, p_warm, args.workers, 1);
      (void)p_warm.SynchronizeAndValidate(true);
      p_warm.Shutdown();
    }
  } catch (const std::exception& ex) {
    std::cerr << "warmup failed: " << ex.what() << "\n";
    aclFinalize();
    std::_Exit(1);
  }
  std::ostringstream json;
  json << "[\n";
  int failed_runs = 0;
  for (int rep = 0; rep < args.repeat; ++rep) {
    BuildConfig cfg;
    cfg.serialize_acl = args.serialize_acl;
    CannHostPipeline pipeline(cfg);
    ExecutionResult exec;
    try {
      if (args.mode == "serial") {
        exec = execute_serial(relations, pipeline);
      } else {
        if (args.precreate_streams) pipeline.PrepareStreams(args.workers);
        exec = execute_parallel(relations, pipeline, args.workers, args.chunk);
      }
    } catch (const std::exception& ex) {
      std::cerr << "execution failed: " << ex.what() << "\n";
      failed_runs++;
      pipeline.Shutdown();
      aclFinalize();
      return 1;
    }
    const i64 host_span_ns = exec.run_end_ns - exec.run_start_ns;
    ValidationSummary val = pipeline.SynchronizeAndValidate(true);
    pipeline.Shutdown();
    if (val.failed != 0) failed_runs++;

    const double host_ms = static_cast<double>(host_span_ns) / 1e6;
    const double launch_span_ms =
        exec.launches.empty() ? 0.0 :
        static_cast<double>(std::max_element(exec.launches.begin(), exec.launches.end(),
            [](const LaunchRecord& a, const LaunchRecord& b) { return a.launch_ns < b.launch_ns; })->launch_ns -
                             exec.run_start_ns) / 1e6;
    if (rep) json << ",\n";
    json << "  {\n";
    json << "    \"repeat\": " << rep << ",\n";
    json << "    \"mode\": \"" << args.mode << "\",\n";
    json << "    \"workers\": " << args.workers << ",\n";
    json << "    \"Q\": " << args.relations << ",\n";
    json << "    \"N\": " << args.topk << ",\n";
    json << "    \"chunk\": " << args.chunk << ",\n";
    json << "    \"host_span_ms\": " << host_ms << ",\n";
    json << "    \"last_launch_ms\": " << launch_span_ms << ",\n";
    json << "    \"host_events\": " << exec.events.size() << ",\n";
    json << "    \"launches\": " << exec.launches.size() << ",\n";
    json << "    \"validation_total\": " << val.total << ",\n";
    json << "    \"validation_ok\": " << val.ok << ",\n";
    json << "    \"validation_failed\": " << val.failed << ",\n";
    json << "    \"checksum\": \"" << val.checksum << "\",\n";
    json << "    \"error\": \"" << val.error << "\"\n";
    json << "  }";
    std::cout << "RUN rep=" << rep << " mode=" << args.mode
              << " Q=" << args.relations << " N=" << args.topk
              << " workers=" << args.workers << " chunk=" << args.chunk
              << " host_span_ms=" << host_ms
              << " last_launch_ms=" << launch_span_ms
              << " events=" << exec.events.size()
              << " launches=" << exec.launches.size()
              << " ok=" << val.ok << "/" << val.total
              << " checksum=" << val.checksum
              << " err=\"" << val.error << "\"\n";
    std::cout.flush();
  }
  json << "\n]\n";
  if (!args.json_out.empty()) {
    std::ofstream f(args.json_out);
    f << json.str();
  }

  e = aclFinalize();
  if (e != 0) std::cerr << "aclFinalize failed: " << e << "\n";
  std::cout.flush();
  std::cerr.flush();
  std::fflush(nullptr);
  std::_Exit(failed_runs ? 1 : 0);
}
