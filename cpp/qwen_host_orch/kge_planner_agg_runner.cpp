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

struct GroupData {
  std::string name;
  int Q = 0;
  i64 K = 0;
  i64 N = 0;
  std::vector<i64> sizes;
  std::vector<i64> offsets;
  i64 total_tokens = 0;
  i64 max_size = 0;
  std::vector<uint16_t> input;   // [total_tokens, K]
  std::vector<uint16_t> weight;  // [K, N]
  std::vector<uint16_t> ref;     // [total_tokens, N]
};

struct Workload {
  std::vector<GroupData> groups;
  int total_relations = 0;
};

static std::vector<uint16_t> read_bin_u16(const std::string& path, size_t n) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<uint16_t> v(n);
  if (n > 0) {
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(uint16_t)));
    if (!f || static_cast<size_t>(f.gcount()) != n * sizeof(uint16_t)) {
      throw std::runtime_error("short read " + path);
    }
  }
  return v;
}

static GroupData load_group(const std::string& name, int Q, i64 K, i64 N, const std::string& dir) {
  GroupData gd;
  gd.name = name;
  gd.Q = Q;
  gd.K = K;
  gd.N = N;
  {
    std::ifstream sf(dir + "/sizes.txt");
    if (!sf) throw std::runtime_error("cannot open sizes.txt in " + dir);
    i64 v = 0;
    while (sf >> v) gd.sizes.push_back(v);
    if (static_cast<int>(gd.sizes.size()) != Q) {
      throw std::runtime_error("sizes count mismatch for " + name);
    }
  }
  gd.offsets.resize(static_cast<size_t>(Q));
  i64 acc = 0;
  for (int i = 0; i < Q; ++i) {
    gd.offsets[static_cast<size_t>(i)] = acc;
    acc += gd.sizes[static_cast<size_t>(i)];
    gd.max_size = std::max(gd.max_size, gd.sizes[static_cast<size_t>(i)]);
  }
  gd.total_tokens = acc;
  gd.input = read_bin_u16(dir + "/input.bin", static_cast<size_t>(gd.total_tokens * K));
  gd.weight = read_bin_u16(dir + "/weight.bin", static_cast<size_t>(K * N));
  gd.ref = read_bin_u16(dir + "/ref.bin", static_cast<size_t>(gd.total_tokens * N));
  return gd;
}

static Workload load_workload(const std::string& manifest, const std::string& workload_dir,
                              const std::string& sizes_file, int single_Q, i64 single_K, i64 single_N) {
  Workload w;
  if (!manifest.empty()) {
    std::ifstream mf(manifest);
    if (!mf) throw std::runtime_error("cannot open manifest " + manifest);
    std::string line;
    while (std::getline(mf, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream iss(line);
      std::string name, dir;
      int Q = 0;
      i64 K = 0, N = 0;
      if (!(iss >> name >> Q >> K >> N >> dir)) throw std::runtime_error("bad manifest line: " + line);
      w.groups.push_back(load_group(name, Q, K, N, dir));
    }
  } else {
    if (sizes_file.empty()) throw std::runtime_error("need --manifest or --sizes-file");
    GroupData gd;
    gd.name = "single";
    gd.Q = single_Q;
    gd.K = single_K;
    gd.N = single_N;
    {
      std::ifstream sf(sizes_file);
      if (!sf) throw std::runtime_error("cannot open sizes file");
      i64 v = 0;
      while (sf >> v) gd.sizes.push_back(v);
      if (static_cast<int>(gd.sizes.size()) != single_Q) throw std::runtime_error("sizes count mismatch");
    }
    gd.offsets.resize(static_cast<size_t>(single_Q));
    i64 acc = 0;
    for (int i = 0; i < single_Q; ++i) {
      gd.offsets[static_cast<size_t>(i)] = acc;
      acc += gd.sizes[static_cast<size_t>(i)];
      gd.max_size = std::max(gd.max_size, gd.sizes[static_cast<size_t>(i)]);
    }
    gd.total_tokens = acc;
    gd.input = read_bin_u16(workload_dir + "/input.bin", static_cast<size_t>(gd.total_tokens * single_K));
    gd.weight = read_bin_u16(workload_dir + "/weight.bin", static_cast<size_t>(single_K * single_N));
    gd.ref = read_bin_u16(workload_dir + "/ref.bin", static_cast<size_t>(gd.total_tokens * single_N));
    w.groups.push_back(std::move(gd));
  }
  for (const auto& g : w.groups) w.total_relations += g.Q;
  return w;
}

// ---------------- Relation planning layer ----------------

struct RelPlan {
  int g = 0;
  int r = 0;
  i64 M = 0;
  i64 in_row = 0;
  i64 tiles = 0;
  u64 checksum = 0;
};

struct PlanOut {
  std::vector<RelPlan> plans;
  u64 checksum = 0;
};

static RelPlan plan_one_relation(const GroupData& gd, int gidx, int r) {
  RelPlan p;
  p.g = gidx;
  p.r = r;
  p.M = gd.sizes[static_cast<size_t>(r)];
  p.in_row = gd.offsets[static_cast<size_t>(r)];
  const i64 cap = 64;  // tile capacity (tokens)
  p.tiles = (p.M + cap - 1) / cap;
  u64 acc = (static_cast<u64>(gidx) * 1315423911ULL + static_cast<u64>(r)) % CHECKSUM_MOD;
  for (i64 t = 0; t < p.M; ++t) {
    i64 tile = t / cap;
    acc = (acc * 1000003ULL + static_cast<u64>(p.in_row + t) * 17ULL +
           static_cast<u64>(tile) * 131ULL) % CHECKSUM_MOD;
  }
  p.checksum = acc ^ (static_cast<u64>(p.tiles) << 20);
  return p;
}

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
        fn = std::move(q_.front());
        q_.pop_front();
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

static PlanOut run_plan_serial(const Workload& w) {
  PlanOut out;
  out.plans.reserve(static_cast<size_t>(w.total_relations));
  for (size_t g = 0; g < w.groups.size(); ++g) {
    for (int r = 0; r < w.groups[g].Q; ++r) {
      out.plans.push_back(plan_one_relation(w.groups[g], static_cast<int>(g), r));
    }
  }
  u64 acc = 0;
  for (const auto& p : out.plans) acc = (acc * 1000003ULL + p.checksum) % CHECKSUM_MOD;
  out.checksum = acc;
  return out;
}

static PlanOut run_plan_parallel(const Workload& w, ThreadPool& pool) {
  PlanOut out;
  out.plans.resize(static_cast<size_t>(w.total_relations));
  std::vector<int> flat_g(static_cast<size_t>(w.total_relations));
  std::vector<int> flat_r(static_cast<size_t>(w.total_relations));
  int idx = 0;
  for (size_t g = 0; g < w.groups.size(); ++g) {
    for (int r = 0; r < w.groups[g].Q; ++r) {
      flat_g[static_cast<size_t>(idx)] = static_cast<int>(g);
      flat_r[static_cast<size_t>(idx)] = r;
      ++idx;
    }
  }
  for (int i = 0; i < w.total_relations; ++i) {
    pool.submit([&, i]() {
      int g = flat_g[static_cast<size_t>(i)];
      int r = flat_r[static_cast<size_t>(i)];
      out.plans[static_cast<size_t>(i)] = plan_one_relation(w.groups[static_cast<size_t>(g)], g, r);
    });
  }
  pool.wait_all();
  u64 acc = 0;
  for (const auto& p : out.plans) acc = (acc * 1000003ULL + p.checksum) % CHECKSUM_MOD;
  out.checksum = acc;
  return out;
}

// ---------------- Aggregate execution layer ----------------

struct GroupExec {
  void* d_w = nullptr;
  void* d_in = nullptr;
  void* d_out = nullptr;
  void* d_ws = nullptr;
  uint64_t ws = 0;
  uint64_t ws_capacity = 0;
  aclTensor* t_w = nullptr;
  aclTensor* t_in = nullptr;
  aclTensor* t_out = nullptr;
  aclOpExecutor* exec = nullptr;
  i64 padded_rows = 0;
  std::vector<uint16_t> padded_host;
  std::vector<uint16_t> packed_input;  // for single/regular packing copy
};

struct ModeCtx {
  bool packed = true;
  std::vector<GroupExec> execs;
  aclrtStream stream = nullptr;
};

static void check_acl(aclError e, const char* what) {
  if (e != 0) throw std::runtime_error(std::string(what) + " failed ret=" + std::to_string(e));
}

static void init_mode_ctx(const Workload& w, ModeCtx& ctx, bool packed) {
  ctx.packed = packed;
  ctx.execs.resize(w.groups.size());
  check_acl(aclrtCreateStream(&ctx.stream), "aclrtCreateStream");
  for (size_t gi = 0; gi < w.groups.size(); ++gi) {
    const GroupData& gd = w.groups[gi];
    GroupExec& ge = ctx.execs[gi];
    i64 rows = gd.total_tokens;
    if (!packed) {
      ge.padded_rows = static_cast<i64>(gd.Q) * gd.max_size;
      rows = ge.padded_rows;
      ge.padded_host.assign(static_cast<size_t>(rows * gd.K), 0);
      for (int r = 0; r < gd.Q; ++r) {
        size_t src = static_cast<size_t>(gd.offsets[static_cast<size_t>(r)] * gd.K);
        size_t dst = static_cast<size_t>(static_cast<i64>(r) * gd.max_size * gd.K);
        size_t elems = static_cast<size_t>(gd.sizes[static_cast<size_t>(r)] * gd.K);
        std::memcpy(ge.padded_host.data() + dst, gd.input.data() + src, elems * sizeof(uint16_t));
      }
    }
    check_acl(aclrtMalloc(&ge.d_w, gd.weight.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    check_acl(aclrtMemcpy(ge.d_w, gd.weight.size() * sizeof(uint16_t), gd.weight.data(),
                          gd.weight.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE), "memcpy weight");
    check_acl(aclrtMalloc(&ge.d_in, static_cast<size_t>(rows * gd.K) * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST), "malloc in");
    check_acl(aclrtMalloc(&ge.d_out, static_cast<size_t>(rows * gd.N) * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST), "malloc out");
    int64_t wshape[2] = {gd.K, gd.N};
    int64_t wstride[2] = {gd.N, 1};
    int64_t ishape[2] = {rows, gd.K};
    int64_t istride[2] = {gd.K, 1};
    int64_t oshape[2] = {rows, gd.N};
    int64_t ostride[2] = {gd.N, 1};
    ge.t_w = aclCreateTensor(wshape, 2, ACL_BF16, wstride, 0, ACL_FORMAT_ND, wshape, 2, ge.d_w);
    ge.t_in = aclCreateTensor(ishape, 2, ACL_BF16, istride, 0, ACL_FORMAT_ND, ishape, 2, ge.d_in);
    ge.t_out = aclCreateTensor(oshape, 2, ACL_BF16, ostride, 0, ACL_FORMAT_ND, oshape, 2, ge.d_out);
    if (!ge.t_w || !ge.t_in || !ge.t_out) throw std::runtime_error("aclCreateTensor failed");
  }
}

struct RunResult {
  double plan_serial_ms = 0.0;
  double plan_parallel_ms = 0.0;
  double exec_ms = 0.0;
  double e2e_ms = 0.0;
  int ok = 0;
  int total = 0;
  double max_abs_err = 0.0;
  u64 checksum = 0;
  std::string error;
};

static void run_exec_once(const Workload& w, ModeCtx& ctx) {
  for (size_t gi = 0; gi < w.groups.size(); ++gi) {
    const GroupData& gd = w.groups[gi];
    GroupExec& ge = ctx.execs[gi];
    if (ctx.packed) {
      check_acl(aclrtMemcpy(ge.d_in, gd.input.size() * sizeof(uint16_t), gd.input.data(),
                            gd.input.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE), "memcpy in");
    } else {
      check_acl(aclrtMemcpy(ge.d_in, ge.padded_host.size() * sizeof(uint16_t), ge.padded_host.data(),
                            ge.padded_host.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE), "memcpy pad in");
    }
    int ret = aclnnMatmulGetWorkspaceSize(ge.t_in, ge.t_w, ge.t_out, 0, &ge.ws, &ge.exec);
    if (ret != 0) throw std::runtime_error("aclnnMatmulGetWorkspaceSize failed ret=" + std::to_string(ret));
    if (ge.ws > ge.ws_capacity) {
      if (ge.d_ws) { aclrtFree(ge.d_ws); ge.d_ws = nullptr; }
      check_acl(aclrtMalloc(&ge.d_ws, ge.ws, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws");
      ge.ws_capacity = ge.ws;
    }
    ret = aclnnMatmul(ge.ws > 0 ? ge.d_ws : nullptr, ge.ws, ge.exec, ctx.stream);
    if (ret != 0) throw std::runtime_error("aclnnMatmul failed ret=" + std::to_string(ret));
  }
  check_acl(aclrtSynchronizeStream(ctx.stream), "sync stream");
}

static RunResult validate_once(const Workload& w, ModeCtx& ctx, double tol) {
  RunResult rr;
  u64 chain = 0;
  for (size_t gi = 0; gi < w.groups.size(); ++gi) {
    const GroupData& gd = w.groups[gi];
    GroupExec& ge = ctx.execs[gi];
    i64 rows = ctx.packed ? gd.total_tokens : ge.padded_rows;
    std::vector<uint16_t> out(static_cast<size_t>(rows * gd.N));
    check_acl(aclrtMemcpy(out.data(), out.size() * sizeof(uint16_t), ge.d_out,
                          out.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST), "memcpy out");
    for (int r = 0; r < gd.Q; ++r) {
      rr.total++;
      i64 M = gd.sizes[static_cast<size_t>(r)];
      i64 ref_row = gd.offsets[static_cast<size_t>(r)];
      i64 out_row = ctx.packed ? ref_row : static_cast<i64>(r) * gd.max_size;
      bool ok = true;
      double max_err = 0.0;
      for (i64 t = 0; t < M; ++t) {
        for (i64 n = 0; n < gd.N; ++n) {
          uint16_t got_bits = out[static_cast<size_t>((out_row + t) * gd.N + n)];
          uint16_t exp_bits = gd.ref[static_cast<size_t>((ref_row + t) * gd.N + n)];
          float got = bf16_to_float(got_bits);
          float exp = bf16_to_float(exp_bits);
          double err = std::fabs(static_cast<double>(got) - static_cast<double>(exp));
          if (err > max_err) max_err = err;
          if (err > tol && ok) {
            ok = false;
            if (rr.error.empty()) {
              std::ostringstream os;
              os << "mismatch g=" << gd.name << " r=" << r << " t=" << t << " n=" << n
                 << " got=" << got << " exp=" << exp;
              rr.error = os.str();
            }
          }
          chain = (chain * 1000003ULL + static_cast<u64>(got_bits)) % CHECKSUM_MOD;
        }
      }
      if (max_err > rr.max_abs_err) rr.max_abs_err = max_err;
      if (ok) rr.ok++;
    }
  }
  rr.checksum = chain;
  return rr;
}

static void cleanup_ctx(ModeCtx& ctx) {
  for (auto& ge : ctx.execs) {
    if (ge.t_in) aclDestroyTensor(ge.t_in);
    if (ge.t_w) aclDestroyTensor(ge.t_w);
    if (ge.t_out) aclDestroyTensor(ge.t_out);
    if (ge.d_ws) aclrtFree(ge.d_ws);
    if (ge.d_in) aclrtFree(ge.d_in);
    if (ge.d_out) aclrtFree(ge.d_out);
    if (ge.d_w) aclrtFree(ge.d_w);
  }
  if (ctx.stream) aclrtDestroyStream(ctx.stream);
}

}  // namespace

int main(int argc, char** argv) {
  std::string manifest, workload_dir, sizes_file, mode = "packed", json_out;
  int single_Q = 0, repeat = 5, plan_threads = 8;
  i64 single_K = 1536, single_N = 8960;
  double tol = 0.05;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc) { std::cerr << "missing " << name << "\n"; std::exit(2); }
      return argv[++i];
    };
    if (a == "--manifest") manifest = need("--manifest");
    else if (a == "--workload-dir") workload_dir = need("--workload-dir");
    else if (a == "--sizes-file") sizes_file = need("--sizes-file");
    else if (a == "--relations") single_Q = std::atoi(need("--relations"));
    else if (a == "--kdim") single_K = std::atoll(need("--kdim"));
    else if (a == "--ndim") single_N = std::atoll(need("--ndim"));
    else if (a == "--mode") mode = need("--mode");
    else if (a == "--repeat") repeat = std::atoi(need("--repeat"));
    else if (a == "--plan-threads") plan_threads = std::atoi(need("--plan-threads"));
    else if (a == "--tol") tol = std::atof(need("--tol"));
    else if (a == "--json-out") json_out = need("--json-out");
    else { std::cerr << "unknown arg " << a << "\n"; return 2; }
  }
  if (mode != "packed" && mode != "padded") { std::cerr << "invalid mode\n"; return 2; }

  try {
    if (aclInit(nullptr) != 0) throw std::runtime_error("aclInit");
    if (aclrtSetDevice(0) != 0) throw std::runtime_error("aclrtSetDevice");
    Workload w = load_workload(manifest, workload_dir, sizes_file, single_Q, single_K, single_N);
    ModeCtx ctx;
    init_mode_ctx(w, ctx, mode == "packed");

    ThreadPool pool(plan_threads);
    std::ostringstream json;
    json << "[\n";
    int failed = 0;
    for (int rep = 0; rep < repeat; ++rep) {
      i64 t0 = now_ns();
      PlanOut sp = run_plan_serial(w);
      i64 t1 = now_ns();
      PlanOut pp = run_plan_parallel(w, pool);
      i64 t2 = now_ns();
      if (sp.checksum != pp.checksum) throw std::runtime_error("plan checksum mismatch");
      run_exec_once(w, ctx);
      i64 t3 = now_ns();
      RunResult vr = validate_once(w, ctx, tol);
      if (vr.ok != vr.total) failed++;
      double plan_ser_ms = static_cast<double>(t1 - t0) / 1e6;
      double plan_par_ms = static_cast<double>(t2 - t1) / 1e6;
      double exec_ms = static_cast<double>(t3 - t2) / 1e6;
      double total_ms = static_cast<double>(t3 - t1) / 1e6;  // parallel plan + exec
      double e2e_with_ser_ms = static_cast<double>(t3 - t0) / 1e6;
      i64 useful_tokens = 0;
      for (const auto& gd : w.groups) useful_tokens += gd.total_tokens;
      i64 computed_tokens = useful_tokens;
      if (!ctx.packed) {
        computed_tokens = 0;
        for (auto& ge : ctx.execs) computed_tokens += ge.padded_rows;
      }
      double throughput = static_cast<double>(useful_tokens) / (total_ms * 1e-3);
      if (rep) json << ",\n";
      json << "  {\n";
      json << "    \"repeat\": " << rep << ",\n";
      json << "    \"mode\": \"" << mode << "\",\n";
      json << "    \"groups\": " << w.groups.size() << ",\n";
      json << "    \"relations\": " << w.total_relations << ",\n";
      json << "    \"useful_tokens\": " << useful_tokens << ",\n";
      json << "    \"computed_tokens\": " << computed_tokens << ",\n";
      json << "    \"padding_waste\": " << (static_cast<double>(computed_tokens) / useful_tokens) << ",\n";
      json << "    \"plan_serial_ms\": " << plan_ser_ms << ",\n";
      json << "    \"plan_parallel_ms\": " << plan_par_ms << ",\n";
      json << "    \"exec_ms\": " << exec_ms << ",\n";
      json << "    \"e2e_ms\": " << total_ms << ",\n";
      json << "    \"e2e_with_serial_plan_ms\": " << e2e_with_ser_ms << ",\n";
      json << "    \"throughput_useful_tok_s\": " << throughput << ",\n";
      json << "    \"validation_total\": " << vr.total << ",\n";
      json << "    \"validation_ok\": " << vr.ok << ",\n";
      json << "    \"max_abs_err\": " << vr.max_abs_err << ",\n";
      json << "    \"checksum\": \"" << vr.checksum << "\",\n";
      json << "    \"error\": \"" << vr.error << "\"\n";
      json << "  }";
      std::cout << "RUN rep=" << rep << " mode=" << mode << " groups=" << w.groups.size()
                << " relations=" << w.total_relations
                << " plan_ser_ms=" << plan_ser_ms << " plan_par_ms=" << plan_par_ms
                << " exec_ms=" << exec_ms << " e2e_ms=" << total_ms
                << " useful_tok_s=" << throughput
                << " ok=" << vr.ok << "/" << vr.total
                << " max_abs_err=" << vr.max_abs_err
                << " checksum=" << vr.checksum << "\n";
      std::cout.flush();
    }
    json << "\n]\n";
    if (!json_out.empty()) {
      std::ofstream f(json_out);
      f << json.str();
    }
    cleanup_ctx(ctx);
    aclFinalize();
    std::fflush(nullptr);
    std::_Exit(failed ? 1 : 0);
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    aclFinalize();
    return 1;
  }
}
