#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_matmul.h"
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
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace kge::decision;

namespace {

using i64 = int64_t;

struct OptionsArgs {
  std::string workload = "/mnt/workspace/models/qwen_moe_workload";
  int experts = 4;
  int relations_per_expert = 16;
  int rows = 4;
  int repeats = 20;
  size_t row_limit = 0;
  bool plan_sweep = false;
  bool worker_scan = false;
  bool kv_scan = false;
  int64_t K = 1536;
  int64_t N = 2240;
};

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
    if (!f || static_cast<size_t>(f.gcount()) != n * 2)
      throw std::runtime_error("short read " + path);
  }
  return v;
}

void check_acl(aclError e, const char* what) {
  if (e != 0) throw std::runtime_error(std::string(what) + " failed ret=" + std::to_string(e));
}

struct WsSlot {
  void* d = nullptr;
  uint64_t cap = 0;
};

void ensure_ws(WsSlot& ws, uint64_t need, const char* what) {
  if (need > ws.cap) {
    if (ws.d) { aclrtFree(ws.d); ws.d = nullptr; }
    if (need) check_acl(aclrtMalloc(&ws.d, need, ACL_MEM_MALLOC_HUGE_FIRST), what);
    ws.cap = need;
  }
}

struct TensorSlot {
  void* d_in = nullptr;
  void* d_out = nullptr;
  aclTensor* t_in = nullptr;
  aclTensor* t_out = nullptr;
  WsSlot ws;
};

struct WeightSlot {
  void* d_w = nullptr;
  aclTensor* t_w = nullptr;
};

void destroy_slot(TensorSlot& s) {
  if (s.t_in) aclDestroyTensor(s.t_in);
  if (s.t_out) aclDestroyTensor(s.t_out);
  if (s.ws.d) aclrtFree(s.ws.d);
  s = TensorSlot{};
}

void destroy_weight(WeightSlot& w) {
  if (w.t_w) aclDestroyTensor(w.t_w);
  if (w.d_w) aclrtFree(w.d_w);
  w = WeightSlot{};
}

TensorSlot make_slot(void* d_in, void* d_out, i64 rows, i64 K, i64 N) {
  TensorSlot s;
  s.d_in = d_in;
  s.d_out = d_out;
  int64_t ishape[2] = {rows, K};
  int64_t istride[2] = {K, 1};
  int64_t oshape[2] = {rows, N};
  int64_t ostride[2] = {N, 1};
  s.t_in = aclCreateTensor(ishape, 2, ACL_BF16, istride, 0, ACL_FORMAT_ND, ishape, 2, d_in);
  s.t_out = aclCreateTensor(oshape, 2, ACL_BF16, ostride, 0, ACL_FORMAT_ND, oshape, 2, d_out);
  if (!s.t_in || !s.t_out) throw std::runtime_error("aclCreateTensor failed");
  return s;
}

WeightSlot make_weight(void* d_w, i64 K, i64 N) {
  WeightSlot w;
  w.d_w = d_w;
  int64_t shape[2] = {K, N};
  int64_t stride[2] = {N, 1};
  w.t_w = aclCreateTensor(shape, 2, ACL_BF16, stride, 0, ACL_FORMAT_ND, shape, 2, d_w);
  if (!w.t_w) throw std::runtime_error("aclCreateTensor weight failed");
  return w;
}

void submit(TensorSlot& s, aclTensor* w, aclrtStream stream) {
  uint64_t ws_size = 0;
  aclOpExecutor* exec = nullptr;
  int ret = aclnnMatmulGetWorkspaceSize(s.t_in, w, s.t_out, 0, &ws_size, &exec);
  if (ret != 0) throw std::runtime_error("aclnnMatmulGetWorkspaceSize ret=" + std::to_string(ret));
  ensure_ws(s.ws, ws_size, "malloc ws");
  ret = aclnnMatmul(ws_size ? s.ws.d : nullptr, ws_size, exec, stream);
  if (ret != 0) throw std::runtime_error("aclnnMatmul ret=" + std::to_string(ret));
}

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  size_t idx = std::min(v.size() - 1,
                         static_cast<size_t>(std::ceil(p * v.size()) - 1));
  return v[idx];
}

double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

WeightKey weight_key(uint64_t storage, i64 K, i64 N) {
  WeightKey w;
  w.storage = storage;
  w.K = K;
  w.N = N;
  w.dtype = 1;
  w.layout = 0;
  return w;
}

KVKey kv_key(uint64_t storage, i64 len) {
  KVKey k;
  k.storage = storage;
  k.rows = len;
  k.width = 16;
  k.row_bytes = 8;
  k.dtype = 1;
  k.stride = 8;
  k.reducer = ReduceOp::Sum;
  k.associative = true;
  k.commutative = true;
  return k;
}

struct GroupedBaselinePlan {
  size_t groups = 0;
  std::vector<std::vector<size_t>> relation_ids;
  int64_t plan_ns = 0;
};

GroupedBaselinePlan grouped_plan(const std::vector<Relation>& rels) {
  const auto t0 = std::chrono::steady_clock::now();
  std::map<WeightKey, std::vector<size_t>> grouped;
  for (const auto& r : rels) grouped[r.weight].push_back(r.id);
  GroupedBaselinePlan out;
  out.groups = grouped.size();
  for (auto& entry : grouped) out.relation_ids.push_back(std::move(entry.second));
  out.plan_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - t0).count();
  return out;
}

DecisionPlan grouped_full_plan(const std::vector<Relation>& rels, const Options& options) {
  const auto t0 = std::chrono::steady_clock::now();
  DecisionPlan plan;
  const size_t n = rels.size();
  plan.stats.relations = n;
  plan.relation_first_group.assign(n, std::numeric_limits<size_t>::max());
  plan.relation_last_group.assign(n, 0);
  struct WClass {
    WeightKey key;
    std::vector<size_t> ids;
  };
  std::unordered_map<WeightKey, size_t, detail::WeightKeyHash> index;
  index.reserve(std::min<size_t>(n, 32) * 2 + 1);
  std::vector<int32_t> cache(64, -1);
  std::vector<WClass> classes;
  classes.reserve(8);
  for (size_t i = 0; i < n; ++i) {
    const auto& r = rels[i];
    const size_t h = detail::WeightKeyHash{}(r.weight);
    int32_t& slot = cache[h & 63];
    if (slot >= 0 && classes[static_cast<size_t>(slot)].key == r.weight) {
      classes[static_cast<size_t>(slot)].ids.push_back(i);
    } else {
      auto it = index.find(r.weight);
      size_t ci = 0;
      if (it == index.end()) {
        ci = classes.size();
        index.emplace(r.weight, ci);
        classes.push_back(WClass{r.weight, {i}});
      } else {
        ci = it->second;
        classes[ci].ids.push_back(i);
      }
      slot = static_cast<int32_t>(ci);
    }
  }
  const size_t cap = options.row_limit ? options.row_limit
                                       : std::numeric_limits<size_t>::max();
  for (const auto& entry : classes) {
    WeightResource wr;
    wr.key = entry.key;
    wr.relation_ids.reserve(entry.ids.size());
    for (size_t idx : entry.ids) wr.relation_ids.push_back(rels[idx].id);
    plan.weights.push_back(std::move(wr));
    const int op = rels[entry.ids.front()].op;
    if (cap == std::numeric_limits<size_t>::max()) {
      const size_t gi = plan.groups.size();
      plan.groups.push_back(GroupDecision{});
      auto& g = plan.groups.back();
      g.key.kind = Kind::Dense;
      g.key.stage = 0;
      g.key.op = op;
      g.key.weight = entry.key;
      g.members.reserve(entry.ids.size());
      size_t offset = 0;
      for (size_t idx : entry.ids) {
        const size_t rows = detail::relation_rows(rels[idx]);
        g.members.push_back(MemberDecision{rels[idx].id, 0, rows, offset, 0});
        offset += rows;
        plan.relation_first_group[idx] = gi;
        plan.relation_last_group[idx] = gi;
      }
      g.rows = offset;
      g.read_rows = offset;
    } else {
      size_t current = std::numeric_limits<size_t>::max();
      size_t current_rows = 0;
      for (size_t idx : entry.ids) {
        size_t remaining = detail::relation_rows(rels[idx]);
        size_t start = 0;
        while (remaining > 0) {
          if (current == std::numeric_limits<size_t>::max() || current_rows == cap) {
            plan.groups.push_back(GroupDecision{});
            current = plan.groups.size() - 1;
            plan.groups.back().key.kind = Kind::Dense;
            plan.groups.back().key.stage = 0;
            plan.groups.back().key.op = op;
            plan.groups.back().key.weight = entry.key;
            current_rows = 0;
          }
          auto& g = plan.groups[current];
          const size_t take = std::min(remaining, cap - current_rows);
          g.members.push_back(MemberDecision{rels[idx].id, start, take, current_rows, 0});
          g.rows += take;
          g.read_rows = g.rows;
          current_rows += take;
          remaining -= take;
          start += take;
          plan.relation_first_group[idx] = std::min(plan.relation_first_group[idx], current);
          plan.relation_last_group[idx] = std::max(plan.relation_last_group[idx], current);
        }
      }
    }
  }
  plan.stats.groups = plan.groups.size();
  plan.stats.dense_groups = plan.groups.size();
  plan.stats.plan_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - t0).count();
  return plan;
}

struct Scenario {
  std::string name;
  std::vector<Relation> rels;
  size_t total_rows = 0;
  int64_t K = 0;
  int64_t N = 0;
  int experts = 0;
};

Scenario build_scenario(const OptionsArgs& args, int experts, int per_expert, int rows) {
  Scenario sc;
  sc.experts = experts;
  sc.K = args.K;
  sc.N = args.N;
  sc.total_rows = static_cast<size_t>(experts * per_expert * rows);
  if (sc.total_rows > (size_t{1} << 20))
    throw std::runtime_error("rows exceed benchmark limit");
  size_t next_id = 1;
  for (int e = 0; e < experts; ++e) {
    for (int r = 0; r < per_expert; ++r) {
      Relation rel;
      rel.id = next_id++;
      rel.kind = Kind::Dense;
      rel.op = 0;
      rel.weight = weight_key(static_cast<uint64_t>(e + 1), args.K, args.N);
      rel.rows = rows;
      sc.rels.push_back(rel);
    }
  }
  return sc;
}

struct TimingSample {
  double plan_us = 0;
  double decide_us = 0;
  double verify_us = 0;
  double launch_us = 0;
  double host_span_us = 0;
  double sync_us = 0;
  double e2e_us = 0;
};

void print_json(const std::string& scenario, const std::string& mode, int rep,
                size_t groups, size_t launches, const TimingSample& s) {
  std::cout << "{\"scenario\":\"" << scenario << "\",\"mode\":\"" << mode
            << "\",\"rep\":" << rep << ",\"groups\":" << groups
            << ",\"launches\":" << launches << ",\"plan_us\":" << s.plan_us
            << ",\"decide_us\":" << s.decide_us << ",\"verify_us\":" << s.verify_us
            << ",\"launch_us\":" << s.launch_us << ",\"host_span_us\":" << s.host_span_us
            << ",\"sync_us\":" << s.sync_us << ",\"e2e_us\":" << s.e2e_us << "}\n";
}

void print_summary(const std::string& scenario, const std::string& mode, size_t groups,
                   size_t launches, const std::vector<TimingSample>& samples) {
  if (samples.empty()) return;
  auto collect = [&](auto get) {
    std::vector<double> v;
    v.reserve(samples.size());
    for (const auto& s : samples) v.push_back(get(s));
    return v;
  };
  auto plan = collect([](const TimingSample& s) { return s.plan_us; });
  auto launch = collect([](const TimingSample& s) { return s.launch_us; });
  auto span = collect([](const TimingSample& s) { return s.host_span_us; });
  auto sync = collect([](const TimingSample& s) { return s.sync_us; });
  auto e2e = collect([](const TimingSample& s) { return s.e2e_us; });
  std::cout << "SUMMARY scenario=" << scenario << " mode=" << mode
            << " groups=" << groups << " launches=" << launches
            << " plan_p50=" << median(plan)
            << " launch_p50=" << median(launch)
            << " host_span_p50=" << median(span)
            << " host_span_p95=" << percentile(span, .95)
            << " sync_p50=" << median(sync)
            << " e2e_p50=" << median(e2e) << '\n';
}

void run_dense_scenario(const OptionsArgs& args, const Scenario& sc, aclrtStream stream) {
  const size_t total_rows = sc.total_rows;
  const size_t weight_elems = static_cast<size_t>(sc.K * sc.N);
  const size_t in_elems = total_rows * static_cast<size_t>(sc.K);
  const size_t out_elems = total_rows * static_cast<size_t>(sc.N);

  std::vector<uint16_t> host_input(in_elems);
  {
    const std::string input_path = args.workload + "/input.bin";
    std::ifstream probe(input_path, std::ios::binary | std::ios::ate);
    if (!probe) throw std::runtime_error("cannot open " + input_path);
    const auto bytes = probe.tellg();
    const size_t row_elems = static_cast<size_t>(sc.K);
    if (bytes <= 0 || static_cast<size_t>(bytes) % (row_elems * 2))
      throw std::runtime_error("invalid input.bin size");
    const size_t avail_rows = static_cast<size_t>(bytes) / (row_elems * 2);
    const size_t load_rows = std::min(total_rows, avail_rows);
    auto base = read_u16(input_path, load_rows * row_elems);
    for (size_t r = 0; r < total_rows; ++r) {
      const size_t src = (r % load_rows) * row_elems;
      std::copy_n(base.begin() + static_cast<std::ptrdiff_t>(src), row_elems,
                  host_input.begin() + static_cast<std::ptrdiff_t>(r * row_elems));
    }
  }
  std::vector<WeightSlot> weights(static_cast<size_t>(sc.experts));
  for (int e = 0; e < sc.experts; ++e) {
    auto w_host = read_u16(args.workload + "/expert_" + std::to_string(e) + "/gate.bin",
                           weight_elems);
    void* d_w = nullptr;
    check_acl(aclrtMalloc(&d_w, weight_elems * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    check_acl(aclrtMemcpy(d_w, weight_elems * 2, w_host.data(), weight_elems * 2,
                          ACL_MEMCPY_HOST_TO_DEVICE), "copy weight");
    weights[static_cast<size_t>(e)] = make_weight(d_w, sc.K, sc.N);
  }

  void* d_in = nullptr;
  void* d_out_merged = nullptr;
  void* d_out_naive = nullptr;
  check_acl(aclrtMalloc(&d_in, in_elems * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc input");
  check_acl(aclrtMalloc(&d_out_merged, out_elems * 2, ACL_MEM_MALLOC_HUGE_FIRST),
            "malloc merged out");
  check_acl(aclrtMalloc(&d_out_naive, out_elems * 2, ACL_MEM_MALLOC_HUGE_FIRST),
            "malloc naive out");
  check_acl(aclrtMemcpy(d_in, in_elems * 2, host_input.data(), in_elems * 2,
                        ACL_MEMCPY_HOST_TO_DEVICE), "copy input");

  Options opt;
  opt.row_limit = args.row_limit;
  auto decision = decide(sc.rels, opt);
  verify_plan(sc.rels, decision, opt);
  const size_t decision_groups = decision.groups.size();
  const size_t naive_groups = sc.rels.size();
  auto grouped_check = grouped_plan(sc.rels);
  if (opt.row_limit == 0) {
    if (grouped_check.groups != decision_groups ||
        grouped_check.relation_ids.size() != decision.groups.size())
      throw std::runtime_error("grouped baseline mismatch");
    for (size_t i = 0; i < grouped_check.relation_ids.size(); ++i)
      if (grouped_check.relation_ids[i].size() != decision.groups[i].members.size())
        throw std::runtime_error("grouped baseline member mismatch");
  }
  auto full_check = grouped_full_plan(sc.rels, opt);
  if (full_check.groups.size() != decision.groups.size() ||
      full_check.weights.size() != decision.weights.size())
    throw std::runtime_error("grouped full baseline mismatch");
  for (size_t i = 0; i < full_check.groups.size(); ++i)
    if (full_check.groups[i].rows != decision.groups[i].rows ||
        full_check.groups[i].members.size() != decision.groups[i].members.size())
      throw std::runtime_error("grouped full group mismatch");

  std::vector<TensorSlot> merged_slots;
  size_t row_cursor = 0;
  for (const auto& g : decision.groups) {
    auto* in_ptr = static_cast<uint16_t*>(d_in) + row_cursor * static_cast<size_t>(sc.K);
    auto* out_ptr = static_cast<uint16_t*>(d_out_merged) + row_cursor * static_cast<size_t>(sc.N);
    merged_slots.push_back(make_slot(in_ptr, out_ptr, static_cast<i64>(g.rows), sc.K, sc.N));
    row_cursor += g.rows;
  }
  if (row_cursor != total_rows) throw std::runtime_error("merged group rows mismatch");

  std::vector<TensorSlot> naive_slots;
  naive_slots.reserve(sc.rels.size());
  { 
    size_t id_cursor = 0;
    for (const auto& r : sc.rels) {
      size_t offset = id_cursor * static_cast<size_t>(r.rows);
      auto* in_ptr = static_cast<uint16_t*>(d_in) + offset * static_cast<size_t>(sc.K);
      auto* out_ptr = static_cast<uint16_t*>(d_out_naive) + offset * static_cast<size_t>(sc.N);
      naive_slots.push_back(make_slot(in_ptr, out_ptr, r.rows, sc.K, sc.N));
      ++id_cursor;
    }
  }
  if (naive_slots.size() != naive_groups) throw std::runtime_error("naive slot mismatch");

  auto expert_for = [&](const Relation& r) -> int {
    return static_cast<int>(r.weight.storage) - 1;
  };

  auto run_merged = [&]() {
    for (size_t i = 0; i < merged_slots.size(); ++i) {
      int e = static_cast<int>(decision.groups[i].key.weight.storage) - 1;
      submit(merged_slots[i], weights[static_cast<size_t>(e)].t_w, stream);
    }
  };
  auto run_naive = [&]() {
    for (size_t i = 0; i < naive_slots.size(); ++i)
      submit(naive_slots[i], weights[static_cast<size_t>(expert_for(sc.rels[i]))].t_w, stream);
  };

  for (int i = 0; i < 2; ++i) {
    run_merged();
    run_naive();
    check_acl(aclrtSynchronizeStream(stream), "warmup sync");
  }

  std::vector<uint16_t> h_merged(out_elems), h_naive(out_elems);
  check_acl(aclrtMemcpy(h_merged.data(), out_elems * 2, d_out_merged, out_elems * 2,
                        ACL_MEMCPY_DEVICE_TO_HOST), "copy merged out");
  check_acl(aclrtMemcpy(h_naive.data(), out_elems * 2, d_out_naive, out_elems * 2,
                        ACL_MEMCPY_DEVICE_TO_HOST), "copy naive out");
  double max_err = 0.0;
  bool finite = true;
  for (size_t i = 0; i < out_elems; ++i) {
    float a = bf16_to_float(h_merged[i]);
    float b = bf16_to_float(h_naive[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) finite = false;
    max_err = std::max(max_err, static_cast<double>(std::fabs(a - b)));
  }
  bool ok = finite && max_err <= 0.05;
  std::cout << "VALIDATE scenario=" << sc.name << " rows=" << total_rows
            << " groups=" << decision_groups << " naive_groups=" << naive_groups
            << " max_abs_err=" << max_err << " ok=" << (ok ? "true" : "false") << '\n';
  if (!ok) throw std::runtime_error("numeric validation failed");

  std::vector<TimingSample> decision_samples, grouped_samples, full_samples, naive_samples;
  const char* mode_names[4] = {"per_relation", "grouped_by_weight", "grouped_full_plan",
                               "relation_decision"};
  for (int rep = 0; rep < args.repeats; ++rep) {
    for (int turn = 0; turn < 4; ++turn) {
      const int mode = (rep + turn) % 4;
      auto t0 = std::chrono::steady_clock::now();
      size_t groups = 0;
      double decide_us = 0.0, verify_us = 0.0;
      if (mode == 3) {
        auto plan = decide(sc.rels, opt);
        auto td = std::chrono::steady_clock::now();
        decide_us = std::chrono::duration<double, std::micro>(td - t0).count();
        verify_us = 0.0;
        groups = plan.groups.size();
      } else if (mode == 2) {
        auto plan = grouped_full_plan(sc.rels, opt);
        groups = plan.groups.size();
      } else if (mode == 1) {
        groups = grouped_plan(sc.rels).groups;
      } else {
        groups = naive_groups;
      }
      auto t1 = std::chrono::steady_clock::now();
      if (mode == 0) run_naive();
      else run_merged();
      auto t2 = std::chrono::steady_clock::now();
      check_acl(aclrtSynchronizeStream(stream), "timed sync");
      auto t3 = std::chrono::steady_clock::now();
      TimingSample s;
      s.plan_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      s.decide_us = decide_us;
      s.verify_us = verify_us;
      s.launch_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
      s.host_span_us = s.plan_us + s.launch_us;
      s.sync_us = std::chrono::duration<double, std::micro>(t3 - t2).count();
      s.e2e_us = std::chrono::duration<double, std::micro>(t3 - t0).count();
      const size_t launches = mode == 0 ? naive_groups : decision_groups;
      print_json(sc.name, mode_names[mode], rep, groups, launches, s);
      if (mode == 0) naive_samples.push_back(s);
      else if (mode == 1) grouped_samples.push_back(s);
      else if (mode == 2) full_samples.push_back(s);
      else decision_samples.push_back(s);
    }
  }
  print_summary(sc.name, "relation_decision", decision_groups, decision_groups, decision_samples);
  print_summary(sc.name, "grouped_full_plan", decision_groups, decision_groups, full_samples);
  print_summary(sc.name, "grouped_by_weight", decision_groups, decision_groups, grouped_samples);
  print_summary(sc.name, "per_relation", naive_groups, naive_groups, naive_samples);

  for (auto& s : merged_slots) destroy_slot(s);
  for (auto& s : naive_slots) destroy_slot(s);
  for (auto& w : weights) destroy_weight(w);
  aclrtFree(d_in);
  aclrtFree(d_out_merged);
  aclrtFree(d_out_naive);
}

std::vector<int32_t> range_indices(int32_t start, int32_t count, int32_t stride = 1) {
  std::vector<int32_t> v(static_cast<size_t>(count));
  for (int32_t i = 0; i < count; ++i) v[static_cast<size_t>(i)] = start + i * stride;
  return v;
}

const char* kv_strategy_name(KvStrategy s) {
  switch (s) {
    case KvStrategy::SharedUnion: return "shared_union";
    case KvStrategy::TiledUnion: return "tiled_union";
    case KvStrategy::Direct: return "direct";
    default: return "auto";
  }
}

void run_kv_planner_bench(const OptionsArgs& args) {
  Options base;
  base.min_kv_rows = 256;
  base.min_overlap = 0.25;
  base.shared_budget = 8u << 20;
  const auto k = kv_key(3, 131072);
  auto make_relations = [&](bool identical) {
    std::vector<Relation> rels;
    auto same = range_indices(0, 256, 8);
    for (size_t i = 1; i <= 512; ++i) {
      Relation r;
      r.id = i;
      r.kind = Kind::SparseKV;
      r.kv = k;
      r.output_id = i + 1000;
      if (identical) r.indices = same;
      else r.indices = range_indices(static_cast<int32_t>((i - 1) * 256), 256);
      rels.push_back(std::move(r));
    }
    return rels;
  };
  auto read_rows = [](const DecisionPlan& plan) {
    size_t rows = 0;
    for (const auto& g : plan.groups) rows += g.read_rows;
    return rows;
  };

  if (args.worker_scan) {
    const int worker_list[] = {1, 2, 4, 8};
    const KvStrategy strategies[] = {KvStrategy::Auto, KvStrategy::SharedUnion,
                                     KvStrategy::TiledUnion, KvStrategy::Direct};
    for (bool identical : {true, false}) {
      auto rels = make_relations(identical);
      for (KvStrategy strategy : strategies) {
        for (int workers : worker_list) {
          std::unique_ptr<kge::moe::ThreadPool> pool;
          if (workers > 1) pool = std::make_unique<kge::moe::ThreadPool>(workers);
          Options opt = base;
          opt.kv_strategy = strategy;
          if (strategy == KvStrategy::TiledUnion) opt.kv_tile_relations = 32;
          opt.workers = workers;
          opt.pool = pool.get();
          const int reps = 7;
          std::vector<double> plan_us;
          DecisionPlan plan;
          for (int rep = -1; rep < reps; ++rep) {
            auto start = std::chrono::steady_clock::now();
            auto p = decide(rels, opt);
            auto end = std::chrono::steady_clock::now();
            plan = std::move(p);
            if (rep < 0) continue;
            plan_us.push_back(std::chrono::duration<double, std::micro>(end - start).count());
          }
          verify_plan(rels, plan, opt);
          std::cout << "{\"scenario\":\"kv_planner\",\"mode\":\""
                    << (identical ? "kv_identical" : "kv_disjoint")
                    << "\",\"strategy\":\"" << kv_strategy_name(strategy)
                    << "\",\"workers\":" << workers
                    << ",\"relations\":" << rels.size()
                    << ",\"groups\":" << plan.stats.groups
                    << ",\"shared_groups\":" << plan.stats.kv_shared_groups
                    << ",\"tiled_groups\":" << plan.stats.kv_tiled_groups
                    << ",\"direct_groups\":" << plan.stats.kv_direct_groups
                    << ",\"read_rows\":" << read_rows(plan)
                    << ",\"output_rows\":" << plan.stats.kv_output_rows
                    << ",\"plan_us\":" << median(plan_us) << "}\n";
        }
      }
    }
    return;
  }

  for (bool identical : {true, false}) {
    auto rels = make_relations(identical);
    const int reps = 5;
    for (int rep = -1; rep < reps; ++rep) {
      auto start = std::chrono::steady_clock::now();
      auto plan = decide(rels, base);
      auto end = std::chrono::steady_clock::now();
      verify_plan(rels, plan, base);
      if (rep < 0) continue;
      std::cout << "{\"scenario\":\"kv_planner\",\"mode\":\""
                << (identical ? "kv_identical" : "kv_disjoint")
                << "\",\"rep\":" << rep << ",\"relations\":" << rels.size()
                << ",\"groups\":" << plan.stats.groups
                << ",\"shared_groups\":" << plan.stats.kv_shared_groups
                << ",\"tiled_groups\":" << plan.stats.kv_tiled_groups
                << ",\"direct_groups\":" << plan.stats.kv_direct_groups
                << ",\"read_rows\":" << read_rows(plan)
                << ",\"output_rows\":" << plan.stats.kv_output_rows
                << ",\"plan_us\":"
                << std::chrono::duration<double, std::micro>(end - start).count()
                << "}\n";
    }
  }
}

void run_plan_sweep(const OptionsArgs& args) {
  Options opt;
  const int sizes[] = {64, 256, 1024, 4096, 16384, 65536};
  const int worker_list[] = {1, 2, 4, 8};
  for (int n : sizes) {
    std::vector<int> rows_list;
    if (n <= 4096) rows_list = {4, 16, 64};
    else rows_list = {4};
    for (int rows : rows_list) {
      const size_t limits[] = {0, 128};
      for (size_t row_limit : limits) {
        Options o = opt;
        o.row_limit = row_limit;
        std::vector<Relation> rels;
        rels.reserve(static_cast<size_t>(n));
        int experts = args.experts;
        for (int i = 0; i < n; ++i) {
          int e = i % experts;
          Relation r;
          r.id = static_cast<size_t>(i + 1);
          r.kind = Kind::Dense;
          r.op = e;
          r.weight = weight_key(static_cast<uint64_t>(e + 1), args.K, args.N);
          r.rows = rows;
          rels.push_back(r);
        }
        for (int workers : worker_list) {
          if (!args.worker_scan && workers != 1) continue;
          std::unique_ptr<kge::moe::ThreadPool> pool;
          if (workers > 1) pool = std::make_unique<kge::moe::ThreadPool>(workers);
          Options wopt = o;
          wopt.workers = workers;
          wopt.pool = pool.get();
          auto decision = decide(rels, wopt);
          verify_plan(rels, decision, wopt);
          std::vector<double> decide_us, grouped_us, full_us, verify_us;
          const int reps = 7;
          size_t stats_workers = 0, stats_tasks = 0;
          const char* strategy_reason = "serial";
          double cost_serial_ns = 0.0, cost_parallel_ns = 0.0;
          for (int rep = -1; rep < reps; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            auto plan = decide(rels, wopt);
            auto t1 = std::chrono::steady_clock::now();
            verify_plan(rels, plan, wopt);
            auto t2 = std::chrono::steady_clock::now();
            std::map<WeightKey, std::vector<size_t>> grouped;
            for (const auto& r : rels) grouped[r.weight].push_back(r.id);
            auto t3 = std::chrono::steady_clock::now();
            auto full = grouped_full_plan(rels, wopt);
            auto t4 = std::chrono::steady_clock::now();
            if (rep < 0) continue;
            stats_workers = plan.stats.workers;
            stats_tasks = plan.stats.tasks;
            strategy_reason = plan.stats.strategy_reason;
            cost_serial_ns = plan.stats.cost_serial_ns;
            cost_parallel_ns = plan.stats.cost_parallel_ns;
            decide_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            verify_us.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            grouped_us.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
            full_us.push_back(std::chrono::duration<double, std::micro>(t4 - t3).count());
          }
          std::cout << "{\"scenario\":\"plan_sweep\",\"relations\":" << n
                    << ",\"rows\":" << rows << ",\"row_limit\":" << row_limit
                    << ",\"experts\":" << experts << ",\"workers\":" << workers
                    << ",\"stats_workers\":" << stats_workers
                    << ",\"stats_tasks\":" << stats_tasks
                    << ",\"groups\":" << decision.groups.size()
                    << ",\"strategy_reason\":\"" << strategy_reason << "\""
                    << ",\"cost_serial_us\":" << cost_serial_ns / 1000.0
                    << ",\"cost_parallel_us\":" << cost_parallel_ns / 1000.0
                    << ",\"decide_p50_us\":" << median(decide_us)
                    << ",\"verify_p50_us\":" << median(verify_us)
                    << ",\"grouped_p50_us\":" << median(grouped_us)
                    << ",\"grouped_full_p50_us\":" << median(full_us) << "}\n";
        }
      }
    }
  }
}

OptionsArgs parse_args(int argc, char** argv) {
  OptionsArgs args;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
      return argv[++i];
    };
    if (a == "--workload-dir") args.workload = need();
    else if (a == "--experts") args.experts = std::stoi(need());
    else if (a == "--relations-per-expert") args.relations_per_expert = std::stoi(need());
    else if (a == "--rows") args.rows = std::stoi(need());
    else if (a == "--repeats") args.repeats = std::stoi(need());
    else if (a == "--K") args.K = std::stoll(need());
    else if (a == "--N") args.N = std::stoll(need());
    else if (a == "--row-limit") args.row_limit = std::stoull(need());
    else if (a == "--plan-sweep") args.plan_sweep = true;
    else if (a == "--worker-scan") args.worker_scan = true;
    else if (a == "--kv-scan") args.kv_scan = true;
    else throw std::invalid_argument("unknown argument " + a);
  }
  if (args.experts <= 0 || args.relations_per_expert <= 0 || args.rows <= 0 ||
      args.repeats <= 0 || args.K <= 0 || args.N <= 0)
    throw std::invalid_argument("invalid benchmark arguments");
  return args;
}

}  // namespace

int main(int argc, char** argv) try {
  OptionsArgs args = parse_args(argc, argv);
  if (args.kv_scan) {
    run_kv_planner_bench(args);
    return 0;
  }
  if (args.plan_sweep) {
    run_plan_sweep(args);
    run_kv_planner_bench(args);
    return 0;
  }
  if (aclInit(nullptr) != 0) throw std::runtime_error("aclInit");
  if (aclrtSetDevice(0) != 0) throw std::runtime_error("aclrtSetDevice");
  aclrtStream stream = nullptr;
  check_acl(aclrtCreateStream(&stream), "aclrtCreateStream");

  auto multi_expert = build_scenario(args, args.experts, args.relations_per_expert, args.rows);
  multi_expert.name = "moe_by_weight_" + std::to_string(args.experts) + "_weights";
  run_dense_scenario(args, multi_expert, stream);

  auto shared_weight = build_scenario(args, 1, args.experts * args.relations_per_expert,
                                      args.rows);
  shared_weight.name = "shared_weight_merge";
  run_dense_scenario(args, shared_weight, stream);

  run_kv_planner_bench(args);

  aclrtDestroyStream(stream);
  aclrtResetDevice(0);
  aclFinalize();
  return 0;
} catch (const std::exception& e) {
  std::cerr << "ERROR: " << e.what() << '\n';
  return 1;
}
