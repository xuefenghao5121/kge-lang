#pragma once

#include "relation_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kge::backend {

enum class Kind { Aclnn = 0, GE = 1 };
inline const char* kind_name(Kind k) { return k == Kind::GE ? "ge" : "aclnn"; }

struct Capabilities {
  Kind kind = Kind::Aclnn;
  std::vector<std::string> ops;
  std::vector<std::string> dtypes;
  bool async = false;
  bool graph_cache = false;
  size_t max_group_rows = 0;  // 0 = unlimited
};

struct Request {
  Kind preferred = Kind::Aclnn;
  std::string op;
  std::string dtype;
  size_t rows = 0;
  size_t cols = 0;
  bool needs_async = false;
  bool wants_graph_cache = false;
};

struct CapabilityResult {
  bool ok = false;
  Kind chosen = Kind::Aclnn;
  std::string reason;
};

class Registry {
 public:
  Registry() {
    register_backend(Capabilities{
        Kind::Aclnn, {"matmul", "silu", "mul", "index_select", "reduce_sum", "amax"},
        {"bf16", "fp32"}, true, true, 0});
    register_backend(Capabilities{
        Kind::GE, {"matmul", "swish", "mul"}, {"fp32"}, true, true, 0});
  }

  void register_backend(Capabilities caps) { backends_[static_cast<int>(caps.kind)] = std::move(caps); }

  const Capabilities* get(Kind kind) const {
    auto it = backends_.find(static_cast<int>(kind));
    return it == backends_.end() ? nullptr : &it->second;
  }

  bool supports(Kind kind, const Request& req, std::string* why = nullptr) const {
    const auto* c = get(kind);
    auto fail = [&](const std::string& r) { if (why) *why = r; return false; };
    if (!c) return fail(std::string("backend unavailable: ") + kind_name(kind));
    if (!req.op.empty() &&
        std::find(c->ops.begin(), c->ops.end(), req.op) == c->ops.end())
      return fail(std::string("unsupported op ") + req.op);
    if (!req.dtype.empty() &&
        std::find(c->dtypes.begin(), c->dtypes.end(), req.dtype) == c->dtypes.end())
      return fail(std::string("unsupported dtype ") + req.dtype);
    if (c->max_group_rows && req.rows > c->max_group_rows)
      return fail("group rows exceed backend limit");
    if (req.needs_async && !c->async) return fail("async execution unsupported");
    if (req.wants_graph_cache && !c->graph_cache) return fail("graph cache unsupported");
    if (why) why->clear();
    return true;
  }

  CapabilityResult select(const Request& req, Kind fallback = Kind::Aclnn) const {
    std::string why;
    if (supports(req.preferred, req, &why)) return {true, req.preferred, "preferred"};
    if (fallback != req.preferred && supports(fallback, req, nullptr))
      return {true, fallback, std::string("fallback_") + kind_name(fallback) + ":" + why};
    return {false, req.preferred, std::string("no_capable_backend:") + why};
  }

 private:
  std::unordered_map<int, Capabilities> backends_;
};

struct ArtifactKey {
  Kind backend = Kind::Aclnn;
  uint64_t route_version = 0, weight_version = 0, kv_version = 0;
  uint64_t plan_hash = 0, config_hash = 0;
  uint64_t data_ptr = 0, data_bytes = 0;
  uint64_t rows = 0, cols = 0;
  bool operator==(const ArtifactKey& o) const {
    return backend == o.backend && route_version == o.route_version &&
           weight_version == o.weight_version && kv_version == o.kv_version &&
           plan_hash == o.plan_hash && config_hash == o.config_hash &&
           data_ptr == o.data_ptr && data_bytes == o.data_bytes &&
           rows == o.rows && cols == o.cols;
  }
};

struct ArtifactKeyHash {
  size_t operator()(const ArtifactKey& k) const {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(static_cast<uint64_t>(k.backend));
    mix(k.route_version); mix(k.weight_version); mix(k.kv_version);
    mix(k.plan_hash); mix(k.config_hash);
    mix(k.data_ptr); mix(k.data_bytes); mix(k.rows); mix(k.cols);
    return static_cast<size_t>(h);
  }
};

struct ArtifactCacheStats {
  size_t entries = 0, bytes = 0;
  size_t hits = 0, misses = 0, invalidations = 0;
  size_t evictions = 0, oversized = 0;
  size_t max_entries = 0, max_bytes = 0;
};

template <class Value>
class ArtifactCache {
 public:
  ArtifactCache(bool enabled = true, size_t max_entries = 8, size_t max_bytes = 0)
      : enabled_(enabled), max_entries_(max_entries), max_bytes_(max_bytes) {}

  bool enabled() const { return enabled_; }
  const ArtifactCacheStats& stats() const { return stats_; }
  void reset_stats() { stats_ = ArtifactCacheStats{}; stats_.max_entries = max_entries_; stats_.max_bytes = max_bytes_; }

  bool get(const ArtifactKey& key, Value& out) {
    if (!enabled_) return false;
    auto it = index_.find(key);
    if (it == index_.end()) { ++stats_.misses; return false; }
    order_.splice(order_.begin(), order_, it->second);
    out = it->second->value;
    ++stats_.hits;
    return true;
  }

  void put(const ArtifactKey& key, const Value& value, size_t bytes = 0) {
    if (!enabled_) return;
    if (max_bytes_ && bytes > max_bytes_) { ++stats_.oversized; return; }
    auto it = index_.find(key);
    if (it != index_.end()) {
      it->second->value = value;
      it->second->bytes = bytes;
      order_.splice(order_.begin(), order_, it->second);
    } else {
      Entry e{key, value, bytes, 0};
      order_.push_front(std::move(e));
      auto inserted = order_.begin();
      index_[key] = inserted;
      stats_.entries = order_.size();
      stats_.bytes += bytes;
    }
    evict();
    stats_.entries = order_.size();
  }

  bool invalidate(const ArtifactKey& key) {
    if (!enabled_) return false;
    auto it = index_.find(key);
    if (it == index_.end()) return false;
    stats_.bytes -= it->second->bytes;
    order_.erase(it->second);
    index_.erase(it);
    ++stats_.invalidations;
    stats_.entries = order_.size();
    return true;
  }

  void clear() {
    order_.clear(); index_.clear();
    stats_.entries = 0; stats_.bytes = 0;
  }

 private:
  struct Entry { ArtifactKey key; Value value; size_t bytes = 0; uint64_t stamp = 0; };
  using List = std::list<Entry>;
  using Iter = typename List::iterator;

  void evict() {
    while (order_.size() > max_entries_ ||
           (max_bytes_ && stats_.bytes > max_bytes_)) {
      if (order_.empty()) break;
      auto last = std::prev(order_.end());
      stats_.bytes -= last->bytes;
      index_.erase(last->key);
      order_.pop_back();
      ++stats_.evictions;
    }
    stats_.entries = order_.size();
  }

  bool enabled_ = true;
  size_t max_entries_ = 8, max_bytes_ = 0;
  List order_;
  std::unordered_map<ArtifactKey, Iter, ArtifactKeyHash> index_;
  ArtifactCacheStats stats_{};
};

template <class T>
struct DifferentialResult {
  bool ok = true;
  size_t compared = 0, mismatches = 0;
  double max_abs_err = 0.0;
  uint64_t checksum_a = 0, checksum_b = 0;
  std::string reason;
};

inline uint64_t fnv1a_bytes(const uint8_t* p, size_t n, uint64_t h = 1469598103934665603ULL) {
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

inline uint64_t bf16_to_f32_bits(uint16_t v) { return static_cast<uint64_t>(v) << 16; }

template <class T>
DifferentialResult<T> differential_check(const T* a, const T* b, size_t n,
                                         double tol, bool bf16 = false) {
  DifferentialResult<T> r;
  r.checksum_a = fnv1a_bytes(reinterpret_cast<const uint8_t*>(a), n * sizeof(T));
  r.checksum_b = fnv1a_bytes(reinterpret_cast<const uint8_t*>(b), n * sizeof(T));
  for (size_t i = 0; i < n; ++i) {
    double va, vb;
    if constexpr (std::is_same_v<T, uint16_t>) {
      if (bf16) {
        uint32_t ua = static_cast<uint32_t>(a[i]) << 16;
        uint32_t ub = static_cast<uint32_t>(b[i]) << 16;
        std::memcpy(&va, &ua, 4); std::memcpy(&vb, &ub, 4);
      } else {
        va = static_cast<double>(a[i]); vb = static_cast<double>(b[i]);
      }
    } else {
      va = static_cast<double>(a[i]); vb = static_cast<double>(b[i]);
    }
    if (!std::isfinite(va) || !std::isfinite(vb)) {
      ++r.mismatches;
      r.max_abs_err = INFINITY;
      continue;
    }
    double e = std::fabs(va - vb);
    if (e > r.max_abs_err) r.max_abs_err = e;
    if (e > tol) ++r.mismatches;
  }
  r.compared = n;
  r.ok = r.mismatches == 0;
  if (!r.ok) r.reason = "differential mismatch";
  return r;
}

}  // namespace kge::backend
