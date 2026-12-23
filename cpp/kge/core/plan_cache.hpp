#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace kge::cache {

inline uint64_t fnv1a64(const void* data, size_t bytes,
                        uint64_t seed = 1469598103934665603ULL) {
  const auto* p = static_cast<const unsigned char*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

inline void hash_mix(uint64_t& seed, uint64_t v) {
  seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

struct SnapshotToken {
  uint64_t id = 0;
  uint64_t version = 0;
  bool operator==(const SnapshotToken& o) const {
    return id == o.id && version == o.version;
  }
};

struct RouteSnapshot {
  SnapshotToken token;
  size_t tokens = 0;
  size_t requests = 0;
  size_t chunk = 0;
  uint64_t fingerprint = 0;
  bool operator==(const RouteSnapshot& o) const {
    return token == o.token && tokens == o.tokens && requests == o.requests &&
           chunk == o.chunk && fingerprint == o.fingerprint;
  }
};

struct WeightSnapshot {
  SnapshotToken token;
  int experts = 0;
  int64_t K = 0;
  int64_t N = 0;
  uint64_t group_fingerprint = 0;
  bool operator==(const WeightSnapshot& o) const {
    return token == o.token && experts == o.experts && K == o.K && N == o.N &&
           group_fingerprint == o.group_fingerprint;
  }
};

struct KvSnapshot {
  SnapshotToken token;
  uint64_t storage = 0;
  int64_t rows = 0;
  int dtype = 0;
  int stride = 0;
  bool operator==(const KvSnapshot& o) const {
    return token == o.token && storage == o.storage && rows == o.rows &&
           dtype == o.dtype && stride == o.stride;
  }
};

struct PlanCacheKey {
  RouteSnapshot route;
  WeightSnapshot weight;
  KvSnapshot kv;
  size_t row_limit = 0;
  uint64_t config_hash = 0;

  bool operator==(const PlanCacheKey& o) const {
    return route == o.route && weight == o.weight && kv == o.kv &&
           row_limit == o.row_limit && config_hash == o.config_hash;
  }
};

struct PlanCacheKeyHash {
  size_t operator()(const PlanCacheKey& k) const {
    uint64_t h = 1469598103934665603ULL;
    hash_mix(h, k.route.token.id);
    hash_mix(h, k.route.token.version);
    hash_mix(h, k.route.tokens);
    hash_mix(h, k.route.requests);
    hash_mix(h, k.route.chunk);
    hash_mix(h, k.route.fingerprint);
    hash_mix(h, k.weight.token.id);
    hash_mix(h, k.weight.token.version);
    hash_mix(h, static_cast<uint64_t>(k.weight.experts));
    hash_mix(h, static_cast<uint64_t>(k.weight.K));
    hash_mix(h, static_cast<uint64_t>(k.weight.N));
    hash_mix(h, k.weight.group_fingerprint);
    hash_mix(h, k.kv.token.id);
    hash_mix(h, k.kv.token.version);
    hash_mix(h, k.kv.storage);
    hash_mix(h, static_cast<uint64_t>(k.kv.rows));
    hash_mix(h, static_cast<uint64_t>(k.kv.dtype));
    hash_mix(h, static_cast<uint64_t>(k.kv.stride));
    hash_mix(h, static_cast<uint64_t>(k.row_limit));
    hash_mix(h, k.config_hash);
    return static_cast<size_t>(h);
  }
};


struct DeviceBindingKey {
  uint64_t route_version = 0;
  uint64_t weight_version = 0;
  uint64_t kv_version = 0;
  uint64_t config_hash = 0;
  uint64_t data_ptr = 0;
  size_t data_bytes = 0;
  int64_t rows = 0;
  int64_t cols = 0;
  int op = 0;

  bool operator==(const DeviceBindingKey& o) const {
    return route_version == o.route_version &&
           weight_version == o.weight_version &&
           kv_version == o.kv_version && config_hash == o.config_hash &&
           data_ptr == o.data_ptr && data_bytes == o.data_bytes &&
           rows == o.rows && cols == o.cols && op == o.op;
  }
};

struct DeviceBindingKeyHash {
  size_t operator()(const DeviceBindingKey& k) const {
    uint64_t h = 1469598103934665603ULL;
    hash_mix(h, k.route_version);
    hash_mix(h, k.weight_version);
    hash_mix(h, k.kv_version);
    hash_mix(h, k.config_hash);
    hash_mix(h, k.data_ptr);
    hash_mix(h, k.data_bytes);
    hash_mix(h, static_cast<uint64_t>(k.rows));
    hash_mix(h, static_cast<uint64_t>(k.cols));
    hash_mix(h, static_cast<uint64_t>(k.op));
    return static_cast<size_t>(h);
  }
};

class BindingGuard {
 public:
  struct Stats {
    size_t checks = 0;
    size_t hits = 0;
    size_t invalidations = 0;
    size_t binds = 0;
  };

  void bind(const DeviceBindingKey& key) {
    key_ = key;
    bound_ = true;
    ++stats_.binds;
  }

  bool validate(const DeviceBindingKey& key) {
    ++stats_.checks;
    if (bound_ && key_ == key) {
      ++stats_.hits;
      return true;
    }
    if (bound_) {
      bound_ = false;
      ++stats_.invalidations;
    }
    return false;
  }

  void invalidate() {
    if (bound_) {
      bound_ = false;
      ++stats_.invalidations;
    }
  }

  bool bound() const { return bound_; }
  const DeviceBindingKey& key() const { return key_; }
  const Stats& stats() const { return stats_; }
  void reset_stats() { stats_ = Stats{}; }

 private:
  bool bound_ = false;
  DeviceBindingKey key_;
  Stats stats_;
};

inline bool snapshot_supersedes(const PlanCacheKey& cached,
                                const PlanCacheKey& requested) {
  if (cached.route.token.id != requested.route.token.id ||
      cached.weight.token.id != requested.weight.token.id ||
      cached.kv.token.id != requested.kv.token.id)
    return false;
  if (cached.route.token.version != requested.route.token.version ||
      cached.weight.token.version != requested.weight.token.version ||
      cached.kv.token.version != requested.kv.token.version)
    return true;
  if (cached.route.fingerprint != requested.route.fingerprint ||
      cached.weight.group_fingerprint != requested.weight.group_fingerprint)
    return true;
  if (cached.kv.storage != requested.kv.storage ||
      cached.kv.rows != requested.kv.rows ||
      cached.kv.dtype != requested.kv.dtype ||
      cached.kv.stride != requested.kv.stride)
    return true;
  return false;
}

template <class Value>
class PlanCache {
 public:
  struct Stats {
    size_t hits = 0;
    size_t misses = 0;
    size_t invalidations = 0;
    size_t evictions = 0;
    size_t oversized = 0;
    size_t entries = 0;
    size_t bytes = 0;
  };

  struct Lookup {
    const Value* value = nullptr;
    bool hit = false;
    bool invalidated = false;
    bool has_superseded = false;
    Value superseded_value{};
  };

  explicit PlanCache(bool enabled = true, size_t max_entries = 8,
                     size_t max_bytes = 0)
      : enabled_(enabled), max_entries_(max_entries), max_bytes_(max_bytes) {}

  bool enabled() const { return enabled_; }
  void set_enabled(bool enabled) { enabled_ = enabled; }
  size_t max_entries() const { return max_entries_; }
  size_t max_bytes() const { return max_bytes_; }

  Lookup get(const PlanCacheKey& key) {
    Lookup result;
    if (!enabled_) return result;
    auto it = index_.find(key);
    if (it != index_.end()) {
      entries_.splice(entries_.begin(), entries_, it->second);
      ++stats_.hits;
      result.value = &entries_.front().value;
      result.hit = true;
      return result;
    }
    bool invalidated = false;
    for (auto eit = entries_.begin(); eit != entries_.end();) {
      if (snapshot_supersedes(eit->key, key)) {
        if (!result.has_superseded) {
          result.superseded_value = eit->value;
          result.has_superseded = true;
        }
        bytes_ -= eit->bytes;
        index_.erase(eit->key);
        eit = entries_.erase(eit);
        ++stats_.invalidations;
        invalidated = true;
      } else {
        ++eit;
      }
    }
    ++stats_.misses;
    result.invalidated = invalidated;
    update_size_stats();
    return result;
  }

  const Value& put(const PlanCacheKey& key, Value&& value, size_t bytes = 0) {
    if (bytes == 0) bytes = sizeof(Value);
    auto existing = index_.find(key);
    if (existing != index_.end()) {
      bytes_ -= existing->second->bytes;
      entries_.erase(existing->second);
      index_.erase(existing);
    }
    if (max_bytes_ > 0 && bytes > max_bytes_) {
      ++stats_.oversized;
      fallback_ = std::move(value);
      last_key_ = key;
      update_size_stats();
      return fallback_;
    }
    while (!entries_.empty() &&
           ((max_entries_ > 0 && entries_.size() >= max_entries_) ||
            (max_bytes_ > 0 && bytes_ + bytes > max_bytes_))) {
      auto last = std::prev(entries_.end());
      bytes_ -= last->bytes;
      index_.erase(last->key);
      entries_.erase(last);
      ++stats_.evictions;
    }
    entries_.push_front(Entry{key, std::move(value), bytes});
    index_.emplace(key, entries_.begin());
    bytes_ += bytes;
    last_key_ = key;
    update_size_stats();
    return entries_.front().value;
  }

  void clear() {
    entries_.clear();
    index_.clear();
    bytes_ = 0;
    update_size_stats();
  }

  const Stats& stats() const { return stats_; }
  void reset_stats() {
    const size_t entries = stats_.entries;
    const size_t bytes = stats_.bytes;
    stats_ = Stats{};
    stats_.entries = entries;
    stats_.bytes = bytes;
  }
  const PlanCacheKey& last_key() const { return last_key_; }

 private:
  struct Entry {
    PlanCacheKey key;
    Value value;
    size_t bytes = 0;
  };

  void update_size_stats() {
    stats_.entries = entries_.size();
    stats_.bytes = bytes_;
  }

  bool enabled_ = true;
  size_t max_entries_ = 8;
  size_t max_bytes_ = 0;
  std::list<Entry> entries_;
  std::unordered_map<PlanCacheKey, typename std::list<Entry>::iterator,
                     PlanCacheKeyHash>
      index_;
  size_t bytes_ = 0;
  PlanCacheKey last_key_;
  Value fallback_;
  Stats stats_;
};

}  // namespace kge::cache
