#pragma once

#include <cstddef>
#include <cstdint>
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

template <class Value>
class PlanCache {
 public:
  struct Stats {
    size_t hits = 0;
    size_t misses = 0;
    size_t invalidations = 0;
  };

  struct Lookup {
    const Value* value = nullptr;
    bool hit = false;
    bool invalidated = false;
  };

  explicit PlanCache(bool enabled = true) : enabled_(enabled) {}

  bool enabled() const { return enabled_; }
  void set_enabled(bool enabled) { enabled_ = enabled; }

  Lookup get(const PlanCacheKey& key) {
    Lookup result;
    if (!enabled_) return result;
    if (!has_) {
      ++stats_.misses;
      return result;
    }
    if (key_ == key) {
      ++stats_.hits;
      result.value = &value_;
      result.hit = true;
      return result;
    }
    ++stats_.invalidations;
    ++stats_.misses;
    has_ = false;
    result.invalidated = true;
    return result;
  }

  const Value& put(const PlanCacheKey& key, Value&& value) {
    key_ = key;
    value_ = std::move(value);
    has_ = true;
    return value_;
  }

  void clear() {
    has_ = false;
    value_ = Value{};
  }

  const Stats& stats() const { return stats_; }
  void reset_stats() { stats_ = Stats{}; }
  const PlanCacheKey& last_key() const { return key_; }

 private:
  bool enabled_ = true;
  bool has_ = false;
  PlanCacheKey key_;
  Value value_;
  Stats stats_;
};

}  // namespace kge::cache
