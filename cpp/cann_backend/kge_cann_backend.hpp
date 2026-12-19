#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kge {

using i64 = int64_t;
using u64 = uint64_t;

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
  bool serialize_acl = false;
  int n_cores = 8;
  int tile_capacity_tokens = 256;
};

struct ValidationSummary {
  int total = 0;
  int ok = 0;
  int failed = 0;
  u64 checksum = 0;
  std::string error;
};

// Real CANN ACLNN backend used as the reference NPU backend for kge-lang.
// Host stages InferShape/Tiling compute relation metadata; MemPlan performs
// host allocation/H2D/GetWorkspaceSize (aclNN host tiling/workspace planning);
// Launch invokes aclnnHeaviside asynchronously on the current worker stream.
class CannHostPipeline : public HostPipeline {
 public:
  explicit CannHostPipeline(const BuildConfig& cfg = {});
  ~CannHostPipeline() override;

  Shape InferShape(const Relation& relation) override;
  TilingInfo Tiling(const Relation& relation, const Shape& shape) override;
  MemAllocPlan MemPlan(const Relation& relation, const TilingInfo& tiling) override;
  void Launch(const Relation& relation, const MemAllocPlan& plan) override;

  // Synchronize all worker streams, validate each relation output, release
  // device resources and return a deterministic checksum over relation outputs.
  // Pre-create worker streams on the calling thread so workers do not race on
  // aclrtCreateStream; useful for both real NPU and simulator runs.
  void PrepareStreams(int n);

  ValidationSummary SynchronizeAndValidate(bool release_resources = true);

  // Release streams created by worker threads. Call after SynchronizeAndValidate
  // and after the worker pool has stopped, before aclFinalize().
  void Shutdown();

  std::string LastError() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace kge
