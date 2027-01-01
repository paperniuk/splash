#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "ops/PageStorage.hpp"
#include "ops/RelativeAttention.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>

namespace splash::ops {

// Configuration for the Apple7/8 CPU (AMX) share of Inkling's full-layer
// attention: Off by default (0); Auto adapts its share from
// HostStepTiming::resumeSeconds; a positive share in (0, 0.9] holds fixed.
struct CpuAttentionSetting final {
  // 0.0 = Off (default), (0, 0.9] = Fixed share; adaptive = true selects Auto.
  double share = 0.0;
  bool adaptive = false;
  // Zero uses CpuRelativeAttention::defaultThreads() (physical P-cores).
  uint32_t threads = 0;

  [[nodiscard]] bool enabled() const noexcept { return adaptive || share > 0.0; }
  bool operator==(const CpuAttentionSetting &) const = default;
};

// The CPU's share of a prompt chunk's relative attention: the first rows of a
// full layer, over its whole history, on the matrix units (AMX) of Apple7/8
// CPUs, beside the GPU that runs the rest of the chunk's rows
// (RelativeAttentionPlan skipParts). Owns its per-worker aligned buffers so
// GCD worker threads retain nothing and the dispatch callback never allocates.
class CpuRelativeAttention final {
public:
  static constexpr uint32_t kQueryHeads = RelativeAttention::kQueryHeads;
  static constexpr uint32_t kKvHeads = RelativeAttention::kKvHeads;
  static constexpr uint32_t kHeadDimension = RelativeAttention::kHeadDimension;
  // A task is a KV head's block of this many rows (three fused rows each);
  // a multiple of RelativeAttention::kSkipRowAlignment (32).
  static constexpr uint32_t kTaskRows = 64;
  static constexpr uint32_t kMinimumHistory = 8192;
  static constexpr uint32_t kMinimumRows = 512;
  static constexpr uint32_t kAutoProbeInterval = 4;
  static constexpr double kMaximumShare = 0.9;

  // A chunk's first `rows` rows as the 1.9.2 projection holds them
  // (b.fullPacked), with the layer's scales, descending bf16 bias table, and
  // INT8 KV pages as `pageTable` reaches them.
  struct Rows final {
    const uint16_t *projection = nullptr;
    const float *queryScale = nullptr;
    const float *relativeScale = nullptr;
    const uint16_t *biasTable = nullptr;
    bool biasLow = false;
    const SplashKvPage *pageTable = nullptr;
    uint32_t pageTableEntries = 0;
    SplashKvLayer layer{};
    std::span<const kv::HostExtent> extents;
    uint64_t dataBytes = 0;
    uint64_t scaleBytes = 0;
    uint32_t committed = 0;
    uint32_t rows = 0;
    uint16_t *hidden = nullptr;
  };

  struct Difference final {
    uint32_t largestSteps = 0;
    double relative = 0.0;
    double farShare = 0.0;
  };

  // Aggregates all full-layer host steps of one chunk into a single observe() report.
  struct Chunk final {
    double appliedShare = 0.0;
    uint32_t layers = 0;
    uint32_t observed = 0;
    double pickupSeconds = 0.0;
    double workSeconds = 0.0;
    double resumeSeconds = 0.0;
  };

  explicit CpuRelativeAttention(CpuAttentionSetting setting = {});
  ~CpuRelativeAttention();
  CpuRelativeAttention(const CpuRelativeAttention &) = delete;
  CpuRelativeAttention &operator=(const CpuRelativeAttention &) = delete;

  // Apple M1 and M2 CPUs only (not M3, nor M4+ which replace AMX with SME).
  [[nodiscard]] static bool available() noexcept;
  // Physical performance cores (hw.perflevel0.physicalcpu), avoiding E-cores.
  [[nodiscard]] static uint32_t defaultThreads() noexcept;

  // First rows of a chunk of `rows` rows after `committed` tokens whose
  // attention pairs are `share` of the chunk's, rounded down to
  // RelativeAttention::kSkipRowAlignment (32) so GPU parts stay bit-identical.
  [[nodiscard]] static uint32_t rowsFor(double share, uint32_t committed, uint32_t rows) noexcept;
  [[nodiscard]] static Difference compare(const uint16_t *expected, const uint16_t *actual,
                                          uint64_t count) noexcept;

  [[nodiscard]] uint32_t threads() const noexcept { return threads_; }
  [[nodiscard]] double currentShare() const noexcept { return share_.load(std::memory_order_relaxed); }
  // Selects leading CPU rows for one chunk, periodically probing one aligned
  // block in Auto mode if backoff dropped rowsFor() to zero.
  [[nodiscard]] uint32_t selectRows(uint32_t committed, uint32_t rows) noexcept;
  // Feeds one full layer's timing into a chunk accumulator, calling observe() once all layers finish.
  void observeLayer(Chunk &chunk, const metal::HostStepTiming &timing) noexcept;
  // Feeds a completed host step's timing back into the Auto share controller.
  void observe(double appliedShare, const metal::HostStepTiming &timing) noexcept;

  // Runs the first `in.rows` rows on the pre-allocated worker pool.
  void run(const Rows &in);

private:
  struct Pool;
  std::unique_ptr<Pool> pool_;
  uint32_t threads_ = 1;
  bool adaptive_ = true;
  std::atomic<double> share_{0.0};
  std::atomic<uint32_t> zeroChunks_{0};
};

} // namespace splash::ops
