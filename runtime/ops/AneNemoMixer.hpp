#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Linear.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// Per-layer specification for NemoChonk's 16-bit FP16 ANE mixer offload.
// Both GDP qkvg [18432, 3072] (= 4 x [4608, 3072]) and DSA dsaQkv [4608, 3072]
// (= 1 x [4608, 3072]) share the exact [4608, 3072] block geometry, allowing a
// single compiled ANE MIL program to serve all offloaded blocks across the model.
struct NemoAneMixerLayer final {
  std::span<const QuantizedSegment> segments; // Contiguous plane segments covering qkvz or dsaQkv
  uint32_t dstStride = 0;                     // Packed row width, including any beta/alpha columns and padding
  uint32_t aneBlocks = 0;                     // Trailing blocks of blockWidth (4608) assigned to ANE (0..4)
  bool bf16Inputs = false;                    // Preserve the source projection's GPU activation precision
};

// Prefill-only Neural Engine offload for NemoChonk mixer projections.
// Chains 1..4 [blockWidth, hidden] FP16 matmul evaluations in ANE hardware per
// offloaded layer via MTLSharedEvent so the GPU concurrently executes Shortcut
// MoE and/or remaining GPU mixer slices with a single host join per layer.
class AneNemoMixer final {
public:
  static constexpr uint32_t kMaxBlocksPerLayer = 4;
  static constexpr uint32_t kMinimumFunctionRows = 256;
  static constexpr uint32_t kMaxJobsPerCommand = 256;
  // Keep at most 24 requests queued ahead in the ANE hardware ring (well below M1 Max's ~100 limit)
  // while staying ~6-8 layers ahead of GPU execution via sliding-window enqueue in hostBeside.
  static constexpr uint32_t kInFlightWindow = 24;

  struct Served final {
    uint64_t commands = 0;
    uint64_t evaluations = 0;
    double milliseconds = 0.0;
  };

  [[nodiscard]] static std::optional<std::string> unavailable();

  AneNemoMixer(metal::MetalBackend &backend, std::span<const NemoAneMixerLayer> layers, uint32_t blockWidth,
               uint32_t minimumRows, uint32_t maximumRows, std::function<bool()> interrupted = {});
  ~AneNemoMixer();
  AneNemoMixer(const AneNemoMixer &) = delete;
  AneNemoMixer &operator=(const AneNemoMixer &) = delete;

  [[nodiscard]] uint32_t hiddenSize() const noexcept { return hidden_; }
  [[nodiscard]] uint32_t blockWidth() const noexcept { return blockWidth_; }
  [[nodiscard]] uint32_t minimumRows() const noexcept { return minimumRows_; }
  [[nodiscard]] uint32_t maximumRows() const noexcept { return maximumRows_; }
  [[nodiscard]] uint32_t totalBlocks() const noexcept { return totalBlocks_; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] const Served &served() const noexcept { return served_; }
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

  // Keep the split and the image views. Restore only after the original images are back.
  [[nodiscard]] bool release();
  void restore(const metal::AllocationAdmission &admit = metal::admittedWithin) noexcept;

  [[nodiscard]] bool offloads(uint32_t rows) const;
  [[nodiscard]] bool offloadsLayer(uint32_t layer) const noexcept;
  // Remaining leading columns of qkvg/dsaQkv for GPU execution, if any.
  [[nodiscard]] const std::optional<Projection> &gpuProjection(uint32_t layer) const noexcept {
    return layerSpecs_[layer].gpuProj;
  }

  bool begin();
  // Packs `normalized` [rows, hidden] BF16, signals ANE to execute all offloaded
  // blocks of `layer` back-to-back, and opens a hostBeside overlap region.
  void start(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized, uint32_t rows);
  // Joins ANE completion for `layer` and unpacks all offloaded blocks into `dst`.
  void join(metal::CommandGraph &graph, const metal::MetalBuffer &dst);

  [[nodiscard]] bool hasJobs() const noexcept { return !jobs_.empty(); }
  void enqueuePending();
  void cancelPending(const std::string &reason);
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});

private:
  struct LayerSpec final {
    std::vector<QuantizedSegment> segments;
    uint32_t dstStride = 0;
    uint32_t aneBlocks = 0;
    uint32_t aneStartCol = 0;
    std::optional<Projection> gpuProj;
  };

  struct Job final {
    uint32_t evalIndex = 0;
    uint32_t layer = 0;
    uint32_t slot = 0;
    uint32_t rows = 0;
    uint64_t ready = 0;
    uint64_t done = 0;
  };

  struct Pending final {
    uint32_t layer = 0;
    uint32_t rows = 0;
  };

  struct Window final {
    explicit Window(AneNemoMixer *owner) : owner(owner) {}
    void topUp(size_t count);

    // A host step can outlive a failed submission. Its only access to the mixer
    // is under this lock, until cancellation or destruction detaches it.
    std::mutex mutex;
    AneNemoMixer *owner;
    std::vector<Job> jobs;
    size_t cursor = 0;
  };

  struct Memory final {
    metal::MetalBuffer sxF32;
    metal::MetalBuffer status;
    metal::MetalBuffer permits;
    metal::MetalBuffer permit;
    ane::Surface input;
    std::array<ane::Surface, kMaxBlocksPerLayer> outputs;
  };

  void addUnpack(metal::CommandGraph &graph, const ane::Surface &src, const metal::MetalBuffer &dst, uint32_t rows,
                 uint32_t dstStride, uint32_t dstOffset);
  void allocate(ane::Program::Limits limits);
  void clearAllocations() noexcept;
  void detachWindow() noexcept;
  void queue(const Job &job);
  void warnStopped();

  metal::MetalBackend &backend_;
  std::function<bool()> interrupted_;
  uint32_t hidden_ = 0;
  uint32_t blockWidth_ = 0;
  uint32_t minimumRows_ = kMinimumFunctionRows;
  uint32_t maximumRows_ = 512;
  uint32_t totalBlocks_ = 0;
  uint32_t maxUsedSlots_ = 0;
  std::vector<uint32_t> functionRows_;
  std::vector<LayerSpec> layerSpecs_;
  Memory memory_;
  // layerWeights_[layer][slot] for slot in 0..aneBlocks-1
  std::vector<std::vector<ane::Surface>> layerWeights_;
  std::unique_ptr<ane::Program> program_;
  // bindings_[evalIndex][layer][slot]
  std::vector<std::vector<std::vector<ane::Program::Binding>>> bindings_;

  std::vector<Job> jobs_;
  std::shared_ptr<Window> window_;
  std::optional<Pending> pending_;
  uint32_t joined_ = 0;
  uint32_t committedEvaluations_ = 0;
  uint32_t committedRows_ = 0;
  uint32_t committedFuncRows_ = 0;
  Served served_;
  bool unfinished_ = false;
  bool warned_ = false;
  uint64_t allocatedBytes_ = 0;
  uint64_t releasedBytes_ = 0;
  // Destroyed first: waits for any in-flight ANE evaluations before freeing surfaces/programs.
  ane::Handoff handoff_;
};

} // namespace splash::ops
