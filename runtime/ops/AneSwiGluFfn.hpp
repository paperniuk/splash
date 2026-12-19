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

// Prefill-only FP16 Neural Engine channel split for dense SwiGLU FFN layers
// (such as Muse Glimmer 1.5, hidden=6656, intermediate=19968):
//   - GPU runs leading channels [0, gpuCols) via zero-copy views
//     (gate.rows, up.rows, down.leadingInputs).
//   - ANE concurrently computes trailing `blocks * blockCols` channels via a
//     single shared FP16 MIL program using scaled tanh-SiLU:
//       x = X / sx  in [-1, 1]
//       g0 = wg @ x, u0 = wu @ x
//       sd = (0.5 * g0) * (1 + tanh(0.5 * (g0 * sx)))  == silu(W_g X) / sx
//       h  = sd * u0                                   == silu(W_g X) * (W_u X) / sx^2
//       y  = wd @ h
//   - GPU join adds float(y) * (sx * sx) into `dst` [rows, hidden] BF16.
// The join runs before the sandwich norm and residual addition.
class AneSwiGluFfn final {
public:
  static constexpr uint32_t kMaxBlocksPerLayer = 8;
  static constexpr uint32_t kMinimumFunctionRows = 256;
  static constexpr uint32_t kDefaultBlocks = 2;
  static constexpr uint32_t kDefaultBlockCols = 3584;
  static constexpr uint32_t kDefaultMinimumRows = 256;
  static constexpr uint32_t kDefaultAdaptiveRows = 768;
  static constexpr uint32_t kMaxJobsPerCommand = 512;
  static constexpr uint32_t kInFlightWindow = 16;

  struct Served final {
    uint64_t commands = 0;
    uint64_t evaluations = 0;
    double milliseconds = 0.0;
  };

  [[nodiscard]] static bool configuredEnabled() noexcept;
  [[nodiscard]] static uint32_t configuredBlocks() noexcept;
  [[nodiscard]] static uint32_t configuredBlockCols() noexcept;
  [[nodiscard]] static uint32_t configuredMinimumRows() noexcept;
  [[nodiscard]] static uint32_t configuredMaximumRows() noexcept;
  [[nodiscard]] static const char *unsupported(std::span<const SwiGluProjections> layers, uint32_t blocks,
                                               uint32_t blockCols) noexcept;
  [[nodiscard]] static uint64_t plannedBytes(std::span<const SwiGluProjections> layers, uint32_t blocks,
                                             uint32_t blockCols, uint32_t maximumRows);

  AneSwiGluFfn(metal::MetalBackend &backend, std::span<const SwiGluProjections> layers, uint32_t blocks,
               uint32_t blockCols, uint32_t minimumRows, uint32_t maximumRows,
               std::function<bool()> interrupted = {});
  ~AneSwiGluFfn();
  AneSwiGluFfn(const AneSwiGluFfn &) = delete;
  AneSwiGluFfn &operator=(const AneSwiGluFfn &) = delete;

  [[nodiscard]] uint32_t hiddenSize() const noexcept { return hidden_; }
  [[nodiscard]] uint32_t intermediateSize() const noexcept { return intermediate_; }
  [[nodiscard]] uint32_t blocks() const noexcept { return blocks_; }
  [[nodiscard]] uint32_t blockCols() const noexcept { return blockCols_; }
  [[nodiscard]] uint32_t aneChannels() const noexcept { return blocks_ * blockCols_; }
  [[nodiscard]] uint32_t gpuChannels() const noexcept { return gpuCols_; }
  [[nodiscard]] uint32_t sharePercent() const noexcept {
    return intermediate_ ? (aneChannels() * 100u + intermediate_ / 2u) / intermediate_ : 0u;
  }
  [[nodiscard]] uint32_t minimumRows() const noexcept { return minimumRows_; }
  [[nodiscard]] uint32_t maximumRows() const noexcept { return maximumRows_; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] const Served &served() const noexcept { return served_; }
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }
  [[nodiscard]] bool commandActive() const noexcept { return commandActive_; }

  [[nodiscard]] bool offloads(uint32_t rows) const;
  [[nodiscard]] bool offloadsLayer(uint32_t layer) const noexcept { return layer < layerSpecs_.size(); }
  [[nodiscard]] uint32_t activeBlocks(uint32_t rows) const noexcept {
    if (blocks_ > 1u && adaptiveRows_ > 0u && rows <= adaptiveRows_) return 1u;
    return blocks_;
  }
  [[nodiscard]] const Projection &gpuGate(uint32_t layer, uint32_t active) const {
    return layerSpecs_[layer].gpuGate.at(active - 1u);
  }
  [[nodiscard]] const Projection &gpuUp(uint32_t layer, uint32_t active) const {
    return layerSpecs_[layer].gpuUp.at(active - 1u);
  }
  [[nodiscard]] const Projection &gpuDown(uint32_t layer, uint32_t active) const {
    return layerSpecs_[layer].gpuDown.at(active - 1u);
  }

  bool begin();
  void start(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized, uint32_t rows);
  void join(metal::CommandGraph &graph, const metal::MetalBuffer &dst);

  [[nodiscard]] bool hasJobs() const noexcept { return !jobs_.empty(); }
  void enqueuePending();
  void cancelPending(const std::string &reason);
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});

  // Between commands, drop the FP16 copies and unload the program. Restore
  // only after the model images are resident again. A failure leaves the GPU alone.
  [[nodiscard]] bool release();
  void restore(const metal::AllocationAdmission &admit) noexcept;

private:
  struct LayerSpec final {
    // Original model image views for dequantization. The constructor's
    // SwiGluProjections and the Projection objects they point to can go away.
    QuantizedSegment gate, up, down;
    // Indexed by (activeBlocks - 1): covers leading [0, intermediate - activeBlocks * blockCols).
    std::vector<Projection> gpuGate;
    std::vector<Projection> gpuUp;
    std::vector<Projection> gpuDown;
  };

  struct BlockWeights final {
    ane::Surface wg; // [blockCols, hidden] FP16
    ane::Surface wu; // [blockCols, hidden] FP16
    ane::Surface wd; // [hidden, blockCols] FP16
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
    uint32_t active = 0;
  };

  // A host step may outlive a partially committed command. Top up under
  // the same lock that detaches the split before releasing its bindings.
  struct Window final {
    explicit Window(AneSwiGluFfn &split) : owner(&split) {}
    void topUp(size_t count);
    std::mutex mutex;
    AneSwiGluFfn *owner;
    std::vector<Job> jobs;
    size_t cursor = 0;
  };

  struct Memory final {
    metal::MetalBuffer sxF32;
    metal::MetalBuffer status;
    metal::MetalBuffer permits;
    metal::MetalBuffer permit;
    ane::Surface input;
    ane::Surface sxFp16;
    std::array<ane::Surface, kMaxBlocksPerLayer> outputs;
  };

  void allocate(std::function<bool()> interrupted = {});
  void clearMemory() noexcept;
  void addJoin(metal::CommandGraph &graph, const ane::Surface &src, const metal::MetalBuffer &dst, uint32_t rows);
  void detachWindow() noexcept;
  void queue(const Job &job);
  void warnStopped();

  metal::MetalBackend &backend_;
  uint32_t hidden_ = 0;
  uint32_t intermediate_ = 0;
  uint32_t blocks_ = 0;
  uint32_t blockCols_ = 0;
  uint32_t gpuCols_ = 0;
  uint32_t minimumRows_ = kDefaultMinimumRows;
  uint32_t maximumRows_ = SPLASH_PREFILL_TOKEN_BUDGET;
  uint32_t adaptiveRows_ = kDefaultAdaptiveRows;
  std::vector<uint32_t> functionRows_;
  std::vector<LayerSpec> layerSpecs_;
  Memory memory_;
  std::vector<std::vector<BlockWeights>> layerWeights_;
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
  bool commandActive_ = false;
  bool unfinished_ = false;
  bool released_ = false;
  bool warned_ = false;
  uint64_t allocatedBytes_ = 0;
  uint64_t restoreBytes_ = 0;
  // Destroyed first: waits for in-flight ANE evaluations before freeing surfaces/program.
  ane::Handoff handoff_;
};

} // namespace splash::ops
