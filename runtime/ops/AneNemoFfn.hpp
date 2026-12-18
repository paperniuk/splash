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

// Per-layer specification for NemoChonk's FP16 ANE FFN channel split.
// Works uniformly for both MoE Shared Experts (intermediate=4096) and Dense FFNs
// (intermediate=12288) using a single compiled [blockCols, hidden] clamped-ReLU^2
// MIL program: GPU computes leading channels [0, gpuCols) via zero-copy views
// (up.rows + down.leadingInputs) while ANE computes trailing `aneBlocks * blockCols`
// channels concurrently.
struct NemoAneFfnLayer final {
  const Projection *up = nullptr;
  const Projection *down = nullptr;
  uint32_t aneBlocks = 0; // Trailing blocks of blockCols assigned to ANE (0..4)
};

class AneNemoFfn final {
public:
  static constexpr uint32_t kMaxBlocksPerLayer = 4;
  static constexpr uint32_t kMinimumFunctionRows = 256;
  static constexpr uint32_t kMaxJobsPerCommand = 256;
  static constexpr uint32_t kInFlightWindow = 16;

  struct Served final {
    uint64_t commands = 0;
    uint64_t evaluations = 0;
    double milliseconds = 0.0;
  };

  AneNemoFfn(metal::MetalBackend &backend, std::span<const NemoAneFfnLayer> layers, uint32_t blockCols,
             float reluClamp, uint32_t minimumRows, uint32_t maximumRows, std::function<bool()> interrupted = {});
  ~AneNemoFfn();
  AneNemoFfn(const AneNemoFfn &) = delete;
  AneNemoFfn &operator=(const AneNemoFfn &) = delete;

  [[nodiscard]] uint32_t hiddenSize() const noexcept { return hidden_; }
  [[nodiscard]] uint32_t blockCols() const noexcept { return blockCols_; }
  [[nodiscard]] uint32_t minimumRows() const noexcept { return minimumRows_; }
  [[nodiscard]] uint32_t maximumRows() const noexcept { return maximumRows_; }
  [[nodiscard]] uint32_t totalBlocks() const noexcept { return totalBlocks_; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] const Served &served() const noexcept { return served_; }
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

  [[nodiscard]] bool offloads(uint32_t rows) const;
  [[nodiscard]] bool offloadsLayer(uint32_t layer) const noexcept;
  [[nodiscard]] uint32_t gpuChannels(uint32_t layer) const noexcept { return layerSpecs_[layer].gpuCols; }
  [[nodiscard]] const Projection &gpuUp(uint32_t layer) const { return *layerSpecs_[layer].gpuUp; }
  [[nodiscard]] const Projection &gpuDown(uint32_t layer) const { return *layerSpecs_[layer].gpuDown; }

  bool begin();
  // Packs `normalized` [rows, hidden] BF16 + FP16 row scale, signals ANE, and opens hostBeside.
  void start(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized, uint32_t rows);
  // Joins ANE completion for `layer` and accumulates ANE partials directly into `dst` [rows, hidden] BF16.
  void join(metal::CommandGraph &graph, const metal::MetalBuffer &dst);

  [[nodiscard]] bool hasJobs() const noexcept { return !jobs_.empty(); }
  void enqueuePending();
  void cancelPending(const std::string &reason);
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});

private:
  struct LayerSpec final {
    uint32_t gpuCols = 0;
    uint32_t aneBlocks = 0;
    std::optional<Projection> gpuUp;
    std::optional<Projection> gpuDown;
  };

  struct BlockWeights final {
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
  };

  struct Window final {
    std::mutex mutex;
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

  void addJoin(metal::CommandGraph &graph, const ane::Surface &src, const metal::MetalBuffer &dst, uint32_t rows);
  void topUp(const std::shared_ptr<Window> &window, size_t count);
  void queue(const Job &job);
  void warnStopped();

  metal::MetalBackend &backend_;
  uint32_t hidden_ = 0;
  uint32_t blockCols_ = 0;
  float reluClamp_ = 16.0f;
  float outScale_ = 16.0f;
  uint32_t minimumRows_ = kMinimumFunctionRows;
  uint32_t maximumRows_ = 512;
  uint32_t totalBlocks_ = 0;
  uint32_t maxUsedSlots_ = 0;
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
  bool unfinished_ = false;
  bool warned_ = false;
  uint64_t allocatedBytes_ = 0;
  // Destroyed first: waits for any in-flight ANE evaluations before freeing surfaces/programs.
  ane::Handoff handoff_;
};

} // namespace splash::ops
