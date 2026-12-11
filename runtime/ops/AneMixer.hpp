#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/Linear.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// One layer's mixer input projections eligible for 16-bit FP16 ANE offload.
// GDN layers offload V (half of gdn-qkv, when split=true) and gdn-z.
// Full-attention layers offload Q (half of attn-q, when split=true) and
// attn_output_gate (the other half of attn-q).
struct MixerOffloadLayer final {
  bool fullAttention = false;
  uint32_t packedWidth = 0;
  uint32_t headDimension = 0;
  const QuantizedSegment *gdnQkv = nullptr;
  const QuantizedSegment *gdnZ = nullptr;
  const QuantizedSegment *gdnAb = nullptr;
  const QuantizedSegment *attnQ = nullptr;
  const QuantizedSegment *attnK = nullptr;
  const QuantizedSegment *attnV = nullptr;
};

// Prefill-only Neural Engine offload of GDN and gated full-attention
// mixer projections. All layers share one [M, H] x [H, W]
// FP16 matmul MIL program over resident FP16 IOSurface weight matrices.
//
// On Qwen4-35B, split mode chains two evaluations on the same packed input:
//   - GDN:  Eval A = V [4096, 2048], Eval B = z [4096, 2048]
//   - Attn: Eval A = Q [4096, 2048], Eval B = gate [4096, 2048]
// Without the split, only Eval B (z / gate) runs on the ANE.
class AneMixer final {
public:
  static constexpr uint32_t kMinimumFunctionRows = 256;
  static constexpr uint32_t kDefaultMinimumRows = 640;
  static constexpr uint32_t kMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
  static constexpr uint32_t kMostInFlight = 127;

  struct Served final {
    uint64_t commands = 0;
    uint64_t evaluations = 0;
    double milliseconds = 0.0;
  };

  [[nodiscard]] static bool configuredEnabled() noexcept;
  [[nodiscard]] static bool configuredSplit() noexcept;
  [[nodiscard]] static uint32_t configuredMinimumRows() noexcept;
  [[nodiscard]] static const char *unsupported(std::span<const MixerOffloadLayer> layers, bool split) noexcept;
  [[nodiscard]] static uint64_t plannedBytes(std::span<const MixerOffloadLayer> layers, bool split);

  AneMixer(metal::MetalBackend &backend, std::span<const MixerOffloadLayer> layers, bool split, uint32_t minimumRows,
           std::function<bool()> interrupted);
  AneMixer(const AneMixer &) = delete;
  AneMixer &operator=(const AneMixer &) = delete;

  [[nodiscard]] bool split() const noexcept { return split_; }
  [[nodiscard]] uint32_t minimumRows() const noexcept { return minimumRows_; }
  [[nodiscard]] uint32_t layers() const noexcept { return static_cast<uint32_t>(layerSpecs_.size()); }
  [[nodiscard]] uint32_t hiddenSize() const noexcept { return hidden_; }
  [[nodiscard]] uint32_t gateWidth() const noexcept { return gateWidth_; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] const Served &served() const noexcept { return served_; }
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

  [[nodiscard]] bool active() const noexcept { return pending_.has_value(); }
  // GPU passes for the active layer's remaining columns, in the packed
  // layout of the original input projection.
  [[nodiscard]] std::span<const Projection> activeGpuProjections() const { return gpuProjections_.at(pending_->layer); }

  [[nodiscard]] bool offloads(uint32_t rows) const;

  bool begin();
  // Packs `normalized` [rows, hidden] BF16 for `layer`, signals ANE, and
  // schedules Eval A (if split) chained into Eval B.
  void start(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized, uint32_t rows);
  // Waits for Eval A (GDN V / Attn Q) and unpacks it into `packed`. No-op when
  // !split().
  void joinFirst(metal::CommandGraph &graph, const metal::MetalBuffer &packed);
  // Waits for Eval B (GDN z / Attn gate) and unpacks it into `packed`.
  void joinSecond(metal::CommandGraph &graph, const metal::MetalBuffer &packed);

  [[nodiscard]] bool hasJobs() const noexcept { return !jobs_.empty(); }
  void enqueuePending();
  void cancelPending(const std::string &reason);
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});

  [[nodiscard]] bool release();
  void restore(const metal::AllocationAdmission &admit) noexcept;

private:
  struct LayerSpec final {
    bool fullAttention = false;
    uint32_t packedWidth = 0;
    uint32_t headDimension = 0;
    // Views into the original model images survive an idle release. Rebuild
    // the FP16 weights only after those images have been restored.
    QuantizedSegment first, gate;
  };

  struct LayerWeights final {
    ane::Surface wA; // GDN V or Attn Q (only when split_)
    ane::Surface wB; // GDN z or Attn gate
  };

  struct Job final {
    uint32_t evalIndex = 0;
    uint32_t layer = 0;
    bool second = false;
    uint32_t rows = 0;
    uint64_t ready = 0;
    uint64_t done = 0;
  };

  struct Pending final {
    uint32_t layer = 0;
    uint32_t rows = 0;
    uint64_t doneB = 0;
    bool firstJoined = false;
  };

  struct Memory final {
    metal::MetalBuffer sxF32;
    metal::MetalBuffer status;
    metal::MetalBuffer permits;
    metal::MetalBuffer permit;
    ane::Surface input;
    ane::Surface outputA;
    ane::Surface outputB;
  };

  void allocate(std::function<bool()> interrupted = {});
  void clearMemory() noexcept;
  void overlap(metal::CommandGraph &graph, uint64_t ready, uint64_t done);
  void addUnpack(metal::CommandGraph &graph, const ane::Surface &src, const metal::MetalBuffer &dst, uint32_t rows,
                 uint32_t dstStride, uint32_t dstOffset, uint32_t blockCols, uint32_t blockStride);
  void queue(const Job &job);
  void warnStopped();

  metal::MetalBackend &backend_;
  bool split_ = true;
  uint32_t hidden_ = 0;
  uint32_t gateWidth_ = 0;
  uint32_t minimumRows_ = kDefaultMinimumRows;
  std::vector<uint32_t> functionRows_;
  std::vector<LayerSpec> layerSpecs_;
  std::vector<std::vector<Projection>> gpuProjections_;
  Memory memory_;
  std::vector<LayerWeights> layerWeights_;
  std::unique_ptr<ane::Program> program_;
  // bindingsA_[eval][layer], bindingsB_[eval][layer]
  std::vector<std::vector<ane::Program::Binding>> bindingsA_;
  std::vector<std::vector<ane::Program::Binding>> bindingsB_;

  std::vector<Job> jobs_;
  std::optional<Pending> pending_;
  uint32_t joined_ = 0;
  uint32_t committedEvaluations_ = 0;
  uint32_t committedRows_ = 0;
  uint32_t committedFuncRows_ = 0;
  Served served_;
  bool unfinished_ = false;
  bool released_ = false;
  bool warned_ = false;
  uint64_t allocatedBytes_ = 0;
  uint64_t restoreBytes_ = 0;
  // Destroyed first: waits for any in-flight ANE evaluations before freeing surfaces/programs.
  ane::Handoff handoff_;
};

} // namespace splash::ops
