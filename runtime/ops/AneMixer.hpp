#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "ops/Linear.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// One gate per eligible prefill layer. GDN packs [QKV, z, beta/alpha]. Attention packs
// [Q and gate interleaved by head, K, V]. The GPU keeps all columns except z or gate.
class AneMixer final {
public:
  struct Layer {
    const Projection *input;
    uint32_t head; // Zero for GDN, the attention head width otherwise.
  };
  static constexpr uint32_t kMinimumRows = 256;
  static constexpr uint32_t kMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
  struct Served {
    uint64_t commands = 0, evaluations = 0, reruns = 0;
    double milliseconds = 0;
  };

  [[nodiscard]] static bool enabled(const DeviceCapabilities &device, bool aneEnabled) noexcept;
  [[nodiscard]] static const char *unsupported(std::span<const Layer> layers);
  [[nodiscard]] static uint64_t plannedBytes(std::span<const Layer> layers);

  AneMixer(metal::MetalBackend &backend, std::span<const Layer> layers, std::function<bool()> interrupted);
  AneMixer(const AneMixer &) = delete;
  AneMixer &operator=(const AneMixer &) = delete;

  // One whole, single-chunk prefill. No surfaces are reused between commands until finish().
  [[nodiscard]] bool begin(uint32_t rows);
  // The returned function finishes the packed projection. Call it once while building this graph,
  // just before the first dispatch that reads the gate columns.
  [[nodiscard]] std::function<void()> addInput(metal::CommandGraph &graph, uint32_t layer, const Linear &linear,
                                                const LinearBuffers &buffers, const LinearPlan &plan);
  // Only the pipeline warmup builds a graph without submitting it.
  void discardPreparation() noexcept { command_.reset(); }
  [[nodiscard]] bool finish();
  [[nodiscard]] bool release();
  void restore(const metal::AllocationAdmission &admit) noexcept;

  [[nodiscard]] bool retired() const { return handoff_->retired(); }
  [[nodiscard]] std::string reason() const { return handoff_->reason(); }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] const Served &served() const noexcept { return served_; }

private:
  struct Gate {
    QuantizedSegment weights;
    uint32_t head, stride;
    std::vector<Projection> gpu;
  };
  struct Memory {
    metal::MetalBuffer scales, status, permits;
    ane::Surface input, output;
    std::vector<ane::Surface> weights;
    std::vector<std::vector<ane::Program::Binding>> bindings;
  };
  struct Command {
    uint32_t encoded = 0, evaluations = 0;
    AwakeClock::duration elapsed{};
  };

  void allocate(std::function<bool()> interrupted = {});
  void stop(std::string reason);

  metal::MetalBackend &backend_;
  uint32_t hidden_ = 0, width_ = 0;
  std::vector<Gate> gates_;
  Memory memory_;
  std::shared_ptr<ane::Program> program_;
  std::shared_ptr<ane::Handoff> handoff_;
  std::shared_ptr<Command> command_;
  uint64_t allocatedBytes_ = 0, restoreBytes_ = 0;
  Served served_;
};

} // namespace splash::ops
