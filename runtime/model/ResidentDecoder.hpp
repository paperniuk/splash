#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/WeightMemory.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>

namespace splash::model {

// A single-lane resident target that owns its recurrent state and DSA KV cache.
// After preemption the engine replays the committed tokens, so no page alone is
// a reusable prompt.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr uint32_t maximumContext = NemoChonkModel::maximumContext;
  static constexpr uint32_t vocabulary = NemoChonkModel::vocabulary;

  [[nodiscard]] static uint64_t requiredBytes(uint32_t context, bool aneEnabled) noexcept {
    return NemoChonkModel::requiredBytes(context, aneEnabled);
  }
  [[nodiscard]] static uint32_t autoContext(uint64_t budgetBytes, bool aneEnabled) noexcept {
    return NemoChonkModel::autoContext(budgetBytes, aneEnabled);
  }
  [[nodiscard]] static bool aneRequested(bool neuralEngine) noexcept {
    const NemoChonkOptions opts = NemoChonkModel::optionsForServing(1, neuralEngine);
    return opts.aneMixer || opts.aneFfn;
  }

  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  bool aneEnabled);
  ~ResidentDecoder() override;

  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes, uint32_t pass,
                                        uint32_t passes) const override;
  [[nodiscard]] uint32_t prefillCommandBuffers() const noexcept override;
  [[nodiscard]] uint32_t prefillTailAlignment() const noexcept override;
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t, uint32_t, std::shared_ptr<const CompositeState>, bool,
                                             std::function<void()>) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::shared_ptr<StateReservation> reserveState(uint64_t, uint32_t, metal::AllocationFailure &) override { return {}; }
  std::shared_ptr<const CompositeState> snapshot(uint64_t) override { return {}; }
  uint64_t releaseIdleBuffer(bool) noexcept override { return 0; }
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                           std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] NemoAneStats aneStats() const { return model_.aneStats(); }
  [[nodiscard]] WeightMemory &weightMemory() noexcept { return model_.weightMemory(); }

  uint32_t pageCount() const noexcept override { return pages_; }
  uint32_t extentPages() const noexcept override { return pages_; }
  uint64_t bytesPerPage(kv::PageForm form) const noexcept override;
  metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override;
  void releaseExtent(uint32_t extent) override;
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;

private:
  struct Sequence;
  ModelTelemetry telemetry_;
  uint32_t pages_ = 0;
  bool allocated_ = false;
  NemoChonkModel model_;
  std::optional<uint64_t> active_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
};

} // namespace splash::model
