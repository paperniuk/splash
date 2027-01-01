#pragma once

// A step runs a weight layer per entry of its schedule. A lane's auxiliary state is its convolutions' state.

#include "model/Inkling2LoopSteps.hpp"
#include "model/QwenTarget.hpp"
#include "ops/CpuRelativeAttention.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RelativeAttention.hpp"
#include "ops/ShortConvolution.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class Inkling2LoopTarget final : public QwenTarget {
public:
  Inkling2LoopTarget(const Inkling2LoopWeights &weights, const QwenTargetGeometry &geometry,
                     metal::MetalBackend &backend, const ops::ExecutionPlans &operators, uint32_t prefillChunks,
                     ops::CpuAttentionSetting cpuAttention = {});

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> scratchBuffers() const override;
  void writeScratchConstants() override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  // The token table's rows through its norm, in place.
  void addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                         uint32_t rows) const override;
  // Each lane's convolution state after its accepted path.
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;
  [[nodiscard]] bool foldsState() const noexcept override { return true; }
  // The state after the first `rows` rows of the accepted path, into the cached cell's auxiliary state.
  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override;
  void addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                       const ops::LaneTable &pageTables, std::span<const uint32_t> committed, uint32_t laneRows,
                       const metal::MetalBuffer &paths) const override;

private:
  // QwenTarget::addPrefillLayers drives the members below; its "layer" is an application.
  friend class QwenTarget;

  struct PrefillStep : QwenTarget::PrefillStep {
    Inkling2LoopScratch scratch{};
    std::optional<ops::RelativeAttentionPlan> fullAttention{};
    std::optional<ops::RelativeAttentionPlan> slidingAttention{};
    // Leading rows of a full layer's attention handled on the CPU (AMX), with
    // the GPU's matching skip-plan and retained KV host extents.
    uint32_t cpuRows = 0;
    std::optional<ops::RelativeAttentionPlan> cpuAttention{};
    std::shared_ptr<const std::vector<kv::HostExtent>> hostExtents{};
    std::shared_ptr<ops::CpuRelativeAttention::Chunk> cpuChunk{};
  };

  // Also runs the first application's input: the embedding through the table's norm.
  void addPrefillBegin(PrefillStep &step) const;
  void addPrefillLayer(PrefillStep &step, uint32_t application) const;
  // Every pass of a loop layer loads its block again.
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t application) const;
  // A decode step's MoE combine runs the FFN's convolution.
  void addPrefillExperts(PrefillStep &step, uint32_t application) const;
  void addPrefillLayerEnd(PrefillStep &step, uint32_t application) const;
  [[nodiscard]] ops::ShortConvBuffers ffnConvolution(const PrefillStep &step, uint32_t application) const;
  // The final mix and output norm; the draft captures its rows at id applications().
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  [[nodiscard]] metal::MetalBuffer rows(const PrefillStep &step, Inkling2LoopRows where) const;
  // Before a pass restarts: moves the block states the pass before pushed into that pass's planes.
  void addRestart(const PrefillStep &step) const;
  void planRelativeAttention(PrefillStep &step) const;
  // Normalized q, k and v inputs; k and v are q's rows where the three are one row.
  [[nodiscard]] std::array<metal::MetalBuffer, 3> addMixerInputs(PrefillStep &step, uint32_t application,
                                                                metal::MetalBuffer input) const;
  // The application's attention of its normalized inputs into
  // buffers.attentionOutput, its output projection's rows. `Adapted` adds the
  // LoRA deltas of its layer's q, k, v and output projections; the stock
  // instantiation has none of that code. The constructor picks one for every
  // application (attention_).
  template <bool Adapted>
  void addAttention(PrefillStep &step, uint32_t application, const std::array<metal::MetalBuffer, 3> &inputs) const;
  [[nodiscard]] bool cpuTakesRows(const PrefillStep &step, uint32_t kvLayer,
                                  const ops::RelativeAttentionWeights &weights, ops::LinearInput input) const;
  [[nodiscard]] ops::PreparedInput addCpuAttention(
      PrefillStep &step, uint32_t kvLayer, const ops::RelativeAttentionWeights &weights,
      const std::function<ops::PreparedInput(const ops::RelativeAttentionPlan &)> &attend) const;
  // One projection's LoRA delta, added to `output`'s columns [column, column + to)
  // of rows `stride` wide from `input`'s rows of `from` values, through the
  // step's low-rank scratch; nothing where the layer has no adapter for it.
  void addAdapter(const PrefillStep &step, const std::optional<Inkling2LoopLora> &adapter,
                  const metal::MetalBuffer &input, const metal::MetalBuffer &output, uint32_t from, uint32_t to,
                  uint32_t stride, uint32_t column = 0) const;
  // One of an application's message gates: `message` (0 to 3: q, k, v, FFN)
  // of its fp32 mix rows, query `input`'s, by its message, into `output`
  // through `norm`.
  struct Gate final {
    uint32_t message = 0;
    uint32_t input = 0;
    ops::NormWeights norm;
    metal::MetalBuffer output;
  };
  void addGates(const PrefillStep &step, uint32_t application, uint32_t queries, std::span<const Gate> gates) const;
  [[nodiscard]] static std::vector<ops::ShortConvCapture> convolutionCaptures(const PrefillStep &step);
  [[nodiscard]] ops::ShortConvState convolutionState(uint32_t application, Inkling2LoopConvolution convolution) const;
  // What a decode step's mix or combine convolves in its own dispatch.
  [[nodiscard]] ops::ShortConvVerify stepConvolution(const PrefillStep &step, uint32_t application,
                                                     Inkling2LoopConvolution convolution,
                                                     const ops::ShortConvBuffers &buffers) const;
  // Prompt chunks only.
  void addPromptConvolution(const PrefillStep &step, uint32_t application, Inkling2LoopConvolution convolution,
                            const ops::ShortConvBuffers &buffers, ops::ShortConvOutput output) const;

  const Inkling2LoopWeights &weights_;
  Inkling2LoopSchedule schedule_;
  Inkling2LoopSteps steps_;
  // Non-null only on Apple7/8 INT8 KV when CPU attention is enabled.
  std::shared_ptr<ops::CpuRelativeAttention> cpuAttention_;
  // Key and value projections side by side, for decode steps where one row feeds both.
  std::vector<std::optional<ops::Projection>> keyValues_;
  // The attention every application runs, chosen once by whether the weights
  // carry an adapter (Inkling2LoopWeights::loraRank).
  void (Inkling2LoopTarget::*attention_)(PrefillStep &, uint32_t, const std::array<metal::MetalBuffer, 3> &) const;
};

} // namespace splash::model
