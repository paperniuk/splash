#pragma once

// Muse Glimmer 1.5 30B (meta-models/Muse-Glimmer-1.5-30B-GGUF and -NVFP4;
// GGUF architecture muse-glimmer, model type muse_glimmer_text):
//   - 52 dense sandwich-normed layers, hidden=6656, intermediate=19968,
//     vocab=202048 (untied), native context 1,048,576.
//   - Embedding output goes through unweighted RMSNorm(eps=1e-5) for the
//     target; its DFlash-2 assistant reads raw unnormed token embeddings.
//   - Every layer attends: 32Q / 2KV, head_dim=128, separate output gate
//     (packed interleaved with Q per head into attn-q), QK-norm with eps=1e-5
//     and constant q_norm=3.87 / k_norm=1.0.
//   - Hybrid SWA/Global NoPE pattern [SWA, SWA, SWA, Global]:
//     39 SWA layers (layer % 4 != 3, sliding_window=2048, RoPE theta=500000,
//     interleaved in GGUF / NeoX in safetensors), 13 Global NoPE layers
//     (layer % 4 == 3).
//   - Sandwich norms: pre-attn/pre-FFN/final use eps=1e-5; post-attn/post-FFN
//     use eps=1e-8 before residual addition.
//   - Output head applies logitScale = 0.19611613513818404 (1/sqrt(26)) then
//     tanh softcap = 20.0. Its DFlash-2 assistant applies neither.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

namespace splash::model {

struct GgufTargetPlan;
struct SafetensorsTargetPlan;
struct SparseRowStoreOptions;

inline constexpr uint64_t kMuseGlimmerSlidingLayers = [] {
  uint64_t mask = 0;
  for (uint32_t layer = 0; layer < 52; ++layer)
    if (layer % 4 != 3) mask |= uint64_t{1} << layer;
  return mask;
}();

inline constexpr uint64_t kMuseGlimmerUnrotatedLayers =
    ~kMuseGlimmerSlidingLayers & ((uint64_t{1} << 52) - 1);

struct MuseGlimmerLayout final : QwenHybridLayout {
  static constexpr bool flatConfig = false;
  static constexpr std::string_view modelType = "muse_glimmer_text";
  static constexpr std::string_view ggufArchitecture = "muse-glimmer";
  static constexpr double postNormEps = 1e-8;
  static constexpr float qkScaleFactor = 3.87F;

  constexpr MuseGlimmerLayout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .layers = 52,
                          .hiddenSize = 6656,
                          .vocabularySize = 202'048,
                          .packedFullWidth = 8704,
                          .attentionWidth = 4096,
                          .attentionQueryHeads = 32,
                          .attentionKvHeads = 2,
                          .attentionHeadDimension = 128,
                          .attentionGate = true,
                          .attentionSinks = false,
                          .float32NormsOnly = true,
                          .attentionNormMean = 2.435F,
                          .rmsNormEps = 1e-5,
                          .rotaryPairs = 64,
                          .rotaryTheta = 500'000.0F,
                          .slidingWindow = 2048,
                          .slidingLayers = kMuseGlimmerSlidingLayers,
                          .unrotatedLayers = kMuseGlimmerUnrotatedLayers,
                          .fullAttentionPeriod = 1,
                          .maskToken = 201'818,
                          .stopTokens = {200'001, 200'008},
                          .logitSoftcap = 20.0F,
                          .logitScale = 0.19611613513818404F,
                          .draftLogitFinish = false,
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 19'968,
                          .activations = ops::Int8Activations::Off,
                          .kvFormats = kv::kElementFormats | kv::formatBit(kv::Format::Fp8Full)},
                         "Muse-Glimmer-1.5-30B"} {}

  bool operator==(const MuseGlimmerLayout &) const = default;
};

struct MuseGlimmerLayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::NormWeights preFfnNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
  ops::NormWeights postFfnNorm;
};

using MuseGlimmerWeights = QwenTargetWeights<MuseGlimmerLayout, MuseGlimmerLayerWeights>;

[[nodiscard]] inline const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &) noexcept {
  return nullptr;
}

[[nodiscard]] inline std::optional<ops::SwiGluProjections> denseFfn(const MuseGlimmerLayerWeights &layer) noexcept {
  return ops::SwiGluProjections{&layer.gateProjection, &layer.upProjection, &layer.downProjection};
}

[[nodiscard]] MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                                        const QwenTargetFiles &files);

[[nodiscard]] GgufTargetPlan ggufTargetPlan(const MuseGlimmerLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const MuseGlimmerLayout &layout);

[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);

[[nodiscard]] SparseRowStoreOptions streamedTableRows(const MuseGlimmerLayout &layout);

} // namespace splash::model
