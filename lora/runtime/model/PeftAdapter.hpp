#pragma once

#include "model/QwenHybridLayout.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/GgufFile.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <compare>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

// Logical PEFT projection, independent of Splash's fused weight images and
// the physical slot that currently holds a routed expert.
enum class PeftProjection : uint8_t {
  AttentionQ, AttentionK, AttentionV, AttentionOutput,
  GdnQkv, GdnZ, GdnB, GdnA, GdnOutput,
  TokenEmbedding, OutputHead, Router, DenseGate, DenseUp, DenseDown,
  ExpertGate, ExpertUp, ExpertDown, ExpertGateUp,
  SharedGate, SharedUp, SharedDown, SharedScalarGate,
  HyperAttentionDown, HyperAttentionUp, HyperFfnDown, HyperFfnUp,
  HyperFinalDown, HyperFinalUp, QsaQuery, QsaKey, PleKey, PleValue,
  VisionPatch, VisionQkv, VisionAttentionOutput, VisionMlpUp, VisionMlpDown,
  VisionMergerUp, VisionMergerDown,
};

[[nodiscard]] inline bool isVisionProjection(PeftProjection projection) noexcept {
  return projection >= PeftProjection::VisionPatch;
}

[[nodiscard]] inline bool isDenseFfnProjection(PeftProjection projection) noexcept {
  return projection == PeftProjection::DenseGate || projection == PeftProjection::DenseUp ||
         projection == PeftProjection::DenseDown;
}

enum class AdapterSourceFormat : uint8_t { PeftSafetensors, Gguf, MlxSafetensors };
enum class PackedExpertLayout : uint8_t { None, FlatPeft, ExpertMajor };
enum class AdapterNorm : uint8_t {
  MixerInput, PostAttention, AttentionQuery, AttentionKey, GdnOutput, Final,
  HyperAttention, HyperFfn, HyperFinal, IndexerQuery, IndexerKey,
  PleKey, PleQuery, PleConvolution,
};

struct AdapterNormKey final {
  uint32_t layer = 0; // target.layers for the final norm
  AdapterNorm kind{};
  auto operator<=>(const AdapterNormKey &) const = default;
};

enum class AdapterVector : uint8_t {
  PleConvolution, GdnConvolution, GdnDecay, GdnTimeBias, SharedScalarGate,
  HyperAttentionInject, HyperFfnInject,
};
struct AdapterVectorKey final {
  uint32_t layer = 0;
  AdapterVector kind{};
  auto operator<=>(const AdapterVectorKey &) const = default;
};

enum class VisionSavedTensor : uint8_t {
  PatchWeight, PatchBias, QkvWeight, QkvBias,
  AttentionOutputWeight, AttentionOutputBias, MlpUpWeight, MlpUpBias,
  MlpDownWeight, MlpDownBias, MergerUpWeight, MergerUpBias,
  MergerDownWeight, MergerDownBias, Norm1Weight, Norm1Bias,
  Norm2Weight, Norm2Bias, MergerNormWeight, MergerNormBias,
};
struct VisionSavedKey final {
  uint32_t block = 0; // vision depth for patch and merger tensors
  VisionSavedTensor kind{};
  auto operator<=>(const VisionSavedKey &) const = default;
};

[[nodiscard]] inline uint64_t visionSavedPhysicalElements(
    VisionSavedKey key, const SourceTensor &tensor, const ops::VisionLayout &layout) noexcept {
  if (key.kind == VisionSavedTensor::MlpUpWeight)
    return uint64_t{layout.paddedIntermediateSize} * layout.hiddenSize;
  if (key.kind == VisionSavedTensor::MlpDownWeight)
    return uint64_t{layout.hiddenSize} * layout.paddedIntermediateSize;
  if (key.kind == VisionSavedTensor::MlpUpBias)
    return layout.paddedIntermediateSize;
  return tensor.bytes / (tensor.dtype == "F32" ? 4 : 2);
}

[[nodiscard]] inline uint32_t adapterVectorElementBytes(AdapterVector kind) noexcept {
  return kind == AdapterVector::GdnConvolution || kind == AdapterVector::GdnTimeBias ? 2 : 4;
}

struct PeftKey final {
  uint32_t layer = 0;
  PeftProjection projection{};
  uint32_t expert = 0; // logical ID; zero for non-expert projections
  auto operator<=>(const PeftKey &) const = default;
};

struct PeftPair final {
  PeftKey key;
  const SourceTensor *a = nullptr;
  const SourceTensor *b = nullptr;
  uint32_t rank = 0;
  uint32_t input = 0;
  uint32_t output = 0;
  float scale = 0;
  std::string module;
  bool transposeA = false;
  bool transposeB = false;
  PackedExpertLayout packedLayout = PackedExpertLayout::None;
  uint32_t packedExperts = 0;
  uint32_t blockDiagonalA = 1;
  uint32_t blockDiagonalB = 1;
  const SourceTensor *loraBias = nullptr;
  const SourceTensor *baseBias = nullptr;
  const SourceTensor *magnitude = nullptr;
  bool embeddingDoraPerToken = false; // MLX DoRA uses a magnitude for each token row
  uint32_t qaloraGroupSize = 0; // 0 for ordinary LoRA, otherwise pooled input group width
};

// Small dense projections use the fused kernel even for one decode row.
// Embeddings have their own gather kernel; routed experts always stage rank
// products when factors are present.
[[nodiscard]] inline bool adapterPairNeedsScratch(const PeftPair &pair) noexcept {
  if (!pair.rank || pair.key.projection == PeftProjection::TokenEmbedding) return false;
  switch (pair.key.projection) {
    case PeftProjection::ExpertGate: case PeftProjection::ExpertUp:
    case PeftProjection::ExpertDown: case PeftProjection::ExpertGateUp:
    case PeftProjection::SharedGate: case PeftProjection::SharedUp:
    case PeftProjection::SharedDown:
      return true;
    default:
      return pair.rank > 32 || pair.input > 512 || pair.output > 512;
  }
}

// Fused expert gate/up needs both rank products until the shared epilogue.
[[nodiscard]] inline uint32_t adapterScratchPlanes(std::span<const PeftPair> pairs) noexcept {
  for (const PeftPair &pair : pairs) {
    if (!pair.rank) continue;
    switch (pair.key.projection) {
      case PeftProjection::ExpertGate: case PeftProjection::ExpertUp:
      case PeftProjection::ExpertGateUp: case PeftProjection::SharedGate:
      case PeftProjection::SharedUp:
        return 2;
      default: break;
    }
  }
  return 1;
}

// Read a saved factor into its canonical row-major layout. Linear projections
// use [rank,input] / [output,rank]; embeddings use [vocabulary,rank] /
// [rank,hidden]. MLX-LM stores opposite 2D orientations.
void readAdapterFactor(const SourceTensor &tensor, bool transpose, std::span<uint8_t> destination);
// Read PEFT's [output, rank, expert] B directly into [expert, output, rank].
void readFlatPeftExpertB(const SourceTensor &tensor, uint32_t output, uint32_t rank,
                         uint32_t experts, std::span<uint8_t> destination);
[[nodiscard]] uint64_t adapterFactorBytes(const SourceTensor &tensor);
[[nodiscard]] std::string_view adapterFactorType(const SourceTensor &tensor);

// Strict metadata-only import. The checkpoint owns the open weight files;
// pairs borrow its bounded tensor records. Neither base weights nor adapter
// matrices are merged, copied or allocated on the GPU here.
class PeftAdapter final {
public:
  PeftAdapter(const std::filesystem::path &directory,
              const QwenTargetDimensions &target,
              std::string baseFingerprint,
              std::optional<ops::VisionLayout> vision = {},
              std::string modelLayoutFingerprint = {},
              std::string_view baseConfigJSON = {},
              std::optional<uint32_t> physicalLayerCount = std::nullopt,
              std::string_view installedAssemblyJSON = {});
  [[nodiscard]] const std::vector<PeftPair> &pairs() const noexcept { return pairs_; }
  [[nodiscard]] AdapterSourceFormat sourceFormat() const noexcept { return sourceFormat_; }
  [[nodiscard]] const std::string &baseFingerprint() const noexcept { return baseFingerprint_; }
  [[nodiscard]] const PeftPair *find(PeftKey key) const noexcept;
  [[nodiscard]] const std::map<AdapterNormKey, const SourceTensor *> &normOverrides() const noexcept {
    return normOverrides_;
  }
  [[nodiscard]] const std::map<AdapterVectorKey, const SourceTensor *> &vectorOverrides() const noexcept {
    return vectorOverrides_;
  }
  [[nodiscard]] const std::map<VisionSavedKey, const SourceTensor *> &visionOverrides() const noexcept {
    return visionOverrides_;
  }
  [[nodiscard]] const QwenTargetDimensions &targetDimensions() const noexcept { return target_; }
  [[nodiscard]] uint32_t vocabularySize() const noexcept { return vocabularySize_; }
  [[nodiscard]] const std::optional<ops::VisionLayout> &visionLayout() const noexcept { return vision_; }
  [[nodiscard]] const SourceTensor *embeddingOverride() const noexcept { return embeddingOverride_; }
  [[nodiscard]] const SourceTensor *headOverride() const noexcept { return headOverride_; }
  [[nodiscard]] uint32_t embeddingPackedFormat() const noexcept { return embeddingPackedFormat_; }
  [[nodiscard]] uint32_t headPackedFormat() const noexcept { return headPackedFormat_; }
  [[nodiscard]] const std::map<uint32_t, const SourceTensor *> &routerOverrides() const noexcept {
    return routerOverrides_;
  }
  [[nodiscard]] const std::map<PeftKey, const SourceTensor *> &indexerOverrides() const noexcept {
    return indexerOverrides_;
  }
  [[nodiscard]] const std::map<PeftKey, const SourceTensor *> &denseOverrides() const noexcept {
    return denseOverrides_;
  }
  [[nodiscard]] const std::map<PeftKey, const SourceTensor *> &expertOverrides() const noexcept {
    return expertOverrides_;
  }
  [[nodiscard]] uint32_t expertPackedFormat(PeftKey key) const noexcept {
    const auto found = expertPackedFormats_.find(key);
    return found == expertPackedFormats_.end() ? GGUF_FMT_COUNT : found->second;
  }
  [[nodiscard]] uint32_t densePackedFormat(PeftKey key) const noexcept {
    const auto found = densePackedFormats_.find(key);
    return found == densePackedFormats_.end() ? GGUF_FMT_COUNT : found->second;
  }
  [[nodiscard]] const std::map<PeftKey, const SourceTensor *> &outputOverrides() const noexcept {
    return outputOverrides_;
  }
  [[nodiscard]] uint32_t outputPackedFormat(PeftKey key) const noexcept {
    const auto found = outputPackedFormats_.find(key);
    return found == outputPackedFormats_.end() ? GGUF_FMT_COUNT : found->second;
  }
  [[nodiscard]] const std::map<PeftKey, const SourceTensor *> &attentionInputOverrides() const noexcept {
    return attentionInputOverrides_;
  }
  [[nodiscard]] uint32_t attentionInputPackedFormat(PeftKey key) const noexcept {
    const auto found = attentionInputPackedFormats_.find(key);
    return found == attentionInputPackedFormats_.end() ? GGUF_FMT_COUNT : found->second;
  }
  [[nodiscard]] const std::map<PeftKey, const SourceTensor *> &gdnInputOverrides() const noexcept {
    return gdnInputOverrides_;
  }
  [[nodiscard]] uint32_t gdnInputPackedFormat(PeftKey key) const noexcept {
    const auto found = gdnInputPackedFormats_.find(key);
    return found == gdnInputPackedFormats_.end() ? GGUF_FMT_COUNT : found->second;
  }
  [[nodiscard]] const std::map<PeftKey, const SourceTensor *> &flashOverrides() const noexcept {
    return flashOverrides_;
  }
  [[nodiscard]] uint32_t flashPackedFormat(PeftKey key) const noexcept {
    const auto found = flashPackedFormats_.find(key);
    return found == flashPackedFormats_.end() ? GGUF_FMT_COUNT : found->second;
  }
  [[nodiscard]] const SourceTensor *trainableTokenRows() const noexcept { return trainableTokenRows_; }
  [[nodiscard]] const std::vector<uint32_t> &trainableTokenIndices() const noexcept { return trainableTokenIndices_; }
  [[nodiscard]] const SourceTensor *trainableHeadRows() const noexcept { return trainableHeadRows_; }
  [[nodiscard]] const std::vector<uint32_t> &trainableHeadIndices() const noexcept { return trainableHeadIndices_; }
  [[nodiscard]] const std::vector<uint32_t> &invocationTokens() const noexcept { return invocationTokens_; }
  [[nodiscard]] bool hasNonPairUpdates() const noexcept {
    return !normOverrides_.empty() || !vectorOverrides_.empty() || !visionOverrides_.empty() ||
           embeddingOverride_ || headOverride_ || !routerOverrides_.empty() ||
           !indexerOverrides_.empty() || !denseOverrides_.empty() || !expertOverrides_.empty() ||
           !outputOverrides_.empty() || !attentionInputOverrides_.empty() ||
           !gdnInputOverrides_.empty() || !flashOverrides_.empty() ||
           trainableTokenRows_ || trainableHeadRows_ ||
           (!tokenizerAssetDigests_.empty() && (tokenizerAssetDigests_.size() > 1 ||
                                                tokenizerAssetDigests_.begin()->first != "config.json"));
  }
  [[nodiscard]] const std::string &versionId() const noexcept { return versionId_; }
  [[nodiscard]] uint64_t weightBytes() const noexcept { return weightBytes_; }
  // Conservative admission size for the packed Metal layers, expert tables,
  // and rank scratch, including per-buffer allocation granularity.
  [[nodiscard]] uint64_t estimatedResidentBytes() const;
  [[nodiscard]] uint32_t expertCount() const noexcept { return expertCount_; }
  [[nodiscard]] uint32_t sharedSlices() const noexcept { return sharedSlices_; }
  [[nodiscard]] uint32_t scratchRows() const noexcept { return scratchRows_; }
  [[nodiscard]] uint64_t fullExpertWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t densePrefillWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeDenseWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeLogitsBytes() const noexcept;
  [[nodiscard]] uint64_t decodeFloatWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeProjectionWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeIndexerWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeOutputWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeInputWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeNormWorkspaceBytes() const noexcept;
  [[nodiscard]] uint64_t decodeFullHeadInputBytes() const noexcept;
  [[nodiscard]] uint64_t decodeFlashInputBytes() const noexcept;
  [[nodiscard]] uint64_t decodeFlashOutputBytes() const noexcept;
  [[nodiscard]] uint64_t decodeIndexerInputBytes() const noexcept;
  [[nodiscard]] uint64_t decodeIndexerKeyBytes() const noexcept;
  [[nodiscard]] uint64_t decodeFinalHiddenBytes() const noexcept;
  [[nodiscard]] uint64_t decodeResidualBytes() const noexcept;
  [[nodiscard]] uint64_t decodeEmbeddingTokenBytes() const noexcept;
  [[nodiscard]] uint64_t decodeEmbeddingOutputBytes() const noexcept;
  [[nodiscard]] uint64_t prefillNormOutputBytes() const noexcept;
  void checkUnchanged() const;

private:
  void finalizePairs();
  std::filesystem::path directory_;
  QwenTargetDimensions target_;
  std::optional<ops::VisionLayout> vision_;
  std::unique_ptr<SafetensorsCheckpoint> checkpoint_;
  std::unique_ptr<OpenGguf> gguf_;
  std::vector<SourceTensor> ggufTensors_;
  std::vector<SourceTensor> peftVectorTensors_;
  std::vector<PeftPair> pairs_;
  std::map<PeftKey, size_t> index_;
  std::map<AdapterNormKey, const SourceTensor *> normOverrides_;
  std::map<AdapterVectorKey, const SourceTensor *> vectorOverrides_;
  std::map<VisionSavedKey, const SourceTensor *> visionOverrides_;
  const SourceTensor *embeddingOverride_ = nullptr;
  const SourceTensor *headOverride_ = nullptr;
  uint32_t embeddingPackedFormat_ = GGUF_FMT_COUNT;
  uint32_t headPackedFormat_ = GGUF_FMT_COUNT;
  std::map<uint32_t, const SourceTensor *> routerOverrides_;
  std::map<PeftKey, const SourceTensor *> indexerOverrides_;
  std::map<PeftKey, const SourceTensor *> denseOverrides_;
  std::map<PeftKey, const SourceTensor *> expertOverrides_;
  std::map<PeftKey, uint32_t> expertPackedFormats_;
  std::map<std::string, std::string> tokenizerAssetDigests_;
  std::map<PeftKey, uint32_t> densePackedFormats_;
  std::map<PeftKey, const SourceTensor *> outputOverrides_;
  std::map<PeftKey, uint32_t> outputPackedFormats_;
  std::map<PeftKey, const SourceTensor *> attentionInputOverrides_;
  std::map<PeftKey, uint32_t> attentionInputPackedFormats_;
  std::map<PeftKey, const SourceTensor *> gdnInputOverrides_;
  std::map<PeftKey, uint32_t> gdnInputPackedFormats_;
  std::map<PeftKey, const SourceTensor *> flashOverrides_;
  std::map<PeftKey, uint32_t> flashPackedFormats_;
  const SourceTensor *trainableTokenRows_ = nullptr;
  std::vector<uint32_t> trainableTokenIndices_;
  const SourceTensor *trainableHeadRows_ = nullptr;
  std::vector<uint32_t> trainableHeadIndices_;
  std::vector<uint32_t> invocationTokens_;
  std::string versionId_;
  std::string configDigest_;
  std::filesystem::path bindingPath_;
  std::string bindingDigest_;
  std::string baseFingerprint_;
  std::string modelLayoutFingerprint_;
  bool hasModelLayoutBinding_ = false;
  AdapterSourceFormat sourceFormat_ = AdapterSourceFormat::PeftSafetensors;
  uint64_t weightBytes_ = 0;
  uint32_t expertCount_ = 0;
  uint32_t sharedSlices_ = 0;
  uint32_t scratchRows_ = 0;
  uint32_t vocabularySize_ = 0;
};

} // namespace splash::model
