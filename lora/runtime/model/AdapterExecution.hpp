#pragma once

#include "model/PeftAdapter.hpp"
#include "ops/LoRA.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Normalization.hpp"

#include <map>
#include <memory>
#include <optional>
#include <filesystem>
#include <string>
#include <vector>

namespace splash::model {
struct LoadedModel;
// Conservative peak for materialization, including transient GPU and host
// staging, separate from the persistent AdapterExecutionView resident size.
[[nodiscard]] uint64_t estimatedAdapterPreparationPeakBytes(const PeftAdapter &adapter,
                                                             const LoadedModel &base);
[[nodiscard]] bool adapterAneEligible(const PeftAdapter &adapter, size_t layerCount);

struct ExpertLoRALayer final {
  metal::MetalBuffer weights;
  metal::MetalBuffer entries;
  uint32_t maxRank = 0;
  uint8_t projectionMask = 0; // gate 1, up 2, down 4
  uint8_t factorMask = 0; // projections with A/B work, excluding bias-only updates
};

struct FullEmbeddingOverride final {
  metal::MetalBuffer weight;
  uint32_t vocabulary = 0;
  uint32_t hidden = 0;
  uint32_t dtype = 0; // LoRA ABI: 0 F32, 1 BF16, 2 F16
  uint32_t packedFormat = GGUF_FMT_COUNT; // GGUF native rows, when present
};

struct SparseEmbeddingOverride final {
  metal::MetalBuffer rows;
  metal::MetalBuffer tokenToRow; // sorted uint2 {token ID, saved-row index}
  uint32_t count = 0;
  uint32_t hidden = 0;
  uint32_t dtype = 0;
};

struct FullExpertOverride final {
  metal::MetalBuffer weight;
  uint32_t input = 0;
  uint32_t output = 0;
  uint32_t dtype = 0;
};

struct FullExpertLayer final {
  metal::MetalBuffer weights;
  metal::MetalBuffer entries;
  uint8_t projectionMask = 0;
};

// Immutable GPU snapshot of one validated adapter version. All matrices of a
// layer share one allocation, including its routed experts: 40 allocations
// for the 35B fixture rather than 62,060 separate Metal allocations. A
// request pins this shared object until its final command completes.
class AdapterExecutionView final {
public:
  AdapterExecutionView(metal::MetalBackend &backend, std::shared_ptr<const PeftAdapter> adapter,
                       const LoadedModel *base = nullptr);
  AdapterExecutionView(metal::MetalBackend &backend,
                       std::vector<std::shared_ptr<const PeftAdapter>> tasks,
                       std::vector<std::shared_ptr<const PeftAdapter>> general,
                       uint32_t topK, float temperature, std::optional<int64_t> seed, std::string version,
                       std::map<std::filesystem::path, std::string> sourceFiles);
  [[nodiscard]] const ops::LoRAMatrices *find(PeftKey key) const noexcept;
  [[nodiscard]] AdapterSourceFormat sourceFormat() const noexcept { return adapter_->sourceFormat(); }
  [[nodiscard]] uint32_t vocabularySize() const noexcept { return adapter_->vocabularySize(); }
  [[nodiscard]] const ops::LoRAMatrices *findVision(uint32_t block, PeftProjection projection) const noexcept {
    return find({visionLayerBase_ + block, projection, 0});
  }
  [[nodiscard]] const ops::NormWeights *findNorm(AdapterNormKey key) const noexcept;
  [[nodiscard]] const metal::MetalBuffer *findVector(AdapterVectorKey key) const noexcept;
  [[nodiscard]] const metal::MetalBuffer *findVisionOverride(VisionSavedKey key) const noexcept;
  [[nodiscard]] const FullEmbeddingOverride *embeddingOverride() const noexcept {
    return embeddingOverride_ ? &*embeddingOverride_ : nullptr;
  }
  [[nodiscard]] const FullEmbeddingOverride *headOverride() const noexcept {
    return headOverride_ ? &*headOverride_ : nullptr;
  }
  [[nodiscard]] const ops::QuantizedSegment *findRouterOverride(uint32_t layer) const noexcept {
    const auto found = routerOverrides_.find(layer);
    return found == routerOverrides_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const ops::QuantizedSegment *findIndexerOverride(PeftKey key) const noexcept {
    const auto found = indexerOverrides_.find(key);
    return found == indexerOverrides_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const ops::Projection *findDenseOverride(PeftKey key) const noexcept {
    const auto found = denseOverrides_.find(key);
    return found == denseOverrides_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const FullExpertOverride *findExpertOverride(PeftKey key) const noexcept {
    const auto found = expertOverrides_.find(key);
    return found == expertOverrides_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const FullExpertLayer *fullExpertLayer(uint32_t layer) const noexcept {
    const auto found = fullExperts_.find(layer);
    return found == fullExperts_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const ops::Projection *findOutputOverride(PeftKey key) const noexcept {
    const auto found = outputOverrides_.find(key);
    return found == outputOverrides_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const ops::Projection *findAttentionInputOverride(PeftKey key) const noexcept {
    const auto found = attentionInputOverrides_.find(key);
    return found == attentionInputOverrides_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const ops::Projection *findGdnInputOverride(PeftKey key) const noexcept {
    const auto found = gdnInputOverrides_.find(key);
    return found == gdnInputOverrides_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const ops::Projection *findFlashOverride(PeftKey key) const noexcept {
    const auto found = flashOverrides_.find(key);
    return found == flashOverrides_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const SparseEmbeddingOverride *sparseEmbeddingOverride() const noexcept {
    return sparseEmbeddingOverride_ ? &*sparseEmbeddingOverride_ : nullptr;
  }
  [[nodiscard]] const SparseEmbeddingOverride *sparseHeadOverride() const noexcept {
    return sparseHeadOverride_ ? &*sparseHeadOverride_ : nullptr;
  }
  [[nodiscard]] const ExpertLoRALayer *expertLayer(uint32_t layer) const noexcept;
  [[nodiscard]] bool hasExpertLayers() const noexcept { return !experts_.empty(); }
  [[nodiscard]] bool hasDenseLayers() const noexcept { return hasDenseLayers_; }
  [[nodiscard]] bool hasVisionLayers() const noexcept { return hasVisionLayers_; }
  [[nodiscard]] const std::string &versionId() const noexcept {
    return versionId_.empty() ? adapter_->versionId() : versionId_;
  }
  [[nodiscard]] const std::vector<uint32_t> &invocationTokens() const noexcept {
    return adapter_->invocationTokens();
  }
  [[nodiscard]] uint64_t residentBytes() const noexcept { return residentBytes_; }
  [[nodiscard]] const std::shared_ptr<const ops::AneFfn::LoraFactors> &aneLoraFactors() const noexcept {
    return aneLoraFactors_;
  }
  // Called before the execution view is published to any request.
  void attachAneLoraFactors(std::shared_ptr<const ops::AneFfn::LoraFactors> factors);
  [[nodiscard]] const metal::MetalBuffer &scratch() const noexcept { return scratch_; }
  [[nodiscard]] const metal::MetalBuffer &fullExpertWorkspace() const noexcept { return fullExpertWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &densePrefillWorkspace() const noexcept { return densePrefillWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeWorkspace() const noexcept { return decodeWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeDenseWorkspace() const noexcept { return decodeDenseWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeLogits() const noexcept { return decodeLogits_; }
  [[nodiscard]] const metal::MetalBuffer &decodeBaseLogits() const noexcept { return decodeBaseLogits_; }
  [[nodiscard]] const metal::MetalBuffer &decodeFloatWorkspace() const noexcept { return decodeFloatWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeProjectionWorkspace() const noexcept { return decodeProjectionWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeIndexerWorkspace() const noexcept { return decodeIndexerWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeOutputWorkspace() const noexcept { return decodeOutputWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeInputWorkspace() const noexcept { return decodeInputWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeNormWorkspace() const noexcept { return decodeNormWorkspace_; }
  [[nodiscard]] const metal::MetalBuffer &decodeFullHeadInput() const noexcept { return decodeFullHeadInput_; }
  [[nodiscard]] const metal::MetalBuffer &decodeFlashInput() const noexcept { return decodeFlashInput_; }
  [[nodiscard]] const metal::MetalBuffer &decodeFlashOutput() const noexcept { return decodeFlashOutput_; }
  [[nodiscard]] const metal::MetalBuffer &decodeIndexerInput() const noexcept { return decodeIndexerInput_; }
  [[nodiscard]] const metal::MetalBuffer &decodeIndexerKey() const noexcept { return decodeIndexerKey_; }
  [[nodiscard]] const metal::MetalBuffer &decodeFinalHidden() const noexcept { return decodeFinalHidden_; }
  [[nodiscard]] const metal::MetalBuffer &decodeResidual() const noexcept { return decodeResidual_; }
  [[nodiscard]] const metal::MetalBuffer &decodeEmbeddingTokens() const noexcept { return decodeEmbeddingTokens_; }
  [[nodiscard]] const metal::MetalBuffer &decodeEmbeddingOutput() const noexcept { return decodeEmbeddingOutput_; }
  [[nodiscard]] const metal::MetalBuffer &prefillNormOutput() const noexcept { return prefillNormOutput_; }
  void checkSourceUnchanged() const;

private:
  std::shared_ptr<const PeftAdapter> adapter_;
  std::vector<std::shared_ptr<const PeftAdapter>> arrowSources_;
  std::map<std::filesystem::path, std::string> arrowSourceFiles_;
  std::string versionId_;
  std::vector<metal::MetalBuffer> layers_;
  metal::MetalBuffer scratch_;
  metal::MetalBuffer fullExpertWorkspace_;
  metal::MetalBuffer densePrefillWorkspace_;
  metal::MetalBuffer decodeWorkspace_;
  metal::MetalBuffer decodeDenseWorkspace_;
  metal::MetalBuffer decodeLogits_;
  metal::MetalBuffer decodeBaseLogits_;
  metal::MetalBuffer decodeFloatWorkspace_;
  metal::MetalBuffer decodeProjectionWorkspace_;
  metal::MetalBuffer decodeIndexerWorkspace_;
  metal::MetalBuffer decodeOutputWorkspace_;
  metal::MetalBuffer decodeInputWorkspace_;
  metal::MetalBuffer decodeNormWorkspace_;
  metal::MetalBuffer decodeFullHeadInput_;
  metal::MetalBuffer decodeFlashInput_;
  metal::MetalBuffer decodeFlashOutput_;
  metal::MetalBuffer decodeIndexerInput_;
  metal::MetalBuffer decodeIndexerKey_;
  metal::MetalBuffer decodeFinalHidden_;
  metal::MetalBuffer decodeResidual_;
  metal::MetalBuffer decodeEmbeddingTokens_;
  metal::MetalBuffer decodeEmbeddingOutput_;
  metal::MetalBuffer prefillNormOutput_;
  std::map<PeftKey, ops::LoRAMatrices> matrices_;
  metal::MetalBuffer normStorage_;
  std::map<AdapterNormKey, ops::NormWeights> norms_;
  metal::MetalBuffer vectorStorage_;
  std::map<AdapterVectorKey, metal::MetalBuffer> vectors_;
  metal::MetalBuffer visionStorage_;
  std::map<VisionSavedKey, metal::MetalBuffer> visionOverrides_;
  std::optional<FullEmbeddingOverride> embeddingOverride_;
  std::optional<FullEmbeddingOverride> headOverride_;
  std::map<uint32_t, ops::QuantizedSegment> routerOverrides_;
  std::map<PeftKey, ops::QuantizedSegment> indexerOverrides_;
  std::map<PeftKey, ops::Projection> denseOverrides_;
  std::map<PeftKey, FullExpertOverride> expertOverrides_;
  std::map<uint32_t, FullExpertLayer> fullExperts_;
  std::map<PeftKey, ops::Projection> outputOverrides_;
  std::map<PeftKey, ops::Projection> attentionInputOverrides_;
  std::map<PeftKey, ops::Projection> gdnInputOverrides_;
  std::map<PeftKey, ops::Projection> flashOverrides_;
  std::optional<SparseEmbeddingOverride> sparseEmbeddingOverride_;
  std::optional<SparseEmbeddingOverride> sparseHeadOverride_;
  std::map<uint32_t, ExpertLoRALayer> experts_;
  bool hasDenseLayers_ = false;
  bool hasVisionLayers_ = false;
  uint32_t visionLayerBase_ = 0;
  uint64_t residentBytes_ = 0;
  std::shared_ptr<const ops::AneFfn::LoraFactors> aneLoraFactors_;
};

struct AdapterAnePreparation final {
  std::shared_ptr<const ops::AneFfn::LoraFactors> factors;
  std::shared_ptr<ops::AneFfn> program;
};

// Run on the preparation backend's worker before publishing the view. The
// caller reserves plannedLoraBytes and, if requested, plannedBytes beforehand,
// and keeps the base weights resident through the call. An ineligible view
// returns no factors; failures propagate to the caller. A returned program
// retains its backend, which must no longer be used by the worker after handoff.
[[nodiscard]] AdapterAnePreparation prepareAdapterAne(
    std::shared_ptr<metal::MetalBackend> backend, const AdapterExecutionView &view,
    std::span<const ops::SwiGluProjections> layers, ops::AneFfn::Shares shares,
    ops::AneFfn::Rows rows, const ops::Linear &linear, std::function<bool()> interrupted,
    bool makeProgram);

} // namespace splash::model
