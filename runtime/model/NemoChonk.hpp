#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/NemoChonk.h"
#include "model/WeightImages.hpp"
#include "model/WeightMemory.hpp"
#include "ops/AneNemoFfn.hpp"
#include "ops/AneNemoMixer.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedKv.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

class OpenGguf;

struct NemoChonkConfig final {
  uint32_t blocks = 0;
  uint32_t hidden = 0;
  uint32_t vocab = 0;
  uint32_t denseFfn = 0;
  uint32_t attnHeads = 0;
  uint32_t headDim = 0;
  uint32_t idxHeads = 0;
  uint32_t idxDim = 0;
  uint32_t idxTopK = 0;
  uint32_t ssmHeads = 0;
  uint32_t ssmKeyDim = 0;
  uint32_t ssmValDim = 0;
  uint32_t ssmInner = 0;
  uint32_t ssmConvK = 4;
  uint32_t householder = 3;
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t moeLatent = 0;
  uint32_t moeExpertFfn = 0;
  float rmsEps = 1e-5f;
  float lnEps = 1e-6f;
  float routedScale = 3.16f;
  float reluClamp = 16.0f;
};

struct NemoChonkOptions final {
  uint32_t maxSeqLen = 8192;
  uint32_t maxChunkRows = 512;
  ops::Int8Activations int8Activations = ops::Int8Activations::Off;
  bool aneMixer = true;
  uint32_t aneGdpMoeBlocks = 4;    // 0..4 blocks of [4608, 3072] on GDP+MoE layers (overlapped with Shortcut MoE)
  uint32_t aneGdpDenseBlocks = 1;  // 0..3 blocks of [4608, 3072] on non-MoE GDP layers (1 ANE + 3 GPU balanced)
  bool aneDsaMoe = true;           // Offload dsaQkv [4608, 3072] on DSA+MoE layers (overlapped with Shortcut MoE)
  bool aneFfn = true;              // Channel-split MoE Shared Experts & Dense FFNs onto ANE (FP16 clamped-ReLU^2)
  uint32_t aneFfnBlockCols = 1536; // Intermediate channels per ANE FFN eval (1024, 1536, 2048)
  uint32_t aneDenseFfnBlocks = 3;  // Blocks of aneFfnBlockCols per Dense FFN layer (4608 ANE / 7680 GPU balanced)
  uint32_t aneSharedFfnBlocks = 1; // Blocks of aneFfnBlockCols per MoE Shared Expert layer (1536 ANE / 2560 GPU balanced)
  uint32_t aneMinRows = 256;       // Minimum prefill chunk rows to trigger ANE offload
};

struct NemoChonkStepStats final {
  double gpuSeconds = 0.0;
  double wallSeconds = 0.0;
};

struct NemoAneStats final {
  bool configured = false;
  bool active = false;
  bool released = false;
  uint32_t minimumRows = 0;
  uint64_t commands = 0;
  uint64_t evaluations = 0;
  uint64_t allocatedBytes = 0;
  double milliseconds = 0.0;
  std::string description;
};

struct NemoPendingCommand final {
  metal::CommandTicket ticket;
  uint32_t rows = 0;
  bool useAneMixer = false;
  bool useAneFfn = false;
};

class NemoChonkModel final {
public:
  static constexpr std::string_view family = "NemoChonk-Nano-95B-A7B";
  static constexpr uint32_t vocabulary = 262144;
  static constexpr uint32_t maximumContext = 1048576;
  static constexpr uint32_t defaultChunkRows = 512;
  static constexpr uint32_t kScoreRows = 64;

  static constexpr uint32_t pageCount(uint32_t context) noexcept {
    return (context + SPLASH_SPECULATIVE_SCRATCH_TOKENS + kv::kPageTokens - 1) / kv::kPageTokens;
  }
  static constexpr uint64_t pageBytes() noexcept {
    // 8 DSA layers * kv::kPageTokens (32) * (2*(256+2) K/V + (128+1) IK) block-scaled FP8 E4M3 + UE8M0 scales.
    return 8ULL * kv::kPageTokens * (2ULL * (256u + 2u) + (128u + 1u));
  }
  [[nodiscard]] static uint64_t requiredBytes(uint32_t context, bool aneEnabled) noexcept;
  [[nodiscard]] static uint32_t autoContext(uint64_t budgetBytes, bool aneEnabled) noexcept;
  [[nodiscard]] static NemoChonkOptions optionsForServing(uint32_t context, bool aneEnabled) noexcept;
  [[nodiscard]] static std::filesystem::path findGgufInDirectory(const std::filesystem::path &path);
  [[nodiscard]] static bool isNemoChonkDirectory(const std::filesystem::path &targetDir) noexcept;
  static void inspect(const std::filesystem::path &targetDir);

  NemoChonkModel(metal::MetalBackend &backend, const std::filesystem::path &ggufPath,
                 NemoChonkOptions options = {});
  ~NemoChonkModel();
  NemoChonkModel(const NemoChonkModel &) = delete;
  NemoChonkModel &operator=(const NemoChonkModel &) = delete;

  [[nodiscard]] const NemoChonkConfig &config() const noexcept { return config_; }
  [[nodiscard]] const NemoChonkOptions &options() const noexcept { return options_; }
  [[nodiscard]] uint32_t position() const noexcept { return position_; }
  [[nodiscard]] uint32_t length() const noexcept { return position_; }
  [[nodiscard]] uint64_t weightBytes() const noexcept { return weightBytes_; }
  [[nodiscard]] uint64_t stateBytes() const noexcept { return stateBytes_; }
  [[nodiscard]] uint64_t scratchBytes() const noexcept { return scratchBytes_; }
  [[nodiscard]] uint64_t aneBytes() const noexcept {
    return (aneMixer_ ? aneMixer_->allocatedBytes() : 0) + (aneFfn_ ? aneFfn_->allocatedBytes() : 0);
  }
  [[nodiscard]] const ops::AneNemoMixer *aneMixer() const noexcept { return aneMixer_.get(); }
  [[nodiscard]] const ops::AneNemoFfn *aneFfn() const noexcept { return aneFfn_.get(); }
  [[nodiscard]] NemoAneStats aneStats() const;
  [[nodiscard]] WeightMemory &weightMemory() noexcept;

  // Reset all recurrent GDP states and page table to position 0.
  void reset();

  // Paged KV management for Splash's resident server path.
  void copyPage(uint32_t from, uint32_t to);
  void clearPage(uint32_t page);

  // Asynchronous chunk submission for ResidentDecoder.
  [[nodiscard]] NemoPendingCommand submitChunk(std::span<const uint32_t> tokens, bool computeLogits,
                                               std::span<const uint32_t> pages,
                                               metal::CommandCompletion completion = {},
                                               uint32_t argmaxAllowMask = NEMO_ALLOW_ALL);
  [[nodiscard]] NemoChonkStepStats finishChunk(NemoPendingCommand &pending);

  // Prefill a sequence of prompt tokens (chunked into <= maxChunkRows commands).
  // Computes FP32 logits for the final token of the sequence.
  NemoChonkStepStats prefill(std::span<const uint32_t> tokens);

  // Decode a single next token and compute its FP32 logits.
  NemoChonkStepStats decode(uint32_t token);

  // Host-readable view of the most recently computed FP32 logits [vocab].
  [[nodiscard]] std::span<const float> logits() const noexcept;

  // Greedy argmax token id from the most recent logits (honors argmaxAllowMask passed to submitChunk).
  // Sets *nonfinite = true and returns UINT32_MAX if any allowed logit was NaN or Inf.
  [[nodiscard]] uint32_t argmaxToken(bool *nonfinite = nullptr) const noexcept;

private:
  struct LayerWeights final {
    bool isDsa = false;
    bool hasDenseFfn = false;
    bool hasMoe = false;
    uint32_t dsaIndex = 0;
    uint32_t gdpIndex = 0;

    metal::MetalBuffer image;
    metal::MetalBuffer attnNorm, hcAttnRead, hcAttnWrite, hcAttnMix;

    // GDP mixer
    ops::Projection qkvg, ba, wo;
    metal::MetalBuffer ssmConv1d, ssmA, ssmDtB, ssmNorm;

    // DSA mixer
    ops::Projection dsaQkv, dsaWo, indexerQB, indexerK;
    ops::QuantizedSegment indexerProj;
    metal::MetalBuffer idxQNormW, idxQNormB, idxKNormW, idxKNormB;

    // FFN (Dense or MoE)
    metal::MetalBuffer ffnNorm, hcFfnRead, hcFfnWrite, hcFfnMix;
    ops::Projection ffnUp, ffnDown;

    // MoE
    metal::MetalBuffer hcMoeRead, ffnPreExpNorm, ffnRoutedNorm, expProbsB;
    ops::QuantizedSegment router;
    ops::Projection latentDown, latentUp, sharedUp, sharedDown;
    ops::QuantizedSegment routedUp, routedDown;
    ops::ExpertChunks expertChunks;
  };

  struct GdpState final {
    metal::MetalBuffer convState; // FP32 [3, conv_channels]
    metal::MetalBuffer ssmState;  // FP32 [24, 64, 128]
  };

  struct DsaState final {
    metal::MetalBuffer kCache;   // FP8 E4M3 [totalPositions, 256]
    metal::MetalBuffer kScales;  // UE8M0    [totalPositions, 2]
    metal::MetalBuffer vCache;   // FP8 E4M3 [totalPositions, 256]
    metal::MetalBuffer vScales;  // UE8M0    [totalPositions, 2]
    metal::MetalBuffer ikCache;  // FP8 E4M3 [totalPositions, 128]
    metal::MetalBuffer ikScales; // UE8M0    [totalPositions]
  };

  void loadWeights(const std::filesystem::path &ggufPath);
  void allocateStateAndScratch();
  void initAneMixer();
  void initAneFfn();
  void releaseAne();
  void restoreAne();
  void addShortcutMoe(metal::CommandGraph &graph, const LayerWeights &l, uint32_t rows) const;
  NemoChonkStepStats runChunk(std::span<const uint32_t> tokens, bool computeLogits);
  ops::PreparedInput addLinear(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                               const ops::Projection &proj, const metal::MetalBuffer &output,
                               uint32_t rows, ops::PreparedInput prepared = {}) const;

  class ManagedWeights;

  metal::MetalBackend &backend_;
  std::unique_ptr<OpenGguf> openGguf_;
  std::unique_ptr<ManagedWeights> weightMemory_;
  NemoChonkConfig config_{};
  NemoChonkOptions options_{};
  uint32_t totalPages_ = 0;
  uint32_t totalPositions_ = 0;
  ops::Linear linearPrefill_;
  ops::Linear linearDecode_;
  bool useMmaMoe_ = true;

  metal::MetalBuffer globalImage_;
  ops::EmbeddingWeights tokenEmbd_;
  metal::MetalBuffer outputNorm_;
  metal::MetalBuffer hcHeadRead_;
  ops::Projection lmHead_;

  std::vector<LayerWeights> layers_;
  std::vector<GdpState> gdpStates_;
  std::vector<DsaState> dsaStates_;

  // Shared constant buffers for MoE.
  metal::MetalBuffer slotTable_;
  metal::MetalBuffer expertScales_;
  metal::MetalBuffer zeroLatent_;
  metal::MetalBuffer zeroHidden_;

  // Scratch buffers.
  metal::MetalBuffer tokensBuf_;
  metal::MetalBuffer pageTableBuf_;
  metal::MetalBuffer streams_;
  metal::MetalBuffer normOut_;
  metal::MetalBuffer shortcutOut_;
  metal::MetalBuffer subUpdate_;
  metal::MetalBuffer routedOut_;
  metal::MetalBuffer lastNormOut_;
  metal::MetalBuffer logitsF32_;
  metal::MetalBuffer argmaxBuf_;

  // GDP scratch.
  metal::MetalBuffer qkvg_;
  metal::MetalBuffer ba_;
  metal::MetalBuffer convOut_;
  metal::MetalBuffer gdpBeta_;
  metal::MetalBuffer gdpDecay_;
  metal::MetalBuffer gdpOutF32_;
  metal::MetalBuffer gdpGated_;

  // DSA scratch.
  metal::MetalBuffer dsaQkv_;
  metal::MetalBuffer dsaIqIn_;
  metal::MetalBuffer dsaIq_;
  metal::MetalBuffer dsaIkRaw_;
  metal::MetalBuffer dsaIw_;
  metal::MetalBuffer dsaScores_;
  metal::MetalBuffer dsaTopkScratch_;
  metal::MetalBuffer dsaTopk_;
  metal::MetalBuffer dsaPartialM_;
  metal::MetalBuffer dsaPartialL_;
  metal::MetalBuffer dsaPartialO_;
  metal::MetalBuffer dsaAttnOut_;

  // Dense FFN & MoE scratch.
  metal::MetalBuffer denseInter_;
  metal::MetalBuffer moeLatent_;
  metal::MetalBuffer moeRouted_;
  metal::MetalBuffer moeNormed_;
  ops::MoeScratch moeScratch_{};
  ops::LinearScratch linearScratch_{};
  std::unique_ptr<ops::AneNemoMixer> aneMixer_;
  std::unique_ptr<ops::AneNemoFfn> aneFfn_;

  uint32_t position_ = 0;
  uint64_t weightBytes_ = 0;
  uint64_t stateBytes_ = 0;
  uint64_t scratchBytes_ = 0;
  uint64_t savedAneCommands_ = 0;
  uint64_t savedAneEvaluations_ = 0;
  double savedAneMilliseconds_ = 0.0;
};

} // namespace splash::model
