#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/LoRA.h"
#include "model/PeftAdapter.hpp"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace splash::ops {

struct ArrowMatrices;
struct LoRAMatrices final {
  metal::MetalBuffer a, b;
  uint32_t input = 0, output = 0, rank = 0;
  uint32_t aType = 0, bType = 0;
  float scale = 0;
  uint32_t blockDiagonalA = 1, blockDiagonalB = 1;
  uint32_t biasType = 0;
  metal::MetalBuffer bias;
  uint32_t baseBiasType = 0;
  metal::MetalBuffer baseBias;
  metal::MetalBuffer doraFactor; // prepared F32 factor, or MLX embedding's raw token magnitude
  bool embeddingDoraPerToken = false;
  uint32_t qaloraGroupSize = 0;
  std::shared_ptr<const ArrowMatrices> arrow{};
};

struct LoRAInputLayout final {
  uint32_t gdnHeadDimension = 0;
  uint32_t gdnKeyHeads = 0;
  uint32_t gdnValueHeads = 0;
};

struct ArrowMatrices final {
  metal::MetalBuffer a, b, prototypes;
  uint32_t input = 0, output = 0, rank = 0, tasks = 0;
  uint32_t topK = 0;
  float temperature = 1.0F;
  std::array<float, LORA_ARROW_MAX_TASKS> scales{};
};

// Materialize compatible task factors once, optionally subtracting the mean
// of general adapters' A and B factors (PEFT Arrow's GKS). Prototypes are
// dominant right-singular directions of each resulting B*A.
[[nodiscard]] ArrowMatrices prepareArrow(metal::MetalBackend &backend,
    std::span<const LoRAMatrices> tasks, std::span<const LoRAMatrices> general,
    uint32_t topK, float temperature, std::optional<int64_t> seed = {});

// Apply PEFT Arrow's per-token, sign-agnostic prototype routing to task LoRA
// factors already packed as F32. The caller owns prototype preparation and
// any general-knowledge subtraction; this operator performs live routing.
void addArrow(metal::CommandGraph &graph, metal::MetalBuffer input,
              const ArrowMatrices &weights, metal::MetalBuffer output,
              metal::MetalBuffer scratch, uint32_t rows,
              uint32_t inputStride, uint32_t outputStride,
              uint32_t outputOffset = 0, uint32_t rowOffset = 0,
              LoRAInputLayout layout = {});

// Copies a validated PEFT A/B pair to GPU-visible memory. Admission and
// eviction are owned by the adapter registry, not this operator.
[[nodiscard]] LoRAMatrices uploadLoRA(metal::MetalBackend &backend, const model::PeftPair &pair);

// Preparation-only A D H transform for a base projection stored against
// Prism's H (D x) input. The returned F32 factor is used for DoRA norms;
// forward LoRA still uses the original A against the unrotated input.
[[nodiscard]] std::vector<float> rotateDoraA(std::span<const uint8_t> a,
                                              uint32_t aType, uint32_t rank,
                                              uint32_t width,
                                              std::span<const int8_t> signs,
                                              uint32_t aBlocks = 1);

// Add an unmerged delta to rows of a base projection. `scratch` holds
// rows*rank F32 values and can be reused serially across projections.
void addLoRA(metal::CommandGraph &graph, metal::MetalBuffer input,
             const LoRAMatrices &weights, metal::MetalBuffer output,
             metal::MetalBuffer scratch, uint32_t rows,
             uint32_t inputStride, uint32_t outputStride, uint32_t outputOffset = 0,
             LoRAInputLayout layout = {});

void addLoRAFloatOutput(metal::CommandGraph &graph, metal::MetalBuffer input,
                        const LoRAMatrices &weights, metal::MetalBuffer output,
                        metal::MetalBuffer scratch, uint32_t rowBegin, uint32_t rowEnd,
                        uint32_t inputStride, uint32_t outputStride, LoRAInputLayout layout = {});

void addFullHead(metal::CommandGraph &graph, metal::MetalBuffer input,
                 metal::MetalBuffer weight, metal::MetalBuffer output,
                 uint32_t rows, uint32_t vocabulary, uint32_t hidden, uint32_t dtype,
                 uint32_t outputStride = 0);
void fillHeadTail(metal::CommandGraph &graph, metal::MetalBuffer output,
                  uint32_t rows, uint32_t vocabulary, uint32_t firstUnwritten);
void addSparseHead(metal::CommandGraph &graph, metal::MetalBuffer input,
                   metal::MetalBuffer selectedRows, metal::MetalBuffer tokenToRow,
                   metal::MetalBuffer output, uint32_t rowBegin, uint32_t rowEnd,
                   uint32_t count, uint32_t vocabulary, uint32_t hidden, uint32_t dtype);

void addLoRASwiGlu(metal::CommandGraph &graph, metal::MetalBuffer gate,
                   metal::MetalBuffer up, uint32_t elements);
void addLoRAResidual(metal::CommandGraph &graph, metal::MetalBuffer output,
                     metal::MetalBuffer residual, uint32_t elements);
void addLoRAResidual(metal::CommandGraph &graph, metal::MetalBuffer accumulator,
                     metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t elements);

} // namespace splash::ops
