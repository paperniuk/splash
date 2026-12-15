#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/LoRA.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

class Embedding final {
public:
  static void add(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                  const EmbeddingWeights &table, metal::MetalBuffer output,
                  uint32_t rows);
  static void addLoRA(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                      const LoRAMatrices &pair, metal::MetalBuffer output,
                      uint32_t rowBegin, uint32_t rowEnd);
  static void addFull(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                      metal::MetalBuffer weight, metal::MetalBuffer output,
                      uint32_t rows, uint32_t vocabulary, uint32_t hidden,
                      uint32_t dtype);
  static void addSparse(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                        metal::MetalBuffer selectedRows, metal::MetalBuffer tokenToRow,
                        metal::MetalBuffer output, uint32_t rowBegin, uint32_t rowEnd,
                        uint32_t count, uint32_t hidden, uint32_t dtype);
  // Each of `lanes` lanes' mask rows of its SPLASH_TARGET_VERIFY_ROWS draft
  // input rows of `width` values, all but row 0, its anchor's, set to the bf16
  // row `mask`.
  static void addDraftMaskRows(metal::CommandGraph &graph, metal::MetalBuffer mask,
                               metal::MetalBuffer rows, uint32_t width, uint32_t lanes);
};

} // namespace splash::ops
