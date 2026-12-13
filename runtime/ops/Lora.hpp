#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Lora.h"
#include "ops/BufferExtent.hpp"
#include "ops/Linear.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

struct MoeBuffers;
class MoePlan;

// Apple7/8 (fork #111): the Inkling loop adapter's attention LoRA, merged at load time.
// output[:, column:column+width] += scale * (input @ A.T) @ B.T;
// adjacent columns can belong to other projections in the same packed row.
inline void addLora(metal::CommandGraph &graph, const metal::MetalBuffer &input, const metal::MetalBuffer &a,
                    const metal::MetalBuffer &b, const metal::MetalBuffer &low, const metal::MetalBuffer &output,
                    uint32_t rows, LoraParams p) {
  if (!rows || !p.input_width || !p.output_width || !p.rank ||
      uint64_t{p.output_column} + p.output_width > p.output_stride)
    throw std::invalid_argument("invalid LoRA projection geometry");
  requireBytes(input, uint64_t{rows} * p.input_width * 2, "LoRA input");
  requireBytes(output, rowBytes(rows, p.output_stride, uint64_t{p.output_column} + p.output_width, 2), "LoRA output");
  requireBytes(a, uint64_t{p.rank} * p.input_width * 2, "LoRA A");
  requireBytes(b, uint64_t{p.rank} * p.output_width * 2, "LoRA B");
  requireBytes(low, uint64_t{rows} * p.rank * 4, "LoRA intermediate");
  graph.add("lora_down", {input, a, low}, p, {(p.rank + 3u) / 4, rows, 1}, {128, 1, 1});
  graph.add("lora_add", {low, b, output}, p, {(p.output_width + 3u) / 4, rows, 1}, {128, 1, 1});
}

namespace lora {

// The rows of a tile of the kernel that adds B t (lora_tile): it reads the
// rows t of whole tiles.
inline constexpr uint32_t kTileRows = 32;
// The bytes of the rows t of `rows` rows of `values` values.
[[nodiscard]] constexpr uint64_t rowsBytes(uint64_t rows, uint32_t values) noexcept {
  return (rows + kTileRows - 1) / kTileRows * kTileRows * values * sizeof(uint16_t);
}

// Apply B(Ax) to the base projection's FP32 sums, then run the requested
// epilogue. The FP32 vocabulary head may use its destination for sums.
void addUpdate(metal::CommandGraph &graph, const Linear &linear, const LinearBuffers &buffers, const Projection &p,
               const LinearPlan &plan, metal::MetalBuffer sums, bool decode);

// Scatter the adapted shared expert's output to its route before the normal combine.
void replaceSharedOutput(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan);

} // namespace lora
} // namespace splash::ops
