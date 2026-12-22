#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/InklingLora.h"
#include "ops/BufferExtent.hpp"

namespace splash::ops {

// output[:, column:column+width] += scale * (input @ A.T) @ B.T;
// adjacent columns can belong to other projections in the same packed row.
inline void addInklingLora(metal::CommandGraph &graph, const metal::MetalBuffer &input, const metal::MetalBuffer &a,
                    const metal::MetalBuffer &b, const metal::MetalBuffer &low, const metal::MetalBuffer &output,
                    uint32_t rows, InklingLoraParams p) {
  if (!rows || !p.input_width || !p.output_width || !p.rank ||
      uint64_t{p.output_column} + p.output_width > p.output_stride)
    throw std::invalid_argument("invalid LoRA projection geometry");
  requireBytes(input, uint64_t{rows} * p.input_width * 2, "LoRA input");
  requireBytes(output, rowBytes(rows, p.output_stride, uint64_t{p.output_column} + p.output_width, 2), "LoRA output");
  requireBytes(a, uint64_t{p.rank} * p.input_width * 2, "LoRA A");
  requireBytes(b, uint64_t{p.rank} * p.output_width * 2, "LoRA B");
  requireBytes(low, uint64_t{rows} * p.rank * 4, "LoRA intermediate");
  graph.add("inkling_lora_down", {input, a, low}, p, {(p.rank + 3u) / 4, rows, 1}, {128, 1, 1});
  graph.add("inkling_lora_add", {low, b, output}, p, {(p.output_width + 3u) / 4, rows, 1}, {128, 1, 1});
}

} // namespace splash::ops
