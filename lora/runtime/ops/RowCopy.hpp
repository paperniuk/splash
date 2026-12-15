#pragma once

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

// Rows of `stride` bf16 values from row `row` of a buffer, of which a copy
// reads or writes the values from `column` on.
struct RowRegion final {
  uint32_t row = 0;
  uint32_t stride = 0;
  uint32_t column = 0;
};

// Copies rows of bf16 values between two row regions: a finished prompt's
// last prefill row into the head's input, a capture layer's output into its
// slot of the draft's captured target hidden rows, and an image's embedding
// rows over its placeholder rows of a prefill chunk's hidden rows.
class RowCopy final {
public:
  // Copies `rows` rows of `width` values from `source` at `from` to
  // `destination` at `to`.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width);
  // Copies a device-selected lane through contiguous BF16 staging rows.
  static void lane(metal::CommandGraph &graph, metal::MetalBuffer packed, metal::MetalBuffer staged,
                   metal::MetalBuffer lanes, uint32_t rows, uint32_t lane, uint32_t laneCap,
                   uint32_t stride, uint32_t column, uint32_t width, bool gather);
  static void laneFloat(metal::CommandGraph &graph, metal::MetalBuffer packed, metal::MetalBuffer staged,
                        metal::MetalBuffer lanes, uint32_t rows, uint32_t lane, uint32_t laneCap,
                        uint32_t stride, uint32_t column, uint32_t width, bool gather);
  static void laneTokens(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer staged,
                         metal::MetalBuffer lanes, uint32_t rows, uint32_t lane, uint32_t laneCap);
  // Copies float32 rows, including between nonoverlapping regions of the same buffer.
  static void addFloat(metal::CommandGraph &graph, metal::MetalBuffer source,
                       RowRegion from, metal::MetalBuffer destination, RowRegion to,
                       uint32_t rows, uint32_t width);
};

} // namespace splash::ops
