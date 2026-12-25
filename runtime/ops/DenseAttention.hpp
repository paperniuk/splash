#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>

namespace splash::ops {

// bf16; element (head, row, dimension) is at head * headStride + row * rowStride + dimension.
struct HeadTensor final {
  metal::MetalBuffer buffer;
  uint32_t headStride = 0;
  uint32_t rowStride = 0;
};

// Queries and keys pad each head's dimensions with zeros (splash_dense_attention_padded).
struct DenseAttentionTensors final {
  HeadTensor queries, keys, values, output;
};

class DenseAttention final {
public:
  explicit DenseAttention(const DeviceCapabilities &device) noexcept;

  // Whole tiles of 32, or of 64 on Apple7/8.
  [[nodiscard]] uint32_t paddedQueries(uint32_t rows) const noexcept;
  // Whole tiles of 128, finite past the rows.
  [[nodiscard]] static uint32_t paddedKeys(uint32_t rows) noexcept;
  // softmax(q k^T scale) v, every row over all `rows` keys; heads are of 64, 72 or 96 dimensions. On Apple7/8 the keys'
  // and values' offsets are multiples of 16 bytes and their strides of eight elements.
  void add(metal::CommandGraph &graph, const DenseAttentionTensors &tensors, uint32_t heads, uint32_t dimensions,
           uint32_t rows, float scale) const;

private:
  // The kernel that keeps its scores in matmul2d's lanes, and Apple7/8's of simdgroup matrix operations.
  bool lanes_, mma_;
};

} // namespace splash::ops
