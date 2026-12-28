#include "DenseAttention.hpp"

#include "metal/abi/DenseAttention.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelCalibration.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

// About as many threadgroups of dense_attention_lanes as a core runs side by side. A dispatch takes the heads that run
// at once: they read the same keys and values together, where a later wave's threadgroups would read others.
constexpr uint32_t kWaveThreadgroups = 20;

uint32_t roundUp(uint32_t value, uint32_t multiple) noexcept { return (value + multiple - 1) / multiple * multiple; }

void requireTensor(const HeadTensor &tensor, uint32_t heads, uint32_t rows, uint32_t width, const char *what) {
  const uint64_t last = uint64_t{heads - 1} * tensor.headStride + uint64_t{rows - 1} * tensor.rowStride + width;
  requireBytes(tensor.buffer, last * 2, what);
}

// The Apple7/8 kernel (shared/vision_mma.metal) stages keys and values in
// 16-byte runs of eight bf16, so their view offsets and strides must align.
constexpr uint32_t kMmaRunElements = 8;

void requireRuns(const HeadTensor &tensor, const char *what) {
  if (tensor.buffer.offsetBytes() % (kMmaRunElements * sizeof(uint16_t)))
    throw std::invalid_argument(std::string(what) + " view offset must be a multiple of 16 bytes");
  if (tensor.headStride % kMmaRunElements || tensor.rowStride % kMmaRunElements)
    throw std::invalid_argument(std::string(what) + " strides must be multiples of " +
                                std::to_string(kMmaRunElements) + " elements");
}

} // namespace

DenseAttention::DenseAttention(const DeviceCapabilities &device) noexcept
    : lanes_(KernelCalibration::of(device).matmulLanes == MatmulLanes::Quads),
      cores_(KernelCalibration::of(device).cores), mma_(device.isApple7Or8()) {}

uint32_t DenseAttention::paddedQueries(uint32_t rows) const noexcept {
  return roundUp(rows, mma_ ? SPLASH_DENSE_ATTENTION_MMA_ROWS : SPLASH_DENSE_ATTENTION_ROWS);
}

uint32_t DenseAttention::paddedKeys(uint32_t rows) noexcept { return roundUp(rows, SPLASH_DENSE_ATTENTION_KEYS); }

void DenseAttention::add(metal::CommandGraph &graph, const DenseAttentionTensors &tensors, uint32_t heads,
                         uint32_t dimensions, uint32_t rows, float scale) const {
  const uint32_t padded = splash_dense_attention_padded(dimensions);
  requireTensor(tensors.queries, heads, paddedQueries(rows), padded, "dense attention query");
  requireTensor(tensors.keys, heads, paddedKeys(rows), padded, "dense attention key");
  requireTensor(tensors.values, heads, paddedKeys(rows), dimensions, "dense attention value");
  requireTensor(tensors.output, heads, rows, dimensions, "dense attention output");
  if (mma_) {
    requireRuns(tensors.keys, "dense attention key");
    requireRuns(tensors.values, "dense attention value");
  }
  const DenseAttentionParams params{rows,
                                    scale,
                                    tensors.queries.headStride,
                                    tensors.keys.headStride,
                                    tensors.values.headStride,
                                    tensors.output.headStride,
                                    tensors.queries.rowStride,
                                    tensors.keys.rowStride,
                                    tensors.values.rowStride,
                                    tensors.output.rowStride};
  const uint32_t tile = mma_     ? SPLASH_DENSE_ATTENTION_MMA_ROWS
                        : lanes_ ? SPLASH_DENSE_ATTENTION_LANE_ROWS
                                 : SPLASH_DENSE_ATTENTION_ROWS;
  const uint32_t groups = roundUp(rows, tile) / tile;
  const uint32_t run = lanes_ ? std::bit_floor(std::clamp(kWaveThreadgroups * cores_ / groups, 1U, heads)) : heads;
  for (uint32_t first = 0; first < heads; first += run) {
    const auto from = [&](const HeadTensor &tensor) { return tensor.buffer.from(uint64_t{first} * tensor.headStride * 2); };
    graph.add((mma_ ? "dense_attention_mma_" : lanes_ ? "dense_attention_lanes_" : "dense_attention_") +
                  std::to_string(dimensions),
              {from(tensors.queries), from(tensors.keys), from(tensors.values), from(tensors.output)}, params,
              {groups, std::min(run, heads - first), 1},
              {mma_     ? SPLASH_DENSE_ATTENTION_MMA_THREADS
               : lanes_ ? SPLASH_DENSE_ATTENTION_LANE_THREADS
                        : splash_dense_attention_threads(dimensions),
               1, 1});
  }
}

} // namespace splash::ops
