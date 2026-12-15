#pragma once

#include "ops/AneFfn.hpp"
#include "ops/RowCopy.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

namespace splash::ops::ane_sparse {

// Independent sparse products for the 27B fixture. Share the native base FFN,
// activations, W8A8 reductions and final rounding; the operator witnesses
// separately check the activation difference and the final join.
// No candidate ranks, staged adapter weights or computed deltas are inputs.
class Reference;
inline Reference *active = nullptr;

class Reference final {
  static constexpr uint32_t block = 512, rank = 32, slot = rank - 1;
  metal::MetalBuffer coefficients_, codes_, scales_, first_;
  uint32_t hidden_, gpu_, trailing_;
  float a_, b_, undo_;

public:
  uint32_t projections = 0;
  Reference(metal::MetalBackend &backend, uint32_t hidden, uint32_t intermediate, uint32_t trailing,
            float a, float b, float scale)
      : hidden_(hidden), gpu_(intermediate - trailing), trailing_(trailing), a_(a), b_(b * scale) {
    if (active || trailing < block || trailing % block || trailing >= intermediate || a <= 0)
      throw std::logic_error("invalid sparse split reference");
    const auto zeros = [&](size_t bytes) {
      auto buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "sparse ANE reference");
      std::memset(buffer.contents(), 0, bytes);
      return buffer;
    };
    first_ = backend.allocateBuffer(128 * sizeof(uint16_t), metal::BufferStorage::Private, "first intermediate");
    // The last logical channel is the last entry of the first physical block.
    // Use a different lane from either logical rank for the native dot product.
    coefficients_ = zeros(size_t{trailing} * rank * sizeof(_Float16));
    static_cast<_Float16 *>(coefficients_.contents())[(block - 1) * rank + slot] = _Float16(b_ / 64);
    codes_ = zeros(size_t{rank} * trailing);
    auto *row = static_cast<int8_t *>(codes_.contents()) + slot * trailing;
    std::mt19937 signs(20260930);
    for (uint32_t i = 0; i < block; ++i) {
      const bool negative = (signs() & 1) != (std::popcount(i & (block - 1)) & 1);
      row[i] = negative ? -127 : 127;
    }
    // Every nonzero coefficient of the rotated impulse has the same magnitude.
    int exponent;
    const float mantissa = std::frexp(a / std::sqrt(float(block)), &exponent);
    undo_ = std::ldexp(1.0f, exponent);
    const uint32_t bits = std::bit_cast<uint32_t>(mantissa * 128 / 127);
    const uint32_t rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000;
    scales_ = zeros(rank * sizeof(_Float16));
    static_cast<_Float16 *>(scales_.contents())[slot] = _Float16(std::bit_cast<float>(rounded));
    active = this;
  }
  ~Reference() { active = nullptr; }
  Reference(const Reference &) = delete;
  Reference &operator=(const Reference &) = delete;

  void stage(metal::CommandGraph &graph, const ane::Surface &gate, const ane::Surface &up,
             std::span<const ane::Surface> down, std::span<const uint32_t> widths,
             const ane::Surface &scale, uint32_t channels) const {
    if (channels != trailing_) throw std::logic_error("sparse reference share changed");
    for (const auto *surface : {&gate, &up})
      RowCopy::add(graph, coefficients_, {0, rank, 0}, surface->buffer, {0, surface->strideBytes / 2, 0},
                   channels, rank);
    // RowCopy copies pairs of adjacent int8 codes verbatim.
    uint32_t offset = 0;
    for (size_t i = 0; i < widths.size(); ++i) {
      RowCopy::add(graph, codes_, {0, channels / 2, offset / 2}, down[i].buffer,
                   {hidden_, down[i].strideBytes / 2, 0}, rank, widths[i] / 2);
      offset += widths[i];
    }
    RowCopy::add(graph, scales_, {0, 1, 0}, scale.buffer, {hidden_, scale.strideBytes / 2, 0}, rank, 1);
  }

  void trailing(metal::CommandGraph &graph, metal::MetalBuffer x, const ane::Surface &token,
                const ane::Surface &gate, const ane::Surface &up, uint32_t rows) const {
    if (rows != 128 || gate.strideBytes != up.strideBytes) throw std::logic_error("sparse reference tile changed");
    struct Params { uint32_t hidden, stride; float a; };
    graph.add("sparse_ane_inputs", {x, token.buffer, gate.buffer, up.buffer},
              Params{hidden_, gate.strideBytes / 2, a_}, {rank, 1, 1}, {rows, 1, 1});
  }

  void leading(metal::CommandGraph &graph, const PrefillFfnBuffers &ffn, uint32_t rows) const {
    struct Params { uint32_t hidden, width; float coefficient; };
    graph.add("sparse_ane_leading", {ffn.normalized, ffn.gateScratch, ffn.intermediate},
              Params{hidden_, gpu_, a_ * b_}, {1, 1, 1}, {rows, 1, 1});
    addLoRASwiGlu(graph, ffn.gateScratch, ffn.intermediate, rows * gpu_);
    RowCopy::add(graph, ffn.intermediate, {0, gpu_, 0}, first_, {0, 1, 0}, rows, 1);
  }

  void project(metal::CommandGraph &graph, metal::MetalBuffer correction, metal::MetalBuffer partial,
               metal::MetalBuffer token, uint32_t stride, uint32_t rows) {
    ++projections;
    struct Params { uint32_t hidden, stride; float a, b, undo; };
    graph.add("sparse_ane_down", {correction, partial, token, first_},
              Params{hidden_, stride, a_, b_, undo_}, {hidden_ / 256, rows, 1});
  }
};
} // namespace splash::ops::ane_sparse
