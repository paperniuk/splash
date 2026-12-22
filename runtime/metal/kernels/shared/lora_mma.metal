// Apple7/8's kernel of lora.metal's lora_tile: the same tile, bindings and
// epilogues on fp32 simdgroup matrices, a simdgroup per 32 rows x 64 columns.
// The bf16 operands widen exactly; the reduction order differs from MPP.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/Lora.h"
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/sgmatrix.h"

constant constexpr uint kRowBlocks = 4, kColumnBlocks = GGUF_STAGED_COLUMNS / 8;

__attribute__((always_inline)) inline float lora_widen(bfloat v) {
  return as_type<float>(uint(as_type<ushort>(v)) << 16);
}

template <GgufEpilogue Ep, class Out>
kernel void lora_tile_mma(device const float *sums [[buffer(0)]], device const bfloat *t [[buffer(1)]],
                          device const bfloat *b0 [[buffer(2)]], device const bfloat *b1 [[buffer(3)]],
                          device const bfloat *b2 [[buffer(4)]], device const bfloat *aux [[buffer(5)]],
                          device Out *y [[buffer(6)]], constant LoraTileParams &p [[buffer(7)]],
                          uint2 tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  // The threadgroup's segment s, its tile within it and the segment's first column.
  uint s = 0, local = tile.x, column = p.column;
  for (; s < 2; ++s) {
    const uint tiles = (p.cols[s] + GGUF_STAGED_COLUMNS - 1) / GGUF_STAGED_COLUMNS;
    if (local < tiles) break;
    local -= tiles;
    column += p.cols[s];
  }
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  // C^T = B t^T: a lane holds output column 8 i + fm of rows 8 j + fn and the next.
  const uint column0 = local * GGUF_STAGED_COLUMNS + l.fm, row0 = tile.y * kRowBlocks * 8 + l.fn;
  float2 acc[kColumnBlocks][kRowBlocks];
#pragma unroll
  for (uint i = 0; i < kColumnBlocks; ++i)
#pragma unroll
    for (uint j = 0; j < kRowBlocks; ++j) acc[i][j] = float2(0.0f);
  if (p.lora.flags & (1u << s)) {
    const uint rank = p.lora.rank;
    device const bfloat *x = t + ulong(row0) * p.lora.t_stride + p.lora.t_offset[s] + l.fm;
    device const bfloat *w = (s == 0 ? b0 : s == 1 ? b1 : b2) + ulong(column0) * rank + l.fn;
    for (uint k = 0; k < rank; k += 8) {
      float2 values[kRowBlocks];
#pragma unroll
      for (uint j = 0; j < kRowBlocks; ++j) {
        device const bfloat *row = x + ulong(8 * j) * p.lora.t_stride + k;
        values[j] = float2(lora_widen(row[0]), lora_widen(row[p.lora.t_stride]));
      }
#pragma unroll
      for (uint i = 0; i < kColumnBlocks; ++i) {
        device const bfloat *weights = w + ulong(8 * i) * rank + k;
        const float2 a(lora_widen(weights[0]), lora_widen(weights[1]));
#pragma unroll
        for (uint j = 0; j < kRowBlocks; ++j) sgmatrix::mma_acc<float>(acc[i][j], a, values[j]);
      }
    }
  }
#pragma unroll
  for (uint i = 0; i < kColumnBlocks; ++i)
#pragma unroll
    for (uint j = 0; j < kRowBlocks; ++j)
#pragma unroll
      for (uint e = 0; e < 2; ++e) {
        const uint row = row0 + 8 * j + e, c = column0 + 8 * i;
        if (row >= p.rows || c >= p.cols[s]) continue;
        const ulong at = ulong(row) * p.row_stride + column + c;
        y[at] = gguf_epilogue<Ep, Out>(sums[at] + acc[i][j][e], aux, at);
      }
}
template <class Out>
using LoraTileMmaKernel = void(device const float *, device const bfloat *, device const bfloat *,
                               device const bfloat *, device const bfloat *, device const bfloat *, device Out *,
                               constant LoraTileParams &, uint2, uint);
template [[host_name("lora_tile_mma_a")]] kernel LoraTileMmaKernel<bfloat> lora_tile_mma<EpNone, bfloat>;
template [[host_name("lora_tile_mma_a_f32")]] kernel LoraTileMmaKernel<float> lora_tile_mma<EpNone, float>;
template [[host_name("lora_tile_mma_r")]] kernel LoraTileMmaKernel<bfloat> lora_tile_mma<EpResidual, bfloat>;
template [[host_name("lora_tile_mma_g")]] kernel LoraTileMmaKernel<bfloat> lora_tile_mma<EpUpWithGate, bfloat>;
