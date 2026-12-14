// Apple7/8 narrow hyper-connection down projection. The unsplit column tile
// has eight independent sums per output, one per simdgroup. Split each of
// those walks across lanes, then add the groups of 32 products in the same
// order. Keeping the eight sums in one threadgroup needs no device scratch.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"

kernel void gguf_column_l_ordered(device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                                  device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                                  device bfloat *output [[buffer(4)]], constant GgufColumnParams &p [[buffer(5)]],
                                  uint tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Rows = GGUF_COLUMN_ROWS;
  constexpr uint Lanes = GGUF_COLUMN_ORDERED_LANES, Columns = GGUF_COLUMN_ORDERED_COLUMNS;
  static_assert(Lanes * Columns == 32, "one simdgroup covers a whole tile");
  threadgroup half2 table[kQuantPairTableEntries];
  threadgroup float parts[GGUF_COLUMN_SPLITS][Rows][Columns];
  const uint groups = p.input_size / 32;
  const uint first = sg * groups / GGUF_COLUMN_SPLITS, last = (sg + 1) * groups / GGUF_COLUMN_SPLITS;
  const uint local = lane % Columns, column = tile * Columns + local;
  float sums[Rows] = {};
  fused_formats()(p.format, [&](auto f) {
    using F = decltype(f);
    quant_pair_table<F>(table, sg * 32 + lane, GGUF_COLUMN_THREADS);
    // Lanes c, c+8, c+16 and c+24 compute four consecutive dot products.
    // Broadcast them in K order before starting the next four.
    for (uint g = first + lane / Columns; g < last; g += Lanes) {
      float one[Rows];
      column_dot<F, Rows>(input, p.rows, p.input_size, w0, w1, meta, column, g, g + 1, table, one);
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= p.rows) break;
#pragma unroll
        for (uint i = 0; i < Lanes; ++i)
          sums[r] += simd_shuffle(one[r], ushort(local + i * Columns));
      }
    }
  });
  if (lane < Columns)
    for (ushort r = 0; r < p.rows; ++r) parts[sg][r][lane] = sums[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg || lane >= Columns) return;
  for (ushort r = 0; r < p.rows; ++r) {
    float total = 0;
    for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += parts[s][r][lane];
    const ulong at = ulong(r) * p.out_stride + p.out_offset + column;
    output[at] = gguf_epilogue<EpHyperLow>(total, input, at);
  }
}
