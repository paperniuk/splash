#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"

#include <metal_stdlib>
using namespace metal;

// The column tile: a GEMV of few rows in registers, a lane an output column. Includers set
// `#pragma clang fp reassociate(off)` first.

// NVFP4 and NVFP4_64 with Fp4Raw: the column tile reads each pair of codes' values from the pair table as they are
// (kFP4Values, twice the E2M1 value, exact in half) and multiplies each 16-group's chain by its scale once, where each
// weight was scaled and rounded to half: a one-row Inkling-2-Mini expert layer of its GGUF took 0.180 ms instead of
// 0.182 and an eight-row one 0.886 instead of 0.905 on an M1 Max (gguf-moe-benchmark inkling), and their products are
// exact. The sums round differently from scaled weights', so only the Apple7/8 MoE column tiles (moe_gguf_mma.metal)
// opt in; the other callers, Apple9+'s among them, keep scaled weights and their bits.
template <class F, bool Fp4Raw>
constant constexpr bool kFp4Raw = Fp4Raw && (F::Id == GGUF_FMT_NVFP4 || F::Id == GGUF_FMT_NVFP464);

// Each row's sum over groups [g_begin, g_end) of K, of its first `rows` rows (at most Rows): per group one fp32 chain
// of its 32 products in element order, then added to the row's sum. Every row sums alone, so a row's result does not
// depend on the other rows, on its place among them or on Rows. The chain is written as multiplies and adds, whose
// order `reassociate(off)` keeps: Metal's fma() is emitted with every fast-math flag, reassociation among them, which
// the pragma does not clear. Each product of a half weight and a bf16 input is exact in fp32, so fused or not, every
// step rounds once (and as fast as the fma() chain). Each thread loads the next group's payload while the group's FMAs
// run, and its meta unit when the next group enters a new one, and reads the activations 16 bytes at a time (their
// rows of K, a multiple of 64, start 16-byte aligned in page-aligned buffers).
// Row r of the rows lies at row_at(r), each row's K inputs in order: a matrix's rows (column_dot), or rows a
// table names (the MoE gate/up pass's rows read in place, kernels/shared/moe_gguf.metal).
// The sums run in registers: in a function that is not inlined, `sums` is the caller's memory. SumScales multiplies a
// grid's scales, of elements 0..15 and 16..31, into their sums, not into each weight: Apple9 may lose by it.
template <class F, ushort Rows, bool SumScales = false, bool Fp4Raw = false, class RowAt>
inline void column_dot_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                            device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                            thread float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  float totals[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) totals[r] = 0.0f;
  typename F::Payload w =
      F::load(tw0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g_begin) * QUANT_TILE_ROWS * F::P1);
  typename F::Meta m = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  constexpr bool Grid = SumScales && F::Kind == QuantGrid;
  for (uint g = g_begin; g < g_end; ++g) {
    half4 v[8];   // v[i]: elements 4i..4i+3 of the group
    float2 scales;
    if constexpr (Grid) {
      scales = F::coef(m, F::chunk(w, 0)).s;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const typename F::Chunk q = F::chunk(w, c);
        const uint2 words = F::words(q);
        v[c] = as_type<half4>(F::halves(words.x));
        v[4 + c] = as_type<half4>(F::halves(words.y));
        quant_grid_signs<F>(q, v[c], v[4 + c]);
      }
    } else if constexpr (kFp4Raw<F, Fp4Raw>) {
      scales = F::coef(m, ushort(g % F::MetaGroups)).s;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uchar4 b = as_type<uchar4>(F::indices(F::chunk(w, c)));
        v[c] = half4(tl[b.x], tl[b.y]);
        v[4 + c] = half4(tl[b.z], tl[b.w]);
      }
    } else {
      dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), tl,
                          [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                            v[c] = lo;
                            v[4 + c] = hi;
                          });
    }
    if (g + 1 < g_end) {
      w = F::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      const auto xr = input_cast<uint4>(row_at(r) + g * 32);
      float sum = 0.0f, first = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        if ((Grid || kFp4Raw<F, Fp4Raw>) && i == 4) {
          first = sum;
          sum = 0.0f;
        }
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      if constexpr (kFp4Raw<F, Fp4Raw>) sum = first * scales.x + sum * scales.y;
      // As fma(): of two products in one sum the compiler would fuse either, and a row's bits would hang on r.
      totals[r] = Grid ? fma(sum, scales.y, fma(first, scales.x, totals[r])) : totals[r] + sum;
    }
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = totals[r];
}
// The rows of the matrix x of rows of K inputs.
template <class F, ushort Rows, bool Fp4Raw = false, class Input>
inline void column_dot(Input x, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                       device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                       thread float (&sums)[Rows]) {
  column_dot_rows<F, Rows, false, Fp4Raw>([&](uint r) { return x + ulong(r) * input_size; }, rows, input_size, w0, w1, meta, column,
                           g_begin, g_end, tl, sums);
}

// Keep one row's registers for a single live row. With two or more live rows, decode each weight once and accumulate
// every row in column_dot's order. On an M1 Max this cut Q8_0 expert layer time by 4-6% for 2 to 24 pooled rows
// (gguf-moe-benchmark 35b).
template <class F, ushort Rows, bool Fp4Raw = false, class RowInput>
inline void column_dot_rows_independent(RowInput row_input, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                            device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                            thread float (&sums)[Rows]) {
  if (Rows >= 2 && rows >= 2) {
    column_dot_rows<F, Rows, false, Fp4Raw>(row_input, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl, sums);
    return;
  }
  for (ushort r = 0; r < Rows; ++r) {
    float one[1] = {0.0f};
    if (r < rows)
      column_dot<F, 1, Fp4Raw>(row_input(r), 1, input_size, w0, w1, meta, column, g_begin, g_end, tl, one);
    sums[r] = one[0];
  }
}

// column_dot of two weight sets over the same activations, as a gate/up pass needs them (moe_gguf_mma.metal): each
// set's chain runs in column_dot's order, so `first` and `second` are bitwise column_dot's sums, but the two chains
// run interleaved, so their FMAs overlap, and each activation load serves both.
template <class F, ushort Rows>
inline void column_dot_pair(device const bfloat *x, uint rows, uint input_size, device uchar *a0, device uchar *a1,
                            device uchar *ameta, device uchar *b0, device uchar *b1, device uchar *bmeta, uint column,
                            threadgroup half2 *tl, thread float (&first)[Rows], thread float (&second)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const ulong at = ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row;
  const ulong meta_at = ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row;
  device uchar *ta0 = a0 + at * F::P0, *ta1 = a1 + at * F::P1, *tameta = ameta + meta_at * F::MetaBytes;
  device uchar *tb0 = b0 + at * F::P0, *tb1 = b1 + at * F::P1, *tbmeta = bmeta + meta_at * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) first[r] = second[r] = 0.0f;
  typename F::Payload wa = F::load(ta0, ta1), wb = F::load(tb0, tb1);
  typename F::Meta ma = F::loadMeta(tameta), mb = F::loadMeta(tbmeta);
  for (uint g = 0; g < groups; ++g) {
    half4 va[8], vb[8];
    dequant32_chunks<F>(wa, ma, ushort(g % F::MetaGroups), tl,
                        [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                          va[c] = lo;
                          va[4 + c] = hi;
                        });
    dequant32_chunks<F>(wb, mb, ushort(g % F::MetaGroups), tl,
                        [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                          vb[c] = lo;
                          vb[4 + c] = hi;
                        });
    if (g + 1 < groups) {
      wa = F::load(ta0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, ta1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      wb = F::load(tb0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, tb1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups) {
        ma = F::loadMeta(tameta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
        mb = F::loadMeta(tbmeta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
      }
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const uint4 *xr = reinterpret_cast<device const uint4 *>(x + ulong(r) * input_size + g * 32);
      float sa = 0.0f, sb = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), av = float4(va[i]), bv = float4(vb[i]);
        sa = sa + av.x * xv.x;
        sb = sb + bv.x * xv.x;
        sa = sa + av.y * xv.y;
        sb = sb + bv.y * xv.y;
        sa = sa + av.z * xv.z;
        sb = sb + bv.z * xv.z;
        sa = sa + av.w * xv.w;
        sb = sb + bv.w * xv.w;
      }
      first[r] += sa;
      second[r] += sb;
    }
  }
}
