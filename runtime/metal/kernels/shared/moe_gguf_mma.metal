// GGUF MoE experts for Apple7/8 (M1/M2) on the simdgroup MMA tile (kernels/common/gguf_mma_tile.h): the bindings,
// grids and outputs of moe_expert_gguf_m<rows>_gate_up[_mixed] and _down (kernels/shared/moe_gguf.metal), whose MPP
// matmul2d runs far below the MMA rate there. A tile runs the 8-, 16-, 24- or 32-row MMAs that hold its live rows, over the
// tiles of its pass's range (MOE_TILES_*, metal/abi/MoE.h).
#pragma clang fp reassociate(off)
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/gguf_mma_tile.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/softcapped_swiglu.h"

using namespace gguf_mma;

namespace gguf_mma {
struct RoutedInputPair {
  device const bfloat *first;
  device const bfloat *second;
};

template <uint FM>
inline void load_inputs(RoutedInputPair pair, uint, uint k0, sgmatrix::Lane lane, thread uint2 (&v)[FM][2]) {
  static_assert(FM == 1, "the routed pair serves one row fragment");
  const uint column = k0 + 4 * (lane.fm >> 1) + 16 * (lane.fm & 1);
  v[0][0] = *reinterpret_cast<device const uint2 *>(pair.first + column);
  v[0][1] = *reinterpret_cast<device const uint2 *>(pair.second + column);
}
}

template <uint Routes>
inline auto moe_mma_inputs(device bfloat *input, device const uchar *routes, MoeTileDescriptor tile,
                           uint width, sgmatrix::Lane lane) {
  if constexpr (Routes) {
    device const uint *grouped = reinterpret_cast<device const uint *>(routes) + tile.first_row;
    const uint last = tile.rows - 1;
    return RoutedInputPair{input + ulong(grouped[min(uint(lane.fn), last)] / Routes) * width,
                           input + ulong(grouped[min(uint(lane.fn) + 1, last)] / Routes) * width};
  } else {
    return input + ulong(tile.first_row) * width;
  }
}

// A pass decodes its tensors' formats alone, as moe_gguf.metal's do: function constants 0 and 1 for the down pass
// (routed, shared) and 0-3 for the gate/up pass (ops/MoE.cpp passFormats: each once in ascending order, the last
// repeated past them). With every format's loops a pipeline holds each format's MMA walk for each live-row height,
// which the Metal compiler takes minutes to build on an M1 or M2, on the thread that first dispatches it.
constant uint kMmaMoeFormat0 [[function_constant(0)]];
constant uint kMmaMoeFormat1 [[function_constant(1)]];
constant uint kMmaMoeFormat2 [[function_constant(2)]];
constant uint kMmaMoeFormat3 [[function_constant(3)]];

// Tiles of at most GGUF_COLUMN_ROWS live rows may take the column tile, which rounds differently from the MMA. A
// build of this file for the tests alone (SPLASH_MMA_STAGED_TILES, dev/native.mk: TEST_STAGED_EXPERTS_LIB) declares
// moe_gguf.metal's function constant 6, with which the instrumented backend (BackendInstrumentation::stageExpertTiles)
// runs every tile on the MMA of its live rows, so that a row's bits do not depend on the rows that share its tile. The
// shipped library does not hold it here: the linker would then reorder the declarations of moe_gguf.metal's kernels.
#ifdef SPLASH_MMA_STAGED_TILES
constant bool kMoeStagedOnly [[function_constant(MOE_CONSTANT_STAGED_ONLY)]];
constant bool kMmaMoeColumnTiles = !is_function_constant_defined(kMoeStagedOnly) || !kMoeStagedOnly;
#else
constant constexpr bool kMmaMoeColumnTiles = true;
#endif

template <uint Count> struct moe_mma_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if constexpr (Count > 3)
      if (kMmaMoeFormat3 != kMmaMoeFormat2 && format == kMmaMoeFormat3) return quant_format_switch(kMmaMoeFormat3, body);
    if constexpr (Count > 2)
      if (kMmaMoeFormat2 != kMmaMoeFormat1 && format == kMmaMoeFormat2) return quant_format_switch(kMmaMoeFormat2, body);
    if (kMmaMoeFormat1 != kMmaMoeFormat0 && format == kMmaMoeFormat1) return quant_format_switch(kMmaMoeFormat1, body);
    quant_format_switch(kMmaMoeFormat0, body);
  }
};

// Writes value(v, row, column) for the elements of `acc` in the tile's `live` rows to `out`, rows `stride` apart; row and
// column are the element's less the lane's own (l.fn, l.fm). A tile's grouped rows start at its first_row and the next
// tile's follow its live rows (moe_expert_slab.h), so a partial tile's padding rows are the next tile's. One pointer a
// lane and 32-bit offsets that every lane shares: with a 64-bit address an element beside the 32 live sums, the store
// and not the K loop set the 32-row down pass's registers, and an M1 Pro's core held 7 of its threadgroups, not 10.
template <uint FM, class Value>
inline void moe_mma_store(thread float2 (&acc)[FN][FM], sgmatrix::Lane l, uint live, device bfloat *out, uint stride,
                          Value value) {
  device bfloat *first = out + (l.fn * stride + l.fm);
#pragma unroll
  for (uint r = 0; r < FM; ++r)
#pragma unroll
    for (uint e = 0; e < 2; ++e)
      if (8 * r + e + l.fn < live)
#pragma unroll
        for (uint i = 0; i < FN; ++i)
          first[(8 * r + e) * stride + 8 * i] = value(acc[i][r][e], 8 * r + e, 8 * i);
}

// The grid formats on the column tile in a pass of Rows-row tiles (moe_mma_column_format but Q2_0, which the passes
// run on their own paths). Their path is in the 8-row passes alone: in the 32-row pass it gained 6-12% on Flash-Next's
// 64- and 128-row prefill chunks but cost its 2048-row chunk 0.6% with IQ2_XXS experts (M2 Max).
template <ushort Rows> constexpr bool moe_mma_grid_column_format(uint format) {
  return format != FmtQ20::Id && moe_mma_column_format(format, Rows);
}
// Whether one of a pass's formats (function constants 0 to Count - 1) is such a grid format: a constant of the
// pipeline, so a pass of none holds none of their column path, and Q2_0's pipelines stay as they were.
template <ushort Rows, uint Count> inline bool moe_mma_grid_column_pass() {
  bool any = moe_mma_grid_column_format<Rows>(kMmaMoeFormat0) || moe_mma_grid_column_format<Rows>(kMmaMoeFormat1);
  if constexpr (Count > 2)
    any = any || moe_mma_grid_column_format<Rows>(kMmaMoeFormat2) || moe_mma_grid_column_format<Rows>(kMmaMoeFormat3);
  return any;
}
// Whether one of a pass's formats is Q2_0. A pass of none leaves its column path out, whose registers would bound the
// threads of every other tile.
template <uint Count> inline bool moe_mma_q20_pass() {
  bool any = kMmaMoeFormat0 == FmtQ20::Id || kMmaMoeFormat1 == FmtQ20::Id;
  if constexpr (Count > 2) any = any || kMmaMoeFormat2 == FmtQ20::Id || kMmaMoeFormat3 == FmtQ20::Id;
  return any;
}
// Runs body(f) for `format` when it is such a grid format.
template <ushort Rows, uint Count, class Body> inline void moe_mma_grid_column(uint format, Body body) {
  moe_mma_formats<Count>()(format, [&](auto f) {
    if constexpr (moe_mma_grid_column_format<Rows>(decltype(f)::Id)) body(f);
  });
}

// The column tile of the grid formats (column_dot_rows_independent, Fp4Raw) with each group's values from mma_chunks:
// a codebook's pair-table entries and, with Codes (after mma_pair_table<F, true>), a nibble-code format's codes found
// by byte offsets two to a word, with Q4_K's header repacked (mma_meta). The same values in the same chains as
// gguf_column_tile.h's, where the one-row loops spent 40 instructions a group on IQ4_XS's 16 table addresses and 76
// on Q4_K's nibbles and halves.
//
// K-quants decoded directly here:
// - Q6_K and Q3_K (kCenteredRaw): decode (code - zero) / Scale into exact halves without per-weight float scaling or
//   half rounding, and multiply each 16-group's chain by its scale once (same deferred-scale trade-off as Fp4Raw in
//   gguf_column_tile.h; Q3_K also unpacks its 12 packed scale bytes once per 8-group unit in Q3KMeta).
// - Q5_K and Q4_K without a code table (gate/up and 8-row down): repack the K4 header once per 8-group unit
//   (MmaK4Meta) and unpack unsigned codes as fp16 subnormals (code * 2^-24) scaled by 2^24 * s + m (bit-identical to
//   staged_linear, avoiding quant_nibble_pairs / 1024 + code - 1024 and per-group quant_k4_coef).
// Other formats, whose decode mma_chunks does not change, run gguf_column_tile.h's.
template <class F> constant constexpr bool kQ6KRaw = F::Id == GGUF_FMT_Q6K;
template <class F> constant constexpr bool kQ3KRaw = F::Id == GGUF_FMT_Q3K;
template <class F> constant constexpr bool kQ5KRaw = F::Id == GGUF_FMT_Q5K;
template <class F, bool Codes> constant constexpr bool kQ4KSubnormal = !Codes && is_same_v<F, FmtQ4K>;
template <class F> constant constexpr bool kCenteredRaw = kQ6KRaw<F> || kQ3KRaw<F>;
template <class F>
constant constexpr bool kAf3Raw =
    F::Id == GGUF_FMT_AF3G32 || F::Id == GGUF_FMT_AF3G64 || F::Id == GGUF_FMT_AF3G128;
template <class F, bool Codes>
constant constexpr bool kMmaColumnChunks =
    !kFp4Raw<F, true> && (F::Kind == QuantCodebook || (Codes && kNibbleCodes<F>) || kCenteredRaw<F> || kAf3Raw<F> ||
                          kQ5KRaw<F> || kQ4KSubnormal<F, Codes>);
inline half2 q6k_raw_pair(uint2 q, uint f) {
  const uint at = f == 0 ? q.x << 4 : f == 1 ? q.x : q.x >> (4 * (f - 1));
  const uint high = f == 3 ? q.y >> 4 : q.y << (8 - 4 * f);
  return as_type<half2>((at & 0x00F000F0u) | (high & 0x03000300u) | 0x3C003C00u) - half2(1.5h);
}
inline half2 q3k_raw_pair(uint2 q, uint f) {
  const uint low = f == 0 ? q.x << 7 : f == 1 ? q.x << 3 : q.x >> (4 * f - 7);
  return as_type<half2>((low & 0x01800180u) | ((q.y << (9 - 2 * f)) & 0x02000200u) | 0x3C003C00u) - half2(1.5h);
}
inline half2 q5k_raw_pair(uint2 q, uint f) {
  const uint low = f == 0 ? q.x : q.x >> (4 * f);
  const uint high = f == 3 ? q.y >> 2 : q.y << (4 - 2 * f);
  return as_type<half2>((low & 0x000F000Fu) | (high & 0x00100010u));
}
inline half2 q4k_raw_pair(uint q, uint f) {
  return as_type<half2>((f == 0 ? q : q >> (4 * f)) & 0x000F000Fu);
}
inline half2 af3_raw_pair(uint2 q, uint f) {
  const uint low = (f == 0 ? q.x : q.x >> (4 * f)) & 0x00030003u;
  const uint high = (f == 0 ? q.y << 2 : f == 1 ? q.y : q.y >> (2 * f - 2)) & 0x00040004u;
  return as_type<half2>(low | high);
}
struct Q3KMeta {
  float d8;
  uint s0, s1, s2, s3;
};
template <class F, bool Codes>
using ColumnMeta = conditional_t<kQ3KRaw<F>, Q3KMeta,
                                 conditional_t<kQ5KRaw<F> || kQ4KSubnormal<F, Codes>, MmaK4Meta, MmaMeta<F, Codes>>>;
template <class F, bool Codes> inline ColumnMeta<F, Codes> column_meta(typename F::Meta mt) {
  if constexpr (kQ3KRaw<F>) {
    const float d8 = float(as_type<half>(ushort(mt.x & 0xFFFF))) * 8.0f;
    const uint t0 = mt.y, t1 = mt.z, t2 = mt.w;
    return {d8,
            (t0 & 0x0f0f0f0fu) | ((t2 & 0x03030303u) << 4),
            (t1 & 0x0f0f0f0fu) | (((t2 >> 2) & 0x03030303u) << 4),
            ((t0 >> 4) & 0x0f0f0f0fu) | (((t2 >> 4) & 0x03030303u) << 4),
            ((t1 >> 4) & 0x0f0f0f0fu) | (((t2 >> 6) & 0x03030303u) << 4)};
  } else if constexpr (kQ5KRaw<F> || kQ4KSubnormal<F, Codes>) {
    return {mt.x, mt.y & 0x3F3F3F3Fu, (mt.w & 0x0F0F0F0Fu) | ((mt.y >> 2) & 0x30303030u), mt.z & 0x3F3F3F3Fu,
            ((mt.w >> 4) & 0x0F0F0F0Fu) | ((mt.z >> 2) & 0x30303030u)};
  } else {
    return mma_meta<F, Codes>(mt);
  }
}
inline float2 q3k_scale(Q3KMeta m, ushort j) {
  const uint aux = j < 4 ? (j < 2 ? m.s0 : m.s1) : (j < 6 ? m.s2 : m.s3);
  const uint pair = aux >> (16u * (j & 1));
  return m.d8 * float2(float(int(pair & 0xFFu) - 32), float(int((pair >> 8) & 0xFFu) - 32));
}
template <class F, ushort Rows, bool Codes, bool DirectDown = false, class RowAt>
inline void moe_mma_column_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                                device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                                thread float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  // Groups and units by 32-bit offsets from the column's first (plane_group), where a 64-bit multiply-add a group
  // formed each address.
  const auto header = [&](uint u) { return column_meta<F, Codes>(F::loadMeta(plane_group(tmeta, u, F::MetaBytes))); };
  typename F::Payload w = F::load(plane_group(tw0, g_begin, F::P0), plane_group(tw1, g_begin, F::P1));
  ColumnMeta<F, Codes> m = header(g_begin / F::MetaGroups);
  for (uint g = g_begin; g < g_end; ++g) {
    // A header for several groups loads at its unit's first, where the last unit's is dead: loaded with the next
    // payload, it took the place of the one the group's coefficients still read, and the one-row Q4_K loop held both
    // (8 registers, 12 movs a group).
    if constexpr (F::MetaGroups > 1)
      if (g % F::MetaGroups == 0 && g != g_begin) m = header(g / F::MetaGroups);
    half4 v[8];  // v[i]: elements 4i..4i+3 of the group
    float2 scale = float2(0.0f);
    if constexpr (kCenteredRaw<F>) {
      if constexpr (kQ6KRaw<F>) scale = F::coef(m, ushort(g % F::MetaGroups)).s * 64.0f;
      else scale = q3k_scale(m, ushort(g % F::MetaGroups));
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint2 q = F::chunk(w, c);
        if constexpr (kQ6KRaw<F>) {
          v[c] = half4(q6k_raw_pair(q, 0), q6k_raw_pair(q, 1));
          v[4 + c] = half4(q6k_raw_pair(q, 2), q6k_raw_pair(q, 3));
        } else {
          v[c] = half4(q3k_raw_pair(q, 0), q3k_raw_pair(q, 1));
          v[4 + c] = half4(q3k_raw_pair(q, 2), q3k_raw_pair(q, 3));
        }
      }
    } else if constexpr (kAf3Raw<F>) {
      const QuantCoef k = F::coef(m, ushort(g % F::MetaGroups));
      scale = float2(k.s.x * 0x1p24f, k.m.x);
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const uint2 q = F::chunk(w, c);
        v[c] = half4(af3_raw_pair(q, 0), af3_raw_pair(q, 1));
        v[4 + c] = half4(af3_raw_pair(q, 2), af3_raw_pair(q, 3));
      }
    } else if constexpr (kQ5KRaw<F> || kQ4KSubnormal<F, Codes>) {
      const QuantCoef k = mma_coef<F>(m, ushort(g % F::MetaGroups));
      const float s = k.s.x * 0x1p24f, bias = k.m.x;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        if constexpr (kQ5KRaw<F>) {
          const uint2 q = F::chunk(w, c);
          v[c] = half4(fma(float4(half4(q5k_raw_pair(q, 0), q5k_raw_pair(q, 1))), float4(s), float4(bias)));
          v[4 + c] = half4(fma(float4(half4(q5k_raw_pair(q, 2), q5k_raw_pair(q, 3))), float4(s), float4(bias)));
        } else {
          const uint q = F::chunk(w, c);
          v[c] = half4(fma(float4(half4(q4k_raw_pair(q, 0), q4k_raw_pair(q, 1))), float4(s), float4(bias)));
          v[4 + c] = half4(fma(float4(half4(q4k_raw_pair(q, 2), q4k_raw_pair(q, 3))), float4(s), float4(bias)));
        }
      }
    } else {
      mma_chunks<F, Codes>(w, m, ushort(g % F::MetaGroups), tl,
                           [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                             v[c] = lo;
                             v[4 + c] = hi;
                           });
    }
    if (g + 1 < g_end) {
      w = F::load(plane_group(tw0, g + 1, F::P0), plane_group(tw1, g + 1, F::P1));
      if constexpr (F::MetaGroups == 1) m = header(g + 1);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      // moe_mma_column sends singletons to Rows == 1. Both rows are live here for Rows == 2, so the
      // IQ4_XS gate/up and direct Q4_K down loops can unroll without a runtime bound.
      if constexpr (!(Rows == 2 && (DirectDown || (!Codes && is_same_v<F, FmtIQ4XS>)))) {
        if (r >= rows) break;
      }
      device const uint4 *xr = reinterpret_cast<device const uint4 *>(row_at(r) + g * 32);
      float sum = 0.0f, xsum = 0.0f, half_sums[2];
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
        if constexpr (kAf3Raw<F>) xsum += (xv.x + xv.y) + (xv.z + xv.w);
        if constexpr (kCenteredRaw<F>) {
          if (i == 3 || i == 7) {
            half_sums[i / 4] = sum;
            sum = 0.0f;
          }
        }
      }
      if constexpr (kCenteredRaw<F>) sum = half_sums[0] * scale.x + half_sums[1] * scale.y;
      else if constexpr (kAf3Raw<F>) sum = fma(sum, scale.x, xsum * scale.y);
      (void)xsum;
      sums[r] += sum;
    }
  }
}
template <class F, ushort Rows, bool Codes, bool DirectDown = false, class RowInput>
inline void moe_mma_column(RowInput row_input, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                           device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                           thread float (&sums)[Rows]) {
  if constexpr (!kMmaColumnChunks<F, Codes>) {
    column_dot_rows_independent<F, Rows, true>(row_input, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl,
                                               sums);
  } else if (Rows >= 2 && rows >= 2) {
    if constexpr (kAf3Raw<F>)
      column_dot_rows_independent<F, Rows, true>(row_input, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl,
                                                 sums);
    else
      moe_mma_column_rows<F, Rows, Codes, DirectDown>(row_input, rows, input_size, w0, w1, meta, column, g_begin,
                                                      g_end, tl, sums);
  } else {
    for (ushort r = 0; r < Rows; ++r) {
      float one[1] = {0.0f};
      if (r < rows) {
        const auto x = row_input(r);
        moe_mma_column_rows<F, 1, Codes>([&](uint) { return x; }, 1, input_size, w0, w1, meta, column, g_begin, g_end,
                                         tl, one);
      }
      sums[r] = one[0];
    }
  }
}

// Whether a pass's formats (function constants 0 to Count - 1) are all a split format (moe_mma_split_format): its
// grid holds MOE_MMA_SPLIT times its column tiles.
template <ushort Rows, uint Count> inline bool moe_mma_split_pass() {
  bool all = moe_mma_split_format(kMmaMoeFormat0, Rows) && moe_mma_split_format(kMmaMoeFormat1, Rows);
  if constexpr (Count > 2)
    all = all && moe_mma_split_format(kMmaMoeFormat2, Rows) && moe_mma_split_format(kMmaMoeFormat3, Rows);
  return all;
}
// A split pass's column tile: lane l sums column `column + l % W` (W = 32 / MOE_MMA_SPLIT) over part l / W of K's
// groups, and the lanes add the other parts' down to the first W, which hold the W columns' sums.
constant constexpr uint kSplitWidth = 32 / MOE_MMA_SPLIT;
template <ushort Rows, uint Count, class RowInput>
inline void moe_mma_split_column(uint format, RowInput row_input, uint rows, uint K, MoeGgufSegment s, uint column,
                                 uint lane, threadgroup half2 *table, thread float (&sums)[GGUF_COLUMN_ROWS]) {
  const uint groups = K / 32, which = lane / kSplitWidth;
  moe_mma_grid_column<Rows, Count>(format, [&](auto f) {
    moe_mma_column<decltype(f), GGUF_COLUMN_ROWS, false>(row_input, rows, K, s.w0, s.w1, s.meta,
                                                         column + lane % kSplitWidth, which * groups / MOE_MMA_SPLIT,
                                                         (which + 1) * groups / MOE_MMA_SPLIT, table, sums);
  });
  for (uint r = 0; r < GGUF_COLUMN_ROWS; ++r)
    for (uint width = 16; width >= kSplitWidth; width /= 2) sums[r] += simd_shuffle_down(sums[r], width);
}

// Runs body(integral_constant<uint, FM>) with the fewest 8-row fragments that hold a tile's live rows.
template <ushort Rows, class Body> inline void moe_mma_live_rows(uint rows, Body body) {
  if constexpr (Rows == 8) body(integral_constant<uint, 1>{});
  else if (rows <= 8) body(integral_constant<uint, 1>{});
  else if (rows <= 16) body(integral_constant<uint, 2>{});
  else if (rows <= 24) body(integral_constant<uint, 3>{});
  else body(integral_constant<uint, 4>{});
}

// A pass over one projection of the tiles' experts, `value` its stored element. Threadgroup (x, y) computes 64 columns
// of tile y of the pass's range, two simdgroups of 32 columns each.
template <ushort Rows, uint Shared, uint Projection, class Value>
inline void moe_mma_projection(device bfloat *input, device const MoeTileDescriptor *tiles,
                               device const uint *tile_count, device uchar *sw0, device uchar *sw1,
                               device uchar *smeta, device bfloat *output, device const uint *slots,
                               device const float *expert_scales, constant MoeGgufExpertParams &p,
                               constant ulong *chunks, uint2 group, uint simd_lane, uint simd_group,
                               threadgroup half *stage, threadgroup half2 *tl, Value value) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, Projection);
  device bfloat *x = input + ulong(tile.first_row) * p.input_size;
  const ulong out = ulong(tile.first_row) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns, thread_index = simd_group * 32 + simd_lane;
  // A tile of at most GGUF_COLUMN_ROWS live rows runs the column tile (kernels/common/gguf_column_tile.h), as
  // moe_expert_gguf's does: a GEMV in registers without a stage or barrier, where the staged MMA tile's padded 8-row
  // steps and their per-step stage barrier bound a one- or two-row tile, not DRAM. A decode tile of a sparse route
  // (Qwen3.8-Flash-Next: ten of 512 experts a layer) is almost always such a tile (moe_mma_column_format).
  if (kMmaMoeColumnTiles && moe_mma_q20_pass<2>() && moe_column_tile(tiles, t) && s.format == FmtQ20::Id) {
    float sums[GGUF_COLUMN_ROWS];
    column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, p.input_size, s.w0, s.w1, s.meta, origin + simd_lane, 0,
                                             p.input_size / 32, tl, sums);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = value(sums[row] * scale);
    return;
  }
  if (kMmaMoeColumnTiles && moe_mma_grid_column_pass<Rows, 2>() && moe_column_tile(tiles, t) &&
      moe_mma_grid_column_format<Rows>(s.format)) {
    // For Q4_K the 8-row down tile decodes nibbles directly in both paths, saving the code table
    // fill, its barrier and the lookups. Larger tiles reuse the table across more rows.
    float sums[GGUF_COLUMN_ROWS];
    moe_mma_grid_column<Rows, 2>(s.format, [&](auto f) {
      typedef decltype(f) F;
      constexpr bool Codes = !(Rows == 8 && is_same_v<F, FmtQ4K>);
      mma_pair_table<F, Codes>(tl, thread_index, GGUF_STAGED_THREADS);
      moe_mma_column<F, GGUF_COLUMN_ROWS, Codes, !Codes>(
          [&](uint r) { return x + ulong(r) * p.input_size; }, tile.rows, p.input_size, s.w0, s.w1, s.meta,
          origin + simd_lane, 0, p.input_size / 32, tl, sums);
    });
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * p.output_size + origin + simd_lane] = value(sums[row] * scale);
    return;
  }
  moe_mma_live_rows<Rows>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    moe_mma_formats<2>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      constexpr bool Codes = !(Rows == 8 && is_same_v<F, FmtQ4K>);
      mma_pair_table<F, Codes>(tl, thread_index, GGUF_STAGED_THREADS);
      accumulate<F, FM, Rows == 8, Codes>(x, s.w0, s.w1, s.meta, p.input_size, origin,
                                         stage + simd_group * kSimdgroupStage, tl, simd_lane, 0, p.input_size / kStep,
                                         acc);
    });
    // Reload the tile descriptor after the K loop so the 64-bit output offset and live row count are not held live
    // across accumulate.
    const MoeTileDescriptor dst = tiles[t];
    moe_mma_store(acc, sgmatrix::lane_map(simd_lane), dst.rows,
                  output + (ulong(dst.first_row) * p.output_size + origin), p.output_size,
                  [&](float v, uint, uint) { return value(v * scale); });
  });
}
// The down pass, into bf16 outputs.
template <ushort Rows, uint Shared>
kernel void moe_expert_gguf_mma_down(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                     device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                     device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                     device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                     device const float *expert_scales [[buffer(8)]],
                                     constant MoeGgufExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[kQuantPairTableEntries];
  moe_mma_projection<Rows, Shared, 2>(input, tiles, tile_count, sw0, sw1, smeta, output, slots, expert_scales, p, chunks,
                                      group, simd_lane, simd_group, stage, tl, [](float v) { return bfloat(v); });
}
using MoeExpertGgufMmaDownKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                        device uchar *, device uchar *, device uchar *, device bfloat *,
                                        device const uint *, device const float *, constant MoeGgufExpertParams &, constant ulong *, uint2,
                                        uint, uint);
template [[host_name("moe_expert_gguf_mma_m8_down")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 1>;
template [[host_name("moe_expert_gguf_mma_m32_down")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 1>;
// Flint's shared expert of two slices (CompiledMoeRouting "_s2").
template [[host_name("moe_expert_gguf_mma_m8_down_s2")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 2>;
template [[host_name("moe_expert_gguf_mma_m32_down_s2")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 2>;

template [[host_name("moe_expert_gguf_mma_m8_down_s0")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<8, 0>;
template [[host_name("moe_expert_gguf_mma_m32_down_s0")]] kernel MoeExpertGgufMmaDownKernel moe_expert_gguf_mma_down<32, 0>;

// An ungated expert's up pass (Mistral 5 Nano's), whose activation goes into the intermediate: the bindings and grid of
// moe_expert_gguf_m<rows>_up (kernels/shared/moe_gguf.metal).
template <ushort Rows, class Activation>
kernel void moe_expert_gguf_mma_up(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                   device const uint *tile_count [[buffer(2)]], device bfloat *output [[buffer(3)]],
                                   device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
                                   constant MoeGgufUpParams &p [[buffer(7)]], constant ulong *chunks [[buffer(8)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[kQuantPairTableEntries];
  moe_mma_projection<Rows, 0, 1>(input, tiles, tile_count, nullptr, nullptr, nullptr, output, slots, expert_scales, p.up,
                                 chunks, group, simd_lane, simd_group, stage, tl,
                                 [](float v) { return bfloat(Activation::value(v)); });
}
template [[host_name("moe_expert_gguf_mma_m8_up_s0_relu2c16")]] kernel
    decltype(moe_expert_gguf_mma_up<8, ClampedSquare>) moe_expert_gguf_mma_up<8, ClampedSquare>;
template [[host_name("moe_expert_gguf_mma_m32_up_s0_relu2c16")]] kernel
    decltype(moe_expert_gguf_mma_up<32, ClampedSquare>) moe_expert_gguf_mma_up<32, ClampedSquare>;

// Gate and up in one pass: the bindings and grid of moe_expert_gguf_m<rows>_gate_up (kernels/shared/moe_gguf.metal),
// threadgroup (x, y) a gate and an up simdgroup on the same 32 columns of tile y of the pass's range. The gate
// simdgroup parks bf16(gate) in its stage, which it no longer reads, and the up simdgroup writes bf16(up) * silu(gate)
// as gguf_epilogue<EpUpWithGate> does, so the intermediate is bitwise that of the gate and up passes apart.
//
// A column tile (moe_column_tile: an expert's only tile, of at most GGUF_COLUMN_ROWS live rows) runs each
// projection on the tile its own pass would take: the column tile for the formats of moe_mma_column_format, the 8-row
// MMA otherwise. Where Q2_0 gate and up both take the column tile, a lane runs its column's two chains interleaved
// (column_dot_pair), whose FMAs overlap and whose activation loads serve both; the even threadgroup's two simdgroups
// take its columns and the odd one's, which has none. On an M2 Max (38 cores), against the two passes, a layer of
// Qwen3.8-Flash-Next's shape (gguf-moe-benchmark flash-next) decodes 8 to 32 rows 3-16% faster in Q2_0 and 0.4-6%
// faster with IQ2_S or IQ3_XXS gate and up, and Flash-Next Q2_0's decode cycle is 3.2-4.4% shorter at one to four
// lanes. IQ2_XXS and IQ2_S gate and up run column_dot on their own simdgroups, which beat their pair at pooled routing
// (a verify's rows sharing their experts) on an M2 Max; their decode layer runs 8 to 32 rows 16-19% faster at random
// routing and 1-4% at pooled than on the 8-row MMA. Other tiles run the MMAs that hold their live rows.
template <ushort Rows, ushort Tables, uint Shared, bool Softcap = false, uint Routes = 0>
kernel void moe_expert_gguf_mma_gate_up(device bfloat *input [[buffer(0)]],
                                        device const MoeTileDescriptor *tiles [[buffer(1)]],
                                        device const uint *tile_count [[buffer(2)]], device uchar *gsw0 [[buffer(3)]],
                                        device uchar *gsw1 [[buffer(4)]], device uchar *gsmeta [[buffer(5)]],
                                        device uchar *usw0 [[buffer(6)]], device uchar *usw1 [[buffer(7)]],
                                        device uchar *usmeta [[buffer(8)]], device bfloat *output [[buffer(9)]],
                                        device const uint *slots [[buffer(10)]],
                                        device const float *expert_scales [[buffer(11)]],
                                        constant MoeGgufGateUpParams &p [[buffer(12)]],
                                        constant ulong *chunks [[buffer(13)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint simd_lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment gs = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.gate_routed_format, p.gate_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us = moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size,
                                                     p.up_routed_format, p.up_shared_format, slots, chunks,
                                                     p.floor_slots, p.chunk_slots, 1, usw0, usw1, usmeta);
  const uint K = p.input_size, N = p.output_size;
  static_assert(!Routes || (Rows == 8 && Shared == 0), "direct input uses one routed fragment");
  device bfloat *x = Routes ? input : input + ulong(tile.first_row) * K;
  const ulong out = ulong(tile.first_row) * N;
  // A split pass's MOE_MMA_SPLIT threadgroups (moe_mma_split_format): the first runs an MMA tile, and of a column
  // tile each takes its part of the 32 columns.
  const bool split = moe_mma_split_pass<Rows, 4>();
  const uint tile_x = split ? group.x / MOE_MMA_SPLIT : group.x, part = split ? group.x % MOE_MMA_SPLIT : 0;
  const uint origin = tile_x * kColumns, thread_index = simd_group * 32 + simd_lane;
  const bool up = simd_group == 1;
  threadgroup bfloat *gate = reinterpret_cast<threadgroup bfloat *>(stage);
  // A column tile reads its rows where they are: ungrouped (Routes) through the tile's grouped routes. Ungrouped
  // tiles take the column tile only where both projections' formats run it on the grid path.
  const auto row_input = [&](uint r) -> device const bfloat * {
    if constexpr (Routes)
      return input + ulong(reinterpret_cast<device const uint *>(gsw0)[tile.first_row + r] / Routes) * K;
    else
      return x + ulong(r) * K;
  };
  const bool column = kMmaMoeColumnTiles && moe_column_tile(tiles, t) &&
                      (!Routes || (moe_mma_grid_column_format<Rows>(gs.format) &&
                                   moe_mma_grid_column_format<Rows>(us.format)));
  const bool q20 = moe_mma_q20_pass<4>() && column;
  const bool gate_column = q20 && gs.format == FmtQ20::Id, up_column = q20 && us.format == FmtQ20::Id;
  const bool grid = moe_mma_grid_column_pass<Rows, 4>() && column;
  const bool gate_grid = grid && moe_mma_grid_column_format<Rows>(gs.format);
  const bool up_grid = grid && moe_mma_grid_column_format<Rows>(us.format);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
  const auto product = [](float v, bfloat g) {
    const float u = float(bfloat(v));
    if constexpr (Softcap) return bfloat(SoftcappedSwiglu<4, 25>::value(u, float(g)));
    return bfloat(u * splash_silu(float(g)));
  };
  if (gate_column && up_column) {
    // As many simdgroups as the two passes' column tiles run: the even threadgroup's two take the odd one's columns
    // (N is a multiple of the passes' 64 columns, so every odd threadgroup has an even one).
    if (group.x % 2) return;
    // Q2_0 has no pair table, so tl is left unfilled here on purpose.
    const uint pair_column = origin + simd_group * kColumns + simd_lane;
    float g[GGUF_COLUMN_ROWS], u[GGUF_COLUMN_ROWS];
    column_dot_pair<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, gs.w0, gs.w1, gs.meta, us.w0, us.w1, us.meta,
                                                  pair_column, tl, g, u);
    const float gate_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
    const float up_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
    for (uint row = 0; row < tile.rows; ++row)
      output[out + ulong(row) * N + pair_column] = product(u[row] * up_scale, bfloat(g[row] * gate_scale));
    return;
  }
  // Every thread fills the pair tables before one barrier, the up's in the second table where the formats differ.
  bool tables = false;
  moe_mma_formats<4>()(gs.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, GGUF_STAGED_THREADS);
  });
  if constexpr (Tables == 2)
    moe_mma_formats<4>()(us.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries, thread_index, GGUF_STAGED_THREADS);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup);
  const MoeGgufSegment s = up ? us : gs;
  threadgroup half2 *table = tl + (Tables == 2 && up ? kQuantPairTableEntries : 0);
  threadgroup half *my = stage + simd_group * kSimdgroupStage;
  const sgmatrix::Lane l = sgmatrix::lane_map(simd_lane);
  static_assert(Rows * kColumns * sizeof(bfloat) <= kSimdgroupStage * sizeof(half), "the gate fits a stage");
  // The up's output of an element of moe_mma_store, with the gate parked at the same row and column.
  const auto gated = [&](float v, uint row, uint column) {
    return product(v * scale, gate[l.fn * kColumns + l.fm + (row * kColumns + column)]);
  };
  if (split && column) {
    // Each simdgroup its projection's columns of the threadgroup's part; the gate parks bf16(gate) for the up.
    float sums[GGUF_COLUMN_ROWS];
    const uint first = origin + part * kSplitWidth;
    moe_mma_split_column<Rows, 4>(s.format, row_input, tile.rows, K, s, first, simd_lane, table, sums);
    if (!up && simd_lane < kSplitWidth)
      for (uint row = 0; row < tile.rows; ++row) gate[row * kColumns + simd_lane] = bfloat(sums[row] * scale);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up && simd_lane < kSplitWidth)
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + first + simd_lane] = product(sums[row] * scale, gate[row * kColumns + simd_lane]);
    return;
  }
  if (split && part) return;
  if (column) {
    // At most GGUF_COLUMN_ROWS live rows, one fragment. Each simdgroup sums its projection on its own tile, the
    // gate parks bf16(gate) in its stage, and both meet at the one barrier before the up writes the products: the
    // simdgroups may take different tiles (a shared expert of Q2_0 gate and another up format), so neither tile's
    // branch holds a barrier of its own.
    const bool on_column = up ? up_column : gate_column;
    float sums[GGUF_COLUMN_ROWS];
    float2 acc[FN][1];
    const bool on_grid = up ? up_grid : gate_grid, on_dot = on_column || on_grid;
    if (on_column) {
      column_dot<FmtQ20, GGUF_COLUMN_ROWS>(x, tile.rows, K, s.w0, s.w1, s.meta, origin + simd_lane, 0, K / 32,
                                               table, sums);
    } else if (on_grid) {
      moe_mma_grid_column<Rows, 4>(s.format, [&](auto f) {
        moe_mma_column<decltype(f), GGUF_COLUMN_ROWS, false>(row_input, tile.rows, K, s.w0, s.w1, s.meta,
                                                             origin + simd_lane, 0, K / 32, table, sums);
      });
    } else {
      zero(acc);
      moe_mma_formats<4>()(s.format, [&](auto f) {
        accumulate<decltype(f), 1, Rows == 8>(x, s.w0, s.w1, s.meta, K, origin, my, table, simd_lane, 0, K / kStep,
                                              acc);
      });
    }
    if (!up) {
      if (on_dot)
        for (uint row = 0; row < tile.rows; ++row) gate[row * kColumns + simd_lane] = bfloat(sums[row] * scale);
      else
        elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!up) return;
    if (on_dot)
      for (uint row = 0; row < tile.rows; ++row)
        output[out + ulong(row) * N + origin + simd_lane] = product(sums[row] * scale, gate[row * kColumns + simd_lane]);
    else
      moe_mma_store(acc, l, tile.rows, output + (out + origin), N, gated);
    return;
  }
  // Both simdgroups run the MMAs of the tile's live rows, which the tile gives them alike.
  const auto inputs = moe_mma_inputs<Routes>(input, gsw0, tile, K, l);
  moe_mma_live_rows<Rows>(tile.rows, [&](auto fragments) {
    constexpr uint FM = decltype(fragments)::value;
    float2 acc[FN][FM];
    zero(acc);
    moe_mma_formats<4>()(s.format, [&](auto f) {
      accumulate<decltype(f), FM, Rows == 8>(inputs, s.w0, s.w1, s.meta, K, origin, my, table, simd_lane, 0, K / kStep,
                                             acc);
    });
    if (!up) elements(acc, l, [&](uint row, uint column, float v) { gate[row * kColumns + column] = bfloat(v * scale); });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up) {
      // Reload the tile descriptor after the K loop so the 64-bit output offset and live row count are not held live
      // across accumulate.
      const MoeTileDescriptor dst = tiles[t];
      moe_mma_store(acc, l, dst.rows, output + (ulong(dst.first_row) * N + origin), N, gated);
    }
  });
}
using MoeExpertGgufMmaGateUpKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                          device uchar *, device uchar *, device uchar *, device uchar *,
                                          device uchar *, device uchar *, device bfloat *, device const uint *,
                                          device const float *, constant MoeGgufGateUpParams &, constant ulong *, uint2, uint, uint);
#define MOE_MMA_GATE_UP(R)                                                                                      \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up")]] kernel MoeExpertGgufMmaGateUpKernel            \
      moe_expert_gguf_mma_gate_up<R, 1, 1>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_mixed")]] kernel MoeExpertGgufMmaGateUpKernel      \
      moe_expert_gguf_mma_gate_up<R, 2, 1>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_s2")]] kernel MoeExpertGgufMmaGateUpKernel         \
      moe_expert_gguf_mma_gate_up<R, 1, 2>;                                                                     \
  template [[host_name("moe_expert_gguf_mma_m" #R "_gate_up_mixed_s2")]] kernel MoeExpertGgufMmaGateUpKernel   \
      moe_expert_gguf_mma_gate_up<R, 2, 2>;
MOE_MMA_GATE_UP(8)
MOE_MMA_GATE_UP(32)
#undef MOE_MMA_GATE_UP

template [[host_name("moe_expert_gguf_mma_m8_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 0, true>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_s0_softcap4_25_routed8")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 1, 0, true, 8>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 1, 0, true>;
template [[host_name("moe_expert_gguf_mma_m8_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<8, 2, 0, true>;
template [[host_name("moe_expert_gguf_mma_m32_gate_up_mixed_s0_softcap4_25")]] kernel MoeExpertGgufMmaGateUpKernel
    moe_expert_gguf_mma_gate_up<32, 2, 0, true>;
