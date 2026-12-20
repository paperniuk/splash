#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

#include <metal_stdlib>
using namespace metal;

// GGUF tiles for Apple7/8 (M1/M2), whose MPP matmul2d runs far below the simdgroup MMA rate (the staged tiles of
// kernels/common/gguf_staged_tile.h stall the GPU for minutes on an M1 Max). Weights decode to the staged tiles' half
// values (dequant_chunk); the product is 8x8 simdgroup MMAs with A = those half weights and B = the bf16 activations
// widened to fp32, so every product is exact and only the fp32 accumulation rounds, and activations past half's range
// stay finite. Includers set `#pragma clang fp reassociate(off)` first.
//
// Accumulators are plain float2 registers (sgmatrix.h): acc[i][r] holds a lane's elements of the fragment of columns
// 8i.. and rows 8r..: column 8i + fm, rows 8r + fn and 8r + fn + 1. At MMA step j (0-3) of a 32-input group, logical
// input 2c is chunk c's low element j (physical 4c + j) and 2c + 1 its high one (16 + 4c + j): lane (fm, fn) of A
// takes chunk fn / 2 of column fm whole over the group's four steps, and lane (fm, fn) of B the four adjacent inputs
// 4 (fm / 2) (+ 16 for odd fm) of its two rows. Every output element sums its K inputs in one order whatever the
// tile's rows, so the decode and prefill tiles give equal bits without K splits.
namespace gguf_mma {

constant constexpr uint kStep = 32;           // inputs per step: one group
constant constexpr uint kStride = kStep + 8;  // halves per staged column: a fragment's 8 columns hit distinct banks
constant constexpr uint kColumns = 32;        // columns per simdgroup
constant constexpr uint FN = kColumns / 8;    // column fragments per simdgroup
constant constexpr uint kSimdgroupStage = kColumns * kStride;
// Prefill tile: four simdgroups, two column halves by two 32-row halves, over a double-buffered shared stage.
constant constexpr uint kPrefillRows = 64;
constant constexpr uint kPrefillSimdgroupRows = 32;
constant constexpr uint kPrefillThreads = 128;
constant constexpr uint kPrefillStage = GGUF_TILE_COLUMNS * kStride;
static_assert(kPrefillRows == 2 * kPrefillSimdgroupRows && GGUF_TILE_COLUMNS == 2 * kColumns, "prefill tile");
static_assert(GGUF_STAGED_STEP == kStep, "decode tiles split K like the staged tile");

// A linear format of one plane of 4-bit codes (Q4_K, Q4_0, Q4_1, MLX and zero-point 4-bit): its codes are the nibble
// pairs of a chunk word (quant_nibble_pairs).
template <class F> constant constexpr bool kNibbleCodes = F::Kind == QuantLinear && F::P0 == 16 && F::P1 == 0;

// Q4_K's header as the MoE column tiles hold it with Codes: the 6-bit scales and mins of groups 0-3 and 4-7 one to a
// byte, repacked once a meta unit (mma_meta), where quant_k4_coef found a group's in the block's 12 packed bytes with
// ~20 operations (11 bit extracts and both halves of its branch). The MMA tiles keep F's: repacked in accumulate, its
// code moved the other formats' MMA loops too, the 32-row gate/up pass past an occupancy step.
struct MmaK4Meta {
  uint d;  // d and dmin: the header's first word
  uint sc03, sc47, mn03, mn47;
};
// Q4_K's uniform header (FmtQ4KUniform) is a pair of coefficients already.
template <class F, bool Codes> constant constexpr bool kMmaK4Meta = Codes && is_same_v<F, FmtQ4K>;
template <class F, bool Codes> using MmaMeta = conditional_t<kMmaK4Meta<F, Codes>, MmaK4Meta, typename F::Meta>;
template <class F, bool Codes> inline MmaMeta<F, Codes> mma_meta(typename F::Meta m) {
  if constexpr (kMmaK4Meta<F, Codes>) {
    return {m.x, m.y & 0x3F3F3F3Fu, (m.w & 0x0F0F0F0Fu) | ((m.y >> 2) & 0x30303030u), m.z & 0x3F3F3F3Fu,
            ((m.w >> 4) & 0x0F0F0F0Fu) | ((m.z >> 2) & 0x30303030u)};
  } else {
    return m;
  }
}
// F::coef of group j of a header as mma_meta holds it: quant_k4_coef's values for Q4_K's.
template <class F, class Meta> inline QuantCoef mma_coef(Meta m, ushort j) {
  if constexpr (is_same_v<Meta, MmaK4Meta>) {
    const uint sh = 8u * (j & 3u);
    const uint sc = ((j < 4 ? m.sc03 : m.sc47) >> sh) & 63u, mn = ((j < 4 ? m.mn03 : m.mn47) >> sh) & 63u;
    const half d = as_type<half>(ushort(m.d & 0xFFFF)), dmin = as_type<half>(ushort(m.d >> 16));
    return {float2(float(d) * float(sc)), float2(-float(dmin) * float(mn))};
  } else {
    return F::coef(m, j);
  }
}

// The pair table of format F, as quant_pair_table, for a pass whose tiles take a nibble-code format's codes from a
// table (Codes): entry b then holds index byte b's nibbles less Zero, as halves (exact), filled by every thread before
// one barrier. The table is written only here, so later reads need no other barrier.
template <class F, bool Codes = false>
inline void mma_pair_table(threadgroup half2 *tl, uint thread_index, uint threads) {
  if constexpr (Codes && kNibbleCodes<F>) {
    for (uint i = thread_index; i < kQuantPairTableEntries; i += threads)
      tl[i] = half2(half(int(i & 15) - int(F::Zero)), half(int(i >> 4) - int(F::Zero)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    quant_pair_table<F>(tl, thread_index, threads);
  }
}

// One group of one column as dequant32_chunks hands it to sink(c, lo, hi), each value as dequant_chunk rounds it.
// A codebook chunk's pair-table entries are dequant_chunk's, found by byte offsets two to a word:
// (q & 0x00FF00FF) << 2 holds those of index bytes 0 and 2 in its 16-bit halves, (q >> 6) & 0x03FC03FC those of
// bytes 1 and 3, and the threadgroup loads take the halves as they are. Two operations for two addresses, where each
// byte's own took two or three (a mask or shifts, then the scale to a half2 entry).
// With Codes, a nibble-code format's chunk takes its codes from mma_pair_table's entries by the same offsets: byte b
// holds nibbles 2b and 2b + 1, element e0 (bytes 0, 1) or e1 (bytes 2, 3) of pairs 2b & 3 and (2b + 1) & 3. Two
// operations and four loads a chunk, where the nibble pairs and their halves (| 0x6400, - 1024) took 19; each code
// then takes staged_linear's fp32 fma (or product) and its one rounding to half.
// The meta is F's, or Q4_K's as mma_meta repacks it.
template <class F, bool Codes = false, class Meta, class Sink>
inline void mma_chunks(typename F::Payload w, Meta meta, ushort j, threadgroup half2 *tl, Sink sink) {
  if constexpr (Codes && kNibbleCodes<F>) {
    const QuantCoef k = mma_coef<F>(meta, j);
    threadgroup const uchar *table = reinterpret_cast<threadgroup const uchar *>(tl);
    const auto codes = [&](ushort offset) { return *reinterpret_cast<threadgroup const half2 *>(table + offset); };
    const auto linear = [&](half4 c, float s, float m) {
      if constexpr (F::Zero) return half4(float4(c) * s);
      else return half4(fma(float4(c), float4(s), float4(m)));
    };
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const uint q = F::chunk(w, c);
      const ushort2 even = as_type<ushort2>((q & 0x00FF00FFu) << 2), odd = as_type<ushort2>((q >> 6) & 0x03FC03FCu);
      const half2 b0 = codes(even.x), b2 = codes(even.y), b1 = codes(odd.x), b3 = codes(odd.y);
      const half4 lo = linear(half4(b0.x, b2.x, b0.y, b2.y), k.s.x, k.m.x);
      const half4 hi = linear(half4(b1.x, b3.x, b1.y, b3.y), k.s.y, k.m.y);
      sink(c, lo, hi);
    }
  } else if constexpr (F::Kind == QuantCodebook) {
    typedef typename F::Scale S;
    QuantCoef k;
    if constexpr (F::ScaleInChunk) k = F::coef(meta, F::chunk(w, 0)); else k = F::coef(meta, j);
    threadgroup const uchar *table = reinterpret_cast<threadgroup const uchar *>(tl);
    const auto entry = [&](ushort offset, float s) {
      return half2(vec<S, 2>(*reinterpret_cast<threadgroup const half2 *>(table + offset)) * S(s));
    };
#pragma unroll
    for (ushort c = 0; c < 4; ++c) {
      const uint q = F::indices(F::chunk(w, c));
      const ushort2 even = as_type<ushort2>((q & 0x00FF00FFu) << 2), odd = as_type<ushort2>((q >> 6) & 0x03FC03FCu);
      const half4 lo = half4(entry(even.x, k.s.x), entry(odd.x, k.s.x));
      const half4 hi = half4(entry(even.y, k.s.y), entry(odd.y, k.s.y));
      sink(c, lo, hi);
    }
  } else {
    dequant32_chunks<F>(w, meta, j, tl, sink);
  }
}

// One group of one column in MMA order: chunk c's element t of lo goes to 8 t + 2c, of hi to 8 t + 2c + 1.
template <class F, bool Codes = false>
inline void stage_group(typename F::Payload w, typename F::Meta meta, ushort j, threadgroup half2 *tl,
                        threadgroup half *dst) {
  mma_chunks<F, Codes>(w, meta, j, tl, [&](ushort c, half4 lo, half4 hi) {
#pragma unroll
    for (ushort t = 0; t < 4; ++t) *reinterpret_cast<threadgroup half2 *>(dst + 8 * t + 2 * c) = half2(lo[t], hi[t]);
  });
}

// Where lane l finds its A elements in a simdgroup's stage: its offset, added once a step, and then that of column
// fragment i at MMA step j, a constant of the unrolled MMAs. Adding the lane's offset last, in every address, ran the
// 2048-row chunks of projections 0.5-1% slower on an M1 Pro.
inline uint lane_offset(sgmatrix::Lane l) { return l.fm * kStride + l.fn; }
inline half2 staged(threadgroup const half *mine, uint i, uint j) {
  return *reinterpret_cast<threadgroup const half2 *>(mine + 8 * i * kStride + 8 * j);
}

// bf16 element j of four packed in v, as fp32.
inline float bf16_at(uint2 v, uint j) {
  const uint w = j < 2 ? v.x : v.y;
  return as_type<float>((j & 1) ? (w & 0xFFFF0000u) : (w << 16));
}

// A lane's activations of one group: rows 8r + fn (+1) of x (row 0 of the tile), inputs k0 + 4 (fm / 2) + 16 (fm & 1).
// One pointer a lane, to its first row, and row offsets that every lane shares.
template <uint FM>
inline void load_inputs(device const bfloat *x, uint input_size, uint k0, sgmatrix::Lane l, thread uint2 (&v)[FM][2]) {
  const uint k = k0 + 4 * (l.fm >> 1) + 16 * (l.fm & 1);
  device const uint2 *first = reinterpret_cast<device const uint2 *>(x + (l.fn * input_size + k));
  const uint row = input_size / 4;  // in uint2s: a row holds whole groups
#pragma unroll
  for (uint r = 0; r < FM; ++r)
#pragma unroll
    for (uint e = 0; e < 2; ++e) v[r][e] = first[(8 * r + e) * row];
}

// load_inputs over `live` rows: the rows past them read row live - 1, so that a tile reads no row past a chunk's.
// Their sums are not stored (prefill_store). A clamped row costs less than a predicated load on Apple7/8. load_inputs'
// lane pointer and 32-bit row offsets from it, signed (a lane's rows may all be past live): a 64-bit address a row
// took 8 more loads and 10 more integer operations a step, and a lane holds one 16-bit value for its clamp, its last
// live row from its first: with the row and live - 1 apart, this loop set the registers of the Q8_0 and Q4_K kernels.
template <uint FM>
inline void load_live_inputs(device const bfloat *x, uint input_size, uint k0, sgmatrix::Lane l, uint live,
                             thread uint2 (&v)[FM][2]) {
  const uint k = k0 + 4 * (l.fm >> 1) + 16 * (l.fm & 1);
  device const uint2 *first = reinterpret_cast<device const uint2 *>(x + (l.fn * input_size + k));
  const int row = int(input_size / 4);  // in uint2s: a row holds whole groups
  const short last = short(live) - 1 - short(l.fn);
#pragma unroll
  for (uint r = 0; r < FM; ++r)
#pragma unroll
    for (uint e = 0; e < 2; ++e) v[r][e] = first[int(min(short(8 * r + e), last)) * row];
}

// bf16 element j of v0 and of v1 as the B pair. With Lanes the bf16s are taken as 16-bit lanes, alike for every j,
// where the mask cost an odd j a third mov a fragment (the word's low half zeroed in place, then copied whole): the
// MoE passes' tiles of 16 to 32 rows take 11 fewer movs a 64-MMA step. The prefill tile ran 1% slower with them, and
// the 8-row passes took a register past an occupancy step.
template <bool Lanes> inline float2 bf16_pair(uint2 v0, uint2 v1, uint j) {
  if constexpr (Lanes) return as_type<float2>(ushort4(0, as_type<ushort4>(v0)[j], 0, as_type<ushort4>(v1)[j]));
  return float2(bf16_at(v0, j), bf16_at(v1, j));
}

// acc += one group of FN column fragments, a(i, j) giving the lane's A elements of fragment i at step j, times the
// lane's activations v. Row fragments one after another, so that one widened B fragment is live beside the step's A.
// Lanes: bf16_pair's.
template <uint FM, bool Lanes, class A>
inline void mma_group(thread uint2 (&v)[FM][2], A a, thread float2 (&acc)[FN][FM]) {
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    simdgroup_half8x8 m[FN];
#pragma unroll
    for (uint i = 0; i < FN; ++i) sgmatrix::te(m[i]) = a(i, j);
#pragma unroll
    for (uint r = 0; r < FM; ++r) {
      simdgroup_float8x8 b;
      sgmatrix::te(b) = bf16_pair<Lanes>(v[r][0], v[r][1], j);
#pragma unroll
      for (uint i = 0; i < FN; ++i) {
        simdgroup_float8x8 c, d;
        sgmatrix::te(c) = acc[i][r];
        simdgroup_multiply_accumulate(d, m[i], b, c);
        acc[i][r] = sgmatrix::te(d);
      }
    }
  }
}

template <uint FM> inline void zero(thread float2 (&acc)[FN][FM]) {
#pragma unroll
  for (uint i = 0; i < FN; ++i)
#pragma unroll
    for (uint r = 0; r < FM; ++r) acc[i][r] = float2(0.0f);
}
// fn(row, column, value) for every element a lane holds, in the simdgroup's rows and columns.
template <uint FM, class Fn> inline void elements(thread float2 (&acc)[FN][FM], sgmatrix::Lane l, Fn fn) {
#pragma unroll
  for (uint i = 0; i < FN; ++i)
#pragma unroll
    for (uint r = 0; r < FM; ++r)
#pragma unroll
      for (uint e = 0; e < 2; ++e) fn(8 * r + l.fn + e, 8 * i + l.fm, acc[i][r][e]);
}

// Group (or meta unit) i of a weight plane's row, from the row's first, at `bytes` each: a 32-bit offset in words, which
// a load adds to the pointer by itself.
inline device uchar *plane_group(device uchar *row, uint i, uint bytes) {
  return reinterpret_cast<device uchar *>(reinterpret_cast<device uint *>(row) + i * (QUANT_TILE_ROWS / 4 * bytes));
}
// Entry i of a plane of Bytes-byte entries: a 32-bit offset in the widest of words, halfwords or bytes that divides
// an entry, from the plane's first byte.
template <uint Bytes> inline device uchar *plane_entry(device uchar *plane, uint i) {
  if constexpr (Bytes % 4 == 0)
    return reinterpret_cast<device uchar *>(reinterpret_cast<device uint *>(plane) + i * (Bytes / 4));
  else if constexpr (Bytes % 2 == 0)
    return reinterpret_cast<device uchar *>(reinterpret_cast<device ushort *>(plane) + i * (Bytes / 2));
  else
    return plane + i * Bytes;
}

// One simdgroup's 32 columns from `origin` over rows [0, 8 FM) of x, steps [step_begin, step_end) of K: lane c stages
// column c's group of each step into the simdgroup's own stage (kSimdgroupStage halves), loading the next step's
// weights before the multiply. Decoding each column's coefficients once per group this way beat decoding every
// lane's own chunks in registers on an M1 Max (Q4_K 5120 x 17408, ms at one and four lanes: 0.38 and 1.0 against
// 0.46 and 2.2).
// Early is for the kernels of 8-row tiles, whose few MMAs do not cover a load's latency: a meta unit's header loads a
// step ahead, with the unit's first payload, and a step's activations before its decode (an MoE layer decodes 8 rows
// 2.5-4.8% faster on an M1 Pro). Taller kernels, the 8-row tiles of a 32-row kernel among them, ran slower with both.
// Codes: as stage_group's, after mma_pair_table<F, true>.
template <class F, uint FM, bool Early = FM == 1, bool Codes = false, class Input>
inline void accumulate(Input x, device uchar *w0, device uchar *w1, device uchar *meta, uint input_size,
                       uint origin, threadgroup half *stage, threadgroup half2 *tl, uint lane, uint step_begin,
                       uint step_end, thread float2 (&acc)[FN][FM]) {
  if (step_begin >= step_end) return;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = origin / QUANT_TILE_ROWS, plane_row = origin % QUANT_TILE_ROWS + lane;
  device uchar *c0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *c1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *cm = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  typename F::Payload packed = F::load(plane_group(c0, step_begin, F::P0), plane_group(c1, step_begin, F::P1));
  // The header of the first step's unit, which may have begun before it.
  typename F::Meta hdr = F::loadMeta(plane_group(cm, step_begin / F::MetaGroups, F::MetaBytes));
  for (uint step = step_begin; step < step_end; ++step) {
    uint2 v[FM][2];
    if constexpr (Early) load_inputs<FM>(x, input_size, step * kStep, l, v);
    else if (step % F::MetaGroups == 0) hdr = F::loadMeta(plane_group(cm, step / F::MetaGroups, F::MetaBytes));
    stage_group<F, Codes>(packed, hdr, ushort(step % F::MetaGroups), tl, stage + lane * kStride);
    if (step + 1 < step_end) {
      packed = F::load(plane_group(c0, step + 1, F::P0), plane_group(c1, step + 1, F::P1));
      if constexpr (Early)
        if ((step + 1) % F::MetaGroups == 0)
          hdr = F::loadMeta(plane_group(cm, (step + 1) / F::MetaGroups, F::MetaBytes));
    }
    if constexpr (!Early) load_inputs<FM>(x, input_size, step * kStep, l, v);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    mma_group<FM, (FM > 1)>(v, [&](uint i, uint j) { return staged(stage + lane_offset(l), i, j); }, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// accumulate in run-time format `fmt` (uniform per threadgroup), one of the three of `among`, after every thread of
// the threadgroup fills its pair table. A pipeline holds only the paths of `among` where they are function constants
// (quant_format_switch_among).
template <uint FM>
inline void accumulate_any(uint fmt, uint3 among, device const bfloat *x, device uchar *w0, device uchar *w1,
                           device uchar *meta, uint input_size, uint origin, threadgroup half *stage,
                           threadgroup half2 *tl, uint thread_index, uint threads, uint lane, uint step_begin,
                           uint step_end, thread float2 (&acc)[FN][FM]) {
  quant_format_switch_among(fmt, among, [&](auto format) {
    typedef decltype(format) F;
    quant_pair_table<F>(tl, thread_index, threads);
    accumulate<F, FM>(x, w0, w1, meta, input_size, origin, stage, tl, lane, step_begin, step_end, acc);
  });
}

// A simdgroup's sums over every K partition, handed to store(row, column, sum), as gguf_store_sums: one partition
// stores its own; more publish fp32 partials [split][Rows][destination column] and the last arriving partition adds
// them in split order.
template <uint Rows, uint FM, class Store>
inline void store_sums(thread float2 (&acc)[FN][FM], sgmatrix::Lane l, uint splits, uint split,
                       device coherent(device) float *partials, device atomic_uint *counter, uint stride,
                       uint column0, uint thread_index, threadgroup uint *arrival, Store store) {
  if (splits == 1) {
    elements(acc, l, store);
    return;
  }
  const auto at = [&](uint s, uint row, uint column) { return (ulong(s) * Rows + row) * stride + column0 + column; };
  elements(acc, l, [&](uint row, uint column, float v) { partials[at(split, row, column)] = v; });
  if (!split_arrive_last(counter, splits, thread_index, arrival)) return;
  elements(acc, l, [&](uint row, uint column, float v) {
    store(row, column, split_sum(v, split, splits, [&](uint s) { return partials[at(s, row, column)]; }));
  });
  split_release(counter, thread_index);
}

// The rows simdgroup row half `half_m` of a prefill tile reads and stores, where the tile's chunk holds `rows` rows
// from its first, so that the input and output hold the chunk's rows and no padding. `live` counts the half's rows
// in the chunk: 32, fewer in the chunk's last half, or none past it. A half short of 32 in a tile of more than 32 rows
// (a decode step of three lanes' 16-row trees runs 48 rows here on Apple7/8) reads the 32 rows that end at the
// chunk's last, from `shift` rows back in the first half's, and stores its last `live` alone: it runs the full tile's
// loop, where a clamped half's loop cost a 33-63-row decode step 6% over a 64-row one (Qwen3.8-27B MLX 4-bit, M2 Pro).
// A half short of 32 in a tile of 32 rows or fewer has no rows before it to read and clamps its loads instead
// (load_live_inputs), with no shift.
struct PrefillHalf {
  uint live;
  uint shift;
};
inline PrefillHalf prefill_half(uint rows, uint half_m) {
  const uint first = half_m * kPrefillSimdgroupRows;
  const uint live = first < rows ? min(rows - first, uint(kPrefillSimdgroupRows)) : 0;
  return {live, live != 0 && rows > kPrefillSimdgroupRows ? kPrefillSimdgroupRows - live : 0};
}
// Writes the elements of `acc` through write(row, column, v), its rows from `shift` up to `live` of them alone, each
// at its row less the shift; a full half without the guard.
template <class Write>
inline void prefill_store(thread float2 (&acc)[FN][kPrefillSimdgroupRows / 8], sgmatrix::Lane l, PrefillHalf h,
                          Write write) {
  if (h.live == kPrefillSimdgroupRows) {
    elements(acc, l, write);
    return;
  }
  elements(acc, l, [&](uint row, uint col, float v) {
    if (row - h.shift < h.live) write(row - h.shift, col, v);  // a row before the shift wraps past live
  });
}

// prefill_accumulate's K loop. With Live, a simdgroup reads its live rows alone (load_live_inputs, which at 32 live
// rows reads them as load_inputs: one load path in the loop, whose registers a second one raised); without it every
// simdgroup reads 32 rows whole, a half short of 32 from its shift back (prefill_half), which only a tile whose chunk
// holds more than 32 rows may do.
// Indexed (a header for several groups: the K-quants), a staging lane finds its column's planes from one 32-bit
// value, its (row, group) index o in the planes' [plane tile][group][row] order (quant_tile_index), as offsets from
// the buffers' first bytes: its meta unit's index is (o / QUANT_TILE_ROWS / MetaGroups) QUANT_TILE_ROWS +
// o % QUANT_TILE_ROWS, as a row holds whole meta units. Three 64-bit plane pointers and the unit's number held seven
// registers across the MMAs, where o holds one. A format of a header a group keeps the pointers: with o, Q8_0's
// loop took 4 registers more (accumulators renamed across the MMAs), past an occupancy step.
template <class F, bool Live>
inline bool prefill_accumulate_rows(device const bfloat *x, device uchar *w0, device uchar *w1, device uchar *meta,
                                    uint input_size, uint origin, uint rows, uint step_begin, uint step_end,
                                    threadgroup half *stage, threadgroup half2 *tl, uint lane, uint simd_group,
                                    thread float2 (&acc)[FN][kPrefillSimdgroupRows / 8]) {
  constexpr uint FM = kPrefillSimdgroupRows / 8;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint thread_index = simd_group * 32 + lane, column = thread_index % GGUF_TILE_COLUMNS;
  const uint half_n = simd_group & 1, half_m = simd_group >> 1;
  const bool stages = thread_index < GGUF_TILE_COLUMNS;
  const bool owns = half_m * kPrefillSimdgroupRows < rows;  // uniform per simdgroup
  const PrefillHalf h = prefill_half(rows, half_m);
  const uint live = h.live;
  zero(acc);
  if (step_begin >= step_end) return owns;
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = origin / QUANT_TILE_ROWS, plane_row = origin % QUANT_TILE_ROWS + column;
  constexpr bool Indexed = F::MetaGroups > 1;
  uint o = (plane_tile * groups + step_begin) * QUANT_TILE_ROWS + plane_row;
  device uchar *c0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *c1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *cm = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  // The payload and header of `step`, from o (at step) with Indexed, else from the planes' pointers.
  const auto payload = [&](uint step) {
    if constexpr (Indexed) return F::load(plane_entry<F::P0>(w0, o), plane_entry<F::P1>(w1, o));
    else return F::load(plane_group(c0, step, F::P0), plane_group(c1, step, F::P1));
  };
  const auto header = [&](uint step) {
    constexpr uint T = QUANT_TILE_ROWS;
    if constexpr (Indexed) return F::loadMeta(plane_entry<F::MetaBytes>(meta, o / T / F::MetaGroups * T + o % T));
    else return F::loadMeta(plane_group(cm, step / F::MetaGroups, F::MetaBytes));
  };
  x += ulong(half_m * kPrefillSimdgroupRows - h.shift) * input_size;
  typename F::Payload packed;
  typename F::Meta hdr;
  if (stages) {
    packed = payload(step_begin);
    hdr = header(step_begin);
  }
  for (uint step = step_begin; step < step_end; ++step) {
    threadgroup half *buffer = stage + ((step - step_begin) & 1) * kPrefillStage;
    if (stages) {
      if constexpr (F::MetaGroups > 1)
        if (step % F::MetaGroups == 0 && step != step_begin) hdr = header(step);
      stage_group<F>(packed, hdr, ushort(step % F::MetaGroups), tl, buffer + column * kStride);
      o += QUANT_TILE_ROWS;
      if (step + 1 < step_end) {
        packed = payload(step + 1);
        // A format with a header a group loads both a step ahead: the whole threadgroup waits for the staging threads.
        if constexpr (F::MetaGroups == 1) hdr = header(step + 1);
      }
    }
    // Without Live every simdgroup holds rows and requests its activations before the barrier, beside the staging
    // lanes' next payload: after it, the branch on the rows waited for that payload alone before they were requested
    // (a branch waits for the loads in flight), and without the branch the sums took other registers across the MMAs
    // (Q4_K 76 -> 81, past an occupancy step).
    uint2 v[FM][2];
    if constexpr (!Live) load_inputs<FM>(x, input_size, step * kStep, l, v);
    // The other buffer's last readers passed this barrier's predecessor, so one barrier per step suffices.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (owns) {
      if constexpr (Live) load_live_inputs<FM>(x, input_size, step * kStep, l, live, v);
      threadgroup const half *mine = buffer + (half_n * kSimdgroupStage + lane_offset(l));
      mma_group<FM, false>(v, [&](uint i, uint j) { return staged(mine, i, j); }, acc);
    }
  }
  return owns;
}

// Accumulates K steps [step_begin, step_end) of a prefill tile (rows [first, first + 64) and columns
// [origin, origin + 64)) into `acc`. Returns whether this simdgroup holds chunk rows (`half_m * 32 < rows`);
// simdgroups past them only stage weights. The tile picks its loop once, uniformly for the threadgroup so that both
// copies' barriers match: a tile of 32 rows or fewer clamps its live rows' loads, every other tile reads whole halves
// (a half short of 32 shifted back, prefill_half) without a choice per step (the choice in the loop cost the 27B
// Q4_0's 2048-row prefill 3.7% on an M2 Max).
template <class F>
inline bool prefill_accumulate(device const bfloat *x, device uchar *w0, device uchar *w1, device uchar *meta,
                               uint input_size, uint origin, uint rows, uint step_begin, uint step_end,
                               threadgroup half *stage, threadgroup half2 *tl, uint lane, uint simd_group,
                               thread float2 (&acc)[FN][kPrefillSimdgroupRows / 8]) {
  if (rows > kPrefillSimdgroupRows)
    return prefill_accumulate_rows<F, false>(x, w0, w1, meta, input_size, origin, rows, step_begin, step_end, stage,
                                             tl, lane, simd_group, acc);
  return prefill_accumulate_rows<F, true>(x, w0, w1, meta, input_size, origin, rows, step_begin, step_end, stage, tl,
                                          lane, simd_group, acc);
}

// The prefill tile of chunk rows [first, first + 64) and columns [origin, origin + 64) of one segment: threads 0-63
// stage one column's group per step into a double-buffered stage, and each simdgroup that holds chunk rows runs its
// 32 columns by 32 rows. `rows` counts the chunk's rows from the tile's first: a simdgroup past them only stages, and
// one in the chunk's last half stores its live rows alone (prefill_half).
template <class F, class Store>
inline void prefill_tile(device const bfloat *x, device uchar *w0, device uchar *w1, device uchar *meta,
                         uint input_size, uint origin, uint rows, threadgroup half *stage, threadgroup half2 *tl,
                         uint lane, uint simd_group, Store store) {
  constexpr uint FM = kPrefillSimdgroupRows / 8;
  float2 acc[FN][FM];
  if (!prefill_accumulate<F>(x, w0, w1, meta, input_size, origin, rows, 0, input_size / kStep, stage, tl, lane,
                             simd_group, acc))
    return;
  const uint half_n = simd_group & 1, half_m = simd_group >> 1;
  prefill_store(acc, sgmatrix::lane_map(lane), prefill_half(rows, half_m), [&](uint row, uint col, float v) {
    store(half_m * kPrefillSimdgroupRows + row, half_n * kColumns + col, v);
  });
}

// One K partition `split` of `splits` of the 64x64 prefill tile: accumulates [split * per, (split + 1) * per),
// publishes fp32 partials in [split][64][64], and all 128 threads synchronize through `counter` (`split_arrive_last`)
// before the last arriving threadgroup sums the partials in split order, applies `store`, and resets `counter`.
template <class F, class Store>
inline void prefill_tile_split(device const bfloat *x, device uchar *w0, device uchar *w1, device uchar *meta,
                               uint input_size, uint origin, uint rows, uint splits, uint split,
                               device coherent(device) float *partials, device atomic_uint *counter,
                               threadgroup half *stage, threadgroup half2 *tl, threadgroup uint *arrival,
                               uint lane, uint simd_group, Store store) {
  constexpr uint FM = kPrefillSimdgroupRows / 8;
  const uint groups = input_size / kStep, per = groups / splits;
  float2 acc[FN][FM];
  const bool owns = prefill_accumulate<F>(x, w0, w1, meta, input_size, origin, rows, split * per, (split + 1) * per,
                                          stage, tl, lane, simd_group, acc);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint half_n = simd_group & 1, half_m = simd_group >> 1, thread_index = simd_group * 32 + lane;
  const PrefillHalf h = prefill_half(rows, half_m);
  if (splits == 1) {
    if (owns) {
      prefill_store(acc, l, h, [&](uint row, uint col, float v) {
        store(half_m * kPrefillSimdgroupRows + row, half_n * kColumns + col, v);
      });
    }
    return;
  }
  const auto partial_at = [&](uint s, uint row, uint col) -> ulong {
    return (ulong(s) * kPrefillRows + row) * GGUF_TILE_COLUMNS + col;
  };
  // Partials sit at the tile's rows, so a shifted half's at its stored rows alone.
  if (owns) {
    prefill_store(acc, l, h, [&](uint row, uint col, float v) {
      partials[partial_at(split, half_m * kPrefillSimdgroupRows + row, half_n * kColumns + col)] = v;
    });
  }
  // Every thread in the threadgroup enters the barrier even when half_m == 1 does not own rows.
  if (!split_arrive_last(counter, splits, thread_index, arrival)) return;
  if (owns) {
    prefill_store(acc, l, h, [&](uint row, uint col, float v) {
      const uint trow = half_m * kPrefillSimdgroupRows + row, tcol = half_n * kColumns + col;
      store(trow, tcol, split_sum(v, split, splits, [&](uint s) { return partials[partial_at(s, trow, tcol)]; }));
    });
  }
  split_release(counter, thread_index);
}

} // namespace gguf_mma
