// GGUF decode with simdgroup_matrix on Apple7/8 (M1, M2): the tile of linear_gguf_sgmatrix.metal with its operands
// widened. They have no bf16 arithmetic and issue the MMA on the ordinary ALU pipes, so the weights enter as exact half
// (fp32 for bf16 values, which half does not hold) and the activations as exact fp32. Every product stays exact.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/quant_formats.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_sgf {
using gguf_sg::kZeroPointOffset;

// Whether a format's coefficients cover whole 64-input spans: MLX affine in groups of 64 or 128.
template <class F> struct SpanCoefficients { static constexpr constant bool value = false; };
template <uint Bits, uint Groups> struct SpanCoefficients<FmtAffine<Bits, Groups>> {
  static constexpr constant bool value = Groups >= 2;
};

// Every chain closes against a coefficient of its own: one per 32 inputs, or per 16 from the table's seeds where codes
// have a zero point.
template <class F> struct Shape {
  enum : uint {
    Linear = F::Kind == QuantLinear,
    HasMin = Linear && F::Zero == 0,                          // Q4_K, Q5_K, Q4_1, Q5_1, Q2_K, MLX affine: s code + m
    // Linear codes past 127 (MLX affine 8-bit), which enter the MMA as the code itself: no bf16 128 + code holds them
    Wide = QuantWideCodes<F>::value,
    // Linear codes whose chains start from the table's seeds, -160 times the sum of their 16 inputs, so that
    // 160 + code - zero enters the MMA; and Q2_K's min per 16 inputs
    Seeded = Linear && (!HasMin || F::Group == 16),
    CG = F::Group == 16 || Seeded ? 2 : 1,                    // MMA chains per 32 inputs, each of a coefficient
    // Spans decoded per coefficient unit: every span of eight groups (one meta unit of eight, or two of four), or
    // half of them where a span's coefficients take twice Q4_K's storage (Q2_K's (s, b) per 16 inputs)
    UnitSpans = F::MetaGroups == 1 ? 1 : CG * (HasMin ? 2 : 1) <= 2 ? 4 : 2,
    J = 2 * UnitSpans * CG,                                   // coefficients per column and unit
    // One coefficient over each 64-input span (MLX affine in groups of 64 or 128), whose chain runs over the
    // whole span, closing it once
    SpanChain = SpanCoefficients<F>::value,
  };
  // Each coefficient reads its own group's meta unit (coefficient_source), so a unit of two or four groups (MLX
  // affine's 64 or 128 elements, PQ2_0's 128, Q2_0's 64) splits a coefficient unit of four spans: such a format takes
  // rows of whole 256 inputs here (quant_register_tensor).
  static_assert(F::MetaGroups == 8 || F::MetaGroups == 4 || F::MetaGroups == 2 || F::MetaGroups == 1,
                "a meta unit is one, two, four or eight groups");
  static_assert(UnitSpans * GGUF_TABLE16_SPAN_INPUTS == quant_register_unit(F::Id),
                "the host splits K in the coefficient units of quant_register_unit");
  static_assert(!Wide || (HasMin && !Seeded), "wide codes have a min per group");
  static_assert(F::Group == 16 || (F::Group % 32 == 0 && F::Group <= 32 * F::MetaGroups),
                "a coefficient covers 16 inputs, or whole groups of one meta unit");
  static_assert(!(HasMin && !Seeded) || CG == 1, "a min's chains are 32-input groups");
};
template <class F> using Coef = metal::conditional_t<Shape<F>::HasMin != 0, float2, float>;
// Whether the loops interleave the MMA chains of a simdgroup's two column fragments at L lanes: at two lanes every
// format, at other counts those of one chain per 32 inputs and one weight plane. With a second plane (Q5_K's fifth
// bits) three interleaved lanes ran slower: Q5_K 17408x5120 took 0.725 ms instead of 0.709 at 24 rows on an M1 Max.
template <class F, uint L>
constant constexpr bool kInterleaveColumns = L == 2 || (Shape<F>::CG == 1 && F::P1 == 0);
// The coefficients of a threadgroup's simdgroups for one unit.
template <class F> constant constexpr uint kCoefs = GGUF_TILE_COLUMNS * Shape<F>::J;
static_assert(GGUF_REGISTER_COLUMNS == 2 * 8, "a simdgroup's columns are its two 8-column MMA fragments");

// The type of the weight operand: half, which holds every other format's operands exactly, or fp32 for bf16 values.
template <class F> using Operand = metal::conditional_t<F::Kind == QuantFloat16, float, half>;
// The grids whose magnitudes the pair table holds as half pairs, entry e's four at lut[2e] and lut[2e + 1], so that the
// operand is a load instead of four byte-to-half conversions. On an M2 Max this takes 12-14% off the 27B's IQ3_S and
// IQ3_XXS projections at one lane and 2-9% at two to four.
template <uint Id> struct HalfGridOf { static constexpr constant uint Entries = 0; };
template <> struct HalfGridOf<GGUF_FMT_IQ3S> {
  static constexpr constant uint Entries = 512;
  static uint word(uint e) { return kIQ3SGrid[e]; }
};
template <> struct HalfGridOf<GGUF_FMT_IQ3XXS> {
  static constexpr constant uint Entries = 256;
  static uint word(uint e) { return kIQ3XXSGrid[e]; }
};
template <class F> using HalfGrid = HalfGridOf<F::Id>;
// The pair table's entries: a codebook's pairs, a half grid's, or none.
template <class F>
constant constexpr uint kLutEntries = F::Kind == QuantCodebook ? kQuantPairTableEntries
                                      : HalfGrid<F>::Entries ? 2 * HalfGrid<F>::Entries
                                                             : 1;
// Called by all threads of the threadgroup.
template <class F> inline void lut_table(threadgroup half2 *lut, uint thread_index, uint threads) {
  if constexpr (HalfGrid<F>::Entries) {
    for (uint e = thread_index; e < HalfGrid<F>::Entries; e += threads) {
      const uchar4 m = as_type<uchar4>(HalfGrid<F>::word(e));
      lut[2 * e] = half2(m.xy);
      lut[2 * e + 1] = half2(m.zw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    quant_pair_table<F>(lut, thread_index, threads);
  }
}

// The exact operand of pair f of a chunk: linear codes or-ed into half 1024 (whose ulp is 1) less 1024 minus the bf16
// tile's offset, so the chains are that tile's.
template <class F>
inline vec<Operand<F>, 2> operand_value(typename F::Chunk ch, uint f, threadgroup const half2 *lut) {
  typedef Shape<F> S;
  if constexpr (F::Kind == QuantLinear) {
    constexpr uint offset = S::Wide ? 0 : S::Seeded ? kZeroPointOffset - F::Zero : 128;
    return as_type<half2>(F::codes(ch)[f] | 0x64006400u) - half2(half(1024 - offset));
  } else if constexpr (F::Kind == QuantCodebook) {
    return lut[(F::indices(ch) >> (8 * f)) & 0xFFu];
  } else if constexpr (F::Kind == QuantInt8) {
    const uint2 v = F::values(ch);
    return half2(as_type<char2>(ushort((f < 2 ? v.x : v.y) >> (16 * (f & 1)))));
  } else if constexpr (F::Kind == QuantFloat8) {
    const uint2 v = F::values(ch);
    return quant_e4m3_pair(quant_byte_pairs(((f < 2 ? v.x : v.y) >> (16 * (f & 1))) & 0xFFFFu).x);
  } else if constexpr (F::Kind == QuantFloat16) {
    static_assert(is_same_v<typename F::Value, bfloat>, "the register tile takes bf16 values only");
    return float2(as_type<bfloat2>(F::values(ch)[f]));
  } else if constexpr (HalfGrid<F>::Entries != 0) {
    const uint2 e = F::words(ch);
    const half2 v = lut[2 * (f < 2 ? e.x : e.y) + (f & 1)];
    return select(v, -v, F::negated(ch, f));
  } else {
    const uint2 w = F::words(ch);
    const uchar4 m = as_type<uchar4>(F::bytes(f < 2 ? w.x : w.y));
    const half2 v = half2(f & 1 ? m.zw : m.xy);
    return select(v, -v, F::negated(ch, f));
  }
}
// Apple7/8's table holds the inputs of odd pairs at 1/16 of their value (gguf_sgmatrix.h write_input), so every
// operand of an odd pair is 16 times its value: nibble_subnormal then takes an odd pair at bits 4-7 with one mask and
// no shift, 2-3% off MLX 4-bit's 27B down and gate/up projections at one lane on an M1 Max. The or-ed operands below
// take the exponent of 16 for it, and operand one multiply.
template <class F>
inline vec<Operand<F>, 2> operand(typename F::Chunk ch, uint f, threadgroup const half2 *lut) {
  const vec<Operand<F>, 2> v = operand_value<F>(ch, f, lut);
  return f & 1 ? v * Operand<F>(16) : v;
}

// MLX affine 4-bit over whole spans, whose chains take nibble_subnormal.
template <class F> struct NibbleSpan { static constexpr constant bool value = false; };
template <uint Groups> struct NibbleSpan<FmtAffine<4, Groups>> { static constexpr constant bool value = Groups >= 2; };
// The exact half operand 1 + code / 64 of pair f of a 4-bit chunk word: the codes at bits 4-7 of each halfword
// below half 1's bits, where pair 1's already sit, which takes a shift, a mask and an or per pair (operand
// adds a subtraction), and a span chain whose min part (64 s against codes to 15) is half operand's.
inline half2 nibble_operand(uint word, uint f) {
  const uint at = f == 0 ? word << 4 : f == 1 ? word : word >> (4 * (f - 1));
  return as_type<half2>((at & 0x00F000F0u) | (f & 1 ? 0x4C004C00u : 0x3C003C00u));
}
// The exact half operand code * 2^-24 of pair f of a 4-bit chunk word (16 times that of an odd pair), an fp16
// subnormal: a mask, and for pairs 2 and 3 a shift, without nibble_operand's or, and a span chain closed by 2^24 s
// and m.
inline half2 nibble_subnormal(uint word, uint f) {
  const uint at = f < 2 ? word : word >> 8;
  return as_type<half2>(at & (f & 1 ? 0x00F000F0u : 0x000F000Fu));
}
// The same of a 5-bit chunk in Q5_K's planes, its fifth bits (pair p's at bits 2p and 16 + 2p) at bit 8 of each
// halfword: 1 + code / 64, exact for codes to 31, where operand shifts them below the nibble and subtracts. On
// an M2 Max this takes 4-5% off the 27B's Q5_K projections at one lane (1-2.5% at two to four), and the 27B in
// UD-Q4_K_XL and UD-Q5_K_M, 45% Q5_K, decodes 1.8-2.2% faster at one lane.
inline half2 nibble_operand(uint2 chunk, uint f) {
  const uint at = f == 0 ? chunk.x << 4 : f == 1 ? chunk.x : chunk.x >> (4 * (f - 1));
  return as_type<half2>((at & 0x00F000F0u) | ((chunk.y << (8 - 2 * f)) & 0x01000100u) |
                        (f & 1 ? 0x4C004C00u : 0x3C003C00u));
}

// The exact half operand (code - 32) / 64 of pair f of a Q6_K chunk (uint2: the 4-bit word, then the high bits as
// quant_spread2 places them, pair p's at bits 4p and 16 + 4p): the high bits at bits 8-9 of each halfword above the
// nibble, 1 + code / 64, less 1.5, so a chain of Q6_K's zero point 32 needs no seed. On an M2 Max this takes 3-4%
// off the 27B's Q6_K projections at one lane and 6-18% at two to four, and the 27B in UD-Q6_K_M, 60% Q6_K, decodes
// 1.4%, 5.3% and 5.7% faster at one, two and four lanes.
inline half2 nibble6_operand(uint2 chunk, uint f) {
  const uint at = f == 0 ? chunk.x << 4 : f == 1 ? chunk.x : chunk.x >> (4 * (f - 1));
  const uint high = f == 3 ? chunk.y >> 4 : chunk.y << (8 - 4 * f);
  return as_type<half2>((at & 0x00F000F0u) | (high & 0x03000300u) | (f & 1 ? 0x4C004C00u : 0x3C003C00u)) -
         half2(f & 1 ? 24.0h : 1.5h);
}
// The exact half operand (code - 4) / 8 of pair f of a Q3_K chunk (uint2: the low bits as quant_spread2 places them,
// pair p's at bits 4p and 16 + 4p, then the hmask bits as quant_spread1 does, at 2p and 16 + 2p): the low bits at bits
// 7-8 and the hmask bit at 9 of each halfword, 1 + code / 8, less 1.5, so a chain of Q3_K's zero point 4 needs no
// seed. On an M2 Max this takes 2% off the 27B's Q3_K projections at one and two lanes and 6-10% at three and four.
inline half2 q3_operand(uint2 chunk, uint f) {
  const uint low = f == 0 ? chunk.x << 7 : f == 1 ? chunk.x << 3 : chunk.x >> (4 * f - 7);
  return as_type<half2>((low & 0x01800180u) | ((chunk.y << (9 - 2 * f)) & 0x02000200u) |
                        (f & 1 ? 0x4C004C00u : 0x3C003C00u)) - half2(f & 1 ? 24.0h : 1.5h);
}

// The view of Q4_0, Q5_0, PQ2_0 and Q2_0: the zero point taken as a min, m = -zero d, so their chains close once per
// 32 inputs against the table's sums, as Q4_1's and Q5_1's do, instead of once per 16 against the seeds. On an M2
// Max this takes 8-14% off Q4_0's 17408 x 5120 gate/up at one to four lanes (Q5_0's 2-8%), and the 27B in Q4_0,
// MLX 4-bit's size, decodes 3-7% below MLX 4-bit instead of 10-14%. Q2_0 shares FmtTwoBit's algebra with PQ2_0
// (value = d * (q - 1), Zero 1), so it takes the same view.
template <class F> struct ZeroAsMin {
  enum : uint { Id = F::Id, P0 = F::P0, P1 = F::P1, MetaBytes = F::MetaBytes };
  enum : ushort { MetaGroups = F::MetaGroups, Zero = 0, Group = F::Group };
  static constexpr constant QuantKind Kind = F::Kind;
  static constexpr constant bool ScaleInChunk = F::ScaleInChunk;
  typedef typename F::Payload Payload; typedef typename F::Chunk Chunk; typedef typename F::Meta Meta;
  static Payload load(device uchar *p0, device uchar *p1) { return F::load(p0, p1); }
  static Meta loadMeta(device uchar *m) { return F::loadMeta(m); }
  static Chunk chunk(Payload w, ushort c) { return F::chunk(w, c); }
  static Chunk loadChunk(device uchar *p0, device uchar *p1, ushort c) { return F::loadChunk(p0, p1, c); }
  static uint4 codes(Chunk q) { return F::codes(q); }
  static QuantCoef coef(Meta mt, ushort j) {
    QuantCoef k = F::coef(mt, j);
    k.m = -float(F::Zero) * k.s;
    return k;
  }
};
// The format a kernel decodes F as.
template <class F> struct ViewOf { typedef F type; };
template <> struct ViewOf<FmtQ40> { typedef ZeroAsMin<FmtQ40> type; };
template <> struct ViewOf<FmtQ50> { typedef ZeroAsMin<FmtQ50> type; };
template <> struct SpanCoefficients<ZeroAsMin<FmtPQ20>> { static constexpr constant bool value = true; };
template <> struct NibbleSpan<ZeroAsMin<FmtPQ20>> { static constexpr constant bool value = true; };
template <> struct ViewOf<FmtPQ20> { typedef ZeroAsMin<FmtPQ20> type; };
template <> struct ViewOf<FmtQ20> { typedef ZeroAsMin<FmtQ20> type; };
// Formats with a min per 32 inputs whose chunk is one word of 4-bit codes in Q4_K's order (Q4_K, Q4_1, Q4_0 as
// ZeroAsMin, MLX affine 4-bit in groups of 32), or 5-bit codes in Q5_K's planes (Q5_K, Q5_1, Q5_0 as ZeroAsMin):
// their chains per 32 inputs take nibble_operand too.
template <class F> struct NibbleChunk { static constexpr constant bool value = false; };
template <> struct NibbleChunk<FmtQ4K> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<FmtQ41> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<ZeroAsMin<FmtQ40>> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<FmtAffine<4, 1>> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<FmtQ5K> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<FmtQ51> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<ZeroAsMin<FmtQ50>> { static constexpr constant bool value = true; };
// Q6_K and Q3_K, whose chains per 16 inputs take nibble6_operand and q3_operand, (code - zero) / Scale,
// unseeded.
template <class F> struct CenteredChunk { static constexpr constant bool value = false; };
template <> struct CenteredChunk<FmtQ6K> {
  static constexpr constant bool value = true;
  static constexpr constant float Scale = 64;
  static half2 operand(uint2 chunk, uint f) { return nibble6_operand(chunk, f); }
};
template <> struct CenteredChunk<FmtQ3K> {
  static constexpr constant bool value = true;
  static constexpr constant float Scale = 8;
  static half2 operand(uint2 chunk, uint f) { return q3_operand(chunk, f); }
};

// What coefficient j of a column in coefficient unit u is decoded from: its
// meta unit and, with ScaleInChunk, chunk 0 of its first group (which holds
// the scale).
template <class F> struct CoefSource {
  typename F::Meta meta;
  typename F::Chunk chunk;
};
template <class F>
inline CoefSource<F> coefficient_source(device uchar *w0, device uchar *w1, device uchar *meta, uint plane_tile,
                                        uint groups, uint column, uint u, uint j) {
  typedef Shape<F> S;
  const uint g = u * 2 * S::UnitSpans + j / S::CG;   // its first chain's 32-input group
  const uint units = groups / F::MetaGroups;
  CoefSource<F> src;
  src.meta = F::loadMeta(meta + ((ulong(plane_tile) * units + g / F::MetaGroups) * QUANT_TILE_ROWS + column) * F::MetaBytes);
  if constexpr (F::ScaleInChunk) {
    const ulong at = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + column;
    src.chunk = F::loadChunk(w0 + at * F::P0, w1 + at * F::P1, 0);
  }
  return src;
}
// Coefficient j of a column in coefficient unit u: of 32-input group j / CG of the unit, and of 16-input coefficients
// half h = j % CG. Formats with a min return (s, m - 128 s), (s, m) with wide
// codes, or with a seeded min (s, m / -160), whose product with the seed is m
// times the sum of the inputs.
template <class F> inline Coef<F> coefficient(CoefSource<F> src, uint u, uint j) {
  typedef Shape<F> S;
  const uint g = u * 2 * S::UnitSpans + j / S::CG, h = j % S::CG;
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(src.meta, src.chunk);
  else k = F::coef(src.meta, ushort(g % F::MetaGroups));
  const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
  if constexpr (S::HasMin && S::Seeded) return float2(s, m * (-1.0f / kZeroPointOffset));
  else if constexpr (S::HasMin && S::Wide) return float2(s, m);
  else if constexpr (S::HasMin) return float2(s, fma(-128.0f, s, m));
  else return s;
}

// One threadgroup: 4 simdgroups x GGUF_REGISTER_COLUMNS = GGUF_TILE_COLUMNS columns of one segment, L request lanes of
// eight rows and K partition tg.y, into bf16 rows or, for the epilogue GGUF_DECODE_FLOAT32, fp32 ones.
template <class F, uint L, uint Epilogue>
inline void decode(device const float *table, device const float *sums, device uchar *w0,
                   device uchar *w1, device uchar *meta, device bfloat *out,
                   device coherent(device) float *partials, device atomic_uint *counters,
                   device const bfloat *aux, const GgufDecodeParams p, uint2 tg, uint tid, uint sg,
                   uint lane, threadgroup const half2 *lut, threadgroup Coef<F> *coefs,
                   threadgroup uint *arrival) {
  typedef Shape<F> S;
  typedef Coef<F> C;
  constexpr uint FG = 4 / S::CG;  // fragments per chain
  const uint K = p.input_size, spans = K / GGUF_TABLE16_SPAN_INPUTS, groups = K / 32, splits = p.splits;
  const ulong tileSums = table16_sums_per_tile(K);
  const uint units = spans / S::UnitSpans;
  const uint u0 = tg.y * units / splits, u1 = (tg.y + 1) * units / splits;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn, c = fn / 2;
  const uint base = tg.x * GGUF_TILE_COLUMNS + sg * GGUF_REGISTER_COLUMNS, plane_tile = base / QUANT_TILE_ROWS,
             plane_row = base % QUANT_TILE_ROWS;
  constexpr uint NC = GGUF_REGISTER_COLUMNS;
  threadgroup C *cu = coefs + sg * NC * S::J;

  // Weight streams: lane c reads chunk c of each group; a span's two groups
  // of one column are a plane tile of payloads apart.
  const uint first = u0 * S::UnitSpans;
  device uchar *p0[2], *p1[2];
#pragma unroll
  for (uint nf = 0; nf < 2; ++nf) {
    const ulong at = (ulong(plane_tile) * groups + 2 * first) * QUANT_TILE_ROWS + plane_row + nf * 8 + fm;
    p0[nf] = w0 + at * F::P0;
    p1[nf] = w1 + at * F::P1;
  }
  // Apple7/8 load each span's chunks as it starts: without the next span's in
  // flight more simdgroups fit a core, 3-5% faster at one to four lanes on
  // an M1 Max.
  typename F::Chunk cur[2][2];
  const auto load = [&](thread typename F::Chunk (&ch)[2][2]) __attribute__((always_inline)) {
#pragma unroll
    for (uint nf = 0; nf < 2; ++nf) {
      ch[nf][0] = F::loadChunk(p0[nf], p1[nf], c);
      ch[nf][1] = F::loadChunk(p0[nf] + QUANT_TILE_ROWS * F::P0, p1[nf] + QUANT_TILE_ROWS * F::P1, c);
    }
  };
  typedef float T;
  device const vec<T, 8> *xt =
      reinterpret_cast<device const vec<T, 8> *>(table + ulong(first) * GGUF_TABLE16_SPAN_VALUES);
  device const float *seeds = sums + ulong(first) * GGUF_TABLE16_SPAN_SEEDS;
  device const float *s32 = sums + table16_sums32_offset(K) + ulong(first) * GGUF_TABLE16_SPAN_SUMS;

  float2 acc[L][2];
#pragma unroll
  for (uint r = 0; r < L; ++r) acc[r][0] = acc[r][1] = float2(0);
  // Apple7/8 Q8_0 projections at 1-3 lanes (excluding the fp32 vocabulary head,
  // where extra prefetch registers cut occupancy across 3,880 unsplit tiles, and
  // L=4, where 4-lane accumulators + prefetch ring spill registers on Apple7):
  // each lane loads its own four half scales directly from `meta` (avoiding the
  // two threadgroup barriers per span) and keeps the next span's payloads and
  // scales in flight during the current span's MMAs. Exact same scales, MMA
  // chains, and FMA order as the stock loop (bitwise identical).
  if constexpr (L <= 3 && F::Id == GGUF_FMT_Q80 && Epilogue != GGUF_DECODE_FLOAT32) {
    static_assert(S::UnitSpans == 1 && S::CG == 1 && !S::HasMin && !S::Seeded && !S::SpanChain,
                  "Q8_0: one span a unit, one chain per 32 inputs, closed by its scale alone");
    const uint n = u1 - u0;
    if (n > 0) {
      device uchar *pm[2];
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf) {
        const ulong at = (ulong(plane_tile) * groups + 2 * first) * QUANT_TILE_ROWS + plane_row + nf * 8 + fm;
        pm[nf] = meta + at * F::MetaBytes;
      }
      typename F::Chunk ch[2][2];
      typename F::Meta mt[2][2];
      const auto fetch = [&](uint i) __attribute__((always_inline)) {
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
          for (uint q = 0; q < 2; ++q) {
            const ulong g = 2 * ulong(i) + q;
            ch[nf][q] = F::loadChunk(p0[nf] + g * QUANT_TILE_ROWS * F::P0, p1[nf] + g * QUANT_TILE_ROWS * F::P1, c);
            mt[nf][q] = F::loadMeta(pm[nf] + g * QUANT_TILE_ROWS * F::MetaBytes);
          }
      };
      fetch(0);
      for (uint i = 0; i < n; ++i) {
        vec<Operand<F>, 2> a[2][2][4];
        float cs[2][2];
#pragma unroll
        for (uint q = 0; q < 2; ++q)
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
            for (uint f = 0; f < 4; ++f) a[q][nf][f] = operand<F>(ch[nf][q], f, lut);
            cs[nf][q] = F::coef(mt[nf][q], 0).s.x;
          }
        if (i + 1 < n) fetch(i + 1);
        device const vec<T, 8> *xs = xt + ulong(i) * (GGUF_TABLE16_SPAN_VALUES / 8);
#pragma unroll
        for (uint q = 0; q < 2; ++q) {
#pragma unroll
          for (uint r = 0; r < L; ++r) {
            const vec<T, 8> bq = xs[ulong(r) * K + (8 * q + fm) * 4 + c];
            vec<float, 2> bv[4];
#pragma unroll
            for (uint f = 0; f < 4; ++f) bv[f] = reinterpret_cast<thread const vec<T, 2> *>(&bq)[f];
#pragma unroll
            for (uint nf = 0; nf < 2; ++nf) {
              float2 dot = float2(0);
#pragma unroll
              for (uint f = 0; f < 4; ++f) sgmatrix::mma_mixed(dot, a[q][nf][f], bv[f]);
              acc[r][nf] = fma(dot, cs[nf][q], acc[r][nf]);
            }
          }
        }
      }
    }
  } else {
  load(cur);
  for (uint u = u0; u < u1; ++u) {
    // This unit's coefficients for the simdgroup's NC columns, each decoded
    // once. Every source load is issued before the first decode waits for one,
    // which takes up to 8% off the zero-point formats of 16-input scales (16
    // coefficients per column and unit).
    // The span chains read one coefficient per span, every other one of the unit's, and decode those alone: on an
    // M2 Max, 2.4-2.8% off MLX 4-bit's 27B projections at one lane and 0.7-1.6% at two to four.
    constexpr uint JS = S::SpanChain ? 2 : 1;
    constexpr uint I = (NC * S::J / JS + 31) / 32;
    CoefSource<F> src[I];
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J / JS)
        src[i] = coefficient_source<F>(w0, w1, meta, plane_tile, groups, plane_row + e % NC, u, JS * (e / NC));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J / JS) {
        C k = coefficient<F>(src[i], u, JS * (e / NC));
        // The per-32 nibble chains' epilogue factors, 64 s and m - 64 s (code = 64 (operand - 1)), once per
        // coefficient rather than per chain: on an M2 Max, 1-2% off Q4_K's, Q4_0's and Q5_K's 27B projections at one to
        // three lanes (Q4_K and Q4_0 0.3% more at four).
        if constexpr (NibbleChunk<F>::value) k = float2(64 * k.x, fma(64.0f, k.x, k.y));
        // The centered chains' Scale s.
        if constexpr (CenteredChunk<F>::value) k = CenteredChunk<F>::Scale * k;
        cu[JS * (e / NC) * NC + e % NC] = k;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint us = 0; us < S::UnitSpans; ++us) {
      const bool more = us + 1 < S::UnitSpans || u + 1 < u1;
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf) {
        p0[nf] += 2 * QUANT_TILE_ROWS * F::P0;
        p1[nf] += 2 * QUANT_TILE_ROWS * F::P1;
      }
      if constexpr (S::SpanChain) {
        float2 dot[L][2];
#pragma unroll
        for (uint r = 0; r < L; ++r) dot[r][0] = dot[r][1] = float2(0);
#pragma unroll
        for (uint q = 0; q < 2; ++q) {
          vec<Operand<F>, 2> a[2][4];
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
            for (uint f = 0; f < 4; ++f) {
              if constexpr (NibbleSpan<F>::value) a[nf][f] = nibble_subnormal(cur[nf][q], f);
              else a[nf][f] = operand<F>(cur[nf][q], f, lut);
            }
#pragma unroll
          for (uint r = 0; r < L; ++r) {
            const vec<T, 8> bq = xt[ulong(r) * K + (8 * q + fm) * 4 + c];
#pragma unroll
            for (uint f = 0; f < 4; ++f) {
              const float2 b = reinterpret_cast<thread const float2 *>(&bq)[f];
#pragma unroll
              for (uint nf = 0; nf < 2; ++nf) sgmatrix::mma_mixed(dot[r][nf], a[nf][f], b);
            }
          }
        }
        C cs[2];
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) cs[nf] = cu[us * 2 * NC + nf * 8 + fm];
#pragma unroll
        for (uint r = 0; r < L; ++r) {
          device const float *rs = s32 + ulong(r) * tileSums + fn;
          const float2 sum = *(device const float2 *)rs + *(device const float2 *)(rs + 8);
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf) {
            if constexpr (NibbleSpan<F>::value) {
              // code = 2^24 operand, and cs is (s, m - 128 s): s code + m = 2^24 s operand + m.
              acc[r][nf] = fma(dot[r][nf], 16777216.0f * cs[nf].x, acc[r][nf]);
              acc[r][nf] = fma(sum, fma(128.0f, cs[nf].x, cs[nf].y), acc[r][nf]);
            } else {
              acc[r][nf] = fma(dot[r][nf], cs[nf].x, acc[r][nf]);
              acc[r][nf] = fma(sum, cs[nf].y, acc[r][nf]);
            }
          }
        }
      } else
#pragma unroll
      for (uint q = 0; q < 2; ++q) {
        constexpr bool nibbles = NibbleChunk<F>::value;
        static_assert(!nibbles || (S::HasMin && !S::Seeded && !S::Wide), "nibble chains close against a min");
        constexpr bool centered = CenteredChunk<F>::value;
        static_assert(!centered || (!S::HasMin && S::Seeded), "centered chains take a zero point");
        vec<Operand<F>, 2> a[2][4];
        C cs[S::CG][2];
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
          for (uint f = 0; f < 4; ++f) {
            if constexpr (nibbles) a[nf][f] = nibble_operand(cur[nf][q], f);
            else if constexpr (centered) a[nf][f] = CenteredChunk<F>::operand(cur[nf][q], f);
            else a[nf][f] = operand<F>(cur[nf][q], f, lut);
          }
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) cs[h][nf] = cu[((us * 2 + q) * S::CG + h) * NC + nf * 8 + fm];
        }
#pragma unroll
        for (uint r = 0; r < L; ++r) {
          const vec<T, 8> bq = xt[ulong(r) * K + (8 * q + fm) * 4 + c];
          float2 b[4];
#pragma unroll
          for (uint f = 0; f < 4; ++f) b[f] = reinterpret_cast<thread const float2 *>(&bq)[f];
          float2 sum = float2(0), seed[S::CG];
          if (S::HasMin && !S::Seeded) sum = *(device const float2 *)(s32 + ulong(r) * tileSums + q * 8 + fn);
#pragma unroll
          for (uint h = 0; h < S::CG; ++h)   // a 16-input chain's seed from the table
            seed[h] = S::Seeded && !centered
                          ? *(device const float2 *)(seeds + ulong(r) * tileSums + (2 * q + h) * 8 + fn)
                          : float2(0);
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) {
            // Apple7/8: interleave the two column fragments' MMA chains to hide
            // pipeline latency while keeping each chain's order (bitwise), where
            // kInterleaveColumns has the registers for it.
            if constexpr (kInterleaveColumns<F, L>) {
              float2 dot[2] = {seed[h], seed[h]};
#pragma unroll
              for (uint f = h * FG; f < (h + 1) * FG; ++f)
#pragma unroll
                for (uint nf = 0; nf < 2; ++nf) sgmatrix::mma_mixed(dot[nf], a[nf][f], b[f]);
#pragma unroll
              for (uint nf = 0; nf < 2; ++nf) {
                if constexpr (S::HasMin) {
                  acc[r][nf] = fma(dot[nf], cs[h][nf].x, acc[r][nf]);
                  acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
                } else {
                  acc[r][nf] = fma(dot[nf], float(cs[h][nf]), acc[r][nf]);
                }
              }
            } else {
#pragma unroll
              for (uint nf = 0; nf < 2; ++nf) {
                float2 dot = seed[h];
#pragma unroll
                for (uint f = h * FG; f < (h + 1) * FG; ++f)
                  sgmatrix::mma_mixed(dot, a[nf][f], b[f]);
                if constexpr (S::HasMin) {
                  acc[r][nf] = fma(dot, cs[h][nf].x, acc[r][nf]);
                  acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
                } else {
                  acc[r][nf] = fma(dot, float(cs[h][nf]), acc[r][nf]);
                }
              }
            }
          }
        }
      }
      xt += GGUF_TABLE16_SPAN_VALUES / 8;
      seeds += GGUF_TABLE16_SPAN_SEEDS;
      s32 += GGUF_TABLE16_SPAN_SUMS;
      if (more) load(cur);
    }
  }
  }
  const uint column0 = p.out_offset + tg.x * GGUF_TILE_COLUMNS, stride = p.out_stride;
  const auto store = [&](uint row, uint column, float v) {
    gguf_decode_store(out, v, aux, ulong(row) * stride + column0 + column, Epilogue);
  };
  // Partials [lane][split][8 rows][columns], a counter per tile of destination columns: segments never share one.
  const auto partial = [&](uint s, uint row, uint column) {
    return partials + ((ulong(row / 8) * splits + s) * 8 + row % 8) * stride + column0 + column;
  };
  const auto each = [&](auto take) __attribute__((always_inline)) {
#pragma unroll
    for (uint r = 0; r < L; ++r)
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
        for (uint i = 0; i < 2; ++i) take(r * 8 + fn + i, sg * GGUF_REGISTER_COLUMNS + nf * 8 + fm, acc[r][nf][i]);
  };
  if (splits == 1) {
    each(store);
    return;
  }
  each([&](uint row, uint column, float v) { *partial(tg.y, row, column) = v; });
  device atomic_uint *counter = counters + column0 / GGUF_TILE_COLUMNS;
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  split_add<GGUF_TILE_COLUMNS, L * 8, GGUF_REGISTER_THREADS>(
      splits, L * 8, tid, [&](uint s, uint row, uint column, uint) { return partial(s, row, column); }, store);
  split_release(counter, tid);
}

// Gate and up in one pass: grid {columns / 32, splits}, each simdgroup's fragment nf=0 is 8 gate columns,
// nf=1 the same 8 up columns. All 4 simdgroups compute SwiGLU in registers and store out with no threadgroup barrier.
template <class F, uint L>
inline void decode_gate_up(device const float *table, device const float *sums,
                                   device uchar *g0, device uchar *g1, device uchar *gm,
                                   device uchar *u0, device uchar *u1, device uchar *um,
                                   device bfloat *out, device coherent(device) float *partials,
                                   device atomic_uint *counters, const GgufDecodeParams p,
                                   uint2 tg, uint tid, uint sg, uint lane,
                                   threadgroup const half2 *lut,
                                   threadgroup Coef<F> *coefs, threadgroup uint *arrival) {
  typedef Shape<F> S;
  typedef Coef<F> C;
  constexpr uint FG = 4 / S::CG;  // fragments per coefficient group
  const uint K = p.input_size, spans = K / GGUF_TABLE16_SPAN_INPUTS, groups = K / 32, splits = p.splits;
  const ulong tileSums = table16_sums_per_tile(K);
  const uint units = spans / S::UnitSpans;
  const uint u0_split = tg.y * units / splits, u1_split = (tg.y + 1) * units / splits;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn, c = fn / 2;
  const uint col_base = tg.x * 32 + sg * 8;
  const uint plane_tile = col_base / QUANT_TILE_ROWS, plane_row = col_base % QUANT_TILE_ROWS;
  constexpr uint NC = GGUF_REGISTER_COLUMNS;
  threadgroup C *cu = coefs + sg * NC * S::J;

  // Weight streams: fragment 0 reads gate, fragment 1 reads up.
  const uint first = u0_split * S::UnitSpans;
  const ulong at = (ulong(plane_tile) * groups + 2 * first) * QUANT_TILE_ROWS + plane_row + fm;
  device uchar *p0[2] = {g0 + at * F::P0, u0 + at * F::P0};
  device uchar *p1[2] = {g1 + at * F::P1, u1 + at * F::P1};

  typename F::Chunk cur[2][2];
  const auto load = [&](thread typename F::Chunk (&ch)[2][2]) __attribute__((always_inline)) {
#pragma unroll
    for (uint nf = 0; nf < 2; ++nf) {
      ch[nf][0] = F::loadChunk(p0[nf], p1[nf], c);
      ch[nf][1] = F::loadChunk(p0[nf] + QUANT_TILE_ROWS * F::P0, p1[nf] + QUANT_TILE_ROWS * F::P1, c);
    }
  };
  typedef float T;
  device const vec<T, 8> *xt = reinterpret_cast<device const vec<T, 8> *>(table + ulong(first) * GGUF_TABLE16_SPAN_VALUES);
  device const float *seeds = sums + ulong(first) * GGUF_TABLE16_SPAN_SEEDS;
  device const float *s32 = sums + table16_sums32_offset(K) + ulong(first) * GGUF_TABLE16_SPAN_SUMS;

  float2 acc[L][2];
#pragma unroll
  for (uint r = 0; r < L; ++r) acc[r][0] = acc[r][1] = float2(0);
  load(cur);
  for (uint u = u0_split; u < u1_split; ++u) {
    constexpr uint JS = S::SpanChain ? 2 : 1;
    constexpr uint I = (NC * S::J / JS + 31) / 32;
    CoefSource<F> src[I];
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J / JS) {
        const bool is_up = (e % NC) >= 8;
        device uchar *mw0 = is_up ? u0 : g0;
        device uchar *mw1 = is_up ? u1 : g1;
        device uchar *mm = is_up ? um : gm;
        const uint col = plane_row + (is_up ? (e % NC - 8) : (e % NC));
        src[i] = coefficient_source<F>(mw0, mw1, mm, plane_tile, groups, col, u, JS * (e / NC));
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J / JS) {
        C k = coefficient<F>(src[i], u, JS * (e / NC));
        if constexpr (NibbleChunk<F>::value) k = float2(64 * k.x, fma(64.0f, k.x, k.y));
        if constexpr (CenteredChunk<F>::value) k = CenteredChunk<F>::Scale * k;
        cu[JS * (e / NC) * NC + e % NC] = k;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint us = 0; us < S::UnitSpans; ++us) {
      const bool more = us + 1 < S::UnitSpans || u + 1 < u1_split;
#pragma unroll
      for (uint nf = 0; nf < 2; ++nf) {
        p0[nf] += 2 * QUANT_TILE_ROWS * F::P0;
        p1[nf] += 2 * QUANT_TILE_ROWS * F::P1;
      }
      if constexpr (S::SpanChain) {
        float2 dot[L][2];
#pragma unroll
        for (uint r = 0; r < L; ++r) dot[r][0] = dot[r][1] = float2(0);
#pragma unroll
        for (uint q = 0; q < 2; ++q) {
          vec<Operand<F>, 2> a[2][4];
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
            for (uint f = 0; f < 4; ++f) {
              if constexpr (NibbleSpan<F>::value) a[nf][f] = nibble_subnormal(cur[nf][q], f);
              else a[nf][f] = operand<F>(cur[nf][q], f, lut);
            }
#pragma unroll
          for (uint r = 0; r < L; ++r) {
            const vec<T, 8> bq = xt[ulong(r) * K + (8 * q + fm) * 4 + c];
#pragma unroll
            for (uint f = 0; f < 4; ++f) {
              const float2 b = reinterpret_cast<thread const float2 *>(&bq)[f];
#pragma unroll
              for (uint nf = 0; nf < 2; ++nf) sgmatrix::mma_mixed(dot[r][nf], a[nf][f], b);
            }
          }
        }
        C cs[2];
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) cs[nf] = cu[us * 2 * NC + nf * 8 + fm];
#pragma unroll
        for (uint r = 0; r < L; ++r) {
          device const float *rs = s32 + ulong(r) * tileSums + fn;
          const float2 sum = *(device const float2 *)rs + *(device const float2 *)(rs + 8);
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf) {
            if constexpr (NibbleSpan<F>::value) {
              acc[r][nf] = fma(dot[r][nf], 16777216.0f * cs[nf].x, acc[r][nf]);
              acc[r][nf] = fma(sum, fma(128.0f, cs[nf].x, cs[nf].y), acc[r][nf]);
            } else {
              acc[r][nf] = fma(dot[r][nf], cs[nf].x, acc[r][nf]);
              acc[r][nf] = fma(sum, cs[nf].y, acc[r][nf]);
            }
          }
        }
      } else
#pragma unroll
      for (uint q = 0; q < 2; ++q) {
        constexpr bool nibbles = NibbleChunk<F>::value;
        static_assert(!nibbles || (S::HasMin && !S::Seeded && !S::Wide), "nibble chains close against a min");
        constexpr bool centered = CenteredChunk<F>::value;
        static_assert(!centered || (!S::HasMin && S::Seeded), "centered chains take a zero point");
        vec<Operand<F>, 2> a[2][4];
        C cs[S::CG][2];
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
          for (uint f = 0; f < 4; ++f) {
            if constexpr (nibbles) a[nf][f] = nibble_operand(cur[nf][q], f);
            else if constexpr (centered) a[nf][f] = CenteredChunk<F>::operand(cur[nf][q], f);
            else a[nf][f] = operand<F>(cur[nf][q], f, lut);
          }
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) cs[h][nf] = cu[((us * 2 + q) * S::CG + h) * NC + nf * 8 + fm];
        }
#pragma unroll
        for (uint r = 0; r < L; ++r) {
          const vec<T, 8> bq = xt[ulong(r) * K + (8 * q + fm) * 4 + c];
          vec<float, 2> b[4];
#pragma unroll
          for (uint f = 0; f < 4; ++f) b[f] = reinterpret_cast<thread const vec<T, 2> *>(&bq)[f];
          float2 sum = float2(0), seed[S::CG];
          if (S::HasMin && !S::Seeded) sum = *(device const float2 *)(s32 + ulong(r) * tileSums + q * 8 + fn);
#pragma unroll
          for (uint h = 0; h < S::CG; ++h)
            seed[h] = S::Seeded && !centered ? *(device const float2 *)(seeds + ulong(r) * tileSums + (2 * q + h) * 8 + fn)
                                : float2(0);
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) {
            // Apple7/8: interleave gate and up MMA chains to hide pipeline latency
            // while keeping each chain's order (bitwise), as decode does.
            if constexpr (kInterleaveColumns<F, L>) {
              float2 dot[2] = {seed[h], seed[h]};
#pragma unroll
              for (uint f = h * FG; f < (h + 1) * FG; ++f)
#pragma unroll
                for (uint nf = 0; nf < 2; ++nf) sgmatrix::mma_mixed(dot[nf], a[nf][f], b[f]);
#pragma unroll
              for (uint nf = 0; nf < 2; ++nf) {
                if constexpr (S::HasMin) {
                  acc[r][nf] = fma(dot[nf], cs[h][nf].x, acc[r][nf]);
                  acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
                } else {
                  acc[r][nf] = fma(dot[nf], float(cs[h][nf]), acc[r][nf]);
                }
              }
            } else {
#pragma unroll
              for (uint nf = 0; nf < 2; ++nf) {
                float2 dot = seed[h];
#pragma unroll
                for (uint f = h * FG; f < (h + 1) * FG; ++f)
                  sgmatrix::mma_mixed(dot, a[nf][f], b[f]);
                if constexpr (S::HasMin) {
                  acc[r][nf] = fma(dot, cs[h][nf].x, acc[r][nf]);
                  acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
                } else {
                  acc[r][nf] = fma(dot, float(cs[h][nf]), acc[r][nf]);
                }
              }
            }
          }
        }
      }
      xt += GGUF_TABLE16_SPAN_VALUES / 8;
      seeds += GGUF_TABLE16_SPAN_SEEDS;
      s32 += GGUF_TABLE16_SPAN_SUMS;
      if (more) load(cur);
    }
  }

  const uint column0 = p.out_offset + tg.x * 32, stride = p.out_stride;
  const auto store = [&](uint row, uint column, float gate, float up) {
    out[ulong(row) * stride + column0 + column] = bfloat(float(bfloat(up)) * splash_silu(float(bfloat(gate))));
  };
  // Partials [lane][tensor][split][8 rows][columns], a counter per 32 destination columns.
  const auto partial = [&](uint s, uint row, uint column, uint tensor) {
    return partials + ((ulong(row / 8) * 2 * splits + tensor * splits + s) * 8 + row % 8) * stride + column0 + column;
  };
  const auto each = [&](auto take) __attribute__((always_inline)) {
#pragma unroll
    for (uint r = 0; r < L; ++r)
#pragma unroll
      for (uint i = 0; i < 2; ++i) take(r * 8 + fn + i, sg * 8 + fm, acc[r][0][i], acc[r][1][i]);
  };
  if (splits == 1) {
    each(store);
    return;
  }
  each([&](uint row, uint column, float gate, float up) {
    *partial(tg.y, row, column, 0) = gate;
    *partial(tg.y, row, column, 1) = up;
  });
  device atomic_uint *counter = counters + column0 / 32;
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  split_add<32, L * 8, GGUF_REGISTER_THREADS, 2>(splits, L * 8, tid, partial, store);
  split_release(counter, tid);
}

} // namespace gguf_sgf

// Table16F, one simdgroup per (span, row), its inputs of odd pairs at 1/16 (write_input).
kernel void decode_linear_gguf_prepare_f(device const bfloat *input [[buffer(0)]], device float *table [[buffer(1)]],
                                         device float *sums [[buffer(2)]], constant uint &width [[buffer(3)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
  const uint span = (tg.x * 4 + sg) / 8, row = (tg.x * 4 + sg) % 8;
  input += ulong(tg.y) * width * 8;
  const uint k = span * GGUF_TABLE16_SPAN_INPUTS + 2 * lane;
  gguf_sg::write_input(table + ulong(tg.y) * width * 8, sums + ulong(tg.y) * table16_sums_per_tile(width), width,
                       span, row, lane, input[row * width + k], input[row * width + k + 1]);
}

// Each format in its view with each epilogue, and one pass of a gate/up pair (_gu): grid {columns / 32, splits}, each
// simdgroup's fragment 0 8 gate columns, fragment 1 the same 8 up columns.
#define GGUF_SGF_KERNEL(Name, F, L, EP, Out)                                                                    \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],             \
                   device uchar *w0 [[buffer(2)]], device uchar *w1 [[buffer(3)]],                              \
                   device uchar *meta [[buffer(4)]], device Out *out [[buffer(5)]],                             \
                   device coherent(device) float *partials [[buffer(6)]],                                       \
                   device atomic_uint *counters [[buffer(7)]], device const bfloat *aux [[buffer(8)]],          \
                   constant GgufDecodeParams &p [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],       \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],        \
                   uint lane [[thread_index_in_simdgroup]]) {                                                   \
    threadgroup half2 lut[gguf_sgf::kLutEntries<F>];                                                            \
    threadgroup gguf_sgf::Coef<F> coefs[gguf_sgf::kCoefs<F>];                                                   \
    threadgroup uint arrival;                                                                                   \
    gguf_sgf::lut_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                    \
    gguf_sgf::decode<F, L, EP>(table, sums, w0, w1, meta,                                                       \
                                                       reinterpret_cast<device bfloat *>(out), partials, counters, \
                                                       aux, p, tg, tid, sg, lane, lut, coefs, &arrival);        \
  }
#define GGUF_SGF_GATE_UP_KERNEL(Name, F, L)                                                                     \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],             \
                   device uchar *g0 [[buffer(2)]], device uchar *g1 [[buffer(3)]], device uchar *gm [[buffer(4)]], \
                   device uchar *u0 [[buffer(5)]], device uchar *u1 [[buffer(6)]], device uchar *um [[buffer(7)]], \
                   device bfloat *out [[buffer(8)]], device coherent(device) float *partials [[buffer(9)]],     \
                   device atomic_uint *counters [[buffer(10)]], constant GgufDecodeParams &p [[buffer(11)]],    \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],         \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {       \
    threadgroup half2 lut[gguf_sgf::kLutEntries<F>];                                                            \
    threadgroup gguf_sgf::Coef<F> coefs[gguf_sgf::kCoefs<F>];                                                   \
    threadgroup uint arrival;                                                                                   \
    gguf_sgf::lut_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                    \
    gguf_sgf::decode_gate_up<F, L>(table, sums, g0, g1, gm, u0, u1, um, out, partials,                          \
                                                        counters, p, tg, tid, sg, lane, lut, coefs, &arrival);  \
  }
#define GGUF_SGF_EPILOGUES(F, f, L)                                                                             \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_a, F, L, GGUF_DECODE_PLAIN, bfloat)                              \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_a_f32, F, L, GGUF_DECODE_FLOAT32, float)                         \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_r, F, L, GGUF_DECODE_RESIDUAL, bfloat)                           \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_g, F, L, GGUF_DECODE_UP_WITH_GATE, bfloat)
#define GGUF_SGF_LANES(F, f)                                                                                    \
  GGUF_SGF_EPILOGUES(F, f, 1) GGUF_SGF_EPILOGUES(F, f, 2) GGUF_SGF_EPILOGUES(F, f, 3) GGUF_SGF_EPILOGUES(F, f, 4) \
  GGUF_SGF_GATE_UP_KERNEL(gguf_decode_sgf_##f##_l1_gu, F, 1) GGUF_SGF_GATE_UP_KERNEL(gguf_decode_sgf_##f##_l2_gu, F, 2) \
  GGUF_SGF_GATE_UP_KERNEL(gguf_decode_sgf_##f##_l3_gu, F, 3) GGUF_SGF_GATE_UP_KERNEL(gguf_decode_sgf_##f##_l4_gu, F, 4)
#define GGUF_SGF_FORMAT(F, f) GGUF_SGF_LANES(gguf_sgf::ViewOf<F>::type, f)
QUANT_REGISTER_FORMATS(GGUF_SGF_FORMAT)
#undef GGUF_SGF_FORMAT
#undef GGUF_SGF_LANES
#undef GGUF_SGF_EPILOGUES
#undef GGUF_SGF_GATE_UP_KERNEL
#undef GGUF_SGF_KERNEL

// Fused projections whose segments share one format, the threadgroup's tile picking its segment: as dispatches of their
// own the small segments are latency-bound. A kernel of every format's decode hung an M1 Max.
#define GGUF_SGF_FUSED_KERNEL(Name, F, L)                                                                       \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],             \
                   GGUF_SEGMENT(2, w0a, w1a, ma), GGUF_SEGMENT(5, w0b, w1b, mb),                                \
                   GGUF_SEGMENT(8, w0c, w1c, mc), device bfloat *out [[buffer(11)]],                            \
                   device coherent(device) float *partials [[buffer(12)]],                                      \
                   device atomic_uint *counters [[buffer(13)]], constant GgufDecodeFusedParams &p [[buffer(14)]], \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],         \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {       \
    threadgroup half2 lut[gguf_sgf::kLutEntries<F>];                                                            \
    threadgroup gguf_sgf::Coef<F> coefs[gguf_sgf::kCoefs<F>];                                                   \
    threadgroup uint arrival;                                                                                   \
    gguf_sgf::lut_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                    \
    GGUF_SEGMENT_OF(tg.x, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const GgufDecodeParams q{p.input_size, p.splits, p.out_stride, p.offset[s]};                                \
    const uint2 at(local, tg.y);                                                                                \
    gguf_sgf::decode<F, L, GGUF_DECODE_PLAIN>(table, sums, w0, w1, meta, out, partials, counters, nullptr, q,   \
                                at, tid, sg, lane, lut, coefs, &arrival);                                    \
  }
#define GGUF_SGF_FUSED(F, f)                                                                                    \
  GGUF_SGF_FUSED_KERNEL(gguf_decode_sgf_##f##_l1_fused, gguf_sgf::ViewOf<F>::type, 1)                           \
  GGUF_SGF_FUSED_KERNEL(gguf_decode_sgf_##f##_l2_fused, gguf_sgf::ViewOf<F>::type, 2)                           \
  GGUF_SGF_FUSED_KERNEL(gguf_decode_sgf_##f##_l3_fused, gguf_sgf::ViewOf<F>::type, 3)                           \
  GGUF_SGF_FUSED_KERNEL(gguf_decode_sgf_##f##_l4_fused, gguf_sgf::ViewOf<F>::type, 4)
QUANT_REGISTER_FORMATS(GGUF_SGF_FUSED)
#undef GGUF_SGF_FUSED
#undef GGUF_SGF_FUSED_KERNEL
