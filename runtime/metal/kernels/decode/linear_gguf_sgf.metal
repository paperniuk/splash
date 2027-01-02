// Apple7/8's register tile for GGUF decode: linear_gguf_sgmatrix.metal's with wider operands, as M1 and M2 have no bf16
// arithmetic. Weights enter the MMA as exact half (bf16 values as fp32) and activations as fp32 (Table16F), so every
// product stays exact. A chain closes against a coefficient of its own per 32 inputs, or per 16 from the table's seeds
// where codes have a zero point. A fused projection's segments share a dispatch only in one format: an instance of the
// run-time-format kernel, every format inlined, returned wrong values under shader validation and hung an M1 Max.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/quant_formats.h"
#include "metal/kernels/common/sgmatrix.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_sg {

// Whether a format's coefficients cover whole 64-input spans: MLX affine in groups of 64 or 128.
template <class F> struct SpanCoefficients { static constexpr constant bool value = false; };
template <uint Bits, uint Groups> struct SpanCoefficients<FmtAffine<Bits, Groups>> {
  static constexpr constant bool value = Groups >= 2;
};

// F32 selects the F32 instances' shape (Apple7/8): every chain closes against a coefficient of its own, one per 32
// inputs, or per 16 from the table's seeds where codes have a zero point, as before this tile seeded zero points'
// chains in the kernel and closed a min once per coefficient group.
template <class F, bool F32 = false> struct Shape {
  enum : uint {
    Linear = F::Kind == QuantLinear,
    HasMin = Linear && F::Zero == 0,                          // Q4_K, Q5_K, Q4_1, Q5_1, Q2_K, MLX affine: s code + m
    // Linear codes past 127 (MLX affine 8-bit), which enter the MMA as the code itself: no bf16 128 + code holds them
    Wide = QuantWideCodes<F>::value,
    // Linear codes whose chains start from -160 times the sum of their inputs, so that 160 + code - zero enters the
    // MMA: s (code - zero) with a zero point, once per coefficient group and span from the table's sums of 32 where a
    // scale covers 32 inputs or more (Q4_0, Q5_0, IQ1_S, PQ2_0, Q2_0) and per 16-input chain from the table's seeds
    // (Q6_K, Q3_K, IQ1_M); and Q2_K's min per 16 inputs
    Seeded = Linear && (!HasMin || F::Group == 16),
    // bf16 bits of the operand of code 0: 128, or 160 - zero when seeded
    Operand = 0x4300 + (Seeded ? kZeroPointOffset - 128 - F::Zero : 0),
    CG = F::Group == 16 || (F32 && Seeded) ? 2 : 1,           // MMA chains per 32 inputs
    CPG = F32 ? 1 : CG * F::Group / 32,                       // chains per coefficient group
    MinChains = CPG < 2 * CG ? CPG : 2 * CG,                  // chains per term: the group's, at most a span's
    // Spans decoded per coefficient unit: every span of eight groups (one meta unit of eight, or two of four), or
    // half of them where a span's coefficients take twice Q4_K's storage (Q2_K's (s, b) per 16 inputs)
    UnitSpans = F::MetaGroups == 1 ? 1 : CG * (HasMin ? 2 : 1) <= 2 ? 4 : 2,
    J = 2 * UnitSpans * CG / CPG,                             // coefficients per column and unit
    // One coefficient over each 64-input span (MLX affine in groups of 64 or 128), whose chain the F32 instances
    // run over the whole span, closing it once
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
  static_assert(CPG >= 1 && 2 * UnitSpans * CG % CPG == 0, "a coefficient unit holds whole coefficient groups");
  // decode adds a min term with its last chain, or starts that chain from a zero point's, from the span's 32-input
  // sums of the term's chains: a chain covers one 32-input group, and a term's chains lie in one span, so it reads
  // no sum before the span.
  static_assert(!(HasMin && !Seeded) || CG == 1, "a min term's chains are 32-input groups");
  static_assert(2 * CG % MinChains == 0, "a min term's chains lie in one span");
};
template <class F> using Coef = metal::conditional_t<Shape<F>::HasMin != 0, float2, float>;
// Whether the F32 loops interleave the MMA chains of a simdgroup's two column fragments at L lanes: at two lanes every
// format, at other counts those of one chain per 32 inputs and one weight plane. With a second plane (Q5_K's fifth
// bits) three interleaved lanes ran slower: Q5_K 17408x5120 took 0.725 ms instead of 0.709 at 24 rows on an M1 Max.
template <class F, uint L>
constant constexpr bool kInterleaveColumns = L == 2 || (Shape<F, true>::CG == 1 && F::P1 == 0);
// The coefficients of a threadgroup's simdgroups for one unit; the run-time-format kernels hold every format's in
// storage of the largest size.
template <class F, bool F32 = false> constant constexpr uint kCoefs = GGUF_TILE_COLUMNS * Shape<F, F32>::J;
static_assert(GGUF_REGISTER_COLUMNS == 2 * 8, "a simdgroup's columns are its two 8-column MMA fragments");
constant constexpr uint kCoefFloat2s = kCoefs<FmtQ4K>;
#define GGUF_SG_COEF_BYTES(F, f) static_assert(kCoefs<F> * sizeof(Coef<F>) <= kCoefFloat2s * sizeof(float2), #f " coefficients fit");
QUANT_REGISTER_FORMATS(GGUF_SG_COEF_BYTES)
#undef GGUF_SG_COEF_BYTES

// The type of the weight operand: bf16 on Apple9; on Apple7/8 half, which holds every other format's operands
// exactly, or fp32 for bf16 values.
template <class F, bool F32>
using OperandType = metal::conditional_t<!F32, bfloat, metal::conditional_t<F::Kind == QuantFloat16, float, half>>;
// The pair table's entries: as the operand, half for fp32 operands (no codebook format has them).
template <class F, bool F32> using LutPair = vec<metal::conditional_t<F32, half, bfloat>, 2>;
// The pair table's entries: a codebook's pairs, or none.
template <class F> constant constexpr uint kLutEntries = F::Kind == QuantCodebook ? kQuantPairTableEntries : 1;
// The activation operand: the table's bf16, or on Apple7/8 its fp32 (Table16F), which enters the MMA as it is.
template <bool F32> using InputType = metal::conditional_t<F32, float, bfloat>;
template <bool F32> using TableElem = InputType<F32>;

// The exact half operand of pair f of a chunk, as operand<F> but for Apple7/8: linear codes or-ed into half 1024
// (whose ulp is 1) less 1024 minus the bf16 tile's offset, so the chains are that tile's.
template <class F>
inline vec<OperandType<F, true>, 2> operand_f32_value(typename F::Chunk ch, uint f, threadgroup const half2 *lut) {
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
  } else {
    static_assert(is_same_v<typename F::Value, bfloat>, "the register tile takes bf16 values only");
    return float2(as_type<bfloat2>(F::values(ch)[f]));
  }
}
// Apple7/8's table holds the inputs of odd pairs at 1/16 of their value (gguf_sgmatrix.h write_input), so every F32
// operand of an odd pair is 16 times its value: nibble_subnormal then takes an odd pair at bits 4-7 with one mask and
// no shift, 2-3% off MLX 4-bit's 27B down and gate/up projections at one lane on an M1 Max. The or-ed operands below
// take the exponent of 16 for it, and operand_f32 one multiply.
template <class F>
inline vec<OperandType<F, true>, 2> operand_f32(typename F::Chunk ch, uint f, threadgroup const half2 *lut) {
  const vec<OperandType<F, true>, 2> v = operand_f32_value<F>(ch, f, lut);
  return f & 1 ? v * OperandType<F, true>(16) : v;
}

// MLX affine 4-bit over whole spans, whose F32 chains take nibble_subnormal.
template <class F> struct NibbleSpan { static constexpr constant bool value = false; };
template <uint Groups> struct NibbleSpan<FmtAffine<4, Groups>> { static constexpr constant bool value = Groups >= 2; };
template <uint Groups> struct NibbleSpan<FmtAffine<3, Groups>> { static constexpr constant bool value = Groups >= 2; };
// The exact half operand 1 + code / 64 of pair f of a 4-bit chunk word: the codes at bits 4-7 of each halfword
// below half 1's bits, where pair 1's already sit, which takes a shift, a mask and an or per pair (operand_f32
// adds a subtraction), and a span chain whose min part (64 s against codes to 15) is half operand_f32's.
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
inline half2 nibble_subnormal(uint2 chunk, uint f) {
  const uint low = (f < 2 ? chunk.x : chunk.x >> 8) & (f & 1 ? 0x00300030u : 0x00030003u);
  const uint high = (f == 0 ? chunk.y << 2 : f == 1 ? chunk.y << 4 : f == 2 ? chunk.y >> 2 : chunk.y) &
                    (f & 1 ? 0x00400040u : 0x00040004u);
  return as_type<half2>(low | high);
}
// Q4_K closes a chain every 32 inputs. Removing the offset of 64 from
// both the operand and the min term changes fp32 rounding. Use the same
// operands and coefficients across all Apple7/8 lanes and epilogues.
template <>
inline half2 operand_f32<FmtQ4K>(uint word, uint f, threadgroup const half2 *) {
  return nibble_subnormal(word, f);
}

// The same of a 5-bit chunk in Q5_K's planes, its fifth bits (pair p's at bits 2p and 16 + 2p) at bit 8 of each
// halfword: 1 + code / 64, exact for codes to 31, where operand_f32 shifts them below the nibble and subtracts. On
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

// Apple7/8's (F32) view of Q4_0, Q5_0, PQ2_0 and Q2_0: the zero point taken as a min, m = -zero d, so their chains close once per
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
// The format an F32 instance decodes F as.
template <class F> struct F32Format { typedef F type; };
template <> struct F32Format<FmtQ40> { typedef ZeroAsMin<FmtQ40> type; };
template <> struct F32Format<FmtQ50> { typedef ZeroAsMin<FmtQ50> type; };
template <> struct SpanCoefficients<ZeroAsMin<FmtPQ20>> { static constexpr constant bool value = true; };
template <> struct NibbleSpan<ZeroAsMin<FmtPQ20>> { static constexpr constant bool value = true; };
template <> struct F32Format<FmtPQ20> { typedef ZeroAsMin<FmtPQ20> type; };
template <> struct F32Format<FmtQ20> { typedef ZeroAsMin<FmtQ20> type; };
// Formats with a min per 32 inputs whose chunk is one word of 4-bit codes in Q4_K's order (Q4_1, Q4_0 as
// ZeroAsMin, MLX affine 4-bit in groups of 32), or 5-bit codes in Q5_K's planes (Q5_K, Q5_1, Q5_0 as ZeroAsMin):
// their F32 chains per 32 inputs take nibble_operand too.
template <class F> struct NibbleChunk { static constexpr constant bool value = false; };
template <> struct NibbleChunk<FmtQ41> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<ZeroAsMin<FmtQ40>> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<FmtAffine<4, 1>> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<FmtQ5K> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<FmtQ51> { static constexpr constant bool value = true; };
template <> struct NibbleChunk<ZeroAsMin<FmtQ50>> { static constexpr constant bool value = true; };
// Q6_K and Q3_K, whose F32 chains per 16 inputs take nibble6_operand and q3_operand, (code - zero) / Scale,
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
template <class F, bool F32 = false>
inline CoefSource<F> coefficient_source(device uchar *w0, device uchar *w1, device uchar *meta, uint plane_tile,
                                        uint groups, uint column, uint u, uint j) {
  typedef Shape<F, F32> S;
  const uint g = u * 2 * S::UnitSpans + j * S::CPG / S::CG;   // its first chain's 32-input group
  const uint units = groups / F::MetaGroups;
  CoefSource<F> src;
  src.meta = F::loadMeta(meta + ((ulong(plane_tile) * units + g / F::MetaGroups) * QUANT_TILE_ROWS + column) * F::MetaBytes);
  if constexpr (F::ScaleInChunk) {
    const ulong at = (ulong(plane_tile) * groups + g) * QUANT_TILE_ROWS + column;
    src.chunk = F::loadChunk(w0 + at * F::P0, w1 + at * F::P1, 0);
  }
  return src;
}
// Coefficient j of a column in coefficient unit u, that of its first chain c =
// j CPG: 32-input group c / CG of the unit, and of 16-input coefficients half
// h = c % CG. Formats with a min return (s, m - 128 s), (s, m) with wide
// codes, or with a seeded min (s, m / -160), whose product with the seed is m
// times the sum of the inputs.
template <class F, bool F32 = false> inline Coef<F> coefficient(CoefSource<F> src, uint u, uint j) {
  typedef Shape<F, F32> S;
  const uint g = u * 2 * S::UnitSpans + j * S::CPG / S::CG, h = j * S::CPG % S::CG;
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(src.meta, src.chunk);
  else k = F::coef(src.meta, ushort(g % F::MetaGroups));
  const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
  // Q4_K's F32 operand is the code times 2^-24 (the table cancels
  // the extra factor of 16 in odd pairs). Its min applies directly.
  if constexpr (F32 && F::Id == GGUF_FMT_Q4K) return float2(0x1p24f * s, m);
  else if constexpr (S::HasMin && S::Seeded) return float2(s, m * (-1.0f / kZeroPointOffset));
  else if constexpr (S::HasMin && S::Wide) return float2(s, m);
  else if constexpr (S::HasMin) return float2(s, fma(-128.0f, s, m));
  else return s;
}

// One threadgroup: 4 simdgroups x GGUF_REGISTER_COLUMNS = GGUF_TILE_COLUMNS columns of one segment,
// L request lanes of eight rows, one K partition (tg.y) of `splits`, into bf16 rows or, for the epilogue
// GGUF_DECODE_FLOAT32, fp32 ones (gguf_decode_store). F32 widens the operands for Apple7/8, whose instances pass
// their epilogue as a literal and say in Float32Out whether it is GGUF_DECODE_FLOAT32.
template <class F, uint L, bool F32 = false, bool Float32Out = false>
inline void decode(device const TableElem<F32> *table, device const float *sums, device uchar *w0,
                   device uchar *w1, device uchar *meta, device bfloat *out,
                   device coherent(device) float *partials, device atomic_uint *counters,
                   device const bfloat *aux, const GgufDecodeParams p, uint epilogue, uint2 tg, uint tid, uint sg,
                   uint lane, threadgroup const LutPair<F, F32> *lut, threadgroup Coef<F> *coefs,
                   threadgroup uint *arrival) {
  typedef Shape<F, F32> S;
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
  typename F::Chunk cur[2][2], nxt[2][2];
  const auto load = [&](thread typename F::Chunk (&ch)[2][2]) __attribute__((always_inline)) {
#pragma unroll
    for (uint nf = 0; nf < 2; ++nf) {
      ch[nf][0] = F::loadChunk(p0[nf], p1[nf], c);
      ch[nf][1] = F::loadChunk(p0[nf] + QUANT_TILE_ROWS * F::P0, p1[nf] + QUANT_TILE_ROWS * F::P1, c);
    }
  };
  typedef TableElem<F32> T;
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
  if constexpr (F32 && L <= 3 && F::Id == GGUF_FMT_Q80 && !Float32Out) {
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
        vec<OperandType<F, F32>, 2> a[2][2][4];
        float cs[2][2];
#pragma unroll
        for (uint q = 0; q < 2; ++q)
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
            for (uint f = 0; f < 4; ++f) a[q][nf][f] = operand_f32<F>(ch[nf][q], f, lut);
            cs[nf][q] = F::coef(mt[nf][q], 0).s.x;
          }
        if (i + 1 < n) fetch(i + 1);
        device const vec<T, 8> *xs = xt + ulong(i) * (GGUF_TABLE16_SPAN_VALUES / 8);
#pragma unroll
        for (uint q = 0; q < 2; ++q) {
#pragma unroll
          for (uint r = 0; r < L; ++r) {
            const vec<T, 8> bq = xs[ulong(r) * K + (8 * q + fm) * 4 + c];
            vec<InputType<F32>, 2> bv[4];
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
    // The F32 span chains read one coefficient per span, every other one of the unit's, and decode those alone: on an
    // M2 Max, 2.4-2.8% off MLX 4-bit's 27B projections at one lane and 0.7-1.6% at two to four.
    constexpr uint JS = F32 && S::SpanChain ? 2 : 1;
    constexpr uint I = (NC * S::J / JS + 31) / 32;
    CoefSource<F> src[I];
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J / JS)
        src[i] = coefficient_source<F, F32>(w0, w1, meta, plane_tile, groups, plane_row + e % NC, u, JS * (e / NC));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J / JS) {
        C k = coefficient<F, F32>(src[i], u, JS * (e / NC));
        // The F32 per-32 nibble chains' epilogue factors, 64 s and m - 64 s (code = 64 (operand - 1)), once per
        // coefficient rather than per chain: on an M2 Max, 1-2% off Q4_K's, Q4_0's and Q5_K's 27B projections at one to
        // three lanes (Q4_K and Q4_0 0.3% more at four).
        if constexpr (F32 && NibbleChunk<F>::value) k = float2(64 * k.x, fma(64.0f, k.x, k.y));
        // The centered chains' Scale s.
        if constexpr (F32 && CenteredChunk<F>::value) k = CenteredChunk<F>::Scale * k;
        if constexpr (F32) cu[JS * (e / NC) * NC + e % NC] = k;
        else cu[e] = k;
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
      if constexpr (!F32) {
        if (more) load(nxt);
      }
      if constexpr (F32 && S::SpanChain) {
        float2 dot[L][2];
#pragma unroll
        for (uint r = 0; r < L; ++r) dot[r][0] = dot[r][1] = float2(0);
#pragma unroll
        for (uint q = 0; q < 2; ++q) {
          vec<OperandType<F, F32>, 2> a[2][4];
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
            for (uint f = 0; f < 4; ++f) {
              if constexpr (NibbleSpan<F>::value) a[nf][f] = nibble_subnormal(cur[nf][q], f);
              else a[nf][f] = operand_f32<F>(cur[nf][q], f, lut);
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
        constexpr bool nibbles = F32 && NibbleChunk<F>::value;
        static_assert(!nibbles || (S::HasMin && !S::Seeded && !S::Wide), "nibble chains close against a min");
        constexpr bool centered = F32 && CenteredChunk<F>::value;
        static_assert(!centered || (!S::HasMin && S::Seeded), "centered chains take a zero point");
        vec<OperandType<F, F32>, 2> a[2][4];
        C cs[S::CG][2];
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
          for (uint f = 0; f < 4; ++f) {
            if constexpr (nibbles) a[nf][f] = nibble_operand(cur[nf][q], f);
            else if constexpr (centered) a[nf][f] = CenteredChunk<F>::operand(cur[nf][q], f);
            else a[nf][f] = operand_f32<F>(cur[nf][q], f, lut);
          }
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) cs[h][nf] = cu[((us * 2 + q) * S::CG + h) / S::CPG * NC + nf * 8 + fm];
        }
        // Whether this 32-input group of the table closes a term's inputs, a coefficient group or its span.
        const bool closes = ((us * 2 + q) * S::CG + S::CG) % S::MinChains == 0;
#pragma unroll
        for (uint r = 0; r < L; ++r) {
          const vec<T, 8> bq = xt[ulong(r) * K + (8 * q + fm) * 4 + c];
          vec<InputType<F32>, 2> b[4];   // F32: the activation pairs as the F32 MMA takes them
          if constexpr (F32) {
#pragma unroll
            for (uint f = 0; f < 4; ++f) b[f] = reinterpret_cast<thread const vec<T, 2> *>(&bq)[f];
          }
          float2 sum = float2(0), seed[S::CG];
          if ((S::HasMin || S::Seeded) && S::CG == 1 && closes) {
            // The sum of the term's inputs: this 32-input sum and, closing a term of 64 inputs, the span's other.
            sum = *(device const float2 *)(s32 + ulong(r) * tileSums + q * 8 + fn);
#pragma unroll
            for (uint t = 1; t < S::MinChains; ++t) {
              const int earlier = int(q) - int(t);   // an earlier 32-input group of the span
              sum += *(device const float2 *)(s32 + ulong(r) * tileSums + fn + earlier * 8);
            }
          }
#pragma unroll
          for (uint h = 0; h < S::CG; ++h)   // a 16-input chain's seed from the table, a term's once from its sum
            seed[h] = !S::Seeded || centered ? float2(0)
                      : S::CG == 2 ? *(device const float2 *)(seeds + ulong(r) * tileSums + (2 * q + h) * 8 + fn)
                                   : -float(kZeroPointOffset) * sum;
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) {
            // Apple7/8: interleave the two column fragments' MMA chains to hide
            // pipeline latency while keeping each chain's order (bitwise), where
            // kInterleaveColumns has the registers for it.
            if constexpr (F32 && kInterleaveColumns<F, L>) {
              float2 dot[2] = {seed[h], seed[h]};
#pragma unroll
              for (uint f = h * FG; f < (h + 1) * FG; ++f)
#pragma unroll
                for (uint nf = 0; nf < 2; ++nf) sgmatrix::mma_mixed(dot[nf], a[nf][f], b[f]);
#pragma unroll
              for (uint nf = 0; nf < 2; ++nf) {
                if constexpr (S::HasMin) {
                  acc[r][nf] = fma(dot[nf], cs[h][nf].x, acc[r][nf]);
                  if (S::Seeded || closes) acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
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
                  if constexpr (F32) sgmatrix::mma_mixed(dot, a[nf][f], b[f]);
                  else sgmatrix::mma_acc<bfloat>(dot, a[nf][f], reinterpret_cast<thread const bfloat2 *>(&bq)[f]);
                if constexpr (S::HasMin) {
                  acc[r][nf] = fma(dot, cs[h][nf].x, acc[r][nf]);
                  if (S::Seeded || closes) acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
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
      if constexpr (F32) {
        if (more) load(cur);
      } else if (more) {
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) cur[nf][0] = nxt[nf][0], cur[nf][1] = nxt[nf][1];
      }
    }
  }
  }
  const uint column0 = p.out_offset + tg.x * GGUF_TILE_COLUMNS, stride = p.out_stride;
  const auto store = [&](uint row, uint column, float v) {
    gguf_decode_store(out, v, aux, ulong(row) * stride + column0 + column, epilogue);
  };
  // Partials [lane][split][8 rows][destination columns], a counter per tile of destination columns: the segments of a
  // projection never share them.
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
template <class F, uint L, bool F32, class Out>
inline void decode_fragment_paired(device const TableElem<F32> *table, device const float *sums,
                                   device uchar *g0, device uchar *g1, device uchar *gm,
                                   device uchar *u0, device uchar *u1, device uchar *um,
                                   device Out *out, device coherent(device) float *partials,
                                   device atomic_uint *counters, const GgufDecodeParams p,
                                   uint2 tg, uint tid, uint sg, uint lane,
                                   threadgroup const LutPair<F, F32> *lut,
                                   threadgroup Coef<F> *coefs, threadgroup uint *arrival) {
  typedef Shape<F, F32> S;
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

  typename F::Chunk cur[2][2], nxt[2][2];
  const auto load = [&](thread typename F::Chunk (&ch)[2][2]) __attribute__((always_inline)) {
#pragma unroll
    for (uint nf = 0; nf < 2; ++nf) {
      ch[nf][0] = F::loadChunk(p0[nf], p1[nf], c);
      ch[nf][1] = F::loadChunk(p0[nf] + QUANT_TILE_ROWS * F::P0, p1[nf] + QUANT_TILE_ROWS * F::P1, c);
    }
  };
  typedef TableElem<F32> T;
  device const vec<T, 8> *xt = reinterpret_cast<device const vec<T, 8> *>(table + ulong(first) * GGUF_TABLE16_SPAN_VALUES);
  device const float *seeds = sums + ulong(first) * GGUF_TABLE16_SPAN_SEEDS;
  device const float *s32 = sums + table16_sums32_offset(K) + ulong(first) * GGUF_TABLE16_SPAN_SUMS;

  float2 acc[L][2];
#pragma unroll
  for (uint r = 0; r < L; ++r) acc[r][0] = acc[r][1] = float2(0);
  load(cur);
  for (uint u = u0_split; u < u1_split; ++u) {
    constexpr uint JS = F32 && S::SpanChain ? 2 : 1;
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
        src[i] = coefficient_source<F, F32>(mw0, mw1, mm, plane_tile, groups, col, u, JS * (e / NC));
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0; i < I; ++i) {
      const uint e = lane + 32 * i;
      if (e < NC * S::J / JS) {
        C k = coefficient<F, F32>(src[i], u, JS * (e / NC));
        if constexpr (F32 && NibbleChunk<F>::value) k = float2(64 * k.x, fma(64.0f, k.x, k.y));
        if constexpr (F32 && CenteredChunk<F>::value) k = CenteredChunk<F>::Scale * k;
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
      if constexpr (!F32) {
        if (more) load(nxt);
      }
      if constexpr (F32 && S::SpanChain) {
        float2 dot[L][2];
#pragma unroll
        for (uint r = 0; r < L; ++r) dot[r][0] = dot[r][1] = float2(0);
#pragma unroll
        for (uint q = 0; q < 2; ++q) {
          vec<OperandType<F, F32>, 2> a[2][4];
#pragma unroll
          for (uint nf = 0; nf < 2; ++nf)
#pragma unroll
            for (uint f = 0; f < 4; ++f) {
              if constexpr (NibbleSpan<F>::value) a[nf][f] = nibble_subnormal(cur[nf][q], f);
              else a[nf][f] = operand_f32<F>(cur[nf][q], f, lut);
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
        constexpr bool nibbles = F32 && NibbleChunk<F>::value;
        static_assert(!nibbles || (S::HasMin && !S::Seeded && !S::Wide), "nibble chains close against a min");
        constexpr bool centered = F32 && CenteredChunk<F>::value;
        static_assert(!centered || (!S::HasMin && S::Seeded), "centered chains take a zero point");
        vec<OperandType<F, F32>, 2> a[2][4];
        C cs[S::CG][2];
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) {
#pragma unroll
          for (uint f = 0; f < 4; ++f) {
            if constexpr (nibbles) a[nf][f] = nibble_operand(cur[nf][q], f);
            else if constexpr (centered) a[nf][f] = CenteredChunk<F>::operand(cur[nf][q], f);
            else a[nf][f] = operand_f32<F>(cur[nf][q], f, lut);
          }
#pragma unroll
          for (uint h = 0; h < S::CG; ++h) cs[h][nf] = cu[((us * 2 + q) * S::CG + h) * NC + nf * 8 + fm];
        }
#pragma unroll
        for (uint r = 0; r < L; ++r) {
          const vec<T, 8> bq = xt[ulong(r) * K + (8 * q + fm) * 4 + c];
          vec<InputType<F32>, 2> b[4];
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
            if constexpr (F32 && kInterleaveColumns<F, L>) {
              float2 dot[2] = {seed[h], seed[h]};
#pragma unroll
              for (uint f = h * FG; f < (h + 1) * FG; ++f)
#pragma unroll
                for (uint nf = 0; nf < 2; ++nf) sgmatrix::mma_mixed(dot[nf], a[nf][f], b[f]);
#pragma unroll
              for (uint nf = 0; nf < 2; ++nf) {
                if constexpr (nibbles) {
                  acc[r][nf] = fma(dot[nf], cs[h][nf].x, acc[r][nf]);
                  acc[r][nf] = fma(sum, cs[h][nf].y, acc[r][nf]);
                } else if constexpr (S::HasMin) {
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
                if constexpr (nibbles) {
                  acc[r][nf] = fma(dot, cs[h][nf].x, acc[r][nf]);
                  acc[r][nf] = fma(sum, cs[h][nf].y, acc[r][nf]);
                } else if constexpr (S::HasMin) {
                  acc[r][nf] = fma(dot, cs[h][nf].x, acc[r][nf]);
                  acc[r][nf] = fma(S::Seeded ? seed[h] : sum, cs[h][nf].y, acc[r][nf]);
                } else if constexpr (centered) {
                  acc[r][nf] = fma(dot, float(cs[h][nf]), acc[r][nf]);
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
      if constexpr (F32) {
        if (more) load(cur);
      } else if (more) {
#pragma unroll
        for (uint nf = 0; nf < 2; ++nf) cur[nf][0] = nxt[nf][0], cur[nf][1] = nxt[nf][1];
      }
    }
  }

  const uint column0 = p.out_offset + tg.x * 32, stride = p.out_stride;
  const auto store = [&](uint row, uint column, float gate, float up) {
    out[ulong(row) * stride + column0 + column] = Out(float(bfloat(up)) * splash_silu(float(bfloat(gate))));
  };
  // Partials [lane][tensor][split][8 rows][columns], a counter per 32 destination columns.
  const auto partial = [&](uint s, uint row, uint column, uint tensor) {
    return partials + (((ulong(row / 8) * 2 + tensor) * splits + s) * 8 + row % 8) * stride + column0 + column;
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

} // namespace gguf_sg

// Table16F for `lanes` eight-row tiles of `width` inputs: one simdgroup per (span, row).
inline void prepare_table_f(device const bfloat *input, device float *table, device float *sums, uint width, uint2 tg,
                            uint sg, uint lane) {
  const uint span = (tg.x * 4 + sg) / 8, row = (tg.x * 4 + sg) % 8;
  input += ulong(tg.y) * width * 8;
  const uint k = span * GGUF_TABLE16_SPAN_INPUTS + 2 * lane;
  gguf_sg::write_input(table + ulong(tg.y) * width * 8, sums + ulong(tg.y) * table16_sums_per_tile(width), width,
                       span, row, lane, input[row * width + k], input[row * width + k + 1]);
}
kernel void decode_linear_gguf_prepare_f(device const bfloat *input [[buffer(0)]], device float *table [[buffer(1)]],
                                         device float *sums [[buffer(2)]], constant uint &width [[buffer(3)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
  prepare_table_f(input, table, sums, width, tg, sg, lane);
}

// The formats decoded by lookups (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M) on Apple7/8, in the shape of eight_rows
// below: a lane reads the eight weights of its chunk as two table words of four half operands, which take their signs by
// xor, and closes each chain by the scale found beside them, without coefficient staging or its barriers. On an M2 Pro
// the 19968 x 6656 gate/up pair in IQ3_S took 1.06 ms at eight rows, against 1.45 by decode.
namespace gguf_sg {
// fn(0) ... fn(Count - 1) as straight code, which `#pragma unroll` does not promise.
template <uint Count, class Fn> __attribute__((always_inline)) inline void repeat(Fn fn) {
  if constexpr (Count > 1) repeat<Count - 1>(fn);
  fn(Count - 1);
}
// The sign bits at 15 and 31 of a table word's two pairs, from bits 0..3.
constexpr uint2 lookup_signs(uint s) { return uint2((s & 1) << 15 | (s & 2) << 30, (s & 4) << 13 | (s & 8) << 28); }
// The 1 + 2 scale of bits 0..3 and 16..19, times 2^-24: a subnormal half needs no conversion.
inline float2 lookup_scales(uint scales) { return float2(as_type<half2>((scales & 0x000F000Fu) << 1 | 0x00010001u)); }
inline float2 lookup_scale(uint scale) { return float2(as_type<half>(ushort(scale << 1 | 1))); }
// The word at a byte offset: the shift and mask that find an index leave it in place for one.
inline uint2 lookup_word(threadgroup const uint2 *table, uint bytes) {
  return *reinterpret_cast<threadgroup const uint2 *>(reinterpret_cast<threadgroup const uchar *>(table) + bytes);
}
// What a lane reads of a 32-input group: where the table holds its two words (a byte offset, or with Ternary an index);
// their sign bits (IQ1_M's: which of the words take the negative delta); and the scales of inputs 0..15 and 16..31.
struct LookupChunk { uint2 word; uint4 signs; float2 scales; };

// By format, or no Words where the format takes decode. Words: table words, the grid's entries in halves of four
// elements. Ternary: where a word takes three values (IQ1_M's times two deltas), the table holds it as their index in
// base 3 and those 81 (162) operands, which leaves room for more threadgroups; else its operands. Signs: sign words, of
// four bits or of both halves of a 7-bit sign index. Unit: 2^24 over the format's divisor of d (1 + 2 scale). load
// reads chunk c of a column's 32-input group `at`, the `group`th of its meta unit.
template <class F> struct Lookup { enum : uint { Words = 0, Ternary = 0, Signs = 0 }; };
template <> struct Lookup<FmtIQ3S> {
  enum : uint { Words = 512, Ternary = 0, Signs = 16 };
  static constexpr constant float Unit = 0x1p24f;
  static LookupChunk load(device uchar *w0, device uchar *w1, uint2, uint at, uint, uint c,
                          threadgroup const uint2 *signs) {
    const uint low = reinterpret_cast<device ushort *>(w0)[at * 6 + c], s = w0[at * 12 + 8 + c],
               high = reinterpret_cast<device ushort *>(w1)[at], top = high >> (2 * c);
    return {uint2((low << 3 & 0x7F8) | (top << 11 & 0x800), (low >> 5 & 0x7F8) | (top << 10 & 0x800)),
            uint4(lookup_word(signs, s << 3 & 0x78), lookup_word(signs, s >> 1 & 0x78)), lookup_scale(high >> 8)};
  }
};
// IQ3_XXS and IQ2_XXS, whose groups end in a word of sign indices and their scale.
inline LookupChunk lookup_xxs(uint2 word, uint tail, uint c) {
  const uint s = quant_xxs_signs(tail) >> (4 * (c & 1) + (c >> 1));
  return {word, uint4(s << 15, s << 7, s << 13, s << 5) & 0x80008000u, lookup_scale(tail & 0xF)};
}
template <> struct Lookup<FmtIQ3XXS> {
  enum : uint { Words = 256, Ternary = 0, Signs = 0 };
  static constexpr constant float Unit = 0x1p22f;
  static LookupChunk load(device uchar *w0, device uchar *, uint2, uint at, uint, uint c, threadgroup const uint2 *) {
    const uint q = reinterpret_cast<device ushort *>(w0)[at * 6 + c];
    return lookup_xxs(uint2(q << 3 & 0x7F8, q >> 5 & 0x7F8), reinterpret_cast<device uint *>(w0)[at * 3 + 2], c);
  }
};
template <> struct Lookup<FmtIQ2XXS> {
  enum : uint { Words = 512, Ternary = 0, Signs = 0 };
  static constexpr constant float Unit = 0x1p21f;
  static LookupChunk load(device uchar *w0, device uchar *, uint2, uint at, uint, uint c, threadgroup const uint2 *) {
    const uint q = reinterpret_cast<device ushort *>(w0)[at * 4 + (c >> 1)];
    return lookup_xxs(uint2(q << 4 & 0xFF0, q >> 4 & 0xFF0) | 8 * (c & 1),
                      reinterpret_cast<device uint *>(w0)[at * 2 + 1], c);
  }
};
template <> struct Lookup<FmtIQ2XS> {
  enum : uint { Words = 1024, Ternary = 81, Signs = 256 };
  static constexpr constant float Unit = 0x1p21f;
  static LookupChunk load(device uchar *w0, device uchar *w1, uint2, uint at, uint, uint c,
                          threadgroup const uint2 *signs) {
    device const ushort *q = reinterpret_cast<device const ushort *>(w0);
    const uint i = at * 4 + (c >> 1), a = q[i], b = q[i + 2], h = c & 1, scales = w1[at];
    return {uint2(a << 1 & 0x3FE, b << 1 & 0x3FE) | h,
            uint4(lookup_word(signs, (a >> 5 & 0x7F0) | 8 * h), lookup_word(signs, (b >> 5 & 0x7F0) | 8 * h)),
            lookup_scales(scales | scales << 12)};
  }
};
template <> struct Lookup<FmtIQ2S> {
  enum : uint { Words = 2048, Ternary = 81, Signs = 16 };
  static constexpr constant float Unit = 0x1p21f;
  static LookupChunk load(device uchar *w0, device uchar *w1, uint2, uint at, uint, uint c,
                          threadgroup const uint2 *signs) {
    const uint l = c >> 1, h = c & 1, high = reinterpret_cast<device ushort *>(w1)[at], top = high >> (2 * l);
    const uint2 q = reinterpret_cast<device uint2 *>(w0)[at] >> (8 * l);
    const uint s = q.y >> (4 * h);
    return {uint2((q.x << 1 & 0x1FE) | (top << 9 & 0x600), (q.x >> 15 & 0x1FE) | (top << 5 & 0x600)) | h,
            uint4(lookup_word(signs, s << 3 & 0x78), lookup_word(signs, s >> 13 & 0x78)),
            lookup_scales(high >> 8 | high << 4)};
  }
};
template <> struct Lookup<FmtIQ1M> {
  enum : uint { Words = 4096, Ternary = 162, Signs = 0 };
  static constexpr constant float Unit = 0x1p21f;
  static LookupChunk load(device uchar *w0, device uchar *w1, uint2 meta, uint at, uint group, uint c,
                          threadgroup const uint2 *) {
    const uint l = c >> 1, q = reinterpret_cast<device uint *>(w0)[at] >> (8 * l),
               high = uint(reinterpret_cast<device ushort *>(w1)[at]) >> (4 * l),
               scales = (group < 4 ? meta.x : meta.y) >> (16 * (group >> 1 & 1) + 6 * (group & 1));
    return {uint2((q << 1 & 0x1FE) | (high << 9 & 0xE00), (q >> 15 & 0x1FE) | (high << 1 & 0xE00)) | (c & 1),
            uint4(high >> 3 & 1, high >> 11 & 1, 0, 0), lookup_scales((scales & 7) | (scales << 13 & 0x70000))};
  }
};
template <class F> constant constexpr bool kLookupRows = Lookup<F>::Words != 0;
// The table, in uint2s: words of operands or bytes of indices, those indices' operands, then the sign words.
template <class F> constant constexpr uint kLookupOperands = Lookup<F>::Ternary ? Lookup<F>::Words / 8 : 0;
template <class F>
constant constexpr uint kLookupSigns = Lookup<F>::Ternary ? kLookupOperands<F> + Lookup<F>::Ternary : Lookup<F>::Words;
// What a threadgroup holds: the lookups' table, or the staged coefficients of decode.
template <class F>
constant constexpr uint kLookupTable = kLookupRows<F> ? kLookupSigns<F> + uint(Lookup<F>::Signs) : 1;
template <class F> constant constexpr uint kStagedCoefs = kLookupRows<F> ? 1 : kCoefs<F, true>;
// Operands of odd pairs are 16 times their values, as operand_f32's.
inline uint2 lookup_operands(float4 v) { return as_type<uint2>(half4(v * float4(1, 1, 16, 16))); }
// Called by all threads of the threadgroup.
template <class F> inline void lookup_fill(threadgroup uint2 *table, uint tid) {
  typedef Lookup<F> T;
  constexpr uint threads = GGUF_REGISTER_THREADS;
  if constexpr (T::Ternary != 0) {
    constexpr uint4 powers = uint4(1, 3, 9, 27);
    const auto index = [&](uint4 values) { return values.x + 3 * values.y + 9 * values.z + 27 * values.w; };
    for (uint i = tid; i < T::Words / 2; i += threads) {
      uint4 a, b;   // the values of the entry's halves, 0..2
      if constexpr (F::Id == GGUF_FMT_IQ1M) {
        a = uint4(as_type<uchar4>(kIQ1SGrid[i] & 0x0F0F0F0Fu));
        b = uint4(as_type<uchar4>(kIQ1SGrid[i] >> 4 & 0x0F0F0F0Fu));
      } else {
        a = uint4(as_type<uchar4>(F::bytes(2 * i))) / 17;   // of 8, 25 and 43
        b = uint4(as_type<uchar4>(F::bytes(2 * i + 1))) / 17;
      }
      reinterpret_cast<threadgroup ushort *>(table)[i] = ushort(index(a) | index(b) << 8);
    }
    for (uint i = tid; i < T::Ternary; i += threads) {
      const int4 v = int4(i % 81 / powers % 3);
      const int4 operand = F::Id == GGUF_FMT_IQ1M ? 8 * v - 8 + (i < 81 ? 1 : -1) : 8 + 17 * v + v / 2;
      table[kLookupOperands<F> + i] = lookup_operands(float4(operand));
    }
  } else {
    for (uint i = tid; i < T::Words; i += threads)
      table[i] = lookup_operands(float4(as_type<uchar4>(F::bytes(i))));
  }
  for (uint i = tid; i < T::Signs; i += threads)
    table[kLookupSigns<F> + i] = lookup_signs(T::Signs == 16 ? i : quant_signs7(i / 2) >> (4 * (i % 2)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
// The operands of pairs 0..3.
template <class F> inline uint4 lookup_pairs(threadgroup const uint2 *table, LookupChunk q) {
  if constexpr (Lookup<F>::Ternary != 0) {
    threadgroup const uchar *index = reinterpret_cast<threadgroup const uchar *>(table);
    threadgroup const uint2 *operands = table + kLookupOperands<F>;
    if constexpr (F::Id == GGUF_FMT_IQ1M)
      return uint4(operands[index[q.word.x] + 81 * q.signs.x], operands[index[q.word.y] + 81 * q.signs.y]);
    else return uint4(operands[index[q.word.x]], operands[index[q.word.y]]) ^ q.signs;
  } else {
    return uint4(lookup_word(table, q.word.x), lookup_word(table, q.word.y)) ^ q.signs;
  }
}

// One threadgroup of decode, or with Pair of decode_fragment_paired: two fragments of eight columns a simdgroup, the
// pair's first the gate's (g0, g1, gm) and its second the up's (u0, u1, um).
template <class F, uint L, bool Pair, class Out>
__attribute__((always_inline)) inline void
lookup_rows(device const float *values, device uchar *g0, device uchar *g1, device uchar *gm, device uchar *u0,
            device uchar *u1, device uchar *um, device Out *out, device coherent(device) float *partials,
            device atomic_uint *counters, device const bfloat *aux, const GgufDecodeParams p, uint epilogue, uint2 tg,
            uint tid, uint sg, uint lane, threadgroup const uint2 *words, threadgroup uint *arrival) {
  constexpr uint Columns = Pair ? 1 : 2, N = 2, Step = 2, Row = QUANT_TILE_ROWS;
  device const vec<float, 8> *table = reinterpret_cast<device const vec<float, 8> *>(values);
  const auto l = sgmatrix::lane_map(lane);
  const uint base = (tg.x * 4 + sg) * 8 * Columns, c = l.fn / 2, K = p.input_size;
  const uint units = K / 256, splits = p.splits, stride = p.out_stride;
  const uint first = tg.y * units / splits, last = (tg.y + 1) * units / splits;
  uint groupAt[N], metaAt[N];
  repeat<N>([&](uint t) {
    const uint column = base + l.fm + 8 * (Pair ? 0 : t), tile = column / Row * units;
    groupAt[t] = tile * 8 * Row + column % Row;
    metaAt[t] = tile * Row + column % Row;
  });
  float2 acc[L][N] = {};
  for (uint unit = first; unit < last; ++unit) {
    float d[N];
    uint2 meta[N] = {};
    repeat<N>([&](uint t) {
      device uchar *at = (Pair && t ? um : gm) + (metaAt[t] + unit * Row) * F::MetaBytes;
      if constexpr (F::Id == GGUF_FMT_IQ1M) {
        // The half lies in the top nibbles of the unit's four words of scales.
        const uint2 m = meta[t] = *reinterpret_cast<device const uint2 *>(at);
        const uint low = (m.x >> 12 & 0xF) | (m.x >> 24 & 0xF0), high = (m.y >> 4 & 0xF00) | (m.y >> 16 & 0xF000);
        d[t] = as_type<half>(ushort(low | high));
      } else {
        d[t] = *reinterpret_cast<device const half *>(at);
      }
      d[t] *= Lookup<F>::Unit;
    });
#pragma clang loop unroll(disable)
    for (uint from = 0; from < 8; from += Step) {
      repeat<Step>([&](uint j) __attribute__((always_inline)) {
        const uint group = unit * 8 + from + j;
        uint4 a[N];
        float2 s[N];
        repeat<N>([&](uint t) __attribute__((always_inline)) {
          const LookupChunk q = Lookup<F>::load(Pair && t ? u0 : g0, Pair && t ? u1 : g1, meta[t],
                                                groupAt[t] + group * Row, from + j, c, words + kLookupSigns<F>);
          a[t] = lookup_pairs<F>(words, q);
          s[t] = d[t] * q.scales;
        });
        repeat<L>([&](uint r) __attribute__((always_inline)) {
          const vec<float, 8> x = table[r * K + (group * 8 + l.fm) * 4 + c];
          float2 dot[N] = {};
          repeat<4>([&](uint f) __attribute__((always_inline)) {
            if (F::Group == 16 && f == 2)
              repeat<N>([&](uint t) { acc[r][t] = fma(dot[t], s[t].x, acc[r][t]); dot[t] = 0; });
            const float2 b = reinterpret_cast<thread const float2 *>(&x)[f];
            repeat<N>([&](uint t) { sgmatrix::mma_mixed(dot[t], as_type<half2>(a[t][f]), b); });
          });
          repeat<N>([&](uint t) { acc[r][t] = fma(dot[t], s[t].y, acc[r][t]); });
        });
      });
    }
  }
  const uint column0 = p.out_offset + tg.x * 32 * Columns;
  const auto store = [&](uint row, uint column, float v, float up) {
    const ulong at = ulong(row) * stride + column0 + column;
    if constexpr (Pair) out[at] = Out(float(bfloat(up)) * splash_silu(float(bfloat(v))));
    else gguf_decode_store(reinterpret_cast<device bfloat *>(out), v, aux, at, epilogue);
  };
  if (splits == 1) {
    repeat<L>([&](uint r) {
      repeat<2>([&](uint i) {
        if constexpr (Pair) store(8 * r + l.fn + i, sg * 8 + l.fm, acc[r][0][i], acc[r][1][i]);
        else repeat<N>([&](uint t) { store(8 * r + l.fn + i, sg * 16 + t * 8 + l.fm, acc[r][t][i], 0); });
      });
    });
    return;
  }
  // As decode's and decode_fragment_paired's: [lane][tensor][split][8 rows][columns].
  constexpr uint Tensors = Pair ? 2 : 1;
  const auto partial = [&](uint s, uint row, uint column, uint tensor) {
    return partials + (((ulong(row / 8) * Tensors + tensor) * splits + s) * 8 + row % 8) * stride + column0 + column;
  };
  repeat<L>([&](uint r) {
    repeat<N>([&](uint t) {
      const uint column = sg * 8 * Columns + l.fm + (Pair ? 0 : t * 8);
      repeat<2>([&](uint i) { *partial(tg.y, 8 * r + l.fn + i, column, Pair ? t : 0) = acc[r][t][i]; });
    });
  });
  device atomic_uint *counter = counters + column0 / (32 * Columns);
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  if constexpr (Pair) split_add<32, 8 * L, GGUF_REGISTER_THREADS, 2>(splits, 8 * L, tid, partial, store);
  else
    split_add<64, 8 * L, GGUF_REGISTER_THREADS>(splits, 8 * L, tid, partial,
                                                [&](uint row, uint column, float v) { store(row, column, v, 0); });
  split_release(counter, tid);
}
} // namespace gguf_sg

// Apple7/8's F32 instances (gguf_decode_sgf_*) of each format in F32Format's view, with each epilogue as above, and
// their one-pass gate/up (_gu): grid {columns / 32, splits}, each simdgroup's fragment nf=0 is 8 gate columns, nf=1
// the same 8 up columns.
#define GGUF_SGF_KERNEL(Name, F, L, EP, Out)                                                                    \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],             \
                   device uchar *w0 [[buffer(2)]], device uchar *w1 [[buffer(3)]],                              \
                   device uchar *meta [[buffer(4)]], device Out *out [[buffer(5)]],                             \
                   device coherent(device) float *partials [[buffer(6)]],                                       \
                   device atomic_uint *counters [[buffer(7)]], device const bfloat *aux [[buffer(8)]],          \
                   constant GgufDecodeParams &p [[buffer(9)]], uint2 tg [[threadgroup_position_in_grid]],       \
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],        \
                   uint lane [[thread_index_in_simdgroup]]) {                                                   \
    threadgroup gguf_sg::LutPair<F, true> lut[gguf_sg::kLutEntries<F>];                                         \
    threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kStagedCoefs<F>];                                               \
    threadgroup uint2 words[gguf_sg::kLookupTable<F>];                                                          \
    threadgroup uint arrival;                                                                                   \
    if constexpr (gguf_sg::kLookupRows<F>) {                                                                    \
      gguf_sg::lookup_fill<F>(words, tid);                                                                      \
      gguf_sg::lookup_rows<F, L, false>(table, w0, w1, meta, w0, w1, meta, out, partials, counters, aux, p, EP, \
                                        tg, tid, sg, lane, words, &arrival);                                    \
    } else {                                                                                                    \
      quant_pair_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                     \
      gguf_sg::decode<F, L, true, is_same_v<Out, float>>(table, sums, w0, w1, meta,                             \
                                                         reinterpret_cast<device bfloat *>(out), partials,      \
                                                         counters, aux, p, EP, tg, tid, sg, lane, lut, coefs,   \
                                                         &arrival);                                             \
    }                                                                                                           \
  }
#define GGUF_SGF_GATE_UP_KERNEL(Name, F, L)                                                                     \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],             \
                   device uchar *g0 [[buffer(2)]], device uchar *g1 [[buffer(3)]], device uchar *gm [[buffer(4)]], \
                   device uchar *u0 [[buffer(5)]], device uchar *u1 [[buffer(6)]], device uchar *um [[buffer(7)]], \
                   device bfloat *out [[buffer(8)]], device coherent(device) float *partials [[buffer(9)]],     \
                   device atomic_uint *counters [[buffer(10)]], constant GgufDecodeParams &p [[buffer(11)]],    \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],         \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {       \
    threadgroup gguf_sg::LutPair<F, true> lut[gguf_sg::kLutEntries<F>];                                         \
    threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kStagedCoefs<F>];                                               \
    threadgroup uint2 words[gguf_sg::kLookupTable<F>];                                                          \
    threadgroup uint arrival;                                                                                   \
    if constexpr (gguf_sg::kLookupRows<F>) {                                                                    \
      gguf_sg::lookup_fill<F>(words, tid);                                                                      \
      gguf_sg::lookup_rows<F, L, true>(table, g0, g1, gm, u0, u1, um, out, partials, counters, nullptr, p,      \
                                       GGUF_DECODE_PLAIN, tg, tid, sg, lane, words, &arrival);                  \
    } else {                                                                                                    \
      quant_pair_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                     \
      gguf_sg::decode_fragment_paired<F, L, true, bfloat>(table, sums, g0, g1, gm, u0, u1, um, out, partials,   \
                                                          counters, p, tg, tid, sg, lane, lut, coefs,           \
                                                          &arrival);                                            \
    }                                                                                                           \
  }
#define GGUF_SGF_EPILOGUES(F, f, L)                                                                             \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_a, F, L, GGUF_DECODE_PLAIN, bfloat)                              \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_a_f32, F, L, GGUF_DECODE_FLOAT32, float)                         \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_r, F, L, GGUF_DECODE_RESIDUAL, bfloat)                           \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_g, F, L, GGUF_DECODE_UP_WITH_GATE, bfloat)                       \
  GGUF_SGF_KERNEL(gguf_decode_sgf_##f##_l##L##_c, F, L, GGUF_DECODE_CLAMPED_SQUARE, bfloat)
#define GGUF_SGF_LANES(F, f)                                                                                    \
  GGUF_SGF_EPILOGUES(F, f, 1) GGUF_SGF_EPILOGUES(F, f, 2) GGUF_SGF_EPILOGUES(F, f, 3) GGUF_SGF_EPILOGUES(F, f, 4) \
  GGUF_SGF_GATE_UP_KERNEL(gguf_decode_sgf_##f##_l1_gu, F, 1) GGUF_SGF_GATE_UP_KERNEL(gguf_decode_sgf_##f##_l2_gu, F, 2) \
  GGUF_SGF_GATE_UP_KERNEL(gguf_decode_sgf_##f##_l3_gu, F, 3) GGUF_SGF_GATE_UP_KERNEL(gguf_decode_sgf_##f##_l4_gu, F, 4)
#define GGUF_SGF_FORMAT(F, f) GGUF_SGF_LANES(gguf_sg::F32Format<F>::type, f)
QUANT_REGISTER_FORMATS(GGUF_SGF_FORMAT)
#undef GGUF_SGF_FORMAT
#undef GGUF_SGF_LANES
#undef GGUF_SGF_EPILOGUES
#undef GGUF_SGF_GATE_UP_KERNEL
#undef GGUF_SGF_KERNEL

// Apple7/8's fused projections whose segments share one format (the 27B's qkv|z|ab and q|k|v in MLX 4-bit): one
// dispatch of that format's F32 decode, the threadgroup's tile picking its segment as above. As dispatches of their
// own the small segments are latency-bound: on a 32-core M1 Max the three of the 27B's 12288 x 5120 projection took
// 285 us at one lane, one tensor of those columns 176. The format is the kernel's, so it holds one decode, where the
// run-time-format kernel's F32 instance held every format's (the top of this file).
#define GGUF_SGF_FUSED_KERNEL(Name, F, L)                                                                         \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],               \
                   GGUF_SEGMENT(2, w0a, w1a, ma), GGUF_SEGMENT(5, w0b, w1b, mb),                                  \
                   GGUF_SEGMENT(8, w0c, w1c, mc), device bfloat *out [[buffer(11)]],                              \
                   device coherent(device) float *partials [[buffer(12)]],                                        \
                   device atomic_uint *counters [[buffer(13)]], constant GgufDecodeFusedParams &p [[buffer(14)]], \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],           \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {         \
    threadgroup gguf_sg::LutPair<F, true> lut[gguf_sg::kLutEntries<F>];                                           \
    threadgroup gguf_sg::Coef<F> coefs[gguf_sg::kStagedCoefs<F>];                                                 \
    threadgroup uint2 words[gguf_sg::kLookupTable<F>];                                                            \
    threadgroup uint arrival;                                                                                     \
    const uint t0 = p.cols[0] / GGUF_TILE_COLUMNS, t1 = t0 + p.cols[1] / GGUF_TILE_COLUMNS;                       \
    const uint s = tg.x < t0 ? 0 : tg.x < t1 ? 1 : 2;                                                             \
    device uchar *w0 = s == 0 ? w0a : s == 1 ? w0b : w0c;                                                         \
    device uchar *w1 = s == 0 ? w1a : s == 1 ? w1b : w1c;                                                         \
    device uchar *meta = s == 0 ? ma : s == 1 ? mb : mc;                                                          \
    const GgufDecodeParams q{p.input_size, p.splits, p.out_stride, p.offset[s]};                                  \
    const uint2 local(tg.x - (s == 0 ? 0 : s == 1 ? t0 : t1), tg.y);                                              \
    if constexpr (gguf_sg::kLookupRows<F>) {                                                                      \
      gguf_sg::lookup_fill<F>(words, tid);                                                                        \
      gguf_sg::lookup_rows<F, L, false>(table, w0, w1, meta, w0, w1, meta, out, partials, counters, nullptr, q,   \
                                        GGUF_DECODE_PLAIN, local, tid, sg, lane, words, &arrival);                \
    } else {                                                                                                      \
      quant_pair_table<F>(lut, tid, GGUF_REGISTER_THREADS);                                                       \
      gguf_sg::decode<F, L, true>(table, sums, w0, w1, meta, out, partials, counters, nullptr, q,                 \
                                  GGUF_DECODE_PLAIN, local, tid, sg, lane, lut, coefs, &arrival);                 \
    }                                                                                                             \
  }
#define GGUF_SGF_FUSED(F, f)                                                                                      \
  GGUF_SGF_FUSED_KERNEL(gguf_decode_sgf_##f##_l1_fused, gguf_sg::F32Format<F>::type, 1)                           \
  GGUF_SGF_FUSED_KERNEL(gguf_decode_sgf_##f##_l2_fused, gguf_sg::F32Format<F>::type, 2)                           \
  GGUF_SGF_FUSED_KERNEL(gguf_decode_sgf_##f##_l3_fused, gguf_sg::F32Format<F>::type, 3)                           \
  GGUF_SGF_FUSED_KERNEL(gguf_decode_sgf_##f##_l4_fused, gguf_sg::F32Format<F>::type, 4)
QUANT_REGISTER_FORMATS(GGUF_SGF_FUSED)
#undef GGUF_SGF_FUSED
#undef GGUF_SGF_FUSED_KERNEL

// Q4_K at up to eight rows on Apple7/8 (LinearConfig::eightRowQ4k): the register tile's MMA and rounding with less
// around it. A header's scale and min codes are read as half subnormals, two to a mask, so they take no integer
// conversion, coefficient staging or its barriers, and the loop unrolls two of a header's eight groups, which keeps
// fewer registers live than all of them.
namespace gguf_sg {
inline half2 code_pair(uint bytes, uint odd) { return as_type<half2>((odd ? bytes >> 8 : bytes) & 0x003f003fu); }

// N fragments of eight columns; a gate/up pair's even ones are the gate's (w[0], meta[0]) and its odd ones the up's.
template <bool Pair, class Out>
__attribute__((always_inline)) inline void
eight_rows(device const float *values, device const float *sums, device uchar *w0, device uchar *m0, device uchar *w1,
           device uchar *m1, device Out *out, device coherent(device) float *partials, device atomic_uint *counters,
           const GgufDecodeParams p, uint2 tg, uint tid, uint sg, uint lane, threadgroup uint *arrival) {
  constexpr uint Columns = Pair ? 1 : 2, Step = 2, N = 2, Row = QUANT_TILE_ROWS;
  device const vec<float, 8> *table = reinterpret_cast<device const vec<float, 8> *>(values);
  device const float2 *s32 = reinterpret_cast<device const float2 *>(sums + table16_sums32_offset(p.input_size));
  const auto l = sgmatrix::lane_map(lane);
  const uint base = (tg.x * 4 + sg) * 8 * Columns, c = l.fn / 2;
  const uint units = p.input_size / 256, splits = p.splits, stride = p.out_stride;
  const uint first = tg.y * units / splits, last = (tg.y + 1) * units / splits;
  const auto column = [&](uint t) { return base + l.fm + 8 * (Pair ? t / 2 : t); };
  uint codeAt[N], metaAt[N];
  repeat<N>([&](uint t) {
    const uint col = column(t), tile = col / Row * units;
    codeAt[t] = (tile * 8 * Row + col % Row) * 4 + c;
    metaAt[t] = tile * Row + col % Row;
  });
  float2 acc[N] = {};
  for (uint block = first; block < last; ++block) {
    float2 dm[N];
    uint scale[N][2], low[N][2];
    repeat<N>([&](uint t) {
      const uint4 h = reinterpret_cast<device const uint4 *>(Pair && t % 2 ? m1 : m0)[metaAt[t] + block * Row];
      dm[t] = float2(as_type<half2>(h.x)) * float2(0x1p48f, -0x1p24f);
      scale[t][0] = h.y;
      scale[t][1] = ((h.y >> 2) & 0x30303030u) | (h.w & 0x0f0f0f0fu);
      low[t][0] = h.z;
      low[t][1] = ((h.z >> 2) & 0x30303030u) | ((h.w >> 4) & 0x0f0f0f0fu);
    });
#pragma clang loop unroll(disable)
    for (uint from = 0; from < 8; from += Step) {
      repeat<Step>([&](uint j) __attribute__((always_inline)) {
        const uint group = block * 8 + from + j;
        const vec<float, 8> x = table[(group * 8 + l.fm) * 4 + c];
        uint w[N];
        repeat<N>([&](uint t) {
          w[t] = reinterpret_cast<device const uint *>(Pair && t % 2 ? w1 : w0)[codeAt[t] + group * Row * 4];
        });
        float2 dot[N] = {};
        repeat<4>([&](uint f) __attribute__((always_inline)) {
          const float2 b = reinterpret_cast<thread const float2 *>(&x)[f];
          repeat<N>([&](uint t) { sgmatrix::mma_mixed(dot[t], nibble_subnormal(w[t], f), b); });
        });
        const float2 sum = s32[group * 4 + c];
        repeat<N>([&](uint t) {
          acc[t] = fma(dot[t], dm[t].x * float(code_pair(scale[t][0], j & 1)[j / 2]), acc[t]);
          acc[t] = fma(sum, dm[t].y * float(code_pair(low[t][0], j & 1)[j / 2]), acc[t]);
        });
      });
      const bool high = from + Step == 4;
      repeat<N>([&](uint t) {
        scale[t][0] = high ? scale[t][1] : scale[t][0] >> 16;
        low[t][0] = high ? low[t][1] : low[t][0] >> 16;
      });
    }
  }
  const uint column0 = p.out_offset + tg.x * 32 * Columns;
  const auto store = [&](uint row, uint column, float v, float up) {
    device Out *o = out + ulong(row) * stride + column0 + column;
    if constexpr (Pair) *o = Out(float(bfloat(up)) * splash_silu(float(bfloat(v))));
    else *o = Out(v);
  };
  // Partials [tensor][split][8 rows][columns], as the register tile's of one lane.
  const auto partial = [&](uint s, uint row, uint column, uint tensor) {
    return partials + ((tensor * splits + s) * 8 + row) * stride + column0 + column;
  };
  if (splits == 1) {
    repeat<2>([&](uint i) {
      if constexpr (Pair) store(l.fn + i, sg * 8 + l.fm, acc[0][i], acc[1][i]);
      else repeat<N>([&](uint t) { store(l.fn + i, sg * 16 + t * 8 + l.fm, acc[t][i], 0.0f); });
    });
    return;
  }
  repeat<N>([&](uint t) {
    repeat<2>([&](uint i) {
      *partial(tg.y, l.fn + i, sg * 8 * Columns + l.fm + (Pair ? 0 : t * 8), Pair ? t : 0) = acc[t][i];
    });
  });
  device atomic_uint *counter = counters + column0 / (32 * Columns);
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  if constexpr (Pair) split_add<32, 8, GGUF_REGISTER_THREADS, 2>(splits, 8, tid, partial, store);
  else
    split_add<32 * Columns, 8, GGUF_REGISTER_THREADS>(
        splits, 8, tid, partial, [&](uint row, uint column, float v) { store(row, column, v, 0.0f); });
  split_release(counter, tid);
}
} // namespace gguf_sg

#define GGUF_SGF_EIGHT_ROWS(Name, Out)                                                                         \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],                   \
                   device uchar *w0 [[buffer(2)]], device uchar *meta [[buffer(4)]], device Out *out [[buffer(5)]], \
                   device coherent(device) float *partials [[buffer(6)]],                                         \
                   device atomic_uint *counters [[buffer(7)]], constant GgufDecodeParams &p [[buffer(9)]],         \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],           \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {         \
    threadgroup uint arrival;                                                                                     \
    gguf_sg::eight_rows<false>(table, sums, w0, meta, w0, meta, out, partials, counters, p, tg, tid, sg, lane,      \
                               &arrival);                                                                         \
  }
// The fused projections, as gguf_decode_sgf_*_fused: Q4_K has one weight plane.
#define GGUF_SGF_EIGHT_ROWS_FUSED(Name)                                                                        \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],                   \
                   device uchar *w0a [[buffer(2)]], device uchar *ma [[buffer(4)]], device uchar *w0b [[buffer(5)]], \
                   device uchar *mb [[buffer(7)]], device uchar *w0c [[buffer(8)]], device uchar *mc [[buffer(10)]], \
                   device bfloat *out [[buffer(11)]], device coherent(device) float *partials [[buffer(12)]],     \
                   device atomic_uint *counters [[buffer(13)]], constant GgufDecodeFusedParams &p [[buffer(14)]],  \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],           \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {         \
    threadgroup uint arrival;                                                                                     \
    const uint t0 = p.cols[0] / GGUF_TILE_COLUMNS, t1 = t0 + p.cols[1] / GGUF_TILE_COLUMNS;                       \
    const uint s = tg.x < t0 ? 0 : tg.x < t1 ? 1 : 2;                                                             \
    device uchar *w0 = s == 0 ? w0a : s == 1 ? w0b : w0c;                                                         \
    device uchar *meta = s == 0 ? ma : s == 1 ? mb : mc;                                                          \
    const GgufDecodeParams q{p.input_size, p.splits, p.out_stride, p.offset[s]};                               \
    gguf_sg::eight_rows<false>(table, sums, w0, meta, w0, meta, out, partials, counters, q,                       \
                               uint2(tg.x - (s == 0 ? 0 : s == 1 ? t0 : t1), tg.y), tid, sg, lane, &arrival);     \
  }
// Grid {columns / 32, splits}.
#define GGUF_SGF_EIGHT_ROWS_GATE_UP(Name)                                                                      \
  kernel void Name(device const float *table [[buffer(0)]], device const float *sums [[buffer(1)]],                   \
                   device uchar *g0 [[buffer(2)]], device uchar *gm [[buffer(4)]], device uchar *u0 [[buffer(5)]], \
                   device uchar *um [[buffer(7)]], device bfloat *out [[buffer(8)]],                              \
                   device coherent(device) float *partials [[buffer(9)]],                                         \
                   device atomic_uint *counters [[buffer(10)]], constant GgufDecodeParams &p [[buffer(11)]],       \
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],           \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {         \
    threadgroup uint arrival;                                                                                     \
    gguf_sg::eight_rows<true>(table, sums, g0, gm, u0, um, out, partials, counters, p, tg, tid, sg, lane, &arrival); \
  }
GGUF_SGF_EIGHT_ROWS(gguf_decode_sgf_q4k_r8_a, bfloat)
GGUF_SGF_EIGHT_ROWS(gguf_decode_sgf_q4k_r8_a_f32, float)
GGUF_SGF_EIGHT_ROWS_FUSED(gguf_decode_sgf_q4k_r8_fused)
GGUF_SGF_EIGHT_ROWS_GATE_UP(gguf_decode_sgf_q4k_r8_gu)
#undef GGUF_SGF_EIGHT_ROWS_GATE_UP
#undef GGUF_SGF_EIGHT_ROWS_FUSED
#undef GGUF_SGF_EIGHT_ROWS
