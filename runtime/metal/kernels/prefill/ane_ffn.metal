#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/hadamard.h"
#include "metal/kernels/common/quant_formats.h"

// The GPU side of a dense FFN split with the ANE (ops/AneFfn.cpp). The ANE
// multiplies int8 weights and activations after a block-diagonal Hadamard
// rotation v -> diag(sign) H v / sqrt(n) of blocks of n = K * 128 values
// (ANE_FFN_ROTATION_UNIT): orthogonal, it keeps the dot products of rows it
// rotates alike, and spreads their outliers before the per-token and per-row
// int8 scales. Weights are rotated here from each chunk's layer: an image
// tensor in any format of metal/abi/QuantFormat.h.

// One block of K * 128 values held four values per lane in each 128 (value
// k * 128 + lane * 4 + e): two butterfly stages in registers and five across
// the simdgroup within each 128, then log2(K) in registers across them.
template <uint K>
inline void ane_ffn_rotate_block(thread float (&value)[K][4], uint lane, device const float *sign) {
  for (uint k = 0; k < K; ++k) {
    thread float (&v)[4] = value[k];
    const float4 block = hadamard32(hadamard4(float4(v[0], v[1], v[2], v[3])), lane);
    for (uint e = 0; e < 4; ++e) v[e] = block[e];
  }
  for (uint half_span = 1; half_span < K; half_span <<= 1)
    for (uint k = 0; k < K; ++k)
      if (!(k & half_span))
        for (uint e = 0; e < 4; ++e) {
          const float a = value[k][e], b = value[k + half_span][e];
          value[k][e] = a + b;
          value[k + half_span][e] = a - b;
        }
  const float norm = rsqrt(float(K * ANE_FFN_ROTATION_UNIT));
  for (uint k = 0; k < K; ++k)
    for (uint e = 0; e < 4; ++e) value[k][e] *= sign[k * ANE_FFN_ROTATION_UNIT + lane * 4 + e] * norm;
}

// One threadgroup of ANE_FFN_ROTATE_THREADS per token, each simdgroup
// rotating at most ANE_FFN_ROTATE_BLOCKS of its input blocks: the rotated row
// scaled to +-ANE_FFN_INT8_PEAK, and the scale back times the ANE's
// ANE_FFN_INT8_UNIT.
static_assert(ANE_FFN_INPUT_BLOCK == ANE_FFN_ROTATION_UNIT, "ane_ffn_rotate rotates an input block per unit");
kernel void ane_ffn_rotate(device const bfloat *input [[buffer(0)]],
                           device const float *sign [[buffer(1)]],
                           device half *rotated [[buffer(2)]],
                           device half *token_scale [[buffer(3)]],
                           constant AneFfnRotateParams &params [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint simd_group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float peaks[32];
  const uint blocks = params.hidden / ANE_FFN_INPUT_BLOCK / simd_groups;
  float value[ANE_FFN_ROTATE_BLOCKS][1][4];
  float peak = 0.0f;
  for (uint block = 0; block < blocks; ++block) {
    const uint origin = row * params.hidden + (simd_group * blocks + block) * ANE_FFN_INPUT_BLOCK + lane * 4;
    for (uint e = 0; e < 4; ++e) value[block][0][e] = float(input[origin + e]);
    ane_ffn_rotate_block<1>(value[block], lane, sign);
    for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[block][0][e]));
  }
  peak = simd_max(peak);
  if (lane == 0) peaks[simd_group] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = 0.0f;
  for (uint group = 0; group < simd_groups; ++group) peak = max(peak, peaks[group]);
  const float scale = max(peak, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK, inverse = 1.0f / scale;
  for (uint block = 0; block < blocks; ++block) {
    const uint origin = row * params.hidden + (simd_group * blocks + block) * ANE_FFN_INPUT_BLOCK + lane * 4;
    for (uint e = 0; e < 4; ++e) rotated[origin + e] = half(value[block][0][e] * inverse);
  }
  if (simd_group == 0 && lane == 0) token_scale[row] = half(scale * ANE_FFN_INT8_UNIT);
}

// ANE_FFN_TILE x ANE_FFN_TILE tiles of rows x channels, ANE_FFN_TILE x
// ANE_FFN_TILE_ROWS threads.
kernel void ane_ffn_pack(device const half *rotated [[buffer(0)]],
                         device char *packed [[buffer(1)]],
                         constant AneFfnPackParams &params [[buffer(2)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup half staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS)
    staged[j][position.x] = rotated[(row + j) * params.hidden + params.channel + channel + position.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS)
    packed[(channel + j) * params.stride + row + position.x] =
        char(clamp(rint(float(staged[position.x][j])), -ANE_FFN_INT8_PEAK, ANE_FFN_INT8_PEAK));
}

// The four values of `row` at inputs [input, input + 4) of a GGUF image
// tensor of format F with `groups` groups of 32 inputs per row: pairs 2h and
// 2h + 1 of chunk c of their group, h = input bit 4 and c = input bits 2, 3
// (metal/abi/QuantFormat.h), as kernels/common/gguf_staged.h decodes them.
// Only that chunk is read (and chunk 0, which holds the scale of a format
// whose scale is in every chunk), as the register tile reads a group.
template <class F>
inline void ane_ffn_gguf_values(thread float (&value)[4], device uchar *plane0, device uchar *plane1,
                                device uchar *meta, uint groups, uint row, uint input) {
  const uint group = input >> 5, h = (input >> 4) & 1;
  const ushort c = (input >> 2) & 3;
  const ulong unit = quant_tile_index(row, group, groups);
  device uchar *p0 = plane0 + unit * F::P0, *p1 = plane1 + unit * F::P1;
  const typename F::Meta header =
      F::loadMeta(meta + quant_tile_index(row, group / F::MetaGroups, groups / F::MetaGroups) * F::MetaBytes);
  const typename F::Chunk q = F::loadChunk(p0, p1, c);
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(header, F::loadChunk(p0, p1, 0));
  else k = F::coef(header, ushort(group % F::MetaGroups));
  const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
  float4 v;
  if constexpr (F::Kind == QuantLinear) {
    const uint4 pairs = F::codes(q);
    const uint a = h ? pairs.z : pairs.x, b = h ? pairs.w : pairs.y;
    const float4 code = float4(a & 0xFFFFu, a >> 16, b & 0xFFFFu, b >> 16) - float(F::Zero);
    v = F::Zero ? code * s : fma(code, float4(s), float4(m));
  } else if constexpr (F::Kind == QuantCodebook) {
    const uchar4 bytes = as_type<uchar4>(F::indices(q));
    const uint a = h ? bytes.z : bytes.x, b = h ? bytes.w : bytes.y;
    v = float4(F::value(a & 15), F::value(a >> 4), F::value(b & 15), F::value(b >> 4)) * s;
  } else if constexpr (F::Kind == QuantInt8) {
    const uint2 codes = F::values(q);
    v = float4(as_type<char4>(h ? codes.y : codes.x)) * s;
  } else if constexpr (F::Kind == QuantFloat8) {
    const uint2 codes = F::values(q);
    v = float4(quant_e4m3_word(h ? codes.y : codes.x)) * s;
  } else if constexpr (F::Kind == QuantFloat16) {
    typedef vec<typename F::Value, 2> V2;
    const uint4 values = F::values(q);
    v = float4(float2(as_type<V2>(h ? values.z : values.x)), float2(as_type<V2>(h ? values.w : values.y))) * s;
  } else {
    const uint2 grid = F::grid(q);
    const uint signs = F::signs(q) >> (4 * h);
    v = float4(as_type<uchar4>(h ? grid.y : grid.x)) * s;
    v = select(v, -v, bool4(signs & 1, signs & 2, signs & 4, signs & 8));
  }
  for (uint e = 0; e < 4; ++e) value[e] = v[e];
}

// One simdgroup per weight row, ANE_FFN_WEIGHT_ROWS rows x one rotation block
// of K * 128 inputs per threadgroup: the int8 rows under their shared scale,
// which the first block also copies into the ANE's scale surface.
//
// The ANE's channels lie in its surfaces in descending units of
// ANE_FFN_INTERMEDIATE_BLOCK, the last first, so that each share of them
// (ops::AneFfn::Shares) is their leading rows: gate's and up's output rows
// (the _inputs kernels, over the hidden inputs) and down's inputs (the
// _intermediate kernels, whose rotation block is that unit). `index` is the
// place in the surface of the `span` channels from params.row or
// params.input, and this its channel's offset.
inline uint ane_ffn_descending(uint index, uint span) {
  return span - (index / ANE_FFN_INTERMEDIATE_BLOCK + 1) * ANE_FFN_INTERMEDIATE_BLOCK +
         index % ANE_FFN_INTERMEDIATE_BLOCK;
}
template <uint K>
constexpr bool ane_ffn_rows_descend() {
  return K * ANE_FFN_ROTATION_UNIT == ANE_FFN_INPUT_BLOCK;
}

template <uint K, class F>
inline void ane_ffn_weight_rows(device uchar *a, device uchar *b, device uchar *c, device const half *row_scale,
                                device char *output, device half *scale, device const float *sign,
                                constant AneFfnWeightParams &params, uint2 tile, uint simd_group, uint lane) {
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + simd_group, block = tile.y * K * ANE_FFN_ROTATION_UNIT;
  const uint source = params.row + (ane_ffn_rows_descend<K>() ? ane_ffn_descending(row, params.rows) : row),
             inputs = params.input + (ane_ffn_rows_descend<K>() ? block : ane_ffn_descending(block, params.width));
  float value[K][4];
  for (uint k = 0; k < K; ++k)
    ane_ffn_gguf_values<F>(value[k], a, b, c, params.groups, source, inputs + k * ANE_FFN_ROTATION_UNIT + lane * 4);
  ane_ffn_rotate_block<K>(value, lane, sign);
  const float inverse = ANE_FFN_INT8_UNIT / float(row_scale[row]);
  for (uint k = 0; k < K; ++k)
    *(device char4 *)(output + ulong(row) * params.stride + block + k * ANE_FFN_ROTATION_UNIT + lane * 4) =
        char4(clamp(rint(float4(value[k][0], value[k][1], value[k][2], value[k][3]) * inverse), -ANE_FFN_INT8_PEAK,
                    ANE_FFN_INT8_PEAK));
  if (tile.y == 0 && lane == 0) scale[row * params.scale_stride] = row_scale[row];
}

// Each row's largest weight over inputs [input, input + width) rotated in
// blocks of K * 128, as the shared scale, times the ANE's ANE_FFN_INT8_UNIT, of
// ane_ffn_weights and the ANE.
template <uint K, class F>
inline void ane_ffn_row_scales(device uchar *a, device uchar *b, device uchar *c, device half *row_scale,
                               device const float *sign, constant AneFfnWeightParams &params, uint tile,
                               uint simd_group, uint lane) {
  const uint row = tile * ANE_FFN_WEIGHT_ROWS + simd_group;
  const uint source = params.row + (ane_ffn_rows_descend<K>() ? ane_ffn_descending(row, params.rows) : row);
  float peak = 0.0f;
  for (uint block = 0; block < params.width; block += K * ANE_FFN_ROTATION_UNIT) {
    float value[K][4];
    for (uint k = 0; k < K; ++k)
      ane_ffn_gguf_values<F>(value[k], a, b, c, params.groups, source,
                             params.input + block + k * ANE_FFN_ROTATION_UNIT + lane * 4);
    ane_ffn_rotate_block<K>(value, lane, sign);
    for (uint k = 0; k < K; ++k)
      for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[k][e]));
  }
  peak = simd_max(peak);
  if (lane == 0) row_scale[row] = half(max(peak, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT);
}

// A projection's planes a, b, c: an image tensor's plane0, plane1 and meta
// (groups = inputs / 32). Each kernel runs the body of the dispatch's format.
template <uint K>
kernel void ane_ffn_weights_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
    device uchar *c [[buffer(2)]], device const half *row_scale [[buffer(3)]], device char *output [[buffer(4)]],
    device half *scale [[buffer(5)]], device const float *sign [[buffer(6)]],
    constant AneFfnWeightParams &params [[buffer(7)]],
    uint2 tile [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  quant_format_switch(params.format, [&](auto format) {
    ane_ffn_weight_rows<K, decltype(format)>(a, b, c, row_scale, output, scale, sign, params, tile, simd_group, lane);
  });
}
template <uint K>
kernel void ane_ffn_row_scale_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
    device uchar *c [[buffer(2)]], device half *row_scale [[buffer(3)]], device const float *sign [[buffer(4)]],
    constant AneFfnWeightParams &params [[buffer(5)]], uint tile [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  quant_format_switch(params.format, [&](auto format) {
    ane_ffn_row_scales<K, decltype(format)>(a, b, c, row_scale, sign, params, tile, simd_group, lane);
  });
}

using AneFfnWeightsKernel = void(device uchar *, device uchar *, device uchar *, device const half *, device char *,
                                 device half *, device const float *, constant AneFfnWeightParams &, uint2, uint, uint);
using AneFfnRowScaleKernel = void(device uchar *, device uchar *, device uchar *, device half *, device const float *,
                                  constant AneFfnWeightParams &, uint, uint, uint);
// _inputs: gate's and up's rows over the hidden inputs; _intermediate: down's
// rows over the ANE's intermediate channels.
constant constexpr uint kInputUnits = ANE_FFN_INPUT_BLOCK / ANE_FFN_ROTATION_UNIT;
constant constexpr uint kIntermediateUnits = ANE_FFN_INTERMEDIATE_BLOCK / ANE_FFN_ROTATION_UNIT;
template [[host_name("ane_ffn_weights_gguf_inputs")]] kernel AneFfnWeightsKernel ane_ffn_weights_gguf<kInputUnits>;
template [[host_name("ane_ffn_weights_gguf_intermediate")]] kernel AneFfnWeightsKernel
    ane_ffn_weights_gguf<kIntermediateUnits>;
template [[host_name("ane_ffn_row_scale_gguf_inputs")]] kernel AneFfnRowScaleKernel ane_ffn_row_scale_gguf<kInputUnits>;
template [[host_name("ane_ffn_row_scale_gguf_intermediate")]] kernel AneFfnRowScaleKernel
    ane_ffn_row_scale_gguf<kIntermediateUnits>;

// Whether `value` is an infinity or a NaN, by its exponent bits: fast math
// may fold isfinite() to true.
inline bool ane_ffn_not_finite(half value) { return (as_type<ushort>(value) & 0x7c00) == 0x7c00; }

// ANE_FFN_TILE x ANE_FFN_TILE tiles of rows x channels, ANE_FFN_TILE x
// ANE_FFN_TILE_ROWS threads. Each row's partial values take their token's
// intermediate scale (row `hidden` of the partial) and input scale in fp32. A
// partial value or token scale of a row of the chunk that is not finite sets
// `status`, which the host reads once the command completes. Each output
// rounds to bf16 once more than on the GPU alone, after the GPU part's
// residual epilogue: half a bf16 unit, which the split accepts rather than
// fusing the join into that epilogue.
kernel void ane_ffn_join(device bfloat *output [[buffer(0)]],
                         device const half *partial [[buffer(1)]],
                         device const half *token_scale [[buffer(2)]],
                         device atomic_uint *status [[buffer(3)]],
                         constant AneFfnJoinParams &params [[buffer(4)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[ANE_FFN_TILE];
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE, token = row + position.x;
  const bool chunk = token < params.rows;
  bool finite = true;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const half value = partial[(channel + j) * params.stride + token];
    finite &= !(chunk && ane_ffn_not_finite(value));
    staged[j][position.x] = float(value);
  }
  if (position.y == 0) {
    const half intermediate = partial[params.hidden * params.stride + token], input = token_scale[token];
    finite &= !(chunk && (ane_ffn_not_finite(intermediate) || ane_ffn_not_finite(input)));
    scale[position.x] = float(intermediate) * float(input);
  }
  if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    if (row + j >= params.rows) continue;
    const uint index = (row + j) * params.hidden + channel + position.x;
    output[index] = bfloat(float(output[index]) + staged[position.x][j] * scale[j]);
  }
}

// Per-token fp32 input scale for the 16-bit ANE mixer offload
// (ops/AneNemoMixer.cpp): one threadgroup of 256 threads per row up to func_rows,
// normalizing each token by max(abs(x), ANE_MIXER_SCALE_FLOOR) so fp16 inputs
// stay in [-1, 1] without underflow or overflow.
kernel void ane_mixer_row_scale(device const bfloat *input [[buffer(0)]],
                                device float *sx_f32 [[buffer(1)]],
                                constant AneMixerRowScaleParams &params [[buffer(2)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd_groups [[simdgroups_per_threadgroup]]) {
  if (row >= params.rows) {
    if (tid == 0) sx_f32[row] = 1.0f;
    return;
  }
  threadgroup float peaks[32];
  float peak = 0.0f;
  const ulong base = ulong(row) * params.hidden;
  for (uint c = tid; c < params.hidden; c += 256u)
    peak = max(peak, fabs(float(input[base + c])));
  peak = simd_max(peak);
  if (lane == 0) peaks[simd_group] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float row_peak = 0.0f;
    for (uint g = 0; g < simd_groups; ++g) row_peak = max(row_peak, peaks[g]);
    sx_f32[row] = max(row_peak, ANE_MIXER_SCALE_FLOOR);
  }
}

// Tiled 32x32 transpose of bf16 [rows, hidden] divided by sx_f32[row] into
// channel-major fp16 [hidden, stride]; padded rows >= params.rows write 0.
inline void pack_mixer_rows(device const bfloat *input, device const float *sx_f32, device half *packed,
                            constant AneMixerPackParams &params, uint2 tile, uint2 position,
                            threadgroup half (&staged)[ANE_FFN_TILE][ANE_FFN_TILE + 1]) {
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const uint r = row + j;
    staged[j][position.x] =
        r < params.rows ? half(float(input[ulong(r) * params.hidden + channel + position.x]) / sx_f32[r])
                        : half(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS)
    packed[ulong(channel + j) * params.stride + row + position.x] = staged[position.x][j];
}

kernel void ane_mixer_pack_checked(device const bfloat *input [[buffer(0)]],
                           device const float *sx_f32 [[buffer(1)]],
                           device half *packed [[buffer(2)]],
                           device const uint *permit [[buffer(3)]],
                           constant AneMixerPackParams &params [[buffer(4)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup half staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  if (!*permit) return;
  pack_mixer_rows(input, sx_f32, packed, params, tile, position, staged);
}

// One-time startup dequantization of a contiguous or head-interleaved slice of
// a GGUF_FMT_* projection into fp16 [rows, stride] for ops/AneNemoMixer.cpp.
kernel void ane_mixer_dequant(device uchar *a [[buffer(0)]],
                              device uchar *b [[buffer(1)]],
                              device uchar *c [[buffer(2)]],
                              device half *output [[buffer(3)]],
                              constant AneMixerDequantParams &params [[buffer(4)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint simd_group [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + simd_group;
  const uint col = tile.y * 128u + lane * 4u;
  if (row >= params.rows || col >= params.width) return;
  const uint src_row = params.src_offset + (row / params.block_rows) * params.block_stride + (row % params.block_rows);
  float v[4];
  quant_format_switch(params.format, [&](auto format) {
    ane_ffn_gguf_values<decltype(format)>(v, a, b, c, params.groups, src_row, col);
  });
  *(device half4 *)(output + ulong(row) * params.stride + col) = half4(v[0], v[1], v[2], v[3]);
}

// Tiled 32x32 transpose of channel-major fp16 ANE output [channels, src_stride]
// scaled by per-token fp32 sx_f32[row] into row-major bf16 packed mixer buffer
// [rows, dst_stride], supporting contiguous or head-interleaved destinations.
kernel void ane_mixer_unpack(device const half *src [[buffer(0)]],
                             device const float *sx_f32 [[buffer(1)]],
                             device bfloat *dst [[buffer(2)]],
                             device atomic_uint *status [[buffer(3)]],
                             device const uint *permit [[buffer(4)]],
                             constant AneMixerUnpackParams &params [[buffer(5)]],
                             uint2 tile [[threadgroup_position_in_grid]],
                             uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup half staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  const bool valid = *permit != 0;
  const uint row_base = tile.x * ANE_FFN_TILE;
  const uint chan_base = tile.y * ANE_FFN_TILE;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const uint r = row_base + position.x;
    staged[j][position.x] =
        valid && r < params.rows ? src[ulong(chan_base + j) * params.src_stride + r] : half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint dst_col_base =
      params.dst_offset + (chan_base / params.block_cols) * params.block_stride + (chan_base % params.block_cols);
  uint nonfinite = 0u;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const uint r = row_base + j;
    if (r < params.rows) {
      const float v = float(staged[position.x][j]) * sx_f32[r];
      const bfloat output = bfloat(v);
      const bool invalid = (as_type<ushort>(output) & 0x7f80u) == 0x7f80u;
      nonfinite |= uint(invalid);
      dst[ulong(r) * params.dst_stride + dst_col_base + position.x] = invalid ? bfloat(0) : output;
    }
  }
  if (simd_any(nonfinite != 0u) && simd_is_first())
    atomic_store_explicit(status, 1u, memory_order_relaxed);
}
// Per-token fp16 peak scale for NemoChonk FP16 ANE FFN offload (ops/AneNemoFfn.cpp):
// writes identical exact fp16 value to sx_f32 (for ane_mixer_pack_checked) and sx_fp16 (for ANE).
kernel void ane_nemo_row_scale(device const bfloat *input [[buffer(0)]],
                               device float *sx_f32 [[buffer(1)]],
                               device half *sx_fp16 [[buffer(2)]],
                               device const uint *permit [[buffer(3)]],
                               constant AneMixerRowScaleParams &params [[buffer(4)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_groups [[simdgroups_per_threadgroup]]) {
  if (!*permit) return;
  if (row >= params.rows) {
    if (tid == 0) {
      sx_f32[row] = 1.0f;
      sx_fp16[row] = half(1.0h);
    }
    return;
  }
  threadgroup float peaks[32];
  float peak = 0.0f;
  const ulong base = ulong(row) * params.hidden;
  for (uint c = tid; c < params.hidden; c += 256u)
    peak = max(peak, fabs(float(input[base + c])));
  peak = simd_max(peak);
  if (lane == 0) peaks[simd_group] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float row_peak = 0.0f;
    for (uint g = 0; g < simd_groups; ++g) row_peak = max(row_peak, peaks[g]);
    const half s = half(max(row_peak, ANE_MIXER_SCALE_FLOOR));
    sx_f32[row] = float(s);
    sx_fp16[row] = s;
  }
}

// One-time startup dequantization of an input-column slice [col_offset, col_offset + width)
// of a GGUF_FMT_* projection into fp16 [rows, stride] for ops/AneNemoFfn.cpp down weights.
kernel void ane_nemo_dequant_cols(device uchar *a [[buffer(0)]],
                                  device uchar *b [[buffer(1)]],
                                  device uchar *c [[buffer(2)]],
                                  device half *output [[buffer(3)]],
                                  constant AneNemoDequantColsParams &params [[buffer(4)]],
                                  uint2 tile [[threadgroup_position_in_grid]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + simd_group;
  const uint col = tile.y * 128u + lane * 4u;
  if (row >= params.rows || col >= params.width) return;
  float v[4];
  quant_format_switch(params.format, [&](auto format) {
    ane_ffn_gguf_values<decltype(format)>(v, a, b, c, params.groups, row, params.col_offset + col);
  });
  *(device half4 *)(output + ulong(row) * params.stride + col) = half4(v[0], v[1], v[2], v[3]);
}

// Tiled 32x32 transpose-add of channel-major fp16 ANE FFN partial [hidden, src_stride]
// scaled by constant `scale` into row-major bf16 dst [rows, hidden]: dst += src^T * scale.
kernel void ane_nemo_ffn_join(device const half *src [[buffer(0)]],
                              device bfloat *dst [[buffer(1)]],
                              device atomic_uint *status [[buffer(2)]],
                              device const uint *permit [[buffer(3)]],
                              constant AneNemoFfnJoinParams &params [[buffer(4)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup half staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  const bool valid = *permit != 0;
  const uint row_base = tile.x * ANE_FFN_TILE;
  const uint chan_base = tile.y * ANE_FFN_TILE;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const uint r = row_base + position.x;
    staged[j][position.x] =
        valid && r < params.rows ? src[ulong(chan_base + j) * params.src_stride + r] : half(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint nonfinite = 0u;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const uint r = row_base + j;
    if (r < params.rows) {
      const half raw = staged[position.x][j];
      const bool invalid = ane_ffn_not_finite(raw);
      nonfinite |= uint(invalid);
      const ulong idx = ulong(r) * params.hidden + chan_base + position.x;
      if (!invalid && valid) {
        dst[idx] = bfloat(float(dst[idx]) + float(raw) * params.scale);
      }
    }
  }
  if (simd_any(nonfinite != 0u) && simd_is_first())
    atomic_store_explicit(status, 1u, memory_order_relaxed);
}
