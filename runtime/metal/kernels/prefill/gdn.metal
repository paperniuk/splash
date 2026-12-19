#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/rms_inverse.h"

constant constexpr uint GdnScanBlock = 8;
constant constexpr uint GdnScanRows2 = 32;

// V8: 2 adjacent rows per thread (Rows=32, Threads=128, GroupsPerHead=4), Block=8 single-buffered (9280 B -> 3x TG).
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void gdn_scan_prefill_phase(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device const float *decay, device const bfloat *beta,
    device const State *state_in, device State *state_out,
    device bfloat *output, uint tokens, threadgroup float *keys,
    threadgroup float *queries, threadgroup float *values,
    threadgroup float *gates, uint group, uint thread_index, uint lane,
    uint simd_group) {
  constexpr uint Columns = 16;
  constexpr uint LanesPerRow = HeadDim / Columns;
  constexpr uint Rows = GdnScanRows2;
  constexpr uint Threads = SPLASH_GDN_SCAN_THREADS;
  constexpr uint Block = GdnScanBlock;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint GroupsPerHead = HeadDim / Rows;
  static_assert(Block * HeadDim == Threads * 8, "8 keys/queries per thread");
  static_assert(Block * Rows == 64 * 4, "first two simdgroups stage values");

  const uint value_head = group / GroupsPerHead;
  const uint key_head = value_head / HeadsPerKey;
  const uint row_base = (group % GroupsPerHead) * Rows;
  const uint row0 = (simd_group * (32 / LanesPerRow) + lane / LanesPerRow) * 2;
  const uint column = (lane % LanesPerRow) * Columns;
  const ulong state_base0 =
      (ulong(value_head) * HeadDim + row_base + row0) * HeadDim + column;
  const ulong state_base1 = state_base0 + HeadDim;

  float4 state0[Columns / 4];
  float4 state1[Columns / 4];
  for (uint c = 0; c < Columns / 4; ++c) {
    state0[c] = float4(
        reinterpret_cast<device const vec<State, 4> *>(state_in + state_base0)[c]);
    state1[c] = float4(
        reinterpret_cast<device const vec<State, 4> *>(state_in + state_base1)[c]);
  }

  bfloat4 key_fetch[2] = {}, query_fetch[2] = {}, value_fetch = {};
  float decay_fetch = 0.0f, beta_fetch = 0.0f;
  auto fetch = [&](uint start) {
    const uint element = thread_index * 8;
    const uint token = start + element / HeadDim;
    if (token < tokens) {
      const ulong base =
          (ulong(token) * KeyHeads + key_head) * HeadDim + element % HeadDim;
      for (uint h = 0; h < 2; ++h) {
        key_fetch[h] = reinterpret_cast<device const bfloat4 *>(k + base)[h];
        query_fetch[h] = reinterpret_cast<device const bfloat4 *>(q + base)[h];
      }
    }
    if (thread_index < 64) {
      const uint velem = thread_index * 4;
      const uint vtoken = start + velem / Rows;
      if (vtoken < tokens) {
        const ulong base = (ulong(vtoken) * ValueHeads + value_head) * HeadDim +
                           row_base + velem % Rows;
        value_fetch = *reinterpret_cast<device const bfloat4 *>(v + base);
      }
    }
    if (simd_group == 2 && lane < Block && start + lane < tokens) {
      const uint gate = (start + lane) * ValueHeads + value_head;
      decay_fetch = decay[gate];
      beta_fetch = float(beta[gate]);
    }
  };
  auto stage = [&]() {
    const uint element = thread_index * 8;
    for (uint h = 0; h < 2; ++h) {
      reinterpret_cast<threadgroup float4 *>(keys + element)[h] =
          float4(key_fetch[h]);
      reinterpret_cast<threadgroup float4 *>(queries + element)[h] =
          float4(query_fetch[h]);
    }
    if (thread_index < 64) {
      *reinterpret_cast<threadgroup float4 *>(values + thread_index * 4) =
          float4(value_fetch);
    }
    if (simd_group == 2 && lane < Block) {
      gates[lane] = decay_fetch;
      gates[Block + lane] = beta_fetch;
    }
  };

  fetch(0);
  stage();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint start = 0; start < tokens; start += Block) {
    const bool more = start + Block < tokens;
    if (more)
      fetch(start + Block);
    const uint count = min(Block, tokens - start);
    for (uint t = 0; t < count; ++t) {
      const float d = gates[t], b = gates[Block + t];
      const threadgroup float4 *key = reinterpret_cast<const threadgroup float4 *>(
          keys + t * HeadDim + column);
      const threadgroup float4 *query = reinterpret_cast<const threadgroup float4 *>(
          queries + t * HeadDim + column);
      float4 partial0 = 0.0f, partial1 = 0.0f;
      for (uint c = 0; c < Columns / 4; ++c) {
        const float4 kc = key[c];
        state0[c] *= d;
        state1[c] *= d;
        partial0 = fma(state0[c], kc, partial0);
        partial1 = fma(state1[c], kc, partial1);
      }
      float mem0 = (partial0.x + partial0.y) + (partial0.z + partial0.w);
      float mem1 = (partial1.x + partial1.y) + (partial1.z + partial1.w);
      for (uint s = 1; s < LanesPerRow; s <<= 1) {
        mem0 += simd_shuffle_xor(mem0, s);
        mem1 += simd_shuffle_xor(mem1, s);
      }
      const float2 vv = *reinterpret_cast<const threadgroup float2 *>(values + t * Rows + row0);
      const float delta0 = (vv.x - mem0) * b;
      const float delta1 = (vv.y - mem1) * b;
      partial0 = 0.0f;
      partial1 = 0.0f;
      for (uint c = 0; c < Columns / 4; ++c) {
        const float4 kc = key[c];
        const float4 qc = query[c];
        state0[c] = fma(kc, delta0, state0[c]);
        state1[c] = fma(kc, delta1, state1[c]);
        partial0 = fma(state0[c], qc, partial0);
        partial1 = fma(state1[c], qc, partial1);
      }
      float res0 = (partial0.x + partial0.y) + (partial0.z + partial0.w);
      float res1 = (partial1.x + partial1.y) + (partial1.z + partial1.w);
      for (uint s = 1; s < LanesPerRow; s <<= 1) {
        res0 += simd_shuffle_xor(res0, s);
        res1 += simd_shuffle_xor(res1, s);
      }
      if (lane % LanesPerRow == 0) {
        const ulong out_base =
            (ulong(start + t) * ValueHeads + value_head) * HeadDim + row_base + row0;
        *reinterpret_cast<device bfloat2 *>(output + out_base) = bfloat2(bfloat(res0), bfloat(res1));
      }
    }
    if (more) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint c = 0; c < Columns / 4; ++c) {
    reinterpret_cast<device vec<State, 4> *>(state_out + state_base0)[c] =
        vec<State, 4>(state0[c]);
    reinterpret_cast<device vec<State, 4> *>(state_out + state_base1)[c] =
        vec<State, 4>(state1[c]);
  }
}

#define GDN_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, State)    \
  kernel void Name(                                                           \
      device const bfloat *q [[buffer(0)]],                                   \
      device const bfloat *k [[buffer(1)]],                                   \
      device const bfloat *v [[buffer(2)]],                                   \
      device const float *decay [[buffer(3)]],                                \
      device const bfloat *beta [[buffer(4)]],                                \
      device const State *state_in [[buffer(5)]],                             \
      device State *state_out [[buffer(6)]],                                  \
      device bfloat *output [[buffer(7)]],                                    \
      constant GDNPrefillParams &params [[buffer(8)]],                        \
      uint group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float keys[GdnScanBlock * HeadDim];                           \
    threadgroup float queries[GdnScanBlock * HeadDim];                        \
    threadgroup float values[GdnScanBlock * GdnScanRows2];                    \
    threadgroup float gates[2 * GdnScanBlock];                                \
    gdn_scan_prefill_phase<KeyHeads, ValueHeads, HeadDim, State>(             \
        q, k, v, decay, beta, state_in, state_out, output, params.tokens,     \
        keys, queries, values, gates, group, thread_index, lane, simd_group); \
  }
#define GDN_SCAN_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)            \
  GDN_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)          \
  GDN_SCAN_PREFILL_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim,    \
                          bfloat)

GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan, 16, 48, 128)
GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan_vh32, 16, 32, 128)
GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan_vh64, 16, 64, 128)
#undef GDN_SCAN_PREFILL_ENTRY
#undef GDN_SCAN_PREFILL_KERNEL

template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth>
inline void gdn_prepare_prefill_phase(
    device const bfloat *packed, device const bfloat *conv_weights,
    device const bfloat *conv_state_in, device bfloat *conv_state_out,
    device bfloat *q, device bfloat *k, device bfloat *v,
    device const float *a_scale, device const bfloat *dt_bias,
    device float *decay, device bfloat *beta,
    constant GDNPrefillParams &params, threadgroup float *reductions,
    uint task, uint thread_index, uint lane, uint simd_group) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint AOffset = BOffset + ValueHeads;
  const uint token = task / KeyHeads;
  const uint key_head = task % KeyHeads;
  const uint query_channel = key_head * HeadDim + thread_index;
  const uint key_channel = KeyWidth + query_channel;
  const uint value_channel =
      2 * KeyWidth + key_head * HeadsPerKey * HeadDim + thread_index;

  const GdnConvTaps taps = gdn_conv_taps(
      packed, PackedWidth, gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, 0), token);
  const float query = float(gdn_conv_silu(taps, conv_weights, query_channel));
  const float key = float(gdn_conv_silu(taps, conv_weights, key_channel));
  const float query_sum = simd_sum(query * query);
  const float key_sum = simd_sum(key * key);
  if (lane == 0) {
    reductions[simd_group] = query_sum;
    reductions[4 + simd_group] = key_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float q_inv =
      rsqrt((reductions[0] + reductions[1] + reductions[2] + reductions[3]) /
                HeadDim +
            kRmsEpsilon);
  const float k_inv =
      rsqrt((reductions[4] + reductions[5] + reductions[6] + reductions[7]) /
                HeadDim +
            kRmsEpsilon);
  const ulong key_row = ulong(token) * KeyWidth;
  q[key_row + query_channel] =
      bfloat(float(bfloat(query * q_inv)) * 0.0078125f);
  k[key_row + query_channel] =
      bfloat(float(bfloat(key * k_inv)) * 0.08838834765f);
  for (uint head = 0; head < HeadsPerKey; ++head) {
    const uint channel = value_channel + head * HeadDim;
    v[ulong(token) * ValueWidth + channel - 2 * KeyWidth] =
        gdn_conv_silu(taps, conv_weights, channel);
  }
  if (thread_index < HeadsPerKey) {
    const uint head = key_head * HeadsPerKey + thread_index;
    const uint gate = token * ValueHeads + head;
    const GdnGates gates = gdn_gates(packed + token * PackedWidth, dt_bias,
                                     a_scale, BOffset, AOffset, head);
    beta[gate] = gates.beta;
    decay[gate] = gates.decay;
  }
  if (token == 0) {
    const GdnConvHistory carry =
        gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, params.tokens);
    for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row) {
      for (uint head = 0; head < HeadsPerKey + 2; ++head) {
        const uint channel = head == 0   ? query_channel
                             : head == 1 ? key_channel
                                         : value_channel + (head - 2) * HeadDim;
        conv_state_out[row * ConvDim + channel] = carry.at(row, channel);
      }
    }
  }
}

#define GDN_PREPARE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim,        \
                                  ConvDim, PackedWidth)                       \
  kernel void Name(                                                           \
      device const bfloat *packed [[buffer(0)]],                              \
      device const bfloat *conv_weights [[buffer(1)]],                        \
      device const bfloat *conv_state_in [[buffer(2)]],                       \
      device bfloat *conv_state_out [[buffer(3)]],                            \
      device bfloat *q [[buffer(4)]], device bfloat *k [[buffer(5)]],         \
      device bfloat *v [[buffer(6)]],                                         \
      device const float *a_scale [[buffer(7)]],                              \
      device const bfloat *dt_bias [[buffer(8)]],                             \
      device float *decay [[buffer(9)]], device bfloat *beta [[buffer(10)]],  \
      constant GDNPrefillParams &params [[buffer(11)]],                       \
      uint task [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[8];                                          \
    gdn_prepare_prefill_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,         \
                              PackedWidth>(                                   \
        packed, conv_weights, conv_state_in, conv_state_out, q, k, v, a_scale,\
        dt_bias, decay, beta, params, reductions, task, thread_index, lane,   \
        simd_group);                                                          \
  }

GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare, 16, 48, 128, 10240, 16640)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh32, 16, 32, 128, 8192, 12544)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh64, 16, 64, 128, 12288, 20736)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_p16512, 16, 48, 128, 10240, 16512)
#undef GDN_PREPARE_PREFILL_ENTRY

#define GDN_GATE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,  \
                               PackedWidth, W)                                \
  kernel void Name(                                                           \
      device const bfloat *recurrent [[buffer(0)]],                           \
      device const bfloat *packed [[buffer(1)]],                              \
      device const W *norm_weight [[buffer(2)]],                              \
      device bfloat *hidden [[buffer(3)]],                                    \
      constant GDNGatePrefillParams &params [[buffer(4)]],                    \
      uint task [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[4];                                          \
    gdn_gate_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(      \
        recurrent, packed, norm_weight, hidden, task,                         \
        (params.flags & GDN_TILED_HEADS) != 0, reductions, thread_index,      \
        lane, simd_group, (params.flags & GDN_SIGMOID_GATE) != 0);            \
  }

GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate, 16, 48, 128, 10240, 16640, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_f32, 16, 48, 128, 10240, 16640, float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32_f32, 16, 32, 128, 8192, 12544,
                       float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64_f32, 16, 64, 128, 12288, 20736,
                       float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_GATE_PREFILL_ENTRY
