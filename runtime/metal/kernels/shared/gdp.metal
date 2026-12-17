#include "metal/abi/NemoChonk.h"

#include <metal_stdlib>
using namespace metal;

// Causal depthwise conv1d (k=4) + SiLU over qkvg[:, 0..conv_channels), updating
// conv_state [3, conv_channels] in-place. One thread per channel handles all tokens
// in the chunk sequentially so conv_state updates are race-free for any T >= 1.
kernel void nemo_gdp_conv_silu(device const bfloat *qkvg [[buffer(0)]],
                               device const float *conv_w [[buffer(1)]],
                               device float *conv_state [[buffer(2)]],
                               device float *conv_out [[buffer(3)]],
                               constant NemoGdpParams &p [[buffer(4)]],
                               uint tid [[thread_position_in_grid]]) {
  const uint c = tid;
  if (c >= p.conv_channels) return;
  const uint C = p.conv_channels;
  float s0 = conv_state[c];
  float s1 = conv_state[C + c];
  float s2 = conv_state[2 * C + c];
  const float4 w = *reinterpret_cast<device const float4 *>(conv_w + ulong(c) * 4);

  for (uint t = 0; t < p.tokens; ++t) {
    const float x = float(qkvg[ulong(t) * p.qkvg_stride + c]);
    const float sum = s0 * w.x + s1 * w.y + s2 * w.z + x * w.w;
    conv_out[ulong(t) * C + c] = sum / (1.0f + exp(-sum));
    s0 = s1;
    s1 = s2;
    s2 = x;
  }
  conv_state[c] = s0;
  conv_state[C + c] = s1;
  conv_state[2 * C + c] = s2;
}

// In-place L2 normalization of q (with 1/sqrt(D_k) scale) and k[0..R-1] in conv_out,
// plus beta = sigmoid(beta_raw) and decay = exp(ssm_a * softplus(alpha_raw + dt_bias)).
// Grid: (heads=24, tokens=T, 1), TG: (32, 4, 1) -> sg 0 = q, sg 1..3 = k[0..2].
kernel void nemo_gdp_prep_qk_gb(device float *conv_out [[buffer(0)]],
                                device const bfloat *ba [[buffer(1)]],
                                device const float *ssm_a [[buffer(2)]],
                                device const float *dt_bias [[buffer(3)]],
                                device float *beta_out [[buffer(4)]],
                                device float *decay_out [[buffer(5)]],
                                constant NemoGdpParams &p [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x;
  const uint t = group.y;
  if (h >= p.heads || t >= p.tokens) return;

  const ulong base_row = ulong(t) * p.conv_channels;
  const uint q_dim = p.heads * p.key_dim;
  ulong vec_offset = 0;
  float extra_scale = 1.0f;
  if (sg == 0) {
    vec_offset = base_row + ulong(h) * p.key_dim;
    extra_scale = rsqrt(float(p.key_dim));
  } else {
    const uint r = sg - 1;
    vec_offset = base_row + q_dim + ulong(r * p.heads + h) * p.key_dim;
  }

  device float4 *ptr = reinterpret_cast<device float4 *>(conv_out + vec_offset);
  const float4 v = ptr[lane];
  const float sq = simd_sum(dot(v, v));
  const float inv = rsqrt(sq + 1e-6f) * extra_scale;
  ptr[lane] = v * inv;

  if (sg == 0 && lane == 0) {
    device const bfloat *ba_row = ba + ulong(t) * p.ba_stride;
    for (uint r = 0; r < p.householder; ++r) {
      const float b_raw = float(ba_row[r * p.heads + h]);
      beta_out[(ulong(t) * p.householder + r) * p.heads + h] = 1.0f / (1.0f + exp(-b_raw));
    }
    const float a_raw = float(ba_row[p.householder * p.heads + h]) + dt_bias[h];
    const float sp = a_raw > 20.0f ? a_raw : log(1.0f + exp(a_raw));
    decay_out[ulong(t) * p.heads + h] = exp(ssm_a[h] * sp);
  }
}

// 3-Householder Gated Delta Product recurrence on true non-square state [H=24, D_v=64, D_k=128].
// Grid: (heads=24, val_groups=16, 1) = 384 TGs, TG: (32, 4, 1) = 128 threads.
// Each simdgroup owns 1 value row dv; 32 lanes hold 4 key dims each (128 total) in registers.
kernel void nemo_gdp_scan(device const float *conv_out [[buffer(0)]],
                          device const float *beta_in [[buffer(1)]],
                          device const float *decay_in [[buffer(2)]],
                          device float *ssm_state [[buffer(3)]],
                          device float *out_f32 [[buffer(4)]],
                          constant NemoGdpParams &p [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x;
  const uint dv = group.y * 4 + sg;
  if (h >= p.heads || dv >= p.val_dim) return;

  const ulong state_off = (ulong(h) * p.val_dim + dv) * p.key_dim + lane * 4;
  float4 ls = *reinterpret_cast<device const float4 *>(ssm_state + state_off);

  const uint q_dim = p.heads * p.key_dim;
  const uint v_base = q_dim + p.householder * q_dim;

  for (uint t = 0; t < p.tokens; ++t) {
    const float g_exp = decay_in[ulong(t) * p.heads + h];
    ls *= g_exp;

    device const float *row = conv_out + ulong(t) * p.conv_channels;
    for (uint r = 0; r < p.householder; ++r) {
      const float4 kr = *reinterpret_cast<device const float4 *>(
          row + q_dim + ulong(r * p.heads + h) * p.key_dim + lane * 4);
      const float vr = row[v_base + ulong(r * p.heads + h) * p.val_dim + dv];
      const float br = beta_in[(ulong(t) * p.householder + r) * p.heads + h];
      const float sk = simd_sum(dot(ls, kr));
      const float delta = (vr - sk) * br;
      ls += delta * kr;
    }

    const float4 qv = *reinterpret_cast<device const float4 *>(row + ulong(h) * p.key_dim + lane * 4);
    const float out_val = simd_sum(dot(ls, qv));
    if (lane == 0) {
      out_f32[(ulong(t) * p.heads + h) * p.val_dim + dv] = out_val;
    }
  }

  *reinterpret_cast<device float4 *>(ssm_state + state_off) = ls;
}

// Mamba2 output gating BEFORE per-head RMSNorm (head_dim=64, eps=1e-5) * ssm_norm -> BF16.
// Grid: (heads=24, tokens=T, 1), TG: (64, 1, 1).
kernel void nemo_gdp_gate_norm(device const float *out_f32 [[buffer(0)]],
                               device const bfloat *qkvg [[buffer(1)]],
                               device const float *ssm_norm [[buffer(2)]],
                               device bfloat *dst_bf16 [[buffer(3)]],
                               constant NemoGdpParams &p [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[2];
  const uint h = group.x;
  const uint t = group.y;
  if (h >= p.heads || t >= p.tokens || tid >= p.val_dim) return;

  const uint ch = h * p.val_dim + tid;
  const float o = out_f32[ulong(t) * (p.heads * p.val_dim) + ch];
  const float g = float(qkvg[ulong(t) * p.qkvg_stride + p.conv_channels + ch]);
  const float gated = o * (g / (1.0f + exp(-g)));

  const float sq = simd_sum(gated * gated);
  if (lane == 0) red[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((red[0] + red[1]) / float(p.val_dim) + p.rms_eps);
  dst_bf16[ulong(t) * (p.heads * p.val_dim) + ch] = bfloat(gated * inv * ssm_norm[ch]);
}
