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

// Tile-cached multi-row 3-Householder GDP recurrence for prefill.
// Grid: (heads=24, val_groups=4, 1) = 96 TGs, TG: (32, 4, 1) = 128 threads.
// Each simdgroup holds 4 dv rows in registers (16 dv rows per TG -> 4x less conv_out DRAM reads
// and 4x register reuse of q and k[0..2] across dv rows).
kernel void nemo_gdp_scan(device const float *conv_out [[buffer(0)]],
                          device const float *beta_in [[buffer(1)]],
                          device const float *decay_in [[buffer(2)]],
                          device float *ssm_state [[buffer(3)]],
                          device float *out_f32 [[buffer(4)]],
                          constant NemoGdpParams &p [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  // 4-token tile cache of q, k[0..2] (4 * 4 * 32 float4s = 8 KiB) + v/beta/decay (< 1.2 KiB).
  threadgroup float4 tg_qk[4][4][32];
  threadgroup float tg_v[4][3][16];
  threadgroup float tg_beta[4][3];
  threadgroup float tg_decay[4];

  const uint h = group.x;
  const uint dv_base = group.y * 16;
  const uint dv0 = dv_base + sg * 4;
  if (h >= p.heads || dv0 >= p.val_dim) return;

  const ulong head_state_off = ulong(h) * p.val_dim * p.key_dim;
  float4 ls0 = *reinterpret_cast<device const float4 *>(ssm_state + head_state_off + ulong(dv0 + 0) * p.key_dim + lane * 4);
  float4 ls1 = *reinterpret_cast<device const float4 *>(ssm_state + head_state_off + ulong(dv0 + 1) * p.key_dim + lane * 4);
  float4 ls2 = *reinterpret_cast<device const float4 *>(ssm_state + head_state_off + ulong(dv0 + 2) * p.key_dim + lane * 4);
  float4 ls3 = *reinterpret_cast<device const float4 *>(ssm_state + head_state_off + ulong(dv0 + 3) * p.key_dim + lane * 4);

  const uint q_dim = p.heads * p.key_dim;
  const uint v_base = q_dim + p.householder * q_dim;
  const uint tid = sg * 32 + lane;

  for (uint t0 = 0; t0 < p.tokens; t0 += 4) {
    const uint bt_len = min(4u, p.tokens - t0);
    // Collaboratively load q and k[0..2] for bt_len tokens: sg selects 0=q, 1..3=k[0..2].
    for (uint bt = 0; bt < bt_len; ++bt) {
      device const float *row = conv_out + ulong(t0 + bt) * p.conv_channels;
      if (sg == 0) {
        tg_qk[bt][0][lane] = *reinterpret_cast<device const float4 *>(row + ulong(h) * p.key_dim + lane * 4);
      } else {
        const uint r = sg - 1;
        tg_qk[bt][sg][lane] = *reinterpret_cast<device const float4 *>(
            row + q_dim + ulong(r * p.heads + h) * p.key_dim + lane * 4);
      }
      if (tid < 48) {
        const uint r = tid / 16;
        const uint j = tid % 16;
        tg_v[bt][r][j] = row[v_base + ulong(r * p.heads + h) * p.val_dim + dv_base + j];
      }
      if (tid < 3) {
        tg_beta[bt][tid] = beta_in[(ulong(t0 + bt) * p.householder + tid) * p.heads + h];
      }
      if (tid == 3) {
        tg_decay[bt] = decay_in[ulong(t0 + bt) * p.heads + h];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bt = 0; bt < bt_len; ++bt) {
      const float g_exp = tg_decay[bt];
      ls0 *= g_exp;
      ls1 *= g_exp;
      ls2 *= g_exp;
      ls3 *= g_exp;

      for (uint r = 0; r < 3; ++r) {
        const float4 kr = tg_qk[bt][1 + r][lane];
        const float br = tg_beta[bt][r];
        const float d0 = (tg_v[bt][r][sg * 4 + 0] - simd_sum(dot(ls0, kr))) * br;
        const float d1 = (tg_v[bt][r][sg * 4 + 1] - simd_sum(dot(ls1, kr))) * br;
        const float d2 = (tg_v[bt][r][sg * 4 + 2] - simd_sum(dot(ls2, kr))) * br;
        const float d3 = (tg_v[bt][r][sg * 4 + 3] - simd_sum(dot(ls3, kr))) * br;
        ls0 += d0 * kr;
        ls1 += d1 * kr;
        ls2 += d2 * kr;
        ls3 += d3 * kr;
      }

      const float4 qv = tg_qk[bt][0][lane];
      const float o0 = simd_sum(dot(ls0, qv));
      const float o1 = simd_sum(dot(ls1, qv));
      const float o2 = simd_sum(dot(ls2, qv));
      const float o3 = simd_sum(dot(ls3, qv));
      if (lane == 0) {
        device float *dst = out_f32 + (ulong(t0 + bt) * p.heads + h) * p.val_dim + dv0;
        dst[0] = o0;
        dst[1] = o1;
        dst[2] = o2;
        dst[3] = o3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  *reinterpret_cast<device float4 *>(ssm_state + head_state_off + ulong(dv0 + 0) * p.key_dim + lane * 4) = ls0;
  *reinterpret_cast<device float4 *>(ssm_state + head_state_off + ulong(dv0 + 1) * p.key_dim + lane * 4) = ls1;
  *reinterpret_cast<device float4 *>(ssm_state + head_state_off + ulong(dv0 + 2) * p.key_dim + lane * 4) = ls2;
  *reinterpret_cast<device float4 *>(ssm_state + head_state_off + ulong(dv0 + 3) * p.key_dim + lane * 4) = ls3;
}

// Single-dispatch fully fused GDP decode (tokens == 1):
// conv1d + silu + conv_state update + L2 norm q/k + beta/decay + 3-Householder ssm_state update
// + output readout + silu(g) + per-head RMSNorm * ssm_norm -> dst_bf16.
// Eliminates 3 dispatches per GDP layer (96 dispatches/token) and all intermediate DRAM buffers.
// Grid: (heads=24, 1, 1), TG: (32, 8, 1) = 256 threads.
kernel void nemo_gdp_decode_fused(device const bfloat *qkvg [[buffer(0)]],
                                  device const bfloat *ba [[buffer(1)]],
                                  device const float *conv_w [[buffer(2)]],
                                  device const float *ssm_a [[buffer(3)]],
                                  device const float *dt_bias [[buffer(4)]],
                                  device const float *ssm_norm [[buffer(5)]],
                                  device float *conv_state [[buffer(6)]],
                                  device float *ssm_state [[buffer(7)]],
                                  device bfloat *dst_bf16 [[buffer(8)]],
                                  constant NemoGdpParams &p [[buffer(9)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 tg_q[32];      // 512 B
  threadgroup float4 tg_k[3][32];   // 1536 B
  threadgroup float tg_v[3][64];    // 768 B
  threadgroup float tg_beta[3];
  threadgroup float tg_decay[1];
  threadgroup float tg_gated[64];   // 256 B
  threadgroup float red[2];

  const uint h = group;
  if (h >= p.heads) return;
  const uint tid = sg * 32 + lane;
  const uint C = p.conv_channels;
  const uint q_dim = p.heads * p.key_dim;
  const uint v_base = q_dim + p.householder * q_dim;

  // Helper: causal conv1d + silu + conv_state shift for one channel c.
  const auto conv_ch = [&](uint c) -> float {
    const float s0 = conv_state[c];
    const float s1 = conv_state[C + c];
    const float s2 = conv_state[2 * C + c];
    const float x = float(qkvg[c]);
    const float4 w = *reinterpret_cast<device const float4 *>(conv_w + ulong(c) * 4);
    const float sum = s0 * w.x + s1 * w.y + s2 * w.z + x * w.w;
    conv_state[c] = s1;
    conv_state[C + c] = s2;
    conv_state[2 * C + c] = x;
    return sum / (1.0f + exp(-sum));
  };

  // Step 1: Conv1d + SiLU for all 704 channels belonging to head h (q=128, k=3*128, v=3*64).
  // Use 4 simdgroups for q & k[0..2] (each lane does 4 channels -> float4), remaining 4 simdgroups for v[0..2].
  if (sg < 4) {
    const uint base_c = (sg == 0) ? (h * p.key_dim) : (q_dim + ((sg - 1) * p.heads + h) * p.key_dim);
    const uint c0 = base_c + lane * 4;
    const float4 cv = float4(conv_ch(c0 + 0), conv_ch(c0 + 1), conv_ch(c0 + 2), conv_ch(c0 + 3));
    const float sq = simd_sum(dot(cv, cv));
    const float extra = (sg == 0) ? rsqrt(float(p.key_dim)) : 1.0f;
    const float4 norm_v = cv * (rsqrt(sq + 1e-6f) * extra);
    if (sg == 0) tg_q[lane] = norm_v;
    else tg_k[sg - 1][lane] = norm_v;
  } else {
    const uint v_tid = (sg - 4) * 32 + lane; // 0..127
    for (uint idx = v_tid; idx < 192; idx += 128) {
      const uint r = idx / 64;
      const uint d = idx % 64;
      tg_v[r][d] = conv_ch(v_base + (r * p.heads + h) * p.val_dim + d);
    }
  }
  if (tid == 0) {
    for (uint r = 0; r < 3; ++r) {
      const float b_raw = float(ba[r * p.heads + h]);
      tg_beta[r] = 1.0f / (1.0f + exp(-b_raw));
    }
    const float a_raw = float(ba[3 * p.heads + h]) + dt_bias[h];
    const float sp = a_raw > 20.0f ? a_raw : log(1.0f + exp(a_raw));
    tg_decay[0] = exp(ssm_a[h] * sp);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: 3-Householder state update + readout + output gating.
  // 8 simdgroups cover all 64 dv rows (8 rows per simdgroup).
  const float g_exp = tg_decay[0];
  const float b0 = tg_beta[0], b1 = tg_beta[1], b2 = tg_beta[2];
  const float4 k0 = tg_k[0][lane], k1 = tg_k[1][lane], k2 = tg_k[2][lane];
  const float4 qv = tg_q[lane];
  const ulong head_state_off = ulong(h) * p.val_dim * p.key_dim;

  for (uint iter = 0; iter < 8; ++iter) {
    const uint dv = iter * 8 + sg;
    const ulong st_off = head_state_off + ulong(dv) * p.key_dim + lane * 4;
    float4 ls = *reinterpret_cast<device const float4 *>(ssm_state + st_off);
    ls *= g_exp;
    ls += ((tg_v[0][dv] - simd_sum(dot(ls, k0))) * b0) * k0;
    ls += ((tg_v[1][dv] - simd_sum(dot(ls, k1))) * b1) * k1;
    ls += ((tg_v[2][dv] - simd_sum(dot(ls, k2))) * b2) * k2;
    *reinterpret_cast<device float4 *>(ssm_state + st_off) = ls;

    const float o = simd_sum(dot(ls, qv));
    if (lane == 0) {
      const float g = float(qkvg[C + h * p.val_dim + dv]);
      tg_gated[dv] = o * (g / (1.0f + exp(-g)));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: Per-head RMSNorm (head_dim=64, eps=1e-5) * ssm_norm -> dst_bf16.
  if (tid < 64) {
    const float gv = tg_gated[tid];
    const float sq = simd_sum(gv * gv);
    if (lane == 0) red[sg] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 64) {
    const float inv = rsqrt((red[0] + red[1]) / float(p.val_dim) + p.rms_eps);
    const uint ch = h * p.val_dim + tid;
    dst_bf16[ch] = bfloat(tg_gated[tid] * inv * ssm_norm[ch]);
  }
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
