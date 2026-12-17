#include "metal/abi/NemoChonk.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>
using namespace metal;

// Replicate BF16 token embeddings [rows, hidden] into 3 FP32 wide residual streams [rows, 3, hidden].
kernel void nemo_wide_residual_init(device const bfloat *emb [[buffer(0)]],
                                    device float *streams [[buffer(1)]],
                                    constant NemoWideInitParams &p [[buffer(2)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  if (group >= p.rows) return;
  device const bfloat *src = emb + ulong(group) * p.hidden;
  device float *dst = streams + ulong(group) * 3 * p.hidden;
  for (uint d = tid; d < p.hidden; d += 256) {
    const float v = float(src[d]);
    dst[d] = v;
    dst[p.hidden + d] = v;
    dst[2 * p.hidden + d] = v;
  }
}

// Read 3 FP32 wide residual streams with static weights read_w[3] and apply RMSNorm -> BF16.
// When has_shortcut != 0, simultaneously computes shortcut = RMSNorm(sum_s moe_read_w[s] * stream[s]).
kernel void nemo_wide_residual_read_rms(device const float *streams [[buffer(0)]],
                                        device const float *read_w [[buffer(1)]],
                                        device const float *norm_w [[buffer(2)]],
                                        device bfloat *out [[buffer(3)]],
                                        device const float *moe_read_w [[buffer(4)]],
                                        device const float *moe_norm_w [[buffer(5)]],
                                        device bfloat *shortcut_out [[buffer(6)]],
                                        constant NemoWideReadParams &p [[buffer(7)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red0[8];
  threadgroup float red1[8];
  if (group >= p.rows) return;
  device const float *s0 = streams + ulong(group) * 3 * p.hidden;
  device const float *s1 = s0 + p.hidden;
  device const float *s2 = s1 + p.hidden;
  const float r0 = read_w[0], r1 = read_w[1], r2 = read_w[2];
  const float mr0 = p.has_shortcut ? moe_read_w[0] : 0.0f;
  const float mr1 = p.has_shortcut ? moe_read_w[1] : 0.0f;
  const float mr2 = p.has_shortcut ? moe_read_w[2] : 0.0f;

  float sq0 = 0.0f, sq1 = 0.0f;
  for (uint d = tid; d < p.hidden; d += 256) {
    const float v0 = s0[d], v1 = s1[d], v2 = s2[d];
    const float sum0 = r0 * v0 + r1 * v1 + r2 * v2;
    sq0 += sum0 * sum0;
    if (p.has_shortcut) {
      const float sum1 = mr0 * v0 + mr1 * v1 + mr2 * v2;
      sq1 += sum1 * sum1;
    }
  }
  const float inv0 = rms_inverse_of_sums<8>(sq0, p.hidden, red0, tid, lane, sg, p.eps);
  const float inv1 = p.has_shortcut ? rms_inverse_of_sums<8>(sq1, p.hidden, red1, tid, lane, sg, p.eps) : 0.0f;

  device bfloat *dst0 = out + ulong(group) * p.hidden;
  device bfloat *dst1 = p.has_shortcut ? shortcut_out + ulong(group) * p.hidden : nullptr;
  for (uint d = tid; d < p.hidden; d += 256) {
    const float v0 = s0[d], v1 = s1[d], v2 = s2[d];
    const float sum0 = r0 * v0 + r1 * v1 + r2 * v2;
    dst0[d] = bfloat(sum0 * inv0 * norm_w[d]);
    if (p.has_shortcut) {
      const float sum1 = mr0 * v0 + mr1 * v1 + mr2 * v2;
      dst1[d] = bfloat(sum1 * inv1 * moe_norm_w[d]);
    }
  }
}

// Write BF16 sublayer update into 3 FP32 wide residual streams:
// stream_new[s] = sum_k mix[s * 3 + k] * stream[k] + write_w[s] * float(update).
kernel void nemo_wide_residual_write(device float *streams [[buffer(0)]],
                                     device const bfloat *update [[buffer(1)]],
                                     device const float *mix [[buffer(2)]],
                                     device const float *write_w [[buffer(3)]],
                                     constant NemoWideWriteParams &p [[buffer(4)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  if (group >= p.rows) return;
  device float *s0 = streams + ulong(group) * 3 * p.hidden;
  device float *s1 = s0 + p.hidden;
  device float *s2 = s1 + p.hidden;
  device const bfloat *u = update + ulong(group) * p.hidden;

  const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
  const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
  const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
  const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];

  for (uint d = tid; d < p.hidden; d += 256) {
    const float v0 = s0[d], v1 = s1[d], v2 = s2[d];
    const float ud = float(u[d]);
    s0[d] = m00 * v0 + m01 * v1 + m02 * v2 + w0 * ud;
    s1[d] = m10 * v0 + m11 * v1 + m12 * v2 + w1 * ud;
    s2[d] = m20 * v0 + m21 * v1 + m22 * v2 + w2 * ud;
  }
}

// Fused wide-residual write + next read + RMSNorm (+ optional shortcut read + RMSNorm).
kernel void nemo_wide_residual_write_read_rms(device float *streams [[buffer(0)]],
                                              device const bfloat *update [[buffer(1)]],
                                              device const float *mix [[buffer(2)]],
                                              device const float *write_w [[buffer(3)]],
                                              device const float *read_w [[buffer(4)]],
                                              device const float *norm_w [[buffer(5)]],
                                              device bfloat *out [[buffer(6)]],
                                              device const float *moe_read_w [[buffer(7)]],
                                              device const float *moe_norm_w [[buffer(8)]],
                                              device bfloat *shortcut_out [[buffer(9)]],
                                              constant NemoWideReadParams &p [[buffer(10)]],
                                              uint group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red0[8];
  threadgroup float red1[8];
  if (group >= p.rows) return;
  device float *s0 = streams + ulong(group) * 3 * p.hidden;
  device float *s1 = s0 + p.hidden;
  device float *s2 = s1 + p.hidden;
  device const bfloat *u = update + ulong(group) * p.hidden;

  const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
  const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
  const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
  const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
  const float r0 = read_w[0], r1 = read_w[1], r2 = read_w[2];
  const float mr0 = p.has_shortcut ? moe_read_w[0] : 0.0f;
  const float mr1 = p.has_shortcut ? moe_read_w[1] : 0.0f;
  const float mr2 = p.has_shortcut ? moe_read_w[2] : 0.0f;

  float sq0 = 0.0f, sq1 = 0.0f;
  for (uint d = tid; d < p.hidden; d += 256) {
    const float v0 = s0[d], v1 = s1[d], v2 = s2[d];
    const float ud = float(u[d]);
    const float n0 = m00 * v0 + m01 * v1 + m02 * v2 + w0 * ud;
    const float n1 = m10 * v0 + m11 * v1 + m12 * v2 + w1 * ud;
    const float n2 = m20 * v0 + m21 * v1 + m22 * v2 + w2 * ud;
    s0[d] = n0;
    s1[d] = n1;
    s2[d] = n2;
    const float sum0 = r0 * n0 + r1 * n1 + r2 * n2;
    sq0 += sum0 * sum0;
    if (p.has_shortcut) {
      const float sum1 = mr0 * n0 + mr1 * n1 + mr2 * n2;
      sq1 += sum1 * sum1;
    }
  }
  const float inv0 = rms_inverse_of_sums<8>(sq0, p.hidden, red0, tid, lane, sg, p.eps);
  const float inv1 = p.has_shortcut ? rms_inverse_of_sums<8>(sq1, p.hidden, red1, tid, lane, sg, p.eps) : 0.0f;

  device bfloat *dst0 = out + ulong(group) * p.hidden;
  device bfloat *dst1 = p.has_shortcut ? shortcut_out + ulong(group) * p.hidden : nullptr;
  for (uint d = tid; d < p.hidden; d += 256) {
    const float n0 = s0[d], n1 = s1[d], n2 = s2[d];
    const float sum0 = r0 * n0 + r1 * n1 + r2 * n2;
    dst0[d] = bfloat(sum0 * inv0 * norm_w[d]);
    if (p.has_shortcut) {
      const float sum1 = mr0 * n0 + mr1 * n1 + mr2 * n2;
      dst1[d] = bfloat(sum1 * inv1 * moe_norm_w[d]);
    }
  }
}

// In-place tanh-clamped squared ReLU on BF16: max(0, scale * tanh(x / scale))^2.
kernel void nemo_clamped_relu2_bf16(device bfloat *data [[buffer(0)]],
                                    constant NemoClampedRelu2Params &p [[buffer(1)]],
                                    uint tid [[thread_position_in_grid]]) {
  const ulong base = ulong(tid) * 4;
  if (base >= p.count) return;
  if (base + 4 <= p.count) {
    const bfloat4 x = *reinterpret_cast<device const bfloat4 *>(data + base);
    const float4 xf = float4(x);
    const float4 c = p.scale * precise::tanh(xf * p.inv_scale);
    const float4 r = max(float4(0.0f), c);
    *reinterpret_cast<device bfloat4 *>(data + base) = bfloat4(r * r);
  } else {
    for (ulong i = base; i < p.count; ++i) {
      const float c = p.scale * precise::tanh(float(data[i]) * p.inv_scale);
      const float r = max(0.0f, c);
      data[i] = bfloat(r * r);
    }
  }
}

// In-place BF16 elementwise add: dst += src.
kernel void nemo_bf16_add_inplace(device bfloat *dst [[buffer(0)]],
                                  device const bfloat *src [[buffer(1)]],
                                  constant ulong &count [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]]) {
  const ulong base = ulong(tid) * 4;
  if (base >= count) return;
  if (base + 4 <= count) {
    const float4 a = float4(*reinterpret_cast<device const bfloat4 *>(dst + base));
    const float4 b = float4(*reinterpret_cast<device const bfloat4 *>(src + base));
    *reinterpret_cast<device bfloat4 *>(dst + base) = bfloat4(a + b);
  } else {
    for (ulong i = base; i < count; ++i) dst[i] = bfloat(float(dst[i]) + float(src[i]));
  }
}

// Standard LayerNorm (mean + variance, weight + bias) on BF16 rows -> BF16.
kernel void nemo_layernorm_bf16(device const bfloat *src [[buffer(0)]],
                                device const float *weight [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device bfloat *dst [[buffer(3)]],
                                constant NemoNormParams &p [[buffer(4)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  if (group >= p.rows) return;
  device const bfloat *x = src + ulong(group) * p.width;
  device bfloat *y = dst + ulong(group) * p.width;

  float sum = 0.0f;
  for (uint d = tid; d < p.width; d += 256) sum += float(x[d]);
  sum = simd_sum(sum);
  if (lane == 0) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float tot = 0.0f;
    for (uint i = 0; i < 8; ++i) tot += red[i];
    red[0] = tot / float(p.width);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = red[0];

  float var = 0.0f;
  for (uint d = tid; d < p.width; d += 256) {
    const float diff = float(x[d]) - mean;
    var += diff * diff;
  }
  var = simd_sum(var);
  if (lane == 0) red[sg] = var;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float tot = 0.0f;
    for (uint i = 0; i < 8; ++i) tot += red[i];
    red[0] = rsqrt(tot / float(p.width) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = red[0];

  for (uint d = tid; d < p.width; d += 256) {
    y[d] = bfloat((float(x[d]) - mean) * rstd * weight[d] + bias[d]);
  }
}

// RMSNorm on BF16 rows -> BF16 (e.g. ffn_routed_norm width=768).
kernel void nemo_rmsnorm_bf16(device const bfloat *src [[buffer(0)]],
                              device const float *weight [[buffer(1)]],
                              device bfloat *dst [[buffer(2)]],
                              constant NemoNormParams &p [[buffer(3)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  if (group >= p.rows) return;
  device const bfloat *x = src + ulong(group) * p.width;
  device bfloat *y = dst + ulong(group) * p.width;

  float sq = 0.0f;
  for (uint d = tid; d < p.width; d += 256) {
    const float v = float(x[d]);
    sq += v * v;
  }
  const float inv = rms_inverse_of_sums<8>(sq, p.width, red, tid, lane, sg, p.eps);
  for (uint d = tid; d < p.width; d += 256) {
    y[d] = bfloat(float(x[d]) * inv * weight[d]);
  }
}
