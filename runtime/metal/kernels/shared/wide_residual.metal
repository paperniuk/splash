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

// Fused init + layer-0 wide-residual read + RMSNorm (+ optional shortcut read).
kernel void nemo_wide_residual_init_read_rms(device const bfloat *emb [[buffer(0)]],
                                             device float *streams [[buffer(1)]],
                                             device const float *read_w [[buffer(2)]],
                                             device const float *norm_w [[buffer(3)]],
                                             device bfloat *out [[buffer(4)]],
                                             device const float *moe_read_w [[buffer(5)]],
                                             device const float *moe_norm_w [[buffer(6)]],
                                             device bfloat *shortcut_out [[buffer(7)]],
                                             constant NemoWideReadParams &p [[buffer(8)]],
                                             uint group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red0[8];
  threadgroup float red1[8];
  if (group >= p.rows) return;
  device const bfloat *src = emb + ulong(group) * p.hidden;
  device float *s0 = streams + ulong(group) * 3 * p.hidden;
  device float *s1 = s0 + p.hidden;
  device float *s2 = s1 + p.hidden;
  const float rsum = read_w[0] + read_w[1] + read_w[2];
  const float mrsum = p.has_shortcut ? (moe_read_w[0] + moe_read_w[1] + moe_read_w[2]) : 0.0f;

  device bfloat *dst0 = out + ulong(group) * p.hidden;
  device bfloat *dst1 = p.has_shortcut ? shortcut_out + ulong(group) * p.hidden : nullptr;

  float sq0 = 0.0f, sq1 = 0.0f;
  for (uint d = tid; d < p.hidden; d += 256) {
    const float v = float(src[d]);
    s0[d] = v;
    s1[d] = v;
    s2[d] = v;
    const float sum0 = rsum * v;
    sq0 += sum0 * sum0;
    if (p.has_shortcut) {
      const float sum1 = mrsum * v;
      sq1 += sum1 * sum1;
    }
  }
  const float inv0 = rms_inverse_of_sums<8>(sq0, p.hidden, red0, tid, lane, sg, p.eps);
  const float inv1 = p.has_shortcut ? rms_inverse_of_sums<8>(sq1, p.hidden, red1, tid, lane, sg, p.eps) : 0.0f;

  for (uint d = tid; d < p.hidden; d += 256) {
    const float v = float(src[d]);
    dst0[d] = bfloat((rsum * v) * inv0 * norm_w[d]);
    if (p.has_shortcut) {
      dst1[d] = bfloat((mrsum * v) * inv1 * moe_norm_w[d]);
    }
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

  device bfloat *dst0 = out + ulong(group) * p.hidden;
  device bfloat *dst1 = p.has_shortcut ? shortcut_out + ulong(group) * p.hidden : nullptr;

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

  for (uint d = tid; d < p.hidden; d += 256) {
    const float v0 = s0[d], v1 = s1[d], v2 = s2[d];
    dst0[d] = bfloat((r0 * v0 + r1 * v1 + r2 * v2) * inv0 * norm_w[d]);
    if (p.has_shortcut) {
      dst1[d] = bfloat((mr0 * v0 + mr1 * v1 + mr2 * v2) * inv1 * moe_norm_w[d]);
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

// Fused wide-residual write (+ optional add_src for MoE shared+routed sum) + next read + RMSNorm
// (+ optional shortcut read + RMSNorm). Fast vectorized float4/bfloat4 zero-spill path for hidden=3072.
kernel void nemo_wide_residual_write_read_rms(device float *streams [[buffer(0)]],
                                              device const bfloat *update [[buffer(1)]],
                                              device const bfloat *add_src [[buffer(2)]],
                                              device const float *mix [[buffer(3)]],
                                              device const float *write_w [[buffer(4)]],
                                              device const float *read_w [[buffer(5)]],
                                              device const float *norm_w [[buffer(6)]],
                                              device bfloat *out [[buffer(7)]],
                                              device const float *moe_read_w [[buffer(8)]],
                                              device const float *moe_norm_w [[buffer(9)]],
                                              device bfloat *shortcut_out [[buffer(10)]],
                                              constant NemoWideReadParams &p [[buffer(11)]],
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
  device const bfloat *a = p.has_add ? (add_src + ulong(group) * p.hidden) : nullptr;

  const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
  const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
  const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
  const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
  const float r0 = read_w[0], r1 = read_w[1], r2 = read_w[2];
  const float mr0 = p.has_shortcut ? moe_read_w[0] : 0.0f;
  const float mr1 = p.has_shortcut ? moe_read_w[1] : 0.0f;
  const float mr2 = p.has_shortcut ? moe_read_w[2] : 0.0f;

  device bfloat *dst0 = out + ulong(group) * p.hidden;
  device bfloat *dst1 = p.has_shortcut ? shortcut_out + ulong(group) * p.hidden : nullptr;

  if (p.hidden == 3072u) {
    device float4 *s0_4 = reinterpret_cast<device float4 *>(s0);
    device float4 *s1_4 = reinterpret_cast<device float4 *>(s1);
    device float4 *s2_4 = reinterpret_cast<device float4 *>(s2);
    device const bfloat4 *u4 = reinterpret_cast<device const bfloat4 *>(u);
    device const bfloat4 *a4 = p.has_add ? reinterpret_cast<device const bfloat4 *>(a) : nullptr;
    device const float4 *nw0_4 = reinterpret_cast<device const float4 *>(norm_w);
    device const float4 *nw1_4 = p.has_shortcut ? reinterpret_cast<device const float4 *>(moe_norm_w) : nullptr;
    device bfloat4 *dst0_4 = reinterpret_cast<device bfloat4 *>(dst0);
    device bfloat4 *dst1_4 = p.has_shortcut ? reinterpret_cast<device bfloat4 *>(dst1) : nullptr;

    float4 sum0_a, sum0_b, sum0_c;
    float4 sum1_a = float4(0.0f), sum1_b = float4(0.0f), sum1_c = float4(0.0f);

    {
      const uint idx4 = tid;
      const float4 v0 = s0_4[idx4], v1 = s1_4[idx4], v2 = s2_4[idx4];
      const float4 ud = p.has_add ? float4(bfloat4(float4(u4[idx4]) + float4(a4[idx4]))) : float4(u4[idx4]);
      const float4 n0 = m00 * v0 + m01 * v1 + m02 * v2 + w0 * ud;
      const float4 n1 = m10 * v0 + m11 * v1 + m12 * v2 + w1 * ud;
      const float4 n2 = m20 * v0 + m21 * v1 + m22 * v2 + w2 * ud;
      s0_4[idx4] = n0; s1_4[idx4] = n1; s2_4[idx4] = n2;
      sum0_a = r0 * n0 + r1 * n1 + r2 * n2;
      if (p.has_shortcut) sum1_a = mr0 * n0 + mr1 * n1 + mr2 * n2;
    }
    {
      const uint idx4 = tid + 256u;
      const float4 v0 = s0_4[idx4], v1 = s1_4[idx4], v2 = s2_4[idx4];
      const float4 ud = p.has_add ? float4(bfloat4(float4(u4[idx4]) + float4(a4[idx4]))) : float4(u4[idx4]);
      const float4 n0 = m00 * v0 + m01 * v1 + m02 * v2 + w0 * ud;
      const float4 n1 = m10 * v0 + m11 * v1 + m12 * v2 + w1 * ud;
      const float4 n2 = m20 * v0 + m21 * v1 + m22 * v2 + w2 * ud;
      s0_4[idx4] = n0; s1_4[idx4] = n1; s2_4[idx4] = n2;
      sum0_b = r0 * n0 + r1 * n1 + r2 * n2;
      if (p.has_shortcut) sum1_b = mr0 * n0 + mr1 * n1 + mr2 * n2;
    }
    {
      const uint idx4 = tid + 512u;
      const float4 v0 = s0_4[idx4], v1 = s1_4[idx4], v2 = s2_4[idx4];
      const float4 ud = p.has_add ? float4(bfloat4(float4(u4[idx4]) + float4(a4[idx4]))) : float4(u4[idx4]);
      const float4 n0 = m00 * v0 + m01 * v1 + m02 * v2 + w0 * ud;
      const float4 n1 = m10 * v0 + m11 * v1 + m12 * v2 + w1 * ud;
      const float4 n2 = m20 * v0 + m21 * v1 + m22 * v2 + w2 * ud;
      s0_4[idx4] = n0; s1_4[idx4] = n1; s2_4[idx4] = n2;
      sum0_c = r0 * n0 + r1 * n1 + r2 * n2;
      if (p.has_shortcut) sum1_c = mr0 * n0 + mr1 * n1 + mr2 * n2;
    }

    const float sq0 = dot(sum0_a, sum0_a) + dot(sum0_b, sum0_b) + dot(sum0_c, sum0_c);
    const float inv0 = rms_inverse_of_sums<8>(sq0, 3072u, red0, tid, lane, sg, p.eps);
    dst0_4[tid] = bfloat4(sum0_a * inv0 * nw0_4[tid]);
    dst0_4[tid + 256u] = bfloat4(sum0_b * inv0 * nw0_4[tid + 256u]);
    dst0_4[tid + 512u] = bfloat4(sum0_c * inv0 * nw0_4[tid + 512u]);

    if (p.has_shortcut) {
      const float sq1 = dot(sum1_a, sum1_a) + dot(sum1_b, sum1_b) + dot(sum1_c, sum1_c);
      const float inv1 = rms_inverse_of_sums<8>(sq1, 3072u, red1, tid, lane, sg, p.eps);
      dst1_4[tid] = bfloat4(sum1_a * inv1 * nw1_4[tid]);
      dst1_4[tid + 256u] = bfloat4(sum1_b * inv1 * nw1_4[tid + 256u]);
      dst1_4[tid + 512u] = bfloat4(sum1_c * inv1 * nw1_4[tid + 512u]);
    }
    return;
  }

  float sq0 = 0.0f, sq1 = 0.0f;
  for (uint d = tid; d < p.hidden; d += 256) {
    const float v0 = s0[d], v1 = s1[d], v2 = s2[d];
    const float ud = p.has_add ? float(bfloat(float(u[d]) + float(a[d]))) : float(u[d]);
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

  for (uint d = tid; d < p.hidden; d += 256) {
    const float n0 = s0[d], n1 = s1[d], n2 = s2[d];
    dst0[d] = bfloat((r0 * n0 + r1 * n1 + r2 * n2) * inv0 * norm_w[d]);
    if (p.has_shortcut) {
      dst1[d] = bfloat((mr0 * n0 + mr1 * n1 + mr2 * n2) * inv1 * moe_norm_w[d]);
    }
  }
}

// Fused MoE weighted combine (zero residual) + RMSNorm for latent width (e.g. 768 = 3 * 256).
// Grid: (rows, 1, 1), TG: (256, 1, 1). Eliminates zeroLatent read and intermediate moeRouted write.
kernel void nemo_moe_combine_rmsnorm(device const bfloat *expert_output [[buffer(0)]],
                                     device const uint *route_rows [[buffer(1)]],
                                     device const float *routing_weights [[buffer(2)]],
                                     device const float *norm_w [[buffer(3)]],
                                     device bfloat *out [[buffer(4)]],
                                     constant NemoMoeCombineNormParams &p [[buffer(5)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  const uint row = group;
  if (row >= p.rows) return;
  const ulong route_base = ulong(row) * p.routes_per_row;
  device bfloat *dst = out + ulong(row) * p.hidden_size;

  float sq = 0.0f;
  for (uint d = tid; d < p.hidden_size; d += 256) {
    float acc = 0.0f;
    for (uint slot = 0; slot < p.routes_per_row; ++slot) {
      const uint grouped = route_rows[route_base + slot];
      if (grouped == ~0u) continue;
      acc += routing_weights[route_base + slot] * float(expert_output[ulong(grouped) * p.hidden_size + d]);
    }
    const float v = float(bfloat(acc));
    dst[d] = bfloat(v);
    sq += v * v;
  }
  const float inv = rms_inverse_of_sums<8>(sq, p.hidden_size, red, tid, lane, sg, p.eps);
  for (uint d = tid; d < p.hidden_size; d += 256) {
    dst[d] = bfloat(float(dst[d]) * inv * norm_w[d]);
  }
}

inline bool nemo_token_allowed(uint id, uint allow_mask) {
  if (id >= 1000u || (allow_mask & NEMO_ALLOW_ALL)) return true;
  if (id == 2u) return (allow_mask & NEMO_ALLOW_END) != 0u;
  if (id == 35u) return (allow_mask & NEMO_ALLOW_END_THINK) != 0u;
  if (id == 9u) return (allow_mask & NEMO_ALLOW_CALL) != 0u;
  if (id == 32u) return (allow_mask & NEMO_ALLOW_ARGS) != 0u;
  return false;
}

// Multi-threadgroup vectorized GPU argmax over FP32 logits [vocab] -> partial {val, idx} per TG.
// Honors Tekken allow_mask and propagates any nonfinite allowed logit as val=INFINITY, idx=UINT_MAX.
// Grid: (32, 1, 1), TG: (256, 1, 1). CPU reduces the 32 partials in ~20 ns.
kernel void nemo_argmax_f32(device const float *logits [[buffer(0)]],
                            device NemoArgmaxPartial *partials [[buffer(1)]],
                            constant NemoArgmaxParams &p [[buffer(2)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint groups [[threadgroups_per_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];

  const uint chunk = (p.vocab + groups - 1u) / groups;
  const uint start = group * chunk;
  const uint end = min(p.vocab, start + chunk);

  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  const auto consider = [&](uint id, float v) {
    if (!nemo_token_allowed(id, p.allow_mask)) return;
    if (!isfinite(v)) {
      best_v = INFINITY;
      best_i = 0xFFFFFFFFu;
    } else if (best_v != INFINITY && (v > best_v || (v == best_v && id < best_i))) {
      best_v = v;
      best_i = id;
    }
  };

  const uint start4 = (start + 3u) & ~3u;
  const uint end4 = end & ~3u;
  for (uint i = start + tid; i < min(start4, end); i += 256u) {
    consider(i, logits[i]);
  }
  if (end4 > start4) {
    device const float4 *logits4 = reinterpret_cast<device const float4 *>(logits);
    if ((p.allow_mask & NEMO_ALLOW_ALL) || start4 >= 1000u) {
      for (uint i4 = (start4 >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
        const float4 v4 = logits4[i4];
        const uint base = i4 << 2;
        if (!isfinite(v4.x) || !isfinite(v4.y) || !isfinite(v4.z) || !isfinite(v4.w)) {
          best_v = INFINITY;
          best_i = 0xFFFFFFFFu;
        } else if (best_v != INFINITY) {
          if (v4.x > best_v || (v4.x == best_v && base < best_i)) { best_v = v4.x; best_i = base; }
          if (v4.y > best_v || (v4.y == best_v && base + 1u < best_i)) { best_v = v4.y; best_i = base + 1u; }
          if (v4.z > best_v || (v4.z == best_v && base + 2u < best_i)) { best_v = v4.z; best_i = base + 2u; }
          if (v4.w > best_v || (v4.w == best_v && base + 3u < best_i)) { best_v = v4.w; best_i = base + 3u; }
        }
      }
    } else {
      for (uint i4 = (start4 >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
        const float4 v4 = logits4[i4];
        const uint base = i4 << 2;
        consider(base + 0u, v4.x);
        consider(base + 1u, v4.y);
        consider(base + 2u, v4.z);
        consider(base + 3u, v4.w);
      }
    }
  }
  for (uint i = max(end4, start) + tid; i < end; i += 256u) {
    consider(i, logits[i]);
  }

  const float max_sg = simd_max(best_v);
  const uint cand = (max_sg == INFINITY) ? 0xFFFFFFFFu : ((best_v == max_sg) ? best_i : 0xFFFFFFFFu);
  const uint win = (max_sg == INFINITY) ? 0xFFFFFFFFu : simd_min(cand);
  if (lane == 0) {
    sg_val[sg] = max_sg;
    sg_idx[sg] = win;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float g_v = sg_val[0];
    uint g_i = sg_idx[0];
    for (uint s = 1; s < 8; ++s) {
      if (sg_val[s] == INFINITY) {
        g_v = INFINITY;
        g_i = 0xFFFFFFFFu;
      } else if (g_v != INFINITY && (sg_val[s] > g_v || (sg_val[s] == g_v && sg_idx[s] < g_i))) {
        g_v = sg_val[s];
        g_i = sg_idx[s];
      }
    }
    partials[group].val = g_v;
    partials[group].idx = g_i;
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
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
