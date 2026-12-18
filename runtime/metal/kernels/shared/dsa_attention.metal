#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/NemoChonk.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>
using namespace metal;

inline ulong dsa_phys_pos(device const uint *page_table, uint logical_pos) {
  return ulong(page_table[logical_pos / SPLASH_TARGET_KV_BLOCK_TOKENS]) * SPLASH_TARGET_KV_BLOCK_TOKENS +
         ulong(logical_pos % SPLASH_TARGET_KV_BLOCK_TOKENS);
}

// Block-scaled FP8 E4M3FN with per-128-channel UE8M0 power-of-two scale
// (matches Mistral 5 Nano reference KV/indexer cache quantization; halves KV memory & bandwidth).
inline uchar encode_fp8_e4m3(float v) {
  const uint sign = v < 0.0f ? 0x80u : 0u;
  const float a = min(abs(v), 448.0f);
  if (a < 0x1p-6f) {
    const uint q = uint(rint(a * 512.0f));
    return uchar(sign | q);
  }
  const int e = int(floor(log2(a)));
  const float step = exp2(float(e - 3));
  const uint q = uint(rint(a / step));
  if (q >= 16u) {
    const uint exp_bits = uint(min(e + 8, 15));
    return uchar(sign | (exp_bits << 3));
  }
  return uchar(sign | (uint(e + 7) << 3) | (q - 8u));
}

constant half kFp8E4m3Lut[256] = {
  0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
  0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
  0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
  0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
  0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
  0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
  0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
  1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
  2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
  4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
  8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
  16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
  32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
  64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
  128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
  256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
  -0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h,
  -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
  -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h,
  -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
  -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h,
  -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
  -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h,
  -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
  -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h,
  -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
  -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h,
  -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
  -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h,
  -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
  -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h,
  -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h,
};

inline float4 decode_fp8_e4m3_unscaled_4(uint packed) {
  return float4(half4(kFp8E4m3Lut[packed & 0xFFu], kFp8E4m3Lut[(packed >> 8) & 0xFFu],
                      kFp8E4m3Lut[(packed >> 16) & 0xFFu], kFp8E4m3Lut[packed >> 24]));
}

inline float4 decode_fp8_e4m3_4(uint packed, float scale) {
  return decode_fp8_e4m3_unscaled_4(packed) * scale;
}

inline uint fp8_block_scale_exp(float val, threadgroup float *red, uint lane, uint sg) {
  const float peak = simd_max(abs(val));
  if (lane == 0u) red[sg] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mx = max(max(red[0], red[1]), max(red[2], red[3]));
  return uint(clamp(int(ceil(log2(max(mx, 1e-10f) / 448.0f))) + 127, 1, 254));
}

// Write K, V (from fused qkv [rows, 4608]) and LayerNorm'd indexer K (from ik_raw [rows, 128])
// as block-scaled FP8 E4M3 + UE8M0 scales (per 128 channels) into the layer's paged caches.
// Grid: (rows, 1, 1), TG: (128, 1, 1).
kernel void nemo_dsa_write_cache(device const bfloat *qkv [[buffer(0)]],
                                 device const bfloat *ik_raw [[buffer(1)]],
                                 device const float *k_norm_w [[buffer(2)]],
                                 device const float *k_norm_b [[buffer(3)]],
                                 device uchar *k_cache [[buffer(4)]],
                                 device uchar *k_scales [[buffer(5)]],
                                 device uchar *v_cache [[buffer(6)]],
                                 device uchar *v_scales [[buffer(7)]],
                                 device uchar *ik_cache [[buffer(8)]],
                                 device uchar *ik_scales [[buffer(9)]],
                                 device const uint *page_table [[buffer(10)]],
                                 constant NemoDsaWriteParams &p [[buffer(11)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4];
  const uint r = group;
  if (r >= p.rows) return;
  const ulong pos = dsa_phys_pos(page_table, p.first_pos + r);

  device const bfloat *qkv_row = qkv + ulong(r) * p.qkv_stride;
  const uint k_off = p.qkv_stride - 2u * p.head_dim;
  const uint v_off = p.qkv_stride - p.head_dim;
  const uint kv_blocks = p.head_dim >> 7;
  for (uint blk = 0u; blk < kv_blocks; ++blk) {
    const uint d = blk * 128u + tid;
    const float kv = float(qkv_row[k_off + d]);
    const uint k_exp = fp8_block_scale_exp(kv, red, lane, sg);
    const float k_sc = as_type<float>(k_exp << 23);
    k_cache[pos * p.head_dim + d] = encode_fp8_e4m3(kv / k_sc);
    if (tid == 0u) k_scales[pos * kv_blocks + blk] = uchar(k_exp);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float vv = float(qkv_row[v_off + d]);
    const uint v_exp = fp8_block_scale_exp(vv, red, lane, sg);
    const float v_sc = as_type<float>(v_exp << 23);
    v_cache[pos * p.head_dim + d] = encode_fp8_e4m3(vv / v_sc);
    if (tid == 0u) v_scales[pos * kv_blocks + blk] = uchar(v_exp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float x = float(ik_raw[ulong(r) * p.idx_dim + tid]);
  const float sum_sg = simd_sum(x);
  if (lane == 0u) red[sg] = sum_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = (red[0] + red[1] + red[2] + red[3]) / float(p.idx_dim);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float diff = x - mean;
  const float var_sg = simd_sum(diff * diff);
  if (lane == 0u) red[sg] = var_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(p.idx_dim) + p.k_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float ik_val = float(bfloat(diff * rstd * k_norm_w[tid] + k_norm_b[tid]));
  const uint ik_exp = fp8_block_scale_exp(ik_val, red, lane, sg);
  const float ik_sc = as_type<float>(ik_exp << 23);
  ik_cache[pos * p.idx_dim + tid] = encode_fp8_e4m3(ik_val / ik_sc);
  if (tid == 0u) ik_scales[pos] = uchar(ik_exp);
}

// Compute Lightning Indexer scores for decode / small q_rows (< 8) over FP8 E4M3 ik_cache:
// score[r, s] = scale[s] * sum_{h=0..3} (iw[r, h] * weight_scale) * max(0, dot(iq[r, h], ik_unscaled[s]))
// Each simdgroup scans one full 32-token physical page sequentially with Q kept in registers
// (zero threadgroup memory, zero barriers, one page-table lookup per 32 keys, half DRAM traffic).
// Grid: ((kv_len + 127) / 128, q_rows, 1), TG: (32, 4, 1) = 128 threads.
kernel void nemo_dsa_indexer_scores(device const bfloat *iq [[buffer(0)]],
                                    device const uchar *ik_cache [[buffer(1)]],
                                    device const uchar *ik_scales [[buffer(2)]],
                                    device const float *iw [[buffer(3)]],
                                    device float *scores [[buffer(4)]],
                                    device const uint *page_table [[buffer(5)]],
                                    constant NemoDsaIndexerParams &p [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(SPLASH_TARGET_KV_BLOCK_TOKENS == 32u, "indexer scores assume 32-token KV pages");
  const uint r = group.y;
  if (r >= p.q_rows) return;
  const uint pos = p.first_pos + r;
  if (pos + 1u <= p.top_k) return;

  const uint s_base = group.x * 128u + sg * 32u;
  if (s_base >= p.kv_len) return;

  device const bfloat4 *iq4 = reinterpret_cast<device const bfloat4 *>(iq + ulong(r) * p.idx_heads * p.idx_dim);
  const float4 q0 = float4(iq4[0u * 32u + lane]);
  const float4 q1 = float4(iq4[1u * 32u + lane]);
  const float4 q2 = float4(iq4[2u * 32u + lane]);
  const float4 q3 = float4(iq4[3u * 32u + lane]);

  device const float *iw_row = iw + ulong(r) * p.iw_stride;
  const float w0 = iw_row[0] * p.weight_scale;
  const float w1 = iw_row[1] * p.weight_scale;
  const float w2 = iw_row[2] * p.weight_scale;
  const float w3 = iw_row[3] * p.weight_scale;

  const ulong page_phys = ulong(page_table[s_base >> 5]) << 5;
  device float *dst_row = scores + ulong(r) * p.score_stride;
  const uint limit = min(32u, p.kv_len - s_base);

  for (uint j = 0u; j < limit; ++j) {
    const uint s = s_base + j;
    if (s > pos) {
      if (lane == 0u) dst_row[s] = -INFINITY;
      continue;
    }
    const ulong phys = page_phys + j;
    const uint packed = reinterpret_cast<device const uint *>(ik_cache + phys * 128u)[lane];
    const float4 kv = decode_fp8_e4m3_unscaled_4(packed);
    const float d0 = simd_sum(dot(q0, kv));
    const float d1 = simd_sum(dot(q1, kv));
    const float d2 = simd_sum(dot(q2, kv));
    const float d3 = simd_sum(dot(q3, kv));
    if (lane == 0u) {
      const float sc = as_type<float>(uint(ik_scales[phys]) << 23);
      dst_row[s] = (max(d0, 0.0f) * w0 + max(d1, 0.0f) * w1 + max(d2, 0.0f) * w2 + max(d3, 0.0f) * w3) * sc;
    }
  }
}

// Query-tiled 16x32 simdgroup MMA Lightning Indexer scores for prefill (q_rows >= 8) over FP8 ik_cache.
// Loads one 32-token FP8 page of ik_cache once via coalesced uint4 (2 loads/thread) and shares it
// across 16 query rows and all 4 indexer heads (32x less DRAM traffic vs BF16 single-row scoring).
// TG memory: 12,928 B <= 16 KiB (2 concurrent TGs/core on Apple7).
// Grid: ((kv_len + 31) / 32, (q_rows + 15) / 16, 1), TG: (32, 4, 1) = 128 threads.
kernel void nemo_dsa_indexer_scores_prefill(device const bfloat *iq [[buffer(0)]],
                                            device const uchar *ik_cache [[buffer(1)]],
                                            device const uchar *ik_scales [[buffer(2)]],
                                            device const float *iw [[buffer(3)]],
                                            device float *scores [[buffer(4)]],
                                            device const uint *page_table [[buffer(5)]],
                                            constant NemoDsaIndexerParams &p [[buffer(6)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]]) {
  static_assert(SPLASH_TARGET_KV_BLOCK_TOKENS == 32u, "indexer scores prefill assumes 32-token KV pages");
  constexpr uint kStride = 132u;       // 128 + 4 halfs padding
  threadgroup half sk[32u * kStride];  // 8,448 B
  threadgroup half sq[16u * kStride];  // 4,224 B
  threadgroup float sw[16u * 4u];      // 256 B

  const uint r_base = group.y * 16u;
  const uint k_base = group.x * 32u;
  if (r_base >= p.q_rows || k_base >= p.kv_len) return;
  const uint r_len = min(16u, p.q_rows - r_base);
  const uint k_len = min(32u, p.kv_len - k_base);
  const uint max_pos = p.first_pos + r_base + r_len - 1u;
  if (max_pos + 1u <= p.top_k) return;

  const uint tid = sg * 32u + lane;
  if (k_base > max_pos) {
    for (uint idx = tid; idx < r_len * k_len; idx += 128u) {
      const uint rl = idx / k_len;
      const uint j = idx - rl * k_len;
      const uint pos = p.first_pos + r_base + rl;
      if (pos + 1u > p.top_k) {
        scores[ulong(r_base + rl) * p.score_stride + (k_base + j)] = -INFINITY;
      }
    }
    return;
  }

  const ulong page_phys = ulong(page_table[group.x]) << 5;
  // 32 rows x 8 uint4s (16 FP8 bytes each) = 256 loads across 128 threads = 2 loads/thread.
  for (uint idx = tid; idx < 256u; idx += 128u) {
    const uint j = idx >> 3;
    const uint vec = idx & 7u;
    threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(sk + j * kStride + vec * 16u);
    if (j < k_len) {
      const ulong phys = page_phys + j;
      const uint4 packed = reinterpret_cast<device const uint4 *>(ik_cache + phys * 128u)[vec];
      const float sc = as_type<float>(uint(ik_scales[phys]) << 23);
      dst[0] = half4(decode_fp8_e4m3_4(packed.x, sc));
      dst[1] = half4(decode_fp8_e4m3_4(packed.y, sc));
      dst[2] = half4(decode_fp8_e4m3_4(packed.z, sc));
      dst[3] = half4(decode_fp8_e4m3_4(packed.w, sc));
    } else {
      dst[0] = half4(0.0h);
      dst[1] = half4(0.0h);
      dst[2] = half4(0.0h);
      dst[3] = half4(0.0h);
    }
  }
  if (tid < 64u) {
    const uint rl = tid >> 2;
    const uint h = tid & 3u;
    sw[tid] = (rl < r_len) ? (iw[ulong(r_base + rl) * p.iw_stride + h] * p.weight_scale) : 0.0f;
  }

  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint k0_row = sg * 8u + l.fn;
  const uint k1_row = k0_row + 1u;
  float2 total0 = float2(0.0f);
  float2 total1 = float2(0.0f);

  for (uint h = 0; h < 4u; ++h) {
    for (uint idx = tid; idx < 512u; idx += 128u) {
      const uint rl = idx >> 5;
      const uint vec = idx & 31u;
      half4 v = half4(0.0h);
      if (rl < r_len) {
        v = half4(float4(*reinterpret_cast<device const bfloat4 *>(
            iq + (ulong(r_base + rl) * 4u + h) * 128u + vec * 4u)));
      }
      *reinterpret_cast<threadgroup half4 *>(sq + rl * kStride + vec * 4u) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 d0 = float2(0.0f);
    float2 d1 = float2(0.0f);
    for (uint d = 0; d < 128u; d += 8u) {
      const half2 a0 = *reinterpret_cast<threadgroup const half2 *>(sq + ulong(l.fm) * kStride + d + l.fn);
      const half2 a1 = *reinterpret_cast<threadgroup const half2 *>(sq + ulong(8u + l.fm) * kStride + d + l.fn);
      const half2 bk = half2(sk[k0_row * kStride + d + l.fm], sk[k1_row * kStride + d + l.fm]);
      sgmatrix::mma_acc<half>(d0, a0, bk);
      sgmatrix::mma_acc<half>(d1, a1, bk);
    }
    total0 += max(d0, float2(0.0f)) * sw[l.fm * 4u + h];
    total1 += max(d1, float2(0.0f)) * sw[(8u + l.fm) * 4u + h];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint s0 = k_base + k0_row;
  const uint s1 = k_base + k1_row;
  if (l.fm < r_len) {
    const uint r0 = r_base + l.fm;
    const uint pos0 = p.first_pos + r0;
    if (pos0 + 1u > p.top_k) {
      device float *dst0 = scores + ulong(r0) * p.score_stride;
      if (s0 < p.kv_len) dst0[s0] = (s0 <= pos0) ? total0.x : -INFINITY;
      if (s1 < p.kv_len) dst0[s1] = (s1 <= pos0) ? total0.y : -INFINITY;
    }
  }
  if (8u + l.fm < r_len) {
    const uint r1 = r_base + 8u + l.fm;
    const uint pos1 = p.first_pos + r1;
    if (pos1 + 1u > p.top_k) {
      device float *dst1 = scores + ulong(r1) * p.score_stride;
      if (s0 < p.kv_len) dst1[s0] = (s0 <= pos1) ? total1.x : -INFINITY;
      if (s1 < p.kv_len) dst1[s1] = (s1 <= pos1) ? total1.y : -INFINITY;
    }
  }
}

inline uint nemo_float_to_ordered(float f) {
  if (f == 0.0f) f = 0.0f;
  const uint bits = as_type<uint>(f);
  const uint mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return bits ^ mask;
}

// Exact 3-pass (11+11+10-bit) radix select for top_k (=2048) causal positions per query row (prefill).
// Uses 2048-bin TG histograms (8 KiB TG mem -> 2 TGs/core on Apple7) and parallel prefix scan.
// Grid: (q_rows, 1, 1), TG: (256, 1, 1).
kernel void nemo_dsa_indexer_topk(device const float *scores [[buffer(0)]],
                                  device uint *topk_idx [[buffer(1)]],
                                  constant NemoDsaIndexerParams &p [[buffer(2)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[2048];
  threadgroup uint sg_totals[8];
  threadgroup uint shared_state[3];

  const uint r = group;
  if (r >= p.q_rows) return;
  const uint pos = p.first_pos + r;
  const uint n = pos + 1u;
  if (n <= p.top_k) return;

  device const float *row_scores = scores + ulong(r) * p.score_stride;
  device uint *row_topk = topk_idx + ulong(r) * p.top_k;

  uint prefix = 0u;
  uint prefix_mask = 0u;
  uint rem = p.top_k;

  for (uint pass = 0; pass < 3u; ++pass) {
    const uint shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
    const uint nbins = (pass == 2u) ? 1024u : 2048u;
    const uint bin_mask = nbins - 1u;
    const uint per_thread = nbins >> 8;  // 8 or 4

    for (uint b = tid; b < nbins; b += 256u) {
      atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pass == 0u && (reinterpret_cast<ulong>(row_scores) & 15u) == 0u) {
      const uint quads = n >> 2;
      device const float4 *s4 = reinterpret_cast<device const float4 *>(row_scores);
      uint zeros = 0u;
      for (uint q = tid; q < quads; q += 256u) {
        const float4 v = s4[q];
#pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
          const uint key = nemo_float_to_ordered(v[c]);
          if (key == 0x80000000u) ++zeros;
          else atomic_fetch_add_explicit(&hist[key >> 21], 1u, memory_order_relaxed);
        }
      }
      const uint tail = (quads << 2) + tid;
      if (tail < n) {
        const uint key = nemo_float_to_ordered(row_scores[tail]);
        if (key == 0x80000000u) ++zeros;
        else atomic_fetch_add_explicit(&hist[key >> 21], 1u, memory_order_relaxed);
      }
      zeros = simd_sum(zeros);
      if (lane == 0u && zeros) atomic_fetch_add_explicit(&hist[1024u], zeros, memory_order_relaxed);
    } else if (pass != 0u && (reinterpret_cast<ulong>(row_scores) & 15u) == 0u) {
      const uint quads = n >> 2;
      device const float4 *s4 = reinterpret_cast<device const float4 *>(row_scores);
      for (uint q = tid; q < quads; q += 256u) {
        const float4 v = s4[q];
#pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
          const uint key = nemo_float_to_ordered(v[c]);
          if ((key & prefix_mask) == prefix) {
            atomic_fetch_add_explicit(&hist[(key >> shift) & bin_mask], 1u, memory_order_relaxed);
          }
        }
      }
      const uint tail = (quads << 2) + tid;
      if (tail < n) {
        const uint key = nemo_float_to_ordered(row_scores[tail]);
        if ((key & prefix_mask) == prefix) {
          atomic_fetch_add_explicit(&hist[(key >> shift) & bin_mask], 1u, memory_order_relaxed);
        }
      }
    } else {
      for (uint i = tid; i < n; i += 256u) {
        const uint key = nemo_float_to_ordered(row_scores[i]);
        if (pass == 0u || (key & prefix_mask) == prefix) {
          atomic_fetch_add_explicit(&hist[(key >> shift) & bin_mask], 1u, memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel descending scan across 256 threads (each thread owns `per_thread` contiguous high-to-low bins).
    uint local_c[8];
    uint my_sum = 0u;
    const uint b_hi = nbins - 1u - tid * per_thread;
    for (uint k = 0; k < per_thread; ++k) {
      const uint c = atomic_load_explicit(&hist[b_hi - k], memory_order_relaxed);
      local_c[k] = c;
      my_sum += c;
    }
    const uint sg_ex = simd_prefix_exclusive_sum(my_sum);
    if (lane == 31u) sg_totals[sg] = sg_ex + my_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_before = 0u;
    for (uint s = 0; s < sg; ++s) sg_before += sg_totals[s];
    const uint before = sg_before + sg_ex;
    if (before < rem && rem <= before + my_sum) {
      uint cum = before;
      for (uint k = 0; k < per_thread; ++k) {
        if (cum + local_c[k] >= rem) {
          const uint chosen = b_hi - k;
          shared_state[0] = prefix | (chosen << shift);
          shared_state[1] = rem - cum;
          break;
        }
        cum += local_c[k];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = shared_state[0];
    rem = shared_state[1];
    prefix_mask |= (bin_mask << shift);
  }

  const uint threshold = prefix;
  uint out_count = 0u;
  for (uint base = 0; base < n; base += 256u) {
    const uint idx = base + tid;
    const uint match = (idx < n && nemo_float_to_ordered(row_scores[idx]) > threshold) ? 1u : 0u;
    const uint sg_rank = simd_prefix_exclusive_sum(match);
    if (lane == 31u) sg_totals[sg] = sg_rank + match;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint block_prefix = 0u;
    uint chunk_total = 0u;
    for (uint s = 0; s < 8u; ++s) {
      if (s < sg) block_prefix += sg_totals[s];
      chunk_total += sg_totals[s];
    }
    if (match) {
      const uint dst_slot = out_count + block_prefix + sg_rank;
      if (dst_slot < p.top_k) row_topk[dst_slot] = idx;
    }
    out_count += chunk_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint base = 0; base < n && out_count < p.top_k; base += 256u) {
    const uint idx = base + tid;
    const uint match = (idx < n && nemo_float_to_ordered(row_scores[idx]) == threshold) ? 1u : 0u;
    const uint sg_rank = simd_prefix_exclusive_sum(match);
    if (lane == 31u) sg_totals[sg] = sg_rank + match;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint block_prefix = 0u;
    uint chunk_total = 0u;
    for (uint s = 0; s < 8u; ++s) {
      if (s < sg) block_prefix += sg_totals[s];
      chunk_total += sg_totals[s];
    }
    if (match) {
      const uint dst_slot = out_count + block_prefix + sg_rank;
      if (dst_slot < p.top_k) row_topk[dst_slot] = idx;
    }
    out_count += chunk_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Scratch layout for multi-TG decode radix top-K (uint32_t array):
//   [0 .. 2047]    : global histogram (2048 bins, kept zeroed between calls)
//   [2048]         : prefix
//   [2049]         : prefix_mask
//   [2050]         : rem
//   [2051]         : out_count
//   [2052 .. 2115] : tg_ties[0..63]
constant constexpr uint kTopkStateBase = 2048u;
constant constexpr uint kTopkTiesBase = 2052u;

// Pass 0/1/2 histogram across G threadgroups for q_rows=1 decode.
// Uses 2-way replicated TG histograms (16 KiB -> 2 TGs/core on Apple7), coalesced float4 loads,
// and a simd_sum zero-score fast path (skipping TG atomics for ReLU-zeroed scores).
// Grid: (groups, 1, 1), TG: (256, 1, 1).
kernel void nemo_dsa_topk_decode_hist(device const float *scores [[buffer(0)]],
                                      device atomic_uint *scratch [[buffer(1)]],
                                      constant NemoDsaTopkPassParams &p [[buffer(2)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint tg_hist[2][2048];
  const uint n = p.first_pos + 1u;
  if (n <= p.top_k || group >= p.groups) return;

  const uint shift = (p.pass == 0u) ? 21u : ((p.pass == 1u) ? 10u : 0u);
  const uint nbins = (p.pass == 2u) ? 1024u : 2048u;
  const uint bin_mask = nbins - 1u;
  const uint replica = tid & 1u;

  for (uint b = tid; b < nbins; b += 256u) {
    atomic_store_explicit(&tg_hist[0][b], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_hist[1][b], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint prefix = (p.pass == 0u) ? 0u : atomic_load_explicit(&scratch[kTopkStateBase + 0u], memory_order_relaxed);
  const uint pmask = (p.pass == 0u) ? 0u : atomic_load_explicit(&scratch[kTopkStateBase + 1u], memory_order_relaxed);
  const uint chunk = ((n + p.groups - 1u) / p.groups + 3u) & ~3u;
  const uint s0 = min(n, group * chunk);
  const uint s1 = min(n, s0 + chunk);

  if (s0 < s1) {
    const uint count = s1 - s0;
    const bool aligned = (reinterpret_cast<ulong>(scores + s0) & 15u) == 0u;
    if (p.pass == 0u) {
      uint zeros = 0u;
      if (aligned) {
        const uint quads = count >> 2;
        device const float4 *s4 = reinterpret_cast<device const float4 *>(scores + s0);
        for (uint q = tid; q < quads; q += 256u) {
          const float4 v = s4[q];
#pragma unroll
          for (uint c = 0u; c < 4u; ++c) {
            const uint key = nemo_float_to_ordered(v[c]);
            if (key == 0x80000000u) ++zeros;
            else atomic_fetch_add_explicit(&tg_hist[replica][key >> 21], 1u, memory_order_relaxed);
          }
        }
        const uint tail = s0 + (quads << 2) + tid;
        if (tail < s1) {
          const uint key = nemo_float_to_ordered(scores[tail]);
          if (key == 0x80000000u) ++zeros;
          else atomic_fetch_add_explicit(&tg_hist[replica][key >> 21], 1u, memory_order_relaxed);
        }
      } else {
        for (uint i = s0 + tid; i < s1; i += 256u) {
          const uint key = nemo_float_to_ordered(scores[i]);
          if (key == 0x80000000u) ++zeros;
          else atomic_fetch_add_explicit(&tg_hist[replica][key >> 21], 1u, memory_order_relaxed);
        }
      }
      zeros = simd_sum(zeros);
      if (lane == 0u && zeros) atomic_fetch_add_explicit(&tg_hist[0][1024u], zeros, memory_order_relaxed);
    } else if (aligned) {
      const uint quads = count >> 2;
      device const float4 *s4 = reinterpret_cast<device const float4 *>(scores + s0);
      for (uint q = tid; q < quads; q += 256u) {
        const float4 v = s4[q];
#pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
          const uint key = nemo_float_to_ordered(v[c]);
          if ((key & pmask) == prefix) {
            atomic_fetch_add_explicit(&tg_hist[replica][(key >> shift) & bin_mask], 1u, memory_order_relaxed);
          }
        }
      }
      const uint tail = s0 + (quads << 2) + tid;
      if (tail < s1) {
        const uint key = nemo_float_to_ordered(scores[tail]);
        if ((key & pmask) == prefix) {
          atomic_fetch_add_explicit(&tg_hist[replica][(key >> shift) & bin_mask], 1u, memory_order_relaxed);
        }
      }
    } else {
      for (uint i = s0 + tid; i < s1; i += 256u) {
        const uint key = nemo_float_to_ordered(scores[i]);
        if ((key & pmask) == prefix) {
          atomic_fetch_add_explicit(&tg_hist[replica][(key >> shift) & bin_mask], 1u, memory_order_relaxed);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint b = tid; b < nbins; b += 256u) {
    const uint c = atomic_load_explicit(&tg_hist[0][b], memory_order_relaxed) +
                   atomic_load_explicit(&tg_hist[1][b], memory_order_relaxed);
    if (c) atomic_fetch_add_explicit(&scratch[b], c, memory_order_relaxed);
  }
}

// Single-TG reduction over global_hist[0..nbins-1] + instant reset to zero.
// Grid: (1, 1, 1), TG: (256, 1, 1).
kernel void nemo_dsa_topk_decode_step(device uint *scratch [[buffer(0)]],
                                      constant NemoDsaTopkPassParams &p [[buffer(1)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_totals[8];
  const uint n = p.first_pos + 1u;
  if (n <= p.top_k) return;

  const uint shift = (p.pass == 0u) ? 21u : ((p.pass == 1u) ? 10u : 0u);
  const uint nbins = (p.pass == 2u) ? 1024u : 2048u;
  const uint per_thread = nbins >> 8;

  uint local_c[8];
  uint my_sum = 0u;
  const uint b_hi = nbins - 1u - tid * per_thread;
  for (uint k = 0; k < per_thread; ++k) {
    const uint b = b_hi - k;
    const uint c = scratch[b];
    scratch[b] = 0u;
    local_c[k] = c;
    my_sum += c;
  }

  const uint sg_ex = simd_prefix_exclusive_sum(my_sum);
  if (lane == 31u) sg_totals[sg] = sg_ex + my_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint sg_before = 0u;
  for (uint s = 0; s < sg; ++s) sg_before += sg_totals[s];
  const uint before = sg_before + sg_ex;

  const uint prefix = (p.pass == 0u) ? 0u : scratch[kTopkStateBase + 0u];
  const uint pmask = (p.pass == 0u) ? 0u : scratch[kTopkStateBase + 1u];
  const uint rem = (p.pass == 0u) ? p.top_k : scratch[kTopkStateBase + 2u];
  if (p.pass == 0u && tid == 0u) {
    scratch[kTopkStateBase + 3u] = 0u;
  }

  if (before < rem && rem <= before + my_sum) {
    uint cum = before;
    for (uint k = 0; k < per_thread; ++k) {
      if (cum + local_c[k] >= rem) {
        const uint chosen = b_hi - k;
        scratch[kTopkStateBase + 0u] = prefix | (chosen << shift);
        scratch[kTopkStateBase + 1u] = pmask | ((nbins - 1u) << shift);
        scratch[kTopkStateBase + 2u] = rem - cum;
        break;
      }
      cum += local_c[k];
    }
  }
}

// Multi-TG scatter of indices strictly > threshold + per-TG tie counts.
// Grid: (groups, 1, 1), TG: (256, 1, 1).
kernel void nemo_dsa_topk_decode_gather_gt(device const float *scores [[buffer(0)]],
                                           device atomic_uint *scratch [[buffer(1)]],
                                           device uint *topk_idx [[buffer(2)]],
                                           constant NemoDsaTopkPassParams &p [[buffer(3)]],
                                           uint group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_totals[8];
  threadgroup uint shared_base;
  const uint n = p.first_pos + 1u;
  if (n <= p.top_k || group >= p.groups) return;

  const uint threshold = atomic_load_explicit(&scratch[kTopkStateBase + 0u], memory_order_relaxed);
  const uint chunk = ((n + p.groups - 1u) / p.groups + 3u) & ~3u;
  const uint s0 = min(n, group * chunk);
  const uint s1 = min(n, s0 + chunk);

  uint eq_local = 0u;
  for (uint base = s0; base < s1; base += 256u) {
    const uint idx = base + tid;
    const bool valid = idx < s1;
    const uint key = valid ? nemo_float_to_ordered(scores[idx]) : 0u;
    const uint is_gt = (valid && key > threshold) ? 1u : 0u;
    eq_local += (valid && key == threshold) ? 1u : 0u;

    const uint sg_rank = simd_prefix_exclusive_sum(is_gt);
    if (lane == 31u) sg_totals[sg] = sg_rank + is_gt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint block_prefix = 0u;
    uint chunk_total = 0u;
    for (uint s = 0; s < 8u; ++s) {
      if (s < sg) block_prefix += sg_totals[s];
      chunk_total += sg_totals[s];
    }
    if (chunk_total > 0u) {
      if (tid == 0u) {
        shared_base = atomic_fetch_add_explicit(&scratch[kTopkStateBase + 3u], chunk_total, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (is_gt) {
        const uint dst = shared_base + block_prefix + sg_rank;
        if (dst < p.top_k) topk_idx[dst] = idx;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint sg_eq = simd_sum(eq_local);
  if (lane == 0u) sg_totals[sg] = sg_eq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tot = 0u;
    for (uint s = 0; s < 8u; ++s) tot += sg_totals[s];
    atomic_store_explicit(&scratch[kTopkTiesBase + group], tot, memory_order_relaxed);
  }
}

// Multi-TG deterministic ascending-index scatter of ties (== threshold).
// Grid: (groups, 1, 1), TG: (256, 1, 1).
kernel void nemo_dsa_topk_decode_gather_eq(device const float *scores [[buffer(0)]],
                                           device const uint *scratch [[buffer(1)]],
                                           device uint *topk_idx [[buffer(2)]],
                                           constant NemoDsaTopkPassParams &p [[buffer(3)]],
                                           uint group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint sg_totals[8];
  const uint n = p.first_pos + 1u;
  if (n <= p.top_k || group >= p.groups) return;

  const uint my_ties = scratch[kTopkTiesBase + group];
  const uint rem = scratch[kTopkStateBase + 2u];
  if (my_ties == 0u || rem == 0u) return;

  uint before_ties = 0u;
  for (uint g = 0; g < group; ++g) before_ties += scratch[kTopkTiesBase + g];
  if (before_ties >= rem) return;

  const uint threshold = scratch[kTopkStateBase + 0u];
  const uint gt_total = scratch[kTopkStateBase + 3u];
  const uint chunk = ((n + p.groups - 1u) / p.groups + 3u) & ~3u;
  const uint s0 = min(n, group * chunk);
  const uint s1 = min(n, s0 + chunk);

  uint written = 0u;
  for (uint base = s0; base < s1 && before_ties + written < rem; base += 256u) {
    const uint idx = base + tid;
    const uint is_eq = (idx < s1 && nemo_float_to_ordered(scores[idx]) == threshold) ? 1u : 0u;
    const uint sg_rank = simd_prefix_exclusive_sum(is_eq);
    if (lane == 31u) sg_totals[sg] = sg_rank + is_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint block_prefix = 0u;
    uint chunk_total = 0u;
    for (uint s = 0; s < 8u; ++s) {
      if (s < sg) block_prefix += sg_totals[s];
      chunk_total += sg_totals[s];
    }
    if (is_eq) {
      const uint tie_pos = before_ties + written + block_prefix + sg_rank;
      if (tie_pos < rem && gt_total + tie_pos < p.top_k) {
        topk_idx[gt_total + tie_pos] = idx;
      }
    }
    written += chunk_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Apple7/8 simdgroup 8x8 MMA prefill kernel for MQA-16 (head_dim=256, NoPE) over FP8 E4M3 KV,
// dense causal (pos < top_k) or true sparse top-2048 gather (pos >= top_k).
// Keeps TG memory <= 16 KiB (2 TGs/core on Apple7!) by streaming K/V in 64-dim chunks (1 uint4/thread)
// while retaining full 32-key tiles for Q@K^T, online softmax, and P@V.
// Grid: (1, 1, q_rows), TG: (32, 4, 1) = 128 threads.
kernel void nemo_dsa_mqa_prefill(device const bfloat *qkv [[buffer(0)]],
                                 device const uchar *k_cache [[buffer(1)]],
                                 device const uchar *k_scales [[buffer(2)]],
                                 device const uchar *v_cache [[buffer(3)]],
                                 device const uchar *v_scales [[buffer(4)]],
                                 device const uint *topk_idx [[buffer(5)]],
                                 device bfloat *out [[buffer(6)]],
                                 device const uint *page_table [[buffer(7)]],
                                 constant NemoDsaMqaParams &p [[buffer(8)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kQStride = 260;  // 256 + 4 halfs padding (gcd(130, 32) == 2) -> 8320 B
  constexpr uint kKVStride = 68;  // 64 + 4 halfs padding -> 32 * 68 * 2 = 4352 B
  threadgroup half sq[16 * kQStride];   // 8320 B
  threadgroup half skv[32 * kKVStride]; // 4352 B (streams K/V in 4x 64-dim = 128-B cacheline chunks)
  threadgroup float s_buf[16 * 32];     // 2048 B
  threadgroup half p_buf[16 * 32];      // 1024 B
  threadgroup uint tile_idx[32];        // 128 B
  threadgroup float m_head[16];         // 64 B
  threadgroup float l_head[16];         // 64 B
  threadgroup float alpha_head[16];     // 64 B
  // Total TG memory = 16064 B <= 16384 B -> 2 concurrent threadgroups per Apple7 GPU core!

  const uint r = group.z;
  if (r >= p.q_rows) return;
  const uint tid = sg * 32 + lane;
  const uint pos = p.first_pos + r;
  const bool sparse = (pos + 1) > p.top_k;
  const uint total_keys = sparse ? p.top_k : (pos + 1);
  device const uint *row_topk = sparse ? (topk_idx + ulong(r) * p.top_k) : nullptr;
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);

  // Stage Q[16, 256] pre-scaled by attn_scale (=0.0625) into half TG memory.
  device const bfloat4 *q_src = reinterpret_cast<device const bfloat4 *>(qkv + ulong(r) * p.q_stride);
  for (uint idx = tid; idx < 1024; idx += 128) {
    const uint h = idx >> 6;
    const uint vec = idx & 63u;
    const float4 qv = float4(q_src[idx]) * p.attn_scale;
    *reinterpret_cast<threadgroup half4 *>(sq + h * kQStride + vec * 4) = half4(qv);
  }
  if (tid < 16) {
    m_head[tid] = -INFINITY;
    l_head[tid] = 0.0f;
  }

  // Persistent FP32 output accumulators: for each 64-col chunk c0..3, simdgroup sg owns cols [sg*16 .. sg*16+15]
  // (2 tiles of 8 columns per chunk = 8 tiles total per simdgroup).
  float2 o0[8], o1[8];
#pragma unroll
  for (uint c = 0; c < 8; ++c) {
    o0[c] = float2(0.0f);
    o1[c] = float2(0.0f);
  }

  const uint k0_row = sg * 8 + l.fn;
  const uint k1_row = k0_row + 1;

  for (uint tile_start = 0; tile_start < total_keys; tile_start += 32) {
    const uint tile_len = min(32u, total_keys - tile_start);
    if (tid < 32) {
      if (tid < tile_len) {
        const uint log_pos = sparse ? row_topk[tile_start + tid] : (tile_start + tid);
        tile_idx[tid] = uint(dsa_phys_pos(page_table, log_pos));
      } else {
        tile_idx[tid] = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1 & 2. Stream FP8 K[tile_len, 256] in four 64-dim chunks (1 uint4 = 16 FP8 bytes per thread) and accumulate S = Q @ K^T.
    float2 s0 = float2(0.0f);
    float2 s1 = float2(0.0f);
    for (uint chunk = 0; chunk < 4; ++chunk) {
      const uint d_base = chunk * 64u;
      const uint half_d = chunk >> 1;
      {
        const uint j = tid >> 2;
        const uint vec = tid & 3u;
        threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(skv + j * kKVStride + vec * 16u);
        if (j < tile_len) {
          const ulong phys = ulong(tile_idx[j]);
          const uint4 packed = reinterpret_cast<device const uint4 *>(k_cache + phys * 256u + d_base)[vec];
          const float sc = as_type<float>(uint(k_scales[phys * 2u + half_d]) << 23);
          dst[0] = half4(decode_fp8_e4m3_4(packed.x, sc));
          dst[1] = half4(decode_fp8_e4m3_4(packed.y, sc));
          dst[2] = half4(decode_fp8_e4m3_4(packed.z, sc));
          dst[3] = half4(decode_fp8_e4m3_4(packed.w, sc));
        } else {
          dst[0] = half4(0.0h);
          dst[1] = half4(0.0h);
          dst[2] = half4(0.0h);
          dst[3] = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint d = 0; d < 64; d += 8) {
        const half2 a0 = *reinterpret_cast<threadgroup const half2 *>(sq + ulong(l.fm) * kQStride + d_base + d + l.fn);
        const half2 a1 = *reinterpret_cast<threadgroup const half2 *>(sq + ulong(8 + l.fm) * kQStride + d_base + d + l.fn);
        const half2 bk = half2(skv[k0_row * kKVStride + d + l.fm], skv[k1_row * kKVStride + d + l.fm]);
        sgmatrix::mma_acc<half>(s0, a0, bk);
        sgmatrix::mma_acc<half>(s1, a1, bk);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    s_buf[l.fm * 32 + k0_row] = s0.x;
    s_buf[l.fm * 32 + k1_row] = s0.y;
    s_buf[(8 + l.fm) * 32 + k0_row] = s1.x;
    s_buf[(8 + l.fm) * 32 + k1_row] = s1.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Online softmax over 32 keys for all 16 heads (4 heads per simdgroup, 32 lanes = 32 keys).
    for (uint i = 0; i < 4; ++i) {
      const uint h = sg * 4 + i;
      const float sv = (lane < tile_len) ? s_buf[h * 32 + lane] : -INFINITY;
      const float rmax = simd_max(sv);
      const float m_old = m_head[h];
      const float m_new = max(m_old, rmax);
      const float alpha = (l_head[h] > 0.0f) ? exp(m_old - m_new) : 0.0f;
      const float w = (lane < tile_len) ? exp(sv - m_new) : 0.0f;
      const float rsum = simd_sum(w);
      p_buf[h * 32 + lane] = half(w);
      if (lane == 0) {
        alpha_head[h] = alpha;
        l_head[h] = l_head[h] * alpha + rsum;
        m_head[h] = m_new;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Rescale running O accumulators before P @ V.
    const float a0 = alpha_head[l.fm];
    const float a1 = alpha_head[8 + l.fm];
#pragma unroll
    for (uint c = 0; c < 8; ++c) {
      o0[c] *= a0;
      o1[c] *= a1;
    }

    // 5. Stream FP8 V[tile_len, 256] in four 64-dim chunks (1 uint4 = 16 FP8 bytes per thread) and accumulate P[16, 32] @ V[32, 64].
    const uint sg_col = sg * 16;
#pragma unroll
    for (uint chunk = 0; chunk < 4; ++chunk) {
      const uint d_base = chunk * 64u;
      const uint half_d = chunk >> 1;
      {
        const uint j = tid >> 2;
        const uint vec = tid & 3u;
        threadgroup half4 *dst = reinterpret_cast<threadgroup half4 *>(skv + j * kKVStride + vec * 16u);
        if (j < tile_len) {
          const ulong phys = ulong(tile_idx[j]);
          const uint4 packed = reinterpret_cast<device const uint4 *>(v_cache + phys * 256u + d_base)[vec];
          const float sc = as_type<float>(uint(v_scales[phys * 2u + half_d]) << 23);
          dst[0] = half4(decode_fp8_e4m3_4(packed.x, sc));
          dst[1] = half4(decode_fp8_e4m3_4(packed.y, sc));
          dst[2] = half4(decode_fp8_e4m3_4(packed.z, sc));
          dst[3] = half4(decode_fp8_e4m3_4(packed.w, sc));
        } else {
          dst[0] = half4(0.0h);
          dst[1] = half4(0.0h);
          dst[2] = half4(0.0h);
          dst[3] = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint o_idx = chunk * 2;
      float2 acc0a = o0[o_idx], acc1a = o1[o_idx];
      float2 acc0b = o0[o_idx + 1], acc1b = o1[o_idx + 1];
      for (uint k = 0; k < tile_len; k += 8) {
        const half2 p0 = *reinterpret_cast<threadgroup const half2 *>(p_buf + l.fm * 32 + k + l.fn);
        const half2 p1 = *reinterpret_cast<threadgroup const half2 *>(p_buf + (8 + l.fm) * 32 + k + l.fn);
        const uint v_row = (k + l.fm) * kKVStride + sg_col + l.fn;
        const half2 vv0 = *reinterpret_cast<threadgroup const half2 *>(skv + v_row);
        const half2 vv1 = *reinterpret_cast<threadgroup const half2 *>(skv + v_row + 8);
        sgmatrix::mma_acc<half>(acc0a, p0, vv0);
        sgmatrix::mma_acc<half>(acc1a, p1, vv0);
        sgmatrix::mma_acc<half>(acc0b, p0, vv1);
        sgmatrix::mma_acc<half>(acc1b, p1, vv1);
      }
      o0[o_idx] = acc0a; o1[o_idx] = acc1a;
      o0[o_idx + 1] = acc0b; o1[o_idx + 1] = acc1b;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Final normalization & coalesced BF16 store.
  const float inv0 = 1.0f / l_head[l.fm];
  const float inv1 = 1.0f / l_head[8 + l.fm];
  device bfloat *dst0 = out + ulong(r) * 4096 + ulong(l.fm) * 256 + sg * 16 + l.fn;
  device bfloat *dst1 = out + ulong(r) * 4096 + ulong(8 + l.fm) * 256 + sg * 16 + l.fn;
#pragma unroll
  for (uint chunk = 0; chunk < 4; ++chunk) {
    const uint col_off = chunk * 64;
    const uint o_idx = chunk * 2;
    *reinterpret_cast<device bfloat2 *>(dst0 + col_off) = bfloat2(o0[o_idx] * inv0);
    *reinterpret_cast<device bfloat2 *>(dst0 + col_off + 8) = bfloat2(o0[o_idx + 1] * inv0);
    *reinterpret_cast<device bfloat2 *>(dst1 + col_off) = bfloat2(o1[o_idx] * inv1);
    *reinterpret_cast<device bfloat2 *>(dst1 + col_off + 8) = bfloat2(o1[o_idx + 1] * inv1);
  }
}

// Helper for decode split-KV tile loading over block-scaled FP8 E4M3 K/V caches.
inline void dsa_load_kv_tile(device const uchar *k_cache,
                             device const uchar *k_scales,
                             device const uchar *v_cache,
                             device const uchar *v_scales,
                             device const uint *row_topk,
                             device const uint *page_table,
                             bool sparse,
                             uint tile_start,
                             uint tile_len,
                             uint tid,
                             threadgroup bfloat4 *kt,
                             threadgroup bfloat4 *vt) {
  for (uint iter = 0; iter < 2; ++iter) {
    const uint elem = iter * 512u + tid;
    const uint j = elem >> 6;
    const uint vec = elem & 63u;
    if (j < tile_len) {
      const uint log_pos = sparse ? row_topk[tile_start + j] : (tile_start + j);
      const ulong src_pos = dsa_phys_pos(page_table, log_pos);
      const uint half_d = vec >> 5;
      const uint k_packed = reinterpret_cast<device const uint *>(k_cache + src_pos * 256u)[vec];
      const uint v_packed = reinterpret_cast<device const uint *>(v_cache + src_pos * 256u)[vec];
      const float k_sc = as_type<float>(uint(k_scales[src_pos * 2u + half_d]) << 23);
      const float v_sc = as_type<float>(uint(v_scales[src_pos * 2u + half_d]) << 23);
      kt[elem] = bfloat4(decode_fp8_e4m3_4(k_packed, k_sc));
      vt[elem] = bfloat4(decode_fp8_e4m3_4(v_packed, v_sc));
    }
  }
}

// Split-KV MQA-16 decode (saturates all 32 GPU cores even at q_rows=1!).
// Grid: (splits, 1, q_rows), TG: (32, 16, 1) = 512 threads.
kernel void nemo_dsa_mqa_decode_split(device const bfloat *qkv [[buffer(0)]],
                                      device const uchar *k_cache [[buffer(1)]],
                                      device const uchar *k_scales [[buffer(2)]],
                                      device const uchar *v_cache [[buffer(3)]],
                                      device const uchar *v_scales [[buffer(4)]],
                                      device const uint *topk_idx [[buffer(5)]],
                                      device float *partial_m [[buffer(6)]],
                                      device float *partial_l [[buffer(7)]],
                                      device float *partial_o [[buffer(8)]],
                                      device const uint *page_table [[buffer(9)]],
                                      constant NemoDsaMqaParams &p [[buffer(10)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat4 kt[16 * 64];
  threadgroup bfloat4 vt[16 * 64];

  const uint sp = group.x;
  const uint r = group.z;
  if (sp >= p.splits || r >= p.q_rows) return;
  const uint h = sg;
  const uint tid = sg * 32 + lane;
  const uint pos = p.first_pos + r;
  const bool sparse = (pos + 1) > p.top_k;
  const uint total_keys = sparse ? p.top_k : (pos + 1);
  device const uint *row_topk = sparse ? (topk_idx + ulong(r) * p.top_k) : nullptr;

  const uint chunk = (total_keys + p.splits - 1) / p.splits;
  const uint k_begin = min(total_keys, sp * chunk);
  const uint k_end = min(total_keys, k_begin + chunk);

  const ulong slot = (ulong(r) * p.splits + sp) * p.n_heads + h;
  device float4 *po = reinterpret_cast<device float4 *>(partial_o + slot * 256);

  if (k_begin >= k_end) {
    if (lane == 0) {
      partial_m[slot] = -INFINITY;
      partial_l[slot] = 0.0f;
    }
    po[lane * 2] = float4(0.0f);
    po[lane * 2 + 1] = float4(0.0f);
    return;
  }

  device const bfloat4 *q_ptr = reinterpret_cast<device const bfloat4 *>(
      qkv + ulong(r) * p.q_stride + ulong(h) * 256);
  const float4 q0 = float4(q_ptr[lane * 2]);
  const float4 q1 = float4(q_ptr[lane * 2 + 1]);

  float4 o0 = float4(0.0f);
  float4 o1 = float4(0.0f);
  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (uint tile_start = k_begin; tile_start < k_end; tile_start += 16) {
    const uint tile_len = min(16u, k_end - tile_start);
    dsa_load_kv_tile(k_cache, k_scales, v_cache, v_scales, row_topk, page_table, sparse, tile_start, tile_len, tid, kt,
                     vt);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0; j < tile_len; ++j) {
      const uint base = j * 64 + lane * 2;
      const float4 k0 = float4(kt[base]);
      const float4 k1 = float4(kt[base + 1]);
      const float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.attn_scale;
      const float m_new = max(m_i, score);
      const float alpha = exp(m_i - m_new);
      const float w = exp(score - m_new);
      l_i = l_i * alpha + w;
      o0 = o0 * alpha + w * float4(vt[base]);
      o1 = o1 * alpha + w * float4(vt[base + 1]);
      m_i = m_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0) {
    partial_m[slot] = m_i;
    partial_l[slot] = l_i;
  }
  po[lane * 2] = o0;
  po[lane * 2 + 1] = o1;
}

// Combine split-KV partials into final BF16 MQA output [q_rows, 16, 256].
// Grid: (n_heads=16, q_rows, 1), TG: (256, 1, 1).
kernel void nemo_dsa_mqa_decode_reduce(device const float *partial_m [[buffer(0)]],
                                       device const float *partial_l [[buffer(1)]],
                                       device const float *partial_o [[buffer(2)]],
                                       device bfloat *out [[buffer(3)]],
                                       constant NemoDsaMqaParams &p [[buffer(4)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  const uint h = group.x;
  const uint r = group.y;
  if (h >= p.n_heads || r >= p.q_rows || tid >= 256) return;

  float m_max = -INFINITY;
  for (uint sp = 0; sp < p.splits; ++sp) {
    const ulong slot = (ulong(r) * p.splits + sp) * p.n_heads + h;
    if (partial_l[slot] > 0.0f) {
      m_max = max(m_max, partial_m[slot]);
    }
  }

  float l_tot = 0.0f;
  float o_tot = 0.0f;
  for (uint sp = 0; sp < p.splits; ++sp) {
    const ulong slot = (ulong(r) * p.splits + sp) * p.n_heads + h;
    const float ls = partial_l[slot];
    if (ls > 0.0f) {
      const float scale = exp(partial_m[slot] - m_max);
      l_tot += ls * scale;
      o_tot += partial_o[slot * 256 + tid] * scale;
    }
  }

  out[(ulong(r) * p.n_heads + h) * 256 + tid] = bfloat(o_tot / l_tot);
}
