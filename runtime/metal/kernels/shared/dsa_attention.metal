#include "metal/abi/NemoChonk.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>
using namespace metal;

inline ulong dsa_phys_pos(device const uint *page_table, uint logical_pos) {
  return (ulong(page_table[logical_pos >> 6]) << 6) | ulong(logical_pos & 63u);
}

// Write K, V (from fused qkv [rows, 4608]) and LayerNorm'd indexer K (from ik_raw [rows, 128])
// into the layer's paged caches at logical positions [first_pos, first_pos + rows).
// Grid: (rows, 1, 1), TG: (128, 1, 1).
kernel void nemo_dsa_write_cache(device const bfloat *qkv [[buffer(0)]],
                                 device const bfloat *ik_raw [[buffer(1)]],
                                 device const float *k_norm_w [[buffer(2)]],
                                 device const float *k_norm_b [[buffer(3)]],
                                 device bfloat *k_cache [[buffer(4)]],
                                 device bfloat *v_cache [[buffer(5)]],
                                 device bfloat *ik_cache [[buffer(6)]],
                                 device const uint *page_table [[buffer(7)]],
                                 constant NemoDsaWriteParams &p [[buffer(8)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4];
  const uint r = group;
  if (r >= p.rows) return;
  const ulong pos = dsa_phys_pos(page_table, p.first_pos + r);

  device const bfloat *qkv_row = qkv + ulong(r) * p.qkv_stride;
  const uint k_off = p.qkv_stride - 2 * p.head_dim;
  const uint v_off = p.qkv_stride - p.head_dim;
  for (uint d = tid; d < p.head_dim; d += 128) {
    k_cache[pos * p.head_dim + d] = qkv_row[k_off + d];
    v_cache[pos * p.head_dim + d] = qkv_row[v_off + d];
  }

  const float x = float(ik_raw[ulong(r) * p.idx_dim + tid]);
  const float sum_sg = simd_sum(x);
  if (lane == 0) red[sg] = sum_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = (red[0] + red[1] + red[2] + red[3]) / float(p.idx_dim);

  const float diff = x - mean;
  const float var_sg = simd_sum(diff * diff);
  if (lane == 0) red[sg] = var_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(p.idx_dim) + p.k_norm_eps);

  ik_cache[pos * p.idx_dim + tid] = bfloat(diff * rstd * k_norm_w[tid] + k_norm_b[tid]);
}

// Compute Lightning Indexer scores:
// score[r, s] = sum_{h=0..3} (iw[r, h] * weight_scale) * max(0, dot(iq[r, h], ik_cache[s]))
// for s <= first_pos + r, and -INFINITY for s > first_pos + r.
// Grid: ((kv_len + 31) / 32, q_rows, 1), TG: (32, 4, 1) = 128 threads.
kernel void nemo_dsa_indexer_scores(device const bfloat *iq [[buffer(0)]],
                                    device const bfloat *ik_cache [[buffer(1)]],
                                    device const float *iw [[buffer(2)]],
                                    device float *scores [[buffer(3)]],
                                    device const uint *page_table [[buffer(4)]],
                                    constant NemoDsaIndexerParams &p [[buffer(5)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 sq[4][32];
  threadgroup float sw[4];

  const uint r = group.y;
  const uint k_base = group.x * 32;
  if (r >= p.q_rows) return;
  const uint pos = p.first_pos + r;
  if (pos + 1 <= p.top_k) return;

  const uint tid = sg * 32 + lane;
  device const bfloat4 *iq4 = reinterpret_cast<device const bfloat4 *>(iq + ulong(r) * p.idx_heads * p.idx_dim);
  sq[tid / 32][tid % 32] = float4(iq4[tid]);
  if (tid < p.idx_heads) {
    sw[tid] = iw[ulong(r) * p.iw_stride + tid] * p.weight_scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float *dst_row = scores + ulong(r) * p.score_stride;
  for (uint j = 0; j < 8; ++j) {
    const uint s = k_base + sg * 8 + j;
    if (s >= p.kv_len) break;
    if (s > pos) {
      if (lane == 0) dst_row[s] = -INFINITY;
      continue;
    }
    const ulong phys_s = dsa_phys_pos(page_table, s);
    const float4 kv = float4(*reinterpret_cast<device const bfloat4 *>(ik_cache + phys_s * p.idx_dim + lane * 4));
    float total = 0.0f;
    for (uint h = 0; h < 4; ++h) {
      const float d = simd_sum(dot(sq[h][lane], kv));
      if (lane == 0) total += max(d, 0.0f) * sw[h];
    }
    if (lane == 0) dst_row[s] = total;
  }
}

inline uint nemo_float_to_ordered(float f) {
  if (f == 0.0f) f = 0.0f;
  const uint bits = as_type<uint>(f);
  const uint mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return bits ^ mask;
}

// Exact 4-pass 8-bit radix select for top_k (=2048) causal positions per query row.
// Grid: (q_rows, 1, 1), TG: (256, 1, 1).
kernel void nemo_dsa_indexer_topk(device const float *scores [[buffer(0)]],
                                  device uint *topk_idx [[buffer(1)]],
                                  constant NemoDsaIndexerParams &p [[buffer(2)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[256];
  threadgroup uint sg_totals[8];
  threadgroup uint shared_state[3];

  const uint r = group;
  if (r >= p.q_rows) return;
  const uint pos = p.first_pos + r;
  const uint n = pos + 1;
  if (n <= p.top_k) return;

  device const float *row_scores = scores + ulong(r) * p.score_stride;
  device uint *row_topk = topk_idx + ulong(r) * p.top_k;

  uint prefix = 0;
  uint prefix_mask = 0;
  uint rem = p.top_k;

  for (uint pass = 0; pass < 4; ++pass) {
    const uint shift = 24 - pass * 8;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n; i += 256) {
      const uint key = nemo_float_to_ordered(row_scores[i]);
      if ((key & prefix_mask) == prefix) {
        atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      uint cum = 0;
      uint chosen = 0;
      for (int b = 255; b >= 0; --b) {
        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (cum + c >= rem) {
          chosen = uint(b);
          break;
        }
        cum += c;
      }
      shared_state[0] = prefix | (chosen << shift);
      shared_state[1] = rem - cum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = shared_state[0];
    rem = shared_state[1];
    prefix_mask |= (0xFFu << shift);
  }

  const uint threshold = prefix;
  if (tid == 0) atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < n; i += 256) {
    if (nemo_float_to_ordered(row_scores[i]) > threshold) {
      const uint slot = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
      if (slot < p.top_k) row_topk[slot] = i;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint out_count = atomic_load_explicit(&hist[0], memory_order_relaxed);

  for (uint base = 0; base < n && out_count < p.top_k; base += 256) {
    const uint idx = base + tid;
    const uint match = (idx < n && nemo_float_to_ordered(row_scores[idx]) == threshold) ? 1u : 0u;
    const uint sg_rank = simd_prefix_exclusive_sum(match);
    if (lane == 31) sg_totals[sg] = sg_rank + match;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint block_prefix = 0;
    uint chunk_total = 0;
    for (uint s = 0; s < 8; ++s) {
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

// Apple7/8 simdgroup 8x8 MMA prefill kernel for MQA-16 (head_dim=256, NoPE),
// dense causal (pos < top_k) or true sparse top-2048 gather (pos >= top_k).
// Keeps TG memory <= 16 KiB (2 TGs/core on Apple7!) by streaming K/V in 64-dim cacheline chunks
// while retaining full 32-key tiles for Q@K^T, online softmax, and P@V.
// Grid: (1, 1, q_rows), TG: (32, 4, 1) = 128 threads.
kernel void nemo_dsa_mqa_prefill(device const bfloat *qkv [[buffer(0)]],
                                 device const bfloat *k_cache [[buffer(1)]],
                                 device const bfloat *v_cache [[buffer(2)]],
                                 device const uint *topk_idx [[buffer(3)]],
                                 device bfloat *out [[buffer(4)]],
                                 device const uint *page_table [[buffer(5)]],
                                 constant NemoDsaMqaParams &p [[buffer(6)]],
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

    // 1 & 2. Stream K[tile_len, 256] in four 64-dim (128-byte cacheline) chunks and accumulate S = Q @ K^T.
    float2 s0 = float2(0.0f);
    float2 s1 = float2(0.0f);
    for (uint chunk = 0; chunk < 4; ++chunk) {
      const uint d_base = chunk * 64;
      for (uint idx = tid; idx < 512; idx += 128) {
        const uint j = idx >> 4;
        const uint vec = idx & 15u;
        half4 out_k = half4(0.0h);
        if (j < tile_len) {
          out_k = half4(float4(*reinterpret_cast<device const bfloat4 *>(
              k_cache + ulong(tile_idx[j]) * 256 + d_base + vec * 4)));
        }
        *reinterpret_cast<threadgroup half4 *>(skv + j * kKVStride + vec * 4) = out_k;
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

    // 5. Stream V[tile_len, 256] in four 64-dim chunks and accumulate P[16, 32] @ V[32, 64].
    const uint sg_col = sg * 16;
#pragma unroll
    for (uint chunk = 0; chunk < 4; ++chunk) {
      const uint d_base = chunk * 64;
      for (uint idx = tid; idx < 512; idx += 128) {
        const uint j = idx >> 4;
        const uint vec = idx & 15u;
        half4 out_v = half4(0.0h);
        if (j < tile_len) {
          out_v = half4(float4(*reinterpret_cast<device const bfloat4 *>(
              v_cache + ulong(tile_idx[j]) * 256 + d_base + vec * 4)));
        }
        *reinterpret_cast<threadgroup half4 *>(skv + j * kKVStride + vec * 4) = out_v;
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

// Helper for decode split-KV tile loading.
inline void dsa_load_kv_tile(device const bfloat *k_cache,
                             device const bfloat *v_cache,
                             device const uint *row_topk,
                             device const uint *page_table,
                             bool sparse,
                             uint tile_start,
                             uint tile_len,
                             uint tid,
                             threadgroup bfloat4 *kt,
                             threadgroup bfloat4 *vt) {
  for (uint iter = 0; iter < 2; ++iter) {
    const uint elem = iter * 512 + tid;
    const uint j = elem >> 6;
    const uint vec = elem & 63u;
    if (j < tile_len) {
      const uint log_pos = sparse ? row_topk[tile_start + j] : (tile_start + j);
      const ulong src_pos = dsa_phys_pos(page_table, log_pos);
      kt[elem] = *reinterpret_cast<device const bfloat4 *>(k_cache + src_pos * 256 + vec * 4);
      vt[elem] = *reinterpret_cast<device const bfloat4 *>(v_cache + src_pos * 256 + vec * 4);
    }
  }
}

// Split-KV MQA-16 decode (saturates all 32 GPU cores even at q_rows=1!).
// Grid: (splits, 1, q_rows), TG: (32, 16, 1) = 512 threads.
kernel void nemo_dsa_mqa_decode_split(device const bfloat *qkv [[buffer(0)]],
                                      device const bfloat *k_cache [[buffer(1)]],
                                      device const bfloat *v_cache [[buffer(2)]],
                                      device const uint *topk_idx [[buffer(3)]],
                                      device float *partial_m [[buffer(4)]],
                                      device float *partial_l [[buffer(5)]],
                                      device float *partial_o [[buffer(6)]],
                                      device const uint *page_table [[buffer(7)]],
                                      constant NemoDsaMqaParams &p [[buffer(8)]],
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
    dsa_load_kv_tile(k_cache, v_cache, row_topk, page_table, sparse, tile_start, tile_len, tid, kt, vt);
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
