#pragma once

// Apple7/8 (M1/M2) register-matrix draft sliding-window attention.
// Replaces Metal Performance Primitives matmul2d (software bf16 emulation on
// Apple7/8) in the _k64 split kernels with q8sgf-style simdgroup_float8x8 MMA:
// 4 simdgroups (128 threads), 8 fused query rows per simdgroup, online softmax
// in registers, and no threadgroup barriers in the ring loop. Uses the exact
// same inputs, split assignment, and partial output layout as draft.metal.
#include "metal/kernels/common/paged_attention_sgf.h"

namespace draft_sgf {
using q8sgf::bfloat_pair;
using q8sgf::block_dimension;
using q8sgf::KeyRun;
using q8sgf::Lane;
using q8sgf::lane_map;
using q8sgf::mma;
using q8sgf::page_token;
using q8sgf::ValueRun;

template <uint Rows, bool Causal, ushort N>
inline void split_phase_sgf(
    device const bfloat *queries, device const bfloat *keys, device const bfloat *values,
    device const bfloat *query_keys, device const bfloat *query_values,
    device float *partial, uint value_stride, uint cache_length, uint split, uint splits,
    threadgroup uint *query_stage, uint sg, uint lane) {
  constexpr uint M = SPLASH_DRAFT_ATTENTION_ROWS;       // 32 (4 query heads x 8 proposals, or 2 x 16)
  constexpr uint D = SPLASH_DRAFT_HEAD_DIMENSION;       // 128
  constexpr uint Window = SPLASH_DRAFT_SLIDING_WINDOW;  // 2048
  constexpr float kScoreScale = 0.08838834765f;         // 1 / sqrt(128)
  static_assert(M == 32 && D == 128 && (Rows == 8 || Rows == 16) && N == 64,
                "draft_sgf assumes 32x128 draft attention over 64-key tiles");

  const uint common_start = cache_length >= Window - 1 ? cache_length - (Window - 1) : 0;
  const uint old_count = cache_length - common_start;
  const uint physical_start = common_start % Window;
  const uint physical_end = physical_start + old_count;
  const uint wrapped = physical_end > Window ? (physical_end - Window + N - 1) / N : 0;
  const uint tail_end = (min(physical_end, Window) + N - 1) / N;
  const uint resume = max(physical_start / N, wrapped);
  const uint live_tiles = wrapped + tail_end - resume;

  const uint thread_index = sg * 32 + lane;
  if (split >= live_tiles && split + 1 != splits) {
    if (thread_index < M) partial[M * D + thread_index] = -INFINITY;
    return;
  }

  const Lane l = lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  // Each of the 4 simdgroups owns 8 proposal rows of one query head; fn is even (0, 2, 4, 6).
  const uint row = sg * 8 + fn, proposal = row % Rows;
  const uint2 qp(cache_length + proposal, cache_length + proposal + 1);
  const uint2 row_start(qp.x >= Window - 1 ? qp.x - (Window - 1) : 0,
                        qp.y >= Window - 1 ? qp.y - (Window - 1) : 0);
  const uint2 hidden_prefix = row_start - common_start;

  // Stage Q^T fragments in this lane's private threadgroup words (step-major, no bank conflicts, no barrier needed).
  constexpr uint kQueryWords = 32 * (D / 8);  // 512 uints per simdgroup -> 8 KiB total for 4 simdgroups
  threadgroup uint *my_q = query_stage + sg * kQueryWords;
  {
    device const ushort *q0 = reinterpret_cast<device const ushort *>(queries) + row * D;
    device const ushort *q1 = q0 + D;
#pragma unroll
    for (uint b = 0; b < 2; ++b)
#pragma unroll
      for (uint t = 0; t < 8; ++t) {
        const uint d = 64 * b + block_dimension(fm, t);
        my_q[(b * 8 + t) * 32 + lane] = uint(q0[d]) | (uint(q1[d]) << 16);
      }
  }

  float2 output[16];
#pragma unroll
  for (uint d = 0; d < 16; ++d) output[d] = float2(0.0f);
  float2 row_max(-INFINITY), row_sum(0.0f);

  // Stream ring tiles assigned round-robin to this split, in two 32-token sub-tiles per 64-key tile.
  for (uint tile = split; tile < live_tiles; tile += splits) {
    const uint tile_slot = (tile < wrapped ? tile : resume + tile - wrapped) * N;
#pragma unroll
    for (uint sub = 0; sub < 2; ++sub) {
      const uint base_slot = tile_slot + sub * 32;
      float2 scores[4];
#pragma unroll
      for (uint s = 0; s < 4; ++s) scores[s] = float2(0.0f);
#pragma unroll
      for (uint b = 0; b < 2; ++b)
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
          const uint key = base_slot + page_token(fm, s);
          KeyRun<bfloat> run;
          run.load(keys + ulong(key) * D + 64 * b + 8 * fn);
#pragma unroll
          for (uint t = 0; t < 8; ++t)
            mma(scores[s], run.step(t), bfloat_pair(my_q[(b * 8 + t) * 32 + lane]));
        }

      bool2 valid[4];
      float2 local_max(-INFINITY);
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        const uint key = base_slot + page_token(fm, s);
        const uint logical_key = key >= physical_start ? key - physical_start : key + Window - physical_start;
        valid[s] = bool2(logical_key < old_count && logical_key >= hidden_prefix.x,
                         logical_key < old_count && logical_key >= hidden_prefix.y);
        const float2 sc = scores[s] * kScoreScale;
        scores[s] = float2(valid[s].x ? sc.x : -INFINITY, valid[s].y ? sc.y : -INFINITY);
        local_max = max(local_max, scores[s]);
      }
      local_max = max(local_max, simd_shuffle_xor(local_max, 2));
      local_max = max(local_max, simd_shuffle_xor(local_max, 4));
      local_max = max(local_max, simd_shuffle_xor(local_max, 16));
      const float2 next_max = max(row_max, local_max);

      float2 prob[4];
      float2 local_sum(0.0f);
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        prob[s] = float2(valid[s].x && next_max.x != -INFINITY ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                         valid[s].y && next_max.y != -INFINITY ? fast::exp(scores[s].y - next_max.y) : 0.0f);
        local_sum += prob[s];
      }
      local_sum += simd_shuffle_xor(local_sum, 2);
      local_sum += simd_shuffle_xor(local_sum, 4);
      local_sum += simd_shuffle_xor(local_sum, 16);

      const float2 scale(
          next_max.x == -INFINITY || next_max.x == row_max.x ? 1.0f
          : (row_max.x == -INFINITY ? 0.0f : fast::exp(row_max.x - next_max.x)),
          next_max.y == -INFINITY || next_max.y == row_max.y ? 1.0f
          : (row_max.y == -INFINITY ? 0.0f : fast::exp(row_max.y - next_max.y)));
      row_sum = row_sum * scale + local_sum;
      row_max = next_max;
      if (simd_any(scale.x != 1.0f || scale.y != 1.0f)) {
#pragma unroll
        for (uint d = 0; d < 16; ++d) output[d] *= scale;
      }

      device const bfloat *value_row = values + ulong(fm) * value_stride + base_slot + 4 * fn;
#pragma unroll
      for (uint d = 0; d < 16; ++d) {
        ValueRun<bfloat> run;
        run.load(value_row + ulong(d * 8) * value_stride);
        mma(output[d], run.step(0), prob[0]);
        mma(output[d], run.step(1), prob[1]);
        mma(output[d], run.step(2), prob[2]);
        mma(output[d], run.step(3), prob[3]);
      }
    }
  }

  // Last split attends the current proposal rows directly in registers, 8 at a time.
  if (split + 1 == splits) {
    for (uint current = 0; current < Rows; current += 8) {
      float2 cur_score(0.0f);
#pragma unroll
      for (uint b = 0; b < 2; ++b) {
        KeyRun<bfloat> run;
        run.load(query_keys + ulong(current + fm) * D + 64 * b + 8 * fn);
#pragma unroll
        for (uint t = 0; t < 8; ++t)
          mma(cur_score, run.step(t), bfloat_pair(my_q[(b * 8 + t) * 32 + lane]));
      }
      const bool2 vis(!Causal || current + fm <= proposal, !Causal || current + fm <= proposal + 1);
      cur_score = float2(vis.x ? cur_score.x * kScoreScale : -INFINITY,
                         vis.y ? cur_score.y * kScoreScale : -INFINITY);
      float2 local_max = cur_score;
      local_max = max(local_max, simd_shuffle_xor(local_max, 2));
      local_max = max(local_max, simd_shuffle_xor(local_max, 4));
      local_max = max(local_max, simd_shuffle_xor(local_max, 16));
      const float2 next_max = max(row_max, local_max);

      const float2 prob(vis.x ? fast::exp(cur_score.x - next_max.x) : 0.0f,
                        vis.y ? fast::exp(cur_score.y - next_max.y) : 0.0f);
      float2 local_sum = prob;
      local_sum += simd_shuffle_xor(local_sum, 2);
      local_sum += simd_shuffle_xor(local_sum, 4);
      local_sum += simd_shuffle_xor(local_sum, 16);

      const float2 scale(
          next_max.x == -INFINITY || next_max.x == row_max.x ? 1.0f
          : (row_max.x == -INFINITY ? 0.0f : fast::exp(row_max.x - next_max.x)),
          next_max.y == -INFINITY || next_max.y == row_max.y ? 1.0f
          : (row_max.y == -INFINITY ? 0.0f : fast::exp(row_max.y - next_max.y)));
      row_sum = row_sum * scale + local_sum;
      row_max = next_max;
      if (simd_any(scale.x != 1.0f || scale.y != 1.0f)) {
#pragma unroll
        for (uint d = 0; d < 16; ++d) output[d] *= scale;
      }

#pragma unroll
      for (uint d = 0; d < 16; ++d) {
        const uint vpair = *reinterpret_cast<device const uint *>(query_values + (8 * d + fm) * Rows + current + fn);
        mma(output[d], bfloat_pair(vpair), prob);
      }
    }
  }

  // Write partial [M][D], then row_max[M], then row_sum[M] (exact draft.metal layout).
#pragma unroll
  for (uint d = 0; d < 16; ++d) {
    partial[row * D + 8 * d + fm] = output[d].x;
    partial[(row + 1) * D + 8 * d + fm] = output[d].y;
  }
  if (fm == 0) {
    partial[M * D + row] = row_max.x;
    partial[M * D + row + 1] = row_max.y;
    partial[M * D + M + row] = row_sum.x;
    partial[M * D + M + row + 1] = row_sum.y;
  }
}

}  // namespace draft_sgf
