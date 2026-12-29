#pragma once

#include "metal/abi/RelativeAttention.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/paged_attention_sgf.h"
#include "metal/kernels/common/relative_attention_part.h"
#include "metal/kernels/common/split_reduce.h"

// Shared building blocks for Apple7/8 (M1, M2) register-tiled INT8 relative
// attention kernels (decode/relative_attention_register.metal and
// prefill/relative_attention_register.metal). Both phases use q8sgf's native
// simdgroup_matrix MMA with the INT8 bias kept on, 32-fused-row parts, and
// direct Table16/Table16F output, while keeping separate threadgroup scratch
// layouts so prefill stays at 3 threadgroups/core on Apple7/8's 32 KiB budget.
namespace relative_register {

constant constexpr uint kG = SplashRelativeGroup;
constant constexpr uint kD = SplashRelativeHeadDim;
constant constexpr uint kN = SplashKvPageTokens;
constant constexpr uint kStates = SPLASH_RELATIVE_ATTENTION_STATES;
constant constexpr uint kExtent = SPLASH_RELATIVE_ATTENTION_EXTENT;
constant constexpr uint kMostRows = SPLASH_RELATIVE_ATTENTION_PART_ROWS;
constant constexpr uint kSlotValues = kMostRows * kD;
constant constexpr uint kWidth = SplashRelativeQueryHeads * kD;
constant constexpr uint kTreeKeys = SPLASH_TARGET_VERIFY_ROWS;
constant constexpr uint kDecodeBiasSpan = SplashRelativeSpan;
// A prefill simdgroup's 8 consecutive fused rows (G = 3) span at most 4 query
// positions (slack <= 3), so a 32-key page covers at most 35 distances
// (5 tiles of 8 = 40 entries, within the bias table's 64-row padding).
constant constexpr uint kPrefillBiasSpan = 40;
constant constexpr float kScoreScale = splash_attention_scale<kD>() * SplashLog2E;

static_assert(kG == 3 && kD == 128 && kN == 32 && kStates == 16 && kDecodeBiasSpan == 48 && kPrefillBiasSpan == 40 &&
                  kTreeKeys == 16,
              "relative register attention geometry");

template <uint SG, uint BiasSpan, bool HasTree> struct Scratch;

// Decode scratch: SG = 3 (~10 KiB -> 3 TGs/core) or SG = 4 (~13.5 KiB -> 2 TGs/core).
template <uint SG, uint BiasSpan> struct Scratch<SG, BiasSpan, true> {
  static constexpr constant uint Rows = SG * 8;
  // Staged bf16 queries packed into q8sgf step-major uint pairs (SG * 2048 B).
  // Reused after the page loop for single-split Table16/Table16F staging or
  // multi-split combine weights[Rows * 32] and split_sums[Rows * 32].
  alignas(16) uint queries[SG * 32 * (kD / 8)];
  // Per-page bias product [SG][8][BiasSpan] in half. Before the page loop,
  // holds each simdgroup's staged relative states [8][16] float (512 B).
  alignas(16) half bias[SG * 8 * BiasSpan];
  // Tree keys' bias [SG][8][16] float, computed once before the page loop.
  alignas(16) float tree[SG * 8 * kTreeKeys];
  float denominators[Rows];
  uint arrival;
};

// Prefill scratch: SG = 4, BiasSpan = 40, no tree array; denominators reuse
// bias during multi-split combine so total size stays at 10768 B (3 TGs/core).
template <uint SG, uint BiasSpan> struct Scratch<SG, BiasSpan, false> {
  static constexpr constant uint Rows = SG * 8;
  alignas(16) uint queries[SG * 32 * (kD / 8)];
  alignas(16) half bias[SG * 8 * BiasSpan];
  uint arrival;
};

static_assert(sizeof(Scratch<4, kPrefillBiasSpan, false>) <= 10768,
              "prefill scratch must stay within 3 threadgroups per Apple7/8 core");

template <uint SG, uint BiasSpan>
inline RELATIVE_INLINE threadgroup float *denominators_ptr(threadgroup Scratch<SG, BiasSpan, true> &scratch) {
  return scratch.denominators;
}

template <uint SG, uint BiasSpan>
inline RELATIVE_INLINE threadgroup float *denominators_ptr(threadgroup Scratch<SG, BiasSpan, false> &scratch) {
  static_assert(sizeof(scratch.bias) >= SG * 8 * sizeof(float), "combine denominators fit in scratch.bias");
  return reinterpret_cast<threadgroup float *>(scratch.bias);
}

struct PageParams {
  uint2 limit;
  uint2 window_start;
  uint2 lean_index;
  uint low;
  uint biased_page;
  SplashAttentionWholePages whole;
  uint scale_base;
  uint origin;
  uint block;
  uint2 ancestors;
  bool in_tree;
  bool low_table;
};

// Stage 8 fused queries and relative states for one simdgroup, pack queries
// into q8sgf step-major uint pairs, accumulate score_start for biased INT8
// keys, and load bias_a. Leaves staged states in bias_rows until the caller's
// simdgroup_barrier (so decode can precompute tree_rows before the page loop).
template <uint Window, bool SupportTree>
inline RELATIVE_INLINE void stage_queries_and_states(
    device const bfloat *projection, device const float *query_scale, device const float *relative_scale,
    RelativeAttentionPart part, uint first_row, uint kv_head, ushort lane, ushort sg, uint fm, uint fn,
    threadgroup uint *sg_queries, threadgroup half *bias_rows, thread float2 (&bias_a)[2],
    thread float2 &score_start) {
  using Row = RelativeAttentionRow;
  threadgroup bfloat *staged_q = reinterpret_cast<threadgroup bfloat *>(sg_queries);
  threadgroup float *staged_states = reinterpret_cast<threadgroup float *>(bias_rows);
  for (uint from = 0; from < 8; from += 2) {
    float4 query[2], state[2];
    float log_scale[2];
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
      const uint global_fused = part.first + min(uint(sg) * 8u + from + i, part.active - 1);
      const uint qrow = global_fused / kG;
      const uint head = kv_head * kG + global_fused % kG;
      device const bfloat4 *source =
          reinterpret_cast<device const bfloat4 *>(projection + (ulong(first_row) + qrow) * Row::Stride);
      query[i] = float4(source[head * (kD / 4) + lane]) *
                 reinterpret_cast<device const float4 *>(query_scale)[head * (kD / 4) + lane];
      state[i] = lane < kStates / 4
                     ? float4(source[Row::StateOffset / 4 + head * (kStates / 4) + lane]) *
                           reinterpret_cast<device const float4 *>(relative_scale)[head * (kStates / 4) + lane]
                     : float4(0.0f);
      if constexpr (Window == 0) {
        if constexpr (SupportTree)
          log_scale[i] = relative_attention_log_scale(
              part.origin + (part.tree != nullptr ? uint(part.tree[qrow].depth) : qrow));
        else
          log_scale[i] = relative_attention_log_scale(part.origin + qrow);
      } else {
        log_scale[i] = 1.0f;
      }
    }
#pragma unroll
    for (uint i = 0; i < 2; ++i) {
      const uint r = from + i;
      const float2 squares = simd_sum(float2(dot(query[i], query[i]), dot(state[i], state[i])));
      bfloat4 rounded = bfloat4(query[i] * relative_attention_clip(squares.x, SPLASH_RELATIVE_ATTENTION_QK_CLIP));
      bfloat4 clipped =
          bfloat4(state[i] * relative_attention_clip(squares.y, SPLASH_RELATIVE_ATTENTION_STATE_CLIP));
      if constexpr (Window == 0) {
        rounded = bfloat4(float4(rounded) * log_scale[i]);
        clipped = bfloat4(float4(clipped) * log_scale[i]);
      }
      reinterpret_cast<threadgroup bfloat4 *>(staged_q + r * kD)[lane] = rounded;
      if (lane < kStates / 4)
        reinterpret_cast<threadgroup float4 *>(staged_states + r * kStates)[lane] = float4(clipped);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  uint qpack[kD / 8];
  threadgroup const ushort *q0 = reinterpret_cast<threadgroup const ushort *>(staged_q + fn * kD);
  threadgroup const ushort *q1 = reinterpret_cast<threadgroup const ushort *>(staged_q + (fn + 1) * kD);
#pragma unroll
  for (uint b = 0; b < kD / 64; ++b)
#pragma unroll
    for (uint t = 0; t < 8; ++t) {
      const uint d = 64 * b + q8sgf::block_dimension(fm, t);
      const uint pair = uint(q0[d]) | (uint(q1[d]) << 16);
      qpack[b * 8 + t] = pair;
      score_start -= q8sgf::bfloat_pair(pair);
    }
  score_start = q8sgf::kInt8Bias * q8sgf::fragment_sum(score_start);
  simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint i = 0; i < kD / 8; ++i) sg_queries[i * 32 + lane] = qpack[i];

  bias_a[0] = *reinterpret_cast<threadgroup const float2 *>(staged_states + fm * kStates + fn);
  bias_a[1] = *reinterpret_cast<threadgroup const float2 *>(staged_states + fm * kStates + 8 + fn);
}

template <uint Window, uint BiasSpan, bool SupportTree, bool Unmasked, bool Unbiased>
inline RELATIVE_INLINE void attend_page(
    uint page, device const SplashKvPage *page_table, SplashKvAddressing<SplashRelativeKvHeads, kD, int8_t> addressing,
    device const bfloat *table, threadgroup const uint *sg_queries, threadgroup half *bias_rows,
    threadgroup const float *tree_rows, thread const float2 (&bias_a)[2], float2 score_start,
    thread const PageParams &ctx, ushort lane, uint fm, uint fn, thread float2 (&output)[kD / 8],
    thread float2 &maximum, thread float2 &denominator) {
  if constexpr (!SupportTree) (void)tree_rows;
  const SplashKvPageTensors<int8_t> tensors = addressing.page(page_table[page]);
  const float2 k01 = *reinterpret_cast<device const float2 *>(tensors.key_scales + ctx.scale_base);
  const float2 k45 = *reinterpret_cast<device const float2 *>(tensors.key_scales + ctx.scale_base + 4);
  const float2 v01 = *reinterpret_cast<device const float2 *>(tensors.value_scales + ctx.scale_base);
  const float2 v45 = *reinterpret_cast<device const float2 *>(tensors.value_scales + ctx.scale_base + 4);
  const float key_scale[4] = {k01.x, k01.y, k45.x, k45.y};
  const float value_scale[4] = {v01.x, v01.y, v45.x, v45.y};

  float2 scores[4] = {score_start, score_start, score_start, score_start};
#pragma unroll
  for (uint b = 0; b < kD / 64; ++b)
#pragma unroll
    for (uint k = 0; k < 4; ++k) {
      q8sgf::KeyRun<int8_t> key_run;
      key_run.load(tensors.keys + q8sgf::page_token(fm, k) * kD + 64 * b + 8 * fn);
#pragma unroll
      for (uint t = 0; t < 8; ++t)
        q8sgf::mma(scores[k], key_run.biased(t), q8sgf::bfloat_pair(sg_queries[(b * 8 + t) * 32 + lane]));
    }

  const uint token_start = page * kN;
  const bool biased = !Unbiased && (Window != 0 || page >= ctx.biased_page);
  const bool masked = !Unmasked && !(page >= ctx.whole.begin && page < ctx.whole.end);
  if constexpr (!Unbiased) {
    if (biased) {
      // 1.9.0's bias table is descending and zero-padded by 64 rows at both
      // ends, so every entry in the BiasSpan-distance span lies in range.
      const int first_distance = int(ctx.low) - int(token_start + kN - 1);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      float2 operand[BiasSpan / 8][2];
#pragma unroll
      for (uint tile = 0; tile < BiasSpan / 8; ++tile) {
        const int e0 = int(SPLASH_RELATIVE_ATTENTION_TABLE_TOP) - (first_distance + int(tile * 8 + fn));
        const int e1 = e0 - 1;
#pragma unroll
        for (uint step = 0; step < 2; ++step) {
          device const bfloat *col = table + step * 8 + fm;
          operand[tile][step] = float2(float(col[ulong(e0) * kStates]), float(col[ulong(e1) * kStates]));
        }
      }
      if (ctx.low_table) {
#pragma unroll
        for (uint tile = 0; tile < BiasSpan / 8; ++tile) {
          const int e0 = int(SPLASH_RELATIVE_ATTENTION_TABLE_TOP) - (first_distance + int(tile * 8 + fn));
          const int e1 = e0 - 1;
#pragma unroll
          for (uint step = 0; step < 2; ++step) {
            device const bfloat *lcol =
                table + ulong(SPLASH_RELATIVE_ATTENTION_TABLE_ROWS) * kStates + step * 8 + fm;
            operand[tile][step] += float2(float(lcol[ulong(e0) * kStates]), float(lcol[ulong(e1) * kStates]));
          }
        }
      }
#pragma unroll
      for (uint tile = 0; tile < BiasSpan / 8; ++tile) {
        float2 c(0.0f);
#pragma unroll
        for (uint step = 0; step < 2; ++step) q8sgf::mma(c, bias_a[step], operand[tile][step]);
        *reinterpret_cast<threadgroup half2 *>(bias_rows + fm * BiasSpan + tile * 8 + fn) = half2(c);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  bool2 seen[4];
  float2 local_max(-INFINITY);
#pragma unroll
  for (uint k = 0; k < 4; ++k) {
    if constexpr (Unmasked && Unbiased) {
      seen[k] = bool2(true);
      scores[k] *= key_scale[k] * kScoreScale;
    } else if constexpr (Unmasked) {
      seen[k] = bool2(true);
      const uint tok = q8sgf::page_token(fm, k);
      const float2 added(float(bias_rows[ctx.lean_index.x - tok]) * SplashLog2E,
                         float(bias_rows[ctx.lean_index.y - tok]) * SplashLog2E);
      scores[k] = fma(scores[k], key_scale[k] * kScoreScale, added);
    } else {
      const uint tok = q8sgf::page_token(fm, k);
      const uint token = token_start + tok;
      if constexpr (SupportTree)
        seen[k] = masked ? bool2(q8sgf::sees(token, ctx.limit.x, ctx.window_start.x, ctx.in_tree, ctx.origin,
                                             ctx.ancestors.x),
                                 q8sgf::sees(token, ctx.limit.y, ctx.window_start.y, ctx.in_tree, ctx.origin,
                                             ctx.ancestors.y))
                         : bool2(true);
      else
        seen[k] = masked ? bool2(token < ctx.limit.x && token >= ctx.window_start.x,
                                 token < ctx.limit.y && token >= ctx.window_start.y)
                         : bool2(true);
      float2 added(0.0f);
      if (biased) {
#pragma unroll
        for (uint r = 0; r < 2; ++r) {
          if constexpr (SupportTree)
            added[r] = !ctx.in_tree || token < ctx.block
                           ? float(bias_rows[ctx.lean_index[r] - tok]) * SplashLog2E
                           : tree_rows[(fn + r) * kTreeKeys + min(token - ctx.block, kTreeKeys - 1)];
          else
            added[r] = float(bias_rows[ctx.lean_index[r] - tok]) * SplashLog2E;
        }
      }
      const float2 score = fma(scores[k], key_scale[k] * kScoreScale, added);
      scores[k] = float2(seen[k].x ? score.x : -INFINITY, seen[k].y ? score.y : -INFINITY);
    }
    local_max = max(local_max, scores[k]);
  }
  // Lane bits 1, 2 and 4 select fm: the other 28 tokens of these rows.
  local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  local_max = max(local_max, simd_shuffle_xor(local_max, 4));
  local_max = max(local_max, simd_shuffle_xor(local_max, 16));
  const float2 next = max(maximum, local_max);
  float2 probability[4], local_sum(0.0f);
#pragma unroll
  for (uint k = 0; k < 4; ++k) {
    if constexpr (Unmasked) {
      probability[k] = float2(fast::exp2(scores[k].x - next.x), fast::exp2(scores[k].y - next.y));
    } else {
      probability[k] = float2(seen[k].x ? fast::exp2(scores[k].x - next.x) : 0.0f,
                              seen[k].y ? fast::exp2(scores[k].y - next.y) : 0.0f);
    }
    local_sum += probability[k];
  }
  local_sum = q8sgf::fragment_sum(local_sum);
  const float2 scale(next.x == -INFINITY || next.x == maximum.x ? 1.0f : fast::exp2(maximum.x - next.x),
                     next.y == -INFINITY || next.y == maximum.y ? 1.0f : fast::exp2(maximum.y - next.y));
  denominator = denominator * scale + local_sum;
  maximum = next;
  if (simd_any(scale.x != 1.0f || scale.y != 1.0f))
#pragma unroll
    for (uint d = 0; d < kD / 8; ++d) output[d] *= scale;
  float2 weights[4];
#pragma unroll
  for (uint k = 0; k < 4; ++k) {
    if constexpr (Unmasked) {
      weights[k] = probability[k] * value_scale[k];
    } else {
      weights[k] = float2(seen[k].x ? probability[k].x * value_scale[k] : 0.0f,
                          seen[k].y ? probability[k].y * value_scale[k] : 0.0f);
    }
  }
  device const int8_t *value_row = tensors.values + fm * kN + 4 * fn;
  if constexpr (Unmasked) {
    // Subtract the 1152 value bias once per unmasked page; deferring to split
    // end drifts across 257+ pages under Apple7/8 fp32 MMA truncation.
    const float2 page_bias =
        q8sgf::kInt8Bias * q8sgf::fragment_sum(weights[0] + weights[1] + weights[2] + weights[3]);
#pragma unroll
    for (uint d = 0; d < kD / 8; ++d) {
      q8sgf::ValueRun<int8_t> value_run;
      value_run.load(value_row + d * 8 * kN);
      output[d] -= page_bias;
      q8sgf::mma(output[d], value_run.biased(0), weights[0]);
      q8sgf::mma(output[d], value_run.biased(1), weights[1]);
      q8sgf::mma(output[d], value_run.biased(2), weights[2]);
      q8sgf::mma(output[d], value_run.biased(3), weights[3]);
    }
  } else {
#pragma unroll
    for (uint d = 0; d < kD / 8; ++d) {
      q8sgf::ValueRun<int8_t> value_run;
      value_run.load(value_row + d * 8 * kN);
      q8sgf::mma(output[d], value_run.step(0), weights[0]);
      q8sgf::mma(output[d], value_run.step(1), weights[1]);
      q8sgf::mma(output[d], value_run.step(2), weights[2]);
      q8sgf::mma(output[d], value_run.step(3), weights[3]);
    }
  }
}

static inline RELATIVE_INLINE void store_slot(
    device coherent(device) float *partials, device coherent(device) float *statistics, ulong target_slot,
    thread const float2 (&output)[kD / 8], float2 maximum, float2 denominator, uint local_row, uint active, uint fm) {
  device coherent(device) float *published = partials + target_slot * kSlotValues;
  if (local_row < active) {
#pragma unroll
    for (uint d = 0; d < kD / 8; ++d) published[local_row * kD + 8 * d + fm] = output[d].x;
  }
  if (local_row + 1 < active) {
#pragma unroll
    for (uint d = 0; d < kD / 8; ++d) published[(local_row + 1) * kD + 8 * d + fm] = output[d].y;
  }
  if (fm == 0) {
    device coherent(device) float *stat = statistics + (target_slot * kMostRows + local_row) * 2;
    if (local_row < active) {
      stat[0] = maximum.x;
      stat[1] = denominator.x;
    }
    if (local_row + 1 < active) {
      stat[2] = maximum.y;
      stat[3] = denominator.y;
    }
  }
}

// Single-split fast path: finish directly from registers without touching
// partials, statistics, or counters.
static inline RELATIVE_INLINE void finish_single_split(
    device const bfloat *projection, device bfloat *hidden, device bfloat *out_table, device float *out_sums,
    RelativeAttentionPart part, uint first_row, uint kv_head, uint writes_table, threadgroup uint *sg_queries,
    thread const float2 (&output)[kD / 8], float2 maximum, float2 denominator, uint local_row, ushort lane, ushort sg,
    uint fm, uint fn) {
  using Row = RelativeAttentionRow;
  threadgroup bfloat *staged_out = reinterpret_cast<threadgroup bfloat *>(sg_queries);
  if (writes_table) simdgroup_barrier(mem_flags::mem_threadgroup);
  const uint2 global_fused(part.first + min(local_row, part.active - 1),
                           part.first + min(local_row + 1, part.active - 1));
  const uint2 qrow(global_fused.x / kG, global_fused.y / kG);
  const uint2 head(kv_head * kG + global_fused.x % kG, kv_head * kG + global_fused.y % kG);
  const float2 sink(
      float(projection[(ulong(first_row) + qrow.x) * Row::Stride + Row::SinkOffset + head.x]) * SplashLog2E,
      float(projection[(ulong(first_row) + qrow.y) * Row::Stride + Row::SinkOffset + head.y]) * SplashLog2E);
  const float2 ref = max(maximum, sink);
  const float2 w(maximum.x == -INFINITY ? 0.0f : fast::exp2(maximum.x - ref.x),
                 maximum.y == -INFINITY ? 0.0f : fast::exp2(maximum.y - ref.y));
  const float2 denom = w * denominator + float2(fast::exp2(sink.x - ref.x), fast::exp2(sink.y - ref.y));
  if (local_row < part.active) {
    const ulong packed = ulong(first_row) + qrow.x;
#pragma unroll
    for (uint d = 0; d < kD / 8; ++d) {
      const uint dim = 8 * d + fm;
      const uint col = head.x * kD + dim;
      const float gate = float(projection[packed * Row::Stride + Row::GateOffset + col]);
      const float quotient = denom.x > 0.0f ? (w.x * output[d].x) / denom.x : 0.0f;
      const bfloat elem = bfloat(float(bfloat(quotient)) * splash_sigmoid(gate));
      hidden[packed * kWidth + col] = elem;
      if (writes_table) staged_out[fn * kD + dim] = elem;
    }
  }
  if (local_row + 1 < part.active) {
    const ulong packed = ulong(first_row) + qrow.y;
#pragma unroll
    for (uint d = 0; d < kD / 8; ++d) {
      const uint dim = 8 * d + fm;
      const uint col = head.y * kD + dim;
      const float gate = float(projection[packed * Row::Stride + Row::GateOffset + col]);
      const float quotient = denom.y > 0.0f ? (w.y * output[d].y) / denom.y : 0.0f;
      const bfloat elem = bfloat(float(bfloat(quotient)) * splash_sigmoid(gate));
      hidden[packed * kWidth + col] = elem;
      if (writes_table) staged_out[(fn + 1) * kD + dim] = elem;
    }
  }
  if (writes_table) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint own_active = min(8u, part.active - uint(sg) * 8u);
    for (uint r = 0; r < own_active; ++r) {
      const uint gf = part.first + uint(sg) * 8u + r;
      const ulong packed = ulong(first_row) + gf / kG;
      const uint first_col = (kv_head * kG + gf % kG) * kD;
#pragma unroll
      for (uint span = 0; span < kD / 64; ++span) {
        const bfloat a = staged_out[r * kD + 64 * span + 2 * lane];
        const bfloat b = staged_out[r * kD + 64 * span + 2 * lane + 1];
        if (writes_table == 2)
          gguf_sg::Table16F::write(reinterpret_cast<device float *>(out_table) + packed / 8 * kWidth * 8,
                                   out_sums + packed / 8 * gguf_sg::Table16F::sums_per_tile(kWidth), kWidth,
                                   first_col / 64 + span, packed % 8, lane, a, b);
        else
          gguf_sg::Table16::write(out_table + packed / 8 * kWidth * 8,
                                  out_sums + packed / 8 * gguf_sg::Table16::sums_per_tile(kWidth), kWidth,
                                  first_col / 64 + span, packed % 8, lane, a, b);
      }
    }
  }
}

// Multi-split combine: the last arriving split combines partials in split
// order, applies sink + gate, writes hidden (and Table16/Table16F), and
// releases the counter.
template <uint SG>
inline RELATIVE_INLINE void combine_splits(
    device const bfloat *projection, device const coherent(device) float *partials,
    device const coherent(device) float *statistics, device atomic_uint *counter, device bfloat *hidden,
    device bfloat *out_table, device float *out_sums, RelativeAttentionPart part, uint first_row, uint kv_head,
    ulong slot, uint written, uint writes_table, threadgroup uint *scratch_queries, threadgroup float *denominators,
    uint thread_index, ushort lane, ushort sg) {
  using Row = RelativeAttentionRow;
  constexpr uint M = SG * 8;
  constexpr uint Threads = SG * 32;
  threadgroup float *weights = reinterpret_cast<threadgroup float *>(scratch_queries);
  threadgroup float *split_sums = weights + M * SPLASH_RELATIVE_ATTENTION_SPLITS;
  for (uint i = thread_index; i < part.active * written; i += Threads) {
    const uint of = i % written, r = i / written;
    const float2 st =
        *reinterpret_cast<device const coherent(device) float2 *>(statistics + ((slot + of) * kMostRows + r) * 2);
    weights[i] = st.x;
    split_sums[i] = st.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < part.active) {
    const uint gf = part.first + thread_index, qrow = gf / kG;
    const uint head = kv_head * kG + gf % kG;
    const float sink =
        float(projection[(ulong(first_row) + qrow) * Row::Stride + Row::SinkOffset + head]) * SplashLog2E;
    threadgroup float *own = weights + thread_index * written;
    float ref = sink;
    for (uint of = 0; of < written; ++of) ref = max(ref, own[of]);
    float denom = 0.0f;
    for (uint of = 0; of < written; ++of) {
      own[of] = own[of] == -INFINITY ? 0.0f : fast::exp2(own[of] - ref);
      denom += own[of] * split_sums[thread_index * written + of];
    }
    denominators[thread_index] = denom + fast::exp2(sink - ref);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint CombineSplits = 4;
  for (uint r = sg; r < part.active; r += SG) {
    float4 numerator(0.0f);
    for (uint first_of = 0; first_of < written; first_of += CombineSplits) {
      float4 partial[CombineSplits];
#pragma unroll
      for (uint i = 0; i < CombineSplits; ++i)
        partial[i] = first_of + i < written
                         ? *reinterpret_cast<device const coherent(device) float4 *>(
                               partials + ((slot + first_of + i) * kMostRows + r) * kD + 4 * lane)
                         : float4(0.0f);
#pragma unroll
      for (uint i = 0; i < CombineSplits && first_of + i < written; ++i)
        numerator += weights[r * written + first_of + i] * partial[i];
    }
    const float denom = denominators[r];
    const float4 quotient = denom > 0.0f ? numerator / denom : float4(0.0f);
    const uint gf = part.first + r;
    const ulong packed = ulong(first_row) + gf / kG;
    const uint head = kv_head * kG + gf % kG;
    const uint col = head * kD + 4 * lane;
    const bfloat4 gates =
        *reinterpret_cast<device const bfloat4 *>(projection + packed * Row::Stride + Row::GateOffset + col);
    const bfloat4 elem(bfloat(float(bfloat(quotient.x)) * splash_sigmoid(float(gates.x))),
                       bfloat(float(bfloat(quotient.y)) * splash_sigmoid(float(gates.y))),
                       bfloat(float(bfloat(quotient.z)) * splash_sigmoid(float(gates.z))),
                       bfloat(float(bfloat(quotient.w)) * splash_sigmoid(float(gates.w))));
    *reinterpret_cast<device bfloat4 *>(hidden + packed * kWidth + col) = elem;
    if (writes_table) {
#pragma unroll
      for (uint span = 0; span < 2; ++span) {
        const bfloat4 held = as_type<bfloat4>(simd_shuffle(as_type<uint2>(elem), ushort(span * 16 + lane / 2)));
        const bfloat a = lane % 2 ? held.z : held.x;
        const bfloat b = lane % 2 ? held.w : held.y;
        if (writes_table == 2)
          gguf_sg::Table16F::write(reinterpret_cast<device float *>(out_table) + packed / 8 * kWidth * 8,
                                   out_sums + packed / 8 * gguf_sg::Table16F::sums_per_tile(kWidth), kWidth,
                                   (head * kD) / 64 + span, packed % 8, lane, a, b);
        else
          gguf_sg::Table16::write(out_table + packed / 8 * kWidth * 8,
                                  out_sums + packed / 8 * gguf_sg::Table16::sums_per_tile(kWidth), kWidth,
                                  (head * kD) / 64 + span, packed % 8, lane, a, b);
      }
    }
  }
  split_release(counter, thread_index);
}

} // namespace relative_register
