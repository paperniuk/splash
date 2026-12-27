#pragma clang fp reassociate(off)
#include "metal/abi/RelativeAttention.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/paged_attention_sgf.h"
#include "metal/kernels/common/relative_attention_part.h"
#include "metal/kernels/common/relative_attention_store.h"
#include "metal/kernels/common/split_reduce.h"

// Apple7/8 (M1, M2) register-tile decode kernels for relative attention over
// INT8 KV pages with bf16 queries (ops::RelativeAttention,
// AttentionCalibration::registerRelative). They share 1.9.0's buffer bindings,
// 32-fused-row part/split grid, workspace/partials contract, and single-part
// fused K/V store, while replacing the emulated MPP matmul2d page loop with
// q8sgf's native simdgroup_matrix MMA (one simdgroup per eight fused rows,
// zero threadgroup barriers per page) and writing the out-projection's fp32
// Table16F (writes_table == 2) or bf16 Table16 (writes_table == 1) directly
// without reading hidden back.
//
// Narrow decode steps (lane cap <= 8, at most 24 fused rows, one part) run in
// SG = 3 simdgroups (96 threads, ~10 KiB threadgroup memory -> 3 TGs/core on
// Apple7/8's 32 KiB per core). Wide steps (lane cap 9..16, up to 32 fused rows
// per part) run in SG = 4 simdgroups (128 threads, ~13.5 KiB -> 2 TGs/core).
namespace {

constant constexpr uint kRelativeRegisterBiasSpan = SplashRelativeSpan;
constant constexpr uint kRelativeRegisterTreeKeys = SPLASH_TARGET_VERIFY_ROWS;

template <uint SG> struct RelativeAttentionRegisterScratch {
  static constexpr constant uint Rows = SG * 8;
  // Staged bf16 queries packed into q8sgf step-major uint pairs (SG * 2048 B).
  // Reused after the page loop for:
  //  - single split: gated bf16 rows for Table16F/Table16 output (SG * 2048 B);
  //  - multi-split: combine weights[Rows * 32] and split_sums[Rows * 32].
  alignas(16) uint queries[SG * 32 * (SplashRelativeHeadDim / 8)];
  // Per-page bias product [SG][8][48] in half (SG * 768 B). Before the page
  // loop, holds each simdgroup's staged relative states [8][16] float (512 B).
  alignas(16) half bias[SG * 8 * kRelativeRegisterBiasSpan];
  // Tree keys' bias [SG][8][16] float (SG * 512 B), computed once before the
  // page loop for tree decode steps.
  alignas(16) float tree[SG * 8 * kRelativeRegisterTreeKeys];
  float denominators[Rows];
  uint arrival;
};

template <uint SG, uint Window>
inline void relative_attention_register_decode(
    device const bfloat *projection, device const bfloat *keys, device const bfloat *values,
    device const float *query_scale, device const float *relative_scale, device const bfloat *table,
    device coherent(device) float *partials, device coherent(device) float *statistics, device atomic_uint *counters,
    device bfloat *hidden, device bfloat *out_table, device float *out_sums, device const SplashTreeRow *tree,
    device const SplashLaneRows *layout, constant SplashRelativeAttentionParams &relative, constant ulong *page_tables,
    threadgroup RelativeAttentionRegisterScratch<SG> &scratch, uint group, ushort lane, ushort sg) {
  using Row = RelativeAttentionRow;
  constexpr uint G = SplashRelativeGroup;
  constexpr uint D = SplashRelativeHeadDim;
  constexpr uint N = SplashKvPageTokens;
  constexpr uint States = SPLASH_RELATIVE_ATTENTION_STATES;
  constexpr uint Extent = SPLASH_RELATIVE_ATTENTION_EXTENT;
  constexpr uint MostRows = SPLASH_RELATIVE_ATTENTION_PART_ROWS;
  constexpr uint SlotValues = MostRows * D;
  constexpr uint M = SG * 8;
  constexpr uint Threads = SG * 32;
  constexpr uint Width = SplashRelativeQueryHeads * D;
  constexpr uint BiasSpan = kRelativeRegisterBiasSpan;
  constexpr uint TreeKeys = kRelativeRegisterTreeKeys;
  constexpr float ScoreScale = splash_attention_scale<D>() * SplashLog2E;
  static_assert(G == 3 && D == 128 && N == 32 && States == 16 && BiasSpan == 48 && TreeKeys == 16 && M <= MostRows,
                "register decode geometry");
  static_assert(8 * BiasSpan * sizeof(half) >= 8 * States * sizeof(float),
                "staged states fit in a simdgroup's bias slice before the page loop");
  static_assert(sizeof(scratch.queries) >= 2 * M * SPLASH_RELATIVE_ATTENTION_SPLITS * sizeof(float),
                "combine weights and split sums fit in scratch.queries");

  constant SplashAttentionParams &params = relative.attention;
  const uint s = splash_attention_sequence_of_tile(params, group / SplashRelativeKvHeads);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint parts = SPLASH_RELATIVE_ATTENTION_PARTS(sequence.row_bound);
  const SplashRelativeAttentionPlace place =
      splash_relative_attention_place(group - sequence.first_slot, parts, sequence.split_count);
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint fused = rows.rows * G, first = place.part * MostRows;
  if (!splash_attention_contract_valid(params, sequence) || sequence.split_count > SPLASH_RELATIVE_ATTENTION_SPLITS ||
      place.kv_head >= SplashRelativeKvHeads || first >= fused || sequence.row_bound > TreeKeys)
    return;
  const uint active = min(MostRows, fused - first);
  if (active > M) return;
  const RelativeAttentionPart part{sequence.committed_tokens, first, active,
                                   params.trees ? tree + rows.first : nullptr};
  const SplashRelativeAttentionRun run =
      relative_attention_run<Window>(part, sequence.split_count, place.split, relative.pass, relative.pass_pages,
                                     relative.passes[s]);
  if (run.begin >= run.end) return;

  const uint index = place.kv_head * parts + place.part;
  const ulong slot = ulong(sequence.first_slot) + ulong(index) * sequence.split_count;
  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);

  // Single-part decode lanes store their own K/V on the pages this split reads.
  if (parts == 1)
    for (uint row = sg; row < rows.rows; row += SG) {
      const uint at = sequence.committed_tokens + row, page = at / N;
      if (splash_relative_attention_stores(run, page))
        relative_attention_store_head<SplashRelativeKvHeads, int8_t>(
            keys, values, (ulong(rows.first) + row) * (SplashRelativeKvHeads * D) + place.kv_head * D,
            page_table[page], params.kv, place.kv_head, at % N, lane);
    }

  const uint thread_index = uint(sg) * 32u + uint(lane);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  const uint local_row = uint(sg) * 8u + fn;
  const bool sg_active = uint(sg) * 8u < part.active;
  const bool in_tree = part.tree != nullptr;
  const bool low_table = relative.low_table != 0;

  threadgroup uint *sg_queries = scratch.queries + uint(sg) * 32u * (D / 8);
  threadgroup half *bias_rows = scratch.bias + uint(sg) * 8u * BiasSpan;
  threadgroup float *tree_rows = scratch.tree + uint(sg) * 8u * TreeKeys;
  float2 bias_a[2] = {float2(0.0f), float2(0.0f)};
  float2 score_start(0.0f);

  if (sg_active) {
    threadgroup bfloat *staged_q = reinterpret_cast<threadgroup bfloat *>(sg_queries);
    threadgroup float *staged_states = reinterpret_cast<threadgroup float *>(bias_rows);
    for (uint from = 0; from < 8; from += 2) {
      float4 query[2], state[2];
      float log_scale[2];
#pragma unroll
      for (uint i = 0; i < 2; ++i) {
        const uint global_fused = part.first + min(uint(sg) * 8u + from + i, part.active - 1);
        const uint qrow = global_fused / G;
        const uint head = place.kv_head * G + global_fused % G;
        device const bfloat4 *source =
            reinterpret_cast<device const bfloat4 *>(projection + (ulong(rows.first) + qrow) * Row::Stride);
        query[i] = float4(source[head * (D / 4) + lane]) *
                   reinterpret_cast<device const float4 *>(query_scale)[head * (D / 4) + lane];
        state[i] = lane < States / 4
                       ? float4(source[Row::StateOffset / 4 + head * (States / 4) + lane]) *
                             reinterpret_cast<device const float4 *>(relative_scale)[head * (States / 4) + lane]
                       : float4(0.0f);
        if constexpr (Window == 0)
          log_scale[i] = relative_attention_log_scale(part.origin + (in_tree ? uint(part.tree[qrow].depth) : qrow));
        else
          log_scale[i] = 1.0f;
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
        reinterpret_cast<threadgroup bfloat4 *>(staged_q + r * D)[lane] = rounded;
        if (lane < States / 4)
          reinterpret_cast<threadgroup float4 *>(staged_states + r * States)[lane] = float4(clipped);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Pack this simdgroup's 8 bf16 query rows into step-major q8sgf pairs in
    // place, and accumulate minus kInt8Bias times each row's query sum so the
    // page loop can multiply biased INT8 keys without subtracting per step.
    uint qpack[D / 8];
    threadgroup const ushort *q0 = reinterpret_cast<threadgroup const ushort *>(staged_q + fn * D);
    threadgroup const ushort *q1 = reinterpret_cast<threadgroup const ushort *>(staged_q + (fn + 1) * D);
#pragma unroll
    for (uint b = 0; b < D / 64; ++b)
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
    for (uint i = 0; i < D / 8; ++i) sg_queries[i * 32 + lane] = qpack[i];

    bias_a[0] = *reinterpret_cast<threadgroup const float2 *>(staged_states + fm * States + fn);
    bias_a[1] = *reinterpret_cast<threadgroup const float2 *>(staged_states + fm * States + 8 + fn);

    if (in_tree) {
#pragma unroll
      for (uint i = 0; i < 8 * TreeKeys / 32; ++i) {
        const uint idx = i * 32 + lane, f = idx / TreeKeys, key = idx % TreeKeys;
        const uint global_fused = part.first + min(uint(sg) * 8u + f, part.active - 1);
        const SplashTreeRow tree_row = part.tree[global_fused / G];
        const uint distance = tree_row.depth - popcount(tree_row.ancestors & ((1u << min(key, 31u)) - 1u));
        float bias = 0.0f;
        if (distance < Extent) {
          const uint entry = SPLASH_RELATIVE_ATTENTION_TABLE_TOP - distance;
          device const bfloat4 *high4 = reinterpret_cast<device const bfloat4 *>(table + ulong(entry) * States);
          float4 b0 = float4(high4[0]), b1 = float4(high4[1]), b2 = float4(high4[2]), b3 = float4(high4[3]);
          if (low_table) {
            device const bfloat4 *low4 = high4 + ulong(SPLASH_RELATIVE_ATTENTION_TABLE_ROWS) * (States / 4);
            b0 += float4(low4[0]);
            b1 += float4(low4[1]);
            b2 += float4(low4[2]);
            b3 += float4(low4[3]);
          }
          threadgroup const float4 *st = reinterpret_cast<threadgroup const float4 *>(staged_states + f * States);
          bias = (dot(st[0], b0) + dot(st[1], b1) + dot(st[2], b2) + dot(st[3], b3)) * SplashLog2E;
        }
        tree_rows[f * TreeKeys + key] = bias;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Order single-part K/V page stores before any simdgroup loads KV pages.
  if (parts == 1) threadgroup_barrier(mem_flags::mem_device);

  float2 output[D / 8];
#pragma unroll
  for (uint d = 0; d < D / 8; ++d) output[d] = float2(0.0f);
  float2 maximum(-INFINITY), denominator(0.0f);

  if (sg_active) {
    const uint2 global_fused(part.first + min(local_row, part.active - 1),
                             part.first + min(local_row + 1, part.active - 1));
    const uint2 query_row(global_fused.x / G, global_fused.y / G);
    const uint visible = part.origin + rows.rows;
    const uint2 limit(min(visible, part.origin + query_row.x + 1), min(visible, part.origin + query_row.y + 1));
    uint2 ancestors(0), depth(0);
    if (in_tree) {
      const SplashTreeRow a = part.tree[query_row.x], b = part.tree[query_row.y];
      ancestors = uint2(a.ancestors, b.ancestors);
      depth = uint2(a.depth, b.depth);
    }
    const uint2 position = in_tree ? part.origin + depth : limit - 1;
    const uint2 window_start(splash_attention_window_start<Window>(position.x),
                             splash_attention_window_start<Window>(position.y));
    const uint block = in_tree ? part.origin : 0xffffffffu;
    const uint low = simd_min(min(position.x, position.y));
    const uint least = part.least();
    const uint biased_page = splash_attention_first_page<Extent - 1>(least);
    const SplashAttentionWholePages whole =
        splash_attention_whole_pages<Window>(least, part.end() - least, in_tree, part.origin);
    const uint scale_base = q8sgf::page_token(fm, 0);
    const SplashKvAddressing<SplashRelativeKvHeads, D, int8_t> addressing(params.kv, place.kv_head);
    const uint2 lean_index((fn + uint2(0, 1)) * BiasSpan + position - low + (N - 1));

    const auto attend = [&](uint page, auto fast) __attribute__((always_inline)) {
      constexpr bool Fast = decltype(fast)::value;
      const SplashKvPageTensors<int8_t> tensors = addressing.page(page_table[page]);
      const float2 k01 = *reinterpret_cast<device const float2 *>(tensors.key_scales + scale_base);
      const float2 k45 = *reinterpret_cast<device const float2 *>(tensors.key_scales + scale_base + 4);
      const float2 v01 = *reinterpret_cast<device const float2 *>(tensors.value_scales + scale_base);
      const float2 v45 = *reinterpret_cast<device const float2 *>(tensors.value_scales + scale_base + 4);
      const float key_scale[4] = {k01.x, k01.y, k45.x, k45.y};
      const float value_scale[4] = {v01.x, v01.y, v45.x, v45.y};

      float2 scores[4] = {score_start, score_start, score_start, score_start};
#pragma unroll
      for (uint b = 0; b < D / 64; ++b)
#pragma unroll
        for (uint k = 0; k < 4; ++k) {
          q8sgf::KeyRun<int8_t> key_run;
          key_run.load(tensors.keys + q8sgf::page_token(fm, k) * D + 64 * b + 8 * fn);
#pragma unroll
          for (uint t = 0; t < 8; ++t)
            q8sgf::mma(scores[k], key_run.biased(t), q8sgf::bfloat_pair(sg_queries[(b * 8 + t) * 32 + lane]));
        }

      const uint token_start = page * N;
      const bool biased = !Fast && (Window != 0 || page >= biased_page);
      const bool masked = !Fast && !(page >= whole.begin && page < whole.end);
      if constexpr (!Fast) {
        if (biased) {
          // 1.9.0's bias table is descending and zero-padded by 64 rows at both
          // ends; for decode parts (slack <= 15) on pages >= biased_page every
          // entry in the 48-distance span lies in [2, 1133] < TABLE_ROWS, with
          // zeros for all distances outside [0, Extent).
          const int first_distance = int(low) - int(token_start + N - 1);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          float2 operand[BiasSpan / 8][2];
#pragma unroll
          for (uint tile = 0; tile < BiasSpan / 8; ++tile) {
            const int e0 = int(SPLASH_RELATIVE_ATTENTION_TABLE_TOP) - (first_distance + int(tile * 8 + fn));
            const int e1 = e0 - 1;
#pragma unroll
            for (uint step = 0; step < 2; ++step) {
              device const bfloat *col = table + step * 8 + fm;
              operand[tile][step] = float2(float(col[ulong(e0) * States]), float(col[ulong(e1) * States]));
            }
          }
          if (low_table) {
#pragma unroll
            for (uint tile = 0; tile < BiasSpan / 8; ++tile) {
              const int e0 = int(SPLASH_RELATIVE_ATTENTION_TABLE_TOP) - (first_distance + int(tile * 8 + fn));
              const int e1 = e0 - 1;
#pragma unroll
              for (uint step = 0; step < 2; ++step) {
                device const bfloat *lcol =
                    table + ulong(SPLASH_RELATIVE_ATTENTION_TABLE_ROWS) * States + step * 8 + fm;
                operand[tile][step] += float2(float(lcol[ulong(e0) * States]), float(lcol[ulong(e1) * States]));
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
        if constexpr (Fast) {
          seen[k] = bool2(true);
          scores[k] *= key_scale[k] * ScoreScale;
        } else {
          const uint tok = q8sgf::page_token(fm, k);
          const uint token = token_start + tok;
          seen[k] = masked ? bool2(q8sgf::sees(token, limit.x, window_start.x, in_tree, part.origin, ancestors.x),
                                   q8sgf::sees(token, limit.y, window_start.y, in_tree, part.origin, ancestors.y))
                           : bool2(true);
          float2 added(0.0f);
          if (biased) {
#pragma unroll
            for (uint r = 0; r < 2; ++r)
              added[r] = !in_tree || token < block
                             ? float(bias_rows[lean_index[r] - tok]) * SplashLog2E
                             : tree_rows[(fn + r) * TreeKeys + min(token - block, TreeKeys - 1)];
          }
          const float2 score = fma(scores[k], key_scale[k] * ScoreScale, added);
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
        if constexpr (Fast) {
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
        for (uint d = 0; d < D / 8; ++d) output[d] *= scale;
      float2 weights[4];
#pragma unroll
      for (uint k = 0; k < 4; ++k) {
        if constexpr (Fast) {
          weights[k] = probability[k] * value_scale[k];
        } else {
          weights[k] = float2(seen[k].x ? probability[k].x * value_scale[k] : 0.0f,
                              seen[k].y ? probability[k].y * value_scale[k] : 0.0f);
        }
      }
      device const int8_t *value_row = tensors.values + fm * N + 4 * fn;
      if constexpr (Fast) {
        // Subtract the INT8 value bias once per page rather than once at split end:
        // Apple7/8 fp32 MMA truncation drifts downward across 257+ single-split pages.
        const float2 page_bias =
            q8sgf::kInt8Bias * q8sgf::fragment_sum(weights[0] + weights[1] + weights[2] + weights[3]);
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
          q8sgf::ValueRun<int8_t> value_run;
          value_run.load(value_row + d * 8 * N);
          output[d] -= page_bias;
          q8sgf::mma(output[d], value_run.biased(0), weights[0]);
          q8sgf::mma(output[d], value_run.biased(1), weights[1]);
          q8sgf::mma(output[d], value_run.biased(2), weights[2]);
          q8sgf::mma(output[d], value_run.biased(3), weights[3]);
        }
      } else {
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
          q8sgf::ValueRun<int8_t> value_run;
          value_run.load(value_row + d * 8 * N);
          q8sgf::mma(output[d], value_run.step(0), weights[0]);
          q8sgf::mma(output[d], value_run.step(1), weights[1]);
          q8sgf::mma(output[d], value_run.step(2), weights[2]);
          q8sgf::mma(output[d], value_run.step(3), weights[3]);
        }
      }
    };

    if constexpr (Window == 0) {
      const uint fast_end = clamp(min(whole.end, biased_page), run.begin, run.end);
      for (uint page = run.begin; page < fast_end; ++page) attend(page, true_type{});
      for (uint page = fast_end; page < run.end; ++page) attend(page, false_type{});
    } else {
      for (uint page = run.begin; page < run.end; ++page) attend(page, false_type{});
    }
  }

  // Single-split fast path: finish directly from registers without touching
  // partials, statistics, or counters.
  if (run.written == 1) {
    if (sg_active) {
      threadgroup bfloat *staged_out = reinterpret_cast<threadgroup bfloat *>(sg_queries);
      if (relative.writes_table) simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint2 global_fused(part.first + min(local_row, part.active - 1),
                               part.first + min(local_row + 1, part.active - 1));
      const uint2 qrow(global_fused.x / G, global_fused.y / G);
      const uint2 head(place.kv_head * G + global_fused.x % G, place.kv_head * G + global_fused.y % G);
      const float2 sink(
          float(projection[(ulong(rows.first) + qrow.x) * Row::Stride + Row::SinkOffset + head.x]) * SplashLog2E,
          float(projection[(ulong(rows.first) + qrow.y) * Row::Stride + Row::SinkOffset + head.y]) * SplashLog2E);
      const float2 ref = max(maximum, sink);
      const float2 w(maximum.x == -INFINITY ? 0.0f : fast::exp2(maximum.x - ref.x),
                     maximum.y == -INFINITY ? 0.0f : fast::exp2(maximum.y - ref.y));
      const float2 denom = w * denominator + float2(fast::exp2(sink.x - ref.x), fast::exp2(sink.y - ref.y));
      if (local_row < part.active) {
        const ulong packed = ulong(rows.first) + qrow.x;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
          const uint dim = 8 * d + fm;
          const uint col = head.x * D + dim;
          const float gate = float(projection[packed * Row::Stride + Row::GateOffset + col]);
          const float quotient = denom.x > 0.0f ? (w.x * output[d].x) / denom.x : 0.0f;
          const bfloat elem = bfloat(float(bfloat(quotient)) * splash_sigmoid(gate));
          hidden[packed * Width + col] = elem;
          if (relative.writes_table) staged_out[fn * D + dim] = elem;
        }
      }
      if (local_row + 1 < part.active) {
        const ulong packed = ulong(rows.first) + qrow.y;
#pragma unroll
        for (uint d = 0; d < D / 8; ++d) {
          const uint dim = 8 * d + fm;
          const uint col = head.y * D + dim;
          const float gate = float(projection[packed * Row::Stride + Row::GateOffset + col]);
          const float quotient = denom.y > 0.0f ? (w.y * output[d].y) / denom.y : 0.0f;
          const bfloat elem = bfloat(float(bfloat(quotient)) * splash_sigmoid(gate));
          hidden[packed * Width + col] = elem;
          if (relative.writes_table) staged_out[(fn + 1) * D + dim] = elem;
        }
      }
      if (relative.writes_table) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint own_active = min(8u, part.active - uint(sg) * 8u);
        for (uint r = 0; r < own_active; ++r) {
          const uint gf = part.first + uint(sg) * 8u + r;
          const ulong packed = ulong(rows.first) + gf / G;
          const uint first_col = (place.kv_head * G + gf % G) * D;
#pragma unroll
          for (uint span = 0; span < D / 64; ++span) {
            const bfloat a = staged_out[r * D + 64 * span + 2 * lane];
            const bfloat b = staged_out[r * D + 64 * span + 2 * lane + 1];
            if (relative.writes_table == 2)
              gguf_sg::Table16F::write(reinterpret_cast<device float *>(out_table) + packed / 8 * Width * 8,
                                       out_sums + packed / 8 * gguf_sg::Table16F::sums_per_tile(Width), Width,
                                       first_col / 64 + span, packed % 8, lane, a, b);
            else
              gguf_sg::Table16::write(out_table + packed / 8 * Width * 8,
                                      out_sums + packed / 8 * gguf_sg::Table16::sums_per_tile(Width), Width,
                                      first_col / 64 + span, packed % 8, lane, a, b);
          }
        }
      }
    }
    return;
  }

  // Multi-split path: publish partials and statistics coherently and let the
  // last split to arrive combine them in split order.
  if (sg_active) {
    device coherent(device) float *published = partials + (slot + place.split) * SlotValues;
    if (local_row < part.active) {
#pragma unroll
      for (uint d = 0; d < D / 8; ++d) published[local_row * D + 8 * d + fm] = output[d].x;
    }
    if (local_row + 1 < part.active) {
#pragma unroll
      for (uint d = 0; d < D / 8; ++d) published[(local_row + 1) * D + 8 * d + fm] = output[d].y;
    }
    if (fm == 0) {
      device coherent(device) float *stat = statistics + ((slot + place.split) * MostRows + local_row) * 2;
      if (local_row < part.active) {
        stat[0] = maximum.x;
        stat[1] = denominator.x;
      }
      if (local_row + 1 < part.active) {
        stat[2] = maximum.y;
        stat[3] = denominator.y;
      }
    }
  }
  device atomic_uint *counter = counters + sequence.first_slot + index;
  if (!split_arrive_last(counter, run.written, thread_index, &scratch.arrival)) return;

  threadgroup float *weights = reinterpret_cast<threadgroup float *>(scratch.queries);
  threadgroup float *split_sums = weights + M * SPLASH_RELATIVE_ATTENTION_SPLITS;
  for (uint i = thread_index; i < part.active * run.written; i += Threads) {
    const uint of = i % run.written, r = i / run.written;
    const float2 st =
        *reinterpret_cast<device const coherent(device) float2 *>(statistics + ((slot + of) * MostRows + r) * 2);
    weights[i] = st.x;
    split_sums[i] = st.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < part.active) {
    const uint gf = part.first + thread_index, qrow = gf / G;
    const uint head = place.kv_head * G + gf % G;
    const float sink =
        float(projection[(ulong(rows.first) + qrow) * Row::Stride + Row::SinkOffset + head]) * SplashLog2E;
    threadgroup float *own = weights + thread_index * run.written;
    float ref = sink;
    for (uint of = 0; of < run.written; ++of) ref = max(ref, own[of]);
    float denom = 0.0f;
    for (uint of = 0; of < run.written; ++of) {
      own[of] = own[of] == -INFINITY ? 0.0f : fast::exp2(own[of] - ref);
      denom += own[of] * split_sums[thread_index * run.written + of];
    }
    scratch.denominators[thread_index] = denom + fast::exp2(sink - ref);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint CombineSplits = 4;
  for (uint r = sg; r < part.active; r += SG) {
    float4 numerator(0.0f);
    for (uint first_of = 0; first_of < run.written; first_of += CombineSplits) {
      float4 partial[CombineSplits];
#pragma unroll
      for (uint i = 0; i < CombineSplits; ++i)
        partial[i] = first_of + i < run.written
                         ? *reinterpret_cast<device const coherent(device) float4 *>(
                               partials + ((slot + first_of + i) * MostRows + r) * D + 4 * lane)
                         : float4(0.0f);
#pragma unroll
      for (uint i = 0; i < CombineSplits && first_of + i < run.written; ++i)
        numerator += weights[r * run.written + first_of + i] * partial[i];
    }
    const float denom = scratch.denominators[r];
    const float4 quotient = denom > 0.0f ? numerator / denom : float4(0.0f);
    const uint gf = part.first + r;
    const ulong packed = ulong(rows.first) + gf / G;
    const uint head = place.kv_head * G + gf % G;
    const uint col = head * D + 4 * lane;
    const bfloat4 gates =
        *reinterpret_cast<device const bfloat4 *>(projection + packed * Row::Stride + Row::GateOffset + col);
    const bfloat4 elem(bfloat(float(bfloat(quotient.x)) * splash_sigmoid(float(gates.x))),
                       bfloat(float(bfloat(quotient.y)) * splash_sigmoid(float(gates.y))),
                       bfloat(float(bfloat(quotient.z)) * splash_sigmoid(float(gates.z))),
                       bfloat(float(bfloat(quotient.w)) * splash_sigmoid(float(gates.w))));
    *reinterpret_cast<device bfloat4 *>(hidden + packed * Width + col) = elem;
    if (relative.writes_table) {
#pragma unroll
      for (uint span = 0; span < 2; ++span) {
        const bfloat4 held = as_type<bfloat4>(simd_shuffle(as_type<uint2>(elem), ushort(span * 16 + lane / 2)));
        const bfloat a = lane % 2 ? held.z : held.x;
        const bfloat b = lane % 2 ? held.w : held.y;
        if (relative.writes_table == 2)
          gguf_sg::Table16F::write(reinterpret_cast<device float *>(out_table) + packed / 8 * Width * 8,
                                   out_sums + packed / 8 * gguf_sg::Table16F::sums_per_tile(Width), Width,
                                   (head * D) / 64 + span, packed % 8, lane, a, b);
        else
          gguf_sg::Table16::write(out_table + packed / 8 * Width * 8,
                                  out_sums + packed / 8 * gguf_sg::Table16::sums_per_tile(Width), Width,
                                  (head * D) / 64 + span, packed % 8, lane, a, b);
      }
    }
  }
  split_release(counter, thread_index);
}

} // namespace

#define RELATIVE_ATTENTION_REGISTER_DECODE(Name, SG, Window)                                                  \
  kernel void Name(device const bfloat *projection [[buffer(0)]], device const bfloat *keys [[buffer(1)]],    \
                   device const bfloat *values [[buffer(2)]], device const float *query_scale [[buffer(3)]],  \
                   device const float *relative_scale [[buffer(4)]], device const bfloat *table [[buffer(5)]], \
                   device coherent(device) float *partials [[buffer(6)]],                                     \
                   device coherent(device) float *statistics [[buffer(7)]],                                   \
                   device atomic_uint *counters [[buffer(8)]], device bfloat *hidden [[buffer(9)]],           \
                   device bfloat *out_table [[buffer(10)]], device float *out_sums [[buffer(11)]],            \
                   device const SplashTreeRow *tree [[buffer(12)]],                                           \
                   device const SplashLaneRows *layout [[buffer(13)]],                                        \
                   constant SplashRelativeAttentionParams &params [[buffer(14)]],                             \
                   constant ulong *page_tables [[buffer(15)]], uint group [[threadgroup_position_in_grid]],   \
                   ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup RelativeAttentionRegisterScratch<SG> scratch;                                                 \
    relative_attention_register_decode<SG, Window>(projection, keys, values, query_scale, relative_scale,     \
                                                   table, partials, statistics, counters, hidden, out_table,  \
                                                   out_sums, tree, layout, params, page_tables, scratch,      \
                                                   group, lane, sg);                                          \
  }

RELATIVE_ATTENTION_REGISTER_DECODE(relative_attention_q8_register_lanes, 3, 0)
RELATIVE_ATTENTION_REGISTER_DECODE(relative_attention_q8_register_lanes_w1023, 3, 1023)
RELATIVE_ATTENTION_REGISTER_DECODE(relative_attention_q8_register_r16_lanes, 4, 0)
RELATIVE_ATTENTION_REGISTER_DECODE(relative_attention_q8_register_r16_lanes_w1023, 4, 1023)
#undef RELATIVE_ATTENTION_REGISTER_DECODE
