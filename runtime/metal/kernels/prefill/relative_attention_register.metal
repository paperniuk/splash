#pragma clang fp reassociate(off)
#include "metal/kernels/common/relative_attention_register.h"

// Apple7/8 (M1, M2) register-tile prefill kernels for relative attention over
// INT8 KV pages with bf16 queries (ops::RelativeAttention,
// AttentionCalibration::registerRelative). Each threadgroup owns one 32-fused-row
// part (4 simdgroups x 8 fused rows, 128 threads, 10768 B scratch -> 3 TGs/core).
namespace {

using namespace relative_register;

using PrefillScratch = Scratch<4, kPrefillBiasSpan, false>;

template <uint Window>
inline void relative_attention_register_prefill(
    device const bfloat *projection, device const float *query_scale, device const float *relative_scale,
    device const bfloat *table, device coherent(device) float *partials, device coherent(device) float *statistics,
    device atomic_uint *counters, device bfloat *hidden, device bfloat *out_table, device float *out_sums,
    device const SplashLaneRows *layout, constant SplashRelativeAttentionParams &relative, constant ulong *page_tables,
    threadgroup PrefillScratch &scratch, uint group, ushort lane, ushort sg) {
  constexpr uint SG = 4;
  constexpr uint M = SG * 8;
  constexpr uint BiasSpan = kPrefillBiasSpan;
  static_assert(M == kMostRows, "register prefill geometry");
  static_assert(8 * BiasSpan * sizeof(half) >= 8 * kStates * sizeof(float),
                "staged states fit in a simdgroup's bias slice before the page loop");
  static_assert(sizeof(scratch.queries) >= 2 * M * SPLASH_RELATIVE_ATTENTION_SPLITS * sizeof(float),
                "combine weights and split sums fit in scratch.queries");

  constant SplashAttentionParams &params = relative.attention;
  const uint s = splash_attention_sequence_of_tile(params, group / SplashRelativeKvHeads);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint total_parts = SPLASH_RELATIVE_ATTENTION_PARTS(sequence.row_bound);
  const uint skip_parts = relative.skip_parts;
  if (skip_parts >= total_parts) return;
  const uint parts = total_parts - skip_parts;
  const SplashRelativeAttentionPlace place =
      splash_relative_attention_place(group - sequence.first_slot, parts, sequence.split_count);
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint fused = rows.rows * kG, first = (skip_parts + place.part) * kMostRows;
  if (!splash_attention_contract_valid(params, sequence) || sequence.split_count > SPLASH_RELATIVE_ATTENTION_SPLITS ||
      place.kv_head >= SplashRelativeKvHeads || first >= fused)
    return;
  const uint active = min(kMostRows, fused - first);
  const RelativeAttentionPart part{sequence.committed_tokens, first, active, nullptr};
  const SplashRelativeAttentionRun run =
      relative_attention_run<Window>(part, sequence.split_count, place.split, relative.pass, relative.pass_pages,
                                     relative.passes[s]);
  if (run.begin >= run.end) return;

  const uint index = place.kv_head * parts + place.part;
  const ulong slot = ulong(sequence.first_slot) + ulong(index) * sequence.split_count;
  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);

  const uint thread_index = uint(sg) * 32u + uint(lane);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  const uint local_row = uint(sg) * 8u + fn;
  const bool sg_active = uint(sg) * 8u < part.active;

  threadgroup uint *sg_queries = scratch.queries + uint(sg) * 32u * (kD / 8);
  threadgroup half *bias_rows = scratch.bias + uint(sg) * 8u * BiasSpan;
  float2 bias_a[2] = {float2(0.0f), float2(0.0f)};
  float2 score_start(0.0f);

  if (sg_active) {
    stage_queries_and_states<Window, false>(projection, query_scale, relative_scale, part, rows.first, place.kv_head,
                                            lane, sg, fm, fn, sg_queries, bias_rows, bias_a, score_start);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  float2 output[kD / 8];
#pragma unroll
  for (uint d = 0; d < kD / 8; ++d) output[d] = float2(0.0f);
  float2 maximum(-INFINITY), denominator(0.0f);

  if (sg_active) {
    if (run.resumes) {
      device const coherent(device) float *saved = partials + slot * kSlotValues;
      if (local_row < part.active) {
#pragma unroll
        for (uint d = 0; d < kD / 8; ++d) output[d].x = saved[local_row * kD + 8 * d + fm];
      }
      if (local_row + 1 < part.active) {
#pragma unroll
        for (uint d = 0; d < kD / 8; ++d) output[d].y = saved[(local_row + 1) * kD + 8 * d + fm];
      }
      device const coherent(device) float *stat = statistics + (slot * kMostRows + local_row) * 2;
      if (local_row < part.active) {
        maximum.x = stat[0];
        denominator.x = stat[1];
      }
      if (local_row + 1 < part.active) {
        maximum.y = stat[2];
        denominator.y = stat[3];
      }
    }

    const uint2 global_fused(part.first + min(local_row, part.active - 1),
                             part.first + min(local_row + 1, part.active - 1));
    const uint2 query_row(global_fused.x / kG, global_fused.y / kG);
    const uint visible = part.origin + rows.rows;
    const uint2 limit(min(visible, part.origin + query_row.x + 1), min(visible, part.origin + query_row.y + 1));
    const uint2 position = limit - 1;
    const uint low = simd_min(min(position.x, position.y));
    const uint least = part.least();
    const uint biased_page = splash_attention_first_page<kExtent - 1>(least);
    const SplashAttentionWholePages whole =
        splash_attention_whole_pages<Window>(least, part.end() - least, false, part.origin);
    const SplashKvAddressing<SplashRelativeKvHeads, kD, int8_t> addressing(params.kv, place.kv_head);
    const PageParams ctx{
        limit,
        uint2(splash_attention_window_start<Window>(position.x), splash_attention_window_start<Window>(position.y)),
        (fn + uint2(0, 1)) * BiasSpan + position - low + (kN - 1),
        low,
        biased_page,
        whole,
        q8sgf::page_token(fm, 0),
        part.origin,
        0xffffffffu,
        uint2(0),
        false,
        relative.low_table != 0};

    if constexpr (Window == 0) {
      const uint whole_end = clamp(whole.end, run.begin, run.end);
      const uint unbiased_end = clamp(biased_page, run.begin, whole_end);
      for (uint page = run.begin; page < unbiased_end; ++page)
        attend_page<Window, BiasSpan, false, true, true>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                         nullptr, bias_a, score_start, ctx, lane, fm, fn, output,
                                                         maximum, denominator);
      for (uint page = unbiased_end; page < whole_end; ++page)
        attend_page<Window, BiasSpan, false, true, false>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                          nullptr, bias_a, score_start, ctx, lane, fm, fn, output,
                                                          maximum, denominator);
      for (uint page = whole_end; page < run.end; ++page)
        attend_page<Window, BiasSpan, false, false, false>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                           nullptr, bias_a, score_start, ctx, lane, fm, fn, output,
                                                           maximum, denominator);
    } else {
      const uint whole_begin = clamp(whole.begin, run.begin, run.end);
      const uint whole_end = clamp(whole.end, whole_begin, run.end);
      for (uint page = run.begin; page < whole_begin; ++page)
        attend_page<Window, BiasSpan, false, false, false>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                           nullptr, bias_a, score_start, ctx, lane, fm, fn, output,
                                                           maximum, denominator);
      for (uint page = whole_begin; page < whole_end; ++page)
        attend_page<Window, BiasSpan, false, true, false>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                          nullptr, bias_a, score_start, ctx, lane, fm, fn, output,
                                                          maximum, denominator);
      for (uint page = whole_end; page < run.end; ++page)
        attend_page<Window, BiasSpan, false, false, false>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                           nullptr, bias_a, score_start, ctx, lane, fm, fn, output,
                                                           maximum, denominator);
    }
  }

  // Multi-pass pause: save running output and statistics for the next pass.
  if (run.pauses) {
    if (sg_active) store_slot(partials, statistics, slot, output, maximum, denominator, local_row, part.active, fm);
    return;
  }

  if (run.written == 1) {
    if (sg_active)
      finish_single_split(projection, hidden, out_table, out_sums, part, rows.first, place.kv_head,
                          relative.writes_table, sg_queries, output, maximum, denominator, local_row, lane, sg, fm, fn);
    return;
  }

  if (sg_active) store_slot(partials, statistics, slot + place.split, output, maximum, denominator, local_row,
                            part.active, fm);
  device atomic_uint *counter = counters + sequence.first_slot + index;
  if (!split_arrive_last(counter, run.written, thread_index, &scratch.arrival)) return;
  combine_splits<SG>(projection, partials, statistics, counter, hidden, out_table, out_sums, part, rows.first,
                     place.kv_head, slot, run.written, relative.writes_table, scratch.queries,
                     denominators_ptr(scratch), thread_index, lane, sg);
}

} // namespace

#define RELATIVE_ATTENTION_REGISTER_PREFILL(Name, Window)                                                       \
  kernel void Name(device const bfloat *projection [[buffer(0)]], device const bfloat *keys [[buffer(1)]],      \
                   device const bfloat *values [[buffer(2)]], device const float *query_scale [[buffer(3)]],    \
                   device const float *relative_scale [[buffer(4)]], device const bfloat *table [[buffer(5)]],  \
                   device coherent(device) float *partials [[buffer(6)]],                                       \
                   device coherent(device) float *statistics [[buffer(7)]],                                     \
                   device atomic_uint *counters [[buffer(8)]], device bfloat *hidden [[buffer(9)]],             \
                   device bfloat *out_table [[buffer(10)]], device float *out_sums [[buffer(11)]],              \
                   device const SplashTreeRow *tree [[buffer(12)]],                                             \
                   device const SplashLaneRows *layout [[buffer(13)]],                                          \
                   constant SplashRelativeAttentionParams &params [[buffer(14)]],                               \
                   constant ulong *page_tables [[buffer(15)]], uint group [[threadgroup_position_in_grid]],     \
                   ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {   \
    (void)keys;                                                                                                 \
    (void)values;                                                                                               \
    (void)tree;                                                                                                 \
    threadgroup PrefillScratch scratch;                                                                         \
    relative_attention_register_prefill<Window>(projection, query_scale, relative_scale, table, partials,       \
                                                statistics, counters, hidden, out_table, out_sums, layout,      \
                                                params, page_tables, scratch, group, lane, sg);                 \
  }

RELATIVE_ATTENTION_REGISTER_PREFILL(relative_attention_q8_register, 0)
RELATIVE_ATTENTION_REGISTER_PREFILL(relative_attention_q8_register_w1023, 1023)
#undef RELATIVE_ATTENTION_REGISTER_PREFILL
