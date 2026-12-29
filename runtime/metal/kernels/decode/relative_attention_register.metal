#pragma clang fp reassociate(off)
#include "metal/kernels/common/relative_attention_register.h"
#include "metal/kernels/common/relative_attention_store.h"

// Apple7/8 (M1, M2) register-tile decode kernels for relative attention over
// INT8 KV pages with bf16 queries (ops::RelativeAttention,
// AttentionCalibration::registerRelative).
//
// Narrow decode steps (lane cap <= 8, at most 24 fused rows, one part) run in
// SG = 3 simdgroups (96 threads, ~10 KiB threadgroup memory -> 3 TGs/core on
// Apple7/8's 32 KiB per core). Wide steps (lane cap 9..16, up to 32 fused rows
// per part) run in SG = 4 simdgroups (128 threads, ~13.5 KiB -> 2 TGs/core).
namespace {

using namespace relative_register;

template <uint SG> using DecodeScratch = Scratch<SG, kDecodeBiasSpan, true>;

template <uint SG, uint Window>
inline void relative_attention_register_decode(
    device const bfloat *projection, device const bfloat *keys, device const bfloat *values,
    device const float *query_scale, device const float *relative_scale, device const bfloat *table,
    device coherent(device) float *partials, device coherent(device) float *statistics, device atomic_uint *counters,
    device bfloat *hidden, device bfloat *out_table, device float *out_sums, device const SplashTreeRow *tree,
    device const SplashLaneRows *layout, constant SplashRelativeAttentionParams &relative, constant ulong *page_tables,
    threadgroup DecodeScratch<SG> &scratch, uint group, ushort lane, ushort sg) {
  constexpr uint M = SG * 8;
  constexpr uint BiasSpan = kDecodeBiasSpan;
  static_assert(M <= kMostRows, "register decode geometry");
  static_assert(8 * BiasSpan * sizeof(half) >= 8 * kStates * sizeof(float),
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
  const uint fused = rows.rows * kG, first = place.part * kMostRows;
  if (!splash_attention_contract_valid(params, sequence) || sequence.split_count > SPLASH_RELATIVE_ATTENTION_SPLITS ||
      place.kv_head >= SplashRelativeKvHeads || first >= fused || sequence.row_bound > kTreeKeys)
    return;
  const uint active = min(kMostRows, fused - first);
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
      const uint at = sequence.committed_tokens + row, page = at / kN;
      if (splash_relative_attention_stores(run, page))
        relative_attention_store_head<SplashRelativeKvHeads, int8_t>(
            keys, values, (ulong(rows.first) + row) * (SplashRelativeKvHeads * kD) + place.kv_head * kD,
            page_table[page], params.kv, place.kv_head, at % kN, lane);
    }

  const uint thread_index = uint(sg) * 32u + uint(lane);
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  const uint local_row = uint(sg) * 8u + fn;
  const bool sg_active = uint(sg) * 8u < part.active;
  const bool in_tree = part.tree != nullptr;
  const bool low_table = relative.low_table != 0;

  threadgroup uint *sg_queries = scratch.queries + uint(sg) * 32u * (kD / 8);
  threadgroup half *bias_rows = scratch.bias + uint(sg) * 8u * BiasSpan;
  threadgroup float *tree_rows = scratch.tree + uint(sg) * 8u * kTreeKeys;
  float2 bias_a[2] = {float2(0.0f), float2(0.0f)};
  float2 score_start(0.0f);

  if (sg_active) {
    stage_queries_and_states<Window, true>(projection, query_scale, relative_scale, part, rows.first, place.kv_head,
                                           lane, sg, fm, fn, sg_queries, bias_rows, bias_a, score_start);
    if (in_tree) {
      threadgroup const float *staged_states = reinterpret_cast<threadgroup const float *>(bias_rows);
#pragma unroll
      for (uint i = 0; i < 8 * kTreeKeys / 32; ++i) {
        const uint idx = i * 32 + lane, f = idx / kTreeKeys, key = idx % kTreeKeys;
        const uint global_fused = part.first + min(uint(sg) * 8u + f, part.active - 1);
        const SplashTreeRow tree_row = part.tree[global_fused / kG];
        const uint distance = tree_row.depth - popcount(tree_row.ancestors & ((1u << min(key, 31u)) - 1u));
        float bias = 0.0f;
        if (distance < kExtent) {
          const uint entry = SPLASH_RELATIVE_ATTENTION_TABLE_TOP - distance;
          device const bfloat4 *high4 = reinterpret_cast<device const bfloat4 *>(table + ulong(entry) * kStates);
          float4 b0 = float4(high4[0]), b1 = float4(high4[1]), b2 = float4(high4[2]), b3 = float4(high4[3]);
          if (low_table) {
            device const bfloat4 *low4 = high4 + ulong(SPLASH_RELATIVE_ATTENTION_TABLE_ROWS) * (kStates / 4);
            b0 += float4(low4[0]);
            b1 += float4(low4[1]);
            b2 += float4(low4[2]);
            b3 += float4(low4[3]);
          }
          threadgroup const float4 *st = reinterpret_cast<threadgroup const float4 *>(staged_states + f * kStates);
          bias = (dot(st[0], b0) + dot(st[1], b1) + dot(st[2], b2) + dot(st[3], b3)) * SplashLog2E;
        }
        tree_rows[f * kTreeKeys + key] = bias;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Order single-part K/V page stores before any simdgroup loads KV pages.
  if (parts == 1) threadgroup_barrier(mem_flags::mem_device);

  float2 output[kD / 8];
#pragma unroll
  for (uint d = 0; d < kD / 8; ++d) output[d] = float2(0.0f);
  float2 maximum(-INFINITY), denominator(0.0f);

  if (sg_active) {
    const uint2 global_fused(part.first + min(local_row, part.active - 1),
                             part.first + min(local_row + 1, part.active - 1));
    const uint2 query_row(global_fused.x / kG, global_fused.y / kG);
    const uint visible = part.origin + rows.rows;
    const uint2 limit(min(visible, part.origin + query_row.x + 1), min(visible, part.origin + query_row.y + 1));
    uint2 ancestors(0), depth(0);
    if (in_tree) {
      const SplashTreeRow a = part.tree[query_row.x], b = part.tree[query_row.y];
      ancestors = uint2(a.ancestors, b.ancestors);
      depth = uint2(a.depth, b.depth);
    }
    const uint2 position = in_tree ? part.origin + depth : limit - 1;
    const uint low = simd_min(min(position.x, position.y));
    const uint least = part.least();
    const uint biased_page = splash_attention_first_page<kExtent - 1>(least);
    const SplashAttentionWholePages whole =
        splash_attention_whole_pages<Window>(least, part.end() - least, in_tree, part.origin);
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
        in_tree ? part.origin : 0xffffffffu,
        ancestors,
        in_tree,
        low_table};

    if constexpr (Window == 0) {
      const uint fast_end = clamp(min(whole.end, biased_page), run.begin, run.end);
      for (uint page = run.begin; page < fast_end; ++page)
        attend_page<Window, BiasSpan, true, true, true>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                        tree_rows, bias_a, score_start, ctx, lane, fm, fn, output,
                                                        maximum, denominator);
      for (uint page = fast_end; page < run.end; ++page)
        attend_page<Window, BiasSpan, true, false, false>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                          tree_rows, bias_a, score_start, ctx, lane, fm, fn, output,
                                                          maximum, denominator);
    } else {
      for (uint page = run.begin; page < run.end; ++page)
        attend_page<Window, BiasSpan, true, false, false>(page, page_table, addressing, table, sg_queries, bias_rows,
                                                          tree_rows, bias_a, score_start, ctx, lane, fm, fn, output,
                                                          maximum, denominator);
    }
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
    threadgroup DecodeScratch<SG> scratch;                                                                    \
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
