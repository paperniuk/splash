#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/paged_attention_tile.h"
#include "metal/kernels/common/paged_attention_sgf.h"

// The page loop (splash_paged_attention_tile) over the tiles of a dispatch's
// sequences (SplashAttentionParams), each tile SPLASH_ATTENTION_TILE_ROWS
// query rows of one KV head: a decode step's lanes and a prompt chunk's
// sequences alike, every sequence in one dispatch, its rows those of its
// entry of the command's layout (`layout`). A decode step's split binds its
// tree rows (SplashAttentionParams::trees); a prompt's binds another buffer
// of the dispatch in their place, of which it reads nothing.

// Split: KV heads vary first, then the places of the dispatch's list
// (SplashAttentionSplits), each a history split of a tile's part
// (splash_attention_tile_part). A place's sequence names its page table among
// the command's (splash_attention_page_table).
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, typename CacheElement,
          bool Int8Queries>
inline void splash_attention_split_phase(
    device bfloat *queries, device float *partials, device float *statistics, device const SplashTreeRow *tree,
    device const SplashLaneRows *layout, constant SplashAttentionParams &params,
    constant SplashAttentionSplits &splits, constant ulong *page_tables,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum, threadgroup float *previous_scale,
    threadgroup atomic_uint *rescale, uint3 group, uint thread_index, threadgroup bfloat *stage) {
  constexpr uint Parts = SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead);
  static_assert(QueryHeadsPerKVHead <= 16, "a dense tile's parts take a group of at most sixteen");
  static_assert(Parts <= SPLASH_ATTENTION_DENSE_PARTS, "a list holds a place for every part of a dispatch's splits");
  const uint split = splash_attention_split_index(splits, group.y);
  const uint kv_head = group.x;
  const uint s = splits.sequence[group.y], part = splits.part[group.y], split_count = splits.split_count[s];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile =
      splash_attention_tile_part<QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS, Parts, HeadDim>(
          splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(
              params, sequence, rows, kv_head, part / Parts, splits.first_slot[s], split_count),
          part % Parts, split_count);
  if (!tile.active || split >= tile.splits)
    return;
  splash_paged_attention_tile<KVHeads, QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS / Parts, HeadDim, Window,
                              CacheElement, Int8Queries>(
      queries + tile.offset, splash_attention_page_table(page_tables, params, s),
      params.kv, kv_head, tile.first_position, tile.active_rows, tile.splits, split, partials, statistics,
      tile.first_slot + split, scores, probabilities, row_max, row_sum, previous_scale, rescale,
      splash_attention_tree(params, sequence, rows, tree, tile.first_position), thread_index, stage);
}

// Reduce: a threadgroup of HeadDim threads per fused row of a tile, group.z
// the dispatch's tile, which writes the row as the out-projection's input
// (splash_attention_output_row): Gated by its query head's gate in its
// packed row (after every head's queries with GatesAfterQueries), at its
// output row (splash_attention_output), and with Table
// into the out-projection's table too. A reduce that adds learned sinks
// passes the layer's, one per query head, last.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, uint Table,
          bool GatesAfterQueries = false, class... Sinks>
inline void splash_attention_reduce_phase(
    device const float *partials, device const float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device bfloat *table, device float *sums, device const SplashLaneRows *layout,
    constant SplashAttentionParams &params, constant SplashAttentionSplits &splits, uint3 group, uint thread_index,
    threadgroup float2 *weights, threadgroup float *group_values, threadgroup bfloat *pairs, Sinks... sinks) {
  constexpr ushort M = SPLASH_ATTENTION_TILE_ROWS * QueryHeadsPerKVHead;
  constexpr ushort D = HeadDim;
  const uint fused_row = group.y;
  const uint s = splash_attention_sequence_of_tile(params, group.z), split_count = splits.split_count[s];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile = splash_attention_tile<KVHeads, QueryHeadsPerKVHead, HeadDim>(
      params, sequence, rows, group.x, group.z - sequence.first_tile, splits.first_slot[s], split_count);
  if (!tile.active || fused_row >= M || thread_index >= D)
    return;
  const bfloat value = splash_attention_reduce_row<QueryHeadsPerKVHead, SPLASH_ATTENTION_TILE_ROWS,
                                                   SPLASH_ATTENTION_TILE_PARTS(QueryHeadsPerKVHead), HeadDim, Window>(
      partials, statistics, tile, split_count, params.trees != 0, sequence.committed_tokens, fused_row,
      thread_index, weights, group_values, splash_group_sinks<QueryHeadsPerKVHead>(group.x, sinks)...);
  const SplashAttentionOutput place = splash_attention_output(
      params, s, rows, tile.first_position - sequence.committed_tokens + fused_row / QueryHeadsPerKVHead);
  splash_attention_output_row<KVHeads * QueryHeadsPerKVHead, KVHeads, HeadDim, Gated, Table, GatesAfterQueries>(
      value, packed_qkv, hidden, table, sums, place.packed, place.output,
      group.x * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead, thread_index, place.writes, pairs);
}

#define PAGED_ATTENTION_SPLIT(Name, Heads, Group, HeadDim, Window, CacheElement, Int8Queries)                 \
  kernel void Name(                                                                                           \
      device bfloat *queries [[buffer(0)]],                                                                   \
      device float *partials [[buffer(1)]],                                                                   \
      device float *statistics [[buffer(2)]],                                                                 \
      device const SplashTreeRow *tree [[buffer(3)]],                                                         \
      device const SplashLaneRows *layout [[buffer(4)]],                                                      \
      constant SplashAttentionParams &params [[buffer(5)]],                                                   \
      constant SplashAttentionSplits &splits [[buffer(6)]],                                                   \
      constant ulong *page_tables [[buffer(7)]],                                                              \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    constexpr uint M = Group * SPLASH_ATTENTION_TILE_ROWS / SPLASH_ATTENTION_TILE_PARTS(Group);               \
    constexpr uint N = SplashKvPageTokens;                                                                    \
    alignas(16) threadgroup float scores[M * N];                                                              \
    alignas(16) threadgroup bfloat probabilities[M * N];                                                      \
    threadgroup float row_max[M];                                                                             \
    threadgroup float row_sum[M];                                                                             \
    threadgroup float previous_scale[M];                                                                      \
    constexpr bool packed = is_same<CacheElement, SplashKvQ4>::value;                                         \
    alignas(16) threadgroup bfloat stage[packed ? N * HeadDim : 1];                                           \
    threadgroup atomic_uint rescale;                                                                          \
    splash_attention_split_phase<Heads, Group, HeadDim, Window, CacheElement, Int8Queries>(                   \
        queries, partials, statistics, tree, layout, params, splits, page_tables, scores, probabilities,      \
        row_max, row_sum, previous_scale, &rescale, group, thread_index, stage);                              \
  }

// A geometry's splits (SPLASH_ATTENTION_DENSE_GEOMETRIES): INT8 pages; INT8
// query codes against the INT8 keys, where a split reads enough pages
// (AttentionCalibration::int8QueriesFromPages); and BF16 pages, which share
// the page loop and reduction, without quantization scales.
#define PAGED_ATTENTION_SPLITS(Suffix, Heads, Group, HeadDim, Window, Output)                                 \
  PAGED_ATTENTION_SPLIT(attention_q8_split##Suffix, Heads, Group, HeadDim, Window, int8_t, false)             \
  PAGED_ATTENTION_SPLIT(attention_q8q_split##Suffix, Heads, Group, HeadDim, Window, int8_t, true)             \
  PAGED_ATTENTION_SPLIT(attention_bf16_split##Suffix, Heads, Group, HeadDim, Window, bfloat, false)
SPLASH_ATTENTION_DENSE_GEOMETRIES(PAGED_ATTENTION_SPLITS)
#undef PAGED_ATTENTION_SPLITS
PAGED_ATTENTION_SPLIT(attention_q4_split_kv2_g16_d128, 2, 16, 128, 0, SplashKvQ4, false)
#undef PAGED_ATTENTION_SPLIT

// Apple7/8 register tile (paged_attention_sgf.h): the bindings, grid and
// split list of the split above (SplashAttentionSplits, page tables through
// the lane table), one simdgroup per eight fused rows of the tile's part
// (32 x Group / Parts threads). Slots, partials and statistics are the MPP
// tile's, so the reduces below combine them unchanged. There are no INT8
// query codes: the register tile reads INT8 keys as exact half already.
// A Q4 split (Staged 1) expands each page into a threadgroup bfloat stage
// that its simdgroups share; the INT8 and BF16 splits read their pages as is.
#define SGF_KV_STAGE_0(HeadDim)
#define SGF_KV_STAGE_1(HeadDim) alignas(16) threadgroup bfloat kv_stage[SplashKvPageTokens * HeadDim];
#define SGF_KV_STAGE_ARGUMENT_0
#define SGF_KV_STAGE_ARGUMENT_1 , kv_stage
#define SGF_ATTENTION_SPLIT(Name, Heads, Group, HeadDim, Window, CacheElement, Staged)                         \
  kernel void Name(                                                                                           \
      device bfloat *queries [[buffer(0)]],                                                                   \
      device float *partials [[buffer(1)]],                                                                   \
      device float *statistics [[buffer(2)]],                                                                 \
      device const SplashTreeRow *tree [[buffer(3)]],                                                         \
      device const SplashLaneRows *layout [[buffer(4)]],                                                      \
      constant SplashAttentionParams &params [[buffer(5)]],                                                   \
      constant SplashAttentionSplits &splits [[buffer(6)]],                                                   \
      constant ulong *page_tables [[buffer(7)]],                                                              \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint sg [[simdgroup_index_in_threadgroup]],                                                             \
      uint lane [[thread_index_in_simdgroup]]) {                                                              \
    constexpr uint Parts = SPLASH_ATTENTION_TILE_PARTS(Group);                                                \
    constexpr uint Simdgroups = Group / Parts;                                                                \
    threadgroup uint query_stage[Simdgroups * 32 * (HeadDim / 8)];                                            \
    SGF_KV_STAGE_##Staged(HeadDim)                                                                            \
    const uint split = splash_attention_split_index(splits, group.y);                                         \
    const uint kv_head = group.x;                                                                             \
    const uint s = splits.sequence[group.y], part = splits.part[group.y], split_count = splits.split_count[s];\
    constant SplashAttentionSequence &sequence = params.sequence[s];                                          \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s);                                \
    const SplashAttentionTile tile =                                                                          \
        splash_attention_tile_part<Group, SPLASH_ATTENTION_TILE_ROWS, Parts, HeadDim>(                        \
            splash_attention_tile<Heads, Group, HeadDim>(params, sequence, rows, kv_head, part / Parts,       \
                                                         splits.first_slot[s], split_count),                  \
            part % Parts, split_count);                                                                       \
    if (!tile.active || split >= tile.splits || sg >= Simdgroups)                                             \
      return;                                                                                                 \
    q8sgf::tile<Heads, Group, CacheElement, SPLASH_ATTENTION_TILE_ROWS / Parts, HeadDim, Window>(             \
        queries + tile.offset, splash_attention_page_table(page_tables, params, s), params.kv, kv_head,       \
        tile.first_position, tile.active_rows, tile.splits, split, partials, statistics,                      \
        tile.first_slot + split, splash_attention_tree(params, sequence, rows, tree, tile.first_position),    \
        sg, lane, query_stage SGF_KV_STAGE_ARGUMENT_##Staged);                                                \
  }

// Each dense geometry's register splits (SPLASH_ATTENTION_DENSE_GEOMETRIES),
// INT8 and BF16 pages, and Q4 for Muse Glimmer's full layers: the MPP splits'
// names with _sgf after _split.
#define SGF_ATTENTION_SPLITS(Suffix, Heads, Group, HeadDim, Window, Output)                                   \
  SGF_ATTENTION_SPLIT(attention_q8_split_sgf##Suffix, Heads, Group, HeadDim, Window, int8_t, 0)               \
  SGF_ATTENTION_SPLIT(attention_bf16_split_sgf##Suffix, Heads, Group, HeadDim, Window, bfloat, 0)
SPLASH_ATTENTION_DENSE_GEOMETRIES(SGF_ATTENTION_SPLITS)
#undef SGF_ATTENTION_SPLITS
SGF_ATTENTION_SPLIT(attention_q4_split_sgf_kv2_g16_d128, 2, 16, 128, 0, SplashKvQ4, 1)
#undef SGF_ATTENTION_SPLIT
#undef SGF_KV_STAGE_0
#undef SGF_KV_STAGE_1
#undef SGF_KV_STAGE_ARGUMENT_0
#undef SGF_KV_STAGE_ARGUMENT_1

// Bindings: the partials and statistics, the projection's packed rows (a
// gated geometry's gates, another buffer of the dispatch for an ungated one),
// the out-projection's input rows, its table and the table's sums (other
// buffers of the dispatch without a table), the command's layout, then the
// parameters and the splits; a reduce that adds learned sinks binds the
// layer's, an F32 per query head, before them. Each is compiled plain and,
// _table16, writing the out-projection's Table16 input too, or _table16f its
// Table16F input (Apple7/8's register tile). A SINKS geometry's reduce has no
// output gate (Flint's layers have none).
#define PAGED_ATTENTION_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Table, GatesAfterQueries)          \
  kernel void Name(                                                                                           \
      device const float *partials [[buffer(0)]],                                                             \
      device const float *statistics [[buffer(1)]],                                                           \
      device const bfloat *packed_qkv [[buffer(2)]],                                                          \
      device bfloat *hidden [[buffer(3)]],                                                                    \
      device bfloat *table [[buffer(4)]],                                                                     \
      device float *sums [[buffer(5)]],                                                                       \
      device const SplashLaneRows *layout [[buffer(6)]],                                                      \
      constant SplashAttentionParams &params [[buffer(7)]],                                                   \
      constant SplashAttentionSplits &splits [[buffer(8)]],                                                   \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                                                 \
    threadgroup float group_values[HeadDim / 32];                                                             \
    threadgroup bfloat pairs[HeadDim];                                                                        \
    splash_attention_reduce_phase<Heads, Group, HeadDim, Window, true, Table, GatesAfterQueries>(             \
        partials, statistics, packed_qkv, hidden, table, sums, layout, params, splits, group, thread_index,   \
        weights, group_values, pairs);                                                                        \
  }
#define PAGED_ATTENTION_SINK_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Window, Table)                        \
  kernel void Name(                                                                                           \
      device const float *partials [[buffer(0)]],                                                             \
      device const float *statistics [[buffer(1)]],                                                           \
      device const bfloat *packed_qkv [[buffer(2)]],                                                          \
      device bfloat *hidden [[buffer(3)]],                                                                    \
      device bfloat *table [[buffer(4)]],                                                                     \
      device float *sums [[buffer(5)]],                                                                       \
      device const SplashLaneRows *layout [[buffer(6)]],                                                      \
      device const float *sinks [[buffer(7)]],                                                                \
      constant SplashAttentionParams &params [[buffer(8)]],                                                   \
      constant SplashAttentionSplits &splits [[buffer(9)]],                                                   \
      uint3 group [[threadgroup_position_in_grid]],                                                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                                                    \
    threadgroup float2 weights[SplashAttentionMaximumSplits];                                                 \
    threadgroup float group_values[HeadDim / 32];                                                             \
    threadgroup bfloat pairs[HeadDim];                                                                        \
    splash_attention_reduce_phase<Heads, Group, HeadDim, Window, false, Table>(                               \
        partials, statistics, packed_qkv, hidden, table, sums, layout, params, splits, group, thread_index,   \
        weights, group_values, pairs, sinks);                                                                 \
  }
#define PAGED_ATTENTION_REDUCE_GATED(Suffix, Heads, Group, HeadDim, Window)                                   \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix, Heads, Group, HeadDim, Window, 0, false)             \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix##_table16, Heads, Group, HeadDim, Window,             \
                                SplashAttentionTable16, false)                                                \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix##_table16f, Heads, Group, HeadDim, Window,            \
                                SplashAttentionTable16F, false)
#define PAGED_ATTENTION_REDUCE_GATES_AFTER_QUERIES(Suffix, Heads, Group, HeadDim, Window)                     \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix, Heads, Group, HeadDim, Window, 0, true)             \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix##_table16, Heads, Group, HeadDim, Window,             \
                                SplashAttentionTable16, true)                                                 \
  PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce##Suffix##_table16f, Heads, Group, HeadDim, Window,            \
                                SplashAttentionTable16F, true)
#define PAGED_ATTENTION_REDUCE_SINKS(Suffix, Heads, Group, HeadDim, Window)                                   \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(attention_reduce##Suffix##_sinks, Heads, Group, HeadDim, Window, 0)      \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(attention_reduce##Suffix##_sinks_table16, Heads, Group, HeadDim, Window, \
                                     SplashAttentionTable16)                                                  \
  PAGED_ATTENTION_SINK_REDUCE_KERNEL(attention_reduce##Suffix##_sinks_table16f, Heads, Group, HeadDim,        \
                                     Window, SplashAttentionTable16F)
#define PAGED_ATTENTION_REDUCES(Suffix, Heads, Group, HeadDim, Window, Output)                                \
  PAGED_ATTENTION_REDUCE_##Output(Suffix, Heads, Group, HeadDim, Window)
SPLASH_ATTENTION_DENSE_GEOMETRIES(PAGED_ATTENTION_REDUCES)
#undef PAGED_ATTENTION_REDUCES
#undef PAGED_ATTENTION_REDUCE_SINKS
#undef PAGED_ATTENTION_REDUCE_GATES_AFTER_QUERIES
#undef PAGED_ATTENTION_REDUCE_GATED
#undef PAGED_ATTENTION_SINK_REDUCE_KERNEL
#undef PAGED_ATTENTION_REDUCE_KERNEL
