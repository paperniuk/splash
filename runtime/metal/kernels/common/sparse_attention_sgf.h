#pragma once

#include "metal/kernels/common/paged_attention_sgf.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// Apple7/8 (M1/M2) register-matrix sparse attention (the Register tile of
// sparse_attention_tile.h): the MPP tile's lists, partition, masks, partials
// and statistics, on q8sgf's fragments. Each of the tile's G simdgroups owns
// eight fused rows and keeps their scores, softmax and O^T in registers, as
// q8sgf::tile does over a page. A step takes kSparseSgfBlocks list entries,
// 32 tokens: the entries' pages and places, and the step's values transposed
// to [dimension][token] (the dense page's value layout, which PV reads as
// q8sgf::tile does), go through threadgroup memory, and so do NVFP4's keys,
// expanded once a step (SparseScratch); a lane reads int8 keys and their
// scales from the cache itself. Tokens of a slot past the list's end, of a
// block a row does not attend, past a row's causal end or, in a tree, off the
// row's path never contribute.
namespace q8sgf {

constant constexpr uint kSparseSgfBlocks = 32 / SPLASH_ATTENTION_BLOCK_TOKENS;
static_assert(SplashSparsePartitionBlocks % kSparseSgfBlocks == 0,
              "a partition unit is whole register steps");

template <typename CacheElement> struct SparseScratch {
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  // Pad 1-byte INT8 rows from 32 B to 40 B (preserving 8 B uint2 alignment)
  // to avoid 8-way threadgroup bank conflicts across the 8 fm rows; keep
  // 2-byte BF16/NVFP4 rows at 32 elements (64 B, zero extra shared memory).
  static constexpr constant uint kValStride = is_same<Staged, int8_t>::value ? 40u : 32u;
  uint entries[kSparseSgfBlocks];
  SplashKvPage pages[kSparseSgfBlocks];
  uint places[kSparseSgfBlocks];
  // NVFP4 also stages keys here, token-major with kSparseKeyStride BF16s a
  // token: 8 past the 256 dimensions, so the expansion's stores (16 threads a
  // token) spread over 8 bank groups rather than 4; QK's loads take 4 either
  // way. On an M1 Pro, a 32K prefill takes 93.6 s, against 96.5 s unpadded.
  alignas(16) Staged values[SPLASH_KV_HEAD_DIMENSION * kValStride +
                            (is_same<CacheElement, SplashKvNvfp4>::value ? 8 * 32 : 0)];
};
constant constexpr uint kSparseKeyStride = SPLASH_KV_HEAD_DIMENSION + 8;

// Copies the step's values, token-major in the cache, into the stage as
// [dimension][token]; tokens of a slot past the list's end are zero.
template <uint KVHeads, typename CacheElement>
inline void sparse_gather_values(threadgroup SparseScratch<CacheElement> &scratch,
                                 const SplashKvAddressing<KVHeads, SPLASH_KV_HEAD_DIMENSION, CacheElement> addressing,
                                 uint thread_index, uint threads) {
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  if constexpr (is_same<CacheElement, SplashKvNvfp4>::value) {
    using Bytes = SplashKvPageBytes<KVHeads, D, CacheElement>;
    constexpr uint Block = SplashKvFormat<CacheElement>::ScaleBlock;
    constexpr uint RowBlocks = D / Block;
    for (uint chunk = thread_index; chunk < 32 * RowBlocks; chunk += threads) {
      const uint token = chunk / RowBlocks, block = chunk % RowBlocks;
      const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
      uint4 low = 0, high = 0;
      if (scratch.entries[slot] != SplashSparseNoEntry) {
        const uint page_token =
            scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        const auto page = addressing.page(scratch.pages[slot]);
        const auto codes = reinterpret_cast<device const uint2 *>(page.values + ulong(page_token) * Bytes::TokenData);
        splash_nvfp4_expand(codes[block], page.value_scales[ulong(page_token) * Bytes::TokenScale + block], low, high);
      }
      const uint first = block * Block;
#pragma unroll
      for (uint i = 0; i < Block / 4; ++i) {
        scratch.values[(first + 2 * i) * 32 + token] = as_type<bfloat2>(low[i]).x;
        scratch.values[(first + 2 * i + 1) * 32 + token] = as_type<bfloat2>(low[i]).y;
        scratch.values[(first + Block / 2 + 2 * i) * 32 + token] = as_type<bfloat2>(high[i]).x;
        scratch.values[(first + Block / 2 + 2 * i + 1) * 32 + token] = as_type<bfloat2>(high[i]).y;
      }
    }
  } else {
    constexpr uint PerChunk = 16 / sizeof(CacheElement);
    constexpr uint RowChunks = D / PerChunk;
    constexpr uint ValStride = SparseScratch<CacheElement>::kValStride;
    for (uint chunk = thread_index; chunk < 32 * RowChunks; chunk += threads) {
      const uint token = chunk / RowChunks, first = chunk % RowChunks * PerChunk;
      const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
      uint4 data = 0;
      if (scratch.entries[slot] != SplashSparseNoEntry) {
        const uint page_token =
            scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        device const CacheElement *row = addressing.page(scratch.pages[slot]).values + ulong(page_token) * D + first;
        data = *reinterpret_cast<device const uint4 *>(row);
      }
      thread const CacheElement *element = reinterpret_cast<thread const CacheElement *>(&data);
#pragma unroll
      for (uint e = 0; e < PerChunk; ++e)
        scratch.values[(first + e) * ValStride + token] = element[e];
    }
  }
}

// NVFP4 keys are expanded once a step into the stage, token-major
// ([token][dimension], the cache's order), instead of by every simdgroup from
// the cache: the tile's G simdgroups share a step's 32 keys, so each block was
// read and expanded G times (8 on Qwen4's g8 tile). A lane's KeyRun then
// loads the same 16 BF16s from the stage. The stage is the values' (both are
// 32 x 256 BF16s), so the values follow QK through it.
template <uint KVHeads>
inline void sparse_gather_nvfp4_keys(threadgroup SparseScratch<SplashKvNvfp4> &scratch,
                                     const SplashKvAddressing<KVHeads, SPLASH_KV_HEAD_DIMENSION, SplashKvNvfp4> addressing,
                                     uint thread_index, uint threads) {
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  using Bytes = SplashKvPageBytes<KVHeads, D, SplashKvNvfp4>;
  constexpr uint Block = SplashKvFormat<SplashKvNvfp4>::ScaleBlock;
  constexpr uint RowBlocks = D / Block;
  threadgroup uint4 *stage = reinterpret_cast<threadgroup uint4 *>(scratch.values);
  for (uint chunk = thread_index; chunk < 32 * RowBlocks; chunk += threads) {
    const uint token = chunk / RowBlocks, block = chunk % RowBlocks;
    const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
    uint4 low = 0, high = 0;
    if (scratch.entries[slot] != SplashSparseNoEntry) {
      const uint page_token =
          scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
      const auto page = addressing.page(scratch.pages[slot]);
      const auto codes = reinterpret_cast<device const uint2 *>(page.keys + ulong(page_token) * Bytes::TokenData);
      splash_nvfp4_expand(codes[block], page.key_scales[ulong(page_token) * Bytes::TokenScale + block], low, high);
    }
    stage[(token * kSparseKeyStride + block * Block) / 8] = low;
    stage[(token * kSparseKeyStride + block * Block) / 8 + 1] = high;
  }
}

// A thread's value blocks of a step, read from the cache before QK and
// expanded into the stage after it, so their loads overlap QK.
template <uint KVHeads, uint Chunks> struct SparseNvfp4Values {
  uint2 codes[Chunks];
  uint scales[Chunks];
  bool valid[Chunks];
  void load(threadgroup const SparseScratch<SplashKvNvfp4> &scratch,
            const SplashKvAddressing<KVHeads, SPLASH_KV_HEAD_DIMENSION, SplashKvNvfp4> addressing, uint thread_index,
            uint threads) {
    constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
    using Bytes = SplashKvPageBytes<KVHeads, D, SplashKvNvfp4>;
    constexpr uint RowBlocks = D / SplashKvFormat<SplashKvNvfp4>::ScaleBlock;
#pragma unroll
    for (uint c = 0; c < Chunks; ++c) {
      const uint chunk = thread_index + c * threads;
      const uint token = chunk / RowBlocks, block = chunk % RowBlocks;
      const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
      valid[c] = chunk < 32 * RowBlocks && scratch.entries[slot] != SplashSparseNoEntry;
      codes[c] = 0;
      scales[c] = 0;
      if (valid[c]) {
        const uint page_token =
            scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        const auto page = addressing.page(scratch.pages[slot]);
        codes[c] = reinterpret_cast<device const uint2 *>(page.values + ulong(page_token) * Bytes::TokenData)[block];
        scales[c] = page.value_scales[ulong(page_token) * Bytes::TokenScale + block];
      }
    }
  }
  void store(threadgroup SparseScratch<SplashKvNvfp4> &scratch, uint thread_index, uint threads) const {
    constexpr uint Block = SplashKvFormat<SplashKvNvfp4>::ScaleBlock;
    constexpr uint RowBlocks = SPLASH_KV_HEAD_DIMENSION / Block;
#pragma unroll
    for (uint c = 0; c < Chunks; ++c) {
      const uint chunk = thread_index + c * threads;
      if (chunk >= 32 * RowBlocks)
        continue;
      const uint token = chunk / RowBlocks, block = chunk % RowBlocks;
      uint4 low = 0, high = 0;
      if (valid[c])
        splash_nvfp4_expand(codes[c], scales[c], low, high);
      const uint first = block * Block;
#pragma unroll
      for (uint i = 0; i < Block / 4; ++i) {
        scratch.values[(first + 2 * i) * 32 + token] = as_type<bfloat2>(low[i]).x;
        scratch.values[(first + 2 * i + 1) * 32 + token] = as_type<bfloat2>(low[i]).y;
        scratch.values[(first + Block / 2 + 2 * i) * 32 + token] = as_type<bfloat2>(high[i]).x;
        scratch.values[(first + Block / 2 + 2 * i + 1) * 32 + token] = as_type<bfloat2>(high[i]).y;
      }
    }
  }
};

// One tile of eight query rows x G heads over its split's run of its block
// list (`list`, `count` entries), or with a null list over its history's
// blocks, as splash_sparse_attention_tile, a tree's rows (`tree`) each
// masked to its path's rows of its block and, through a list, to those its
// row mask holds (`attended`). Takes 32 x G threads; every thread reaches
// each barrier.
template <uint KVHeads, uint QueryHeadsPerKVHead, typename CacheElement, bool Located = false>
__attribute__((always_inline)) inline void sparse_tile(
    device const bfloat *tile_queries, device const SplashKvPage *page_table, SplashKvLayer kv, uint kv_head,
    uint first_position, uint active_rows, device const uint *list, uint count, device const uint *locations,
    device const SplashKvPage *location_pages, uint splits, uint split, device float *partials,
    device float *statistics, ulong slot, threadgroup SparseScratch<CacheElement> &scratch,
    SplashAttentionTree tree, device const uint *attended, uint sg, uint lane) {
  using Format = SplashKvFormat<CacheElement>;
  using Stored = typename Format::Stored;
  using Staged = typename Format::Staged;
  constexpr bool Quantized = Format::TokenScales;
  constexpr bool Packed = is_same<CacheElement, SplashKvNvfp4>::value;
  constexpr uint G = QueryHeadsPerKVHead;
  constexpr uint M = 8 * G;
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  constexpr uint BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint PageBlocks = SplashKvPageTokens / BlockTokens;
  constexpr uint AllRows = (1u << 8) - 1u;
  using Bytes = SplashKvPageBytes<KVHeads, D, CacheElement>;
  static_assert(D == 256, "fragment maps assume D = 256");
  static_assert(SPLASH_ATTENTION_TILE_ROWS == 8 && SPLASH_ATTENTION_BLOCK_ROW_BITS == 8,
                "one simdgroup per G fused rows of an eight-row tile");
  const uint per_split = splash_sparse_split_entries(count, splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);
  const uint history = splash_sparse_history_blocks(first_position, active_rows);
  const uint thread_index = sg * 32 + lane;
  const Lane l = lane_map(lane);
  const uint fm = l.fm, fn = l.fn;
  // This lane's fused rows are row and row + 1, the columns of its fragments;
  // a tile row past the active ones mirrors the last active row.
  const uint row = sg * 8 + fn;
  const uint2 tile_row(min(row / G, active_rows - 1), min((row + 1) / G, active_rows - 1));
  const uint2 causal_end = first_position + tile_row + 1;
  // Of a tree's block, the row's path, through a list only its rows in
  // blocks the row attends: every other token sees all of it.
  const uint2 anchor = tree.rows ? uint2(tree.anchor) : causal_end;
  uint2 ancestors(0);
  if (tree.rows)
    ancestors = uint2(tree.rows[tile_row.x].ancestors & (attended ? attended[tile_row.x] : ~0u),
                      tree.rows[tile_row.y].ancestors & (attended ? attended[tile_row.y] : ~0u));

  // Reload one 64-dim block of queries (8 uints) per QK block instead of
  // holding all 32 query registers live across the step loop: cuts register
  // pressure (freeing occupancy on Apple7/8) while tile_queries stays L1-hot.
  device const ushort *q0 = reinterpret_cast<device const ushort *>(tile_queries) + row * D;
  device const ushort *q1 = q0 + D;
  float2 output[32];
#pragma unroll
  for (uint d = 0; d < 32; ++d)
    output[d] = float2(0.0f);
  float2 row_max(-INFINITY), row_sum(0.0f);
  const SplashKvAddressing<KVHeads, D, CacheElement> addressing(kv, kv_head);

  for (uint step = begin; step < end; step += kSparseSgfBlocks) {
    if (thread_index < kSparseSgfBlocks) {
      const uint index = step + thread_index;
      uint entry = SplashSparseNoEntry;
      if (index < end)
        entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | AllRows;
      if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history)
        entry = SplashSparseNoEntry;
      const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
      scratch.entries[thread_index] = entry;
      if constexpr (Located) {
        const uint location = entry == SplashSparseNoEntry ? SPLASH_ATTENTION_PAGED : locations[index];
        const bool paged = location == SPLASH_ATTENTION_PAGED;
        scratch.pages[thread_index] = entry == SplashSparseNoEntry ? SplashKvPage(0)
                                      : paged ? page_table[block / PageBlocks]
                                              : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
        scratch.places[thread_index] = (paged ? block : location) % PageBlocks;
      } else {
        scratch.pages[thread_index] = entry == SplashSparseNoEntry ? SplashKvPage(0) : page_table[block / PageBlocks];
        scratch.places[thread_index] = block % PageBlocks;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint ValueChunks = (32 * (D / 16) + 32 * G - 1) / (32 * G);
    SparseNvfp4Values<KVHeads, ValueChunks> nvfp4_values;
    if constexpr (Packed) {
      sparse_gather_nvfp4_keys<KVHeads>(scratch, addressing, thread_index, 32 * G);
      nvfp4_values.load(scratch, addressing, thread_index, 32 * G);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      sparse_gather_values<KVHeads, CacheElement>(scratch, addressing, thread_index, 32 * G);
    }

    // This lane's four score tokens page_token(fm, s): which rows attend
    // each, its key rows, and for INT8 its scales.
    bool2 allowed[4];
    device const Stored *key_rows[4];
    float key_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float value_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      const uint token = page_token(fm, s), slot_index = token / BlockTokens;
      const uint entry = scratch.entries[slot_index];
      const bool valid = entry != SplashSparseNoEntry;
      const uint position = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + token % BlockTokens;
      allowed[s] = bool2(valid && ((entry >> tile_row.x) & 1u) && position < causal_end.x &&
                             (position < anchor.x || ((ancestors.x >> min(position - anchor.x, 31u)) & 1u)),
                         valid && ((entry >> tile_row.y) & 1u) && position < causal_end.y &&
                             (position < anchor.y || ((ancestors.y >> min(position - anchor.y, 31u)) & 1u)));
      key_rows[s] = nullptr;
      if (valid) {
        const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.pages[slot_index]);
        const uint page_token_index = scratch.places[slot_index] * BlockTokens + token % BlockTokens;
        key_rows[s] = tensors.keys + ulong(page_token_index) * (Bytes::TokenData / sizeof(Stored));
        if constexpr (Quantized) {
          key_scale[s] = tensors.key_scales[page_token_index];
          value_scale[s] = tensors.value_scales[page_token_index];
        }
      }
    }

    float2 scores[4];
#pragma unroll
    for (uint s = 0; s < 4; ++s)
      scores[s] = float2(0.0f);
#pragma unroll
    for (uint b = 0; b < 4; ++b) {
      uint qb[8];
#pragma unroll
      for (uint t = 0; t < 8; ++t) {
        const uint d = 64 * b + block_dimension(fm, t);
        qb[t] = uint(q0[d]) | (uint(q1[d]) << 16);
      }
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        KeyRun<Staged> run{};
        const uint first = 64 * b + 8 * fn;
        if constexpr (Packed) {
          // The stage holds zeros for a slot past the list's end, as the run
          // does when it reads no key.
          const uint block = first / Format::ScaleBlock;
          threadgroup const uint4 *stage = reinterpret_cast<threadgroup const uint4 *>(scratch.values) +
                                           (page_token(fm, s) * kSparseKeyStride + block * Format::ScaleBlock) / 8;
          run.low = stage[0];
          run.high = stage[1];
        } else if (key_rows[s]) {
          run.load(key_rows[s] + first);
        }
#pragma unroll
        for (uint t = 0; t < 8; ++t)
          mma(scores[s], run.step(t), bfloat_pair(qb[t]));
      }
    }

    float2 local_max(-INFINITY);
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      float2 score = scores[s];
      if constexpr (Quantized)
        score *= key_scale[s];
      score *= 0.0625f;
      scores[s] = float2(allowed[s].x ? score.x : -INFINITY, allowed[s].y ? score.y : -INFINITY);
      local_max = max(local_max, scores[s]);
    }
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
    local_max = max(local_max, simd_shuffle_xor(local_max, 4));
    local_max = max(local_max, simd_shuffle_xor(local_max, 16));
    const float2 next_max = max(row_max, local_max);
    float2 probability[4];
    float2 local_sum(0.0f);
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      probability[s] = float2(allowed[s].x ? fast::exp(scores[s].x - next_max.x) : 0.0f,
                              allowed[s].y ? fast::exp(scores[s].y - next_max.y) : 0.0f);
      local_sum += probability[s];
    }
    local_sum += simd_shuffle_xor(local_sum, 2);
    local_sum += simd_shuffle_xor(local_sum, 4);
    local_sum += simd_shuffle_xor(local_sum, 16);
    const float2 scale(next_max.x == -INFINITY || next_max.x == row_max.x ? 1.0f : fast::exp(row_max.x - next_max.x),
                       next_max.y == -INFINITY || next_max.y == row_max.y ? 1.0f : fast::exp(row_max.y - next_max.y));
    row_sum = row_sum * scale + local_sum;
    row_max = next_max;
    if (simd_any(scale.x != 1.0f || scale.y != 1.0f)) {
#pragma unroll
      for (uint d = 0; d < 32; ++d)
        output[d] *= scale;
    }
    float2 weights[4];
#pragma unroll
    for (uint s = 0; s < 4; ++s)
      weights[s] = float2(allowed[s].x ? float(bfloat(probability[s].x * value_scale[s])) : 0.0f,
                          allowed[s].y ? float(bfloat(probability[s].y * value_scale[s])) : 0.0f);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (Packed) {
      // Every lane's QK reads of the keys end at the barrier above.
      nvfp4_values.store(scratch, thread_index, 32 * G);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr uint ValStride = SparseScratch<CacheElement>::kValStride;
    threadgroup const Staged *value_row = scratch.values + fm * ValStride + 4 * fn;
#pragma unroll
    for (uint d = 0; d < 32; ++d) {
      ValueRun<Staged> run;
      run.load(value_row + d * 8 * ValStride);
      mma(output[d], run.step(0), weights[0]);
      mma(output[d], run.step(1), weights[1]);
      mma(output[d], run.step(2), weights[2]);
      mma(output[d], run.step(3), weights[3]);
    }
    // PV's reads of the stage and every lane's reads of the entries end
    // before the next step replaces them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float *target = partials + slot * M * D;
#pragma unroll
  for (uint d = 0; d < 32; ++d) {
    target[row * D + 8 * d + fm] = output[d].x;
    target[(row + 1) * D + 8 * d + fm] = output[d].y;
  }
  if (fm == 0) {
    device float *stat = statistics + (slot * M + row) * 2;
    stat[0] = row_max.x;
    stat[1] = row_sum.x;
    stat[2] = row_max.y;
    stat[3] = row_sum.y;
  }
}
} // namespace q8sgf
