#pragma once

#include "metal/kernels/common/paged_attention_sgf.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// Apple7/8 (M1/M2) register-matrix sparse attention (the Register tile of
// sparse_attention_tile.h): the MPP tile's lists, partition, masks, partials
// and statistics, on q8sgf's fragments. Each of the tile's G simdgroups owns
// eight fused rows and keeps their scores, softmax and O^T in registers, as
// q8sgf::tile does over a page. A step takes kSparseSgfBlocks list entries,
// 32 tokens: the entries' pages and places, and the step's values as
// [dimension][token] (the dense page's value layout, which PV reads as
// q8sgf::tile does), go through threadgroup memory, and so do INT8's keys and
// scales and NVFP4's keys expanded to half, once a step
// (SparseScratch); BF16's lanes read their keys from the cache. Tokens of a
// slot past the list's end, of a block a row does not attend, past a row's
// causal end or, in a tree, off the row's path never contribute.
namespace q8sgf {

constant constexpr uint kSparseHeadDimension = 256;
constant constexpr uint kSparseSgfBlocks = 32 / SPLASH_ATTENTION_BLOCK_TOKENS;
static_assert(SplashSparsePartitionBlocks % kSparseSgfBlocks == 0,
              "a partition unit is whole register steps");
static_assert(SplashKvPageTokens % SPLASH_ATTENTION_BLOCK_TOKENS == 0, "a page holds whole blocks");

// NVFP4 keys are staged token-major with this many halves a token: 8 past the
// 256 dimensions, so the expansion's stores (16 threads a token) spread over
// 8 bank groups rather than 4; QK's loads take 4 either way. On an M1 Pro, a
// 32K prefill takes 93.6 s, against 96.5 s unpadded.
constant constexpr uint kSparseKeyStride = kSparseHeadDimension + 8;

// A step's threadgroup memory. `values` holds the step's 32 tokens' values as
// [dimension][token] (sparse_value_index), then a format's own regions:
// - INT8: the step's keys in QK's order (kInt8Keys, sparse_gather_int8), then
//   their 32 key and 32 value scales as floats (kInt8Scales).
// - NVFP4: the stage is first the keys' (32 tokens of kSparseKeyStride halves,
//   which overrun the values' 32 x 256 by kNvfp4KeyPad), then the values', so
//   the values follow QK through it; past it, the value blocks' raw codes
//   (32 x 16 uint2) then scale bytes, parked from before QK to after it
//   (kNvfp4ValueCodes, sparse_gather_nvfp4).
// BF16 and INT8 `pages` hold the address of each slot's first key in the
// tile's KV head slab, decoded from its page once a step, 0 past the list's
// end, and its values sit values_offset bytes past it. INT8's `places` hold
// the address of the slot's key scales, and BF16's nothing.
template <typename CacheElement> struct SparseScratch {
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  static constexpr constant uint kStage = kSparseHeadDimension * 32;
  static constexpr constant uint kInt8Keys = kStage;
  static constexpr constant uint kInt8Scales = kInt8Keys + 32 * kSparseHeadDimension;
  static constexpr constant uint kInt8End = kInt8Scales + 2 * 32 * sizeof(float);
  static constexpr constant uint kNvfp4KeyPad = 32 * (kSparseKeyStride - kSparseHeadDimension);
  static constexpr constant uint kNvfp4ValueCodes = kStage + kNvfp4KeyPad;
  static constexpr constant uint kNvfp4Blocks = 32 * kSparseHeadDimension / 16;
  static constexpr constant uint kNvfp4End =
      kNvfp4ValueCodes + (kNvfp4Blocks * sizeof(uint2) + kNvfp4Blocks) / sizeof(Staged);
  uint entries[kSparseSgfBlocks];
  SplashKvPage pages[kSparseSgfBlocks];
  conditional_t<is_same<CacheElement, int8_t>::value, ulong, uint> places[kSparseSgfBlocks];
  alignas(16) Staged values[is_same<CacheElement, SplashKvNvfp4>::value ? kNvfp4End
                            : is_same<CacheElement, int8_t>::value     ? kInt8End
                                                                       : kStage];
};
static_assert(SparseScratch<int8_t>::kInt8Keys % 16 == 0 && SparseScratch<int8_t>::kInt8Scales % 16 == 0,
              "INT8 keys take uint4 stores and loads, and scales float4 ones");
static_assert((SparseScratch<SplashKvNvfp4>::kNvfp4ValueCodes * sizeof(bfloat)) % sizeof(uint2) == 0,
              "parked NVFP4 codes are uint2");
static_assert(kSparseKeyStride % 8 == 0, "NVFP4 key rows take uint4 stores and loads");

// Where dimension `dimension` of token `token` sits in the value stage. INT8's
// PV takes dimensions x and x + 8 (x with bit 3 clear) together, so their
// runs sit side by side, in two planes of 4096 bytes, a run's steps 0, 1 and
// 2, 3 (sparse_gather_int8): each 8-byte group holds x's 4 bytes then x + 8's,
// so that one uint2 load feeds two steps of both and a lane holds one load's
// registers at a time (at G12, 192 threads, a second run live in PV costs
// more than its load saves). The group's index is XORed with
// (dimension / 16) % 8 against threadgroup bank conflicts between the
// gather's stores and PV's loads. BF16 and NVFP4 rows are 32 elements.
template <typename Staged> inline uint sparse_value_index(uint dimension, uint token) {
  if constexpr (is_same<Staged, int8_t>::value) {
    const uint pair_row = 8 * (dimension >> 4) + (dimension & 7);
    return 4096 * ((token >> 2) & 1) + 8 * ((4 * pair_row + (token >> 3)) ^ ((dimension >> 4) & 7)) +
           4 * ((dimension >> 3) & 1) + (token & 3);
  }
  return dimension * 32 + token;
}

// Copies the step's BF16 values, token-major in the cache, into the stage as
// [dimension][token]; tokens of a slot past the list's end are zero.
template <uint KVHeads, uint Threads>
inline void sparse_gather_bf16(threadgroup SparseScratch<bfloat> &scratch,
                               const SplashKvAddressing<KVHeads, kSparseHeadDimension, bfloat> addressing,
                               uint thread_index) {
  constexpr uint D = kSparseHeadDimension;
  constexpr uint PerChunk = 16 / sizeof(bfloat);
  constexpr uint RowChunks = D / PerChunk;
  // A thread takes one chunk of dimensions of tokens 2k and 2k + 1, which
  // sit side by side in the value stage, and stores each dimension's two
  // values at once. Every pair's loads first, then the stores, so that a
  // thread waits for its device loads once.
  static_assert(SPLASH_ATTENTION_BLOCK_TOKENS % 2 == 0, "a slot holds whole token pairs");
  constexpr uint Pairs = 16 * RowChunks;
  constexpr uint Items = (Pairs + Threads - 1) / Threads;
  uint4 data[Items][2];
#pragma unroll
  for (uint i = 0; i < Items; ++i) {
    const uint pair = thread_index + i * Threads;
    const uint token = 2 * (pair / RowChunks), first = pair % RowChunks * PerChunk;
    data[i][0] = 0;
    data[i][1] = 0;
    // thread_index < Threads, so when Threads divides the pairs the range
    // test folds away. The row is 0 past the list's end: no read of the entry.
    const ulong slot_row =
        Pairs % Threads == 0 || pair < Pairs ? scratch.pages[token / SPLASH_ATTENTION_BLOCK_TOKENS] : 0;
    if (slot_row) {
      device const bfloat *rows =
          reinterpret_cast<device const bfloat *>(reinterpret_cast<device const uchar *>(slot_row) +
                                                  addressing.values_offset) +
          token % SPLASH_ATTENTION_BLOCK_TOKENS * D + first;
#pragma unroll
      for (uint h = 0; h < 2; ++h)
        data[i][h] = *reinterpret_cast<device const uint4 *>(rows + h * D);
    }
  }
#pragma unroll
  for (uint i = 0; i < Items; ++i) {
    const uint pair = thread_index + i * Threads;
    if (Pairs % Threads != 0 && pair >= Pairs)
      continue;
    const uint token = 2 * (pair / RowChunks), first = pair % RowChunks * PerChunk;
    thread const bfloat *even = reinterpret_cast<thread const bfloat *>(&data[i][0]);
    thread const bfloat *odd = reinterpret_cast<thread const bfloat *>(&data[i][1]);
#pragma unroll
    for (uint e = 0; e < PerChunk; ++e)
      *reinterpret_cast<threadgroup vec<bfloat, 2> *>(
          scratch.values + sparse_value_index<bfloat>(first + e, token)) = vec<bfloat, 2>(even[e], odd[e]);
  }
}

// INT8's blocks (splash_kv_block_element) hold 32 dimensions of a slot's four
// tokens in 128 bytes, uint4 `m` of them dimensions m, m + 8, m + 16 and
// m + 24, a word each of four tokens. QK and PV order their operands by them:
// score row k is slot k, and step s its token s (sparse_int8_token).
inline uint sparse_int8_token(uint k, uint s) { return SPLASH_ATTENTION_BLOCK_TOKENS * k + s; }

// Offset inside a 64-dimension block of k row k at QK step t: a lane's (its k
// rows 2q and 2q + 1) are uint4s 4q .. 4q + 3 of the block's eight, and steps
// 2i and 2i + 1 take adjacent dimensions, for one query load.
inline uint sparse_int8_dimension(uint k, uint t) {
  return 32 * (k >> 2) + 8 * (2 * ((t >> 1) & 1) + (k & 1)) + 4 * ((k >> 1) & 1) + 2 * (t >> 2) + (t & 1);
}

// The uint4 of the key stage that QK's lanes of slot `slot` and k rows 2q and
// 2q + 1 read of 64-dimension block `b`, for tokens 2h and 2h + 1 at the four
// steps from 4 * half on: a load's 32 lanes read 32 uint4s in a row. Its word
// 2u + v is step 2v + u's, tokens 2h and 2h + 1 of its two dimensions
// (sparse_int8_halves).
inline uint sparse_int8_key(uint b, uint h, uint half_run, uint slot, uint q) {
  return ((b * 2 + h) * 2 + half_run) * 32 + slot * 4 + q;
}

// Bytes 0, 1 (high: 2, 3) of a, then those of b: int8_pair takes byte 0 of
// each, and of the word shifted by 8 byte 1.
template <typename T> inline T sparse_int8_halves(T a, T b, bool high) {
  return high ? (a >> 16) | (b & 0xFFFF0000u) : (a & 0xFFFFu) | (b << 16);
}

// Copies the step's INT8 keys and values into QK's and PV's stages, and its
// scales; a slot past the list's end has zeros, and scales of 1. A thread
// takes two adjacent uint4s of a slot's keys, which make one of each token
// pair's, and one of the values of two slots, which make PV's runs of the two.
// Every item's loads first, then the stores, so that a thread waits for its
// device loads once.
template <uint KVHeads, uint Threads>
inline void sparse_gather_int8(threadgroup SparseScratch<int8_t> &scratch,
                               const SplashKvAddressing<KVHeads, kSparseHeadDimension, int8_t> addressing,
                               uint thread_index) {
  static_assert(SPLASH_ATTENTION_BLOCK_TOKENS == 4 && kSparseHeadDimension == 256, "a block is 64 uint4s");
  constexpr uint Items = 256, Own = (Items + Threads - 1) / Threads;
  uint4 key[Own][2], value[Own][2];
#pragma unroll
  for (uint i = 0; i < Own; ++i) {
    const uint item = thread_index + i * Threads;
    // thread_index < Threads, so when Threads divides the items the test folds away.
    const bool own = Items % Threads == 0 || item < Items;
    const ulong keys = own ? scratch.pages[item / 32] : 0;
#pragma unroll
    for (uint h = 0; h < 2; ++h) {
      const ulong values = own ? scratch.pages[item / 64 * 2 + h] : 0;
      key[i][h] = keys ? reinterpret_cast<device const uint4 *>(keys)[item % 32 * 2 + h] : uint4(0);
      value[i][h] =
          values ? reinterpret_cast<device const uint4 *>(values + addressing.values_offset)[item % 64] : uint4(0);
    }
  }
  // The slots' scales, after the loads above so that they complete under the
  // same wait, by threads without an item where there are any.
  constexpr uint First = Threads * Own - Items >= kSparseSgfBlocks ? Threads - kSparseSgfBlocks : 0;
  if (const uint slot = thread_index - First; slot < kSparseSgfBlocks) {
    threadgroup float4 *scales =
        reinterpret_cast<threadgroup float4 *>(scratch.values + SparseScratch<int8_t>::kInt8Scales);
    const ulong key_scales = scratch.places[slot];
    scales[slot] = key_scales ? *reinterpret_cast<device const float4 *>(key_scales) : float4(1.0f);
    scales[kSparseSgfBlocks + slot] =
        key_scales ? *reinterpret_cast<device const float4 *>(key_scales + addressing.value_scales_offset -
                                                              addressing.key_scales_offset)
                   : float4(1.0f);
  }
  threadgroup uint4 *key_stage =
      reinterpret_cast<threadgroup uint4 *>(scratch.values + SparseScratch<int8_t>::kInt8Keys);
#pragma unroll
  for (uint i = 0; i < Own; ++i) {
    const uint item = thread_index + i * Threads;
    if (Items % Threads != 0 && item >= Items)
      continue;
    const uint slot = item / 32, part = item % 32;
    const uint4 near = key[i][0], far = key[i][1];
    const uint4 a(near.x, near.z, far.x, far.z), b(near.y, near.w, far.y, far.w);
#pragma unroll
    for (uint h = 0; h < 2; ++h)
      key_stage[sparse_int8_key(part >> 3, h, part & 1, slot, (part >> 1) & 3)] = sparse_int8_halves(a, b, h);
    const uint dimension = item % 64 / 8 * 32 + item % 8, token = item / 64 * 8;
#pragma unroll
    for (uint h = 0; h < 2; ++h) {
      const uint4 run = sparse_int8_halves(value[i][0], value[i][1], h);
      *reinterpret_cast<threadgroup uint2 *>(
          scratch.values + sparse_value_index<int8_t>(dimension, token + 4 * h)) = run.xy;
      *reinterpret_cast<threadgroup uint2 *>(
          scratch.values + sparse_value_index<int8_t>(dimension + 16, token + 4 * h)) = run.zw;
    }
  }
}

// splash_nvfp4_expand's values as exact half: a code's E2M1 magnitude (at
// most 2 significant bits) times its E4M3 scale (at most 4) has at most 6
// significant bits and lies in 2^-10..2688, so it is exact in half as in
// BF16, and PV and QK multiply half by float as INT8's do. The 2^14 of the
// magnitude's place in half folds into the scale. A NaN block's values are
// half NaNs. Codes j and j + 4 of code word i (nibbles at bits 4j and
// 4j + 16) become word 4i + j, one half2 straight from the code word, sign
// included (the positive scale keeps it, and -0 stays 0x8000): dimensions
// 8i + j and 8i + j + 4 of the block. In StepOrder (keys), the code word's
// bytes 1 and 2 are swapped first, so that word 4i + j holds dimensions
// (0, 2), (1, 3), (4, 6), (5, 7) of its eight: block_dimension's pairs for
// QK steps 0..3, which QK feeds to the half x float MMA as they are
// (SparseNvfp4KeyRun).
template <bool StepOrder>
__attribute__((always_inline)) inline void sparse_nvfp4_expand(uint2 codes, uint scale_byte, thread uint4 &low,
                                                               thread uint4 &high) {
  const float scale = splash_nvfp4_scaled_of(scale_byte);
  const uint nan = scale_byte == SplashNvfp4NanScale ? 0x7E007E00u : 0u;
  uint words[8];
#pragma unroll
  for (uint i = 0; i < 2; ++i) {
    uint w = codes[i];
    if constexpr (StepOrder)
      w = (w & 0xFF0000FFu) | ((w & 0x0000FF00u) << 8) | ((w >> 8) & 0x0000FF00u);
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      // Magnitudes to half bits 9-11 and 25-27, signs to 15 and 31.
      const uint magnitudes = (j < 3 ? w << (9 - 4 * j) : w >> 3) & 0x0E000E00u;
      const uint signs = (w << (12 - 4 * j)) & 0x80008000u;
      words[4 * i + j] = as_type<uint>(half2(float2(as_type<half2>(magnitudes | signs)) * scale)) | nan;
    }
  }
  low = uint4(words[0], words[1], words[2], words[3]);
  high = uint4(words[4], words[5], words[6], words[7]);
}

// A lane's eight NVFP4 value elements of one dimension from the stage, as
// ValueRun<bfloat>'s but half and in step order (sparse_store_nvfp4_values).
struct SparseNvfp4ValueRun {
  uint4 words;
  void load(threadgroup const bfloat *values) { words = *reinterpret_cast<threadgroup const uint4 *>(values); }
  half2 step(uint s) const { return as_type<half2>(words[s]); }
};

// A lane's sixteen NVFP4 key elements of one 64-dimension block from the
// stage, as KeyRun<bfloat>'s but half and in step order.
struct SparseNvfp4KeyRun {
  uint4 low, high;
  half2 step(uint t) const { return as_type<half2>((t < 4 ? low : high)[t & 3]); }
};

// NVFP4 keys are expanded once a step into the stage, token-major
// ([token][dimension], the cache's order), instead of by every simdgroup from
// the cache: the tile's G simdgroups share a step's 32 keys, so each block was
// read and expanded G times (8 on Qwen4's g8 tile). A lane's
// SparseNvfp4KeyRun then loads its 16 keys from the stage, as half in step
// order (sparse_nvfp4_expand<true>). The stage is the values' (both are
// 32 x 256 2-byte values), so the values follow QK through it.
// A thread loads all its blocks' codes and scales, the keys' and the
// values', before it expands and stores any, so that it waits for its device
// loads once. The values' raw codes and scales are parked in the scratch
// (SparseScratch::kNvfp4ValueCodes) for sparse_store_nvfp4_values after QK,
// rather than held in registers across QK.
template <uint KVHeads, uint Threads>
inline void sparse_gather_nvfp4(threadgroup SparseScratch<SplashKvNvfp4> &scratch,
                                const SplashKvAddressing<KVHeads, kSparseHeadDimension, SplashKvNvfp4> addressing,
                                uint thread_index) {
  constexpr uint D = kSparseHeadDimension;
  using Bytes = SplashKvPageBytes<KVHeads, D, SplashKvNvfp4>;
  constexpr uint Block = SplashKvFormat<SplashKvNvfp4>::ScaleBlock;
  constexpr uint RowBlocks = D / Block;
  static_assert(Block == 16, "a block's codes are one uint2");
  constexpr uint Chunks = (32 * RowBlocks + Threads - 1) / Threads;
  // Where a simdgroup's chunks are whole slots' (G8: 128 threads of four
  // chunks, two slots a simdgroup), a thread takes two chunks of each of its
  // slots, so that it tests one entry and decodes one page for the two. On an
  // M1 Pro, 11% less time in prefill and 10% in verify than a page a chunk.
  constexpr uint SlotChunks = SPLASH_ATTENTION_BLOCK_TOKENS * RowBlocks / 32;
  constexpr bool WholeSlots = Threads * Chunks == 32 * RowBlocks && Chunks % SlotChunks == 0;
  uint2 codes[Chunks], value_codes[Chunks];
  uint scales[Chunks], value_scales[Chunks];
  if constexpr (WholeSlots) {
#pragma unroll
    for (uint c = 0; c < Chunks; ++c) {
      codes[c] = 0;
      scales[c] = 0;
      value_codes[c] = 0;
      value_scales[c] = 0;
    }
#pragma unroll
    for (uint first = 0; first < Chunks; first += SlotChunks) {
      const uint slot = (thread_index / 32 * Chunks + first) / SlotChunks;
      if (scratch.entries[slot] == SplashSparseNoEntry)
        continue;
      const uint slot_token = scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS;
      const auto page = addressing.page(scratch.pages[slot]);
#pragma unroll
      for (uint h = 0; h < SlotChunks; ++h) {
        const uint c = first + h, chunk = thread_index % 32 + 32 * h;
        const uint page_token = slot_token + chunk / RowBlocks, block = chunk % RowBlocks;
        codes[c] = reinterpret_cast<device const uint2 *>(page.keys + ulong(page_token) * Bytes::TokenData)[block];
        scales[c] = page.key_scales[ulong(page_token) * Bytes::TokenScale + block];
        value_codes[c] =
            reinterpret_cast<device const uint2 *>(page.values + ulong(page_token) * Bytes::TokenData)[block];
        value_scales[c] = page.value_scales[ulong(page_token) * Bytes::TokenScale + block];
      }
    }
  } else {
    bool valid[Chunks];
#pragma unroll
    for (uint c = 0; c < Chunks; ++c) {
      const uint chunk = thread_index + c * Threads;
      const uint token = chunk / RowBlocks, block = chunk % RowBlocks;
      const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
      // thread_index < Threads, so when Threads divides the chunks every
      // chunk is in range and the test folds away (as in the other gathers'
      // loops).
      valid[c] = ((32 * RowBlocks) % Threads == 0 || chunk < 32 * RowBlocks) &&
                 scratch.entries[slot] != SplashSparseNoEntry;
      codes[c] = 0;
      scales[c] = 0;
      value_codes[c] = 0;
      value_scales[c] = 0;
      if (valid[c]) {
        const uint page_token =
            scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        const auto page = addressing.page(scratch.pages[slot]);
        codes[c] = reinterpret_cast<device const uint2 *>(page.keys + ulong(page_token) * Bytes::TokenData)[block];
        scales[c] = page.key_scales[ulong(page_token) * Bytes::TokenScale + block];
        value_codes[c] =
            reinterpret_cast<device const uint2 *>(page.values + ulong(page_token) * Bytes::TokenData)[block];
        value_scales[c] = page.value_scales[ulong(page_token) * Bytes::TokenScale + block];
      }
    }
  }
  threadgroup uint4 *stage = reinterpret_cast<threadgroup uint4 *>(scratch.values);
  threadgroup uint2 *parked_codes =
      reinterpret_cast<threadgroup uint2 *>(scratch.values + SparseScratch<SplashKvNvfp4>::kNvfp4ValueCodes);
  threadgroup uchar *parked_scales = reinterpret_cast<threadgroup uchar *>(parked_codes + 32 * RowBlocks);
#pragma unroll
  for (uint c = 0; c < Chunks; ++c) {
    const uint chunk =
        WholeSlots ? thread_index / 32 * 32 * Chunks + thread_index % 32 + 32 * c : thread_index + c * Threads;
    if ((32 * RowBlocks) % Threads != 0 && chunk >= 32 * RowBlocks)
      continue;
    const uint token = chunk / RowBlocks, block = chunk % RowBlocks;
    // A slot past the list's end has zero codes and scale bytes, which
    // expand to zeros.
    uint4 low, high;
    sparse_nvfp4_expand<true>(codes[c], scales[c], low, high);
    stage[(token * kSparseKeyStride + block * Block) / 8] = low;
    stage[(token * kSparseKeyStride + block * Block) / 8 + 1] = high;
    parked_codes[chunk] = value_codes[c];
    parked_scales[chunk] = uchar(value_scales[c]);
  }
}

// Expands the value blocks that sparse_gather_nvfp4 parked into the stage, after
// QK, as half. A dimension's tokens are stored with bits 0 and 1 of the
// token swapped, so each 4 B word holds the pair one PV step takes: tokens
// (0, 2), (1, 3), (4, 6), (5, 7) of each eight, and SparseNvfp4ValueRun
// needs no unpacking. A thread takes one block of a pair of stage positions
// 2k, 2k + 1, which share each word: it expands both tokens' blocks and
// stores the block's 16 words, 16 word stores for two blocks rather than
// 32 2-byte ones, with no exchange between lanes.
template <uint Threads>
inline void sparse_store_nvfp4_values(threadgroup SparseScratch<SplashKvNvfp4> &scratch, uint thread_index) {
  constexpr uint Block = SplashKvFormat<SplashKvNvfp4>::ScaleBlock;
  constexpr uint RowBlocks = kSparseHeadDimension / Block;
  static_assert(Block == 16, "a block's codes are one uint2");
  constexpr uint Pairs = 16 * RowBlocks;
  constexpr uint Chunks = (Pairs + Threads - 1) / Threads;
  static_assert(SPLASH_ATTENTION_BLOCK_TOKENS % 4 == 0, "a slot holds whole groups of four tokens");
  threadgroup uint *words = reinterpret_cast<threadgroup uint *>(scratch.values);
  threadgroup const uint2 *parked_codes =
      reinterpret_cast<threadgroup const uint2 *>(scratch.values + SparseScratch<SplashKvNvfp4>::kNvfp4ValueCodes);
  threadgroup const uchar *parked_scales = reinterpret_cast<threadgroup const uchar *>(parked_codes + 32 * RowBlocks);
#pragma unroll
  for (uint c = 0; c < Chunks; ++c) {
    const uint pair = thread_index + c * Threads;
    if (Pairs % Threads != 0 && pair >= Pairs)
      continue;
    const uint position = 2 * (pair / RowBlocks), block = pair % RowBlocks;
    // Stage position p holds token p with bits 0 and 1 swapped: positions
    // 2k, 2k + 1 hold tokens `token` and token + 2, of one slot.
    const uint token = (position & ~3u) | ((position >> 1) & 1u);
    const uint source = token * RowBlocks + block;
    // sparse_gather_nvfp4 parked zeros for a slot past the list's end, which
    // expand to zeros.
    uint4 low, high, other_low, other_high;
    sparse_nvfp4_expand<false>(parked_codes[source], parked_scales[source], low, high);
    sparse_nvfp4_expand<false>(parked_codes[source + 2 * RowBlocks], parked_scales[source + 2 * RowBlocks], other_low,
                               other_high);
    // Word (dimension * 32 + position) / 2 holds the dimension's positions
    // 2k, 2k + 1; expansion word 4i + j holds dimensions 8i + j, 8i + j + 4.
    threadgroup uint *row = words + block * Block * 16 + position / 2;
#pragma unroll
    for (uint k = 0; k < Block / 2; ++k) {
      const uint mine = k < 4 ? low[k] : high[k - 4], theirs = k < 4 ? other_low[k] : other_high[k - 4];
      const uint dimension = 8 * (k / 4) + k % 4;
      row[dimension * 16] = (mine & 0xFFFFu) | (theirs << 16);
      row[(dimension + 4) * 16] = (mine >> 16) | (theirs & 0xFFFF0000u);
    }
  }
}

// One part of a tile, Rows query rows x G heads from row first_row of the
// tile on, over its split's run of its part's block list (`list`, `count`
// entries), or with a null list over its history's blocks, as
// splash_sparse_attention_tile, a tree's rows (`tree`) each masked to its
// path's rows of its block and, through a list, to those its row mask holds
// (`attended`), into its rows of the tile's partial slot. Takes 4 x Rows x G
// threads; every thread reaches each barrier.
template <uint KVHeads, uint QueryHeadsPerKVHead, typename CacheElement, bool Located = false,
          uint Rows = SPLASH_ATTENTION_TILE_ROWS>
__attribute__((always_inline)) inline void sparse_tile(
    device const bfloat *tile_queries, device const SplashKvPage *page_table, SplashKvLayer kv, uint kv_head,
    uint first_position, uint first_row, uint active_rows, device const uint *list, uint count, device const uint *locations,
    device const SplashKvPage *location_pages, uint splits, uint split, device float *partials,
    device float *statistics, ulong slot, threadgroup SparseScratch<CacheElement> &scratch,
    SplashAttentionTree tree, device const uint *attended, uint sg, uint lane) {
  using Format = SplashKvFormat<CacheElement>;
  using Stored = typename Format::Stored;
  using Staged = typename Format::Staged;
  constexpr bool Quantized = Format::TokenScales;
  constexpr bool Packed = is_same<CacheElement, SplashKvNvfp4>::value;
  // INT8 keys go through the stage with the values (sparse_gather_int8), as
  // NVFP4's do: the G simdgroups read the same keys, so each lane loading its
  // own from the cache read every key G times, with a device latency in each
  // of QK's four blocks. BF16 still reads the cache: its keys would need
  // 16 KiB more.
  constexpr bool StagedKeys = is_same<CacheElement, int8_t>::value;
  constexpr uint G = QueryHeadsPerKVHead;
  constexpr uint Threads = 4 * Rows * G;
  static_assert((Rows * G) % 8 == 0, "a part is whole simdgroups of eight fused rows");
  // `pages` hold each slot's first key's address (SparseScratch).
  constexpr bool SlotRows = !Packed;
  constexpr uint M = 8 * G;
  constexpr uint D = kSparseHeadDimension;
  constexpr uint BlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  constexpr uint PageBlocks = SplashKvPageTokens / BlockTokens;
  constexpr uint AllRows = (1u << 8) - 1u;
  using Bytes = SplashKvPageBytes<KVHeads, D, CacheElement>;
  static_assert(D == 256, "fragment maps assume D = 256");
  static_assert(SPLASH_ATTENTION_TILE_ROWS == 8 && SPLASH_ATTENTION_BLOCK_ROW_BITS == 8 &&
                    SPLASH_ATTENTION_TILE_ROWS % Rows == 0,
                "simdgroups of eight fused rows of a part of an eight-row tile");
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
      if constexpr (SlotRows) {
        scratch.pages[thread_index] = SplashKvPage(0);
        scratch.places[thread_index] = 0;
        if (entry != SplashSparseNoEntry) {
          SplashKvPage page;
          uint place;
          if constexpr (Located) {
            const uint location = locations[index];
            const bool paged = location == SPLASH_ATTENTION_PAGED;
            page = paged ? page_table[block / PageBlocks]
                         : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
            place = (paged ? block : location) % PageBlocks;
          } else {
            page = page_table[block / PageBlocks];
            place = block % PageBlocks;
          }
          const SplashKvPageTensors<CacheElement> tensors = addressing.page(page);
          scratch.pages[thread_index] = reinterpret_cast<ulong>(tensors.keys + place * BlockTokens * D);
          if constexpr (StagedKeys)
            scratch.places[thread_index] = reinterpret_cast<ulong>(tensors.key_scales + place * BlockTokens);
        }
      } else if constexpr (Located) {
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
    if constexpr (Packed) {
      sparse_gather_nvfp4<KVHeads, Threads>(scratch, addressing, thread_index);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if constexpr (StagedKeys) {
      sparse_gather_int8<KVHeads, Threads>(scratch, addressing, thread_index);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      sparse_gather_bf16<KVHeads, Threads>(scratch, addressing, thread_index);
    }

    // This lane's four score tokens score_token(s): which rows attend
    // each, its key rows, and for INT8 its scales. BF16 finds which rows
    // attend after QK instead, so that the work does not delay its key loads
    // from the cache. INT8 finds them before QK at G8 (2.5..4.8% faster on an
    // M1 Pro) and after it at G12, as its scales, so that they are not live
    // across it: prefill 2.8% and verify 2.0% faster so.
    const auto score_token = [&](uint s) { return StagedKeys ? sparse_int8_token(fm, s) : page_token(fm, s); };
    bool2 allowed[4];
    device const Stored *key_rows[4];
    float key_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float value_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      const uint token = score_token(s), slot_index = token / BlockTokens;
      const uint entry = scratch.entries[slot_index];
      const bool valid = entry != SplashSparseNoEntry;
      const uint position = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + token % BlockTokens;
      if constexpr (Packed || (StagedKeys && G <= 8))
        allowed[s] = bool2(valid && ((entry >> tile_row.x) & 1u) && position < causal_end.x &&
                               (position < anchor.x || ((ancestors.x >> min(position - anchor.x, 31u)) & 1u)),
                           valid && ((entry >> tile_row.y) & 1u) && position < causal_end.y &&
                               (position < anchor.y || ((ancestors.y >> min(position - anchor.y, 31u)) & 1u)));
      key_rows[s] = nullptr;
      if constexpr (StagedKeys) {
        // Scales through the stage too: every simdgroup reads the same 32
        // tokens' scales. G12 reads them after QK (below).
        if constexpr (G <= 8) {
          threadgroup const float *scales =
              reinterpret_cast<threadgroup const float *>(scratch.values + SparseScratch<CacheElement>::kInt8Scales);
          key_scale[s] = scales[token];
          value_scale[s] = scales[32 + token];
        }
      } else if constexpr (SlotRows) {
        // BF16 reads its keys from the cache, here from its slot's first key
        // row, 0 past the list's end.
        const ulong slot_row = scratch.pages[slot_index];
        if (slot_row)
          key_rows[s] = reinterpret_cast<device const Stored *>(slot_row) + token % BlockTokens * D;
      } else if (valid) {
        // NVFP4 never reads key_rows, but dropping this changes its generated
        // code.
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
      uint qa[4], qb[4];
      // Steps t = 2k, 2k + 1 take adjacent dimensions of a row, the first
      // even: one word load for both (NVFP4 3..5% faster on an M1 Pro). The
      // tile's queries are 4-byte aligned, as every BF16 row of 256 is.
#pragma unroll
      for (uint k = 0; k < 4; ++k) {
        const uint d = 64 * b + (StagedKeys ? sparse_int8_dimension(fm, 2 * k) : block_dimension(fm, 2 * k));
        qa[k] = *reinterpret_cast<device const uint *>(q0 + d);
        qb[k] = *reinterpret_cast<device const uint *>(q1 + d);
      }
      if constexpr (StagedKeys) {
        // A load feeds two tokens at four steps, so that a lane holds four
        // words of the keys and consecutive MMAs accumulate into different
        // scores. Zeros for a slot past the list's end.
        threadgroup const uint4 *stage =
            reinterpret_cast<threadgroup const uint4 *>(scratch.values + SparseScratch<CacheElement>::kInt8Keys);
#pragma unroll
        for (uint h = 0; h < 2; ++h)
#pragma unroll
          for (uint half_run = 0; half_run < 2; ++half_run) {
            const uint4 words = stage[sparse_int8_key(b, h, half_run, fm, fn / 2)];
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
              const uint t = 4 * half_run + i, word = words[2 * (i & 1) + (i >> 1)];
              const float2 query = bfloat_halves(qa[t >> 1], qb[t >> 1], t & 1);
              mma(scores[2 * h], int8_pair(word), query);
              mma(scores[2 * h + 1], int8_pair(word >> 8), query);
            }
          }
      } else {
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
          conditional_t<Packed, SparseNvfp4KeyRun, KeyRun<Staged>> run{};
          const uint first = 64 * b + 8 * fn;
          if constexpr (Packed) {
            // The stage holds zeros for a slot past the list's end, as the run
            // does when it reads no key.
            const uint block = first / Format::ScaleBlock;
            threadgroup const uint4 *stage = reinterpret_cast<threadgroup const uint4 *>(scratch.values) +
                                             (page_token(fm, s) * kSparseKeyStride + block * Format::ScaleBlock) / 8;
            run.low = stage[0];
            run.high = stage[1];
          } else if (key_rows[s & ~1u]) {
            // Tokens page_token(fm, s) of s = 2h, 2h + 1 are adjacent tokens
            // of one slot, so one pointer serves both: two fewer 64-bit
            // pointers live across QK.
            run.load(key_rows[s & ~1u] + (s & 1) * (Bytes::TokenData / sizeof(Stored)) + first);
          }
#pragma unroll
          for (uint t = 0; t < 8; ++t)
            mma(scores[s], run.step(t), bfloat_halves(qa[t >> 1], qb[t >> 1], t & 1));
        }
      }
    }

    if constexpr (StagedKeys && G > 8) {
      // At G12 (384 threads) INT8 reads its scales after QK, so that the
      // eight floats are not live across it: on an M1 Pro, prefill 3.3% and
      // verify 1.9% faster; G8 gains nothing so.
      threadgroup const float *scales =
          reinterpret_cast<threadgroup const float *>(scratch.values + SparseScratch<CacheElement>::kInt8Scales);
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        key_scale[s] = scales[score_token(s)];
        value_scale[s] = scales[32 + score_token(s)];
      }
    }
    if constexpr (!Packed && !(StagedKeys && G <= 8)) {
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        const uint token = score_token(s);
        const uint entry = scratch.entries[token / BlockTokens];
        const bool valid = entry != SplashSparseNoEntry;
        const uint position = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * BlockTokens + token % BlockTokens;
        allowed[s] = bool2(valid && ((entry >> tile_row.x) & 1u) && position < causal_end.x &&
                               (position < anchor.x || ((ancestors.x >> min(position - anchor.x, 31u)) & 1u)),
                           valid && ((entry >> tile_row.y) & 1u) && position < causal_end.y &&
                               (position < anchor.y || ((ancestors.y >> min(position - anchor.y, 31u)) & 1u)));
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
      sparse_store_nvfp4_values<Threads>(scratch, thread_index);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if constexpr (StagedKeys) {
      // Two dimensions at a time, so that consecutive MMAs accumulate into
      // different outputs, from one uint2 of both runs' two steps at a time
      // (sparse_value_index), so that a lane holds no more of the runs than
      // one dimension's (both whole runs at once lost 10% prefill and 20%
      // verify).
#pragma unroll
      for (uint d = 0; d < 32; d += 2) {
        threadgroup const uint2 *planes = reinterpret_cast<threadgroup const uint2 *>(
            scratch.values + sparse_value_index<Staged>(8 * d + fm, 4 * fn));
        const uint2 early = planes[0];
        mma(output[d], int8_pair(early.x), weights[0]);
        mma(output[d + 1], int8_pair(early.y), weights[0]);
        mma(output[d], int8_pair(early.x >> 8), weights[1]);
        mma(output[d + 1], int8_pair(early.y >> 8), weights[1]);
        const uint2 late = planes[4096 / sizeof(uint2)];
        mma(output[d], int8_pair(late.x), weights[2]);
        mma(output[d + 1], int8_pair(late.y), weights[2]);
        mma(output[d], int8_pair(late.x >> 8), weights[3]);
        mma(output[d + 1], int8_pair(late.y >> 8), weights[3]);
      }
    } else {
#pragma unroll
      for (uint d = 0; d < 32; ++d) {
        conditional_t<Packed, SparseNvfp4ValueRun, ValueRun<Staged>> run;
        run.load(scratch.values + sparse_value_index<Staged>(8 * d + fm, 4 * fn));
        mma(output[d], run.step(0), weights[0]);
        mma(output[d], run.step(1), weights[1]);
        mma(output[d], run.step(2), weights[2]);
        mma(output[d], run.step(3), weights[3]);
      }
    }
    // PV's reads of the stage and every lane's reads of the entries end
    // before the next step replaces them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // The part's fused rows sit first_row x G rows into the tile's slot.
  const uint slot_row = first_row * G + row;
  device float *target = partials + slot * M * D;
#pragma unroll
  for (uint d = 0; d < 32; ++d) {
    target[slot_row * D + 8 * d + fm] = output[d].x;
    target[(slot_row + 1) * D + 8 * d + fm] = output[d].y;
  }
  if (fm == 0) {
    device float *stat = statistics + (slot * M + slot_row) * 2;
    stat[0] = row_max.x;
    stat[1] = row_sum.x;
    stat[2] = row_max.y;
    stat[3] = row_sum.y;
  }
}
} // namespace q8sgf
