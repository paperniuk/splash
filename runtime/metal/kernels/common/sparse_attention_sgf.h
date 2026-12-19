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
// q8sgf::tile does), go through threadgroup memory, and so do INT8's keys and
// scales as they are and NVFP4's keys expanded to half, once a step
// (SparseScratch); BF16's lanes read their keys from the cache. Tokens of a
// slot past the list's end, of a block a row does not attend, past a row's
// causal end or, in a tree, off the row's path never contribute.
namespace q8sgf {

constant constexpr uint kSparseSgfBlocks = 32 / SPLASH_ATTENTION_BLOCK_TOKENS;
static_assert(SplashSparsePartitionBlocks % kSparseSgfBlocks == 0,
              "a partition unit is whole register steps");
static_assert(SplashKvPageTokens % SPLASH_ATTENTION_BLOCK_TOKENS == 0, "a page holds whole blocks");

// INT8 keys are staged token-major with this many bytes a token: 16 past the
// 256 dimensions, so that the rows of a QK load's 8 tokens do not all start
// in one bank.
constant constexpr uint kSparseInt8KeyStride = SPLASH_KV_HEAD_DIMENSION + 16;
// NVFP4 keys are staged token-major with this many halves a token: 8 past the
// 256 dimensions, so the expansion's stores (16 threads a token) spread over
// 8 bank groups rather than 4; QK's loads take 4 either way. On an M1 Pro, a
// 32K prefill takes 93.6 s, against 96.5 s unpadded.
constant constexpr uint kSparseKeyStride = SPLASH_KV_HEAD_DIMENSION + 8;

// A step's threadgroup memory. `values` holds the step's 32 tokens' values as
// [dimension][token] (sparse_value_index), then a format's own regions:
// - INT8: the step's keys, token-major at kSparseInt8KeyStride bytes a token
//   (kInt8Keys), then their 32 key and 32 value scales as floats
//   (kInt8Scales). G8's are exact half instead, over both the values' region
//   and the keys': the keys first, laid out as NVFP4's, then, after QK, the
//   values (sparse_gather_int8_keys, sparse_half_value_word).
// - NVFP4: the stage is first the keys' (32 tokens of kSparseKeyStride halves,
//   which overrun the values' 32 x 256 by kNvfp4KeyPad), then the values', so
//   the values follow QK through it; past it, the value blocks' raw codes
//   (32 x 16 uint2) then scale bytes, parked from before QK to after it
//   (kNvfp4ValueCodes, sparse_gather_nvfp4).
// G12's BF16 `pages` hold each slot's first token's key row in the tile's KV
// head slab, decoded from its page once a step, and `places` nothing: its
// lanes' key rows and its gather's value rows (a slab's values sit
// values_offset bytes past its keys, both token-major) add a token's rows
// to it, rather than each decoding the page (sparse_slot_rows).
template <typename CacheElement> struct SparseScratch {
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  static constexpr constant uint kStage = SPLASH_KV_HEAD_DIMENSION * 32;
  static constexpr constant uint kInt8Keys = kStage;
  static constexpr constant uint kInt8Scales = kInt8Keys + 32 * kSparseInt8KeyStride;
  static constexpr constant uint kInt8End = kInt8Scales + 2 * 32 * sizeof(float);
  static constexpr constant uint kNvfp4KeyPad = 32 * (kSparseKeyStride - SPLASH_KV_HEAD_DIMENSION);
  static constexpr constant uint kNvfp4ValueCodes = kStage + kNvfp4KeyPad;
  static constexpr constant uint kNvfp4Blocks = 32 * SPLASH_KV_HEAD_DIMENSION / 16;
  static constexpr constant uint kNvfp4End =
      kNvfp4ValueCodes + (kNvfp4Blocks * sizeof(uint2) + kNvfp4Blocks) / sizeof(Staged);
  uint entries[kSparseSgfBlocks];
  SplashKvPage pages[kSparseSgfBlocks];
  uint places[kSparseSgfBlocks];
  alignas(16) Staged values[is_same<CacheElement, SplashKvNvfp4>::value ? kNvfp4End
                            : is_same<CacheElement, int8_t>::value     ? kInt8End
                                                                       : kStage];
};
static_assert(SparseScratch<int8_t>::kInt8Keys % 16 == 0 && kSparseInt8KeyStride % 16 == 0,
              "INT8 key rows take uint4 stores and loads");
static_assert(SparseScratch<int8_t>::kInt8Scales % sizeof(float) == 0, "INT8 scales are floats");
static_assert(32 * kSparseKeyStride * sizeof(half) <= SparseScratch<int8_t>::kInt8Scales,
              "G8's INT8 keys as half end before the scales");
static_assert((SparseScratch<SplashKvNvfp4>::kNvfp4ValueCodes * sizeof(bfloat)) % sizeof(uint2) == 0,
              "parked NVFP4 codes are uint2");
static_assert(kSparseKeyStride % 8 == 0, "NVFP4 key rows take uint4 stores and loads");

// Where dimension `dimension` of token `token` sits in the value stage. INT8's
// PV takes dimensions x and x + 8 (x with bit 3 clear) together, so their
// runs (eight tokens) sit side by side, in two planes of 4096 bytes, a run's
// tokens 0..3 and 4..7: each 8-byte group holds x's 4 bytes then x + 8's, so
// that one uint2 load feeds two steps of both and a lane holds one load's
// registers at a time (at G12, 384 threads, a second run live in PV costs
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

// The 4 B word of G8's INT8 value stage that holds dimension `dimension` of
// tokens `token` (bit 1 clear) and token + 2, the pair one PV step takes, as
// exact half: four planes of kSparseHalfValuePlane words, one for each PV step
// of a run, whose 8-byte groups hold dimensions x and x + 8 (XORed as
// sparse_value_index's), so that one uint2 load feeds one step of both.
constant constexpr uint kSparseHalfValuePlane = SPLASH_KV_HEAD_DIMENSION * 4;
inline uint sparse_half_value_word(uint dimension, uint token) {
  const uint pair_row = 8 * (dimension >> 4) + (dimension & 7);
  const uint step = 2 * ((token >> 2) & 1) + (token & 1);
  return kSparseHalfValuePlane * step + 2 * ((4 * pair_row + (token >> 3)) ^ ((dimension >> 4) & 7)) +
         ((dimension >> 3) & 1);
}

// Whether a tile of `Threads` threads keeps BF16's slots' first key rows in
// SparseScratch::pages: on an M1 Pro, G12 BF16 prefill 1.25% faster so; G8's
// prefill gained 1.0% but its verify lost 1.2% (the entries take a decode
// longer before the step's first barrier), so G8 decodes as before.
template <typename CacheElement, uint Threads> constexpr bool sparse_slot_rows() {
  return is_same<CacheElement, bfloat>::value && Threads > 256;
}

// Other BF16 tiles (G8) and G12's INT8 hold each slot's page (xy), its block's
// place there (z) and the entry (w) as one uint4, laid over SparseScratch's
// entries, pages and places, so that a reader of the page waits for one
// threadgroup load before its cache loads, not for the entry's and then, past
// its test, the page's: on an M1 Pro, G8 BF16 prefill 2.2% faster so, G12
// INT8 0.9%. G8's INT8 gained nothing so, NVFP4 lost 10% of its prefill, and
// G12's BF16 has the row alone to load.
template <typename CacheElement, uint Threads> constexpr bool sparse_slot_records() {
  return (is_same<CacheElement, bfloat>::value && !sparse_slot_rows<CacheElement, Threads>()) ||
         (is_same<CacheElement, int8_t>::value && Threads > 256);
}
template <typename CacheElement>
inline threadgroup uint4 *sparse_records(threadgroup SparseScratch<CacheElement> &scratch) {
  using Scratch = SparseScratch<CacheElement>;
  static_assert(__builtin_offsetof(Scratch, entries) == 0 &&
                    __builtin_offsetof(Scratch, places) + sizeof(scratch.places) ==
                        kSparseSgfBlocks * sizeof(uint4) &&
                    sizeof(scratch.entries) + sizeof(scratch.pages) + sizeof(scratch.places) ==
                        kSparseSgfBlocks * sizeof(uint4) &&
                    alignof(Scratch) >= alignof(uint4),
                "the records fill the three arrays, at the scratch's start");
  return reinterpret_cast<threadgroup uint4 *>(&scratch);
}

// Whether a tile of `Threads` threads stages BF16's values for a PV of two
// dimensions at a time, as G8's INT8 (sparse_half_value_word, whose words here
// hold two bfloats). At G8 only: G12's lost more when paired from other loads.
template <typename CacheElement, uint Threads> constexpr bool sparse_bf16_step_words() {
  return is_same<CacheElement, bfloat>::value && Threads == 256;
}

// Copies the step's INT8 or BF16 values, token-major in the cache, into the
// stage as [dimension][token], and INT8's keys as they are (token-major) and
// scales into theirs; tokens of a slot past the list's end are zero (scales
// 1). NVFP4 has its own (sparse_gather_nvfp4).
template <uint KVHeads, typename CacheElement, uint Threads>
inline void sparse_gather_values(threadgroup SparseScratch<CacheElement> &scratch,
                                 const SplashKvAddressing<KVHeads, SPLASH_KV_HEAD_DIMENSION, CacheElement> addressing,
                                 uint thread_index) {
  static_assert(!is_same<CacheElement, SplashKvNvfp4>::value, "NVFP4 gathers with sparse_gather_nvfp4");
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  using Staged = typename SplashKvFormat<CacheElement>::Staged;
  constexpr bool Records = sparse_slot_records<CacheElement, Threads>();
  constexpr uint PerChunk = 16 / sizeof(CacheElement);
  constexpr uint RowChunks = D / PerChunk;
  // A thread takes one chunk of dimensions of tokens 2k and 2k + 1, which
  // sit side by side in the value stage, and stores each dimension's two
  // values at once. Every pair's loads first, then the stores, so that a
  // thread waits for its device loads once.
  static_assert(SPLASH_ATTENTION_BLOCK_TOKENS % 2 == 0, "a slot holds whole token pairs");
  constexpr uint Pairs = 16 * RowChunks;
  constexpr uint Items = (Pairs + Threads - 1) / Threads;
  // Where a thread's pairs fit in one token pair (G8 BF16: 256 threads, two
  // of a row's 32 chunks each), thread t takes chunks t % Span + Span i of
  // token pair t / Span, so that it tests one entry and decodes one page
  // rather than Items.
  constexpr uint Span = RowChunks / Items;
  constexpr bool OneTokenPair = Records && Items > 1 && Threads * Items == Pairs && Span * Items == RowChunks;
  // With step words, the pair is the tokens of one PV step, t and t + 2 of a
  // slot, rather than 2k and 2k + 1.
  constexpr bool StepWords = sparse_bf16_step_words<CacheElement, Threads>();
  static_assert(!StepWords || (OneTokenPair && SPLASH_ATTENTION_BLOCK_TOKENS % 4 == 0),
                "a thread's step words are of one token pair of a slot");
  constexpr uint Apart = StepWords ? 2 : 1;
  uint4 data[Items][2], key[Items][2];
  if constexpr (OneTokenPair) {
    const uint token_pair = thread_index / Span;
    const uint token = StepWords ? 4 * (token_pair / 2) + token_pair % 2 : 2 * token_pair;
    const uint4 record = sparse_records(scratch)[token / SPLASH_ATTENTION_BLOCK_TOKENS];
#pragma unroll
    for (uint i = 0; i < Items; ++i) {
#pragma unroll
      for (uint h = 0; h < 2; ++h)
        data[i][h] = 0;
    }
    if (record.w != SplashSparseNoEntry) {
      const uint page_token = record.z * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
      const SplashKvPageTensors<CacheElement> tensors = addressing.page(as_type<ulong>(record.xy));
#pragma unroll
      for (uint i = 0; i < Items; ++i) {
        const uint first = (thread_index % Span + Span * i) * PerChunk;
#pragma unroll
        for (uint h = 0; h < 2; ++h)
          data[i][h] =
              *reinterpret_cast<device const uint4 *>(tensors.values + ulong(page_token + Apart * h) * D + first);
      }
    }
  } else {
#pragma unroll
    for (uint i = 0; i < Items; ++i) {
      const uint pair = thread_index + i * Threads;
      const uint token = 2 * (pair / RowChunks), first = pair % RowChunks * PerChunk;
      const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        data[i][h] = 0;
        key[i][h] = 0;
      }
      // thread_index < Threads, so when Threads divides the pairs the range
      // test folds away.
      if constexpr (sparse_slot_rows<CacheElement, Threads>()) {
        // The row is 0 past the list's end: no read of the entry.
        const ulong slot_row = Pairs % Threads == 0 || pair < Pairs ? scratch.pages[slot] : 0;
        if (slot_row) {
          device const bfloat *rows =
              reinterpret_cast<device const bfloat *>(reinterpret_cast<device const uchar *>(slot_row) +
                                                      addressing.values_offset) +
              token % SPLASH_ATTENTION_BLOCK_TOKENS * D + first;
#pragma unroll
          for (uint h = 0; h < 2; ++h)
            data[i][h] = *reinterpret_cast<device const uint4 *>(rows + h * D);
        }
      } else if constexpr (Records) {
        const uint4 record =
            Pairs % Threads == 0 || pair < Pairs ? sparse_records(scratch)[slot] : uint4(SplashSparseNoEntry);
        if (record.w != SplashSparseNoEntry) {
          const uint page_token = record.z * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
          const SplashKvPageTensors<CacheElement> tensors = addressing.page(as_type<ulong>(record.xy));
#pragma unroll
          for (uint h = 0; h < 2; ++h) {
            data[i][h] = *reinterpret_cast<device const uint4 *>(tensors.values + ulong(page_token + h) * D + first);
            if constexpr (is_same<CacheElement, int8_t>::value)
              key[i][h] = *reinterpret_cast<device const uint4 *>(tensors.keys + ulong(page_token + h) * D + first);
          }
        }
      } else if ((Pairs % Threads == 0 || pair < Pairs) && scratch.entries[slot] != SplashSparseNoEntry) {
        const uint page_token =
            scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.pages[slot]);
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          data[i][h] = *reinterpret_cast<device const uint4 *>(tensors.values + ulong(page_token + h) * D + first);
          if constexpr (is_same<CacheElement, int8_t>::value)
            key[i][h] = *reinterpret_cast<device const uint4 *>(tensors.keys + ulong(page_token + h) * D + first);
        }
      }
    }
  }
  // INT8's 32 tokens' scales, after the chunk loads so that they complete
  // under the same wait. Where some threads have no chunk (G12's 384 threads
  // for 256 pairs), the first 32 of those take them instead of threads that
  // also load chunks.
  if constexpr (is_same<CacheElement, int8_t>::value) {
    constexpr uint ScaleThreads = Threads >= Pairs + 32 ? Pairs : 0;
    if (thread_index - ScaleThreads < 32) {
      const uint token = thread_index - ScaleThreads, slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
      float key_scale = 1.0f, value_scale = 1.0f;
      if constexpr (Records) {
        const uint4 record = sparse_records(scratch)[slot];
        if (record.w != SplashSparseNoEntry) {
          const uint page_token = record.z * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
          const SplashKvPageTensors<CacheElement> tensors = addressing.page(as_type<ulong>(record.xy));
          key_scale = tensors.key_scales[page_token];
          value_scale = tensors.value_scales[page_token];
        }
      } else if (scratch.entries[slot] != SplashSparseNoEntry) {
        const uint page_token =
            scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
        const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.pages[slot]);
        key_scale = tensors.key_scales[page_token];
        value_scale = tensors.value_scales[page_token];
      }
      threadgroup float *scales =
          reinterpret_cast<threadgroup float *>(scratch.values + SparseScratch<CacheElement>::kInt8Scales);
      scales[token] = key_scale;
      scales[32 + token] = value_scale;
    }
  }
#pragma unroll
  for (uint i = 0; i < Items; ++i) {
    const uint pair = OneTokenPair ? thread_index / Span * RowChunks + thread_index % Span + Span * i
                                   : thread_index + i * Threads;
    if (Pairs % Threads != 0 && pair >= Pairs)
      continue;
    const uint token_pair = pair / RowChunks, first = pair % RowChunks * PerChunk;
    const uint token = StepWords ? 4 * (token_pair / 2) + token_pair % 2 : 2 * token_pair;
    if constexpr (is_same<CacheElement, int8_t>::value) {
#pragma unroll
      for (uint h = 0; h < 2; ++h)
        *reinterpret_cast<threadgroup uint4 *>(scratch.values + SparseScratch<CacheElement>::kInt8Keys +
                                               (token + h) * kSparseInt8KeyStride + first) = key[i][h];
    }
    thread const Staged *even = reinterpret_cast<thread const Staged *>(&data[i][0]);
    thread const Staged *odd = reinterpret_cast<thread const Staged *>(&data[i][1]);
#pragma unroll
    for (uint e = 0; e < PerChunk; ++e)
      *reinterpret_cast<threadgroup vec<Staged, 2> *>(
          scratch.values + (StepWords ? 2 * sparse_half_value_word(first + e, token)
                                      : sparse_value_index<Staged>(first + e, token))) =
          vec<Staged, 2>(even[e], odd[e]);
  }
}

// G8's INT8 keys and values are converted to exact half once a step, into the
// stage in QK's and PV's step order, rather than by each of the tile's
// simdgroups as it multiplies them: on an M1 Pro, the keys alone made prefill
// 2.7% and verify 2.4% faster. The keys (as NVFP4's, SparseNvfp4KeyRun) fill
// the values' region too, so the values are loaded after QK
// (sparse_load_int8_values) and stored once every lane's QK reads have ended
// (sparse_store_int8_values). A thread takes 16 dimensions of two tokens of a
// slot, adjacent ones of the keys and then one PV step's of the values, and
// the first 32 threads a token's scales; a slot past the list's end has zero
// keys and values, and scales of 1. With its scales, a token's thread leaves
// the address of its value row in its key row's padding
// (sparse_int8_value_row), so that the value loads decode no page.
inline uint sparse_int8_value_row(uint token) {
  return (token * kSparseKeyStride + SPLASH_KV_HEAD_DIMENSION) * sizeof(half) / sizeof(ulong);
}

// The stage row of token `token`'s keys: rows 2 and 3 of each four swapped. A
// row is 33 uint4, so row t starts t groups of threadgroup banks (of eight)
// on; the eight tokens of a QK load, and the two of a gather's store, are then
// of both parities and take all eight groups rather than four.
inline uint sparse_int8_key_row(uint token) { return token ^ ((token >> 1) & 1); }

template <uint KVHeads>
inline void sparse_gather_int8_keys(threadgroup SparseScratch<int8_t> &scratch,
                                    const SplashKvAddressing<KVHeads, SPLASH_KV_HEAD_DIMENSION, int8_t> addressing,
                                    uint thread_index) {
  const uint token = 2 * (thread_index / 16), first = thread_index % 16 * 16;
  const uint slot = token / SPLASH_ATTENTION_BLOCK_TOKENS;
  uint4 key[2] = {uint4(0), uint4(0)};
  if (scratch.entries[slot] != SplashSparseNoEntry) {
    const uint page_token =
        scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS + token % SPLASH_ATTENTION_BLOCK_TOKENS;
    const SplashKvPageTensors<int8_t> tensors = addressing.page(scratch.pages[slot]);
#pragma unroll
    for (uint h = 0; h < 2; ++h)
      key[h] = *reinterpret_cast<device const uint4 *>(tensors.keys +
                                                       ulong(page_token + h) * SPLASH_KV_HEAD_DIMENSION + first);
  }
  if (thread_index < 32) {
    const uint scale_slot = thread_index / SPLASH_ATTENTION_BLOCK_TOKENS;
    float key_scale = 1.0f, value_scale = 1.0f;
    ulong value_row = 0;
    if (scratch.entries[scale_slot] != SplashSparseNoEntry) {
      const uint page_token = scratch.places[scale_slot] * SPLASH_ATTENTION_BLOCK_TOKENS +
                              thread_index % SPLASH_ATTENTION_BLOCK_TOKENS;
      const SplashKvPageTensors<int8_t> tensors = addressing.page(scratch.pages[scale_slot]);
      key_scale = tensors.key_scales[page_token];
      value_scale = tensors.value_scales[page_token];
      value_row = reinterpret_cast<ulong>(tensors.values + ulong(page_token) * SPLASH_KV_HEAD_DIMENSION);
    }
    threadgroup float *scales =
        reinterpret_cast<threadgroup float *>(scratch.values + SparseScratch<int8_t>::kInt8Scales);
    scales[thread_index] = key_scale;
    scales[32 + thread_index] = value_scale;
    reinterpret_cast<threadgroup ulong *>(scratch.values)[sparse_int8_value_row(thread_index)] = value_row;
  }
  threadgroup uint4 *stage = reinterpret_cast<threadgroup uint4 *>(scratch.values);
#pragma unroll
  for (uint h = 0; h < 2; ++h) {
    uint words[8];
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
      words[2 * i] = as_type<uint>(int8_pair(key[h][i]));
      words[2 * i + 1] = as_type<uint>(int8_pair(key[h][i] >> 8));
    }
    const uint run = (sparse_int8_key_row(token + h) * kSparseKeyStride + first) / 8;
    stage[run] = uint4(words[0], words[1], words[2], words[3]);
    stage[run + 1] = uint4(words[4], words[5], words[6], words[7]);
  }
}

// The first of the two value tokens, `token` and token + 2, that a thread of
// G8's INT8 takes.
inline uint sparse_int8_value_token(uint thread_index) {
  static_assert(SPLASH_ATTENTION_BLOCK_TOKENS % 4 == 0, "a slot holds whole groups of four tokens");
  return 4 * (thread_index / 32) + thread_index / 16 % 2;
}

inline void sparse_load_int8_values(threadgroup const SparseScratch<int8_t> &scratch, uint thread_index,
                                    thread uint4 (&data)[2]) {
  const uint token = sparse_int8_value_token(thread_index), first = thread_index % 16 * 16;
  data[0] = 0;
  data[1] = 0;
  // 0 past the list's end; a page's values never start at address 0, as they
  // sit values_offset bytes past its keys.
  const ulong value_row =
      reinterpret_cast<threadgroup const ulong *>(scratch.values)[sparse_int8_value_row(token)];
  if (value_row) {
    device const int8_t *values = reinterpret_cast<device const int8_t *>(value_row) + first;
#pragma unroll
    for (uint h = 0; h < 2; ++h)
      data[h] = *reinterpret_cast<device const uint4 *>(values + 2 * h * SPLASH_KV_HEAD_DIMENSION);
  }
}

inline void sparse_store_int8_values(threadgroup SparseScratch<int8_t> &scratch, uint thread_index,
                                     thread const uint4 (&data)[2]) {
  const uint token = sparse_int8_value_token(thread_index), first = thread_index % 16 * 16;
  threadgroup uint *stage = reinterpret_cast<threadgroup uint *>(scratch.values);
#pragma unroll
  for (uint i = 0; i < 4; ++i) {
#pragma unroll
    for (uint j = 0; j < 2; ++j) {
      // Dimensions e and e + 2 of each token.
      const uint e = first + 4 * i + j;
      const half2 low = int8_pair(data[0][i] >> (8 * j)), high = int8_pair(data[1][i] >> (8 * j));
      stage[sparse_half_value_word(e, token)] = as_type<uint>(half2(low.x, high.x));
      stage[sparse_half_value_word(e + 2, token)] = as_type<uint>(half2(low.y, high.y));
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
                                const SplashKvAddressing<KVHeads, SPLASH_KV_HEAD_DIMENSION, SplashKvNvfp4> addressing,
                                uint thread_index) {
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
  using Bytes = SplashKvPageBytes<KVHeads, D, SplashKvNvfp4>;
  constexpr uint Block = SplashKvFormat<SplashKvNvfp4>::ScaleBlock;
  constexpr uint RowBlocks = D / Block;
  static_assert(Block == 16, "a block's codes are one uint2");
  constexpr uint Chunks = (32 * RowBlocks + Threads - 1) / Threads;
  // Where a simdgroup's chunks are exactly one slot's (G8: 256 threads, two
  // chunks each), simdgroup sg takes slot sg's, chunks 64 sg + lane + 32 c,
  // so that a thread tests one entry and decodes one page rather than two.
  constexpr bool SlotPerSimdgroup =
      Threads * Chunks == 32 * RowBlocks && 32 * Chunks == SPLASH_ATTENTION_BLOCK_TOKENS * RowBlocks;
  uint2 codes[Chunks], value_codes[Chunks];
  uint scales[Chunks], value_scales[Chunks];
  if constexpr (SlotPerSimdgroup) {
    const uint slot = thread_index / 32;
#pragma unroll
    for (uint c = 0; c < Chunks; ++c) {
      codes[c] = 0;
      scales[c] = 0;
      value_codes[c] = 0;
      value_scales[c] = 0;
    }
    if (scratch.entries[slot] != SplashSparseNoEntry) {
      const uint slot_token = scratch.places[slot] * SPLASH_ATTENTION_BLOCK_TOKENS;
      const auto page = addressing.page(scratch.pages[slot]);
#pragma unroll
      for (uint c = 0; c < Chunks; ++c) {
        const uint chunk = slot * 32 * Chunks + thread_index % 32 + 32 * c;
        const uint page_token = slot_token + chunk / RowBlocks % SPLASH_ATTENTION_BLOCK_TOKENS;
        const uint block = chunk % RowBlocks;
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
        SlotPerSimdgroup ? thread_index / 32 * 32 * Chunks + thread_index % 32 + 32 * c : thread_index + c * Threads;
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
  constexpr uint RowBlocks = SPLASH_KV_HEAD_DIMENSION / Block;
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
  // INT8 keys go through the stage with the values (sparse_gather_values), as
  // NVFP4's do: the G simdgroups read the same keys, so each lane loading its
  // own from the cache read every key G times, with a device latency in each
  // of QK's four blocks. BF16 still reads the cache: its keys would need
  // 16 KiB more.
  constexpr bool StagedKeys = is_same<CacheElement, int8_t>::value;
  constexpr uint G = QueryHeadsPerKVHead;
  constexpr uint Threads = 4 * Rows * G;
  static_assert((Rows * G) % 8 == 0, "a part is whole simdgroups of eight fused rows");
  // G8's INT8 stages its keys, then after QK its values, as exact half, when
  // its 256 threads take the 16 x 16 pairs of tokens and chunks (a whole tile).
  constexpr bool HalfStage = StagedKeys && G == 8 && Threads == 256;
  // G12's BF16 entries hold its slots' first key rows (SparseScratch).
  constexpr bool SlotRows = sparse_slot_rows<CacheElement, Threads>();
  // Other BF16 tiles and G12's INT8 hold their slots as records, and that
  // BF16's lanes decode the key rows in pairs (below).
  constexpr bool Records = sparse_slot_records<CacheElement, Threads>();
  constexpr bool SharedRows = Records && is_same<CacheElement, bfloat>::value;
  constexpr uint M = 8 * G;
  constexpr uint D = SPLASH_KV_HEAD_DIMENSION;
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
      if constexpr (!Records)
        scratch.entries[thread_index] = entry;
      if constexpr (Records) {
        ulong page = 0;
        uint place = 0;
        if (entry != SplashSparseNoEntry) {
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
        }
        sparse_records(scratch)[thread_index] = uint4(as_type<uint2>(page), place, entry);
      } else if constexpr (SlotRows) {
        // The slot's first key row (SparseScratch).
        scratch.pages[thread_index] = SplashKvPage(0);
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
          scratch.pages[thread_index] = reinterpret_cast<ulong>(addressing.page(page).keys + place * BlockTokens * D);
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
    } else {
      if constexpr (HalfStage)
        sparse_gather_int8_keys<KVHeads>(scratch, addressing, thread_index);
      else
        sparse_gather_values<KVHeads, CacheElement, Threads>(scratch, addressing, thread_index);
      // INT8's QK reads the keys gathered above.
      if constexpr (StagedKeys)
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // This lane's four score tokens page_token(fm, s): which rows attend
    // each, its key rows, and for INT8 its scales. BF16 finds which rows
    // attend after QK instead, so that the work does not delay its key loads
    // from the cache (INT8 verify was 2..3% faster so while it read the cache;
    // with its keys in the stage, before QK is 2.5..4.8% faster on an M1 Pro
    // at G8). G12's INT8 finds them after QK too, as its scales, so that
    // they are not live across it (384 threads a threadgroup): prefill 2.8%
    // and verify 2.0% faster so.
    bool2 allowed[4];
    device const Stored *key_rows[4];
    float key_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float value_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      const uint token = page_token(fm, s), slot_index = token / BlockTokens;
      uint entry;
      if constexpr (Records)
        entry = reinterpret_cast<threadgroup const uint *>(sparse_records(scratch))[4 * slot_index + 3];
      else
        entry = scratch.entries[slot_index];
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
      } else if constexpr (SharedRows) {
        // Below.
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
    if constexpr (SharedRows) {
      // G8's BF16 reads its keys from the cache too, from key_rows[0] and
      // [2], tokens of two slots. Lanes that differ in bit 0 have the same fm
      // (lane_map) and so the same two: each decodes one slot's page and
      // takes the other's row, null past the list's end, from its neighbour.
      const uint own = lane & 1, token = page_token(fm, 2 * own);
      const uint4 record = sparse_records(scratch)[token / BlockTokens];
      ulong key_row = 0;
      if (record.w != SplashSparseNoEntry)
        key_row = reinterpret_cast<ulong>(addressing.page(as_type<ulong>(record.xy)).keys +
                                          ulong(record.z * BlockTokens + token % BlockTokens) * D);
      const uint2 mine = as_type<uint2>(key_row), other = simd_shuffle_xor(mine, 1);
      key_rows[0] = reinterpret_cast<device const Stored *>(as_type<ulong>(own ? other : mine));
      key_rows[2] = reinterpret_cast<device const Stored *>(as_type<ulong>(own ? mine : other));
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
        const uint d = 64 * b + block_dimension(fm, 2 * k);
        qa[k] = *reinterpret_cast<device const uint *>(q0 + d);
        qb[k] = *reinterpret_cast<device const uint *>(q1 + d);
      }
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        conditional_t<Packed || HalfStage, SparseNvfp4KeyRun, KeyRun<Staged>> run{};
        const uint first = 64 * b + 8 * fn;
        if constexpr (Packed) {
          // The stage holds zeros for a slot past the list's end, as the run
          // does when it reads no key.
          const uint block = first / Format::ScaleBlock;
          threadgroup const uint4 *stage = reinterpret_cast<threadgroup const uint4 *>(scratch.values) +
                                           (page_token(fm, s) * kSparseKeyStride + block * Format::ScaleBlock) / 8;
          run.low = stage[0];
          run.high = stage[1];
        } else if constexpr (HalfStage) {
          threadgroup const uint4 *stage = reinterpret_cast<threadgroup const uint4 *>(scratch.values) +
                                           (sparse_int8_key_row(page_token(fm, s)) * kSparseKeyStride + first) / 8;
          run.low = stage[0];
          run.high = stage[1];
        } else if constexpr (StagedKeys) {
          // Zeros for a slot past the list's end, as above.
          run.words = *reinterpret_cast<threadgroup const uint4 *>(
              scratch.values + SparseScratch<CacheElement>::kInt8Keys + page_token(fm, s) * kSparseInt8KeyStride + first);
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

    // Issued here so that the softmax runs while they load.
    uint4 value_chunks[2];
    if constexpr (HalfStage)
      sparse_load_int8_values(scratch, thread_index, value_chunks);
    if constexpr (StagedKeys && G > 8) {
      // At G12 (384 threads) INT8 reads its scales after QK, so that the
      // eight floats are not live across it: on an M1 Pro, prefill 3.3% and
      // verify 1.9% faster; G8 gains nothing so.
      threadgroup const float *scales =
          reinterpret_cast<threadgroup const float *>(scratch.values + SparseScratch<CacheElement>::kInt8Scales);
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        key_scale[s] = scales[page_token(fm, s)];
        value_scale[s] = scales[32 + page_token(fm, s)];
      }
    }
    if constexpr (!Packed && !(StagedKeys && G <= 8)) {
#pragma unroll
      for (uint s = 0; s < 4; ++s) {
        const uint token = page_token(fm, s);
        uint entry;
        if constexpr (Records)
          entry = reinterpret_cast<threadgroup const uint *>(sparse_records(scratch))[4 * (token / BlockTokens) + 3];
        else
          entry = scratch.entries[token / BlockTokens];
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
    if constexpr (HalfStage) {
      // As above: the values replace the keys in the stage.
      sparse_store_int8_values(scratch, thread_index, value_chunks);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    constexpr bool StepWords = sparse_bf16_step_words<CacheElement, Threads>();
    if constexpr (HalfStage || StepWords) {
      // G8's INT8 and BF16 take two dimensions at a time, so that consecutive
      // MMAs accumulate into different outputs instead of a chain of four into
      // one: on an M1 Pro, INT8 prefill 18% faster so. NVFP4's prefill gained
      // 11% so but its verify lost 6%, so it keeps one at a time. One uint2
      // holds both runs' next step (sparse_half_value_word), so that a lane
      // holds two words of them at a time.
#pragma unroll
      for (uint d = 0; d < 32; d += 2) {
        threadgroup const uint2 *planes = reinterpret_cast<threadgroup const uint2 *>(scratch.values) +
                                          sparse_half_value_word(8 * d + fm, 4 * fn) / 2;
#pragma unroll
        for (uint s = 0; s < 4; ++s) {
          const uint2 words = planes[s * (kSparseHalfValuePlane / 2)];
          if constexpr (StepWords) {
            mma(output[d], bfloat_pair(words.x), weights[s]);
            mma(output[d + 1], bfloat_pair(words.y), weights[s]);
          } else {
            mma(output[d], as_type<half2>(words.x), weights[s]);
            mma(output[d + 1], as_type<half2>(words.y), weights[s]);
          }
        }
      }
    } else if constexpr (is_same<CacheElement, int8_t>::value) {
      // G12's INT8 (384 threads a threadgroup) takes two dimensions at a time
      // too, from one uint2 of both runs' two steps at a time
      // (sparse_value_index), so that a lane holds no more of the runs than
      // one dimension's (both whole runs at once lost 10% prefill and 20%
      // verify): each run's steps as ValueRun<int8_t>'s, in the same order.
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
