#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/paged_attention_tile.h"

// A prompt chunk's attention over every page of its history
// (ops::PagedAttention, kernels/prefill/chunk_attention.metal): the pages,
// masks and reduce of paged_attention_tile.h, in tiles whose shape the
// accelerator's products set rather than a decode lane's rows.
//
// A threadgroup owns a part of a sequence, SPLASH_ATTENTION_CHUNK_PART_ROWS
// fused rows of one KV head, and a run of its pages. Its simdgroups, one per 32
// dimensions of a head, each run matmul2d on a shape the accelerator
// multiplies near its rate: 32 rows by a page's 32 tokens for the scores, 32
// rows by 32 dimensions for the values. A step takes a page a simdgroup: each
// scores its own page and takes its softmax in registers, the lanes' elements
// of the product as they lie, and leaves the weights in threadgroup memory,
// from which every simdgroup then adds all the step's pages to its dimensions
// of the running output: two barriers a step of eight pages, where the decode
// tile's loop takes three a page.
//
// A row's weights are 2^(score - reference), FP16. Its reference sets the
// largest weight of the split's first step, its value scale's power of two
// counted in, at 2^SplashChunkHead; a later weight may pass that until
// SplashChunkMostWeight, within FP16's range, where the row alone takes a
// reference from the step's largest and rescales what it holds. So a row's
// bits follow its own scores, whatever rows share its part, and the running
// maximum of the decode tile, whose every growth rescales the output, is not
// kept. FP16 holds three bits more of a weight than the BF16 the accelerator
// multiplies as fast. A weight more than 2^18 below the first step's largest
// keeps fewer bits, and one 2^29 below it none.

constant constexpr uint SplashChunkRows = SPLASH_ATTENTION_CHUNK_PART_ROWS;
constant constexpr float SplashLog2E = 1.44269504088896f;
constant constexpr float SplashChunkHead = 4.0f;
// The weight a row's reference is raised at: what the sum of the weights of a
// lane's eight tokens of a page, each at the largest value scale among those
// the row sees, may reach.
constant constexpr float SplashChunkMostWeight = 0x1p15f;
// A value scale counts in its token's logarithm as at least this, so that a
// token of zero values weighs its row's sum and not its reference.
constant constexpr float SplashChunkLeastValueScale = 0x1p-40f;

// Where a lane's elements of matmul2d(32, 32, K, execution_simdgroup)'s
// destination lie on Apple10 and Apple11: its rows y + 8 r (r < 4), of each the
// columns x + Stride j + i, i < Run, for each of its Runs runs j, element
// element(r, j) + i. A wrong layout permutes the scores' tokens and the
// output's dimensions.
struct SplashLaneQuads {
  static constexpr constant ushort Run = 4, Runs = 2, Stride = 16;
  static ushort2 at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }
  static constexpr ushort element(ushort r, ushort run) { return r / 2 * 16 + run * 8 + r % 2 * 4; }
};
// The lanes of a simdgroup that hold a row's elements, and reduce over them:
// those that differ in bits 0 and 3.
inline float splash_lane_row_sum(float value) {
  value += simd_shuffle_xor(value, 1);
  return value + simd_shuffle_xor(value, 8);
}
inline float splash_lane_row_max(float value) {
  value = max(value, simd_shuffle_xor(value, 1));
  return max(value, simd_shuffle_xor(value, 8));
}

// A part's threadgroup memory: the step's weights [page][row][token], each
// row's reference, running sum of weights, rescale and score scale, a value a
// (page, row) for the rows' reductions over the step's simdgroups, and the rows
// whose reference a step raises, a bit each. The sums lie here, as the
// references do, and not in the lanes that score a row, whose registers lost
// some of them over the steps under macOS 27's shader validation.
template <uint HeadDim> struct SplashChunkScratch {
  static constexpr constant uint Pages = HeadDim / 32;
  alignas(16) half weights[Pages * SplashChunkRows * SplashKvPageTokens];
  float reference[SplashChunkRows];
  float sums[SplashChunkRows];
  float rescale[SplashChunkRows];
  float scales[SplashChunkRows];
  float reduced[Pages * SplashChunkRows];
  atomic_uint raised;
};

// The parts of a sequence of a KV head: its bound's, or with last_rows one, of
// its last fused rows, which hold its last row's.
template <uint QueryHeadsPerKVHead>
inline uint splash_chunk_parts(constant SplashAttentionParams &params, constant SplashAttentionSequence &sequence) {
  static_assert(QueryHeadsPerKVHead <= SplashChunkRows, "a part holds a row's query heads");
  return params.last_rows ? 1 : SPLASH_ATTENTION_CHUNK_PARTS(sequence.row_bound, QueryHeadsPerKVHead);
}

// Part `part` of sequence s of one KV head (splash_chunk_parts): the
// sequence's fused rows (`rows`, its layout entry's) from `first` on, `active`
// of them, none of a part past its rows or of a sequence that fails the
// contract, at positions from first_position to last_position; its partial
// slots from `slot` on, a split's splash_chunk_slot_stride apart; and the pages
// its rows see, whose balanced runs of pages_per_split the splits read
// (`written` of them read any), or of them the pass's, with whether an earlier
// pass left the part's state in its slot (`resumes`) and whether a later one
// takes it from there (`pauses`). Split and reduce take their parts from here,
// so they agree on every offset.
struct SplashChunkPart {
  ulong slot;
  uint first;
  uint active;
  uint first_position;
  uint last_position;
  uint page_begin;
  uint page_end;
  uint pages_per_split;
  uint written;
  bool writes_rows;
  bool resumes;
  bool pauses;
};
// The slots a split takes, of the INT8 query codes of a part or, with partials,
// of their four times as many bytes.
inline uint splash_chunk_slot_stride(bool writes_rows) { return writes_rows ? 1 : SPLASH_ATTENTION_CHUNK_CODE_SLOTS; }

template <uint KVHeads, uint QueryHeadsPerKVHead, uint Window>
inline SplashChunkPart splash_chunk_part(constant SplashAttentionChunkParams &chunk, uint s, SplashAttentionRows rows,
                                         uint kv_head, uint part) {
  constant SplashAttentionSequence &sequence = chunk.attention.sequence[s];
  SplashChunkPart result{};
  const uint fused = rows.rows * QueryHeadsPerKVHead;
  const uint first = chunk.attention.last_rows ? fused - min(fused, SplashChunkRows) : part * SplashChunkRows;
  if (!splash_attention_contract_valid(chunk.attention, sequence) || kv_head >= KVHeads || first >= fused)
    return result;
  result.first = first;
  result.active = min(SplashChunkRows, fused - first);
  result.first_position = sequence.committed_tokens + first / QueryHeadsPerKVHead;
  result.last_position = sequence.committed_tokens + (first + result.active - 1) / QueryHeadsPerKVHead;
  result.page_begin = splash_attention_first_page<Window>(result.first_position);
  result.page_end = splash_attention_pages(result.last_position + 1);
  const uint passes = chunk.passes[s], pass_begin = chunk.pass * chunk.pass_pages;
  const uint pass_end = chunk.pass + 1 < passes ? pass_begin + chunk.pass_pages : result.page_end;
  if (chunk.pass >= passes || pass_begin >= result.page_end)
    return {};
  result.resumes = result.page_begin < pass_begin;
  result.pauses = result.page_end > pass_end;
  result.page_begin = max(result.page_begin, pass_begin);
  result.page_end = min(result.page_end, pass_end);
  const uint pages = result.page_end - result.page_begin;
  result.pages_per_split = splash_attention_pages_per_split(pages, sequence.split_count);
  result.written = (pages + result.pages_per_split - 1) / result.pages_per_split;
  result.writes_rows = sequence.split_count == 1;
  result.slot = ulong(sequence.first_slot) + (ulong(part) * KVHeads + kv_head) * sequence.split_count *
                                                 splash_chunk_slot_stride(result.writes_rows && passes == 1);
  return result;
}

// Split `split` of a part (`part`), of dispatch sequence s and KV head kv_head,
// over its pages. A part that writes rows puts them in the
// out-projection's input as a reduce does: gated by its query head's gate in
// its packed row where the layer is Gated, with the layer's sinks, one a query
// head, where the layer has them; another's partials and statistics
// ({reference, sum}, in the scores' natural units) go to its slot for the
// reduce, and where the part pauses, the reference in its own units, for the
// next pass. Int8Queries scores the rows' INT8 codes against INT8 keys, exact in
// int32; the codes lie in the part's own slot, which nothing else reads
// before its output.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, typename CacheElement,
          bool Int8Queries, class... Sinks>
inline void splash_attention_chunk_split(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, constant SplashAttentionChunkParams &chunk, constant ulong *page_tables, uint s,
    SplashAttentionRows rows, uint kv_head, SplashChunkPart part, uint split,
    threadgroup SplashChunkScratch<HeadDim> &scratch, ushort lane, ushort simd_group, Sinks... sinks) {
  using Lanes = SplashLaneQuads;
  constexpr ushort N = SplashKvPageTokens, M = SplashChunkRows, D = HeadDim;
  constexpr ushort Pages = SplashChunkScratch<HeadDim>::Pages;
  constexpr ushort Run = Lanes::Run, Runs = Lanes::Runs, Stride = Lanes::Stride;
  constexpr ushort OwnRows = M / 8;
  constexpr uint QHeads = KVHeads * QueryHeadsPerKVHead;
  static_assert(OwnRows * Runs * Run == M, "a lane holds a row's eight tokens");
  static_assert(splash_kv_element_per_dimension<CacheElement>(), "the chunk's tile reads one element a dimension");
  constexpr bool Quantized = SplashKvFormat<CacheElement>::TokenScales;
  static_assert(Quantized || !Int8Queries, "INT8 queries take INT8 keys");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  using Few = vec<float, Run>;
  constant SplashAttentionParams &params = chunk.attention;
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint page_begin = part.page_begin + split * part.pages_per_split;
  const uint page_end = min(page_begin + part.pages_per_split, part.page_end);
  device uchar *slot = reinterpret_cast<device uchar *>(partials) +
                       (part.slot + split * splash_chunk_slot_stride(part.writes_rows)) * M * D;
  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x, y = at.y, thread_index = simd_group * 32 + lane;
  const auto position = [&](ushort row) __attribute__((always_inline)) {
    return sequence.committed_tokens + (part.first + min(uint(row), part.active - 1)) / QueryHeadsPerKVHead;
  };

  constexpr auto qk_descriptor = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, N, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<pv_descriptor, execution_simdgroup> pv;
  const auto key_tokens = [](device CacheElement *keys) __attribute__((always_inline)) {
    return tensor(keys, extents<int, D, N>(), array<int, 2>{1, D});
  };
  const auto page_weights = [](threadgroup half *weights) __attribute__((always_inline)) {
    return tensor(weights, extents<int, N, M>(), array<int, 2>{1, N});
  };
  const auto value_columns = [](device CacheElement *values) __attribute__((always_inline)) {
    return tensor(values, extents<int, N, 32>(), array<int, 2>{1, N});
  };
  // The output as it runs, from an earlier pass the part's state, read before
  // the codes below take its place in the slot.
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(page_weights(nullptr)), decltype(value_columns(nullptr)), float>();
  device float *state = reinterpret_cast<device float *>(slot);
  device float2 *state_statistics =
      reinterpret_cast<device float2 *>(statistics) +
      (part.slot / SPLASH_ATTENTION_CHUNK_CODE_SLOTS + split) * SplashChunkRows;
#pragma unroll
  for (ushort e = 0; e < M; e += Run) {
    const auto index = running.get_multidimensional_index(e);
    Few value(0.0f);
    if (part.resumes)
      value = *reinterpret_cast<device const Few *>(state + index[1] * D + simd_group * 32 + index[0]);
#pragma unroll
    for (ushort i = 0; i < Run; ++i)
      running[e + i] = value[i];
  }
  if (Int8Queries && part.resumes)
    threadgroup_barrier(mem_flags::mem_device);

  // The rows' queries, and each row's score scale in powers of two. A row past
  // the chunk's scores nothing.
  device bfloat *part_queries =
      queries + ((ulong(sequence.stage_row) + ulong(kv_head) * sequence.chunk_stride) * QueryHeadsPerKVHead +
                 part.first) * D;
  constexpr float ScoreScale = splash_attention_scale<HeadDim>() * SplashLog2E;
  device QueryElement *scored;
  if constexpr (Int8Queries) {
    constexpr ushort Quads = D / 128;
    scored = reinterpret_cast<device int8_t *>(slot);
    for (ushort row = simd_group; row < M; row += Pages) {
      device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(part_queries + row * D);
      bfloat4 query[Quads];
      float largest = 0.0f;
      bool finite = true;
#pragma unroll
      for (ushort q = 0; q < Quads; ++q) {
        query[q] = source[lane + 32 * q];
        const float4 value = abs(float4(query[q]));
        largest = max(largest, max(max(value.x, value.y), max(value.z, value.w)));
        finite = finite && !int8_activation_not_finite(query[q]);
      }
      const Int8Block block = int8_activation_block(simd_max(largest));
      device char4 *codes = reinterpret_cast<device char4 *>(scored + row * D);
#pragma unroll
      for (ushort q = 0; q < Quads; ++q)
        codes[lane + 32 * q] = char4(int8_activation_code(float4(query[q]), block.inverse));
      const float scale = as_type<float>(int8_activation_bits(block.scale, simd_all(finite)));
      if (lane == 0)
        scratch.scales[row] = row < part.active ? ScoreScale * scale : 0.0f;
    }
  } else {
    scored = part_queries;
    if (thread_index < M)
      scratch.scales[thread_index] = thread_index < part.active ? ScoreScale : 0.0f;
  }
  if (thread_index < M) {
    const float2 resumed = part.resumes ? state_statistics[thread_index] : float2(-INFINITY, 0.0f);
    scratch.reference[thread_index] = resumed.x;
    scratch.sums[thread_index] = resumed.y;
  }
  if (thread_index == 0)
    atomic_store_explicit(&scratch.raised, part.resumes ? 0u : ~0u, memory_order_relaxed);
  threadgroup_barrier(Int8Queries ? mem_flags::mem_threadgroup | mem_flags::mem_device : mem_flags::mem_threadgroup);

  auto query_rows = tensor(scored, extents<int, D, M>(), array<int, 2>{1, D});
  device const SplashKvPage *page_table = splash_attention_page_table(page_tables, params, s);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(params.kv, kv_head);
  const SplashAttentionWholePages whole = splash_attention_whole_pages<Window>(
      part.first_position, part.last_position - part.first_position + 1, false, 0);
  // One step, a page a simdgroup from page `first` on, and whether it added
  // its pages: a step one of whose weights passed the limit adds none, and runs
  // again with `raise`. A plain step takes whole pages, each held and seen by
  // every row, and raises nothing. With every step the general one a chunk took
  // 1.4% longer on average on a 16-core M5 Pro and 0.9% on a 10-core M4 (1 to
  // 2,048 rows of the 35B's shape), at most 4%.
  const auto step = [&](uint first, bool raise, auto general) __attribute__((always_inline)) {
    constexpr bool General = decltype(general)::value;
    const uint page = first + simd_group;
    const bool held = !General || page < page_end;
    SplashKvPageTensors<CacheElement> tensors{};
    auto scores = qk.template get_destination_cooperative_tensor<
        decltype(query_rows), decltype(key_tokens(nullptr)), Score>();
    if (held) {
      tensors = addressing.page(page_table[page]);
      auto keys = key_tokens(tensors.keys);
      qk.run(query_rows, keys, scores);
    }
    // The step before's weights are read: this step's may take their place.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The scales of the keys or values of run j of the lane's columns.
    const auto token_scales = [&](device const float *scales, ushort j) __attribute__((always_inline)) {
      if constexpr (Quantized)
        return *reinterpret_cast<device const Few *>(scales + x + Stride * j);
      else
        return Few(1.0f);
    };
    // Run j of the lane's scores of its row r, the part's row `row`, times
    // their keys' scales, plus `offset`, in powers of two.
    const auto scaled = [&](ushort row, ushort r, ushort j, Few scales, Few offset) __attribute__((always_inline)) {
      Few raw;
#pragma unroll
      for (ushort i = 0; i < Run; ++i)
        raw[i] = float(scores[Lanes::element(r, j) + i]);
      return fma(raw, scales * scratch.scales[row], offset);
    };
    // The tokens of run j row `row` sees.
    const auto seen = [&](ushort row, ushort j) __attribute__((always_inline)) {
      const uint last = position(row), start = splash_attention_window_start<Window>(last);
      vec<bool, Run> result;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const uint token = page * N + x + Stride * j + i;
        result[i] = token - start <= last - start;
      }
      return result;
    };
    if constexpr (General) {
      if (raise) {
        // A reference for each row that takes one, from the step's largest
        // weight of it.
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8 * r;
          float largest = -INFINITY;
          if (held)
#pragma unroll
            for (ushort j = 0; j < Runs; ++j) {
              const Few values = max(token_scales(tensors.value_scales, j), Few(SplashChunkLeastValueScale));
              const Few keys = token_scales(tensors.key_scales, j);
              const Few score = select(Few(-INFINITY), scaled(row, r, j, keys, log2(values)), seen(row, j));
#pragma unroll
              for (ushort i = 0; i < Run; ++i)
                largest = max(largest, score[i]);
            }
          largest = splash_lane_row_max(largest);
          if (x == 0)
            scratch.reduced[simd_group * M + row] = largest - SplashChunkHead;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index < M) {
          const float before = scratch.reference[thread_index];
          float largest = before;
          if ((atomic_load_explicit(&scratch.raised, memory_order_relaxed) >> thread_index) & 1u)
#pragma unroll
            for (ushort p = 0; p < Pages; ++p)
              largest = max(largest, scratch.reduced[p * M + thread_index]);
          const float rescale = largest == before ? 1.0f : before == -INFINITY ? 0.0f : fast::exp2(before - largest);
          scratch.reference[thread_index] = largest;
          scratch.rescale[thread_index] = rescale;
          scratch.sums[thread_index] *= rescale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index == 0)
          atomic_store_explicit(&scratch.raised, 0u, memory_order_relaxed);
#pragma unroll
        for (ushort e = 0; e < M; ++e)
          running[e] *= scratch.rescale[running.get_multidimensional_index(e)[1]];
      }
    }
    // A row's weights summed, and the largest value scale among the tokens it
    // sees: all of a plain step's, and of a general one's its own, so that no
    // token past its end moves its bits.
    float added[OwnRows], largest_scale[General ? OwnRows : 1];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      added[r] = 0.0f;
      largest_scale[General ? r : 0] = Quantized ? 0.0f : 1.0f;
    }
    if (held) {
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const Few keys = token_scales(tensors.key_scales, j), values = token_scales(tensors.value_scales, j);
        if constexpr (Quantized && !General)
#pragma unroll
          for (ushort i = 0; i < Run; ++i)
            largest_scale[0] = max(largest_scale[0], values[i]);
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8 * r;
          Few weight = fast::exp2(scaled(row, r, j, keys, Few(-scratch.reference[row])));
          vec<half, Run> weighted = vec<half, Run>(weight * values);
          if constexpr (General) {
            const vec<bool, Run> visible = seen(row, j);
            weight = select(Few(0.0f), weight, visible);
            // A token a row does not see weighs nothing whatever its scales
            // hold, a NaN of a request before too: by its bits, as fast math
            // may take 0 x NaN for 0.
            weighted = as_type<vec<half, Run>>(
                select(vec<ushort, Run>(0), as_type<vec<ushort, Run>>(weighted), visible));
            if constexpr (Quantized)
#pragma unroll
              for (ushort i = 0; i < Run; ++i)
                largest_scale[r] = max(largest_scale[r], visible[i] ? values[i] : 0.0f);
          }
#pragma unroll
          for (ushort i = 0; i < Run; ++i)
            added[r] += weight[i];
          *reinterpret_cast<threadgroup vec<half, Run> *>(
              scratch.weights + (simd_group * M + row) * N + Stride * j + x) = weighted;
        }
      }
      if (!raise)
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r)
          if (added[r] * largest_scale[General ? r : 0] >= SplashChunkMostWeight)
            atomic_fetch_or_explicit(&scratch.raised, 1u << (y + 8 * r), memory_order_relaxed);
    }
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const float sum = splash_lane_row_sum(added[r]);
      if (x == 0)
        scratch.reduced[simd_group * M + y + 8 * r] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && atomic_load_explicit(&scratch.raised, memory_order_relaxed))
      return false;
    if (thread_index < M) {
      float sum = scratch.sums[thread_index];
#pragma unroll
      for (ushort p = 0; p < Pages; ++p)
        sum += scratch.reduced[p * M + thread_index];
      scratch.sums[thread_index] = sum;
    }
#pragma unroll
    for (ushort p = 0; p < Pages; ++p) {
      if (General && first + p >= page_end)
        break;
      auto weights = page_weights(scratch.weights + p * M * N);
      auto values = value_columns(addressing.page(page_table[first + p]).values + simd_group * 32 * N);
      pv.run(weights, values, running);
    }
    return true;
  };
  // The first step sets every row's reference, which a later pass goes on from.
  const uint plain_begin = max(whole.begin, page_begin), plain_end = min(whole.end, page_end);
  bool raise = !part.resumes;
  for (uint first = page_begin; first < page_end;) {
    const bool plain = !raise && first >= plain_begin && first + Pages <= plain_end;
    raise = !(plain ? step(first, false, false_type()) : step(first, raise, true_type()));
    if (!raise)
      first += Pages;
  }

  // Below, partials take the codes' place, which no simdgroup then still reads.
  if (Int8Queries)
    threadgroup_barrier(mem_flags::mem_device);
  if (thread_index < M) {
    // The statistics' maximum, in the scores' natural units.
    const float sum = scratch.sums[thread_index], maximum = scratch.reference[thread_index] / SplashLog2E;
    if (part.pauses) {
      state_statistics[thread_index] = float2(scratch.reference[thread_index], sum);
    } else if (part.writes_rows) {
      // The row's weight and denominator beside its sink, as the reduce's.
      float weight = 1.0f, denominator = sum;
      if constexpr (sizeof...(Sinks) != 0) {
        const float sink = splash_row_sink<QueryHeadsPerKVHead>(
            part.first + thread_index, splash_group_sinks<QueryHeadsPerKVHead>(kv_head, sinks)...);
        const float row_maximum = max(maximum, sink);
        weight = fast::exp(maximum - row_maximum);
        denominator = weight * sum + fast::exp(sink - row_maximum);
      }
      scratch.scales[thread_index] = weight;
      scratch.rescale[thread_index] = denominator;
    } else {
      state_statistics[thread_index] = float2(maximum, sum);
    }
  }
  if (!part.writes_rows || part.pauses) {
#pragma unroll
    for (ushort e = 0; e < M; e += Run) {
      const auto index = running.get_multidimensional_index(e);
      Few value;
#pragma unroll
      for (ushort i = 0; i < Run; ++i)
        value[i] = running[e + i];
      *reinterpret_cast<device Few *>(state + index[1] * D + simd_group * 32 + index[0]) = value;
    }
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort e = 0; e < M; e += Run) {
    const auto index = running.get_multidimensional_index(e);
    const uint row = index[1], fused = part.first + row;
    if (row >= part.active)
      continue;
    const SplashAttentionOutput output = splash_attention_output(params, s, rows, fused / QueryHeadsPerKVHead);
    if (!output.writes)
      continue;
    const uint head = kv_head * QueryHeadsPerKVHead + fused % QueryHeadsPerKVHead;
    const uint column = simd_group * 32 + index[0];
    const float weight = scratch.scales[row], denominator = scratch.rescale[row];
    vec<bfloat, Run> value;
#pragma unroll
    for (ushort i = 0; i < Run; ++i)
      value[i] = bfloat(denominator > 0.0f ? weight * running[e + i] / denominator : 0.0f);
    if constexpr (Gated) {
      constexpr uint PackedStride = (QHeads * 2 + 2 * KVHeads) * HeadDim;
      const vec<bfloat, Run> gates = *reinterpret_cast<device const vec<bfloat, Run> *>(
          packed_qkv + output.packed * PackedStride + (head * 2 + 1) * HeadDim + column);
#pragma unroll
      for (ushort i = 0; i < Run; ++i)
        value[i] = bfloat(float(value[i]) * splash_sigmoid(float(gates[i])));
    }
    *reinterpret_cast<device vec<bfloat, Run> *>(hidden + (output.output * QHeads + head) * HeadDim + column) = value;
  }
}

// The split of a chunk's dispatch: the KV head, part and split of threadgroup
// `group` (metal/abi/PagedAttention.h), which count the parts of a KV head
// first, then the KV heads, then the splits. Each part reads all its split's
// pages, so a chunk after a long history asks for far more than the memory
// gives unless the threadgroups that run at once read the same pages, out of
// the GPU's caches: those beside each other are parts of one KV head. With the
// KV heads of each part in turn the 27B's 2,048 rows after 32K tokens took a
// 12-core M6 129 ms against 76, and its 56 rows after 128K, in six splits over
// BF16 pages, 29.5 against 12.6.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, typename CacheElement,
          bool Int8Queries, class... Sinks>
inline void splash_attention_chunk_phase(
    device bfloat *queries, device float *partials, device float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, constant SplashAttentionChunkParams &chunk,
    constant ulong *page_tables, threadgroup SplashChunkScratch<HeadDim> &scratch, uint group, ushort lane,
    ushort simd_group, Sinks... sinks) {
  constant SplashAttentionParams &params = chunk.attention;
  const uint s = chunk.place_sequence[(group / KVHeads) >> chunk.entry_shift];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint parts = splash_chunk_parts<QueryHeadsPerKVHead>(params, sequence);
  const uint index = group - sequence.first_tile * KVHeads, split = index / (parts * KVHeads);
  const uint place = index % (parts * KVHeads), kv_head = place / parts;
  const SplashChunkPart part =
      splash_chunk_part<KVHeads, QueryHeadsPerKVHead, Window>(chunk, s, rows, kv_head, place % parts);
  if (!part.active || split >= part.written)
    return;
  splash_attention_chunk_split<KVHeads, QueryHeadsPerKVHead, HeadDim, Window, Gated, CacheElement, Int8Queries>(
      queries, partials, statistics, packed_qkv, hidden, chunk, page_tables, s, rows, kv_head, part, split, scratch,
      lane, simd_group, sinks...);
}

// The reduce of sequence chunk.sequence of the dispatch, whose parts left
// partials: a threadgroup of HeadDim threads per KV head and fused row of the
// sequence's, or with last_rows of its last row's alone, which combines the
// splits of the row's part and writes the row as the out-projection's input,
// as splash_attention_reduce_phase.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint Window, bool Gated, class... Sinks>
inline void splash_attention_chunk_reduce_phase(
    device const float *partials, device const float *statistics, device const bfloat *packed_qkv,
    device bfloat *hidden, device const SplashLaneRows *layout, constant SplashAttentionChunkParams &chunk,
    uint3 group, uint thread_index, threadgroup float2 *weights, threadgroup float *group_values, Sinks... sinks) {
  constant SplashAttentionParams &params = chunk.attention;
  const uint s = chunk.sequence;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint kv_head = group.x;
  const uint fused = group.y + (params.last_rows && rows.rows ? (rows.rows - 1) * QueryHeadsPerKVHead : 0);
  const SplashChunkPart part = splash_chunk_part<KVHeads, QueryHeadsPerKVHead, Window>(
      chunk, s, rows, kv_head, params.last_rows ? 0 : fused / SplashChunkRows);
  const uint row = fused - part.first;
  if (row >= part.active || thread_index >= HeadDim)
    return;
  const SplashAttentionOutput output = splash_attention_output(params, s, rows, fused / QueryHeadsPerKVHead);
  const uint head = kv_head * QueryHeadsPerKVHead + fused % QueryHeadsPerKVHead;
  // To the combine a part is a tile of SplashChunkRows rows of one query head,
  // whose sink is this row's, and a row not written one past its active rows.
  const bfloat value = splash_attention_combine_splits<1, SplashChunkRows, HeadDim>(
      partials, statistics, output.writes ? SplashChunkRows : 0, part.written,
      part.slot / SPLASH_ATTENTION_CHUNK_CODE_SLOTS, row, thread_index, weights, group_values, (sinks + head)...);
  splash_attention_output_row<KVHeads * QueryHeadsPerKVHead, KVHeads, HeadDim, Gated, false>(
      value, packed_qkv, hidden, nullptr, nullptr, output.packed, output.output, head, thread_index, output.writes,
      nullptr);
}
