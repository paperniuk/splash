#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/HyperConnection.h, the Qwen4 architecture's:
// model/Qwen4Exp.hpp). The residual streams are fp32 [rows][streams][hidden];
// the projections between these kernels read and write bf16 rows.

// Writes the lane's two values of span `span` of row `row` into the row's
// 8-row tile of the Table16 table the register-tile projection reading the
// rows takes (gguf_sg::Table16, as decode_linear_gguf_prepare writes it).
// Table is gguf_sg::Table16, or Table16F on Apple7/8, whose projections read
// an fp32 table.
template <class Table>
inline void hyper_table16_write(device typename Table::Elem *table, device float *sums, uint width, uint span,
                                uint row, uint lane, bfloat a, bfloat b) {
  Table::write(table + ulong(row / gguf_sg::kRows) * width * gguf_sg::kRows,
               sums + ulong(row / gguf_sg::kRows) * Table::sums_per_tile(width), width, span, row % gguf_sg::kRows,
               lane, a, b);
}

// The first mix step of a row: each stream's RMS norm times the mix's norm
// weights (the GGUF stores 1 + w) into bf16 rows of streams * hidden, and, when
// it injects, the injection weights 2 sigmoid(inject(normalized) / streams) of
// the block's output into each stream. Its kernels are compiled for kStreams
// streams of kNormHidden values, a kernel pair for each width of
// HYPER_CONNECTION_NORM_WIDTHS, as a thread holds kNormValues of each stream.
// Each takes every load of a pass before the pass's arithmetic: at decode's few
// rows, a threadgroup per row that waits on each load in turn runs
// latency-bound. The two sum alike, so a row's output and weights are bit for
// bit the same whichever of them runs it. They write no table: a register-tile
// down projection prepares its own (decode_linear_gguf_prepare, a simdgroup per
// span and row over the whole GPU). A threadgroup per row writing its row's
// table stores two bytes at a time into a lane's eight-row tiles from one core,
// which costs 1.5 to 5.2 us per mix more than the plain norm and that
// preparation.
//
// A combining pair (kCombines, hyper_connection_combine_norm_*) first adds the
// block output before the mix into the streams, as hyper_connection_combine
// does, by the injection weights the mix before wrote, and stores the streams
// it then normalizes: a combine of its own took 2.2 us a mix at 16 rows on a
// 16-core M5 Pro, nearly all of it its dispatch. A row's threads read those
// weights before any of them writes the mix's own.

// A stream value after the combine of a block's output `branch` by the
// stream's injection weight.
inline float hyper_combined(float x, float branch, float weight) { return x + branch * weight; }

// Prefill's rows, and a mix that injects nothing: a threadgroup of
// kRowThreads threads per row; each thread holds its values of every stream.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_loaded_row(device float *streams, device const float *norm, device const float *inject,
                                  device bfloat *normalized, device float *weights, device const bfloat *branch,
                                  constant HyperConnectionParams &p, uint row, uint tid, uint lane, uint sg,
                                  threadgroup float *scratch) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  float xs[kStreams][kNormValues];
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) xs[s][i] = x[s * kNormHidden + tid + i * kRowThreads];
  if (kCombines) {
    float b[kNormValues], w[kStreams];
    for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
    for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
    for (uint s = 0; s < kStreams; ++s)
      for (uint i = 0; i < kNormValues; ++i) {
        xs[s][i] = hyper_combined(xs[s][i], b[i], w[s]);
        x[s * kNormHidden + tid + i * kRowThreads] = xs[s][i];
      }
  }
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) sums[s] += xs[s][i] * xs[s][i];
  reduce_streams(sums, kStreams, scratch, lane, sg);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device bfloat *out = normalized + ulong(row) * width;
  for (uint s = 0; s < kStreams; ++s) {
    float ns[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) ns[i] = norm[s * kNormHidden + tid + i * kRowThreads];
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = s * kNormHidden + tid + i * kRowThreads;
      const float v = xs[s][i] * scale[s] * ns[i];
      out[c] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j) dots[j] += inject[ulong(j) * width + c] * v;
    }
  }
  if (!p.inject) return;
  reduce_streams(dots, kStreams, scratch, lane, sg);
  if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
}

// Decode's rows of an injecting mix: a threadgroup of
// HYPER_CONNECTION_NORM_QUARTER_THREADS threads per row, whose quarter q stands for the
// loaded row's threadgroup in stream q's sum and in injection weight q's dot:
// each of its threads sums its values of stream q, then runs injection dot q
// over every stream's values in order, and writes stream q's normalized
// values. Combining, each thread stores its values of stream q, which the
// dots of every quarter read once the threadgroup's stores are in memory.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_quarter_row(device float *streams, device const float *norm, device const float *inject,
                                   device bfloat *normalized, device float *weights, device const bfloat *branch,
                                   constant HyperConnectionParams &p, uint row, uint thread_id, uint lane,
                                   uint simdgroup, threadgroup float *scratch, threadgroup float *scales) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  float mine[kNormValues];
  for (uint i = 0; i < kNormValues; ++i) mine[i] = x[q * kNormHidden + tid + i * kRowThreads];
  if (kCombines) {
    float b[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
    const float w = weights[row * kStreams + q];
    for (uint i = 0; i < kNormValues; ++i) {
      mine[i] = hyper_combined(mine[i], b[i], w);
      x[q * kNormHidden + tid + i * kRowThreads] = mine[i];
    }
  }
  float sum = 0.0f;
  for (uint i = 0; i < kNormValues; ++i) sum += mine[i] * mine[i];
  // The threadgroup's simdgroup `simdgroup` is quarter q's simdgroup
  // simdgroup % kSimdgroups.
  sum = simd_sum(sum);
  if (lane == 0) scratch[simdgroup] = sum;
  if (kCombines) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    scales[q] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *out = normalized + ulong(row) * width;
  float dot = 0.0f;
  if (!p.inject) {
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = q * kNormHidden + tid + i * kRowThreads;
      out[c] = bfloat(mine[i] * scales[q] * norm[c]);
    }
  } else {
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = scales[s];
      float xv[kNormValues], ns[kNormValues], ws[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        xv[i] = x[c];
        ns[i] = norm[c];
        ws[i] = w[c];
      }
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        const float v = xv[i] * scale * ns[i];
        if (s == q) out[c] = bfloat(v);
        dot += ws[i] * v;
      }
    }
  }
  if (!p.inject) return;
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
}

// On Apple7/8 the quarters reload their values to fit the register budget.
// The staged variant works out each
// stream's values once instead of in every quarter: stream s's quarter leaves
// them in threadgroup memory, kStagedStreams streams at a time (all four would
// be 40 KB at 2560 values, over the 32 KB a threadgroup has at any of the
// widths), where each quarter's thread tid reads the values at its own
// positions. The dots run in the same order, so both kernels' outputs are bit
// for bit the same. Combining, stream q's quarter first adds the branch into
// its values and stores them, as hyper_norm_quarter_row does, and every later
// read of the streams comes after the threadgroup's stores are in memory.
constant constexpr uint kStagedStreams = 2;
template <uint kNormHidden, bool Staged, bool kCombines>
inline void hyper_norm_quarter_mma_row(device float *streams, device const float *norm,
                                   device const float *inject, device bfloat *normalized,
                                   device float *weights, device const bfloat *branch,
                                   constant HyperConnectionParams &p, uint row,
                                   uint thread_id, uint lane, uint simdgroup, threadgroup float *scratch,
                                   threadgroup float *scales, threadgroup float *staged) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  if constexpr (Staged) {
    static_assert(kStreams == 2 * kStagedStreams, "two staged passes cover the four streams");
    float mine[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) mine[i] = x[q * kNormHidden + tid + i * kRowThreads];
    if (kCombines) {
      float b[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
      const float w_q = weights[row * kStreams + q];
      for (uint i = 0; i < kNormValues; ++i) {
        mine[i] = hyper_combined(mine[i], b[i], w_q);
        x[q * kNormHidden + tid + i * kRowThreads] = mine[i];
      }
    }
    float sum = 0.0f;
    for (uint i = 0; i < kNormValues; ++i) sum += mine[i] * mine[i];
    sum = simd_sum(sum);
    if (lane == 0) scratch[simdgroup] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale_q = 0.0f;
    if (lane == 0) {
      float total = 0.0f;
      for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
      scale_q = rsqrt(total / kNormHidden + kRmsEpsilon);
    }
    scale_q = simd_broadcast_first(scale_q);
    device bfloat *out = normalized + ulong(row) * width;
    float ns[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) ns[i] = norm[q * kNormHidden + tid + i * kRowThreads];
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = q * kNormHidden + tid + i * kRowThreads;
      mine[i] = mine[i] * scale_q * ns[i];
      out[c] = bfloat(mine[i]);
    }
    if (!p.inject) return;
    if (q < kStagedStreams) {
      threadgroup float *values = staged + q * kNormHidden;
      for (uint i = 0; i < kNormValues; ++i) values[tid + i * kRowThreads] = mine[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *w = inject + ulong(q) * width;
    float dot = 0.0f;
    for (uint s = 0; s < kStagedStreams; ++s) {
      threadgroup const float *values = staged + s * kNormHidden;
      float ws[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) ws[i] = w[s * kNormHidden + tid + i * kRowThreads];
      for (uint i = 0; i < kNormValues; ++i) dot += ws[i] * values[tid + i * kRowThreads];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q >= kStagedStreams) {
      threadgroup float *values = staged + (q - kStagedStreams) * kNormHidden;
      for (uint i = 0; i < kNormValues; ++i) values[tid + i * kRowThreads] = mine[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = kStagedStreams; s < kStreams; ++s) {
      threadgroup const float *values = staged + (s - kStagedStreams) * kNormHidden;
      float ws[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) ws[i] = w[s * kNormHidden + tid + i * kRowThreads];
      for (uint i = 0; i < kNormValues; ++i) dot += ws[i] * values[tid + i * kRowThreads];
    }
    dot = simd_sum(dot);
    if (lane == 0) scratch[simdgroup] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
    return;
  }
  // Values are read again where they are used rather than held across the
  // barriers: held, they cap the kernel below its threads on Apple7/8 (896 on
  // an M1 Max). The arithmetic and its order are unchanged.
  float sum = 0.0f;
  const float w_q = kCombines ? weights[row * kStreams + q] : 0.0f;
  for (uint i = 0; i < kNormValues; ++i) {
    const uint c = q * kNormHidden + tid + i * kRowThreads;
    float value = x[c];
    if (kCombines) {
      value = hyper_combined(value, float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]), w_q);
      x[c] = value;
    }
    sum += value * value;
  }
  // The threadgroup's simdgroup `simdgroup` is quarter q's simdgroup
  // simdgroup % kSimdgroups.
  sum = simd_sum(sum);
  if (lane == 0) scratch[simdgroup] = sum;
  if (kCombines && !Staged) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    scales[q] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *out = normalized + ulong(row) * width;
  float dot = 0.0f;
  if (!p.inject) {
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = q * kNormHidden + tid + i * kRowThreads;
      out[c] = bfloat(x[c] * scales[q] * norm[c]);
    }
  } else if constexpr (Staged) {
    device const float *w = inject + ulong(q) * width;
    for (uint first = 0; first < kStreams; first += kStagedStreams) {
      if (q - first < kStagedStreams) {
        threadgroup float *values = staged + (q - first) * kNormHidden;
        for (uint i = 0; i < kNormValues; ++i) {
          const uint c = q * kNormHidden + tid + i * kRowThreads;
          const float v = x[c] * scales[q] * norm[c];
          out[c] = bfloat(v);
          values[tid + i * kRowThreads] = v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint s = first; s < first + kStagedStreams; ++s) {
        threadgroup const float *values = staged + (s - first) * kNormHidden;
        for (uint i = 0; i < kNormValues; ++i)
          dot += w[s * kNormHidden + tid + i * kRowThreads] * values[tid + i * kRowThreads];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = scales[s];
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        const float v = x[c] * scale * norm[c];
        if (s == q) out[c] = bfloat(v);
        dot += w[c] * v;
      }
    }
  }
  if (!p.inject) return;
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
}

// Bindings: the streams, the norm, the injection weights, the normalized
// rows, the mix's weights (combining, the mix before's until it writes its
// own) and the branch a combining pair adds (any buffer for the rest).
#define HYPER_NORM_ARGUMENTS                                                                                     \
  device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                                  \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]]

#define HYPER_NORM_KERNEL_PAIR(name, hidden, combines)                                                          \
  kernel void name##_loaded_##hidden(                                                                             \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    hyper_norm_loaded_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row, tid,      \
                                            lane, sg, scratch);                                                   \
  }                                                                                                               \
  kernel void name##_quarters_##hidden(                                                                           \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup float scratch[kStreams * kSimdgroups];                                                            \
    threadgroup float scales[kStreams];                                                                           \
    hyper_norm_quarter_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row,          \
                                             thread_id, lane, simdgroup, scratch, scales);                        \
  }
#define HYPER_NORM_KERNELS(hidden)                                                                              \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_norm, hidden, false)                                                  \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_combine_norm, hidden, true)

// The quarters' Apple7/8 tiles, compiled for each width of
// HYPER_CONNECTION_NORM_WIDTHS alongside the pairs above, each plain and
// combining (addNorm runs one at an injecting mix of the quarters' rows;
// ops::ExecutionPlans::hyperNormTile picks the tile): quarters_mma reloads
// every value where it is used, which leaves the 1024 threads within the
// registers; staged additionally works out each stream's normalized values
// once, kStagedStreams of them at a time in threadgroup memory
// (kStagedStreams * the width * 4 bytes plus the same scratch and scales,
// within the 32 KB an Apple7/8 threadgroup has at any of the widths). Both sum
// in quarters' order, so their outputs are bit for bit the same as quarters'.
#define HYPER_NORM_TILED_PAIR(name, hidden, combines)                                                                 \
  [[max_total_threads_per_threadgroup(HYPER_CONNECTION_NORM_QUARTER_THREADS)]]                                        \
  kernel void name##_quarters_mma_##hidden(                                                                           \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                          \
      uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float scratch[kStreams * kSimdgroups];                                                                \
    threadgroup float scales[kStreams];                                                                               \
    hyper_norm_quarter_mma_row<hidden, false, combines>(streams, norm, inject, normalized, weights, branch, p,        \
                                                        row, thread_id, lane, simdgroup, scratch, scales, nullptr);   \
  }                                                                                                                   \
  [[max_total_threads_per_threadgroup(HYPER_CONNECTION_NORM_QUARTER_THREADS)]]                                        \
  kernel void name##_staged_##hidden(                                                                                 \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                          \
      uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float scratch[kStreams * kSimdgroups];                                                                \
    threadgroup float scales[kStreams];                                                                               \
    threadgroup float staged[kStagedStreams * hidden];                                                                \
    hyper_norm_quarter_mma_row<hidden, true, combines>(streams, norm, inject, normalized, weights, branch, p,         \
                                                       row, thread_id, lane, simdgroup, scratch, scales, staged);     \
  }
#define HYPER_NORM_TILED_KERNELS(hidden)                                                                              \
  HYPER_NORM_TILED_PAIR(hyper_connection_norm, hidden, false)                                                         \
  HYPER_NORM_TILED_PAIR(hyper_connection_combine_norm, hidden, true)

HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_KERNELS)
HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_TILED_KERNELS)

#undef HYPER_NORM_TILED_KERNELS
#undef HYPER_NORM_TILED_PAIR
#undef HYPER_NORM_KERNELS
#undef HYPER_NORM_KERNEL_PAIR
#undef HYPER_NORM_ARGUMENTS

// silu(low / streams) of the mix's low-rank projection, in place, where its
// down projection's tile did not apply it (gguf_epilogue's EpHyperLow).
kernel void hyper_connection_low(device bfloat *low [[buffer(0)]],
                                 constant HyperConnectionParams &p [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank) return;
  low[index] = bfloat(splash_silu(float(low[index]) / p.streams));
}

// The same values into the up projection's table alone (a decode step's
// rows): a threadgroup per row, a simdgroup per 64-value span.
template <class Table>
inline void hyper_low_table(device const bfloat *low, device typename Table::Elem *table, device float *sums,
                            constant HyperConnectionParams &p, uint row, uint lane, uint sg) {
  if (row >= p.rows) return;
  device const bfloat *x = low + ulong(row) * p.rank;
  for (uint g = sg; g < p.rank / 64; g += kSimdgroups) {
    const uint k = g * 64 + 2 * lane;
    hyper_table16_write<Table>(table, sums, p.rank, g, row, lane, bfloat(splash_silu(float(x[k]) / p.streams)),
                               bfloat(splash_silu(float(x[k + 1]) / p.streams)));
  }
}

#define HYPER_LOW_TABLE(Name, Table, Inline)                                                                   \
  kernel void Name(device const bfloat *low [[buffer(0)]], device Table::Elem *table [[buffer(1)]],              \
                   device float *sums [[buffer(2)]], constant HyperConnectionParams &p [[buffer(3)]],             \
                   uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],           \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                                 \
    Inline hyper_low_table<Table>(low, table, sums, p, row, lane, sg);                                         \
  }
HYPER_LOW_TABLE(hyper_connection_low_table16, gguf_sg::Table16, [[clang::always_inline]])
HYPER_LOW_TABLE(hyper_connection_low_table16f, gguf_sg::Table16F, )
#undef HYPER_LOW_TABLE

// The block's input: the mean over the streams of the normalized streams
// gated by sigmoid of the mix's up projection.
kernel void hyper_connection_mix(device const bfloat *normalized [[buffer(0)]],
                                 device const bfloat *gate [[buffer(1)]],
                                 device bfloat *mixed [[buffer(2)]],
                                 constant HyperConnectionParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  mixed[ulong(row) * p.hidden + d] = bfloat(sum / p.streams);
}

// The mix with the next projection's table (a decode step's rows, hidden a
// multiple of the threadgroup): the threadgroup's 256 values are four
// 64-value spans, which its first four simdgroups write.
template <class Table>
inline void hyper_mix_table(device const bfloat *normalized, device const bfloat *gate, device bfloat *mixed,
                            device typename Table::Elem *table, device float *sums,
                            constant HyperConnectionParams &p, uint2 group, uint tid, uint lane, uint sg,
                            threadgroup bfloat *values) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  const bfloat value = bfloat(sum / p.streams);
  mixed[ulong(row) * p.hidden + d] = value;
  values[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= kRowThreads / 64) return;
  const uint k = sg * 64 + 2 * lane;
  hyper_table16_write<Table>(table, sums, p.hidden, group.y * (kRowThreads / 64) + sg, row, lane, values[k],
                             values[k + 1]);
}

#define HYPER_MIX_TABLE(Name, Table, Inline)                                                                   \
  kernel void Name(device const bfloat *normalized [[buffer(0)]], device const bfloat *gate [[buffer(1)]],       \
                   device bfloat *mixed [[buffer(2)]], device Table::Elem *table [[buffer(3)]],                  \
                   device float *sums [[buffer(4)]], constant HyperConnectionParams &p [[buffer(5)]],             \
                   uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {        \
    threadgroup bfloat values[kRowThreads];                                                                     \
    Inline hyper_mix_table<Table>(normalized, gate, mixed, table, sums, p, group, tid, lane, sg, values);      \
  }
HYPER_MIX_TABLE(hyper_connection_mix_table16, gguf_sg::Table16, [[clang::always_inline]])
HYPER_MIX_TABLE(hyper_connection_mix_table16f, gguf_sg::Table16F, )
#undef HYPER_MIX_TABLE

// Every stream plus the block's output scaled by the stream's injection weight.
kernel void hyper_connection_combine(device float *streams [[buffer(0)]],
                                     device const bfloat *branch [[buffer(1)]],
                                     device const float *weights [[buffer(2)]],
                                     constant HyperConnectionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] = hyper_combined(x[s * p.hidden], b, weights[row * p.streams + s]);
}

// The streams' start: every stream a copy of the token's embedding.
kernel void hyper_connection_init(device const bfloat *embedding [[buffer(0)]],
                                  device float *streams [[buffer(1)]],
                                  constant HyperConnectionParams &p [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float e = float(embedding[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) x[s * p.hidden] = e;
}

// The mean of each row's streams (bf16), at column p.column of row p.row + r
// of a destination of p.stride values: Qwen3.8-Flash-Next's capture of a
// layer's output, which its DFlash2 draft reads (DFlashDraftLayout's
// target_hidden_reduction).
kernel void hyper_connection_stream_mean(device const float *streams [[buffer(0)]],
                                         device bfloat *destination [[buffer(1)]],
                                         constant HyperStreamMeanParams &p [[buffer(2)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  device const float *x = streams + ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) sum += x[s * p.hidden];
  destination[ulong(p.row + row) * p.stride + p.column + d] = bfloat(sum / float(p.streams));
}
