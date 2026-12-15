// GGUF sparse MoE (ops::MoE over BlockMoeWeights) and the fp32 projection of
// GGUF float tensors, against fp64 references over GGML's dequantized weights
// (GgufFormatReference.hpp), through the production dispatch code.
// - Float projection, both tiles (fp32 simdgroup MMA, and the neural
//   accelerator on three exact bf16 parts per weight): every row count a
//   decode or prefill dispatch takes (with ragged tile tails), the router and
//   alpha/beta widths at K of whole and partial 64-input steps, bf16 and fp32
//   destinations at a column offset of a wider row; neighbours stay
//   untouched. BF16 weights (a router a GGUF stores so) give the outputs of
//   the F32 tensor of their values bit for bit, and so do the native rows of
//   every quantized format (an MLX checkpoint's quantized router) those of
//   the F32 values the gather decodes from them, as load-time widening wrote
//   them; their bf16 destination is refused. Two projections of one input
//   (the QSA indexer's query and key) share a dispatch when they share a tile
//   and each gives the outputs of its own dispatch bit for bit.
// - Float segments of a fused GGUF projection (Linear), the 35B's and the
//   27B's F32 alpha/beta widths, at the device's own GPU family and the
//   forced Apple9/10 families (and their register and neural accelerator
//   tiles) only where the device's family supports them: the quantized
//   segments' outputs unchanged, the padding past the segments unwritten.
// - MoE: every GGUF plan (the staged 8-, 32- and 64-row tiles; decode steps
//   and prefill chunks) for every format, gate, up and down in three formats
//   and the shared expert in three more, also with up in the gate's formats
//   (gate and up run in one pass); routes and weights against the fp64 router,
//   each pass inside the fp64 interval its numerics allow, the block's output,
//   a row's output bitwise equal at every lane count and chunk of one tile
//   where its routes run the same tile kinds (the staged expert passes run an
//   expert's only tile of at most GGUF_COLUMN_ROWS live rows on the column
//   tile; the rows so compared are counted) and at every repeat of a run (a
//   set's first plan also on fresh scratch, where every row must compare), the
//   output of the live tiles' grids bitwise that of every tile's with the gate
//   and up passes apart (gguf_moe_test.metal, on the down pass's expert tile;
//   a narrow step's, whose gate/up pass reads its rows in place, on the rows a
//   gather writes),
//   and the grouping: tiles as each expert's routes fill them, their rows
//   packed in tile order, every route's grouped row naming it back in a tile
//   of its expert, and the rows past the tiles' unwritten, though a last
//   tile's matmul reads them. A prefill chunk's every row on 64-row tiles
//   bitwise its row on 32-row tiles. Every expert pass is specialized to the
//   block's formats, which its dispatch's bound function constants must be.
//   Concentrated and skewed router loads on
//   the staged 32- and 64-row tiles of one format, at ragged row counts. A
//   decode step that routes its lanes' rows alone, no row of no lane, whether
//   its rows of no lane follow the lanes' or lie around them, every lane's row
//   bitwise the all-rows step's.
// - The router and the shared expert's slices are the build's
//   (ops::kCompiledMoeRoutings): softmax weights and one gated shared slice by
//   default; gguf-moe-sigmoid builds Flint's, sigmoid weights over the sum of
//   the top 6 and two ungated 512-wide slices of a 1024-wide shared expert,
//   each slice's passes against the fp64 products of its rows and column
//   window of the whole expert, on 8- and 32-row tiles alone: no 64-row
//   passes are compiled for two slices (ops::MoePlan refuses them).
// Streamed experts (model::ExpertStore) run in expert_store_test.mm.
// `gguf-moe METALLIB float-stress N` runs the native rows' check alone N
// times, on fresh rows each time, for a failure one run may not show. Run it
// as test-engine-metal runs the test, under shader validation, beside a
// second, unvalidated float-stress as load:
//   gguf-moe production-and-test.metallib float-stress 1000 &
//   MTL_SHADER_VALIDATION=1 gguf-moe production-and-test.metallib float-stress 20
//   kill %1
// With the simdgroup tile's fragment loop ended by a break (MMAs under a loop
// exit the compiler cannot prove uniform, kernels/shared/gguf_float.metal),
// one of a simdgroup's sums for the last fragment of native rows came out
// zero or another fragment's: 16 of 20 iterations failed so on an Apple11 GPU
// under macOS 27.0 beside the load (alone, far fewer or none), none of 20 on
// an Apple9 under macOS 26.6. With the fragment skipped instead, none failed.
#include "MoeStep.hpp"
#include "TestFiles.hpp"
#include "../../../runtime/metal/BackendInstrumentation.hpp"
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/ops/KernelSelection.hpp"
#include "../../../runtime/ops/Linear.hpp"
#include "../../../runtime/ops/MoE.hpp"
#include "GgufFormatReference.hpp"
#include "MoeExtents.hpp"
#include "MoeFixture.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/LoRA.h"
#include "metal/abi/MoE.h"
#include "ops/LaneRows.hpp"
#include "model/AdapterExecution.hpp"
#include "model/ModelFactory.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using splash::DeviceCapabilities;
using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::ComputeDispatch;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
using splash::ops::FloatOutput;
using splash::ops::FloatProjection;
using splash::ops::FloatTile;
using splash::ops::BlockExpertProjection;
using splash::ops::BlockMoeWeights;
using splash::ops::ExpertChunks;
using splash::ops::QuantizedSegment;
using splash::ops::MoE;
using splash::ops::MoeConfig;
using splash::ops::MoeGgufTile;
using splash::ops::MoeScratch;
using splash::ops::MoeExpertTile;
using splash::ops::MoePlan;
using splash::ops::MoeShape;
using splash::ops::LinearEpilogue;
using splash::ops::LinearMatrix;
using splash::ops::LinearPlan;
using splash::ops::LinearScratch;
using splash::ops::LinearScratchSize;
using splash::ops::Linear;
using splash::ops::PreparedInput;
using splash::ops::Projection;
using namespace gguf_reference;
using namespace moe_fixture;

// K = 1024 on the hidden side (16 spans, four 256-input coefficient units)
// and 512 on the intermediate side, as the 35B's experts.
// gguf-moe-e512 builds the test at Qwen3.8-Flash-Next's routing: 512
// experts, top 10, a 640-wide intermediate; gguf-moe-sigmoid at Flint's:
// 256 experts, top 6 by a sigmoid router, a 512-wide intermediate and a
// shared expert of two ungated slices, at hidden 256.
#ifndef GGUF_MOE_HIDDEN
#define GGUF_MOE_HIDDEN 1024
#define GGUF_MOE_INTERMEDIATE 512
#define GGUF_MOE_EXPERTS 16
#define GGUF_MOE_TOP_K 4
#endif
#ifndef GGUF_MOE_ROUTER
#define GGUF_MOE_ROUTER Softmax
#define GGUF_MOE_SHARED_SLICES 1
#define GGUF_MOE_SHARED_GATE true
#endif
// gguf-moe-biased builds a biased sigmoid router with a routing scale, no
// shared expert and the softcapped SwiGLU, at 128 experts, top 8, width 1152
// and hidden 2304.
#ifndef GGUF_MOE_SELECTION_BIAS
#define GGUF_MOE_SELECTION_BIAS false
#define GGUF_MOE_ROUTED_SCALE 1.0f
#define GGUF_MOE_GATE_SOFTCAP 0
#define GGUF_MOE_UP_SOFTCAP 0
#endif
constexpr uint32_t kHidden = GGUF_MOE_HIDDEN;
constexpr uint32_t kIntermediate = GGUF_MOE_INTERMEDIATE;
constexpr uint32_t kExperts = GGUF_MOE_EXPERTS;
constexpr uint32_t kTopK = GGUF_MOE_TOP_K;
constexpr uint32_t kSharedSlices = GGUF_MOE_SHARED_SLICES;
constexpr uint32_t kRoutes = kTopK + kSharedSlices;
constexpr MoeShape kShape{.hiddenSize = kHidden,
                          .experts = kExperts,
                          .expertsPerToken = kTopK,
                          .expertIntermediateSize = kIntermediate,
                          .router = splash::ops::MoeRouter::GGUF_MOE_ROUTER,
                          .sharedSlices = kSharedSlices,
                          .sharedGate = GGUF_MOE_SHARED_GATE,
                          .selectionBias = GGUF_MOE_SELECTION_BIAS,
                          .routedScale = GGUF_MOE_ROUTED_SCALE,
                          .gateSoftcap = GGUF_MOE_GATE_SOFTCAP,
                          .upSoftcap = GGUF_MOE_UP_SOFTCAP};
static_assert(kShape.valid(), "the test's routing is compiled");
// The 64-row passes are compiled for a routing of one shared slice or none
// (ops::MoePlan refuses two slices 64-row tiles): gguf-moe-sigmoid runs 8- and
// 32-row tiles alone.
constexpr bool kWideTiles = kSharedSlices != 2;
// The floor chunk's slots and each elastic chunk's but the last in the tests
// of chunked experts: neither a power of two, the floor of other slots than
// an elastic chunk, two elastic chunks or more, and the last holds fewer.
constexpr uint32_t kMultiChunkFloorSlots = kExperts / 3 + 1;
constexpr uint32_t kMultiChunkSlots = kExperts / 6 + 1;
static_assert(kMultiChunkFloorSlots != kMultiChunkSlots && (kExperts - kMultiChunkFloorSlots) % kMultiChunkSlots &&
                  (kExperts - kMultiChunkFloorSlots) / kMultiChunkSlots >= 2,
              "the floor differs from an elastic chunk, and the elastic chunks end in a partial one");

[[noreturn]] void fail(const std::string &message) {
  std::cerr << "FAIL: " << message << '\n';
  std::exit(1);
}

void require(bool condition, const std::string &message) {
  if (!condition) fail(message);
}

double silu(double value) { return value / (1.0 + std::exp(-value)); }
// Where silu has its minimum (silu' = 0).
constexpr double kSiluArgmin = -1.2784645427610738;
// The routing's activation of an up value u and a gate value g: the up
// factor (u, or c tanh(u / c), monotonic) times the gate factor (silu(g), or
// c tanh(g / c) sigmoid(g)), whose minimum lies at kGateArgmin.
double upFactor(double u) {
  return kShape.upSoftcap ? kShape.upSoftcap * std::tanh(u / kShape.upSoftcap) : u;
}
double gateFactor(double g) {
  return kShape.gateSoftcap ? kShape.gateSoftcap * std::tanh(g / kShape.gateSoftcap) / (1.0 + std::exp(-g)) : silu(g);
}
// Found by ternary search; at a gate softcap of 4.
constexpr double kGateArgmin = GGUF_MOE_GATE_SOFTCAP == 4 ? -1.218755728162627 : kSiluArgmin;
static_assert(GGUF_MOE_GATE_SOFTCAP == 0 || GGUF_MOE_GATE_SOFTCAP == 4, "the gate factor's minimum is known");

// fp32 accumulation of n exact products: at most n u sum |x w| (u = 2^-24).
// The simdgroup float tile adds K products, the neural accelerator tile the
// 3 K products of the weights' bf16 parts.
double floatBound(const Dot &d, uint32_t K, FloatTile tile = FloatTile::Simdgroup) {
  return std::ldexp(d.magnitude * K * (tile == FloatTile::NeuralAccelerator ? 3 : 1), -24) + 1e-30;
}

bool inside(float got, double exact, double bound) {
  return got >= bf16(exact - bound) && got <= bf16(exact + bound);
}

// Apple7/8 run the staged MoE plans on their MMA kernels (MoeGgufTile::Mma,
// kernels/shared/moe_gguf_mma.metal), and neither the register nor the neural
// accelerator tiles, whose MPP matmuls run far below their MMA rate.
bool mmaTiles(const MetalBackend &backend) { return backend.capabilities().appleGpuFamily < 9; }
MoeGgufTile moeTile(const MetalBackend &backend) { return mmaTiles(backend) ? MoeGgufTile::Mma : MoeGgufTile::Staged; }
MoeConfig moeConfig(const MetalBackend &backend, MoeExpertTile tile) {
  return MoeConfig{.expertTile = tile, .ggufTile = moeTile(backend)};
}
std::vector<FloatTile> floatTiles(const MetalBackend &backend) {
  return mmaTiles(backend) ? std::vector<FloatTile>{FloatTile::Simdgroup}
                           : std::vector<FloatTile>{FloatTile::Simdgroup, FloatTile::NeuralAccelerator};
}

// ---------------------------------------------------------------- float projection
// The input holds exactly the dispatch's rows, so a tile reading past them
// would fail shader validation. The simdgroup tile reads K in steps of 64
// inputs, zeros past a row's end: K = 96 and 2080 end in part of a step, and
// K = 96 leaves six of its eight K parts without one.
int floatProjection(MetalBackend &backend) {
  int failures = 0;
  for (const uint32_t K : {96u, 512u, 2048u, 2080u})
    for (const uint32_t N : {16u, 64u, 256u}) {
      const Tensor w = floating(backend, N, K, 0.05f);
      for (const FloatTile tile : floatTiles(backend)) {
        const bool accelerator = tile == FloatTile::NeuralAccelerator;
        double worst = 0, sum = 0;
        size_t outputs = 0;
        int tileFailures = 0;
        for (const uint32_t rows : {1u, 7u, 8u, 16u, 24u, 32u, 33u, 80u, 263u, 2048u}) {
          if (rows == 2048 && (K != 2048 || N != 256)) continue;   // the router's prefill width
          if (accelerator && rows < 16) continue;
          const std::vector<float> x = activations(uint64_t{rows} * K);
          const MetalBuffer input = bfloatBuffer(backend, x, "float-input");
          for (const FloatOutput type : {FloatOutput::BFloat16, FloatOutput::Float32}) {
            // A destination row of N + 96 columns at offset 32, one row more than
            // the dispatch writes; the sentinel must survive outside the tile.
            const uint32_t stride = N + 96, offset = 32;
            const uint64_t element = type == FloatOutput::Float32 ? 4 : 2;
            MetalBuffer output = backend.allocateBuffer(uint64_t{rows + 1} * stride * element, BufferStorage::Shared,
                                                        "float-output");
            std::memset(output.contents(), 0x7F, output.sizeBytes());
            CommandGraph graph;
            splash::ops::addGgufFloat(graph, input, w.segment, output, rows, stride, offset, type, tile);
            static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
            size_t outside = 0, touched = 0;
            for (uint32_t r = 0; r <= rows; ++r)
              for (uint32_t c = 0; c < stride; ++c) {
                const uint64_t at = uint64_t{r} * stride + c;
                const bool live = r < rows && c >= offset && c < offset + N;
                const uint8_t *bytes = static_cast<const uint8_t *>(output.contents()) + at * element;
                if (!live) {
                  for (uint64_t b = 0; b < element; ++b) touched += bytes[b] != 0x7F;
                  continue;
                }
                const Dot d = dot(x.data() + uint64_t{r} * K, w.row(c - offset), K);
                const double bound = floatBound(d, K, tile);
                float got;
                if (type == FloatOutput::Float32) {
                  std::memcpy(&got, bytes, 4);
                  outside += !(std::fabs(got - d.value) <= bound);
                  const double error = std::fabs(got - d.value) / (d.magnitude + 1e-30);
                  worst = std::max(worst, error);
                  sum += error;
                  ++outputs;
                } else {
                  __bf16 half;
                  std::memcpy(&half, bytes, 2);
                  got = float(half);
                  outside += !inside(got, d.value, bound);
                }
              }
            if (outside || touched) {
              printf("  float %s K=%u N=%u rows=%u %s: %zu outputs outside the fp32 bound, %zu bytes written outside "
                     "FAIL\n", accelerator ? "accelerator" : "simdgroup", K, N, rows,
                     type == FloatOutput::Float32 ? "f32" : "bf16", outside, touched);
              ++tileFailures;
            }
          }
        }
        printf("float %-11s K=%u N=%3u: rows %u-2048, bf16/f32 at a column offset: |error| / sum|x w| mean %.2e "
               "worst %.2e %s\n", accelerator ? "accelerator" : "simdgroup", K, N, accelerator ? 16u : 1u,
               sum / outputs, worst, tileFailures ? "FAIL" : "ok");
        failures += tileFailures;
      }
    }
  return failures;
}

// BF16 weights, as some GGUFs store the MoE router: on both tiles, at every
// row count and destination floatProjection takes, the outputs of the F32
// tensor of their values bit for bit, the bytes outside the tile untouched.
int bfloat16Weights(MetalBackend &backend) {
  int failures = 0;
  for (const uint32_t K : {512u, 2048u})
    for (const uint32_t N : {16u, 256u}) {
      std::normal_distribution<float> normal(0.0f, 0.05f);
      std::vector<float> values(uint64_t{N} * K);
      for (float &v : values) v = bf16(normal(rng));
      const std::vector<__bf16> bits(values.begin(), values.end());
      const QuantizedSegment f32 = floatSegment(backend, values, N, K);
      const QuantizedSegment b16 = QuantizedSegment::rows(
          GGUF_FMT_BF16, N, K, upload(backend, bits.data(), bits.size() * 2, "gguf-bf16"));
      for (const FloatTile tile : floatTiles(backend)) {
        const bool accelerator = tile == FloatTile::NeuralAccelerator;
        int tileFailures = 0;
        for (const uint32_t rows : {1u, 7u, 16u, 33u, 263u, 2048u}) {
          if (rows == 2048 && (K != 2048 || N != 256)) continue;
          if (accelerator && rows < 16) continue;
          const MetalBuffer input = bfloatBuffer(backend, activations(uint64_t{rows} * K), "float-input");
          for (const FloatOutput type : {FloatOutput::BFloat16, FloatOutput::Float32}) {
            const uint32_t stride = N + 96, offset = 32;
            const uint64_t bytes = uint64_t{rows + 1} * stride * (type == FloatOutput::Float32 ? 4 : 2);
            const auto run = [&](const QuantizedSegment &weights) {
              MetalBuffer output = backend.allocateBuffer(bytes, BufferStorage::Shared, "float-output");
              std::memset(output.contents(), 0x7F, bytes);
              CommandGraph graph;
              splash::ops::addGgufFloat(graph, input, weights, output, rows, stride, offset, type, tile);
              static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
              return output;
            };
            const MetalBuffer want = run(f32), got = run(b16);
            if (std::memcmp(want.contents(), got.contents(), bytes)) {
              printf("  float %s K=%u N=%u rows=%u %s: BF16 weights' outputs differ from the F32 tensor's FAIL\n",
                     accelerator ? "accelerator" : "simdgroup", K, N, rows,
                     type == FloatOutput::Float32 ? "f32" : "bf16");
              ++tileFailures;
            }
          }
        }
        printf("float %-11s K=%u N=%3u: BF16 weights give the F32 tensor's outputs bit for bit, bf16/f32 %s\n",
               accelerator ? "accelerator" : "simdgroup", K, N, tileFailures ? "FAIL" : "ok");
        failures += tileFailures;
      }
    }
  return failures;
}

// The F32 values of rows of quantized format f, as the token gather decodes
// them (gguf_embed_f32_<format>, which load-time widening runs).
QuantizedSegment gatheredValues(MetalBackend &backend, Fmt f, uint32_t N, uint32_t K, const MetalBuffer &rows) {
  std::vector<uint32_t> ids(N);
  std::iota(ids.begin(), ids.end(), 0u);
  const MetalBuffer idBuffer = upload(backend, ids.data(), ids.size() * 4, "gguf-native-ids");
  const MetalBuffer values = backend.allocateBuffer(uint64_t{N} * K * 4, BufferStorage::Shared, "gguf-floats");
  CommandGraph graph;
  graph.add(std::string("gguf_embed_f32_") + kQuantFormats[f].name, {idBuffer, rows, values},
            GgufEmbedParams{N, N, K}, {(N * K + 255) / 256, 1, 1}, {256, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  return QuantizedSegment::floats(N, K, values);
}

// The native rows of every quantized format, as an MLX checkpoint's quantized
// router and saved projections load: on both tiles, at the row counts
// bfloat16Weights takes and at K of whole blocks of 96 and 160 (the
// simdgroup tile's last step half full) to 2048, the outputs of the F32
// values the token gather decodes from the rows bit for bit, the bytes
// outside the tile untouched. BF16 destinations also match at 16 and 33 rows.
int nativeRowWeights(MetalBackend &backend) {
  int failures = 0;
  for (uint32_t f = 0; f < GGUF_FMT_COUNT; ++f) {
    if (float16(Fmt(f))) continue;
    int formatFailures = 0;
    std::string ks;
    for (const uint32_t K : {96u, 160u, 512u, 2048u}) {
      if (K % kQuantFormats[f].block_elements) continue;
      ks += (ks.empty() ? "" : ",") + std::to_string(K);
      for (const uint32_t N : {16u, 256u}) {
        const std::vector<uint8_t> native = makeNative(Fmt(f), N, K, rng);
        const MetalBuffer rows = upload(backend, native.data(), native.size(), "gguf-native-rows");
        const QuantizedSegment f32 = gatheredValues(backend, Fmt(f), N, K, rows);
        const QuantizedSegment quantized = QuantizedSegment::rows(f, N, K, rows);
        for (const FloatTile tile : floatTiles(backend)) {
          const bool accelerator = tile == FloatTile::NeuralAccelerator;
          for (const uint32_t count : {1u, 7u, 16u, 33u, 263u, 2048u}) {
            if (count == 2048 && (K != 2048 || N != 256)) continue;
            if (accelerator && count < 16) continue;
            const MetalBuffer input = bfloatBuffer(backend, activations(uint64_t{count} * K), "float-input");
            const uint32_t stride = N + 96, offset = 32;
            for (const FloatOutput type : {FloatOutput::Float32, FloatOutput::BFloat16}) {
              if (type == FloatOutput::BFloat16 && count != 16 && count != 33) continue;
              const uint64_t bytes = uint64_t{count + 1} * stride * (type == FloatOutput::Float32 ? 4 : 2);
              const auto run = [&](const QuantizedSegment &weights) {
                MetalBuffer output = backend.allocateBuffer(bytes, BufferStorage::Shared, "float-output");
                std::memset(output.contents(), 0x7F, bytes);
                CommandGraph graph;
                splash::ops::addGgufFloat(graph, input, weights, output, count, stride, offset, type, tile);
                static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
                return output;
              };
              const MetalBuffer want = run(f32), got = run(quantized);
              const uint64_t element = type == FloatOutput::Float32 ? 4 : 2;
              size_t guardChanges = 0;
              for (uint32_t row = 0; row <= count; ++row)
                for (uint32_t column = 0; column < stride; ++column) {
                  if (row < count && column >= offset && column < offset + N) continue;
                  const uint64_t at = (uint64_t{row} * stride + column) * element;
                  for (uint64_t b = 0; b < element; ++b) {
                    guardChanges += static_cast<const uint8_t *>(want.contents())[at + b] != 0x7F;
                    guardChanges += static_cast<const uint8_t *>(got.contents())[at + b] != 0x7F;
                  }
                }
              if (std::memcmp(want.contents(), got.contents(), bytes) || guardChanges) {
                printf("  float %s %s K=%u N=%u rows=%u %s: native rows' outputs differ from the F32 values' FAIL\n",
                       accelerator ? "accelerator" : "simdgroup", kQuantFormats[f].name, K, N, count,
                       type == FloatOutput::Float32 ? "f32" : "bf16");
                ++formatFailures;
              }
            }
          }
        }
      }
    }
    printf("float native %-7s K=%s N=16,256: F32/BF16 outputs match widened weights, both tiles %s\n",
           kQuantFormats[f].name, ks.c_str(), formatFailures ? "FAIL" : "ok");
    failures += formatFailures;
  }
  return failures;
}

// Two projections of one quantized format's native rows of one input in one
// dispatch, and one beside the F32 values of another in two: each
// projection's fp32 outputs and the bytes around them those of its own
// dispatch bit for bit, at decode and prefill row counts on either tile, at
// K = 160 (a half-full last simdgroup step) and 2048.
int nativePairs(MetalBackend &backend) {
  constexpr uint32_t kQueryStride = 96, kKeyStride = 40;
  const std::vector<FloatTile> kTiles = floatTiles(backend);
  int failures = 0;
  for (const auto &[f, K] : {std::pair{Fmt(GGUF_FMT_AF4G32), 160u}, std::pair{Fmt(GGUF_FMT_AF8G64), 2048u},
                             std::pair{Q80, 160u}}) {
    const std::vector<uint8_t> queryRows = makeNative(f, 64, K, rng), keyRows = makeNative(f, 24, K, rng);
    const QuantizedSegment query =
        QuantizedSegment::rows(f, 64, K, upload(backend, queryRows.data(), queryRows.size(), "pair-query"));
    const QuantizedSegment key =
        QuantizedSegment::rows(f, 24, K, upload(backend, keyRows.data(), keyRows.size(), "pair-key"));
    const QuantizedSegment floatKey = gatheredValues(backend, f, 24, K, key.plane0);
    for (const uint32_t rows : {1u, 16u, 33u, 263u}) {
      const MetalBuffer input = bfloatBuffer(backend, activations(uint64_t{rows} * K), "pair-input");
      for (const FloatTile tile : kTiles) {
        if (rows < 16 && tile != FloatTile::Simdgroup) continue;
        for (const QuantizedSegment *second : {&key, &floatKey}) {
          const auto destination = [&](uint32_t stride) {
            MetalBuffer output =
                backend.allocateBuffer(uint64_t{rows + 1} * stride * 4, BufferStorage::Shared, "pair-output");
            std::memset(output.contents(), 0x7F, output.sizeBytes());
            return output;
          };
          const std::array<MetalBuffer, 4> outputs{destination(kQueryStride), destination(kKeyStride),
                                                   destination(kQueryStride), destination(kKeyStride)};
          const std::array<FloatProjection, 2> pair{FloatProjection{&query, outputs[0], kQueryStride, 32, tile},
                                                    FloatProjection{second, outputs[1], kKeyStride, 8, tile}};
          CommandGraph together, apart;
          splash::ops::addGgufFloat(together, input, pair, rows, FloatOutput::Float32);
          splash::ops::addGgufFloat(apart, input, query, outputs[2], rows, kQueryStride, 32, FloatOutput::Float32,
                                    tile);
          splash::ops::addGgufFloat(apart, input, *second, outputs[3], rows, kKeyStride, 8, FloatOutput::Float32,
                                    tile);
          const size_t dispatches = together.dispatches().size();
          for (const CommandGraph *graph : {&together, &apart})
            static_cast<void>(backend.submitCommandAsync(graph->dispatches()).wait());
          if (dispatches != (second == &key ? 1u : 2u) ||
              std::memcmp(outputs[0].contents(), outputs[2].contents(), outputs[0].sizeBytes()) ||
              std::memcmp(outputs[1].contents(), outputs[3].contents(), outputs[1].sizeBytes())) {
            printf("  native pair %s K=%u rows=%u %s, %s key: %zu dispatches, outputs differ from each projection's "
                   "own dispatch FAIL\n",
                   kQuantFormats[f].name, K, rows, tile == FloatTile::NeuralAccelerator ? "accelerator" : "simdgroup",
                   second == &key ? "native" : "F32", dispatches);
            ++failures;
          }
        }
      }
    }
  }
  printf("native pairs: one dispatch of one format and tile, two beside F32, each projection's outputs as alone %s\n",
         failures ? "FAIL" : "ok");
  return failures;
}

// Two float projections of one input, each into a destination of its own
// stride and offset and on a tile of its own, as the QSA indexer projects its
// query and key: at decode and prefill row counts and bf16 and fp32
// destinations, one dispatch when they share a value type and a tile and two
// otherwise, each projection's outputs and the bytes around them those of its
// own dispatch bit for bit.
int floatPairs(MetalBackend &backend) {
  constexpr uint32_t K = 512, kQueryStride = 96, kKeyStride = 40;
  const std::vector<FloatTile> kTiles = floatTiles(backend);
  const auto name = [](FloatTile tile) { return tile == FloatTile::NeuralAccelerator ? "accelerator" : "simdgroup"; };
  const Tensor query = floating(backend, 64, K, 0.05f), key = floating(backend, 24, K, 0.05f);
  const std::vector<__bf16> bits(key.values.begin(), key.values.end());
  const QuantizedSegment bfloatKey = QuantizedSegment::rows(
      GGUF_FMT_BF16, 24, K, upload(backend, bits.data(), bits.size() * 2, "gguf-bf16"));
  int failures = 0;
  for (const uint32_t rows : {1u, 16u, 33u, 263u}) {
    const MetalBuffer input = bfloatBuffer(backend, activations(uint64_t{rows} * K), "pair-input");
    for (const FloatTile queryTile : kTiles)
      for (const FloatTile keyTile : kTiles) {
        if (rows < 16 && (queryTile != FloatTile::Simdgroup || keyTile != FloatTile::Simdgroup)) continue;
        for (const FloatOutput type : {FloatOutput::BFloat16, FloatOutput::Float32})
          for (const QuantizedSegment *second : {&key.segment, &bfloatKey}) {
            // One row more than the dispatch writes, whose sentinel must survive.
            const auto destination = [&](uint32_t stride) {
              MetalBuffer output = backend.allocateBuffer(
                  uint64_t{rows + 1} * stride * (type == FloatOutput::Float32 ? 4 : 2), BufferStorage::Shared,
                  "pair-output");
              std::memset(output.contents(), 0x7F, output.sizeBytes());
              return output;
            };
            const std::array<MetalBuffer, 4> outputs{destination(kQueryStride), destination(kKeyStride),
                                                     destination(kQueryStride), destination(kKeyStride)};
            const std::array<FloatProjection, 2> pair{
                FloatProjection{&query.segment, outputs[0], kQueryStride, 32, queryTile},
                FloatProjection{second, outputs[1], kKeyStride, 8, keyTile}};
            CommandGraph together, apart;
            splash::ops::addGgufFloat(together, input, pair, rows, type);
            splash::ops::addGgufFloat(apart, input, query.segment, outputs[2], rows, kQueryStride, 32, type,
                                      queryTile);
            splash::ops::addGgufFloat(apart, input, *second, outputs[3], rows, kKeyStride, 8, type, keyTile);
            const size_t dispatches = together.dispatches().size();
            for (const CommandGraph *graph : {&together, &apart})
              static_cast<void>(backend.submitCommandAsync(graph->dispatches()).wait());
            if (dispatches != (second == &key.segment && queryTile == keyTile ? 1u : 2u) ||
                std::memcmp(outputs[0].contents(), outputs[2].contents(), outputs[0].sizeBytes()) ||
                std::memcmp(outputs[1].contents(), outputs[3].contents(), outputs[1].sizeBytes())) {
              printf("  float pair rows=%u %s, query %s, %s key %s: %zu dispatches, outputs %s FAIL\n", rows,
                     type == FloatOutput::Float32 ? "f32" : "bf16", name(queryTile),
                     second == &key.segment ? "F32" : "BF16", name(keyTile), dispatches,
                     "differ from each projection's own dispatch");
              ++failures;
            }
          }
      }
  }
  printf("float pairs: one dispatch of one value type and tile, two otherwise, each projection's outputs as alone %s\n",
         failures ? "FAIL" : "ok");
  return failures;
}

// A fused projection with a float segment of `floatColumns` columns, as the
// GDN input (qkv | z | alpha-beta) of a GGUF storing alpha/beta as F32 (64
// columns on the 35B, 96 on the 27B): the float projection writes the float
// segment's columns, the quantized kernels the others bit for bit as without
// it, and the padding past the last segment stays unwritten; decode at one to
// four lanes, and prefill. The device's own family runs on Apple7/8 (their
// MMA plans); Apple9 and Apple10 are forced only where the device's family
// supports them (a forced family the device lacks can hang its kernels):
// both GGUF decode families (register, staged), and a one-core device taking
// the neural accelerator float tile from 16 rows.
int floatSegments(MetalBackend &backend, uint32_t floatColumns) {
  constexpr uint32_t K = 1024, N = 768, kFloatColumn = 512;
  const uint32_t covered = kFloatColumn + floatColumns;
  const Tensor q80 = quantized(backend, Q80, 256, K), q4k = quantized(backend, Q4K, 256, K);
  const Tensor gates = floating(backend, floatColumns, K, 0.05f);
  const auto at = [](QuantizedSegment s, uint32_t offset) { s.columnOffset = offset; return s; };
  Projection full(N, K, splash::ops::BlockWeights{{at(q80.segment, 0),
      at(q4k.segment, 256), at(gates.segment, kFloatColumn)}});
  Projection quantizedOnly(N, K, splash::ops::BlockWeights{{at(q80.segment, 0), at(q4k.segment, 256)}});
  const uint32_t own = backend.capabilities().appleGpuFamily;
  std::vector<std::pair<uint32_t, uint32_t>> cases;
  if (own < 9) cases.emplace_back(own, 0u);
  for (const auto forced : {std::pair{9u, 0u}, std::pair{10u, 0u}, std::pair{10u, 1u}})
    if (forced.first <= own) cases.push_back(forced);
  std::string families;
  for (const auto &[family, cores] : cases)
    families += (families.empty() ? "" : ", ") + std::to_string(family) + (cores ? " one-core" : "");
  int failures = 0;
  for (const auto &[family, cores] : cases) {
    DeviceCapabilities device = backend.capabilities();
    device.appleGpuFamily = family;
    if (cores) device.gpuCoreCount = cores;
    const Linear linear(device, splash::ops::Int8Activations::On, splash::ops::StepKind::Prefill);
    const auto check = [&](uint32_t rows, uint32_t storage, const std::string &label,
                           const std::function<void(CommandGraph &, MetalBuffer, const Projection &, MetalBuffer)> &add) {
      const std::vector<float> x = activations(uint64_t{storage} * K);
      const MetalBuffer input = bfloatBuffer(backend, x, "segments-input");
      MetalBuffer y = zeros(backend, uint64_t{storage} * N * 2, "segments-output"),
                  reference = zeros(backend, uint64_t{storage} * N * 2, "segments-reference");
      std::memset(y.contents(), 0x7F, y.sizeBytes());
      std::memset(reference.contents(), 0x7F, reference.sizeBytes());
      CommandGraph graph;
      add(graph, input, full, y);
      add(graph, input, quantizedOnly, reference);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *got = static_cast<const uint16_t *>(y.contents()), *want = static_cast<const uint16_t *>(reference.contents());
      size_t differ = 0, outside = 0, written = 0;
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < N; ++c) {
          const uint64_t i = uint64_t{r} * N + c;
          if (c < kFloatColumn) differ += got[i] != want[i];
          else if (c >= covered) written += got[i] != 0x7F7F;
          else {
            const Dot d = dot(x.data() + uint64_t{r} * K, gates.row(c - kFloatColumn), K);
            __bf16 value;
            std::memcpy(&value, got + i, 2);
            const FloatTile tile = linear.ggufFloatTile(rows, floatColumns, QuantizedSegment::kFloat32);
            outside += !inside(float(value), d.value, floatBound(d, K, tile));
          }
        }
      if (differ || outside || written) {
        printf("  float segment %s family %u, %u cores, %u float columns: %zu quantized outputs differ, %zu float "
               "outputs outside the fp32 bound, %zu padding outputs written FAIL\n", label.c_str(), family,
               device.gpuCoreCount, floatColumns, differ, outside, written);
        ++failures;
      }
    };
    // The scratch of the plan, whose staged tiles may split K and hold more rows than the step.
    const auto scratchFor = [&](const LinearPlan &plan) {
      const LinearScratchSize size = plan.scratchSize();
      return LinearScratch{zeros(backend, std::max<uint64_t>(size.input, 16), "scratch-input"),
                           zeros(backend, std::max<uint64_t>(size.sums, 16), "scratch-sums"),
                           zeros(backend, std::max<uint64_t>(size.partials, 16), "scratch-partials"),
                           zeros(backend, std::max<uint64_t>(size.counters, 16), "scratch-counters")};
    };
    const LinearMatrix matrix{N, K};
    const Linear decode(device, splash::ops::Int8Activations::On, splash::ops::StepKind::Decode);
    for (uint32_t lanes = 1; lanes <= SPLASH_MAXIMUM_BATCH_WIDTH; ++lanes) {
      const LinearPlan plan = decode.plan({matrix, lanes * 8, LinearEpilogue::None}, full);
      const LinearScratch scratch = scratchFor(plan);
      check(lanes * 8, plan.storageRows(), "decode B" + std::to_string(lanes),
            [&](CommandGraph &graph, MetalBuffer input, const Projection &p, MetalBuffer output) {
              static_cast<void>(decode.add(graph, {.input = input, .output = output, .scratch = scratch}, p,
                                           decode.plan(p, lanes * SPLASH_DRAFT_QUERY_ROWS)));
            });
    }
    for (const uint32_t rows : {1u, 24u, 33u, 263u}) {
      const LinearPlan plan = linear.plan({matrix, rows, LinearEpilogue::None}, full);
      const LinearScratch scratch = scratchFor(plan);
      check(rows, plan.storageRows(), "prefill rows=" + std::to_string(rows),
            [&](CommandGraph &graph, MetalBuffer input, const Projection &p, MetalBuffer output) {
              linear.addProjection(graph, input, p, output, rows, scratch);
            });
    }
  }
  printf("float segment: fused Q8_0|Q4_K|F32 (%u float columns) decode B1-%u and prefill 1/24/33/263 rows at Apple "
         "family %s (register and neural accelerator tiles only where the family has them) %s\n", floatColumns,
         SPLASH_MAXIMUM_BATCH_WIDTH, families.c_str(), failures ? "FAIL" : "ok");
  return failures;
}

// A projection of float segments alone runs no quantized kernel, so it leaves
// the scratch table as it found it: a plan chained after it on the same input
// (as the draft chains its head and selector) prepares its own table and
// writes what it writes alone, bit for bit. The plan is an Apple9 register
// plan only where the device's family supports Apple9; Apple7/8 chain their
// own family's plan (a forced family the device lacks can hang its kernels).
int floatOnlyChain(MetalBackend &backend) {
  constexpr uint32_t K = 1024, N = 256;
  const Tensor gates = floating(backend, N, K, 0.05f), q4k = quantized(backend, Q4K, N, K);
  const Projection floats(N, K, splash::ops::BlockWeights{{gates.segment}});
  const Projection blocks(N, K, splash::ops::BlockWeights{{q4k.segment}});
  DeviceCapabilities device = backend.capabilities();
  const bool registers = device.appleGpuFamily >= 9;
  if (registers) device.appleGpuFamily = 9;
  const Linear linear(device, splash::ops::Int8Activations::On, splash::ops::StepKind::Decode);
  int failures = 0;
  for (uint32_t lanes = 1; lanes <= SPLASH_MAXIMUM_BATCH_WIDTH; ++lanes) {
    const uint64_t rows = lanes * 8, bytes = rows * N * 2;
    const LinearPlan plan = linear.plan(blocks, lanes * SPLASH_DRAFT_QUERY_ROWS);
    const LinearScratchSize size = plan.scratchSize();
    const LinearScratch scratch{zeros(backend, size.input, "chain-table"), zeros(backend, size.sums, "chain-sums"),
                                zeros(backend, size.partials, "chain-partials"),
                                zeros(backend, size.counters, "chain-counters")};
    // The buffers hold the plans' rows, whose tiles may hold more rows than
    // the step.
    const LinearPlan floatPlan = linear.plan(floats, lanes * SPLASH_DRAFT_QUERY_ROWS);
    const uint64_t storage = std::max(plan.storageRows(), floatPlan.storageRows()), storageBytes = storage * N * 2;
    const MetalBuffer input = bfloatBuffer(backend, activations(storage * K), "chain-input");
    const MetalBuffer scores = zeros(backend, storageBytes, "chain-scores"),
                      chained = zeros(backend, storageBytes, "chain-output"),
                      alone = zeros(backend, storageBytes, "chain-reference");
    CommandGraph graph, reference;
    const PreparedInput prepared =
        linear.add(graph, {.input = input, .output = scores, .scratch = scratch}, floats, floatPlan);
    static_cast<void>(
        linear.add(graph, {.input = input, .output = chained, .scratch = scratch, .prepared = prepared}, blocks, plan));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    static_cast<void>(linear.add(reference, {.input = input, .output = alone, .scratch = scratch}, blocks, plan));
    static_cast<void>(backend.submitCommandAsync(reference.dispatches()).wait());
    if (std::memcmp(chained.contents(), alone.contents(), bytes)) {
      printf("  float-only projection B%u: a %s plan chained after it read another table FAIL\n", lanes,
             registers ? "register" : "device-family");
      ++failures;
    }
  }
  printf("float-only projection: a %s plan chained after it prepares its own table, B1-%u %s\n",
         registers ? "register" : "device-family", SPLASH_MAXIMUM_BATCH_WIDTH, failures ? "FAIL" : "ok");
  return failures;
}

// ---------------------------------------------------------------- MoE
// The fp64 gate and up products of (row, expert), shared by every plan.
struct GateUp {
  std::vector<Dot> gate, up;
};

struct Stats {
  size_t outputs = 0, gateUpFlips = 0, downFlips = 0;
  // The worst |error| relative to the magnitudes its products sum (sum |x w|).
  double gateUpWorst = 0, downWorst = 0;
};

// A pipeline's name without the slices suffix of the test's routing
// (ops::CompiledMoeRouting).
std::string_view withoutSlices(std::string_view name) {
  for (const std::string_view suffix :
       {std::string_view{"_routed8"}, kShape.compiledRouting()->activationSuffix, kShape.compiledRouting()->slicesSuffix})
    if (name.ends_with(suffix)) name = name.substr(0, name.size() - suffix.size());
  return name;
}

// The dispatches of `graph` on the grids of their bounds, every tile a step
// could fill, with a gate/up pass split into the gate and up passes
// (gguf_moe_test.metal's gguf_moe_test_m<rows>_gate and _up, on the down
// pass's expert tile), the gate parked in `gate`, of the intermediate's size;
// the passes' parameters live in `passes`. A narrow step's gate/up pass reads
// its rows in place (MoeGgufGateUpParams::input_rows): its two passes read
// the tiles' grouped rows, which a gather (moe_gather_rows, of `gathers`)
// writes into `grouped` before them.
std::vector<ComputeDispatch> fullGridsTwoPasses(const CommandGraph &graph, const MetalBuffer &gate,
                                                std::deque<MoeGgufExpertParams> &passes, CommandGraph &gathers,
                                                const MetalBuffer &grouped) {
  constexpr std::string_view kMerged = "moe_expert_gguf_m";
  std::vector<ComputeDispatch> dispatches;
  for (ComputeDispatch dispatch : graph.dispatches()) {
    dispatch.indirectThreadgroups = {};
    const size_t merged = dispatch.pipelineName.rfind("_gate_up");
    if (merged == std::string::npos || dispatch.pipelineName.starts_with("moe_expert_gguf_mma_m")) {
      dispatches.push_back(std::move(dispatch));
      continue;
    }
    // Input, tiles, tile count, gate's and up's shared planes, output, slot
    // table, expert scales, grouped routes, parameters and the routed
    // experts' chunks (an address table); a pass binds one projection's
    // shared planes, its output, the gate, the slot table and the expert
    // scales, and reaches the same chunks for its projection.
    require(dispatch.pipelineName.starts_with(kMerged), "a gate/up pass is not the GGUF experts'");
    const std::string rows = dispatch.pipelineName.substr(kMerged.size(), merged - kMerged.size());
    MoeGgufGateUpParams both;
    std::memcpy(&both, dispatch.bytes[0].data, sizeof(both));
    if (both.input_rows) {
      gathers.add("moe_gather_rows",
                  {dispatch.buffers[0].buffer, dispatch.buffers[12].buffer, dispatch.buffers[1].buffer,
                   dispatch.buffers[2].buffer, grouped},
                  MoeGatherParams{both.input_size, both.routes_per_row},
                  {dispatch.threadgroups.y, both.input_size / 256, 1});
      dispatches.push_back(gathers.dispatches().back());
    }
    for (const bool up : {false, true}) {
      ComputeDispatch pass = dispatch;
      pass.pipelineName = "gguf_moe_test_m" + rows + (up ? "_up" : "_gate") +
                          std::string(kShape.compiledRouting()->slicesSuffix) +
                          std::string(kShape.compiledRouting()->activationSuffix);
      // The reference decodes every format, of no function constants.
      pass.constants.clear();
      pass.buffers.resize(3);
      if (both.input_rows) pass.buffers[0].buffer = grouped;
      for (uint32_t plane = 0; plane < 3; ++plane)
        pass.buffers.push_back({3 + plane, dispatch.buffers[(up ? 6 : 3) + plane].buffer});
      pass.buffers.push_back({6, up ? dispatch.buffers[9].buffer : gate});
      pass.buffers.push_back({7, gate});
      pass.buffers.push_back({8, dispatch.buffers[10].buffer});
      pass.buffers.push_back({9, dispatch.buffers[11].buffer});
      // The pass's own parameters: the passes' sizes, floor and chunk slots, and
      // this pass's formats (its projection is its kernel's).
      const MoeGgufExpertParams &params = passes.emplace_back(MoeGgufExpertParams{
          both.input_size, both.output_size, both.experts, up ? both.up_routed_format : both.gate_routed_format,
          up ? both.up_shared_format : both.gate_shared_format, both.floor_slots, both.chunk_slots, both.tiles});
      pass.bytes[0] = {10, &params, sizeof(params)};
      pass.addresses.index = 11;
      pass.threadgroups.x = dispatch.threadgroups.x * GGUF_STAGED_COLUMNS / GGUF_TILE_COLUMNS;
      dispatches.push_back(std::move(pass));
    }
  }
  return dispatches;
}

// The byte every grouped route and grouped input holds before a run.
constexpr uint8_t kCanary = 0xa5;

bool untouched(const void *data, uint64_t bytes) {
  const auto *begin = static_cast<const uint8_t *>(data);
  return std::all_of(begin, begin + bytes, [](uint8_t byte) { return byte == kCanary; });
}

// Each grouped row's tile by the tiles' first rows, UINT32_MAX where none
// holds it: a step's routes' rows, which no tile's rows pass or share.
std::vector<uint32_t> rowTiles(const MoeScratch &scratch, const MoePlan &plan, const std::string &label) {
  const auto *tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
  const uint32_t tileCount = *static_cast<const uint32_t *>(scratch.tileCount.contents());
  std::vector<uint32_t> tileOf(uint64_t{plan.rows()} * kRoutes, UINT32_MAX);
  for (uint32_t tile = 0; tile < tileCount; ++tile)
    for (uint32_t row = 0; row < tiles[tile].rows; ++row) {
      const uint64_t grouped = uint64_t{tiles[tile].first_row} + row;
      require(grouped < tileOf.size() && tileOf[grouped] == UINT32_MAX,
              label + ": a tile's rows pass the routes' or another tile's");
      tileOf[grouped] = tile;
    }
  return tileOf;
}

// The grouping of a run whose grouped routes and input held kCanary: as many
// tiles as each expert's routes fill, their live rows packed in tile order (a
// tile's first row where the tile before it's end), every route at a grouped
// row that names it back in a tile of its expert, and the rows past the
// tiles' written neither by the grouping nor by the gather (the passes'
// matmuls read up to tileRows - 1 of them past a last tile's live rows), but
// where the router's scores, which come first in the grouped input, overwrote
// them.
void checkGrouping(const MoeScratch &scratch, const MoePlan &plan, const std::string &label) {
  const uint32_t rows = plan.rows(), tileRows = plan.tileRows();
  const auto *selected = static_cast<const uint32_t *>(scratch.selectedExperts.contents());
  const auto *routeRows = static_cast<const uint32_t *>(scratch.routeRows.contents());
  const auto *groupedRoutes = static_cast<const uint32_t *>(scratch.groupedRoutes.contents());
  const auto *groupedInput = static_cast<const uint8_t *>(scratch.groupedInput.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
  const uint32_t tileCount = *static_cast<const uint32_t *>(scratch.tileCount.contents());
  uint32_t packed = 0;
  for (uint32_t tile = 0; tile < tileCount; ++tile) {
    require(tiles[tile].rows > 0 && tiles[tile].rows <= tileRows, label + ": invalid tile live row count");
    require(tiles[tile].first_row == packed, label + ": a tile's rows do not follow the tile before it's");
    packed += tiles[tile].rows;
  }
  const std::vector<uint32_t> tileOf = rowTiles(scratch, plan, label);
  std::array<uint32_t, kExperts + kSharedSlices> routes{};
  for (uint32_t route = 0; route < rows * kRoutes; ++route) {
    require(selected[route] < routes.size(), label + ": invalid selected expert");
    ++routes[selected[route]];
    const uint32_t grouped = routeRows[route];
    require(grouped < packed && groupedRoutes[grouped] == route && tiles[tileOf[grouped]].expert == selected[route],
            label + ": grouped route mapping does not round-trip");
  }
  uint32_t occupied = 0;
  for (const uint32_t count : routes) occupied += (count + tileRows - 1) / tileRows;
  require(tileCount == occupied, label + ": tile count differs from per-expert occupancy");
  require(untouched(groupedRoutes + packed, scratch.groupedRoutes.sizeBytes() - uint64_t{packed} * sizeof(uint32_t)),
          label + ": the grouping wrote past the tiles' rows");
  const uint64_t rowBytes = uint64_t{kHidden} * 2,
                 scoreBytes = uint64_t{rows} * kShape.routerWidth() * 4;
  for (uint64_t grouped = packed; grouped < scratch.groupedInput.sizeBytes() / rowBytes; ++grouped)
    require(grouped * rowBytes < scoreBytes || untouched(groupedInput + grouped * rowBytes, rowBytes),
            label + ": the gather wrote past the tiles' rows");
}

// Whether tile t of a grouping ran the column tile on `tile`'s expert passes: on the staged passes every tile
// moe_column_tile names, and on the MMA passes (Apple7/8, kernels/shared/moe_gguf_mma.metal) those of them whose
// expert, routed or shared, has a projection in a format they run there apart from their MMA tiles
// (moe_mma_column_format).
bool columnTile(const MoeTileDescriptor *tiles, uint32_t t, uint32_t tileRows, MoeGgufTile tile, const Model &m) {
  if (!moe_column_tile(tiles, t)) return false;
  if (tile == MoeGgufTile::Staged) return true;
  const auto first = m.formats.begin() + (tiles[t].expert == kExperts ? 3 : 0);
  return std::any_of(first, first + 3, [&](gguf_reference::Fmt f) { return moe_mma_column_format(f, tileRows); });
}

// A run's output rows and, per route, whether its expert tile ran the column tile (columnTile).
struct MoeRun {
  std::vector<uint16_t> output;
  std::vector<bool> column;
};
std::vector<bool> columnRoutes(const MoeScratch &scratch, const MoePlan &plan, const std::string &label,
                               const Model &m) {
  const uint32_t routes = plan.rows() * kRoutes, tileRows = plan.tileRows();
  const auto *routeRows = static_cast<const uint32_t *>(scratch.routeRows.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
  const std::vector<uint32_t> tileOf = rowTiles(scratch, plan, label);
  std::vector<bool> column(routes);
  for (uint32_t route = 0; route < routes; ++route)
    column[route] = columnTile(tiles, tileOf[routeRows[route]], tileRows, plan.configuration().ggufTile, m);
  return column;
}
// The first `rows` rows of two runs: rows whose routes ran the same tile kinds are bitwise equal, as a row's output
// depends on its own routes only and a route's on its tile kind only (the rows of one expert tile are independent);
// of the `compared` rows that ran them, `differ` counts the rows that are not. Rows whose routes ran other tile kinds,
// which lie within fp64 in both runs (runPlan), are counted in `acrossKinds`.
struct RowComparison {
  uint32_t compared = 0, differ = 0, acrossKinds = 0;
};
RowComparison compareRows(const MoeRun &a, const MoeRun &b, uint32_t rows) {
  RowComparison c;
  for (uint32_t r = 0; r < rows; ++r) {
    const auto routes = [&](const MoeRun &run) { return run.column.begin() + uint64_t{r} * kRoutes; };
    if (!std::equal(routes(a), routes(a) + kRoutes, routes(b))) {
      ++c.acrossKinds;
      continue;
    }
    const auto row = [&](const MoeRun &run) { return run.output.begin() + uint64_t{r} * kHidden; };
    ++c.compared;
    c.differ += !std::equal(row(a), row(a) + kHidden, row(b));
  }
  return c;
}
// The first `rows` rows of a prefill chunk against the widest chunk and against the chunk before it, which holds more
// rows than it but whose routes run more of its own tile kinds than the widest's do (a lone row's routes run the
// column tile, a wide chunk's mostly the staged tile, so the widest chunk can compare none of a narrow chunk's rows).
RowComparison compareChunks(const MoeRun &run, const MoeRun &widest, const MoeRun &previous, uint32_t rows,
                            const std::string &label) {
  RowComparison sum;
  for (const MoeRun *other : {&widest, &previous}) {
    if (other == &previous && previous.output.size() == widest.output.size()) continue;
    const RowComparison c = compareRows(run, *other, rows);
    if (c.differ)
      printf("  %s: %u rows differ from the %u-row chunk FAIL\n", label.c_str(), c.differ,
             uint32_t(other->output.size() / kHidden));
    sum.compared += c.compared;
    sum.differ += c.differ;
    sum.acrossKinds += c.acrossKinds;
  }
  return sum;
}
// A set's first run against its partner of the same tile kinds by construction: the same plan run again on fresh
// scratch, whose grouping orders each expert's routes anew but routes every row as before, so each route runs the
// tile kind it ran and every row must compare bitwise. The set's runs of other rows compare only the rows whose
// routes happen to run the same kinds, which a shape need not have (a 512-expert block's narrow chunks run the column
// tile where its widest runs staged); this pair keeps the comparison from testing nothing. Returns the failures.
int compareRepeat(const MoeRun &first, const MoeRun &again, const std::string &label) {
  const uint32_t rows = uint32_t(first.output.size() / kHidden);
  const RowComparison c =
      again.output.size() == first.output.size() ? compareRows(again, first, rows) : RowComparison{};
  if (c.compared == rows && !c.differ) return 0;
  printf("  %s: a repeat of the run compared %u of its %u rows bitwise, %u differ FAIL\n", label.c_str(), c.compared,
         rows, c.differ);
  return 1;
}

// A product times a positive scale s, as an expert pass multiplies its fp32 sum by its expert's scale
// (ops::BlockMoeWeights::expertScales): its value, the magnitudes its error bounds rest on and so the bounds
// (projectionBound) times s, which also covers the rounding of the multiplication (2^-24 of the value).
Dot scaled(const Dot &d, double s) { return {d.value * s, d.magnitude * s, d.inputs * s, d.largest}; }

// The error int8 activations add to a projection (MoeConfig::int8Passes): each input codes to within half its
// group's step, max|x| / 127 over 64 inputs, so a group adds at most half a step times the sum of its |w|.
double int8ActivationError(const float *x, const float *w, uint32_t K) {
  double error = 0;
  for (uint32_t g = 0; g < K; g += GGUF_PREFILL_INT8_GROUP) {
    double largest = 0, weights = 0;
    for (uint32_t k = g; k < g + GGUF_PREFILL_INT8_GROUP; ++k) {
      largest = std::max(largest, double(std::fabs(x[k])));
      weights += std::fabs(w[k]);
    }
    error += largest / 254.0 * weights;
  }
  return error;
}

// Whether a dispatch's bound function constants are the pipeline's specialization for `formats`: each
// once in ascending order, the last repeated past them (ops/MoE.cpp passFormats). The column tile's
// rule is shared by host and shaders (metal/abi/MoE.h moe_mma_column_format), so the constants the
// encoder actually bound say which bodies the dispatched pipeline was compiled with, not what the
// fixture believes the block's formats to be.
bool specializedTo(const std::vector<uint32_t> &constants, std::initializer_list<gguf_reference::Fmt> formats) {
  std::vector<uint32_t> want;
  for (const gguf_reference::Fmt format : formats) want.push_back(format);
  std::sort(want.begin(), want.end());
  const auto distinct = std::unique(want.begin(), want.end());
  std::fill(distinct, want.end(), distinct[-1]);
  return constants == want;
}

// One plan's run checked against the fp64 model, gate and up in one pass on the staged tiles or apart on the int8
// passes (each pass then inside the int8 rule's interval too); returns its output rows and the tile kinds of its
// routes.
MoeRun runPlan(MetalBackend &backend, const Model &m, Buffers &b, const MoePlan &plan,
               std::map<std::pair<uint32_t, uint32_t>, GateUp> &products, Stats &stats, const std::string &label,
               bool twoPasses = true) {
  const uint32_t rows = plan.rows();
  allocate(backend, b, plan);
  std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
  for (const MetalBuffer *buffer : {&b.moe.scratch.groupedRoutes, &b.moe.scratch.groupedInput})
    std::memset(buffer->contents(), kCanary, buffer->sizeBytes());
  CommandGraph graph;
  splash::test::addMoeStep(graph, b.moe, m.weights, plan);
  for (const ComputeDispatch &dispatch : graph.dispatches()) {
    const std::string_view pass = withoutSlices(dispatch.pipelineName);
    const bool gateUp = pass.ends_with("_gate_up") || pass.ends_with("_gate_up_mixed");
    // A block without a shared expert decodes its routed formats in the shared expert's place (ops/MoE.cpp sharedOf).
    const auto shared = [&](int p) { return m.shape.sharedSlices ? m.formats[3 + p] : m.formats[p]; };
    if (pass.starts_with("moe_expert_gguf") && (gateUp || pass.ends_with("_down")))
      require(gateUp ? specializedTo(dispatch.constants, {m.formats[0], shared(0), m.formats[1], shared(1)})
                     : specializedTo(dispatch.constants, {m.formats[2], shared(2)}),
              label + ": " + dispatch.pipelineName + " bound other formats than the block's as its constants");
    if (!gateUp) continue;
    const uint32_t params = pass.starts_with("moe_expert_gguf_mma_m") ? 12 : 13;
    require(dispatch.buffers.size() == params && dispatch.bytes.size() == 1 &&
                dispatch.bytes[0].index == params && dispatch.addresses.index == params + 1,
            label + ": " + dispatch.pipelineName + " binds parameters or expert addresses at the wrong index");
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  const auto *routing = static_cast<const float *>(b.moe.scratch.routingWeights.contents());
  const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
  const auto *intermediate = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
  const auto *down = static_cast<const __bf16 *>(b.moe.scratch.expertOutput.contents());
  const auto *output = static_cast<const __bf16 *>(b.moe.output.contents());
  const uint32_t tiles = *static_cast<const uint32_t *>(b.moe.scratch.tileCount.contents());
  require(tiles <= plan.maximumTiles(), label + ": tile count exceeds its bound");
  checkGrouping(b.moe.scratch, plan, label);
  // Each expert pass runs the live tiles of its column tiles; gate and up run
  // in one pass (_gate_up, _gate_up_mixed where their formats differ), then
  // down.
  uint32_t gateUpPasses = 0, downPasses = 0, int8Passes = 0;
  for (const ComputeDispatch &dispatch : graph.dispatches()) {
    const uint32_t *grid = nullptr;
    if (const MetalBuffer &buffer = dispatch.indirectThreadgroups.buffer)
      grid = static_cast<const uint32_t *>(buffer.contents()) + dispatch.indirectThreadgroups.offsetBytes / 4;
    require(dispatch.pipelineName.starts_with("moe_expert_gguf") == (grid != nullptr) &&
                (!grid || (grid[0] == dispatch.threadgroups.x && grid[1] == tiles && grid[2] == 1 &&
                           dispatch.threadgroups.y == plan.maximumTiles())),
            label + ": " + dispatch.pipelineName + " runs another grid than its live tiles");
    const std::string_view pass = withoutSlices(dispatch.pipelineName);
    gateUpPasses += pass.ends_with("_gate_up") || pass.ends_with("_gate_up_mixed");
    downPasses += pass.ends_with("_down");
    int8Passes += pass.starts_with("moe_expert_int8_");
  }
  const bool int8 = int8Passes != 0;
  require(int8 ? int8Passes == 3 && downPasses == 1 && gateUpPasses == 0 : gateUpPasses == 1 && downPasses == 1,
          label + (int8 ? ": the int8 passes are not gate, up and down" :
                          ": gate and up do not run in one pass before down"));
  for (uint32_t r = 0; r < rows; ++r) {
    const float *x = b.input.data() + uint64_t{r} * kHidden;
    // Routes: the fp64 top-k by descending key, ascending id, the key the
    // score or, biased, sigmoid(score) plus the expert's bias (which moves by
    // at most a quarter of the score's error); the GPU's fp32 scores may
    // reorder only experts closer than their error bounds.
    const auto sigmoid = [](double value) { return 1.0 / (1.0 + std::exp(-value)); };
    std::array<double, kExperts> score{}, bound{}, key{}, keyBound{};
    for (uint32_t e = 0; e < kExperts; ++e) {
      const Dot d = dot(x, m.router.row(e), kHidden);
      score[e] = d.value;
      bound[e] = floatBound(d, kHidden, plan.configuration().ggufRouterTile);
      key[e] = kShape.selectionBias ? sigmoid(score[e]) + m.bias[e] : score[e];
      keyBound[e] = kShape.selectionBias ? bound[e] / 4 + std::ldexp(1.0, -22) : bound[e];
    }
    std::array<uint32_t, kExperts> order;
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t c) {
      return key[a] != key[c] ? key[a] > key[c] : a < c;
    });
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
      const uint32_t got = selected[r * kRoutes + rank], want = order[rank];
      require(got == want || std::fabs(key[got] - key[want]) <= keyBound[got] + keyBound[want],
              label + ": row " + std::to_string(r) + " routes expert " + std::to_string(got) + " at rank " +
                  std::to_string(rank) + ", fp64 ranks " + std::to_string(want));
    }
    // fp32 weights: a softmax weight moves by at most twice the largest score
    // error of the routes (relative), a sigmoid by its argument's error, and
    // a sigmoid over the sum of the top k's sigmoids by twice it; the
    // routing's scale multiplies them.
    const auto weight = [&](uint32_t rank) {
      return kShape.router == splash::ops::MoeRouter::Softmax ? std::exp(score[order[rank]] - score[order[0]])
                                                              : sigmoid(score[order[rank]]);
    };
    double denominator = 0, scoreError = 0;
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
      denominator += weight(rank);
      scoreError = std::max(scoreError, bound[order[rank]]);
    }
    for (uint32_t rank = 0; rank < kTopK; ++rank) {
      const double want = weight(rank) / denominator * kShape.routedScale;
      require(std::fabs(routing[r * kRoutes + rank] - want) <= want * (2 * scoreError + std::ldexp(1.0, -18)),
              label + ": routing weight of row " + std::to_string(r) + " differs from the fp64 router's");
    }
    // Every shared slice weighs the sigmoid of the scalar gate, or exactly 1.
    double sharedWeight = 1, sharedError = 0;
    if (kShape.sharedGate) {
      const Dot gate = dot(x, m.sharedGate.row(0), kHidden);
      sharedWeight = sigmoid(gate.value);
      sharedError = sharedWeight * (floatBound(gate, kHidden) + std::ldexp(1.0, -18));
    }
    for (uint32_t slice = 0; slice < kSharedSlices; ++slice)
      require(selected[r * kRoutes + kTopK + slice] == kExperts + slice &&
                  std::fabs(routing[r * kRoutes + kTopK + slice] - sharedWeight) <= sharedError,
              label + ": shared slice " + std::to_string(slice) + " route of row " + std::to_string(r) +
                  " is wrong");

    // Each route: silu(gate) * up from the fp64 products, then down over the
    // GPU's own intermediate, then the weighted sum over the GPU's outputs,
    // each product times its expert's scale of its projection. A shared
    // slice's rows are its slice of the shared expert's (and of its down
    // projection, the rows of its column window).
    std::vector<double> expected(kHidden), magnitude(kHidden);
    for (uint32_t c = 0; c < kHidden; ++c) expected[c] = b.residual[uint64_t{r} * kHidden + c];
    for (uint32_t slot = 0; slot < kRoutes; ++slot) {
      const uint32_t route = r * kRoutes + slot, expert = selected[route], grouped = routeRows[route];
      const bool isShared = expert >= kExperts;
      // The expert's place among the routed experts or the shared slices.
      const uint64_t place = isShared ? expert - kExperts : expert;
      GateUp &gu = products[{r, expert}];
      if (gu.gate.empty())
        for (uint32_t n = 0; n < kIntermediate; ++n) {
          const uint64_t row = place * kIntermediate + n;
          gu.gate.push_back(dot(x, (isShared ? m.shared[0] : m.routed[0]).row(row), kHidden));
          gu.up.push_back(dot(x, (isShared ? m.shared[1] : m.routed[1]).row(row), kHidden));
        }
      std::vector<float> h(kIntermediate);
      for (uint32_t n = 0; n < kIntermediate; ++n) {
        const Dot g = scaled(gu.gate[n], m.scale(0, expert)), u = scaled(gu.up[n], m.scale(1, expert));
        const uint64_t weightRow = place * kIntermediate + n;
        const double eg = int8 ? projectionBound(g, false) +
                                     m.scale(0, expert) * int8ActivationError(
                                                              x, (isShared ? m.shared[0] : m.routed[0]).row(weightRow),
                                                              kHidden)
                               : projectionBound(g, true);
        const double eu = int8 ? projectionBound(u, false) +
                                     m.scale(1, expert) * int8ActivationError(
                                                              x, (isShared ? m.shared[1] : m.routed[1]).row(weightRow),
                                                              kHidden)
                               : projectionBound(u, true);
        // The activation of bf16(u) and bf16(g) rounded to bf16: the gate
        // factor over the gate's interval (its minimum inside if the interval
        // holds it) times the up factor over the up interval.
        const double g0 = bf16(g.value - eg), g1 = bf16(g.value + eg);
        double s0 = std::min(gateFactor(g0), gateFactor(g1)), s1 = std::max(gateFactor(g0), gateFactor(g1));
        if (g0 < kGateArgmin && g1 > kGateArgmin) s0 = gateFactor(kGateArgmin);
        double lo = 1e300, hi = -1e300;
        for (const double sc : {s0, s1})
          for (const double uc : {upFactor(bf16(u.value - eu)), upFactor(bf16(u.value + eu))}) {
            lo = std::min(lo, uc * sc);
            hi = std::max(hi, uc * sc);
          }
        const double slack = std::ldexp(std::max(std::fabs(lo), std::fabs(hi)), -8) + 1e-7;
        const float got = float(intermediate[uint64_t{grouped} * kIntermediate + n]);
        h[n] = got;
        const double exact = upFactor(bf16(u.value)) * gateFactor(bf16(g.value));
        if (!(got >= bf16(lo - slack) && got <= bf16(hi + slack)))
          fail(label + ": gate/up of row " + std::to_string(r) + " expert " + std::to_string(expert) + " column " +
               std::to_string(n) + ": " + std::to_string(got) + " outside [" + std::to_string(lo) + ", " +
               std::to_string(hi) + "]");
        stats.gateUpFlips += got != bf16(exact);
        // First order in the two products' magnitudes: |gate(g) up'(u)| sum|x w_u| + |up(u) gate'(g)| sum|x w_g|,
        // the derivatives by central differences.
        const double step = 1e-6 * (1.0 + std::fabs(g.value) + std::fabs(u.value));
        const double gateSlope = (gateFactor(g.value + step) - gateFactor(g.value - step)) / (2 * step);
        const double upSlope = (upFactor(u.value + step) - upFactor(u.value - step)) / (2 * step);
        const double scale = std::fabs(gateFactor(g.value) * upSlope) * u.magnitude +
                             std::fabs(upFactor(u.value) * gateSlope) * g.magnitude;
        stats.gateUpWorst = std::max(stats.gateUpWorst, std::fabs(got - exact) / scale);
      }
      for (uint32_t n = 0; n < kHidden; ++n) {
        const uint64_t row = place * kHidden + n;
        const float *w = (isShared ? m.shared[2] : m.routed[2]).row(row);
        const Dot y = scaled(dot(h.data(), w, kIntermediate), m.scale(2, expert));
        const double e = int8 ? projectionBound(y, false) +
                                    m.scale(2, expert) * int8ActivationError(h.data(), w, kIntermediate)
                              : projectionBound(y, true);
        const float got = float(down[uint64_t{grouped} * kHidden + n]);
        if (!inside(got, y.value, e))
          fail(label + ": down of row " + std::to_string(r) + " expert " + std::to_string(expert) + " column " +
               std::to_string(n) + ": " + std::to_string(got) + " outside fp64 " + std::to_string(y.value) + " +- " +
               std::to_string(e));
        stats.downFlips += got != bf16(y.value);
        stats.downWorst = std::max(stats.downWorst, std::fabs(got - y.value) / y.magnitude);
        ++stats.outputs;
        const double weight = routing[route];
        expected[n] += weight * got;
        magnitude[n] += std::fabs(weight * got);
      }
    }
    for (uint32_t c = 0; c < kHidden; ++c) {
      const double e = std::ldexp(magnitude[c] + std::fabs(b.residual[uint64_t{r} * kHidden + c]), -21);
      const float got = float(output[uint64_t{r} * kHidden + c]);
      require(inside(got, expected[c], e), label + ": output of row " + std::to_string(r) + " column " +
                                               std::to_string(c) + " differs from the weighted expert sum");
    }
  }
  MoeRun result{std::vector<uint16_t>(uint64_t{rows} * kHidden), columnRoutes(b.moe.scratch, plan, label, m)};
  std::memcpy(result.output.data(), output, result.output.size() * 2);
  // Bitwise the output of the same dispatches again, whose grouping orders each expert's routes anew (its atomics),
  // and of every tile's threadgroups and two gate/up passes.
  for (int repeat = 0; repeat < 2; ++repeat) {
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(!std::memcmp(result.output.data(), output, result.output.size() * 2),
            label + ": the output differs from a repeat of the run");
  }
  if (!twoPasses) return result;
  std::deque<MoeGgufExpertParams> passes;
  const MetalBuffer gate = zeros(backend, b.moe.scratch.expertIntermediate.sizeBytes(), "moe-two-pass-gate");
  // The grouped rows of the steps' tiles, as many as a gather writes into a grouped input.
  const MetalBuffer grouped = zeros(backend, b.moe.scratch.expertIntermediate.sizeBytes() / kIntermediate * kHidden,
                                    "moe-two-pass-grouped");
  CommandGraph gathers;
  const std::vector<ComputeDispatch> reference = fullGridsTwoPasses(graph, gate, passes, gathers, grouped);
  std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
  static_cast<void>(backend.submitCommandAsync(reference).wait());
  require(!std::memcmp(result.output.data(), output, result.output.size() * 2),
          label + ": the output differs from the full grids' and two gate/up passes'");
  return result;
}

// One model's column cases: its plans of one and two rows, whose column formats' only expert tiles reach the
// column tile (the lane passes of moe() check 8 and more rows), against the fp64 model and the column tile
// run (columnRoutes, on the grouping's GPU-written tile descriptors). gguf-moe-biased runs it on its
// column-format fixtures; every build whose intermediate holds two 256-input superblocks runs it on a down
// of one (below in moe()). Each run reuses the caller's products map for the same buffers and model, whose
// rows it keys; a different model builds its own.
int columnRuns(MetalBackend &backend, Buffers &b, const Model &m, const std::string &formats,
               std::map<std::pair<uint32_t, uint32_t>, GateUp> &products, Stats &stats) {
  int failures = 0;
  for (const uint32_t rows : {1u, 2u}) {
    const MoePlan plan = MoE::plan(m.shape, rows, moeConfig(backend, MoeExpertTile::M8));
    const std::string label = formats + " column rows=" + std::to_string(rows);
    const MoeRun run = runPlan(backend, m, b, plan, products, stats, label);
    const bool column = std::find(run.column.begin(), run.column.end(), true) != run.column.end();
    printf("%-20s column rows=%u: column tile %s, against fp64 %s\n", formats.c_str(), rows,
           column ? "ran" : "did not run", column ? "ok" : "FAIL");
    if (!column) ++failures;
  }
  return failures;
}

// Each buffer a decode plan and a 32- and a 64-row prefill plan reach (the
// latter where the routing has 64-row passes), at its extent and one element
// short, and each weight: the planes of every shared expert tensor and each
// region of every chunk of the routed experts
// (a floor chunk and elastic chunks of other slots, the last holding fewer),
// whose rows fill whole tiles, in units of a row's group of 32 inputs or meta
// unit (metal/abi/QuantFormat.h), also of routed formats with a second plane
// (Q5_K, Q6_K and Q3_K), and a gated shared expert's scalar gate's fp32
// weights. A region of the floor chunk or of an elastic chunk one element
// short, chunks that hold fewer slots than the block, a floor or elastic
// chunks of more slots than their views hold and a malformed list of them
// are refused where the chunks are made (ExpertChunks::of); a block
// without chunks, or with chunks made for another block, is refused by its
// MoE.
void bufferExtents(MetalBackend &backend) {
  const MoeShape shape = kShape;
  const Model m = makeModel(backend, shape, 0, false);
  Buffers b;
  b.moe.input = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-input");
  b.moe.residual = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  std::vector<MoePlan> plans{MoE::plan(shape, SPLASH_DRAFT_QUERY_ROWS, moeConfig(backend, MoeExpertTile::M8)),
                             MoE::plan(shape, 33, moeConfig(backend, MoeExpertTile::M32))};
  if (kWideTiles && !mmaTiles(backend)) plans.push_back(MoE::plan(shape, 65, MoeConfig{MoeExpertTile::M64}));
  for (const MoePlan &plan : plans) {
    allocate(backend, b, plan);
    splash::test::requireMoeExtents(backend, b.moe, m.weights, plan);
  }
  const MoePlan plan = MoE::plan(shape, 33, moeConfig(backend, MoeExpertTile::M32));
  allocate(backend, b, plan);
  const BlockMoeWeights &blocks = m.weights;
  const uint32_t floorSlots = kMultiChunkFloorSlots, chunkSlots = kMultiChunkSlots;
  const BlockMoeWeights chunked = chunkedWeights(backend, m, floorSlots, chunkSlots);
  const BlockMoeWeights chunkedPlane1 =
      chunkedWeights(backend, makeModel(backend, shape, Q5K, false), floorSlots, chunkSlots);
  // The chunks `planes`, a floor of `floor` slots and elastic chunks of
  // `elastic` slots each, for the routed experts of `weights`
  // (ExpertChunks::of).
  const auto chunksOf = [](const BlockMoeWeights &weights, std::vector<MetalBuffer> planes, uint32_t floor,
                           uint32_t elastic) {
    return ExpertChunks::of(std::move(planes), floor, elastic, weights.slots, weights.gate.routed, weights.up.routed,
                            weights.down.routed);
  };
  // A weight buffer of the block `base` that `with` puts in its place.
  const auto requireWeightExtent = [&](const BlockMoeWeights &base, const MetalBuffer &buffer, uint64_t bytes,
                                       uint64_t element, const std::string &name, const auto &with) {
    splash::test::requireExtent(backend, buffer, bytes, element, name, [&](CommandGraph &graph, const MetalBuffer &view) {
      BlockMoeWeights changed = base;
      with(changed, view);
      splash::test::addMoeStep(graph, b.moe, changed, plan);
    });
  };
  for (const auto &[member, name, z] : {std::tuple{&BlockMoeWeights::gate, "gate", 0u},
                                        std::tuple{&BlockMoeWeights::up, "up", 1u},
                                        std::tuple{&BlockMoeWeights::down, "down", 2u}}) {
    const QuantizedSegment &tensor = (blocks.*member).shared;
    const QuantFormat &format = kQuantFormats[tensor.formatId];
    const uint64_t groups = uint64_t{tensor.outputSize} * (tensor.inputSize / 32);
    for (const auto &[plane, planeName, unitBytes, units] :
         {std::tuple{&QuantizedSegment::plane0, " plane0", format.plane0_bytes, groups},
          std::tuple{&QuantizedSegment::plane1, " plane1", format.plane1_bytes, groups},
          std::tuple{&QuantizedSegment::meta, " meta", format.meta_bytes, groups / format.meta_groups}}) {
      // A block without a shared expert has no shared planes.
      if (!unitBytes || !kSharedSlices) continue;
      requireWeightExtent(blocks, tensor.*plane, units * unitBytes, unitBytes,
                          std::string("MoE shared ") + name + planeName,
                          [&](BlockMoeWeights &changed, const MetalBuffer &view) {
                            (changed.*member).shared.*plane = view;
                          });
    }
    // Each region of each chunk of the routed experts, of its slots' rows.
    for (const BlockMoeWeights *weights : {&chunked, &chunkedPlane1}) {
      const QuantizedSegment &routed = (weights->*member).routed;
      const QuantFormat &routedFormat = kQuantFormats[routed.formatId];
      const uint64_t slotGroups = uint64_t{routed.outputSize / weights->slots} * (routed.inputSize / 32);
      const std::vector<MetalBuffer> &planes = *weights->chunks.planes();
      for (uint32_t chunk = 0, first = 0; first < weights->slots; first += chunk++ ? chunkSlots : floorSlots) {
        const uint64_t held = std::min(chunk ? chunkSlots : floorSlots, weights->slots - first);
        for (const auto &[plane, planeName, unitBytes, units] :
             {std::tuple{0u, " plane0", routedFormat.plane0_bytes, slotGroups},
              std::tuple{1u, " plane1", routedFormat.plane1_bytes, slotGroups},
              std::tuple{2u, " meta", routedFormat.meta_bytes, slotGroups / routedFormat.meta_groups}}) {
          if (!unitBytes) continue;
          const size_t entry = size_t{chunk} * MOE_EXPERT_CHUNK_ADDRESSES + z * 3 + plane;
          requireWeightExtent(*weights, planes[entry], held * units * unitBytes, unitBytes,
                              std::string("MoE expert ") + name + " chunk " + std::to_string(chunk) + planeName,
                              [&](BlockMoeWeights &changed, const MetalBuffer &view) {
                                std::vector<MetalBuffer> replaced = planes;
                                replaced[entry] = view;
                                changed.chunks = chunksOf(changed, std::move(replaced), floorSlots, chunkSlots);
                              });
        }
      }
    }
  }
  // Chunks without the last, a floor or elastic chunks of no slots or of
  // more slots than their views hold, or a list that ends inside a chunk.
  const std::vector<MetalBuffer> &planes = *chunked.chunks.planes();
  const auto refused = [&](std::vector<MetalBuffer> changed, uint32_t floor, uint32_t elastic,
                           std::string_view expected, const std::string &what) {
    splash::test::rejects([&] { static_cast<void>(chunksOf(chunked, std::move(changed), floor, elastic)); },
                          expected, "MoE expert chunks that " + what + " were made");
  };
  refused({planes.begin(), planes.end() - MOE_EXPERT_CHUNK_ADDRESSES}, floorSlots, chunkSlots,
          "MoE expert chunks hold", "hold fewer slots than the block");
  refused(planes, 0, chunkSlots, "MoE expert chunks hold", "have a floor of no slots");
  refused(planes, floorSlots, 0, "MoE expert chunks hold", "have elastic chunks of no slots");
  refused(planes, floorSlots + 1, chunkSlots, "MoE expert gate chunk 0 plane0 buffer holds",
          "have a floor of more slots than the floor chunk's views");
  refused(planes, floorSlots, chunkSlots + 1, "MoE expert gate chunk 1 plane0 buffer holds",
          "have elastic chunks of more slots than their views");
  refused({planes.begin(), planes.end() - 1}, floorSlots, chunkSlots, "MoE expert chunks take",
          "end inside a chunk");
  // A block without chunks, or with the chunks made for another block's
  // routed formats.
  for (const auto &[chunks, expected, what] :
       {std::tuple{ExpertChunks{}, "MoE routed experts have no chunks", "no chunks"},
        std::tuple{chunkedPlane1.chunks, "MoE expert chunks were checked for another block",
                   "chunks checked for another block"}}) {
    BlockMoeWeights changed = chunked;
    changed.chunks = chunks;
    CommandGraph graph;
    splash::test::rejects([&] { splash::test::addMoeStep(graph, b.moe, changed, plan); }, expected,
                          std::string("a block's MoE with ") + what + " was accepted");
    require(graph.empty(), std::string("a block's MoE with ") + what + " encoded a dispatch");
  }
  if (shape.sharedGate)
    requireWeightExtent(blocks, blocks.sharedScalarGate.plane0, uint64_t{kHidden} * 4, 4,
                        "MoE shared scalar gate weight", [](BlockMoeWeights &changed, const MetalBuffer &view) {
                          changed.sharedScalarGate.plane0 = view;
                        });
}

// The int8 passes (MoeConfig::int8Passes) of a block whose six projections are one format: af4g64 and af5g64, which
// the passes take (quant_moe_int8_format, and so moeInt8Experts for the block), run them, each pass inside the int8
// rule's interval, a row's result the same in every chunk (its codes and sums depend on its own inputs alone); af3g64,
// which the int8 tile does not take, and Q8_0, which it takes for dense projections alone, keep the staged passes,
// and so does a plan without int8Passes (--activations bf16). As the plans select them, the passes run only
// where the device's family runs the int8 prefill tile (ProjectionCalibration::prefillInt8: not Apple9, where the
// tile's int8 fragments do not compute these products); elsewhere every plan keeps the staged passes. The wide
// fixtures of gguf-moe-e512 and gguf-moe-sigmoid (experts of 640 and 512 on a hidden size of 256) run them too.
int int8Experts(MetalBackend &backend) {
  int failures = 0;
  // The int8 passes are compiled for the SiLU routings' shared slices alone (moeInt8Experts).
  if (!kShape.compiledRouting()->activationSuffix.empty()) {
    printf("int8 passes: not compiled for the routing\n");
    return 0;
  }
  const bool runs =
      splash::ops::Linear(backend.capabilities(), splash::ops::Int8Activations::On, splash::ops::StepKind::Prefill).calibration().projection.prefillInt8;
  if (!runs)
    printf("int8 passes: not run here (the device's family does not run the int8 prefill tile); every plan keeps the "
           "staged passes\n");
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden);
  for (float &v : b.residual) v = bf16(0.1f * v);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  for (const Fmt f : {fmtNamed("af4g64"), fmtNamed("af5g64"), fmtNamed("q80"), fmtNamed("af3g64")}) {
    const Model m = makeModel(backend, kShape, f, false, true);
    std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
    const bool takes = quant_moe_int8_format(f);
    const splash::ops::BlockMoeWeights *block = &m.weights;
    if (splash::ops::moeInt8Experts(kShape, {&block, 1}) != takes) {
      printf("  %s: moeInt8Experts %s the block FAIL\n", fmtName(f), takes ? "refuses" : "takes");
      ++failures;
    }
    for (const bool on : {true, false}) {
      const int before = failures;
      Stats stats;
      MoeRun widest;
      uint32_t compared = 0;
      for (const uint32_t rows : {kMaximumRows, 33u, 16u, 1u}) {
        MoeConfig config = moeConfig(backend, MoeExpertTile::M32);
        config.int8Passes = on && runs && takes;
        const MoePlan plan = MoE::plan(kShape, rows, config);
        const std::string label = std::string(fmtName(f)) + (on ? " int8" : " staged") + " prefill rows=" +
                                  std::to_string(rows);
        allocate(backend, b, plan);
        CommandGraph graph;
        splash::test::addMoeStep(graph, b.moe, m.weights, plan);
        const bool ran = std::ranges::any_of(graph.dispatches(), [](const ComputeDispatch &d) {
          return d.pipelineName.starts_with("moe_expert_int8_");
        });
        if (ran != (on && takes && runs)) {
          printf("  %s: %s the int8 passes FAIL\n", label.c_str(), ran ? "ran" : "did not run");
          ++failures;
        }
        const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
        if (widest.output.empty()) {
          widest = result;
          continue;
        }
        if (on && takes && runs) {
          // Every row of a narrower chunk is the widest chunk's, bitwise, whatever tiles its routes ran.
          for (uint32_t r = 0; r < rows; ++r, ++compared)
            if (!std::equal(result.output.begin() + uint64_t{r} * kHidden,
                            result.output.begin() + uint64_t{r + 1} * kHidden,
                            widest.output.begin() + uint64_t{r} * kHidden)) {
              printf("  %s: row %u differs from the %u-row chunk's FAIL\n", label.c_str(), r, kMaximumRows);
              ++failures;
              break;
            }
        }
      }
      printf("%-8s %s prefill 263/33/16/1: gate/up worst %.1e, down %.1e of sum|x w|, %u rows bitwise the widest "
             "chunk's %s\n",
             fmtName(f), on && takes && runs ? "int8  " : "staged", stats.gateUpWorst, stats.downWorst, compared,
             failures > before ? "FAIL" : "ok");
    }
  }
  return failures;
}

int moe(MetalBackend &backend) {
  int failures = 0;
  // Shader validation raises the two-partition staged gate/up dispatch to 34 KiB.
  const char *validation = std::getenv("MTL_SHADER_VALIDATION");
  const bool stagedSplitFits = !validation || std::strcmp(validation, "0") == 0 ||
                               backend.capabilities().maxThreadgroupMemoryBytes >= 34 * 1024;
  if (!stagedSplitFits)
    printf("staged decode with two K partitions: skipped (34 KiB with shader validation exceeds device limit)\n");
  if (!kWideTiles) printf("64-row tiles: not compiled for the routing's two shared slices\n");
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden);
  for (float &v : b.residual) v = bf16(0.1f * v);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  const MoeShape shape = kShape;
  // A model's prefill on the staged 32-row tiles, whose live-row matmuls
  // (moe_live_rows) differ by chunk, with the router on each float tile: a
  // row's result is the same in every chunk on one tile (either tile's scores
  // of a row depend on that row alone). With the simdgroup router each chunk
  // runs on 64-row tiles too (kWideTiles), every row bitwise its result on
  // 32-row tiles: its routes run the same tile kinds on both (an expert's only
  // tile of at most GGUF_COLUMN_ROWS rows is its only tile on either), and the
  // 64-row matmul sums a row's products in the order of the 8-, 16- and 32-row
  // ones.
  const auto prefill32 = [&](const Model &m, std::map<std::pair<uint32_t, uint32_t>, GateUp> &products,
                             const std::string &formats) {
    for (const FloatTile router : floatTiles(backend)) {
      const int before = failures;
      Stats stats;
      MoeRun widest, previous;
      uint32_t compared = 0, acrossKinds = 0, sixtyFour = 0;
      for (const uint32_t rows : {kMaximumRows, 33u, 16u}) {
        MoeConfig config = moeConfig(backend, MoeExpertTile::M32);
        config.ggufRouterTile = router;
        const MoePlan plan = MoE::plan(shape, rows, config);
        const std::string label = formats + " prefill rows=" + std::to_string(rows) +
                                  (router == FloatTile::NeuralAccelerator ? " (accelerator router)" : "");
        const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
        if (router == FloatTile::Simdgroup && kWideTiles && !mmaTiles(backend)) {
          config.expertTile = MoeExpertTile::M64;
          const MoeRun wide = runPlan(backend, m, b, MoE::plan(shape, rows, config), products, stats,
                                      label + " (64-row tiles)");
          const RowComparison c = compareRows(wide, result, rows);
          sixtyFour += c.compared;
          if (c.compared != rows || c.differ) {
            printf("  %s: on 64-row tiles %u of %u rows compared bitwise, %u differ FAIL\n", label.c_str(),
                   c.compared, rows, c.differ);
            ++failures;
          }
        }
        if (widest.output.empty()) {
          Stats repeat;
          failures += compareRepeat(result, runPlan(backend, m, b, plan, products, repeat, label + " repeat"),
                                    label);
          widest = previous = result;
          continue;
        }
        const RowComparison c = compareChunks(result, widest, previous, rows, label);
        compared += c.compared;
        acrossKinds += c.acrossKinds;
        failures += c.differ > 0;
        previous = result;
      }
      printf("%-20s staged   prefill 263/33/16 (32-row tiles, %s router): gate/up %.2f%% and down %.2f%% of outputs "
             "differ from bf16(fp64), errors at most %.1e/%.1e of sum|x w|, %u rows compared bitwise, %u across tile "
             "kinds, %u on 64-row tiles bitwise %s\n",
             formats.c_str(), router == FloatTile::NeuralAccelerator ? "accelerator" : "simdgroup",
             100.0 * stats.gateUpFlips / (stats.outputs / 2), 100.0 * stats.downFlips / stats.outputs, stats.gateUpWorst,
             stats.downWorst, compared, acrossKinds, sixtyFour, failures > before ? "FAIL" : "ok");
    }
  };
  // The models of every format (makeModel); a biased routing's, the formats
  // of the model it serves alone, which every other build sweeps through the
  // same tiles: NVFP4 gate and up with NVFP4 down of 64-element blocks (rows
  // of 320, not whole 256-element ones), Q5_K gate and up with Q8_0 down, and
  // gate and up in two formats (the _mixed pass).
  std::vector<std::array<Fmt, 6>> models;
  if (kShape.selectionBias) {
    for (const auto &[gate, up, down] : {std::array<const char *, 3>{"nvfp4", "nvfp4", "nvfp464"},
                                         std::array<const char *, 3>{"q5k", "q5k", "q80"},
                                         std::array<const char *, 3>{"q5k", "nvfp4", "q80"},
                                         std::array<const char *, 3>{"iq4nl", "iq4nl", "iq4nl"},
                                         std::array<const char *, 3>{"iq4xs", "iq4xs", "q40"},
                                         std::array<const char *, 3>{"q4k", "q6k", "q40"}})
      models.push_back({fmtNamed(gate), fmtNamed(up), fmtNamed(down), fmtNamed(gate), fmtNamed(up), fmtNamed(down)});
  } else {
    for (int f = 0; f < FMT_COUNT; ++f)
      for (const bool upInGateFormats : {false, true}) models.push_back(modelFormats(shape, f, upInGateFormats));
  }
  for (const std::array<Fmt, 6> &formatSet : models) {
    const Model m = makeModel(backend, shape, formatSet);
    std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
    const std::string formats = formatNames(m);
    const int before = failures;
    Stats stats;
    MoeRun widest;
    uint32_t compared = 0, acrossKinds = 0;
    // The column tile of the 8-row passes' column formats (moe_mma_column_format: IQ4_NL, and Q4_K, IQ4_XS and Q6_K
    // beside Q4_0 down, which takes none) is reached by a one- or two-row route; the lanes' passes above check 8+
    // rows. Run those cases at 1 and 2 rows against fp64 and require the column path to run (columnRuns).
    const bool columnCase = formats.find("iq4nl") != std::string::npos || formats.find("q40") != std::string::npos;
    if (kShape.selectionBias && columnCase) failures += columnRuns(backend, b, m, formats, products, stats);
    // The rows of a run that differ from the widest dispatch's where their routes ran the same tile kinds.
    const auto compareTo = [&](const MoeRun &run, const MoeRun &widest, const std::string &label) {
      const RowComparison c =
          compareRows(run, widest, uint32_t(std::min(run.output.size(), widest.output.size()) / kHidden));
      compared += c.compared;
      acrossKinds += c.acrossKinds;
      if (c.differ) {
        printf("  %s: %u rows differ from the widest dispatch FAIL\n", label.c_str(), c.differ);
        ++failures;
      }
    };
    const auto compareWidest = [&](const MoeRun &run, const std::string &label) { compareTo(run, widest, label); };
    for (uint32_t lanes = SPLASH_MAXIMUM_BATCH_WIDTH; lanes >= 1; --lanes) {
      const MoePlan plan = MoE::plan(shape, lanes * SPLASH_DRAFT_QUERY_ROWS, moeConfig(backend, MoeExpertTile::M8));
      const std::string label = formats + " staged decode B" + std::to_string(lanes);
      const MoeRun run = runPlan(backend, m, b, plan, products, stats, label);
      // A row's result depends on its own routes and the tile kinds they
      // run only, not on the rows it is batched with (the tile rows of one
      // expert are independent).
      if (widest.output.empty()) {
        Stats repeat;
        failures += compareRepeat(run, runPlan(backend, m, b, plan, products, repeat, label + " repeat"), label);
        widest = run;
      } else {
        compareWidest(run, label);
      }
    }
    // Prefill chunks on the same 8-row tiles.
    for (const uint32_t chunk : {kMaximumRows, 27u, 9u, 8u}) {
      const MoePlan plan = MoE::plan(shape, chunk, moeConfig(backend, MoeExpertTile::M8));
      const std::string label = formats + " staged prefill rows=" + std::to_string(chunk);
      compareWidest(runPlan(backend, m, b, plan, products, stats, label), label);
    }
    // Decode steps in two K partitions (MoeConfig::gateUpPartitions, downPartitions), which sum a row's products in another order than
    // one partition: each pass inside its fp64 interval and bitwise the passes apart in two partitions (runPlan), and
    // a row's output bitwise at every lane count, against the widest step in two partitions.
    MoeRun widestSplit;
    for (uint32_t lanes = 4; stagedSplitFits && lanes >= 1; --lanes) {
      MoeConfig split{MoeExpertTile::M8};
      split.gateUpPartitions = split.downPartitions = 2;
      const MoePlan plan = MoE::plan(shape, lanes * SPLASH_DRAFT_QUERY_ROWS, split);
      const std::string label = formats + " staged decode B" + std::to_string(lanes) + " in two K partitions";
      const MoeRun run = runPlan(backend, m, b, plan, products, stats, label);
      if (widestSplit.output.empty())
        widestSplit = run;
      else
        compareTo(run, widestSplit, label);
    }
    // Steps of 16 and 12 rows on 16-row tiles (selectMoe's decode tile past 8 rows): each pass inside its fp64
    // interval and bitwise the passes apart (runPlan, gguf_moe_test_m16_*), a row bitwise where its routes ran the
    // same tile kinds as in the widest step.
    MoeRun widest16;
    for (const uint32_t rows : {16u, 12u}) {
      const MoePlan plan = MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M16});
      const std::string label = formats + " decode rows=" + std::to_string(rows) + " on 16-row tiles";
      const MoeRun run = runPlan(backend, m, b, plan, products, stats, label);
      if (widest16.output.empty())
        widest16 = run;
      else
        compareTo(run, widest16, label);
    }
    printf("%-20s staged   decode B1-%u (%s12 and 16 rows on 16-row tiles), prefill "
           "263/27/9/8: gate/up %.2f%% and down "
           "%.2f%% of outputs differ from "
           "bf16(fp64), errors at most %.1e/%.1e of sum|x w|, %u rows compared bitwise, %u across tile kinds %s\n",
           formats.c_str(), SPLASH_MAXIMUM_BATCH_WIDTH, stagedSplitFits ? "B1-4 also in two K partitions, " : "",
           100.0 * stats.gateUpFlips / (stats.outputs / 2),
           100.0 * stats.downFlips / stats.outputs,
           stats.gateUpWorst, stats.downWorst, compared, acrossKinds, failures > before ? "FAIL" : "ok");
    prefill32(m, products, formats);
  }
  // A down projection of the formats whose superblocks span 256 of its inputs, Q4_K and Q6_K: Qwen's
  // expert formats, spanning more than one of them. Rows of 512 inputs hold two, and a GGUF stores no such
  // block in rows of fewer (MoeFixture.hpp fitting), which is why the biased cases, whose 320 inputs hold
  // no whole two, give their column tiles to gate/up on a Q4_0 down. With Q4_0 gate and up, whose formats
  // Apple7/8 keep off the column tile, the down is then the fixture's only pass that reaches the column
  // tile: on a 14-core M1 Pro these formats took a one-row expert layer 0.237 ms rather than 0.343
  // (gguf-moe-benchmark 35b, Q4_K gate/up and Q6_K down, 31% faster).
  if (kIntermediate % 256 != 0 || kIntermediate < 512)
    printf("column down of two blocks: skipped (%u inputs hold fewer than two of the formats' 256-input blocks)\n",
           kIntermediate);
  else
    for (const Fmt down : {fmtNamed("q4k"), fmtNamed("q6k")}) {
      const Model m = makeModel(backend, shape,
                                {fmtNamed("q40"), fmtNamed("q40"), down, fmtNamed("q40"), fmtNamed("q40"), down});
      std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
      Stats stats;
      failures += columnRuns(backend, b, m, formatNames(m), products, stats);
    }
  return failures;
}

// Concentrated and skewed loads: a router whose expert e scores 4 x[e], and
// rows whose first kExperts inputs rank the experts, the first at 1, the next
// expert at 0.5. When experts outnumber hidden columns, paired experts read
// the same column with opposite signs; the remaining inputs stay below 0.5.
// Every row (Concentrated) or
// six of every eight (Skewed) route to experts 0 and 1 first, the others to
// expert row % kExperts and the next. On the staged 32-row tiles of the
// Q4_K gate/up model, 1, 12 and 48 rows leave ragged tiles of 8- and 16-row
// matmuls; at 256 rows the concentrated load fills whole tiles and the skewed
// one leaves 16-row tails. A row's result is the same at every row count, and
// on 64-row tiles (kWideTiles), whose 256 concentrated rows fill four whole
// tiles of each of experts 0 and 1 and whose skewed tails run 8- to 64-row
// matmuls, bitwise its result on 32-row tiles.
int routingLoads(MetalBackend &backend) {
  enum class Load { Concentrated, Skewed };
  const MoeShape shape = kShape;
  Model m = makeModel(backend, shape, Q4K, true);
  m.router.values.assign(uint64_t{kExperts} * kHidden, 0.0f);
  static_assert(kExperts <= 2 * kHidden, "the routing fixture holds two experts per input column");
  const auto column = [](uint32_t expert) { return expert % kHidden; };
  const auto sign = [](uint32_t expert) { return expert < kHidden ? 1.0f : -1.0f; };
  for (uint32_t e = 0; e < kExperts; ++e)
    m.router.values[uint64_t{e} * kHidden + column(e)] = 4.0f * sign(e);
  m.router.segment = floatSegment(backend, m.router.values, kExperts, kHidden);
  m.weights.router = m.router.segment;
  const std::string formats = formatNames(m);
  int failures = 0;
  for (const Load load : {Load::Concentrated, Load::Skewed}) {
    const std::string name = load == Load::Concentrated ? "concentrated" : "skewed";
    Buffers b;
    b.input = activations(uint64_t{kMaximumRows} * kHidden);
    b.residual = activations(uint64_t{kMaximumRows} * kHidden);
    for (float &v : b.residual) v = bf16(0.1f * v);
    for (uint32_t r = 0; r < kMaximumRows; ++r) {
      const uint32_t first = load == Load::Concentrated || r % 8 < 6 ? 0 : r % kExperts;
      const uint32_t next = (first + 1) % kExperts;
      for (uint32_t c = 0; c < std::min(kExperts, kHidden); ++c)
        b.input[uint64_t{r} * kHidden + c] = bf16(0.01 * c * std::min(1.0, 16.0 / kExperts));
      b.input[uint64_t{r} * kHidden + column(first)] = sign(first);
      b.input[uint64_t{r} * kHidden + column(next)] = bf16(0.5f * sign(next));
    }
    b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
    b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
    b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
    std::map<std::pair<uint32_t, uint32_t>, GateUp> products;
    Stats stats;
    MoeRun widest, previous;
    uint32_t compared = 0, acrossKinds = 0, sixtyFour = 0;
    const int before = failures;
    for (const uint32_t rows : {256u, 48u, 12u, 1u}) {
      const MoePlan plan = MoE::plan(shape, rows, moeConfig(backend, MoeExpertTile::M32));
      const std::string label = formats + " " + name + " prefill rows=" + std::to_string(rows);
      const MoeRun result = runPlan(backend, m, b, plan, products, stats, label);
      const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t first = load == Load::Concentrated || r % 8 < 6 ? 0 : r % kExperts;
        require(selected[r * kRoutes] == first && selected[r * kRoutes + 1] == (first + 1) % kExperts,
                label + ": fixture routes to its intended first two experts");
      }
      if (kWideTiles && !mmaTiles(backend)) {
        const MoeRun wide = runPlan(backend, m, b, MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M64}), products,
                                    stats, label + " (64-row tiles)");
        const RowComparison w = compareRows(wide, result, rows);
        sixtyFour += w.compared;
        if (w.compared != rows || w.differ) {
          printf("  %s: on 64-row tiles %u of %u rows compared bitwise, %u differ FAIL\n", label.c_str(), w.compared,
                 rows, w.differ);
          ++failures;
        }
      }
      if (widest.output.empty()) {
        Stats repeat;
        failures +=
            compareRepeat(result, runPlan(backend, m, b, plan, products, repeat, label + " repeat"), label);
        widest = previous = result;
        continue;
      }
      const RowComparison c = compareChunks(result, widest, previous, rows, label);
      compared += c.compared;
      acrossKinds += c.acrossKinds;
      failures += c.differ > 0;
      previous = result;
    }
    printf("%-20s staged   prefill 256/48/12/1 (32-row tiles, %s routing): gate/up %.2f%% and down %.2f%% of "
           "outputs differ from bf16(fp64), errors at most %.1e/%.1e of sum|x w|, %u rows compared bitwise, %u across "
           "tile kinds, %u on 64-row tiles bitwise %s\n",
           formats.c_str(), name.c_str(), 100.0 * stats.gateUpFlips / (stats.outputs / 2),
           100.0 * stats.downFlips / stats.outputs, stats.gateUpWorst, stats.downWorst, compared, acrossKinds,
           sixtyFour, failures > before ? "FAIL" : "ok");
  }
  return failures;
}

// A router of a quantized format's native rows, as an MLX checkpoint's
// quantized router loads, routes as the F32 values the token gather decodes
// from them: the same experts, routing weights and outputs bit for bit, in
// decode at one lane to a full batch and in prefill with the router on each float
// tile.
int nativeRouter(MetalBackend &backend) {
  const MoeShape shape = kShape;
  Model m = makeModel(backend, shape, Q4K, true);
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden);
  for (float &v : b.residual) v = bf16(0.1f * v);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  // A plan's routes, routing weights and output rows.
  const auto run = [&](const MoePlan &plan, const QuantizedSegment &router) {
    allocate(backend, b, plan);
    m.weights.router = router;
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, m.weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const uint64_t routes = uint64_t{plan.rows()} * kRoutes * 4, output = uint64_t{plan.rows()} * kHidden * 2;
    std::vector<uint8_t> bytes(2 * routes + output);
    std::memcpy(bytes.data(), b.moe.scratch.selectedExperts.contents(), routes);
    std::memcpy(bytes.data() + routes, b.moe.scratch.routingWeights.contents(), routes);
    std::memcpy(bytes.data() + 2 * routes, b.moe.output.contents(), output);
    return bytes;
  };
  int failures = 0;
  for (const Fmt f : {Fmt(GGUF_FMT_AF8G64), Q80}) {
    const std::vector<uint8_t> native = makeNative(f, kExperts, kHidden, rng);
    const QuantizedSegment rows =
        QuantizedSegment::rows(f, kExperts, kHidden, upload(backend, native.data(), native.size(), "router-rows"));
    const QuantizedSegment values = gatheredValues(backend, f, kExperts, kHidden, rows.plane0);
    std::vector<std::pair<std::string, MoePlan>> plans;
    for (uint32_t lanes = 1; lanes <= SPLASH_MAXIMUM_BATCH_WIDTH; ++lanes)
      plans.emplace_back("decode B" + std::to_string(lanes),
                         MoE::plan(shape, lanes * SPLASH_DRAFT_QUERY_ROWS, moeConfig(backend, MoeConfig{}.expertTile)));
    for (const FloatTile tile : floatTiles(backend))
      for (const uint32_t count : {kMaximumRows, 33u, 16u}) {
        MoeConfig config = moeConfig(backend, MoeExpertTile::M32);
        config.ggufRouterTile = tile;
        plans.emplace_back("prefill rows=" + std::to_string(count) +
                               (tile == FloatTile::NeuralAccelerator ? " (accelerator router)" : ""),
                           MoE::plan(shape, count, config));
      }
    int formatFailures = 0;
    for (const auto &[label, plan] : plans)
      if (run(plan, values) != run(plan, rows)) {
        printf("  %s router %s: routes, weights or outputs differ from its F32 values' FAIL\n",
               kQuantFormats[f].name, label.c_str());
        ++formatFailures;
      }
    printf("%-20s %s router: decode B1-%u, prefill 263/33/16 on both float tiles route and output as its F32 "
           "values bit for bit %s\n",
           formatNames(m).c_str(), kQuantFormats[f].name, SPLASH_MAXIMUM_BATCH_WIDTH, formatFailures ? "FAIL" : "ok");
    failures += formatFailures;
  }
  return failures;
}

} // namespace

// The kernels read each routed expert from the slot its table names: the
// experts in slots permuted by sigma, with each expert's router row and scales
// moved to match (expert e routes as e' did where sigma(e) = e'), give the
// identity table's output bit for bit, in decode and in prefill.
// A biased routing's bias of `m` for the permuted experts `sigma` names
// (expert e the model's sigma(e)), as their router rows; none without one.
template <class Sigma> MetalBuffer permutedBias(MetalBackend &backend, const Model &m, Sigma sigma) {
  if (!kShape.selectionBias) return {};
  std::vector<float> bias(kExperts);
  for (uint32_t expert = 0; expert < kExperts; ++expert) bias[expert] = m.bias[sigma(expert)];
  return moe_fixture::upload(backend, bias.data(), bias.size() * sizeof(float), "permuted-bias");
}
// The expert scales of `m` for the permuted experts `sigma` names, as their
// router rows (ops::BlockMoeWeights::expertScales).
template <class Sigma> MetalBuffer permutedScales(MetalBackend &backend, const Model &m, Sigma sigma) {
  std::vector<float> scales(m.scales.size());
  for (uint32_t z = 0; z < 3; ++z)
    for (uint32_t expert = 0; expert < kExperts; ++expert)
      scales[z * kExperts + expert] = float(m.scale(z, sigma(expert)));
  return moe_fixture::upload(backend, scales.data(), scales.size() * sizeof(float), "permuted-scales");
}

int permutedSlots(MetalBackend &backend) {
  const MoeShape shape = kShape;
  const auto sigma = [](uint32_t expert) { return (expert * 7 + 3) % kExperts; };
  const Model m = makeModel(backend, shape, 0, false);
  Model permuted = m;
  MetalBuffer table = backend.allocateBuffer(uint64_t{kExperts} * sizeof(uint32_t), BufferStorage::Shared,
                                             "permuted-slots");
  std::vector<float> router(m.router.values.size());
  for (uint32_t expert = 0; expert < kExperts; ++expert) {
    static_cast<uint32_t *>(table.contents())[expert] = sigma(expert);
    std::copy_n(m.router.row(sigma(expert)), kHidden, router.begin() + uint64_t{expert} * kHidden);
  }
  permuted.weights.slotTable = table;
  permuted.weights.router = floatSegment(backend, router, kExperts, kHidden);
  permuted.weights.selectionBias = permutedBias(backend, m, sigma);
  permuted.weights.expertScales = permutedScales(backend, m, sigma);
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  const auto run = [&](const Model &model, const MoePlan &plan) {
    allocate(backend, b, plan);
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, model.weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
    return std::vector<uint16_t>(output, output + uint64_t{plan.rows()} * kHidden);
  };
  int failures = 0;
  for (const MoePlan &plan : {MoE::plan(shape, SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_DRAFT_QUERY_ROWS, moeConfig(backend, MoeExpertTile::M8)),
                              MoE::plan(shape, kMaximumRows, moeConfig(backend, MoeExpertTile::M32))})
    if (run(m, plan) != run(permuted, plan)) {
      printf("  permuted slots, %u rows: the output differs from the identity table's FAIL\n", plan.rows());
      ++failures;
    }
  printf("%-20s staged   permuted slot table, decode B%u and prefill %u: %s\n", formatNames(m).c_str(),
         SPLASH_MAXIMUM_BATCH_WIDTH, kMaximumRows, failures ? "FAIL" : "ok");
  return failures;
}

// The kernels find a slot in its chunk (moe_expert_chunk): the experts copied
// into a floor chunk of kMultiChunkFloorSlots slots and elastic chunks of
// kMultiChunkSlots, the last of fewer, in slots permuted by sigma across the
// floor and elastic chunks as permutedSlots permutes them, give the
// output of the one chunk and identity table bit for bit, in decode of one
// lane to a full batch and prefill 33 and 263 (column tiles in decode, and gate and up in one pass
// in their own formats and in the gate's), each in the first formats and in
// Q5_K's, whose formats have a second plane, so every chunk's plane1 regions
// are read.
int chunkedSlots(MetalBackend &backend) {
  const MoeShape shape = kShape;
  const auto sigma = [](uint32_t expert) { return (expert * 7 + 3) % kExperts; };
  Buffers b;
  b.input = activations(uint64_t{kMaximumRows} * kHidden);
  b.residual = activations(uint64_t{kMaximumRows} * kHidden);
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{kMaximumRows} * kHidden * 2, "moe-output");
  const auto run = [&](const BlockMoeWeights &weights, const MoePlan &plan) {
    allocate(backend, b, plan);
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
    return std::vector<uint16_t>(output, output + uint64_t{plan.rows()} * kHidden);
  };
  int failures = 0;
  for (const bool upInGateFormats : {false, true}) {
    for (const int format : {0, int(Q5K)}) {
      const Model m = makeModel(backend, shape, format, upInGateFormats);
      BlockMoeWeights chunked = chunkedWeights(backend, m, kMultiChunkFloorSlots, kMultiChunkSlots);
      MetalBuffer table = backend.allocateBuffer(uint64_t{kExperts} * sizeof(uint32_t), BufferStorage::Shared,
                                                 "chunked-slots");
      std::vector<float> router(m.router.values.size());
      for (uint32_t expert = 0; expert < kExperts; ++expert) {
        static_cast<uint32_t *>(table.contents())[expert] = sigma(expert);
        std::copy_n(m.router.row(sigma(expert)), kHidden, router.begin() + uint64_t{expert} * kHidden);
      }
      chunked.slotTable = table;
      chunked.router = floatSegment(backend, router, kExperts, kHidden);
      chunked.selectionBias = permutedBias(backend, m, sigma);
      chunked.expertScales = permutedScales(backend, m, sigma);
      std::vector<MoePlan> plans;
      for (uint32_t lanes = 1; lanes <= SPLASH_MAXIMUM_BATCH_WIDTH; ++lanes)
        plans.push_back(MoE::plan(shape, lanes * SPLASH_DRAFT_QUERY_ROWS, moeConfig(backend, MoeExpertTile::M8)));
      for (const uint32_t rows : {33u, kMaximumRows})
        plans.push_back(MoE::plan(shape, rows, moeConfig(backend, MoeExpertTile::M32)));
      int tileFailures = 0;
      for (const MoePlan &plan : plans)
        if (run(m.weights, plan) != run(chunked, plan)) {
          printf("  chunked slots, %u rows: the output differs from one chunk's FAIL\n", plan.rows());
          ++tileFailures;
        }
      printf("%-20s staged   a floor of %u slots and chunks of %u, permuted slots, decode B1-%u and prefill 33/%u: "
             "%s\n",
             formatNames(m).c_str(), kMultiChunkFloorSlots, kMultiChunkSlots, SPLASH_MAXIMUM_BATCH_WIDTH, kMaximumRows,
             tileFailures ? "FAIL" : "ok");
      failures += tileFailures;
    }
  }
  return failures;
}

// A decode step whose lanes hold fewer rows than the step routes its lanes'
// rows alone (MoeBuffers::laneRows): a routed route of a row of no lane
// stays out of every tile with the route row ~0u, every other route
// round-trips and the tiles hold exactly those routes, a row of no lane stays
// finite (its residual and shared expert), and every lane's row's output is
// bitwise the all-rows run's, where its routes run the same tile kinds (a
// row's output depends on its own routes and their tile kinds only). Lanes
// that hold every row of the step route as the all-rows grouping, bitwise.
// The rows and the router are the case's own, so those kinds are: every row
// routes experts 0 to kTopK - 2 and, but for each lane's first row, which
// takes expert kTopK + lane alone (the column tile in both runs), expert
// kTopK - 1, whose tiles stay staged in both runs. The steps: a full batch's
// lanes of 8, 5, 2, 1, 7, 3, 8 and 1 rows packed from row 0 of a step of 64,
// its last 29 rows of no lane; and lanes of 6, 2, 3, 1, 4, 5, 1 and 7 rows at
// rows 2, 10, 18, 21, 26, 33, 40 and 50 of a step of 60, the rows around them
// of no lane.
int laneRowsRoute(MetalBackend &backend, const std::string &name, uint32_t rows,
                  const std::vector<SplashLaneRows> &lanes) {
  const MoeShape shape = kShape;
  static_assert(kTopK + SPLASH_MAXIMUM_BATCH_WIDTH <= std::min(kExperts, kHidden) && kExperts <= 2 * kHidden,
                "each lane's first row has an expert of its own, each expert a router column");
  int failures = 0;
  Model m = makeModel(backend, shape, 0, false);
  // Expert e scores 4 x[e % kHidden], negated past kHidden (routingLoads).
  m.router.values.assign(uint64_t{kExperts} * kHidden, 0.0f);
  for (uint32_t e = 0; e < kExperts; ++e)
    m.router.values[uint64_t{e} * kHidden + e % kHidden] = e < kHidden ? 4.0f : -4.0f;
  m.router.segment = floatSegment(backend, m.router.values, kExperts, kHidden);
  m.weights.router = m.router.segment;
  // A biased routing's biases are zero here, so that its sigmoid keys rank
  // the experts as their inputs do.
  if (kShape.selectionBias) {
    m.bias.assign(kExperts, 0.0f);
    m.weights.selectionBias = moe_fixture::upload(backend, m.bias.data(), m.bias.size() * sizeof(float), "zero-bias");
  }
  const MoePlan plan = MoE::plan(shape, rows, moeConfig(backend, MoeExpertTile::M8));
  const uint32_t tileRows = plan.tileRows();
  // Each row's lane, or none.
  constexpr uint32_t kNoLane = UINT32_MAX;
  std::vector<uint32_t> laneOf(rows, kNoLane);
  for (uint32_t lane = 0; lane < lanes.size(); ++lane)
    std::fill_n(laneOf.begin() + lanes[lane].first, lanes[lane].rows, lane);
  const auto own = [&](uint32_t row) { return laneOf[row] != kNoLane && row == lanes[laneOf[row]].first; };
  // Lanes of eight rows, the last of the rest, that hold every row of the
  // step.
  std::vector<SplashLaneRows> every;
  for (uint32_t first = 0; first < rows; first += 8) every.push_back({first, std::min(8u, rows - first)});
  if (every.size() > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::logic_error("a step of more rows than the most lanes of 8");
  // Inputs within 0.25 of zero, which score an expert at most 1, and a row's
  // route k at 1 - k / (2 kTopK), which scores its expert above 2.
  std::mt19937 generator(0x5e1);
  std::uniform_real_distribution<float> near(-0.25f, 0.25f);
  Buffers b;
  b.input.resize(uint64_t{rows} * kHidden);
  b.residual.resize(uint64_t{rows} * kHidden);
  for (std::vector<float> *values : {&b.input, &b.residual})
    for (float &v : *values) v = bf16(near(generator));
  const auto routeInput = [](uint32_t k) { return bf16(1.0 - k / (2.0 * kTopK)); };
  for (uint32_t row = 0; row < rows; ++row) {
    float *x = b.input.data() + uint64_t{row} * kHidden;
    for (uint32_t k = 0; k + 1 < kTopK; ++k) x[k] = routeInput(k);
    x[kTopK - 1] = own(row) ? 0.0f : routeInput(kTopK - 1);
    if (own(row)) x[kTopK + laneOf[row]] = routeInput(kTopK - 1);
  }
  b.moe.input = bfloatBuffer(backend, b.input, "moe-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-residual");
  b.moe.output = zeros(backend, uint64_t{rows} * kHidden * 2, "moe-output");
  // A run's output rows and, per route, its tile kind: column or not,
  // UINT32_MAX where the run left it out. Without lanes every row routes.
  const auto run = [&](const std::vector<SplashLaneRows> &layout) {
    allocate(backend, b, plan);
    std::memset(b.moe.output.contents(), 0, b.moe.output.sizeBytes());
    b.moe.lanes = uint32_t(layout.size());
    b.moe.laneRows = layout.empty() ? MetalBuffer{}
                                    : upload(backend, layout.data(), layout.size() * sizeof(SplashLaneRows), "lanes");
    CommandGraph graph;
    splash::test::addMoeStep(graph, b.moe, m.weights, plan);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *output = static_cast<const uint16_t *>(b.moe.output.contents());
    const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
    const auto *tiles = static_cast<const MoeTileDescriptor *>(b.moe.scratch.tileDescriptors.contents());
    const std::vector<uint32_t> tileOf = rowTiles(b.moe.scratch, plan, name);
    std::vector<uint32_t> kinds(uint64_t{rows} * kRoutes);
    for (uint32_t route = 0; route < kinds.size(); ++route)
      kinds[route] = routeRows[route] == UINT32_MAX ? UINT32_MAX
                                                    : uint32_t(columnTile(tiles, tileOf[routeRows[route]], tileRows,
                                                                          plan.configuration().ggufTile, m));
    return std::pair{std::vector<uint16_t>(output, output + uint64_t{rows} * kHidden), kinds};
  };
  const auto [allOutput, allKinds] = run({});
  const auto [fullOutput, fullKinds] = run(every);
  const auto [output, kinds] = run(lanes);
  const auto fail = [&](const std::string &what) {
    printf("  %s: %s FAIL\n", name.c_str(), what.c_str());
    ++failures;
  };
  const bool fullBitwise = fullOutput == allOutput && fullKinds == allKinds;
  if (!fullBitwise) fail("lanes that hold every row are not bitwise the all-rows run");

  const MoeScratch &scratch = b.moe.scratch;
  const auto *selected = static_cast<const uint32_t *>(scratch.selectedExperts.contents());
  const auto *routeRows = static_cast<const uint32_t *>(scratch.routeRows.contents());
  const auto *groupedRoutes = static_cast<const uint32_t *>(scratch.groupedRoutes.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(scratch.tileDescriptors.contents());
  const uint32_t tileCount = *static_cast<const uint32_t *>(scratch.tileCount.contents());
  for (uint32_t tile = 0, packed = 0; tile < tileCount; packed += tiles[tile++].rows)
    if (tiles[tile].first_row != packed) fail("a tile's rows do not follow the tile before it's");
  const std::vector<uint32_t> tileOf = rowTiles(scratch, plan, name);
  std::array<uint32_t, kExperts + kSharedSlices> routes{};
  for (uint32_t route = 0; route < rows * kRoutes; ++route) {
    const uint32_t row = route / kRoutes, slot = route % kRoutes;
    if (slot < kTopK) {
      const uint32_t ranked = slot + 1 < kTopK ? slot : own(row) ? kTopK + laneOf[row] : kTopK - 1;
      if (selected[route] != ranked) fail("row " + std::to_string(row) + " left the experts its inputs rank");
    }
    if (slot < kTopK && laneOf[row] == kNoLane) {
      if (routeRows[route] != UINT32_MAX) fail("a route of row " + std::to_string(row) + " of no lane was grouped");
      continue;
    }
    ++routes[selected[route]];
    const uint32_t grouped = routeRows[route];
    if (grouped >= tileOf.size() || tileOf[grouped] == UINT32_MAX || groupedRoutes[grouped] != route ||
        tiles[tileOf[grouped]].expert != selected[route])
      fail("a routed route's grouped row does not round-trip");
  }
  uint32_t occupied = 0;
  for (const uint32_t count : routes) occupied += (count + tileRows - 1) / tileRows;
  if (tileCount != occupied) fail("the tiles hold other routes than the lanes' rows'");

  // Every lane's row compares, those whose routes ran the column tile too.
  uint32_t compared = 0, column = 0, expected = 0;
  for (uint32_t row = 0; row < rows; ++row) {
    const auto at = [&](const std::vector<uint16_t> &values) { return values.begin() + uint64_t{row} * kHidden; };
    if (laneOf[row] == kNoLane) {
      if (!std::all_of(at(output), at(output) + kHidden, [](uint16_t v) { return (v & 0x7F80) != 0x7F80; }))
        fail("row " + std::to_string(row) + " of no lane is not finite");
      continue;
    }
    ++expected;
    const auto routeKinds = kinds.begin() + uint64_t{row} * kRoutes;
    if (!std::equal(routeKinds, routeKinds + kRoutes, allKinds.begin() + uint64_t{row} * kRoutes)) continue;
    ++compared;
    column += std::find(routeKinds, routeKinds + kRoutes, 1u) != routeKinds + kRoutes;
    if (!std::equal(at(output), at(output) + kHidden, at(allOutput)))
      fail("lane row " + std::to_string(row) + " differs from the all-rows run");
  }
  // Each lane's first row has a routed expert of its own, whose tile is a
  // column tile; Apple7/8's MMA passes run one only for an expert of a
  // moe_mma_column_format projection (columnTile): the routed formats', the
  // first three, whatever the shared expert's.
  const bool columnKinds = moeTile(backend) == MoeGgufTile::Staged ||
                           std::any_of(m.formats.begin(), m.formats.begin() + 3,
                                       [&](gguf_reference::Fmt f) { return moe_mma_column_format(f, tileRows); });
  const size_t columnRows = columnKinds ? lanes.size() : 0;
  if (compared != expected || column != columnRows)
    fail(std::to_string(compared) + " of " + std::to_string(expected) + " lane rows kept their tile kinds, " +
         std::to_string(column) + " of them on the column tile, not every one and " + std::to_string(columnRows));
  printf("%-20s staged   %s, lanes of every row: %s; %u lane rows bitwise, %u with a column-tile route: %s\n",
         formatNames(m).c_str(), name.c_str(), fullBitwise ? "bitwise" : "differs", compared, column,
         failures ? "FAIL" : "ok");
  return failures;
}

// A backend that stages every expert tile (BackendInstrumentation::
// stageExpertTiles, function constant kMoeStagedOnly) runs no column tile:
// eight rows, whose routes leave most of their experts' only tiles at one or
// two rows, which the default passes run on the column tile, give each row
// the bits that the same rows three times over give it, where each of a
// row's experts holds at least its three copies and runs the staged tile. The
// rows that ran a column route on the default passes, and how many of them
// that changed, are counted. The staged backend's run is held to its repeats
// alone: the two-pass reference (gguf_moe_test.metal) takes the column tile.
int stagedTiles(MetalBackend &backend, const char *metallib) {
  if (mmaTiles(backend)) {
    printf("staged-only function constant: skipped on the Apple7/8 MMA expert kernels\n");
    return 0;
  }
  constexpr uint32_t rows = 8, copies = 3;
  const MoeShape shape = kShape;
  MetalBackend staged(metallib);
  splash::metal::BackendInstrumentation::stageExpertTiles(staged);
  const std::mt19937 weights = rng;
  const Model m = makeModel(backend, shape, Q4K, true);
  rng = weights;
  const Model ms = makeModel(staged, shape, Q4K, true);
  Buffers b, bs;
  b.input = activations(uint64_t{rows} * kHidden);
  b.residual = activations(uint64_t{rows} * kHidden);
  for (float &v : b.residual) v = bf16(0.1f * v);
  for (std::vector<float> *values : {&b.input, &b.residual})
    for (uint32_t copy = 1; copy < copies; ++copy)
      values->insert(values->end(), values->begin(), values->begin() + uint64_t{rows} * kHidden);
  bs.input = b.input;
  bs.residual = b.residual;
  const auto upload = [&](MetalBackend &on, Buffers &buffers) {
    buffers.moe.input = bfloatBuffer(on, buffers.input, "moe-input");
    buffers.moe.residual = bfloatBuffer(on, buffers.residual, "moe-residual");
    buffers.moe.output = zeros(on, uint64_t{copies} * rows * kHidden * 2, "moe-output");
  };
  upload(backend, b);
  upload(staged, bs);
  std::map<std::pair<uint32_t, uint32_t>, GateUp> products, stagedProducts;
  Stats stats;
  const std::string formats = formatNames(m);
  const MoeRun copied = runPlan(backend, m, b, MoE::plan(shape, copies * rows, MoeConfig{MoeExpertTile::M8}),
                                products, stats, formats + " staged-only copies");
  const MoeRun plain = runPlan(backend, m, b, MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M8}), products, stats,
                               formats + " staged-only default");
  const MoeRun only = runPlan(staged, ms, bs, MoE::plan(shape, rows, MoeConfig{MoeExpertTile::M8}), stagedProducts,
                              stats, formats + " staged-only", false);
  int failures = 0;
  uint32_t column = 0, changed = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    const auto routes = [&](const MoeRun &run) { return run.column.begin() + uint64_t{r} * kRoutes; };
    const auto row = [&](const MoeRun &run) { return run.output.begin() + uint64_t{r} * kHidden; };
    if (std::find(routes(copied), routes(copied) + kRoutes, true) != routes(copied) + kRoutes) {
      printf("  staged-only: row %u's copies ran a column tile FAIL\n", r);
      ++failures;
    }
    if (!std::equal(row(only), row(only) + kHidden, row(copied))) {
      printf("  staged-only: row %u is not its copies' row FAIL\n", r);
      ++failures;
    }
    if (std::find(routes(plain), routes(plain) + kRoutes, true) != routes(plain) + kRoutes) {
      ++column;
      changed += !std::equal(row(only), row(only) + kHidden, row(plain));
    }
  }
  if (!column) {
    printf("  staged-only: no row ran a column route on the default passes FAIL\n");
    ++failures;
  }
  printf("%-20s staged-only decode %u rows: each its %u copies' row bitwise, %u ran a column route by default, %u of "
         "them changed: %s\n",
         formats.c_str(), rows, copies, column, changed, failures ? "FAIL" : "ok");
  return failures;
}

int adaptedExpertRanges(MetalBackend &, Model &, Buffers &, const MoePlan &,
                        const splash::model::AdapterExecutionView *);

// Focused production-dispatch check: real prepared owners, the device lane
// table, native GGUF experts, LoRA/DoRA and a saved down projection.
int adaptedExperts(MetalBackend &backend, bool partitionsOnly = false) {
  using namespace splash;
  constexpr uint32_t rows = 8;
  Model fixture = kShape.selectionBias ?
      makeModel(backend, kShape, std::array<Fmt, 6>{fmtNamed("nvfp4"), fmtNamed("nvfp4"), fmtNamed("nvfp464"),
                                                    fmtNamed("nvfp4"), fmtNamed("nvfp4"), fmtNamed("nvfp464")}) :
      makeModel(backend, kShape, 0, false);
  fixture.router.values.assign(uint64_t{kExperts} * kHidden, 0.0f);
  fixture.router.values[0] = 4.0f;
  fixture.weights.router = floatSegment(backend, fixture.router.values, kExperts, kHidden);
  fixture.scales[0] = 1.75f;
  fixture.scales[kExperts] = 0.75f;
  fixture.weights.expertScales = upload(backend, fixture.scales.data(), fixture.scales.size() * sizeof(float), "lora-scales");
  model::QwenTargetDimensions dimensions;
  dimensions.layers = 1;
  dimensions.hiddenSize = kHidden;
  dimensions.intermediateSize = kIntermediate;
  dimensions.ffnKind = model::QwenFfnKind::SparseMoe;
  dimensions.experts = kExperts;
  dimensions.expertsPerToken = kTopK;
  dimensions.expertIntermediateSize = kIntermediate;
  dimensions.sharedExpertSlices = kSharedSlices;
  model::Qwen3_6MoeWeights installed;
  installed.layers.resize(1);
  installed.layers[0].ffn = fixture.weights;
  model::LoadedModel base;
  base.target = std::move(installed);
  const std::string fingerprint(64, 'b');

  const auto prepare = [&](const std::filesystem::path &path, float bValue, bool savedGateUp = false,
                           bool rankDown = false) {
    test::writeFile(path / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(path / "adapter_config.json", savedGateUp ? (kSharedSlices ?
        R"({"peft_type":"LORA","modules_to_save":["mlp.experts.0.gate_proj","mlp.experts.0.up_proj","mlp.experts.0.down_proj","mlp.shared_expert.gate_proj","mlp.shared_expert.up_proj","mlp.shared_expert.down_proj"],"r":1,"lora_alpha":1})" :
        R"({"peft_type":"LORA","modules_to_save":["mlp.experts.0.gate_proj","mlp.experts.0.up_proj","mlp.experts.0.down_proj"],"r":1,"lora_alpha":1})") :
        rankDown ? R"({"peft_type":"LORA","target_modules":["gate_proj","up_proj","down_proj"],"r":1,"lora_alpha":1,"lora_bias":true,"use_dora":true})" :
        R"({"peft_type":"LORA","target_modules":["gate_proj","up_proj"],"modules_to_save":["mlp.experts.0.down_proj"],"r":1,"lora_alpha":1,"lora_bias":true,"use_dora":true})");
    std::vector<float> data;
    std::string header = "{";
    const auto tensor = [&](const std::string &name, const std::string &shape, const std::vector<float> &values) {
      if (header.size() > 1) header += ",";
      const size_t begin = data.size() * sizeof(float);
      data.insert(data.end(), values.begin(), values.end());
      header += "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":" + shape +
                ",\"data_offsets\":[" + std::to_string(begin) + "," +
                std::to_string(data.size() * sizeof(float)) + "]}";
    };
    const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.experts.0.";
    for (uint32_t projection = 0; projection < (rankDown ? 3u : 2u); ++projection) {
      const std::string name = prefix + (projection == 2 ? "down_proj." : projection ? "up_proj." : "gate_proj.");
      if (savedGateUp) {
        std::vector<float> full(uint64_t{kIntermediate} * kHidden, 0.0f);
        for (uint32_t column = 0; column < kIntermediate; ++column)
          full[uint64_t{column} * kHidden] = projection ? 1.5f : 0.75f;
        tensor(name + "modules_to_save.default.weight",
               "[" + std::to_string(kIntermediate) + "," + std::to_string(kHidden) + "]", full);
        continue;
      }
      const uint32_t inputSize = projection == 2 ? kIntermediate : kHidden;
      const uint32_t outputSize = projection == 2 ? kHidden : kIntermediate;
      std::vector<float> a(inputSize, 0.0f), b(outputSize, bValue), bias(outputSize, 0.125f);
      a[0] = 1.0f;
      std::vector<float> magnitude(outputSize);
      for (uint32_t column = 0; column < outputSize; ++column) {
        const float *baseRow = fixture.routed[projection].row(column);
        double norm = 0;
        for (uint32_t k = 0; k < inputSize; ++k) {
          const double v = baseRow[k] * fixture.scales[projection * kExperts] +
                           (k == 0 ? bValue : 0.0f) + 0.125f;
          norm += v * v;
        }
        magnitude[column] = float(1.25 * std::sqrt(norm));
      }
      tensor(name + "lora_A.weight", "[1," + std::to_string(inputSize) + "]", a);
      tensor(name + "lora_B.weight", "[" + std::to_string(outputSize) + ",1]", b);
      tensor(name + "lora_B.bias", "[" + std::to_string(outputSize) + "]", bias);
      tensor(name + "lora_magnitude_vector", "[" + std::to_string(outputSize) + "]", magnitude);
    }
    if (!rankDown) {
      std::vector<float> full(uint64_t{kHidden} * kIntermediate, 0.0f);
      for (uint32_t column = 0; column < kHidden; ++column) full[uint64_t{column} * kIntermediate] = 1.0f;
      tensor(prefix + "down_proj.modules_to_save.default.weight",
             "[" + std::to_string(kHidden) + "," + std::to_string(kIntermediate) + "]", full);
    }
    if (savedGateUp && kSharedSlices) {
      const std::string shared = "base_model.model.model.language_model.layers.0.mlp.shared_expert.";
      const uint32_t width = kSharedSlices * kIntermediate;
      for (uint32_t projection = 0; projection < 2; ++projection) {
        std::vector<float> full(uint64_t{width} * kHidden, 0.0f);
        for (uint32_t column = 0; column < width; ++column)
          full[uint64_t{column} * kHidden] = projection ? 1.5f : 0.75f;
        tensor(shared + (projection ? "up_proj." : "gate_proj.") + "modules_to_save.default.weight",
               "[" + std::to_string(width) + "," + std::to_string(kHidden) + "]", full);
      }
      std::vector<float> full(uint64_t{kHidden} * width, 0.0f);
      for (uint32_t column = 0; column < kHidden; ++column)
        for (uint32_t slice = 0; slice < kSharedSlices; ++slice)
          full[uint64_t{column} * width + slice * kIntermediate] = 1.0f;
      tensor(shared + "down_proj.modules_to_save.default.weight",
             "[" + std::to_string(kHidden) + "," + std::to_string(width) + "]", full);
    }
    header += "}";
    const uint64_t length = header.size();
    std::vector<uint8_t> file(sizeof(length) + header.size() + data.size() * sizeof(float));
    std::memcpy(file.data(), &length, sizeof(length));
    std::memcpy(file.data() + sizeof(length), header.data(), header.size());
    std::memcpy(file.data() + sizeof(length) + header.size(), data.data(), data.size() * sizeof(float));
    test::writeFile(path / "adapter_model.safetensors", file);
    auto source = std::make_shared<model::PeftAdapter>(path, dimensions, fingerprint);
    return std::make_unique<model::AdapterExecutionView>(backend, source, &base);
  };
  test::TemporaryDirectory dirA("splash-moe-owner-a"), dirB("splash-moe-owner-b"),
                           dirC("splash-moe-owner-full");
  auto ownerA = prepare(dirA.path(), 0.25f), ownerB = prepare(dirB.path(), -0.25f, false, true);
  auto ownerC = prepare(dirC.path(), 0.0f, true);
  Buffers b;
  b.input.assign(uint64_t{rows} * kHidden, 0.0f);
  b.residual.assign(uint64_t{rows} * kHidden, 0.0f);
  for (uint32_t row = 0; row < rows; ++row) b.input[uint64_t{row} * kHidden] = 1.0f;
  b.moe.input = bfloatBuffer(backend, b.input, "moe-lora-input");
  b.moe.residual = bfloatBuffer(backend, b.residual, "moe-lora-residual");
  b.moe.output = zeros(backend, uint64_t{rows} * kHidden * 2, "moe-lora-output");
  const MoePlan plan = MoE::plan(kShape, rows, moeConfig(backend, MoeExpertTile::M8));
  allocate(backend, b, plan);
  std::array<SplashLaneRows, rows> lanes{};
  for (uint32_t i = 0; i < rows; ++i) lanes[i] = {i, 1};
  b.moe.lanes = rows;
  b.moe.laneRows = upload(backend, lanes.data(), sizeof(lanes), "moe-lora-lanes");
  if (partitionsOnly) {
    if (std::getenv("MTL_SHADER_VALIDATION")) {
      std::cout << "adapted staged two-partition case: skipped under shader validation\n";
      return 0;
    }
    b.moe.adapterOwners.fill(ownerA.get());
    MoeConfig config = moeConfig(backend, MoeExpertTile::M8);
    config.ggufTile = MoeGgufTile::Staged;
    config.gateUpPartitions = 2;
    config.downPartitions = 2;
    const MoePlan twoPartitions = MoE::plan(kShape, rows, config);
    allocate(backend, b, twoPartitions);
    CommandGraph graph;
    MoE::addRouting(graph, b.moe, fixture.weights, twoPartitions);
    MoE::addRouted(graph, b.moe, fixture.weights, twoPartitions);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
    const auto *routes = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
    const auto *hidden = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
    const auto *down = static_cast<const __bf16 *>(b.moe.scratch.expertOutput.contents());
    for (uint32_t row = 0; row < rows; ++row) {
      uint32_t route = row * kRoutes;
      while (route < (row + 1) * kRoutes && selected[route] != 0) ++route;
      require(route < (row + 1) * kRoutes, "two-partition fixture did not select expert zero");
      const uint32_t grouped = routes[route];
      for (uint32_t column = 0; column < kIntermediate; ++column) {
        const float gate = bf16((bf16(fixture.routed[0].row(column)[0] * fixture.scales[0]) + 0.375f) * 1.25f);
        const float up = bf16((bf16(fixture.routed[1].row(column)[0] * fixture.scales[kExperts]) + 0.375f) * 1.25f);
        const float expected = bf16(upFactor(up) * gateFactor(gate));
        require(std::fabs(float(hidden[uint64_t{grouped} * kIntermediate + column]) - expected) < 0.03f,
                "adapted staged two-partition gate/up differs from CPU reference");
      }
      for (uint32_t column = 0; column < kHidden; ++column)
        require(float(down[uint64_t{grouped} * kHidden + column]) ==
                    float(hidden[uint64_t{grouped} * kIntermediate]),
                "adapted staged two-partition saved down differs from CPU reference");
    }
    std::cout << "adapted staged two-partition case: PASS\n";
    return 0;
  }
  for (uint32_t mode = 0; mode < 3; ++mode) {
  const bool wholeTile = mode == 1;
  b.moe.adapterOwners = wholeTile ?
      std::array<const model::AdapterExecutionView *, rows>{ownerC.get(), ownerC.get(), ownerC.get(), ownerC.get(),
                                                              ownerC.get(), ownerC.get(), ownerC.get(), ownerC.get()} :
      std::array<const model::AdapterExecutionView *, rows>{ownerA.get(), ownerB.get(), nullptr, ownerA.get(),
                                                              ownerB.get(), ownerC.get(), ownerB.get(), ownerA.get()};
  CommandGraph graph;
  std::vector<ops::MoeAdapterRange> ranges;
  b.moe.lanes = mode == 2 ? 0 : rows;
  if (mode == 2)
    for (uint32_t lane = 0; lane < rows; ++lane)
      if (b.moe.adapterOwners[lane]) ranges.push_back({b.moe.adapterOwners[lane], lane, lane + 1});
  MoE::addRouting(graph, b.moe, fixture.weights, plan, false, 0, ranges);
  MoE::addRouted(graph, b.moe, fixture.weights, plan, nullptr, 0, ranges);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *experts = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
  const auto *routing = static_cast<const float *>(b.moe.scratch.routingWeights.contents());
  const auto *hidden = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
  const auto *down = static_cast<const __bf16 *>(b.moe.scratch.expertOutput.contents());
  const auto *output = static_cast<const __bf16 *>(b.moe.output.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    uint32_t route = row * kRoutes;
    while (route < (row + 1) * kRoutes && experts[route] != 0) ++route;
    require(route < (row + 1) * kRoutes, "adapted MoE fixture did not select expert zero");
    const uint32_t grouped = routeRows[route];
    const bool adapted = wholeTile || row != 2;
    const bool fullGateUp = wholeTile || row == 5;
    const float bValue = row == 1 || row == 4 || row == 6 ? -0.25f : 0.25f;
    for (uint32_t column = 0; column < kIntermediate; ++column) {
      float g = bf16(fixture.routed[0].row(column)[0] * fixture.scales[0]);
      float u = bf16(fixture.routed[1].row(column)[0] * fixture.scales[kExperts]);
      if (fullGateUp) {
        g = 0.75f;
        u = 1.5f;
      } else if (adapted) {
        g = bf16((g + bValue + 0.125f) * 1.25f);
        u = bf16((u + bValue + 0.125f) * 1.25f);
      }
      const float expected = bf16(upFactor(u) * gateFactor(g));
      require(std::fabs(float(hidden[uint64_t{grouped} * kIntermediate + column]) - expected) < 0.03f,
              "adapted MoE gate/up differs from CPU reference");
    }
    const bool adaptedDown = !wholeTile && (row == 1 || row == 4 || row == 6);
    if (adapted && !adaptedDown)
      for (uint32_t column = 0; column < kHidden; ++column)
        require(float(down[uint64_t{grouped} * kHidden + column]) ==
                    float(hidden[uint64_t{grouped} * kIntermediate]),
                "adapted MoE saved down differs from CPU reference");
    else {
      std::vector<float> h(kIntermediate);
      for (uint32_t i = 0; i < kIntermediate; ++i)
        h[i] = float(hidden[uint64_t{grouped} * kIntermediate + i]);
      for (uint32_t column = 0; column < kHidden; ++column) {
        const Dot expected = scaled(dot(h.data(), fixture.routed[2].row(column), kIntermediate), fixture.scale(2, 0));
        const float actual = float(down[uint64_t{grouped} * kHidden + column]);
        if (adaptedDown) {
          const auto *layer = ownerB->expertLayer(0);
          const auto *entries = static_cast<const LoRAExpertEntry *>(layer->entries.contents());
          const auto *bytes = static_cast<const uint8_t *>(layer->weights.contents());
          const auto &entry = entries[2 * (kExperts + kSharedSlices)];
          const float factor = reinterpret_cast<const float *>(bytes + entry.doraFactorOffset)[column];
          // The GPU norm accumulates kIntermediate FP32 squared terms;
          // allow three conservative input-length rounding bounds for the
          // sum, square root and division against the FP64 CPU norm.
          const float factorError = 3.0f * kIntermediate * std::numeric_limits<float>::epsilon() * 1.25f;
          require(std::fabs(factor - 1.25f) < factorError, "expert DoRA magnitude differs from CPU norm");
          const double error = projectionBound(expected, true);
          const float delta = -0.25f * h[0] + 0.125f;
          const float lo = bf16((bf16(expected.value - error) + delta) * factor);
          const float hi = bf16((bf16(expected.value + error) + delta) * factor);
          require(actual >= lo && actual <= hi, "LoRA/DoRA MoE down differs from CPU reference interval");
        } else {
          require(inside(actual, expected.value, projectionBound(expected, true)),
                  "unadapted MoE down differs from CPU reference");
        }
      }
    }
    if (fullGateUp) {
      const float expected = bf16(upFactor(1.5f) * gateFactor(0.75f));
      for (uint32_t slice = 0; slice < kSharedSlices; ++slice) {
        const uint32_t sharedRow = routeRows[row * kRoutes + kTopK + slice];
        for (uint32_t column = 0; column < kIntermediate; ++column)
          require(std::fabs(float(hidden[uint64_t{sharedRow} * kIntermediate + column]) - expected) < 0.01f,
                  "saved shared-expert gate/up differs from CPU reference");
        for (uint32_t column = 0; column < kHidden; ++column)
          require(float(down[uint64_t{sharedRow} * kHidden + column]) ==
                      float(hidden[uint64_t{sharedRow} * kIntermediate]),
                  "saved shared-expert down differs from CPU reference");
      }
    }
    for (uint32_t column = 0; column < kHidden; ++column) {
      double expected = 0;
      for (uint32_t slot = 0; slot < kRoutes; ++slot) {
        const uint32_t r = row * kRoutes + slot;
        expected += routing[r] * float(down[uint64_t{routeRows[r]} * kHidden + column]);
      }
      require(std::fabs(float(output[uint64_t{row} * kHidden + column]) - bf16(expected)) < 0.02f,
              "adapted MoE combine differs from weighted expert outputs");
    }
  }
  }
  // Pooled QALoRA and block-diagonal A factors exercise different rank
  // addressing through the same production owner/route dispatch.
  const auto prepareVariant = [&](const std::filesystem::path &path, bool pooled) {
    test::writeFile(path / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(path / "adapter_config.json", pooled ?
        R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"use_qalora":true,"qalora_group_size":2})" :
        R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":2,"lora_alpha":2,"use_bdlora":{"target_modules_bd_a":["gate_proj"],"nblocks":2}})");
    const uint32_t rank = pooled ? 1 : 2, width = kHidden / 2;
    std::vector<float> data(uint64_t{rank} * width + uint64_t{kIntermediate} * rank, 0.0f);
    for (uint32_t r = 0; r < rank; ++r) data[uint64_t{r} * width] = 1.0f;
    const size_t aBytes = uint64_t{rank} * width * sizeof(float);
    for (uint32_t column = 0; column < kIntermediate; ++column) {
      data[uint64_t{rank} * width + uint64_t{column} * rank] = pooled ? 4.0f / kHidden : 0.25f;
      if (!pooled) data[uint64_t{rank} * width + uint64_t{column} * rank + 1] = -0.125f;
    }
    const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.experts.0.gate_proj.";
    const std::string header = "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[" +
        std::to_string(rank) + "," + std::to_string(width) + "],\"data_offsets\":[0," + std::to_string(aBytes) +
        "]},\"" + prefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[" +
        std::to_string(kIntermediate) + "," + std::to_string(rank) + "],\"data_offsets\":[" +
        std::to_string(aBytes) + "," + std::to_string(data.size() * sizeof(float)) + "]}}";
    const uint64_t length = header.size();
    std::vector<uint8_t> file(sizeof(length) + header.size() + data.size() * sizeof(float));
    std::memcpy(file.data(), &length, sizeof(length));
    std::memcpy(file.data() + sizeof(length), header.data(), header.size());
    std::memcpy(file.data() + sizeof(length) + header.size(), data.data(), data.size() * sizeof(float));
    test::writeFile(path / "adapter_model.safetensors", file);
    auto source = std::make_shared<model::PeftAdapter>(path, dimensions, fingerprint);
    return std::make_unique<model::AdapterExecutionView>(backend, source, &base);
  };
  test::TemporaryDirectory pooledDir("splash-moe-qalora"), blockDir("splash-moe-bdlora");
  auto pooled = prepareVariant(pooledDir.path(), true), block = prepareVariant(blockDir.path(), false);
  if (kSharedSlices) {
    test::TemporaryDirectory sharedDir("splash-moe-shared-bdlora");
    test::writeFile(sharedDir.path() / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(sharedDir.path() / "adapter_config.json",
        R"({"peft_type":"LORA","target_modules":["mlp.shared_expert.gate_proj"],"r":2,"lora_alpha":2,"use_bdlora":{"target_modules_bd_a":["gate_proj"],"nblocks":2}})");
    const uint32_t outputWidth = kIntermediate * kSharedSlices;
    std::vector<float> factors(kHidden + uint64_t{outputWidth} * 2, 0.0f);
    factors[kHidden / 2] = 2.0f;
    for (uint32_t column = 0; column < outputWidth; ++column)
      factors[kHidden + uint64_t{column} * 2 + 1] = 0.5f;
    const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.";
    const std::string header = "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[2," +
        std::to_string(kHidden / 2) + "],\"data_offsets\":[0," + std::to_string(kHidden * sizeof(float)) +
        "]},\"" + prefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[" +
        std::to_string(outputWidth) + ",2],\"data_offsets\":[" + std::to_string(kHidden * sizeof(float)) +
        "," + std::to_string(factors.size() * sizeof(float)) + "]}}";
    const uint64_t headerBytes = header.size();
    std::vector<uint8_t> file(sizeof(headerBytes) + header.size() + factors.size() * sizeof(float));
    std::memcpy(file.data(), &headerBytes, sizeof(headerBytes));
    std::memcpy(file.data() + sizeof(headerBytes), header.data(), header.size());
    std::memcpy(file.data() + sizeof(headerBytes) + header.size(), factors.data(), factors.size() * sizeof(float));
    test::writeFile(sharedDir.path() / "adapter_model.safetensors", file);
    auto source = std::make_shared<model::PeftAdapter>(sharedDir.path(), dimensions, fingerprint);
    model::AdapterExecutionView shared(backend, source, &base);
    const auto *entries = static_cast<const LoRAExpertEntry *>(shared.expertLayer(0)->entries.contents());
    for (uint32_t slice = 0; slice < kSharedSlices; ++slice)
      require(entries[kExperts + slice].aRowStride == kHidden / 2,
              "shared BD-LoRA A stride does not use compact stored rows");
    for (uint32_t row = 0; row < rows; ++row) b.input[uint64_t{row} * kHidden + kHidden / 2] = 1.0f;
    b.moe.input = bfloatBuffer(backend, b.input, "moe-shared-bd-input");
    b.moe.lanes = rows;
    b.moe.adapterOwners.fill(nullptr);
    CommandGraph baseline;
    MoE::addRouting(baseline, b.moe, fixture.weights, plan);
    MoE::addRouted(baseline, b.moe, fixture.weights, plan);
    static_cast<void>(backend.submitCommandAsync(baseline.dispatches()).wait());
    const auto *routeRows = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
    const auto *hidden = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
    std::vector<float> before(kSharedSlices);
    for (uint32_t slice = 0; slice < kSharedSlices; ++slice)
      before[slice] = float(hidden[uint64_t{routeRows[kTopK + slice]} * kIntermediate]);
    b.moe.adapterOwners.fill(&shared);
    CommandGraph adapted;
    MoE::addRouting(adapted, b.moe, fixture.weights, plan);
    MoE::addRouted(adapted, b.moe, fixture.weights, plan);
    static_cast<void>(backend.submitCommandAsync(adapted.dispatches()).wait());
    for (uint32_t slice = 0; slice < kSharedSlices; ++slice)
      require(std::fabs(float(hidden[uint64_t{routeRows[kTopK + slice]} * kIntermediate]) - before[slice]) > 0.001f,
              "shared BD-LoRA second rank did not affect its expert slice");
    for (uint32_t row = 0; row < rows; ++row) b.input[uint64_t{row} * kHidden + kHidden / 2] = 0.0f;
    b.moe.input = bfloatBuffer(backend, b.input, "moe-lora-input-restored");
  }
  for (const auto *view : {pooled.get(), block.get()}) {
    const auto *layer = view->expertLayer(0);
    const auto *entry = static_cast<const LoRAExpertEntry *>(layer->entries.contents());
    const auto *weights = static_cast<const uint8_t *>(layer->weights.contents());
    const auto *a = reinterpret_cast<const float *>(weights + entry->aOffset);
    const auto *bFactor = reinterpret_cast<const float *>(weights + entry->bOffset);
    const bool isPooled = view == pooled.get();
    require(a[0] == 1.0f && bFactor[0] == (isPooled ? 4.0f / kHidden : 0.25f),
            "prepared expert A/B factors differ from fixture");
    require(isPooled ? entry->qaloraGroupSize == 2 : entry->blockDiagonalA == 2,
            "prepared expert pooling/block layout differs from fixture");
    const float cpuAx = isPooled ? float(kHidden / 4) : 1.0f;
    require(cpuAx * bFactor[0] == (isPooled ? 1.0f : 0.25f),
            "expert A(x) and B update differ from CPU fixture");
  }
  b.moe.lanes = rows;
  for (uint32_t lane = 0; lane < rows; ++lane) b.moe.adapterOwners[lane] = lane % 2 ? block.get() : pooled.get();
  CommandGraph variants;
  MoE::addRouting(variants, b.moe, fixture.weights, plan);
  MoE::addRouted(variants, b.moe, fixture.weights, plan);
  static_cast<void>(backend.submitCommandAsync(variants.dispatches()).wait());
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  const auto *routes = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
  const auto *intermediate = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    uint32_t route = row * kRoutes;
    while (route < (row + 1) * kRoutes && selected[route] != 0) ++route;
    require(route < (row + 1) * kRoutes, "variant fixture did not select expert zero");
    const uint32_t grouped = routes[route];
    const float delta = row % 2 ? 0.25f : 1.0f;
    for (uint32_t column = 0; column < kIntermediate; ++column) {
      const float gate = bf16(bf16(fixture.routed[0].row(column)[0] * fixture.scales[0]) + delta);
      const float up = bf16(fixture.routed[1].row(column)[0] * fixture.scales[kExperts]);
      const float expected = bf16(upFactor(up) * gateFactor(gate));
      require(std::fabs(float(intermediate[uint64_t{grouped} * kIntermediate + column]) - expected) < 0.03f,
              "QALoRA/BD-LoRA expert gate differs from CPU reference");
    }
  }
  const auto *variantOutput = static_cast<const uint16_t *>(b.moe.output.contents());
  const std::vector<uint16_t> expectedFallback(variantOutput, variantOutput + uint64_t{rows} * kHidden);
  MoeConfig int8Config = moeConfig(backend, MoeExpertTile::M8);
  int8Config.int8Passes = true;
  const MoePlan int8Plan = MoE::plan(kShape, rows, int8Config);
  allocate(backend, b, int8Plan);
  CommandGraph fallback;
  MoE::addRouting(fallback, b.moe, fixture.weights, int8Plan);
  MoE::addRouted(fallback, b.moe, fixture.weights, int8Plan);
  for (const ComputeDispatch &dispatch : fallback.dispatches())
    require(dispatch.pipelineName.find("moe_expert_int8") == std::string::npos,
            "adapted MoE did not fall back from int8 expert passes");
  static_cast<void>(backend.submitCommandAsync(fallback.dispatches()).wait());
  const auto *fallbackOutput = static_cast<const uint16_t *>(b.moe.output.contents());
  require(std::equal(expectedFallback.begin(), expectedFallback.end(), fallbackOutput),
          "adapted MoE int8 fallback changed its output");
  for (const MoeGgufTile family : {MoeGgufTile::Mma, MoeGgufTile::Staged}) {
    MoeConfig forced = moeConfig(backend, MoeExpertTile::M8);
    forced.ggufTile = family;
    const MoePlan forcedPlan = MoE::plan(kShape, rows, forced);
    allocate(backend, b, forcedPlan);
    CommandGraph graph;
    MoE::addRouting(graph, b.moe, fixture.weights, forcedPlan);
    MoE::addRouted(graph, b.moe, fixture.weights, forcedPlan);
    bool found = false;
    for (const ComputeDispatch &dispatch : graph.dispatches())
      if (dispatch.pipelineName.find("gate_up") != std::string::npos &&
          dispatch.pipelineName.ends_with("_lora")) {
        found = true;
        require((dispatch.pipelineName.find("_mma_") != std::string::npos) == (family == MoeGgufTile::Mma),
                "adapted MoE selected the wrong forced expert family");
        if (kShape.selectionBias && family == MoeGgufTile::Mma)
          require(dispatch.pipelineName.find("_routed8_lora") != std::string::npos,
                  "biased NVFP4 fixture did not select direct eight-route kernel");
      }
    require(found, "forced adapted MoE gate/up dispatch is missing");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *forcedSelected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
    const auto *forcedRoutes = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
    const auto *forcedIntermediate = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
    for (uint32_t row = 0; row < rows; ++row) {
      uint32_t route = row * kRoutes;
      while (route < (row + 1) * kRoutes && forcedSelected[route] != 0) ++route;
      require(route < (row + 1) * kRoutes, "forced family did not select expert zero");
      const float delta = row % 2 ? 0.25f : 1.0f;
      for (uint32_t column = 0; column < kIntermediate; ++column) {
        const float gate = bf16(bf16(fixture.routed[0].row(column)[0] * fixture.scales[0]) + delta);
        const float up = bf16(fixture.routed[1].row(column)[0] * fixture.scales[kExperts]);
        const float expected = bf16(upFactor(up) * gateFactor(gate));
        require(std::fabs(float(forcedIntermediate[uint64_t{forcedRoutes[route]} * kIntermediate + column]) -
                          expected) < 0.03f, "forced expert family differs from CPU gate/up reference");
      }
    }
  }
  // Sparse live lanes force the MMA column early returns, including Q2_0's
  // paired projections and the split-column Q5_K path.
  for (const char *format : {"q20", "q5k"}) {
    const Fmt gateFormat = fmtNamed(format), downFormat = fmtNamed("q80");
    Model partial = makeModel(backend, kShape, std::array<Fmt, 6>{gateFormat, gateFormat, downFormat,
                                                                   gateFormat, gateFormat, downFormat});
    partial.weights.router = fixture.weights.router;
    for (uint32_t live : {1u, 2u}) {
      std::array<SplashLaneRows, rows> sparseLanes{};
      for (uint32_t lane = 0; lane < rows; ++lane) sparseLanes[lane] = {lane, lane < live ? 1u : 0u};
      b.moe.laneRows = upload(backend, sparseLanes.data(), sizeof(sparseLanes), "moe-lora-partial-lanes");
      MoeConfig partialConfig = moeConfig(backend, MoeExpertTile::M8);
      partialConfig.ggufTile = MoeGgufTile::Mma;
      const MoePlan partialPlan = MoE::plan(kShape, rows, partialConfig);
      allocate(backend, b, partialPlan);
      CommandGraph graph;
      MoE::addRouting(graph, b.moe, partial.weights, partialPlan);
      MoE::addRouted(graph, b.moe, partial.weights, partialPlan);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
      const auto *routes = static_cast<const uint32_t *>(b.moe.scratch.routeRows.contents());
      const auto *intermediate = static_cast<const __bf16 *>(b.moe.scratch.expertIntermediate.contents());
      for (uint32_t row = 0; row < live; ++row) {
        uint32_t route = row * kRoutes;
        while (route < (row + 1) * kRoutes && selected[route] != 0) ++route;
        require(route < (row + 1) * kRoutes, "partial expert fixture did not select expert zero");
        const float delta = row % 2 ? 0.25f : 1.0f;
        for (uint32_t column = 0; column < kIntermediate; ++column) {
          const float *input = b.input.data() + uint64_t{row} * kHidden;
          const Dot g = scaled(dot(input, partial.routed[0].row(column), kHidden), partial.scale(0, 0));
          const Dot u = scaled(dot(input, partial.routed[1].row(column), kHidden), partial.scale(1, 0));
          const float gate = bf16(bf16(g.value) + delta);
          const float up = bf16(u.value);
          const float expected = bf16(upFactor(up) * gateFactor(gate));
          const float actual = float(intermediate[uint64_t{routes[route]} * kIntermediate + column]);
          const double eg = projectionBound(g, true), eu = projectionBound(u, true);
          const double g0 = bf16(bf16(g.value - eg) + delta), g1 = bf16(bf16(g.value + eg) + delta);
          double s0 = std::min(gateFactor(g0), gateFactor(g1)), s1 = std::max(gateFactor(g0), gateFactor(g1));
          if (g0 < kGateArgmin && g1 > kGateArgmin) s0 = gateFactor(kGateArgmin);
          double lo = 1e300, hi = -1e300;
          for (const double sc : {s0, s1})
            for (const double uc : {upFactor(bf16(u.value - eu)), upFactor(bf16(u.value + eu))}) {
              lo = std::min(lo, sc * uc);
              hi = std::max(hi, sc * uc);
            }
          const double slack = std::ldexp(std::max(std::fabs(lo), std::fabs(hi)), -8) + 1e-7;
          const bool inBounds = actual >= bf16(lo - slack) && actual <= bf16(hi + slack);
          if (!inBounds) {
            const auto *descriptors = static_cast<const MoeTileDescriptor *>(b.moe.scratch.tileDescriptors.contents());
            const auto *count = static_cast<const MoeTileCount *>(b.moe.scratch.tileCount.contents());
            for (uint32_t t = 0; t < count->tiles; ++t) {
              const auto tile = descriptors[t];
              if (routes[route] < tile.first_row || routes[route] >= tile.first_row + tile.rows) continue;
              std::cerr << "partial mismatch format=" << format << " live=" << live << " row=" << row
                        << " column=" << column << " actual=" << actual << " expected=" << expected
                        << " gate=" << gate << " up=" << up << " tile=" << t
                        << " tile_first=" << tile.first_row << " tile_rows=" << tile.rows
                        << " expert=" << tile.expert << '\n';
              break;
            }
          }
          require(inBounds,
                  "partial MMA expert differs from CPU gate/up reference");
        }
      }
    }
  }
  b.moe.laneRows = upload(backend, lanes.data(), sizeof(lanes), "moe-lora-lanes");
  allocate(backend, b, plan);
  if (adaptedExpertRanges(backend, fixture, b, plan, ownerC.get())) return 1;
  std::cout << "adapted MoE production dispatch: PASS\n";
  return 0;
}

#include "gguf_moe_lora_ranges.inc"

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    const bool stress = argc == 4 && std::string(argv[2]) == "float-stress";
    const bool partitions = argc == 3 && std::string(argv[2]) == "lora-k2";
    const bool adapted = partitions || (argc == 3 && std::string(argv[2]) == "lora");
    if (argc != 2 && !stress && !adapted) {
      std::cerr << "usage: gguf-moe <production-and-test.metallib> [float-stress <iterations>]\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      if (adapted) return adaptedExperts(backend, partitions);
      if (stress) {
        const int iterations = std::atoi(argv[3]);
        int failed = 0;
        for (int iteration = 0; iteration < iterations; ++iteration) failed += nativeRowWeights(backend) != 0;
        printf("float-stress: %d of %d iterations failed\n", failed, iterations);
        return failed ? 1 : 0;
      }
      bufferExtents(backend);
      // The float projections and the router's formats are the same
      // whatever the routing: a biased routing's build runs its MoE alone.
      const bool floats = !kShape.selectionBias;
      const int failures = (floats ? floatProjection(backend) + bfloat16Weights(backend) + nativeRowWeights(backend) +
                                         nativePairs(backend) + floatPairs(backend) + floatSegments(backend, 64) +
                                         floatSegments(backend, 96) + floatOnlyChain(backend)
                                   : 0) +
                           moe(backend) + routingLoads(backend) + (floats ? nativeRouter(backend) : 0) +
                           permutedSlots(backend) +
                           laneRowsRoute(backend, "lanes of 8/5/2/1/7/3/8/1 rows, 29 of no lane", 64,
                                         {{0, 8}, {8, 5}, {13, 2}, {15, 1}, {16, 7}, {23, 3}, {26, 8}, {34, 1}}) +
                           laneRowsRoute(backend, "rows of no lane around lanes of 6/2/3/1/4/5/1/7", 60,
                                         {{2, 6}, {10, 2}, {18, 3}, {21, 1}, {26, 4}, {33, 5}, {40, 1}, {50, 7}}) +
                           chunkedSlots(backend) + int8Experts(backend) + stagedTiles(backend, argv[1]);
      if (failures) {
        std::cerr << "gguf_moe_test: " << failures << " failures\n";
        return 1;
      }
      std::cout << "gguf_moe_test: PASS\n";
    } catch (const std::exception &error) {
      std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}
