#include "ops/Apple7Selection.hpp"

#include "metal/abi/Gguf.h"

#include <algorithm>
#include <limits>

namespace splash::ops::apple7 {
namespace {

// The MMA partitions stay latency-bound for longer than matmul2d's, so a core takes four times as many threadgroups.
// On a 32-core M1 Max at 8 rows, Q4_K 5120 x 17408 took 0.369 ms at eight splits against 0.433 at the four of {6, 512}.
constexpr SplitTier kStagedTiers[] = {{24, 512}};
constexpr TierLaw kMmaStagedSplits{kStagedTiers, 2};
// Apple7/8's 4-TG/core register tile leaves a dead zone at 4-6 TG/core (1.0-1.5 waves) when K / (2 * splits) sits
// between 512 and 1024 inputs (e.g. 2048x4096 on 24-32c, 3072x4096 on 38-48c, 4096x2304 on 24-32c, 2304x2048 on
// 14-16c). Adding {6, 512} doubles splits there while leaving >= 6 TG/core unchanged.
constexpr SplitTier kApple7RegisterTiers[] = {{4, 256}, {6, 512}, {32, 1024}, {3, 512, 16}};
constexpr TierLaw kApple7RegisterSplits{kApple7RegisterTiers};

// Narrow prefill grids starve the cores unsplit: Q8_0 320 x 10240 at 128 rows took 0.193 ms at eight splits against
// 0.670-0.791 on a 38-core M2 Max. Wide projections stay unsplit.
constexpr SplitTier kPrefillTiers[] = {{8, 512}};
constexpr TierLaw kPrefillSplits{kPrefillTiers};
// Decode steps split deeper from this many inputs where the unsplit grid holds at most kDeepGridPerCore tiles a core.
// 5120 x 17408 at 40 to 128 rows took 3-8% less time so on an M2 Max; at K 6144 the M2 Max and an M1 Pro disagree.
constexpr SplitTier kDeepDecodeTiers[] = {{16, 512}};
constexpr TierLaw kDeepDecodeSplits{kDeepDecodeTiers};
constexpr uint32_t kDeepDecodeInputs = 8192, kDeepGridPerCore = 6;

// A core runs `resident` threadgroups at once, so a grid runs in waves. A first wave of fewer than `saturating` a core
// takes as long as one of that many, a later one as long as one of `following`. The constants are a grid search's fit
// to the fastest splits of the 27B's MLX 4-bit projections at one to four lanes on a 32-core M1 Max.
constexpr uint64_t kResident = 12, kSaturating = 10, kFollowing = 6;
constexpr uint32_t kAffinePartitionInputs = 1024, kAffineMostSplits = 16;

// As tierSplits in KernelSelection.cpp.
uint32_t tierSplits(uint64_t grid, uint32_t k, uint32_t cores, const TierLaw &law) noexcept {
  uint32_t splits = 1;
  const auto asks = [&](const SplitTier &t) {
    return splits < t.splits && grid * splits < uint64_t{t.tilesPerCore} * cores && k / (2 * splits) >= t.inputs;
  };
  while ((k / 32) % (2 * splits * law.partitionSteps) == 0 && std::ranges::any_of(law.tiers, asks)) splits *= 2;
  return splits;
}

// The bits a core streams for `groups` threadgroups of `steps` K steps, times the cores. A split's threadgroups also
// store their fp32 partials, which the last partition reads back.
uint64_t waveTime(uint64_t groups, uint32_t steps, uint32_t splits, uint32_t bits16, uint32_t cores) noexcept {
  const uint64_t waves = ((groups + cores - 1) / cores + kResident - 1) / kResident,
                 full = (waves - 1) * kResident * cores, floor = (waves > 1 ? kFollowing : kSaturating) * cores;
  const uint64_t stepBits = uint64_t{GGUF_TILE_COLUMNS} * 32 * bits16 / 16,
                 partialBits = splits > 1 ? 2 * uint64_t{GGUF_TABLE16_ROWS} * GGUF_TILE_COLUMNS * 32 : 0;
  return steps * stepBits * (full + std::max(groups - full, floor)) + groups * partialBits;
}

// The register tile's splits of MLX affine units. Counted at one table tile, so that every width takes the same split
// and adds its partials in one order: with a split of its own at four tiles a branched lane's logits left its chain's.
uint32_t affineSplits(uint32_t n, uint32_t k, uint32_t bits16, uint32_t cores) noexcept {
  uint32_t best = 1;
  uint64_t least = std::numeric_limits<uint64_t>::max();
  for (uint32_t splits = 1; splits <= kAffineMostSplits && stagedTakesSplits(k, splits) &&
                            (splits == 1 || k / splits >= kAffinePartitionInputs);
       splits *= 2) {
    const uint64_t time = waveTime(uint64_t{n / GGUF_TILE_COLUMNS} * splits, k / 32 / splits, splits, bits16, cores);
    if (time < least) least = time, best = splits;
  }
  return best;
}

constexpr uint32_t kMostWeightBits16 = [] {
  uint32_t most = 0;
  for (const QuantFormat &f : kQuantFormats) most = std::max(most, f.block_bytes * 128 / f.block_elements);
  return most;
}();

LinearConfig staged(const KernelCalibration &calibration, LinearWorkload w) noexcept {
  return {.tile = LinearTile::GgufStaged,
          .splits = tierSplits(w.matrix.outputSize / GGUF_TILE_COLUMNS, w.matrix.inputSize, calibration.cores,
                               kMmaStagedSplits)};
}

} // namespace

LinearConfig selectProjection(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                              const UnitFormats &unit) noexcept {
  const auto [n, k] = w.matrix;
  const uint32_t cores = calibration.cores, tiles = n / GGUF_TILE_COLUMNS;
  const bool gateUp = w.epilogue == LinearEpilogue::GateUp;
  if (w.rows <= GGUF_COLUMN_ROWS && w.epilogue != LinearEpilogue::UpWithGate && (!gateUp || unit.oneFormat))
    return {.tile = LinearTile::GgufColumn, .oneGateUpPass = gateUp};
  if (w.rows > kMaximumMmaStagedRows) {
    const uint64_t grid = uint64_t{(w.rows + kMmaPrefillRows - 1) / kMmaPrefillRows} * tiles;
    const bool deep =
        step == StepKind::Decode && k >= kDeepDecodeInputs && grid <= uint64_t{kDeepGridPerCore} * cores;
    return {.tile = LinearTile::GgufPrefill,
            .splits = tierSplits(grid, k, cores, deep ? kDeepDecodeSplits : kPrefillSplits),
            .mmaPrefill = true};
  }
  const SegmentFormats &formats = unit.segments;
  if (!formats.registerTakes) return staged(calibration, w);
  // A pair of one format runs as one dispatch of both tensors' partitions, 4-8% less time for the 27B's on an M2 Max;
  // MLX affine ones only up to two table tiles, past which it takes 2-4% more.
  const bool onePass = gateUp && unit.oneFormat && (!formats.affine || tableTiles(w.rows) <= 2);
  return {.tile = LinearTile::GgufRegister,
          .splits = formats.affine
                        ? affineSplits(n, k, formats.weightBits16 ? formats.weightBits16 : kMostWeightBits16, cores)
                        : tierSplits(tiles, k, cores, kApple7RegisterSplits),
          .oneGateUpPass = onePass,
          .fp32Table = true,
          .eightRowQ4k = formats.q4k && tableTiles(w.rows) == 1 &&
                         (gateUp ? onePass : w.epilogue == LinearEpilogue::None)};
}

std::vector<LinearConfig> decodeConfigurations(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                                               const UnitFormats &unit) {
  std::vector<LinearConfig> configurations;
  const auto include = [&](bool registerTakes, bool affine, bool oneFormat) {
    UnitFormats named = unit;
    named.segments.registerTakes = registerTakes;
    named.segments.affine = affine;
    named.segments.q4k = false;
    // The most bits a weight give the affine law the most splits.
    named.segments.weightBits16 = 0;
    named.oneFormat = oneFormat;
    configurations.push_back(selectProjection(calibration, step, w, named));
  };
  for (const bool oneFormat : {false, true})
    if (!oneFormat || w.epilogue == LinearEpilogue::GateUp) {
      include(false, false, oneFormat);
      if (unit.segments.registerTakes && w.rows <= kMaximumRegisterRows)
        for (const bool affine : {false, true}) include(true, affine, oneFormat);
    }
  if (w.rows <= kMaximumMmaStagedRows) configurations.push_back(staged(calibration, w));
  return configurations;
}

// A step of 33 to 64 rows took the prefill tile's time for 64. As 32 rows and the rest it took 11-42% less up to 48
// rows on an M2 Max and 2-26% less up to 56; from 57 up to 6% more.
uint32_t decodePassRows(const KernelCalibration &calibration, StepKind step, LinearWorkload w, const UnitFormats &unit,
                        const Projection *p, const Projection *gate) noexcept {
  if (!calibration.simdgroupMma || step != StepKind::Decode || !unit.segments.registerTakes ||
      w.rows <= kMaximumRegisterRows || w.rows > kDecodePassRows)
    return 0;
  if (!p) return kMaximumRegisterRows;
  if (p->planeInputs() || (gate && gate->planeInputs())) return 0;
  const std::vector<QuantizedSegment> &segments = p->blocks().segments;
  const size_t quantized =
      std::ranges::count_if(segments, [](const QuantizedSegment &s) { return !s.isFloat(); });
  if (!quantized || (w.epilogue != LinearEpilogue::None && segments.size() != 1)) return 0;
  if (w.epilogue == LinearEpilogue::GateUp && gate &&
      (gate->blocks().segments.size() != 1 || gate->blocks().segments.front().isFloat()))
    return 0;
  // The column tile, which runs one or two remaining rows, fuses at most kFusedSegments tensors.
  if (w.epilogue == LinearEpilogue::None && p->destination == FloatOutput::BFloat16 && quantized > kFusedSegments)
    return 0;
  return kMaximumRegisterRows;
}

} // namespace splash::ops::apple7
