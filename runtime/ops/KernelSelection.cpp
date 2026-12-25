#include "ops/KernelSelection.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"
#include "metal/abi/Trellis.h"

#include <algorithm>
#include <array>

namespace splash::ops {
namespace {

static_assert(kMaximumPairRows <= kMaximumDecodeTileRows && kMaximumRegisterRows <= kMaximumDecodeTileRows &&
                  kMaximumInt8Rows <= kMaximumDecodeTileRows,
              "the decode tiles hold every plan the pair, the register tile and the int8 tiles run");

constexpr uint32_t kMostWeightBits16 = [] {
  uint32_t most = 0;
  for (const QuantFormat &f : kQuantFormats) most = std::max(most, f.block_bytes * 128 / f.block_elements);
  return most;
}();

constexpr uint32_t kLeastWeightBits16 = [] {
  uint32_t least = UINT32_MAX;
  for (const QuantFormat &f : kQuantFormats) least = std::min(least, f.block_bytes * 128 / f.block_elements);
  return least;
}();

uint32_t tierSplits(uint64_t grid, uint32_t k, uint32_t cores, const TierLaw &law) {
  uint32_t splits = 1;
  const auto asks = [&](const SplitTier &t) {
    return splits < t.splits && grid * splits < uint64_t{t.tilesPerCore} * cores &&
           k / (2 * splits) >= t.inputs;
  };
  while ((k / 32) % (2 * splits * law.partitionSteps) == 0 && std::ranges::any_of(law.tiers, asks)) splits *= 2;
  return splits;
}

// Bytes a matrix tile's threadgroup keeps in flight: each thread reads chunks of eight weights of four columns.
constexpr uint64_t matrixBytesInFlight(uint32_t bits16) noexcept {
  return uint64_t{GGUF_COLUMN_THREADS} * 4 * 8 * bits16 / (16 * 8);
}

// The same for an oQh matrix tile, whose simdgroups each read a 64-input unit of a 16-column strip.
constexpr uint64_t trellisBytesInFlight(uint32_t bits16, bool staged) noexcept {
  return uint64_t{trellis_tile_threads(staged) / 32} * 16 * 64 * bits16 / (16 * 8);
}

// The fewest partitions of `k` inputs at which `have` a partition reaches `need`, or the most there may be.
uint32_t splitsFrom(uint64_t have, uint64_t need, uint32_t k) {
  uint32_t splits = 1;
  while (splits < kMaximumPartitions && have * splits < need && k / (2 * splits) >= kPartitionInputs &&
         (k / 32) % (2 * splits) == 0)
    splits *= 2;
  return splits;
}

// `bits16` of 0 is unknown and counts as the most a format stores. Apple7/8 never split, as their narrow grids fill the
// cores by lanes (gguf_column_l_ordered).
uint32_t columnSplits(const KernelCalibration &calibration, uint32_t n, uint32_t k, uint32_t bits16) {
  if (calibration.simdgroupMma) return 1;
  return splitsFrom(uint64_t{n / GGUF_COLUMN_COLUMNS} * (bits16 ? bits16 : kMostWeightBits16),
                    uint64_t{kColumnBits16PerCore} * calibration.cores, k);
}

// The split that keeps enough bytes in flight to cover the memory latency; `bytes` is the unsplit grid's.
uint32_t latencySplits(const MatrixLaw &law, uint64_t bytes, uint32_t k, uint64_t bytesPerSecond) {
  return splitsFrom(bytes, bytesPerSecond / 1'000'000 * law.latencyNanoseconds / 1'000, k);
}

// One row group splits by the bytes in flight; several, which their products bound, by the threadgroups a core gets.
uint32_t matrixSplits(const MatrixLaw &law, LinearWorkload w, uint32_t bits16, uint32_t cores, uint64_t bytesPerSecond) {
  const auto [n, k] = w.matrix;
  const uint32_t tiles = n / GGUF_COLUMN_COLUMNS, groups = matrixRowGroups(w.rows).groups;
  if (groups > 1) return splitsFrom(uint64_t{2} * tiles * groups, uint64_t{3} * cores, k);
  return latencySplits(law, tiles * matrixBytesInFlight(bits16 ? bits16 : kMostWeightBits16), k, bytesPerSecond);
}

// Only on Apple9: later families multiply faster on the tiles of their neural accelerators.
bool registers(const KernelCalibration &calibration, const SegmentFormats &segments, uint32_t rows) noexcept {
  return calibration.matmulLanes == MatmulLanes::Pairs && segments.registerTakes &&
         tableTiles(rows) <= segments.registerTiles;
}

// Several row groups split as one group over as many times the columns, since each group stores its own partials.
LinearConfig stagedProjection(const KernelCalibration &calibration, LinearWorkload w) noexcept {
  const StagedRowGroups groups = stagedRowGroups(std::min(w.rows, kMaximumStagedRows));
  return {.tile = LinearTile::GgufStaged,
          .splits = tierSplits(uint64_t{groups.counted} * w.matrix.outputSize / GGUF_TILE_COLUMNS, w.matrix.inputSize,
                               calibration.cores, kStagedSplits)};
}

// Of the fewest modelled time a partition count takes at one table tile's rows, whatever the plan's, so that every
// width adds its partials in one order.
uint32_t affineRegisterSplits(const WaveLaw &law, LinearMatrix m, uint32_t bits16, uint32_t cores) {
  uint32_t best = 1;
  uint64_t least = UINT64_MAX;
  for (uint32_t splits = 1; splits <= LinearConfig::kMaximumSplits && stagedTakesSplits(m.inputSize, splits) &&
                            (splits == 1 || m.inputSize / splits >= law.partitionInputs);
       splits *= 2) {
    const uint64_t groups = uint64_t{m.outputSize / GGUF_TILE_COLUMNS} * splits, wave = uint64_t{law.resident} * cores,
                   full = (groups - 1) / wave * wave, floor = uint64_t{full ? law.following : law.saturating} * cores,
                   weightBits = uint64_t{GGUF_TILE_COLUMNS} * (m.inputSize / splits) * bits16 / 16,
                   partialBits = splits > 1 ? 2 * GGUF_TABLE16_ROWS * GGUF_TILE_COLUMNS * 32 : 0,
                   time = weightBits * (full + std::max(groups - full, floor)) + groups * partialBits;
    if (time < least) least = time, best = splits;
  }
  return best;
}

// Apple7/8's past the column tile: the register tile wherever it takes every format, else the staged tile up to its 32
// rows and then the 64-row prefill tile, all as simdgroup matrix kernels.
LinearConfig mmaProjection(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                           const UnitFormats &unit) noexcept {
  const auto [n, k] = w.matrix;
  const uint32_t cores = calibration.cores, columns = n / GGUF_TILE_COLUMNS;
  if (w.rows > kMaximumMmaStagedRows) {
    const uint64_t grid = uint64_t{(w.rows + GGUF_MMA_PREFILL_ROWS - 1) / GGUF_MMA_PREFILL_ROWS} * columns;
    const bool deep = step == StepKind::Decode && k >= kMmaDeepInputs && grid <= uint64_t{kMmaDeepTilesPerCore} * cores;
    return {.tile = LinearTile::GgufPrefill,
            .splits = tierSplits(grid, k, cores, {deep ? kMmaDeepTiers : kMmaPrefillTiers}),
            .mmaPrefill = true};
  }
  if (!unit.segments.registerTakes)
    return {.tile = LinearTile::GgufStaged, .splits = tierSplits(columns, k, cores, kMmaSplits)};
  // One pass of an affine pair takes longer than two past two table tiles.
  const uint32_t bits16 = unit.segments.weightBits16 ? unit.segments.weightBits16 : kMostWeightBits16;
  return {.tile = LinearTile::GgufRegister,
          .splits = unit.segments.affine ? affineRegisterSplits(kMmaAffineSplits, w.matrix, bits16, cores)
                                         : tierSplits(columns, k, cores, kRegisterSplits),
          .oneGateUpPass = w.epilogue == LinearEpilogue::GateUp && unit.oneFormat &&
                           (!unit.segments.affine || tableTiles(w.rows) <= 2),
          .fp32Table = true};
}

LinearConfig bf16Projection(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                            const UnitFormats &unit) noexcept {
  const auto [n, k] = w.matrix;
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores;
  const bool matrix = calibration.matmulLanes == MatmulLanes::Quads;
  const bool keepMatrix = step == StepKind::Decode && unit.keepDecodeMatrix;
  if (matrix ? !keepMatrix && prefillTakes(calibration, w.rows, w.matrix, unit)
             : w.rows > kMaximumStagedRows && !calibration.simdgroupMma)
    return {.tile = LinearTile::GgufPrefill};
  const bool gateUp = w.epilogue == LinearEpilogue::GateUp;
  // The column tile's only gate/up form is one format in one pass, and it reads no split planes.
  if (w.rows <= GGUF_COLUMN_ROWS && !unit.segments.split && w.epilogue != LinearEpilogue::UpWithGate &&
      (!gateUp || unit.oneFormat))
    return {.tile = LinearTile::GgufColumn,
            .splits = columnSplits(calibration, n, k, unit.segments.weightBits16),
            .oneGateUpPass = gateUp};
  if (calibration.simdgroupMma) return mmaProjection(calibration, step, w, unit);
  if (matrix)
    return {.tile = LinearTile::GgufMatrix,
            .splits = matrixSplits(p.matrixSplits, w, unit.segments.weightBits16, cores,
                                   calibration.memoryBytesPerSecond)};
  if (registers(calibration, unit.segments, w.rows))
    return {.tile = LinearTile::GgufRegister,
            .splits = tierSplits(n / GGUF_TILE_COLUMNS, k, cores, kRegisterSplits)};
  const LinearConfig config = stagedProjection(calibration, w);
  return config.splits == 1 && unsplitLeavesRowGroups(w.rows) && prefillWholeGroups(calibration, w.rows, n)
             ? LinearConfig{.tile = LinearTile::GgufPrefill}
             : config;
}

bool int8PrefillHolds(const KernelCalibration &calibration, LinearMatrix m, const SegmentFormats &formats) noexcept {
  return std::min(m.outputSize, m.inputSize) >= kPrefillInt8Side &&
         formats.prefillInt8Inputs >= calibration.projection.prefillInt8Inputs;
}
bool int8PrefillTakes(const KernelCalibration &calibration, LinearWorkload w, const SegmentFormats &formats) noexcept {
  const uint32_t rowTiles = (w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  return int8PrefillHolds(calibration, w.matrix, formats) &&
         (!formats.prefillLookups || uint64_t{w.matrix.outputSize / 32} * rowTiles >=
                                         uint64_t{kPrefillLookupTiles} * calibration.cores);
}

// Past the column tile's rows: a decode step's plans, whatever lanes share it, and a chunk's of up to one tile's rows.
bool runsDecodeInt8(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                     const UnitFormats &unit) noexcept {
  return calibration.projection.decodeInt8 && unit.decodeInt8Takes() && w.rows > GGUF_COLUMN_ROWS &&
         decodeInt8TakesSplits(w.matrix.inputSize, 1) && (step == StepKind::Decode || w.rows <= kMaximumDecodeTileRows);
}
LinearConfig decodeInt8Config(const KernelCalibration &calibration, LinearWorkload w, bool onePass) noexcept {
  // Counted in whole 32 rows: three groups of 16 (int8RowGroups) take the split of one of 32.
  const uint32_t groups = std::max(int8StorageRows(w.rows) / kMaximumInt8Rows, 1U);
  return {.tile = LinearTile::GgufStaged,
          .splits = tierSplits(uint64_t{groups} * w.matrix.outputSize / GGUF_TILE_COLUMNS, w.matrix.inputSize,
                               calibration.cores, kDecodeInt8Splits),
          .oneGateUpPass = onePass && w.epilogue == LinearEpilogue::GateUp && w.rows <= kMaximumPairRows,
          .decodeInt8 = true};
}

} // namespace

bool int8PrefillPaths(const KernelCalibration &calibration, Int8Activations int8Activations,
                      StepKind step) noexcept {
  return int8Activations != Int8Activations::Off && calibration.projection.prefillInt8Inputs != kNever &&
         step == StepKind::Prefill;
}

uint32_t projectionClassRows(const KernelCalibration &calibration, uint32_t rows, bool trellis) noexcept {
  const auto whole = [&](uint32_t step) { return (rows + step - 1) / step * step; };
  if (rows <= GGUF_COLUMN_ROWS) return GGUF_COLUMN_ROWS;
  if (calibration.matmulLanes == MatmulLanes::Quads) return whole(rows <= 8 ? 8 : rows <= 64 ? 16 : rows <= 128 ? 32 : 64);
  if (rows > kMaximumStagedRows) return whole(128);
  // Past the decode tiles an oQh projection computes whole halves of the prefill tile, not staged row groups. Apple7/8
  // run every projection on a prefill tile there.
  if ((trellis || calibration.simdgroupMma) && rows > kMaximumDecodeTileRows) return trellisStorageRows(rows, true);
  // The rest of a step in two passes (decodePassRows) may run the column tile.
  constexpr uint32_t kColumnRest = kMaximumRegisterRows + GGUF_COLUMN_ROWS;
  if (calibration.simdgroupMma && rows > kMaximumRegisterRows && rows <= kColumnRest) return kColumnRest;
  return stagedTileRows(rows);
}

// Decided by the last row count of the plan's class, so that no class holds both tiles.
bool prefillTakes(const KernelCalibration &calibration, uint32_t rows, LinearMatrix matrix,
                  const UnitFormats &unit) noexcept {
  const MatrixLaw &law = calibration.projection.matrixSplits;
  const uint32_t most = projectionClassRows(calibration, rows);
  const bool deep = matrix.inputSize >= law.deepInputs;
  if (most <= std::max(kMatrixGroupRows, deep ? law.rowsPerByte * unit.segments.weightBits16 / 128 : 0)) return false;
  const uint32_t whole = gguf_prefill_most_whole_groups(most), groups = gguf_prefill_groups(most, whole);
  const bool light = deep && (unit.segments.lightDecode || !whole) && groups > 1;
  return uint64_t{matrix.outputSize / GGUF_TILE_COLUMNS} * groups >=
         uint64_t{light ? law.lightFromThreadgroups : law.prefillFromThreadgroups} * calibration.cores;
}

bool decodeInt8TakesSplits(uint32_t k, uint32_t splits) noexcept {
  return k % GGUF_ROTATION_BLOCK == 0 && splits && (k / 32) % (splits * kQuantFormats[GGUF_FMT_PQ20].meta_groups) == 0;
}

SegmentFormats segmentFormats(std::span<const Projection *const> projections) noexcept {
  SegmentFormats formats{.registerTiles = 0,
                         .decodeInt8Takes = true,
                         .prefillInt8Inputs = UINT32_MAX,
                         .matrixInt8Takes = true,
                         .int8Teams = true,
                         .affine = true};
  uint32_t bits16 = 0, count = 0, quantized = 0;
  for (const Projection *p : projections) {
    if (!p) continue;
    uint64_t weights = 0, bytes = 0;
    for (const QuantizedSegment &s : p->blocks().segments) {
      if (s.isFloat()) continue;
      const uint32_t format = s.formatId;
      formats.lightDecode &= lightDecode(format);
      formats.registerTakes &= quant_register_tensor(format, s.inputSize);
      formats.registerTiles = std::max(formats.registerTiles, registerTiles(format));
      formats.decodeInt8Takes &= quant_decode_int8_format(format);
      const bool lookups = quant_prefill_int8_stage_format(s.kernelFormat()),
                 wholeStages = s.inputSize % GGUF_PREFILL_INT8_STAGE_INPUTS == 0;
      formats.prefillInt8Inputs = std::min(
          formats.prefillInt8Inputs, lookups && !wholeStages ? 0 : quant_prefill_int8_inputs(s.kernelFormat()));
      formats.prefillLookups |= lookups;
      formats.matrixInt8Takes &= quant_prefill_int8_plane_format(s.kernelFormat());
      formats.int8Teams &= quant_prefill_int8_team_format(s.kernelFormat());
      formats.affine &= quant_affine_format(format);
      formats.split |= s.codes == QuantizedSegment::Codes::Split || s.codes == QuantizedSegment::Codes::Leading;
      const uint64_t n = uint64_t{s.outputSize} * s.inputSize;
      weights += n;
      bytes += n * s.format().block_bytes / s.format().block_elements;
      ++quantized;
    }
    bits16 += weights ? uint32_t(128 * bytes / weights) : 0;
    ++count;
  }
  if (!quantized) return {};
  formats.weightBits16 = bits16 / count;
  return formats;
}

UnitFormats unitFormats(std::span<const Projection *const> projections) noexcept {
  const Projection *up = projections[0], *gate = projections.size() == 2 ? projections[1] : nullptr;
  if (!up) return {};
  const std::vector<QuantizedSegment> &segments = up->blocks().segments;
  UnitFormats unit{.segments = segmentFormats(projections), .rotated = up->rotation && (!gate || gate->rotation)};
  if (gate) {
    const std::vector<QuantizedSegment> &gates = gate->blocks().segments;
    unit.oneFormat = segments.size() == 1 && gates.size() == 1 && !segments.front().isFloat() &&
                     segments.front().formatId == gates.front().formatId;
    return unit;
  }
  unit.keepDecodeMatrix = up->keepDecodeMatrix && up->destination == FloatOutput::BFloat16 && !up->planOutputs() &&
                          std::ranges::count_if(segments, [](const QuantizedSegment &s) { return !s.isFloat(); }) > 1;
  return unit;
}

UnitFormats unitFormats(const ProjectionShape &shape) noexcept {
  return {.segments = shape.formats, .rotated = shape.rotated};
}

// Apple7/8 compute a step of these rows as one of 32 and one of the rest, each on the tiles of a step of its rows: the
// 64-row prefill tile takes as long for 48 rows as for 64.
uint32_t decodePassRows(const KernelCalibration &calibration, StepKind step, LinearWorkload w, const UnitFormats &unit,
                        const Projection *p, const Projection *gate) noexcept {
  if (!calibration.simdgroupMma || step != StepKind::Decode || !unit.segments.registerTakes ||
      w.rows <= kMaximumRegisterRows || w.rows > kMmaDecodePassRows)
    return 0;
  if (!p) return kMaximumRegisterRows;
  if (p->planeInputs() || (gate && gate->planeInputs())) return 0;
  const std::vector<QuantizedSegment> &segments = p->blocks().segments;
  const auto quantized = std::ranges::count_if(segments, [](const QuantizedSegment &s) { return !s.isFloat(); });
  if (!quantized) return 0;
  if (w.epilogue != LinearEpilogue::None && segments.size() != 1) return 0;
  if (w.epilogue == LinearEpilogue::GateUp && gate &&
      (gate->blocks().segments.size() != 1 || gate->blocks().segments.front().isFloat()))
    return 0;
  // The column tile, which the rest may run, fuses no more bf16 segments.
  if (w.epilogue == LinearEpilogue::None && p->destination == FloatOutput::BFloat16 &&
      size_t(quantized) > kFusedSegments)
    return 0;
  return kMaximumRegisterRows;
}

static bool int8AtAnyRows(const KernelCalibration &calibration, Int8Activations int8Activations, LinearWorkload w,
                          const SegmentFormats &formats) noexcept {
  return int8Activations == Int8Activations::EveryStep && formats.matrixInt8Takes &&
         int8PrefillHolds(calibration, w.matrix, formats);
}
static LinearConfig int8PrefillConfig(const KernelCalibration &calibration, LinearWorkload w,
                                      const SegmentFormats &formats) noexcept {
  const uint64_t tiles = (w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  // A pair in one pass is a team already.
  const bool teams =
      calibration.projection.int8Teams && formats.int8Teams && w.epilogue != LinearEpilogue::GateUp;
  return {.tile = LinearTile::GgufPrefillInt8,
          .splits = teams ? tierSplits(w.matrix.outputSize / 32 * tiles, w.matrix.inputSize, calibration.cores,
                                       {kInt8TeamTiers})
                          : 1};
}
static LinearConfig int8StepTile(const KernelCalibration &calibration, LinearWorkload w,
                                 const SegmentFormats &formats) noexcept {
  return w.rows <= kMatrixGroupRows ? LinearConfig{.tile = LinearTile::GgufMatrixInt8}
                                    : int8PrefillConfig(calibration, w, formats);
}

LinearConfig selectProjection(const KernelCalibration &calibration, Int8Activations int8Activations, StepKind step,
                              LinearWorkload w, const UnitFormats &unit) noexcept {
  if (int8AtAnyRows(calibration, int8Activations, w, unit.segments))
    return int8StepTile(calibration, w, unit.segments);
  if (int8Activations != Int8Activations::Off && runsDecodeInt8(calibration, step, w, unit))
    return decodeInt8Config(calibration, w, unit.oneFormat);
  if (w.rows > kMaximumDecodeTileRows && int8PrefillPaths(calibration, int8Activations, step) &&
      int8PrefillTakes(calibration, w, unit.segments))
    return int8PrefillConfig(calibration, w, unit.segments);
  return bf16Projection(calibration, step, w, unit);
}

// The matrix tile decodes weights itself; more rows go to the prefill tile, which decodes each weight once per tile.
LinearConfig trellisProjection(const KernelCalibration &calibration, LinearWorkload w, uint32_t bits16) noexcept {
  const ProjectionCalibration &p = calibration.projection;
  const auto [n, k] = w.matrix;
  if (w.rows > kMaximumDecodeTileRows) return {.tile = LinearTile::GgufPrefill, .splits = 1};
  return {.tile = LinearTile::GgufMatrix,
          .splits = latencySplits(p.matrixSplits,
                                  n / TRELLIS_OUTPUT_BLOCK * trellisBytesInFlight(bits16, trellisStaged(calibration)),
                                  k, calibration.memoryBytesPerSecond)};
}

// For every format of the shape: the fewest bits a weight give the most splits.
std::vector<LinearConfig> decodeConfigurations(const KernelCalibration &calibration, Int8Activations int8Activations,
                                               StepKind step, LinearWorkload w, const UnitFormats &unit) {
  const uint32_t cores = calibration.cores, n = w.matrix.outputSize, k = w.matrix.inputSize;
  UnitFormats named = unit;
  named.segments.registerTiles = kRegisterTableTiles;
  named.segments.weightBits16 = kLeastWeightBits16;
  std::vector<LinearConfig> configurations{bf16Projection(calibration, step, w, named)};
  // Past the first row group the weights, which the shape does not tell, choose matrix or prefill tile: list both.
  if (calibration.matmulLanes == MatmulLanes::Quads && w.rows > kMatrixGroupRows)
    configurations = {{.tile = LinearTile::GgufMatrix,
                       .splits = matrixSplits(calibration.projection.matrixSplits, w, kLeastWeightBits16, cores,
                                              calibration.memoryBytesPerSecond)},
                      {.tile = LinearTile::GgufPrefill}};
  if (int8Activations == Int8Activations::EveryStep && int8PrefillHolds(calibration, w.matrix, unit.segments))
    configurations.push_back(int8StepTile(calibration, w, unit.segments));
  if (int8Activations != Int8Activations::Off && runsDecodeInt8(calibration, step, w, unit))
    for (const bool onePass : {false, true}) configurations.push_back(decodeInt8Config(calibration, w, onePass));
  if (w.epilogue == LinearEpilogue::GateUp && w.rows <= GGUF_COLUMN_ROWS)
    configurations.push_back({.tile = LinearTile::GgufColumn,
                              .splits = columnSplits(calibration, n, k, kLeastWeightBits16),
                              .oneGateUpPass = true});
  if (calibration.simdgroupMma) {
    // The formats also choose between the register and the staged tile and its splits, and pair a gate and an up.
    named.segments.registerTakes = false;
    configurations.push_back(mmaProjection(calibration, step, w, named));
    named.segments.registerTakes = unit.segments.registerTakes;
    for (const bool affine : {false, true}) {
      named.segments.affine = affine;
      for (const bool oneFormat : {false, true}) {
        named.oneFormat = oneFormat;
        configurations.push_back(mmaProjection(calibration, step, w, named));
      }
    }
    return configurations;
  }
  if (registers(calibration, named.segments, w.rows)) configurations.push_back(stagedProjection(calibration, w));
  return configurations;
}

// Whole groups compute no padding rows; short ones give more threadgroups where whole ones would leave cores idle.
uint32_t prefillWholeGroups(const KernelCalibration &calibration, uint32_t rows, uint32_t columns) noexcept {
  const uint32_t whole = gguf_prefill_most_whole_groups(rows);
  const uint64_t threadgroups = uint64_t{columns / GGUF_TILE_COLUMNS} * gguf_prefill_groups(rows, whole);
  return threadgroups < uint64_t{kPrefillWholeFromThreadgroups} * calibration.cores ? 0 : whole;
}

namespace {

// The memory rate the matmuls need for these weights, in percent of what the device delivers; 0 if it reports none.
uint64_t prefillMemoryDemand(const KernelCalibration &calibration, uint32_t format) noexcept {
  if (!calibration.memoryBytesPerSecond) return 0;
  const uint64_t weightGroups = calibration.cores * calibration.projection.operationsPerSecond /
                                (uint64_t{2} * GGUF_PREFILL_GROUP_ROWS * 32);
  return 100 * weightGroups * quant_plane_bytes(format) / calibration.memoryBytesPerSecond;
}

} // namespace

uint32_t prefillWalk(const KernelCalibration &calibration, uint32_t format, uint32_t groups) noexcept {
  const uint64_t demand = prefillMemoryDemand(calibration, format);
  return groups <= (demand >= 200 ? 4U : demand >= 100 ? 3U : 2U) ? groups : 2;
}

// Worth it only for weights that outrun the memory. Formats under 8 bits have no shared-stage kernels.
bool prefillSharesStage(const KernelCalibration &calibration, uint32_t format, uint32_t rows, uint32_t columns,
                        uint32_t k) noexcept {
  const SharedStageLaw &law = calibration.projection.prefillSharedStage;
  const uint64_t demand = prefillMemoryDemand(calibration, format);
  const uint32_t groups = gguf_prefill_groups(rows, gguf_prefill_most_whole_groups(rows));
  const uint32_t tiles = (rows + GGUF_PREFILL_SHARED_ROWS - 1) / GGUF_PREFILL_SHARED_ROWS;
  const bool again = demand >= 200 ? groups > law.ownGroups
                                   : demand >= 100 && k / 32 * quant_plane_bytes(format) > law.cachedRowBytes &&
                                         groups > 2 * tiles;
  return again && quant_wide_format(format) &&
         uint64_t{tiles} * (columns / GGUF_TILE_COLUMNS) >= uint64_t{law.fromThreadgroups} * calibration.cores;
}

// Row tiles per column walk. A last block of 9 to 15 row tiles runs badly, so such a chunk keeps 8.
uint32_t int8PrefillWalk(const KernelCalibration &calibration, uint32_t rows, uint32_t k,
                         uint32_t kernelFormat) noexcept {
  if (quant_prefill_int8_byte_format(kernelFormat)) return 2 * GGUF_PREFILL_INT8_BYTE_TILES;
  if (k <= kShortWalkInputs) return 4;
  const uint32_t tiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  if (calibration.projection.int8PairsRowTiles && quant_prefill_int8_plane_format(kernelFormat) &&
      (tiles % 32 <= 8 || tiles % 32 >= 16))
    return 32;
  return 8;
}

// Row tiles stacked in one threadgroup read their columns' weights from that core's cache.
uint32_t int8PrefillStack(const KernelCalibration &calibration, uint32_t rows, uint32_t columns, uint32_t k,
                          uint32_t kernelFormat) noexcept {
  const uint64_t cores = calibration.cores, weights = uint64_t{columns} * k,
                 across = columns / GGUF_TILE_COLUMNS * GGUF_PREFILL_INT8_SIMDGROUPS;
  const uint32_t tiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  if (!quant_prefill_int8_plane_format(kernelFormat)) {
    const uint32_t most = quant_prefill_int8_byte_format(kernelFormat) ? GGUF_PREFILL_INT8_BYTE_TILES
                                                                       : GGUF_PREFILL_INT8_STAGE_TILES,
                   groups = (tiles + most - 1) / most;
    return (tiles + groups - 1) / groups;
  }
  const bool pays = across >= kInt8StackWaves * cores || weights >= kInt8WholeStackWeights * cores;
  if (pays && (tiles == 3 || tiles == 5 || tiles == 7)) return tiles;
  return calibration.projection.int8PairsRowTiles && k > kShortWalkInputs && tiles % 2 == 0 ? 2 : 1;
}

Int8PrefillThreadgroup int8PrefillThreadgroup(const KernelCalibration &calibration, uint32_t rows, uint32_t columns,
                                              uint32_t k, uint32_t kernelFormat, uint32_t team) noexcept {
  if (team == 1) {
    const uint32_t stack = int8PrefillStack(calibration, rows, columns, k, kernelFormat);
    const bool strips = quant_prefill_int8_byte_format(kernelFormat) ||
                        (stack == 1 && quant_prefill_int8_plane_format(kernelFormat));
    return {stack, strips ? GGUF_PREFILL_INT8_SIMDGROUPS : 1};
  }
  // Two teams of two share weights, one above the other, but none beside a half tile's, which waits at another barrier.
  const uint32_t tiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  const bool half = (rows - 1) % GGUF_PREFILL_INT8_ROWS < GGUF_FRAGMENT_ROWS;
  if (team == 2 && tiles % 2 == 0) return {half ? 1U : 2U, 1};
  return {1, team == 2 ? 2U : 1U};
}

bool int8PairTakes(const KernelCalibration &calibration, uint32_t rows, const Projection &gate,
                   const Projection &up) noexcept {
  constexpr uint32_t kMostRows = 512;
  const std::vector<QuantizedSegment> &g = gate.blocks().segments, &u = up.blocks().segments;
  return calibration.projection.int8Teams && rows <= kMostRows && g.size() == 1 && u.size() == 1 &&
         !g.front().isFloat() && g.front().kernelFormat() == u.front().kernelFormat() &&
         quant_prefill_int8_team_format(u.front().kernelFormat()) && !gate.rotation && !up.rotation &&
         !gate.planeInputs() && !up.planeInputs();
}

FloatPlan selectFloatPlan(const KernelCalibration &calibration, uint32_t rows, uint32_t outputSize, uint32_t formatId,
                          uint32_t inputSize) noexcept {
  const FloatTileCalibration &f = calibration.floatTile;
  const uint64_t tiles =
      uint64_t{floatTileRows(calibration, rows)} * ((outputSize + GGUF_FLOAT_NA_COLUMNS - 1) / GGUF_FLOAT_NA_COLUMNS);
  // The grid in half tiles per core.
  const uint32_t halves = formatId == GGUF_FMT_BF16                 ? f.bf16Halves
                          : formatId == QuantizedSegment::kFloat32 ? f.f32Halves
                                                                   : f.quantizedRowsHalves;
  const bool accelerator =
      tiles && 2 * tiles >= uint64_t{halves} * calibration.cores && floatAcceleratorRuns(rows, inputSize);
  return {accelerator ? FloatTile::NeuralAccelerator : FloatTile::Simdgroup,
          uint64_t{rows} * inputSize * sizeof(uint16_t) >= f.rowsFirstFromBytes};
}

uint32_t floatTileRows(const KernelCalibration &calibration, uint32_t rows) noexcept {
  const bool accelerators = calibration.matmulLanes == MatmulLanes::Quads;
  return accelerators && rows >= calibration.floatTile.minimumRows
             ? (rows + GGUF_FLOAT_NA_ROWS - 1) / GGUF_FLOAT_NA_ROWS
             : 0;
}

uint32_t moeRouterFormat(std::span<const BlockMoeWeights *const> blocks) noexcept {
  // Routers per format, F32 counted one past the GGUF formats.
  std::array<uint32_t, GGUF_FMT_COUNT + 1> routers{};
  for (const BlockMoeWeights *block : blocks) ++routers[std::min<uint32_t>(block->router.formatId, GGUF_FMT_COUNT)];
  const auto router = std::max_element(routers.begin(), routers.end());
  return *router && router < routers.end() - 1 ? uint32_t(router - routers.begin()) : QuantizedSegment::kFloat32;
}

uint32_t moeInt8Routes(std::span<const BlockMoeWeights *const> blocks) noexcept {
  if (std::ranges::none_of(blocks, [](const BlockMoeWeights *block) { return moeInt8GateUp(*block); })) return 0;
  return std::ranges::all_of(blocks, [](const BlockMoeWeights *block) { return moeInt8Down(*block); })
             ? kInt8PassRoutesPerExpert
             : kInt8GateUpRoutesPerExpert;
}

bool moeGridLookupExperts(std::span<const BlockMoeWeights *const> blocks) noexcept {
  size_t lookups = 0;
  for (const BlockMoeWeights *block : blocks)
    for (const BlockExpertProjection *projection : {&block->gate, &block->up, &block->down})
      lookups += gridLookup(projection->routed.formatId);
  return 2 * lookups > 3 * blocks.size();
}

// Staged experts take 8-row tiles while an expert averages at most one row; int8 passes need enough routes to pay.
MoeConfig selectMoe(const KernelCalibration &calibration, Int8Activations int8Activations, StepKind step,
                    const MoeShape &shape, uint32_t routerFormat, uint32_t rows) noexcept {
  const uint64_t routes = uint64_t{rows} * shape.expertsPerToken;
  MoeConfig config;
  // The simdgroup matrix passes have no trellis kernels, and one plan serves every block.
  config.ggufTile = calibration.simdgroupMma && !shape.trellisExperts ? MoeGgufTile::Mma : MoeGgufTile::Staged;
  config.router = selectFloatPlan(calibration, rows, shape.experts, routerFormat, shape.hiddenSize);
  if (calibration.matmulLanes == MatmulLanes::Quads && !shape.trellisExperts) {
    config.expertTile = MoeExpertTile::M32;
    config.matrixTile = true;
    config.int8Passes = shape.int8Routes && int8PrefillPaths(calibration, int8Activations, step) &&
                        rows > kMaximumDecodeTileRows && routes >= uint64_t{shape.int8Routes} * shape.experts;
    const uint32_t downColumns = shape.hiddenSize / GGUF_TILE_COLUMNS;
    config.chainedPasses = !config.int8Passes &&
                           rows <= (shape.gridLookupExperts ? calibration.moe.gridChainedRows
                                                            : calibration.moe.matrixChainedRows) &&
                           downColumns <= MOE_CHAINED_MAX_DOWN_COLUMNS;
    // A down threadgroup's walk of K is short against its start, so on a busy grid each runs several column tiles.
    const uint64_t downThreadgroups =
        uint64_t{rows} * shape.routesPerToken() / uint32_t(MoeExpertTile::M32) * downColumns;
    if (!config.chainedPasses && shape.expertIntermediateSize <= calibration.moe.wideDownInputs &&
        downThreadgroups >= uint64_t{calibration.moe.wideDownFromThreadgroups} * calibration.cores)
      config.downColumnTiles = kMoeDownColumnTiles;
    return config;
  }
  const uint64_t smallTileRoutes =
      step == StepKind::Prefill && shape.gateSoftcap ? calibration.moe.softcapPrefillSmallTileRoutes : 1;
  config.expertTile = routes <= smallTileRoutes * shape.experts ? MoeExpertTile::M8 : MoeExpertTile::M32;
  // Beyond 32 rows on 8-row tiles separate passes are faster.
  config.chainedPasses = config.ggufTile == MoeGgufTile::Staged && step == StepKind::Decode &&
                         rows <= kMaximumDecodeTileRows &&
                         (config.expertTile == MoeExpertTile::M32 || rows <= uint32_t(MoeExpertTile::M32)) &&
                         shape.hiddenSize / GGUF_TILE_COLUMNS <= MOE_CHAINED_MAX_DOWN_COLUMNS;
  // Trellis passes gather every step, unchained, on tiles of whole 16-row fragments.
  if (shape.trellisExperts) {
    config.trellisStaged = trellisStaged(calibration);
    config.chainedPasses = false;
    if (config.expertTile == MoeExpertTile::M8) config.expertTile = MoeExpertTile::M16;
    config.trellisWide = config.expertTile == MoeExpertTile::M32 && rows >= calibration.moe.trellisWideRows;
  }
  return config;
}

} // namespace splash::ops
