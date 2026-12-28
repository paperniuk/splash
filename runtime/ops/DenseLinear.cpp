#include "DenseLinear.hpp"

#include "metal/abi/DenseLinear.h"
#include "metal/abi/Gguf.h"
#include "ops/BufferExtent.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

struct DenseTile final {
  uint32_t rows, columns, simdgroups;
  const char *name;
};
constexpr DenseTile kEight{64, 64, 8, "dense_linear_m64n64s8"};
constexpr DenseTile kSquare{64, 64, 4, "dense_linear_m64n64s4"};
constexpr DenseTile kPair{64, 64, 2, "dense_linear_m64n64s2"};
// Apple7/8's, on simdgroup MMA kernels.
constexpr DenseTile kMmaSmall{8, 64, 2, "dense_linear_mma_m8n64"};
constexpr DenseTile kMmaMedium{16, 64, 2, "dense_linear_mma_m16n64"};
constexpr DenseTile kMma{64, 128, 8, "dense_linear_mma_m64n128"};
constexpr DenseTile kMmaWide{32, 256, 8, "dense_linear_mma_m32n256"};
constexpr uint32_t kMmaWideInputs = 4096;
constexpr uint32_t kRowTile = 64;

// Two simdgroups a tile, 32 rows of 64 columns each, read the least from memory for a product; more a tile keep more of
// them in flight on a small grid.
const DenseTile &tileOf(const KernelCalibration &calibration, uint32_t rows, uint32_t outputs,
                        uint32_t inputs) noexcept {
  if (calibration.simdgroupMma) {
    const auto groups = [&](const DenseTile &tile) {
      return ((uint64_t{rows} + tile.rows - 1) / tile.rows) * (outputs / tile.columns);
    };
    if (groups(kMmaSmall) <= 24ull * calibration.cores) return kMmaSmall;
    if (groups(kMmaMedium) <= 128ull * calibration.cores) return kMmaMedium;
    return inputs >= kMmaWideInputs && outputs % kMmaWide.columns == 0 ? kMmaWide : kMma;
  }
  const DenseTileCalibration &d = calibration.denseTile;
  // In half 64 x 64 tiles, as the thresholds count.
  const uint64_t halves = 2 * uint64_t{(rows + kRowTile - 1) / kRowTile} * (outputs / 64);
  const auto atLeast = [&](uint32_t perCore) { return halves >= uint64_t{perCore} * calibration.cores; };
  if (atLeast(d.pairFromHalves)) return kPair;
  return rows <= kRowTile || !atLeast(d.eightBelowHalves) ? kEight : kSquare;
}

const char *epilogueSuffix(DenseEpilogue epilogue) noexcept {
  switch (epilogue) {
  case DenseEpilogue::None:
    return "";
  case DenseEpilogue::GeluTanh:
    return "_gelu_tanh";
  case DenseEpilogue::GeluErf:
    return "_gelu_erf";
  case DenseEpilogue::SiluGated:
    return "_silu_gated";
  case DenseEpilogue::Residual:
    return "_residual";
  case DenseEpilogue::ScaledResidual:
    return "_scaled_residual";
  }
  return "";
}

// Inkling's FFN has kernels of its shape on Apple7/8.
std::string pipelineOf(const DenseTile &tile, uint32_t outputs, uint32_t inputs, DenseEpilogue epilogue) {
  if (&tile == &kMma && inputs == 1024 && outputs == 4096 && epilogue == DenseEpilogue::GeluErf)
    return "dense_linear_mma_inkling_ffn_up";
  if (&tile == &kMmaWide && inputs == 4096 && outputs == 1024 && epilogue == DenseEpilogue::ScaledResidual)
    return "dense_linear_mma_inkling_ffn_down_scaled_residual";
  return std::string(tile.name) + epilogueSuffix(epilogue);
}

bool storesFloat32(DenseEpilogue epilogue) noexcept {
  return epilogue == DenseEpilogue::Residual || epilogue == DenseEpilogue::ScaledResidual;
}

// What a dispatch of one of a projection's tensors takes beside its weights, from the tensor's first column on.
struct Columns final {
  const metal::MetalBuffer &input;
  metal::MetalBuffer bias, scale, output;
  uint32_t inputSize, outputSize, rows;
  DenseEpilogue epilogue;
};

void addFloat(metal::CommandGraph &graph, const KernelCalibration &calibration, const metal::MetalBuffer &weight,
              uint32_t outputs, const Columns &c) {
  const DenseTile &tile = tileOf(calibration, c.rows, outputs, c.inputSize);
  const DenseTileCalibration &caches = calibration.denseTile;
  const uint32_t columns = DenseLinear::kOutputMultiple,
                 fit = std::max(caches.cachedWeights / (c.inputSize * 2) / columns, 1U) * columns,
                 run = c.rows < caches.runRows ? outputs : fit;
  const uint64_t outputBytes = storesFloat32(c.epilogue) ? 4 : 2;
  for (uint32_t first = 0; first < outputs; first += run) {
    metal::BufferList buffers{c.input, weight.from(uint64_t{first} * c.inputSize * 2), c.bias.from(uint64_t{first} * 2),
                              c.output.from(first * outputBytes)};
    if (c.epilogue == DenseEpilogue::ScaledResidual) buffers.push_back(c.scale.from(uint64_t{first} * 2));
    graph.add(pipelineOf(tile, outputs, c.inputSize, c.epilogue), std::move(buffers),
              DenseLinearParams{c.rows, c.outputSize, c.inputSize, 0},
              {(c.rows + tile.rows - 1) / tile.rows, std::min(run, outputs - first) / tile.columns, 1},
              {tile.simdgroups * 32, 1, 1});
  }
  // The tiles other row counts take.
  if (graph.preparesAlternates() && calibration.simdgroupMma) {
    for (const DenseTile *other : {&kMmaSmall, &kMmaMedium, &kMma, &kMmaWide})
      if (other != &tile &&
          (other != &kMmaWide || (c.inputSize >= kMmaWideInputs && outputs % kMmaWide.columns == 0)))
        graph.alternate(pipelineOf(*other, outputs, c.inputSize, c.epilogue));
  } else if (graph.preparesAlternates())
    for (const DenseTile *other : {&kEight, &kSquare, &kPair})
      if (other != &tile && (other != &kPair || calibration.denseTile.pairFromHalves != kNever))
        graph.alternate(std::string(other->name) + epilogueSuffix(c.epilogue));
}

void addPlanes(metal::CommandGraph &graph, const std::string &name, const QuantizedSegment &q, const Columns &c) {
  const uint32_t groups = gguf_prefill_groups(c.rows, gguf_prefill_most_whole_groups(c.rows));
  graph.add(name, {c.input, q.plane0, q.plane1Slot(), q.meta, c.output, c.bias, c.scale ? c.scale : c.bias},
            DenseLinearParams{c.rows, c.outputSize, c.inputSize, 0},
            {uint64_t{q.outputSize} / GGUF_TILE_COLUMNS * groups, 1, 1}, {GGUF_STAGED_THREADS, 1, 1});
}

} // namespace

DenseLinear::DenseLinear(const DeviceCapabilities &device) noexcept : calibration_(KernelCalibration::of(device)) {}

// Quantized projections never take int8 inputs: rounding a vision tower's inputs so moves its embeddings too far.
std::string DenseLinear::kernel(uint32_t rows, uint32_t outputSize, uint32_t inputSize, DenseEpilogue epilogue,
                                uint32_t format) const {
  if (format == QuantizedSegment::kFloat32)
    return pipelineOf(tileOf(calibration_, rows, outputSize, inputSize), outputSize, inputSize, epilogue);
  return std::string("gguf_prefill_") + kQuantFormats[format].name + "_dense" + epilogueSuffix(epilogue);
}

uint32_t DenseLinear::paddedRows(uint32_t rows) noexcept { return (rows + kRowTile - 1) / kRowTile * kRowTile; }

void DenseLinear::requireWeights(const DenseWeights &weights, uint32_t outputSize, uint32_t inputSize,
                                 const std::string &name) {
  static_assert(kOutputMultiple % kEight.columns == 0 && kOutputMultiple % kSquare.columns == 0 &&
                    kOutputMultiple % kPair.columns == 0,
                "an output multiple fills every tile's columns");
  if (!outputSize || outputSize % kOutputMultiple || !inputSize || inputSize % kInputMultiple)
    throw std::invalid_argument(name + " is " + std::to_string(outputSize) + " x " + std::to_string(inputSize) +
                                ", not whole multiples of the dense tiles' " + std::to_string(kOutputMultiple) +
                                " x " + std::to_string(kInputMultiple));
  uint64_t stacked = 0;
  for (const QuantizedSegment &tensor : weights.quantized) {
    const bool values = tensor.isFloat() && tensor.formatId == GGUF_FMT_BF16;
    if (tensor.inputSize != inputSize || !tensor.outputSize || tensor.outputSize % kOutputMultiple ||
        !(values || (!tensor.isFloat() && quant_dense_format(tensor.formatId))))
      throw std::invalid_argument(name + " takes Q8_0, Q4_1 or MLX affine planes or bf16 rows of " +
                                  std::to_string(inputSize) + " inputs, not " + tensor.name() + " of " +
                                  std::to_string(tensor.outputSize) + " x " + std::to_string(tensor.inputSize));
    if (values) requireBytes(tensor.plane0, uint64_t{tensor.outputSize} * inputSize * 2, name + " weight");
    else requireSegmentPlanes(tensor, name);
    stacked += tensor.outputSize;
  }
  if (!weights.isQuantized()) requireBytes(weights.weight, uint64_t{outputSize} * inputSize * 2, name + " weight");
  else if (stacked != outputSize)
    throw std::invalid_argument(name + "'s tensors make up " + std::to_string(stacked) + " outputs, not " +
                                std::to_string(outputSize));
  requireBytes(weights.bias, uint64_t{outputSize} * 2, name + " bias");
  if (weights.scale) requireBytes(weights.scale, uint64_t{outputSize} * 2, name + " scale");
}

void DenseLinear::add(metal::CommandGraph &graph, const DenseWeights &weights, uint32_t outputSize,
                      uint32_t inputSize, const metal::MetalBuffer &input, const metal::MetalBuffer &output,
                      uint32_t rows, DenseEpilogue epilogue) const {
  // The weights' owner checked them with requireWeights.
  requireBytes(input, uint64_t{paddedRows(rows)} * inputSize * 2, "dense input");
  const bool scaled = epilogue == DenseEpilogue::ScaledResidual;
  const uint64_t outputBytes = storesFloat32(epilogue) ? 4 : 2;
  requireBytes(output, uint64_t{rows} * outputSize * outputBytes, "dense output");
  if (!weights.isQuantized())
    return addFloat(graph, calibration_, weights.weight, outputSize,
                    {input, weights.bias, weights.scale, output, inputSize, outputSize, rows, epilogue});
  uint64_t column = 0;
  for (const QuantizedSegment &tensor : weights.quantized) {
    const Columns columns{input,
                          weights.bias.from(column * 2),
                          scaled ? weights.scale.from(column * 2) : metal::MetalBuffer{},
                          output.from(column * outputBytes),
                          inputSize,
                          outputSize,
                          rows,
                          epilogue};
    if (tensor.isFloat()) addFloat(graph, calibration_, tensor.plane0, tensor.outputSize, columns);
    else addPlanes(graph, kernel(rows, tensor.outputSize, inputSize, epilogue, tensor.formatId), tensor, columns);
    column += tensor.outputSize;
  }
}

} // namespace splash::ops
