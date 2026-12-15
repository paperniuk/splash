#include "model/AdapterExecution.hpp"
#include "model/AdapterPreparationBudget.hpp"
#include "model/ExpertStore.hpp"
#include "model/ModelFactory.hpp"
#include "model/GgufPreparation.hpp"
#include "model/WeightStore.hpp"
#include "model/Bfloat16.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/LoRA.h"
#include "metal/abi/MoE.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace splash::model {
namespace {
uint64_t align256(uint64_t bytes) { return (bytes + 255) & ~uint64_t{255}; }
uint64_t nativeAdapterBytes(const SourceTensor &source, uint32_t) {
  return source.bytes;
}

void readNativeAdapterRows(const SourceTensor &source, uint32_t, void *destination,
                           uint64_t bytes) {
  source.read(0, {static_cast<uint8_t *>(destination), static_cast<size_t>(bytes)});
}
void groupGdnRows(metal::MetalBuffer &buffer, uint32_t outputs, uint32_t from,
                  uint32_t headRows, uint32_t keyHeads, uint32_t valueHeads) {
  if (!buffer) return;
  const uint64_t rowBytes = buffer.sizeBytes() / outputs;
  auto *rows = static_cast<uint8_t *>(buffer.contents());
  std::vector<uint8_t> temporary(rowBytes);
  std::vector<uint8_t> visited(outputs - from, 0);
  const uint32_t perKey = valueHeads / keyHeads;
  for (uint32_t start = from; start < outputs; ++start) {
    if (visited[start - from]) continue;
    std::memcpy(temporary.data(), rows + uint64_t{start} * rowBytes, rowBytes);
    uint32_t current = start;
    while (true) {
      visited[current - from] = 1;
      const uint32_t local = current - from;
      const uint32_t head = local / headRows;
      const uint32_t next = from + ((head % perKey) * keyHeads + head / perKey) *
                                      headRows + local % headRows;
      if (next == start) break;
      std::memcpy(rows + uint64_t{current} * rowBytes, rows + uint64_t{next} * rowBytes, rowBytes);
      current = next;
    }
    std::memcpy(rows + uint64_t{current} * rowBytes, temporary.data(), rowBytes);
  }
}

uint32_t dtype(const std::string &name) {
  if (name == "F32") return 0;
  if (name == "BF16") return 1;
  if (name == "F16") return 2;
  throw std::invalid_argument("unsupported LoRA dtype");
}
int expertProjection(PeftProjection projection) {
  switch (projection) {
    case PeftProjection::ExpertGate:
    case PeftProjection::SharedGate: return 0;
    case PeftProjection::ExpertUp:
    case PeftProjection::SharedUp: return 1;
    case PeftProjection::ExpertDown:
    case PeftProjection::SharedDown: return 2;
    default: return -1;
  }
}
bool sharedProjection(PeftProjection projection) {
  return projection == PeftProjection::SharedGate || projection == PeftProjection::SharedUp ||
         projection == PeftProjection::SharedDown;
}

struct DoRABase final {
  DoRABase() = default;
  explicit DoRABase(const ops::QuantizedSegment *rows, uint32_t offset = 0)
      : segment(rows), rowOffset(offset) {}
  const ops::QuantizedSegment *segment = nullptr;
  uint32_t rowOffset = 0;
  uint32_t gdnHeadDimension = 0;
  uint32_t gdnKeyHeads = 0;
  uint32_t gdnValueHeads = 0;
  metal::MetalBuffer rotationSigns;
  metal::MetalBuffer expertScales;
  uint32_t expertScaleIndex = 0;
  std::shared_ptr<ops::QuantizedSegment> nativeExpert;
  uint64_t streamedBytes = 0;
};

DoRABase segmentRows(const ops::QuantizedSegment &segment, uint32_t offset,
                     const PeftPair &pair) {
  if (!segment.plane0 || segment.inputSize != pair.input ||
      uint64_t{offset} + pair.output > segment.outputSize)
    throw std::invalid_argument("DoRA base projection shape or residency differs for " + pair.module);
  return DoRABase{&segment, offset};
}

DoRABase projectionRows(const ops::Projection &projection, uint32_t offset,
                        const PeftPair &pair) {
  if (projection.inputSize != pair.input ||
      uint64_t{offset} + pair.output > projection.outputSize)
    throw std::invalid_argument("DoRA base projection dimensions differ for " + pair.module);
  for (const auto &segment : projection.blocks().segments)
    if (offset >= segment.columnOffset &&
        uint64_t{offset} + pair.output <= uint64_t{segment.columnOffset} + segment.outputSize) {
      DoRABase result = segmentRows(segment, offset - segment.columnOffset, pair);
      if (projection.rotation && !segment.isFloat()) result.rotationSigns = projection.rotation.signs;
      return result;
    }
  throw std::invalid_argument("DoRA target crosses unsupported base segments: " + pair.module);
}

DoRABase doRaBase(const LoadedModel &base, const PeftPair &pair, bool inspectOnly = false,
                  bool nativeGdnOutput = false, metal::MetalBackend *backend = nullptr) {
  return std::visit([&](const auto &weights) -> DoRABase {
    using W = std::decay_t<decltype(weights)>;
    if constexpr (std::is_same_v<W, Inkling2LoopWeights>) {
      throw std::invalid_argument("DoRA base target is not mapped for Inkling 2: " + pair.module);
    } else {
    const auto projection = pair.key.projection;
    if (projection == PeftProjection::OutputHead)
      return projectionRows(weights.logitsProjection, 0, pair);
    if constexpr (std::is_same_v<W, Qwen4ExpWeights>) {
      // Final projections are global; looped layouts can have more
      // applications than physical weight layers.
      if (projection == PeftProjection::HyperFinalDown)
        return projectionRows(weights.finalHyper.down, 0, pair);
      if (projection == PeftProjection::HyperFinalUp)
        return projectionRows(weights.finalHyper.up, 0, pair);
    }
    if (pair.key.layer >= weights.layers.size())
      throw std::invalid_argument("DoRA target layer is outside the installed base: " + pair.module);
    const auto &layer = weights.layers[pair.key.layer];
    const auto &d = weights.layout;
    if (projection == PeftProjection::AttentionQ || projection == PeftProjection::AttentionK ||
        projection == PeftProjection::AttentionV || projection == PeftProjection::AttentionOutput) {
      const auto *attention = std::get_if<QwenAttentionWeights>(&layer.mixer);
      if (!attention) throw std::invalid_argument("DoRA attention target is on a GDN layer: " + pair.module);
      if (projection == PeftProjection::AttentionOutput)
        return projectionRows(attention->outputProjection, 0, pair);
      const uint32_t query = d.attentionWidth * (d.attentionGate ? 2 : 1);
      const uint32_t kv = d.attentionKvHeads * d.attentionHeadDimension;
      const uint32_t offset = projection == PeftProjection::AttentionQ ? 0 :
                              projection == PeftProjection::AttentionK ? query : query + kv;
      return projectionRows(attention->inputProjection, offset, pair);
    }
    if (projection == PeftProjection::GdnQkv || projection == PeftProjection::GdnZ ||
        projection == PeftProjection::GdnB || projection == PeftProjection::GdnA ||
        projection == PeftProjection::GdnOutput) {
      const auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer);
      if (!gdn) throw std::invalid_argument("DoRA GDN target is on an attention layer: " + pair.module);
      if (projection == PeftProjection::GdnOutput) {
        DoRABase result = projectionRows(gdn->outputProjection, 0, pair);
        if (gdn->outputHeadOrder == ops::GdnHeadOrder::Tiled && !nativeGdnOutput) {
          result.gdnHeadDimension = d.gdnHeadDimension;
          result.gdnKeyHeads = d.gdnKeyHeads;
          result.gdnValueHeads = d.gdnValueHeads;
        }
        return result;
      }
      const uint32_t offset = projection == PeftProjection::GdnQkv ? 0 :
                              projection == PeftProjection::GdnZ ? d.convolutionDimension :
                              d.convolutionDimension + d.gdnValueHeads * d.gdnHeadDimension +
                                  (projection == PeftProjection::GdnA ? d.gdnValueHeads : 0);
      return projectionRows(gdn->inputProjection, offset, pair);
    }
    if constexpr (std::is_same_v<W, Qwen3_8Weights> || std::is_same_v<W, FlintWeights>) {
      if (projection == PeftProjection::DenseGate || projection == PeftProjection::DenseUp ||
          projection == PeftProjection::DenseDown) {
        const auto dense = denseFfn(layer);
        if (!dense) throw std::invalid_argument("DoRA dense target is on a MoE layer: " + pair.module);
        const ops::Projection *selected = projection == PeftProjection::DenseGate ? dense->gate :
            projection == PeftProjection::DenseUp ? dense->up : dense->down;
        return projectionRows(*selected, 0, pair);
      }
    }
    const ops::BlockMoeWeights *moe = nullptr;
    if constexpr (std::is_same_v<W, Qwen3_6MoeWeights> || std::is_same_v<W, Qwen4ExpWeights>)
      moe = &layer.ffn;
    else if constexpr (std::is_same_v<W, FlintWeights>)
      moe = qwenMoeBlock(layer);
    if (moe) {
      const auto expertRows = [&](const ops::QuantizedSegment &segment, uint32_t z) -> DoRABase {
        const uint64_t experts = moe->expertScales.sizeBytes() / (3 * sizeof(float));
        if (!moe->expertScales || pair.key.expert >= experts || experts > UINT32_MAX / 3)
          throw std::invalid_argument("DoRA expert scales are unavailable: " + pair.module);
        const auto withScale = [&](DoRABase result) {
          result.expertScales = moe->expertScales;
          result.expertScaleIndex = z * static_cast<uint32_t>(experts) + pair.key.expert;
          return result;
        };
        if (segment.plane0)
          return withScale(segmentRows(segment, pair.key.expert * pair.output, pair));
        ExpertStore *store = base.expertStore();
        if (!store) throw std::invalid_argument("DoRA expert has no resident or streamed base rows: " + pair.module);
        if (inspectOnly) {
          DoRABase result;
          result.streamedBytes = store->doraNativeBytes(pair.key.layer, pair.key.expert, z);
          return withScale(std::move(result));
        }
        auto native = std::make_shared<ops::QuantizedSegment>(
            store->doraNativeRows(*backend, pair.key.layer, pair.key.expert, z));
        if (native->inputSize != pair.input || native->outputSize != pair.output)
          throw std::invalid_argument("DoRA streamed expert projection shape differs: " + pair.module);
        DoRABase result{native.get()};
        result.nativeExpert = std::move(native);
        return withScale(std::move(result));
      };
      switch (projection) {
        case PeftProjection::Router: return segmentRows(moe->router, 0, pair);
        case PeftProjection::SharedScalarGate: return segmentRows(moe->sharedScalarGate, 0, pair);
        case PeftProjection::SharedGate: return segmentRows(moe->gate.shared, 0, pair);
        case PeftProjection::SharedUp: return segmentRows(moe->up.shared, 0, pair);
        case PeftProjection::SharedDown: return segmentRows(moe->down.shared, 0, pair);
        case PeftProjection::ExpertGate: return expertRows(moe->gate.routed, 0);
        case PeftProjection::ExpertUp: return expertRows(moe->up.routed, 1);
        case PeftProjection::ExpertDown: return expertRows(moe->down.routed, 2);
        default: break;
      }
    }
    if constexpr (std::is_same_v<W, Qwen4ExpWeights>) {
      switch (projection) {
        case PeftProjection::HyperAttentionDown: return projectionRows(layer.mixerHyper.down, 0, pair);
        case PeftProjection::HyperAttentionUp: return projectionRows(layer.mixerHyper.up, 0, pair);
        case PeftProjection::HyperFfnDown: return projectionRows(layer.ffnHyper.down, 0, pair);
        case PeftProjection::HyperFfnUp: return projectionRows(layer.ffnHyper.up, 0, pair);
        case PeftProjection::QsaQuery:
        case PeftProjection::QsaKey:
          if (!layer.indexer) throw std::invalid_argument("DoRA QSA indexer is absent: " + pair.module);
          return projectionRows(projection == PeftProjection::QsaQuery ? layer.indexer->query : layer.indexer->key,
                                0, pair);
        case PeftProjection::PleKey:
        case PeftProjection::PleValue:
          if (!layer.ple) throw std::invalid_argument("DoRA PLE is absent: " + pair.module);
          return projectionRows(projection == PeftProjection::PleKey ? layer.ple->key : layer.ple->value,
                                0, pair);
        default: break;
      }
    }
    throw std::invalid_argument("DoRA base target is not mapped: " + pair.module);
    }
  }, base.target);
}

void readMagnitudeF32(const SourceTensor &source, std::span<float> values,
                      std::string_view description = "DoRA magnitude") {
  if (values.size() != source.shape[0])
    throw std::invalid_argument(std::string(description) + " destination size differs");
  std::vector<uint8_t> raw(adapterFactorBytes(source));
  readAdapterFactor(source, false, raw);
  const std::string type(adapterFactorType(source));
  for (uint64_t i = 0; i < source.shape[0]; ++i) {
    if (type == "F32") std::memcpy(&values[i], raw.data() + 4 * i, 4);
    else if (type == "BF16") {
      uint16_t bits;
      std::memcpy(&bits, raw.data() + 2 * i, 2);
      values[i] = std::bit_cast<float>(uint32_t{bits} << 16);
    } else {
      __fp16 half;
      std::memcpy(&half, raw.data() + 2 * i, 2);
      values[i] = float(half);
    }
    if (!std::isfinite(values[i]))
      throw std::invalid_argument(std::string(description) + " has a nonfinite value");
  }
}

void readVisionBf16(const SourceTensor &source, uint16_t *destination,
                    uint64_t rows, uint64_t columns,
                    uint64_t physicalRows, uint64_t physicalColumns) {
  if (physicalRows < rows || physicalColumns < columns)
    throw std::invalid_argument("saved vision tensor physical shape is too small");
  if (source.dtype == "BF16" && physicalRows == rows && physicalColumns == columns) {
    readAdapterFactor(source, false,
        {reinterpret_cast<uint8_t *>(destination), static_cast<size_t>(rows * columns * sizeof(uint16_t))});
    return;
  }
  std::fill_n(destination, physicalRows * physicalColumns, uint16_t{0});
  const uint64_t elementBytes = source.dtype == "F32" ? 4 : 2;
  std::vector<uint8_t> raw(columns * elementBytes);
  for (uint64_t row = 0; row < rows; ++row) {
    source.read(row * raw.size(), raw);
    uint16_t *out = destination + row * physicalColumns;
    if (source.dtype == "BF16") {
      for (uint64_t column = 0; column < columns; ++column) {
        uint16_t value;
        std::memcpy(&value, raw.data() + column * 2, 2);
        if ((value & 0x7f80u) == 0x7f80u)
          throw std::invalid_argument("saved vision tensor has a nonfinite value");
        out[column] = value;
      }
      continue;
    }
    for (uint64_t column = 0; column < columns; ++column) {
      float value;
      if (source.dtype == "F32")
        std::memcpy(&value, raw.data() + column * 4, 4);
      else {
        __fp16 half;
        std::memcpy(&half, raw.data() + column * 2, 2);
        value = float(half);
      }
      const auto exact = exactBfloat16(value);
      if (!exact) throw std::invalid_argument("saved vision tensor is not BF16-exact");
      out[column] = *exact;
    }
  }
}
}

uint64_t estimatedAdapterPreparationPeakBytes(const PeftAdapter &adapter, const LoadedModel &base) {
  const auto add = AdapterPreparationBudget::checkedAdd;
  const auto reserve = [&](uint64_t bytes) {
    return add(bytes, 64 * 1024 - 1) & ~uint64_t{64 * 1024 - 1};
  };
  AdapterPreparationBudget budget;
  uint32_t layer = std::numeric_limits<uint32_t>::max();
  for (const PeftPair &pair : adapter.pairs()) {
    if (pair.key.layer != layer) {
      budget.nextLayer();
      layer = pair.key.layer;
    }
    // Transposed and Q8_0 factors use a whole-source staging vector in
    // readAdapterFactor; only one factor is read at a time.
    const auto factorScratch = [](const SourceTensor *tensor, bool transpose) {
      return tensor && (transpose || tensor->dtype == "Q8_0") ? tensor->bytes : uint64_t{0};
    };
    for (const uint64_t scratch : {factorScratch(pair.a, pair.transposeA),
                                   factorScratch(pair.b, pair.transposeB),
                                   factorScratch(pair.loraBias, false),
                                   factorScratch(pair.baseBias, false)})
      budget.add(0, scratch, false);
    if (pair.packedLayout == PackedExpertLayout::FlatPeft)
      budget.add(0, std::min<uint64_t>(64 * 1024, adapterFactorBytes(*pair.b)), false);
    if (!pair.magnitude) continue;
    // Magnitude conversion holds its decoded buffer while Q8_0 decoding may
    // also hold the encoded source.
    budget.add(0, add(adapterFactorBytes(*pair.magnitude),
                      factorScratch(pair.magnitude, false)), false);
    if (pair.embeddingDoraPerToken || pair.key.projection == PeftProjection::TokenEmbedding) continue;
    const DoRABase rows = doRaBase(base, pair, true);
    uint64_t host = 0, gpu = 0;
    if (rows.rotationSigns) {
      const uint64_t rotated = uint64_t{pair.rank} * pair.input * sizeof(float);
      gpu = add(gpu, reserve(rotated));
      host = rotated;
      if (pair.loraBias) {
        const uint64_t basis = uint64_t{pair.input} * sizeof(float);
        gpu = add(gpu, reserve(basis));
        host = add(host, add(basis, basis)); // input ones and rotated basis
      }
    }
    if (rows.streamedBytes) gpu = add(gpu, reserve(rows.streamedBytes));
    // Streamed rows are submitted and the graph discarded immediately.
    budget.add(gpu, host, rows.streamedBytes != 0);
  }
  const auto sourceScratch = [](const SourceTensor *source) -> uint64_t {
    return source && (source->dtype == "F16" || source->dtype == "Q8_0") ? source->bytes : 0;
  };
  const auto magnitudeScratch = [&](const SourceTensor *source, bool decoded) {
    uint64_t bytes = adapterFactorBytes(*source);
    if (source->dtype == "Q8_0") bytes = add(bytes, source->bytes);
    if (decoded) {
      if (source->shape[0] > std::numeric_limits<uint64_t>::max() / sizeof(float))
        throw std::invalid_argument("adapter preparation size overflow");
      bytes = add(bytes, source->shape[0] * sizeof(float));
    }
    budget.add(0, bytes, false);
  };
  for (const auto *source : {adapter.embeddingOverride(), adapter.headOverride(),
                             adapter.trainableTokenRows(), adapter.trainableHeadRows()})
    if (source && source->dtype == "Q8_0") budget.add(0, source->bytes, false);
  const auto projections = [&](const auto &items) {
    for (const auto &[key, source] : items) {
      (void)key;
      budget.add(0, sourceScratch(source), false);
    }
  };
  projections(adapter.routerOverrides());
  projections(adapter.indexerOverrides());
  projections(adapter.denseOverrides());
  for (const auto &[key, source] : adapter.expertOverrides()) {
    (void)key;
    if (source->dtype == "Q8_0") budget.add(0, source->bytes, false);
  }
  projections(adapter.outputOverrides());
  projections(adapter.attentionInputOverrides());
  projections(adapter.gdnInputOverrides());
  projections(adapter.flashOverrides());
  const auto rowScratch = [](const SourceTensor &source) {
    if (source.shape.size() < 2 || source.shape[1] > std::numeric_limits<uint64_t>::max() / 4)
      throw std::invalid_argument("adapter preparation row size overflow");
    return source.shape[1] * 4; // F16 rows may first be widened to F32
  };
  if (adapter.sourceFormat() == AdapterSourceFormat::PeftSafetensors) {
    for (const auto &[key, source] : adapter.gdnInputOverrides()) {
      (void)key;
      // GDN head reordering uses one row plus a byte per output row.
      budget.add(0, add(rowScratch(*source), source->shape[0]), false);
    }
    for (const auto &[key, source] : adapter.outputOverrides())
      if (key.projection == PeftProjection::GdnOutput)
        budget.add(0, rowScratch(*source), false);
  }
  for (const auto &[key, source] : adapter.normOverrides()) {
    (void)key;
    magnitudeScratch(source, false);
  }
  for (const auto &[key, source] : adapter.vectorOverrides()) {
    (void)key;
    magnitudeScratch(source, true);
  }
  for (const auto &[key, source] : adapter.visionOverrides()) {
    (void)key;
    // Vision conversion stages at most one source row.
    budget.add(0, source->bytes, false);
  }
  budget.add(0, std::max(adapter.trainableTokenIndices().size(),
                         adapter.trainableHeadIndices().size()) * uint64_t{sizeof(std::pair<uint32_t, uint32_t>)}, false);
  // Layer-local expert index vectors coexist with one source staging buffer.
  const uint64_t slots = uint64_t{adapter.expertCount()} + adapter.sharedSlices();
  const uint64_t entries = 3 * slots * std::max(sizeof(LoRAExpertEntry), sizeof(MoeFullExpertEntry));
  return add(budget.peak(adapter.estimatedResidentBytes()), entries);
}

AdapterExecutionView::AdapterExecutionView(metal::MetalBackend &backend,
                                           std::shared_ptr<const PeftAdapter> adapter,
                                           const LoadedModel *base)
    : adapter_(std::move(adapter)) {
  if (!adapter_) throw std::invalid_argument("LoRA execution view needs an adapter");
  if (const uint64_t bytes = adapter_->fullExpertWorkspaceBytes()) {
    fullExpertWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "saved expert gate/up workspace");
    residentBytes_ += fullExpertWorkspace_.allocatedBytes();
  }
  visionLayerBase_ = adapter_->targetDimensions().layers + 1;
  adapter_->checkUnchanged();
  const auto &pairs = adapter_->pairs();
  uint32_t maxRank = 0;
  for (const PeftPair &pair : pairs) {
    if (adapterPairNeedsScratch(pair)) maxRank = std::max(maxRank, pair.rank);
    hasDenseLayers_ = hasDenseLayers_ || pair.key.projection == PeftProjection::DenseGate ||
                      pair.key.projection == PeftProjection::DenseUp ||
                      pair.key.projection == PeftProjection::DenseDown;
    hasVisionLayers_ = hasVisionLayers_ || isVisionProjection(pair.key.projection);
  }
  if (maxRank) {
    scratch_ = backend.allocateBuffer(uint64_t{adapter_->scratchRows()} * maxRank * sizeof(float) *
                                          adapterScratchPlanes(pairs),
                                      metal::BufferStorage::Private, "LoRA rank scratch");
    residentBytes_ += scratch_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->prefillNormOutputBytes()) {
    prefillNormOutput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA prefill norm staging");
    residentBytes_ += prefillNormOutput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeEmbeddingOutputBytes()) {
    decodeEmbeddingOutput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA embedding output staging");
    residentBytes_ += decodeEmbeddingOutput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeEmbeddingTokenBytes()) {
    decodeEmbeddingTokens_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA embedding token staging");
    residentBytes_ += decodeEmbeddingTokens_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeResidualBytes()) {
    decodeResidual_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA residual staging");
    residentBytes_ += decodeResidual_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFinalHiddenBytes()) {
    decodeFinalHidden_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA final norm output staging");
    residentBytes_ += decodeFinalHidden_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeIndexerKeyBytes()) {
    decodeIndexerKey_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA indexer key staging");
    residentBytes_ += decodeIndexerKey_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeIndexerInputBytes()) {
    decodeIndexerInput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA indexer input staging");
    residentBytes_ += decodeIndexerInput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFlashOutputBytes()) {
    decodeFlashOutput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA Flash output staging");
    residentBytes_ += decodeFlashOutput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFlashInputBytes()) {
    decodeFlashInput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA Flash input staging");
    residentBytes_ += decodeFlashInput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFullHeadInputBytes()) {
    decodeFullHeadInput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA head input staging");
    residentBytes_ += decodeFullHeadInput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeNormWorkspaceBytes()) {
    decodeNormWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA post-attention norm staging");
    residentBytes_ += decodeNormWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeInputWorkspaceBytes()) {
    decodeInputWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA input projection staging");
    residentBytes_ += decodeInputWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeOutputWorkspaceBytes()) {
    decodeOutputWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA output projection staging");
    residentBytes_ += decodeOutputWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeIndexerWorkspaceBytes()) {
    decodeIndexerWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "saved indexer decode staging");
    residentBytes_ += decodeIndexerWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeProjectionWorkspaceBytes()) {
    decodeProjectionWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "saved decode projection staging");
    residentBytes_ += decodeProjectionWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFloatWorkspaceBytes()) {
    decodeFloatWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA float decode staging");
    residentBytes_ += decodeFloatWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeLogitsBytes()) {
    decodeLogits_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA decode logits");
    decodeBaseLogits_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA base decode logits");
    residentBytes_ += decodeLogits_.allocatedBytes() + decodeBaseLogits_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeDenseWorkspaceBytes()) {
    decodeDenseWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "dense LoRA decode staging");
    residentBytes_ += decodeDenseWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeWorkspaceBytes()) {
    decodeWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA decode staging");
    residentBytes_ += decodeWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->densePrefillWorkspaceBytes()) {
    densePrefillWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "dense LoRA prefill workspace");
    residentBytes_ += densePrefillWorkspace_.allocatedBytes();
  }
  for (size_t begin = 0; begin < pairs.size();) {
    const uint32_t layer = pairs[begin].key.layer;
    size_t end = begin;
    uint64_t bytes = 0;
    while (end < pairs.size() && pairs[end].key.layer == layer) {
      bytes = align256(bytes) + (pairs[end].a ? align256(adapterFactorBytes(*pairs[end].a)) : 0) +
              (pairs[end].b ? align256(adapterFactorBytes(*pairs[end].b)) : 0) +
              (pairs[end].loraBias ? align256(adapterFactorBytes(*pairs[end].loraBias)) : 0) +
              (pairs[end].baseBias ? align256(adapterFactorBytes(*pairs[end].baseBias)) : 0) +
              (pairs[end].magnitude ? align256(uint64_t{pairs[end].embeddingDoraPerToken ?
                  pairs[end].input : pairs[end].output} * sizeof(float)) : 0);
      ++end;
    }
    metal::MetalBuffer buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "LoRA layer");
    if (!buffer.contents()) throw std::runtime_error("LoRA layer needs shared memory");
    residentBytes_ += buffer.allocatedBytes();
    const uint32_t slots = adapter_->expertCount() + adapter_->sharedSlices();
    std::vector<LoRAExpertEntry> expertEntries(3 * slots);
    uint32_t expertRank = 0;
    uint8_t projectionMask = 0;
    uint8_t factorMask = 0;
    uint64_t offset = 0;
    metal::CommandGraph doraGraph;
    std::vector<metal::MetalBuffer> doraFactors;
    for (size_t index = begin; index < end; ++index) {
      const PeftPair &pair = pairs[index];
      offset = align256(offset);
      const uint64_t aOffset = offset;
      metal::MetalBuffer a;
      if (pair.a) {
        a = backend.view(buffer, offset, adapterFactorBytes(*pair.a));
        readAdapterFactor(*pair.a, pair.transposeA,
                          {static_cast<uint8_t *>(a.contents()), static_cast<size_t>(adapterFactorBytes(*pair.a))});
        offset += align256(adapterFactorBytes(*pair.a));
      }
      const uint64_t bOffset = offset;
      metal::MetalBuffer b;
      if (pair.b) {
        b = backend.view(buffer, offset, adapterFactorBytes(*pair.b));
        const size_t factorBytes = static_cast<size_t>(adapterFactorBytes(*pair.b));
        auto *destination = static_cast<uint8_t *>(b.contents());
        if (pair.packedLayout == PackedExpertLayout::FlatPeft) {
          readFlatPeftExpertB(*pair.b, pair.output, pair.rank, pair.packedExperts,
                              {destination, factorBytes});
        } else {
          readAdapterFactor(*pair.b, pair.transposeB, {destination, factorBytes});
        }
        offset += align256(adapterFactorBytes(*pair.b));
      }
      uint64_t biasOffset = 0;
      metal::MetalBuffer bias;
      if (pair.loraBias) {
        biasOffset = offset;
        bias = backend.view(buffer, offset, adapterFactorBytes(*pair.loraBias));
        readAdapterFactor(*pair.loraBias, false,
                          {static_cast<uint8_t *>(bias.contents()),
                           static_cast<size_t>(adapterFactorBytes(*pair.loraBias))});
        offset += align256(adapterFactorBytes(*pair.loraBias));
      }
      uint64_t baseBiasOffset = 0;
      metal::MetalBuffer baseBias;
      if (pair.baseBias) {
        baseBiasOffset = offset;
        baseBias = backend.view(buffer, offset, adapterFactorBytes(*pair.baseBias));
        readAdapterFactor(*pair.baseBias, false,
                          {static_cast<uint8_t *>(baseBias.contents()),
                           static_cast<size_t>(adapterFactorBytes(*pair.baseBias))});
        offset += align256(adapterFactorBytes(*pair.baseBias));
      }
      if (adapter_->sourceFormat() == AdapterSourceFormat::Gguf &&
          (pair.key.projection == PeftProjection::GdnQkv || pair.key.projection == PeftProjection::GdnZ ||
           pair.key.projection == PeftProjection::GdnB || pair.key.projection == PeftProjection::GdnA)) {
        const auto &d = adapter_->targetDimensions();
        if (!d.gdnKeyHeads || !d.gdnValueHeads || d.gdnValueHeads % d.gdnKeyHeads ||
            !d.gdnHeadDimension)
          throw std::invalid_argument("GGUF GDN LoRA input has invalid head geometry");
        const uint32_t headRows = pair.key.projection == PeftProjection::GdnB ||
            pair.key.projection == PeftProjection::GdnA ? 1 : d.gdnHeadDimension;
        const uint64_t valueRows = uint64_t{d.gdnValueHeads} * headRows;
        if (valueRows > pair.output ||
            (pair.key.projection == PeftProjection::GdnQkv && pair.output != d.convolutionDimension) ||
            (pair.key.projection != PeftProjection::GdnQkv && valueRows != pair.output))
          throw std::invalid_argument("GGUF GDN LoRA input row order differs from installed geometry");
        const uint32_t from = pair.output - static_cast<uint32_t>(valueRows);
        groupGdnRows(b, pair.output, from, headRows, d.gdnKeyHeads, d.gdnValueHeads);
        groupGdnRows(bias, pair.output, from, headRows, d.gdnKeyHeads, d.gdnValueHeads);
        groupGdnRows(baseBias, pair.output, from, headRows, d.gdnKeyHeads, d.gdnValueHeads);
      }
      uint64_t doraFactorOffset = 0;
      metal::MetalBuffer doraFactor;
      if (pair.magnitude) {
        if (!pair.embeddingDoraPerToken && !base)
          throw std::invalid_argument("DoRA preparation needs the installed base model");
        doraFactorOffset = offset;
        doraFactor = backend.view(buffer, offset,
                                  uint64_t{pair.embeddingDoraPerToken ? pair.input : pair.output} * sizeof(float));
        readMagnitudeF32(*pair.magnitude,
            {static_cast<float *>(doraFactor.contents()), doraFactor.sizeBytes() / sizeof(float)});
        offset += align256(doraFactor.sizeBytes());
        if (!pair.embeddingDoraPerToken) {
          if (pair.key.projection == PeftProjection::TokenEmbedding) {
            const ops::EmbeddingWeights &table = std::visit([](const auto &weights)
                -> const ops::EmbeddingWeights & { return weights.tokenEmbedding; }, base->target);
            if (table.rotation || !table.rows().rows ||
                table.outputSize != pair.input || table.inputSize != pair.output)
              throw std::invalid_argument("DoRA embedding needs matching resident unrotated base rows");
            const LoRADoraEmbeddingNormParams params{
                pair.input, pair.output, pair.rank,
                dtype(std::string(adapterFactorType(*pair.a))),
                dtype(std::string(adapterFactorType(*pair.b))),
                pair.scale, table.rows().formatId};
            doraGraph.add("lora_dora_embedding_column_norm",
                          {table.rows().rows, a, b, doraFactor}, params,
                          {pair.output, 1, 1}, {128, 1, 1});
            doraFactors.push_back(doraFactor);
          } else {
            const DoRABase baseRows = doRaBase(*base, pair, false,
                adapter_->sourceFormat() == AdapterSourceFormat::Gguf, &backend);
            const auto &segment = *baseRows.segment;
            metal::MetalBuffer normA = a;
            metal::MetalBuffer biasBasis;
            uint32_t normAType = dtype(std::string(adapterFactorType(*pair.a)));
            uint32_t normABlocks = pair.blockDiagonalA;
            if (baseRows.rotationSigns) {
              if (pair.qaloraGroupSize)
                throw std::invalid_argument("rotated DoRA needs an unpooled A factor: " + pair.module);
              const auto *signs = static_cast<const int8_t *>(baseRows.rotationSigns.contents());
              if (!signs || baseRows.rotationSigns.sizeBytes() < pair.input)
                throw std::invalid_argument("rotated DoRA base signs are unavailable: " + pair.module);
              const std::vector<float> rotated = ops::rotateDoraA(
                  {static_cast<const uint8_t *>(a.contents()), static_cast<size_t>(a.sizeBytes())},
                  normAType, pair.rank, pair.input, {signs, pair.input}, pair.blockDiagonalA);
              normA = backend.allocateBuffer(rotated.size() * sizeof(float), metal::BufferStorage::Shared,
                                             "DoRA rotated A preparation");
              if (!normA.contents()) throw std::runtime_error("rotated DoRA A needs shared memory");
              std::memcpy(normA.contents(), rotated.data(), rotated.size() * sizeof(float));
              normAType = 0;
              normABlocks = 1;
              if (pair.loraBias) {
                std::vector<float> ones(pair.input, 1.0F);
                const std::vector<float> basis = ops::rotateDoraA(
                    {reinterpret_cast<const uint8_t *>(ones.data()), ones.size() * sizeof(float)},
                    0, 1, pair.input, {signs, pair.input});
                biasBasis = backend.allocateBuffer(basis.size() * sizeof(float),
                                                   metal::BufferStorage::Shared,
                                                   "DoRA rotated bias basis");
                if (!biasBasis.contents())
                  throw std::runtime_error("rotated DoRA bias basis needs shared memory");
                std::memcpy(biasBasis.contents(), basis.data(), basis.size() * sizeof(float));
              }
            }
            const uint32_t layout = !segment.isFloat() ? 2 :
                segment.formatId == ops::QuantizedSegment::kFloat32 ? 0 :
                segment.formatId == GGUF_FMT_BF16 ? 1 : 3;
            const LoRADoraNormParams params{pair.output, pair.input, pair.rank,
                                           normAType,
                                           dtype(std::string(adapterFactorType(*pair.b))),
                                           pair.scale, normABlocks, pair.blockDiagonalB,
                                           layout, segment.formatId, baseRows.rowOffset,
                                           baseRows.gdnHeadDimension, baseRows.gdnKeyHeads,
                                           baseRows.gdnValueHeads,
                                           pair.loraBias ? dtype(std::string(adapterFactorType(*pair.loraBias))) : 0,
                                           uint32_t{static_cast<bool>(pair.loraBias)},
                                           uint32_t{static_cast<bool>(biasBasis)},
                                           uint32_t{static_cast<bool>(baseRows.expertScales)},
                                           baseRows.expertScaleIndex};
            doraGraph.add("lora_dora_norm",
                          {segment.plane0, segment.plane1Slot() ? segment.plane1Slot() : segment.plane0,
                           segment.meta ? segment.meta : segment.plane0, normA, b,
                           bias ? bias : b, doraFactor,
                           baseRows.expertScales ? baseRows.expertScales : (biasBasis ? biasBasis : b)},
                          params, {pair.output, 1, 1}, {128, 1, 1});
            doraFactors.push_back(doraFactor);
            if (baseRows.nativeExpert) {
              // Streamed source rows have a bounded temporary allocation. Finish
              // its norm before reading the next expert, leaving inference slots
              // and their recycling untouched.
              static_cast<void>(backend.submitCommandAsync(doraGraph.dispatches()).wait());
              doraGraph = metal::CommandGraph{};
            }
          }
        }
      }
      const uint32_t aType = pair.a ? dtype(std::string(adapterFactorType(*pair.a))) : 0;
      const uint32_t bType = pair.b ? dtype(std::string(adapterFactorType(*pair.b))) : 0;
      const uint32_t aBytes = aType == 0 ? 4 : 2, bBytes = bType == 0 ? 4 : 2;
      const uint32_t biasType = pair.loraBias ? dtype(std::string(adapterFactorType(*pair.loraBias))) : 0;
      const uint32_t biasBytes = biasType == 0 ? 4 : 2;
      const uint32_t baseBiasType = pair.baseBias ? dtype(std::string(adapterFactorType(*pair.baseBias))) : 0;
      const uint32_t baseBiasBytes = baseBiasType == 0 ? 4 : 2;
      const auto entry = [&](uint32_t projection, uint32_t expert, uint64_t aAt, uint64_t bAt,
                             uint32_t inputSize, uint32_t outputSize, uint32_t aStride,
                             uint32_t aColumn, uint32_t bStride,
                             uint32_t packedBiasColumn = 0) {
        if (expert >= slots) throw std::invalid_argument("LoRA expert table index is out of range");
        const bool shared = sharedProjection(pair.key.projection);
        const uint32_t slice = shared ? expert - adapter_->expertCount() : 0;
        const bool hasBias = pair.loraBias &&
            !(pair.key.projection == PeftProjection::SharedDown && slice != 0);
        const uint64_t packedBiasElement = pair.packedLayout == PackedExpertLayout::None ? 0 :
            uint64_t{expert} * pair.output + packedBiasColumn;
        expertEntries[projection * slots + expert] =
            {aAt, bAt, pair.rank, inputSize, outputSize, aStride, aColumn, bStride,
             aType, bType, pair.scale, pair.blockDiagonalA, pair.blockDiagonalB,
             biasOffset + uint64_t{slice} * (pair.key.projection == PeftProjection::SharedDown ? 0 : outputSize) * biasBytes,
             biasType, uint32_t{hasBias},
             baseBiasOffset + (packedBiasElement + uint64_t{slice} *
                 (pair.key.projection == PeftProjection::SharedDown ? 0 : outputSize)) * baseBiasBytes,
             baseBiasType, uint32_t{pair.baseBias &&
                 !(pair.key.projection == PeftProjection::SharedDown && slice != 0)},
             doraFactorOffset + uint64_t{slice} *
                 (pair.key.projection == PeftProjection::SharedDown ? 0 : outputSize) * sizeof(float),
             uint32_t{static_cast<bool>(doraFactor)}, pair.qaloraGroupSize};
        projectionMask |= uint8_t{1} << projection;
        if (pair.rank) factorMask |= uint8_t{1} << projection;
        expertRank = std::max(expertRank, pair.rank);
      };
      if (pair.packedLayout != PackedExpertLayout::None) {
        if (pair.packedExperts != adapter_->expertCount())
          throw std::invalid_argument("packed LoRA expert count mismatch");
        const uint32_t bStride = pair.rank;
        for (uint32_t expert = 0; expert < pair.packedExperts; ++expert) {
          const uint64_t aAt = aOffset + uint64_t{expert} * pair.rank * pair.input * aBytes;
          const uint64_t bAt = bOffset + uint64_t{expert} * pair.output * pair.rank * bBytes;
          if (pair.key.projection == PeftProjection::ExpertGateUp) {
            const uint32_t width = pair.output / 2;
            entry(0, expert, aAt, bAt, pair.input, width, pair.input, 0, bStride);
            entry(1, expert, aAt, bAt + uint64_t{width} * bStride * bBytes,
                  pair.input, width, pair.input, 0, bStride, width);
          } else {
            const int projection = expertProjection(pair.key.projection);
            if (projection < 0) throw std::invalid_argument("unmapped packed LoRA projection");
            entry(static_cast<uint32_t>(projection), expert, aAt, bAt,
                  pair.input, pair.output, pair.input, 0, bStride);
          }
        }
      } else if (sharedProjection(pair.key.projection)) {
        const uint32_t slices = adapter_->sharedSlices();
        if (!slices) throw std::invalid_argument("shared LoRA has no shared expert slices");
        const uint32_t width = pair.key.projection == PeftProjection::SharedDown ?
            pair.input / slices : pair.output / slices;
        if ((pair.key.projection == PeftProjection::SharedDown ?
                        pair.input : pair.output) % slices)
          throw std::invalid_argument("shared LoRA slice shape mismatch");
        if (pair.qaloraGroupSize && pair.key.projection == PeftProjection::SharedDown &&
            width % pair.qaloraGroupSize)
          throw std::invalid_argument("QALoRA shared-down slice does not divide its pooled input");
        const uint32_t projection = static_cast<uint32_t>(expertProjection(pair.key.projection));
        for (uint32_t slice = 0; slice < slices; ++slice) {
          const bool down = pair.key.projection == PeftProjection::SharedDown;
          entry(projection, adapter_->expertCount() + slice, aOffset,
                bOffset + (down ? 0 : uint64_t{slice} * width * (pair.rank / pair.blockDiagonalB) * bBytes),
                down ? width : pair.input, down ? pair.output : width,
                (pair.qaloraGroupSize ? pair.input / pair.qaloraGroupSize : pair.input) / pair.blockDiagonalA,
                down ? slice * width / std::max(pair.qaloraGroupSize, 1u) : 0,
                pair.rank / pair.blockDiagonalB);
        }
      } else if (const int projection = expertProjection(pair.key.projection); projection >= 0) {
        entry(static_cast<uint32_t>(projection), pair.key.expert, aOffset, bOffset,
              pair.input, pair.output,
              (pair.qaloraGroupSize ? pair.input / pair.qaloraGroupSize : pair.input) /
                  pair.blockDiagonalA, 0,
              pair.rank / pair.blockDiagonalB);
      } else {
        matrices_.emplace(pair.key,
                          ops::LoRAMatrices{a, b, pair.input, pair.output, pair.rank,
                                            aType, bType, pair.scale,
                                            pair.blockDiagonalA, pair.blockDiagonalB,
                                            biasType, bias, baseBiasType, baseBias, doraFactor,
                                            pair.embeddingDoraPerToken, pair.qaloraGroupSize});
      }
    }
    if (!doraGraph.empty())
      static_cast<void>(backend.submitCommandAsync(doraGraph.dispatches()).wait());
    for (const auto &factor : doraFactors) {
      const auto *values = static_cast<const float *>(factor.contents());
      for (uint64_t i = 0; i < factor.sizeBytes() / sizeof(float); ++i)
        if (!std::isfinite(values[i]))
          throw std::invalid_argument("DoRA base-plus-delta norm is zero or nonfinite");
    }
    if (projectionMask) {
      const uint64_t tableBytes = expertEntries.size() * sizeof(LoRAExpertEntry);
      metal::MetalBuffer table = backend.allocateBuffer(tableBytes, metal::BufferStorage::Shared,
                                                         "LoRA expert index");
      if (!table.contents()) throw std::runtime_error("LoRA expert index needs shared memory");
      std::memcpy(table.contents(), expertEntries.data(), tableBytes);
      residentBytes_ += table.allocatedBytes();
      experts_.emplace(layer, ExpertLoRALayer{buffer, std::move(table), expertRank,
                                              projectionMask, factorMask});
    }
    layers_.push_back(std::move(buffer));
    begin = end;
  }
  if (const SourceTensor *full = adapter_->embeddingOverride()) {
    const uint32_t packedFormat = adapter_->embeddingPackedFormat();
    const bool packed = packedFormat != GGUF_FMT_COUNT;
    const uint64_t bytes = packed ? nativeAdapterBytes(*full, packedFormat) : adapterFactorBytes(*full);
    metal::MetalBuffer weight = backend.allocateBuffer(bytes,
        metal::BufferStorage::Shared, "adapter full embedding");
    if (!weight.contents()) throw std::runtime_error("adapter full embedding needs shared memory");
    if (packed) readNativeAdapterRows(*full, packedFormat, weight.contents(), bytes);
    else readAdapterFactor(*full, false,
        {static_cast<uint8_t *>(weight.contents()), static_cast<size_t>(bytes)});
    residentBytes_ += weight.allocatedBytes();
    embeddingOverride_ = FullEmbeddingOverride{std::move(weight),
        static_cast<uint32_t>(full->shape[0]), static_cast<uint32_t>(full->shape[1]),
        packed ? 0u : dtype(std::string(adapterFactorType(*full))),
        packedFormat};
  }
  if (const SourceTensor *full = adapter_->headOverride()) {
    const uint32_t packedFormat = adapter_->headPackedFormat();
    const bool packed = packedFormat != GGUF_FMT_COUNT;
    const uint64_t bytes = packed ? nativeAdapterBytes(*full, packedFormat) : adapterFactorBytes(*full);
    metal::MetalBuffer weight = backend.allocateBuffer(bytes,
        metal::BufferStorage::Shared, "adapter full output head");
    if (!weight.contents()) throw std::runtime_error("adapter full output head needs shared memory");
    if (packed) readNativeAdapterRows(*full, packedFormat, weight.contents(), bytes);
    else readAdapterFactor(*full, false,
        {static_cast<uint8_t *>(weight.contents()), static_cast<size_t>(bytes)});
    residentBytes_ += weight.allocatedBytes();
    headOverride_ = FullEmbeddingOverride{std::move(weight),
        static_cast<uint32_t>(full->shape[0]), static_cast<uint32_t>(full->shape[1]),
        packed ? 0u : dtype(std::string(adapterFactorType(*full))),
        packedFormat};
  }
  const auto prepareFloatRows = [&](const SourceTensor *source,
                                    std::string_view label) -> ops::QuantizedSegment {
    const uint32_t outputs = static_cast<uint32_t>(source->shape[0]);
    const uint32_t inputs = static_cast<uint32_t>(source->shape[1]);
    const bool widenHalf = source->dtype == "F16";
    const uint64_t bytes = widenHalf ? uint64_t{outputs} * inputs * sizeof(float) :
        adapterFactorBytes(*source);
    metal::MetalBuffer weight = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    if (!weight.contents()) throw std::runtime_error(std::string(label) + " needs shared memory");
    if (widenHalf) {
      std::vector<uint16_t> saved(uint64_t{outputs} * inputs);
      readAdapterFactor(*source, false,
          {reinterpret_cast<uint8_t *>(saved.data()), saved.size() * sizeof(uint16_t)});
      float *out = static_cast<float *>(weight.contents());
      for (size_t i = 0; i < saved.size(); ++i) {
        __fp16 half;
        std::memcpy(&half, &saved[i], sizeof(half));
        out[i] = float(half);
      }
    } else {
      readAdapterFactor(*source, false,
          {static_cast<uint8_t *>(weight.contents()), static_cast<size_t>(bytes)});
    }
    residentBytes_ += weight.allocatedBytes();
    return ops::QuantizedSegment::rows(
        source->dtype == "BF16" ? GGUF_FMT_BF16 : ops::QuantizedSegment::kFloat32,
        outputs, inputs, std::move(weight));
  };
  for (const auto &[layer, source] : adapter_->routerOverrides()) {
    routerOverrides_.emplace(layer, prepareFloatRows(source, "adapter full MoE router"));
  }
  for (const auto &[key, source] : adapter_->indexerOverrides()) {
    indexerOverrides_.emplace(key, prepareFloatRows(source, "adapter full QSA indexer"));
  }
  const auto prepareFullProjection = [&](const SourceTensor *source, uint32_t packedFormat,
                                         std::string_view label,
                                         uint32_t physicalOutputs = 0) -> ops::Projection {
    const uint32_t logicalOutputs = static_cast<uint32_t>(source->shape[0]);
    const uint32_t inputs = static_cast<uint32_t>(source->shape[1]);
    if (!physicalOutputs) physicalOutputs = logicalOutputs;
    if (physicalOutputs < logicalOutputs)
      throw std::invalid_argument("adapter full projection physical rows are too short");
    ops::QuantizedSegment rows;
    if (packedFormat != GGUF_FMT_COUNT) {
      const uint64_t rowBytes = ops::QuantizedSegment::rowBytes(packedFormat, inputs);
      metal::MetalBuffer weight = backend.allocateBuffer(uint64_t{physicalOutputs} * rowBytes,
                                                          metal::BufferStorage::Shared, label);
      if (!weight.contents()) throw std::runtime_error(std::string(label) + " needs shared memory");
      std::memset(weight.contents(), 0, weight.sizeBytes());
      readNativeAdapterRows(*source, packedFormat, weight.contents(), nativeAdapterBytes(*source, packedFormat));
      residentBytes_ += weight.allocatedBytes();
      rows = ops::QuantizedSegment::rows(packedFormat,
          physicalOutputs, inputs, std::move(weight));
    } else if (physicalOutputs != logicalOutputs) {
      const bool widenHalf = source->dtype == "F16";
      const bool bfloat = source->dtype == "BF16";
      const uint32_t element = bfloat ? 2 : 4;
      metal::MetalBuffer weight = backend.allocateBuffer(uint64_t{physicalOutputs} * inputs * element,
                                                          metal::BufferStorage::Shared, label);
      if (!weight.contents()) throw std::runtime_error(std::string(label) + " needs shared memory");
      std::memset(weight.contents(), 0, weight.sizeBytes());
      if (widenHalf) {
        std::vector<uint16_t> saved(uint64_t{logicalOutputs} * inputs);
        readAdapterFactor(*source, false,
            {reinterpret_cast<uint8_t *>(saved.data()), saved.size() * sizeof(uint16_t)});
        float *destination = static_cast<float *>(weight.contents());
        for (size_t i = 0; i < saved.size(); ++i) {
          __fp16 half;
          std::memcpy(&half, &saved[i], 2);
          destination[i] = float(half);
        }
      } else {
        readAdapterFactor(*source, false,
            {static_cast<uint8_t *>(weight.contents()), static_cast<size_t>(source->bytes)});
      }
      residentBytes_ += weight.allocatedBytes();
      rows = ops::QuantizedSegment::rows(bfloat ? GGUF_FMT_BF16 : ops::QuantizedSegment::kFloat32,
                                         physicalOutputs, inputs, std::move(weight));
    } else {
      rows = prepareFloatRows(source, label);
    }
    ops::BlockWeights blocks;
    blocks.segments.push_back(std::move(rows));
    return ops::Projection(physicalOutputs, inputs, std::move(blocks));
  };
  const auto installedProjection = [&](PeftKey key) -> const ops::Projection * {
    if (!base) return nullptr;
    return std::visit([&](const auto &weights) -> const ops::Projection * {
      using W = std::decay_t<decltype(weights)>;
      if constexpr (std::is_same_v<W, Inkling2LoopWeights>) {
        return nullptr;
      } else {
      if constexpr (std::is_same_v<std::decay_t<decltype(weights)>, Qwen4ExpWeights>) {
        if (key.projection == PeftProjection::HyperFinalDown)
          return &weights.finalHyper.down;
        if (key.projection == PeftProjection::HyperFinalUp)
          return &weights.finalHyper.up;
        if (key.layer < weights.layers.size()) {
          const auto &flash = weights.layers[key.layer];
          switch (key.projection) {
            case PeftProjection::HyperAttentionDown: return &flash.mixerHyper.down;
            case PeftProjection::HyperAttentionUp: return &flash.mixerHyper.up;
            case PeftProjection::HyperFfnDown: return &flash.ffnHyper.down;
            case PeftProjection::HyperFfnUp: return &flash.ffnHyper.up;
            case PeftProjection::PleKey: return flash.ple ? &flash.ple->key : nullptr;
            case PeftProjection::PleValue: return flash.ple ? &flash.ple->value : nullptr;
            default: break;
          }
        }
      }
      if (key.layer >= weights.layers.size()) return nullptr;
      const auto &layer = weights.layers[key.layer];
      if (key.projection == PeftProjection::AttentionQ ||
          key.projection == PeftProjection::AttentionK ||
          key.projection == PeftProjection::AttentionV) {
        const auto *attention = std::get_if<QwenAttentionWeights>(&layer.mixer);
        return attention ? &attention->inputProjection : nullptr;
      }
      if (key.projection == PeftProjection::GdnQkv ||
          key.projection == PeftProjection::GdnZ ||
          key.projection == PeftProjection::GdnB ||
          key.projection == PeftProjection::GdnA) {
        const auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer);
        return gdn ? &gdn->inputProjection : nullptr;
      }
      if (key.projection == PeftProjection::AttentionOutput ||
          key.projection == PeftProjection::GdnOutput)
        return std::visit([&](const auto &mixer) -> const ops::Projection * {
          using Mixer = std::decay_t<decltype(mixer)>;
          if ((key.projection == PeftProjection::AttentionOutput) !=
              std::is_same_v<Mixer, QwenAttentionWeights>) return nullptr;
          return &mixer.outputProjection;
        }, layer.mixer);
      if (const auto dense = denseFfn(layer)) {
        switch (key.projection) {
          case PeftProjection::DenseGate: return dense->gate;
          case PeftProjection::DenseUp: return dense->up;
          case PeftProjection::DenseDown: return dense->down;
          default: break;
        }
      }
      return nullptr;
      }
    }, base->target);
  };
  for (const auto &[key, source] : adapter_->denseOverrides()) {
    ops::Projection projection = prepareFullProjection(source, adapter_->densePackedFormat(key),
                                                        "adapter full dense FFN");
    if (adapter_->sourceFormat() == AdapterSourceFormat::Gguf)
      if (const auto *installed = installedProjection(key)) projection.rotation = installed->rotation;
    denseOverrides_.emplace(key, std::move(projection));
    hasDenseLayers_ = true;
  }
  for (auto first = adapter_->expertOverrides().begin();
       first != adapter_->expertOverrides().end();) {
    const uint32_t layer = first->first.layer;
    auto last = first;
    uint64_t bytes = 0;
    while (last != adapter_->expertOverrides().end() && last->first.layer == layer) {
      const uint32_t format = adapter_->expertPackedFormat(last->first);
      bytes += align256(format == GGUF_FMT_COUNT ? adapterFactorBytes(*last->second) :
                        nativeAdapterBytes(*last->second, format));
      ++last;
    }
    metal::MetalBuffer storage = backend.allocateBuffer(bytes, metal::BufferStorage::Shared,
                                                         "adapter full expert layer");
    if (!storage.contents()) throw std::runtime_error("adapter full expert layer needs shared memory");
    residentBytes_ += storage.allocatedBytes();
    const uint32_t experts = adapter_->expertCount();
    const uint32_t slices = adapter_->sharedSlices();
    const uint32_t stride = experts + slices;
    std::vector<MoeFullExpertEntry> entries(uint64_t{3} * stride);
    for (auto &entry : entries) entry.dtype = 3;
    uint8_t projectionMask = 0;
    uint64_t offset = 0;
    for (auto current = first; current != last; ++current) {
      const SourceTensor &source = *current->second;
      const uint32_t format = adapter_->expertPackedFormat(current->first);
      const bool native = format != GGUF_FMT_COUNT;
      const uint64_t length = native ? nativeAdapterBytes(source, format) : adapterFactorBytes(source);
      metal::MetalBuffer weight = backend.view(storage, offset, length);
      if (native) readNativeAdapterRows(source, format, weight.contents(), length);
      else readAdapterFactor(source, false,
          {static_cast<uint8_t *>(weight.contents()), static_cast<size_t>(length)});
      const bool packed = source.shape.size() == 3;
      const uint32_t inputSize = static_cast<uint32_t>(source.shape.back());
      const uint32_t outputSize = static_cast<uint32_t>(source.shape[source.shape.size() - 2]);
      const uint32_t type = native ? 4 + format : dtype(std::string(adapterFactorType(source)));
      expertOverrides_.emplace(current->first, FullExpertOverride{
          std::move(weight), inputSize, outputSize, type});
      const PeftKey key = current->first;
      const uint64_t rowBytes = native ? ops::QuantizedSegment::rowBytes(format, inputSize) :
                                uint64_t{inputSize} * (type == 0 ? 4 : 2);
      if (packed) {
        const bool fused = key.projection == PeftProjection::ExpertGateUp;
        const uint32_t width = adapter_->targetDimensions().expertIntermediateSize;
        const uint32_t firstProjection = fused ? 0 :
            static_cast<uint32_t>(expertProjection(key.projection));
        for (uint32_t expert = 0; expert < experts; ++expert) {
          const uint64_t expertOffset = offset + uint64_t{expert} * outputSize * rowBytes;
          const uint32_t passes = fused ? 2 : 1;
          for (uint32_t part = 0; part < passes; ++part) {
            const uint32_t projection = firstProjection + part;
            projectionMask |= static_cast<uint8_t>(1u << projection);
            entries[uint64_t{projection} * stride + expert] = {
                expertOffset + uint64_t{part} * width * rowBytes,
                inputSize, 0, inputSize, fused ? width : outputSize, type};
          }
        }
        offset += align256(length);
        continue;
      }
      const uint32_t projection = static_cast<uint32_t>(expertProjection(key.projection));
      projectionMask |= static_cast<uint8_t>(1u << projection);
      if (sharedProjection(key.projection)) {
        const uint32_t width = adapter_->targetDimensions().expertIntermediateSize;
        for (uint32_t slice = 0; slice < slices; ++slice) {
          MoeFullExpertEntry &entry = entries[uint64_t{projection} * stride + experts + slice];
          const bool down = projection == 2;
          entry = {offset + (down ? 0 : uint64_t{slice} * width * rowBytes),
                   static_cast<uint32_t>(source.shape[1]), down ? slice * width : 0,
                   down ? width : static_cast<uint32_t>(source.shape[1]),
                   down ? static_cast<uint32_t>(source.shape[0]) : width, type};
        }
      } else {
        entries[uint64_t{projection} * stride + key.expert] = {
            offset, static_cast<uint32_t>(source.shape[1]), 0,
            static_cast<uint32_t>(source.shape[1]), static_cast<uint32_t>(source.shape[0]), type};
      }
      offset += align256(length);
    }
    metal::MetalBuffer table = backend.allocateBuffer(entries.size() * sizeof(MoeFullExpertEntry),
        metal::BufferStorage::Shared, "adapter full expert index");
    if (!table.contents()) throw std::runtime_error("adapter full expert index needs shared memory");
    std::memcpy(table.contents(), entries.data(), entries.size() * sizeof(MoeFullExpertEntry));
    residentBytes_ += table.allocatedBytes();
    fullExperts_.emplace(layer, FullExpertLayer{std::move(storage), std::move(table), projectionMask});
    first = last;
  }
  for (const auto &[key, source] : adapter_->outputOverrides()) {
    ops::Projection projection = prepareFullProjection(source, adapter_->outputPackedFormat(key),
                                                        "adapter full mixer output");
    if (key.projection == PeftProjection::GdnOutput &&
        adapter_->sourceFormat() == AdapterSourceFormat::PeftSafetensors) {
      if (!base) throw std::invalid_argument("PEFT full GDN output needs the installed base layout");
      const bool tiled = std::visit([&](const auto &weights) -> bool {
        using W = std::decay_t<decltype(weights)>;
        if constexpr (std::is_same_v<W, Inkling2LoopWeights>) {
          throw std::invalid_argument("PEFT full GDN output needs a Qwen GDN base layer");
        } else {
        if (key.layer >= weights.layers.size())
          throw std::invalid_argument("PEFT full GDN output layer is outside the installed base");
        const auto *gdn = std::get_if<QwenGdnWeights>(&weights.layers[key.layer].mixer);
        if (!gdn) throw std::invalid_argument("PEFT full GDN output needs a GDN base layer");
        return gdn->outputHeadOrder == ops::GdnHeadOrder::Tiled;
        }
      }, base->target);
      if (tiled) {
        const auto &d = adapter_->targetDimensions();
        const uint32_t width = projection.inputSize;
        if (!d.gdnKeyHeads || !d.gdnValueHeads || d.gdnValueHeads % d.gdnKeyHeads ||
            uint64_t{d.gdnValueHeads} * d.gdnHeadDimension != width)
          throw std::invalid_argument("PEFT full GDN output head order has invalid dimensions");
        const uint32_t element = projection.blocks().segments.front().formatId ==
            ops::QuantizedSegment::kFloat32 ? 4 : 2;
        auto *weights = static_cast<uint8_t *>(projection.blocks().segments.front().plane0.contents());
        std::vector<uint8_t> logical(uint64_t{width} * element);
        const uint32_t headsPerKey = d.gdnValueHeads / d.gdnKeyHeads;
        for (uint32_t row = 0; row < projection.outputSize; ++row) {
          uint8_t *physical = weights + uint64_t{row} * width * element;
          std::memcpy(logical.data(), physical, logical.size());
          for (uint32_t head = 0; head < d.gdnValueHeads; ++head) {
            const uint32_t sourceHead = (head % d.gdnKeyHeads) * headsPerKey +
                                        head / d.gdnKeyHeads;
            std::memcpy(physical + uint64_t{head} * d.gdnHeadDimension * element,
                        logical.data() + uint64_t{sourceHead} * d.gdnHeadDimension * element,
                        uint64_t{d.gdnHeadDimension} * element);
          }
        }
      }
    }
    if (adapter_->sourceFormat() == AdapterSourceFormat::Gguf)
      if (const auto *installed = installedProjection(key)) projection.rotation = installed->rotation;
    outputOverrides_.emplace(key, std::move(projection));
  }
  for (const auto &[key, source] : adapter_->attentionInputOverrides()) {
    ops::Projection projection = prepareFullProjection(source, adapter_->attentionInputPackedFormat(key),
                                                        "adapter full attention input");
    if (adapter_->sourceFormat() == AdapterSourceFormat::Gguf)
      if (const auto *installed = installedProjection(key)) projection.rotation = installed->rotation;
    attentionInputOverrides_.emplace(key, std::move(projection));
  }
  for (const auto &[key, source] : adapter_->gdnInputOverrides()) {
    const bool alphaBeta = key.projection == PeftProjection::GdnB ||
                           key.projection == PeftProjection::GdnA;
    const uint32_t physicalOutputs = alphaBeta ?
        (static_cast<uint32_t>(source->shape[0]) + 63u) / 64u * 64u : 0;
    ops::Projection projection = prepareFullProjection(source, adapter_->gdnInputPackedFormat(key),
                                                        "adapter full GDN input", physicalOutputs);
    if (adapter_->sourceFormat() == AdapterSourceFormat::Gguf) {
      if (const auto *installed = installedProjection(key)) projection.rotation = installed->rotation;
      const auto &d = adapter_->targetDimensions();
      if (!d.gdnKeyHeads || !d.gdnValueHeads || d.gdnValueHeads % d.gdnKeyHeads ||
          !d.gdnHeadDimension)
        throw std::invalid_argument("GGUF full GDN input has invalid head geometry");
      const uint32_t valueRows = d.gdnValueHeads * d.gdnHeadDimension;
      if (d.convolutionDimension < valueRows)
        throw std::invalid_argument("GGUF full GDN input has invalid convolution width");
      const uint32_t from = key.projection == PeftProjection::GdnQkv ?
          d.convolutionDimension - valueRows : 0;
      const uint32_t headRows = key.projection == PeftProjection::GdnB ||
          key.projection == PeftProjection::GdnA ? 1 : d.gdnHeadDimension;
      const uint32_t logicalOutputs = static_cast<uint32_t>(source->shape[0]);
      if (from > logicalOutputs || logicalOutputs - from != d.gdnValueHeads * headRows)
        throw std::invalid_argument("GGUF full GDN input row order differs from installed geometry");
      const uint32_t format = projection.blocks().segments.front().formatId;
      const uint64_t rowBytes = ops::QuantizedSegment::rowBytes(format, projection.inputSize);
      if (!rowBytes) throw std::invalid_argument("GGUF full GDN input has incomplete native rows");
      auto *rows = static_cast<uint8_t *>(projection.blocks().segments.front().plane0.contents());
      std::vector<uint8_t> temporary(rowBytes);
      std::vector<uint8_t> visited(logicalOutputs - from, 0);
      const uint32_t perKey = d.gdnValueHeads / d.gdnKeyHeads;
      const auto sourceRow = [&](uint32_t physical) {
        const uint32_t local = physical - from;
        const uint32_t head = local / headRows;
        const uint32_t originalHead = (head % perKey) * d.gdnKeyHeads + head / perKey;
        return from + originalHead * headRows + local % headRows;
      };
      for (uint32_t start = from; start < logicalOutputs; ++start) {
        if (visited[start - from]) continue;
        std::memcpy(temporary.data(), rows + uint64_t{start} * rowBytes, rowBytes);
        uint32_t current = start;
        while (true) {
          visited[current - from] = 1;
          const uint32_t next = sourceRow(current);
          if (next == start) break;
          std::memcpy(rows + uint64_t{current} * rowBytes,
                      rows + uint64_t{next} * rowBytes, rowBytes);
          current = next;
        }
        std::memcpy(rows + uint64_t{current} * rowBytes, temporary.data(), rowBytes);
      }
    }
    gdnInputOverrides_.emplace(key, std::move(projection));
  }
  for (const auto &[key, source] : adapter_->flashOverrides()) {
    ops::Projection projection = prepareFullProjection(source, adapter_->flashPackedFormat(key),
                                                        "adapter full Flash projection");
    if (adapter_->sourceFormat() == AdapterSourceFormat::Gguf)
      if (const auto *installed = installedProjection(key)) projection.rotation = installed->rotation;
    flashOverrides_.emplace(key, std::move(projection));
  }
  if (const SourceTensor *rows = adapter_->trainableTokenRows()) {
    const auto &indices = adapter_->trainableTokenIndices();
    metal::MetalBuffer weight = backend.allocateBuffer(adapterFactorBytes(*rows),
        metal::BufferStorage::Shared, "adapter trainable token rows");
    metal::MetalBuffer map = backend.allocateBuffer(indices.size() * sizeof(uint32_t) * 2,
        metal::BufferStorage::Shared, "adapter trainable token map");
    if (!weight.contents() || !map.contents())
      throw std::runtime_error("trainable token rows need shared memory");
    readAdapterFactor(*rows, false,
        {static_cast<uint8_t *>(weight.contents()), static_cast<size_t>(adapterFactorBytes(*rows))});
    std::vector<std::pair<uint32_t, uint32_t>> sorted;
    sorted.reserve(indices.size());
    for (uint32_t i = 0; i < indices.size(); ++i) sorted.emplace_back(indices[i], i);
    std::sort(sorted.begin(), sorted.end());
    static_assert(sizeof(std::pair<uint32_t, uint32_t>) == sizeof(uint32_t) * 2);
    std::memcpy(map.contents(), sorted.data(), sorted.size() * sizeof(sorted.front()));
    residentBytes_ += weight.allocatedBytes() + map.allocatedBytes();
    sparseEmbeddingOverride_ = SparseEmbeddingOverride{std::move(weight), std::move(map),
        static_cast<uint32_t>(indices.size()), static_cast<uint32_t>(rows->shape[1]),
        dtype(std::string(adapterFactorType(*rows)))};
  }
  if (const SourceTensor *rows = adapter_->trainableHeadRows()) {
    const auto &indices = adapter_->trainableHeadIndices();
    metal::MetalBuffer weight = backend.allocateBuffer(adapterFactorBytes(*rows),
        metal::BufferStorage::Shared, "adapter trainable output-head rows");
    metal::MetalBuffer map = backend.allocateBuffer(indices.size() * sizeof(uint32_t) * 2,
        metal::BufferStorage::Shared, "adapter trainable output-head map");
    if (!weight.contents() || !map.contents())
      throw std::runtime_error("trainable output-head rows need shared memory");
    readAdapterFactor(*rows, false,
        {static_cast<uint8_t *>(weight.contents()), static_cast<size_t>(adapterFactorBytes(*rows))});
    std::vector<std::pair<uint32_t, uint32_t>> sorted;
    sorted.reserve(indices.size());
    for (uint32_t i = 0; i < indices.size(); ++i) sorted.emplace_back(indices[i], i);
    std::sort(sorted.begin(), sorted.end());
    std::memcpy(map.contents(), sorted.data(), sorted.size() * sizeof(sorted.front()));
    residentBytes_ += weight.allocatedBytes() + map.allocatedBytes();
    sparseHeadOverride_ = SparseEmbeddingOverride{std::move(weight), std::move(map),
        static_cast<uint32_t>(indices.size()), static_cast<uint32_t>(rows->shape[1]),
        dtype(std::string(adapterFactorType(*rows)))};
  }
  if (!adapter_->normOverrides().empty()) {
    uint64_t bytes = 0;
    for (const auto &[key, tensor] : adapter_->normOverrides()) {
      (void)key;
      bytes += align256(uint64_t{tensor->shape[0]} * sizeof(float));
    }
    normStorage_ = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "adapter RMS norms");
    if (!normStorage_.contents()) throw std::runtime_error("adapter RMS norms need shared memory");
    residentBytes_ += normStorage_.allocatedBytes();
    uint64_t offset = 0;
    for (const auto &[key, tensor] : adapter_->normOverrides()) {
      const uint64_t length = uint64_t{tensor->shape[0]} * sizeof(float);
      auto weight = backend.view(normStorage_, offset, length);
      readMagnitudeF32(*tensor,
          {static_cast<float *>(weight.contents()), length / sizeof(float)}, "adapter RMS norm");
      // Transformers' Qwen3.5 RMS modules save the trainable offset w and
      // execute with 1 + w. The GDN gated norm saves its direct multiplier.
      if (adapter_->sourceFormat() == AdapterSourceFormat::PeftSafetensors &&
          key.kind != AdapterNorm::GdnOutput) {
        auto *values = static_cast<float *>(weight.contents());
        for (uint64_t i = 0; i < tensor->shape[0]; ++i) {
          values[i] += 1.0F;
          if (!std::isfinite(values[i]))
            throw std::invalid_argument("adapter centered RMS norm has a nonfinite scale");
        }
      }
      norms_.emplace(key, ops::NormWeights{std::move(weight), true});
      offset += align256(length);
    }
  }
  if (!adapter_->vectorOverrides().empty()) {
    uint64_t bytes = 0;
    for (const auto &[key, tensor] : adapter_->vectorOverrides()) {
      bytes += align256(uint64_t{tensor->shape[0]} * adapterVectorElementBytes(key.kind));
    }
    vectorStorage_ = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "adapter vectors");
    if (!vectorStorage_.contents()) throw std::runtime_error("adapter vectors need shared memory");
    residentBytes_ += vectorStorage_.allocatedBytes();
    uint64_t offset = 0;
    for (const auto &[key, tensor] : adapter_->vectorOverrides()) {
      const uint64_t length = uint64_t{tensor->shape[0]} * adapterVectorElementBytes(key.kind);
      auto weight = backend.view(vectorStorage_, offset, length);
      if (key.kind == AdapterVector::GdnConvolution &&
          adapter_->sourceFormat() == AdapterSourceFormat::PeftSafetensors) {
        // Transformers safetensors uses the runtime's channel order. Preserve
        // BF16 rows or widen only exactly representable F16/F32 saved values.
        readVisionBf16(*tensor, static_cast<uint16_t *>(weight.contents()),
                       adapter_->targetDimensions().convolutionDimension,
                       SPLASH_GDN_CONVOLUTION_TAPS,
                       adapter_->targetDimensions().convolutionDimension,
                       SPLASH_GDN_CONVOLUTION_TAPS);
        vectors_.emplace(key, std::move(weight));
        offset += align256(length);
        continue;
      }
      std::vector<float> decoded(tensor->shape[0]);
      readMagnitudeF32(*tensor, decoded, "adapter vector");
      if (key.kind == AdapterVector::PleConvolution || key.kind == AdapterVector::SharedScalarGate ||
          key.kind == AdapterVector::HyperAttentionInject || key.kind == AdapterVector::HyperFfnInject) {
        std::memcpy(weight.contents(), decoded.data(), length);
      } else {
        const auto &d = adapter_->targetDimensions();
        if (!d.gdnKeyHeads || d.gdnValueHeads % d.gdnKeyHeads)
          throw std::invalid_argument("adapter GDN vector has invalid head grouping");
        const uint32_t perKey = d.gdnValueHeads / d.gdnKeyHeads;
        const auto savedHead = [&](uint32_t head) {
          return (head % perKey) * d.gdnKeyHeads + head / perKey;
        };
        if (key.kind == AdapterVector::GdnConvolution) {
          const uint32_t keyRows = d.convolutionDimension - d.gdnValueHeads * d.gdnHeadDimension;
          auto *out = static_cast<uint16_t *>(weight.contents());
          for (uint32_t row = 0; row < d.convolutionDimension; ++row) {
            const uint32_t sourceRow = row < keyRows ? row :
                keyRows + savedHead((row - keyRows) / d.gdnHeadDimension) * d.gdnHeadDimension +
                (row - keyRows) % d.gdnHeadDimension;
            for (uint32_t tap = 0; tap < SPLASH_GDN_CONVOLUTION_TAPS; ++tap) {
              const auto exact = exactBfloat16(decoded[sourceRow * SPLASH_GDN_CONVOLUTION_TAPS + tap]);
              if (!exact) throw std::invalid_argument("adapter GDN convolution is not BF16-exact");
              out[row * SPLASH_GDN_CONVOLUTION_TAPS + tap] = *exact;
            }
          }
        } else if (key.kind == AdapterVector::GdnDecay) {
          auto *out = static_cast<float *>(weight.contents());
          for (uint32_t head = 0; head < d.gdnValueHeads; ++head)
            out[head] = decoded[savedHead(head)];
        } else {
          auto *out = static_cast<uint16_t *>(weight.contents());
          for (uint32_t head = 0; head < d.gdnValueHeads; ++head) {
            const auto exact = exactBfloat16(decoded[savedHead(head)]);
            if (!exact) throw std::invalid_argument("adapter GDN time bias is not BF16-exact");
            out[head] = *exact;
          }
        }
      }
      vectors_.emplace(key, std::move(weight));
      offset += align256(length);
    }
  }
  for (const PeftPair &pair : pairs) {
    if (pair.key.projection != PeftProjection::SharedScalarGate) continue;
    const AdapterVectorKey key{pair.key.layer, AdapterVector::SharedScalarGate};
    const auto saved = vectors_.find(key);
    const metal::MetalBuffer *source = saved == vectors_.end() ? nullptr : &saved->second;
    if (!source) {
      if (!base) throw std::invalid_argument("shared scalar gate LoRA needs the installed base model");
      const auto baseRows = doRaBase(*base, pair);
      if (baseRows.segment->formatId != ops::QuantizedSegment::kFloat32)
        throw std::invalid_argument("shared scalar gate base must be FP32");
      source = &baseRows.segment->plane0;
    }
    if (!source->contents() || source->sizeBytes() < uint64_t{pair.input} * sizeof(float))
      throw std::invalid_argument("shared scalar gate base is not host accessible");
    auto effective = backend.allocateBuffer(uint64_t{pair.input} * sizeof(float),
                                             metal::BufferStorage::Shared, "adapter shared scalar gate");
    if (!effective.contents()) throw std::runtime_error("adapter shared scalar gate needs shared memory");
    residentBytes_ += effective.allocatedBytes();
    auto *out = static_cast<float *>(effective.contents());
    std::memcpy(out, source->contents(), uint64_t{pair.input} * sizeof(float));
    const auto &factors = matrices_.at(pair.key);
    const auto value = [](const metal::MetalBuffer &buffer, uint32_t type, uint64_t index) {
      const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
      if (type == 0) { float v; std::memcpy(&v, bytes + 4 * index, 4); return v; }
      uint16_t bits; std::memcpy(&bits, bytes + 2 * index, 2);
      if (type == 1) return std::bit_cast<float>(uint32_t{bits} << 16);
      __fp16 v; std::memcpy(&v, &bits, 2); return float(v);
    };
    for (uint32_t r = 0; r < pair.rank; ++r) {
      const float coefficient = pair.scale * value(factors.b, factors.bType, r);
      for (uint32_t i = 0; i < pair.input; ++i)
        out[i] += coefficient * value(factors.a, factors.aType, uint64_t{r} * pair.input + i);
    }
    vectors_.insert_or_assign(key, std::move(effective));
  }
  if (!adapter_->visionOverrides().empty()) {
    uint64_t bytes = 0;
    for (const auto &[key, tensor] : adapter_->visionOverrides()) {
      bytes += align256(visionSavedPhysicalElements(key, *tensor, *adapter_->visionLayout()) *
                        sizeof(uint16_t));
    }
    visionStorage_ = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "adapter vision tensors");
    if (!visionStorage_.contents()) throw std::runtime_error("adapter vision tensors need shared memory");
    residentBytes_ += visionStorage_.allocatedBytes();
    hasVisionLayers_ = true;
    uint64_t offset = 0;
    for (const auto &[key, tensor] : adapter_->visionOverrides()) {
      const auto &layout = *adapter_->visionLayout();
      const uint64_t length = visionSavedPhysicalElements(key, *tensor, layout) * sizeof(uint16_t);
      auto weight = backend.view(visionStorage_, offset, length);
      const uint64_t rows = tensor->shape.size() == 1 ? 1 : tensor->shape[0];
      const uint64_t columns = tensor->shape.size() == 1 ? tensor->shape[0] :
          tensor->shape.size() == 2 ? tensor->shape[1] :
          uint64_t{tensor->shape[1]} * tensor->shape[2] * tensor->shape[3] * tensor->shape[4];
      const uint64_t physicalRows = key.kind == VisionSavedTensor::MlpUpWeight ?
          layout.paddedIntermediateSize : rows;
      const uint64_t physicalColumns = key.kind == VisionSavedTensor::MlpDownWeight ||
          key.kind == VisionSavedTensor::MlpUpBias ? layout.paddedIntermediateSize : columns;
      readVisionBf16(*tensor, static_cast<uint16_t *>(weight.contents()),
                     rows, columns, physicalRows, physicalColumns);
      visionOverrides_.emplace(key, std::move(weight));
      offset += align256(length);
    }
  }
  adapter_->checkUnchanged();
}

AdapterExecutionView::AdapterExecutionView(
    metal::MetalBackend &backend,
    std::vector<std::shared_ptr<const PeftAdapter>> tasks,
    std::vector<std::shared_ptr<const PeftAdapter>> general,
    uint32_t topK, float temperature, std::optional<int64_t> seed, std::string version,
    std::map<std::filesystem::path, std::string> sourceFiles)
    : adapter_(tasks.empty() ? nullptr : tasks.front()),
      arrowSourceFiles_(std::move(sourceFiles)), versionId_(std::move(version)) {
  if (!adapter_ || versionId_.empty() || tasks.size() > LORA_ARROW_MAX_TASKS)
    throw std::invalid_argument("Arrow needs task adapters and a version");
  arrowSources_ = tasks;
  arrowSources_.insert(arrowSources_.end(), general.begin(), general.end());
  visionLayerBase_ = adapter_->targetDimensions().layers + 1;
  using PairMap = std::map<PeftKey, const PeftPair *>;
  const auto mapPairs = [&](const std::shared_ptr<const PeftAdapter> &source) {
    if (!source || source->sourceFormat() != AdapterSourceFormat::PeftSafetensors ||
        source->hasNonPairUpdates() || !source->invocationTokens().empty() ||
        source->targetDimensions() != adapter_->targetDimensions() ||
        source->pairs().empty())
      throw std::invalid_argument("Arrow task has incompatible target or activation");
    PairMap pairs;
    for (const PeftPair &pair : source->pairs()) {
      const auto projection = pair.key.projection;
      if (projection == PeftProjection::SharedScalarGate)
        throw std::invalid_argument("Arrow does not support the shared expert scalar gate");
      if (projection == PeftProjection::TokenEmbedding || isVisionProjection(projection) ||
          (projection >= PeftProjection::ExpertGate && projection <= PeftProjection::SharedDown) ||
          !pair.rank || !pair.a || !pair.b || pair.loraBias || pair.baseBias ||
          pair.magnitude || pair.blockDiagonalA != 1 || pair.blockDiagonalB != 1 ||
          pair.qaloraGroupSize || !pairs.emplace(pair.key, &pair).second)
        throw std::invalid_argument("Arrow task needs ordinary Linear LoRA factors");
    }
    return pairs;
  };
  std::vector<PairMap> sources;
  for (const auto &source : arrowSources_) sources.push_back(mapPairs(source));
  const PairMap &reference = sources.front();
  for (const PairMap &source : sources) {
    if (source.size() != reference.size())
      throw std::invalid_argument("Arrow tasks need identical projection targets");
    for (const auto &[key, _] : reference)
      if (!source.contains(key))
        throw std::invalid_argument("Arrow tasks need identical projection targets");
  }
  uint64_t maximumScratch = 0;
  for (const auto &[key, first] : reference) {
    std::vector<ops::LoRAMatrices> taskFactors, generalFactors;
    for (size_t index = 0; index < sources.size(); ++index) {
      const PeftPair &pair = *sources[index].at(key);
      if (pair.rank != first->rank || pair.input != first->input || pair.output != first->output)
        throw std::invalid_argument("Arrow task factor shapes differ");
      auto factor = ops::uploadLoRA(backend, pair);
      (index < tasks.size() ? taskFactors : generalFactors).push_back(std::move(factor));
    }
    auto routed = std::make_shared<ops::ArrowMatrices>(
        ops::prepareArrow(backend, taskFactors, generalFactors, topK, temperature, seed));
    residentBytes_ += routed->a.allocatedBytes() + routed->b.allocatedBytes() +
                      routed->prototypes.allocatedBytes();
    ops::LoRAMatrices matrix;
    matrix.input = routed->input;
    matrix.output = routed->output;
    matrix.rank = routed->rank;
    matrix.arrow = std::move(routed);
    matrices_.emplace(key, std::move(matrix));
    maximumScratch = std::max(maximumScratch, uint64_t{adapter_->scratchRows()} *
        tasks.size() * (first->rank + 1) * sizeof(float));
    hasDenseLayers_ = hasDenseLayers_ || key.projection == PeftProjection::DenseGate ||
                      key.projection == PeftProjection::DenseUp ||
                      key.projection == PeftProjection::DenseDown;
    hasVisionLayers_ = hasVisionLayers_ || isVisionProjection(key.projection);
  }
  if (maximumScratch) {
    scratch_ = backend.allocateBuffer(maximumScratch, metal::BufferStorage::Private, "Arrow rank scratch");
    residentBytes_ += scratch_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->prefillNormOutputBytes()) {
    prefillNormOutput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA prefill norm staging");
    residentBytes_ += prefillNormOutput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeEmbeddingOutputBytes()) {
    decodeEmbeddingOutput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA embedding output staging");
    residentBytes_ += decodeEmbeddingOutput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeEmbeddingTokenBytes()) {
    decodeEmbeddingTokens_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA embedding token staging");
    residentBytes_ += decodeEmbeddingTokens_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeResidualBytes()) {
    decodeResidual_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA residual staging");
    residentBytes_ += decodeResidual_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFinalHiddenBytes()) {
    decodeFinalHidden_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA final norm output staging");
    residentBytes_ += decodeFinalHidden_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeIndexerKeyBytes()) {
    decodeIndexerKey_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA indexer key staging");
    residentBytes_ += decodeIndexerKey_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeIndexerInputBytes()) {
    decodeIndexerInput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA indexer input staging");
    residentBytes_ += decodeIndexerInput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFlashOutputBytes()) {
    decodeFlashOutput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA Flash output staging");
    residentBytes_ += decodeFlashOutput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFlashInputBytes()) {
    decodeFlashInput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA Flash input staging");
    residentBytes_ += decodeFlashInput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFullHeadInputBytes()) {
    decodeFullHeadInput_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA head input staging");
    residentBytes_ += decodeFullHeadInput_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeNormWorkspaceBytes()) {
    decodeNormWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA post-attention norm staging");
    residentBytes_ += decodeNormWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeInputWorkspaceBytes()) {
    decodeInputWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA input projection staging");
    residentBytes_ += decodeInputWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeOutputWorkspaceBytes()) {
    decodeOutputWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA output projection staging");
    residentBytes_ += decodeOutputWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeIndexerWorkspaceBytes()) {
    decodeIndexerWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "saved indexer decode staging");
    residentBytes_ += decodeIndexerWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeProjectionWorkspaceBytes()) {
    decodeProjectionWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "saved decode projection staging");
    residentBytes_ += decodeProjectionWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeFloatWorkspaceBytes()) {
    decodeFloatWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA float decode staging");
    residentBytes_ += decodeFloatWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeLogitsBytes()) {
    decodeLogits_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA decode logits");
    decodeBaseLogits_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA base decode logits");
    residentBytes_ += decodeLogits_.allocatedBytes() + decodeBaseLogits_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeDenseWorkspaceBytes()) {
    decodeDenseWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "dense LoRA decode staging");
    residentBytes_ += decodeDenseWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->decodeWorkspaceBytes()) {
    decodeWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "LoRA decode staging");
    residentBytes_ += decodeWorkspace_.allocatedBytes();
  }
  if (const uint64_t bytes = adapter_->densePrefillWorkspaceBytes()) {
    densePrefillWorkspace_ = backend.allocateBuffer(bytes, metal::BufferStorage::Private, "dense Arrow prefill workspace");
    residentBytes_ += densePrefillWorkspace_.allocatedBytes();
  }
  checkSourceUnchanged();
}

void AdapterExecutionView::attachAneLoraFactors(std::shared_ptr<const ops::AneFfn::LoraFactors> factors) {
  if (!factors || aneLoraFactors_)
    throw std::invalid_argument("invalid ANE LoRA factor attachment");
  if (factors->residentBytes() > std::numeric_limits<uint64_t>::max() - residentBytes_)
    throw std::invalid_argument("ANE LoRA resident size overflow");
  residentBytes_ += factors->residentBytes();
  aneLoraFactors_ = std::move(factors);
}

void AdapterExecutionView::checkSourceUnchanged() const {
  if (arrowSources_.empty()) {
    adapter_->checkUnchanged();
    return;
  }
  for (const auto &source : arrowSources_) source->checkUnchanged();
  for (const auto &[path, digest] : arrowSourceFiles_) {
    if (std::filesystem::is_symlink(path) || !std::filesystem::is_regular_file(path))
      throw WeightStoreError("Arrow configuration changed: " + path.string());
    std::ifstream file(path, std::ios::binary);
    if (!file) throw WeightStoreError("Arrow configuration unavailable: " + path.string());
    std::vector<uint8_t> bytes(std::istreambuf_iterator<char>{file}, {});
    if (weightDigest(bytes) != digest)
      throw WeightStoreError("Arrow configuration changed: " + path.string());
  }
}

const ops::LoRAMatrices *AdapterExecutionView::find(PeftKey key) const noexcept {
  const auto found = matrices_.find(key);
  return found == matrices_.end() ? nullptr : &found->second;
}

const ops::NormWeights *AdapterExecutionView::findNorm(AdapterNormKey key) const noexcept {
  const auto found = norms_.find(key);
  return found == norms_.end() ? nullptr : &found->second;
}

const metal::MetalBuffer *AdapterExecutionView::findVector(AdapterVectorKey key) const noexcept {
  const auto found = vectors_.find(key);
  return found == vectors_.end() ? nullptr : &found->second;
}

const metal::MetalBuffer *AdapterExecutionView::findVisionOverride(VisionSavedKey key) const noexcept {
  const auto found = visionOverrides_.find(key);
  return found == visionOverrides_.end() ? nullptr : &found->second;
}

const ExpertLoRALayer *AdapterExecutionView::expertLayer(uint32_t layer) const noexcept {
  const auto found = experts_.find(layer);
  return found == experts_.end() ? nullptr : &found->second;
}

namespace {
bool aneFactorEligible(uint32_t rank, bool bf16A, bool bf16B, bool bias, bool baseBias,
                       bool dora, bool arrow, uint32_t blockA, uint32_t blockB, uint32_t qalora) {
  return rank == 32 && bf16A && bf16B && !bias && !baseBias && !dora && !arrow &&
         blockA == 1 && blockB == 1 && !qalora;
}
constexpr std::array aneProjections{PeftProjection::DenseGate, PeftProjection::DenseUp,
                                    PeftProjection::DenseDown};
}

bool adapterAneEligible(const PeftAdapter &adapter, size_t layerCount) {
  if (!layerCount) return false;
  for (size_t layer = 0; layer < layerCount; ++layer)
    for (const auto projection : aneProjections) {
      const PeftKey key{static_cast<uint32_t>(layer), projection, 0};
      const auto *pair = adapter.find(key);
      if (!pair || adapter.denseOverrides().contains(key) ||
          !aneFactorEligible(pair->rank, pair->a && adapterFactorType(*pair->a) == "BF16",
                             pair->b && adapterFactorType(*pair->b) == "BF16",
                             pair->loraBias, pair->baseBias, pair->magnitude, false,
                             pair->blockDiagonalA, pair->blockDiagonalB, pair->qaloraGroupSize))
        return false;
    }
  return true;
}

AdapterAnePreparation prepareAdapterAne(
    std::shared_ptr<metal::MetalBackend> backend, const AdapterExecutionView &view,
    std::span<const ops::SwiGluProjections> layers, ops::AneFfn::Shares shares,
    ops::AneFfn::Rows rows, const ops::Linear &linear, std::function<bool()> interrupted,
    bool makeProgram) {
  if (layers.empty() || ops::AneFfn::unsupported(layers)) return {};
  std::vector<ops::AneFfn::LoraLayer> matrices;
  matrices.reserve(layers.size());
  const auto &projections = aneProjections;
  for (uint32_t layer = 0; layer < layers.size(); ++layer) {
    ops::AneFfn::LoraLayer group{};
    for (size_t projection = 0; projection < projections.size(); ++projection) {
      const PeftKey key{layer, projections[projection], 0};
      const auto *matrix = view.find(key);
      if (!matrix || view.findDenseOverride(key) ||
          !aneFactorEligible(matrix->rank, matrix->aType == 1, matrix->bType == 1,
                             static_cast<bool>(matrix->bias), static_cast<bool>(matrix->baseBias),
                             static_cast<bool>(matrix->doraFactor), static_cast<bool>(matrix->arrow),
                             matrix->blockDiagonalA, matrix->blockDiagonalB, matrix->qaloraGroupSize))
        return {};
      group[projection] = *matrix;
    }
    matrices.push_back(std::move(group));
  }
  AdapterAnePreparation result;
  const uint64_t factorBytes = ops::AneFfn::plannedLoraBytes(layers, shares, 32);
  result.factors = ops::AneFfn::prepareLora(*backend, layers, shares, matrices);
  if (!result.factors || result.factors->residentBytes() > factorBytes)
    throw std::invalid_argument("ANE LoRA factors exceeded their admission size");
  if (makeProgram) {
    struct OwnedProgram final {
      std::shared_ptr<metal::MetalBackend> backend;
      ops::AneFfn program;
      OwnedProgram(std::shared_ptr<metal::MetalBackend> owner, const ops::Linear &linear,
                   std::span<const ops::SwiGluProjections> layers, ops::AneFfn::Shares shares,
                   ops::AneFfn::Rows rows, std::function<bool()> interrupted)
          : backend(std::move(owner)),
            program(*backend, linear, layers, shares, rows, std::move(interrupted), std::nullopt, 32) {}
    };
    const uint64_t programBytes = ops::AneFfn::plannedBytes(layers, shares, 32);
    auto owner = std::make_shared<OwnedProgram>(std::move(backend), linear, layers, shares, rows,
                                                std::move(interrupted));
    if (owner->program.allocatedBytes() > programBytes)
      throw std::invalid_argument("ANE LoRA program exceeded its admission size");
    auto *program = &owner->program;
    result.program = std::shared_ptr<ops::AneFfn>(std::move(owner), program);
  }
  return result;
}

} // namespace splash::model
