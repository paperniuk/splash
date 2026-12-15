#include "model/Qwen4ExpTarget.hpp"

#include "metal/abi/BlockIndexer.h"
#include "model/AdapterExecution.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/NgramEmbedding.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#ifdef SPLASH_PLE_CAPTURE
#include "model/PleCapture.hpp"
#endif
#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <variant>
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
#include <cstdlib>
#include <cstring>
#include <memory>
#include <filesystem>
#include <fstream>
#endif

#if defined(SPLASH_MOE_EXPERT_REFERENCE) || defined(SPLASH_MOE_SELECTED_PROBE)
namespace splash::ops {
void setMoeReferenceBackend(metal::MetalBackend *);
}
#endif
#ifdef SPLASH_MOE_SELECTED_PROBE
namespace splash::ops {
void setMoeSelectedRequest(std::span<const uint32_t>, const model::AdapterExecutionView *, bool);
}
#endif

namespace splash::model {
namespace {

#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
std::filesystem::path qwen4TraceDir() {
  const char *value = std::getenv("SPLASH_TEST_QWEN4_TRACE_DIR");
  if (!value) return {};
  const std::filesystem::path dir(value);
  if (!dir.is_absolute() || !std::filesystem::is_directory(dir))
    throw std::runtime_error("SPLASH_TEST_QWEN4_TRACE_DIR must be an existing absolute directory");
  return dir;
}
void qwen4TraceWrite(const std::filesystem::path &path, const metal::MetalBuffer &buffer, uint64_t bytes) {
  if (buffer.storage() != metal::BufferStorage::Shared || !buffer.contents() || buffer.sizeBytes() < bytes)
    throw std::runtime_error("Qwen4 trace requires a sufficiently large shared buffer");
  if (std::filesystem::exists(path)) throw std::runtime_error("Qwen4 trace refuses to overwrite a file");
  std::ofstream out(path, std::ios::binary);
  out.write(static_cast<const char *>(buffer.contents()), static_cast<std::streamsize>(bytes));
  out.close();
  if (!out) throw std::runtime_error("cannot write Qwen4 trace");
}
#endif

ops::HyperShape hyperShape(const QwenTargetGeometry &g) { return {g.hiddenSize, g.hyperConnections, g.hyperRank}; }
ops::NgramShape ngramShape(const QwenTargetGeometry &g) {
  return {g.hiddenSize, g.hyperConnections, g.pleConvolutionTaps, g.pleNgram};
}

// Full Flash projections keep the whole-batch dispatch when absent.
// Selected runs use padded adapter-owned staging in bounded row chunks.
void addFlashPrefillProjection(metal::CommandGraph &graph, const ops::Linear &linear,
                               const ops::Projection &base, metal::MetalBuffer input,
                               metal::MetalBuffer output, metal::MetalBuffer stagedInput,
                               metal::MetalBuffer stagedOutput, ops::LinearScratch scratch,
                               std::span<const QwenTargetPrefillSequence> sequences, uint32_t rows,
                               uint32_t layer, PeftProjection kind) {
  const auto selected = [&](const QwenTargetPrefillSequence &sequence) {
    const auto *adapter = sequence.request.adapter;
    return adapter ? adapter->findFlashOverride({layer, kind, 0}) : nullptr;
  };
  if (std::ranges::none_of(sequences, [&](const auto &sequence) { return selected(sequence); })) {
    linear.add(graph, {.input = input, .output = output, .scratch = scratch},
               base, linear.plan(base, rows));
    return;
  }
  for (size_t first = 0; first < sequences.size();) {
    const ops::Projection *full = selected(sequences[first]);
    const uint32_t begin = sequences[first].rowBegin;
    uint32_t end = begin + sequences[first].rows;
    size_t next = first + 1;
    while (next < sequences.size() && sequences[next].rowBegin == end &&
           selected(sequences[next]) == full) {
      end += sequences[next].rows;
      ++next;
    }
    const ops::Projection &weight = full ? *full : base;
    for (uint32_t row = begin; row < end; row += 128) {
      const uint32_t count = std::min(128u, end - row);
      ops::RowCopy::add(graph, input, {row, base.inputSize, 0}, stagedInput,
                        {0, base.inputSize, 0}, count, base.inputSize);
      linear.add(graph, {.input = stagedInput, .output = stagedOutput, .scratch = scratch},
                 weight, linear.plan(weight, count, ops::LinearEpilogue::None, nullptr, rows));
      ops::RowCopy::add(graph, stagedOutput, {0, base.outputSize, 0}, output,
                        {row, base.outputSize, 0}, count, base.outputSize);
    }
    first = next;
  }
}

// The QSA indexer's fp32 query and key projections of `rows` rows, one float
// segment each (Qwen4Exp.cpp readIndexer), each on the float tile of its own
// width: in one dispatch when the two take the same tile.
void addIndexerProjections(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                           const Qwen4IndexerWeights &indexer, metal::MetalBuffer query, metal::MetalBuffer key,
                           uint32_t rows, uint32_t layer,
                           std::span<const ops::MoeAdapterRange> adapters) {
  const auto baseSegment = [&](const ops::Projection &weights) -> const ops::QuantizedSegment & {
    const auto &segments = weights.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat())
      throw std::invalid_argument("the QSA indexer projections are single float segments");
    return segments.front();
  };
  const auto &baseQuery = baseSegment(indexer.query), &baseKey = baseSegment(indexer.key);
  const auto projectRows = [&](uint32_t begin, uint32_t end, const AdapterExecutionView *adapter) {
    if (begin == end) return;
    const auto selected = [&](PeftProjection projection, const ops::QuantizedSegment &base)
        -> const ops::QuantizedSegment & {
      const auto *saved = adapter ? adapter->findIndexerOverride({layer, projection, 0}) : nullptr;
      return saved ? *saved : base;
    };
    const auto &q = selected(PeftProjection::QsaQuery, baseQuery);
    const auto &k = selected(PeftProjection::QsaKey, baseKey);
    const std::array<ops::FloatProjection, 2> projections{
        ops::FloatProjection{&q, query, indexer.query.outputSize, 0,
                             linear.ggufFloatTile(end - begin, q.outputSize, q.formatId)},
        ops::FloatProjection{&k, key, indexer.key.outputSize, 0,
                             linear.ggufFloatTile(end - begin, k.outputSize, k.formatId)}};
    ops::addGgufFloat(graph, input, projections, end - begin, ops::FloatOutput::Float32, begin);
  };
  const bool hasFullIndexer = std::ranges::any_of(adapters, [&](const ops::MoeAdapterRange &range) {
    return range.adapter && (range.adapter->findIndexerOverride({layer, PeftProjection::QsaQuery, 0}) ||
                             range.adapter->findIndexerOverride({layer, PeftProjection::QsaKey, 0}));
  });
  if (!hasFullIndexer) {
    projectRows(0, rows, nullptr);
    return;
  }
  uint32_t cursor = 0;
  for (const ops::MoeAdapterRange &range : adapters) {
    if (range.rowBegin < cursor || range.rowBegin >= range.rowEnd || range.rowEnd > rows)
      throw std::invalid_argument("invalid or overlapping QSA indexer adapter row range");
    projectRows(cursor, range.rowBegin, nullptr);
    projectRows(range.rowBegin, range.rowEnd, range.adapter);
    cursor = range.rowEnd;
  }
  projectRows(cursor, rows, nullptr);
}

void addIndexerLoRA(metal::CommandGraph &graph, metal::MetalBuffer input,
                    metal::MetalBuffer query, metal::MetalBuffer key, uint32_t layer,
                    uint32_t hidden, uint32_t queryWidth, uint32_t keyWidth,
                    std::span<const ops::MoeAdapterRange> adapters) {
  for (const ops::MoeAdapterRange &range : adapters) {
    if (!range.adapter) continue;
    for (const auto &[projection, output, width] :
         {std::tuple{PeftProjection::QsaQuery, query, queryWidth},
          std::tuple{PeftProjection::QsaKey, key, keyWidth}}) {
      const ops::LoRAMatrices *pair = range.adapter->find({layer, projection, 0});
      if (pair) ops::addLoRAFloatOutput(graph, input, *pair, output, range.adapter->scratch(),
                                        range.rowBegin, range.rowEnd, hidden, width);
    }
  }
}

// A prompt chunk's rows as its layout holds them
// (QwenTargetPrefillBuffers::laneRows): its sequences' `rows` rows, each at
// most the longest's.
ops::LayoutRows promptRows(std::span<const QwenTargetPrefillSequence> sequences, uint32_t rows) {
  uint32_t longest = 0;
  for (const QwenTargetPrefillSequence &sequence : sequences) longest = std::max(longest, sequence.rows);
  return {static_cast<uint32_t>(sequences.size()), rows, longest};
}

// Where each attention layer's QSA index sits in the extents of `kv` that
// index tables reach (kv::PageStorage::writeIndexEntries).
std::vector<uint32_t> indexOffsets(const kv::PageStorage &kv, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers; ++layer) result.push_back(kv.indexOffset(layer));
  return result;
}

// The draft's capture of a layer's output: the mean of its output streams,
// `rows` rows from row `sourceRow` of `streams`, into capture slot `slot` of
// the captured hidden rows from row `destinationRow`.
void addStreamCapture(metal::CommandGraph &graph, const QwenTargetGeometry &geometry, uint32_t slot,
                      metal::MetalBuffer streams, metal::MetalBuffer captured, uint32_t destinationRow,
                      uint32_t rows) {
  const uint32_t width = geometry.hiddenSize, capturedWidth = geometry.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("Qwen target capture slot past the captured hidden rows");
  ops::HyperConnection::addStreamMean(graph, std::move(streams), std::move(captured),
                                      {destinationRow, capturedWidth, slot * width}, hyperShape(geometry), rows);
}

} // namespace

Qwen4ExpTarget::Qwen4ExpTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                               metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                               uint32_t prefillChunks)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights),
      steps_(weights, geometry_, backend, prefillChunks) {
  static_assert(Qwen4ExpLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  const LayerLoop loop = weights.layout.loop();
  if (weights.layers.size() != loop.weightLayers || weights.loop.has_value() != weights.layout.looped())
    throw std::invalid_argument("Qwen4 weights do not match their layout's loop");
  for (uint32_t application = 0; application < loop.applications(); ++application)
    applications_.push_back(&weights.layers[loop.weightLayer(application)]);
  requireLayers(applications_.size(),
                static_cast<size_t>(std::ranges::count_if(applications_, [](const Qwen4ExpLayerWeights *layer) {
                  return std::holds_alternative<QwenAttentionWeights>(layer->mixer);
                })));
  requireSharedAttention();
  requireDraftRows(false, false);
}

QwenTargetScratchBytes Qwen4ExpTarget::allocatedScratchBytes() const noexcept { return steps_.allocatedBytes(); }

std::vector<uint32_t> Qwen4ExpTarget::verifyTableRows(const ops::LaneRows &rows) const {
  return steps_.verifyPleRows(rows);
}

std::vector<metal::MetalBuffer> Qwen4ExpTarget::addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
  if (!qwen4TraceDir().empty() && std::ranges::any_of(chunks, [](const auto &chunk) {
        return !chunk.decode && chunk.rows == 109;
      })) {
    if (chunks.size() != 1 || chunks[0].sequences.size() != 1 || chunks[0].sequences[0].rows != 109 ||
        chunks[0].sequences[0].rowBegin != 0 || chunks[0].sequences[0].request.adapter ||
        geometry_.layers != 40 || geometry_.hiddenSize != 2048 || geometry_.hyperConnections != 4)
      throw std::runtime_error("Qwen4 trace requires one base-only 109-row chunk and 40/2048/4 geometry");
  }
#endif
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  const std::vector<uint32_t> offsets = indexOffsets(kv, geometry_.kvLayout.attentionLayers);
  // The inputs of the chunks' rows are written once, for their first layer.
  const bool begins = !layers.first;
  for (uint32_t index = 0; index < steps.size(); ++index) {
    PrefillStep &step = steps[index];
    planAttention(step);
    step.indexOffsets = offsets;
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      // A decode step's inputs are its lanes' (prepareVerifyLane,
      // addVerifyInput): the QSA blocks a lane's rows may complete from its
      // position.
      step.scratch = steps_.verifyScratch(decodeStorageRows(geometry_.lanes));
      std::array<uint32_t, ExecutionLimits::maximumBatchWidth> positions{};
      for (uint32_t lane = 0; lane < d->step.lanes; ++lane)
        positions[lane] = static_cast<uint32_t>(step.chunks[lane].committed_tokens);
      step.laneBlocks = steps_.verifyBlocks(std::span(positions).first(d->step.lanes));
    } else {
      step.scratch = steps_.prefillScratch(index);
      step.blocks = begins ? steps_.preparePrefill(index, chunks[index]) : steps_.prefillBlocks(index, chunks[index]);
    }
    step.ffn = {.input = step.buffers.normalized,
                .residual = step.scratch.zeros,
                .output = step.scratch.branch,
                .scratch = step.buffers.moe};
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      step.ffn.lanes = d->step.lanes;
      step.ffn.laneRows = step.buffers.laneRows;
      for (uint32_t lane = 0; lane < step.sequences.size(); ++lane)
        step.ffn.adapterOwners[lane] = step.sequences[lane].request.adapter;
    }
  }
  if (begins && !chunks.front().decode) steps_.readAhead(chunks);
  return addPrefillLayers(std::span(steps), *this, layers);
}

bool Qwen4ExpTarget::preservesIndexerInput(const QwenTarget::PrefillStep &step) const {
  return std::ranges::any_of(step.sequences, [&](const auto &sequence) {
    const auto *adapter = sequence.request.adapter;
    return adapter && (adapter->find({step.layer, PeftProjection::QsaQuery, 0}) ||
                       adapter->find({step.layer, PeftProjection::QsaKey, 0}) ||
                       adapter->findIndexerOverride({step.layer, PeftProjection::QsaQuery, 0}) ||
                       adapter->findIndexerOverride({step.layer, PeftProjection::QsaKey, 0}));
  });
}

ops::PreparedInput Qwen4ExpTarget::addMix(PrefillStep &step, const Qwen4HyperWeights &hyper,
                                          metal::MetalBuffer output, bool combines, PeftProjection downTarget,
                                          PeftProjection upTarget, const ops::Projection *next) const {
  const Qwen4Scratch &h = step.scratch;
  const ops::LinearScratch scratch = step.buffers.linearScratch;
  const ops::Linear &linear = this->linear(step);
  const ops::HyperShape hs = hyperShape(geometry_);
  const auto flashWorkspace = [&](PeftProjection projection) -> const AdapterExecutionView * {
    for (const auto &sequence : step.sequences) {
      const auto *adapter = sequence.request.adapter;
      if (adapter && adapter->findFlashOverride({step.layer, projection, 0})) return adapter;
    }
    return nullptr;
  };
  const auto full = [&](PeftProjection projection) {
    return !step.decode && std::ranges::any_of(step.sequences, [&](const auto &sequence) {
      const auto *adapter = sequence.request.adapter;
      return adapter && adapter->findFlashOverride({step.layer, projection, 0});
    });
  };
  const AdapterNorm normKind = downTarget == PeftProjection::HyperAttentionDown ? AdapterNorm::HyperAttention :
                               downTarget == PeftProjection::HyperFfnDown ? AdapterNorm::HyperFfn : AdapterNorm::HyperFinal;
  const AdapterVector injectKind = downTarget == PeftProjection::HyperAttentionDown ? AdapterVector::HyperAttentionInject :
                                   AdapterVector::HyperFfnInject;
  const auto selectedNorm = [&](const AdapterExecutionView *adapter) {
    return adapter ? adapter->findNorm({step.layer, normKind}) : nullptr;
  };
  const auto selectedInject = [&](const AdapterExecutionView *adapter) {
    return adapter && downTarget != PeftProjection::HyperFinalDown ? adapter->findVector({step.layer, injectKind}) : nullptr;
  };
  const bool adaptedNorm = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
    return selectedNorm(sequence.request.adapter) || selectedInject(sequence.request.adapter);
  });
  if (!adaptedNorm) {
    ops::HyperConnection::addNorm(step.graph, h.streams, hyper.norm, hyper.inject, h.normalized, h.weights, hs,
                                  step.rows, operators_.hyperNormTile(step.rows), combines ? h.branch : metal::MetalBuffer{});
  } else {
    // Lane-specific norms cannot use the combined norm kernel. Apply the
    // previous branch once before replacing its injection weights.
    if (combines)
      ops::HyperConnection::addCombine(step.graph, h.streams, h.branch, h.weights, hs, step.rows);
    for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const auto &sequence = step.sequences[lane];
      const auto *norm = selectedNorm(sequence.request.adapter);
      const auto *inject = selectedInject(sequence.request.adapter);
      if (step.decode) {
        ops::HyperConnection::addLaneNorm(step.graph, h.streams, norm ? *norm : hyper.norm,
                                          inject ? *inject : hyper.inject, h.normalized, h.weights,
                                          step.buffers.laneRows, hs, step.rows, lane, step.decode->step.laneCap);
      } else {
        const auto streams = rowsOf<float>(h.streams, sequence.rowBegin, sequence.rows, hs.width());
        const auto normalized = rowsOf<uint16_t>(h.normalized, sequence.rowBegin, sequence.rows, hs.width());
        const auto weights = hyper.inject ? rowsOf<float>(h.weights, sequence.rowBegin, sequence.rows, hs.streams)
                                          : metal::MetalBuffer{};
        ops::HyperConnection::addNorm(step.graph, streams, norm ? *norm : hyper.norm,
                                      inject ? *inject : hyper.inject, normalized, weights, hs, sequence.rows,
                                      operators_.hyperNormTile(sequence.rows));
      }
    }
  }
  const ops::LinearPlan downPlan = linear.plan(hyper.down, step.rows), upPlan = linear.plan(hyper.up, step.rows);
  const bool adaptedDown = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
    const auto *adapter = sequence.request.adapter;
    return adapter && (adapter->find({step.layer, downTarget, 0}) || adapter->findFlashOverride({step.layer, downTarget, 0}));
  });
  const bool lowInDown = !adaptedDown && upPlan.input() == ops::LinearInput::Plain &&
                         ops::Linear::takesHyperLow(downPlan, hyper.down);
  if (step.decode && adaptedDown)
    addDecodeFlashProjection(step, downTarget, hyper.down, h.normalized, h.low);
  else if (full(downTarget)) {
    const auto &workspace = flashWorkspace(downTarget)->decodeProjectionWorkspace();
    const uint64_t inputBytes = uint64_t{256} * hyper.down.inputSize * sizeof(uint16_t);
    const uint64_t outputBytes = uint64_t{256} * hyper.down.outputSize * sizeof(uint16_t);
    addFlashPrefillProjection(step.graph, linear, hyper.down, h.normalized, h.low,
                              backend_.view(workspace, 0, inputBytes), backend_.view(workspace, inputBytes, outputBytes),
                              scratch, step.sequences, step.rows, step.layer, downTarget);
  }
  else
    linear.add(step.graph, {.input = h.normalized, .output = h.low, .scratch = scratch}, hyper.down,
               lowInDown ? linear.plan(hyper.down, step.rows, ops::LinearEpilogue::HyperLow) : downPlan);
  if (!lowInDown) addPrefillLoRA(step, downTarget, h.normalized, geometry_.streamWidth(), h.low, geometry_.hyperRank);
  const bool adaptedUp = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
    const auto *adapter = sequence.request.adapter;
    return adapter && (adapter->find({step.layer, upTarget, 0}) || adapter->findFlashOverride({step.layer, upTarget, 0}));
  });
  const bool adaptedFloatUp = (adaptedNorm || adaptedDown || adaptedUp) &&
      std::ranges::any_of(hyper.up.blocks().segments, [](const auto &segment) { return segment.isFloat(); });
  ops::PreparedInput prepared = lowInDown ? ops::PreparedInput{} :
      ops::HyperConnection::addLow(step.graph, h.low, hs, step.rows, scratch,
                                   adaptedUp || adaptedFloatUp ? ops::LinearInput::Plain : upPlan.input());
  metal::MetalBuffer adapterLow = h.low;
  if (adaptedUp) {
    for (const auto &sequence : step.sequences) {
      const auto *adapter = sequence.request.adapter;
      if (adapter && (adapter->find({step.layer, upTarget, 0}) || adapter->findFlashOverride({step.layer, upTarget, 0}))) {
        adapterLow = adapter->decodeFlashInput();
        ops::RowCopy::add(step.graph, h.low, {0, geometry_.hyperRank, 0}, adapterLow,
                          {0, geometry_.hyperRank, 0}, step.rows, geometry_.hyperRank);
        break;
      }
    }
  }
  if (step.decode && adaptedUp)
    addDecodeFlashProjection(step, upTarget, hyper.up, adapterLow, h.gate);
  else if (full(upTarget)) {
    const auto &workspace = flashWorkspace(upTarget)->decodeProjectionWorkspace();
    const uint64_t inputBytes = uint64_t{256} * hyper.up.inputSize * sizeof(uint16_t);
    const uint64_t outputBytes = uint64_t{256} * hyper.up.outputSize * sizeof(uint16_t);
    addFlashPrefillProjection(step.graph, linear, hyper.up, adapterLow, h.gate,
                              backend_.view(workspace, 0, inputBytes), backend_.view(workspace, inputBytes, outputBytes),
                              scratch, step.sequences, step.rows, step.layer, upTarget);
  }
  else
    linear.add(step.graph, {.input = h.low, .output = h.gate, .scratch = scratch,
                            .prepared = std::move(prepared)}, hyper.up, upPlan);
  addPrefillLoRA(step, upTarget, adapterLow, geometry_.hyperRank, h.gate, geometry_.streamWidth());
  return ops::HyperConnection::addMix(step.graph, h.normalized, h.gate, std::move(output), hs, step.rows, scratch,
                                      next ? linear.plan(*next, step.rows).input() : ops::LinearInput::Plain);
}

void Qwen4ExpTarget::addPrefillBegin(PrefillStep &step) const {
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
  const auto dir = qwen4TraceDir();
  const bool trace = !dir.empty() && !step.decode && step.rows == 109;
  if (trace) {
    const auto embedding = step.buffers.hidden[0];
    const std::vector<uint32_t> tokens(step.sequences[0].tokens.begin(), step.sequences[0].tokens.end());
    if (tokens.size() != 109) throw std::runtime_error("Qwen4 trace token count mismatch");
    step.graph.host([dir, embedding, tokens] {
      qwen4TraceWrite(dir / "base.embedding.bf16", embedding, uint64_t{109} * 2048 * 2);
      const auto path = dir / "base.json";
      if (std::filesystem::exists(path)) throw std::runtime_error("Qwen4 trace metadata already exists");
      std::ofstream out(path);
      out << "{\"layer\":0,\"rows\":109,\"hidden\":2048,\"streams\":4,\"byte_order\":\"little-endian\","
             "\"embedding\":\"bf16[109,2048]\",\"initial_streams\":\"float32[109,4,2048]\","
             "\"hc_normalized\":\"bf16[109,4,2048]\",\"hc_weights\":\"float32[109,4]\","
             "\"hc_mixed\":\"bf16[109,2048]\",\"gdn_branch\":\"bf16[109,2048]\",\"token_ids\":[";
      for (size_t i = 0; i < tokens.size(); ++i) out << (i ? "," : "") << tokens[i];
      out << "]}\n"; out.close();
      if (!out) throw std::runtime_error("cannot write Qwen4 trace metadata");
    });
  }
#endif
  ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams, hyperShape(geometry_),
                                step.rows);
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
  if (trace) {
    const auto streams = step.scratch.streams;
    step.graph.host([dir, streams] { qwen4TraceWrite(dir / "base.initial_streams.f32", streams, uint64_t{109} * 4 * 2048 * 4); });
  }
#endif
}

bool Qwen4ExpTarget::attends(uint32_t index) const {
  return std::holds_alternative<QwenAttentionWeights>(applications_[index]->mixer);
}

bool Qwen4ExpTarget::defersCombine(const PrefillStep &step, uint32_t index) const {
  const bool next = index + 1 < applications_.size();
  const bool readsStreams = next && (applications_[index + 1]->ple || loops(index + 1));
  return step.decode && !readsStreams && (geometry_.draftReadsNextMix || !geometry_.captureSlot(index));
}

void Qwen4ExpTarget::addPle(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const uint32_t rows = step.rows;
  const auto f32Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<float>(buffer, begin, count, width);
  };
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, uint32_t begin, uint32_t count, uint32_t width) {
    return rowsOf<uint16_t>(buffer, begin, count, width);
  };
  const Qwen4ExpLayerWeights &layer = *applications_[index];
  addLoop(step, index);
  if (layer.ple) {
    const Qwen4PleWeights &ple = *layer.ple;
    const ops::NgramShape ps = ngramShape(geometry_);
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
    const auto traceDir = qwen4TraceDir();
    const bool tracePle = !traceDir.empty() && !step.decode && rows == 109 && index == geometry_.pleLayer;
    if (tracePle) {
      if (index != 1 || step.sequences.size() != 1 || step.sequences[0].request.adapter ||
          !step.readRows.empty() || geometry_.pleWidth() != 2048 || ps.width() != 8192)
        throw std::runtime_error("Qwen4 PLE trace requires the first PLE layer of the 109-row base fixture");
      const auto streams = h.streams;
      step.graph.host([traceDir, streams] {
        qwen4TraceWrite(traceDir / "base.ple_input.f32", streams, uint64_t{109} * 8192 * 4);
        const auto path = traceDir / "base.ple.json";
        if (std::filesystem::exists(path)) throw std::runtime_error("Qwen4 PLE metadata already exists");
        std::ofstream out(path);
        out << "{\"layer\":1,\"rows\":109,\"token_ids_source\":\"base.json\","
               "\"byte_order\":\"little-endian\",\"input\":\"float32[109,4,2048]\","
               "\"gathered\":\"bf16[109,2048]\",\"key\":\"bf16[109,4,2048]\","
               "\"value\":\"bf16[109,2048]\",\"gated\":\"float32[109,4,2048]\","
               "\"conv_input\":\"bf16[109,4,2048]\",\"output\":\"float32[109,4,2048]\"}\n";
        out.close();
        if (!out) throw std::runtime_error("cannot write Qwen4 PLE trace metadata");
      });
    }
#endif
    const ops::Linear &linear = this->linear(step);
    addPleGather(step.graph, h, rows * geometry_.pleHeads());
    const auto full = [&](PeftProjection projection) {
      return !step.decode && std::ranges::any_of(step.sequences, [&](const auto &sequence) {
        const auto *adapter = sequence.request.adapter;
        return adapter && adapter->findFlashOverride({index, projection, 0});
      });
    };
    const auto flashWorkspace = [&](PeftProjection projection) -> const AdapterExecutionView * {
      for (const auto &sequence : step.sequences) {
        const auto *adapter = sequence.request.adapter;
        if (adapter && adapter->findFlashOverride({index, projection, 0})) return adapter;
      }
      return nullptr;
    };
    const AdapterExecutionView *keyOwner = nullptr;
    for (const auto &sequence : step.sequences) {
      const auto *adapter = sequence.request.adapter;
      if (adapter && (adapter->find({index, PeftProjection::PleKey, 0}) ||
                      adapter->findFlashOverride({index, PeftProjection::PleKey, 0}))) {
        keyOwner = adapter;
        break;
      }
    }
    const auto keyOutput = keyOwner ? keyOwner->decodeFlashOutput() : h.gate;
    if (step.decode)
      addDecodeFlashProjection(step, PeftProjection::PleKey, ple.key, h.pleRows, keyOutput);
    else if (full(PeftProjection::PleKey)) {
      const auto &workspace = flashWorkspace(PeftProjection::PleKey)->decodeProjectionWorkspace();
      const uint64_t inputBytes = uint64_t{256} * ple.key.inputSize * sizeof(uint16_t);
      const uint64_t outputBytes = uint64_t{256} * ple.key.outputSize * sizeof(uint16_t);
      addFlashPrefillProjection(step.graph, linear, ple.key, h.pleRows, keyOutput,
                                backend_.view(workspace, 0, inputBytes), backend_.view(workspace, inputBytes, outputBytes),
                                b.linearScratch, step.sequences, rows, index, PeftProjection::PleKey);
    }
    else
      linear.addProjection(step.graph, h.pleRows, ple.key, keyOutput, rows, b.linearScratch);
    addPrefillLoRA(step, PeftProjection::PleKey, h.pleRows, geometry_.pleWidth(),
                   keyOutput, geometry_.streamWidth());
    if (keyOwner)
      ops::RowCopy::add(step.graph, keyOutput, {0, geometry_.streamWidth(), 0}, h.gate,
                        {0, geometry_.streamWidth(), 0}, rows, geometry_.streamWidth());
    if (step.decode)
      addDecodeFlashProjection(step, PeftProjection::PleValue, ple.value, h.pleRows, h.pleValue);
    else if (full(PeftProjection::PleValue)) {
      const auto &workspace = flashWorkspace(PeftProjection::PleValue)->decodeProjectionWorkspace();
      const uint64_t inputBytes = uint64_t{256} * ple.value.inputSize * sizeof(uint16_t);
      const uint64_t outputBytes = uint64_t{256} * ple.value.outputSize * sizeof(uint16_t);
      addFlashPrefillProjection(step.graph, linear, ple.value, h.pleRows, h.pleValue,
                                backend_.view(workspace, 0, inputBytes), backend_.view(workspace, inputBytes, outputBytes),
                                b.linearScratch, step.sequences, rows, index, PeftProjection::PleValue);
    }
    else
      linear.addProjection(step.graph, h.pleRows, ple.value, h.pleValue, rows, b.linearScratch);
    addPrefillLoRA(step, PeftProjection::PleValue, h.pleRows, geometry_.pleWidth(),
                   h.pleValue, geometry_.hiddenSize);
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
    if (tracePle) {
      const auto gathered = h.pleRows, key = h.gate, value = h.pleValue;
      step.graph.host([traceDir, gathered, key, value] {
        qwen4TraceWrite(traceDir / "base.ple_gathered.bf16", gathered, uint64_t{109} * 2048 * 2);
        qwen4TraceWrite(traceDir / "base.ple_key.bf16", key, uint64_t{109} * 8192 * 2);
        qwen4TraceWrite(traceDir / "base.ple_value.bf16", value, uint64_t{109} * 2048 * 2);
      });
    }
#endif
    const bool adaptedGate = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
      const auto *adapter = sequence.request.adapter;
      return adapter && (adapter->findNorm({index, AdapterNorm::PleKey}) ||
                         adapter->findNorm({index, AdapterNorm::PleQuery}) ||
                         adapter->findNorm({index, AdapterNorm::PleConvolution}));
    });
    if (!adaptedGate) {
      ops::NgramEmbedding::addGate(step.graph, h.gate, h.pleValue, h.streams, ple.keyNorm, ple.queryNorm,
                                   ple.convolutionNorm, h.pleGated, h.pleConvolution, ps, rows);
    } else for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const auto &sequence = step.sequences[lane];
      const auto *adapter = sequence.request.adapter;
      const auto select = [&](AdapterNorm kind, const ops::NormWeights &base) -> const ops::NormWeights & {
        const auto *saved = adapter ? adapter->findNorm({index, kind}) : nullptr;
        return saved ? *saved : base;
      };
      const auto &keyNorm = select(AdapterNorm::PleKey, ple.keyNorm);
      const auto &queryNorm = select(AdapterNorm::PleQuery, ple.queryNorm);
      const auto &convolutionNorm = select(AdapterNorm::PleConvolution, ple.convolutionNorm);
      if (step.decode) {
        ops::NgramEmbedding::addGate(step.graph, h.gate, h.pleValue, h.streams, keyNorm, queryNorm,
                                     convolutionNorm, h.pleGated, h.pleConvolution, ps, rows,
                                     b.laneRows, lane, step.decode->step.laneCap);
      } else {
        ops::NgramEmbedding::addGate(step.graph, u16Rows(h.gate, sequence.rowBegin, sequence.rows, ps.width()),
                                     u16Rows(h.pleValue, sequence.rowBegin, sequence.rows, ps.hidden),
                                     f32Rows(h.streams, sequence.rowBegin, sequence.rows, ps.width()),
                                     keyNorm, queryNorm, convolutionNorm,
                                     f32Rows(h.pleGated, sequence.rowBegin, sequence.rows, ps.width()),
                                     u16Rows(h.pleConvolution, sequence.rowBegin, sequence.rows, ps.width()),
                                     ps, sequence.rows);
      }
    }
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
    if (tracePle) {
      const auto gated = h.pleGated, conv = h.pleConvolution;
      step.graph.host([traceDir, gated, conv] {
        qwen4TraceWrite(traceDir / "base.ple_gated.f32", gated, uint64_t{109} * 8192 * 4);
        qwen4TraceWrite(traceDir / "base.ple_conv_input.bf16", conv, uint64_t{109} * 8192 * 2);
      });
    }
#endif
    // Every sequence's rows after its history in one dispatch, by the step's
    // layout: a prompt sequence's in order, writing its history after them
    // (and a state captured inside the command the history after its row),
    // a decode lane's each along its path of the lane's tree, whose commit
    // writes the history after the path it accepts.
    std::vector<metal::MetalBuffer> historyIn, historyOut;
    ops::LayoutRows layoutRows;
    metal::MetalBuffer tree;
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      historyIn.push_back(sequence.auxiliaryIn);
      if (!step.decode) historyOut.push_back(sequence.auxiliaryOut);
    }
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      layoutRows = {d->step.lanes, d->step.rows, d->step.laneCap};
      tree = d->tree;
    } else {
      layoutRows = promptRows(step.sequences, rows);
    }
    const bool adaptedConvolution = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
      return sequence.request.adapter && sequence.request.adapter->findVector({index, AdapterVector::PleConvolution});
    });
    if (!adaptedConvolution) {
      ops::NgramEmbedding::addConvolution(step.graph, u16Rows(h.pleConvolution, 0, rows, ps.width()), historyIn,
                                          historyOut, ple.convolution, f32Rows(h.pleGated, 0, rows, ps.width()),
                                          f32Rows(h.streams, 0, rows, ps.width()), ps, b.laneRows, layoutRows, tree);
    } else for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const auto *adapter = step.sequences[lane].request.adapter;
      const auto *saved = adapter ? adapter->findVector({index, AdapterVector::PleConvolution}) : nullptr;
      ops::NgramEmbedding::addConvolution(step.graph, u16Rows(h.pleConvolution, 0, rows, ps.width()), historyIn,
                                          historyOut, saved ? *saved : ple.convolution,
                                          f32Rows(h.pleGated, 0, rows, ps.width()),
                                          f32Rows(h.streams, 0, rows, ps.width()), ps, b.laneRows, layoutRows,
                                          tree, lane, 1);
    }
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
    if (tracePle) {
      const auto streams = h.streams;
      step.graph.host([traceDir, streams] {
        qwen4TraceWrite(traceDir / "base.ple_output.f32", streams, uint64_t{109} * 8192 * 4);
      });
    }
#endif
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        addCaptureHistory(step.graph, h, sequence.rowBegin, sequence.auxiliaryIn, capture);
  }
}

void Qwen4ExpTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  step.layer = weights_.layout.loop().weightLayer(index);
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const uint32_t rows = step.rows;
  const Qwen4ExpLayerWeights &layer = *applications_[index];
  addPle(step, index);
  std::visit(
      [&](const auto &mixer) {
        const ops::PreparedInput input = addMix(step, layer.mixerHyper, b.normalized,
            index && defersCombine(step, index - 1), PeftProjection::HyperAttentionDown, PeftProjection::HyperAttentionUp,
            preservesIndexerInput(step) ? nullptr : &mixer.inputProjection);
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
        if (const auto dir = qwen4TraceDir(); !dir.empty() && index == 0 && !step.decode && rows == 109) {
          if (!step.readRows.empty()) throw std::runtime_error("Qwen4 trace does not support readRows");
          const auto normalized = h.normalized, weights = h.weights, mixed = b.normalized;
          step.graph.host([dir, normalized, weights, mixed] {
            qwen4TraceWrite(dir / "base.hc_normalized.bf16", normalized, uint64_t{109} * 4 * 2048 * 2);
            qwen4TraceWrite(dir / "base.hc_weights.f32", weights, uint64_t{109} * 4 * 4);
            qwen4TraceWrite(dir / "base.hc_mixed.bf16", mixed, uint64_t{109} * 2048 * 2);
          });
        }
#endif
        // Preserve the newer family's next-layer mixed-hidden draft capture.
        if (geometry_.draftReadsNextMix && index) addDraftCapture(step, index - 1, b.normalized);
        if (preservesIndexerInput(step)) {
          for (const auto &sequence : step.sequences) {
            const auto *adapter = sequence.request.adapter;
            if (adapter && (adapter->find({step.layer, PeftProjection::QsaQuery, 0}) ||
                            adapter->find({step.layer, PeftProjection::QsaKey, 0}) ||
                            adapter->findIndexerOverride({step.layer, PeftProjection::QsaQuery, 0}) ||
                            adapter->findIndexerOverride({step.layer, PeftProjection::QsaKey, 0}))) {
              ops::RowCopy::add(step.graph, b.normalized, {0, geometry_.hiddenSize, 0}, adapter->decodeIndexerInput(),
                                {0, geometry_.hiddenSize, 0}, rows, geometry_.hiddenSize);
              break;
            }
          }
        }
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>)
          addPrefillMixer(step, mixer, input, {h.branch, {}});
        else
          addPrefillMixer(step, mixer, input, {h.branch, {}},
                          step.decode ? addDecodeQsa(step, *layer.indexer) : addPrefillQsa(step, *layer.indexer));
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
        if (const auto dir = qwen4TraceDir(); !dir.empty() && index == 0 && !step.decode && rows == 109) {
          if constexpr (!std::is_same_v<std::remove_cvref_t<decltype(mixer)>, QwenGdnWeights>)
            throw std::runtime_error("Qwen4 trace expects GDN layer 0");
          const auto branch = h.branch;
          step.graph.host([dir, branch] { qwen4TraceWrite(dir / "base.gdn_branch.bf16", branch, uint64_t{109} * 2048 * 2); });
        }
#endif
      },
      layer.mixer);
  addMix(step, layer.ffnHyper, b.normalized, true,
         PeftProjection::HyperFfnDown, PeftProjection::HyperFfnUp);
  const auto adapters = moeAdapterRanges(step);
  const bool separateGateUp = std::ranges::any_of(adapters, [&](const auto &range) {
    const auto *expert = range.adapter->expertLayer(step.layer);
    const auto *full = range.adapter->fullExpertLayer(step.layer);
    return (expert && (expert->projectionMask & 3)) || (full && (full->projectionMask & 3));
  });
  ops::MoE::addRouting(step.graph, step.ffn, layer.ffn, *step.moe, separateGateUp, step.layer, adapters);
}

bool Qwen4ExpTarget::loops(uint32_t index) const {
  if (!weights_.loop) return false;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index);
  const auto &mixers = weights_.loop->mixers;
  return loop.isLoopLayer(layer) &&
         (layer == loop.first ||
          (loop.pass(index) && std::ranges::find(mixers, layer, &Qwen4LoopMixer::layer) != mixers.end()));
}

void Qwen4ExpTarget::addLoop(PrefillStep &step, uint32_t index) const {
  if (!loops(index)) return;
  const LayerLoop loop = weights_.layout.loop();
  const uint32_t layer = loop.weightLayer(index), pass = loop.pass(index), rows = step.rows;
  const Qwen4Scratch &h = step.scratch;
  const Qwen4LoopWeights &adapter = *weights_.loop;
  const ops::HyperShape hs = hyperShape(geometry_);
  const uint32_t width = geometry_.streamWidth();
  // The fp32 streams copied bit for bit, two bf16 words a value.
  if (pass == 0) {
    if (layer == loop.first)
      ops::RowCopy::add(step.graph, h.streams, {0, 2 * width, 0}, h.loopAnchor, {0, 2 * width, 0}, rows, 2 * width);
    return;
  }
  const Qwen4LoopPass &gates = adapter.passes[pass - 1];
  if (layer == loop.first) {
    // The entry's projection input: the exit's norm, then the anchor's.
    ops::HyperConnection::addNorm(step.graph, h.streams, adapter.exitNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, 0}, rows, width);
    ops::HyperConnection::addNorm(step.graph, h.loopAnchor, adapter.anchorNorm, {}, h.normalized, {}, hs, rows);
    ops::RowCopy::add(step.graph, h.normalized, {0, width, 0}, h.loopInput, {0, 2 * width, width}, rows, width);
    addLoopProjection(step, h.loopInput, adapter.entryDown, adapter.entryUp);
    ops::HyperConnection::addLoopEntry(step.graph,
                                       {h.streams, h.loopExit, h.loopAnchor, h.loopDelta, adapter.exitNorm,
                                        gates.entry.first, gates.entry.second},
                                       hs, rows);
  }
  const auto mixer = std::ranges::find(adapter.mixers, layer, &Qwen4LoopMixer::layer);
  if (mixer == adapter.mixers.end()) return;
  const Qwen4LoopGates &mixerGates = gates.mixers[static_cast<size_t>(mixer - adapter.mixers.begin())];
  ops::HyperConnection::addNorm(step.graph, h.loopExit, mixer->norm, {}, h.normalized, {}, hs, rows);
  addLoopProjection(step, h.normalized, mixer->down, mixer->up);
  ops::HyperConnection::addLoopMixer(step.graph, h.streams, h.loopDelta, mixerGates.first, mixerGates.second, hs,
                                     rows);
}

void Qwen4ExpTarget::addLoopProjection(PrefillStep &step, metal::MetalBuffer input, const ops::Projection &down,
                                       const ops::Projection &up) const {
  const ops::Linear &linear = this->linear(step);
  const auto segment = [](const ops::Projection &projection) -> const ops::QuantizedSegment & {
    return projection.blocks().segments.front();
  };
  ops::addGgufFloat(step.graph, std::move(input), segment(down), step.scratch.low, step.rows, down.outputSize, 0,
                    ops::FloatOutput::BFloat16, linear.ggufFloatTile(step.rows, down.outputSize, segment(down).formatId));
  ops::addGgufFloat(step.graph, step.scratch.low, segment(up), step.scratch.loopDelta, step.rows, up.outputSize, 0,
                    ops::FloatOutput::Float32, linear.ggufFloatTile(step.rows, up.outputSize, segment(up).formatId));
}

const ops::BlockMoeWeights *Qwen4ExpTarget::moe(uint32_t index) const { return &applications_[index]->ffn; }

void Qwen4ExpTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
#if defined(SPLASH_MOE_EXPERT_REFERENCE) || defined(SPLASH_MOE_SELECTED_PROBE)
  ops::setMoeReferenceBackend(&backend_);
#endif
#ifdef SPLASH_MOE_SELECTED_PROBE
  if (index == 0) {
    const bool single = !step.decode && step.sequences.size() == 1 && step.readRows.empty() &&
                        step.sequences[0].rowBegin == 0 && step.sequences[0].rows == step.rows;
    const auto *request = single ? &step.sequences[0].request : nullptr;
    ops::setMoeSelectedRequest(request ? request->tokens : std::span<const uint32_t>{},
                               request ? request->adapter : nullptr, single);
  }
#endif
  const Qwen4Scratch &h = step.scratch;
  const auto adapters = moeAdapterRanges(step);
#ifdef SPLASH_QWEN4_TRACE_INSTRUMENTATION
  const char *traceValue = std::getenv("SPLASH_TEST_FLASH_MOE_TRACE_DIR");
  if (traceValue && index == 0 && !step.decode && step.rows == 98 && !adapters.empty()) {
    const std::filesystem::path dir(traceValue);
    const auto shape = step.moe->shape();
    if (!dir.is_absolute() || !std::filesystem::is_directory(dir) || step.decode || step.rows != 98 ||
        step.sequences.size() != 1 || !step.readRows.empty() || step.ffn.lanes || adapters.size() != 1 ||
        geometry_.layers != 48 || shape.hiddenSize != 2560 || shape.experts != 512 ||
        shape.expertsPerToken != 10 || shape.sharedSlices != 1 || shape.expertIntermediateSize != 640)
      throw std::runtime_error("Flash MoE trace unexpected geometry or request");
    const auto b = step.ffn;
    const auto w = step.moe->workspace();
    const auto saved = std::make_shared<std::vector<std::vector<char>>>(3);
    const auto captureInput = [dir, b, w, saved](bool verify) {
      const std::array<metal::MetalBuffer, 3> buffers{b.input, b.scratch.selectedExperts, b.scratch.routingWeights};
      const std::array<uint64_t, 3> sizes{uint64_t{98} * 2560 * 2, w.selectedExpertsBytes, w.routingWeightsBytes};
      const std::array<const char *, 3> names{"input.bf16", "selected.u32", "weights.f32"};
      for (size_t i = 0; i != buffers.size(); ++i) {
        if (buffers[i].storage() != metal::BufferStorage::Shared || !buffers[i].contents() || buffers[i].sizeBytes() < sizes[i])
          throw std::runtime_error("Flash MoE trace requires shared input buffers");
        const auto *data = static_cast<const char *>(buffers[i].contents());
        if (!verify) {
          (*saved)[i].assign(data, data + sizes[i]);
          qwen4TraceWrite(dir / names[i], buffers[i], sizes[i]);
        } else if ((*saved)[i].size() != sizes[i] || std::memcmp((*saved)[i].data(), data, sizes[i])) {
          throw std::runtime_error("Flash MoE trace input or routes changed between calls");
        }
      }
    };
    step.graph.host([captureInput] { captureInput(false); });
    ops::MoE::addRouted(step.graph, step.ffn, applications_[index]->ffn, *step.moe, step.layer, {});
    const auto captureResults = [dir, b, w](const char *phase) {
      const std::string prefix(phase);
      qwen4TraceWrite(dir / (prefix + ".grouped_routes.u32"), b.scratch.groupedRoutes, w.groupedRoutesBytes);
      qwen4TraceWrite(dir / (prefix + ".route_rows.u32"), b.scratch.routeRows, w.routeRowsBytes);
      qwen4TraceWrite(dir / (prefix + ".tile_descriptors.bin"), b.scratch.tileDescriptors, w.tileDescriptorsBytes);
      qwen4TraceWrite(dir / (prefix + ".tile_count.bin"), b.scratch.tileCount, w.tileCountBytes);
      qwen4TraceWrite(dir / (prefix + ".intermediate.bf16"), b.scratch.expertIntermediate, w.expertIntermediateBytes);
      qwen4TraceWrite(dir / (prefix + ".expert_output.bf16"), b.scratch.expertOutput, w.expertOutputBytes);
      qwen4TraceWrite(dir / (prefix + ".combined.bf16"), b.output, uint64_t{98} * 2560 * 2);
      qwen4TraceWrite(dir / (prefix + ".residual.bf16"), b.residual, uint64_t{98} * 2560 * 2);
    };
    step.graph.host([captureResults] { captureResults("base"); });
    step.graph.host([captureInput] { captureInput(true); });
    ops::MoE::addRouted(step.graph, step.ffn, applications_[index]->ffn, *step.moe, step.layer, adapters);
    step.graph.host([captureResults] { captureResults("adapted"); });
  } else
#endif
  ops::MoE::addRouted(step.graph, step.ffn, applications_[index]->ffn, *step.moe, step.layer, adapters);
  if (!defersCombine(step, index))
    ops::HyperConnection::addCombine(step.graph, h.streams, h.branch, h.weights, hyperShape(geometry_), step.rows);
  // The draft reads a decode step's every row of the layers it captures: the
  // mean of their streams, unless it reads the next layer's mix
  // (addPrefillLayer).
  if (geometry_.draftReadsNextMix) return;
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(index))
      addStreamCapture(step.graph, geometry_, *slot, h.streams, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
    addStreamCapture(step.graph, geometry_, slot, rowsOf<float>(h.streams, source, rows, geometry_.streamWidth()),
                     step.buffers.captured, destination, rows);
  });
}

// A decode step's head reads every row of the final mix, which takes the
// table the head's plan reads where it runs in one pass (addHead).
metal::MetalBuffer Qwen4ExpTarget::addPrefillEnd(PrefillStep &step) const {
  const bool combines = defersCombine(step, geometry_.layers - 1);
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const ops::Projection *head = step.rows <= ops::kMaximumDecodeTileRows ? &vocabularyProjection() : nullptr;
    step.layer = geometry_.layers;
    const bool adaptedHead = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
      const auto *adapter = sequence.request.adapter;
      return adapter && (adapter->headOverride() || adapter->sparseHeadOverride() ||
                         adapter->find({geometry_.layers, PeftProjection::OutputHead, 0}) ||
                         adapter->findNorm({geometry_.layers, AdapterNorm::Final}));
    });
    const auto prepared = addMix(step, weights_.finalHyper, d->finalHidden, combines,
                                  PeftProjection::HyperFinalDown, PeftProjection::HyperFinalUp,
                                  adaptedHead || activeVocabularySize_ != geometry_.vocabularySize ? nullptr : head);
    if (!adaptedHead && activeVocabularySize_ == geometry_.vocabularySize) {
      addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, prepared);
    } else {
      const ops::NormWeights unused{};
      addNormalizedHead(step.graph, linear(step), unused, d->finalHidden, step.buffers.normalized, d->logits,
                        step.rows, step.buffers.linearScratch, step.buffers.laneRows, d->step.laneCap,
                        step.sequences, false, false);
    }
    return d->finalHidden;
  }
  step.layer = geometry_.layers;
  addMix(step, weights_.finalHyper, step.buffers.hidden[1], combines,
         PeftProjection::HyperFinalDown, PeftProjection::HyperFinalUp);
  return step.buffers.hidden[1];
}

// The indexer projects every sequence's rows in one dispatch, by the chunk's
// layout; then each sequence's QSA is a dispatch of one: it pools the blocks
// its rows complete and keeps the keys of the block they leave open, and
// those of any state captured inside them; a sequence whose rows attend
// sparsely then selects their blocks, its lists after those of the sequences
// before it.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addPrefillQsa(PrefillStep &step,
                                                                const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  metal::MetalBuffer indexerInput = b.normalized;
  if (preservesIndexerInput(step))
    for (const auto &sequence : step.sequences) {
      const auto *adapter = sequence.request.adapter;
      if (adapter && (adapter->find({step.layer, PeftProjection::QsaQuery, 0}) ||
                      adapter->find({step.layer, PeftProjection::QsaKey, 0}) ||
                      adapter->findIndexerOverride({step.layer, PeftProjection::QsaQuery, 0}) ||
                      adapter->findIndexerOverride({step.layer, PeftProjection::QsaKey, 0}))) {
        indexerInput = adapter->decodeIndexerInput();
        break;
      }
    }
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                           uint32_t width) {
    return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
  };
  // A sequence's rows are the whole of the views of them each dispatch takes.
  const auto qsaRows = [&](const QwenTargetPrefillSequence &sequence) {
    return ops::IndexerSequence{sequence.rows,
                                static_cast<uint32_t>(sequence.chunk.committed_tokens),
                                sequence.indexTable,
                                step.indexOffsets[layer],
                                topBlocks,
                                h.maskWords,
                                h.scoreStride,
                                operators_.attentionTile()};
  };
  std::vector<ops::MoeAdapterRange> indexerAdapters;
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    if (sequence.request.adapter)
      indexerAdapters.push_back({sequence.request.adapter, sequence.rowBegin,
                                 sequence.rowBegin + sequence.rows});
  metal::MetalBuffer indexerKey = h.indexerKey;
  for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    if (adapter && (adapter->find({step.layer, PeftProjection::QsaKey, 0}) ||
                    adapter->findIndexerOverride({step.layer, PeftProjection::QsaKey, 0}))) {
      indexerKey = adapter->decodeIndexerKey();
      break;
    }
  }
  addIndexerProjections(step.graph, linear, indexerInput, indexer, h.indexerQuery,
                        indexerKey, step.rows, step.layer, indexerAdapters);
  addIndexerLoRA(step.graph, indexerInput, h.indexerQuery, indexerKey,
                 step.layer, geometry_.hiddenSize, queryWidth, keyWidth, indexerAdapters);
  const auto projectQuery = [&](const ops::NormWeights &norm, uint32_t first, uint32_t count) {
    ops::BlockIndexer::addProject(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                  rowsOf<float>(indexerKey, 0, step.rows, keyWidth), norm,
                                  rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                  rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs),
                                  rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth),
                                  rowsOf<uint16_t>(h.qsaKeys, 0, step.rows, keyWidth), b.laneRows,
                                  promptRows(step.sequences, step.rows), first, count);
  };
  if (std::ranges::none_of(step.sequences, [&](const auto &sequence) {
        return sequence.request.adapter && sequence.request.adapter->findNorm({step.layer, AdapterNorm::IndexerQuery});
      })) projectQuery(indexer.queryNorm, 0, 0);
  else for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
    const auto *adapter = step.sequences[lane].request.adapter;
    const auto *saved = adapter ? adapter->findNorm({step.layer, AdapterNorm::IndexerQuery}) : nullptr;
    projectQuery(saved ? *saved : indexer.queryNorm, lane, 1);
  }
  std::vector<ops::AttentionBlocks> blocks(step.sequences.size());
  std::vector<ops::BlockListRows> sparseRows;
  uint32_t lists = 0;
  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const auto *adapter = sequence.request.adapter;
    const ops::NormWeights *keyNorm = adapter ? adapter->findNorm({step.layer, AdapterNorm::IndexerKey}) : nullptr;
    const metal::MetalBuffer keys = u16Rows(h.qsaKeys, sequence, keyWidth);
    const metal::MetalBuffer pending = steps_.qsaPending(sequence.auxiliaryIn, layer);
    const ops::IndexerSequence rows = qsaRows(sequence);
    ops::BlockIndexer::addPool(step.graph, {step.blocks[index].records, step.blocks[index].count, keys, pending},
                               keyNorm ? *keyNorm : indexer.keyNorm,
                               b.ropeInverseFrequencies, geometry_.ropeScaling.attentionFactor(),
                               rows, operators_.calibration().simdgroupMma);
    ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(sequence.auxiliaryOut, layer),
                                  rows.firstPosition, sequence.rows);
    for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
      ops::BlockIndexer::addPending(step.graph, keys, pending, steps_.qsaPending(capture.auxiliary, layer),
                                    rows.firstPosition, capture.row);
    if (!ops::BlockIndexer::sparse(rows.firstPosition, sequence.rows, topBlocks)) continue;
    ops::BlockIndexer::addSelect(step.graph, u16Rows(h.qsaQueries, sequence, queryWidth), h.qsaScores, h.scoreRows,
                                 rowsOf<uint32_t>(h.qsaMask, sequence.rowBegin, sequence.rows, h.maskWords), rows);
    blocks[index] = {h.qsaLists, h.qsaListCounts, h.listStride, lists};
    sparseRows.push_back({static_cast<uint32_t>(index), sequence.rows, rows.firstPosition, lists});
    lists += step.attention->sequences()[index].tiles();
  }
  if (!sparseRows.empty())
    ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, sparseRows, {b.laneRows, step.rows},
                                       {h.qsaLists, h.qsaListCounts, h.listStride, 0});
  return blocks;
}

void Qwen4ExpTarget::addCaptureHistory(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t rowBegin,
                                       metal::MetalBuffer auxiliaryIn, const QwenTargetStateCapture &capture) const {
  const ops::NgramShape ps = ngramShape(geometry_);
  ops::NgramEmbedding::addHistory(graph, rowsOf<uint16_t>(scratch.pleConvolution, rowBegin, capture.row, ps.width()),
                                  std::move(auxiliaryIn), capture.auxiliary, ps, capture.row);
}

void Qwen4ExpTarget::addInsideCapture(metal::CommandGraph &graph, metal::MetalBuffer auxiliaryIn,
                                      metal::MetalBuffer captured) const {
  addCaptureHistory(graph, steps_.prefillScratch(0), 0, std::move(auxiliaryIn), {.row = 1, .auxiliary = captured});
}

void Qwen4ExpTarget::prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request) {
  steps_.prepareVerifyLane(lane, position, request);
}

void Qwen4ExpTarget::addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const {
  steps_.addVerifyInput(graph, input);
}

// Every lane's QSA in one dispatch of each kernel, over its rows as the
// step lays them out on the device: a row that completes a block keeps the
// block, pooled from its path, as its block key, and a lane's rows select
// from the blocks complete before its anchor and their paths' block keys.
// Once a lane's rows attend sparsely, every lane's attends through its
// list: a lane's rows that keep every block select them all.
std::vector<ops::AttentionBlocks> Qwen4ExpTarget::addDecodeQsa(PrefillStep &step,
                                                               const Qwen4IndexerWeights &indexer) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers &d = *step.decode;
  const Qwen4Scratch &h = step.scratch;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer, topBlocks = weights_.layout.indexerTopBlocks;
  metal::MetalBuffer indexerInput = b.normalized;
  if (preservesIndexerInput(step))
    for (const auto &sequence : step.sequences) {
      const auto *adapter = sequence.request.adapter;
      if (adapter && (adapter->find({step.layer, PeftProjection::QsaQuery, 0}) ||
                      adapter->find({step.layer, PeftProjection::QsaKey, 0}) ||
                      adapter->findIndexerOverride({step.layer, PeftProjection::QsaQuery, 0}) ||
                      adapter->findIndexerOverride({step.layer, PeftProjection::QsaKey, 0}))) {
        indexerInput = adapter->decodeIndexerInput();
        break;
      }
    }
  const uint32_t keyWidth = geometry_.indexerHeadDimension, queryWidth = geometry_.indexerHeads * keyWidth;
  const uint32_t lanes = d.step.lanes, laneCap = d.step.laneCap;
  metal::MetalBuffer indexerKey = h.indexerKey;
  for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    if (adapter && (adapter->find({step.layer, PeftProjection::QsaKey, 0}) ||
                    adapter->findIndexerOverride({step.layer, PeftProjection::QsaKey, 0}))) {
      indexerKey = adapter->decodeIndexerKey();
      break;
    }
  }
  const AdapterExecutionView *savedIndexerOwner = nullptr;
  for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    if (adapter && (adapter->findIndexerOverride({step.layer, PeftProjection::QsaQuery, 0}) ||
                    adapter->findIndexerOverride({step.layer, PeftProjection::QsaKey, 0}))) {
      savedIndexerOwner = adapter;
      break;
    }
  }
  if (!savedIndexerOwner) {
    addIndexerProjections(step.graph, linear, indexerInput, indexer, h.indexerQuery,
                          indexerKey, step.rows, step.layer, {});
  } else {
    const uint64_t inputBytes = uint64_t{laneCap} * geometry_.hiddenSize * sizeof(uint16_t);
    const auto stagedInput = backend_.view(savedIndexerOwner->decodeWorkspace(), 0, inputBytes);
    const uint64_t queryBytes = uint64_t{laneCap} * queryWidth * sizeof(float);
    const uint64_t keyBytes = uint64_t{laneCap} * keyWidth * sizeof(float);
    const auto stagedQuery = backend_.view(savedIndexerOwner->decodeIndexerWorkspace(), 0, queryBytes);
    const auto stagedKey = backend_.view(savedIndexerOwner->decodeIndexerWorkspace(), queryBytes, keyBytes);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const auto *adapter = step.sequences[lane].request.adapter;
      const auto select = [&](PeftProjection kind, const ops::Projection &base) -> const ops::QuantizedSegment & {
        const auto *saved = adapter ? adapter->findIndexerOverride({step.layer, kind, 0}) : nullptr;
        return saved ? *saved : base.blocks().segments.front();
      };
      const auto &query = select(PeftProjection::QsaQuery, indexer.query);
      const auto &key = select(PeftProjection::QsaKey, indexer.key);
      ops::RowCopy::lane(step.graph, indexerInput, stagedInput, b.laneRows, step.rows, lane, laneCap,
                         geometry_.hiddenSize, 0, geometry_.hiddenSize, true);
      const std::array projections{
          ops::FloatProjection{&query, stagedQuery, queryWidth, 0,
                               linear.ggufFloatTile(laneCap, query.outputSize, query.formatId)},
          ops::FloatProjection{&key, stagedKey, keyWidth, 0,
                               linear.ggufFloatTile(laneCap, key.outputSize, key.formatId)}};
      ops::addGgufFloat(step.graph, stagedInput, projections, laneCap, ops::FloatOutput::Float32);
      ops::RowCopy::laneFloat(step.graph, h.indexerQuery, stagedQuery, b.laneRows, step.rows, lane, laneCap,
                              queryWidth, 0, queryWidth, false);
      ops::RowCopy::laneFloat(step.graph, indexerKey, stagedKey, b.laneRows, step.rows, lane, laneCap,
                              keyWidth, 0, keyWidth, false);
    }
  }
  addDecodeLoRAFloat(step, PeftProjection::QsaQuery, indexerInput, geometry_.hiddenSize,
                     h.indexerQuery, queryWidth);
  addDecodeLoRAFloat(step, PeftProjection::QsaKey, indexerInput, geometry_.hiddenSize,
                     indexerKey, keyWidth);
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> indexTables;
  bool sparse = false;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    firstPositions[lane] = step.chunks[lane].committed_tokens;
    indexTables[lane] = step.sequences[lane].indexTable;
    sparse = sparse || ops::BlockIndexer::sparse(firstPositions[lane], laneCap, topBlocks);
  }
  const ops::IndexerTreeRows tree{b.laneRows,
                                  d.tree,
                                  step.rows,
                                  laneCap,
                                  std::span(firstPositions).first(lanes),
                                  {std::span(indexTables).first(lanes), step.indexOffsets[layer]},
                                  topBlocks,
                                  h.maskWords,
                                  h.scoreStride,
                                  operators_.attentionTile()};
  const metal::MetalBuffer queries = rowsOf<uint16_t>(h.qsaQueries, 0, step.rows, queryWidth);
  // The layer's keys and block keys, which the commit reads after the last
  // layer, and each lane's pending keys before the step.
  const metal::MetalBuffer keys = rowsOf<uint16_t>(h.qsaKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  const metal::MetalBuffer blockKeys = rowsOf<uint16_t>(h.qsaBlockKeys, layer * h.keyLayerRows, step.rows, keyWidth);
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> pending;
  for (uint32_t lane = 0; lane < lanes; ++lane) pending[lane] = steps_.qsaPending(step.sequences[lane].auxiliaryIn, layer);
  const auto projectQuery = [&](const ops::NormWeights &norm, uint32_t first, uint32_t count) {
    ops::BlockIndexer::addProject(step.graph, rowsOf<float>(h.indexerQuery, 0, step.rows, queryWidth),
                                  rowsOf<float>(indexerKey, 0, step.rows, keyWidth), norm,
                                  rowsOf<float>(b.ropeCos, 0, step.rows, geometry_.rotaryPairs),
                                  rowsOf<float>(b.ropeSin, 0, step.rows, geometry_.rotaryPairs), queries, keys,
                                  b.laneRows, {lanes, step.rows, laneCap}, first, count);
  };
  const auto poolKeys = [&](const ops::NormWeights &norm, uint32_t first, uint32_t count) {
    ops::BlockIndexer::addTreePool(step.graph,
        {step.laneBlocks.records, std::span(step.laneBlocks.counts).first(lanes),
         step.laneBlocks.laneRecords, keys, std::span(pending).first(lanes)},
        blockKeys, norm, b.ropeInverseFrequencies, geometry_.ropeScaling.attentionFactor(), tree, operators_.calibration().simdgroupMma, first, count);
  };
  const bool adaptedNorm = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
    const auto *adapter = sequence.request.adapter;
    return adapter && (adapter->findNorm({step.layer, AdapterNorm::IndexerQuery}) ||
                       adapter->findNorm({step.layer, AdapterNorm::IndexerKey}));
  });
  if (!adaptedNorm) {
    projectQuery(indexer.queryNorm, 0, 0);
    poolKeys(indexer.keyNorm, 0, 0);
  } else for (uint32_t lane = 0; lane < lanes; ++lane) {
    const auto *adapter = step.sequences[lane].request.adapter;
    const auto *query = adapter ? adapter->findNorm({step.layer, AdapterNorm::IndexerQuery}) : nullptr;
    const auto *key = adapter ? adapter->findNorm({step.layer, AdapterNorm::IndexerKey}) : nullptr;
    projectQuery(query ? *query : indexer.queryNorm, lane, 1);
    poolKeys(key ? *key : indexer.keyNorm, lane, 1);
  }
  if (!sparse) return std::vector<ops::AttentionBlocks>(lanes, {h.qsaLists, h.qsaListCounts, 0, 0});
  const metal::MetalBuffer rowMasks = rowsOf<uint32_t>(h.qsaRowMasks, 0, step.rows, 1);
  const ops::AttentionBlocks lists{h.qsaLists, h.qsaListCounts, h.listStride, 0, {}, {}, rowMasks};
  ops::BlockIndexer::addTreeSelect(step.graph, queries, blockKeys, h.qsaScores,
                                   rowsOf<uint32_t>(h.qsaMask, 0, step.rows, h.maskWords), rowMasks, tree);
  // A lane's tiles at the lane cap take their lists after the lanes before
  // it, as a prompt chunk's sequences' do, a tile past its rows an empty one.
  std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth> laneLists{};
  std::vector<ops::AttentionBlocks> blocks(lanes, lists);
  for (uint32_t lane = 0, list = 0; lane < lanes; ++lane) {
    laneLists[lane] = {lane, laneCap, firstPositions[lane], list};
    blocks[lane].list = list;
    list += step.attention->sequences()[lane].tiles();
  }
  ops::PagedAttention::addBlockLists(step.graph, h.qsaMask, h.maskWords, std::span(laneLists).first(lanes),
                                     {b.laneRows, step.rows}, lists);
  return blocks;
}

void Qwen4ExpTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                                  metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const {
  addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {});
}

void Qwen4ExpTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                    const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  const uint32_t lanes = step.lanes;
  // Every lane's PLE history after its accepted path in one dispatch, from
  // the convolution inputs its verify wrote of its rows, by the step's
  // layout.
  const ops::NgramShape shape = ngramShape(geometry_);
  const ops::LayoutRows rows{lanes, step.rows, step.laneCap};
  const Qwen4Scratch scratch = steps_.verifyScratch(rows.rows);
  ops::NgramEmbedding::addCommit(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, rows.rows, shape.width()),
                                 std::span(buffers.auxiliaryIn).first(lanes),
                                 std::span(buffers.auxiliaryOut).first(lanes), buffers.retainedRows, shape,
                                 buffers.laneRows, rows);
  // Each lane's blocks its accepted path completes into the index, and its
  // QSA pending keys after the path.
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> in, out;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    in[lane] = steps_.qsaPending(buffers.auxiliaryIn[lane], 0, layers);
    out[lane] = steps_.qsaPending(buffers.auxiliaryOut[lane], 0, layers);
  }
  const auto positions = steps_.verifyPositions(lanes);
  ops::BlockIndexer::addCommit(graph, {scratch.qsaKeys, scratch.qsaBlockKeys, layers, scratch.keyLayerRows,
                                       buffers.retainedRows, buffers.laneRows, std::span(positions).first(lanes),
                                       std::span(in).first(lanes), std::span(out).first(lanes),
                                       std::span(buffers.indexTables).first(lanes), buffers.indexLayerBytes});
}

void Qwen4ExpTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                                  const ops::StepRows &step) const {
  QwenTarget::addStateFold(graph, buffers, rows, step);
  // The lane's PLE history and pending keys of every attention layer after
  // its path's first `rows` rows, from the convolution inputs and raw keys
  // its verify wrote of its block, as addStateCommit's dispatches write them
  // where the lane retained exactly those rows.
  const ops::NgramShape shape = ngramShape(geometry_);
  const Qwen4Scratch scratch = steps_.verifyScratch(step.rows);
  ops::NgramEmbedding::addFold(graph, rowsOf<uint16_t>(scratch.pleConvolution, 0, step.rows, shape.width()),
                               buffers.auxiliaryIn, buffers.foldAuxiliary, buffers.retainedRows, shape,
                               buffers.laneRows, step.rows, rows);
  const uint32_t layers = geometry_.kvLayout.attentionLayers;
  const std::array<uint32_t, 1> anchor{buffers.position};
  const std::array<metal::MetalBuffer, 1> in{steps_.qsaPending(buffers.auxiliaryIn, 0, layers)},
      out{steps_.qsaPending(buffers.foldAuxiliary, 0, layers)};
  ops::BlockIndexer::addFold(graph,
                             {.keys = scratch.qsaKeys,
                              .blockKeys = scratch.qsaBlockKeys,
                              .layers = layers,
                              .layerRows = scratch.keyLayerRows,
                              .paths = buffers.retainedRows,
                              .laneRows = buffers.laneRows,
                              .anchors = anchor,
                              .pendingIn = in,
                              .pendingOut = out},
                             rows);
}

void Qwen4ExpTarget::addPleGather(metal::CommandGraph &graph, const Qwen4Scratch &scratch, uint32_t count) const {
  if (!weights_.streamedTable) {
    ops::Embedding::add(graph, scratch.pleIndices, weights_.pleTable, scratch.pleRows, count);
    return;
  }
  // A decode step's stage, whose beside dispatches end here
  // (Qwen4Steps::addVerifyInput).
  graph.joinHost();
  // At most `count` distinct rows, each slot below it: the gather of the
  // table's rows with the staging as a table of `count` rows, so a row's
  // values are computed exactly as from the table.
  const ops::EmbeddingWeights staged{count, geometry_.pleHeadDimension,
                                     ops::StoredRows(scratch.pleStaging, weights_.pleFormat)};
  ops::Embedding::add(graph, scratch.pleSlots, staged, scratch.pleRows, count);
#ifdef SPLASH_PLE_CAPTURE
  const auto gathered = scratch.pleRows;
  graph.host([gathered] { pleCapture::finish(gathered.contents(), gathered.sizeBytes()); });
#endif
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen4ExpWeights &weights) {
  const auto hyper = [&](const Qwen4HyperWeights &mix) {
    geometry.include(mix.down);
    geometry.include(mix.up);
  };
  for (const Qwen4ExpLayerWeights &layer : weights.layers) {
    hyper(layer.mixerHyper);
    hyper(layer.ffnHyper);
    if (layer.indexer) {
      geometry.include(layer.indexer->query);
      geometry.include(layer.indexer->key);
    }
    if (layer.ple) {
      geometry.include(layer.ple->key);
      geometry.include(layer.ple->value);
    }
  }
  hyper(weights.finalHyper);
}

std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen4ExpWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<Qwen4ExpTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen4ExpLayout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t tableRowBytes, bool) {
  return Qwen4Steps::scratchBytes(geometry, tableRowBytes, prefillChunks, layout.looped());
}

// A stage takes a prefill chunk's table rows, pleHeads() for each of its
// rows (Qwen4Steps::preparePrefill), and the read-ahead of the next prefill
// command, a group's chunks at most (Qwen4Steps::readAhead), may have them
// queued or in flight beside a chunk's more.
SparseRowStoreOptions streamedTableRows(const Qwen4ExpLayout &layout) {
  const uint32_t stageRows = ExecutionLimits::prefillTokenBudget * layout.pleHeads();
  return {.prefetchRows = (kPrefillGroupChunks + 1) * stageRows, .stageRows = stageRows};
}

} // namespace splash::model
