#include "model/QwenTarget.hpp"
#include "model/AdapterExecution.hpp"
#ifdef SPLASH_QWEN4_CPU_REFERENCE
#include "tests/engine/qwen4_cpu_oracle.hpp"
#endif
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
#include "tests/engine/AneFirstFfnInstrumentation.hpp"
#include "tests/engine/AneMixerReplay.hpp"
#endif

#include "model/Flint.hpp"
#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/WeightStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Embedding.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"
#include "metal/abi/RowCopy.h"
#include "metal/abi/LoRA.h"
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
#include "metal/abi/VerifyTree.h"
#endif
#include "metal/abi/Gguf.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#endif

#if defined(SPLASH_MOE_EXPERT_REFERENCE) || defined(SPLASH_MOE_SELECTED_PROBE)
namespace splash::ops {
void setMoeReferenceBackend(metal::MetalBackend *);
}
#ifdef SPLASH_MOE_SELECTED_PROBE
namespace splash::ops {
void setMoeSelectedRequest(std::span<const uint32_t>, const model::AdapterExecutionView *, bool);
}
#endif
#endif

namespace splash::model {
namespace {

#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
constexpr uint32_t mixerReplayRows = 256;

uint32_t mixerReplayOffset(const mixer_replay::Record &record, uint32_t position, uint32_t rows) {
  uint32_t offset = 0;
  for (const auto &[first, count] : record.tiles) {
    if (position >= first && position - first <= count && rows <= count - (position - first))
      return offset + position - first;
    offset += count;
  }
  throw std::logic_error("mixer replay tile not captured");
}

void mixerReplayCopy(metal::CommandGraph &graph, metal::MetalBuffer source, uint32_t sourceRow,
                     metal::MetalBuffer destination, uint32_t destinationRow, uint32_t rows, uint32_t width) {
  ops::RowCopy::add(graph, source, {sourceRow, width, 0}, destination, {destinationRow, width, 0}, rows, width);
}

void mixerReplayStateCopy(metal::CommandGraph &graph, metal::MetalBuffer source, metal::MetalBuffer destination) {
  if (source.sizeBytes() != destination.sizeBytes() || source.sizeBytes() % 2)
    throw std::logic_error("mixer replay state size mismatch");
  const auto width = static_cast<uint32_t>(source.sizeBytes() / 2);
  mixerReplayCopy(graph, source, 0, destination, 0, 1, width);
}
#endif

#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
std::filesystem::path moeTraceDirectory() {
  const char *value = std::getenv("SPLASH_TEST_MOE_TRACE_DIR");
  if (!value) return {};
  const std::filesystem::path path(value);
  if (!path.is_absolute() || !std::filesystem::is_directory(path))
    throw std::runtime_error("SPLASH_TEST_MOE_TRACE_DIR must be an existing absolute directory");
  return path;
}

void writeMoeTrace(const std::filesystem::path &path, const metal::MetalBuffer &buffer, uint64_t bytes) {
  if (buffer.storage() != metal::BufferStorage::Shared || !buffer.contents() || buffer.sizeBytes() < bytes)
    throw std::runtime_error("MoE trace needs a sufficiently large shared buffer");
  if (std::filesystem::exists(path)) throw std::runtime_error("MoE trace refuses to overwrite a file");
  std::ofstream out(path, std::ios::binary);
  out.write(static_cast<const char *>(buffer.contents()), static_cast<std::streamsize>(bytes));
  out.close();
  if (!out) throw std::runtime_error("cannot write MoE trace");
}

std::string moeTraceVersion(const AdapterExecutionView *adapter) {
  if (!adapter) return "base";
  const std::string value = adapter->versionId();
  if (value.size() != 64 || value.find_first_not_of("0123456789abcdef") != std::string::npos)
    throw std::runtime_error("invalid MoE trace adapter version");
  return value;
}

// One graph-ordered row from an ordinary BF16 LoRA update. The test binary
// opts in with a directory, layer, projection enum, source package and module.
// Separate server runs are required for different source packages.
void traceProjection(metal::MetalBackend &backend, metal::CommandGraph &graph, const AdapterExecutionView &adapter,
                     uint32_t layer, PeftProjection projection, const ops::LoRAMatrices &weights,
                     metal::MetalBuffer input, uint32_t inputStride, metal::MetalBuffer output,
                     uint32_t outputStride, uint32_t outputOffset, bool decode,
                     metal::MetalBuffer lanes, uint32_t lane, uint32_t rows, uint32_t firstRow,
                     ops::LoRAInputLayout layout, bool after,
                     const std::shared_ptr<bool> &captured) {
  const char *directory = std::getenv("SPLASH_TEST_PROJECTION_TRACE_DIR");
  if (!directory) return;
  const char *layerFilter = std::getenv("SPLASH_TEST_PROJECTION_LAYER");
  const char *projectionFilter = std::getenv("SPLASH_TEST_PROJECTION_KIND");
  const char *source = std::getenv("SPLASH_TEST_PROJECTION_ADAPTER");
  const char *module = std::getenv("SPLASH_TEST_PROJECTION_MODULE");
  if (!layerFilter || !projectionFilter || !source || !module)
    throw std::runtime_error("projection trace requires layer, kind, adapter and module");
  if (std::stoul(layerFilter) != layer || std::stoul(projectionFilter) != static_cast<unsigned>(projection)) return;
  const std::filesystem::path dir(directory), adapterPath(source);
  if (!dir.is_absolute() || !std::filesystem::is_directory(dir) || !adapterPath.is_absolute())
    throw std::runtime_error("projection trace requires absolute existing directory and absolute adapter path");
  if (layout.gdnHeadDimension || layout.gdnKeyHeads || layout.gdnValueHeads ||
      weights.blockDiagonalA != 1 || weights.blockDiagonalB != 1 || weights.bias ||
      weights.baseBias || weights.doraFactor || weights.qaloraGroupSize || weights.arrow)
    throw std::runtime_error("projection trace supports ordinary unpermuted LoRA only");
  const std::string version = moeTraceVersion(&adapter);
  const std::string name = version + (decode ? ".decode" : ".prefill") + "." +
      std::to_string(layer) + "." + std::to_string(static_cast<unsigned>(projection));
  const std::string sourcePath = adapterPath.string(), moduleName(module);
  const auto inputCopy = after ? metal::MetalBuffer{} :
      backend.allocateBuffer(uint64_t{weights.input} * 2, metal::BufferStorage::Shared, "projection trace input");
  const auto outputCopy = backend.allocateBuffer(uint64_t{outputStride} * 2, metal::BufferStorage::Shared,
                                                  "projection trace output");
  if (!after)
    ops::RowCopy::add(graph, input, {0, inputStride, 0}, inputCopy, {0, weights.input, 0}, 1, weights.input);
  ops::RowCopy::add(graph, output, {0, outputStride, 0}, outputCopy, {0, outputStride, 0}, 1, outputStride);
  metal::MetalBuffer laneCopy;
  if (!after && decode) {
    laneCopy = backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "projection trace lane");
    ops::RowCopy::addFloat(graph, lanes, {lane, 2, 0}, laneCopy, {0, 2, 0}, 1, 2);
  }
  graph.host([=] {
    if (!after) {
      if (std::filesystem::exists(dir / (name + ".json"))) return;
      uint32_t row = 0, packedRow = firstRow;
      if (decode) {
        const auto selected = *static_cast<const SplashLaneRows *>(laneCopy.contents());
        if (!selected.rows || selected.first >= rows) return;
        packedRow = selected.first;
      }
      const auto writeRow = [&](const std::string &suffix, const metal::MetalBuffer &buffer, uint64_t bytes) {
        writeMoeTrace(dir / (name + suffix), buffer, bytes);
      };
      writeRow(".input.bf16", inputCopy, uint64_t{weights.input} * 2);
      writeRow(".base.bf16", outputCopy, uint64_t{outputStride} * 2);
      std::ofstream meta(dir / (name + ".json"));
      meta << "{\"cases\":[{\"id\":" << std::quoted(name) << ",\"adapter_path\":" << std::quoted(sourcePath)
           << ",\"module\":" << std::quoted(moduleName) << ",\"input_size\":" << weights.input
           << ",\"output_size\":" << weights.output << ",\"rank\":" << weights.rank
           << ",\"scale\":" << std::setprecision(9) << weights.scale
           << ",\"output_stride\":" << outputStride << ",\"output_offset\":" << outputOffset
           << ",\"input_dtype\":\"BF16\",\"base_dtype\":\"BF16\",\"output_dtype\":\"BF16\""
           << ",\"stage\":" << std::quoted(decode ? "decode" : "prefill")
           << ",\"version\":" << std::quoted(version) << ",\"lane\":" << lane
           << ",\"row\":" << row << ",\"packed_row\":" << packedRow << ",\"input_stride\":" << inputStride
           << ",\"input_file\":" << std::quoted(name + ".input.bf16")
           << ",\"base_file\":" << std::quoted(name + ".base.bf16")
           << ",\"output_file\":" << std::quoted(name + ".output.bf16") << "}]}";
      meta.close();
      if (!meta) throw std::runtime_error("cannot write projection trace metadata");
      *captured = true;
    } else if (*captured) {
      writeMoeTrace(dir / (name + ".output.bf16"), outputCopy, uint64_t{outputStride} * 2);
    }
  });
}
#endif

// A prefill sequence binds every GDN layer's state cells, in and out, and so
// does each state it captures; with auxiliary state, its cells too.
void requirePrefillStates(const QwenTargetGeometry &geometry, const QwenTargetPrefillSequence &sequence) {
  const auto everyLayer = [&](std::span<const metal::MetalBuffer> views) {
    return views.size() == geometry.stateLayout.layers;
  };
  const bool auxiliary = geometry.stateLayout.auxiliaryBytes != 0;
  if (!everyLayer(sequence.convolutionIn) || !everyLayer(sequence.convolutionOut) ||
      !everyLayer(sequence.recurrentIn) || !everyLayer(sequence.recurrentOut) ||
      (auxiliary && (!sequence.auxiliaryIn || !sequence.auxiliaryOut)) ||
      !std::ranges::all_of(sequence.stateCaptures, [&](const QwenTargetStateCapture &capture) {
        return everyLayer(capture.convolution) && everyLayer(capture.recurrent) && (capture.auxiliary || !auxiliary);
      }) ||
      (!sequence.endCodes.empty() && !everyLayer(sequence.endCodes)))
    throw std::invalid_argument("Qwen prefill state layer mismatch");
}

} // namespace

void QwenTarget::addSavedProjection(PrefillStep &step, PeftProjection kind, metal::MetalBuffer input,
                                    metal::MetalBuffer output, uint32_t outputStride, uint32_t outputOffset,
                                    ops::LoRAInputLayout) const {
  const auto find = [&](const AdapterExecutionView *adapter) -> const ops::Projection * {
    if (!adapter) return nullptr;
    if (kind == PeftProjection::AttentionOutput || kind == PeftProjection::GdnOutput)
      return adapter->findOutputOverride({step.layer, kind, 0});
    if (kind == PeftProjection::AttentionQ || kind == PeftProjection::AttentionK || kind == PeftProjection::AttentionV)
      return adapter->findAttentionInputOverride({step.layer, kind, 0});
    return adapter->findGdnInputOverride({step.layer, kind, 0});
  };
  for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
    const auto &sequence = step.sequences[lane];
    const auto *adapter = sequence.request.adapter;
    const auto *saved = find(adapter);
    if (!saved) continue;
    const uint32_t count = step.decode ? step.decode->step.laneCap : std::min(sequence.rows, uint32_t{128});
    const uint32_t passes = step.decode ? 1 : (sequence.rows + count - 1) / count;
    const uint64_t paddedRows = uint64_t{count} + 128u;
    const uint64_t inputBytes = paddedRows * saved->inputSize * 2;
    const uint32_t logicalOutput = (kind == PeftProjection::GdnA || kind == PeftProjection::GdnB)
        ? geometry_.gdnValueHeads : saved->outputSize;
    const uint64_t outputBytes = paddedRows * saved->outputSize * 2;
    const auto &workspace = adapter->decodeProjectionWorkspace();
    const uint64_t requiredBytes = inputBytes + outputBytes;
    if (workspace.sizeBytes() < requiredBytes)
      throw std::logic_error("saved projection workspace is too small");
    const auto stagedInput = backend_.view(workspace, 0, inputBytes);
    const auto stagedOutput = backend_.view(workspace, inputBytes, outputBytes);
    for (uint32_t pass = 0; pass < passes; ++pass) {
      const uint32_t first = pass * count;
      const uint32_t live = step.decode ? count : std::min(count, sequence.rows - first);
      if (step.decode)
        ops::RowCopy::lane(step.graph, input, stagedInput, step.buffers.laneRows, step.rows, lane, live,
                           saved->inputSize, 0, saved->inputSize, true);
      else
        ops::RowCopy::add(step.graph, input, {sequence.rowBegin + first, saved->inputSize, 0}, stagedInput,
                          {0, saved->inputSize, 0}, live, saved->inputSize);
      linear(step).addProjection(step.graph, stagedInput, *saved, stagedOutput, live,
                                 step.buffers.linearScratch, step.rows);
      if (step.decode) {
        metal::MetalBuffer compact = stagedOutput;
        if (logicalOutput != saved->outputSize) {
          compact = stagedInput;
          ops::RowCopy::add(step.graph, stagedOutput, {0, saved->outputSize, 0}, compact,
                            {0, logicalOutput, 0}, live, logicalOutput);
        }
        ops::RowCopy::lane(step.graph, output, compact, step.buffers.laneRows, step.rows, lane, live,
                           outputStride, outputOffset, logicalOutput, false);
      } else
        ops::RowCopy::add(step.graph, stagedOutput, {0, saved->outputSize, 0}, output,
                          {sequence.rowBegin + first, outputStride, outputOffset}, live, logicalOutput);
    }
  }
}

bool QwenTarget::addSelectedInputProjection(PrefillStep &step, const ops::Projection &base,
                                            metal::MetalBuffer input, metal::MetalBuffer output,
                                            std::span<const PeftProjection> kinds,
                                            std::span<const uint32_t> offsets, bool attention) const {
  const auto find = [&](const AdapterExecutionView *adapter, PeftProjection kind) -> const ops::Projection * {
    if (!adapter) return nullptr;
    const PeftKey key{step.layer, kind, 0};
    return attention ? adapter->findAttentionInputOverride(key) : adapter->findGdnInputOverride(key);
  };
  const AdapterExecutionView *workspaceOwner = nullptr;
  for (const auto &sequence : step.sequences) {
    for (const auto kind : kinds) {
      if (find(sequence.request.adapter, kind)) {
        workspaceOwner = sequence.request.adapter;
        break;
      }
    }
    if (workspaceOwner) break;
  }
  if (!workspaceOwner) return false;
  if (offsets.size() != kinds.size() + 1 || offsets.back() > base.outputSize)
    throw std::logic_error("invalid selected input projection slices");
  const ops::QuantizedSegment *unalignedSegment = nullptr;
  for (const auto &sequence : step.sequences) {
    for (const auto &segment : base.blocks().segments) {
      const uint32_t begin = segment.columnOffset, end = begin + segment.outputSize;
      bool replaced = false;
      bool unaligned = false;
      for (uint32_t slice = 0; slice < kinds.size(); ++slice) {
        const uint32_t first = std::max(offsets[slice], begin), last = std::min(offsets[slice + 1], end);
        if (first >= last) continue;
        const auto *saved = find(sequence.request.adapter, kinds[slice]);
        if (saved) {
          replaced = true;
          const uint32_t logicalWidth = last - first;
          if (first != offsets[slice] || last != offsets[slice + 1] ||
              saved->inputSize != base.inputSize || saved->outputSize < logicalWidth)
            return false;
        } else if ((first - begin) % QUANT_TILE_ROWS || (last - first) % QUANT_TILE_ROWS) {
          unaligned = true;
        }
      }
      if (replaced && (unaligned ||
          ((end - begin) % QUANT_TILE_ROWS && kinds.size() == 4 && begin == offsets[2]))) {
        if (unalignedSegment && unalignedSegment != &segment) return false;
        unalignedSegment = &segment;
      }
    }
  }
  if (unalignedSegment) {
    if (attention || kinds.size() != 4 || base.blocks().segments.size() != 3 ||
        base.blocks().segments[0].columnOffset != offsets[0] ||
        base.blocks().segments[0].outputSize != offsets[1] ||
        base.blocks().segments[1].columnOffset != offsets[1] ||
        base.blocks().segments[1].outputSize != offsets[2] - offsets[1] ||
        unalignedSegment->columnOffset != offsets[2] ||
        unalignedSegment->columnOffset + unalignedSegment->outputSize < offsets[4])
      return false;
    const uint32_t capacity = step.decode ? step.decode->step.laneCap : 128;
    const uint64_t paddedRows = uint64_t{capacity} + 128u;
    const uint64_t inputBytes = paddedRows * base.inputSize * sizeof(uint16_t);
    const uint64_t outputBytes = paddedRows * base.outputSize * sizeof(uint16_t);
    const auto &workspace = workspaceOwner->decodeProjectionWorkspace();
    if (workspace.sizeBytes() < inputBytes + 2 * outputBytes)
      throw std::logic_error("selected GDN input projection workspace is too small");
    const auto stagedInput = backend_.view(workspace, 0, inputBytes);
    const auto assembled = backend_.view(workspace, inputBytes, outputBytes);
    const auto stagedOutput = backend_.view(workspace, inputBytes + outputBytes, outputBytes);
    for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const auto &sequence = step.sequences[lane];
      const uint32_t passes = step.decode ? 1 : (sequence.rows + capacity - 1) / capacity;
      for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t firstRow = pass * capacity;
        const uint32_t count = step.decode ? capacity : std::min(capacity, sequence.rows - firstRow);
        if (step.decode)
          ops::RowCopy::lane(step.graph, input, stagedInput, step.buffers.laneRows, step.rows, lane, count,
                             base.inputSize, 0, base.inputSize, true);
        else
          ops::RowCopy::add(step.graph, input, {sequence.rowBegin + firstRow, base.inputSize, 0}, stagedInput,
                            {0, base.inputSize, 0}, count, base.inputSize);
        for (const auto &segment : base.blocks().segments) {
          if (&segment == unalignedSegment) continue;
          const auto kind = segment.columnOffset == offsets[0] ? kinds[0] : kinds[1];
          const auto *saved = find(sequence.request.adapter, kind);
          auto part = segment;
          part.columnOffset = 0;
          ops::Projection original(segment.outputSize, base.inputSize, ops::BlockWeights{{part}});
          original.rotation = base.rotation;
          linear(step).addProjection(step.graph, stagedInput, saved ? *saved : original, stagedOutput, count,
                                     step.buffers.linearScratch, step.rows);
          ops::RowCopy::add(step.graph, stagedOutput, {0, segment.outputSize, 0}, assembled,
                            {0, base.outputSize, segment.columnOffset}, count, segment.outputSize);
        }
        const auto *beta = find(sequence.request.adapter, kinds[2]);
        const auto *alpha = find(sequence.request.adapter, kinds[3]);
        if (!beta || !alpha) {
          auto part = *unalignedSegment;
          part.columnOffset = 0;
          const bool partialFloat = part.isFloat() && (beta || alpha);
          const bool partialPacked = !part.isFloat() && (beta || alpha);
          uint32_t firstColumn = offsets[2];
          uint32_t width = part.outputSize;
          if (partialFloat) {
            const uint32_t slice = beta ? 3 : 2;
            firstColumn = offsets[slice];
            width = offsets[slice + 1] - firstColumn;
            const uint64_t rowBytes = ops::QuantizedSegment::rowBytes(part.formatId, base.inputSize);
            part.plane0 = backend_.view(part.plane0, uint64_t{firstColumn - offsets[2]} * rowBytes,
                                        uint64_t{width} * rowBytes);
            part.outputSize = width;
          }
          auto projectedInput = stagedInput;
          if (partialPacked || (partialFloat && width % 8 == 0)) {
            if (base.rotation) {
              if (base.inputSize % GGUF_ROTATION_BLOCK || base.rotation.signs.sizeBytes() < base.inputSize)
                throw std::invalid_argument("packed GDN projection has invalid input rotation");
              projectedInput = step.buffers.linearScratch.rotated;
              if (projectedInput.sizeBytes() < uint64_t{count} * base.inputSize * sizeof(uint16_t))
                throw std::logic_error("packed GDN projection rotation workspace is too small");
              step.graph.add("gguf_rotate", {stagedInput, base.rotation.signs, projectedInput},
                             GgufRotationParams{base.inputSize},
                             {base.inputSize / GGUF_ROTATION_BLOCK, count, 1}, {GGUF_ROTATION_THREADS, 1, 1});
            }
          }
          if (partialPacked) {
            const uint32_t slice = beta ? 3 : 2;
            firstColumn = offsets[slice];
            width = offsets[slice + 1] - firstColumn;
            step.graph.add("lora_packed_projection",
                           {projectedInput, part.plane0, part.plane1Slot() ? part.plane1Slot() : part.plane0,
                            part.meta ? part.meta : part.plane0, stagedOutput},
                           LoRAPackedProjectionParams{count, base.inputSize, width,
                                                      firstColumn - offsets[2], part.formatId},
                           {width, count, 1}, {128, 1, 1});
          } else if (partialFloat && width % 8 == 0) {
            ops::addGgufFloat(step.graph, projectedInput, part, stagedOutput, count, width, 0,
                              ops::FloatOutput::BFloat16, ops::FloatTile::Simdgroup);
          } else {
            if (partialFloat) {
              part = *unalignedSegment;
              part.columnOffset = 0;
              firstColumn = offsets[2];
              width = part.outputSize;
            }
            ops::Projection original(width, base.inputSize, ops::BlockWeights{{part}});
            original.rotation = base.rotation;
            linear(step).addProjection(step.graph, stagedInput, original, stagedOutput, count,
                                       step.buffers.linearScratch, step.rows);
          }
          for (uint32_t slice = 2; slice < 4; ++slice) {
            if (find(sequence.request.adapter, kinds[slice])) continue;
            ops::RowCopy::add(step.graph, stagedOutput, {0, width, offsets[slice] - firstColumn},
                              assembled, {0, base.outputSize, offsets[slice]}, count,
                              offsets[slice + 1] - offsets[slice]);
          }
        }
        for (uint32_t slice = 2; slice < 4; ++slice) {
          const auto *saved = find(sequence.request.adapter, kinds[slice]);
          if (!saved) continue;
          linear(step).addProjection(step.graph, stagedInput, *saved, stagedOutput, count,
                                     step.buffers.linearScratch, step.rows);
          ops::RowCopy::add(step.graph, stagedOutput, {0, saved->outputSize, 0}, assembled,
                            {0, base.outputSize, offsets[slice]}, count, offsets[slice + 1] - offsets[slice]);
        }
        if (step.decode) {
          ops::RowCopy::add(step.graph, assembled, {0, base.outputSize, 0}, stagedOutput,
                            {0, offsets.back(), 0}, count, offsets.back());
          ops::RowCopy::lane(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, count,
                             base.outputSize, 0, offsets.back(), false);
        } else
          ops::RowCopy::add(step.graph, assembled, {0, base.outputSize, 0}, output,
                            {sequence.rowBegin + firstRow, base.outputSize, 0}, count, offsets.back());
      }
    }
    return true;
  }

  const uint32_t capacity = step.decode ? step.decode->step.laneCap : 128;
  const uint64_t paddedRows = uint64_t{capacity} + 128u;
  const uint64_t inputBytes = paddedRows * base.inputSize * sizeof(uint16_t);
  const auto &workspace = workspaceOwner->decodeProjectionWorkspace();
  const uint64_t outputBytes = paddedRows * base.outputSize * sizeof(uint16_t);
  if (workspace.sizeBytes() < inputBytes + outputBytes)
    throw std::logic_error("selected input projection workspace is too small");
  const auto stagedInput = backend_.view(workspace, 0, inputBytes);
  const auto stagedOutput = backend_.view(workspace, inputBytes, outputBytes);
  for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
    const auto &sequence = step.sequences[lane];
    ops::BlockWeights selected;
    for (const auto &segment : base.blocks().segments) {
      const uint32_t begin = segment.columnOffset;
      const uint32_t end = begin + segment.outputSize;
      bool replaced = false;
      for (uint32_t slice = 0; slice < kinds.size(); ++slice)
        replaced = replaced || (find(sequence.request.adapter, kinds[slice]) &&
                                offsets[slice] < end && offsets[slice + 1] > begin);
      if (!replaced) {
        selected.segments.push_back(segment);
        continue;
      }
      for (uint32_t slice = 0; slice < kinds.size(); ++slice) {
        const uint32_t first = std::max(offsets[slice], begin);
        const uint32_t last = std::min(offsets[slice + 1], end);
        if (first >= last) continue;
        const auto *saved = find(sequence.request.adapter, kinds[slice]);
        if (saved) {
          if (first != offsets[slice] || last != offsets[slice + 1] ||
              saved->inputSize != base.inputSize || saved->outputSize != last - first)
            return false;
          for (auto part : saved->blocks().segments) {
            part.columnOffset += first;
            selected.segments.push_back(std::move(part));
          }
        } else {
          if ((first - begin) % QUANT_TILE_ROWS || (last - first) % QUANT_TILE_ROWS)
            return false;
          auto whole = segment;
          whole.columnOffset = 0;
          ops::Projection part(segment.outputSize, base.inputSize, ops::BlockWeights{{whole}});
          if (first != begin || last != end)
            part = part.rows(backend_, {{first - begin, last - first}});
          auto selectedSegment = part.blocks().segments.front();
          selectedSegment.columnOffset = first;
          selected.segments.push_back(std::move(selectedSegment));
        }
      }
    }
    const uint32_t passes = step.decode ? 1 : (sequence.rows + capacity - 1) / capacity;
    for (uint32_t pass = 0; pass < passes; ++pass) {
      const uint32_t first = pass * capacity;
      const uint32_t count = step.decode ? capacity : std::min(capacity, sequence.rows - first);
      if (step.decode)
        ops::RowCopy::lane(step.graph, input, stagedInput, step.buffers.laneRows, step.rows, lane, count,
                           base.inputSize, 0, base.inputSize, true);
      else
        ops::RowCopy::add(step.graph, input, {sequence.rowBegin + first, base.inputSize, 0}, stagedInput,
                          {0, base.inputSize, 0}, count, base.inputSize);
      for (uint32_t firstSegment = 0; firstSegment < selected.segments.size();) {
        uint32_t lastSegment = firstSegment + 1;
        while (lastSegment < selected.segments.size() && lastSegment - firstSegment < ops::kFusedSegments &&
               selected.segments[lastSegment].isFloat() == selected.segments[firstSegment].isFloat())
          ++lastSegment;
        const uint32_t firstColumn = selected.segments[firstSegment].columnOffset;
        const auto &last = selected.segments[lastSegment - 1];
        const uint32_t width = last.columnOffset + last.outputSize - firstColumn;
        ops::BlockWeights group;
        for (uint32_t segment = firstSegment; segment < lastSegment; ++segment) {
          auto part = selected.segments[segment];
          part.columnOffset -= firstColumn;
          group.segments.push_back(std::move(part));
        }
        ops::Projection projection(width, base.inputSize, std::move(group));
        if (!selected.segments[firstSegment].isFloat()) projection.rotation = base.rotation;
        projection.destination = base.destination;
        linear(step).addProjection(step.graph, stagedInput, projection, stagedOutput, count,
                                   step.buffers.linearScratch, step.rows);
        if (step.decode)
          ops::RowCopy::lane(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, count,
                             base.outputSize, firstColumn, width, false);
        else
          ops::RowCopy::add(step.graph, stagedOutput, {0, width, 0}, output,
                            {sequence.rowBegin + first, base.outputSize, firstColumn}, count, width);
        firstSegment = lastSegment;
      }
    }
  }
  return true;
}

bool QwenTarget::addSelectedOutputProjection(PrefillStep &step, PeftProjection kind, const ops::Projection &base,
                                             metal::MetalBuffer input, metal::MetalBuffer output,
                                             ops::LoRAInputLayout, bool floatOutput) const {
  const PeftKey key{step.layer, kind, 0};
  const auto replacement = [&](const auto &sequence) -> const ops::Projection * {
    const auto *adapter = sequence.request.adapter;
    return adapter ? adapter->findOutputOverride(key) : nullptr;
  };
  const AdapterExecutionView *workspaceOwner = nullptr;
  const ops::Projection *firstSaved = nullptr;
  for (const auto &sequence : step.sequences) {
    if ((firstSaved = replacement(sequence))) {
      workspaceOwner = sequence.request.adapter;
      break;
    }
  }
  if (!workspaceOwner) return false;

  const auto &linear = this->linear(step);
  // With a single saved matrix there is no ownership split to gather or scatter.
  if (floatOutput && std::ranges::all_of(step.sequences, [&](const auto &sequence) {
        return replacement(sequence) == firstSaved;
      })) {
    linear.add(step.graph, {.input = input, .output = output, .scratch = step.buffers.linearScratch},
               *firstSaved, linear.accumulatorPlan(*firstSaved, step.rows));
    return true;
  }

  const uint32_t capacity = step.decode ? step.decode->step.laneCap : 128;
  const uint64_t paddedRows = uint64_t{capacity} + 128u;
  const uint64_t inputBytes = paddedRows * base.inputSize * sizeof(uint16_t);
  const uint64_t outputBytes = paddedRows * base.outputSize * (floatOutput ? sizeof(float) : sizeof(uint16_t));
  const auto &workspace = workspaceOwner->decodeProjectionWorkspace();
  const uint64_t requiredBytes = inputBytes + outputBytes;
  if (workspace.sizeBytes() < requiredBytes)
    throw std::logic_error("selected output projection workspace is too small");
  const auto stagedInput = backend_.view(workspace, 0, inputBytes);
  const auto stagedOutput = backend_.view(workspace, inputBytes, outputBytes);
  for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
    const auto &sequence = step.sequences[lane];
    const auto *saved = replacement(sequence);
    const auto &projection = saved ? *saved : base;
    const uint32_t passes = step.decode ? 1 : (sequence.rows + capacity - 1) / capacity;
    for (uint32_t pass = 0; pass < passes; ++pass) {
      const uint32_t first = pass * capacity;
      const uint32_t count = step.decode ? capacity : std::min(capacity, sequence.rows - first);
      if (step.decode)
        ops::RowCopy::lane(step.graph, input, stagedInput, step.buffers.laneRows, step.rows, lane, count,
                           base.inputSize, 0, base.inputSize, true);
      else
        ops::RowCopy::add(step.graph, input, {sequence.rowBegin + first, base.inputSize, 0}, stagedInput,
                          {0, base.inputSize, 0}, count, base.inputSize);
      if (floatOutput) {
        linear.add(step.graph, {.input = stagedInput, .output = stagedOutput, .scratch = step.buffers.linearScratch},
                   projection, linear.accumulatorPlan(projection, count, step.rows));
        if (step.decode)
          ops::RowCopy::laneFloat(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, count,
                                  base.outputSize, 0, base.outputSize, false);
        else
          ops::RowCopy::addFloat(step.graph, stagedOutput, {0, base.outputSize, 0}, output,
                                 {sequence.rowBegin + first, base.outputSize, 0}, count, base.outputSize);
      } else {
        linear.addProjection(step.graph, stagedInput, projection, stagedOutput, count,
                             step.buffers.linearScratch, step.rows);
        if (step.decode)
          ops::RowCopy::lane(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, count,
                             base.outputSize, 0, base.outputSize, false);
        else
          ops::RowCopy::add(step.graph, stagedOutput, {0, base.outputSize, 0}, output,
                            {sequence.rowBegin + first, base.outputSize, 0}, count, base.outputSize);
      }
    }
  }
  return true;
}

void QwenTarget::addMixerOutputProjectionFloat(PrefillStep &step, PeftProjection kind, const ops::Projection &base,
                                               metal::MetalBuffer input, metal::MetalBuffer output,
                                               const ops::LinearPlan &plan, ops::PreparedInput prepared) const {
  if (!addSelectedOutputProjection(step, kind, base, input, output, {}, true))
    linear(step).add(step.graph, {.input = input, .output = output, .scratch = step.buffers.linearScratch,
                                  .prepared = std::move(prepared)}, base, plan);
}

ops::PreparedInput QwenTarget::addMixerNorm(PrefillStep &step, metal::MetalBuffer input,
                                             const ops::NormWeights &base, ops::LinearInput layout) const {
  const bool overridden = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
    const auto *adapter = sequence.request.adapter;
    return adapter && adapter->findNorm({step.layer, AdapterNorm::MixerInput});
  });
  if (!overridden)
    return ops::Normalization::addRms(step.graph, input, base, step.buffers.normalized, geometry_.hiddenSize,
                                      step.rows, step.buffers.linearScratch, layout);
  if (!step.decode) {
    for (const auto &sequence : step.sequences) {
      const auto *adapter = sequence.request.adapter;
      const auto *saved = adapter ? adapter->findNorm({step.layer, AdapterNorm::MixerInput}) : nullptr;
      ops::Normalization::addRms(step.graph,
          rowsOf<uint16_t>(input, sequence.rowBegin, sequence.rows, geometry_.hiddenSize), saved ? *saved : base,
          rowsOf<uint16_t>(step.buffers.normalized, sequence.rowBegin, sequence.rows, geometry_.hiddenSize),
          geometry_.hiddenSize, sequence.rows);
    }
  } else {
    const AdapterExecutionView *owner = nullptr;
    for (const auto &sequence : step.sequences) {
      const auto *adapter = sequence.request.adapter;
      if (adapter && adapter->findNorm({step.layer, AdapterNorm::MixerInput})) {
        owner = adapter;
        break;
      }
    }
    if (!owner || !owner->decodeWorkspace()) throw std::logic_error("mixer norm has no decode staging");
    const uint32_t capacity = step.decode->step.laneCap, width = geometry_.hiddenSize;
    const uint64_t bytes = uint64_t{capacity} * width * sizeof(uint16_t);
    const auto stagedInput = backend_.view(owner->decodeWorkspace(), 0, bytes);
    const auto stagedOutput = backend_.view(owner->decodeWorkspace(), bytes, bytes);
    for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const auto *adapter = step.sequences[lane].request.adapter;
      const auto *saved = adapter ? adapter->findNorm({step.layer, AdapterNorm::MixerInput}) : nullptr;
      ops::RowCopy::lane(step.graph, input, stagedInput, step.buffers.laneRows, step.rows, lane, capacity,
                         width, 0, width, true);
      ops::Normalization::addRms(step.graph, stagedInput, saved ? *saved : base, stagedOutput, width, capacity);
      ops::RowCopy::lane(step.graph, step.buffers.normalized, stagedOutput, step.buffers.laneRows, step.rows,
                         lane, capacity, width, 0, width, false);
    }
  }
  return {};
}

void QwenTarget::addDecodeFlashProjection(PrefillStep &step, PeftProjection kind, const ops::Projection &base,
                                          metal::MetalBuffer input, metal::MetalBuffer output) const {
  const uint32_t capacity = step.decode->step.laneCap;
  const AdapterExecutionView *owner = nullptr;
  for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    if (adapter && adapter->findFlashOverride({step.layer, kind, 0})) { owner = adapter; break; }
  }
  if (!owner) {
    const auto &linear = this->linear(step);
    linear.add(step.graph, {.input = input, .output = output, .scratch = step.buffers.linearScratch},
               base, linear.plan(base, step.rows));
    return;
  }
  const uint64_t paddedRows = uint64_t{capacity} + 128u;
  const uint64_t inputBytes = paddedRows * base.inputSize * 2;
  const uint64_t outputBytes = paddedRows * base.outputSize * 2;
  const auto &workspace = owner->decodeProjectionWorkspace();
  if (workspace.sizeBytes() < inputBytes + outputBytes)
    throw std::logic_error("saved decode projection workspace is too small");
  const auto stagedInput = backend_.view(workspace, 0, inputBytes);
  const auto stagedOutput = backend_.view(workspace, inputBytes, outputBytes);
  const auto &linear = this->linear(step);
  for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
    const auto *adapter = step.sequences[lane].request.adapter;
    const auto *saved = adapter ? adapter->findFlashOverride({step.layer, kind, 0}) : nullptr;
    const auto &selected = saved ? *saved : base;
    ops::RowCopy::lane(step.graph, input, stagedInput, step.buffers.laneRows, step.rows, lane, capacity,
                       base.inputSize, 0, base.inputSize, true);
    linear.addProjection(step.graph, stagedInput, selected, stagedOutput, capacity,
                         step.buffers.linearScratch, std::max(step.rows, capacity));
    ops::RowCopy::lane(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, capacity,
                       base.outputSize, 0, base.outputSize, false);
  }
}

void QwenTarget::addDecodeLoRAFloat(PrefillStep &step, PeftProjection projection, metal::MetalBuffer input,
                                    uint32_t inputStride, metal::MetalBuffer output, uint32_t outputStride,
                                    ops::LoRAInputLayout layout) const {
  const uint32_t capacity = step.decode->step.laneCap;
  for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
    const auto *adapter = step.sequences[lane].request.adapter;
    const auto *weights = adapter ? adapter->find({step.layer, projection, 0}) : nullptr;
    if (!weights) continue;
    const uint64_t inputBytes = uint64_t{capacity} * weights->input * sizeof(uint16_t);
    const uint64_t outputBytes = uint64_t{capacity} * weights->output * sizeof(float);
    const auto stagedInput = backend_.view(adapter->decodeWorkspace(), 0, inputBytes);
    const auto stagedOutput = backend_.view(adapter->decodeFloatWorkspace(), 0, outputBytes);
    ops::RowCopy::lane(step.graph, input, stagedInput, step.buffers.laneRows, step.rows, lane, capacity,
                       inputStride, 0, weights->input, true);
    ops::RowCopy::laneFloat(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, capacity,
                            outputStride, 0, weights->output, true);
    ops::addLoRAFloatOutput(step.graph, stagedInput, *weights, stagedOutput, adapter->scratch(),
                            0, capacity, weights->input, weights->output, layout);
    ops::RowCopy::laneFloat(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, capacity,
                            outputStride, 0, weights->output, false);
  }
}

void QwenTarget::addOutputLoRAFloat(PrefillStep &step, PeftProjection projection, metal::MetalBuffer input,
                                    uint32_t inputStride, metal::MetalBuffer output, uint32_t outputStride,
                                    ops::LoRAInputLayout layout) const {
  if (step.decode) {
    addDecodeLoRAFloat(step, projection, input, inputStride, output, outputStride, layout);
    return;
  }
  for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    const auto *weights = adapter ? adapter->find({step.layer, projection, 0}) : nullptr;
    if (weights)
      ops::addLoRAFloatOutput(step.graph, input, *weights, output, adapter->scratch(),
                              sequence.rowBegin, sequence.rowBegin + sequence.rows,
                              inputStride, outputStride, layout);
  }
}

void QwenTarget::addPrefillLoRA(PrefillStep &step, PeftProjection projection,
                               metal::MetalBuffer input, uint32_t inputStride,
                               metal::MetalBuffer output, uint32_t outputStride,
                               uint32_t outputOffset, ops::LoRAInputLayout layout) const {
  // Decode rows are compacted by the GPU; sequence.rowBegin is only a host
  // row range for prompt prefill.
  if (step.decode) {
    for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const AdapterExecutionView *adapter = step.sequences[lane].request.adapter;
      if (!adapter) continue;
      const ops::LoRAMatrices *weights = adapter->find({step.layer, projection, 0});
      if (!weights) continue;
      const uint32_t capacity = step.decode->step.laneCap;
      const uint64_t inputBytes = uint64_t{capacity} * weights->input * sizeof(uint16_t);
      const uint64_t outputBytes = uint64_t{capacity} * weights->output * sizeof(uint16_t);
      const auto &workspace = adapter->decodeWorkspace();
      if (workspace.sizeBytes() < inputBytes + outputBytes)
        throw std::logic_error("adapter decode staging is too small");
      const auto stagedInput = backend_.view(workspace, 0, inputBytes);
      const auto stagedOutput = backend_.view(workspace, inputBytes, outputBytes);
      ops::RowCopy::lane(step.graph, input, stagedInput, step.buffers.laneRows, step.rows, lane, capacity,
                         inputStride, 0, weights->input, true);
      ops::RowCopy::lane(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, capacity,
                         outputStride, outputOffset, weights->output, true);
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
      const auto trace = std::getenv("SPLASH_TEST_PROJECTION_TRACE_DIR") ? std::make_shared<bool>(false) : nullptr;
      if (trace) traceProjection(backend_, step.graph, *adapter, step.layer, projection, *weights, stagedInput,
          weights->input, stagedOutput, weights->output, 0, true, step.buffers.laneRows, lane, step.rows, 0,
          layout, false, trace);
#endif
      ops::addLoRA(step.graph, stagedInput, *weights, stagedOutput, adapter->scratch(), capacity,
                   weights->input, weights->output, 0,
                   projection == PeftProjection::GdnOutput && adapter->sourceFormat() == AdapterSourceFormat::Gguf
                       ? ops::LoRAInputLayout{} : layout);
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
      if (trace) traceProjection(backend_, step.graph, *adapter, step.layer, projection, *weights, stagedInput,
          weights->input, stagedOutput, weights->output, 0, true, step.buffers.laneRows, lane, step.rows, 0,
          layout, true, trace);
#endif
      ops::RowCopy::lane(step.graph, output, stagedOutput, step.buffers.laneRows, step.rows, lane, capacity,
                         outputStride, outputOffset, weights->output, false);
    }
    return;
  }
  for (const QwenTargetPrefillSequence &sequence : step.sequences) {
    const AdapterExecutionView *adapter = sequence.request.adapter;
    if (!adapter) continue;
    const ops::LoRAMatrices *weights = adapter->find({step.layer, projection, 0});
    if (!weights) continue;
    const auto inputRows = backend_.view(input, uint64_t{sequence.rowBegin} * inputStride * 2,
                                         uint64_t{sequence.rows} * inputStride * 2);
    const auto outputRows = backend_.view(output, uint64_t{sequence.rowBegin} * outputStride * 2,
                                          uint64_t{sequence.rows} * outputStride * 2);
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
    const auto trace = std::getenv("SPLASH_TEST_PROJECTION_TRACE_DIR") ? std::make_shared<bool>(false) : nullptr;
    if (trace) traceProjection(backend_, step.graph, *adapter, step.layer, projection, *weights, inputRows,
        inputStride, outputRows, outputStride, outputOffset, false, {}, 0, sequence.rows, sequence.rowBegin,
        layout, false, trace);
#endif
    ops::addLoRA(step.graph, inputRows, *weights, outputRows, adapter->scratch(),
                 sequence.rows, inputStride, outputStride, outputOffset,
                 projection == PeftProjection::GdnOutput && adapter->sourceFormat() == AdapterSourceFormat::Gguf
                     ? ops::LoRAInputLayout{} : layout);
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
    if (trace) traceProjection(backend_, step.graph, *adapter, step.layer, projection, *weights, inputRows,
        inputStride, outputRows, outputStride, outputOffset, false, {}, 0, sequence.rows, sequence.rowBegin,
        layout, true, trace);
#endif
  }
}

void QwenTargetGeometry::finish(std::span<const ops::BlockMoeWeights *const> moeBlocks,
                                const ops::Projection &logits) {
  moeRouterFormat = ops::moeRouterFormat(moeBlocks);
  moeInt8Experts = ops::moeInt8Experts(moeBlockShape(), moeBlocks);
  prefillProjections = decodeProjections;
  include(logits);
  // The draft's head over its subset of the vocabulary: a view of the head's
  // rows (DFlashDraft), the head's shape over fewer of them.
  ops::ProjectionShape subset = logits.shape();
  subset.outputSize = draftVocabulary.columns(vocabularySize);
  decodeProjections.push_back(subset);
  for (auto *shapes : {&prefillProjections, &decodeProjections, &gateUpProjections}) {
    std::sort(shapes->begin(), shapes->end());
    shapes->erase(std::unique(shapes->begin(), shapes->end()), shapes->end());
  }
}

void includeDenseFfn(QwenTargetGeometry &geometry, ops::SwiGluProjections ffn) {
  const ops::ProjectionShape gate = ffn.gate->shape(), up = ffn.up->shape();
  if (gate.outputSize != up.outputSize || gate.inputSize != up.inputSize || gate.rotated != up.rotated)
    throw WeightStoreError("fused gate/up projections must have matching shapes");
  geometry.include(*ffn.gate);
  geometry.include(*ffn.up);
  geometry.include(*ffn.down);
  geometry.gateUpProjections.push_back(up);
}

QwenTarget::QwenTarget(const QwenTargetWeightsBase &weights, const QwenTargetGeometry &geometry,
                       metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : weightsBase_(weights), geometry_(geometry), backend_(backend), operators_(operators),
      activeVocabularySize_(geometry.vocabularySize) {
  if (!geometry_.valid()) throw std::invalid_argument("Qwen target weights do not match execution geometry");
}

void QwenTarget::requireSharedAttention() const {
  if (!ops::PagedAttention::compiles(geometry_.attentionQueryHeads, geometry_.kvLayout, geometry_.attentionGate,
                                     geometry_.rotaryPairs))
    throw std::invalid_argument("no attention kernel for the target's output gate and RoPE");
}

void QwenTarget::requireDraftRows(bool inputs, bool normedTokens) const {
  if (geometry_.draftReadsLayerInputs != inputs || geometry_.draftEmbeddingNorm != normedTokens)
    throw std::invalid_argument("the target captures and embeds other rows than its family's drafts read");
}

QwenTarget::~QwenTarget() = default;

void QwenTarget::setOutputVocabulary(uint32_t vocabulary, metal::MetalBuffer headScratch) {
  if (vocabulary < geometry_.vocabularySize ||
      (vocabulary > geometry_.vocabularySize && !headScratch))
    throw std::invalid_argument("target output vocabulary lacks expanded head scratch");
  activeVocabularySize_ = vocabulary;
  headScratch_ = std::move(headScratch);
}

QwenTargetScratchBytes QwenTarget::allocatedScratchBytes() const noexcept { return {}; }

const ops::Projection &QwenTarget::vocabularyProjection() const noexcept {
  return weightsBase_.logitsProjection;
}

void QwenTarget::addInsideCapture(metal::CommandGraph &, metal::MetalBuffer, metal::MetalBuffer) const {}

void QwenTarget::prepareVerifyLane(uint32_t, uint64_t, const QwenTargetRequest &) {}

std::vector<uint32_t> QwenTarget::verifyTableRows(const ops::LaneRows &) const { return {}; }

void QwenTarget::addVerifyInput(metal::CommandGraph &, const QwenVerifyInput &) const {}

void QwenTarget::addEmbedding(metal::CommandGraph &graph,
                              metal::MetalBuffer tokens,
                              metal::MetalBuffer hidden,
                              uint32_t rows,
                              std::span<const ops::MoeAdapterRange> adapters) const {
  const auto addSparse = [&](const ops::MoeAdapterRange &range) {
    const SparseEmbeddingOverride *sparse = range.adapter ? range.adapter->sparseEmbeddingOverride() : nullptr;
    if (sparse)
      ops::Embedding::addSparse(graph, tokens, sparse->rows, sparse->tokenToRow, hidden,
                                range.rowBegin, range.rowEnd, sparse->count,
                                sparse->hidden, sparse->dtype);
  };
  const bool fullOverride = std::any_of(adapters.begin(), adapters.end(), [](const auto &range) {
    return range.adapter && range.adapter->embeddingOverride();
  });
  if (!fullOverride) {
    ops::Embedding::add(graph, tokens, weightsBase_.tokenEmbedding, hidden, rows);
    for (const ops::MoeAdapterRange &range : adapters) {
      if (!range.adapter) continue;
      addSparse(range);
      const auto *pair = range.adapter->find({geometry_.layers, PeftProjection::TokenEmbedding, 0});
      if (pair) ops::Embedding::addLoRA(graph, tokens, *pair, hidden, range.rowBegin, range.rowEnd);
    }
    return;
  }
  const auto tokenRows = [&](uint32_t begin, uint32_t end) {
    return backend_.view(tokens, uint64_t{begin} * sizeof(uint32_t),
                         uint64_t{end - begin} * sizeof(uint32_t));
  };
  const auto hiddenRows = [&](uint32_t begin, uint32_t end) {
    return backend_.view(hidden, uint64_t{begin} * geometry_.hiddenSize * sizeof(uint16_t),
                         uint64_t{end - begin} * geometry_.hiddenSize * sizeof(uint16_t));
  };
  const auto addBase = [&](uint32_t begin, uint32_t end) {
    if (end > begin)
      ops::Embedding::add(graph, tokenRows(begin, end), weightsBase_.tokenEmbedding,
                          hiddenRows(begin, end), end - begin);
  };
  uint32_t cursor = 0;
  for (const ops::MoeAdapterRange &range : adapters) {
    if (range.rowBegin < cursor || range.rowEnd > rows || range.rowEnd <= range.rowBegin)
      throw std::invalid_argument("embedding adapter ranges overlap or exceed the batch");
    addBase(cursor, range.rowBegin);
    const FullEmbeddingOverride *full = range.adapter ? range.adapter->embeddingOverride() : nullptr;
    if (full) {
      if (full->packedFormat != GGUF_FMT_COUNT) {
        const ops::EmbeddingWeights saved(full->vocabulary, full->hidden,
            ops::StoredRows(full->weight, full->packedFormat));
        ops::Embedding::add(graph, tokenRows(range.rowBegin, range.rowEnd), saved,
                            hiddenRows(range.rowBegin, range.rowEnd), range.rowEnd - range.rowBegin);
      } else {
        ops::Embedding::addFull(graph, tokenRows(range.rowBegin, range.rowEnd), full->weight,
                                hiddenRows(range.rowBegin, range.rowEnd), range.rowEnd - range.rowBegin,
                                full->vocabulary, full->hidden, full->dtype);
      }
    } else addBase(range.rowBegin, range.rowEnd);
    if (range.adapter) {
      addSparse(range);
      const auto *pair = range.adapter->find({geometry_.layers, PeftProjection::TokenEmbedding, 0});
      if (pair) ops::Embedding::addLoRA(graph, tokens, *pair, hidden, range.rowBegin, range.rowEnd);
    }
    cursor = range.rowEnd;
  }
  addBase(cursor, rows);
}

void QwenTarget::addDecodeEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                                    metal::MetalBuffer hidden, metal::MetalBuffer laneRows,
                                    ops::StepRows step, std::span<const QwenTargetRequest> owners) const {
  const AdapterExecutionView *fullOwner = nullptr;
  for (const auto &owner : owners)
    if (owner.adapter && owner.adapter->embeddingOverride()) { fullOwner = owner.adapter; break; }
  if (fullOwner) {
    // The device-selected owner decides which table gathers each token.
    // Stage each lane's IDs so an extended token never reaches the base table.
    for (uint32_t lane = 0; lane < owners.size(); ++lane) {
      const auto *adapter = owners[lane].adapter;
      const auto *full = adapter ? adapter->embeddingOverride() : nullptr;
      const auto stagedTokens = fullOwner->decodeEmbeddingTokens();
      const auto stagedHidden = fullOwner->decodeEmbeddingOutput();
      ops::RowCopy::laneTokens(graph, tokens, stagedTokens, laneRows, step.rows, lane, step.laneCap);
      if (full && full->packedFormat == GGUF_FMT_COUNT) {
        ops::Embedding::addFull(graph, stagedTokens, full->weight, stagedHidden, step.laneCap,
                                full->vocabulary, full->hidden, full->dtype);
      } else {
        const ops::EmbeddingWeights selected = full ? ops::EmbeddingWeights(full->vocabulary, full->hidden,
            ops::StoredRows(full->weight, full->packedFormat)) : weightsBase_.tokenEmbedding;
        ops::Embedding::add(graph, stagedTokens, selected, stagedHidden, step.laneCap);
      }
      ops::RowCopy::lane(graph, hidden, stagedHidden, laneRows, step.rows, lane, step.laneCap,
                         geometry_.hiddenSize, 0, geometry_.hiddenSize, false);
    }
  } else {
    addEmbedding(graph, tokens, hidden, step.rows);
  }
  for (uint32_t lane = 0; lane < owners.size(); ++lane) {
    const auto *adapter = owners[lane].adapter;
    if (!adapter) continue;
    const auto *full = adapter->embeddingOverride();
    const auto *sparse = adapter->sparseEmbeddingOverride();
    const auto *pair = adapter->find({geometry_.layers, PeftProjection::TokenEmbedding, 0});
    if (!full && !sparse && !pair) continue;
    const uint64_t hiddenBytes = uint64_t{step.laneCap} * geometry_.hiddenSize * sizeof(uint16_t);
    const uint64_t tokenBytes = uint64_t{step.laneCap} * sizeof(uint32_t);
    const auto &workspace = adapter->decodeWorkspace();
    if (workspace.sizeBytes() < hiddenBytes + tokenBytes)
      throw std::logic_error("embedding decode workspace is too small");
    const auto stagedHidden = backend_.view(workspace, 0, hiddenBytes);
    const auto stagedTokens = backend_.view(workspace, hiddenBytes, tokenBytes);
    ops::RowCopy::laneTokens(graph, tokens, stagedTokens, laneRows, step.rows, lane, step.laneCap);
    ops::RowCopy::lane(graph, hidden, stagedHidden, laneRows, step.rows, lane, step.laneCap,
                       geometry_.hiddenSize, 0, geometry_.hiddenSize, true);
    if (sparse)
      ops::Embedding::addSparse(graph, stagedTokens, sparse->rows, sparse->tokenToRow, stagedHidden,
                                0, step.laneCap, sparse->count, sparse->hidden, sparse->dtype);
    if (pair) ops::Embedding::addLoRA(graph, stagedTokens, *pair, stagedHidden, 0, step.laneCap);
    ops::RowCopy::lane(graph, hidden, stagedHidden, laneRows, step.rows, lane, step.laneCap,
                       geometry_.hiddenSize, 0, geometry_.hiddenSize, false);
  }
}

void QwenTarget::addHeadBatchOwned(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                   metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                   ops::LinearScratch scratch, std::span<const QwenTargetRequest> owners) const {
  const ops::NormWeights *norm = headNorm();
  if (!norm && activeVocabularySize_ == geometry_.vocabularySize &&
      std::ranges::none_of(owners, [](const auto &owner) { return owner.adapter != nullptr; })) {
    addHeadBatch(graph, std::move(hidden), std::move(finalHidden), std::move(logits), rows, scratch);
    return;
  }
  std::vector<QwenTargetPrefillSequence> sequences(owners.size());
  for (uint32_t lane = 0; lane < owners.size(); ++lane) sequences[lane].request = owners[lane];
  const ops::NormWeights unused{};
  addNormalizedHead(graph, operators_.linear(), norm ? *norm : unused, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch, {}, 1, sequences, true, norm != nullptr);
}

void QwenTarget::addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                                   uint32_t rows) const {
  addEmbedding(graph, std::move(tokens), std::move(hidden), rows);
}

void QwenTarget::addStateCommit(metal::CommandGraph &, QwenTargetCommitBuffers buffers,
                                const ops::StepRows &step) const {
  if (!step.lanes || step.lanes > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("invalid Qwen state commit batch");
  if (geometry_.stateLayout.auxiliaryBytes)
    for (uint32_t lane = 0; lane < step.lanes; ++lane)
      if (!buffers.auxiliaryIn[lane] || !buffers.auxiliaryOut[lane])
        throw std::invalid_argument("Qwen state commit lane without its auxiliary state");
}

bool QwenTarget::foldsState() const noexcept { return !geometry_.stateLayout.auxiliaryBytes; }

void QwenTarget::addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                              const ops::StepRows &) const {
  if (!foldsState())
    throw std::logic_error("a target that folds no state captures none in decode");
  if (!geometry_.stateLayout.layers)
    return;
  ops::GDN::addFold(graph,
                    {std::move(buffers.state), std::move(buffers.gdnTape), buffers.stepSlot,
                     std::move(buffers.retainedRows), std::move(buffers.fold)},
                    geometry_.gdnShape(), geometry_.stateLayout.layers, rows, geometry_.stateLayout.strides(),
                    geometry_.stateLayout.cachedRecurrentLayerBytes(), geometry_.stateLayout.cachedCodes);
}

void QwenTarget::requireLayers(size_t layers, size_t attentionLayers) const {
  if (layers != geometry_.layers || attentionLayers != geometry_.kvLayout.attentionLayers)
    throw std::invalid_argument("Qwen target weights do not match execution geometry");
}

void QwenTarget::requireLayerPartition(uint32_t gdnLayers, uint32_t attentionLayers) const {
  if (gdnLayers != geometry_.stateLayout.layers || attentionLayers != geometry_.kvLayout.attentionLayers)
    throw std::logic_error("Qwen target layer partition mismatch");
}

void QwenTarget::requirePrefill(std::span<const QwenTargetPrefillChunk> chunks, const kv::PageStorage &kv,
                                QwenPrefillLayers layers) const {
  if (chunks.empty() || kv.layers().size() != geometry_.kvLayout.attentionLayers || layers.first >= layers.end ||
      layers.end > geometry_.layers)
    throw std::invalid_argument("invalid Qwen prefill");
}

ops::AneFfn *QwenTarget::splitOf(std::span<const QwenTargetPrefillChunk> chunks, QwenPrefillLayers layers,
                                 ops::AneFfn *aneFfn) const {
  uint32_t rows = 0;
  for (const QwenTargetPrefillChunk &chunk : chunks) rows += chunk.rows;
  if (!aneFfn) return nullptr;
  if (layers.first || layers.end != geometry_.layers || chunks.size() > 2 ||
      rows > ExecutionLimits::prefillTokenBudget)
    throw std::invalid_argument("a Qwen prefill the Neural Engine splits runs whole, in its steps' chunks");
  return aneFfn;
}

QwenTarget::PrefillStep QwenTarget::prefillStep(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                                const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                ops::AneFfn *aneFfn) const {
  if (chunk.sequences.empty() || chunk.sequences.size() > ExecutionLimits::maximumBatchWidth || !chunk.rows ||
      chunk.rows > ExecutionLimits::prefillTokenBudget)
    throw std::invalid_argument("invalid Qwen prefill chunk");
  PrefillStep step{graph, chunk.buffers, chunk.sequences, chunk.rows, kv.layers(), spilled};
  step.decode = chunk.decode;
  if (step.decode && (step.decode->step.lanes != chunk.sequences.size() || step.decode->step.rows != chunk.rows))
    throw std::invalid_argument("a Qwen decode step's lanes or rows do not match its chunk");
  for (size_t index = 0; index < chunk.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = chunk.sequences[index];
    // A decode lane's states are the step's (QwenTargetDecodeBuffers).
    if (!step.decode) requirePrefillStates(geometry_, sequence);
    else if (geometry_.stateLayout.auxiliaryBytes && !sequence.auxiliaryIn)
      throw std::invalid_argument("Qwen decode lane without its auxiliary state");
    step.chunks[index] = sequence.chunk;
    if (sequence.pageTables.size() != geometry_.kvLayout.blockPages())
      throw std::invalid_argument("a Qwen prefill sequence's page tables do not match its blocks' pages");
    step.pageTables.resize(sequence.pageTables.size());
    for (size_t page = 0; page < sequence.pageTables.size(); ++page)
      step.pageTables[page][index] = sequence.pageTables[page];
  }
  if (geometry_.ffnKind == QwenFfnKind::SparseMoe)
    step.moe = operators_.moe(geometry_.moeShape(), geometry_.moeRouterFormat, chunk.rows,
                              chunk.decode ? ops::StepKind::Decode : ops::StepKind::Prefill);
  step.aneFfn = aneFfn;
  step.aneLayers = chunk.aneLayers;
  return step;
}

void QwenTarget::planAttention(PrefillStep &step) const {
  const ops::AttentionWorkspace workspace{step.buffers.attentionPartials.sizeBytes(),
                                          step.buffers.attentionStatistics.sizeBytes()};
  const uint64_t pieceWork = step.decode ? 0 : operators_.prefillAttentionPieceWork();
  step.attention.emplace(operators_.attention(step.attentionSequences(), geometry_.attentionQueryHeads,
                                              geometry_.kvLayout, workspace, {}, pieceWork));
  if (const uint32_t window = geometry_.kvLayout.windowTokens)
    step.windowedAttention.emplace(operators_.attention(step.attentionSequences(), geometry_.attentionQueryHeads,
                                                        geometry_.kvLayout, workspace, {.windowTokens = window},
                                                        pieceWork));
}

void QwenTarget::addKvPathCommit(metal::CommandGraph &graph, kv::Layout layout, uint32_t regions, uint32_t extentPages,
                                 std::span<const metal::MetalBuffer> pageTables, std::span<const uint32_t> committed,
                                 uint32_t laneRows, const metal::MetalBuffer &paths) const {
  ops::PagedAttention::addPathCommit(graph, layout, regions, extentPages, pageTables, committed, laneRows, paths);
}

void QwenTarget::planOutputRows(PrefillStep &step, uint32_t index) const {
  step.readRows.clear();
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (!step.decode && !step.graph.preparesAlternates() && referenceEnabled() && referenceAttentionHasOutput(index))
    return;
#endif
  // A decode step reads every row's logits.
  if (step.decode || index + 1 != geometry_.layers || !geometry_.isFullAttentionLayer(index) ||
      geometry_.captureSlot(index) || step.sequences.size() == step.rows ||
      std::ranges::any_of(step.sequences, [&](const auto &sequence) {
        const auto *adapter = sequence.request.adapter;
        return adapter && (adapter->find({index, PeftProjection::AttentionOutput, 0}) ||
                           adapter->findOutputOverride({index, PeftProjection::AttentionOutput, 0}));
      }))
    return;
  for (const QwenTargetPrefillSequence &sequence : step.sequences)
    step.readRows.push_back(sequence.rowBegin + sequence.rows - 1);
  if (step.moe)
    step.moe = operators_.moe(geometry_.moeShape(), geometry_.moeRouterFormat, step.outputRows(), ops::StepKind::Prefill);
}

void QwenTarget::addReadRows(const PrefillStep &step, const metal::MetalBuffer &compact,
                             const metal::MetalBuffer &output) const {
  const uint32_t width = geometry_.hiddenSize;
  for (uint32_t row = 0; row < step.readRows.size(); ++row)
    ops::RowCopy::add(step.graph, compact, {row, width, 0}, output, {step.readRows[row], width, 0}, 1, width);
}

// The mixer reads the normalized rows as its input projection's plan takes
// them (`normalized`, which the norm wrote), and its output projection reads
// the hidden rows as the decode GDN or the attention gate wrote them for its
// plan. A decode step's GDN scans each lane's rows along its tree from the
// lane's state into its tape (ops::GDN::addDecode); a prompt sequence's scans
// its rows in order from its states into theirs, capturing those inside.
void QwenTarget::addPrefillMixer(PrefillStep &step, const QwenGdnWeights &mixer, ops::PreparedInput normalized,
                                 BlockOutput output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.gdnLayer++;
  const AdapterExecutionView *inputOwner = nullptr;
  for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    if (!adapter) continue;
    for (const PeftProjection kind : {PeftProjection::GdnQkv, PeftProjection::GdnZ,
                                      PeftProjection::GdnB, PeftProjection::GdnA})
      if (adapter->find({step.layer, kind, 0}) || adapter->findGdnInputOverride({step.layer, kind, 0})) {
        inputOwner = adapter;
        break;
      }
    if (inputOwner) break;
  }
  metal::MetalBuffer adapterInput = b.normalized;
  if (inputOwner) {
    adapterInput = inputOwner->decodeInputWorkspace();
    ops::RowCopy::add(step.graph, b.normalized, {0, geometry_.hiddenSize, 0}, adapterInput,
                      {0, geometry_.hiddenSize, 0}, step.rows, geometry_.hiddenSize);
  }
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  const bool cpuReference = !step.decode && !step.graph.preparesAlternates() && referenceEnabled();
  const bool referenceQkv = cpuReference && referenceHasProjection(step.layer, "in_proj_qkv");
  const bool referenceZ = cpuReference && referenceHasProjection(step.layer, "in_proj_z");
  const bool referenceB = cpuReference && referenceHasProjection(step.layer, "in_proj_b");
  const bool referenceA = cpuReference && referenceHasProjection(step.layer, "in_proj_a");
  const bool referenceOutput = cpuReference && referenceHasProjection(step.layer, "out_proj");
  metal::MetalBuffer referenceInput, referencePacked;
  if (referenceQkv || referenceZ || referenceB || referenceA) {
    for (const auto &sequence : step.sequences)
      if (sequence.request.adapter) throw std::runtime_error("CPU reference requires a base-only forward");
    referenceInput = backend_.allocateBuffer(uint64_t{step.rows} * geometry_.hiddenSize * sizeof(uint16_t),
                                              metal::BufferStorage::Shared, "reference-gdn-input");
    referencePacked = backend_.allocateBuffer(uint64_t{step.rows} * geometry_.packedGdnWidth * sizeof(uint16_t),
                                               metal::BufferStorage::Shared, "reference-gdn-packed");
    ops::RowCopy::add(step.graph, b.normalized, {0, geometry_.hiddenSize, 0}, referenceInput,
                      {0, geometry_.hiddenSize, 0}, step.rows, geometry_.hiddenSize);
  }
#endif
  const uint32_t savedAb = geometry_.convolutionDimension + geometry_.attentionWidth;
  const std::array gdnKinds{PeftProjection::GdnQkv, PeftProjection::GdnZ,
                            PeftProjection::GdnB, PeftProjection::GdnA};
  const std::array gdnOffsets{0u, geometry_.convolutionDimension, savedAb,
                              savedAb + geometry_.gdnValueHeads, savedAb + 2 * geometry_.gdnValueHeads};
  if (!addSelectedInputProjection(step, mixer.inputProjection, adapterInput, b.gdnPacked,
                                  gdnKinds, gdnOffsets, false)) {
    linear.add(step.graph,
               {.input = b.normalized, .output = b.gdnPacked, .scratch = b.linearScratch,
                .prepared = std::move(normalized)},
               mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));
    for (uint32_t slice = 0; slice < gdnKinds.size(); ++slice)
      addSavedProjection(step, gdnKinds[slice], adapterInput, b.gdnPacked, geometry_.packedGdnWidth,
                         gdnOffsets[slice]);
  }
  addPrefillLoRA(step, PeftProjection::GdnQkv, adapterInput, geometry_.hiddenSize,
                 b.gdnPacked, geometry_.packedGdnWidth);
  addPrefillLoRA(step, PeftProjection::GdnZ, adapterInput, geometry_.hiddenSize,
                 b.gdnPacked, geometry_.packedGdnWidth, geometry_.convolutionDimension);
  const uint32_t ab = geometry_.convolutionDimension + geometry_.attentionWidth;
  addPrefillLoRA(step, PeftProjection::GdnB, adapterInput, geometry_.hiddenSize,
                 b.gdnPacked, geometry_.packedGdnWidth, ab);
  addPrefillLoRA(step, PeftProjection::GdnA, adapterInput, geometry_.hiddenSize,
                 b.gdnPacked, geometry_.packedGdnWidth, ab + geometry_.gdnValueHeads);
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (referenceQkv || referenceZ || referenceB || referenceA) {
    const uint32_t count = step.rows, inputSize = geometry_.hiddenSize, stride = geometry_.packedGdnWidth;
    const uint32_t qkv = geometry_.convolutionDimension, z = geometry_.attentionWidth;
    const uint32_t heads = geometry_.gdnValueHeads, modelLayer = step.layer;
    ops::RowCopy::add(step.graph, b.gdnPacked, {0, stride, 0}, referencePacked, {0, stride, 0}, count, stride);
    step.graph.host([=] {
      auto *input = static_cast<uint16_t *>(referenceInput.contents());
      auto *packed = static_cast<uint16_t *>(referencePacked.contents());
      if (referenceQkv) referenceAttentionUpdate(modelLayer, "in_proj_qkv", input, packed, count, inputSize, qkv, stride, 0);
      if (referenceZ) referenceAttentionUpdate(modelLayer, "in_proj_z", input, packed, count, inputSize, z, stride, qkv);
      if (referenceB) referenceAttentionUpdate(modelLayer, "in_proj_b", input, packed, count, inputSize, heads, stride, qkv + z);
      if (referenceA) referenceAttentionUpdate(modelLayer, "in_proj_a", input, packed, count, inputSize, heads, stride, qkv + z + heads);
    });
    ops::RowCopy::add(step.graph, referencePacked, {0, stride, 0}, b.gdnPacked, {0, stride, 0}, count, stride);
  }
#endif
  const AdapterExecutionView *outputOwner = nullptr;
  for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    if (adapter && (adapter->find({step.layer, PeftProjection::GdnOutput, 0}) ||
                    adapter->findOutputOverride({step.layer, PeftProjection::GdnOutput, 0}))) {
      outputOwner = adapter;
      break;
    }
  }
  const bool adaptedOutput = outputOwner != nullptr;
  const bool floatOutput = adaptedOutput && bool(output.residual);
  bool separateResidual = adaptedOutput;
  metal::MetalBuffer projectionRows = floatOutput ? outputOwner->decodeOutputWorkspace() : output.rows;
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  metal::MetalBuffer referenceHidden;
  if (referenceOutput) {
    for (const auto &sequence : step.sequences)
      if (sequence.request.adapter) throw std::runtime_error("CPU reference requires a base-only forward");
    separateResidual = true;
    referenceHidden = backend_.allocateBuffer(uint64_t{step.rows} * geometry_.attentionWidth * sizeof(uint16_t),
                                               metal::BufferStorage::Shared, "reference-gdn-hidden");
  }
#endif
  const ops::LinearPlan outputPlan = floatOutput
      ? linear.accumulatorPlan(mixer.outputProjection, step.rows)
      : linear.plan(mixer.outputProjection, step.rows,
                    output.residual && !separateResidual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None);
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (referenceOutput)
    projectionRows = backend_.allocateBuffer(uint64_t{outputPlan.storageRows()} * geometry_.hiddenSize * sizeof(uint16_t),
                                              metal::BufferStorage::Shared, "reference-gdn-output");
#endif
  ops::PreparedInput hidden;
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    ops::GdnDecodeBuffers decode{b.gdnPacked, mixer.convolutionWeights, d->currentGdnStates, d->nextGdnStates,
        d->gdnTape, std::span(d->gdnTapeLanes).first(d->step.lanes), b.laneRows, step.rows, d->step.laneCap,
        mixer.decay, mixer.timeBias, mixer.mixerNorm, b.gdnHidden, d->tree, b.linearScratch};
    const bool adapted = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
      const auto *adapter = sequence.request.adapter;
      return adapter && (adapter->findNorm({step.layer, AdapterNorm::GdnOutput}) ||
          adapter->findVector({step.layer, AdapterVector::GdnConvolution}) ||
          adapter->findVector({step.layer, AdapterVector::GdnDecay}) ||
          adapter->findVector({step.layer, AdapterVector::GdnTimeBias}));
    });
    if (!adapted) {
      hidden = ops::GDN::addDecode(step.graph, decode, geometry_.gdnShape(), layer,
                                   geometry_.stateLayout.strides(), mixer.outputHeadOrder,
                                   adaptedOutput ? ops::LinearInput::Plain : outputPlan.input());
    } else {
      for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
        const auto *adapter = step.sequences[lane].request.adapter;
        const auto select = [&](AdapterVector key, const metal::MetalBuffer &base) {
          const auto *saved = adapter ? adapter->findVector({step.layer, key}) : nullptr;
          return saved ? *saved : base;
        };
        decode.convolutionWeights = select(AdapterVector::GdnConvolution, mixer.convolutionWeights);
        decode.decayWeights = select(AdapterVector::GdnDecay, mixer.decay);
        decode.timeBias = select(AdapterVector::GdnTimeBias, mixer.timeBias);
        const auto *norm = adapter ? adapter->findNorm({step.layer, AdapterNorm::GdnOutput}) : nullptr;
        decode.mixerNorm = norm ? *norm : mixer.mixerNorm;
        decode.firstLane = lane;
        decode.selectedLanes = 1;
        static_cast<void>(ops::GDN::addDecode(step.graph, decode, geometry_.gdnShape(), layer,
                                               geometry_.stateLayout.strides(), mixer.outputHeadOrder,
                                               ops::LinearInput::Plain));
      }
    }
  } else {
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      const auto u16 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
      };
      const auto f32 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<float>(buffer, sequence.rowBegin, sequence.rows, width);
      };
      std::vector<ops::GdnPrefillCapture> captures;
      captures.reserve(sequence.stateCaptures.size() + 1);
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        captures.push_back({capture.row, capture.convolution[layer], capture.recurrent[layer]});
      if (!sequence.endCodes.empty())
        captures.push_back({sequence.rows, {}, sequence.endCodes[layer]});
      const auto *adapter = sequence.request.adapter;
      const auto select = [&](AdapterVector key, const metal::MetalBuffer &base) {
        const auto *saved = adapter ? adapter->findVector({step.layer, key}) : nullptr;
        return saved ? *saved : base;
      };
      const auto *savedNorm = adapter ? adapter->findNorm({step.layer, AdapterNorm::GdnOutput}) : nullptr;
      ops::GDN::addPrefill(
          step.graph, backend_,
          {u16(b.gdnPacked, geometry_.packedGdnWidth), select(AdapterVector::GdnConvolution, mixer.convolutionWeights), sequence.convolutionIn[layer],
           sequence.convolutionOut[layer], u16(b.gdnQueries, geometry_.gdnKeyWidth()),
           u16(b.gdnKeys, geometry_.gdnKeyWidth()), u16(b.gdnValues, geometry_.attentionWidth),
           select(AdapterVector::GdnDecay, mixer.decay), select(AdapterVector::GdnTimeBias, mixer.timeBias), f32(b.gdnDecay, geometry_.gdnValueHeads), u16(b.gdnBeta, geometry_.gdnValueHeads),
           sequence.recurrentIn[layer], sequence.recurrentOut[layer], u16(b.recurrent, geometry_.attentionWidth),
           savedNorm ? *savedNorm : mixer.mixerNorm, u16(b.gdnHidden, geometry_.attentionWidth)},
          geometry_.gdnShape(), sequence.rows, geometry_.stateLayout.format, mixer.outputHeadOrder, captures,
          geometry_.stateLayout.cachedCodes);
    }
  }
  const metal::MetalBuffer outputRows = output.rows;
  const ops::LoRAInputLayout outputLayout = mixer.outputHeadOrder == ops::GdnHeadOrder::Tiled
      ? ops::LoRAInputLayout{geometry_.gdnHeadDimension, geometry_.gdnKeyHeads, geometry_.gdnValueHeads}
      : ops::LoRAInputLayout{};
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (referenceOutput)
    ops::RowCopy::add(step.graph, b.gdnHidden, {0, geometry_.attentionWidth, 0}, referenceHidden,
                      {0, geometry_.attentionWidth, 0}, step.rows, geometry_.attentionWidth);
#endif
  if (floatOutput) {
    addMixerOutputProjectionFloat(step, PeftProjection::GdnOutput, mixer.outputProjection,
                                  b.gdnHidden, projectionRows, outputPlan, std::move(hidden));
    addOutputLoRAFloat(step, PeftProjection::GdnOutput, b.gdnHidden, geometry_.attentionWidth,
                       projectionRows, geometry_.hiddenSize, outputLayout);
  } else {
    if (!addSelectedOutputProjection(step, PeftProjection::GdnOutput, mixer.outputProjection,
                                     b.gdnHidden, projectionRows, outputLayout))
      linear.add(step.graph,
                 {.input = b.gdnHidden, .output = projectionRows,
                  .residual = separateResidual ? metal::MetalBuffer{} : output.residual,
                  .scratch = b.linearScratch, .prepared = std::move(hidden)},
                 mixer.outputProjection, outputPlan);
    addPrefillLoRA(step, PeftProjection::GdnOutput, b.gdnHidden, geometry_.attentionWidth,
                   projectionRows, geometry_.hiddenSize, 0, outputLayout);
  }
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (referenceOutput) {
    const uint32_t count = step.rows, inputSize = geometry_.attentionWidth, width = geometry_.hiddenSize;
    const uint32_t modelLayer = step.layer, dimension = geometry_.gdnHeadDimension;
    const uint32_t keyHeads = geometry_.gdnKeyHeads, valueHeads = geometry_.gdnValueHeads;
    const bool tiled = mixer.outputHeadOrder == ops::GdnHeadOrder::Tiled;
    step.graph.host([=] {
      auto *input = static_cast<uint16_t *>(referenceHidden.contents());
      auto *result = static_cast<uint16_t *>(projectionRows.contents());
      if (tiled) referenceUpdateTiled(modelLayer, "out_proj", input, result, count, inputSize, width,
                                      dimension, keyHeads, valueHeads);
      else referenceAttentionUpdate(modelLayer, "out_proj", input, result, count, inputSize, width, width, 0);
    });
  }
#endif
  if (floatOutput)
    ops::addLoRAResidual(step.graph, projectionRows, output.residual, outputRows, step.rows * geometry_.hiddenSize);
  else if (separateResidual && output.residual)
    ops::addLoRAResidual(step.graph, projectionRows, output.residual, step.rows * geometry_.hiddenSize);
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (referenceOutput)
    ops::RowCopy::add(step.graph, projectionRows, {0, geometry_.hiddenSize, 0}, outputRows,
                      {0, geometry_.hiddenSize, 0}, step.rows, geometry_.hiddenSize);
#endif
}

// A sequence with blocks attends through the lists of its tiles of rows. A
// prompt sequence whose history holds Index pages attends staging, which the
// step's reads of spilled K/V fill with the layer's history and the chunk's
// pages once stored; a decode step whose lanes hold Index pages attends
// through its lists, which those reads locate (SpilledKvReads::verify): its
// rows that read their page tables read only Full pages (SparseKvShape).
void QwenTarget::addPrefillMixer(PrefillStep &step, const QwenAttentionWeights &mixer, ops::PreparedInput normalized,
                                 BlockOutput output, std::span<const ops::AttentionBlocks> blocks) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t layer = step.attentionLayer++;
  const ops::AttentionVariant variant = geometry_.attentionVariant(layer);
  if (!blocks.empty() && blocks.size() != step.sequences.size())
    throw std::invalid_argument("Qwen attention blocks do not match its sequences");
  // A layer that outputs its read rows alone adds its output to their
  // residual rows, which it gathers.
  if (!step.readRows.empty() && !output.residual)
    throw std::logic_error("a Qwen prefill layer that outputs its read rows alone has no residual rows");
  const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
  const ops::AttentionRows rows{b.laneRows, step.rows, step.decode ? step.decode->tree : metal::MetalBuffer{}};
  const std::span<const metal::MetalBuffer> pageTables =
      std::span(step.pageTables[geometry_.kvLayout.blockPage(layer)]).first(sequences.size());
  const AdapterExecutionView *inputOwner = nullptr;
  for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    if (!adapter) continue;
    for (const PeftProjection kind : {PeftProjection::AttentionQ, PeftProjection::AttentionK, PeftProjection::AttentionV})
      if (adapter->find({step.layer, kind, 0}) || adapter->findAttentionInputOverride({step.layer, kind, 0})) {
        inputOwner = adapter;
        break;
      }
    if (inputOwner) break;
  }
  metal::MetalBuffer adapterInput = b.normalized;
  if (inputOwner) {
    adapterInput = inputOwner->decodeInputWorkspace();
    ops::RowCopy::add(step.graph, b.normalized, {0, geometry_.hiddenSize, 0}, adapterInput,
                      {0, geometry_.hiddenSize, 0}, step.rows, geometry_.hiddenSize);
  }
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  const bool cpuReference = !step.decode && !step.graph.preparesAlternates() && referenceEnabled();
  const bool cpuReferenceOutput = cpuReference && referenceAttentionHasOutput(step.layer);
  metal::MetalBuffer referenceInput, referencePacked;
  if (cpuReference) {
    for (const auto &sequence : step.sequences)
      if (sequence.request.adapter)
        throw std::runtime_error("CPU attention reference requires a base-only forward");
    referenceInput = backend_.allocateBuffer(uint64_t{step.rows} * geometry_.hiddenSize * sizeof(uint16_t),
                                              metal::BufferStorage::Shared, "reference-attention-input");
    referencePacked = backend_.allocateBuffer(uint64_t{step.rows} * geometry_.packedFullWidth * sizeof(uint16_t),
                                               metal::BufferStorage::Shared, "reference-attention-packed");
    ops::RowCopy::add(step.graph, b.normalized, {0, geometry_.hiddenSize, 0}, referenceInput,
                      {0, geometry_.hiddenSize, 0}, step.rows, geometry_.hiddenSize);
  }
#endif
  const uint32_t q = geometry_.attentionWidth * (geometry_.attentionGate ? 2 : 1);
  const uint32_t kv = geometry_.attentionKvHeads * geometry_.attentionHeadDimension;
  const std::array attentionKinds{PeftProjection::AttentionQ, PeftProjection::AttentionK, PeftProjection::AttentionV};
  const std::array attentionOffsets{0u, q, q + kv, q + 2 * kv};
  if (!addSelectedInputProjection(step, mixer.inputProjection, adapterInput, b.fullPacked,
                                  attentionKinds, attentionOffsets, true)) {
    linear.add(step.graph,
               {.input = b.normalized, .output = b.fullPacked, .scratch = b.linearScratch,
                .prepared = std::move(normalized)},
               mixer.inputProjection, linear.plan(mixer.inputProjection, step.rows));
    for (uint32_t slice = 0; slice < attentionKinds.size(); ++slice)
      addSavedProjection(step, attentionKinds[slice], adapterInput, b.fullPacked, geometry_.packedFullWidth,
                         attentionOffsets[slice]);
  }
  addPrefillLoRA(step, PeftProjection::AttentionQ, adapterInput, geometry_.hiddenSize,
                 b.fullPacked, geometry_.packedFullWidth);
  addPrefillLoRA(step, PeftProjection::AttentionK, adapterInput, geometry_.hiddenSize,
                 b.fullPacked, geometry_.packedFullWidth, q);
  addPrefillLoRA(step, PeftProjection::AttentionV, adapterInput, geometry_.hiddenSize,
                 b.fullPacked, geometry_.packedFullWidth, q + kv);
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (cpuReference) {
    const uint32_t count = step.rows, inputSize = geometry_.hiddenSize, stride = geometry_.packedFullWidth;
    const uint32_t modelLayer = step.layer;
    ops::RowCopy::add(step.graph, b.fullPacked, {0, stride, 0}, referencePacked, {0, stride, 0}, count, stride);
    step.graph.host([referenceInput, referencePacked, count, inputSize, stride, q, kv, modelLayer] {
      auto *input = static_cast<uint16_t *>(referenceInput.contents());
      auto *output = static_cast<uint16_t *>(referencePacked.contents());
      referenceAttentionUpdate(modelLayer, "q_proj", input, output, count, inputSize, q, stride, 0);
      referenceAttentionUpdate(modelLayer, "k_proj", input, output, count, inputSize, kv, stride, q);
      referenceAttentionUpdate(modelLayer, "v_proj", input, output, count, inputSize, kv, stride, q + kv);
    });
    ops::RowCopy::add(step.graph, referencePacked, {0, stride, 0}, b.fullPacked, {0, stride, 0}, count, stride);
  }
#endif
  // The q/k projection stores each row's key and value in its page slot.
  const bool adaptedNorm = std::ranges::any_of(step.sequences, [&](const auto &sequence) {
    const auto *adapter = sequence.request.adapter;
    return adapter && (adapter->findNorm({step.layer, AdapterNorm::AttentionQuery}) ||
                       adapter->findNorm({step.layer, AdapterNorm::AttentionKey}));
  });
  if (!adaptedNorm) {
    ops::PagedAttention::addProjection(step.graph, b.fullPacked, mixer.queryNorm, mixer.keyNorm, b.ropeCos, b.ropeSin,
                                       b.fullQueries, step.kvLayers[layer], pageTables, sequences, rows,
                                       geometry_.attentionQueryHeads, geometry_.kvLayout, variant);
  } else {
    for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const auto *adapter = step.sequences[lane].request.adapter;
      const auto *query = adapter ? adapter->findNorm({step.layer, AdapterNorm::AttentionQuery}) : nullptr;
      const auto *key = adapter ? adapter->findNorm({step.layer, AdapterNorm::AttentionKey}) : nullptr;
      ops::PagedAttention::addProjection(step.graph, b.fullPacked, query ? *query : mixer.queryNorm,
                                         key ? *key : mixer.keyNorm, b.ropeCos, b.ropeSin, b.fullQueries,
                                         step.kvLayers[layer], pageTables, sequences, rows,
                                         geometry_.attentionQueryHeads, geometry_.kvLayout, variant, lane, 1);
    }
  }
  std::array<ops::AttentionHistory, ExecutionLimits::maximumBatchWidth> histories{};
  if (step.decode) {
    std::array<ops::AttentionBlocks, ExecutionLimits::maximumBatchWidth> attended{};
    std::copy(blocks.begin(), blocks.end(), attended.begin());
    // The lists' located blocks resolve from spilled history pages, which
    // the projection's stores into the step's own slots do not touch.
    if (step.spilled.active()) {
      if (blocks.empty() || !blocks.front().stride)
        throw std::logic_error("a decode step over spilled K/V attends without block lists");
      // The lanes' lists lie in one buffer, the lists of each lane's tiles at
      // the lane cap after the lanes before it (Qwen4ExpTarget::addDecodeQsa),
      // which the reads locate at once.
      ops::AttentionBlocks command = blocks.front();
      command.list = 0;
      const ops::AttentionBlocks located =
          step.spilled.verify(step.graph, layer, command, step.attention->sequences().front().tiles());
      for (size_t index = 0; index < blocks.size(); ++index) {
        attended[index] = located;
        attended[index].list = blocks[index].list;
      }
    }
    for (size_t index = 0; index < sequences.size(); ++index)
      histories[index] = {step.kvLayers[layer], pageTables[index], attended[index]};
  } else {
    for (size_t index = 0; index < step.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = step.sequences[index];
      const uint32_t firstPage = sequence.chunk.committed_tokens / kv::kPageTokens;
      const PrefillKv history =
          step.spilled.prefill(step.graph, layer, sequence.lane, firstPage,
                               kv::chunkedPrefillRequiredPages(sequence.chunk) - firstPage,
                               {pageTables[index], step.kvLayers[layer]});
      histories[index] = {history.kv, history.table, blocks.empty() ? ops::AttentionBlocks{} : blocks[index]};
    }
  }
  // Only each sequence's last row is read (planOutputRows): the tile that
  // holds it attends as in the chunk (lastTiles), and its gated row is
  // written row `index`.
  const bool lastRows = !step.readRows.empty();
  const ops::AttentionPlan &plan = variant.windowTokens ? *step.windowedAttention : *step.attention;
  const AdapterExecutionView *outputOwner = nullptr;
  if (!lastRows) for (const auto &sequence : step.sequences) {
    const auto *adapter = sequence.request.adapter;
    if (adapter && (adapter->find({step.layer, PeftProjection::AttentionOutput, 0}) ||
                    adapter->findOutputOverride({step.layer, PeftProjection::AttentionOutput, 0}))) {
      outputOwner = adapter;
      break;
    }
  }
  const bool adaptedOutput = outputOwner != nullptr;
  const bool floatOutput = adaptedOutput && bool(output.residual);
  bool separateResidual = adaptedOutput;
  metal::MetalBuffer projectionRows = floatOutput ? outputOwner->decodeOutputWorkspace() : output.rows;
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  metal::MetalBuffer referenceHidden;
  if (cpuReferenceOutput) {
    separateResidual = true;
    referenceHidden = backend_.allocateBuffer(uint64_t{step.outputRows()} * geometry_.attentionWidth * sizeof(uint16_t),
                                               metal::BufferStorage::Shared, "reference-attention-hidden");
  }
#endif
  const ops::LinearPlan outputPlan = floatOutput
      ? linear.accumulatorPlan(mixer.outputProjection, step.outputRows(), step.rows)
      : linear.plan(mixer.outputProjection, step.outputRows(),
                    output.residual && !separateResidual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None,
                    nullptr, step.rows);
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (cpuReferenceOutput)
    projectionRows = backend_.allocateBuffer(uint64_t{outputPlan.storageRows()} * geometry_.hiddenSize * sizeof(uint16_t),
                                              metal::BufferStorage::Shared, "reference-attention-output");
#endif
  const ops::PreparedInput hidden = ops::PagedAttention::addAttention(
      step.graph, lastRows ? ops::PagedAttention::lastTiles(plan) : plan, b.fullQueries, b.attentionPartials,
      b.attentionStatistics, sequences, std::span(histories).first(sequences.size()), rows,
      {b.fullPacked, b.attentionHidden, lastRows ? ops::AttentionOutput::Last : ops::AttentionOutput::Every,
       b.linearScratch, lastRows || adaptedOutput || separateResidual ? ops::LinearInput::Plain : outputPlan.input()},
      mixer.sinks);
  // The read rows' residual rows, gathered into the normalized rows the
  // input projection has read.
  metal::MetalBuffer residual = std::move(output.residual);
  if (lastRows) {
    for (uint32_t row = 0; row < step.readRows.size(); ++row)
      ops::RowCopy::add(step.graph, residual, {step.readRows[row], geometry_.hiddenSize, 0}, b.normalized,
                        {row, geometry_.hiddenSize, 0}, 1, geometry_.hiddenSize);
    residual = b.normalized;
  }
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (cpuReferenceOutput)
    ops::RowCopy::add(step.graph, b.attentionHidden, {0, geometry_.attentionWidth, 0}, referenceHidden,
                      {0, geometry_.attentionWidth, 0}, step.outputRows(), geometry_.attentionWidth);
#endif
  const metal::MetalBuffer outputRows = output.rows;
  if (floatOutput) {
    addMixerOutputProjectionFloat(step, PeftProjection::AttentionOutput, mixer.outputProjection,
                                  b.attentionHidden, projectionRows, outputPlan, hidden);
    addOutputLoRAFloat(step, PeftProjection::AttentionOutput, b.attentionHidden,
                       geometry_.attentionWidth, projectionRows, geometry_.hiddenSize);
  } else {
    if (lastRows || !addSelectedOutputProjection(step, PeftProjection::AttentionOutput, mixer.outputProjection,
                                                  b.attentionHidden, projectionRows))
      linear.add(step.graph,
                 {.input = b.attentionHidden, .output = projectionRows,
                  .residual = separateResidual ? metal::MetalBuffer{} : residual,
                  .scratch = b.linearScratch, .prepared = hidden},
                 mixer.outputProjection, outputPlan);
    if (!lastRows)
      addPrefillLoRA(step, PeftProjection::AttentionOutput, b.attentionHidden,
                     geometry_.attentionWidth, projectionRows, geometry_.hiddenSize);
  }
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  if (cpuReferenceOutput) {
    const uint32_t count = step.outputRows(), inputSize = geometry_.attentionWidth, width = geometry_.hiddenSize;
    const uint32_t modelLayer = step.layer;
    step.graph.host([referenceHidden, projectionRows, count, inputSize, width, modelLayer] {
      referenceAttentionUpdate(modelLayer, "o_proj", static_cast<uint16_t *>(referenceHidden.contents()),
                               static_cast<uint16_t *>(projectionRows.contents()), count, inputSize, width, width, 0);
    });
  }
#endif
  if (floatOutput)
    ops::addLoRAResidual(step.graph, projectionRows, residual, outputRows, step.outputRows() * geometry_.hiddenSize);
  else if (separateResidual && residual) {
    ops::addLoRAResidual(step.graph, projectionRows, residual, step.outputRows() * geometry_.hiddenSize);
#ifdef SPLASH_QWEN4_CPU_REFERENCE
    if (cpuReferenceOutput)
      ops::RowCopy::add(step.graph, projectionRows, {0, geometry_.hiddenSize, 0}, outputRows,
                        {0, geometry_.hiddenSize, 0}, step.outputRows(), geometry_.hiddenSize);
#endif
  }
#ifdef SPLASH_QWEN4_CPU_REFERENCE
  else if (cpuReferenceOutput)
    ops::RowCopy::add(step.graph, projectionRows, {0, geometry_.hiddenSize, 0}, outputRows,
                      {0, geometry_.hiddenSize, 0}, step.outputRows(), geometry_.hiddenSize);
#endif
}

// The norm writes the rows as the FFN's first plan takes them (swiGluInput):
// a decode step's and a short chunk's gate/up plan, a longer chunk's gate.
void QwenTarget::addPrefillDenseFfn(PrefillStep &step, uint32_t index, const ops::NormWeights &norm,
                                    ops::SwiGluProjections ffn, metal::MetalBuffer residual,
                                    metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t rows = step.outputRows();
  const ops::PrefillFfnBuffers buffers = b.ffn();
  if (step.decode) {
    const auto changes = [&](const AdapterExecutionView *adapter) {
      if (!adapter) return false;
      if (adapter->findNorm({index, AdapterNorm::PostAttention})) return true;
      for (const PeftProjection key : {PeftProjection::DenseGate, PeftProjection::DenseUp, PeftProjection::DenseDown})
        if (adapter->find({index, key, 0}) || adapter->findDenseOverride({index, key, 0})) return true;
      return false;
    };
    const AdapterExecutionView *owner = nullptr;
    for (const auto &sequence : step.sequences)
      if (changes(sequence.request.adapter)) { owner = sequence.request.adapter; break; }
    if (owner) {
      const uint32_t hidden = geometry_.hiddenSize, intermediate = geometry_.intermediateSize;
      const uint32_t capacity = step.decode->step.laneCap;
      const uint64_t paddedRows = uint64_t{capacity} + 128u;
      const uint64_t hiddenBytes = paddedRows * hidden * 2;
      const uint64_t intermediateBytes = paddedRows * intermediate * 2;
      const uint64_t gateBytes = std::max(intermediateBytes, 2 * hiddenBytes);
      const auto &storage = owner->decodeDenseWorkspace();
      if (storage.sizeBytes() < 3 * hiddenBytes + gateBytes + intermediateBytes)
        throw std::logic_error("dense decode workspace is too small");
      const auto stagedResidual = backend_.view(storage, 0, hiddenBytes);
      const auto stagedInput = backend_.view(storage, hiddenBytes, hiddenBytes);
      const auto stagedOutput = backend_.view(storage, 2 * hiddenBytes, hiddenBytes);
      const auto stagedGate = backend_.view(storage, 3 * hiddenBytes, gateBytes);
      const auto stagedUp = backend_.view(storage, 3 * hiddenBytes + gateBytes, intermediateBytes);
      const auto preservedResidual = owner->decodeResidual();
      ops::RowCopy::add(step.graph, residual, {0, hidden, 0}, preservedResidual, {0, hidden, 0}, rows, hidden);
      for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
        const auto *adapter = step.sequences[lane].request.adapter;
        ops::RowCopy::lane(step.graph, preservedResidual, stagedResidual, b.laneRows, rows, lane, capacity,
                           hidden, 0, hidden, true);
        const auto *savedNorm = adapter ? adapter->findNorm({index, AdapterNorm::PostAttention}) : nullptr;
        ops::Normalization::addRms(step.graph, stagedResidual, savedNorm ? *savedNorm : norm,
                                   stagedInput, hidden, capacity);
        const auto selected = [&](PeftProjection key, const ops::Projection *base) {
          const auto *saved = adapter ? adapter->findDenseOverride({index, key, 0}) : nullptr;
          return saved ? saved : base;
        };
        const auto factor = [&](PeftProjection key) { return adapter ? adapter->find({index, key, 0}) : nullptr; };
        const auto *gate = selected(PeftProjection::DenseGate, ffn.gate);
        const auto *up = selected(PeftProjection::DenseUp, ffn.up);
        const auto *down = selected(PeftProjection::DenseDown, ffn.down);
        const auto *gateUpdate = factor(PeftProjection::DenseGate);
        const auto *upUpdate = factor(PeftProjection::DenseUp);
        const auto *downUpdate = factor(PeftProjection::DenseDown);
        const bool floatGateUp = std::ranges::any_of(gate->blocks().segments,
            [](const auto &segment) { return segment.isFloat(); }) ||
            std::ranges::any_of(up->blocks().segments, [](const auto &segment) { return segment.isFloat(); });
        if (gateUpdate || upUpdate || gate != ffn.gate || up != ffn.up || floatGateUp) {
          linear.addProjection(step.graph, stagedInput, *gate, stagedGate, capacity, buffers.scratch,
                               std::max(rows, capacity));
          if (gateUpdate) ops::addLoRA(step.graph, stagedInput, *gateUpdate, stagedGate, adapter->scratch(), capacity,
                                       hidden, intermediate);
          linear.addProjection(step.graph, stagedInput, *up, stagedUp, capacity, buffers.scratch,
                               std::max(rows, capacity));
          if (upUpdate) ops::addLoRA(step.graph, stagedInput, *upUpdate, stagedUp, adapter->scratch(), capacity,
                                     hidden, intermediate);
          ops::addLoRASwiGlu(step.graph, stagedGate, stagedUp, capacity * intermediate);
        } else {
          linear.add(step.graph, {.input = stagedInput, .output = stagedUp, .gateScratch = stagedGate,
                                  .scratch = buffers.scratch},
                     *up, linear.plan(*up, capacity, ops::LinearEpilogue::GateUp, gate, std::max(rows, capacity)), gate);
        }
        const bool floatDown = std::ranges::any_of(down->blocks().segments,
                                                   [](const auto &segment) { return segment.isFloat(); });
        if (downUpdate || down != ffn.down || floatDown) {
          linear.add(step.graph, {.input = stagedUp, .output = stagedGate, .scratch = buffers.scratch},
                     *down, linear.accumulatorPlan(*down, capacity, std::max(rows, capacity)));
          if (downUpdate)
            ops::addLoRAFloatOutput(step.graph, stagedUp, *downUpdate, stagedGate, adapter->scratch(),
                                    0, capacity, intermediate, hidden);
          ops::addLoRAResidual(step.graph, stagedGate, stagedResidual, stagedOutput, capacity * hidden);
        } else {
          linear.addResidualProjection(step.graph, stagedUp, *down, stagedResidual, stagedOutput, capacity,
                                       buffers.scratch, std::max(rows, capacity));
        }
        ops::RowCopy::lane(step.graph, output, stagedOutput, b.laneRows, rows, lane, capacity,
                           hidden, 0, hidden, false);
      }
      return;
    }
  }
  const auto rowAdapter = [&](uint32_t row) -> const AdapterExecutionView * {
    const uint32_t source = step.readRows.empty() ? row : step.readRows[row];
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      if (source >= sequence.rowBegin && source - sequence.rowBegin < sequence.rows)
        return sequence.request.adapter;
    throw std::logic_error("dense prefill row has no owning sequence");
  };
  const auto rowNorm = [&](uint32_t row) -> const ops::NormWeights * {
    if (const AdapterExecutionView *adapter = rowAdapter(row))
      if (const auto *saved = adapter->findNorm({index, AdapterNorm::PostAttention})) return saved;
    return &norm;
  };
  const bool useAne = step.aneFfn && step.readRows.empty() &&
                      (step.aneLayers.empty() || (index < step.aneLayers.size() && step.aneLayers[index]));
  const auto changesFfn = [&](const AdapterExecutionView *adapter) {
    if (!adapter) return false;
    if (useAne && step.aneFfn->loraRank() && adapter->aneLoraFactors() &&
        adapter->aneLoraFactors() == step.aneFfn->loraFactors()) return false;
    for (const PeftProjection projection : {PeftProjection::DenseGate, PeftProjection::DenseUp,
                                            PeftProjection::DenseDown})
      if (adapter->find({index, projection, 0}) || adapter->findDenseOverride({index, projection, 0}))
        return true;
    return false;
  };
  bool overriddenNorm = false;
  const AdapterExecutionView *workspaceOwner = nullptr;
  if (!step.decode)
    for (const QwenTargetPrefillSequence &sequence : step.sequences) {
      overriddenNorm |= sequence.request.adapter &&
                        sequence.request.adapter->findNorm({index, AdapterNorm::PostAttention});
      if (changesFfn(sequence.request.adapter)) workspaceOwner = sequence.request.adapter;
    }
  // A chunk chooses one staging allocation, whose lifetime is pinned by a
  // request. It is reused serially across layers and chunks.
  if (workspaceOwner) {
    for (const QwenTargetPrefillSequence &sequence : step.sequences)
      if (sequence.request.adapter && sequence.request.adapter->densePrefillWorkspace()) {
        workspaceOwner = sequence.request.adapter;
        break;
      }
  }
  const auto normalize = [&](ops::LinearInput layout) {
    if (!overriddenNorm) {
      auto prepared = ops::Normalization::addRms(step.graph, residual, norm, b.normalized, geometry_.hiddenSize, rows,
                                                 b.linearScratch, layout);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
      if (mixer_replay::active && index == 9 && !step.decode) {
        const auto &sequence = step.sequences.front();
        auto &record = mixer_replay::active->natural;
        const auto offset = mixerReplayOffset(record, sequence.chunk.committed_tokens, sequence.rows);
        mixerReplayCopy(step.graph, b.normalized, sequence.rowBegin, record.normalized, offset,
                        sequence.rows, geometry_.hiddenSize);
      }
#endif
      return prepared;
    }
    for (uint32_t first = 0; first < rows;) {
      const ops::NormWeights *selected = rowNorm(first);
      uint32_t end = first + 1;
      while (end < rows && rowNorm(end) == selected) ++end;
      const uint32_t count = end - first;
      ops::Normalization::addRms(step.graph, rowsOf<uint16_t>(residual, first, count, geometry_.hiddenSize),
                                 *selected, rowsOf<uint16_t>(b.normalized, first, count, geometry_.hiddenSize),
                                 geometry_.hiddenSize, count);
      first = end;
    }
    return ops::PreparedInput{};
  };

  // The other step's split FFN joins once this step's mixer is encoded
  // (addPrefillLayers); read rows alone run on the GPU.
  if (step.aneFfn) step.aneFfn->join(step.graph);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
  std::optional<uint32_t> traceLastRow;
  if (!step.decode && ops::ane_first_ffn::active()) {
    for (const auto &sequence : step.sequences) {
      const auto token = ops::ane_first_ffn::lastToken();
      if (token < sequence.chunk.committed_tokens || token - sequence.chunk.committed_tokens >= sequence.rows)
        continue;
      const uint32_t source = sequence.rowBegin + token - sequence.chunk.committed_tokens;
      if (step.readRows.empty()) traceLastRow = source;
      else if (const auto i = std::ranges::find(step.readRows, source); i != step.readRows.end())
        traceLastRow = static_cast<uint32_t>(i - step.readRows.begin());
    }
  }
#endif

#ifdef SPLASH_QWEN4_CPU_REFERENCE
  const bool cpuReference = !step.decode && !step.graph.preparesAlternates() && referenceEnabled();
  const bool referenceGate = cpuReference && referenceHasProjection(index, "gate_proj");
  const bool referenceUp = cpuReference && referenceHasProjection(index, "up_proj");
  const bool referenceDown = cpuReference && referenceHasProjection(index, "down_proj");
  if (referenceGate || referenceUp || referenceDown) {
    for (const auto &sequence : step.sequences)
      if (sequence.request.adapter) throw std::runtime_error("CPU reference requires a base-only forward");
    const uint32_t hidden = geometry_.hiddenSize, intermediate = geometry_.intermediateSize;
    const uint64_t paddedRows = uint64_t{rows} + 128;
    const auto input = backend_.allocateBuffer(paddedRows * hidden * sizeof(uint16_t),
                                                metal::BufferStorage::Shared, "reference-ffn-input");
    const auto gate = backend_.allocateBuffer(paddedRows * intermediate * sizeof(uint16_t),
                                               metal::BufferStorage::Shared, "reference-ffn-gate");
    const auto value = backend_.allocateBuffer(paddedRows * intermediate * sizeof(uint16_t),
                                                metal::BufferStorage::Shared, "reference-ffn-value");
    normalize(ops::LinearInput::Plain);
    ops::RowCopy::add(step.graph, b.normalized, {0, hidden, 0}, input, {0, hidden, 0}, rows, hidden);
    if (referenceGate || referenceUp) {
      linear.addProjection(step.graph, input, *ffn.gate, gate, rows, buffers.scratch, step.rows);
      linear.addProjection(step.graph, input, *ffn.up, value, rows, buffers.scratch, step.rows);
      step.graph.host([=] {
        auto *x = static_cast<uint16_t *>(input.contents());
        if (referenceGate) referenceAttentionUpdate(index, "gate_proj", x, static_cast<uint16_t *>(gate.contents()),
                                                     rows, hidden, intermediate, intermediate, 0);
        if (referenceUp) referenceAttentionUpdate(index, "up_proj", x, static_cast<uint16_t *>(value.contents()),
                                                   rows, hidden, intermediate, intermediate, 0);
      });
      ops::addLoRASwiGlu(step.graph, gate, value, rows * intermediate);
    } else if (step.rows <= ops::kMaximumDecodeTileRows) {
      linear.add(step.graph, {.input = input, .output = value, .gateScratch = gate, .scratch = buffers.scratch},
                 *ffn.up, linear.plan(*ffn.up, rows, ops::LinearEpilogue::GateUp, ffn.gate, step.rows), ffn.gate);
    } else {
      const auto prepared = linear.add(step.graph, {.input = input, .output = gate, .scratch = buffers.scratch},
                                       *ffn.gate, linear.plan(*ffn.gate, rows, ops::LinearEpilogue::None, nullptr, step.rows));
      linear.add(step.graph, {.input = input, .output = value, .gateScratch = gate,
                              .scratch = buffers.scratch, .prepared = prepared},
                 *ffn.up, linear.plan(*ffn.up, rows, ops::LinearEpilogue::UpWithGate, nullptr, step.rows));
    }
    if (referenceDown) {
      const auto projected = backend_.allocateBuffer(paddedRows * hidden * sizeof(uint16_t),
                                                      metal::BufferStorage::Shared, "reference-ffn-output");
      linear.addProjection(step.graph, value, *ffn.down, projected, rows, buffers.scratch, step.rows);
      step.graph.host([=] {
        referenceAttentionUpdate(index, "down_proj", static_cast<uint16_t *>(value.contents()),
                                 static_cast<uint16_t *>(projected.contents()), rows, intermediate, hidden, hidden, 0);
      });
      ops::addLoRAResidual(step.graph, projected, residual, rows * hidden);
      ops::RowCopy::add(step.graph, projected, {0, hidden, 0}, output, {0, hidden, 0}, rows, hidden);
    } else {
      linear.addResidualProjection(step.graph, value, *ffn.down, residual, output, rows, buffers.scratch, step.rows);
    }
    return;
  }
#endif
  if (workspaceOwner) {
    const uint32_t hidden = geometry_.hiddenSize, intermediate = geometry_.intermediateSize;
    const uint64_t gateWidth = std::max(uint64_t{intermediate}, 2 * uint64_t{hidden});
    const uint64_t rowBytes = (3 * uint64_t{hidden} + intermediate + gateWidth) * sizeof(uint16_t);
    const uint64_t capacityRows = workspaceOwner->densePrefillWorkspace().sizeBytes() / rowBytes;
    if (capacityRows < uint64_t{rows} + 128u) throw std::logic_error("dense prefill workspace is too small");
    const uint64_t regionBytes = capacityRows * hidden * 2;
    const auto stagedInput = backend_.view(workspaceOwner->densePrefillWorkspace(), 0, regionBytes);
    const auto stagedResidual = backend_.view(workspaceOwner->densePrefillWorkspace(), regionBytes, regionBytes);
    const auto stagedOutput = backend_.view(workspaceOwner->densePrefillWorkspace(), 2 * regionBytes, regionBytes);
    const uint64_t intermediateBytes = capacityRows * intermediate * 2;
    const uint64_t gateBytes = capacityRows * gateWidth * sizeof(uint16_t);
    const auto stagedGate = backend_.view(workspaceOwner->densePrefillWorkspace(), 3 * regionBytes, gateBytes);
    const auto stagedIntermediate = backend_.view(workspaceOwner->densePrefillWorkspace(),
                                                  3 * regionBytes + gateBytes, intermediateBytes);
    normalize(ops::LinearInput::Plain);
    std::vector<ops::AneFfn::ScatterRun> aneRuns;
    uint32_t aneRows = 0;
    for (uint32_t first = 0; first < rows;) {
      const AdapterExecutionView *adapter = rowAdapter(first);
      uint32_t end = first + 1;
      while (end < rows && rowAdapter(end) == adapter) ++end;
      const uint32_t count = end - first;
      if (useAne && !changesFfn(adapter)) {
        aneRuns.push_back({first, count});
        aneRows += count;
        first = end;
        continue;
      }
      ops::RowCopy::add(step.graph, b.normalized, {first, hidden, 0}, stagedInput, {0, hidden, 0}, count, hidden);
      ops::RowCopy::add(step.graph, residual, {first, hidden, 0}, stagedResidual, {0, hidden, 0}, count, hidden);
      const auto factor = [&](PeftProjection projection) {
        return adapter ? adapter->find({index, projection, 0}) : nullptr;
      };
      const auto selected = [&](PeftProjection projection, const ops::Projection *base) {
        const auto *saved = adapter ? adapter->findDenseOverride({index, projection, 0}) : nullptr;
        return saved ? saved : base;
      };
      const ops::Projection *gate = selected(PeftProjection::DenseGate, ffn.gate);
      const ops::Projection *up = selected(PeftProjection::DenseUp, ffn.up);
      const ops::Projection *down = selected(PeftProjection::DenseDown, ffn.down);
      const auto *gateUpdate = factor(PeftProjection::DenseGate);
      const auto *upUpdate = factor(PeftProjection::DenseUp);
      const auto *downUpdate = factor(PeftProjection::DenseDown);
      const bool floatGateUp = std::ranges::any_of(gate->blocks().segments,
          [](const auto &segment) { return segment.isFloat(); }) ||
          std::ranges::any_of(up->blocks().segments, [](const auto &segment) { return segment.isFloat(); });
      const bool separate = gateUpdate || upUpdate || gate != ffn.gate || up != ffn.up || floatGateUp;
      const auto scratch = adapter ? adapter->scratch() : metal::MetalBuffer{};
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
      const bool captureFfn = index == 0 && !step.decode && separate && downUpdate &&
                              ops::ane_first_ffn::active();
      using ops::ane_first_ffn::Point;
      const auto capture = [&](Point point, metal::MetalBuffer buffer, uint32_t stride, uint32_t columns = 1) {
        if (captureFfn)
          ops::ane_first_ffn::capture(backend_, step.graph, point, buffer, count, stride, false, columns);
      };
      capture(Point::Input, stagedInput, hidden, hidden);
      capture(Point::Residual, stagedResidual, hidden, hidden);
#endif
      if (separate) {
        linear.addProjection(step.graph, stagedInput, *gate, stagedGate, count, buffers.scratch, step.rows);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
        capture(Point::GateBase, stagedGate, intermediate, 2);
#endif
        if (gateUpdate)
          ops::addLoRA(step.graph, stagedInput, *gateUpdate, stagedGate, scratch, count, hidden, intermediate);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
        capture(Point::GateUpdated, stagedGate, intermediate, 2);
#endif
        linear.addProjection(step.graph, stagedInput, *up, stagedIntermediate, count, buffers.scratch, step.rows);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
        capture(Point::UpBase, stagedIntermediate, intermediate, 2);
#endif
        if (upUpdate)
          ops::addLoRA(step.graph, stagedInput, *upUpdate, stagedIntermediate, scratch, count, hidden, intermediate);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
        capture(Point::UpUpdated, stagedIntermediate, intermediate, 2);
#endif
        ops::addLoRASwiGlu(step.graph, stagedGate, stagedIntermediate, count * intermediate);
      } else if (step.rows <= ops::kMaximumDecodeTileRows) {
        linear.add(step.graph, {.input = stagedInput, .output = stagedIntermediate,
                                .gateScratch = stagedGate, .scratch = buffers.scratch},
                   *up, linear.plan(*up, count, ops::LinearEpilogue::GateUp, gate, step.rows), gate);
      } else {
        const auto prepared = linear.add(step.graph,
            {.input = stagedInput, .output = stagedGate, .scratch = buffers.scratch},
            *gate, linear.plan(*gate, count, ops::LinearEpilogue::None, nullptr, step.rows));
        linear.add(step.graph, {.input = stagedInput, .output = stagedIntermediate,
                                .gateScratch = stagedGate, .scratch = buffers.scratch, .prepared = prepared},
                   *up, linear.plan(*up, count, ops::LinearEpilogue::UpWithGate, nullptr, step.rows));
      }
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
      capture(Point::Intermediate, stagedIntermediate, intermediate);
#endif
      const bool floatDown = std::ranges::any_of(down->blocks().segments,
                                                 [](const auto &segment) { return segment.isFloat(); });
      if (downUpdate || down != ffn.down || floatDown) {
        linear.add(step.graph, {.input = stagedIntermediate, .output = stagedGate, .scratch = buffers.scratch},
                   *down, linear.accumulatorPlan(*down, count, step.rows));
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
        if (captureFfn)
          ops::ane_first_ffn::capture(backend_, step.graph, Point::DownBase, stagedGate, count, hidden, true);
#endif
        if (downUpdate)
          ops::addLoRAFloatOutput(step.graph, stagedIntermediate, *downUpdate, stagedGate, scratch,
                                  0, count, intermediate, hidden);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
        if (captureFfn && (downUpdate->input > 8192 || downUpdate->output > 8192))
          ops::ane_first_ffn::capture(backend_, step.graph, Point::DownRank, scratch,
                                      count, downUpdate->rank, true);
#endif
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
        if (captureFfn)
          ops::ane_first_ffn::capture(backend_, step.graph, Point::DownUpdated, stagedGate, count, hidden, true);
#endif
        ops::addLoRAResidual(step.graph, stagedGate, stagedResidual, stagedOutput, count * hidden);
      } else {
        linear.addResidualProjection(step.graph, stagedIntermediate, *down, stagedResidual, stagedOutput,
                                     count, buffers.scratch, step.rows);
      }
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
      capture(Point::Joined, stagedOutput, hidden);
      if (traceLastRow && *traceLastRow >= first && *traceLastRow < end)
        ops::ane_first_ffn::captureLastJoin(backend_, step.graph, stagedOutput, hidden, index, *traceLastRow - first);
#endif
      ops::RowCopy::add(step.graph, stagedOutput, {0, hidden, 0}, output, {first, hidden, 0}, count, hidden);
      first = end;
    }
    if (!aneRuns.empty()) {
      uint32_t packed = 0;
      for (const auto &[first, count] : aneRuns) {
        ops::RowCopy::add(step.graph, b.normalized, {first, hidden, 0}, stagedInput, {packed, hidden, 0}, count, hidden);
        ops::RowCopy::add(step.graph, residual, {first, hidden, 0}, stagedResidual, {packed, hidden, 0}, count, hidden);
        packed += count;
      }
      step.aneFfn->add(step.graph, index,
                       {stagedInput, stagedGate, stagedIntermediate, buffers.scratch},
                       stagedResidual, stagedOutput, aneRows);
      step.aneFfn->scatterAfterJoin(output, std::move(aneRuns));
    }
    return;
  }
  if (useAne) {
    normalize(ops::LinearInput::Plain);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
    if (ops::ane_first_ffn::wantsReplayOperands(index)) {
      for (const auto &sequence : step.sequences) {
        ops::ane_first_ffn::captureReplayOperands(
            backend_, step.graph,
            rowsOf<uint16_t>(buffers.normalized, sequence.rowBegin, sequence.rows, geometry_.hiddenSize),
            rowsOf<uint16_t>(residual, sequence.rowBegin, sequence.rows, geometry_.hiddenSize),
            sequence.rows, geometry_.hiddenSize, sequence.chunk.committed_tokens);
      }
    }
#endif
    step.aneFfn->add(step.graph, index, buffers, std::move(residual), std::move(output), rows);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
    if (traceLastRow) ops::ane_first_ffn::expectSplitLastJoin(index, *traceLastRow);
#endif
    return;
  }
  const ops::PreparedInput normalized = normalize(linear.swiGluInput(ffn, rows, step.rows));
  linear.addSwiGlu(step.graph, ffn, buffers, std::move(residual), std::move(output), rows, step.rows, normalized);
}

// A decode step's lanes route their rows alone (ops::MoeBuffers::lanes).
std::vector<ops::MoeAdapterRange> QwenTarget::moeAdapterRanges(const PrefillStep &step) const {
  std::vector<ops::MoeAdapterRange> result;
  if (step.decode) return result;
  for (const auto &sequence : step.sequences) {
    if (!sequence.request.adapter) continue;
    uint32_t begin = sequence.rowBegin, end = begin + sequence.rows;
    if (!step.readRows.empty()) {
      const auto first = std::lower_bound(step.readRows.begin(), step.readRows.end(), begin);
      const auto last = std::lower_bound(first, step.readRows.end(), end);
      begin = static_cast<uint32_t>(first - step.readRows.begin());
      end = static_cast<uint32_t>(last - step.readRows.begin());
    }
    if (begin < end) result.push_back({sequence.request.adapter, begin, end});
  }
  return result;
}

void QwenTarget::addPrefillMoeRouting(PrefillStep &step, const ops::NormWeights &norm,
                                      const ops::BlockMoeWeights &ffn, metal::MetalBuffer residual,
                                      metal::MetalBuffer output) const {
#if defined(SPLASH_MOE_EXPERT_REFERENCE) || defined(SPLASH_MOE_SELECTED_PROBE)
  ops::setMoeReferenceBackend(&backend_);
#endif
#ifdef SPLASH_MOE_SELECTED_PROBE
  if (step.layer == 0) {
    const bool single = !step.decode && step.sequences.size() == 1 && step.readRows.empty() &&
                        step.sequences[0].rowBegin == 0 && step.sequences[0].rows == step.rows;
    const auto *request = single ? &step.sequences[0].request : nullptr;
    ops::setMoeSelectedRequest(request ? request->tokens : std::span<const uint32_t>{},
                               request ? request->adapter : nullptr, single);
  }
#endif
  const QwenTargetPrefillBuffers &b = step.buffers;
  const AdapterExecutionView *normOwner = nullptr;
  for (const auto &sequence : step.sequences) {
    if (sequence.request.adapter && sequence.request.adapter->findNorm({step.layer, AdapterNorm::PostAttention})) {
      normOwner = sequence.request.adapter;
      break;
    }
  }
  const bool adaptedNorm = normOwner != nullptr;
  const metal::MetalBuffer normalizedRows = adaptedNorm ? normOwner->prefillNormOutput() : b.normalized;
  if (!adaptedNorm) {
    ops::Normalization::addRms(step.graph, residual, norm, normalizedRows, geometry_.hiddenSize, step.outputRows());
  } else if (step.decode) {
    const uint32_t capacity = step.decode->step.laneCap, width = geometry_.hiddenSize;
    const uint64_t bytes = uint64_t{capacity} * width * sizeof(uint16_t);
    const auto input = backend_.view(normOwner->decodeNormWorkspace(), 0, bytes);
    const auto output = backend_.view(normOwner->decodeNormWorkspace(), bytes, bytes);
    for (uint32_t lane = 0; lane < step.sequences.size(); ++lane) {
      const auto *adapter = step.sequences[lane].request.adapter;
      const auto *saved = adapter ? adapter->findNorm({step.layer, AdapterNorm::PostAttention}) : nullptr;
      ops::RowCopy::lane(step.graph, residual, input, b.laneRows, step.rows, lane, capacity, width, 0, width, true);
      ops::Normalization::addRms(step.graph, input, saved ? *saved : norm, output, width, capacity);
      ops::RowCopy::lane(step.graph, normalizedRows, output, b.laneRows, step.rows, lane, capacity,
                         width, 0, width, false);
    }
  } else {
    const auto selectedNorm = [&](uint32_t row) -> const ops::NormWeights * {
      const uint32_t source = step.readRows.empty() ? row : step.readRows[row];
      for (const auto &sequence : step.sequences) {
        if (source < sequence.rowBegin || source - sequence.rowBegin >= sequence.rows) continue;
        const auto *adapter = sequence.request.adapter;
        const auto *saved = adapter ? adapter->findNorm({step.layer, AdapterNorm::PostAttention}) : nullptr;
        return saved ? saved : &norm;
      }
      throw std::logic_error("MoE normalized row has no owning sequence");
    };
    for (uint32_t first = 0; first < step.outputRows();) {
      const auto *selected = selectedNorm(first);
      uint32_t end = first + 1;
      while (end < step.outputRows() && selectedNorm(end) == selected) ++end;
      const uint32_t count = end - first;
      ops::Normalization::addRms(step.graph, rowsOf<uint16_t>(residual, first, count, geometry_.hiddenSize),
                                 *selected, rowsOf<uint16_t>(normalizedRows, first, count, geometry_.hiddenSize),
                                 geometry_.hiddenSize, count);
      first = end;
    }
  }
  step.ffn = {.input = normalizedRows, .residual = std::move(residual), .output = std::move(output), .scratch = b.moe};
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    step.ffn.lanes = d->step.lanes;
    step.ffn.laneRows = b.laneRows;
    for (uint32_t lane = 0; lane < step.sequences.size(); ++lane)
      step.ffn.adapterOwners[lane] = step.sequences[lane].request.adapter;
  }
  const auto adapters = moeAdapterRanges(step);
  const bool separateGateUp = std::ranges::any_of(adapters, [&](const auto &range) {
    const auto *expert = range.adapter->expertLayer(step.layer);
    const auto *full = range.adapter->fullExpertLayer(step.layer);
    return (expert && (expert->projectionMask & 3)) ||
           (full && (full->projectionMask & 3));
  });
  ops::MoE::addRouting(step.graph, step.ffn, ffn, *step.moe,
                       separateGateUp, step.layer, adapters);
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
  if (const auto dir = moeTraceDirectory(); !dir.empty() && step.layer == 0 && step.rows == 98 && !step.decode) {
    const auto shape = step.moe->shape();
    if (step.sequences.size() != 1 || step.sequences[0].rowBegin != 0 || step.sequences[0].rows != 98 ||
        !step.readRows.empty() || shape.hiddenSize != 2048 || shape.experts != 256 ||
        shape.expertsPerToken != 8 || shape.sharedSlices != 1 || shape.routesPerToken() != 9)
      throw std::runtime_error("MoE trace requires one 98-row lane, layer 0 and 256+1 expert geometry");
    const auto name = moeTraceVersion(step.sequences[0].request.adapter);
    const auto input = step.ffn.input, residual = step.ffn.residual;
    const auto selected = step.ffn.scratch.selectedExperts, weights = step.ffn.scratch.routingWeights;
    step.graph.host([dir, name, input, residual, selected, weights] {
      writeMoeTrace(dir / (name + ".input.bf16"), input, uint64_t{98} * 2048 * 2);
      writeMoeTrace(dir / (name + ".residual.bf16"), residual, uint64_t{98} * 2048 * 2);
      writeMoeTrace(dir / (name + ".experts.u32"), selected, uint64_t{98} * 9 * 4);
      writeMoeTrace(dir / (name + ".weights.f32"), weights, uint64_t{98} * 9 * 4);
      const auto path = dir / (name + ".json");
      if (std::filesystem::exists(path)) throw std::runtime_error("MoE trace metadata already exists");
      std::ofstream out(path);
      out << "{\"adapter_version\":\"" << name << "\",\"layer\":0,\"rows\":98,\"hidden\":2048,"
             "\"routed_experts\":256,\"shared_experts\":1,\"routes_per_token\":9,"
             "\"input\":\"bf16[98,2048]\",\"residual\":\"bf16[98,2048]\","
             "\"experts\":\"uint32[98,9]\",\"weights\":\"float32[98,9]\","
             "\"output\":\"bf16[98,2048]\",\"byte_order\":\"little-endian\"}\n";
      out.close();
      if (!out) throw std::runtime_error("cannot write MoE trace metadata");
    });
  }
#endif
}

void QwenTarget::addNormalizedHead(metal::CommandGraph &graph, const ops::Linear &linear,
                                   const ops::NormWeights &finalNorm, metal::MetalBuffer hidden,
                                   metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                   ops::LinearScratch scratch, metal::MetalBuffer laneRows, uint32_t laneCap,
                                   std::span<const QwenTargetPrefillSequence> owners, bool hostRows,
                                   bool normalize) const {
  if (hostRows && owners.size() > rows)
    throw std::invalid_argument("head owners exceed host rows");
  const auto finishLogits = [&] {
    if (!geometry_.finishesLogits() && activeVocabularySize_ == geometry_.vocabularySize) return;
    if (activeVocabularySize_ == geometry_.vocabularySize) {
      ops::LogitFinish::add(graph, logits, activeVocabularySize_, rows, geometry_.logitFinish());
      return;
    }
    for (uint32_t lane = 0; lane < owners.size(); ++lane) {
      const auto *adapter = owners[lane].request.adapter;
      auto values = geometry_.logitFinish();
      if (adapter && adapter->vocabularySize() > geometry_.vocabularySize) {
        values.extraBegin = geometry_.vocabularySize;
        values.extraEnd = adapter->vocabularySize();
      }
      if (hostRows) {
        const auto row = backend_.view(logits, uint64_t{lane} * activeVocabularySize_ * sizeof(float),
                                       uint64_t{activeVocabularySize_} * sizeof(float));
        ops::LogitFinish::add(graph, row, activeVocabularySize_, 1, values);
      } else {
        ops::LogitFinish::addLane(graph, logits, laneRows, activeVocabularySize_, rows, lane, laneCap, values);
      }
    }
  };
  const bool adapted = std::ranges::any_of(owners, [&](const auto &sequence) {
    const auto *adapter = sequence.request.adapter;
    return adapter && (adapter->findNorm({geometry_.layers, AdapterNorm::Final}) || adapter->headOverride() ||
                       adapter->sparseHeadOverride() || adapter->find({geometry_.layers, PeftProjection::OutputHead, 0}));
  });
  const AdapterExecutionView *selectedHeadWorkspace = nullptr;
  for (const auto &sequence : owners) {
    const auto *adapter = sequence.request.adapter;
    if (adapter && (adapter->findNorm({geometry_.layers, AdapterNorm::Final}) || adapter->headOverride()) &&
        (!selectedHeadWorkspace || adapter->vocabularySize() > selectedHeadWorkspace->vocabularySize()))
      selectedHeadWorkspace = adapter;
  }
  if (selectedHeadWorkspace) {
    for (const auto &sequence : owners) {
      const auto *adapter = sequence.request.adapter;
      if (adapter && adapter->decodeLogits() &&
          adapter->vocabularySize() > selectedHeadWorkspace->vocabularySize())
        selectedHeadWorkspace = adapter;
    }
    const uint64_t hiddenBytes = uint64_t{laneCap + 128u} * geometry_.hiddenSize * sizeof(uint16_t);
    const auto &workspace = selectedHeadWorkspace->decodeWorkspace();
    const auto stagedLogits = selectedHeadWorkspace->decodeLogits();
    const auto baseLogits = selectedHeadWorkspace->decodeBaseLogits();
    if (workspace.sizeBytes() < 2 * hiddenBytes ||
        stagedLogits.sizeBytes() < uint64_t{laneCap} * activeVocabularySize_ * sizeof(float))
      throw std::logic_error("selected head workspace is too small");
    const auto stagedHidden = backend_.view(workspace, 0, hiddenBytes);
    const auto stagedNorm = backend_.view(workspace, hiddenBytes, hiddenBytes);
    for (uint32_t lane = 0; lane < owners.size(); ++lane) {
      const auto *adapter = owners[lane].request.adapter;
      const auto *savedNorm = adapter ? adapter->findNorm({geometry_.layers, AdapterNorm::Final}) : nullptr;
      const auto *full = adapter ? adapter->headOverride() : nullptr;
      const auto *sparse = adapter ? adapter->sparseHeadOverride() : nullptr;
      const auto *pair = adapter ? adapter->find({geometry_.layers, PeftProjection::OutputHead, 0}) : nullptr;
      if (hostRows)
        ops::RowCopy::add(graph, hidden, {lane, geometry_.hiddenSize, 0}, stagedHidden,
                          {0, geometry_.hiddenSize, 0}, 1, geometry_.hiddenSize);
      else
        ops::RowCopy::lane(graph, hidden, stagedHidden, laneRows, rows, lane, laneCap,
                           geometry_.hiddenSize, 0, geometry_.hiddenSize, true);
      if (normalize || savedNorm)
        ops::Normalization::addRms(graph, stagedHidden, savedNorm ? *savedNorm : finalNorm, stagedNorm,
                                   geometry_.hiddenSize, laneCap);
      else
        ops::RowCopy::add(graph, stagedHidden, {0, geometry_.hiddenSize, 0}, stagedNorm,
                          {0, geometry_.hiddenSize, 0}, laneCap, geometry_.hiddenSize);
      if (hostRows)
        ops::RowCopy::add(graph, stagedNorm, {0, geometry_.hiddenSize, 0}, finalHidden,
                          {lane, geometry_.hiddenSize, 0}, 1, geometry_.hiddenSize);
      else
        ops::RowCopy::lane(graph, finalHidden, stagedNorm, laneRows, rows, lane, laneCap,
                           geometry_.hiddenSize, 0, geometry_.hiddenSize, false);
      if (full && full->vocabulary > activeVocabularySize_)
        throw std::logic_error("saved head exceeds active vocabulary");
      if (full && full->packedFormat == GGUF_FMT_COUNT) {
        ops::addFullHead(graph, stagedNorm, full->weight, stagedLogits, laneCap,
                         full->vocabulary, full->hidden, full->dtype, activeVocabularySize_);
      } else {
        const ops::Projection *projection = &vocabularyProjection();
        std::optional<ops::Projection> saved;
        if (full) {
          saved.emplace(full->vocabulary, full->hidden, ops::BlockWeights{{
              ops::QuantizedSegment::rows(full->packedFormat, full->vocabulary, full->hidden, full->weight)}});
          saved->destination = ops::FloatOutput::Float32;
          projection = &*saved;
        }
        linear.add(graph, {.input = stagedNorm, .output = baseLogits, .scratch = scratch},
                   *projection, linear.plan(*projection, laneCap));
        ops::RowCopy::addFloat(graph, baseLogits, {0, projection->outputSize, 0}, stagedLogits,
                               {0, activeVocabularySize_, 0}, laneCap, projection->outputSize);
      }
      ops::fillHeadTail(graph, stagedLogits, laneCap, activeVocabularySize_,
                        full ? full->vocabulary : geometry_.vocabularySize);
      if (sparse)
        ops::addSparseHead(graph, stagedNorm, sparse->rows, sparse->tokenToRow, stagedLogits, 0, laneCap,
                           sparse->count, activeVocabularySize_, sparse->hidden, sparse->dtype);
      if (pair)
        ops::addLoRAFloatOutput(graph, stagedNorm, *pair, stagedLogits, adapter->scratch(),
                                0, laneCap, geometry_.hiddenSize, activeVocabularySize_);
      if (hostRows)
        ops::RowCopy::addFloat(graph, stagedLogits, {0, activeVocabularySize_, 0}, logits,
                               {lane, activeVocabularySize_, 0}, 1, activeVocabularySize_);
      else
        ops::RowCopy::laneFloat(graph, logits, stagedLogits, laneRows, rows, lane, laneCap,
                                activeVocabularySize_, 0, activeVocabularySize_, false);
    }
    finishLogits();
    return;
  }
  metal::MetalBuffer selectedFinalHidden;
  for (const auto &sequence : owners) {
    const auto *adapter = sequence.request.adapter;
    if (adapter && adapter->findNorm({geometry_.layers, AdapterNorm::Final})) {
      selectedFinalHidden = adapter->decodeFinalHidden();
      break;
    }
  }
  if (selectedFinalHidden && normalize)
    ops::RowCopy::add(graph, hidden, {0, geometry_.hiddenSize, 0}, selectedFinalHidden,
                      {0, geometry_.hiddenSize, 0}, rows, geometry_.hiddenSize);
  ops::PreparedInput normalized;
  if (normalize) {
    normalized = ops::Normalization::addRms(graph, hidden, finalNorm, finalHidden, geometry_.hiddenSize, rows, scratch,
                                             adapted ? ops::LinearInput::Plain : headInput(linear, rows));
  } else {
    ops::RowCopy::add(graph, hidden, {0, geometry_.hiddenSize, 0}, finalHidden,
                      {0, geometry_.hiddenSize, 0}, rows, geometry_.hiddenSize);
  }
  metal::MetalBuffer adapterHeadInput = finalHidden;
  if (adapted) {
    for (const auto &sequence : owners) {
      const auto *adapter = sequence.request.adapter;
      if (adapter && adapter->decodeFullHeadInput()) {
        adapterHeadInput = adapter->decodeFullHeadInput();
        ops::RowCopy::add(graph, finalHidden, {0, geometry_.hiddenSize, 0}, adapterHeadInput,
                          {0, geometry_.hiddenSize, 0}, rows, geometry_.hiddenSize);
        break;
      }
    }
  }
  if (activeVocabularySize_ != geometry_.vocabularySize) {
    addHead(graph, linear, finalHidden, headScratch_, rows, scratch, normalized, false);
    ops::fillHeadTail(graph, logits, rows, activeVocabularySize_, geometry_.vocabularySize);
    ops::RowCopy::addFloat(graph, headScratch_, {0, geometry_.vocabularySize, 0}, logits,
                           {0, activeVocabularySize_, 0}, rows, geometry_.vocabularySize);
  } else {
    addHead(graph, linear, finalHidden, logits, rows, scratch, normalized,
            !adapted);
    if (!adapted) return;
  }
  if (!adapted) {
    finishLogits();
    return;
  }
  for (uint32_t lane = 0; lane < owners.size(); ++lane) {
    const auto *adapter = owners[lane].request.adapter;
    if (!adapter) continue;
    const auto *savedNorm = adapter->findNorm({geometry_.layers, AdapterNorm::Final});
    const auto *full = adapter->headOverride();
    const auto *sparse = adapter->sparseHeadOverride();
    const auto *pair = adapter->find({geometry_.layers, PeftProjection::OutputHead, 0});
    if (!savedNorm && !full && !sparse && !pair) continue;
    const uint64_t hiddenBytes = uint64_t{laneCap + 128u} * geometry_.hiddenSize * 2;
    const auto &workspace = adapter->decodeWorkspace();
    if (workspace.sizeBytes() < 2 * hiddenBytes)
      throw std::logic_error("head decode workspace is too small");
    const auto stagedHidden = backend_.view(workspace, 0, hiddenBytes);
    const auto stagedNorm = backend_.view(workspace, hiddenBytes, hiddenBytes);
    metal::MetalBuffer stagedLogits = adapter->decodeLogits();
    if (stagedLogits.sizeBytes() < uint64_t{laneCap} * activeVocabularySize_ * sizeof(float)) {
      for (const auto &owner : owners) {
        if (owner.request.adapter && owner.request.adapter->decodeLogits().sizeBytes() >=
            uint64_t{laneCap} * activeVocabularySize_ * sizeof(float)) {
          stagedLogits = owner.request.adapter->decodeLogits();
          break;
        }
      }
    }
    if (stagedLogits.sizeBytes() < uint64_t{laneCap} * activeVocabularySize_ * sizeof(float))
      throw std::logic_error("head logits staging is too small");
    const auto copyHidden = [&](metal::MetalBuffer packed, metal::MetalBuffer staged, bool gather) {
      if (hostRows) {
        if (gather) ops::RowCopy::add(graph, packed, {lane, geometry_.hiddenSize, 0}, staged,
                                      {0, geometry_.hiddenSize, 0}, 1, geometry_.hiddenSize);
        else ops::RowCopy::add(graph, staged, {0, geometry_.hiddenSize, 0}, packed,
                               {lane, geometry_.hiddenSize, 0}, 1, geometry_.hiddenSize);
      } else ops::RowCopy::lane(graph, packed, staged, laneRows, rows, lane, laneCap,
                                 geometry_.hiddenSize, 0, geometry_.hiddenSize, gather);
    };
    const auto copyLogits = [&](bool gather) {
      if (hostRows) {
        if (gather) ops::RowCopy::addFloat(graph, logits, {lane, activeVocabularySize_, 0}, stagedLogits,
                                            {0, activeVocabularySize_, 0}, 1, activeVocabularySize_);
        else ops::RowCopy::addFloat(graph, stagedLogits, {0, activeVocabularySize_, 0}, logits,
                                    {lane, activeVocabularySize_, 0}, 1, activeVocabularySize_);
      } else ops::RowCopy::laneFloat(graph, logits, stagedLogits, laneRows, rows, lane, laneCap,
                                      activeVocabularySize_, 0, activeVocabularySize_, gather);
    };
    if (savedNorm) {
      copyHidden(selectedFinalHidden ? selectedFinalHidden : hidden, stagedHidden, true);
      ops::Normalization::addRms(graph, stagedHidden, *savedNorm, stagedNorm, geometry_.hiddenSize, laneCap);
      copyHidden(finalHidden, stagedNorm, false);
    } else {
      copyHidden(adapterHeadInput, stagedNorm, true);
    }
    copyLogits(true);
    if (savedNorm && !full) {
      const auto &head = vocabularyProjection();
      const auto baseLogits = adapter->decodeBaseLogits();
      linear.add(graph, {.input = stagedNorm, .output = baseLogits, .scratch = scratch},
                 head, linear.plan(head, laneCap));
      ops::fillHeadTail(graph, stagedLogits, laneCap, activeVocabularySize_, geometry_.vocabularySize);
      ops::RowCopy::addFloat(graph, baseLogits, {0, geometry_.vocabularySize, 0}, stagedLogits,
                             {0, activeVocabularySize_, 0}, laneCap, geometry_.vocabularySize);
    }
    if (full) {
      if (full->vocabulary > activeVocabularySize_)
        throw std::logic_error("saved head exceeds active vocabulary");
      if (full->packedFormat != GGUF_FMT_COUNT) {
        ops::Projection saved(full->vocabulary, full->hidden, ops::BlockWeights{{
            ops::QuantizedSegment::rows(full->packedFormat, full->vocabulary, full->hidden, full->weight)}});
        saved.destination = ops::FloatOutput::Float32;
        const auto baseLogits = adapter->decodeBaseLogits();
        linear.add(graph, {.input = stagedNorm, .output = baseLogits, .scratch = scratch},
                   saved, linear.plan(saved, laneCap));
        ops::RowCopy::addFloat(graph, baseLogits, {0, full->vocabulary, 0}, stagedLogits,
                               {0, activeVocabularySize_, 0}, laneCap, full->vocabulary);
      } else {
        ops::addFullHead(graph, stagedNorm, full->weight, stagedLogits, laneCap,
                         full->vocabulary, full->hidden, full->dtype, activeVocabularySize_);
      }
      ops::fillHeadTail(graph, stagedLogits, laneCap, activeVocabularySize_, full->vocabulary);
    }
    if (sparse)
      ops::addSparseHead(graph, stagedNorm, sparse->rows, sparse->tokenToRow, stagedLogits, 0, laneCap,
                         sparse->count, activeVocabularySize_, sparse->hidden, sparse->dtype);
    if (pair) ops::addLoRAFloatOutput(graph, stagedNorm, *pair, stagedLogits, adapter->scratch(),
                                      0, laneCap, geometry_.hiddenSize, activeVocabularySize_);
    copyLogits(false);
  }
  finishLogits();
}

ops::LinearInput QwenTarget::headInput(const ops::Linear &linear, uint32_t rows) const {
  return rows <= ops::kMaximumDecodeTileRows ? linear.plan(vocabularyProjection(), rows).input()
                                             : ops::LinearInput::Plain;
}

void QwenTarget::addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                         metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                         ops::PreparedInput prepared, bool finish) const {
  const ops::Projection &head = vocabularyProjection();
  if (rows <= ops::kMaximumDecodeTileRows) {
    linear.add(graph, {.input = std::move(input), .output = logits, .scratch = scratch, .prepared = prepared}, head,
               linear.plan(head, rows));
  } else {
    // Each pass's views hold its plan's storage rows, which a step's row
    // tensors hold (decodeStorageRows): the first 64 rows and the tile of the
    // rest, at most 96 rows at five and six lanes and 128 at seven and eight.
    for (uint32_t first = 0; first < rows; first += ops::kMaximumDecodeTileRows) {
      const ops::LinearPlan plan = linear.plan(head, std::min(rows - first, ops::kMaximumDecodeTileRows));
      linear.add(graph,
                 {.input = rowsOf<uint16_t>(input, first, plan.storageRows(), geometry_.hiddenSize),
                  .output = rowsOf<float>(logits, first, plan.storageRows(), geometry_.vocabularySize),
                  .scratch = scratch},
                 head, plan);
    }
  }
  if (finish && geometry_.finishesLogits())
    ops::LogitFinish::add(graph, std::move(logits), geometry_.vocabularySize, rows, geometry_.logitFinish());
}

void QwenTarget::addCapture(metal::CommandGraph &graph, uint32_t slot, metal::MetalBuffer output,
                            uint32_t sourceRow, metal::MetalBuffer captured, uint32_t destinationRow,
                            uint32_t rows) const {
  const uint32_t width = geometry_.hiddenSize, capturedWidth = geometry_.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("Qwen target capture slot past the captured hidden rows");
  ops::RowCopy::add(graph, std::move(output), {sourceRow, width, 0}, std::move(captured),
                    {destinationRow, capturedWidth, slot * width}, rows, width);
}

void QwenTarget::addDraftCapture(const PrefillStep &step, uint32_t id, metal::MetalBuffer rows) const {
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(id))
      addCapture(step.graph, *slot, rows, 0, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, id, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t count) {
    addCapture(step.graph, slot, rows, source, step.buffers.captured, destination, count);
  });
}

namespace {

// The rows a mixer's output projection adds to the layer's input rows into.
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenGdnWeights &) {
  return b.gdnOutput;
}
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenAttentionWeights &) {
  return b.attentionOutput;
}

// The Qwen3.5 architecture: Qwen3.8-27B (model/Qwen3_8.hpp, a dense FFN),
// Qwen3.6-35B-A3B (model/Qwen3_6Moe.hpp, a sparse MoE) and Flint
// (model/Flint.hpp: every layer attends, with its sinks, and its FFN is dense
// on the leading layers and a MoE block on the others). Layer l reads its
// input rows from buffers.hidden[l & 1]; its mixer and its FFN each read the
// RMS norm of the rows before them and add their output to them, into the
// other buffer. The layers the draft reads copy their output rows into the
// captured rows, and the head reads the final norm of the last layer's.
template <class Layout, class Layer> class Qwen3_5Target final : public QwenTarget {
public:
  Qwen3_5Target(const QwenTargetWeights<Layout, Layer> &weights, const QwenTargetGeometry &geometry,
                metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
    static_assert(Layout{}.relativeAttention().empty(), "the layout states the attention its target's layers run");
    requireLayers(std::span<const Layer>(weights.layers));
    requireSharedAttention();
    // Its layers' outputs, which their loop captures, and its stored token
    // rows (addDraftEmbedding).
    requireDraftRows(false, false);
  }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *aneFfn) override {
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
    if (!moeTraceDirectory().empty() && std::ranges::any_of(chunks, [](const auto &chunk) {
          return !chunk.decode && chunk.rows == 98;
        }) && chunks.size() != 1)
      throw std::runtime_error("MoE trace requires exactly one prefill chunk");
#endif
    std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn);
    for (PrefillStep &step : steps) planAttention(step);
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override {
    addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                      std::move(logits), rows, scratch);
  }

private:
  const ops::NormWeights *headNorm() const noexcept override { return &weights_.finalNorm; }
  // The shared prefill's layer loop runs the family's (QwenTarget::addPrefillLayers).
  friend class QwenTarget;

  void addPrefillBegin(PrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t index) const {
    return std::holds_alternative<QwenAttentionWeights>(weights_.layers[index].mixer);
  }
  // A layer whose output work runs on read rows alone (planOutputRows) ends
  // them over its input's first rows, which its mixer has read, and
  // addPrefillExperts places them.
  void addPrefillLayer(PrefillStep &step, uint32_t index) const {
    step.layer = index;
    const Layer &layer = weights_.layers[index];
    const QwenTargetPrefillBuffers &b = step.buffers;
    const metal::MetalBuffer input = b.hidden[index & 1];
    planOutputRows(step, index);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
    auto *trace = mixer_replay::active;
    if (trace && index == 9 && !step.decode) {
      if (step.sequences.size() != 1 || !step.readRows.empty() ||
          !std::holds_alternative<QwenGdnWeights>(layer.mixer))
        throw std::logic_error("mixer replay requires one full GDN prefill sequence");
      const auto &sequence = step.sequences.front();
      const auto *adapter = sequence.request.adapter;
      if (!adapter || adapter != trace->expectedAdapter || sequence.rowBegin != 0 ||
          sequence.rows != step.rows || sequence.chunk.committed_tokens + sequence.rows > mixerReplayRows)
        throw std::logic_error("mixer replay unexpected sequence or adapter");
      for (const auto kind : {PeftProjection::GdnQkv, PeftProjection::GdnZ, PeftProjection::GdnB,
                              PeftProjection::GdnA, PeftProjection::GdnOutput}) {
        if (adapter->find({index, kind, 0}) ||
            (kind == PeftProjection::GdnOutput ? adapter->findOutputOverride({index, kind, 0})
                                               : adapter->findGdnInputOverride({index, kind, 0})))
          throw std::logic_error("mixer replay requires an unmodified GDN");
      }
      for (const auto kind : {AdapterNorm::MixerInput, AdapterNorm::PostAttention, AdapterNorm::GdnOutput})
        if (adapter->findNorm({index, kind}))
          throw std::logic_error("mixer replay requires unmodified norms");
      for (const auto kind : {AdapterVector::GdnConvolution, AdapterVector::GdnDecay, AdapterVector::GdnTimeBias})
        if (adapter->findVector({index, kind}))
          throw std::logic_error("mixer replay requires unmodified GDN vectors");
      const uint32_t hidden = geometry_.hiddenSize;
      const auto allocateHistory = [&](mixer_replay::Record &record) {
        if (record.input) return;
        const uint64_t bytes = uint64_t{mixerReplayRows} * hidden * sizeof(uint16_t);
        record.input = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "mixer replay input");
        record.residual = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "mixer replay residual");
        record.normalized = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "mixer replay normalized");
      };
      auto &natural = trace->natural;
      allocateHistory(natural);
      uint32_t offset = 0;
      for (const auto &[first, count] : natural.tiles) { (void)first; offset += count; }
      if (sequence.chunk.committed_tokens != offset ||
          (trace->gpu && (sequence.rows != 128 || (offset != 0 && offset != 128))) ||
          (!trace->gpu && (sequence.rows != mixerReplayRows || offset != 0)))
        throw std::logic_error("mixer replay requires the 256-row fixture and its two 128-row chunks");
      if (offset + sequence.rows > mixerReplayRows)
        throw std::logic_error("mixer replay history overflow");
      natural.tiles.emplace_back(sequence.chunk.committed_tokens, sequence.rows);
      mixerReplayCopy(step.graph, input, 0, natural.input, offset, sequence.rows, hidden);
      if (natural.tiles.size() == 1) {
        const auto conv = sequence.convolutionIn[step.gdnLayer];
        const auto recurrent = sequence.recurrentIn[step.gdnLayer];
        natural.coldConvolution = backend_.allocateBuffer(conv.sizeBytes(), metal::BufferStorage::Shared, "mixer replay cold convolution");
        natural.coldRecurrent = backend_.allocateBuffer(recurrent.sizeBytes(), metal::BufferStorage::Shared, "mixer replay cold recurrent");
        mixerReplayStateCopy(step.graph, conv, natural.coldConvolution);
        mixerReplayStateCopy(step.graph, recurrent, natural.coldRecurrent);
      }
      if (trace->gpu) {
        auto &crossed = trace->crossed;
        allocateHistory(crossed);
        const auto gpuOffset = mixerReplayOffset(*trace->gpu, sequence.chunk.committed_tokens, sequence.rows);
        crossed.tiles.emplace_back(sequence.chunk.committed_tokens, sequence.rows);
        mixerReplayCopy(step.graph, trace->gpu->input, gpuOffset, crossed.input, offset, sequence.rows, hidden);
        if (crossed.tiles.size() == 1) {
          crossed.coldConvolution = backend_.allocateBuffer(natural.coldConvolution.sizeBytes(), metal::BufferStorage::Shared, "crossed cold convolution");
          crossed.coldRecurrent = backend_.allocateBuffer(natural.coldRecurrent.sizeBytes(), metal::BufferStorage::Shared, "crossed cold recurrent");
          crossed.handoffConvolution = backend_.allocateBuffer(natural.coldConvolution.sizeBytes(), metal::BufferStorage::Shared, "crossed convolution handoff");
          crossed.handoffRecurrent = backend_.allocateBuffer(natural.coldRecurrent.sizeBytes(), metal::BufferStorage::Shared, "crossed recurrent handoff");
          mixerReplayStateCopy(step.graph, natural.coldConvolution, crossed.coldConvolution);
          mixerReplayStateCopy(step.graph, natural.coldRecurrent, crossed.coldRecurrent);
        } else if (crossed.tiles.size() != 2) {
          throw std::logic_error("mixer replay requires exactly two crossed chunks");
        }
        auto crossSequence = sequence;
        std::vector<metal::MetalBuffer> convIn(sequence.convolutionIn.begin(), sequence.convolutionIn.end());
        std::vector<metal::MetalBuffer> convOut(sequence.convolutionOut.begin(), sequence.convolutionOut.end());
        std::vector<metal::MetalBuffer> recurrentIn(sequence.recurrentIn.begin(), sequence.recurrentIn.end());
        std::vector<metal::MetalBuffer> recurrentOut(sequence.recurrentOut.begin(), sequence.recurrentOut.end());
        const bool first = crossed.tiles.size() == 1;
        convIn[step.gdnLayer] = first ? crossed.coldConvolution : crossed.handoffConvolution;
        recurrentIn[step.gdnLayer] = first ? crossed.coldRecurrent : crossed.handoffRecurrent;
        convOut[step.gdnLayer] = first ? crossed.handoffConvolution : backend_.allocateBuffer(crossed.handoffConvolution.sizeBytes(), metal::BufferStorage::Private, "crossed convolution final");
        recurrentOut[step.gdnLayer] = first ? crossed.handoffRecurrent : backend_.allocateBuffer(crossed.handoffRecurrent.sizeBytes(), metal::BufferStorage::Private, "crossed recurrent final");
        crossSequence.convolutionIn = convIn;
        crossSequence.convolutionOut = convOut;
        crossSequence.recurrentIn = recurrentIn;
        crossSequence.recurrentOut = recurrentOut;
        crossSequence.stateCaptures = {};
        crossSequence.endCodes = {};
        auto crossStep = step;
        crossStep.sequences = std::span(&crossSequence, 1);
        const auto crossInput = backend_.view(crossed.input, uint64_t{offset} * hidden * 2,
                                              uint64_t{sequence.rows} * hidden * 2);
        const auto crossResidual = backend_.view(crossed.residual, uint64_t{offset} * hidden * 2,
                                                 uint64_t{sequence.rows} * hidden * 2);
        const auto crossNormalized = backend_.view(crossed.normalized, uint64_t{offset} * hidden * 2,
                                                   uint64_t{sequence.rows} * hidden * 2);
        const auto &mixer = std::get<QwenGdnWeights>(layer.mixer);
        const auto normalized = addMixerNorm(crossStep, crossInput, layer.inputNorm,
                                             linear(crossStep).plan(mixer.inputProjection, step.rows).input());
        addPrefillMixer(crossStep, mixer, normalized, {crossResidual, crossInput});
        ops::Normalization::addRms(step.graph, crossResidual, layer.postAttentionNorm, crossNormalized,
                                   hidden, sequence.rows);
      }
    }
#endif
    const metal::MetalBuffer residual = std::visit(
        [&](const auto &mixer) {
          const ops::PreparedInput normalized = addMixerNorm(
              step, input, layer.inputNorm, linear(step).plan(mixer.inputProjection, step.rows).input());
          const BlockOutput block{mixerOutput(b, mixer), input};
          addPrefillMixer(step, mixer, normalized, block);
          return block.rows;
        },
        layer.mixer);
#ifdef SPLASH_ANE_FIRST_FFN_CAPTURE
    if (trace && index == 9 && !step.decode) {
      const auto &sequence = step.sequences.front();
      auto &record = trace->natural;
      const auto offset = mixerReplayOffset(record, sequence.chunk.committed_tokens, sequence.rows);
      mixerReplayCopy(step.graph, residual, sequence.rowBegin, record.residual, offset,
                      sequence.rows, geometry_.hiddenSize);
    }
#endif
    addPrefillFfn(step, index, layer, residual, step.readRows.empty() ? b.hidden[(index & 1) ^ 1] : input);
  }
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const { return qwenMoeBlock(weights_.layers[index]); }
  void addPrefillExperts(PrefillStep &step, uint32_t index) const {
    const QwenTargetPrefillBuffers &b = step.buffers;
    if (const ops::BlockMoeWeights *ffn = moe(index)) {
#if defined(SPLASH_MOE_EXPERT_REFERENCE) || defined(SPLASH_MOE_SELECTED_PROBE)
      ops::setMoeReferenceBackend(&backend_);
#endif
      const auto adapters = moeAdapterRanges(step);
      ops::MoE::addRouted(step.graph, step.ffn, *ffn, *step.moe, index, adapters);
#ifdef SPLASH_MOE_TRACE_INSTRUMENTATION
      if (const auto dir = moeTraceDirectory(); !dir.empty() && index == 0 && step.rows == 98 && !step.decode) {
        const auto name = moeTraceVersion(step.sequences[0].request.adapter);
        const auto output = step.ffn.output;
        step.graph.host([dir, name, output] {
          writeMoeTrace(dir / (name + ".output.bf16"), output, uint64_t{98} * 2048 * 2);
        });
      }
#endif
    }
    addReadRows(step, b.hidden[index & 1], b.hidden[(index & 1) ^ 1]);
    // The draft reads its layers' output rows.
    addDraftCapture(step, index, b.hidden[(index & 1) ^ 1]);
  }
  // A decode step's head reads every row's final norm.
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
    if (const QwenTargetDecodeBuffers *d = step.decode)
      addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                        step.buffers.linearScratch, step.buffers.laneRows, d->step.laneCap, step.sequences);
    return hidden;
  }

  // The FFN of layer `index` (QwenTarget::addPrefillDenseFfn and its kin): a
  // dense FFN, or a MoE's routing, whose routed work addPrefillExperts adds.
  void addPrefillFfn(PrefillStep &step, uint32_t index, const Layer &layer, metal::MetalBuffer residual,
                     metal::MetalBuffer output) const {
    if (const std::optional<ops::SwiGluProjections> dense = denseFfn(layer))
      addPrefillDenseFfn(step, index, layer.postAttentionNorm, *dense, std::move(residual), std::move(output));
    else
      addPrefillMoeRouting(step, layer.postAttentionNorm, *qwenMoeBlock(layer), std::move(residual),
                           std::move(output));
  }
  const QwenTargetWeights<Layout, Layer> &weights_;
};

} // namespace

template <class Layout, class Layer>
std::unique_ptr<QwenTarget> makeQwenTarget(const QwenTargetWeights<Layout, Layer> &weights,
                                           const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                                           const ops::ExecutionPlans &operators, uint32_t) {
  return std::make_unique<Qwen3_5Target<Layout, Layer>>(weights, geometry, backend, operators);
}

template std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen3_8Weights &, const QwenTargetGeometry &,
                                                    metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);
template std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen3_6MoeWeights &, const QwenTargetGeometry &,
                                                    metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);
template std::unique_ptr<QwenTarget> makeQwenTarget(const FlintWeights &, const QwenTargetGeometry &,
                                                    metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);

} // namespace splash::model
