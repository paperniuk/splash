#include "ops/MoE.hpp"

#include "metal/GgufRepackPipelines.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "metal/abi/LoRA.h"
#include "model/AdapterExecution.hpp"
#include "ops/BufferExtent.hpp"
#include "ops/LaneBindings.hpp"
#include "ops/RowCopy.hpp"
#ifdef SPLASH_MOE_EXPERT_REFERENCE
#include "tests/engine/qwen4_cpu_oracle.hpp"
#include <cstring>
#endif
#ifdef SPLASH_MOE_SELECTED_PROBE
#include "metal/abi/MoeSelectedProbe.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <fstream>
#endif

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace splash::ops {
#if defined(SPLASH_MOE_EXPERT_REFERENCE) || defined(SPLASH_MOE_SELECTED_PROBE)
thread_local metal::MetalBackend *moeReferenceBackend = nullptr;
void setMoeReferenceBackend(metal::MetalBackend *backend) { moeReferenceBackend = backend; }
#ifdef SPLASH_MOE_SELECTED_PROBE
thread_local std::vector<uint32_t> selectedRequestTokens;
thread_local std::string selectedRequestVersion;
thread_local bool selectedRequestSingle = false;
void setMoeSelectedRequest(std::span<const uint32_t> tokens, const model::AdapterExecutionView *adapter,
                           bool single) {
  selectedRequestTokens.assign(tokens.begin(), tokens.end());
  selectedRequestVersion = adapter ? adapter->versionId() : "";
  selectedRequestSingle = single;
}
#endif
#endif
namespace {
#ifdef SPLASH_MOE_SELECTED_PROBE
struct SelectedProbe {
  metal::MetalBuffer gateParams, downParams, gate, down, intermediate, outputs;
  metal::MetalBuffer selected, weights, input, residual, combined;
  uint32_t routes, hidden, width, experts;
  std::filesystem::path directory;
  std::string version;
  std::vector<uint32_t> requestTokens;
  bool enabled;

  SelectedProbe(const MoePlan &plan, std::filesystem::path dir)
      : routes(plan.shape().routesPerToken()), hidden(plan.shape().hiddenSize),
        width(plan.shape().expertIntermediateSize), experts(plan.shape().experts),
        directory(std::move(dir)), version(selectedRequestVersion), requestTokens(selectedRequestTokens),
        enabled(!directory.empty()) {
    if (!moeReferenceBackend) throw std::logic_error("selected MoE probe backend is unavailable");
    const auto alloc = [&](uint64_t bytes) {
      return moeReferenceBackend->allocateBuffer(bytes, metal::BufferStorage::Shared, "selected-moe-probe");
    };
    gateParams = alloc(sizeof(MoeSelectedProbeParams));
    downParams = alloc(sizeof(MoeSelectedProbeParams));
    const MoeSelectedProbeParams gp{0, routes, width, enabled}, dp{0, routes, hidden, enabled};
    std::memcpy(gateParams.contents(), &gp, sizeof(gp));
    std::memcpy(downParams.contents(), &dp, sizeof(dp));
    gate = alloc(enabled ? uint64_t{4} * routes * width * sizeof(float) : sizeof(float));
    down = alloc(enabled ? uint64_t{2} * routes * hidden * sizeof(float) : sizeof(float));
    if (!enabled) return;
    std::fill_n(static_cast<float *>(gate.contents()), gate.sizeBytes() / sizeof(float),
                std::numeric_limits<float>::quiet_NaN());
    std::fill_n(static_cast<float *>(down.contents()), down.sizeBytes() / sizeof(float),
                std::numeric_limits<float>::quiet_NaN());
    intermediate = alloc(uint64_t{routes} * width * 2);
    outputs = alloc(uint64_t{routes} * hidden * 2);
    selected = alloc(uint64_t{routes} * 4);
    weights = alloc(uint64_t{routes} * 4);
    input = alloc(uint64_t{hidden} * 2);
    residual = alloc(uint64_t{hidden} * 2);
    combined = alloc(uint64_t{hidden} * 2);
    for (const auto &buffer : {intermediate, outputs, input, residual, combined})
      std::fill_n(static_cast<uint16_t *>(buffer.contents()), buffer.sizeBytes() / sizeof(uint16_t), uint16_t{0x7fc0});
    std::fill_n(static_cast<uint32_t *>(selected.contents()), routes, std::numeric_limits<uint32_t>::max());
    std::fill_n(static_cast<float *>(weights.contents()), routes, std::numeric_limits<float>::quiet_NaN());
  }

  void bind(metal::CommandGraph &graph, uint32_t index, metal::MetalBuffer data,
            metal::MetalBuffer params, metal::MetalBuffer routesBuffer = {}) const {
    auto &dispatch = const_cast<metal::ComputeDispatch &>(graph.dispatches().back());
    dispatch.buffers.push_back({index++, std::move(data)});
    if (routesBuffer) dispatch.buffers.push_back({index++, std::move(routesBuffer)});
    dispatch.buffers.push_back({index, std::move(params)});
  }

  void gather(metal::CommandGraph &graph, metal::MetalBuffer source, metal::MetalBuffer routeRows,
              metal::MetalBuffer destination, uint32_t columns) const {
    const MoeSelectedProbeParams params{0, routes, columns, 1};
    graph.add("moe_selected_gather", {source, routeRows, destination}, params,
              {(uint64_t{routes} * columns + 255) / 256, 1, 1});
  }

  void write() const {
    const auto requireFloat = [](const metal::MetalBuffer &buffer) {
      const auto *values = static_cast<const float *>(buffer.contents());
      for (size_t i = 0; i < buffer.sizeBytes() / sizeof(float); ++i)
        if (!std::isfinite(values[i])) throw std::runtime_error("selected MoE capture has unwritten or nonfinite float cells");
    };
    const auto requireBfloat = [](const metal::MetalBuffer &buffer) {
      const auto *values = static_cast<const uint16_t *>(buffer.contents());
      for (size_t i = 0; i < buffer.sizeBytes() / sizeof(uint16_t); ++i)
        if ((values[i] & 0x7f80u) == 0x7f80u)
          throw std::runtime_error("selected MoE capture has unwritten or nonfinite bfloat cells");
    };
    requireFloat(gate); requireFloat(down); requireFloat(weights);
    for (const auto &buffer : {intermediate, outputs, input, residual, combined}) requireBfloat(buffer);
    const auto *ids = static_cast<const uint32_t *>(selected.contents());
    for (uint32_t i = 0; i < routes; ++i)
      if (ids[i] == std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("selected MoE capture has unwritten expert IDs");
    const auto save = [&](const char *name, const metal::MetalBuffer &buffer) {
      std::ofstream out(directory / name, std::ios::binary | std::ios::trunc);
      out.write(static_cast<const char *>(buffer.contents()), buffer.sizeBytes());
      if (!out) throw std::runtime_error("cannot write selected MoE capture");
    };
    save("selected_experts.u32", selected); save("routing_weights.f32", weights);
    save("input.bf16", input); save("residual.bf16", residual); save("combined.bf16", combined);
    save("expert_outputs.bf16", outputs); save("intermediate.bf16", intermediate);
    std::ofstream tokenOut(directory / "request_tokens.u32", std::ios::binary | std::ios::trunc);
    tokenOut.write(reinterpret_cast<const char *>(requestTokens.data()), requestTokens.size() * sizeof(uint32_t));
    if (!tokenOut) throw std::runtime_error("cannot write selected MoE request tokens");
    save("gate_up.f32", gate); save("down.f32", down);
    std::ofstream out(directory / "capture.json", std::ios::trunc);
    out << "{\"capture_fired\":true,\"layer\":0,\"token_row\":0,\"routes\":" << routes
        << ",\"hidden_size\":" << hidden << ",\"intermediate_size\":" << width
        << ",\"routed_expert_count\":" << experts
        << ",\"adapter_version\":\"" << version << "\"}\n";
    if (!out) throw std::runtime_error("cannot write selected MoE metadata");
  }
};
#endif


// A GGUF tensor of output x input weights, of a GGUF_FMT_* format unless
// they are float.
void requireShape(const QuantizedSegment &segment, uint32_t output, uint32_t input, bool floatWeights,
                  const std::string &name) {
  if (segment.isFloat() != floatWeights || (!floatWeights && segment.formatId >= GGUF_FMT_COUNT) ||
      segment.outputSize != output || segment.inputSize != input)
    throw std::invalid_argument(name + " does not match the plan");
}

// A GGUF tensor of output x input weights, and the planes of its GGUF_FMT_*
// format; what reads a float tensor checks its fp32 values.
void requireSegment(const QuantizedSegment &segment, uint32_t output, uint32_t input, bool floatWeights,
                    const std::string &name) {
  requireShape(segment, output, input, floatWeights, name);
  if (!floatWeights) requireSegmentPlanes(segment, name);
}

// Every weight the plan's dispatches read. The router runs through
// addGgufFloat, which checks its weights. The expert kernels reach the routed
// experts' chunks by address, where no binding's check guards them: their
// views were checked where they were made (ExpertChunks::of), for the
// block's slots and routed formats and sizes.
void validate(const BlockMoeWeights &weights, MoeShape shape) {
  const uint32_t hidden = shape.hiddenSize, intermediate = shape.expertIntermediateSize;
  requireSegment(weights.router, shape.experts, hidden, true, "MoE router");
  if (shape.sharedGate) {
    requireSegment(weights.sharedScalarGate, 1, hidden, true, "MoE shared scalar gate");
    // The select kernel reads the scalar gate's fp32 weights.
    if (weights.sharedScalarGate.formatId != QuantizedSegment::kFloat32)
      throw std::invalid_argument("the MoE shared scalar gate is not F32");
    requireBytes(weights.sharedScalarGate.plane0, uint64_t{hidden} * sizeof(float), "MoE shared scalar gate weight");
  }
  if (shape.selectionBias)
    requireBytes(weights.selectionBias, uint64_t{shape.experts} * sizeof(float), "MoE selection bias");
  requireBytes(weights.expertScales, uint64_t{3} * shape.experts * sizeof(float), "MoE expert scales");
  if (!weights.slots) throw std::invalid_argument("MoE routed experts have no slots");
  requireBytes(weights.slotTable, uint64_t{shape.experts} * sizeof(uint32_t), "MoE slot table");
  if (weights.stream)
    requireBytes(weights.loadSlotTable, uint64_t{shape.experts} * sizeof(uint32_t), "MoE load slot table");
  for (const auto &[projection, name, output, input] :
       {std::tuple{&weights.gate, "gate", intermediate, hidden}, std::tuple{&weights.up, "up", intermediate, hidden},
        std::tuple{&weights.down, "down", hidden, intermediate}}) {
    requireShape(projection->routed, weights.slots * output, input, false, std::string("MoE expert ") + name);
    if (shape.sharedSlices)
      requireSegment(projection->shared, shape.sharedSlices * output, input, false, std::string("MoE shared ") + name);
  }
  if (weights.chunks.empty()) throw std::invalid_argument("MoE routed experts have no chunks");
  if (!weights.chunks.checkedFor(weights.slots, weights.gate.routed, weights.up.routed, weights.down.routed))
    throw std::invalid_argument("MoE expert chunks were checked for another block");
}

MoeWorkspace workspaceFor(MoeShape shape, uint32_t rows, uint32_t tileRows, bool int8Passes, bool narrow) {
  if (!shape.valid())
    throw std::invalid_argument("invalid MoE workspace shape");
  const uint64_t routes = uint64_t{rows} * shape.routesPerToken();
  const uint32_t tiles = moeMaximumTiles(rows, shape, tileRows);
  // A grouped row per route; the grouped input and the intermediate, which
  // the passes' matmuls read, hold tileRows - 1 rows more, which a last
  // tile's matmul may read past its live rows (moe_matmul_rows).
  const uint64_t matmulRows = routes + tileRows - 1;
  // The router's fp32 scores, a row of routerWidth() expert slots per row,
  // live in the grouped input until the gather overwrites them; a narrow
  // step's passes read its rows in place, its grouped input the scores alone.
  const uint64_t scoreBytes = uint64_t{rows} * shape.routerWidth() * sizeof(float);
  const uint64_t groupedBytes = narrow ? 0 : tableBytes(shape.hiddenSize, matmulRows);
  // The int8 passes' codes and scales (addGgufPrefillInt8Quantize): the
  // chunk's rows of the hidden size, and a grouped row per route of the
  // larger of it and the intermediate size, the gate/up input's then down's.
  // The int8 tile reads a tile's live rows alone, so neither holds a row more.
  const uint32_t widest = std::max(shape.hiddenSize, shape.expertIntermediateSize);
  return {routes * sizeof(uint32_t), routes * sizeof(float),
          uint64_t{tiles} * sizeof(MoeTileDescriptor), sizeof(MoeTileCount),
          routes * sizeof(uint32_t), routes * sizeof(uint32_t), uint64_t{shape.experts} * sizeof(uint32_t),
          std::max(groupedBytes, scoreBytes),
          matmulRows * shape.expertIntermediateSize * sizeof(uint16_t),
          routes * shape.hiddenSize * sizeof(uint16_t),
          int8Passes ? gguf_prefill_int8_table_bytes(shape.hiddenSize, rows) : 0,
          int8Passes ? gguf_prefill_int8_scale_bytes(shape.hiddenSize, rows) : 0,
          int8Passes ? gguf_prefill_int8_table_bytes(widest, routes) : 0,
          int8Passes ? gguf_prefill_int8_scale_bytes(widest, routes) : 0};
}

// The shape's compiled routing (MoeShape::compiledRouting).
const CompiledMoeRouting &compiledRouting(MoeShape shape) {
  if (const CompiledMoeRouting *compiled = shape.compiledRouting()) return *compiled;
  throw std::invalid_argument("no MoE kernel routes the shape's router, shared slices and experts");
}

// A routing kernel's instance for the shape's router width (past
// SPLASH_MOE_EXPERT_SLOTS experts, the softmax routing's wide one) and its
// compiled routing's `suffix`.
std::string routingKernel(std::string name, MoeShape shape, std::string_view CompiledMoeRouting::*suffix) {
  static_assert(SPLASH_MOE_WIDE_EXPERT_SLOTS == 512, "the wide routing kernels are the _e512 instances");
  if (shape.routerWidth() == SPLASH_MOE_WIDE_EXPERT_SLOTS) name += "_e512";
  name += compiledRouting(shape).*suffix;
  return name;
}

// The formats an expert pass decodes, its pipeline's function constants:
// each once in ascending order, the last repeated past them, so passes of one
// format set share a pipeline (moe_gguf.metal, moe_formats).
template <size_t Count>
std::array<uint32_t, Count> passFormats(std::array<uint32_t, Count> formats) {
  std::sort(formats.begin(), formats.end());
  const auto distinct = std::unique(formats.begin(), formats.end());
  std::fill(distinct, formats.end(), distinct[-1]);
  return formats;
}

// The expert passes over the grouped tiles `range` names (MOE_TILES_*), each
// on the grid of those live tiles that the grouping wrote (MoeTileCount),
// within the column tiles of `group` and maximumTiles(), the routed experts in
// the slots `slots` names: gate and up in one pass
// (moe_expert_gguf_m<rows>_gate_up[_mixed], whose simdgroups each decode
// their own pass's formats) to expertIntermediate, from the grouped rows the
// gather writes into groupedInput or, a narrow step's (MoePlan::narrow), from
// its input rows in place through the grouped routes (MoeGgufGateUpParams),
// then down to expertOutput (moe_expert_gguf_m<rows>_down), each times its
// experts' scales (BlockMoeWeights::expertScales).
void addExperts(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                const metal::MetalBuffer &slots, const MoePlan &plan, const MoeGroupParams &group, uint32_t range,
                uint32_t layer, std::span<const MoeAdapterRange> adapters, bool direct = false
#ifdef SPLASH_MOE_SELECTED_PROBE
                , std::shared_ptr<SelectedProbe> probe = {}
#endif
                ) {
#ifdef SPLASH_MOE_SELECTED_PROBE
  if (!probe) probe = std::make_shared<SelectedProbe>(plan, std::filesystem::path{});
#endif
  const MoeScratch &scratch = buffers.scratch;
  const MoeShape shape = plan.shape();
  const uint32_t tiles = plan.maximumTiles();
  // A pass's kernel, of its tile rows and K partitions.
  const bool mma = plan.configuration().ggufTile == MoeGgufTile::Mma;
  const auto kernel = [&](uint32_t partitions) {
    return std::string(mma ? "moe_expert_gguf_mma_m" : "moe_expert_gguf_m") + std::to_string(plan.tileRows()) +
           (partitions > 1 ? "k" + std::to_string(partitions) : "");
  };
  const uint32_t gateUpPartitions = plan.configuration().gateUpPartitions,
                 downPartitions = plan.configuration().downPartitions;
  // The passes' instances for the shape's shared slices.
  const std::string slices(compiledRouting(shape).slicesSuffix);
  const size_t gateUpOffset = range == MOE_TILES_LOADED     ? offsetof(MoeTileCount, loaded_gate_up_grid)
                              : range == MOE_TILES_RESIDENT ? offsetof(MoeTileCount, resident_gate_up_grid)
                                                            : offsetof(MoeTileCount, gate_up_grid);
  const size_t downOffset = range == MOE_TILES_LOADED     ? offsetof(MoeTileCount, loaded_down_grid)
                            : range == MOE_TILES_RESIDENT ? offsetof(MoeTileCount, resident_down_grid)
                                                          : offsetof(MoeTileCount, down_grid);
  const metal::IndirectGrid gateUpGrid{scratch.tileCount, gateUpOffset};
  const metal::IndirectGrid downGrid{scratch.tileCount, downOffset};
  const uint32_t floorSlots = weights.chunks.floorSlots(), chunkSlots = weights.chunks.chunkSlots();
  const uint32_t hidden = shape.hiddenSize;
  const uint32_t intermediate = shape.expertIntermediateSize;
  // A block without a shared expert binds its slot table in the shared
  // planes' slots and decodes its routed formats alone.
  const auto sharedOf = [&](const BlockExpertProjection &p) {
    if (shape.sharedSlices) return p;
    return BlockExpertProjection{p.routed, QuantizedSegment::planes(p.routed.formatId, 0, p.routed.inputSize, slots,
                                                                    slots, slots)};
  };
  const BlockExpertProjection gate = sharedOf(weights.gate), up = sharedOf(weights.up), down = sharedOf(weights.down);
  // One pair table where gate and up share their formats, one each otherwise.
  const bool mixed = gate.routed.formatId != up.routed.formatId || gate.shared.formatId != up.shared.formatId;
  const std::string activation(compiledRouting(shape).activationSuffix);
  MoeLoraFuseParams lora{};
  lora.base = MoeGgufGateUpParams{hidden, intermediate, shape.experts, gate.routed.formatId,
      gate.shared.formatId, up.routed.formatId, up.shared.formatId, floorSlots, chunkSlots, range,
      plan.narrow() ? plan.rows() : 0, shape.routesPerToken()};
  lora.laneCount = buffers.lanes;
  lora.maxGroupedRows = tiles * plan.tileRows();
  lora.sharedSlices = shape.sharedSlices;
  lora.sourceInputRows = direct || plan.narrow();
  std::array<const model::AdapterExecutionView *, SPLASH_MAXIMUM_BATCH_WIDTH> owners{};
  if (buffers.lanes) {
    lora.ownerCount = buffers.lanes;
    owners = buffers.adapterOwners;
  } else {
    if (adapters.size() > SPLASH_MAXIMUM_BATCH_WIDTH)
      throw std::invalid_argument("too many MoE adapter owners");
    for (const auto &adapter : adapters) {
      if (adapter.rowBegin >= adapter.rowEnd || adapter.rowEnd > plan.rows())
        throw std::invalid_argument("invalid MoE adapter row range");
      const uint32_t i = lora.ownerCount++;
      owners[i] = adapter.adapter;
      lora.rowBegin[i] = adapter.rowBegin;
      lora.rowEnd[i] = adapter.rowEnd;
    }
  }
  const bool hasExpertAdapter = std::ranges::any_of(std::span(owners).first(lora.ownerCount), [layer](const auto *owner) {
    return owner && (owner->expertLayer(layer) || owner->fullExpertLayer(layer));
  });
  std::shared_ptr<std::vector<metal::MetalBuffer>> addresses;
  const metal::MetalBuffer fallback = scratch.groupedRoutes;
  uint32_t gateLoraMask = 0, gateFullMask = 0, downLoraMask = 0, downFullMask = 0;
  if (hasExpertAdapter) {
    addresses = std::make_shared<std::vector<metal::MetalBuffer>>(*weights.chunks.planes());
    lora.groupedRoutesAddress = static_cast<uint32_t>(addresses->size());
    addresses->push_back(scratch.groupedRoutes);
    lora.laneRowsAddress = static_cast<uint32_t>(addresses->size());
    addresses->push_back(buffers.lanes ? buffers.laneRows : fallback);
    lora.ownerAddressBase = static_cast<uint32_t>(addresses->size());
    for (uint32_t i = 0; i < lora.ownerCount; ++i) {
      const auto *expert = owners[i] ? owners[i]->expertLayer(layer) : nullptr;
      if (expert) {
        lora.presentMask |= 1u << i;
        if (expert->projectionMask & 3) gateLoraMask |= 1u << i;
        if (expert->projectionMask & 4) downLoraMask |= 1u << i;
        lora.rankStride[i] = expert->maxRank;
        if (expert->maxRank && owners[i]->scratch().sizeBytes() <
            uint64_t{(expert->projectionMask & 3) ? 2u : 1u} * lora.maxGroupedRows * expert->maxRank * sizeof(float))
          throw std::invalid_argument("MoE adapter rank scratch is too small");
        addresses->insert(addresses->end(), {expert->weights, expert->entries,
                          expert->maxRank ? owners[i]->scratch() : expert->weights});
      } else {
        addresses->insert(addresses->end(), {fallback, fallback, fallback});
      }
    }
    lora.fullAddressBase = static_cast<uint32_t>(addresses->size());
    for (uint32_t i = 0; i < lora.ownerCount; ++i) {
      const auto *full = owners[i] ? owners[i]->fullExpertLayer(layer) : nullptr;
      if (full) {
        lora.fullPresentMask |= 1u << i;
        if (full->projectionMask & 3) gateFullMask |= 1u << i;
        if (full->projectionMask & 4) downFullMask |= 1u << i;
        addresses->insert(addresses->end(), {full->weights, full->entries,
                          (full->projectionMask & 3) ? owners[i]->fullExpertWorkspace() : fallback});
      } else {
        addresses->insert(addresses->end(), {fallback, fallback, fallback});
      }
    }
  }
  const bool adaptedGateUp = gateLoraMask || gateFullMask;
#ifdef SPLASH_MOE_EXPERT_REFERENCE
  metal::MetalBuffer referenceGate, referenceUp, referenceDown;
  const uint32_t referenceRows = plan.rows() * shape.routesPerToken();
  const bool reference = mma && shape.sharedSlices == 1 && !shape.gateSoftcap &&
                         !graph.preparesAlternates() && model::referenceEnabled();
  const bool referenceGateSelected = reference && model::referenceHasProjection(layer, "shared_expert.gate_proj");
  const bool referenceUpSelected = reference && model::referenceHasProjection(layer, "shared_expert.up_proj");
  const bool referenceDownSelected = reference && model::referenceHasProjection(layer, "shared_expert.down_proj");
  if (mma) {
    if (!moeReferenceBackend) throw std::logic_error("MoE reference backend is unavailable");
    referenceGate = moeReferenceBackend->allocateBuffer(uint64_t{referenceRows} * intermediate * sizeof(float),
                                                         metal::BufferStorage::Shared, "reference-moe-gate");
    referenceUp = moeReferenceBackend->allocateBuffer(uint64_t{referenceRows} * intermediate * sizeof(float),
                                                       metal::BufferStorage::Shared, "reference-moe-up");
    referenceDown = moeReferenceBackend->allocateBuffer(uint64_t{referenceRows} * hidden * sizeof(float),
                                                         metal::BufferStorage::Shared, "reference-moe-down");
  }
  const auto applyReference = [&](metal::MetalBuffer source, metal::MetalBuffer first, metal::MetalBuffer second,
                                  uint32_t inputSize, uint32_t outputSize, bool originalRows,
                                  bool firstSelected, bool secondSelected, const char *firstName,
                                  const char *secondName) {
    const uint32_t sourceRows = originalRows ? plan.rows() : referenceRows;
    const auto inputCopy = moeReferenceBackend->allocateBuffer(uint64_t{sourceRows} * inputSize * sizeof(uint16_t),
                                                                metal::BufferStorage::Shared, "reference-moe-input");
    const auto tileCopy = moeReferenceBackend->allocateBuffer(uint64_t{tiles} * sizeof(MoeTileDescriptor),
                                                               metal::BufferStorage::Shared, "reference-moe-tiles");
    const auto countCopy = moeReferenceBackend->allocateBuffer(sizeof(MoeTileCount),
                                                                metal::BufferStorage::Shared, "reference-moe-count");
    const auto routesCopy = moeReferenceBackend->allocateBuffer(uint64_t{referenceRows} * sizeof(uint32_t),
                                                                 metal::BufferStorage::Shared, "reference-moe-routes");
    const auto copy = [&](metal::MetalBuffer from, metal::MetalBuffer to, uint32_t halfwords) {
      RowCopy::add(graph, from, {0, halfwords, 0}, to, {0, halfwords, 0}, 1, halfwords);
    };
    copy(source, inputCopy, sourceRows * inputSize);
    copy(scratch.tileDescriptors, tileCopy, tiles * sizeof(MoeTileDescriptor) / 2);
    copy(scratch.tileCount, countCopy, sizeof(MoeTileCount) / 2);
    copy(scratch.groupedRoutes, routesCopy, referenceRows * sizeof(uint32_t) / 2);
    graph.host([=] {
      const auto *descriptors = static_cast<const MoeTileDescriptor *>(tileCopy.contents());
      const auto *count = static_cast<const MoeTileCount *>(countCopy.contents());
      const auto *routes = static_cast<const uint32_t *>(routesCopy.contents());
      const auto *inputs = static_cast<const uint16_t *>(inputCopy.contents());
      std::vector<uint32_t> grouped, rowIds;
      for (uint32_t t = range == MOE_TILES_LOADED ? count->resident : 0;
           t < (range == MOE_TILES_RESIDENT ? count->resident : count->tiles); ++t) {
        if (descriptors[t].expert != shape.experts) continue;
        for (uint32_t r = 0; r < descriptors[t].rows; ++r) {
          const uint32_t row = descriptors[t].first_row + r;
          grouped.push_back(row);
          rowIds.push_back(routes[row] / shape.routesPerToken());
        }
      }
      if (grouped.empty()) return;
      std::vector<uint16_t> packedInput(uint64_t{grouped.size()} * inputSize);
      std::vector<float> packedOutput(uint64_t{grouped.size()} * outputSize);
      for (size_t r = 0; r < grouped.size(); ++r)
        std::memcpy(packedInput.data() + r * inputSize,
                    inputs + uint64_t{originalRows ? rowIds[r] : grouped[r]} * inputSize,
                    uint64_t{inputSize} * sizeof(uint16_t));
      const auto update = [&](metal::MetalBuffer output, const char *name) {
        auto *values = static_cast<float *>(output.contents());
        for (size_t r = 0; r < grouped.size(); ++r)
          std::memcpy(packedOutput.data() + r * outputSize, values + uint64_t{grouped[r]} * outputSize,
                      uint64_t{outputSize} * sizeof(float));
        model::referenceExpertUpdate(layer, name, packedInput.data(), packedOutput.data(),
                                     static_cast<uint32_t>(grouped.size()), inputSize, outputSize, rowIds.data());
        for (size_t r = 0; r < grouped.size(); ++r)
          std::memcpy(values + uint64_t{grouped[r]} * outputSize, packedOutput.data() + r * outputSize,
                      uint64_t{outputSize} * sizeof(float));
      };
      if (firstSelected) update(first, firstName);
      if (secondSelected) update(second, secondName);
    });
  };
#endif
  if (lora.fullPresentMask) {
    graph.add("moe_full_expert_tile_mask_fused", {scratch.tileDescriptors, scratch.tileCount}, lora,
              {tiles, 1, 1}, {1, 1, 1});
    graph.addresses(addresses);
  }
  if (gateLoraMask) {
    graph.add("lora_expert_gate_up_ax",
              {(direct || plan.narrow()) ? buffers.input : scratch.groupedInput,
               scratch.tileDescriptors, scratch.tileCount}, lora,
              {2, tiles, 1}, {256, 1, 1});
    graph.addresses(addresses, true);
  }
  if (gateFullMask) {
    MoeFullExpertPrecomputeParams full{};
    full.routes_per_row = shape.routesPerToken();
    full.experts = shape.experts;
    full.shared_slices = shape.sharedSlices;
    full.input_size = hidden;
    full.output_size = intermediate;
    full.owner_count = lora.ownerCount;
    full.device_lanes = lora.laneCount;
    full.present_mask = gateFullMask;
    full.tile_range = range;
    full.grouped_input = !lora.sourceInputRows;
    full.max_grouped_rows = lora.maxGroupedRows;
    std::copy(std::begin(lora.rowBegin), std::end(lora.rowBegin), std::begin(full.row_begin));
    std::copy(std::begin(lora.rowEnd), std::end(lora.rowEnd), std::begin(full.row_end));
    auto fullAddresses = std::make_shared<std::vector<metal::MetalBuffer>>(
        addresses->begin() + lora.fullAddressBase, addresses->end());
    for (uint32_t projection = 0; projection < 2; ++projection) {
      full.projection = projection;
      graph.add("moe_full_expert_precompute",
                {(direct || plan.narrow()) ? buffers.input : scratch.groupedInput, scratch.groupedRoutes,
                 scratch.tileDescriptors, scratch.tileCount, buffers.lanes ? buffers.laneRows : fallback}, full,
                {tiles, 1, 1}, {256, 1, 1});
      graph.addresses(fullAddresses, true);
    }
  }
  metal::BufferList gateUpBuffers{
      (direct || plan.narrow()) ? buffers.input : scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,
      direct ? scratch.groupedRoutes : gate.shared.plane0, gate.shared.plane1Slot(), gate.shared.meta,
      up.shared.plane0, up.shared.plane1Slot(), up.shared.meta, scratch.expertIntermediate, slots, weights.expertScales};
  // Only staged kernels bind grouped routes in a separate slot.
  if (!mma) gateUpBuffers.push_back(scratch.groupedRoutes);
#ifdef SPLASH_MOE_EXPERT_REFERENCE
  if (mma) {
    gateUpBuffers.push_back(referenceGate);
    gateUpBuffers.push_back(referenceUp);
  }
#endif
  const auto gateUpKernel = kernel(gateUpPartitions) + (mixed ? "_gate_up_mixed" : "_gate_up") +
                            slices + activation + (direct ? "_routed8" : "");
  if (adaptedGateUp)
    graph.add(gateUpKernel + "_lora", std::move(gateUpBuffers), lora,
              {group.gate_up_columns, tiles, 1}, gateUpGrid, {GGUF_STAGED_THREADS * gateUpPartitions, 1, 1});
  else
    graph.add(gateUpKernel, std::move(gateUpBuffers), lora.base,
              {group.gate_up_columns, tiles, 1}, gateUpGrid, {GGUF_STAGED_THREADS * gateUpPartitions, 1, 1});
  graph.specialize(passFormats<4>({gate.routed.formatId, gate.shared.formatId, up.routed.formatId, up.shared.formatId}));
  graph.addresses(adaptedGateUp ? addresses : weights.chunks.planes());
#ifdef SPLASH_MOE_SELECTED_PROBE
  if (mma) probe->bind(graph, 14, probe->gate, probe->gateParams, scratch.groupedRoutes);
#endif
#ifdef SPLASH_MOE_EXPERT_REFERENCE
  if (referenceGateSelected || referenceUpSelected) {
    applyReference((direct || plan.narrow()) ? buffers.input : scratch.groupedInput,
                   referenceGate, referenceUp, hidden, intermediate, direct || plan.narrow(),
                   referenceGateSelected, referenceUpSelected, "shared_expert.gate_proj", "shared_expert.up_proj");
    const std::array<uint32_t, 2> params{intermediate, range};
    graph.add("moe_expert_gguf_mma_reference_resume",
              {referenceGate, referenceUp, scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount},
              params, {(intermediate + 255u) / 256u, tiles, 1});
  }
#endif
#ifdef SPLASH_MOE_SELECTED_PROBE
  if (probe->enabled)
    probe->gather(graph, scratch.expertIntermediate, scratch.routeRows, probe->intermediate, intermediate);
#endif
  // Down, projection 2 of the routed experts, which it reaches in the chunks.
  metal::BufferList downBuffers{scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount,
                               down.shared.plane0, down.shared.plane1Slot(), down.shared.meta,
                               scratch.expertOutput, slots, weights.expertScales};
#ifdef SPLASH_MOE_EXPERT_REFERENCE
  if (mma) downBuffers.push_back(referenceDown);
#endif
  graph.add(kernel(downPartitions) + "_down" + slices, std::move(downBuffers),
            MoeGgufExpertParams{intermediate, hidden, shape.experts, down.routed.formatId, down.shared.formatId,
                                floorSlots, chunkSlots, range},
            {group.down_columns, tiles, 1}, downGrid, {GGUF_STAGED_THREADS * downPartitions, 1, 1});
  graph.specialize(passFormats<2>({down.routed.formatId, down.shared.formatId}));
  graph.addresses(weights.chunks.planes());
#ifdef SPLASH_MOE_EXPERT_REFERENCE
  if (referenceDownSelected) {
    applyReference(scratch.expertIntermediate, referenceDown, {}, intermediate, hidden, false,
                   true, false, "shared_expert.down_proj", "");
    const std::array<uint32_t, 2> params{hidden, range};
    graph.add("moe_expert_gguf_mma_reference_down_resume",
              {referenceDown, scratch.expertOutput, scratch.tileDescriptors, scratch.tileCount},
              params, {(hidden + 255u) / 256u, tiles, 1});
  }
#endif
  if (downLoraMask) {
    graph.add("lora_expert_down_ax_fused",
              {scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount}, lora,
              {1, tiles, 1}, {256, 1, 1});
    graph.addresses(addresses, true);
  }
  if (downLoraMask || downFullMask) {
    graph.add("lora_expert_down_apply_fused",
              {scratch.expertIntermediate, scratch.expertOutput, scratch.tileDescriptors, scratch.tileCount}, lora,
              {1, tiles, 1}, {256, 1, 1});
    graph.addresses(addresses);
#ifdef SPLASH_MOE_SELECTED_PROBE
    probe->bind(graph, 6, probe->down, probe->downParams);
#endif
  }
}

} // namespace

MoePlan::MoePlan(MoeShape shape, uint32_t rows, MoeConfig config)
    : shape_(shape), rows_(rows), config_(config) {
  // The int8 passes run an expert tile's rows in one int8 tile (moe_expert_int8).
  if (config.int8Passes && tileRows() > GGUF_PREFILL_INT8_ROWS)
    throw std::invalid_argument("invalid MoE int8 passes: expert tiles past the int8 tile's rows");
  if (config.expertTile == MoeExpertTile::M64 && config.ggufTile == MoeGgufTile::Mma)
    throw std::invalid_argument("invalid MoE expert tiles: no 64-row MMA passes");
  // The 64-row passes are compiled for a routing of one shared slice or none
  // (moe_gguf.metal): two slices' (Flint's) chunks never average the routes
  // an expert that select them (selectMoe).
  if (config.expertTile == MoeExpertTile::M64 && shape.sharedSlices == 2)
    throw std::invalid_argument("invalid MoE expert tiles: no 64-row passes for two shared slices");
  // The 8-row passes alone are compiled for two K partitions (moe_gguf.metal).
  for (const uint8_t partitions : {config.gateUpPartitions, config.downPartitions})
    if (partitions != 1 && (partitions != 2 || config.expertTile != MoeExpertTile::M8))
      throw std::invalid_argument("invalid MoE K partitions: 1, or 2 on 8-row expert tiles");
  // A narrow step's in-place matmul is compiled for MOE_NARROW_ROWS rows.
  if (config.narrowRows > MOE_NARROW_ROWS)
    throw std::invalid_argument("invalid MoE narrow rows: past the in-place matmul's");
  workspace_ = workspaceFor(shape, rows, tileRows(), config.int8Passes, narrow());
  maximumTiles_ = moeMaximumTiles(rows, shape, tileRows());
}

namespace {

// A step's grouping into tiles, which its expert passes read: the gate/up
// pass's column tiles are its staged columns. A streamed block's grouping is
// that of a step whose passes run around its load (MoE::add).
MoeGroupParams groupParams(const MoePlan &plan, const BlockMoeWeights &weights) {
  const MoeShape shape = plan.shape();
  // Apple7/8's gate/up pass of split formats runs twice the column tiles (moe_mma_split_format), by the formats its
  // kernel is specialized for (addExperts).
  const bool mma = plan.configuration().ggufTile == MoeGgufTile::Mma;
  const uint32_t gf = shape.sharedSlices ? weights.gate.shared.formatId : weights.gate.routed.formatId;
  const uint32_t uf = shape.sharedSlices ? weights.up.shared.formatId : weights.up.routed.formatId;
  const std::array formats{weights.gate.routed.formatId, gf, weights.up.routed.formatId, uf};
  const bool split = mma && std::ranges::all_of(formats, [&](uint32_t f) {
    return moe_mma_split_format(f, plan.tileRows());
  });
  return {plan.rows(),
          shape.expertsPerToken,
          plan.tileRows(),
          shape.experts,
          shape.expertIntermediateSize / GGUF_STAGED_COLUMNS * (split ? MOE_MMA_SPLIT : 1),
          shape.hiddenSize / GGUF_TILE_COLUMNS,
          weights.stream != nullptr,
          0};
}

// The grouped rows' inputs, which the gate/up pass reads but a narrow step's,
// which reads its rows in place.
void addGather(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan) {
  if (plan.narrow()) return;
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  graph.add("moe_gather_rows",
            {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors,
             scratch.tileCount, scratch.groupedInput},
            MoeGatherParams{shape.hiddenSize, shape.routesPerToken()},
            {plan.maximumTiles(), shape.hiddenSize / 256, 1});
}

// A resident block's passes on int8 activations (MoeConfig::int8Passes):
// the chunk's input rows quantized as the dense prefill quantizes them (per
// row and 64 inputs), their codes and scales gathered by route, the gate into
// expertIntermediate, up times the gate's SiLU over it (both bf16, as the
// staged gate/up pass rounds them; a thread reads each gate element before
// it writes the product there), the intermediate quantized into the grouped
// codes the gate and up passes have read, and down into expertOutput, which
// the combine reads; each pass times its experts' scales
// (BlockMoeWeights::expertScales). The grouped codes and scales hold a row
// per route, the scales' row stride. Each pass is named by its projection's
// format, which its routed and shared experts share where the plan has the
// passes (moeInt8Experts).
void addInt8Experts(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                    const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  const uint32_t rows = plan.rows(), hidden = shape.hiddenSize, intermediate = shape.expertIntermediateSize;
  const uint32_t routes = rows * shape.routesPerToken();
  addGgufPrefillInt8Quantize(graph, buffers.input, scratch.inputCodes, scratch.inputScales, hidden, rows, rows);
  graph.add("moe_gather_int8",
            {scratch.inputCodes, scratch.inputScales, scratch.groupedRoutes, scratch.tileDescriptors,
             scratch.tileCount, scratch.groupedCodes, scratch.groupedScales},
            MoeGatherInt8Params{hidden, shape.routesPerToken(), rows, routes},
            {plan.maximumTiles(), hidden / 256, 1});
  const std::string slices(compiledRouting(shape).slicesSuffix);
  const auto pass = [&](const char *name, const BlockExpertProjection &p, uint32_t k, uint32_t n,
                        const metal::MetalBuffer &output) {
    graph.add(std::string("moe_expert_int8_") + p.routed.name() + "_" + name + slices,
              {scratch.groupedCodes, scratch.groupedScales, scratch.tileDescriptors, scratch.tileCount,
               p.shared.plane0, p.shared.plane1Slot(), p.shared.meta, output, weights.slotTable,
               weights.expertScales},
              MoeInt8ExpertParams{k, n, shape.experts, p.routed.formatId, p.shared.formatId,
                                  weights.chunks.floorSlots(), weights.chunks.chunkSlots(), MOE_TILES_ALL, routes},
              {n / GGUF_TILE_COLUMNS, plan.maximumTiles(), 1}, {GGUF_PREFILL_INT8_THREADS, 1, 1});
    graph.addresses(weights.chunks.planes());
  };
  pass("gate", weights.gate, hidden, intermediate, scratch.expertIntermediate);
  pass("up", weights.up, hidden, intermediate, scratch.expertIntermediate);
  addGgufPrefillInt8Quantize(graph, scratch.expertIntermediate, scratch.groupedCodes, scratch.groupedScales,
                             intermediate, routes, routes);
  pass("down", weights.down, intermediate, hidden, scratch.expertOutput);
}

// The combine, or with `convolution` the combine running a verify step's
// convolution of its rows (MoeCombineConvolution).
void addCombine(metal::CommandGraph &graph, const MoeBuffers &buffers, const MoePlan &plan,
                const MoeCombineConvolution *convolution) {
  const MoeShape shape = plan.shape();
  const MoeScratch &scratch = buffers.scratch;
  const MoeCombineParams params{plan.rows(), shape.hiddenSize, shape.routesPerToken()};
  if (convolution) {
    MoE::addCombineConvolution(
        graph, {scratch.expertOutput, scratch.routeRows, scratch.routingWeights, buffers.residual, params},
        *convolution);
    return;
  }
  graph.add("moe_combine",
            {scratch.expertOutput, scratch.routeRows, scratch.routingWeights,
             buffers.residual, buffers.output},
            params, {plan.rows(), shape.hiddenSize / 256, 1});
}

} // namespace

void MoE::add(metal::CommandGraph &graph, const MoeBuffers &buffers,
              const BlockMoeWeights &weights, const MoePlan &plan,
              uint32_t layer, std::span<const MoeAdapterRange> adapters) {
  addRouting(graph, buffers, weights, plan, false, layer, adapters);
  addRouted(graph, buffers, weights, plan, nullptr, layer, adapters);
}

void MoE::addRouting(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &weights,
                     const MoePlan &plan, bool separateGateUp, uint32_t layer,
                     std::span<const MoeAdapterRange> adapters) {
  static_cast<void>(separateGateUp);
  const MoeShape shape = plan.shape();
  const uint32_t rows = plan.rows();
  validate(weights, shape);
  const MoeWorkspace &required = plan.workspace();
  const uint64_t hiddenRows = uint64_t{rows} * shape.hiddenSize * sizeof(uint16_t);
  requireBytes(buffers.input, uint64_t{plan.inputRows()} * shape.hiddenSize * sizeof(uint16_t), "MoE input");
  requireBytes(buffers.residual, hiddenRows, "MoE residual");
  requireBytes(buffers.output, hiddenRows, "MoE output");
  const MoeScratch &scratch = buffers.scratch;
  for (const MoeScratchField &field : kMoeScratchFields)
    requireBytes(scratch.*field.buffer, required.*field.bytes, field.name);
  // A decode step's lanes' rows, which the selector writes on the device.
  MoeGroupParams group = groupParams(plan, weights);
  const uint32_t lanes = buffers.lanes;
  if (lanes > SPLASH_MAXIMUM_BATCH_WIDTH) throw std::invalid_argument("a MoE step has more lanes than a batch");
  if (lanes) requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "MoE lane rows");
  group.lanes = lanes;
  MoE::addRoutes(graph, buffers.input, weights.router, weights.sharedScalarGate, weights.selectionBias,
                 scratch.groupedInput, scratch.selectedExperts, scratch.routingWeights, rows, shape,
                 plan.configuration().ggufRouterTile, layer, adapters, &buffers);
  // The expert passes launch the live tiles alone, on grids the grouping
  // writes with the tile count: a one-lane 35B decode step fills a median of
  // 30 of the 65 tiles it could, and the idle ones' threadgroups, returning at
  // once, still cost up to 4.8% of a decode cycle (40-core M3 Max). A
  // streamed grouping puts the tiles of experts the slot table marks absent
  // last (MoeTileCount) and copies the table into expertSlots.
  std::vector<metal::MetalBuffer> grouping{scratch.selectedExperts, scratch.tileDescriptors, scratch.tileCount,
                                           scratch.groupedRoutes, scratch.routeRows, weights.slotTable,
                                           scratch.expertSlots};
  if (lanes) grouping.push_back(buffers.laneRows);
  graph.add(routingKernel(lanes ? "moe_group_routes_verified" : "moe_group_routes", shape,
                          &CompiledMoeRouting::slicesSuffix),
            std::move(grouping), group, {1, 1, 1}, {shape.routerWidth(), 1, 1});
  // addExperts derives full-override masks for its execution range after
  // grouping establishes the live rows and their owners.

}

// A streamed block's gather and passes over the experts resident before its
// load, on the grouping's copy of their slots.
void MoE::addResident(metal::CommandGraph &graph, const MoeBuffers &buffers,
                      const BlockMoeWeights &weights, const MoePlan &plan,
                      uint32_t layer, std::span<const MoeAdapterRange> adapters) {
  if (!weights.stream) throw std::invalid_argument("a resident MoE block's experts run after its routing alone");
#ifdef SPLASH_MOE_EXPERT_REFERENCE
  if (model::referenceEnabled())
    throw std::runtime_error("MoE expert reference requires resident experts");
#endif
  addGather(graph, buffers, plan);
  addExperts(graph, buffers, weights, buffers.scratch.expertSlots, plan, groupParams(plan, weights),
             MOE_TILES_RESIDENT, layer, adapters);
}

// A streamed block's passes over the experts its load brought, on the load
// slot table, after addResident's beside the load; a resident block's gather
// and passes over every expert. Then the combine.
void MoE::addRouted(metal::CommandGraph &graph, const MoeBuffers &buffers,
                    const BlockMoeWeights &weights, const MoePlan &plan,
                    const MoeCombineConvolution *convolution,
                    uint32_t layer, std::span<const MoeAdapterRange> adapters) {
  const MoeGroupParams group = groupParams(plan, weights);
  const auto hasExpertAdapter = [layer](const model::AdapterExecutionView *adapter) {
    return adapter && (adapter->expertLayer(layer) || adapter->fullExpertLayer(layer));
  };
  const bool adapted = buffers.lanes ?
      std::ranges::any_of(buffers.adapterOwners, hasExpertAdapter) :
      std::ranges::any_of(adapters, [&](const MoeAdapterRange &owner) { return hasExpertAdapter(owner.adapter); });
#ifdef SPLASH_MOE_SELECTED_PROBE
  std::filesystem::path probeDir;
  if (layer == 0 && adapted && !graph.preparesAlternates()) {
    if (const char *dir = std::getenv("SPLASH_TEST_MOE_SELECTED_DIR"); dir && *dir) {
      const std::filesystem::path candidate(dir);
      if (std::filesystem::remove(candidate / "armed")) {
        if (!selectedRequestSingle || selectedRequestVersion.empty() || selectedRequestTokens.empty())
          throw std::runtime_error("selected MoE probe requires one identified prefill request");
        if (weights.stream || convolution || plan.configuration().ggufTile != MoeGgufTile::Mma)
          throw std::runtime_error("selected MoE probe requires resident MMA passes and ordinary combine");
        probeDir = candidate;
      }
    }
  }
  auto probe = std::make_shared<SelectedProbe>(plan, probeDir);
  if (probe->enabled) {
    const auto copy = [&](metal::MetalBuffer src, metal::MetalBuffer dst, uint32_t halfwords) {
      RowCopy::add(graph, src, {0, halfwords, 0}, dst, {0, halfwords, 0}, 1, halfwords);
    };
    copy(buffers.scratch.selectedExperts, probe->selected, probe->routes * 2);
    copy(buffers.scratch.routingWeights, probe->weights, probe->routes * 2);
    copy(buffers.input, probe->input, probe->hidden);
    copy(buffers.residual, probe->residual, probe->hidden);
  }
#endif
#ifdef SPLASH_MOE_EXPERT_REFERENCE
  if (model::referenceEnabled() && (weights.stream || plan.configuration().int8Passes ||
                                     plan.configuration().ggufTile != MoeGgufTile::Mma || adapted))
    throw std::runtime_error("MoE expert reference requires base-only resident MMA expert passes");
#endif
  if (weights.stream) {
    addExperts(graph, buffers, weights, weights.loadSlotTable, plan, group, MOE_TILES_LOADED, layer, adapters);
  } else if (plan.configuration().int8Passes && !adapted) {
    addInt8Experts(graph, buffers, weights, plan);
  } else {
    const MoeShape shape = plan.shape();
    const bool direct = plan.configuration().ggufTile == MoeGgufTile::Mma && plan.tileRows() == 8 &&
                        shape.gateSoftcap && !shape.sharedSlices && shape.routesPerToken() == 8 &&
                        weights.gate.routed.formatId == GGUF_FMT_NVFP4 && weights.up.routed.formatId == GGUF_FMT_NVFP4;
    if (!direct) addGather(graph, buffers, plan);
    addExperts(graph, buffers, weights, weights.slotTable, plan, group, MOE_TILES_ALL, layer, adapters, direct
#ifdef SPLASH_MOE_SELECTED_PROBE
               , probe
#endif
               );
  }
#ifdef SPLASH_MOE_SELECTED_PROBE
  if (probe->enabled)
    probe->gather(graph, buffers.scratch.expertOutput, buffers.scratch.routeRows, probe->outputs, probe->hidden);
#endif
  addCombine(graph, buffers, plan, convolution);
#ifdef SPLASH_MOE_SELECTED_PROBE
  if (probe->enabled) {
    RowCopy::add(graph, buffers.output, {0, probe->hidden, 0}, probe->combined,
                 {0, probe->hidden, 0}, 1, probe->hidden);
    graph.host([probe] { probe->write(); });
  }
#endif
}

void MoE::addCombineConvolution(metal::CommandGraph &graph, const MoeCombine &combine,
                                const MoeCombineConvolution &convolution) {
  const MoeCombineConvolution &c = convolution;
  // A lane's rows are a threadgroup's, its verify block's at most.
  requireLayoutRows(c.rows, MOE_COMBINE_CONVOLUTION_ROWS);
  const MoeCombineParams &sums = combine.params;
  if (c.shape.channels % MOE_COMBINE_CONVOLUTION_CHANNELS || sums.hidden_size != c.shape.channels ||
      sums.rows != c.rows.rows || !sums.routes_per_row)
    throw std::invalid_argument("invalid MoE combine of a short convolution");
  const uint64_t routes = uint64_t{c.rows.rows} * sums.routes_per_row;
  requireBytes(combine.routeRows, routes * sizeof(uint32_t), "MoE combine route rows");
  requireBytes(combine.routingWeights, routes * sizeof(float), "MoE combine routing weights");
  requireBytes(combine.residual, uint64_t{c.rows.rows} * sums.hidden_size * sizeof(uint16_t), "MoE combine residual");
  const ShortConvolutionParams p =
      ShortConvolution::verifyParams(c.buffers, c.shape, c.stateIn, c.state, c.layout, c.rows, c.tree, c.tape);
  const auto in = laneBindings(c.stateIn);
  graph.add("moe_combine_convolution",
            {combine.expertOutput, combine.routeRows, combine.routingWeights, combine.residual, in[0], in[1], in[2],
             in[3], in[4], in[5], in[6], in[7], c.buffers.taps, c.buffers.residual, c.buffers.output, c.layout, c.tree,
             c.tape},
            MoeCombineConvolutionParams{sums, p},
            {c.shape.channels / MOE_COMBINE_CONVOLUTION_CHANNELS, c.rows.sequences, 1},
            {MOE_COMBINE_CONVOLUTION_CHANNELS, c.rows.bound, 1});
}

void MoE::addRoutes(metal::CommandGraph &graph, const metal::MetalBuffer &input, const QuantizedSegment &router,
                    const QuantizedSegment &sharedScalarGate, const metal::MetalBuffer &selectionBias,
                    const metal::MetalBuffer &scores, const metal::MetalBuffer &selected,
                    const metal::MetalBuffer &routingWeights, uint32_t rows, MoeShape shape, FloatTile routerTile,
                    uint32_t layer, std::span<const MoeAdapterRange> adapters, const MoeBuffers *laneBuffers) {
  // The router's fp32 scores, in the format its checkpoint holds it
  // (BlockMoeWeights), in rows of routerWidth() expert slots, as the select
  // kernel of that width reads, which weights gated shared slices by the
  // sigmoid of the input's product with the scalar gate.
  const uint32_t width = shape.routerWidth();
  const bool hasFullRouter = std::ranges::any_of(adapters, [&](const MoeAdapterRange &range) {
    return range.adapter && range.adapter->findRouterOverride(layer);
  });
  const auto projectRows = [&](const QuantizedSegment &weight, uint32_t begin, uint32_t end) {
    if (begin == end) return;
    const FloatTile tile = routerTile == FloatTile::NeuralAccelerator && end - begin < 16 ?
        FloatTile::Simdgroup : routerTile;
    addGgufFloat(graph, input, weight, scores, end - begin, width, 0,
                 FloatOutput::Float32, tile, begin);
  };
  const bool decoded = laneBuffers && laneBuffers->lanes;
  const model::AdapterExecutionView *routerWorkspace = nullptr;
  if (decoded) for (uint32_t lane = 0; lane < laneBuffers->lanes; ++lane) {
    const auto *owner = laneBuffers->adapterOwners[lane];
    if (owner && (owner->findRouterOverride(layer) ||
                  owner->find({layer, model::PeftProjection::Router, 0}))) {
      routerWorkspace = owner;
      break;
    }
  }
  if (routerWorkspace) {
    const uint32_t cap = std::min(rows, uint32_t{SPLASH_TARGET_VERIFY_ROWS});
    const auto &stagedInput = routerWorkspace->decodeInputWorkspace();
    const auto &stagedScores = routerWorkspace->decodeFloatWorkspace();
    requireBytes(stagedInput, uint64_t{cap} * shape.hiddenSize * 2, "MoE router lane input");
    requireBytes(stagedScores, uint64_t{cap} * width * sizeof(float), "MoE router lane scores");
    for (uint32_t lane = 0; lane < laneBuffers->lanes; ++lane) {
      const auto *owner = laneBuffers->adapterOwners[lane];
      const auto *saved = owner ? owner->findRouterOverride(layer) : nullptr;
      const auto *pair = owner ? owner->find({layer, model::PeftProjection::Router, 0}) : nullptr;
      RowCopy::lane(graph, input, stagedInput, laneBuffers->laneRows, rows, lane, cap,
                    shape.hiddenSize, 0, shape.hiddenSize, true);
      addGgufFloat(graph, stagedInput, saved ? *saved : router, stagedScores, cap, width, 0,
                   FloatOutput::Float32, FloatTile::Simdgroup);
      if (pair) addLoRAFloatOutput(graph, stagedInput, *pair, stagedScores, owner->scratch(),
                                   0, cap, shape.hiddenSize, width);
      RowCopy::laneFloat(graph, scores, stagedScores, laneBuffers->laneRows, rows, lane, cap,
                         width, 0, width, false);
    }
  } else if (!hasFullRouter) {
    projectRows(router, 0, rows);
  } else {
    uint32_t cursor = 0;
    for (const MoeAdapterRange &range : adapters) {
      if (range.rowBegin < cursor || range.rowBegin >= range.rowEnd || range.rowEnd > rows)
        throw std::invalid_argument("invalid MoE router adapter row range");
      projectRows(router, cursor, range.rowBegin);
      const QuantizedSegment *saved = range.adapter ? range.adapter->findRouterOverride(layer) : nullptr;
      projectRows(saved ? *saved : router, range.rowBegin, range.rowEnd);
      cursor = range.rowEnd;
    }
    projectRows(router, cursor, rows);
  }
  for (const MoeAdapterRange &range : adapters) {
    const LoRAMatrices *pair = range.adapter ? range.adapter->find(
        {layer, model::PeftProjection::Router, 0}) : nullptr;
    if (!pair) continue;
    if (range.rowBegin >= range.rowEnd || range.rowEnd > rows)
      throw std::invalid_argument("invalid MoE router LoRA row range");
    addLoRAFloatOutput(graph, input, *pair, scores, range.adapter->scratch(),
                       range.rowBegin, range.rowEnd, shape.hiddenSize, width);
  }
  const std::string select = routingKernel("moe_route_select_f32", shape, &CompiledMoeRouting::selectSuffix);
  const auto selectRows = [&](uint32_t begin, uint32_t end, const metal::MetalBuffer &scalarGate) {
    if (begin == end) return;
    const MoeRouteParams route{end - begin, shape.hiddenSize, shape.experts,
                               shape.expertsPerToken, begin};
    if (shape.selectionBias) {
      graph.add(select, {scores, selectionBias, selected, routingWeights},
                MoeBiasedRouteParams{route, shape.routedScale}, {end - begin, 1, 1}, {width, 1, 1});
      return;
    }
    std::vector<metal::MetalBuffer> bindings{scores};
    if (shape.sharedGate) bindings.insert(bindings.end(), {input, scalarGate});
    bindings.insert(bindings.end(), {selected, routingWeights});
    graph.add(select, std::move(bindings), route, {end - begin, 1, 1}, {width, 1, 1});
  };
  const bool hasScalarOverride = shape.sharedGate && std::ranges::any_of(adapters,
      [&](const MoeAdapterRange &range) {
        return range.adapter && range.adapter->findVector(
            {layer, model::AdapterVector::SharedScalarGate});
      });
  std::array<const metal::MetalBuffer *, SPLASH_MAXIMUM_BATCH_WIDTH> laneScalars{};
  bool hasLaneScalarOverride = false;
  if (decoded && shape.sharedGate) {
    for (uint32_t lane = 0; lane < laneBuffers->lanes; ++lane) {
      const auto *owner = laneBuffers->adapterOwners[lane];
      const auto *saved = owner ? owner->findVector({layer, model::AdapterVector::SharedScalarGate}) : nullptr;
      laneScalars[lane] = saved;
      hasLaneScalarOverride = hasLaneScalarOverride || saved;
    }
  }
  if (hasLaneScalarOverride) {
    auto laneScalarWeights = std::make_shared<std::vector<metal::MetalBuffer>>();
    laneScalarWeights->reserve(laneBuffers->lanes + 1);
    laneScalarWeights->push_back(sharedScalarGate.plane0);
    for (uint32_t lane = 0; lane < laneBuffers->lanes; ++lane)
      laneScalarWeights->push_back(laneScalars[lane] ? *laneScalars[lane] : sharedScalarGate.plane0);
    const MoeLaneScalarParams p{{rows, shape.hiddenSize, shape.experts, shape.expertsPerToken, 0},
                                laneBuffers->lanes};
    graph.add(select + "_lanes", {scores, input, selected, routingWeights, laneBuffers->laneRows},
              p, {rows, 1, 1}, {width, 1, 1});
    graph.addresses(std::move(laneScalarWeights));
  } else if (!hasScalarOverride) {
    selectRows(0, rows, sharedScalarGate.plane0);
  } else {
    uint32_t cursor = 0;
    for (const MoeAdapterRange &range : adapters) {
      if (range.rowBegin < cursor || range.rowBegin >= range.rowEnd || range.rowEnd > rows)
        throw std::invalid_argument("invalid MoE scalar gate adapter row range");
      selectRows(cursor, range.rowBegin, sharedScalarGate.plane0);
      const metal::MetalBuffer *saved = range.adapter ? range.adapter->findVector(
          {layer, model::AdapterVector::SharedScalarGate}) : nullptr;
      selectRows(range.rowBegin, range.rowEnd, saved ? *saved : sharedScalarGate.plane0);
      cursor = range.rowEnd;
    }
    selectRows(cursor, rows, sharedScalarGate.plane0);
  }
}

uint32_t MoE::expertLoadGroups(const MoeExpertLoadParams &params) noexcept {
  uint64_t groups = 0;
  // A row tile's spans of groups each (moe_expert_load).
  for (const MoeExpertLoadProjection &projection : params.projections)
    groups = std::max(groups, (uint64_t{projection.rows} + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS *
                                  ((projection.columns / 32 + MOE_EXPERT_LOAD_SPAN - 1) / MOE_EXPERT_LOAD_SPAN));
  return static_cast<uint32_t>(groups);
}

void MoE::addExpertLoad(metal::CommandGraph &graph, const metal::MetalBuffer &staging,
                        const ExpertChunks &chunks, const metal::MetalBuffer &slots,
                        const metal::MetalBuffer &sources, const MoeExpertLoadParams &params, uint32_t jobs,
                        const metal::IndirectGrid &grid, GpuClass gpu) {
  if (chunks.empty()) throw std::invalid_argument("MoE expert chunks have no slots");
  if (params.source_planes != 1 && params.source_planes != 3)
    throw std::invalid_argument("a MoE expert load's jobs name 1 or 3 staged planes a projection");
  MoeExpertLoadParams load = params;
  load.floor_slots = chunks.floorSlots();
  load.chunk_slots = chunks.chunkSlots();
  graph.add(metal::expertLoadPipeline(gpu), {staging, slots, sources}, load, {expertLoadGroups(params), jobs, 3}, grid,
            {MOE_EXPERT_LOAD_THREADS, 1, 1});
  graph.addresses(chunks.planes(), true);
}

ExpertChunks ExpertChunks::of(std::vector<metal::MetalBuffer> planes, uint32_t floorSlots, uint32_t chunkSlots,
                              uint32_t slots, const QuantizedSegment &gate, const QuantizedSegment &up,
                              const QuantizedSegment &down) {
  if (planes.empty() || planes.size() % MOE_EXPERT_CHUNK_ADDRESSES ||
      planes.size() > uint64_t{MOE_EXPERT_CHUNK_ADDRESSES} * MOE_EXPERT_MAX_CHUNKS)
    throw std::invalid_argument("MoE expert chunks take 1 to " + std::to_string(MOE_EXPERT_MAX_CHUNKS) + " chunks of " +
                                std::to_string(MOE_EXPERT_CHUNK_ADDRESSES) + " planes");
  const uint64_t count = planes.size() / MOE_EXPERT_CHUNK_ADDRESSES;
  const uint64_t capacity = floorSlots + (count - 1) * chunkSlots;
  if (!floorSlots || !chunkSlots || capacity < slots)
    throw std::invalid_argument("MoE expert chunks hold " + std::to_string(capacity) + " slots, the block " +
                                std::to_string(slots));
  if (!slots) throw std::invalid_argument("MoE routed experts have no slots");
  // The slots chunk `chunk` holds of the block's: the floor's, then each
  // elastic chunk's from slot floorSlots on, none past the block's.
  const auto held = [&](uint64_t chunk) {
    if (!chunk) return std::min(floorSlots, slots);
    const uint64_t first = floorSlots + (chunk - 1) * chunkSlots;
    return first < slots ? static_cast<uint32_t>(std::min<uint64_t>(chunkSlots, slots - first)) : 0u;
  };
  uint32_t z = 0;
  for (const auto &[routed, name] : {std::tuple{&gate, "gate"}, std::tuple{&up, "up"}, std::tuple{&down, "down"}}) {
    if (routed->isFloat() || routed->formatId >= GGUF_FMT_COUNT || !routed->outputSize || routed->outputSize % slots)
      throw std::invalid_argument(std::string("MoE expert ") + name + " is not planes of a GGUF format in rows of " +
                                  std::to_string(slots) + " slots");
    const QuantFormat &format = routed->format();
    const uint32_t rows = routed->outputSize / slots;
    const uint32_t groups = routed->inputSize / 32, units = groups / format.meta_groups;
    for (uint64_t chunk = 0; chunk < count; ++chunk) {
      const uint32_t chunkHeld = held(chunk);
      for (const auto &[plane, blocks, unitBytes, what] :
           {std::tuple{0u, groups, format.plane0_bytes, "plane0"},
            std::tuple{1u, groups, format.plane1_bytes, "plane1"}, std::tuple{2u, units, format.meta_bytes, "meta"}}) {
        const metal::MetalBuffer &view = planes[chunk * MOE_EXPERT_CHUNK_ADDRESSES + z * 3 + plane];
        const uint64_t bytes =
            chunkHeld && unitBytes ? (quant_tile_index(chunkHeld * rows - 1, blocks - 1, blocks) + 1) * unitBytes : 0;
        if (!view || view.sizeBytes() < bytes)
          throw std::invalid_argument(std::string("MoE expert ") + name + " chunk " + std::to_string(chunk) + " " +
                                      what + (view.sizeBytes() < bytes ? " buffer holds " +
                                                                             std::to_string(view.sizeBytes()) +
                                                                             " bytes, needs " + std::to_string(bytes)
                                                                       : std::string(" has no buffer")));
      }
    }
    ++z;
  }
  ExpertChunks chunks;
  chunks.live_ = std::make_shared<Live>();
  for (uint64_t live = 1; live <= count; ++live)
    chunks.live_->planes.push_back(std::make_shared<const std::vector<metal::MetalBuffer>>(
        planes.begin(), planes.begin() + static_cast<std::ptrdiff_t>(live * MOE_EXPERT_CHUNK_ADDRESSES)));
  chunks.live_->count.store(static_cast<uint32_t>(count), std::memory_order_release);
  chunks.floorSlots_ = floorSlots;
  chunks.chunkSlots_ = chunkSlots;
  chunks.slots_ = slots;
  chunks.routed_ = {routedOf(gate), routedOf(up), routedOf(down)};
  return chunks;
}

bool ExpertChunks::checkedFor(uint32_t slots, const QuantizedSegment &gate, const QuantizedSegment &up,
                              const QuantizedSegment &down) const noexcept {
  return live_ && slots == slots_ && routed_ == std::array{routedOf(gate), routedOf(up), routedOf(down)};
}

void ExpertChunks::keep(uint32_t chunks) {
  if (!chunks || chunks > this->chunks())
    throw std::invalid_argument("MoE expert chunks keep " + std::to_string(chunks) + " of " +
                                std::to_string(this->chunks()) + " chunks");
  live_->count.store(chunks, std::memory_order_release);
}

ExpertChunks residentExpertChunks(const BlockMoeWeights &weights) {
  std::vector<metal::MetalBuffer> planes;
  planes.reserve(MOE_EXPERT_CHUNK_ADDRESSES);
  for (const BlockExpertProjection *projection : {&weights.gate, &weights.up, &weights.down})
    planes.insert(planes.end(), {projection->routed.plane0, projection->routed.plane1Slot(), projection->routed.meta});
  return ExpertChunks::of(std::move(planes), weights.slots, weights.slots, weights.slots, weights.gate.routed,
                          weights.up.routed, weights.down.routed);
}

MoePlan MoE::plan(MoeShape shape, uint32_t rows, MoeConfig config) {
  if (!rows || rows > SPLASH_PREFILL_TOKEN_BUDGET)
    throw std::invalid_argument("invalid MoE rows");
  return MoePlan(shape, rows, config);
}

} // namespace splash::ops
