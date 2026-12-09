#include "ops/AneMixer.hpp"

#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;

constexpr auto kHandoffBound = std::chrono::seconds(2);
static_assert(kHandoffBound < supervision::kGpuWaitLimit);
constexpr auto kProgramLimit = std::chrono::seconds(210);
constexpr auto kReloadLimit = std::chrono::seconds(10);
constexpr uint64_t kWaitBufBytes = 2048;

uint64_t alignUp(uint64_t bytes) noexcept { return (bytes + 16383ULL) & ~16383ULL; }

std::string dims4(uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return "[" + std::to_string(n) + ", " + std::to_string(c) + ", " + std::to_string(h) + ", " + std::to_string(w) + "]";
}

std::string tensor4(std::string_view type, uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return "tensor<" + std::string(type) + ", " + dims4(n, c, h, w) + ">";
}

std::string fnName(uint32_t rows) { return "mixer_" + std::to_string(rows); }

std::vector<uint32_t> functionSizes() {
  return {256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048};
}

// Single shared FP16 matmul MIL program: Y[gateWidth, rows] = W[gateWidth, hidden] @ X[hidden, rows].
std::string buildMixerProgram(uint32_t hidden, uint32_t gateWidth, const ane::Surface &inputSurf,
                              const ane::Surface &weightSurf, const ane::Surface &outSurf,
                              std::span<const uint32_t> sizes) {
  std::string mil = "program(1.3)\n{\n";
  for (const uint32_t rows : sizes) {
    std::string body;
    const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
    const std::string params = inputSurf.bufferType(hidden, rows) + " x, " + weightSurf.bufferType(gateWidth, hidden) + " w";
    line(tensor4("fp16", 1, 1, hidden, rows) + " xt = tensor_buffer_to_tensor<ios17>(input = x)");
    line(tensor4("fp16", 1, 1, gateWidth, hidden) + " wt = tensor_buffer_to_tensor<ios17>(input = w)");
    line(tensor4("fp16", 1, 1, gateWidth, rows) +
         " yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt)");
    line(outSurf.bufferType(gateWidth, rows) +
         " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
         "strides = tensor<int64, [4]>(" +
         outSurf.strides(gateWidth) + "))");
    mil += "    func " + fnName(rows) + "<ios18>(" + params + ") {\n" + body + "    } -> (y);\n";
  }
  mil += "}\n";
  return mil;
}

QuantizedSegment sliceSegment(const metal::MetalBackend &backend, const QuantizedSegment &tensor, uint32_t firstRow,
                              uint32_t rowCount, uint32_t columnOffset) {
  if (firstRow % QUANT_TILE_ROWS || rowCount % QUANT_TILE_ROWS ||
      uint64_t{firstRow} + rowCount > tensor.outputSize) {
    throw std::invalid_argument("ANE mixer slice must align to QUANT_TILE_ROWS");
  }
  const auto view = [&](const metal::MetalBuffer &plane, uint64_t rowBytes) {
    return rowBytes ? backend.view(plane, uint64_t{firstRow} * rowBytes, uint64_t{rowCount} * rowBytes)
                    : metal::MetalBuffer{};
  };
  QuantizedSegment seg;
  if (tensor.isFloat()) {
    seg = QuantizedSegment::rows(tensor.formatId, rowCount, tensor.inputSize,
                                 view(tensor.plane0, QuantizedSegment::rowBytes(tensor.formatId, tensor.inputSize)));
  } else {
    const QuantFormat &format = tensor.format();
    const uint64_t groups = tensor.inputSize / 32;
    seg = QuantizedSegment::planes(tensor.formatId, rowCount, tensor.inputSize,
                                   view(tensor.plane0, groups * format.plane0_bytes),
                                   view(tensor.plane1, groups * format.plane1_bytes),
                                   view(tensor.meta, groups / format.meta_groups * format.meta_bytes));
  }
  seg.columnOffset = columnOffset;
  return seg;
}

void addDequantDispatch(metal::CommandGraph &graph, const QuantizedSegment &seg, const metal::MetalBuffer &dst,
                        uint32_t rows, uint32_t dstStrideHalves, uint32_t srcOffset, uint32_t blockRows,
                        uint32_t blockStride) {
  const AneMixerDequantParams params{
      seg.inputSize / 32u,
      seg.inputSize,
      dstStrideHalves,
      seg.formatId,
      rows,
      srcOffset,
      blockRows,
      blockStride,
  };
  graph.add("ane_mixer_dequant", {seg.plane0, seg.plane1Slot(), seg.meta, dst}, params,
            {(rows + ANE_FFN_WEIGHT_ROWS - 1u) / ANE_FFN_WEIGHT_ROWS, (seg.inputSize + 127u) / 128u, 1},
            {ANE_FFN_WEIGHT_THREADS, 1, 1});
}

} // namespace

bool AneMixer::configuredEnabled() noexcept {
  const char *env = std::getenv("SPLASH_ANE_MIXER");
  if (!env || !*env) return false;
  return std::string_view(env) != "0" && std::string_view(env) != "off" && std::string_view(env) != "false";
}

bool AneMixer::configuredSplit() noexcept {
  const char *env = std::getenv("SPLASH_ANE_MIXER_SPLIT");
  if (!env || !*env) return true;
  return std::string_view(env) != "0" && std::string_view(env) != "off" && std::string_view(env) != "false";
}

uint32_t AneMixer::configuredMinimumRows() noexcept {
  const char *env = std::getenv("SPLASH_ANE_MIXER_MIN_ROWS");
  if (!env || !*env) return kDefaultMinimumRows;
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(env, &end, 10);
  if (end == env || *end != '\0') return kDefaultMinimumRows;
  return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, kMinimumFunctionRows, kMaximumRows));
}

const char *AneMixer::unsupported(std::span<const MixerOffloadLayer> layers, bool split) noexcept {
  if (layers.empty()) return "ANE mixer offload has no layers";
  const uint64_t evals = uint64_t{layers.size()} * (split ? 2ULL : 1ULL);
  if (evals > kMostInFlight)
    return "ANE mixer offload queues more evaluations than the Neural Engine holds in flight";
  uint32_t hidden = 0;
  uint32_t gateWidth = 0;
  for (const MixerOffloadLayer &layer : layers) {
    if (layer.fullAttention) {
      if (!layer.attnQ || !layer.attnK || !layer.attnV) return "ANE mixer attention layer is missing a projection";
      if (layer.attnQ->isFloat() || layer.attnQ->formatId >= GGUF_FMT_COUNT)
        return "ANE mixer requires quantized GGUF planes for attention Q/gate";
      const uint32_t h = layer.attnQ->inputSize;
      const uint32_t gw = layer.attnQ->outputSize / 2u;
      if (layer.attnQ->outputSize != 2u * gw || !layer.headDimension || layer.headDimension % ANE_FFN_TILE != 0 ||
          layer.headDimension % QUANT_TILE_ROWS != 0 || gw % layer.headDimension != 0)
        return "ANE mixer attention Q/gate geometry is unsupported";
      if (!hidden) {
        hidden = h;
        gateWidth = gw;
      } else if (hidden != h || gateWidth != gw) {
        return "ANE mixer layers differ in hidden or gate width";
      }
    } else {
      if (!layer.gdnQkv || !layer.gdnZ || !layer.gdnAb) return "ANE mixer GDN layer is missing a projection";
      if (layer.gdnQkv->isFloat() || layer.gdnQkv->formatId >= GGUF_FMT_COUNT ||
          layer.gdnZ->isFloat() || layer.gdnZ->formatId >= GGUF_FMT_COUNT)
        return "ANE mixer requires quantized GGUF planes for GDN projections";
      const uint32_t h = layer.gdnZ->inputSize;
      const uint32_t gw = layer.gdnZ->outputSize;
      if (layer.gdnQkv->inputSize != h || layer.gdnQkv->outputSize != 2u * gw || layer.gdnZ->columnOffset != 2u * gw)
        return "ANE mixer GDN QKV/Z geometry is unsupported";
      if (!hidden) {
        hidden = h;
        gateWidth = gw;
      } else if (hidden != h || gateWidth != gw) {
        return "ANE mixer layers differ in hidden or gate width";
      }
    }
  }
  if (!hidden || hidden % 256u != 0) return "ANE mixer requires hidden size divisible by 256";
  if (!gateWidth || gateWidth % 256u != 0) return "ANE mixer requires gate width divisible by 256";
  return nullptr;
}

uint64_t AneMixer::plannedBytes(std::span<const MixerOffloadLayer> layers, bool split) {
  if (const char *why = unsupported(layers, split)) throw std::invalid_argument(why);
  const MixerOffloadLayer &first = layers.front();
  const uint32_t hidden = first.fullAttention ? first.attnQ->inputSize : first.gdnZ->inputSize;
  const uint32_t gateWidth = first.fullAttention ? first.attnQ->outputSize / 2u : first.gdnZ->outputSize;
  uint64_t bytes = 0;
  bytes += alignUp(uint64_t{kMaximumRows} * sizeof(float));
  bytes += alignUp(sizeof(uint32_t));
  bytes += alignUp(kWaitBufBytes);
  bytes += ane::Surface::bytes(hidden, kMaximumRows, Element::Float16);
  if (split) bytes += ane::Surface::bytes(gateWidth, kMaximumRows, Element::Float16);
  bytes += ane::Surface::bytes(gateWidth, kMaximumRows, Element::Float16);
  const uint64_t weightSurf = ane::Surface::bytes(gateWidth, hidden, Element::Float16);
  bytes += uint64_t{layers.size()} * (split ? 2ULL : 1ULL) * weightSurf;
  return bytes;
}

AneMixer::AneMixer(metal::MetalBackend &backend, std::span<const MixerOffloadLayer> layers, bool split,
                   uint32_t minimumRows, std::function<bool()> interrupted)
    : backend_(backend), split_(split), handoff_(backend, kHandoffBound) {
  if (const char *why = unsupported(layers, split)) throw std::invalid_argument(why);
  const MixerOffloadLayer &first = layers.front();
  hidden_ = first.fullAttention ? first.attnQ->inputSize : first.gdnZ->inputSize;
  gateWidth_ = first.fullAttention ? first.attnQ->outputSize / 2u : first.gdnZ->outputSize;
  minimumRows_ = std::clamp(minimumRows, kMinimumFunctionRows, kMaximumRows);
  functionRows_ = functionSizes();

  const auto makeBuffer = [&](uint64_t size, const char *label) {
    metal::MetalBuffer buf = backend_.allocateBuffer(size, metal::BufferStorage::Shared, label);
    allocatedBytes_ += buf.allocatedBytes();
    return buf;
  };
  const auto makeSurface = [&](uint32_t rows, uint32_t width) {
    ane::Surface surf = ane::Surface::create(backend_, rows, width, Element::Float16);
    allocatedBytes_ += surf.buffer.allocatedBytes();
    return surf;
  };

  memory_.sxF32 = makeBuffer(uint64_t{kMaximumRows} * sizeof(float), "ane mixer sx_f32");
  memory_.status = makeBuffer(sizeof(uint32_t), "ane mixer status");
  *static_cast<uint32_t *>(memory_.status.contents()) = 0;
  memory_.waitBuf = makeBuffer(kWaitBufBytes, "ane mixer wait");
  std::memset(memory_.waitBuf.contents(), 0, memory_.waitBuf.sizeBytes());
  memory_.input = makeSurface(hidden_, kMaximumRows);
  if (split_) memory_.outputA = makeSurface(gateWidth_, kMaximumRows);
  memory_.outputB = makeSurface(gateWidth_, kMaximumRows);

  const uint32_t layerCount = static_cast<uint32_t>(layers.size());
  layerSpecs_.reserve(layerCount);
  gpuProjections_.reserve(layerCount);
  layerWeights_.reserve(layerCount);

  metal::CommandGraph dequant;
  for (uint32_t l = 0; l < layerCount; ++l) {
    const MixerOffloadLayer &src = layers[l];
    layerSpecs_.push_back({src.fullAttention, src.packedWidth, src.headDimension});
    LayerWeights w;
    if (src.fullAttention) {
      const uint32_t hd = src.headDimension;
      const uint32_t heads = gateWidth_ / hd;
      if (split_) {
        w.wA = makeSurface(gateWidth_, hidden_);
        addDequantDispatch(dequant, *src.attnQ, w.wA.buffer, gateWidth_,
                           w.wA.strideBytes / uint32_t{sizeof(_Float16)}, 0u, hd, 2u * hd);
        gpuProjections_.push_back(Projection::sparse(src.packedWidth, hidden_, {{*src.attnK, *src.attnV}}));
      } else {
        BlockWeights bw;
        bw.segments.reserve(heads + 2);
        for (uint32_t h = 0; h < heads; ++h)
          bw.segments.push_back(sliceSegment(backend_, *src.attnQ, h * 2u * hd, hd, h * 2u * hd));
        bw.segments.push_back(*src.attnK);
        bw.segments.push_back(*src.attnV);
        gpuProjections_.push_back(Projection::sparse(src.packedWidth, hidden_, std::move(bw)));
      }
      w.wB = makeSurface(gateWidth_, hidden_);
      addDequantDispatch(dequant, *src.attnQ, w.wB.buffer, gateWidth_,
                         w.wB.strideBytes / uint32_t{sizeof(_Float16)}, hd, hd, 2u * hd);
    } else {
      if (split_) {
        w.wA = makeSurface(gateWidth_, hidden_);
        addDequantDispatch(dequant, *src.gdnQkv, w.wA.buffer, gateWidth_,
                           w.wA.strideBytes / uint32_t{sizeof(_Float16)}, gateWidth_, gateWidth_, gateWidth_);
        QuantizedSegment qk = sliceSegment(backend_, *src.gdnQkv, 0u, gateWidth_, 0u);
        gpuProjections_.push_back(Projection::sparse(src.packedWidth, hidden_, {{std::move(qk), *src.gdnAb}}));
      } else {
        gpuProjections_.push_back(Projection::sparse(src.packedWidth, hidden_, {{*src.gdnQkv, *src.gdnAb}}));
      }
      w.wB = makeSurface(gateWidth_, hidden_);
      addDequantDispatch(dequant, *src.gdnZ, w.wB.buffer, gateWidth_,
                         w.wB.strideBytes / uint32_t{sizeof(_Float16)}, 0u, gateWidth_, gateWidth_);
    }
    layerWeights_.push_back(std::move(w));
  }
  static_cast<void>(backend_.submitCommandAsync(dequant.dispatches()).wait());

  const std::string mil =
      buildMixerProgram(hidden_, gateWidth_, memory_.input, layerWeights_[0].wB, memory_.outputB, functionRows_);
  program_ = std::make_unique<ane::Program>(mil, std::span<const uint8_t>{},
                                            ane::Program::Limits{kProgramLimit, std::move(interrupted)});

  if (split_) bindingsA_.resize(functionRows_.size());
  bindingsB_.resize(functionRows_.size());
  for (size_t e = 0; e < functionRows_.size(); ++e) {
    const uint32_t proc = program_->procedure(fnName(functionRows_[e]));
    const std::vector<std::string> &names = program_->inputs(proc);
    if (split_) bindingsA_[e].reserve(layerCount);
    bindingsB_[e].reserve(layerCount);
    for (uint32_t l = 0; l < layerCount; ++l) {
      if (split_) {
        std::vector<ane::Surface> insA;
        insA.reserve(names.size());
        for (const std::string &name : names) {
          if (name == "x") insA.push_back(memory_.input);
          else if (name == "w") insA.push_back(layerWeights_[l].wA);
          else throw std::logic_error("ANE mixer program has unknown input " + name);
        }
        bindingsA_[e].push_back(program_->bind(proc, insA, memory_.outputA));
      }
      std::vector<ane::Surface> insB;
      insB.reserve(names.size());
      for (const std::string &name : names) {
        if (name == "x") insB.push_back(memory_.input);
        else if (name == "w") insB.push_back(layerWeights_[l].wB);
        else throw std::logic_error("ANE mixer program has unknown input " + name);
      }
      bindingsB_[e].push_back(program_->bind(proc, insB, memory_.outputB));
    }
  }
}

bool AneMixer::offloads(uint32_t rows) const {
  return rows >= minimumRows_ && rows <= kMaximumRows && !handoff_.retired() && !released_;
}

bool AneMixer::begin() {
  if (std::exchange(unfinished_, false)) {
    handoff_.cancel("a command whose mixer it offloaded did not finish");
    warnStopped();
  }
  jobs_.clear();
  spinTargets_.clear();
  if (memory_.waitBuf) std::memset(static_cast<uint8_t *>(memory_.waitBuf.contents()) + 128, 0, kWaitBufBytes - 128);
  pending_.reset();
  committedEvaluations_ = 0;
  committedRows_ = 0;
  committedFuncRows_ = 0;
  return !handoff_.retired();
}

void AneMixer::start(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized, uint32_t rows) {
  if (layer >= layerSpecs_.size()) throw std::invalid_argument("ANE mixer layer index out of range");
  if (!rows || rows > kMaximumRows) throw std::invalid_argument("ANE mixer row count out of range");
  if (pending_) throw std::logic_error("ANE mixer start() called before previous layer's joinSecond()");
  const auto found = std::ranges::find_if(functionRows_, [rows](uint32_t size) { return size >= rows; });
  if (found == functionRows_.end()) throw std::invalid_argument("ANE mixer has no function for row count");
  const uint32_t funcRows = *found;
  const auto evalIndex = static_cast<uint32_t>(found - functionRows_.begin());

  const uint32_t inputStrideHalves = memory_.input.strideBytes / uint32_t{sizeof(_Float16)};
  graph.add("ane_mixer_row_scale", {normalized, memory_.sxF32}, AneMixerRowScaleParams{hidden_, rows}, {funcRows, 1, 1},
            {256, 1, 1});
  graph.add("ane_mixer_pack", {normalized, memory_.sxF32, memory_.input.buffer},
            AneMixerPackParams{hidden_, rows, inputStrideHalves},
            {funcRows / ANE_FFN_TILE, hidden_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});

  const uint64_t ready = handoff_.next();
  graph.signal(handoff_.event(), ready);
  if (split_) {
    const uint64_t doneA = handoff_.next();
    const uint64_t doneB = handoff_.next();
    jobs_.push_back({evalIndex, layer, false, rows, ready, doneA});
    jobs_.push_back({evalIndex, layer, true, rows, doneA, doneB});
    pending_ = Pending{layer, rows, doneA, doneB, false};
  } else {
    const uint64_t doneB = handoff_.next();
    jobs_.push_back({evalIndex, layer, true, rows, ready, doneB});
    pending_ = Pending{layer, rows, 0, doneB, true};
  }
}

void AneMixer::addSpinWait(metal::CommandGraph &graph, uint64_t done) {
  if (!done) return;
  const char *spinEnv = std::getenv("SPLASH_ANE_SPIN_WAIT");
  const bool useSpin = !spinEnv || *spinEnv != '0';
  if (useSpin) {
    const uint64_t slotOffset = 128 + uint64_t{spinTargets_.size()} * 8;
    if (slotOffset + 8 <= memory_.waitBuf.sizeBytes()) {
      const auto target = static_cast<uint32_t>(done);
      graph.addSpinWait(memory_.waitBuf, backend_.view(memory_.waitBuf, slotOffset, 8), target, 4000000u);
      spinTargets_.push_back(target);
      return;
    }
  }
  graph.wait(handoff_.event(), done);
}

void AneMixer::addUnpack(metal::CommandGraph &graph, const ane::Surface &src, const metal::MetalBuffer &dst,
                         uint32_t rows, uint32_t dstStride, uint32_t dstOffset, uint32_t blockCols,
                         uint32_t blockStride) {
  const AneMixerUnpackParams params{
      gateWidth_,
      rows,
      src.strideBytes / uint32_t{sizeof(_Float16)},
      dstStride,
      dstOffset,
      blockCols,
      blockStride,
  };
  const uint32_t rowTiles = (rows + ANE_FFN_TILE - 1u) / ANE_FFN_TILE;
  graph.add("ane_mixer_unpack", {src.buffer, memory_.sxF32, dst, memory_.status}, params,
            {rowTiles, gateWidth_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
}

void AneMixer::joinFirst(metal::CommandGraph &graph, const metal::MetalBuffer &packed) {
  if (!pending_ || pending_->firstJoined) return;
  const LayerSpec &spec = layerSpecs_[pending_->layer];
  addSpinWait(graph, pending_->doneA);
  if (spec.fullAttention) {
    addUnpack(graph, memory_.outputA, packed, pending_->rows, spec.packedWidth, 0u, spec.headDimension,
              2u * spec.headDimension);
  } else {
    addUnpack(graph, memory_.outputA, packed, pending_->rows, spec.packedWidth, gateWidth_, gateWidth_, gateWidth_);
  }
  pending_->firstJoined = true;
}

void AneMixer::joinSecond(metal::CommandGraph &graph, const metal::MetalBuffer &packed) {
  const std::optional<Pending> step = std::exchange(pending_, std::nullopt);
  if (!step) throw std::logic_error("ANE mixer joinSecond() called without matching start()");
  const LayerSpec &spec = layerSpecs_[step->layer];
  addSpinWait(graph, step->doneB);
  if (spec.fullAttention) {
    addUnpack(graph, memory_.outputB, packed, step->rows, spec.packedWidth, spec.headDimension, spec.headDimension,
              2u * spec.headDimension);
  } else {
    addUnpack(graph, memory_.outputB, packed, step->rows, spec.packedWidth, 2u * gateWidth_, gateWidth_, gateWidth_);
  }
}

void AneMixer::cancelPending(const std::string &reason) {
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  pending_.reset();
  if (!jobs.empty()) {
    auto *released = static_cast<std::atomic<uint32_t> *>(memory_.waitBuf.contents());
    const auto target = static_cast<uint32_t>(jobs.back().done);
    uint32_t cur = released->load(std::memory_order_relaxed);
    while (static_cast<int32_t>(cur - target) < 0 &&
           !released->compare_exchange_weak(cur, target, std::memory_order_release, std::memory_order_relaxed)) {
    }
  }
  unfinished_ = false;
  handoff_.cancel(reason);
  warnStopped();
}

void AneMixer::enqueuePending() {
  if (pending_) throw std::logic_error("ANE mixer enqueuePending() called with unjoined layer");
  if (jobs_.size() > kMostInFlight)
    throw std::logic_error("ANE mixer command queues more evaluations than the Neural Engine holds in flight");
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  unfinished_ = !jobs.empty();
  committedEvaluations_ = static_cast<uint32_t>(jobs.size());
  committedRows_ = jobs.empty() ? 0 : jobs.front().rows;
  committedFuncRows_ = jobs.empty() ? 0 : functionRows_[jobs.front().evalIndex];
  for (const Job &job : jobs) queue(job);
  if (!jobs.empty() && handoff_.retired()) {
    auto *released = static_cast<std::atomic<uint32_t> *>(memory_.waitBuf.contents());
    const auto target = static_cast<uint32_t>(jobs.back().done);
    uint32_t cur = released->load(std::memory_order_relaxed);
    while (static_cast<int32_t>(cur - target) < 0 &&
           !released->compare_exchange_weak(cur, target, std::memory_order_release, std::memory_order_relaxed)) {
    }
  }
}

bool AneMixer::finish(const metal::CommandTiming &timing) {
  if (!unfinished_) return true;
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_.finish();
  if (std::exchange(*static_cast<uint32_t *>(memory_.status.contents()), 0u) && ran) {
    handoff_.retire("the Neural Engine mixer output was not finite");
    ran.reset();
  }
  uint32_t maxSpin = 0;
  if (!spinTargets_.empty() && ran) {
    const auto *seen = reinterpret_cast<const uint32_t *>(static_cast<const uint8_t *>(memory_.waitBuf.contents()) + 128);
    for (size_t i = 0; i < spinTargets_.size(); ++i) {
      if (seen[i * 2] != spinTargets_[i]) {
        handoff_.retire("the Neural Engine mixer wait timed out before completion");
        ran.reset();
        break;
      }
      maxSpin = std::max(maxSpin, seen[i * 2 + 1]);
    }
  }
  spinTargets_.clear();
  if (!ran) {
    warnStopped();
    return false;
  }
  const double aneMs = std::chrono::duration<double, std::milli>(ran->total).count();
  const double aneMaxMs = std::chrono::duration<double, std::milli>(ran->longest).count();
  ++served_.commands;
  served_.evaluations += committedEvaluations_;
  served_.milliseconds += aneMs;
  if (const char *dbg = std::getenv("SPLASH_ANE_MIXER_DEBUG"); dbg && *dbg && *dbg != '0') {
    logLine("ANE mixer debug [", split_ ? "gates+vq" : "gates", "]: rows=", committedRows_, " func=", committedFuncRows_,
            " evals=", committedEvaluations_, " wall=", std::fixed, std::setprecision(1),
            timing.wallSeconds * 1000.0, "ms gpu=", timing.gpuSeconds * 1000.0,
            "ms aneTotal=", aneMs, "ms (", aneMs / std::max<uint32_t>(committedEvaluations_, 1),
            "ms/eval) aneMax=", aneMaxMs, "ms maxSpin=", maxSpin);
  }
  return true;
}

bool AneMixer::release() {
  if (unfinished_ || !jobs_.empty())
    throw std::logic_error("ANE mixer released while a command it encoded is unfinished");
  if (released_ || (handoff_.retired() && !handoff_.idle())) return false;
  try {
    program_->unload({kReloadLimit, {}});
  } catch (const std::exception &error) {
    handoff_.retire(std::string("its program did not unload: ") + error.what());
    warnStopped();
    return false;
  }
  released_ = true;
  logLine("Neural Engine mixer program unloaded while idle");
  return true;
}

void AneMixer::restore() noexcept {
  if (!released_ || handoff_.retired()) return;
  released_ = false;
  const auto start = AwakeClock::now();
  std::string failure = "an unknown exception";
  try {
    program_->load({kReloadLimit, {}});
    logLine("Neural Engine mixer program reloaded in ", std::fixed, std::setprecision(2),
            millisecondsSince(start) / 1000.0, " s");
    return;
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
  }
  handoff_.retire("its program did not load again: " + failure);
  warnStopped();
}

void AneMixer::queue(const Job &job) {
  auto *released = static_cast<std::atomic<uint32_t> *>(memory_.waitBuf.contents());
  const auto raiseRelease = [released](uint64_t value) noexcept {
    const auto target = static_cast<uint32_t>(value);
    uint32_t cur = released->load(std::memory_order_relaxed);
    while (static_cast<int32_t>(cur - target) < 0 &&
           !released->compare_exchange_weak(cur, target, std::memory_order_release, std::memory_order_relaxed)) {
    }
  };
  const ane::Program::Binding &binding =
      job.second ? bindingsB_.at(job.evalIndex).at(job.layer) : bindingsA_.at(job.evalIndex).at(job.layer);
  handoff_.queue(job.ready, job.done,
                 [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                   program_->enqueue(binding, event, wait, signal,
                                     [raiseRelease, signal, report = std::move(report)](bool ok) mutable {
                                       raiseRelease(signal);
                                       report(ok);
                                     });
                 });
}

void AneMixer::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine mixer offload stopped (", handoff_.reason(),
             "); the GPU runs the mixer alone until the engine restarts.");
}

} // namespace splash::ops
