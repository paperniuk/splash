#include "ops/AneNemoMixer.hpp"

#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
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
constexpr uint32_t kPermitCount = AneNemoMixer::kMaxJobsPerCommand + 1u;

std::string dims4(uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return "[" + std::to_string(n) + ", " + std::to_string(c) + ", " + std::to_string(h) + ", " + std::to_string(w) + "]";
}

std::string tensor4(std::string_view type, uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return "tensor<" + std::string(type) + ", " + dims4(n, c, h, w) + ">";
}

std::string fnName(uint32_t rows) { return "nemo_mixer_" + std::to_string(rows); }

std::vector<uint32_t> functionSizes(uint32_t minimum, uint32_t maximum) {
  std::vector<uint32_t> sizes;
  const uint32_t first = ((std::max(minimum, AneNemoMixer::kMinimumFunctionRows) + 127u) / 128u) * 128u;
  for (uint32_t rows = first; rows <= maximum; rows += 128u) sizes.push_back(rows);
  if (sizes.empty() || sizes.back() < maximum) {
    const uint32_t alignedMax = ((maximum + ANE_FFN_TILE - 1u) / ANE_FFN_TILE) * ANE_FFN_TILE;
    sizes.push_back(alignedMax);
  }
  return sizes;
}

// Shared FP16 matmul MIL program: Y[blockWidth, rows] = W[blockWidth, hidden] @ X[hidden, rows].
std::string buildNemoMixerProgram(uint32_t hidden, uint32_t blockWidth, const ane::Surface &inputSurf,
                                  const ane::Surface &weightSurf, const ane::Surface &outSurf,
                                  std::span<const uint32_t> sizes) {
  std::string mil = "program(1.3)\n{\n";
  for (const uint32_t rows : sizes) {
    std::string body;
    const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
    const std::string params =
        inputSurf.bufferType(hidden, rows) + " x, " + weightSurf.bufferType(blockWidth, hidden) + " w";
    line(tensor4("fp16", 1, 1, hidden, rows) + " xt = tensor_buffer_to_tensor<ios17>(input = x)");
    line(tensor4("fp16", 1, 1, blockWidth, hidden) + " wt = tensor_buffer_to_tensor<ios17>(input = w)");
    line(tensor4("fp16", 1, 1, blockWidth, rows) +
         " yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt)");
    line(outSurf.bufferType(blockWidth, rows) +
         " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
         "strides = tensor<int64, [4]>(" +
         outSurf.strides(blockWidth) + "))");
    mil += "    func " + fnName(rows) + "<ios18>(" + params + ") {\n" + body + "    } -> (y);\n";
  }
  mil += "}\n";
  return mil;
}

QuantizedSegment sliceSegment(const metal::MetalBackend &backend, const QuantizedSegment &tensor, uint32_t firstRow,
                              uint32_t rowCount, uint32_t columnOffset) {
  if (firstRow % QUANT_TILE_ROWS || rowCount % QUANT_TILE_ROWS ||
      uint64_t{firstRow} + rowCount > tensor.outputSize) {
    throw std::invalid_argument("ANE NemoChonk mixer slice must align to QUANT_TILE_ROWS");
  }
  const auto view = [&](const metal::MetalBuffer &plane, uint64_t rowBytes) {
    return rowBytes ? backend.view(plane, uint64_t{firstRow} * rowBytes, uint64_t{rowCount} * rowBytes)
                    : metal::MetalBuffer{};
  };
  const QuantFormat &format = tensor.format();
  const uint64_t groups = tensor.inputSize / 32;
  QuantizedSegment seg = QuantizedSegment::planes(
      tensor.formatId, rowCount, tensor.inputSize,
      view(tensor.plane0, groups * format.plane0_bytes),
      view(tensor.plane1, groups * format.plane1_bytes),
      view(tensor.meta, groups / format.meta_groups * format.meta_bytes));
  seg.columnOffset = columnOffset;
  return seg;
}

void addDequantDispatch(metal::CommandGraph &graph, const QuantizedSegment &seg, const metal::MetalBuffer &dst,
                        uint32_t rows, uint32_t dstStrideHalves, uint32_t srcOffset) {
  const AneMixerDequantParams params{
      seg.inputSize / 32u,
      seg.inputSize,
      dstStrideHalves,
      seg.formatId,
      rows,
      srcOffset,
      rows,
      rows,
  };
  graph.add("ane_mixer_dequant", {seg.plane0, seg.plane1Slot(), seg.meta, dst}, params,
            {(rows + ANE_FFN_WEIGHT_ROWS - 1u) / ANE_FFN_WEIGHT_ROWS, (seg.inputSize + 127u) / 128u, 1},
            {ANE_FFN_WEIGHT_THREADS, 1, 1});
}

} // namespace

std::optional<std::string> AneNemoMixer::unavailable() { return ane::unavailable(); }

AneNemoMixer::AneNemoMixer(metal::MetalBackend &backend, std::span<const NemoAneMixerLayer> layers,
                           uint32_t blockWidth, uint32_t minimumRows, uint32_t maximumRows,
                           std::function<bool()> interrupted)
    : backend_(backend),
      interrupted_(std::move(interrupted)),
      blockWidth_(blockWidth),
      handoff_(backend, kHandoffBound, ane::Handoff::Join::Host) {
  if (layers.empty()) throw std::invalid_argument("AneNemoMixer requires at least one layer");
  if (!blockWidth_ || blockWidth_ % 256u != 0 || blockWidth_ % QUANT_TILE_ROWS != 0 ||
      blockWidth_ % ANE_FFN_TILE != 0) {
    throw std::invalid_argument("AneNemoMixer blockWidth must be divisible by 256, QUANT_TILE_ROWS, and ANE_FFN_TILE");
  }
  maximumRows_ = std::clamp(maximumRows, kMinimumFunctionRows, SPLASH_PREFILL_TOKEN_BUDGET);
  minimumRows_ = std::clamp(minimumRows, kMinimumFunctionRows, maximumRows_);
  functionRows_ = functionSizes(minimumRows_, maximumRows_);

  layerSpecs_.resize(layers.size());
  for (size_t i = 0; i < layers.size(); ++i) {
    const NemoAneMixerLayer &src = layers[i];
    if (!src.aneBlocks) continue;
    if (src.segments.empty())
      throw std::invalid_argument("AneNemoMixer requires quantized GGUF weight planes");
    if (src.aneBlocks > kMaxBlocksPerLayer)
      throw std::invalid_argument("AneNemoMixer aneBlocks exceeds kMaxBlocksPerLayer");
    uint32_t totalCols = 0;
    for (const QuantizedSegment &seg : src.segments) {
      if (seg.layout != QuantizedSegment::Layout::Planes || seg.codes != QuantizedSegment::Codes::Whole ||
          seg.formatId >= GGUF_FMT_COUNT || !seg.outputSize || seg.outputSize % QUANT_TILE_ROWS ||
          seg.columnOffset != totalCols) {
        throw std::invalid_argument("AneNemoMixer requires contiguous tile-aligned GGUF weight planes");
      }
      if (!hidden_) {
        hidden_ = seg.inputSize;
        if (!hidden_ || hidden_ % 256u != 0)
          throw std::invalid_argument("AneNemoMixer hidden size must be divisible by 256");
      } else if (hidden_ != seg.inputSize) {
        throw std::invalid_argument("AneNemoMixer layers differ in hidden size");
      }
      totalCols += seg.outputSize;
    }
    const uint32_t aneCols = src.aneBlocks * blockWidth_;
    if (aneCols > totalCols || totalCols > src.dstStride)
      throw std::invalid_argument("AneNemoMixer block assignment exceeds segment output width");
    const uint32_t gpuCols = totalCols - aneCols;
    LayerSpec &spec = layerSpecs_[i];
    spec.segments.assign(src.segments.begin(), src.segments.end());
    spec.dstStride = src.dstStride;
    spec.aneBlocks = src.aneBlocks;
    spec.aneStartCol = gpuCols;
    if (gpuCols > 0) {
      BlockWeights bw;
      for (const QuantizedSegment &seg : spec.segments) {
        if (seg.columnOffset >= gpuCols) break;
        const uint32_t take = std::min(seg.outputSize, gpuCols - seg.columnOffset);
        bw.segments.push_back(sliceSegment(backend_, seg, 0u, take, seg.columnOffset));
      }
      auto passes = Projection::sparsePasses(src.dstStride, hidden_, std::move(bw));
      if (passes.size() != 1) throw std::logic_error("AneNemoMixer expected a single GPU projection pass");
      spec.gpuProj = std::move(passes.front());
      spec.gpuProj->bf16Inputs = src.bf16Inputs;
    }
    totalBlocks_ += src.aneBlocks;
    maxUsedSlots_ = std::max(maxUsedSlots_, src.aneBlocks);
  }

  if (!totalBlocks_) throw std::invalid_argument("AneNemoMixer has zero offloaded blocks");
  if (totalBlocks_ > kMaxJobsPerCommand)
    throw std::invalid_argument("AneNemoMixer exceeds kMaxJobsPerCommand");
  allocate({kProgramLimit, interrupted_});
}

void AneNemoMixer::allocate(ane::Program::Limits limits) {
  const uint32_t surfaceMaxRows = functionRows_.back();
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

  memory_.sxF32 = makeBuffer(uint64_t{surfaceMaxRows} * sizeof(float), "ane nemo mixer sx_f32");
  memory_.status = makeBuffer(sizeof(uint32_t), "ane nemo mixer status");
  *static_cast<uint32_t *>(memory_.status.contents()) = 0;
  memory_.permits = makeBuffer(kPermitCount * sizeof(uint32_t), "ane nemo mixer permits");
  memory_.input = makeSurface(hidden_, surfaceMaxRows);
  for (uint32_t s = 0; s < maxUsedSlots_; ++s) {
    memory_.outputs[s] = makeSurface(blockWidth_, surfaceMaxRows);
  }

  // One-time GPU dequantization of all offloaded [blockWidth, hidden] slices into resident FP16 IOSurfaces.
  size_t dequantDispatches = 8u;
  for (const LayerSpec &spec : layerSpecs_) dequantDispatches += spec.aneBlocks * spec.segments.size();
  metal::CommandGraph dequant(dequantDispatches);
  layerWeights_.resize(layerSpecs_.size());
  const ane::Surface *sampleWeight = nullptr;
  for (size_t i = 0; i < layerSpecs_.size(); ++i) {
    const LayerSpec &spec = layerSpecs_[i];
    if (!spec.aneBlocks) continue;
    layerWeights_[i].reserve(spec.aneBlocks);
    for (uint32_t s = 0; s < spec.aneBlocks; ++s) {
      ane::Surface w = makeSurface(blockWidth_, hidden_);
      const uint32_t blockStart = spec.aneStartCol + s * blockWidth_;
      const uint32_t blockEnd = blockStart + blockWidth_;
      for (const QuantizedSegment &seg : spec.segments) {
        const uint32_t segEnd = seg.columnOffset + seg.outputSize;
        if (segEnd <= blockStart || seg.columnOffset >= blockEnd) continue;
        const uint32_t lo = std::max(blockStart, seg.columnOffset);
        const uint32_t hi = std::min(blockEnd, segEnd);
        const uint32_t pieceRows = hi - lo;
        const uint32_t dstRow = lo - blockStart;
        const metal::MetalBuffer dst =
            backend_.view(w.buffer, uint64_t{dstRow} * w.strideBytes, uint64_t{pieceRows} * w.strideBytes);
        addDequantDispatch(dequant, seg, dst, pieceRows, w.strideBytes / uint32_t{sizeof(_Float16)},
                           lo - seg.columnOffset);
      }
      layerWeights_[i].push_back(std::move(w));
      if (!sampleWeight) sampleWeight = &layerWeights_[i].back();
    }
  }
  static_cast<void>(backend_.submitCommandAsync(dequant.dispatches()).wait());

  const std::string mil = buildNemoMixerProgram(hidden_, blockWidth_, memory_.input, *sampleWeight,
                                                memory_.outputs[0], functionRows_);
  program_ = std::make_unique<ane::Program>(mil, std::span<const uint8_t>{}, std::move(limits));

  bindings_.resize(functionRows_.size());
  for (size_t e = 0; e < functionRows_.size(); ++e) {
    const uint32_t proc = program_->procedure(fnName(functionRows_[e]));
    const std::vector<std::string> &names = program_->inputs(proc);
    bindings_[e].resize(layerSpecs_.size());
    for (size_t i = 0; i < layerSpecs_.size(); ++i) {
      const LayerSpec &spec = layerSpecs_[i];
      if (!spec.aneBlocks) continue;
      bindings_[e][i].reserve(spec.aneBlocks);
      for (uint32_t s = 0; s < spec.aneBlocks; ++s) {
        std::vector<ane::Surface> ins;
        ins.reserve(names.size());
        for (const std::string &name : names) {
          if (name == "x") ins.push_back(memory_.input);
          else if (name == "w") ins.push_back(layerWeights_[i][s]);
          else throw std::logic_error("ANE NemoChonk mixer program has unknown input " + name);
        }
        bindings_[e][i].push_back(program_->bind(proc, ins, memory_.outputs[s]));
      }
    }
  }
}

AneNemoMixer::~AneNemoMixer() { detachWindow(); }

void AneNemoMixer::clearAllocations() noexcept {
  bindings_.clear();
  program_.reset();
  layerWeights_.clear();
  memory_ = {};
  allocatedBytes_ = 0;
}

bool AneNemoMixer::release() {
  if (unfinished_ || pending_ || !jobs_.empty())
    throw std::logic_error("ANE mixer released with unfinished work");
  if (!program_ || backend_.commandInFlight() || !handoff_.idle()) return false;
  detachWindow();
  try {
    program_->unload({kReloadLimit, interrupted_});
  } catch (const std::exception &error) {
    handoff_.retire(std::string("its program did not unload: ") + error.what());
    warnStopped();
  }
  releasedBytes_ = allocatedBytes_;
  clearAllocations();
  return true;
}

void AneNemoMixer::restore(const metal::AllocationAdmission &admit) noexcept {
  if (!releasedBytes_ || handoff_.retired()) return;
  const uint64_t bytes = std::exchange(releasedBytes_, 0);
  std::string failure;
  try {
    const auto result = admit(bytes, [&] { allocate({kReloadLimit, interrupted_}); });
    if (result) return;
    failure = metal::allocationFailureName(result.failure);
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
    failure = "an unknown exception";
  }
  clearAllocations();
  handoff_.retire("the mixer could not be restored: " + failure);
  warnStopped();
}

bool AneNemoMixer::offloads(uint32_t rows) const {
  return program_ && rows >= minimumRows_ && rows <= maximumRows_ && !handoff_.retired();
}

bool AneNemoMixer::offloadsLayer(uint32_t layer) const noexcept {
  return program_ && layer < layerSpecs_.size() && layerSpecs_[layer].aneBlocks > 0;
}

bool AneNemoMixer::begin() {
  detachWindow();
  if (std::exchange(unfinished_, false)) {
    handoff_.cancel("a command whose NemoChonk mixer it offloaded did not finish");
    warnStopped();
  }
  jobs_.clear();
  pending_.reset();
  committedEvaluations_ = 0;
  committedRows_ = 0;
  committedFuncRows_ = 0;
  joined_ = 0;
  if (!program_ || handoff_.retired()) return false;
  window_ = std::make_shared<Window>(this);
  auto *permits = static_cast<uint32_t *>(memory_.permits.contents());
  std::fill_n(permits, kPermitCount, 0u);
  permits[0] = 1; // First pack has no preceding evaluation.
  memory_.permit = backend_.view(memory_.permits, 0, sizeof(uint32_t));
  return true;
}

void AneNemoMixer::start(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized,
                         uint32_t rows) {
  if (!offloadsLayer(layer)) throw std::invalid_argument("AneNemoMixer start() on non-offloaded layer");
  if (!window_) throw std::logic_error("AneNemoMixer start() without begin()");
  if (!rows || rows > maximumRows_) throw std::invalid_argument("AneNemoMixer row count out of range");
  if (pending_) throw std::logic_error("AneNemoMixer start() called before previous layer's join()");
  const auto found = std::ranges::find_if(functionRows_, [rows](uint32_t size) { return size >= rows; });
  if (found == functionRows_.end()) throw std::invalid_argument("AneNemoMixer has no function for row count");
  const uint32_t funcRows = *found;
  const auto evalIndex = static_cast<uint32_t>(found - functionRows_.begin());

  const uint32_t inputStrideHalves = memory_.input.strideBytes / uint32_t{sizeof(_Float16)};
  graph.add("ane_mixer_row_scale", {normalized, memory_.sxF32}, AneMixerRowScaleParams{hidden_, rows}, {funcRows, 1, 1},
            {256, 1, 1});
  graph.add("ane_mixer_pack_checked", {normalized, memory_.sxF32, memory_.input.buffer, memory_.permit},
            AneMixerPackParams{hidden_, rows, inputStrideHalves},
            {funcRows / ANE_FFN_TILE, hidden_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});

  // Chain all offloaded blocks of this layer in ANE hardware: ready -> done0 -> done1 -> ... -> doneLast.
  const uint32_t blocks = layerSpecs_[layer].aneBlocks;
  const uint64_t ready = handoff_.next();
  uint64_t prev = ready;
  for (uint32_t s = 0; s < blocks; ++s) {
    const uint64_t done = handoff_.next();
    jobs_.push_back({evalIndex, layer, s, rows, prev, done});
    prev = done;
  }
  const uint64_t doneLast = prev;
  pending_ = Pending{layer, rows};

  memory_.permit = backend_.view(memory_.permits, ++joined_ * sizeof(uint32_t), sizeof(uint32_t));
  graph.hostBeside(
      [window = window_, blocks, event = handoff_.event(), ready, wait = handoff_.hostJoin(doneLast),
       permit = memory_.permit] {
        event.signal(ready);
        window->topUp(blocks);
        if (wait()) *static_cast<uint32_t *>(permit.contents()) = 1;
      },
      metal::HostStepGpu::Idle, {memory_.permit});
}

void AneNemoMixer::addUnpack(metal::CommandGraph &graph, const ane::Surface &src, const metal::MetalBuffer &dst,
                             uint32_t rows, uint32_t dstStride, uint32_t dstOffset) {
  const AneMixerUnpackParams params{
      blockWidth_,
      rows,
      src.strideBytes / uint32_t{sizeof(_Float16)},
      dstStride,
      dstOffset,
      blockWidth_,
      blockWidth_,
  };
  const uint32_t rowTiles = (rows + ANE_FFN_TILE - 1u) / ANE_FFN_TILE;
  graph.add("ane_mixer_unpack", {src.buffer, memory_.sxF32, dst, memory_.status, memory_.permit}, params,
            {rowTiles, blockWidth_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
}

void AneNemoMixer::join(metal::CommandGraph &graph, const metal::MetalBuffer &dst) {
  const std::optional<Pending> step = std::exchange(pending_, std::nullopt);
  if (!step) throw std::logic_error("AneNemoMixer join() called without matching start()");
  const LayerSpec &spec = layerSpecs_[step->layer];
  graph.joinHost();
  for (uint32_t s = 0; s < spec.aneBlocks; ++s) {
    addUnpack(graph, memory_.outputs[s], dst, step->rows, spec.dstStride, spec.aneStartCol + s * blockWidth_);
  }
}

void AneNemoMixer::cancelPending(const std::string &reason) {
  jobs_.clear();
  detachWindow();
  pending_.reset();
  unfinished_ = false;
  handoff_.cancel(reason);
  warnStopped();
}

void AneNemoMixer::detachWindow() noexcept {
  if (auto window = std::exchange(window_, {})) {
    std::lock_guard lock(window->mutex);
    window->owner = nullptr;
  }
}

void AneNemoMixer::Window::topUp(size_t count) {
  std::lock_guard lock(mutex);
  if (!owner) return;
  const size_t end = cursor + std::min(count, jobs.size() - cursor);
  while (cursor < end && !owner->handoff_.retired()) owner->queue(jobs[cursor++]);
}

void AneNemoMixer::enqueuePending() {
  if (!window_) throw std::logic_error("AneNemoMixer enqueuePending() without begin()");
  if (pending_) throw std::logic_error("AneNemoMixer enqueuePending() called with unjoined layer");
  if (jobs_.size() > kMaxJobsPerCommand)
    throw std::logic_error("AneNemoMixer command exceeds kMaxJobsPerCommand");
  std::vector<Job> jobs = std::exchange(jobs_, {});
  unfinished_ = !jobs.empty();
  committedEvaluations_ = static_cast<uint32_t>(jobs.size());
  committedRows_ = jobs.empty() ? 0 : jobs.front().rows;
  committedFuncRows_ = jobs.empty() ? 0 : functionRows_[jobs.front().evalIndex];
  {
    std::lock_guard lock(window_->mutex);
    window_->jobs = std::move(jobs);
    window_->cursor = 0;
  }
  window_->topUp(kInFlightWindow);
}

bool AneNemoMixer::finish(const metal::CommandTiming &timing) {
  detachWindow();
  if (!unfinished_) return true;
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_.finish();
  if (std::exchange(*static_cast<uint32_t *>(memory_.status.contents()), 0u) && ran) {
    handoff_.retire("the Neural Engine NemoChonk mixer output was not finite");
    ran.reset();
  }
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
    logLine("ANE NemoChonk mixer debug: rows=", committedRows_, " func=", committedFuncRows_,
            " evals=", committedEvaluations_, " wall=", std::fixed, std::setprecision(1),
            timing.wallSeconds * 1000.0, "ms gpu=", timing.gpuSeconds * 1000.0,
            "ms aneTotal=", aneMs, "ms (", aneMs / std::max<uint32_t>(committedEvaluations_, 1u),
            "ms/eval) aneMax=", aneMaxMs, "ms");
  }
  return true;
}

void AneNemoMixer::queue(const Job &job) {
  const ane::Program::Binding &binding = bindings_.at(job.evalIndex).at(job.layer).at(job.slot);
  handoff_.queue(job.ready, job.done,
                 [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                   program_->enqueue(binding, event, wait, signal, std::move(report));
                 });
}

void AneNemoMixer::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine NemoChonk mixer offload stopped (", handoff_.reason(),
             "); falling back to GPU alone.");
}

} // namespace splash::ops
