#include "ops/AneNemoFfn.hpp"

#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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
constexpr uint32_t kPermitCount = AneNemoFfn::kMaxJobsPerCommand + 1u;

std::string dims4(uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return "[" + std::to_string(n) + ", " + std::to_string(c) + ", " + std::to_string(h) + ", " + std::to_string(w) + "]";
}

std::string tensor4(std::string_view type, uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return "tensor<" + std::string(type) + ", " + dims4(n, c, h, w) + ">";
}

std::string fp16Lit(double v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "fp16(%a)", v);
  return buf;
}

std::string fnName(uint32_t rows) { return "nemo_ffn_" + std::to_string(rows); }

std::vector<uint32_t> functionSizes(uint32_t minimum, uint32_t maximum) {
  std::vector<uint32_t> sizes;
  const uint32_t first = ((std::max(minimum, AneNemoFfn::kMinimumFunctionRows) + 127u) / 128u) * 128u;
  for (uint32_t rows = first; rows <= maximum; rows += 128u) sizes.push_back(rows);
  if (sizes.empty() || sizes.back() < maximum) {
    const uint32_t alignedMax = ((maximum + ANE_FFN_TILE - 1u) / ANE_FFN_TILE) * ANE_FFN_TILE;
    sizes.push_back(alignedMax);
  }
  return sizes;
}

// Fused FP16 clamped-ReLU^2 FFN MIL program:
//   u   = (W_up @ X_normed) * sx
//   r4  = relu(tanh(u / clamp)) * sqrt(clamp)    in [0, 4] for clamp=16
//   sq  = r4 * r4                                in [0, 16] (overflow-free in FP16!)
//   Y   = W_down @ sq                            (GPU join scales by clamp = 16.0f)
// Note: (sqrt(clamp) * max(0, tanh(u / clamp)))^2 * clamp == max(0, clamp * tanh(u / clamp))^2.
std::string buildNemoFfnProgram(uint32_t hidden, uint32_t blockCols, float reluClamp,
                                const ane::Surface &inputSurf, const ane::Surface &sxSurf,
                                const ane::Surface &wuSurf, const ane::Surface &wdSurf,
                                const ane::Surface &outSurf, std::span<const uint32_t> sizes) {
  const std::string invClamp = fp16Lit(1.0 / double(reluClamp));
  const std::string sqrtClamp = fp16Lit(std::sqrt(double(reluClamp)));
  std::string mil = "program(1.3)\n{\n";
  for (const uint32_t rows : sizes) {
    std::string body;
    const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
    const std::string params = inputSurf.bufferType(hidden, rows) + " x, " + sxSurf.bufferType(1, rows) + " sx, " +
                               wuSurf.bufferType(blockCols, hidden) + " wu, " +
                               wdSurf.bufferType(hidden, blockCols) + " wd";
    line(tensor4("fp16", 1, 1, hidden, rows) + " xt = tensor_buffer_to_tensor<ios17>(input = x)");
    line(tensor4("fp16", 1, 1, 1, rows) + " sxt = tensor_buffer_to_tensor<ios17>(input = sx)");
    line(tensor4("fp16", 1, 1, blockCols, hidden) + " wut = tensor_buffer_to_tensor<ios17>(input = wu)");
    line(tensor4("fp16", 1, 1, hidden, blockCols) + " wdt = tensor_buffer_to_tensor<ios17>(input = wd)");
    line(tensor4("fp16", 1, 1, blockCols, rows) +
         " u0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wut, y = xt)");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " u = mul(x = u0, y = sxt)");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " us = mul(x = u, y = " + invClamp + ")");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " th = tanh(x = us)");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " rl = relu(x = th)");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " rs = mul(x = rl, y = " + sqrtClamp + ")");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " sq = mul(x = rs, y = rs)");
    line(tensor4("fp16", 1, 1, hidden, rows) +
         " yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wdt, y = sq)");
    line(outSurf.bufferType(hidden, rows) +
         " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
         "strides = tensor<int64, [4]>(" +
         outSurf.strides(hidden) + "))");
    mil += "    func " + fnName(rows) + "<ios18>(" + params + ") {\n" + body + "    } -> (y);\n";
  }
  mil += "}\n";
  return mil;
}

void addDequantRowsDispatch(metal::CommandGraph &graph, const QuantizedSegment &seg, const metal::MetalBuffer &dst,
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

void addDequantColsDispatch(metal::CommandGraph &graph, const QuantizedSegment &seg, const metal::MetalBuffer &dst,
                            uint32_t rows, uint32_t width, uint32_t dstStrideHalves, uint32_t colOffset) {
  const AneNemoDequantColsParams params{
      seg.inputSize / 32u,
      width,
      dstStrideHalves,
      seg.formatId,
      rows,
      colOffset,
  };
  graph.add("ane_nemo_dequant_cols", {seg.plane0, seg.plane1Slot(), seg.meta, dst}, params,
            {(rows + ANE_FFN_WEIGHT_ROWS - 1u) / ANE_FFN_WEIGHT_ROWS, (width + 127u) / 128u, 1},
            {ANE_FFN_WEIGHT_THREADS, 1, 1});
}

} // namespace

AneNemoFfn::AneNemoFfn(metal::MetalBackend &backend, std::span<const NemoAneFfnLayer> layers, uint32_t blockCols,
                       float reluClamp, uint32_t minimumRows, uint32_t maximumRows,
                       std::function<bool()> interrupted)
    : backend_(backend),
      blockCols_(blockCols),
      reluClamp_(reluClamp),
      outScale_(reluClamp),
      handoff_(backend, kHandoffBound, ane::Handoff::Join::Host) {
  if (layers.empty()) throw std::invalid_argument("AneNemoFfn requires at least one layer");
  if (!blockCols_ || blockCols_ % 128u != 0 || blockCols_ % QUANT_TILE_ROWS != 0 ||
      blockCols_ % ANE_FFN_TILE != 0) {
    throw std::invalid_argument("AneNemoFfn blockCols must be divisible by 128");
  }
  maximumRows_ = std::clamp(maximumRows, kMinimumFunctionRows, SPLASH_PREFILL_TOKEN_BUDGET);
  minimumRows_ = std::clamp(minimumRows, kMinimumFunctionRows, maximumRows_);
  functionRows_ = functionSizes(minimumRows_, maximumRows_);
  const uint32_t surfaceMaxRows = functionRows_.back();

  layerSpecs_.resize(layers.size());
  for (size_t i = 0; i < layers.size(); ++i) {
    const NemoAneFfnLayer &src = layers[i];
    if (!src.aneBlocks) continue;
    if (!src.up || !src.down || !src.up->takesPlaneViews() || !src.down->takesPlaneViews())
      throw std::invalid_argument("AneNemoFfn requires unrotated single-segment quantized projections");
    if (src.aneBlocks > kMaxBlocksPerLayer)
      throw std::invalid_argument("AneNemoFfn aneBlocks exceeds kMaxBlocksPerLayer");
    const uint32_t inter = src.up->outputSize;
    const uint32_t h = src.up->inputSize;
    if (src.down->inputSize != inter || src.down->outputSize != h)
      throw std::invalid_argument("AneNemoFfn up/down shapes do not match");
    const uint32_t aneCols = src.aneBlocks * blockCols_;
    if (aneCols >= inter || (inter - aneCols) % 64u != 0)
      throw std::invalid_argument("AneNemoFfn GPU remainder must be a positive multiple of 64");
    if (!hidden_) {
      hidden_ = h;
      if (!hidden_ || hidden_ % 256u != 0)
        throw std::invalid_argument("AneNemoFfn hidden size must be divisible by 256");
    } else if (hidden_ != h) {
      throw std::invalid_argument("AneNemoFfn layers differ in hidden size");
    }

    const uint32_t gpuCols = inter - aneCols;
    LayerSpec &spec = layerSpecs_[i];
    spec.gpuCols = gpuCols;
    spec.aneBlocks = src.aneBlocks;
    spec.gpuUp = src.up->rows(backend_, {{0u, gpuCols}});
    spec.gpuDown = src.down->leadingInputs(gpuCols);
    totalBlocks_ += src.aneBlocks;
    maxUsedSlots_ = std::max(maxUsedSlots_, src.aneBlocks);
  }

  if (!totalBlocks_) throw std::invalid_argument("AneNemoFfn has zero offloaded blocks");
  if (totalBlocks_ > kMaxJobsPerCommand)
    throw std::invalid_argument("AneNemoFfn exceeds kMaxJobsPerCommand");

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

  memory_.sxF32 = makeBuffer(uint64_t{surfaceMaxRows} * sizeof(float), "ane nemo ffn sx_f32");
  memory_.status = makeBuffer(sizeof(uint32_t), "ane nemo ffn status");
  *static_cast<uint32_t *>(memory_.status.contents()) = 0;
  memory_.permits = makeBuffer(kPermitCount * sizeof(uint32_t), "ane nemo ffn permits");
  memory_.input = makeSurface(hidden_, surfaceMaxRows);
  memory_.sxFp16 = makeSurface(1u, surfaceMaxRows);
  for (uint32_t s = 0; s < maxUsedSlots_; ++s) {
    memory_.outputs[s] = makeSurface(hidden_, surfaceMaxRows);
  }

  // One-time GPU dequantization of all offloaded up [blockCols, hidden] and down [hidden, blockCols] slices.
  metal::CommandGraph dequant(2u * totalBlocks_ + 8u);
  layerWeights_.resize(layers.size());
  const BlockWeights *sampleBlock = nullptr;
  for (size_t i = 0; i < layers.size(); ++i) {
    const LayerSpec &spec = layerSpecs_[i];
    if (!spec.aneBlocks) continue;
    const QuantizedSegment &upSeg = layers[i].up->blocks().segments.front();
    const QuantizedSegment &dnSeg = layers[i].down->blocks().segments.front();
    layerWeights_[i].reserve(spec.aneBlocks);
    for (uint32_t s = 0; s < spec.aneBlocks; ++s) {
      const uint32_t colStart = spec.gpuCols + s * blockCols_;
      BlockWeights bw;
      bw.wu = makeSurface(blockCols_, hidden_);
      bw.wd = makeSurface(hidden_, blockCols_);
      addDequantRowsDispatch(dequant, upSeg, bw.wu.buffer, blockCols_,
                             bw.wu.strideBytes / uint32_t{sizeof(_Float16)}, colStart);
      addDequantColsDispatch(dequant, dnSeg, bw.wd.buffer, hidden_, blockCols_,
                             bw.wd.strideBytes / uint32_t{sizeof(_Float16)}, colStart);
      layerWeights_[i].push_back(std::move(bw));
      if (!sampleBlock) sampleBlock = &layerWeights_[i].back();
    }
  }
  static_cast<void>(backend_.submitCommandAsync(dequant.dispatches()).wait());

  const std::string mil = buildNemoFfnProgram(hidden_, blockCols_, reluClamp_, memory_.input, memory_.sxFp16,
                                              sampleBlock->wu, sampleBlock->wd, memory_.outputs[0], functionRows_);
  program_ = std::make_unique<ane::Program>(mil, std::span<const uint8_t>{},
                                            ane::Program::Limits{kProgramLimit, std::move(interrupted)});

  bindings_.resize(functionRows_.size());
  for (size_t e = 0; e < functionRows_.size(); ++e) {
    const uint32_t proc = program_->procedure(fnName(functionRows_[e]));
    const std::vector<std::string> &names = program_->inputs(proc);
    bindings_[e].resize(layers.size());
    for (size_t i = 0; i < layers.size(); ++i) {
      const LayerSpec &spec = layerSpecs_[i];
      if (!spec.aneBlocks) continue;
      bindings_[e][i].reserve(spec.aneBlocks);
      for (uint32_t s = 0; s < spec.aneBlocks; ++s) {
        std::vector<ane::Surface> ins;
        ins.reserve(names.size());
        for (const std::string &name : names) {
          if (name == "x") ins.push_back(memory_.input);
          else if (name == "sx") ins.push_back(memory_.sxFp16);
          else if (name == "wu") ins.push_back(layerWeights_[i][s].wu);
          else if (name == "wd") ins.push_back(layerWeights_[i][s].wd);
          else throw std::logic_error("ANE NemoChonk FFN program has unknown input " + name);
        }
        bindings_[e][i].push_back(program_->bind(proc, ins, memory_.outputs[s]));
      }
    }
  }
}

AneNemoFfn::~AneNemoFfn() = default;

bool AneNemoFfn::offloads(uint32_t rows) const {
  return rows >= minimumRows_ && rows <= maximumRows_ && !handoff_.retired();
}

bool AneNemoFfn::offloadsLayer(uint32_t layer) const noexcept {
  return layer < layerSpecs_.size() && layerSpecs_[layer].aneBlocks > 0;
}

bool AneNemoFfn::begin() {
  if (std::exchange(unfinished_, false)) {
    handoff_.cancel("a command whose NemoChonk FFN it offloaded did not finish");
    warnStopped();
  }
  jobs_.clear();
  window_ = std::make_shared<Window>();
  pending_.reset();
  committedEvaluations_ = 0;
  committedRows_ = 0;
  committedFuncRows_ = 0;
  joined_ = 0;
  if (handoff_.retired()) return false;
  auto *permits = static_cast<uint32_t *>(memory_.permits.contents());
  std::fill_n(permits, kPermitCount, 0u);
  permits[0] = 1;
  memory_.permit = backend_.view(memory_.permits, 0, sizeof(uint32_t));
  return true;
}

void AneNemoFfn::start(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized,
                       uint32_t rows) {
  if (!offloadsLayer(layer)) throw std::invalid_argument("AneNemoFfn start() on non-offloaded layer");
  if (!rows || rows > maximumRows_) throw std::invalid_argument("AneNemoFfn row count out of range");
  if (pending_) throw std::logic_error("AneNemoFfn start() called before previous layer's join()");
  const auto found = std::ranges::find_if(functionRows_, [rows](uint32_t size) { return size >= rows; });
  if (found == functionRows_.end()) throw std::invalid_argument("AneNemoFfn has no function for row count");
  const uint32_t funcRows = *found;
  const auto evalIndex = static_cast<uint32_t>(found - functionRows_.begin());

  const uint32_t inputStrideHalves = memory_.input.strideBytes / uint32_t{sizeof(_Float16)};
  graph.add("ane_nemo_row_scale", {normalized, memory_.sxF32, memory_.sxFp16.buffer, memory_.permit},
            AneMixerRowScaleParams{hidden_, rows}, {funcRows, 1, 1}, {256, 1, 1});
  graph.add("ane_mixer_pack_checked", {normalized, memory_.sxF32, memory_.input.buffer, memory_.permit},
            AneMixerPackParams{hidden_, rows, inputStrideHalves},
            {funcRows / ANE_FFN_TILE, hidden_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});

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
      [this, window = window_, blocks, event = handoff_.event(), ready, wait = handoff_.hostJoin(doneLast),
       permit = memory_.permit] {
        event.signal(ready);
        topUp(window, blocks);
        if (wait()) *static_cast<uint32_t *>(permit.contents()) = 1;
      },
      metal::HostStepGpu::Idle, {memory_.permit});
}

void AneNemoFfn::addJoin(metal::CommandGraph &graph, const ane::Surface &src, const metal::MetalBuffer &dst,
                         uint32_t rows) {
  const AneNemoFfnJoinParams params{
      hidden_,
      rows,
      src.strideBytes / uint32_t{sizeof(_Float16)},
      outScale_,
  };
  const uint32_t rowTiles = (rows + ANE_FFN_TILE - 1u) / ANE_FFN_TILE;
  graph.add("ane_nemo_ffn_join", {src.buffer, dst, memory_.status, memory_.permit}, params,
            {rowTiles, hidden_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
}

void AneNemoFfn::join(metal::CommandGraph &graph, const metal::MetalBuffer &dst) {
  const std::optional<Pending> step = std::exchange(pending_, std::nullopt);
  if (!step) throw std::logic_error("AneNemoFfn join() called without matching start()");
  const LayerSpec &spec = layerSpecs_[step->layer];
  graph.joinHost();
  for (uint32_t s = 0; s < spec.aneBlocks; ++s) {
    addJoin(graph, memory_.outputs[s], dst, step->rows);
  }
}

void AneNemoFfn::cancelPending(const std::string &reason) {
  jobs_.clear();
  window_.reset();
  pending_.reset();
  unfinished_ = false;
  handoff_.cancel(reason);
  warnStopped();
}

void AneNemoFfn::topUp(const std::shared_ptr<Window> &window, size_t count) {
  if (!window || !count || handoff_.retired()) return;
  std::vector<Job> batch;
  {
    std::lock_guard lock(window->mutex);
    const size_t avail = window->jobs.size() - window->cursor;
    const size_t take = std::min(avail, count);
    if (!take) return;
    batch.assign(window->jobs.begin() + static_cast<std::ptrdiff_t>(window->cursor),
                 window->jobs.begin() + static_cast<std::ptrdiff_t>(window->cursor + take));
    window->cursor += take;
  }
  for (const Job &job : batch) {
    if (handoff_.retired()) break;
    queue(job);
  }
}

void AneNemoFfn::enqueuePending() {
  if (pending_) throw std::logic_error("AneNemoFfn enqueuePending() called with unjoined layer");
  if (jobs_.size() > kMaxJobsPerCommand)
    throw std::logic_error("AneNemoFfn command exceeds kMaxJobsPerCommand");
  std::vector<Job> jobs = std::exchange(jobs_, {});
  unfinished_ = !jobs.empty();
  committedEvaluations_ = static_cast<uint32_t>(jobs.size());
  committedRows_ = jobs.empty() ? 0 : jobs.front().rows;
  committedFuncRows_ = jobs.empty() ? 0 : functionRows_[jobs.front().evalIndex];
  if (!window_) window_ = std::make_shared<Window>();
  {
    std::lock_guard lock(window_->mutex);
    window_->jobs = std::move(jobs);
    window_->cursor = 0;
  }
  topUp(window_, kInFlightWindow);
}

bool AneNemoFfn::finish(const metal::CommandTiming &timing) {
  if (!unfinished_) return true;
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_.finish();
  if (std::exchange(*static_cast<uint32_t *>(memory_.status.contents()), 0u) && ran) {
    handoff_.retire("the Neural Engine NemoChonk FFN output was not finite");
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
  if (const char *dbg = std::getenv("SPLASH_ANE_FFN_DEBUG"); dbg && *dbg && *dbg != '0') {
    logLine("ANE NemoChonk FFN debug: rows=", committedRows_, " func=", committedFuncRows_,
            " evals=", committedEvaluations_, " wall=", std::fixed, std::setprecision(1),
            timing.wallSeconds * 1000.0, "ms gpu=", timing.gpuSeconds * 1000.0,
            "ms aneTotal=", aneMs, "ms (", aneMs / std::max<uint32_t>(committedEvaluations_, 1u),
            "ms/eval) aneMax=", aneMaxMs, "ms");
  }
  return true;
}

void AneNemoFfn::queue(const Job &job) {
  const ane::Program::Binding &binding = bindings_.at(job.evalIndex).at(job.layer).at(job.slot);
  handoff_.queue(job.ready, job.done,
                 [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                   program_->enqueue(binding, event, wait, signal, std::move(report));
                 });
}

void AneNemoFfn::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine NemoChonk FFN offload stopped (", handoff_.reason(),
             "); falling back to GPU alone.");
}

} // namespace splash::ops
