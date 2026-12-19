#include "ops/AneSwiGluFfn.hpp"

#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <chrono>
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
constexpr auto kReloadLimit = std::chrono::seconds(10);
constexpr uint32_t kPermitCount = AneSwiGluFfn::kMaxJobsPerCommand + 1u;

uint64_t alignUp(uint64_t bytes) noexcept { return (bytes + 16383ULL) & ~16383ULL; }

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

std::string fnName(uint32_t rows) { return "swiglu_ffn_" + std::to_string(rows); }

std::vector<uint32_t> functionSizes(uint32_t minimum, uint32_t maximum) {
  std::vector<uint32_t> sizes;
  const uint32_t first = ((std::max(minimum, AneSwiGluFfn::kMinimumFunctionRows) + 127u) / 128u) * 128u;
  for (uint32_t rows = first; rows <= maximum; rows += 128u) sizes.push_back(rows);
  if (sizes.empty() || sizes.back() < maximum) {
    const uint32_t alignedMax = ((maximum + ANE_FFN_TILE - 1u) / ANE_FFN_TILE) * ANE_FFN_TILE;
    sizes.push_back(alignedMax);
  }
  return sizes;
}

uint32_t envUint(const char *name, uint32_t fallback, uint32_t lo, uint32_t hi) noexcept {
  const char *env = std::getenv(name);
  if (!env || !*env) return fallback;
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(env, &end, 10);
  if (end == env || *end != '\0') return fallback;
  return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, lo, hi));
}

// FP16 SwiGLU MIL program using a scaled tanh to limit intermediate peaks:
//   x  = X / sx                              with a peak of 16 to 32 for ordinary rows
//   g0 = wg @ x, u0 = wu @ x                 both projections share the scale
//   gh = 0.5 * (g0 * sx)                     = (W_g X) / 2
//   sd = (0.5 * g0) * (1 + tanh(gh))         = silu(W_g X) / sx, |sd| <= |g0|
//   h  = sd * u0                             = silu(W_g X) * (W_u X) / sx^2
//   yt = wd @ h                              = (W_d @ (silu(W_g X) * (W_u X))) / sx^2
// GPU join multiplies yt by (sx * sx) in FP32 and accumulates into dst.
std::string buildSwiGluFfnProgram(uint32_t hidden, uint32_t blockCols, const ane::Surface &inputSurf,
                                  const ane::Surface &sxSurf, const ane::Surface &wgSurf, const ane::Surface &wuSurf,
                                  const ane::Surface &wdSurf, const ane::Surface &outSurf,
                                  std::span<const uint32_t> sizes) {
  const std::string halfLit = fp16Lit(0.5);
  const std::string oneLit = fp16Lit(1.0);
  std::string mil = "program(1.3)\n{\n";
  for (const uint32_t rows : sizes) {
    std::string body;
    const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
    const std::string params = inputSurf.bufferType(hidden, rows) + " x, " + sxSurf.bufferType(1, rows) + " sx, " +
                               wgSurf.bufferType(blockCols, hidden) + " wg, " +
                               wuSurf.bufferType(blockCols, hidden) + " wu, " +
                               wdSurf.bufferType(hidden, blockCols) + " wd";
    line(tensor4("fp16", 1, 1, hidden, rows) + " xt = tensor_buffer_to_tensor<ios17>(input = x)");
    line(tensor4("fp16", 1, 1, 1, rows) + " sxt = tensor_buffer_to_tensor<ios17>(input = sx)");
    line(tensor4("fp16", 1, 1, blockCols, hidden) + " wgt = tensor_buffer_to_tensor<ios17>(input = wg)");
    line(tensor4("fp16", 1, 1, blockCols, hidden) + " wut = tensor_buffer_to_tensor<ios17>(input = wu)");
    line(tensor4("fp16", 1, 1, hidden, blockCols) + " wdt = tensor_buffer_to_tensor<ios17>(input = wd)");
    line(tensor4("fp16", 1, 1, blockCols, rows) +
         " g0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wgt, y = xt)");
    line(tensor4("fp16", 1, 1, blockCols, rows) +
         " u0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wut, y = xt)");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " g0h = mul(x = g0, y = " + halfLit + ")");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " gh = mul(x = g0h, y = sxt)");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " th = tanh(x = gh)");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " tp = add(x = th, y = " + oneLit + ")");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " sd = mul(x = g0h, y = tp)");
    line(tensor4("fp16", 1, 1, blockCols, rows) + " h = mul(x = sd, y = u0)");
    line(tensor4("fp16", 1, 1, hidden, rows) +
         " yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wdt, y = h)");
    line(outSurf.bufferType(hidden, rows) +
         " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
         "strides = tensor<int64, [4]>(" +
         outSurf.strides(hidden) + "))");
    mil += "    func " + fnName(rows) + "<ios18>(" + params + ") {\n" + body + "    } -> (y);\n";
  }
  mil += "}\n";
  return mil;
}

void addWeights(metal::CommandGraph &graph, const QuantizedSegment &seg, const ane::Surface &dst,
                uint32_t row, uint32_t input, uint32_t rows, uint32_t width) {
  const AneSwiGluFfnWeightParams params{
      seg.inputSize / 32u, row, input, width, dst.strideBytes / uint32_t{sizeof(_Float16)}, seg.formatId, rows};
  graph.add("ane_swiglu_ffn_weights", {seg.plane0, seg.plane1Slot(), seg.meta, dst.buffer}, params,
            {(rows + ANE_FFN_WEIGHT_ROWS - 1u) / ANE_FFN_WEIGHT_ROWS, (width + 127u) / 128u, 1},
            {ANE_FFN_WEIGHT_THREADS, 1, 1});
}

} // namespace

bool AneSwiGluFfn::configuredEnabled() noexcept {
  const char *env = std::getenv("SPLASH_ANE_SWIGLU");
  return env && std::string_view(env) == "1";
}

uint32_t AneSwiGluFfn::configuredBlocks() noexcept {
  return envUint("SPLASH_ANE_SWIGLU_BLOCKS", kDefaultBlocks, 1u, kMaxBlocksPerLayer);
}

uint32_t AneSwiGluFfn::configuredBlockCols() noexcept {
  const uint32_t cols = envUint("SPLASH_ANE_SWIGLU_BLOCK_COLS", kDefaultBlockCols, 256u, 4096u);
  return (cols / 256u) * 256u;
}

uint32_t AneSwiGluFfn::configuredMinimumRows() noexcept {
  return envUint("SPLASH_ANE_SWIGLU_MIN_ROWS", kDefaultMinimumRows, kMinimumFunctionRows, SPLASH_PREFILL_TOKEN_BUDGET);
}

uint32_t AneSwiGluFfn::configuredMaximumRows() noexcept {
  return envUint("SPLASH_ANE_SWIGLU_MAX_ROWS", SPLASH_PREFILL_TOKEN_BUDGET, kMinimumFunctionRows,
                 SPLASH_PREFILL_TOKEN_BUDGET);
}

const char *AneSwiGluFfn::unsupported(std::span<const SwiGluProjections> layers, uint32_t blocks,
                                      uint32_t blockCols) noexcept {
  if (layers.empty()) return "ANE SwiGLU FFN offload has no layers";
  if (!blocks || blocks > kMaxBlocksPerLayer) return "ANE SwiGLU FFN block count out of range";
  if (!blockCols || blockCols % 256u != 0 || blockCols % QUANT_TILE_ROWS != 0 || blockCols % ANE_FFN_TILE != 0)
    return "ANE SwiGLU FFN block width must be divisible by 256";
  if (uint64_t{layers.size()} * blocks > kMaxJobsPerCommand)
    return "ANE SwiGLU FFN exceeds maximum evaluations per command";
  uint32_t hidden = 0;
  uint32_t inter = 0;
  for (const SwiGluProjections &src : layers) {
    if (!src.gate || !src.up || !src.down || !src.gate->takesPlaneViews() || !src.up->takesPlaneViews() ||
        !src.down->takesPlaneViews())
      return "ANE SwiGLU FFN requires unrotated single-segment quantized projections";
    if (src.gate->lora || src.up->lora || src.down->lora)
      return "the ANE split does not apply FFN LoRA updates";
    const uint32_t h = src.gate->inputSize;
    const uint32_t m = src.gate->outputSize;
    if (src.up->inputSize != h || src.up->outputSize != m || src.down->inputSize != m || src.down->outputSize != h)
      return "ANE SwiGLU FFN gate/up/down shapes do not match";
    if (!hidden) {
      hidden = h;
      inter = m;
    } else if (hidden != h || inter != m) {
      return "ANE SwiGLU FFN layers differ in hidden or intermediate size";
    }
    const QuantizedSegment &downSeg = src.down->blocks().segments.front();
    const uint32_t unit = 32u * downSeg.format().meta_groups;
    const uint64_t aneCols = uint64_t{blocks} * blockCols;
    if (aneCols >= m || (m - aneCols) % unit != 0 || (m - aneCols) % 64u != 0)
      return "ANE SwiGLU FFN GPU channel remainder does not align to quantization tiles";
  }
  if (!hidden || hidden % 256u != 0) return "ANE SwiGLU FFN requires hidden size divisible by 256";
  if (uint64_t{blockCols} * hidden * 2ULL > 60ULL * 1024ULL * 1024ULL)
    return "ANE SwiGLU FFN block weight surface exceeds Apple7 64 MiB ANE tensor limit";
  return nullptr;
}

uint64_t AneSwiGluFfn::plannedBytes(std::span<const SwiGluProjections> layers, uint32_t blocks, uint32_t blockCols,
                                    uint32_t maximumRows) {
  if (const char *why = unsupported(layers, blocks, blockCols)) throw std::invalid_argument(why);
  const uint32_t hidden = layers.front().gate->inputSize;
  const uint32_t maxRows =
      ((std::clamp(maximumRows, kMinimumFunctionRows, SPLASH_PREFILL_TOKEN_BUDGET) + ANE_FFN_TILE - 1u) /
       ANE_FFN_TILE) *
      ANE_FFN_TILE;
  uint64_t bytes = 0;
  bytes += alignUp(uint64_t{maxRows} * sizeof(float));
  bytes += alignUp(sizeof(uint32_t));
  bytes += alignUp(kPermitCount * sizeof(uint32_t));
  bytes += ane::Surface::bytes(hidden, maxRows, Element::Float16);
  bytes += ane::Surface::bytes(1u, maxRows, Element::Float16);
  bytes += uint64_t{blocks} * ane::Surface::bytes(hidden, maxRows, Element::Float16);
  const uint64_t gateUpSurf = ane::Surface::bytes(blockCols, hidden, Element::Float16);
  const uint64_t downSurf = ane::Surface::bytes(hidden, blockCols, Element::Float16);
  bytes += uint64_t{layers.size()} * blocks * (2ULL * gateUpSurf + downSurf);
  return bytes;
}

AneSwiGluFfn::AneSwiGluFfn(metal::MetalBackend &backend, std::span<const SwiGluProjections> layers, uint32_t blocks,
                           uint32_t blockCols, uint32_t minimumRows, uint32_t maximumRows,
                           std::function<bool()> interrupted)
    : backend_(backend),
      blocks_(blocks),
      blockCols_(blockCols),
      handoff_(backend, kHandoffBound, ane::Handoff::Join::Host) {
  if (const char *why = unsupported(layers, blocks, blockCols)) throw std::invalid_argument(why);
  hidden_ = layers.front().gate->inputSize;
  intermediate_ = layers.front().gate->outputSize;
  gpuCols_ = intermediate_ - blocks_ * blockCols_;
  maximumRows_ = std::clamp(maximumRows, kMinimumFunctionRows, SPLASH_PREFILL_TOKEN_BUDGET);
  minimumRows_ = std::clamp(minimumRows, kMinimumFunctionRows, maximumRows_);
  adaptiveRows_ = envUint("SPLASH_ANE_SWIGLU_ADAPTIVE_ROWS", kDefaultAdaptiveRows, 0u, SPLASH_PREFILL_TOKEN_BUDGET);
  functionRows_ = functionSizes(minimumRows_, maximumRows_);

  layerSpecs_.resize(layers.size());
  for (size_t i = 0; i < layers.size(); ++i) {
    layerSpecs_[i].gate = layers[i].gate->blocks().segments.front();
    layerSpecs_[i].up = layers[i].up->blocks().segments.front();
    layerSpecs_[i].down = layers[i].down->blocks().segments.front();
    layerSpecs_[i].gpuGate.reserve(blocks_);
    layerSpecs_[i].gpuUp.reserve(blocks_);
    layerSpecs_[i].gpuDown.reserve(blocks_);
    for (uint32_t active = 1u; active <= blocks_; ++active) {
      const uint32_t gpuCols = intermediate_ - active * blockCols_;
      layerSpecs_[i].gpuGate.push_back(layers[i].gate->rows(backend_, {{0u, gpuCols}}));
      layerSpecs_[i].gpuUp.push_back(layers[i].up->rows(backend_, {{0u, gpuCols}}));
      layerSpecs_[i].gpuDown.push_back(layers[i].down->leadingInputs(gpuCols));
    }
  }
  allocate(std::move(interrupted));
  restoreBytes_ = allocatedBytes_;
}

void AneSwiGluFfn::allocate(std::function<bool()> interrupted) {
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

  memory_.sxF32 = makeBuffer(uint64_t{surfaceMaxRows} * sizeof(float), "ane swiglu ffn sx_f32");
  memory_.status = makeBuffer(sizeof(uint32_t), "ane swiglu ffn status");
  *static_cast<uint32_t *>(memory_.status.contents()) = 0;
  memory_.permits = makeBuffer(kPermitCount * sizeof(uint32_t), "ane swiglu ffn permits");
  memory_.input = makeSurface(hidden_, surfaceMaxRows);
  memory_.sxFp16 = makeSurface(1u, surfaceMaxRows);
  for (uint32_t s = 0; s < blocks_; ++s) {
    memory_.outputs[s] = makeSurface(hidden_, surfaceMaxRows);
  }

  // Dequantize trailing gate/up [blockCols, hidden] and down [hidden, blockCols] at startup and on restore.
  const auto layerCount = static_cast<uint32_t>(layerSpecs_.size());
  metal::CommandGraph dequant(3u * layerCount * blocks_ + 8u);
  layerWeights_.resize(layerCount);
  for (uint32_t i = 0; i < layerCount; ++i) {
    const LayerSpec &src = layerSpecs_[i];
    layerWeights_[i].reserve(blocks_);
    for (uint32_t s = 0; s < blocks_; ++s) {
      const uint32_t colStart = gpuCols_ + s * blockCols_;
      BlockWeights bw;
      bw.wg = makeSurface(blockCols_, hidden_);
      bw.wu = makeSurface(blockCols_, hidden_);
      bw.wd = makeSurface(hidden_, blockCols_);
      addWeights(dequant, src.gate, bw.wg, colStart, 0, blockCols_, hidden_);
      addWeights(dequant, src.up, bw.wu, colStart, 0, blockCols_, hidden_);
      addWeights(dequant, src.down, bw.wd, 0, colStart, hidden_, blockCols_);
      layerWeights_[i].push_back(std::move(bw));
    }
  }
  static_cast<void>(backend_.submitCommandAsync(dequant.dispatches()).wait());

  if (program_) {
    program_->load({kReloadLimit, {}});
  } else {
    const BlockWeights &sample = layerWeights_.front().front();
    const std::string mil = buildSwiGluFfnProgram(hidden_, blockCols_, memory_.input, memory_.sxFp16, sample.wg,
                                                  sample.wu, sample.wd, memory_.outputs[0], functionRows_);
    program_ = std::make_unique<ane::Program>(mil, std::span<const uint8_t>{},
                                              ane::Program::Limits{kProgramLimit, std::move(interrupted)});
  }

  bindings_.resize(functionRows_.size());
  for (size_t e = 0; e < functionRows_.size(); ++e) {
    const uint32_t proc = program_->procedure(fnName(functionRows_[e]));
    const std::vector<std::string> &names = program_->inputs(proc);
    bindings_[e].resize(layerCount);
    for (uint32_t i = 0; i < layerCount; ++i) {
      bindings_[e][i].reserve(blocks_);
      for (uint32_t s = 0; s < blocks_; ++s) {
        std::vector<ane::Surface> ins;
        ins.reserve(names.size());
        for (const std::string &name : names) {
          if (name == "x") ins.push_back(memory_.input);
          else if (name == "sx") ins.push_back(memory_.sxFp16);
          else if (name == "wg") ins.push_back(layerWeights_[i][s].wg);
          else if (name == "wu") ins.push_back(layerWeights_[i][s].wu);
          else if (name == "wd") ins.push_back(layerWeights_[i][s].wd);
          else throw std::logic_error("ANE SwiGLU FFN program has unknown input " + name);
        }
        bindings_[e][i].push_back(program_->bind(proc, ins, memory_.outputs[s]));
      }
    }
  }
}

AneSwiGluFfn::~AneSwiGluFfn() { detachWindow(); }

bool AneSwiGluFfn::offloads(uint32_t rows) const {
  return commandActive_ && !released_ && rows >= minimumRows_ && rows <= maximumRows_ && !handoff_.retired();
}

bool AneSwiGluFfn::begin() {
  if (std::exchange(unfinished_, false)) {
    handoff_.cancel("a command whose SwiGLU FFN it offloaded did not finish");
    warnStopped();
  }
  jobs_.clear();
  detachWindow();
  pending_.reset();
  committedEvaluations_ = 0;
  committedRows_ = 0;
  committedFuncRows_ = 0;
  joined_ = 0;
  commandActive_ = false;
  if (released_ || handoff_.retired()) return false;
  window_ = std::make_shared<Window>(*this);
  auto *permits = static_cast<uint32_t *>(memory_.permits.contents());
  std::fill_n(permits, kPermitCount, 0u);
  permits[0] = 1;
  memory_.permit = backend_.view(memory_.permits, 0, sizeof(uint32_t));
  commandActive_ = true;
  return true;
}

void AneSwiGluFfn::start(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized,
                         uint32_t rows) {
  if (!commandActive_) throw std::logic_error("AneSwiGluFfn start() without an active command");
  if (!offloadsLayer(layer)) throw std::invalid_argument("AneSwiGluFfn start() on invalid layer");
  if (!rows || rows > maximumRows_) throw std::invalid_argument("AneSwiGluFfn row count out of range");
  if (pending_) throw std::logic_error("AneSwiGluFfn start() called before previous layer's join()");
  const auto found = std::ranges::find_if(functionRows_, [rows](uint32_t size) { return size >= rows; });
  if (found == functionRows_.end()) throw std::invalid_argument("AneSwiGluFfn has no function for row count");
  const uint32_t funcRows = *found;
  const auto evalIndex = static_cast<uint32_t>(found - functionRows_.begin());

  const uint32_t inputStrideHalves = memory_.input.strideBytes / uint32_t{sizeof(_Float16)};
  graph.add("ane_swiglu_ffn_row_scale", {normalized, memory_.sxF32, memory_.sxFp16.buffer, memory_.permit},
            AneSwiGluFfnRowScaleParams{hidden_, rows}, {funcRows, 1, 1}, {256, 1, 1});
  graph.add("ane_swiglu_ffn_pack", {normalized, memory_.sxF32, memory_.input.buffer, memory_.permit},
            AneSwiGluFfnTileParams{hidden_, rows, inputStrideHalves},
            {funcRows / ANE_FFN_TILE, hidden_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});

  const uint32_t active = activeBlocks(rows);
  const uint32_t firstSlot = blocks_ - active;
  const uint64_t ready = handoff_.next();
  uint64_t prev = ready;
  for (uint32_t s = firstSlot; s < blocks_; ++s) {
    const uint64_t done = handoff_.next();
    jobs_.push_back({evalIndex, layer, s, rows, prev, done});
    prev = done;
  }
  const uint64_t doneLast = prev;
  pending_ = Pending{layer, rows, active};

  memory_.permit = backend_.view(memory_.permits, ++joined_ * sizeof(uint32_t), sizeof(uint32_t));
  graph.hostBeside(
      [window = window_, blocks = active, event = handoff_.event(), ready, wait = handoff_.hostJoin(doneLast),
       permit = memory_.permit] {
        event.signal(ready);
        window->topUp(blocks);
        if (wait()) *static_cast<uint32_t *>(permit.contents()) = 1;
      },
      metal::HostStepGpu::Idle, {memory_.permit});
}

void AneSwiGluFfn::join(metal::CommandGraph &graph, const metal::MetalBuffer &dst) {
  const std::optional<Pending> step = std::exchange(pending_, std::nullopt);
  if (!step) throw std::logic_error("AneSwiGluFfn join() called without matching start()");
  graph.joinHost();
  // All partials have the same stride. Combine pairs in FP32 before rounding the sum with the GPU prefix.
  const uint32_t stride = memory_.outputs[0].strideBytes / uint32_t{sizeof(_Float16)};
  const AneSwiGluFfnTileParams params{hidden_, step->rows, stride};
  const metal::DispatchSize groups{(step->rows + ANE_FFN_TILE - 1u) / ANE_FFN_TILE, hidden_ / ANE_FFN_TILE, 1};
  const metal::DispatchSize threads{ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1};
  for (uint32_t s = blocks_ - step->active; s < blocks_; s += 2) {
    const auto &first = memory_.outputs[s].buffer;
    if (s + 1 < blocks_)
      graph.add("ane_swiglu_ffn_join_pair",
                {first, memory_.outputs[s + 1].buffer, memory_.sxF32, dst, memory_.status, memory_.permit},
                params, groups, threads);
    else
      graph.add("ane_swiglu_ffn_join", {first, memory_.sxF32, dst, memory_.status, memory_.permit},
                params, groups, threads);
  }
}

void AneSwiGluFfn::cancelPending(const std::string &reason) {
  jobs_.clear();
  detachWindow();
  pending_.reset();
  commandActive_ = false;
  unfinished_ = false;
  handoff_.cancel(reason);
  warnStopped();
}

void AneSwiGluFfn::detachWindow() noexcept {
  if (auto window = std::move(window_)) {
    std::lock_guard lock(window->mutex);
    window->owner = nullptr;
  }
}

void AneSwiGluFfn::Window::topUp(size_t count) {
  std::lock_guard lock(mutex);
  if (!owner) return;
  const size_t end = cursor + std::min(count, jobs.size() - cursor);
  while (cursor < end && !owner->handoff_.retired())
    owner->queue(jobs[cursor++]);
}

void AneSwiGluFfn::enqueuePending() {
  if (pending_) throw std::logic_error("AneSwiGluFfn enqueuePending() called with unjoined layer");
  if (jobs_.size() > kMaxJobsPerCommand) throw std::logic_error("AneSwiGluFfn command exceeds kMaxJobsPerCommand");
  std::vector<Job> jobs = std::exchange(jobs_, {});
  unfinished_ = !jobs.empty();
  committedEvaluations_ = static_cast<uint32_t>(jobs.size());
  committedRows_ = jobs.empty() ? 0 : jobs.front().rows;
  committedFuncRows_ = jobs.empty() ? 0 : functionRows_[jobs.front().evalIndex];
  if (!window_) window_ = std::make_shared<Window>(*this);
  {
    std::lock_guard lock(window_->mutex);
    window_->jobs = std::move(jobs);
    window_->cursor = 0;
  }
  window_->topUp(kInFlightWindow);
}

bool AneSwiGluFfn::finish(const metal::CommandTiming &timing) {
  commandActive_ = false;
  if (!unfinished_) return true;
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_.finish();
  if (std::exchange(*static_cast<uint32_t *>(memory_.status.contents()), 0u) && ran) {
    handoff_.retire("the Neural Engine SwiGLU FFN output was not finite");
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
    logLine("ANE SwiGLU FFN debug: rows=", committedRows_, " func=", committedFuncRows_,
            " evals=", committedEvaluations_, " wall=", std::fixed, std::setprecision(1),
            timing.wallSeconds * 1000.0, "ms gpu=", timing.gpuSeconds * 1000.0, "ms aneTotal=", aneMs, "ms (",
            aneMs / std::max<uint32_t>(committedEvaluations_, 1u), "ms/eval) aneMax=", aneMaxMs, "ms");
  }
  return true;
}

void AneSwiGluFfn::clearMemory() noexcept {
  // Program bindings also keep their IOSurfaces alive.
  detachWindow();
  bindings_.clear();
  layerWeights_.clear();
  memory_ = {};
  allocatedBytes_ = 0;
}

bool AneSwiGluFfn::release() {
  if (commandActive_ || unfinished_ || pending_ || !jobs_.empty())
    throw std::logic_error("ANE SwiGLU FFN released while a command it encoded is unfinished");
  // Cancelled commands can still have a host step or an ANE evaluation running.
  if (released_ || !program_ || backend_.commandInFlight() || !handoff_.idle()) return false;
  try {
    program_->unload({kReloadLimit, {}});
  } catch (const std::exception &error) {
    handoff_.retire(std::string("its program did not unload: ") + error.what());
    warnStopped();
    program_.reset();
  }
  clearMemory();
  released_ = true;
  logLine("Neural Engine SwiGLU FFN program and surfaces released while idle");
  return true;
}

void AneSwiGluFfn::restore(const metal::AllocationAdmission &admit) noexcept {
  if (!released_ || handoff_.retired()) return;
  const auto start = AwakeClock::now();
  std::string failure = "an unknown exception";
  try {
    const auto result = admit(restoreBytes_, [this] { allocate(); });
    if (!result) throw std::runtime_error(metal::allocationFailureName(result.failure));
    released_ = false;
    logLine("Neural Engine SwiGLU FFN program and surfaces restored in ", std::fixed, std::setprecision(2),
            millisecondsSince(start) / 1000.0, " s");
    return;
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
  }
  clearMemory();
  program_.reset();
  handoff_.retire("its program and surfaces could not be restored: " + failure);
  warnStopped();
}

void AneSwiGluFfn::queue(const Job &job) {
  const ane::Program::Binding &binding = bindings_.at(job.evalIndex).at(job.layer).at(job.slot);
  handoff_.queue(job.ready, job.done,
                 [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
                   program_->enqueue(binding, event, wait, signal, std::move(report));
                 });
}

void AneSwiGluFfn::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine SwiGLU FFN offload stopped (", handoff_.reason(), "); falling back to GPU alone.");
}

} // namespace splash::ops
