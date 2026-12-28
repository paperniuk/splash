#include "ops/AneMixer.hpp"

#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;
constexpr auto kBound = std::chrono::seconds(2);
static_assert(kBound < supervision::kGpuWaitLimit);
constexpr auto kReloadLimit = std::chrono::seconds(10);
constexpr uint32_t kStep = 128;
constexpr uint32_t kPermitStride = 128; // A host write and an earlier GPU read never share a cache line.
static_assert((AneMixer::kMaximumRows - AneMixer::kMinimumRows) % kStep == 0);

uint32_t gateWidth(AneMixer::Layer layer) {
  const auto &segments = layer.input->blocks().segments;
  return layer.head ? segments[0].outputSize / 2 : segments[1].outputSize;
}

std::string dims4(uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return "[" + std::to_string(n) + ", " + std::to_string(c) + ", " + std::to_string(h) + ", " + std::to_string(w) + "]";
}

std::string tensor4(std::string_view type, uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return "tensor<" + std::string(type) + ", " + dims4(n, c, h, w) + ">";
}

std::string fnName(uint32_t rows) { return "mixer_" + std::to_string(rows); }

// Single shared FP16 matmul MIL program: Y[gateWidth, rows] = W[gateWidth, hidden] @ X[hidden, rows].
std::string buildMixerProgram(uint32_t hidden, uint32_t gateWidth, const ane::Surface &inputSurf,
                              const ane::Surface &weightSurf, const ane::Surface &outSurf) {
  std::string mil = "program(1.3)\n{\n";
  for (uint32_t rows = AneMixer::kMinimumRows; rows <= AneMixer::kMaximumRows; rows += kStep) {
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

} // namespace

bool AneMixer::enabled(const DeviceCapabilities &device, bool aneEnabled) noexcept {
  if (!device.isApple7Or8() || !aneEnabled) return false;
  const char *value = std::getenv("SPLASH_ANE_MIXER");
  return value && std::string_view(value) == "1";
}

const char *AneMixer::unsupported(std::span<const Layer> layers) {
  if (layers.empty()) return "no eligible Qwen MoE layers";
  for (const Layer &layer : layers) {
    if (!layer.input || layer.input->lora || layer.input->rotation || layer.input->planeInputs())
      return "the mixer has an input update, rotation or partial weights";
    const auto &segments = layer.input->blocks().segments;
    if (segments.size() != 3) return "the mixer needs three input segments";
    for (const QuantizedSegment &s : segments)
      if (s.isTrellis() || s.codes != QuantizedSegment::Codes::Whole)
        return "the mixer needs ordinary weight planes";
    const QuantizedSegment &gate = segments[layer.head ? 0 : 1];
    if (gate.layout != QuantizedSegment::Layout::Planes || gate.formatId >= GGUF_FMT_COUNT)
      return "the gate does not use quantized planes";
    const uint32_t width = gateWidth(layer);
    if (!width || width % 256 || !gate.inputSize || gate.inputSize % 256 ||
        width != gateWidth(layers.front()) || gate.inputSize != layers.front().input->inputSize)
      return "the gates need one shape in multiples of 256";
    if (segments[0].outputSize != 2 * width ||
        (layer.head && (width % layer.head || layer.head % GGUF_TILE_COLUMNS || layer.head % QUANT_TILE_ROWS)))
      return "the gate does not match the packed mixer layout";
  }
  return nullptr;
}

uint64_t AneMixer::plannedBytes(std::span<const Layer> layers) {
  if (const char *why = unsupported(layers)) throw std::invalid_argument(why);
  const uint32_t hidden = layers.front().input->inputSize, width = gateWidth(layers.front());
  const auto pages = [](uint64_t n) { return (n + 16383) & ~uint64_t{16383}; };
  return pages(kMaximumRows * sizeof(float)) + pages(sizeof(uint32_t)) + pages((layers.size() + 1) * kPermitStride) +
         ane::Surface::bytes(hidden, kMaximumRows, Element::Float16) +
         ane::Surface::bytes(width, kMaximumRows, Element::Float16) +
         layers.size() * ane::Surface::bytes(width, hidden, Element::Float16);
}

AneMixer::AneMixer(metal::MetalBackend &backend, std::span<const Layer> layers, std::function<bool()> interrupted)
    : backend_(backend), handoff_(std::make_shared<ane::Handoff>(backend, kBound)) {
  if (const char *why = unsupported(layers)) throw std::invalid_argument(why);
  hidden_ = layers.front().input->inputSize;
  width_ = gateWidth(layers.front());
  for (const auto &[input, head] : layers) {
    const auto &gate = input->blocks().segments[head ? 0 : 1];
    gates_.push_back({gate, head, input->outputSize, input->mixerPasses(backend, head)});
  }
  allocate(std::move(interrupted));
  restoreBytes_ = allocatedBytes_;
}

void AneMixer::allocate(std::function<bool()> interrupted) {
  const auto buffer = [&](uint64_t bytes, const char *name) {
    auto b = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, name);
    allocatedBytes_ += b.allocatedBytes();
    return b;
  };
  const auto surface = [&](uint32_t rows, uint32_t columns) {
    auto s = ane::Surface::create(backend_, rows, columns, Element::Float16);
    allocatedBytes_ += s.buffer.allocatedBytes();
    return s;
  };
  memory_.scales = buffer(kMaximumRows * sizeof(float), "mixer row scales");
  memory_.status = buffer(sizeof(uint32_t), "mixer nonfinite output");
  memory_.permits = buffer((gates_.size() + 1) * kPermitStride, "mixer host completions");
  memory_.input = surface(hidden_, kMaximumRows);
  memory_.output = surface(width_, kMaximumRows);

  // Only gate weights need an FP16 copy. Keep the original views to rebuild them after idle release.
  metal::CommandGraph graph;
  for (const Gate &gate : gates_) {
    const auto &s = gate.weights;
    const uint32_t block = gate.head ? gate.head : width_;
    const auto &w = memory_.weights.emplace_back(surface(width_, hidden_));
    graph.add("ane_mixer_dequant", {s.plane0, s.plane1Slot(), s.meta, w.buffer},
              AneMixerDequantParams{hidden_ / 32, hidden_, w.strideBytes / 2, s.formatId, width_, gate.head,
                                    block, gate.head ? 2 * block : block},
              {width_ / ANE_FFN_WEIGHT_ROWS, hidden_ / 128, 1}, {ANE_FFN_WEIGHT_THREADS, 1, 1});
  }
  static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());

  if (program_) {
    program_->load({kReloadLimit, {}});
  } else {
    const auto mil = buildMixerProgram(hidden_, width_, memory_.input, memory_.weights.front(), memory_.output);
    program_ = std::make_shared<ane::Program>(mil, std::span<const uint8_t>{},
                                             ane::Program::Limits{std::chrono::seconds(210), std::move(interrupted)});
  }
  for (uint32_t rows = kMinimumRows; rows <= kMaximumRows; rows += kStep) {
    const uint32_t proc = program_->procedure(fnName(rows));
    auto &bindings = memory_.bindings.emplace_back();
    for (const auto &weight : memory_.weights) {
      std::vector<ane::Surface> inputs;
      for (const auto &name : program_->inputs(proc)) {
        if (name == "x") inputs.push_back(memory_.input);
        else if (name == "w") inputs.push_back(weight);
        else throw std::logic_error("unknown mixer program input");
      }
      bindings.push_back(program_->bind(proc, inputs, memory_.output));
    }
  }
}

bool AneMixer::begin(uint32_t rows) {
  if (rows < kMinimumRows || rows > kMaximumRows || retired() || !allocatedBytes_) return false;
  command_ = std::make_shared<Command>();
  std::memset(memory_.permits.contents(), 0, memory_.permits.sizeBytes());
  *static_cast<uint32_t *>(memory_.permits.contents()) = 1;
  *static_cast<uint32_t *>(memory_.status.contents()) = 0;
  return true;
}

std::function<void()> AneMixer::addInput(metal::CommandGraph &graph, uint32_t layer, const Linear &linear,
                                         const LinearBuffers &buffers, const LinearPlan &plan) {
  const Gate &gate = gates_.at(layer);
  const uint32_t rows = plan.workload().rows;
  const uint32_t fn = (rows - kMinimumRows + kStep - 1) / kStep;
  const uint32_t padded = kMinimumRows + fn * kStep;
  const auto permit = [&](uint32_t i) { return backend_.view(memory_.permits, i * kPermitStride, sizeof(uint32_t)); };
  // Streamed table look-ahead can run a few layers in smaller parts on the GPU.
  // Chain only the gates this command encoded, independent of the layer numbers.
  const uint32_t index = command_->encoded++;
  const auto ready = permit(index + 1);
  graph.add("ane_mixer_row_scale", {buffers.input, memory_.scales}, AneMixerRowScaleParams{hidden_, rows},
            {padded, 1, 1}, {256, 1, 1});
  graph.add("ane_mixer_pack", {buffers.input, memory_.scales, memory_.input.buffer, permit(index)},
            AneMixerPackParams{hidden_, rows, memory_.input.strideBytes / 2},
            {padded / ANE_FFN_TILE, hidden_ / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});

  // Start only after Metal has packed the input. One job at a time, while the GPU computes the other
  // columns. A failed job leaves this and later permits clear so no dispatch touches its surfaces.
  graph.hostBeside(
      [handoff = handoff_, program = program_, binding = memory_.bindings.at(fn).at(layer), ready,
       command = command_] {
        if (handoff->retired()) return;
        const uint64_t wait = handoff->next(), signal = handoff->next();
        handoff->queue(wait, signal, [&](const auto &event, uint64_t from, uint64_t to, auto report) {
          // A report may outlive a timeout and idle release. Retain just this evaluation's binding.
          program->enqueue(binding, event, from, to, [program, binding, report = std::move(report)](bool ok) {
            report(ok);
          });
        });
        handoff->event().signal(wait);
        if (const auto ran = handoff->finish()) {
          *static_cast<uint32_t *>(ready.contents()) = 1;
          ++command->evaluations;
          command->elapsed += ran->total;
        }
      },
      metal::HostStepGpu::Idle, {ready});
  for (const Projection &pass : gate.gpu) linear.add(graph, buffers, pass, plan);
  const uint32_t block = gate.head ? gate.head : width_;
  const AneMixerUnpackParams params{width_, rows, memory_.output.strideBytes / 2, gate.stride,
                                    gate.head ? gate.head : 2 * width_, block, gate.head ? 2 * block : block};
  return [this, &graph, packed = buffers.output, ready, params] {
    graph.joinHost();
    graph.add("ane_mixer_unpack", {memory_.output.buffer, memory_.scales, packed, memory_.status, ready}, params,
              {(params.rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE, width_ / ANE_FFN_TILE, 1},
              {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  };
}

void AneMixer::stop(std::string reason) {
  handoff_->retire(std::move(reason));
  logWarning("Neural Engine mixer stopped: ", handoff_->reason(), ". Prefill continues on the GPU.");
}

bool AneMixer::finish() {
  if (!command_) return true;
  auto command = std::exchange(command_, {});
  const bool incomplete = command->evaluations != command->encoded;
  if (retired() || incomplete || *static_cast<uint32_t *>(memory_.status.contents())) {
    stop(incomplete ? "incomplete gate evaluation" : "nonfinite mixer output");
    ++served_.reruns;
    return false;
  }
  if (!command->evaluations) return true;
  ++served_.commands;
  served_.evaluations += command->evaluations;
  served_.milliseconds += std::chrono::duration<double, std::milli>(command->elapsed).count();
  return true;
}

bool AneMixer::release() {
  if (!allocatedBytes_ || command_) return false;
  try {
    if (retired()) program_.reset();
    else program_->unload({kReloadLimit, {}});
  } catch (const std::exception &error) {
    stop(error.what());
    program_.reset();
  }
  memory_ = {};
  allocatedBytes_ = 0;
  return true;
}

void AneMixer::restore(const metal::AllocationAdmission &admit) noexcept {
  if (retired() || allocatedBytes_) return;
  try {
    const auto result = admit(restoreBytes_, [this] { allocate(); });
    if (!result) throw std::runtime_error(metal::allocationFailureName(result.failure));
    return;
  } catch (const std::exception &error) {
    stop(error.what());
  }
  memory_ = {};
  allocatedBytes_ = 0;
  program_.reset();
}

} // namespace splash::ops
