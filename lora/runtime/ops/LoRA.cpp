#include "ops/LoRA.hpp"
#include "ops/BufferExtent.hpp"
#include "metal/abi/Gguf.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

namespace splash::ops {
namespace {
uint32_t type(const std::string &name) {
  if (name == "F32") return 0;
  if (name == "BF16") return 1;
  if (name == "F16") return 2;
  throw std::invalid_argument("unsupported LoRA tensor dtype");
}
}

std::vector<float> rotateDoraA(std::span<const uint8_t> a,
                                uint32_t aType, uint32_t rank, uint32_t width,
                                std::span<const int8_t> signs, uint32_t aBlocks) {
  const uint32_t elementBytes = aType == 0 ? 4 : 2;
  if (aType > 2 || !rank || !width || width % GGUF_ROTATION_BLOCK || signs.size() != width ||
      !aBlocks || rank % aBlocks || width % aBlocks ||
      a.size() != uint64_t{rank} * (width / aBlocks) * elementBytes)
    throw std::invalid_argument("invalid rotated DoRA A factor or signs");
  const auto value = [&](uint64_t index) {
    if (aType == 0) {
      float result;
      std::memcpy(&result, a.data() + index * 4, 4);
      return result;
    }
    uint16_t bits;
    std::memcpy(&bits, a.data() + index * 2, 2);
    if (aType == 1) return std::bit_cast<float>(uint32_t{bits} << 16);
    __fp16 half;
    std::memcpy(&half, &bits, 2);
    return static_cast<float>(half);
  };
  std::vector<float> rotated(uint64_t{rank} * width);
  const uint32_t blockWidth = width / aBlocks;
  const uint32_t blockRank = rank / aBlocks;
  for (uint32_t row = 0; row < rank; ++row) {
    for (uint32_t block = 0; block < width; block += GGUF_ROTATION_BLOCK) {
      float *values = rotated.data() + uint64_t{row} * width + block;
      for (uint32_t column = 0; column < GGUF_ROTATION_BLOCK; ++column) {
        const uint32_t input = block + column;
        const uint32_t first = (row / blockRank) * blockWidth;
        values[column] = input >= first && input < first + blockWidth
            ? value(uint64_t{row} * blockWidth + input - first) * signs[input] : 0.0F;
      }
      for (uint32_t stride = 1; stride < GGUF_ROTATION_BLOCK; stride *= 2)
        for (uint32_t start = 0; start < GGUF_ROTATION_BLOCK; start += stride * 2)
          for (uint32_t column = 0; column < stride; ++column) {
            const float x = values[start + column], y = values[start + column + stride];
            values[start + column] = x + y;
            values[start + column + stride] = x - y;
          }
      for (uint32_t column = 0; column < GGUF_ROTATION_BLOCK; ++column)
        values[column] *= 1.0F / std::sqrt(float(GGUF_ROTATION_BLOCK));
    }
  }
  return rotated;
}

namespace {
bool validBlocks(const LoRAMatrices &weights) {
  return weights.blockDiagonalA && weights.blockDiagonalB &&
         weights.rank % weights.blockDiagonalA == 0 &&
         weights.input % weights.blockDiagonalA == 0 &&
         weights.rank % weights.blockDiagonalB == 0 &&
         weights.output % weights.blockDiagonalB == 0 &&
         (!weights.qaloraGroupSize ||
          (weights.input % weights.qaloraGroupSize == 0 &&
           weights.blockDiagonalA == 1 && weights.blockDiagonalB == 1));
}
bool fusedRoute(const LoRAMatrices &weights, uint32_t rows) {
  return weights.rank && weights.rank <= 32 && weights.input <= 8192 &&
         weights.output <= 8192 &&
         (rows >= 16 || (weights.input <= 512 && weights.output <= 512));
}
}

void addFullHead(metal::CommandGraph &graph, metal::MetalBuffer input,
                 metal::MetalBuffer weight, metal::MetalBuffer output,
                 uint32_t rows, uint32_t vocabulary, uint32_t hidden, uint32_t dtype,
                 uint32_t outputStride) {
  if (!outputStride) outputStride = vocabulary;
  if (!rows || !vocabulary || !hidden || dtype > 2 || outputStride < vocabulary)
    throw std::invalid_argument("invalid full output-head dimensions or dtype");
  requireBytes(input, uint64_t{rows} * hidden * sizeof(uint16_t), "full output-head input");
  requireBytes(weight, uint64_t{vocabulary} * hidden * (dtype == 0 ? 4 : 2),
               "full output-head weight");
  requireBytes(output, uint64_t{rows} * outputStride * sizeof(float), "full output-head output");
  const LoRAFullEmbeddingParams params{rows, vocabulary, hidden, dtype, outputStride};
  graph.add("lora_head_full", {std::move(input), std::move(weight), std::move(output)},
            params, {(vocabulary + 7) / 8, rows, 1}, {256, 1, 1});
}

void fillHeadTail(metal::CommandGraph &graph, metal::MetalBuffer output,
                  uint32_t rows, uint32_t vocabulary, uint32_t firstUnwritten) {
  if (!rows || !vocabulary || firstUnwritten > vocabulary)
    throw std::invalid_argument("invalid output-head tail dimensions");
  if (firstUnwritten == vocabulary) return;
  requireBytes(output, uint64_t{rows} * vocabulary * sizeof(float), "output-head tail");
  const LoRAHeadTailParams params{rows, vocabulary, firstUnwritten};
  graph.add("lora_head_tail", {std::move(output)}, params,
            {(uint64_t{rows} * (vocabulary - firstUnwritten) + 255) / 256, 1, 1});
}

void addSparseHead(metal::CommandGraph &graph, metal::MetalBuffer input,
                   metal::MetalBuffer selectedRows, metal::MetalBuffer tokenToRow,
                   metal::MetalBuffer output, uint32_t rowBegin, uint32_t rowEnd,
                   uint32_t count, uint32_t vocabulary, uint32_t hidden, uint32_t dtype) {
  if (rowEnd <= rowBegin || !count || !vocabulary || !hidden || dtype > 2)
    throw std::invalid_argument("invalid trainable output-head rows or dtype");
  requireBytes(input, uint64_t{rowEnd} * hidden * sizeof(uint16_t), "trainable output-head input");
  requireBytes(selectedRows, uint64_t{count} * hidden * (dtype == 0 ? 4 : 2),
               "trainable output-head values");
  requireBytes(tokenToRow, uint64_t{count} * sizeof(uint32_t) * 2, "trainable output-head map");
  requireBytes(output, uint64_t{rowEnd} * vocabulary * sizeof(float), "trainable output-head output");
  const LoRASparseHeadParams params{rowEnd - rowBegin, rowBegin, count, hidden, vocabulary, dtype};
  graph.add("lora_head_sparse",
            {std::move(input), std::move(selectedRows), std::move(tokenToRow), std::move(output)},
            params, {count, params.rows, 1}, {32, 1, 1});
}

LoRAMatrices uploadLoRA(metal::MetalBackend &backend, const model::PeftPair &pair) {
  if (pair.magnitude)
    throw std::invalid_argument("DoRA upload needs installed base-weight norm preparation");
  LoRAMatrices result;
  if (pair.rank) {
    result.a = backend.allocateBuffer(model::adapterFactorBytes(*pair.a), metal::BufferStorage::Shared, "LoRA A");
    result.b = backend.allocateBuffer(model::adapterFactorBytes(*pair.b), metal::BufferStorage::Shared, "LoRA B");
    if (!result.a.contents() || !result.b.contents()) throw std::runtime_error("LoRA upload needs shared buffers");
    model::readAdapterFactor(*pair.a, pair.transposeA,
                             {static_cast<uint8_t *>(result.a.contents()), static_cast<size_t>(model::adapterFactorBytes(*pair.a))});
    model::readAdapterFactor(*pair.b, pair.transposeB,
                             {static_cast<uint8_t *>(result.b.contents()), static_cast<size_t>(model::adapterFactorBytes(*pair.b))});
  } else if (!pair.baseBias || pair.a || pair.b || pair.loraBias) {
    throw std::invalid_argument("bias-only adapter needs one saved base bias");
  }
  result.input = pair.input;
  result.output = pair.output;
  result.rank = pair.rank;
  result.aType = pair.a ? type(std::string(model::adapterFactorType(*pair.a))) : 0;
  result.bType = pair.b ? type(std::string(model::adapterFactorType(*pair.b))) : 0;
  result.scale = pair.scale;
  result.blockDiagonalA = pair.blockDiagonalA;
  result.blockDiagonalB = pair.blockDiagonalB;
  result.qaloraGroupSize = pair.qaloraGroupSize;
  if (pair.loraBias) {
    result.bias = backend.allocateBuffer(model::adapterFactorBytes(*pair.loraBias),
                                         metal::BufferStorage::Shared, "LoRA B bias");
    if (!result.bias.contents()) throw std::runtime_error("LoRA bias upload needs shared memory");
    model::readAdapterFactor(*pair.loraBias, false,
                             {static_cast<uint8_t *>(result.bias.contents()),
                              static_cast<size_t>(model::adapterFactorBytes(*pair.loraBias))});
    result.biasType = type(std::string(model::adapterFactorType(*pair.loraBias)));
  }
  if (pair.baseBias) {
    result.baseBias = backend.allocateBuffer(model::adapterFactorBytes(*pair.baseBias),
                                             metal::BufferStorage::Shared, "trained base bias");
    if (!result.baseBias.contents()) throw std::runtime_error("base bias upload needs shared memory");
    model::readAdapterFactor(*pair.baseBias, false,
                             {static_cast<uint8_t *>(result.baseBias.contents()),
                              static_cast<size_t>(model::adapterFactorBytes(*pair.baseBias))});
    result.baseBiasType = type(std::string(model::adapterFactorType(*pair.baseBias)));
  }
  return result;
}

ArrowMatrices prepareArrow(metal::MetalBackend &backend,
                           std::span<const LoRAMatrices> tasks,
                           std::span<const LoRAMatrices> general,
                           uint32_t topK, float temperature, std::optional<int64_t> seed) {
  if (tasks.empty() || tasks.size() > LORA_ARROW_MAX_TASKS ||
      !topK || topK > tasks.size() || !std::isfinite(temperature) || temperature <= 0)
    throw std::invalid_argument("invalid Arrow task count or routing config");
  const uint32_t input = tasks.front().input, output = tasks.front().output, rank = tasks.front().rank;
  if (!input || !output || !rank)
    throw std::invalid_argument("Arrow task has no dense low-rank factors");
  const auto check = [&](const LoRAMatrices &factor) {
    if (factor.input != input || factor.output != output || factor.rank != rank ||
        factor.aType > 2 || factor.bType > 2 || !factor.a || !factor.b ||
        factor.blockDiagonalA != 1 || factor.blockDiagonalB != 1 ||
        factor.qaloraGroupSize || factor.bias || factor.baseBias || factor.doraFactor)
      throw std::invalid_argument("Arrow tasks need identical ordinary Linear LoRA factors");
    requireBytes(factor.a, uint64_t{rank} * input * (factor.aType == 0 ? 4 : 2), "Arrow source A");
    requireBytes(factor.b, uint64_t{output} * rank * (factor.bType == 0 ? 4 : 2), "Arrow source B");
    if (!factor.a.contents() || !factor.b.contents())
      throw std::invalid_argument("Arrow source factors need CPU-readable buffers");
  };
  for (const auto &task : tasks) check(task);
  for (const auto &source : general) check(source);
  auto materialize = [](const metal::MetalBuffer &buffer, uint32_t dtype, uint64_t count) {
    std::vector<float> result(count);
    const auto *bytes = static_cast<const uint8_t *>(buffer.contents());
    for (uint64_t i = 0; i < count; ++i) {
      if (dtype == 0) std::memcpy(&result[i], bytes + i * 4, 4);
      else {
        uint16_t bits;
        std::memcpy(&bits, bytes + i * 2, 2);
        if (dtype == 1) result[i] = std::bit_cast<float>(uint32_t{bits} << 16);
        else {
          __fp16 half;
          std::memcpy(&half, &bits, 2);
          result[i] = static_cast<float>(half);
        }
      }
      if (!std::isfinite(result[i])) throw std::invalid_argument("Arrow factor has non-finite values");
    }
    return result;
  };
  const uint64_t aCount = uint64_t{rank} * input, bCount = uint64_t{output} * rank;
  std::vector<float> meanA(aCount, 0), meanB(bCount, 0);
  for (const auto &source : general) {
    const auto a = materialize(source.a, source.aType, aCount);
    const auto b = materialize(source.b, source.bType, bCount);
    for (size_t i = 0; i < a.size(); ++i) meanA[i] += a[i] / general.size();
    for (size_t i = 0; i < b.size(); ++i) meanB[i] += b[i] / general.size();
  }
  ArrowMatrices result;
  result.input = input;
  result.output = output;
  result.rank = rank;
  result.tasks = static_cast<uint32_t>(tasks.size());
  result.topK = topK;
  result.temperature = temperature;
  result.a = backend.allocateBuffer(tasks.size() * aCount * sizeof(float), metal::BufferStorage::Shared, "Arrow A");
  result.b = backend.allocateBuffer(tasks.size() * bCount * sizeof(float), metal::BufferStorage::Shared, "Arrow B");
  result.prototypes = backend.allocateBuffer(tasks.size() * input * sizeof(float),
                                              metal::BufferStorage::Shared, "Arrow prototypes");
  if (!result.a.contents() || !result.b.contents() || !result.prototypes.contents())
    throw std::runtime_error("Arrow factor upload needs shared memory");
  auto *allA = static_cast<float *>(result.a.contents());
  auto *allB = static_cast<float *>(result.b.contents());
  auto *allPrototypes = static_cast<float *>(result.prototypes.contents());
  for (size_t task = 0; task < tasks.size(); ++task) {
    auto a = materialize(tasks[task].a, tasks[task].aType, aCount);
    auto b = materialize(tasks[task].b, tasks[task].bType, bCount);
    for (size_t i = 0; i < a.size(); ++i) a[i] -= meanA[i];
    for (size_t i = 0; i < b.size(); ++i) b[i] -= meanB[i];
    std::copy(a.begin(), a.end(), allA + task * aCount);
    std::copy(b.begin(), b.end(), allB + task * bCount);
    result.scales[task] = tasks[task].scale;
    std::vector<double> gram(uint64_t{rank} * rank, 0);
    for (uint32_t row = 0; row < rank; ++row)
      for (uint32_t column = 0; column < rank; ++column)
        for (uint32_t o = 0; o < output; ++o)
          gram[uint64_t{row} * rank + column] +=
              double(b[uint64_t{o} * rank + row]) * b[uint64_t{o} * rank + column];
    std::vector<double> direction(input), next(input), low(rank), rotated(rank);
    if (seed) {
      std::mt19937_64 generator(static_cast<uint64_t>(*seed));
      std::normal_distribution<double> normal;
      for (uint32_t k = 0; k < input; ++k) direction[k] = normal(generator);
    } else {
      for (uint32_t k = 0; k < input; ++k)
        direction[k] = std::sin(double(k + 1) * 0.6180339887498949);
    }
    for (uint32_t iteration = 0; iteration < 64; ++iteration) {
      for (uint32_t r = 0; r < rank; ++r) {
        double value = 0;
        for (uint32_t k = 0; k < input; ++k) value += double(a[uint64_t{r} * input + k]) * direction[k];
        low[r] = value;
      }
      for (uint32_t r = 0; r < rank; ++r) {
        double value = 0;
        for (uint32_t s = 0; s < rank; ++s) value += gram[uint64_t{r} * rank + s] * low[s];
        rotated[r] = value;
      }
      double squared = 0;
      for (uint32_t k = 0; k < input; ++k) {
        double value = 0;
        for (uint32_t r = 0; r < rank; ++r) value += double(a[uint64_t{r} * input + k]) * rotated[r];
        next[k] = value;
        squared += value * value;
      }
      if (squared <= 1e-30) {
        std::fill(direction.begin(), direction.end(), 0);
        break;
      }
      const double norm = std::sqrt(squared);
      for (uint32_t k = 0; k < input; ++k) direction[k] = next[k] / norm;
    }
    for (uint32_t k = 0; k < input; ++k)
      allPrototypes[task * input + k] = static_cast<float>(direction[k]);
  }
  return result;
}

static void addArrowImpl(metal::CommandGraph &graph, metal::MetalBuffer input,
                         const ArrowMatrices &weights, metal::MetalBuffer output,
                         metal::MetalBuffer scratch, uint32_t rows,
                         uint32_t inputStride, uint32_t outputStride,
                         uint32_t outputOffset, uint32_t rowOffset, bool floatOutput,
                         LoRAInputLayout layout) {
  if (!rows || !weights.input || !weights.output || !weights.rank ||
      !weights.tasks || weights.tasks > LORA_ARROW_MAX_TASKS ||
      !weights.topK || weights.topK > weights.tasks ||
      !std::isfinite(weights.temperature) || weights.temperature <= 0 ||
      inputStride < weights.input || outputStride < weights.output ||
      outputOffset > outputStride - weights.output)
    throw std::invalid_argument("invalid Arrow routing dimensions");
  if (layout.gdnHeadDimension &&
      (!layout.gdnKeyHeads || !layout.gdnValueHeads ||
       layout.gdnValueHeads % layout.gdnKeyHeads ||
       uint64_t{layout.gdnHeadDimension} * layout.gdnValueHeads != weights.input))
    throw std::invalid_argument("invalid Arrow GDN input layout");
  for (uint32_t task = 0; task < weights.tasks; ++task)
    if (!std::isfinite(weights.scales[task]))
      throw std::invalid_argument("invalid Arrow task scale");
  requireBytes(input, (uint64_t{rowOffset} + rows) * inputStride * sizeof(uint16_t), "Arrow input");
  requireBytes(output, (uint64_t{rowOffset} + rows) * outputStride * (floatOutput ? 4 : 2), "Arrow output");
  requireBytes(weights.a, uint64_t{weights.tasks} * weights.rank * weights.input * sizeof(float), "Arrow A");
  requireBytes(weights.b, uint64_t{weights.tasks} * weights.output * weights.rank * sizeof(float), "Arrow B");
  requireBytes(weights.prototypes, uint64_t{weights.tasks} * weights.input * sizeof(float), "Arrow prototypes");
  requireBytes(scratch, uint64_t{rows} * weights.tasks * (weights.rank + 1) * sizeof(float), "Arrow scratch");
  LoRAArrowParams p{};
  p.rows = rows;
  p.inputSize = weights.input;
  p.outputSize = weights.output;
  p.rank = weights.rank;
  p.inputStride = inputStride;
  p.outputStride = outputStride;
  p.outputOffset = outputOffset;
  p.taskCount = weights.tasks;
  p.topK = weights.topK;
  p.rowOffset = rowOffset;
  p.gdnHeadDimension = layout.gdnHeadDimension;
  p.gdnKeyHeads = layout.gdnKeyHeads;
  p.gdnValueHeads = layout.gdnValueHeads;
  p.temperature = weights.temperature;
  std::copy(weights.scales.begin(), weights.scales.end(), p.scale);
  constexpr uint32_t threads = 256;
  const uint64_t down = uint64_t{rows} * weights.tasks * (weights.rank + 1);
  const uint64_t up = uint64_t{rows} * weights.output;
  graph.add("lora_arrow_down", {input, weights.a, weights.prototypes, scratch}, p,
            {(down + threads - 1) / threads, 1, 1});
  graph.add(floatOutput ? "lora_arrow_up_f32" : "lora_arrow_up", {scratch, weights.b, output}, p,
            {(up + threads - 1) / threads, 1, 1});
}

void addArrow(metal::CommandGraph &graph, metal::MetalBuffer input,
              const ArrowMatrices &weights, metal::MetalBuffer output,
              metal::MetalBuffer scratch, uint32_t rows,
              uint32_t inputStride, uint32_t outputStride,
              uint32_t outputOffset, uint32_t rowOffset, LoRAInputLayout layout) {
  addArrowImpl(graph, input, weights, output, scratch, rows,
               inputStride, outputStride, outputOffset, rowOffset, false, layout);
}

void addLoRA(metal::CommandGraph &graph, metal::MetalBuffer input,
             const LoRAMatrices &weights, metal::MetalBuffer output,
             metal::MetalBuffer scratch, uint32_t rows,
             uint32_t inputStride, uint32_t outputStride, uint32_t outputOffset,
             LoRAInputLayout layout) {
  if (weights.arrow) {
    addArrow(graph, input, *weights.arrow, output, scratch, rows,
             inputStride, outputStride, outputOffset, 0, layout);
    return;
  }
  const bool fused = fusedRoute(weights, rows);
  if (!rows || (!weights.rank && !weights.baseBias) || !weights.input || !weights.output || !validBlocks(weights) ||
      inputStride < weights.input || outputStride < weights.output ||
      outputOffset > outputStride - weights.output ||
      input.sizeBytes() < uint64_t{rows} * inputStride * 2 ||
      output.sizeBytes() < uint64_t{rows} * outputStride * 2 ||
      (weights.rank && !fused &&
       scratch.sizeBytes() < uint64_t{rows} * weights.rank * sizeof(float)))
    throw std::invalid_argument("invalid LoRA projection buffers or dimensions");
  if (layout.gdnHeadDimension &&
      (!layout.gdnKeyHeads || !layout.gdnValueHeads ||
       layout.gdnValueHeads % layout.gdnKeyHeads ||
       uint64_t{layout.gdnHeadDimension} * layout.gdnValueHeads != weights.input))
    throw std::invalid_argument("invalid GDN LoRA input head layout");
  const LoRAParams p{rows, weights.input, weights.output, weights.rank,
                     inputStride, outputStride, outputOffset,
                     weights.aType, weights.bType, weights.scale,
                     layout.gdnHeadDimension, layout.gdnKeyHeads, layout.gdnValueHeads, 0,
                     weights.blockDiagonalA, weights.blockDiagonalB,
                     weights.biasType, uint32_t{static_cast<bool>(weights.bias)},
                     weights.baseBiasType, uint32_t{static_cast<bool>(weights.baseBias)},
                     uint32_t{static_cast<bool>(weights.doraFactor)}, weights.qaloraGroupSize};
  if (!weights.rank) {
    if (weights.bias || weights.doraFactor) throw std::invalid_argument("invalid bias-only projection");
    graph.add("lora_up", {weights.baseBias, weights.baseBias, std::move(output),
                           weights.baseBias, weights.baseBias, weights.baseBias},
              p, {(rows * weights.output + 255) / 256, 1, 1});
    return;
  }
  // A row is one threadgroup. Keep sparse decode rows on the staged route,
  // which spreads a large output over more groups; prefill/verify has enough
  // rows to keep the fused route occupied.
  if (fused) {
    graph.add("lora_fused", {std::move(input), weights.a, weights.b, std::move(output),
                              weights.bias ? weights.bias : weights.b,
                              weights.baseBias ? weights.baseBias : weights.b,
                              weights.doraFactor ? weights.doraFactor : weights.b},
              p, {rows, 1, 1}, {256, 1, 1});
    return;
  }
  constexpr uint32_t threads = 256;
  graph.add("lora_down", {std::move(input), weights.a, scratch}, p,
            {(rows * weights.rank + threads - 1) / threads, 1, 1});
  graph.add("lora_up", {std::move(scratch), weights.b, std::move(output),
                         weights.bias ? weights.bias : weights.b,
                         weights.baseBias ? weights.baseBias : weights.b,
                         weights.doraFactor ? weights.doraFactor : weights.b}, p,
            {(rows * weights.output + threads - 1) / threads, 1, 1});
}

void addLoRAFloatOutput(metal::CommandGraph &graph, metal::MetalBuffer input,
                        const LoRAMatrices &weights, metal::MetalBuffer output,
                        metal::MetalBuffer scratch, uint32_t rowBegin, uint32_t rowEnd,
                        uint32_t inputStride, uint32_t outputStride, LoRAInputLayout layout) {
  if (weights.arrow) {
    if (rowEnd <= rowBegin) throw std::invalid_argument("empty Arrow output range");
    addArrowImpl(graph, input, *weights.arrow, output, scratch, rowEnd - rowBegin,
                 inputStride, outputStride, 0, rowBegin, true, layout);
    return;
  }
  const uint32_t rows = rowEnd - rowBegin;
  const bool fused = fusedRoute(weights, rows);
  if (rowEnd <= rowBegin || (!weights.rank && !weights.baseBias) ||
      !weights.input || !weights.output || !validBlocks(weights) ||
      inputStride < weights.input || outputStride < weights.output ||
      input.sizeBytes() < uint64_t{rowEnd} * inputStride * 2 ||
      output.sizeBytes() < uint64_t{rowEnd} * outputStride * sizeof(float) ||
      (weights.rank && !fused &&
       scratch.sizeBytes() < uint64_t{rows} * weights.rank * sizeof(float)))
    throw std::invalid_argument("invalid LoRA float-output buffers or dimensions");
  if (layout.gdnHeadDimension && (!layout.gdnKeyHeads || !layout.gdnValueHeads ||
      layout.gdnValueHeads % layout.gdnKeyHeads || uint64_t{layout.gdnHeadDimension} * layout.gdnValueHeads != weights.input))
    throw std::invalid_argument("invalid GDN LoRA input head layout");
  const LoRAParams p{rows, weights.input, weights.output, weights.rank,
                     inputStride, outputStride, 0, weights.aType, weights.bType,
                     weights.scale, layout.gdnHeadDimension, layout.gdnKeyHeads, layout.gdnValueHeads, rowBegin,
                     weights.blockDiagonalA, weights.blockDiagonalB,
                     weights.biasType, uint32_t{static_cast<bool>(weights.bias)},
                     weights.baseBiasType, uint32_t{static_cast<bool>(weights.baseBias)},
                     uint32_t{static_cast<bool>(weights.doraFactor)}, weights.qaloraGroupSize};
  if (!weights.rank) {
    if (weights.bias || weights.doraFactor) throw std::invalid_argument("invalid bias-only output head");
    graph.add("lora_up_f32", {weights.baseBias, weights.baseBias, std::move(output),
                               weights.baseBias, weights.baseBias, weights.baseBias},
              p, {(rows * weights.output + 255) / 256, 1, 1});
    return;
  }
  if (fused) {
    graph.add("lora_fused_f32", {std::move(input), weights.a, weights.b, std::move(output),
                                  weights.bias ? weights.bias : weights.b,
                                  weights.baseBias ? weights.baseBias : weights.b,
                                  weights.doraFactor ? weights.doraFactor : weights.b},
              p, {rows, 1, 1}, {256, 1, 1});
    return;
  }
  constexpr uint32_t threads = 256;
  graph.add("lora_down", {std::move(input), weights.a, scratch}, p,
            {(rows * weights.rank + threads - 1) / threads, 1, 1});
  graph.add("lora_up_f32", {std::move(scratch), weights.b, std::move(output),
                             weights.bias ? weights.bias : weights.b,
                             weights.baseBias ? weights.baseBias : weights.b,
                             weights.doraFactor ? weights.doraFactor : weights.b}, p,
            {(rows * weights.output + threads - 1) / threads, 1, 1});
}

void addLoRASwiGlu(metal::CommandGraph &graph, metal::MetalBuffer gate,
                   metal::MetalBuffer up, uint32_t elements) {
  if (!elements || gate.sizeBytes() < uint64_t{elements} * 2 ||
      up.sizeBytes() < uint64_t{elements} * 2)
    throw std::invalid_argument("invalid LoRA SwiGLU buffers");
  constexpr uint32_t threads = 256;
  graph.add("lora_swiglu", {std::move(gate), std::move(up)}, elements,
            {(elements + threads - 1) / threads, 1, 1});
}

void addLoRAResidual(metal::CommandGraph &graph, metal::MetalBuffer output,
                     metal::MetalBuffer residual, uint32_t elements) {
  if (!elements || output.sizeBytes() < uint64_t{elements} * 2 ||
      residual.sizeBytes() < uint64_t{elements} * 2)
    throw std::invalid_argument("invalid saved-projection residual buffers");
  constexpr uint32_t threads = 256;
  graph.add("lora_residual", {std::move(output), std::move(residual)}, elements,
            {(elements + threads - 1) / threads, 1, 1});
}

void addLoRAResidual(metal::CommandGraph &graph, metal::MetalBuffer accumulator,
                     metal::MetalBuffer residual, metal::MetalBuffer output, uint32_t elements) {
  if (!elements || accumulator.sizeBytes() < uint64_t{elements} * sizeof(float) ||
      residual.sizeBytes() < uint64_t{elements} * sizeof(uint16_t) ||
      output.sizeBytes() < uint64_t{elements} * sizeof(uint16_t))
    throw std::invalid_argument("invalid FP32 LoRA residual buffers");
  constexpr uint32_t threads = 256;
  graph.add("lora_residual_f32", {std::move(accumulator), std::move(residual), std::move(output)}, elements,
            {(elements + threads - 1) / threads, 1, 1});
}

} // namespace splash::ops
