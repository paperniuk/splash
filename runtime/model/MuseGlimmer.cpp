#include "model/MuseGlimmer.hpp"

#include "metal/abi/QuantFormat.h"
#include "model/GgufImage.hpp"
#include "model/GgufTarget.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsImage.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneSwiGluFfn.hpp"
#include "ops/Embedding.hpp"
#include "ops/Normalization.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

std::vector<uint8_t> constantFloat32Bytes(uint32_t count, float value) {
  std::vector<uint8_t> bytes(uint64_t{count} * sizeof(float));
  for (uint32_t i = 0; i < count; ++i)
    std::memcpy(bytes.data() + uint64_t{i} * sizeof(float), &value, sizeof(float));
  return bytes;
}

// ---------------- GGUF target planner ----------------

void requireGgufMetadata(const GgufFile &file, const MuseGlimmerLayout &layout) {
  gguf::MetadataCheck check(file, MuseGlimmerLayout::ggufArchitecture);
  check.expect("block_count", layout.layers);
  check.expect("embedding_length", layout.hiddenSize);
  check.expect("feed_forward_length", layout.intermediateSize);
  check.expect("attention.head_count", layout.attentionQueryHeads);
  check.expect("attention.head_count_kv", layout.attentionKvHeads);
  check.expect("attention.key_length", layout.attentionHeadDimension);
  check.expect("attention.value_length", layout.attentionHeadDimension);
  check.expect("attention.sliding_window", layout.slidingWindow);
  check.expectIfPresent("rope.dimension_count", 2ull * layout.rotaryPairs);
  check.expectFloat("rope.freq_base", layout.rotaryTheta);
  check.expectFloat("attention.layer_norm_rms_epsilon", layout.rmsNormEps);
  check.expectFloat("final_logit_softcapping", layout.logitSoftcap);
  check.expectFloat("logit_scale", layout.logitScale);
  check.expectArray("attention.sliding_window_pattern", [&](std::span<const double> values) {
    if (values.size() != layout.layers) return false;
    for (uint32_t i = 0; i < layout.layers; ++i) {
      const bool expected = (layout.slidingLayers >> i & 1) != 0;
      if ((values[i] != 0.0) != expected) return false;
    }
    return true;
  });
  check.finish();
}

gguf::TensorRows ggufQuantizedRows(const GgufFile &file, const std::string &name, uint64_t rows, uint64_t columns,
                                   const gguf::PlanOptions &options) {
  const GgufTensor &tensor = file.require(name);
  if (tensor.rows() != rows || tensor.columns() != columns)
    throw GgufError("unexpected shape for " + name);
  if (tensor.type == ggml::kBF16 || tensor.type == ggml::kF16) {
    return gguf::float16Planes({name, tensor.type, tensor.offset, rows, columns * 2, {}, &file.source(tensor.file)},
                               columns, false, options);
  }
  const uint32_t formatId = gguf_format_of(tensor.type);
  if (formatId >= GGUF_FMT_COUNT)
    throw GgufError("unsupported GGUF tensor type for " + name);
  const QuantFormat &format = kQuantFormats[formatId];
  return {name, tensor.type, tensor.offset, rows, ggufRowBytes(format, columns), {}, &file.source(tensor.file)};
}

void ggufNormSection(const GgufFile &file, gguf::ImageBuilder &b, const std::string &name, uint64_t elements) {
  const GgufTensor &tensor = file.require(name);
  if (tensor.dims.size() != 1 || tensor.dims[0] != elements)
    throw GgufError("unexpected norm shape for " + name);
  if (tensor.type == ggml::kF32) {
    b.copy({name, ggml::kF32, tensor.offset, 1, elements * 4, {}, &file.source(tensor.file)});
  } else if (tensor.type == ggml::kBF16 || tensor.type == ggml::kF16) {
    b.copy({name, tensor.type, tensor.offset, 1, elements * 2, {}, &file.source(tensor.file)},
           gguf::Conversion::WidenToFloat32);
  } else {
    throw GgufError("unsupported GGUF norm type for " + name);
  }
}

void ggufProjectionSection(const GgufFile &file, gguf::ImageBuilder &b, const std::string &name, uint64_t rows,
                           uint64_t columns, const gguf::PlanOptions &options) {
  gguf::TensorRows src = ggufQuantizedRows(file, name, rows, columns, options);
  gguf::Repack repack = b.planes(gguf_format_of(src.type), rows, columns, name);
  repack.sources.push_back(std::move(src));
  b.repack(std::move(repack));
}

void ggufInterleavedQGate(const GgufFile &file, gguf::ImageBuilder &b, const std::string &qName,
                          const std::string &gateName, const MuseGlimmerLayout &layout,
                          const gguf::PlanOptions &options) {
  const gguf::TensorRows qAll = ggufQuantizedRows(file, qName, layout.attentionWidth, layout.hiddenSize, options);
  const gguf::TensorRows gAll = ggufQuantizedRows(file, gateName, layout.attentionWidth, layout.hiddenSize, options);
  const uint32_t fmt = gguf_format_of(qAll.type);
  if (gguf_format_of(gAll.type) != fmt)
    throw GgufError("attn_q and attn_gate must share a quantization format: " + qName);
  gguf::Repack repack = b.planes(fmt, 2ull * layout.attentionWidth, layout.hiddenSize, qName);
  repack.sources.reserve(2ull * layout.attentionQueryHeads);
  const uint64_t d = layout.attentionHeadDimension;
  for (uint32_t head = 0; head < layout.attentionQueryHeads; ++head) {
    gguf::TensorRows qHead = qAll;
    qHead.first = uint64_t{head} * d;
    qHead.rows = d;
    gguf::TensorRows gHead = gAll;
    gHead.first = uint64_t{head} * d;
    gHead.rows = d;
    repack.sources.push_back(std::move(qHead));
    repack.sources.push_back(std::move(gHead));
  }
  b.repack(std::move(repack));
}

std::vector<gguf::Image> planMuseGlimmerGguf(const GgufFile &file, const MuseGlimmerLayout &layout,
                                             const gguf::PlanOptions &options) {
  requireGgufMetadata(file, layout);
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t kvRows = uint64_t{layout.attentionKvHeads} * layout.attentionHeadDimension;
  std::vector<gguf::Image> images;
  images.reserve(layout.layers + 2);
  for (uint32_t index = 0; index < layout.layers; ++index) {
    gguf::ImageBuilder b("layer-" + std::to_string(index) + ".bin", index, 1u);
    const std::string p = "blk." + std::to_string(index) + ".";
    ggufNormSection(file, b, p + "attn_norm.weight", hidden);
    ggufInterleavedQGate(file, b, p + "attn_q.weight", p + "attn_gate.weight", layout, options);
    ggufProjectionSection(file, b, p + "attn_k.weight", kvRows, hidden, options);
    ggufProjectionSection(file, b, p + "attn_v.weight", kvRows, hidden, options);
    ggufNormSection(file, b, p + "attn_q_norm.weight", layout.attentionHeadDimension);
    ggufNormSection(file, b, p + "attn_k_norm.weight", layout.attentionHeadDimension);
    ggufProjectionSection(file, b, p + "attn_output.weight", hidden, layout.attentionWidth, options);
    ggufNormSection(file, b, p + "post_attention_norm.weight", hidden);
    ggufNormSection(file, b, p + "ffn_norm.weight", hidden);
    ggufProjectionSection(file, b, p + "ffn_gate.weight", layout.intermediateSize, hidden, options);
    ggufProjectionSection(file, b, p + "ffn_up.weight", layout.intermediateSize, hidden, options);
    ggufProjectionSection(file, b, p + "ffn_down.weight", hidden, layout.intermediateSize, options);
    ggufNormSection(file, b, p + "post_ffw_norm.weight", hidden);
    images.push_back(b.finish());
  }
  {
    gguf::ImageBuilder b("head.bin", layout.layers, 2u);
    ggufNormSection(file, b, "output_norm.weight", hidden);
    ggufProjectionSection(file, b, "output.weight", layout.vocabularySize, hidden, options);
    images.push_back(b.finish());
  }
  {
    gguf::ImageBuilder b("embedding.bin", layout.vocabularySize, hidden);
    const GgufTensor &emb = file.require("token_embd.weight");
    if (emb.rows() != layout.vocabularySize || emb.columns() != hidden)
      throw GgufError("unexpected shape for token_embd.weight");
    const uint64_t rowBytes = quant_stored_row_bytes(gguf_format_of(emb.type), hidden);
    if (!rowBytes) throw GgufError("unsupported token_embd.weight type or width");
    b.descriptor(emb.type, layout.vocabularySize, hidden, {}, {layout.vocabularySize * rowBytes, 0, 0},
                 "token_embd.weight");
    b.copy({"token_embd.weight", emb.type, emb.offset, layout.vocabularySize, rowBytes, {}, &file.source(emb.file)});
    images.push_back(b.finish());
  }
  return images;
}

// ---------------- Safetensors (ModelOpt NVFP4 / BF16) target planner ----------------

gguf::TensorRows safetensorsProjectionRows(const SafetensorsCheckpoint &checkpoint, const std::string &module,
                                           uint64_t rows, uint64_t columns, const gguf::PlanOptions &options) {
  if (const SourceTensor *scales = checkpoint.find(module + ".weight_scale")) {
    const SourceTensor &weight = checkpoint.require(module + ".weight");
    if (weight.dtype == "U8") {
      const uint32_t fmt = columns % 256 == 0 ? GGUF_FMT_NVFP4 : GGUF_FMT_NVFP464;
      const QuantFormat &format = kQuantFormats[fmt];
      if (columns % format.block_elements != 0)
        throw WeightStoreError("NVFP4 projection width not divisible by block size: " + module);
      if (weight.shape != std::vector<uint64_t>{rows, columns / 2} ||
          scales->dtype != "F8_E4M3" || scales->shape != std::vector<uint64_t>{rows, columns / 16})
        throw WeightStoreError("source tensor type or shape does not match: " + module);
      const SourceTensor &scale2 = checkpoint.require(module + ".weight_scale_2");
      if (scale2.dtype != "F32" || (!scale2.shape.empty() && scale2.shape != std::vector<uint64_t>{1}))
        throw WeightStoreError("source tensor type or shape does not match: " + module + ".weight_scale_2");
      gguf::TensorRows tr{module, format.ggml_type, 0, rows, ggufRowBytes(format, columns), {}, weight.file,
                          {.codes = &weight, .scales = scales}};
      tr.scale = {scale2.file, scale2.offset, scale2.bytes, rows, false, false};
      return tr;
    }
    throw WeightStoreError("unsupported quantized safetensors weight dtype for " + module + ": " + weight.dtype);
  }
  const SourceTensor &weight = checkpoint.require(module + ".weight");
  if ((weight.dtype != "BF16" && weight.dtype != "F16") || weight.shape != std::vector<uint64_t>{rows, columns})
    throw WeightStoreError("source tensor type or shape does not match: " + module + ".weight");
  const uint32_t ftype = weight.dtype == "BF16" ? ggml::kBF16 : ggml::kF16;
  return gguf::float16Planes({module, ftype, weight.offset, rows, columns * 2, {}, weight.file}, columns, false,
                             options);
}

void safetensorsNormSection(const SafetensorsCheckpoint &checkpoint, gguf::ImageBuilder &b, const std::string &name,
                            uint64_t elements, bool centered) {
  const SourceTensor &tensor = checkpoint.require(name);
  if ((tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32") ||
      tensor.shape != std::vector<uint64_t>{elements})
    throw WeightStoreError("source tensor type or shape does not match: " + name);
  const uint32_t ftype = tensor.dtype == "BF16" ? ggml::kBF16 : tensor.dtype == "F16" ? ggml::kF16 : ggml::kF32;
  const gguf::Conversion conv = centered ? gguf::Conversion::CenteredNorm
                                         : (ftype == ggml::kF32 ? gguf::Conversion::None
                                                                : gguf::Conversion::WidenToFloat32);
  b.copy({name, ftype, tensor.offset, 1, tensor.bytes, {}, tensor.file}, conv);
}

void safetensorsProjectionSection(const SafetensorsCheckpoint &checkpoint, gguf::ImageBuilder &b,
                                  const std::string &module, uint64_t rows, uint64_t columns,
                                  const gguf::PlanOptions &options) {
  gguf::TensorRows src = safetensorsProjectionRows(checkpoint, module, rows, columns, options);
  gguf::Repack repack = b.planes(gguf_format_of(src.type), rows, columns, module);
  repack.sources.push_back(std::move(src));
  b.repack(std::move(repack));
}

void safetensorsInterleavedQGate(const SafetensorsCheckpoint &checkpoint, gguf::ImageBuilder &b,
                                 const std::string &qModule, const std::string &gateModule,
                                 const MuseGlimmerLayout &layout, const gguf::PlanOptions &options) {
  const gguf::TensorRows qAll =
      safetensorsProjectionRows(checkpoint, qModule, layout.attentionWidth, layout.hiddenSize, options);
  const gguf::TensorRows gAll =
      safetensorsProjectionRows(checkpoint, gateModule, layout.attentionWidth, layout.hiddenSize, options);
  const uint32_t fmt = gguf_format_of(qAll.type);
  if (gguf_format_of(gAll.type) != fmt)
    throw WeightStoreError("q_proj and gate_proj must share a quantization format: " + qModule);
  gguf::Repack repack = b.planes(fmt, 2ull * layout.attentionWidth, layout.hiddenSize, qModule);
  repack.sources.reserve(2ull * layout.attentionQueryHeads);
  const uint64_t d = layout.attentionHeadDimension;
  for (uint32_t head = 0; head < layout.attentionQueryHeads; ++head) {
    gguf::TensorRows qHead = qAll;
    qHead.first = uint64_t{head} * d;
    qHead.rows = d;
    gguf::TensorRows gHead = gAll;
    gHead.first = uint64_t{head} * d;
    gHead.rows = d;
    repack.sources.push_back(std::move(qHead));
    repack.sources.push_back(std::move(gHead));
  }
  b.repack(std::move(repack));
}

SafetensorsTargetPlan::Images planMuseGlimmerSafetensors(const SafetensorsCheckpoint &checkpoint,
                                                         const MuseGlimmerLayout &layout,
                                                         const gguf::PlanOptions &options) {
  const safetensors::ModuleNames names = safetensors::moduleNames(checkpoint);
  const std::string prefix = names == safetensors::ModuleNames::Transformers ? "model.language_model."
                             : names == safetensors::ModuleNames::Mlx        ? "language_model.model."
                                                                             : "model.";
  const std::string headModule = names == safetensors::ModuleNames::Mlx ? "language_model.lm_head" : "lm_head";
  const uint64_t hidden = layout.hiddenSize;
  const uint64_t kvRows = uint64_t{layout.attentionKvHeads} * layout.attentionHeadDimension;
  const std::vector<uint8_t> qNormBytes = constantFloat32Bytes(layout.attentionHeadDimension, MuseGlimmerLayout::qkScaleFactor);
  const std::vector<uint8_t> kNormBytes = constantFloat32Bytes(layout.attentionHeadDimension, 1.0F);

  std::vector<gguf::Image> images;
  images.reserve(layout.layers + 2);
  for (uint32_t index = 0; index < layout.layers; ++index) {
    gguf::ImageBuilder b("layer-" + std::to_string(index) + ".bin", index, 1u);
    const std::string p = prefix + "layers." + std::to_string(index) + ".";
    const std::string attn = p + "self_attn.";
    const std::string mlp = p + "mlp.";
    // Layer norms in HF Muse Glimmer checkpoints are 1-centered (weight + 1).
    safetensorsNormSection(checkpoint, b, p + "input_layernorm.weight", hidden, true);
    safetensorsInterleavedQGate(checkpoint, b, attn + "q_proj", attn + "gate_proj", layout, options);
    safetensorsProjectionSection(checkpoint, b, attn + "k_proj", kvRows, hidden, options);
    safetensorsProjectionSection(checkpoint, b, attn + "v_proj", kvRows, hidden, options);
    b.fillBytes(qNormBytes);
    b.fillBytes(kNormBytes);
    safetensorsProjectionSection(checkpoint, b, attn + "o_proj", hidden, layout.attentionWidth, options);
    safetensorsNormSection(checkpoint, b, p + "post_attention_layernorm.weight", hidden, true);
    safetensorsNormSection(checkpoint, b, p + "pre_feedforward_layernorm.weight", hidden, true);
    safetensorsProjectionSection(checkpoint, b, mlp + "gate_proj", layout.intermediateSize, hidden, options);
    safetensorsProjectionSection(checkpoint, b, mlp + "up_proj", layout.intermediateSize, hidden, options);
    safetensorsProjectionSection(checkpoint, b, mlp + "down_proj", hidden, layout.intermediateSize, options);
    safetensorsNormSection(checkpoint, b, p + "post_feedforward_layernorm.weight", hidden, true);
    images.push_back(b.finish());
  }
  {
    gguf::ImageBuilder b("head.bin", layout.layers, 2u);
    // Final output norm in HF Muse Glimmer is direct (NOT 1-centered).
    safetensorsNormSection(checkpoint, b, prefix + "norm.weight", hidden, false);
    safetensorsProjectionSection(checkpoint, b, headModule, layout.vocabularySize, hidden, options);
    images.push_back(b.finish());
  }
  {
    gguf::ImageBuilder b("embedding.bin", layout.vocabularySize, hidden);
    const std::string embMod = prefix + "embed_tokens";
    if (checkpoint.find(embMod + ".weight_scale")) {
      gguf::TensorRows src = safetensorsProjectionRows(checkpoint, embMod, layout.vocabularySize, hidden, options);
      b.descriptor(src.type, layout.vocabularySize, hidden, {}, {layout.vocabularySize * src.rowBytes, 0, 0}, embMod);
      b.copy(std::move(src));
    } else {
      const SourceTensor &table = checkpoint.require(embMod + ".weight");
      if ((table.dtype != "BF16" && table.dtype != "F16") ||
          table.shape != std::vector<uint64_t>{layout.vocabularySize, hidden})
        throw WeightStoreError("source tensor type or shape does not match: " + embMod + ".weight");
      const uint32_t ftype = table.dtype == "BF16" ? ggml::kBF16 : ggml::kF16;
      b.descriptor(ftype, layout.vocabularySize, hidden, {}, {table.bytes, 0, 0}, embMod);
      b.copy({embMod + ".weight", ftype, table.offset, layout.vocabularySize, table.bytes / layout.vocabularySize, {},
              table.file});
    }
    images.push_back(b.finish());
  }
  return {std::move(images), true};
}

// ---------------- Target Execution ----------------

class MuseGlimmerTarget final : public QwenTarget {
public:
  MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                    metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
    requireLayers(weights.layers.size(), geometry.layers);
    requireSharedAttention();
    requireDraftRows(false, false);
    // Target embeddings go through unweighted RMSNorm(eps=1e-5) using constant ones.
    metal::MetalBuffer ones =
        backend.allocateBuffer(uint64_t{geometry.hiddenSize} * sizeof(float), metal::BufferStorage::Shared,
                               "muse-glimmer/embedding-norm-ones");
    auto *ptr = static_cast<float *>(ones.contents());
    for (uint32_t i = 0; i < geometry.hiddenSize; ++i) ptr[i] = 1.0F;
    embeddingNormOnes_ = {std::move(ones), /*float32=*/true, /*eps1e5=*/true};
  }

  void addEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                    uint32_t rows) const override {
    ops::Embedding::add(graph, std::move(tokens), weightsBase_.tokenEmbedding, hidden, rows);
    ops::Normalization::addRms(graph, hidden, embeddingNormOnes_, hidden, geometry_.hiddenSize, rows);
  }

  void addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                         uint32_t rows) const override {
    ops::Embedding::add(graph, std::move(tokens), weightsBase_.tokenEmbedding, std::move(hidden), rows);
  }

  void setAneSwiGluFfn(ops::AneSwiGluFfn *aneSwiGluFfn) override { aneSwiGluFfn_ = aneSwiGluFfn; }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *aneFfn) override {
    std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn);
    if (aneSwiGluFfn_ && !layers.first && layers.end == geometry_.layers && chunks.size() == 1 &&
        !chunks.front().decode && aneSwiGluFfn_->offloads(chunks.front().rows)) {
      steps.front().aneSwiGluFfn = aneSwiGluFfn_;
    }
    for (PrefillStep &step : steps) planAttention(step);
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override {
    addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                      std::move(logits), rows, scratch);
  }

private:
  friend class QwenTarget;

  void addPrefillBegin(PrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t) const { return true; }

  void addPrefillLayer(PrefillStep &step, uint32_t index) const {
    const MuseGlimmerLayerWeights &layer = weights_.layers[index];
    const QwenTargetPrefillBuffers &b = step.buffers;
    const metal::MetalBuffer input = b.hidden[index & 1];
    const metal::MetalBuffer output = b.hidden[(index & 1) ^ 1];
    const auto &mixer = std::get<QwenAttentionWeights>(layer.mixer);

    // Pre-attention RMSNorm(eps=1e-5) -> gated SWA/NoPE attention -> o_proj (no residual).
    const ops::PreparedInput normalized = ops::Normalization::addRms(
        step.graph, input, layer.inputNorm, b.normalized, geometry_.hiddenSize, step.rows, b.linearScratch,
        linear(step).plan(mixer.inputProjection, step.rows).input());
    addPrefillMixer(step, mixer, normalized, {b.attentionOutput, {}});

    // Post-attention sandwich norm(eps=1e-8) + residual add, in-place into b.attentionOutput.
    ops::Normalization::addRmsResidualEps1e8(step.graph, b.attentionOutput, layer.postAttentionNorm, input,
                                             b.attentionOutput, geometry_.hiddenSize, step.rows);

    // Pre-FFN RMSNorm(eps=1e-5) -> dense SwiGLU (no residual, optionally split with FP16 ANE) ->
    // post-FFN norm(eps=1e-8) + residual add.
    const uint32_t aneBlocks =
        (step.aneSwiGluFfn && step.aneSwiGluFfn->offloadsLayer(index))
            ? step.aneSwiGluFfn->activeBlocks(step.rows)
            : 0u;
    const ops::SwiGluProjections ffn =
        aneBlocks
            ? ops::SwiGluProjections{&step.aneSwiGluFfn->gpuGate(index, aneBlocks),
                                     &step.aneSwiGluFfn->gpuUp(index, aneBlocks),
                                     &step.aneSwiGluFfn->gpuDown(index, aneBlocks)}
            : ops::SwiGluProjections{&layer.gateProjection, &layer.upProjection, &layer.downProjection};
    const ops::Linear &lin = linear(step);
    const ops::PreparedInput ffnNorm = ops::Normalization::addRms(
        step.graph, b.attentionOutput, layer.preFfnNorm, b.normalized, geometry_.hiddenSize, step.rows,
        b.linearScratch, lin.swiGluInput(ffn, step.rows, step.rows));
    if (aneBlocks) step.aneSwiGluFfn->start(step.graph, index, b.normalized, step.rows);
    lin.addSwiGlu(step.graph, ffn, b.ffn(), {}, output, step.rows, step.rows, ffnNorm);
    if (aneBlocks) step.aneSwiGluFfn->join(step.graph, output);
    ops::Normalization::addRmsResidualEps1e8(step.graph, output, layer.postFfnNorm, b.attentionOutput, output,
                                             geometry_.hiddenSize, step.rows);
  }

  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t) const { return nullptr; }

  void addPrefillExperts(PrefillStep &step, uint32_t index) const {
    addDraftCapture(step, index, step.buffers.hidden[(index & 1) ^ 1]);
  }

  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    const metal::MetalBuffer hidden = step.buffers.hidden[geometry_.layers & 1];
    if (const QwenTargetDecodeBuffers *d = step.decode)
      addNormalizedHead(step.graph, linear(step), weights_.finalNorm, hidden, d->finalHidden, d->logits, step.rows,
                        step.buffers.linearScratch);
    return hidden;
  }

  const MuseGlimmerWeights &weights_;
  ops::NormWeights embeddingNormOnes_;
  ops::AneSwiGluFfn *aneSwiGluFfn_ = nullptr;
};

} // namespace

MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                          const QwenTargetFiles &files) {
  const bool isGguf = std::holds_alternative<std::reference_wrapper<GgufTargetLoader>>(files);
  MuseGlimmerWeights loaded = loadQwenTarget<MuseGlimmerWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        MuseGlimmerWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t index = 0; index < layout.layers; ++index) {
          WeightFile file = loader.layer(index);
          MuseGlimmerLayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, layout.hiddenSize, "input-norm");
          layer.inputNorm.eps1e5 = true;
          QwenAttentionWeights attention = readQwenAttention(file, format, layout);
          attention.queryNorm.eps1e5 = true;
          attention.keyNorm.eps1e5 = true;
          layer.mixer = std::move(attention);
          layer.postAttentionNorm = format.norm(file, layout.hiddenSize, "post-attention-norm");
          layer.preFfnNorm = format.norm(file, layout.hiddenSize, "pre-ffn-norm");
          layer.preFfnNorm.eps1e5 = true;
          layer.gateProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
          layer.upProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
          layer.downProjection = format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
          layer.postFfnNorm = format.norm(file, layout.hiddenSize, "post-ffn-norm");
          file.finish();
          result.files.push_back(file.record());
        }
        readQwenTargetHead(result, layout, loader, format);
        result.finalNorm.eps1e5 = true;
        return result;
      });
  loaded.interleavedRope = isGguf;
  return loaded;
}

GgufTargetPlan ggufTargetPlan(const MuseGlimmerLayout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = 0,
          .images = [layout](const GgufFile &file, gguf::PlanOptions options) {
            return planMuseGlimmerGguf(file, layout, options);
          }};
}

SafetensorsTargetPlan safetensorsTargetPlan(const MuseGlimmerLayout &layout) {
  return {.layerImages = layout.layers,
          .firstMoeLayer = 0,
          .images = [layout](const SafetensorsCheckpoint &checkpoint, gguf::PlanOptions options) {
            return planMuseGlimmerSafetensors(checkpoint, layout, options);
          }};
}

std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<MuseGlimmerTarget>(weights, geometry, backend, operators);
}

SparseRowStoreOptions streamedTableRows(const MuseGlimmerLayout &) { return {}; }

} // namespace splash::model
