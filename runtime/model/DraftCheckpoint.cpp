#include "model/DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/QuantFormat.h"
#include "model/DFlashDraft.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"

#include <algorithm>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

bool quantizedStorage(const std::string &dtype) {
  return dtype.starts_with('U') || dtype.starts_with('I') || dtype.starts_with("F8");
}

enum class DraftStorage { Safetensors, Gguf, GgufWithMask };

DraftStorage draftStorage(const std::filesystem::path &directory) {
  std::error_code error;
  if (!std::filesystem::is_directory(directory, error)) return DraftStorage::Safetensors;
  bool hasGguf = false, hasMask = false;
  for (const auto &entry : std::filesystem::directory_iterator(directory, error)) {
    if (!entry.is_regular_file(error) && !entry.is_symlink(error)) continue;
    const auto ext = entry.path().extension();
    if (ext == ".gguf") hasGguf = true;
    else if (entry.path().filename() == "mask_embedding.safetensors") hasMask = true;
    else if (ext == ".safetensors") return DraftStorage::Safetensors;
  }
  if (!hasGguf) return DraftStorage::Safetensors;
  return hasMask ? DraftStorage::GgufWithMask : DraftStorage::Gguf;
}

const SourceTensor &requireBf16(const SafetensorsCheckpoint &checkpoint, const std::string &name,
                                 const std::vector<uint64_t> &shape) {
  const SourceTensor &tensor = checkpoint.require(name);
  if (tensor.dtype != "BF16")
    throw WeightStoreError("a DFlash2 draft loads from BF16 or ModelOpt NVFP4 tensors: " + name + " is " +
                           tensor.dtype + (quantizedStorage(tensor.dtype)
                                               ? ", quantized before loading in an unsupported format"
                                               : ""));
  if (tensor.shape != shape) throw WeightStoreError("source tensor shape does not match: " + name);
  return tensor;
}

gguf::TensorRows storedRows(const SafetensorsCheckpoint &checkpoint, const std::string &name,
                            const std::vector<uint64_t> &shape) {
  const SourceTensor &tensor = requireBf16(checkpoint, name, shape);
  return {name, ggml::kBF16, tensor.offset, 1, tensor.bytes, {}, tensor.file};
}

// Plans one image from a safetensors draft checkpoint: BF16 weights (quantized
// to af4g64) or ModelOpt NVFP4 weights (packed into native NVFP4 planes).
class Builder {
public:
  Builder(const SafetensorsCheckpoint &checkpoint, std::string name, uint32_t layer, uint32_t type)
      : checkpoint_(checkpoint), image_(std::move(name), layer, type) {}

  void stored(const std::string &name, const std::vector<uint64_t> &shape) {
    image_.copy(storedRows(checkpoint_, name, shape));
  }

  void projection(std::initializer_list<std::pair<std::string, uint64_t>> parts, uint64_t columns) {
    std::vector<gguf::TensorRows> sources;
    uint64_t rows = 0;
    uint32_t chosenFormat = GGUF_FMT_COUNT;
    for (const auto &[name, count] : parts) {
      if (const SourceTensor *scales = checkpoint_.find(name + ".weight_scale")) {
        const uint32_t formatId = columns % 256 == 0 ? GGUF_FMT_NVFP4 : GGUF_FMT_NVFP464;
        const QuantFormat &format = kQuantFormats[formatId];
        if (columns % format.block_elements != 0)
          throw WeightStoreError("NVFP4 draft projection width is not a multiple of block size: " + name);
        const SourceTensor &weight = requireTyped(name + ".weight", "U8", {count, columns / 2});
        if (scales->dtype != "F8_E4M3" || scales->shape != std::vector<uint64_t>{count, columns / 16})
          throw WeightStoreError("source tensor type or shape does not match: " + name + ".weight_scale");
        const SourceTensor &scale2 = checkpoint_.require(name + ".weight_scale_2");
        if (scale2.dtype != "F32" || (!scale2.shape.empty() && scale2.shape != std::vector<uint64_t>{1}))
          throw WeightStoreError("source tensor type or shape does not match: " + name + ".weight_scale_2");
        if (chosenFormat == GGUF_FMT_COUNT) chosenFormat = formatId;
        else if (chosenFormat != formatId)
          throw WeightStoreError("fused draft projection mixes formats: " + name);
        gguf::TensorRows tr{name, format.ggml_type, 0, count, ggufRowBytes(format, columns), {}, weight.file,
                            {.codes = &weight, .scales = scales}};
        tr.scale = {scale2.file, scale2.offset, scale2.bytes, count, false, false};
        sources.push_back(std::move(tr));
      } else {
        const uint32_t formatId = GGUF_FMT_AF4G64;
        const QuantFormat &format = kQuantFormats[formatId];
        const SourceTensor &tensor = requireBf16(checkpoint_, name + ".weight", {count, columns});
        if (chosenFormat == GGUF_FMT_COUNT) chosenFormat = formatId;
        else if (chosenFormat != formatId)
          throw WeightStoreError("fused draft projection mixes formats: " + name);
        sources.push_back({name, format.ggml_type, 0, count, ggufRowBytes(format, columns), {}, tensor.file,
                           {.bfloat16 = &tensor}});
      }
      rows += count;
    }
    gguf::Repack repack = image_.planes(chosenFormat, rows, columns, parts.begin()->first);
    repack.sources = std::move(sources);
    image_.repack(std::move(repack));
  }

  [[nodiscard]] gguf::Image finish() { return image_.finish(); }

private:
  const SourceTensor &requireTyped(const std::string &name, std::string_view dtype,
                                   const std::vector<uint64_t> &shape) const {
    const SourceTensor &tensor = checkpoint_.require(name);
    if (tensor.dtype != dtype || tensor.shape != shape)
      throw WeightStoreError("source tensor type or shape does not match: " + name);
    return tensor;
  }

  const SafetensorsCheckpoint &checkpoint_;
  gguf::ImageBuilder image_;
};

// Plans one image from a GGUF DFlash2 checkpoint (e.g. dflash-*-Q4_K.gguf):
// quantized projections keep their native GGUF planes, BF16 conv/selector
// projections pack as Q8_0, F32 norms/conv_base narrow losslessly to BF16.
class GgufDraftBuilder {
public:
  GgufDraftBuilder(const GgufFile &file, std::string name, uint32_t layer, uint32_t type)
      : file_(file), image_(std::move(name), layer, type) {}

  void maskEmbedding(const SafetensorsCheckpoint &sidecar, uint64_t hidden) {
    image_.copy(storedRows(sidecar, std::string(kDraftMaskEmbedding), {hidden}));
  }

  void storedBf16FromFloat(const std::string &name, uint64_t elements) {
    const GgufTensor &tensor = file_.require(name);
    if (tensor.elements() != elements) throw WeightStoreError("GGUF draft tensor shape does not match: " + name);
    if (tensor.type == ggml::kBF16) {
      image_.copy({name, ggml::kBF16, tensor.offset, 1, elements * 2, {}, &file_.source(tensor.file)});
    } else if (tensor.type == ggml::kF32) {
      image_.copy({name, ggml::kF32, tensor.offset, 1, elements * 4, {}, &file_.source(tensor.file)},
                  gguf::Conversion::NarrowToBfloat16);
    } else {
      throw WeightStoreError("GGUF draft norm/base tensor must be F32 or BF16: " + name);
    }
  }

  void storedBf16(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor &tensor = file_.require(name);
    if (tensor.type != ggml::kBF16 || tensor.rows() != rows || tensor.columns() != columns)
      throw WeightStoreError("GGUF draft BF16 tensor type or shape does not match: " + name);
    image_.copy({name, ggml::kBF16, tensor.offset, rows, columns * 2, {}, &file_.source(tensor.file)});
  }

  void projection(std::initializer_list<std::pair<std::string, uint64_t>> parts, uint64_t columns) {
    std::vector<gguf::TensorRows> sources;
    uint64_t rows = 0;
    uint32_t chosenFormat = GGUF_FMT_COUNT;
    const gguf::PlanOptions q8Options{.weights = gguf::Float16Weights::Q8_0};
    for (const auto &[name, count] : parts) {
      const GgufTensor &tensor = file_.require(name);
      if (tensor.rows() != count || tensor.columns() != columns)
        throw WeightStoreError("GGUF draft projection shape does not match: " + name);
      gguf::TensorRows tr;
      uint32_t formatId = GGUF_FMT_COUNT;
      if (tensor.type == ggml::kBF16 || tensor.type == ggml::kF16) {
        tr = gguf::float16Planes({name, tensor.type, tensor.offset, count, columns * 2, {}, &file_.source(tensor.file)},
                                 columns, false, q8Options);
        formatId = gguf_format_of(tr.type);
      } else {
        formatId = gguf_format_of(tensor.type);
        if (formatId >= GGUF_FMT_COUNT)
          throw WeightStoreError("unsupported GGUF draft tensor type: " + name);
        const QuantFormat &format = kQuantFormats[formatId];
        tr = {name, tensor.type, tensor.offset, count, ggufRowBytes(format, columns), {}, &file_.source(tensor.file)};
      }
      if (chosenFormat == GGUF_FMT_COUNT) chosenFormat = formatId;
      else if (chosenFormat != formatId)
        throw WeightStoreError("fused GGUF draft projection mixes formats: " + name);
      sources.push_back(std::move(tr));
      rows += count;
    }
    gguf::Repack repack = image_.planes(chosenFormat, rows, columns, parts.begin()->first);
    repack.sources = std::move(sources);
    image_.repack(std::move(repack));
  }

  [[nodiscard]] gguf::Image finish() { return image_.finish(); }

private:
  const GgufFile &file_;
  gguf::ImageBuilder image_;
};

gguf::Image layerImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout, uint32_t layer) {
  Builder b(checkpoint, "layer-" + std::to_string(layer) + ".bin", layer, 0);
  const std::string prefix = "layers." + std::to_string(layer) + ".";
  const std::string attention = prefix + "self_attn.";
  const uint64_t hidden = layout.hiddenSize, kv = uint64_t{layout.kvHeads} * layout.attentionHeadDimension;
  const auto convolution = [&](const std::string &name) {
    b.stored(name + ".base_kernel", {SPLASH_DRAFT_CONVOLUTION_STAGES, SPLASH_DRAFT_CONVOLUTION_TAPS, hidden});
    b.projection({{name + ".kernel_projection", layout.dynamicSize}}, hidden);
  };
  b.stored(prefix + "input_layernorm.weight", {hidden});
  convolution(prefix + "attention_conv");
  b.projection({{attention + "q_proj", layout.attentionSize}, {attention + "k_proj", kv}, {attention + "v_proj", kv}},
               hidden);
  b.stored(attention + "q_norm.weight", {layout.attentionHeadDimension});
  b.stored(attention + "k_norm.weight", {layout.attentionHeadDimension});
  b.projection({{attention + "o_proj", hidden}}, layout.attentionSize);
  b.stored(prefix + "post_attention_layernorm.weight", {hidden});
  convolution(prefix + "mlp_conv");
  b.projection({{prefix + "mlp.gate_proj", layout.intermediateSize}}, hidden);
  b.projection({{prefix + "mlp.up_proj", layout.intermediateSize}}, hidden);
  b.projection({{prefix + "mlp.down_proj", hidden}}, layout.intermediateSize);
  return b.finish();
}

gguf::Image modelImage(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout) {
  Builder b(checkpoint, "model.bin", layout.layers, 1);
  const std::string selector = "candidate_selector.";
  const uint64_t hidden = layout.hiddenSize;
  b.projection({{"fc", hidden}}, layout.targetHiddenSize());
  b.stored("hidden_norm.weight", {hidden});
  b.stored("norm.weight", {hidden});
  b.projection({{selector + "hidden_projection", layout.selectorRank}}, hidden);
  b.stored(selector + "predecessor_codebook", {layout.vocabularySize, layout.selectorRank});
  b.stored(selector + "successor_codebook", {layout.vocabularySize, layout.selectorRank});
  if (checkpoint.find(kDraftMaskEmbedding)) b.stored(std::string(kDraftMaskEmbedding), {hidden});
  return b.finish();
}

gguf::Image ggufLayerImage(const GgufFile &file, const DFlashDraftLayout &layout, uint32_t layer) {
  GgufDraftBuilder b(file, "layer-" + std::to_string(layer) + ".bin", layer, 0);
  const std::string p = "blk." + std::to_string(layer) + ".";
  const uint64_t hidden = layout.hiddenSize, kv = uint64_t{layout.kvHeads} * layout.attentionHeadDimension;
  const uint64_t convBaseElems = uint64_t{SPLASH_DRAFT_CONVOLUTION_STAGES} * SPLASH_DRAFT_CONVOLUTION_TAPS * hidden;
  b.storedBf16FromFloat(p + "attn_norm.weight", hidden);
  b.storedBf16FromFloat(p + "attn_conv_base", convBaseElems);
  b.projection({{p + "attn_conv_proj.weight", layout.dynamicSize}}, hidden);
  b.projection({{p + "attn_q.weight", layout.attentionSize}, {p + "attn_k.weight", kv}, {p + "attn_v.weight", kv}},
               hidden);
  b.storedBf16FromFloat(p + "attn_q_norm.weight", layout.attentionHeadDimension);
  b.storedBf16FromFloat(p + "attn_k_norm.weight", layout.attentionHeadDimension);
  b.projection({{p + "attn_output.weight", hidden}}, layout.attentionSize);
  b.storedBf16FromFloat(p + "ffn_norm.weight", hidden);
  b.storedBf16FromFloat(p + "ffn_conv_base", convBaseElems);
  b.projection({{p + "ffn_conv_proj.weight", layout.dynamicSize}}, hidden);
  b.projection({{p + "ffn_gate.weight", layout.intermediateSize}}, hidden);
  b.projection({{p + "ffn_up.weight", layout.intermediateSize}}, hidden);
  b.projection({{p + "ffn_down.weight", hidden}}, layout.intermediateSize);
  return b.finish();
}

gguf::Image ggufModelImage(const GgufFile &file, const DFlashDraftLayout &layout,
                           const std::optional<SafetensorsCheckpoint> &sidecar) {
  GgufDraftBuilder b(file, "model.bin", layout.layers, 1);
  const uint64_t hidden = layout.hiddenSize;
  b.projection({{"fc.weight", hidden}}, layout.targetHiddenSize());
  b.storedBf16FromFloat("enc.output_norm.weight", hidden);
  b.storedBf16FromFloat("output_norm.weight", hidden);
  b.projection({{"selector_hidden.weight", layout.selectorRank}}, hidden);
  b.storedBf16("selector_predecessor.weight", layout.vocabularySize, layout.selectorRank);
  b.storedBf16("selector_successor.weight", layout.vocabularySize, layout.selectorRank);
  if (sidecar) b.maskEmbedding(*sidecar, hidden);
  return b.finish();
}

} // namespace

std::vector<gguf::Image> planDraftImages(const SafetensorsCheckpoint &checkpoint, const DFlashDraftLayout &layout) {
  std::vector<gguf::Image> images;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) images.push_back(layerImage(checkpoint, layout, layer));
  images.push_back(modelImage(checkpoint, layout));
  return images;
}

// Writers retain the plan and all sources of its rows across release and restore.
// A GGUF draft can ship the mask embedding alone as a safetensors shard.
struct DraftImagePlan {
  DraftImagePlan(const std::filesystem::path &directory, const DFlashDraftLayout &layout) {
    const DraftStorage storage = draftStorage(directory);
    if (storage != DraftStorage::Gguf) checkpoint.emplace(directory);
    if (storage == DraftStorage::Safetensors) {
      images = planDraftImages(*checkpoint, layout);
      return;
    }
    const GgufFile &file = weights.emplace(findTargetGgufs(directory)).file();
    for (uint32_t layer = 0; layer < layout.layers; ++layer) images.push_back(ggufLayerImage(file, layout, layer));
    images.push_back(ggufModelImage(file, layout, checkpoint));
  }

  std::optional<OpenGguf> weights;
  std::optional<SafetensorsCheckpoint> checkpoint;
  std::vector<gguf::Image> images; // layers, then model.bin
};

uint64_t draftImageBytes(const std::filesystem::path &directory, const DFlashDraftLayout &layout) {
  const DraftImagePlan plan(directory, layout);
  uint64_t bytes = 0;
  for (const gguf::Image &image : plan.images) bytes += image.bytes;
  return bytes;
}

DraftCheckpointLoader::DraftCheckpointLoader(metal::MetalBackend &backend, WeightImages &images,
                                             const std::filesystem::path &directory, const DFlashDraftLayout &layout)
    : backend_(backend), images_(images), planned_(std::make_shared<DraftImagePlan>(directory, layout)) {}

WeightFile DraftCheckpointLoader::open(size_t index) {
  return loadImage(backend_, images_, "draft/", {planned_, &planned_->images[index]}, [planned = planned_] {
    if (planned->weights) planned->weights->checkUnchanged();
    if (planned->checkpoint) planned->checkpoint->checkUnchanged();
  });
}

WeightFile DraftCheckpointLoader::layer(uint32_t index) {
  if (index >= planned_->images.size() - 1) throw WeightStoreError("draft layer is out of range");
  return open(index);
}

WeightFile DraftCheckpointLoader::model() { return open(planned_->images.size() - 1); }

bool DraftCheckpointLoader::hasMaskEmbedding() const noexcept {
  return planned_->checkpoint && planned_->checkpoint->find(kDraftMaskEmbedding) != nullptr;
}

} // namespace splash::model
