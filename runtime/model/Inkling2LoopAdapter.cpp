#include "model/Inkling2Loop.hpp"

#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <system_error>

namespace splash::model {
namespace {

// Bounds the snapshot before copying even its first byte. 256 MiB holds
// every Inkling attention pair at rank 128 even when stored in F32.
constexpr uint64_t kMaximumFileBytes = 256ull << 20;
constexpr std::string_view kMagic = "MDLA0001";
constexpr std::array<std::string_view, 4> kNames{"attn_q", "attn_k", "attn_v", "attn_output"};
constexpr std::array kSlots{&Inkling2LoopLayerWeights::loraQ, &Inkling2LoopLayerWeights::loraK,
                            &Inkling2LoopLayerWeights::loraV, &Inkling2LoopLayerWeights::loraO};

// A read-only view of the private snapshot, only while planning or writing
// its image. Released weights hold neither the image nor a host mapping.
class Mapping final {
public:
  explicit Mapping(const WeightSource &snapshot) : size_(snapshot.bytes()) {
    address_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, snapshot.descriptor(), 0);
    if (address_ == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map Inkling LoRA snapshot");
  }
  Mapping(const Mapping &) = delete;
  Mapping &operator=(const Mapping &) = delete;
  ~Mapping() { munmap(address_, size_); }
  std::span<const uint8_t> bytes() const { return {static_cast<const uint8_t *>(address_), size_}; }

private:
  size_t size_;
  void *address_;
};

double adapterAlpha(const GgufMetadata &metadata) {
  const auto text = [&](std::string_view key) -> std::string_view {
    const auto found = metadata.strings.find(key);
    return found == metadata.strings.end() ? std::string_view{} : std::string_view(found->second);
  };
  const auto architecture = text("general.architecture");
  if ((architecture != "inkling2_loop" && architecture != "inkling2") ||
      text("general.type") != "adapter" || text("adapter.type") != "lora")
    throw GgufError("unsupported Inkling LoRA metadata");
  const auto alpha = metadata.floatValue("adapter.lora.alpha");
  if (!alpha || !std::isfinite(*alpha) || *alpha <= 0) throw GgufError("invalid Inkling LoRA alpha");
  // types includes even arrays the GGUF parser intentionally did not keep.
  for (const auto &[key, type] : metadata.types) {
    if (key == "adapter.lora.alpha") continue;
    if ((key == "general.architecture" || key == "general.type" || key == "adapter.type" || key == "general.name") &&
        metadata.strings.contains(key)) continue;
    if ((key == "general.alignment" || key == "general.quantization_version") && type == 4) continue; // GGUF UINT32
    throw GgufError("unsupported Inkling LoRA metadata: " + key);
  }
  return *alpha;
}

struct Matrix {
  uint64_t offset, elements;
  uint32_t type;
  uint64_t imageBytes() const { return elements * sizeof(_Float16); }
  void validate(const uint8_t *bytes) const {
    if (type == ggml::kF16) {
      const auto *values = reinterpret_cast<const uint16_t *>(bytes + offset);
      for (size_t i = 0; i < elements; ++i)
        if ((values[i] & 0x7c00) == 0x7c00) throw GgufError("non-finite Inkling LoRA F16 weight");
    } else {
      const auto *values = reinterpret_cast<const float *>(bytes + offset);
      for (size_t i = 0; i < elements; ++i)
        if (!(std::abs(values[i]) <= 65504.0f)) throw GgufError("Inkling LoRA weight outside finite F16 range");
    }
  }
  void write(const uint8_t *source, uint8_t *to) const {
    if (type == ggml::kF16) {
      std::memcpy(to, source + offset, imageBytes());
    } else {
      const auto *input = reinterpret_cast<const float *>(source + offset);
      auto *output = reinterpret_cast<_Float16 *>(to);
      for (size_t i = 0; i < elements; ++i) output[i] = static_cast<_Float16>(input[i]);
    }
  }
};

struct Pair {
  uint32_t layer, slot, rank;
  float scale;
  std::array<Matrix, 2> matrices;
};

auto adapterShape(const Inkling2LoopLayout &layout) {
  return std::array{layout.weightLayers, layout.hiddenSize, layout.attentionWidth, layout.kvWidth()};
}

} // namespace

struct Inkling2LoopAdapter::Plan {
  WeightSource snapshot;
  std::array<uint32_t, 4> shape;
  std::vector<Pair> pairs;
  uint64_t imageBytes = kWeightFileAlignment;
  std::string digest;

  Plan(const std::filesystem::path &path, const Inkling2LoopLayout &layout)
      : snapshot(path, kMaximumFileBytes), shape(adapterShape(layout)) {
    // Request key types so adapterAlpha rejects unexpected metadata even off Apple7/8.
    GgufFile file(snapshot, true);
    const double alpha = adapterAlpha(file.metadata());
    const std::array inputs{layout.hiddenSize, layout.hiddenSize, layout.hiddenSize, layout.attentionWidth};
    const std::array outputs{layout.attentionWidth, layout.kvWidth(), layout.kvWidth(), layout.hiddenSize};
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    const auto matrix = [&](const GgufTensor &tensor) {
      if (tensor.type != ggml::kF16 && tensor.type != ggml::kF32)
        throw GgufError("unsupported Inkling LoRA tensor type: " + tensor.name);
      ranges.emplace_back(tensor.offset, tensor.offset + tensor.bytes); // GgufFile checked both ends.
      Matrix m{snapshot.dataOffset() + tensor.offset, tensor.elements(), tensor.type};
      imageBytes += alignWeightOffset(m.imageBytes());
      return m;
    };
    for (uint32_t layer = 0; layer < layout.weightLayers; ++layer) {
      for (uint32_t slot = 0; slot < kNames.size(); ++slot) {
        const std::string prefix = "blk." + std::to_string(layer) + "." + std::string(kNames[slot]) + ".weight.lora_";
        const GgufTensor *a = file.find(prefix + "a"), *b = file.find(prefix + "b");
        if (!a && !b) continue;
        if (!a || !b) throw GgufError("incomplete Inkling LoRA pair: " + prefix);
        if (a->dims.size() != 2 || b->dims.size() != 2 || a->dims[0] != inputs[slot] ||
            a->dims[1] > layout.hiddenSize || b->dims[0] != a->dims[1] || b->dims[1] != outputs[slot])
          throw GgufError("unsupported Inkling LoRA tensor shape: " + prefix);
        const auto rank = static_cast<uint32_t>(a->dims[1]); // GGUF dimensions are nonzero.
        const double ratio = alpha / rank;
        if (ratio > std::numeric_limits<float>::max()) throw GgufError("invalid Inkling LoRA scale");
        const float scale = static_cast<float>(ratio);
        if (scale == 0) throw GgufError("invalid Inkling LoRA scale");
        pairs.push_back({layer, slot, rank, scale, {matrix(*a), matrix(*b)}});
      }
    }
    if (pairs.empty() || ranges.size() != file.tensors().size()) throw GgufError("unsupported Inkling LoRA tensor name");
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
      if (ranges[i].first < ranges[i - 1].second) throw GgufError("overlapping Inkling LoRA tensors");
    const Mapping source(snapshot);
    for (const Pair &pair : pairs)
      for (const Matrix &m : pair.matrices) m.validate(source.bytes().data());
    digest = weightDigest(source.bytes());
  }

  void write(std::span<uint8_t> image) const {
    const Mapping source(snapshot);
    const auto header = weightFileHeader(kMagic, 0, 0);
    std::memcpy(image.data(), header.data(), header.size());
    size_t end = header.size();
    for (const Pair &pair : pairs) {
      for (const Matrix &m : pair.matrices) {
        const size_t start = alignWeightOffset(end);
        std::fill(image.begin() + end, image.begin() + start, 0);
        m.write(source.bytes().data(), image.data() + start);
        end = start + m.imageBytes();
      }
    }
    std::fill(image.begin() + end, image.end(), 0);
  }
};

Inkling2LoopAdapter::Inkling2LoopAdapter(const std::filesystem::path &root, const Inkling2LoopLayout &layout) {
  const auto path = root / "lora.gguf";
  if (std::filesystem::exists(std::filesystem::symlink_status(path))) plan_ = std::make_shared<Plan>(path, layout);
}

uint64_t Inkling2LoopAdapter::bytes() const noexcept { return plan_ ? plan_->imageBytes : 0; }

void Inkling2LoopAdapter::load(metal::MetalBackend &backend, WeightImages &images, Inkling2LoopWeights &weights) const {
  if (!plan_) return;
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  if (plan_->shape != adapterShape(weights.layout)) throw GgufError("Inkling LoRA plan belongs to another layout");
  const auto header = weightFileHeader(kMagic, 0, 0);
  auto planned = std::make_shared<std::vector<gguf::Fill>>();
  planned->push_back({0, {header.begin(), header.end()}});
  WeightFile image = images.load({.component = "lora.gguf", .magic = std::string(kMagic), .bytes = bytes(),
                                  .write = [plan = plan_](auto to, const auto &) { plan->write(to); },
                                  .planned = std::move(planned)});
  for (const Pair &pair : plan_->pairs) {
    weights.layers.at(pair.layer).*kSlots[pair.slot] = Inkling2LoopLora{
        image.section(pair.matrices[0].imageBytes(), "lora-a"), image.section(pair.matrices[1].imageBytes(), "lora-b"),
        pair.rank, pair.scale};
    weights.loraRank = std::max(weights.loraRank, pair.rank);
  }
  weights.files.push_back(image.finish());
  weights.files.back().contentIdentity = plan_->digest;
  weights.manifestFingerprintSha256 = weightManifestFingerprint(weights.files);
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace splash::model
