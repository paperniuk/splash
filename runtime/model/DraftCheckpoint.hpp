#pragma once

#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"

#include <filesystem>
#include <memory>
#include <vector>

namespace splash::model {

struct DFlashDraftLayout;
struct DraftImagePlan;

// A DFlash2 checkpoint as its repository releases it: config.json beside BF16
// safetensors (quantized into af4g64 planes), ModelOpt NVFP4 safetensors
// (packed into native NVFP4 planes), or a quantized DFlash2 GGUF (repacked
// into native GGUF planes). The checkpoint is planned once; each image is
// written into memory when it is opened.
class DraftCheckpointLoader final {
public:
  DraftCheckpointLoader(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                        const DFlashDraftLayout &layout);
  DraftCheckpointLoader(const DraftCheckpointLoader &) = delete;
  DraftCheckpointLoader &operator=(const DraftCheckpointLoader &) = delete;

  [[nodiscard]] WeightFile layer(uint32_t index);
  [[nodiscard]] WeightFile model();
  // Whether the checkpoint ships its mask token's embedding (kDraftMaskEmbedding),
  // which model.bin then holds after the selector's codebooks.
  [[nodiscard]] bool hasMaskEmbedding() const noexcept;

private:
  [[nodiscard]] WeightFile open(size_t index);

  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<DraftImagePlan> planned_;
};

// The BF16 [hidden] embedding of the mask token a draft's checkpoint may ship,
// in a file of its own beside its weights (mask_embedding.safetensors): its
// draft rows' input in place of the target's token table row, which a
// quantized table can lose (DFlashDraft::addMaskRows).
inline constexpr std::string_view kDraftMaskEmbedding = "mask_embedding";

// The images of a draft checkpoint, in the order DFlashDraft.cpp reads them:
// the layers, then model.bin. The checkpoint outlives them: their rows read
// its tensors.
[[nodiscard]] std::vector<gguf::Image> planDraftImages(const SafetensorsCheckpoint &checkpoint,
                                                       const DFlashDraftLayout &layout);

// The bytes of every image of the draft checkpoint in directory.
[[nodiscard]] uint64_t draftImageBytes(const std::filesystem::path &directory, const DFlashDraftLayout &layout);

} // namespace splash::model
