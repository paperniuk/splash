#pragma once

#include "model/WeightSource.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

// A checkpoint's safetensors index. Opening parses only its shards' headers;
// the images read tensor data in bounded slices, without loading the MLX
// runtime or allocating tensors. It reads no configuration: inspection checks
// the model's config.json, the target's quantization included
// (inspectModelRoot).
class SafetensorsCheckpoint final {
public:
  explicit SafetensorsCheckpoint(const std::filesystem::path &directory);
  ~SafetensorsCheckpoint();
  [[nodiscard]] const SourceTensor *find(std::string_view name) const noexcept;
  [[nodiscard]] const SourceTensor &require(std::string_view name) const;
  // The names of its tensors that start with prefix, in order.
  [[nodiscard]] std::vector<std::string> names(std::string_view prefix) const;
  // Stable, sorted names for strict consumers that must account for every
  // checkpoint tensor (including PEFT adapters).
  [[nodiscard]] std::vector<std::string> tensorNames() const;
  // SHA-256 over sorted shard names and their complete file bytes.
  [[nodiscard]] std::string contentDigest() const;
  void checkUnchanged() const;
  // Adapter re-registration must also notice an atomic replacement at a
  // shard path; the ordinary open-file check intentionally follows its fd.
  void checkFileIdentities() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
