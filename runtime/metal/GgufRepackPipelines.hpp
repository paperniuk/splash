#pragma once

#include "metal/DeviceCapabilities.hpp"

namespace splash::metal {

[[nodiscard]] inline constexpr const char *ggufRepackPipeline(GpuClass gpu) noexcept {
  return gpu == GpuClass::Apple7 ? "gguf_repack_apple7_8" : "gguf_repack";
}

[[nodiscard]] inline constexpr const char *expertLoadPipeline(GpuClass gpu) noexcept {
  return gpu == GpuClass::Apple7 ? "moe_expert_load_apple7_8" : "moe_expert_load";
}

} // namespace splash::metal
