#pragma once

#include "metal/MetalBackend.hpp"

namespace splash::test {

// The memory statistics the stand-in backend (TestMetalMemory.hpp) reports.
[[nodiscard]] inline metal::MetalMemoryStats &metalStatistics() noexcept {
  static metal::MetalMemoryStats statistics;
  return statistics;
}

[[nodiscard]] inline uint64_t &preparationBytes() noexcept {
  static uint64_t bytes = 0;
  return bytes;
}

} // namespace splash::test
