#pragma once

#include <bit>
#include <cstdint>
#include <optional>

namespace splash {

// The bits of value where it is exactly a bf16.
[[nodiscard]] inline std::optional<uint16_t> exactBfloat16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  if (bits & 0xFFFFu) return std::nullopt;
  return static_cast<uint16_t>(bits >> 16);
}

// The bf16 nearest a finite value, ties to even.
[[nodiscard]] inline uint16_t roundBfloat16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  return static_cast<uint16_t>((bits + 0x7FFFu + (bits >> 16 & 1u)) >> 16);
}

[[nodiscard]] inline float widenBfloat16(uint16_t bits) { return std::bit_cast<float>(uint32_t{bits} << 16); }

// The float the bits of a bf16 or, with float16 (the default), an F16 value hold.
[[nodiscard]] inline float widenFloat16(uint16_t bits, bool float16 = true) {
  return float16 ? static_cast<float>(std::bit_cast<__fp16>(bits)) : widenBfloat16(bits);
}

} // namespace splash
