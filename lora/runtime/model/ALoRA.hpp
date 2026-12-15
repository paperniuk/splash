#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>

namespace splash::model {

// PEFT activates from the beginning of the last complete invocation sequence
// in the input. The caller keeps this boundary fixed for the request's cache
// and subsequent generated tokens.
[[nodiscard]] inline std::optional<uint32_t>
aloraActivation(std::span<const uint32_t> prompt,
                std::span<const uint32_t> invocation) noexcept {
  if (invocation.empty() || invocation.size() > prompt.size()) return std::nullopt;
  for (size_t start = prompt.size() - invocation.size() + 1; start-- > 0;)
    if (std::equal(invocation.begin(), invocation.end(), prompt.begin() + start))
      return static_cast<uint32_t>(start);
  return std::nullopt;
}

} // namespace splash::model
