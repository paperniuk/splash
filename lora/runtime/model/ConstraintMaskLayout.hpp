#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace splash::model {

inline uint32_t constraintMaskWords(uint32_t vocabulary) {
  return static_cast<uint32_t>((uint64_t{vocabulary} + 31) / 32);
}

inline std::optional<std::string>
validateConstraintMask(std::span<const uint32_t> words, uint32_t vocabulary,
                       uint32_t rows, std::optional<uint32_t> anchor,
                       bool verify, std::span<const uint32_t> forced) {
  const uint32_t stride = constraintMaskWords(vocabulary);
  if (!stride || !rows || words.size() != uint64_t{rows} * stride)
    return "token mask has the wrong word count";
  for (uint32_t row = 0; row < rows; ++row) {
    auto begin = words.begin() + uint64_t{row} * stride;
    const uint32_t validLast = vocabulary % 32 ? (1U << (vocabulary % 32)) - 1 : ~0U;
    if (!(begin[stride - 1] & validLast) &&
        std::none_of(begin, begin + stride - 1, [](uint32_t word) { return word != 0; }))
      return "token mask row permits no vocabulary token";
  }
  if (verify && (!anchor || *anchor >= vocabulary ||
                 !(words[*anchor / 32] & (1U << (*anchor % 32)))))
    return "verify mask is not synchronized to the pending anchor";
  for (size_t at = 0; at < forced.size(); at += 2)
    if (at + 1 == forced.size() || forced[at] >= rows ||
        (at && forced[at] < forced[at - 2]) || forced[at + 1] >= vocabulary)
      return "forced tokens are not a mask row's tokens of the vocabulary in row order";
  return std::nullopt;
}

// Copy request-owned mask rows to a decode lane.
inline void copyConstraintMaskRows(std::span<uint32_t> destination,
                                   std::span<const uint32_t> source,
                                   uint32_t requestVocabulary,
                                   uint32_t arenaVocabulary) {
  const uint32_t sourceStride = constraintMaskWords(requestVocabulary);
  const uint32_t destinationStride = constraintMaskWords(arenaVocabulary);
  if (!sourceStride || requestVocabulary > arenaVocabulary ||
      source.size() % sourceStride || destination.size() % destinationStride ||
      source.size() / sourceStride > destination.size() / destinationStride)
    throw std::invalid_argument("constraint mask exceeds decode arena");
  std::ranges::fill(destination, 0U);
  for (size_t row = 0; row < source.size() / sourceStride; ++row) {
    std::copy_n(source.begin() + row * sourceStride, sourceStride,
                destination.begin() + row * destinationStride);
    if (requestVocabulary % 32)
      destination[row * destinationStride + sourceStride - 1] &=
          (1U << (requestVocabulary % 32)) - 1;
  }
}

inline void admitConstraintVocabulary(std::span<uint32_t> destination,
                                      uint32_t requestVocabulary,
                                      uint32_t arenaVocabulary) {
  const uint32_t stride = constraintMaskWords(arenaVocabulary);
  const uint32_t words = constraintMaskWords(requestVocabulary);
  if (!words || requestVocabulary > arenaVocabulary || destination.size() % stride)
    throw std::invalid_argument("constraint vocabulary exceeds decode arena");
  std::ranges::fill(destination, 0U);
  for (size_t row = 0; row < destination.size() / stride; ++row) {
    std::fill_n(destination.begin() + row * stride, words, ~0U);
    if (requestVocabulary % 32)
      destination[row * stride + words - 1] = (1U << (requestVocabulary % 32)) - 1;
  }
}

} // namespace splash::model
