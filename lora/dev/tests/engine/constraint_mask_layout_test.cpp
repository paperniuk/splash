#include "model/ConstraintMaskLayout.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>

int main() {
  using namespace splash::model;
  // Two 33-token request rows in a 65-token arena, including stale storage.
  const std::array<uint32_t, 4> source{1, 1, 2, 0};
  std::array<uint32_t, 9> destination;
  destination.fill(~0U);
  copyConstraintMaskRows(destination, source, 33, 65);
  assert((destination == std::array<uint32_t, 9>{1, 1, 0, 2, 0, 0, 0, 0, 0}));

  // Padding bits may arrive set, but never enable a larger lane's tokens.
  const std::array<uint32_t, 2> all{~0U, ~0U};
  assert(!validateConstraintMask(all, 33, 1, {}, false, {}));
  copyConstraintMaskRows(destination, all, 33, 65);
  assert((destination == std::array<uint32_t, 9>{~0U, 1, 0, 0, 0, 0, 0, 0, 0}));
  const std::array<uint32_t, 2> paddingOnly{0, ~1U};
  assert(validateConstraintMask(paddingOnly, 33, 1, {}, false, {}));
  assert(validateConstraintMask(all, 65, 1, {}, false, {}));
  assert(validateConstraintMask(all, 33, 1, 33, true, {}));
  assert(!validateConstraintMask(all, 33, 1, 32, true, {}));
  const std::array<uint32_t, 2> badForced{0, 33};
  assert(validateConstraintMask(all, 33, 1, {}, false, badForced));
  const std::array<uint32_t, 2> goodForced{0, 32};
  assert(!validateConstraintMask(all, 33, 1, {}, false, goodForced));

  admitConstraintVocabulary(destination, 33, 65);
  assert((destination == std::array<uint32_t, 9>{~0U, 1, 0, ~0U, 1, 0, ~0U, 1, 0}));
  admitConstraintVocabulary(destination, 65, 65);
  assert((destination == std::array<uint32_t, 9>{~0U, ~0U, 1, ~0U, ~0U, 1, ~0U, ~0U, 1}));
  std::cout << "constraint mask layout passed\n";
}
