#pragma once

#include <cstdint>
#include <string>

namespace splash::engine {

struct AdapterResidentSnapshot final {
  std::string path;
  std::string versionId;
  uint64_t residentBytes = 0;
  bool selected = false;
  bool inUse = false;
};

} // namespace splash::engine
