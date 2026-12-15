#pragma once

#include <cstdint>
#include <vector>

namespace splash::ops::ane_coordinate {
struct Capture final {
  bool complete = false;
  uint32_t hidden = 0, intermediate = 0, ane = 0, gpu = 0, rows = 0, commands = 0, evaluations = 0;
  float sign0 = 0, undoScale = 0;
  uint16_t rowScale = 0, stagedScale = 0, probeScale = 0;
  int8_t probeCode = 0;
  std::vector<int8_t> codes, stagedCodes;
  std::vector<uint16_t> leading, preJoin, joined, partial, tokenScale;
  std::vector<float> rank;
};
void reset();
const Capture &capture();
}
