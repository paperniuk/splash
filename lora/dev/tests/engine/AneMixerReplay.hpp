#pragma once

#include "metal/MetalBackend.hpp"
#include <cstdint>
#include <utility>
#include <vector>

namespace splash::model {
class AdapterExecutionView;
namespace mixer_replay {

// Histories are packed in tile order; each tile is (logical position, rows).
struct Record {
  metal::MetalBuffer input, residual, normalized, coldConvolution, coldRecurrent;
  metal::MetalBuffer handoffConvolution, handoffRecurrent;
  std::vector<std::pair<uint32_t, uint32_t>> tiles;
};
struct Trace {
  Record natural, crossed;
  const Record *gpu = nullptr;
  const AdapterExecutionView *expectedAdapter = nullptr;
};
extern Trace *active;

} // namespace mixer_replay
} // namespace splash::model
