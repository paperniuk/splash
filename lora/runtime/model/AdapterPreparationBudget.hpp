#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace splash::model {

// Tracks graph-owned temporary allocations through layer and streamed-expert
// dispatch boundaries. Host scratch belongs to one pair at a time.
class AdapterPreparationBudget final {
public:
  void nextLayer() noexcept { pending_ = 0; }
  void add(uint64_t gpu, uint64_t host, bool dispatch) {
    pending_ = checkedAdd(pending_, gpu);
    gpuPeak_ = std::max(gpuPeak_, pending_);
    hostPeak_ = std::max(hostPeak_, host);
    if (dispatch) pending_ = 0;
  }
  [[nodiscard]] uint64_t peak(uint64_t resident) const {
    return checkedAdd(checkedAdd(resident, gpuPeak_), hostPeak_);
  }
  [[nodiscard]] static uint64_t checkedAdd(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
      throw std::invalid_argument("adapter preparation size overflow");
    return a + b;
  }
private:
  uint64_t pending_ = 0, gpuPeak_ = 0, hostPeak_ = 0;
};
}
