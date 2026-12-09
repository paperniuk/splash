#pragma once

#if defined(__APPLE__)
#include <cstdint>
#include <mach/machine.h>
#include <sys/sysctl.h>
#endif

namespace splash::metal {

// The GPU generation for host-only work such as argument and GGUF header
// parsing, which can run before a Metal device is opened.
inline bool hostUsesApple7Or8() noexcept {
#if defined(__APPLE__)
  static const bool supported = [] {
    uint32_t family = 0;
    size_t size = sizeof(family);
    return sysctlbyname("hw.cpufamily", &family, &size, nullptr, 0) == 0 &&
           (family == CPUFAMILY_ARM_FIRESTORM_ICESTORM || family == CPUFAMILY_ARM_BLIZZARD_AVALANCHE);
  }();
  return supported;
#else
  return false;
#endif
}

} // namespace splash::metal
