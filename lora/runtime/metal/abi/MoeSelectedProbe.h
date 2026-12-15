#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct MoeSelectedProbeParams {
  uint32_t tokenRow;
  uint32_t routesPerToken;
  uint32_t width;
  uint32_t enabled;
};
static_assert(sizeof(MoeSelectedProbeParams) == 16, "selected MoE probe parameter layout changed");
