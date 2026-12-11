#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct LoraParams {
  uint32_t input_width;
  uint32_t output_width;
  uint32_t output_stride;
  uint32_t output_column;
  uint32_t rank;
  float scale;
};
static_assert(sizeof(LoraParams) == 24);
