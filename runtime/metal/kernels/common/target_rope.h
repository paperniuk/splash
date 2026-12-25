#pragma once

#include <metal_stdlib>

using namespace metal;

// The cosine and sine of the target's RoPE: interleaved M-RoPE takes frequency `pair` on axis pair % 3; `scale` is
// YaRN's attention factor. Precise on Apple7/8, whose fast trigonometry errs at long contexts.
template <bool Precise>
inline float2 target_rope_pair(uint3 position, device const float *inverse_frequencies, uint pair,
                               float scale) {
  const float angle = float(position[pair % 3]) * inverse_frequencies[pair];
  if constexpr (Precise) {
    float c;
    const float s = precise::sincos(angle, c);
    return float2(c, s) * scale;
  } else {
    return float2(cos(angle), sin(angle)) * scale;
  }
}
