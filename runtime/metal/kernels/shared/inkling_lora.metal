#include "metal/abi/InklingLora.h"
#include <metal_stdlib>
using namespace metal;

// One simdgroup per dot product. The low-rank intermediate stays in fp32.
kernel void inkling_lora_down(device const bfloat *x [[buffer(0)]], device const half *a [[buffer(1)]],
                      device float *low [[buffer(2)]], constant InklingLoraParams &p [[buffer(3)]],
                      uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint k = group.x * 4 + sg;
  if (k >= p.rank) return;
  x += ulong(group.y) * p.input_width;
  a += ulong(k) * p.input_width;
  float v = 0;
  for (uint i = lane; i < p.input_width; i += 32) v = fma(float(x[i]), float(a[i]), v);
  v = simd_sum(v);
  if (!lane) low[ulong(group.y) * p.rank + k] = v;
}

kernel void inkling_lora_add(device const float *low [[buffer(0)]], device const half *b [[buffer(1)]],
                     device bfloat *output [[buffer(2)]], constant InklingLoraParams &p [[buffer(3)]],
                     uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const uint j = group.x * 4 + sg;
  if (j >= p.output_width) return;
  low += ulong(group.y) * p.rank;
  b += ulong(j) * p.rank;
  float v = 0;
  for (uint k = lane; k < p.rank; k += 32) v = fma(low[k], float(b[k]), v);
  v = simd_sum(v);
  if (!lane) {
    const ulong i = ulong(group.y) * p.output_stride + p.output_column + j;
    output[i] = bfloat(fma(p.scale, v, float(output[i])));
  }
}
