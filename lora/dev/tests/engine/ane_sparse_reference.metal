#include "metal/abi/KernelABI.h"

// Both trailing impulses select normalized input 1. Feed only that coordinate
// to the native FP16 multiplication, in the last lane of the 32-wide tile.
struct SparseInputs { uint hidden, stride; float a; };
kernel void sparse_ane_inputs(device const bfloat *x [[buffer(0)]], device const half *scale [[buffer(1)]],
                              device half *gate [[buffer(2)]], device half *up [[buffer(3)]],
                              constant SparseInputs &p [[buffer(4)]],
                              uint lane [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const half v = lane == 31 ? half(float(x[t * p.hidden + 1]) * (64 * p.a) / float(scale[t])) : half(0);
  gate[lane * p.stride + t] = v;
  up[lane * p.stride + t] = v;
}

// The other impulse selects input 0 and updates only intermediate channel 0.
struct SparseLeading { uint hidden, width; float coefficient; };
kernel void sparse_ane_leading(device const bfloat *x [[buffer(0)]], device bfloat *gate [[buffer(1)]],
                               device bfloat *up [[buffer(2)]], constant SparseLeading &p [[buffer(3)]],
                               uint t [[thread_position_in_grid]]) {
  const uint i = t * p.width;
  const float d = float(x[t * p.hidden]) * p.coefficient;
  gate[i] = bfloat(float(gate[i]) + d);
  up[i] = bfloat(float(up[i]) + d);
}

// Native down products are channel-major: base, impulse, scale, then the
// same group for the separately quantized change in the intermediate.
struct SparseDown { uint hidden, stride; float a, b, undo; };
kernel void sparse_ane_down(device float *correction [[buffer(0)]], device const half *products [[buffer(1)]],
                            device const half *token [[buffer(2)]], device const bfloat *first [[buffer(3)]],
                            constant SparseDown &p [[buffer(4)]], uint2 ij [[thread_position_in_grid]]) {
  const uint t = ij.y, c = ij.x, i = t * p.hidden + c;
  float delta = 0;
  if (c == 0) delta = p.b * p.a * float(first[t]);
  if (c == 1) {
    const uint scaleRow = p.hidden + 32, group = scaleRow + 1;
    const device half *base = products + t, *change = base + group * p.stride;
    const uint impulse = (scaleRow - 1) * p.stride;
    // Restore the two independently scaled products before summing them.
    const float x = float(token[t]);
    const float h = float(base[impulse]) * float(base[scaleRow * p.stride]) * x;
    const float scale = float(change[scaleRow * p.stride]) * (128.0f / 127.0f) * x;
    delta = (h + float(change[impulse]) * scale) * p.undo * p.b;
  }
  correction[i] = delta;
}
