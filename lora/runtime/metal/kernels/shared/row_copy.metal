#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"

// One thread per copied value (ops::RowCopy).
kernel void copy_rows_bf16(device const bfloat *source [[buffer(0)]],
                           device bfloat *destination [[buffer(1)]],
                           constant RowCopyParams &p [[buffer(2)]],
                           uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride +
              p.destination_column + column] =
      source[ulong(p.source_row + row) * p.source_stride + p.source_column +
             column];
}

kernel void copy_rows_f32(device const float *source [[buffer(0)]],
                          device float *destination [[buffer(1)]],
                          constant RowCopyParams &p [[buffer(2)]],
                          uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride +
              p.destination_column + column] =
      source[ulong(p.source_row + row) * p.source_stride + p.source_column +
             column];
}

// Staging rows outside the live lane are zeroed so subsequent projections
// can execute at laneCap without reading another lane's values.
kernel void copy_lane_rows_bf16(device bfloat *packed [[buffer(0)]],
                                device bfloat *staged [[buffer(1)]],
                                device const SplashLaneRows *lanes [[buffer(2)]],
                                constant LaneRowCopyParams &p [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
  if (index >= p.laneCap * p.width) return;
  const uint row = index / p.width, column = index % p.width;
  const SplashLaneRows lane = lanes[p.lane];
  const bool live = row < lane.rows && lane.first < p.rows && row < p.rows - lane.first;
  if (p.gather) {
    staged[index] = live ? packed[ulong(lane.first + row) * p.stride + p.column + column] : bfloat(0);
  } else if (live) {
    packed[ulong(lane.first + row) * p.stride + p.column + column] = staged[index];
  }
}

kernel void gather_lane_tokens(device const uint *tokens [[buffer(0)]],
                               device uint *staged [[buffer(1)]],
                               device const SplashLaneRows *lanes [[buffer(2)]],
                               constant LaneTokenCopyParams &p [[buffer(3)]],
                               uint row [[thread_position_in_grid]]) {
  if (row >= p.laneCap) return;
  const SplashLaneRows lane = lanes[p.lane];
  staged[row] = row < lane.rows && lane.first < p.rows && row < p.rows - lane.first ? tokens[lane.first + row] : 0;
}

kernel void copy_lane_rows_f32(device float *packed [[buffer(0)]],
                               device float *staged [[buffer(1)]],
                               device const SplashLaneRows *lanes [[buffer(2)]],
                               constant LaneRowCopyParams &p [[buffer(3)]],
                               uint index [[thread_position_in_grid]]) {
  if (index >= p.laneCap * p.width) return;
  const uint row = index / p.width, column = index % p.width;
  const SplashLaneRows lane = lanes[p.lane];
  const bool live = row < lane.rows && lane.first < p.rows && row < p.rows - lane.first;
  if (p.gather) staged[index] = live ? packed[ulong(lane.first + row) * p.stride + p.column + column] : 0.0f;
  else if (live) packed[ulong(lane.first + row) * p.stride + p.column + column] = staged[index];
}
