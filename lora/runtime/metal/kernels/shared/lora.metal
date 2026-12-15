#include "metal/abi/KernelABI.h"
#include "metal/abi/LoRA.h"
#include "metal/abi/MoE.h"
#include "metal/abi/VerifyTree.h"
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_staged.h"
#include "metal/kernels/common/gguf_embedding_formats.h"
#include "metal/kernels/common/activation.h"
#if MOE_SELECTED_PROBE
#include "metal/abi/MoeSelectedProbe.h"

kernel void moe_selected_gather(device const bfloat *input [[buffer(0)]],
                                device const uint *routeRows [[buffer(1)]],
                                device bfloat *output [[buffer(2)]],
                                constant MoeSelectedProbeParams &p [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
  if (!p.enabled || index >= p.routesPerToken * p.width) return;
  const uint grouped = routeRows[p.tokenRow * p.routesPerToken + index / p.width];
  if (grouped != ~0u) output[index] = input[ulong(grouped) * p.width + index % p.width];
}

inline void moe_selected_down_store(device float *capture, constant MoeSelectedProbeParams &probe,
                                    device const uint *routes, uint grouped, uint column,
                                    uint plane, float value) {
  if (!probe.enabled || column >= probe.width) return;
  const uint route = routes[grouped];
  if (route == ~0u || route / probe.routesPerToken != probe.tokenRow) return;
  const ulong size = ulong(probe.routesPerToken) * probe.width;
  capture[plane * size + ulong(route % probe.routesPerToken) * probe.width + column] = value;
}
#endif

template <class F> struct DoraNative;
#define DORA_NATIVE_TOKEN(token, Native) struct DoraNativeToken_##token { using type = Native; };
GGUF_EMBEDDING_FORMATS(DORA_NATIVE_TOKEN)
#undef DORA_NATIVE_TOKEN
#define DORA_NATIVE_BIND(F, token) template <> struct DoraNative<F> { using type = typename DoraNativeToken_##token::type; };
QUANT_FORMATS(DORA_NATIVE_BIND)
#undef DORA_NATIVE_BIND

inline float lora_value(device const uchar *data, ulong index, uint type) {
  if (type == 0) return float(reinterpret_cast<device const float *>(data)[index]);
  if (type == 1) return float(reinterpret_cast<device const bfloat *>(data)[index]);
  return float(reinterpret_cast<device const half *>(data)[index]);
}

kernel void lora_arrow_down(device const bfloat *input [[buffer(0)]],
                            device const float *a [[buffer(1)]],
                            device const float *prototypes [[buffer(2)]],
                            device float *scratch [[buffer(3)]],
                            constant LoRAArrowParams &p [[buffer(4)]],
                            uint index [[thread_position_in_grid]]) {
  const uint valuesPerTask = p.rank + 1;
  if (index >= p.rows * p.taskCount * valuesPerTask) return;
  const uint value = index % valuesPerTask;
  const uint task = index / valuesPerTask % p.taskCount;
  const uint row = index / valuesPerTask / p.taskCount;
  device const float *factor = value == p.rank ?
      prototypes + ulong(task) * p.inputSize :
      a + (ulong(task) * p.rank + value) * p.inputSize;
  device const bfloat *x = input + ulong(row + p.rowOffset) * p.inputStride;
  float dot = 0.0f;
  for (uint k = 0; k < p.inputSize; ++k) {
    uint physical = k;
    if (p.gdnHeadDimension) {
      const uint head = k / p.gdnHeadDimension;
      const uint headsPerKey = p.gdnValueHeads / p.gdnKeyHeads;
      const uint tiled = (head % headsPerKey) * p.gdnKeyHeads + head / headsPerKey;
      physical = tiled * p.gdnHeadDimension + k % p.gdnHeadDimension;
    }
    dot += float(x[physical]) * factor[k];
  }
  scratch[index] = value == p.rank ? abs(dot) : dot;
}

kernel void lora_arrow_up(device const float *scratch [[buffer(0)]],
                          device const float *b [[buffer(1)]],
                          device bfloat *output [[buffer(2)]],
                          constant LoRAArrowParams &p [[buffer(3)]],
                          uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.outputSize) return;
  const uint row = index / p.outputSize, column = index % p.outputSize;
  const uint stride = p.rank + 1;
  uint selected = 0;
  float best[LORA_ARROW_MAX_TASKS];
  uint owners[LORA_ARROW_MAX_TASKS];
  for (uint n = 0; n < p.topK; ++n) {
    float maximum = -INFINITY;
    uint owner = p.taskCount;
    for (uint task = 0; task < p.taskCount; ++task) {
      const float score = scratch[(ulong(row) * p.taskCount + task) * stride + p.rank];
      if (!(selected & (1u << task)) && score > maximum) {
        maximum = score;
        owner = task;
      }
    }
    if (owner == p.taskCount) return;
    selected |= 1u << owner;
    best[n] = maximum;
    owners[n] = owner;
  }
  float denominator = 0.0f;
  for (uint n = 0; n < p.topK; ++n)
    denominator += exp((best[n] - best[0]) / p.temperature);
  float delta = 0.0f;
  for (uint n = 0; n < p.topK; ++n) {
    const uint task = owners[n];
    const float coefficient = exp((best[n] - best[0]) / p.temperature) / denominator;
    device const float *rankValues = scratch + (ulong(row) * p.taskCount + task) * stride;
    device const float *columns = b + (ulong(task) * p.outputSize + column) * p.rank;
    float projected = 0.0f;
    for (uint r = 0; r < p.rank; ++r)
      projected += columns[r] * rankValues[r];
    delta += coefficient * p.scale[task] * projected;
  }
  const ulong at = ulong(row + p.rowOffset) * p.outputStride + p.outputOffset + column;
  output[at] = bfloat(float(output[at]) + delta);
}

kernel void lora_arrow_up_f32(device const float *scratch [[buffer(0)]],
                              device const float *b [[buffer(1)]],
                              device float *output [[buffer(2)]],
                              constant LoRAArrowParams &p [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.outputSize) return;
  const uint row = index / p.outputSize, column = index % p.outputSize;
  const uint stride = p.rank + 1;
  uint selected = 0;
  float best[LORA_ARROW_MAX_TASKS];
  uint owners[LORA_ARROW_MAX_TASKS];
  for (uint n = 0; n < p.topK; ++n) {
    float maximum = -INFINITY;
    uint owner = p.taskCount;
    for (uint task = 0; task < p.taskCount; ++task) {
      const float score = scratch[(ulong(row) * p.taskCount + task) * stride + p.rank];
      if (!(selected & (1u << task)) && score > maximum) {
        maximum = score;
        owner = task;
      }
    }
    if (owner == p.taskCount) return;
    selected |= 1u << owner;
    best[n] = maximum;
    owners[n] = owner;
  }
  float denominator = 0.0f;
  for (uint n = 0; n < p.topK; ++n)
    denominator += exp((best[n] - best[0]) / p.temperature);
  float delta = 0.0f;
  for (uint n = 0; n < p.topK; ++n) {
    const uint task = owners[n];
    const float coefficient = exp((best[n] - best[0]) / p.temperature) / denominator;
    device const float *rankValues = scratch + (ulong(row) * p.taskCount + task) * stride;
    device const float *columns = b + (ulong(task) * p.outputSize + column) * p.rank;
    float projected = 0.0f;
    for (uint r = 0; r < p.rank; ++r)
      projected += columns[r] * rankValues[r];
    delta += coefficient * p.scale[task] * projected;
  }
  const ulong at = ulong(row + p.rowOffset) * p.outputStride + p.outputOffset + column;
  output[at] += delta;
}

template <class Native>
inline float moe_full_native_dot(device const bfloat *input, device const uchar *row,
                                 uint input_offset, uint count) {
  float sum = 0.0f;
  for (uint k = 0; k < count; ++k) {
    const uint index = k + input_offset;
    sum += float(input[k]) * Native::decode(
        row + ulong(index / Native::Weights) * Native::Bytes, index);
  }
  return sum;
}

inline float moe_full_dot(device const bfloat *input, device const uchar *row,
                          uint input_offset, uint count, uint type) {
  if (type >= 4) {
    switch (type - 4) {
#define MOE_FULL_FORMAT(F, token) \
      case F::Id: return moe_full_native_dot<typename DoraNative<F>::type>( \
          input, row, input_offset, count);
      QUANT_FORMATS(MOE_FULL_FORMAT)
#undef MOE_FULL_FORMAT
      default: return 0.0f;
    }
  }
  float sum = 0.0f;
  for (uint k = 0; k < count; ++k)
    sum += float(input[k]) * lora_value(row, k + input_offset, type);
  return sum;
}

// A full saved expert replaces the installed projection for its request row.
// The unchanged experts continue through the native GGUF tile. One live tile
// owns this dispatch, so no work is launched for the maximum expert grid.
kernel void moe_full_expert_rows(
    device const bfloat *input [[buffer(0)]],
    device const uint *grouped_routes [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]],
    device const MoeTileCount *tile_count [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    device const uchar *weights0 [[buffer(5)]],
    device const MoeFullExpertEntry *entries0 [[buffer(6)]],
    device const uchar *weights1 [[buffer(7)]],
    device const MoeFullExpertEntry *entries1 [[buffer(8)]],
    device const uchar *weights2 [[buffer(9)]],
    device const MoeFullExpertEntry *entries2 [[buffer(10)]],
    device const uchar *weights3 [[buffer(11)]],
    device const MoeFullExpertEntry *entries3 [[buffer(12)]],
    constant MoeFullExpertParams &p [[buffer(13)]],
    uint tile_id [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  if (tile_id >= tile_count->tiles) return;
  const MoeTileDescriptor tile = tiles[tile_id];
  const uint stride = p.experts + p.shared_slices;
  const uint table_index = p.projection * stride + tile.expert;
  for (uint local = 0; local < tile.rows; ++local) {
    const uint grouped = tile.first_row + local;
    const uint route = grouped_routes[grouped];
    if (route == ~0u) continue;
    const uint row = route / p.routes_per_row;
    device const uchar *weights = weights0;
    device const MoeFullExpertEntry *entries = entries0;
    uint owner = p.adapter_count;
    for (uint a = 0; a < p.adapter_count; ++a)
      if (row >= p.row_begin[a] && row < p.row_end[a]) { owner = a; break; }
    if (owner >= p.adapter_count) continue;
    if (owner == 1) { weights = weights1; entries = entries1; }
    else if (owner == 2) { weights = weights2; entries = entries2; }
    else if (owner == 3) { weights = weights3; entries = entries3; }
    const MoeFullExpertEntry entry = entries[table_index];
    if (entry.dtype == 3) continue;
    const uint input_row = p.projection == 2 ? grouped : row;
    for (uint column = thread_index; column < entry.output_size; column += 256) {
      const ulong row_bytes = entry.dtype >= 4 ?
          ulong(entry.row_stride / kQuantFormats[entry.dtype - 4].block_elements) *
              kQuantFormats[entry.dtype - 4].block_bytes :
          ulong(entry.row_stride) * (entry.dtype == 0 ? 4u : 2u);
      const ulong base = entry.offset_bytes + ulong(column) * row_bytes +
          (entry.dtype >= 4 ? 0 : ulong(entry.input_offset) * (entry.dtype == 0 ? 4u : 2u));
      const float sum = moe_full_dot(input + ulong(input_row) * p.input_size,
                                     weights + base, entry.dtype >= 4 ? entry.input_offset : 0,
                                     entry.input_size, entry.dtype);
      output[ulong(grouped) * p.output_size + column] = bfloat(sum);
    }
  }
}

// Compute replacement gate/up rows for consumption before SwiGLU.
kernel void moe_full_expert_precompute(
    device const bfloat *input [[buffer(0)]],
    device const uint *grouped_routes [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]],
    device const MoeTileCount *tile_count [[buffer(3)]],
    device const SplashLaneRows *lane_rows [[buffer(4)]],
    constant MoeFullExpertPrecomputeParams &p [[buffer(5)]],
    constant ulong *addresses [[buffer(6)]],
    uint tile_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  const uint first = p.tile_range == MOE_TILES_LOADED ? tile_count->resident : 0;
  const uint end = p.tile_range == MOE_TILES_RESIDENT ? tile_count->resident : tile_count->tiles;
  const uint tile_id = first + tile_index;
  if (tile_id >= end) return;
  const MoeTileDescriptor tile = tiles[tile_id];
  const uint table_index = p.projection * (p.experts + p.shared_slices) + tile.expert;
  for (uint local = 0; local < tile.rows; ++local) {
    const uint grouped = tile.first_row + local;
    const uint route = grouped_routes[grouped];
    if (route == ~0u) continue;
    const uint row = route / p.routes_per_row;
    uint owner = p.owner_count;
    for (uint a = 0; a < p.owner_count; ++a) {
      const uint begin = p.device_lanes ? lane_rows[a].first : p.row_begin[a];
      const uint count = p.device_lanes ? lane_rows[a].rows : p.row_end[a] - begin;
      if (row >= begin && row - begin < count) { owner = a; break; }
    }
    if (owner >= p.owner_count || !(p.present_mask & (1u << owner))) continue;
    device const uchar *weights = reinterpret_cast<device const uchar *>(addresses[3 * owner]);
    device const MoeFullExpertEntry *entries =
        reinterpret_cast<device const MoeFullExpertEntry *>(addresses[3 * owner + 1]);
    device bfloat *output = reinterpret_cast<device bfloat *>(addresses[3 * owner + 2]);
    const MoeFullExpertEntry entry = entries[table_index];
    if (entry.dtype == 3) continue;
    const uint input_row = p.grouped_input ? grouped : row;
    for (uint column = thread_index; column < entry.output_size; column += 256) {
      const ulong row_bytes = entry.dtype >= 4 ?
          ulong(entry.row_stride / kQuantFormats[entry.dtype - 4].block_elements) *
              kQuantFormats[entry.dtype - 4].block_bytes :
          ulong(entry.row_stride) * (entry.dtype == 0 ? 4u : 2u);
      const ulong base = entry.offset_bytes + ulong(column) * row_bytes +
          (entry.dtype >= 4 ? 0 : ulong(entry.input_offset) * (entry.dtype == 0 ? 4u : 2u));
      const float sum = moe_full_dot(input + ulong(input_row) * p.input_size,
                                     weights + base, entry.dtype >= 4 ? entry.input_offset : 0,
                                     entry.input_size, entry.dtype);
      output[(ulong(p.projection) * p.max_grouped_rows + grouped) * p.output_size + column] = bfloat(sum);
    }
  }
}

// Suppress the installed GGUF pass when every live row of a tile has a full
// saved matrix for that projection. Mixed tiles keep the native base tile;
// the full-row pass replaces only the adapter-owned rows afterward.
kernel void moe_full_expert_tile_mask(
    device MoeTileDescriptor *tiles [[buffer(0)]],
    device const MoeTileCount *tile_count [[buffer(1)]],
    device const uint *grouped_routes [[buffer(2)]],
    device const MoeFullExpertEntry *entries0 [[buffer(3)]],
    device const MoeFullExpertEntry *entries1 [[buffer(4)]],
    device const MoeFullExpertEntry *entries2 [[buffer(5)]],
    device const MoeFullExpertEntry *entries3 [[buffer(6)]],
    constant MoeFullExpertParams &p [[buffer(7)]],
    uint tile_id [[threadgroup_position_in_grid]]) {
  if (tile_id >= tile_count->tiles) return;
  MoeTileDescriptor tile = tiles[tile_id];
  const uint stride = p.experts + p.shared_slices;
  uint mask = 7;
  for (uint local = 0; local < tile.rows && mask; ++local) {
    const uint route = grouped_routes[tile.first_row + local];
    if (route == ~0u) { mask = 0; break; }
    const uint row = route / p.routes_per_row;
    device const MoeFullExpertEntry *entries = entries0;
    uint owner = p.adapter_count;
    for (uint a = 0; a < p.adapter_count; ++a)
      if (row >= p.row_begin[a] && row < p.row_end[a]) { owner = a; break; }
    if (owner >= p.adapter_count) { mask = 0; break; }
    if (owner == 1) entries = entries1;
    else if (owner == 2) entries = entries2;
    else if (owner == 3) entries = entries3;
    for (uint projection = 0; projection < 3; ++projection)
      if (entries[projection * stride + tile.expert].dtype == 3)
        mask &= ~(1u << projection);
  }
  tile.full_override_mask = mask;
  tiles[tile_id] = tile;
}

inline float lora_dora_delta(device const uchar *a, device const uchar *b,
                             device const uchar *bias,
                             device const float *biasBasis,
                             constant LoRADoraNormParams &p, uint row, uint input) {
  const uint physicalInput = input;
  if (p.gdnHeadDimension) {
    const uint physicalHead = input / p.gdnHeadDimension;
    const uint headsPerKey = p.gdnValueHeads / p.gdnKeyHeads;
    const uint logicalHead = (physicalHead % p.gdnKeyHeads) * headsPerKey + physicalHead / p.gdnKeyHeads;
    input = logicalHead * p.gdnHeadDimension + input % p.gdnHeadDimension;
  }
  const uint aBlocks = max(p.blockDiagonalA, 1u), bBlocks = max(p.blockDiagonalB, 1u);
  const uint aWidth = p.inputSize / aBlocks, bWidth = p.rank / bBlocks;
  const uint bBegin = bBlocks == 1 ? 0 : row / (p.outputSize / bBlocks) * bWidth;
  float delta = 0.0f;
  for (uint rank = bBegin; rank < bBegin + bWidth; ++rank) {
    const uint aBegin = aBlocks == 1 ? 0 : rank / (p.rank / aBlocks) * aWidth;
    if (input >= aBegin && input < aBegin + aWidth)
      delta += lora_value(b, ulong(row) * bWidth + rank - bBegin, p.bType) *
               lora_value(a, ulong(rank) * aWidth + input - aBegin, p.aType);
  }
  return delta + (p.hasBias ? lora_value(bias, row, p.biasType) *
      (p.rotatedBiasBasis ? biasBasis[physicalInput] : 1.0f) : 0.0f);
}

// A partial packed alpha/beta projection keeps the original packed weights.
kernel void lora_packed_projection(device const bfloat *input [[buffer(0)]],
                                   device uchar *base0 [[buffer(1)]],
                                   device uchar *base1 [[buffer(2)]],
                                   device uchar *meta [[buffer(3)]],
                                   device bfloat *output [[buffer(4)]],
                                   constant LoRAPackedProjectionParams &p [[buffer(5)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
  threadgroup half2 table[kQuantPairTableEntries];
  threadgroup float sums[128];
  float sum = 0.0f;
  quant_format_switch(p.format, [&](auto format) {
    using F = decltype(format);
    quant_pair_table<F, half2>(table, lane, 128);
    const uint groups = p.inputSize / 32, units = groups / F::MetaGroups;
    for (uint g = lane; g < groups; g += 128) {
      const uint row = p.firstOutput + group.x;
      const ulong weightAt = quant_tile_index(row, g, groups);
      const ulong metaAt = quant_tile_index(row, g / F::MetaGroups, units);
      const auto packed = F::load(base0 + weightAt * F::P0, base1 + weightAt * F::P1);
      const auto header = F::loadMeta(meta + metaAt * F::MetaBytes);
      dequant32_chunks<F>(packed, header, g % F::MetaGroups, table,
                          [&](ushort chunk, half4 lo, half4 hi) {
        for (uint i = 0; i < 4; ++i) {
          const uint k = g * 32 + chunk * 4 + i;
          sum += float(input[ulong(group.y) * p.inputSize + k]) * float(lo[i]);
          sum += float(input[ulong(group.y) * p.inputSize + k + 16]) * float(hi[i]);
        }
      });
    }
  });
  sums[lane] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 64; stride; stride >>= 1) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!lane) output[ulong(group.y) * p.outputSize + group.x] = bfloat(sums[0]);
}

kernel void lora_dora_norm(device uchar *base0 [[buffer(0)]],
                           device uchar *base1 [[buffer(1)]],
                           device uchar *meta [[buffer(2)]],
                           device const uchar *a [[buffer(3)]],
                           device const uchar *b [[buffer(4)]],
                           device const uchar *bias [[buffer(5)]],
                           device float *factor [[buffer(6)]],
                           device const float *biasBasis [[buffer(7)]],
                           constant LoRADoraNormParams &p [[buffer(8)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
  if (row >= p.outputSize) return;
  // Routed expert scales multiply the installed projection before LoRA.
  // This slot otherwise holds a rotation basis, which routed experts do not use.
  const float baseScale = p.hasExpertScale ? biasBasis[p.expertScaleIndex] : 1.0f;
  float squared = 0.0f;
  if (p.baseLayout < 2) {
    for (uint k = lane; k < p.inputSize; k += 128) {
      const ulong at = ulong(p.baseRowOffset + row) * p.inputSize + k;
      const float base = p.baseLayout == 0 ?
          reinterpret_cast<device const float *>(base0)[at] :
          float(reinterpret_cast<device const bfloat *>(base0)[at]);
      const float combined = baseScale * base + p.scale * lora_dora_delta(a, b, bias, biasBasis, p, row, k);
      squared += combined * combined;
    }
  } else if (p.baseLayout == 3) {
    quant_format_switch(p.baseFormat, [&](auto format) {
      using F = decltype(format);
      using Native = typename DoraNative<F>::type;
      const ulong rowBytes = ulong(p.inputSize / Native::Weights) * Native::Bytes;
      device const uchar *stored = base0 + ulong(p.baseRowOffset + row) * rowBytes;
      for (uint k = lane; k < p.inputSize; k += 128) {
        const float base = Native::decode(stored + ulong(k / Native::Weights) * Native::Bytes, k);
        const float combined = baseScale * base + p.scale * lora_dora_delta(a, b, bias, biasBasis, p, row, k);
        squared += combined * combined;
      }
    });
  } else {
    threadgroup half2 table[kQuantPairTableEntries];
    quant_format_switch(p.baseFormat, [&](auto format) {
      using F = decltype(format);
      quant_pair_table<F, half2>(table, lane, 128);
      const uint groups = p.inputSize / 32, units = groups / F::MetaGroups;
      for (uint group = lane; group < groups; group += 128) {
        const uint baseRow = p.baseRowOffset + row;
        const ulong weightAt = quant_tile_index(baseRow, group, groups);
        const ulong metaAt = quant_tile_index(baseRow, group / F::MetaGroups, units);
        const auto packed = F::load(base0 + weightAt * F::P0, base1 + weightAt * F::P1);
        const auto header = F::loadMeta(meta + metaAt * F::MetaBytes);
        dequant32_chunks<F>(packed, header, group % F::MetaGroups, table,
                           [&](ushort chunk, half4 lo, half4 hi) {
          const float4 lower = float4(lo), upper = float4(hi);
          for (uint i = 0; i < 4; ++i) {
            const uint k0 = group * 32 + chunk * 4 + i;
            const uint k1 = k0 + 16;
            const float v0 = baseScale * lower[i] + p.scale * lora_dora_delta(a, b, bias, biasBasis, p, row, k0);
            const float v1 = baseScale * upper[i] + p.scale * lora_dora_delta(a, b, bias, biasBasis, p, row, k1);
            squared += v0 * v0 + v1 * v1;
          }
        });
      }
    });
  }
  threadgroup float parts[128];
  parts[lane] = squared;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 64; stride; stride >>= 1) {
    if (lane < stride) parts[lane] += parts[lane + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0)
    factor[row] = parts[0] > 0.0f && (as_type<uint>(parts[0]) & 0x7f800000u) != 0x7f800000u
        ? factor[row] / sqrt(parts[0]) : as_type<float>(0x7fc00000u);
}

// FP32 accumulation for Ax. This first portable form favours correctness;
// its row/rank work can later be tiled without changing the ABI.
kernel void lora_down(device const bfloat *input [[buffer(0)]],
                      device const uchar *a [[buffer(1)]],
                      device float *scratch [[buffer(2)]],
                      constant LoRAParams &p [[buffer(3)]],
                      uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank) return;
  const uint row = index / p.rank, rank = index % p.rank;
  float sum = 0.0f;
  const uint aBlocks = max(p.blockDiagonalA, 1u);
  const uint pooled = p.qaloraGroupSize ? p.inputSize / p.qaloraGroupSize : p.inputSize;
  const uint aWidth = pooled / aBlocks;
  const uint aBegin = aBlocks == 1 ? 0 : rank / (p.rank / aBlocks) * aWidth;
  for (uint k = aBegin; k < aBegin + aWidth; ++k) {
    float inputValue = 0.0f;
    const uint groupSize = max(p.qaloraGroupSize, 1u);
    for (uint j = 0; j < groupSize; ++j) {
      const uint logical = k * groupSize + j;
      uint physical = logical;
      if (p.gdnHeadDimension) {
        const uint head = logical / p.gdnHeadDimension;
        const uint headsPerKey = p.gdnValueHeads / p.gdnKeyHeads;
        const uint tiled = (head % headsPerKey) * p.gdnKeyHeads + head / headsPerKey;
        physical = tiled * p.gdnHeadDimension + logical % p.gdnHeadDimension;
      }
      inputValue += float(input[ulong(row + p.rowOffset) * p.inputStride + physical]);
    }
    if (p.qaloraGroupSize) inputValue *= float(pooled) / float(groupSize);
    sum += inputValue *
           lora_value(a, ulong(rank) * aWidth + k - aBegin, p.aType);
  }
  scratch[index] = sum;
}

// Adds B(Ax) to its logical output slice before any caller's nonlinear or
// stateful operation. The base projection has already written `output`.
kernel void lora_up(device const float *scratch [[buffer(0)]],
                    device const uchar *b [[buffer(1)]],
                    device bfloat *output [[buffer(2)]],
                    device const uchar *bias [[buffer(3)]],
                    device const uchar *baseBias [[buffer(4)]],
                    device const float *doraFactor [[buffer(5)]],
                    constant LoRAParams &p [[buffer(6)]],
                    uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.outputSize) return;
  const uint row = index / p.outputSize, column = index % p.outputSize;
  float sum = 0.0f;
  const uint bBlocks = max(p.blockDiagonalB, 1u);
  const uint bWidth = p.rank / bBlocks;
  const uint bBegin = bBlocks == 1 ? 0 : column / (p.outputSize / bBlocks) * bWidth;
  for (uint r = bBegin; r < bBegin + bWidth; ++r)
    sum += lora_value(b, ulong(column) * bWidth + r - bBegin, p.bType) * scratch[ulong(row) * p.rank + r];
  if (p.hasBias) sum += lora_value(bias, column, p.biasType);
  const ulong at = ulong(row + p.rowOffset) * p.outputStride + p.outputOffset + column;
  float value = float(output[at]) + p.scale * sum;
  if (p.hasDora) value *= doraFactor[column];
  output[at] = bfloat(value +
                      (p.hasBaseBias ? lora_value(baseBias, column, p.baseBiasType) : 0.0f));
}

// One threadgroup owns a row: its threads split each A row, share the rank
// results, then update disjoint output columns. The bounded rank/width route
// avoids the intermediate scratch dispatch for common attention projections.
kernel void lora_fused(device const bfloat *input [[buffer(0)]],
                       device const uchar *a [[buffer(1)]],
                       device const uchar *b [[buffer(2)]],
                       device bfloat *output [[buffer(3)]],
                       device const uchar *bias [[buffer(4)]],
                       device const uchar *baseBias [[buffer(5)]],
                       device const float *doraFactor [[buffer(6)]],
                       constant LoRAParams &p [[buffer(7)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float partial[256];
  threadgroup float rankValue[32];
  const uint workers = 256 / p.rank;
  const uint rank = tid / workers;
  const uint worker = tid % workers;
  float sum = 0.0f;
  if (rank < p.rank) {
    const uint aBlocks = max(p.blockDiagonalA, 1u);
    const uint pooled = p.qaloraGroupSize ? p.inputSize / p.qaloraGroupSize : p.inputSize;
    const uint aWidth = pooled / aBlocks;
    const uint aBegin = aBlocks == 1 ? 0 : rank / (p.rank / aBlocks) * aWidth;
    const uint groupSize = max(p.qaloraGroupSize, 1u);
    for (uint k = aBegin + worker; k < aBegin + aWidth; k += workers) {
      float inputValue = 0.0f;
      for (uint j = 0; j < groupSize; ++j) {
        const uint logical = k * groupSize + j;
        uint physical = logical;
        if (p.gdnHeadDimension) {
          const uint head = logical / p.gdnHeadDimension;
          const uint headsPerKey = p.gdnValueHeads / p.gdnKeyHeads;
          const uint tiled = (head % headsPerKey) * p.gdnKeyHeads + head / headsPerKey;
          physical = tiled * p.gdnHeadDimension + logical % p.gdnHeadDimension;
        }
        inputValue += float(input[ulong(row + p.rowOffset) * p.inputStride + physical]);
      }
      if (p.qaloraGroupSize) inputValue *= float(pooled) / float(groupSize);
      sum += inputValue * lora_value(a, ulong(rank) * aWidth + k - aBegin, p.aType);
    }
  }
  partial[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (rank < p.rank && worker == 0) {
    float reduced = 0.0f;
    for (uint i = 0; i < workers; ++i) reduced += partial[rank * workers + i];
    rankValue[rank] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint column = tid; column < p.outputSize; column += 256) {
    const uint bBlocks = max(p.blockDiagonalB, 1u);
    const uint bWidth = p.rank / bBlocks;
    const uint bBegin = bBlocks == 1 ? 0 : column / (p.outputSize / bBlocks) * bWidth;
    float delta = 0.0f;
    for (uint r = bBegin; r < bBegin + bWidth; ++r)
      delta += lora_value(b, ulong(column) * bWidth + r - bBegin, p.bType) * rankValue[r];
    if (p.hasBias) delta += lora_value(bias, column, p.biasType);
    const ulong at = ulong(row + p.rowOffset) * p.outputStride + p.outputOffset + column;
    float value = float(output[at]) + p.scale * delta;
    if (p.hasDora) value *= doraFactor[column];
    output[at] = bfloat(value +
        (p.hasBaseBias ? lora_value(baseBias, column, p.baseBiasType) : 0.0f));
  }
}

kernel void lora_fused_f32(device const bfloat *input [[buffer(0)]],
                           device const uchar *a [[buffer(1)]],
                           device const uchar *b [[buffer(2)]],
                           device float *output [[buffer(3)]],
                           device const uchar *bias [[buffer(4)]],
                           device const uchar *baseBias [[buffer(5)]],
                           device const float *doraFactor [[buffer(6)]],
                           constant LoRAParams &p [[buffer(7)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float partial[256];
  threadgroup float rankValue[32];
  const uint workers = 256 / p.rank;
  const uint rank = tid / workers;
  const uint worker = tid % workers;
  float sum = 0.0f;
  if (rank < p.rank) {
    const uint aBlocks = max(p.blockDiagonalA, 1u);
    const uint pooled = p.qaloraGroupSize ? p.inputSize / p.qaloraGroupSize : p.inputSize;
    const uint aWidth = pooled / aBlocks;
    const uint aBegin = aBlocks == 1 ? 0 : rank / (p.rank / aBlocks) * aWidth;
    const uint groupSize = max(p.qaloraGroupSize, 1u);
    for (uint k = aBegin + worker; k < aBegin + aWidth; k += workers) {
      float inputValue = 0.0f;
      for (uint j = 0; j < groupSize; ++j) {
        const uint logical = k * groupSize + j;
        inputValue += float(input[ulong(row + p.rowOffset) * p.inputStride + logical]);
      }
      if (p.qaloraGroupSize) inputValue *= float(pooled) / float(groupSize);
      sum += inputValue * lora_value(a, ulong(rank) * aWidth + k - aBegin, p.aType);
    }
  }
  partial[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (rank < p.rank && worker == 0) {
    float reduced = 0.0f;
    for (uint i = 0; i < workers; ++i) reduced += partial[rank * workers + i];
    rankValue[rank] = reduced;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint column = tid; column < p.outputSize; column += 256) {
    const uint bBlocks = max(p.blockDiagonalB, 1u);
    const uint bWidth = p.rank / bBlocks;
    const uint bBegin = bBlocks == 1 ? 0 : column / (p.outputSize / bBlocks) * bWidth;
    float delta = 0.0f;
    for (uint r = bBegin; r < bBegin + bWidth; ++r)
      delta += lora_value(b, ulong(column) * bWidth + r - bBegin, p.bType) * rankValue[r];
    if (p.hasBias) delta += lora_value(bias, column, p.biasType);
    const ulong at = ulong(row + p.rowOffset) * p.outputStride + column;
    float value = output[at] + p.scale * delta;
    if (p.hasDora) value *= doraFactor[column];
    output[at] = value +
        (p.hasBaseBias ? lora_value(baseBias, column, p.baseBiasType) : 0.0f);
  }
}

kernel void lora_up_f32(device const float *scratch [[buffer(0)]],
                        device const uchar *b [[buffer(1)]],
                        device float *output [[buffer(2)]],
                        device const uchar *bias [[buffer(3)]],
                        device const uchar *baseBias [[buffer(4)]],
                        device const float *doraFactor [[buffer(5)]],
                        constant LoRAParams &p [[buffer(6)]],
                        uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.outputSize) return;
  const uint row = index / p.outputSize, column = index % p.outputSize;
  float sum = 0.0f;
  const uint bBlocks = max(p.blockDiagonalB, 1u);
  const uint bWidth = p.rank / bBlocks;
  const uint bBegin = bBlocks == 1 ? 0 : column / (p.outputSize / bBlocks) * bWidth;
  for (uint r = bBegin; r < bBegin + bWidth; ++r)
    sum += lora_value(b, ulong(column) * bWidth + r - bBegin, p.bType) * scratch[ulong(row) * p.rank + r];
  if (p.hasBias) sum += lora_value(bias, column, p.biasType);
  const ulong at = ulong(row + p.rowOffset) * p.outputStride + p.outputOffset + column;
  float value = output[at] + p.scale * sum;
  if (p.hasDora) value *= doraFactor[column];
  output[at] = value +
               (p.hasBaseBias ? lora_value(baseBias, column, p.baseBiasType) : 0.0f);
}

kernel void lora_embedding(device const uint *tokens [[buffer(0)]],
                           device const uchar *a [[buffer(1)]],
                           device const uchar *b [[buffer(2)]],
                           device bfloat *output [[buffer(3)]],
                           device const float *doraFactor [[buffer(4)]],
                           constant LoRAEmbeddingParams &p [[buffer(5)]],
                           uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.hidden) return;
  const uint row = p.rowOffset + index / p.hidden;
  const uint column = index % p.hidden;
  const uint token = tokens[row];
  if (token >= p.vocabulary) return;
  float sum = 0.0f;
  for (uint rank = 0; rank < p.rank; ++rank)
    sum += lora_value(a, ulong(token) * p.rank + rank, p.aType) *
           lora_value(b, ulong(rank) * p.hidden + column, p.bType);
  const ulong at = ulong(row) * p.hidden + column;
  float value = float(output[at]) + p.scale * sum;
  if (p.hasDoraColumn) value *= doraFactor[column];
  output[at] = bfloat(value);
}

kernel void lora_embedding_full(device const uint *tokens [[buffer(0)]],
                                device const uchar *weight [[buffer(1)]],
                                device bfloat *output [[buffer(2)]],
                                constant LoRAFullEmbeddingParams &p [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.hidden) return;
  uint token = tokens[index / p.hidden];
  if (token >= p.vocabulary) token = 0;
  output[index] = bfloat(lora_value(weight, ulong(token) * p.hidden + index % p.hidden, p.dtype));
}

kernel void lora_embedding_sparse(device const uint *tokens [[buffer(0)]],
                                  device const uchar *rows [[buffer(1)]],
                                  device const uint2 *tokenToRow [[buffer(2)]],
                                  device bfloat *output [[buffer(3)]],
                                  constant LoRASparseEmbeddingParams &p [[buffer(4)]],
                                  uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.hidden) return;
  const uint row = p.rowOffset + index / p.hidden;
  const uint token = tokens[row];
  uint lo = 0, hi = p.count;
  while (lo < hi) {
    const uint mid = lo + (hi - lo) / 2;
    if (tokenToRow[mid].x < token) lo = mid + 1;
    else hi = mid;
  }
  if (lo < p.count && tokenToRow[lo].x == token)
    output[ulong(row) * p.hidden + index % p.hidden] =
        bfloat(lora_value(rows, ulong(tokenToRow[lo].y) * p.hidden + index % p.hidden, p.dtype));
}

// A saved lm_head replaces the base projection for its request lane. Each
// SIMD group accumulates one vocabulary column from the full saved weight.
kernel void lora_head_full(device const bfloat *input [[buffer(0)]],
                           device const uchar *weight [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant LoRAFullEmbeddingParams &p [[buffer(3)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const uint column = group.x * 8 + tid / 32;
  if (column >= p.vocabulary || group.y >= p.rows) return;
  float sum = 0.0f;
  for (uint k = tid % 32; k < p.hidden; k += 32)
    sum += float(input[ulong(group.y) * p.hidden + k]) *
           lora_value(weight, ulong(column) * p.hidden + k, p.dtype);
  sum = simd_sum(sum);
  if ((tid & 31) == 0)
    output[ulong(group.y) * p.outputStride + column] = sum;
}

kernel void lora_head_tail(device float *output [[buffer(0)]],
                           constant LoRAHeadTailParams &p [[buffer(1)]],
                           uint index [[thread_position_in_grid]]) {
  const uint columns = p.vocabulary - p.firstUnwritten;
  if (index >= p.rows * columns) return;
  const uint row = index / columns, column = p.firstUnwritten + index % columns;
  output[ulong(row) * p.vocabulary + column] = -INFINITY;
}

kernel void lora_head_sparse(device const bfloat *input [[buffer(0)]],
                             device const uchar *rows [[buffer(1)]],
                             device const uint2 *tokenToRow [[buffer(2)]],
                             device float *output [[buffer(3)]],
                             constant LoRASparseHeadParams &p [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
  if (group.x >= p.count || group.y >= p.rows) return;
  const uint row = p.rowOffset + group.y;
  const uint2 selected = tokenToRow[group.x];
  float sum = 0.0f;
  for (uint k = lane; k < p.hidden; k += 32)
    sum += float(input[ulong(row) * p.hidden + k]) *
           lora_value(rows, ulong(selected.y) * p.hidden + k, p.dtype);
  sum = simd_sum(sum);
  if (lane == 0)
    output[ulong(row) * p.vocabulary + selected.x] = sum;
}

// PEFT's embedding DoRA uses one magnitude for each hidden dimension and
// norms that column over the whole vocabulary. Compute it once per adapter
// version; normal token gathers then use only one extra multiply.
kernel void lora_dora_embedding_column_norm(device const uchar *base [[buffer(0)]],
                                            device const uchar *a [[buffer(1)]],
                                            device const uchar *b [[buffer(2)]],
                                            device float *factor [[buffer(3)]],
                                            constant LoRADoraEmbeddingNormParams &p [[buffer(4)]],
                                            uint column [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_threadgroup]]) {
  if (column >= p.hidden) return;
  float squared = 0.0f;
  quant_format_switch(p.baseFormat, [&](auto format) {
    using F = decltype(format);
    using Native = typename DoraNative<F>::type;
    const ulong rowBytes = ulong(p.hidden / Native::Weights) * Native::Bytes;
    for (uint token = lane; token < p.vocabulary; token += 128) {
      const float weight = Native::decode(base + ulong(token) * rowBytes +
                                          ulong(column / Native::Weights) * Native::Bytes, column);
      float delta = 0.0f;
      for (uint rank = 0; rank < p.rank; ++rank)
        delta += lora_value(a, ulong(token) * p.rank + rank, p.aType) *
                 lora_value(b, ulong(rank) * p.hidden + column, p.bType);
      const float value = weight + p.scale * delta;
      squared += value * value;
    }
  });
  threadgroup float parts[128];
  parts[lane] = squared;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 64; stride; stride >>= 1) {
    if (lane < stride) parts[lane] += parts[lane + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0)
    factor[column] = parts[0] > 0.0f && (as_type<uint>(parts[0]) & 0x7f800000u) != 0x7f800000u
        ? factor[column] / sqrt(parts[0]) : as_type<float>(0x7fc00000u);
}

// MLX DoRA's embedding magnitude is per token. The norm is over that
// token's hidden row, so only gathered tokens need work at inference.
kernel void lora_embedding_dora_row(device const uint *tokens [[buffer(0)]],
                                    device const uchar *a [[buffer(1)]],
                                    device const uchar *b [[buffer(2)]],
                                    device bfloat *output [[buffer(3)]],
                                    device const float *magnitude [[buffer(4)]],
                                    constant LoRAEmbeddingParams &p [[buffer(5)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_threadgroup]]) {
  if (group >= p.rows) return;
  const uint row = p.rowOffset + group;
  const uint token = tokens[row];
  if (token >= p.vocabulary) return;
  float squared = 0.0f;
  for (uint column = lane; column < p.hidden; column += 128) {
    float delta = 0.0f;
    for (uint rank = 0; rank < p.rank; ++rank)
      delta += lora_value(a, ulong(token) * p.rank + rank, p.aType) *
               lora_value(b, ulong(rank) * p.hidden + column, p.bType);
    const float value = float(output[ulong(row) * p.hidden + column]) + p.scale * delta;
    squared += value * value;
  }
  threadgroup float parts[128];
  parts[lane] = squared;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 64; stride; stride >>= 1) {
    if (lane < stride) parts[lane] += parts[lane + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float factor = magnitude[token] / sqrt(parts[0]);
  for (uint column = lane; column < p.hidden; column += 128) {
    float delta = 0.0f;
    for (uint rank = 0; rank < p.rank; ++rank)
      delta += lora_value(a, ulong(token) * p.rank + rank, p.aType) *
               lora_value(b, ulong(rank) * p.hidden + column, p.bType);
    const ulong at = ulong(row) * p.hidden + column;
    output[at] = bfloat((float(output[at]) + p.scale * delta) * factor);
  }
}

// Adapted FFN gate and up projections have both received their own deltas.
// Combine them only now, at the same boundary as the base SwiGLU epilogue.
kernel void lora_swiglu(device const bfloat *gate [[buffer(0)]],
                        device bfloat *up [[buffer(1)]],
                        constant uint &elements [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
  if (index >= elements) return;
  up[index] = bfloat(float(up[index]) * splash_silu(float(gate[index])));
}

// A saved float-row down projection has no fused residual epilogue. Its
// product is already in output; add the staged residual without replaying the
// installed-base projection.
kernel void lora_residual(device bfloat *output [[buffer(0)]],
                          device const bfloat *residual [[buffer(1)]],
                          constant uint &elements [[buffer(2)]],
                          uint index [[thread_position_in_grid]]) {
  if (index < elements) output[index] = bfloat(float(output[index]) + float(residual[index]));
}

kernel void lora_residual_f32(device const float *accumulator [[buffer(0)]],
                              device const bfloat *residual [[buffer(1)]],
                              device bfloat *output [[buffer(2)]],
                              constant uint &elements [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
  if (index < elements) output[index] = bfloat(accumulator[index] + float(residual[index]));
}

// Grouped MoE rows retain their logical expert in the tile descriptor and
// their source token in groupedRoutes. Neither physical expert slot nor
// streaming chunk address participates in adapter lookup.
inline float lora_expert_ax(device const bfloat *input, ulong inputAt,
                            device const uchar *weights, LoRAExpertEntry entry,
                            uint rank, uint inputSize) {
  const uint groupSize = max(entry.qaloraGroupSize, 1u);
  const uint pooled = inputSize / groupSize;
  const uint aBlocks = max(entry.blockDiagonalA, 1u);
  const uint aWidth = entry.aRowStride;
  const uint blockBegin = aBlocks == 1 ? 0 : rank / (entry.rank / aBlocks) * aWidth;
  const uint first = max(entry.aColumnOffset, blockBegin);
  const uint last = min(entry.aColumnOffset + pooled, blockBegin + aWidth);
  float sum = 0.0f;
  for (uint k = first; k < last; ++k) {
    float inputValue = 0.0f;
    for (uint j = 0; j < groupSize; ++j)
      inputValue += float(input[inputAt + (k - entry.aColumnOffset) * groupSize + j]);
    if (entry.qaloraGroupSize) inputValue *= float(entry.aRowStride) / float(groupSize);
    sum += inputValue * lora_value(weights + entry.aOffset,
        ulong(rank) * entry.aRowStride + k - blockBegin, entry.aType);
  }
  return sum;
}

// Prepare both rank products before the fused gate/up expert pass. Address
// table slots are indexed by request owner, while grouped rows remain unique
// even when multiple owners pin the same adapter version.
kernel void lora_expert_gate_up_ax(
    device const bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tileCount [[buffer(2)]],
    constant MoeLoraFuseParams &p [[buffer(3)]],
    constant ulong *addresses [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint tileIndex = moe_first_tile(tileCount, p.base.tiles) + group.y;
  if (tileIndex >= moe_end_tile(tileCount, p.base.tiles) || group.x >= 2) return;
  const MoeTileDescriptor tile = tiles[tileIndex];
  device const uint *routes = reinterpret_cast<device const uint *>(addresses[p.groupedRoutesAddress]);
  device const SplashLaneRows *laneRows = p.laneCount ?
      reinterpret_cast<device const SplashLaneRows *>(addresses[p.laneRowsAddress]) : nullptr;
  uint maxRank = 0;
  for (uint i = 0; i < p.ownerCount; ++i) maxRank = max(maxRank, p.rankStride[i]);
  if (!maxRank) return;
  for (uint local = lane; local < tile.rows * maxRank; local += 256) {
    const uint groupedRow = tile.first_row + local / maxRank;
    const uint rank = local % maxRank;
    if (groupedRow >= p.maxGroupedRows) continue;
    const uint sourceRow = routes[groupedRow] / p.base.routes_per_row;
    uint owner = p.ownerCount;
    if (p.laneCount) {
      for (uint i = 0; i < min(p.laneCount, p.ownerCount); ++i) {
        const SplashLaneRows rows = laneRows[i];
        if (sourceRow >= rows.first && sourceRow - rows.first < rows.rows) {
          owner = i;
          break;
        }
      }
    } else {
      for (uint i = 0; i < p.ownerCount; ++i) {
        if (sourceRow >= p.rowBegin[i] && sourceRow < p.rowEnd[i]) {
          owner = i;
          break;
        }
      }
    }
    if (owner == p.ownerCount || !(p.presentMask & (1u << owner)) || rank >= p.rankStride[owner]) continue;
    const uint base = p.ownerAddressBase + owner * 3;
    device const uchar *weights = reinterpret_cast<device const uchar *>(addresses[base]);
    device const LoRAExpertEntry *entries =
        reinterpret_cast<device const LoRAExpertEntry *>(addresses[base + 1]);
    device float *scratch = reinterpret_cast<device float *>(addresses[base + 2]);
    const LoRAExpertEntry entry = entries[group.x * (p.base.experts + p.sharedSlices) + tile.expert];
    if (rank >= entry.rank) continue;
    const ulong inputAt = ulong(p.sourceInputRows ? sourceRow : groupedRow) * p.base.input_size;
    const ulong scratchAt = (ulong(group.x) * p.maxGroupedRows + groupedRow) * p.rankStride[owner] + rank;
    scratch[scratchAt] = lora_expert_ax(input, inputAt, weights, entry, rank, p.base.input_size);
  }
}

// Down projection uses the activated, grouped intermediate rows. Gate/up has
// finished by this point, so its first rank-scratch plane can be reused.
inline uint lora_fused_owner(uint grouped, constant MoeLoraFuseParams &p,
                             constant ulong *addresses) {
  device const uint *routes = reinterpret_cast<device const uint *>(addresses[p.groupedRoutesAddress]);
  const uint route = routes[grouped];
  if (route == ~0u) return p.ownerCount;
  const uint row = route / p.base.routes_per_row;
  if (p.laneCount) {
    device const SplashLaneRows *lanes =
        reinterpret_cast<device const SplashLaneRows *>(addresses[p.laneRowsAddress]);
    for (uint i = 0; i < min(p.laneCount, p.ownerCount); ++i)
      if (row >= lanes[i].first && row - lanes[i].first < lanes[i].rows) return i;
  } else {
    for (uint i = 0; i < p.ownerCount; ++i)
      if (row >= p.rowBegin[i] && row < p.rowEnd[i]) return i;
  }
  return p.ownerCount;
}

kernel void lora_expert_down_ax_fused(
    device const bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tileCount [[buffer(2)]],
    constant MoeLoraFuseParams &p [[buffer(3)]],
    constant ulong *addresses [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint tileIndex = moe_first_tile(tileCount, p.base.tiles) + group.y;
  if (tileIndex >= moe_end_tile(tileCount, p.base.tiles)) return;
  const MoeTileDescriptor tile = tiles[tileIndex];
  uint maxRank = 0;
  for (uint i = 0; i < p.ownerCount; ++i) maxRank = max(maxRank, p.rankStride[i]);
  if (!maxRank) return;
  for (uint local = lane; local < tile.rows * maxRank; local += 256) {
    const uint grouped = tile.first_row + local / maxRank;
    const uint rank = local % maxRank;
    if (grouped >= p.maxGroupedRows) continue;
    const uint owner = lora_fused_owner(grouped, p, addresses);
    if (owner == p.ownerCount || !(p.presentMask & (1u << owner)) || rank >= p.rankStride[owner]) continue;
    const uint base = p.ownerAddressBase + owner * 3;
    device const uchar *weights = reinterpret_cast<device const uchar *>(addresses[base]);
    device const LoRAExpertEntry *entries = reinterpret_cast<device const LoRAExpertEntry *>(addresses[base + 1]);
    device float *scratch = reinterpret_cast<device float *>(addresses[base + 2]);
    const LoRAExpertEntry entry = entries[2 * (p.base.experts + p.sharedSlices) + tile.expert];
    if (rank < entry.rank)
      scratch[ulong(grouped) * p.rankStride[owner] + rank] =
          lora_expert_ax(input, ulong(grouped) * p.base.output_size, weights, entry, rank, p.base.output_size);
  }
}

kernel void lora_expert_down_apply_fused(
    device const bfloat *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tileCount [[buffer(3)]],
    constant MoeLoraFuseParams &p [[buffer(4)]], constant ulong *addresses [[buffer(5)]],
#if MOE_SELECTED_PROBE
    device float *selected_capture [[buffer(6)]],
    constant MoeSelectedProbeParams &selected_params [[buffer(7)]],
#endif
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint tileIndex = moe_first_tile(tileCount, p.base.tiles) + group.y;
  if (tileIndex >= moe_end_tile(tileCount, p.base.tiles)) return;
  const MoeTileDescriptor tile = tiles[tileIndex];
  const uint hidden = p.base.input_size;
  for (uint local = lane; local < tile.rows * hidden; local += 256) {
    const uint grouped = tile.first_row + local / hidden, column = local % hidden;
    if (grouped >= p.maxGroupedRows) continue;
    const uint owner = lora_fused_owner(grouped, p, addresses);
    if (owner == p.ownerCount) continue;
    const uint table = 2 * (p.base.experts + p.sharedSlices) + tile.expert;
    const ulong outAt = ulong(grouped) * hidden + column;
#if MOE_SELECTED_PROBE
    device const uint *selected_routes = reinterpret_cast<device const uint *>(addresses[p.groupedRoutesAddress]);
    moe_selected_down_store(selected_capture, selected_params, selected_routes, grouped, column, 0,
                            float(output[outAt]));
#endif
    if (p.fullPresentMask & (1u << owner)) {
      const uint base = p.fullAddressBase + owner * 3;
      device const uchar *weights = reinterpret_cast<device const uchar *>(addresses[base]);
      device const MoeFullExpertEntry *entries = reinterpret_cast<device const MoeFullExpertEntry *>(addresses[base + 1]);
      const MoeFullExpertEntry entry = entries[table];
      if (entry.dtype != 3 && column < entry.output_size) {
        const ulong rowBytes = entry.dtype >= 4 ?
            ulong(entry.row_stride / kQuantFormats[entry.dtype - 4].block_elements) * kQuantFormats[entry.dtype - 4].block_bytes :
            ulong(entry.row_stride) * (entry.dtype == 0 ? 4u : 2u);
        const ulong offset = entry.offset_bytes + ulong(column) * rowBytes +
            (entry.dtype >= 4 ? 0 : ulong(entry.input_offset) * (entry.dtype == 0 ? 4u : 2u));
        output[outAt] = bfloat(moe_full_dot(input + ulong(grouped) * p.base.output_size,
            weights + offset, entry.dtype >= 4 ? entry.input_offset : 0, entry.input_size, entry.dtype));
#if MOE_SELECTED_PROBE
        moe_selected_down_store(selected_capture, selected_params, selected_routes, grouped, column, 1,
                                float(output[outAt]));
#endif
        continue;
      }
    }
    if (!(p.presentMask & (1u << owner))) continue;
    const uint base = p.ownerAddressBase + owner * 3;
    device const uchar *weights = reinterpret_cast<device const uchar *>(addresses[base]);
    device const LoRAExpertEntry *entries = reinterpret_cast<device const LoRAExpertEntry *>(addresses[base + 1]);
    device const float *scratch = reinterpret_cast<device const float *>(addresses[base + 2]);
    const LoRAExpertEntry entry = entries[table];
    if (!entry.rank && !entry.hasBias && !entry.hasBaseBias && !entry.hasDora) {
#if MOE_SELECTED_PROBE
      moe_selected_down_store(selected_capture, selected_params, selected_routes, grouped, column, 1,
                              float(output[outAt]));
#endif
      continue;
    }
    float sum = 0.0f;
    const uint blocks = max(entry.blockDiagonalB, 1u), width = entry.rank / blocks;
    const uint begin = blocks == 1 ? 0 : column / (hidden / blocks) * width;
    for (uint r = begin; r < begin + width; ++r)
      sum += lora_value(weights + entry.bOffset, ulong(column) * entry.bRowStride + r - begin, entry.bType) *
             scratch[ulong(grouped) * p.rankStride[owner] + r];
    if (entry.hasBias) sum += lora_value(weights + entry.biasOffset, column, entry.biasType);
    float value = float(output[outAt]) + entry.scale * sum;
    if (entry.hasDora) value *= reinterpret_cast<device const float *>(weights + entry.doraFactorOffset)[column];
    if (entry.hasBaseBias) value += lora_value(weights + entry.baseBiasOffset, column, entry.baseBiasType);
    output[outAt] = bfloat(value);
#if MOE_SELECTED_PROBE
    moe_selected_down_store(selected_capture, selected_params, selected_routes, grouped, column, 1,
                            float(output[outAt]));
#endif
  }
}

kernel void lora_expert_down(device const bfloat *input [[buffer(0)]],
                             device const MoeTileDescriptor *tiles [[buffer(1)]],
                             device const MoeTileCount *count [[buffer(2)]],
                             device const uint *groupedRoutes [[buffer(3)]],
                             device const uchar *weights [[buffer(4)]],
                             device const LoRAExpertEntry *entries [[buffer(5)]],
                             device float *scratch [[buffer(6)]],
                             constant LoRAExpertParams &p [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
  const uint tile = group.y;
  if (tile >= count->tiles) return;
  const uint expert = tiles[tile].expert;
  const LoRAExpertEntry entry = entries[p.projection * (p.experts + p.sharedSlices) + expert];
  if (!entry.rank) return;
  for (uint local = lane; local < tiles[tile].rows * entry.rank; local += 256) {
    const uint row = tiles[tile].first_row + local / entry.rank;
    const uint rank = local % entry.rank;
    const uint sourceRow = groupedRoutes[row] / p.routesPerRow;
    if (sourceRow < p.rowBegin || sourceRow >= p.rowEnd) continue;
    const ulong inputAt = ulong(p.sourceInputRows ? sourceRow : row) * p.inputSize;
    scratch[ulong(row) * p.maxRank + rank] =
        lora_expert_ax(input, inputAt, weights, entry, rank, p.inputSize);
  }
}

kernel void lora_expert_up(device const float *scratch [[buffer(0)]],
                           device const MoeTileDescriptor *tiles [[buffer(1)]],
                           device const MoeTileCount *count [[buffer(2)]],
                           device const uint *groupedRoutes [[buffer(3)]],
                           device const uchar *weights [[buffer(4)]],
                           device const LoRAExpertEntry *entries [[buffer(5)]],
                           device bfloat *output [[buffer(6)]],
                           constant LoRAExpertParams &p [[buffer(7)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
  const uint tile = group.y;
  if (tile >= count->tiles) return;
  const uint expert = tiles[tile].expert;
  const LoRAExpertEntry entry = entries[p.projection * (p.experts + p.sharedSlices) + expert];
  if (!entry.rank && !entry.hasBaseBias) return;
  for (uint local = lane; local < tiles[tile].rows * p.outputSize; local += 256) {
    const uint row = tiles[tile].first_row + local / p.outputSize;
    const uint column = local % p.outputSize;
    const uint sourceRow = groupedRoutes[row] / p.routesPerRow;
    if (sourceRow < p.rowBegin || sourceRow >= p.rowEnd) continue;
    float sum = 0.0f;
    const uint bBlocks = max(entry.blockDiagonalB, 1u);
    const uint bWidth = entry.rank / bBlocks;
    const uint sharedSlice = expert >= p.experts && p.projection != 2 ? expert - p.experts : 0;
    const uint outputWidth = expert >= p.experts && p.projection != 2 ? p.outputSize * p.sharedSlices : p.outputSize;
    const uint bBegin = bBlocks == 1 ? 0 : (sharedSlice * p.outputSize + column) / (outputWidth / bBlocks) * bWidth;
    for (uint r = bBegin; r < bBegin + bWidth; ++r)
      sum += lora_value(weights + entry.bOffset, ulong(column) * entry.bRowStride + r - bBegin, entry.bType) *
             scratch[ulong(row) * p.maxRank + r];
    if (entry.hasBias) sum += lora_value(weights + entry.biasOffset, column, entry.biasType);
    const ulong at = ulong(row) * p.outputSize + column;
    float value = float(output[at]) + entry.scale * sum;
    if (entry.hasDora) value *= reinterpret_cast<device const float *>(weights + entry.doraFactorOffset)[column];
    output[at] = bfloat(value +
                        (entry.hasBaseBias ? lora_value(weights + entry.baseBiasOffset, column, entry.baseBiasType) : 0.0f));
  }
}

inline uint lora_route_owner(uint row, constant LoRAExpertBatchParams &p) {
  for (uint i = 0; i < p.adapterCount; ++i)
    if (row >= p.rowBegin[i] && row < p.rowEnd[i]) return i;
  return p.adapterCount;
}

// The four bound triplets avoid an address-table allocation per MoE layer.
// A grouped tile can contain routes from different requests, so ownership is
// selected per route row rather than per tile.
kernel void lora_expert_down_batch(
    device const bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const MoeTileCount *count [[buffer(2)]],
    device const uint *groupedRoutes [[buffer(3)]],
    device const uchar *w0 [[buffer(4)]], device const LoRAExpertEntry *e0 [[buffer(5)]],
    device float *s0 [[buffer(6)]],
    device const uchar *w1 [[buffer(7)]], device const LoRAExpertEntry *e1 [[buffer(8)]],
    device float *s1 [[buffer(9)]],
    device const uchar *w2 [[buffer(10)]], device const LoRAExpertEntry *e2 [[buffer(11)]],
    device float *s2 [[buffer(12)]],
    device const uchar *w3 [[buffer(13)]], device const LoRAExpertEntry *e3 [[buffer(14)]],
    device float *s3 [[buffer(15)]],
    constant LoRAExpertBatchParams &p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint tile = group.y;
  if (tile >= count->tiles) return;
  const uint expert = tiles[tile].expert;
  for (uint local = lane; local < tiles[tile].rows * p.maxRank; local += 256) {
    const uint row = tiles[tile].first_row + local / p.maxRank;
    const uint rank = local % p.maxRank;
    const uint sourceRow = groupedRoutes[row] / p.routesPerRow;
    const uint owner = lora_route_owner(sourceRow, p);
    if (owner == p.adapterCount) continue;
    device const uchar *weights = owner == 0 ? w0 : owner == 1 ? w1 : owner == 2 ? w2 : w3;
    device const LoRAExpertEntry *entries = owner == 0 ? e0 : owner == 1 ? e1 : owner == 2 ? e2 : e3;
    device float *scratch = owner == 0 ? s0 : owner == 1 ? s1 : owner == 2 ? s2 : s3;
    const LoRAExpertEntry entry = entries[p.projection * (p.experts + p.sharedSlices) + expert];
    if (rank >= entry.rank) continue;
    const ulong inputAt = ulong(p.sourceInputRows ? sourceRow : row) * p.inputSize;
    scratch[ulong(row) * p.rankStride[owner] + rank] =
        lora_expert_ax(input, inputAt, weights, entry, rank, p.inputSize);
  }
}

kernel void lora_expert_up_batch(
    device bfloat *output [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const MoeTileCount *count [[buffer(2)]],
    device const uint *groupedRoutes [[buffer(3)]],
    device const uchar *w0 [[buffer(4)]], device const LoRAExpertEntry *e0 [[buffer(5)]],
    device const float *s0 [[buffer(6)]],
    device const uchar *w1 [[buffer(7)]], device const LoRAExpertEntry *e1 [[buffer(8)]],
    device const float *s1 [[buffer(9)]],
    device const uchar *w2 [[buffer(10)]], device const LoRAExpertEntry *e2 [[buffer(11)]],
    device const float *s2 [[buffer(12)]],
    device const uchar *w3 [[buffer(13)]], device const LoRAExpertEntry *e3 [[buffer(14)]],
    device const float *s3 [[buffer(15)]],
    constant LoRAExpertBatchParams &p [[buffer(16)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint tile = group.y;
  if (tile >= count->tiles) return;
  const uint expert = tiles[tile].expert;
  for (uint local = lane; local < tiles[tile].rows * p.outputSize; local += 256) {
    const uint row = tiles[tile].first_row + local / p.outputSize;
    const uint column = local % p.outputSize;
    const uint sourceRow = groupedRoutes[row] / p.routesPerRow;
    const uint owner = lora_route_owner(sourceRow, p);
    if (owner == p.adapterCount) continue;
    device const uchar *weights = owner == 0 ? w0 : owner == 1 ? w1 : owner == 2 ? w2 : w3;
    device const LoRAExpertEntry *entries = owner == 0 ? e0 : owner == 1 ? e1 : owner == 2 ? e2 : e3;
    device const float *scratch = owner == 0 ? s0 : owner == 1 ? s1 : owner == 2 ? s2 : s3;
    const LoRAExpertEntry entry = entries[p.projection * (p.experts + p.sharedSlices) + expert];
    if (!entry.rank && !entry.hasBaseBias) continue;
    float sum = 0.0f;
    const uint bBlocks = max(entry.blockDiagonalB, 1u);
    const uint bWidth = entry.rank / bBlocks;
    const uint sharedSlice = expert >= p.experts && p.projection != 2 ? expert - p.experts : 0;
    const uint outputWidth = expert >= p.experts && p.projection != 2 ? p.outputSize * p.sharedSlices : p.outputSize;
    const uint bBegin = bBlocks == 1 ? 0 : (sharedSlice * p.outputSize + column) / (outputWidth / bBlocks) * bWidth;
    for (uint r = bBegin; r < bBegin + bWidth; ++r)
      sum += lora_value(weights + entry.bOffset, ulong(column) * entry.bRowStride + r - bBegin, entry.bType) *
             scratch[ulong(row) * p.rankStride[owner] + r];
    if (entry.hasBias) sum += lora_value(weights + entry.biasOffset, column, entry.biasType);
    const ulong at = ulong(row) * p.outputSize + column;
    float value = float(output[at]) + entry.scale * sum;
    if (entry.hasDora) value *= reinterpret_cast<device const float *>(weights + entry.doraFactorOffset)[column];
    output[at] = bfloat(value +
                        (entry.hasBaseBias ? lora_value(weights + entry.baseBiasOffset, column, entry.baseBiasType) : 0.0f));
  }
}

kernel void lora_expert_swiglu(device const bfloat *gate [[buffer(0)]],
                               device bfloat *up [[buffer(1)]],
                               device const MoeTileDescriptor *tiles [[buffer(2)]],
                               device const MoeTileCount *count [[buffer(3)]],
                               constant LoRAExpertActivationParams &shape [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
  if (group.y >= count->tiles) return;
  for (uint column = lane; column < shape.intermediateSize; column += 256)
    for (uint local = 0; local < tiles[group.y].rows; ++local) {
      const ulong at = (ulong(tiles[group.y].first_row) + local) * shape.intermediateSize + column;
      const float g = float(gate[at]);
      up[at] = bfloat(float(up[at]) * (g / (1.0f + exp(-g))));
    }
}
