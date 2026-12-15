#pragma once
#include "metal/abi/MoE.h"
#include "metal/abi/LoRA.h"

inline float moe_lora_scalar(device const uchar *data, ulong index, uint type) {
  if (type == 0) return reinterpret_cast<device const float *>(data)[index];
  if (type == 1) return float(reinterpret_cast<device const bfloat *>(data)[index]);
  return float(reinterpret_cast<device const half *>(data)[index]);
}

// Existing paths store each base projection in BF16 before applying LoRA.
// Preserve that rounding and apply the adapter before the activation.
inline float moe_lora_value(constant MoeLoraFuseParams &p, constant ulong *addresses,
                            uint groupedRow, uint expert, uint projection, uint column,
                            float scaledBase) {
  if (groupedRow >= p.maxGroupedRows || expert >= p.base.experts + p.sharedSlices ||
      projection >= 2 || column >= p.base.output_size) return scaledBase;
  device const uint *routes = reinterpret_cast<device const uint *>(addresses[p.groupedRoutesAddress]);
  const uint sourceRow = routes[groupedRow] / p.base.routes_per_row;
  uint owner = p.ownerCount;
  if (p.laneCount) {
    device const SplashLaneRows *lanes = reinterpret_cast<device const SplashLaneRows *>(addresses[p.laneRowsAddress]);
    for (uint i = 0; i < min(p.ownerCount, p.laneCount); ++i)
      if (sourceRow >= lanes[i].first && sourceRow - lanes[i].first < lanes[i].rows) { owner = i; break; }
  } else {
    for (uint i = 0; i < p.ownerCount; ++i)
      if (sourceRow >= p.rowBegin[i] && sourceRow < p.rowEnd[i]) { owner = i; break; }
  }
  if (owner == p.ownerCount) return scaledBase;
  if (p.fullPresentMask & (1u << owner)) {
    const uint fullAddress = p.fullAddressBase + 3 * owner;
    device const MoeFullExpertEntry *fullEntries =
        reinterpret_cast<device const MoeFullExpertEntry *>(addresses[fullAddress + 1]);
    const MoeFullExpertEntry full = fullEntries[projection * (p.base.experts + p.sharedSlices) + expert];
    if (full.dtype != 3) {
      device const bfloat *fullOutput = reinterpret_cast<device const bfloat *>(addresses[fullAddress + 2]);
      return float(fullOutput[(ulong(projection) * p.maxGroupedRows + groupedRow) * p.base.output_size + column]);
    }
  }
  if (!(p.presentMask & (1u << owner))) return scaledBase;
  const uint address = p.ownerAddressBase + 3 * owner;
  device const uchar *weights = reinterpret_cast<device const uchar *>(addresses[address]);
  device const LoRAExpertEntry *entries = reinterpret_cast<device const LoRAExpertEntry *>(addresses[address + 1]);
  device const float *scratch = reinterpret_cast<device const float *>(addresses[address + 2]);
  const LoRAExpertEntry entry = entries[projection * (p.base.experts + p.sharedSlices) + expert];
  if (!entry.rank && !entry.hasBias && !entry.hasBaseBias && !entry.hasDora) return scaledBase;
  float sum = 0;
  const uint blocks = max(entry.blockDiagonalB, 1u);
  const uint width = entry.rank / blocks;
  const uint sharedSlice = expert >= p.base.experts ? expert - p.base.experts : 0;
  const uint outputWidth = expert >= p.base.experts ? p.base.output_size * p.sharedSlices : p.base.output_size;
  const uint begin = blocks == 1 ? 0 : (sharedSlice * p.base.output_size + column) / (outputWidth / blocks) * width;
  const ulong scratchOffset = (ulong(projection) * p.maxGroupedRows + groupedRow) * p.rankStride[owner];
  for (uint r = begin; r < begin + width; ++r)
    sum += moe_lora_scalar(weights + entry.bOffset, ulong(column) * entry.bRowStride + r - begin, entry.bType) *
           scratch[scratchOffset + r];
  if (entry.hasBias) sum += moe_lora_scalar(weights + entry.biasOffset, column, entry.biasType);
  float value = float(bfloat(scaledBase)) + entry.scale * sum;
  if (entry.hasDora) value *= reinterpret_cast<device const float *>(weights + entry.doraFactorOffset)[column];
  if (entry.hasBaseBias) value += moe_lora_scalar(weights + entry.baseBiasOffset, column, entry.baseBiasType);
  return float(bfloat(value));
}
