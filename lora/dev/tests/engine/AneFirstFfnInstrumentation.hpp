#pragma once

#include "metal/MetalBackend.hpp"
#include <cstdint>

namespace splash::metal { class CommandGraph; }

namespace splash::ops::ane_first_ffn {

// Captures are graph ordered and indexed by the same row within each tile.
// GPU values are BF16 except DownBase/DownUpdated and staged DownRank (FP32);
// fused LoRA does not store a rank. GPU Correction is not stored separately.
// Split DownRank, Correction and GpuDownRank are FP32, and ANE partials
// and scales are FP16. Split DownBase includes the residual; GPU DownBase does not.
enum class Point { Input, Residual, GateBase, GateUpdated, UpBase, UpUpdated,
                   Intermediate, DownRank, Correction, DownBase, DownUpdated,
                   Joined, AneBasePartial, AneRankPartial, AneIntermediateScale,
                   AneTokenScale, GpuDownRank, DownBaseProbe, CorrectionProbe,
                   AneBasePartialProbe, JoinedProbe, DownUpdatedProbe, Count };
bool active() noexcept;
bool replayActive() noexcept;
bool wantsReplayOperands(uint32_t layer) noexcept;
void captureReplayOperands(metal::MetalBackend &, metal::CommandGraph &, metal::MetalBuffer input,
                           metal::MetalBuffer residual, uint32_t rows, uint32_t hidden,
                           uint32_t firstPosition);
void capture(metal::MetalBackend &, metal::CommandGraph &, Point, metal::MetalBuffer,
             uint32_t rows, uint32_t stride, bool f32 = false, uint32_t columns = 1,
             uint32_t offset = 0);
uint32_t lastToken() noexcept;
void captureLastJoin(metal::MetalBackend &, metal::CommandGraph &, metal::MetalBuffer,
                     uint32_t hidden, uint32_t layer, uint32_t row);
void expectSplitLastJoin(uint32_t layer, uint32_t row);
void captureSplitLastJoin(metal::MetalBackend &, metal::CommandGraph &, metal::MetalBuffer,
                          uint32_t hidden, uint32_t layer);

} // namespace splash::ops::ane_first_ffn
