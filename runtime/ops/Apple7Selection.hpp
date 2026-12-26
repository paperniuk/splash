#pragma once

// Apple7/8 (M1, M2) only: the projection tiles of KernelCalibration::simdgroupMma. Upstream Splash has none of this,
// and no newer GPU reads it. Internal to ops.

#include "ops/KernelSelection.hpp"

#include <vector>

namespace splash::ops::apple7 {

// Up to GGUF_COLUMN_ROWS rows run the column tile. Up to 32 rows run the register tile in fp32 where it takes every
// format, else the staged MMA tile of whole 8 rows. More rows run the 64-row MMA prefill tile.
[[nodiscard]] LinearConfig selectProjection(const KernelCalibration &calibration, StepKind step,
                                            LinearWorkload workload, const UnitFormats &unit) noexcept;
// decodeConfigurations of these tiles.
[[nodiscard]] std::vector<LinearConfig> decodeConfigurations(const KernelCalibration &calibration, StepKind step,
                                                             LinearWorkload workload, const UnitFormats &unit);

// The most rows of a decode step that run as two plans (decodePassRows).
inline constexpr uint32_t kDecodePassRows = 56;
// The rows of the first of the two plans of a decode step of 33 to kDecodePassRows rows (LinearPlan::passes); the
// second takes the rest. 0 where one plan computes every row, as on every other device.
[[nodiscard]] uint32_t decodePassRows(const KernelCalibration &calibration, StepKind step, LinearWorkload workload,
                                      const UnitFormats &unit, const Projection *projection = nullptr,
                                      const Projection *gate = nullptr) noexcept;

} // namespace splash::ops::apple7
