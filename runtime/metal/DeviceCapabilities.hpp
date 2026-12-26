#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace splash {

// The GPU classes kernel policy tells apart, by how a core runs matrix
// operations: Apple7 (families 7 and 8: M1, M2) fp32-only, where the MPP path
// runs far below the simdgroup MMA rate; Apple9 (family 9: M3, M4) on the FP32
// pipe; Apple10 (family 10: M5) on a per-core neural accelerator; Apple11
// (family 11 and later: M6) likewise, its accelerator no faster on 16 rows
// than on 8 from 4.5 bits per weight. This fork accepts families from 7;
// upstream refuses below 9.
enum class GpuClass : uint8_t { Apple7, Apple9, Apple10, Apple11 };

struct DeviceCapabilities {
    std::string deviceName = "unknown";
    // MACOS_MIN_VERSION in the Makefile.
    static constexpr uint32_t kMinimumMacosMajor = 26;
    static constexpr uint32_t kMinimumMacosMinor = 4;
    uint32_t macosMajor = 0;
    uint32_t macosMinor = 0;
    uint32_t macosPatch = 0;
    // Highest supported MTLGPUFamilyAppleN.
    static constexpr uint32_t kMinimumAppleGpuFamily = 7;
    uint32_t appleGpuFamily = 0;
    // Zero where IORegistry reports none; kernel policy then plans for kAssumedGpuCores.
    uint32_t gpuCoreCount = 0;
    static constexpr uint32_t kAssumedGpuCores = 32;
    uint64_t physicalMemoryBytes = 0;
    uint64_t recommendedMaxWorkingSetBytes = 0;
    uint64_t maxBufferLengthBytes = 0;
    uint64_t maxThreadgroupMemoryBytes = 0;
    // Of one-dimensional threadgroups.
    uint64_t maxThreadgroupWidth = 0;
    bool hasUnifiedMemory = false;
    // Bytes a second, from classMemoryBytesPerSecond rather than a probe at start, which other GPU work would
    // skew and so change greedy output between starts. 0 without a core count.
    uint64_t memoryBytesPerSecond = 0;

    [[nodiscard]] constexpr bool isApple7Or8() const noexcept { return appleGpuFamily == 7 || appleGpuFamily == 8; }

    [[nodiscard]] constexpr GpuClass gpuClass() const noexcept {
        if (isApple7Or8()) return GpuClass::Apple7;
        return appleGpuFamily >= 11   ? GpuClass::Apple11
               : appleGpuFamily == 10 ? GpuClass::Apple10
                                      : GpuClass::Apple9;
    }
    // Bytes a second of a class. An unlisted core count scales the nearest one below it, capped at the nearest
    // one above; 0 without a core count.
    [[nodiscard]] static constexpr uint64_t classMemoryBytesPerSecond(GpuClass gpu, uint32_t gpuCores) noexcept {
        struct Class {
            GpuClass gpu;
            uint32_t cores;
            uint64_t bytesPerSecond;
        };
        // Sorted by family and count, rates never falling within a family: the lookup relies on it.
        constexpr Class kClasses[] = {{GpuClass::Apple9, 10, 109'553'136'383},  {GpuClass::Apple10, 16, 290'677'085'356},
                                      {GpuClass::Apple10, 20, 290'677'085'356}, {GpuClass::Apple10, 32, 450'935'564'252},
                                      {GpuClass::Apple11, 12, 161'859'877'733}};
        static_assert(
            [](const auto &classes) {
                const Class *previous = nullptr;
                for (const Class &entry : classes) {
                    if (previous && !(previous->gpu < entry.gpu ||
                                      (previous->gpu == entry.gpu && previous->cores < entry.cores &&
                                       previous->bytesPerSecond <= entry.bytesPerSecond)))
                        return false;
                    previous = &entry;
                }
                return true;
            }(kClasses),
            "memory rates are sorted by family and count, a family's rates never falling");
        const Class *below = nullptr, *above = nullptr;
        for (const Class &entry : kClasses)
            if (entry.gpu == gpu && entry.cores <= gpuCores) below = &entry;
            else if (entry.gpu == gpu && !above) above = &entry;
        const Class *scaled = below ? below : above;
        if (!gpuCores || !scaled) return 0;
        const auto rate = static_cast<uint64_t>(static_cast<unsigned __int128>(scaled->bytesPerSecond) * gpuCores /
                                                scaled->cores);
        return above && above->bytesPerSecond < rate ? above->bytesPerSecond : rate;
    }
    [[nodiscard]] constexpr uint32_t plannedGpuCores() const noexcept {
        return gpuCoreCount ? gpuCoreCount : kAssumedGpuCores;
    }

    [[nodiscard]] bool meetsMinimumMacos() const noexcept {
        return macosMajor > kMinimumMacosMajor ||
               (macosMajor == kMinimumMacosMajor &&
                macosMinor >= kMinimumMacosMinor);
    }
    [[nodiscard]] std::string macosVersion() const;

    // A stable machine-readable reason, or nullopt when valid.
    [[nodiscard]] std::optional<std::string> validationError() const;
    // The same verdict as one line for a person.
    [[nodiscard]] std::optional<std::string> validationMessage() const;
};

} // namespace splash
