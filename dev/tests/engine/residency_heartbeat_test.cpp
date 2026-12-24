#include "TestChecks.hpp"
#include "TestRegistry.hpp"
#include "metal/Residency.hpp"

#include <chrono>
#include <cstdint>
#include <limits>

using namespace splash;
using namespace splash::metal;

namespace {

using splash::test::require;

constexpr uint64_t kGiB = uint64_t{1} << 30;
// 64 GB M1 Max recommendedMaxWorkingSetSize (51.84 GiB) and a 32 GB M1 Max's
// working set (about 25 GiB for its 24 GiB budget).
constexpr uint64_t kWorkingSet64GB = 55'662'788'608ULL;
constexpr uint64_t kWorkingSet32GB = 25 * kGiB;
// A 192 GB M2 Ultra's (fork issue #177, @shadowkun).
constexpr uint64_t kWorkingSet192GB = 172 * kGiB;

constexpr AwakeClock::time_point atSeconds(int64_t seconds) noexcept {
  return AwakeClock::time_point(std::chrono::seconds(seconds));
}

constexpr AwakeClock::time_point atMilliseconds(int64_t milliseconds) noexcept {
  return AwakeClock::time_point(std::chrono::milliseconds(milliseconds));
}

// Far from the working-set limit without memory pressure (64 GB M1 Max serving
// Qwen4-35B-A3B Q6_K, about 30-33 GiB out of 51.84 GiB; fork issue #177), the
// heartbeat never rests, even while commands run back to back or race the
// sample.
void testFarFromLimitRequestsDuringBackToBackCommands() {
  const AwakeClock::time_point now = atSeconds(100);
  const ResidencyBusy inFlight{
      .inFlight = true,
      .completed = now - std::chrono::milliseconds(50),
      .allocatedBytes = 33 * kGiB,
      .workingSetBytes = kWorkingSet64GB,
      .memoryPressure = false,
  };
  require(!shouldRestResidencyHeartbeat(inFlight, now, false),
          "heartbeat rested far from the working-set limit while a command was in flight");
  require(!shouldRestResidencyHeartbeat(inFlight, now, true),
          "heartbeat rested far from the working-set limit on a concurrent use");

  // Back-to-back commands: completed right before now, within kResidencyQuiet.
  for (const int64_t gapMs : {int64_t{0}, int64_t{20}, int64_t{500}, int64_t{999}}) {
    const ResidencyBusy backToBack{
        .inFlight = false,
        .completed = now - std::chrono::milliseconds(gapMs),
        .allocatedBytes = 32 * kGiB,
        .workingSetBytes = kWorkingSet64GB,
        .memoryPressure = false,
    };
    require(!shouldRestResidencyHeartbeat(backToBack, now, false),
            "heartbeat rested far from the working-set limit during back-to-back commands");
  }

  // Just below the 3/4 threshold still requests; zero working set without
  // pressure also requests.
  const uint64_t threshold64 =
      static_cast<uint64_t>(static_cast<unsigned __int128>(kWorkingSet64GB) * kResidencyRestNumerator /
                            kResidencyRestDenominator);
  const ResidencyBusy justBelow{
      .inFlight = true,
      .completed = now,
      .allocatedBytes = threshold64 - 1,
      .workingSetBytes = kWorkingSet64GB,
      .memoryPressure = false,
  };
  require(!shouldRestResidencyHeartbeat(justBelow, now, true),
          "heartbeat rested just below the 3/4 working-set threshold");

  const ResidencyBusy unmeasuredWorkingSet{
      .inFlight = true,
      .completed = now,
      .allocatedBytes = 32 * kGiB,
      .workingSetBytes = 0,
      .memoryPressure = false,
  };
  require(!shouldRestResidencyHeartbeat(unmeasuredWorkingSet, now, true),
          "heartbeat rested with a zero working-set limit and no pressure");
}

// Near the working-set limit (32 GB M1 Max running Qwen4-35B-A3B UD-Q6_K with
// streamed experts, 19-24 GiB out of ~25 GiB; fork issue #128), the heartbeat
// rests while a command is in flight or within kResidencyQuiet of completion,
// and requests again once idle past kResidencyQuiet.
void testNearLimitRestsWhileBusyAndRequestsOnceQuiet() {
  const AwakeClock::time_point now = atSeconds(100);
  for (const uint64_t allocated : {20 * kGiB, 24 * kGiB}) {
    const ResidencyBusy inFlight{
        .inFlight = true,
        .completed = now - std::chrono::seconds(10),
        .allocatedBytes = allocated,
        .workingSetBytes = kWorkingSet32GB,
        .memoryPressure = false,
    };
    require(shouldRestResidencyHeartbeat(inFlight, now, false),
            "heartbeat did not rest near the working-set limit while a command was in flight");

    const ResidencyBusy justCompleted{
        .inFlight = false,
        .completed = now - kResidencyQuiet + std::chrono::nanoseconds(1),
        .allocatedBytes = allocated,
        .workingSetBytes = kWorkingSet32GB,
        .memoryPressure = false,
    };
    require(shouldRestResidencyHeartbeat(justCompleted, now, false),
            "heartbeat did not rest within the quiet period near the working-set limit");

    const ResidencyBusy quiet{
        .inFlight = false,
        .completed = now - kResidencyQuiet,
        .allocatedBytes = allocated,
        .workingSetBytes = kWorkingSet32GB,
        .memoryPressure = false,
    };
    require(!shouldRestResidencyHeartbeat(quiet, now, false),
            "heartbeat kept resting once the quiet period passed near the working-set limit");
  }

  // Before any command has completed (epoch), an idle beat does not treat the
  // epoch as a recent completion, even when `now` is below kResidencyQuiet.
  const ResidencyBusy beforeFirstCommand{
      .inFlight = false,
      .completed = AwakeClock::time_point{},
      .allocatedBytes = 24 * kGiB,
      .workingSetBytes = kWorkingSet32GB,
      .memoryPressure = false,
  };
  require(!shouldRestResidencyHeartbeat(beforeFirstCommand, atMilliseconds(500), false),
          "heartbeat rested before the first command completed");

  // Exact 3/4 boundary and large values near uint64_t max (no overflow).
  const ResidencyBusy exactThreshold{
      .inFlight = true,
      .completed = AwakeClock::time_point{},
      .allocatedBytes = 300,
      .workingSetBytes = 400,
      .memoryPressure = false,
  };
  require(shouldRestResidencyHeartbeat(exactThreshold, now, false),
          "heartbeat did not rest at the exact 3/4 working-set threshold");
  const ResidencyBusy belowExact{
      .inFlight = true,
      .completed = AwakeClock::time_point{},
      .allocatedBytes = 299,
      .workingSetBytes = 400,
      .memoryPressure = false,
  };
  require(!shouldRestResidencyHeartbeat(belowExact, now, false),
          "heartbeat rested below the exact 3/4 working-set threshold");

  constexpr uint64_t kHugeLimit = std::numeric_limits<uint64_t>::max() - 3;
  const ResidencyBusy hugeNear{
      .inFlight = true,
      .completed = now,
      .allocatedBytes = kHugeLimit - kResidencyRestHeadroomBytes,
      .workingSetBytes = kHugeLimit,
      .memoryPressure = false,
  };
  require(shouldRestResidencyHeartbeat(hugeNear, now, false),
          "working-set ratio overflowed near uint64_t max");
  const ResidencyBusy hugeBelow{
      .inFlight = true,
      .completed = now,
      .allocatedBytes = kHugeLimit - kResidencyRestHeadroomBytes - 1,
      .workingSetBytes = kHugeLimit,
      .memoryPressure = false,
  };
  require(!shouldRestResidencyHeartbeat(hugeBelow, now, false),
          "working-set ratio overflowed below threshold near uint64_t max");
}

// On a Mac with more memory, 3/4 of the working set leaves room for the whole
// set: a 192 GB M2 Ultra fell from 73-115 to 2 tok/s at 132.84 GiB of 172
// (fork issue #177). The heartbeat rests only with no more than
// kResidencyRestHeadroomBytes left.
void testLargeWorkingSetRequestsUntilHeadroomIsShort() {
  const AwakeClock::time_point now = atSeconds(100);
  const auto rests = [&](uint64_t allocated, uint64_t workingSet) {
    return shouldRestResidencyHeartbeat(
        {.inFlight = true, .completed = now, .allocatedBytes = allocated, .workingSetBytes = workingSet}, now, false);
  };
  constexpr uint64_t kReported = 142'635'863'572ULL;  // 132.84 GiB
  require(!rests(kReported, kWorkingSet192GB), "heartbeat rested with 39 GiB of a 192 GB Mac's working set left");
  require(!rests(40 * kGiB, kWorkingSet64GB), "heartbeat rested with 12 GiB of a 64 GB Mac's working set left");
  for (const uint64_t workingSet : {kWorkingSet64GB, kWorkingSet192GB}) {
    require(!rests(workingSet - kResidencyRestHeadroomBytes - 1, workingSet),
            "heartbeat rested with more than the headroom left");
    require(rests(workingSet - kResidencyRestHeadroomBytes, workingSet),
            "heartbeat did not rest with only the headroom left");
    require(rests(workingSet, workingSet) && rests(workingSet + kGiB, workingSet),
            "heartbeat did not rest at or past the working-set limit");
  }
  // A 32 GB Mac's 3/4 leaves less than the headroom, so its rule is the ratio's alone.
  require(!rests(kWorkingSet32GB / 4 * 3 - 1, kWorkingSet32GB) && rests(kWorkingSet32GB / 4 * 3, kWorkingSet32GB),
          "the headroom moved a 32 GB Mac's threshold");
}

// Under system memory pressure (32 GB M1 Pro with 5 GiB held by another
// process, system pressure warning; fork issue #177), the heartbeat rests while
// busy regardless of allocation size, and requests once idle past the quiet
// period.
void testUnderPressureRestsAtAnyAllocationSize() {
  const AwakeClock::time_point now = atSeconds(100);
  for (const uint64_t allocated : {uint64_t{0}, 10 * kGiB, 20 * kGiB}) {
    const ResidencyBusy active{
        .inFlight = true,
        .completed = now - std::chrono::seconds(10),
        .allocatedBytes = allocated,
        .workingSetBytes = kWorkingSet64GB,
        .memoryPressure = true,
    };
    require(shouldRestResidencyHeartbeat(active, now, false),
            "heartbeat did not rest under memory pressure while a command was in flight");

    const ResidencyBusy recent{
        .inFlight = false,
        .completed = now - std::chrono::milliseconds(600),
        .allocatedBytes = allocated,
        .workingSetBytes = kWorkingSet64GB,
        .memoryPressure = true,
    };
    require(shouldRestResidencyHeartbeat(recent, now, false),
            "heartbeat did not rest under memory pressure within the quiet period");

    const ResidencyBusy idle{
        .inFlight = false,
        .completed = now - kResidencyQuiet - std::chrono::milliseconds(1),
        .allocatedBytes = allocated,
        .workingSetBytes = kWorkingSet64GB,
        .memoryPressure = true,
    };
    require(!shouldRestResidencyHeartbeat(idle, now, false),
            "heartbeat kept resting under memory pressure once idle past the quiet period");
  }
}

// Fork issue #136: a command submitted between the busy sample and the beat's
// lock sets usedSince. Near the working-set limit or under memory pressure,
// that beat still rests even though the sample saw no command in flight and an
// old (or epoch) completion.
void testSubmissionBetweenSampleAndLockStillRests() {
  const AwakeClock::time_point now = atSeconds(100);
  const ResidencyBusy nearLimitIdleSample{
      .inFlight = false,
      .completed = now - std::chrono::seconds(10),
      .allocatedBytes = 20 * kGiB,
      .workingSetBytes = kWorkingSet32GB,
      .memoryPressure = false,
  };
  require(!shouldRestResidencyHeartbeat(nearLimitIdleSample, now, false),
          "idle sample without a concurrent use rested unexpectedly");
  require(shouldRestResidencyHeartbeat(nearLimitIdleSample, now, true),
          "heartbeat did not rest for a submission between the busy sample and the lock near the limit");

  const ResidencyBusy firstSubmissionNearLimit{
      .inFlight = false,
      .completed = AwakeClock::time_point{},
      .allocatedBytes = 20 * kGiB,
      .workingSetBytes = kWorkingSet32GB,
      .memoryPressure = false,
  };
  require(shouldRestResidencyHeartbeat(firstSubmissionNearLimit, now, true),
          "heartbeat did not rest for the first submission racing the sample near the limit");

  const ResidencyBusy pressureIdleSample{
      .inFlight = false,
      .completed = now - std::chrono::seconds(10),
      .allocatedBytes = 10 * kGiB,
      .workingSetBytes = kWorkingSet64GB,
      .memoryPressure = true,
  };
  require(shouldRestResidencyHeartbeat(pressureIdleSample, now, true),
          "heartbeat did not rest for a submission between the busy sample and the lock under pressure");

  const ResidencyBusy farFromLimitIdleSample{
      .inFlight = false,
      .completed = now - std::chrono::seconds(10),
      .allocatedBytes = 32 * kGiB,
      .workingSetBytes = kWorkingSet64GB,
      .memoryPressure = false,
  };
  require(!shouldRestResidencyHeartbeat(farFromLimitIdleSample, now, true),
          "heartbeat rested far from the limit without pressure on a concurrent use");
}

} // namespace

int main(int argc, char **argv) {
  static constexpr test::TestCase kTests[] = {
      {"testFarFromLimitRequestsDuringBackToBackCommands",
       testFarFromLimitRequestsDuringBackToBackCommands},
      {"testNearLimitRestsWhileBusyAndRequestsOnceQuiet",
       testNearLimitRestsWhileBusyAndRequestsOnceQuiet},
      {"testLargeWorkingSetRequestsUntilHeadroomIsShort",
       testLargeWorkingSetRequestsUntilHeadroomIsShort},
      {"testUnderPressureRestsAtAnyAllocationSize",
       testUnderPressureRestsAtAnyAllocationSize},
      {"testSubmissionBetweenSampleAndLockStillRests",
       testSubmissionBetweenSampleAndLockStillRests},
  };
  const test::TestGroup groups[] = {{"residency-heartbeat", kTests}};
  return test::runTests("residency-heartbeat", groups, argc, argv);
}
