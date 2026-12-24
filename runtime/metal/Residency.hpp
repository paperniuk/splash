#pragma once

#include "AwakeClock.hpp"

#include <chrono>
#include <cstdint>

#ifdef __OBJC__
#include "MetalBackend.hpp"

#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <functional>
#include <mutex>
#include <string_view>
#endif

namespace splash::metal {

// How long after a command completes a resting heartbeat still rests:
// longer than the host time between the commands of one request, as an
// image's encode before its prefill, shorter than a client's time between
// requests. It counts from the completion, so a command longer than it
// leaves no request in the gap before the next one.
inline constexpr std::chrono::seconds kResidencyQuiet{1};

// Share of device.recommendedMaxWorkingSetSize at or above which the Apple7/8
// residency heartbeat rests while commands run: 3/4 (75%).
//
// Far from the working set limit, resting starves the residency set while
// commands run back to back (weight repacks and warmup), so macOS unwires the
// buffers and rewires them per command: on a 64 GB M1 Max (recommended working
// set 51.84 GiB, macOS 26.6.2) serving Qwen4-35B-A3B Q6_K with 25441 MiB of
// resident experts (about 30-33 GiB total, 58-64% of the limit), resting
// slowed warmup steps from under 1 s to 10-12 s and a 1-lane step from 25.5 ms
// to 11.5 s, timing out startup after 10 min (fork issue #177, @tvillaluz).
//
// Near the working set limit, requesting the whole set every 500 ms wires
// unused buffers and evicts what the next command needs: on a 32 GB M1 Max
// (24 GiB budget, about 25 GiB working set) running Qwen4-35B-A3B UD-Q6_K with
// streamed experts (about 19-24 GiB allocated, 76-96% of the limit), decode
// fell from 42.2 to 5.1 tok/s without the rest (fork issue #128, @brobert1984).
// Under system memory pressure, requesting the whole set also takes reclaimable
// host memory: on a 32 GB M1 Pro (macOS 27.3) serving Qwen4 UD-IQ4_XS
// (16641 MiB of experts, about 20 GiB total) with 5 GiB held by another process
// (system pressure warning), 3 of 6 starts failed the decode warmup headroom
// check without the rest against 0 of 6 with it (fork issue #177, @CarloArpini).
//
// At 3/4, 32 GB streamed and near-limit starts (at 76% and above) rest; the
// memory pressure flag covers tighter host memory at any allocation size.
inline constexpr uint64_t kResidencyRestNumerator = 3;
inline constexpr uint64_t kResidencyRestDenominator = 4;

// The most of the working set still free at which it rests: 8 GiB. 3/4 alone
// left a 192 GB M2 Ultra (172 GiB working set) resting at 132.84 GiB with its
// experts resident, far from any eviction: from one request to the next,
// decode fell from 73.5 to 2.3 tok/s, a cycle taking 2 s with the GPU at 3 W
// (Qwen3.8-Flash-Next UD-Q6_K_XL, fork issue #177, @shadowkun). A 32 GB Mac's
// 3/4 leaves about 6 GiB, so this does not change it; a 64 GB Mac rests from
// 43.84 GiB instead of 38.88, a 192 GB one from 164.
inline constexpr uint64_t kResidencyRestHeadroomBytes = uint64_t{8} << 30;

// What a backend that may rest the heartbeat says of its commands and memory,
// asked from the heartbeat's queue (Apple7/8): whether a command or tail is in
// flight, when the last one completed (the epoch before the first), the
// backend's or device's allocated bytes, the GPU's recommended working set
// size, and whether macOS reports memory pressure (warning or critical).
struct ResidencyBusy final {
  bool inFlight = false;
  AwakeClock::time_point completed{};
  uint64_t allocatedBytes = 0;
  uint64_t workingSetBytes = 0;
  bool memoryPressure = false;
};

// Whether an Apple7/8 residency heartbeat rests instead of calling
// requestResidency on a non-lapsed beat at `now`. `usedSince` is true when
// use() ran between the sample of `busy` and the beat's lock, covering a
// submission the sample may have missed (fork issue #136).
//
// Returns true only when memory is near the GPU's working set limit (at or
// above 3/4 of workingSetBytes, with at most kResidencyRestHeadroomBytes of it
// free) or macOS reports memory pressure, and the
// backend is busy (a command is in flight, one completed within
// kResidencyQuiet, or a use raced the sample). Far from the limit without
// pressure, or once idle past kResidencyQuiet, returns false so the heartbeat
// requests residency as upstream does.
[[nodiscard]] constexpr bool shouldRestResidencyHeartbeat(
    const ResidencyBusy &busy, AwakeClock::time_point now, bool usedSince) noexcept {
  const uint64_t free =
      busy.workingSetBytes > busy.allocatedBytes ? busy.workingSetBytes - busy.allocatedBytes : 0;
  const bool nearWorkingSetLimit =
      busy.workingSetBytes > 0 && free <= kResidencyRestHeadroomBytes &&
      static_cast<unsigned __int128>(busy.allocatedBytes) * kResidencyRestDenominator >=
          static_cast<unsigned __int128>(busy.workingSetBytes) * kResidencyRestNumerator;
  if (!nearWorkingSetLimit && !busy.memoryPressure) return false;
  const bool recent = busy.completed != AwakeClock::time_point{} && now - busy.completed < kResidencyQuiet;
  return busy.inFlight || recent || usedSince;
}

#ifdef __OBJC__

// Holds every buffer of a backend in one residency set, wired between the
// commands of its command queue. One request holds them only about two
// seconds, so a heartbeat requests residency every 500 ms. After keepAlive
// without a command, never when it is infinite, it ends residency, which Metal
// applies at its next GPU operation on any queue: one dispatch of the kick
// kernel, whose pipeline the backend builds with its library, on a queue of
// its own, as the runtime keeps exactly one command in flight on the command
// queue. Destruction ends residency without GPU work: a backend being torn
// down must not start any. The backend's set is used only on the heartbeat's
// serial queue.
//
// The set is never attached to the command queue or a command buffer: Metal
// makes an attached set resident before every command buffer starts, so each
// one would wait for all of its memory first, which slowed decode several
// fold near the GPU's working set limit. A command makes resident only what
// its encoders use (MetalBackend::setTableReach).
//
// On Apple7/8 the heartbeat also rests while the backend is busy near the
// working set limit or under system memory pressure
// (shouldRestResidencyHeartbeat): while a command is in flight, or for kQuiet
// after one completed. Far from the limit without memory pressure it requests
// the set every 500 ms as upstream does (fork issue #177). Between commands,
// the time the set protects against macOS compressing or dropping idle memory,
// the heartbeat requests it as before, and the keep-alive counts from the last
// beat that found a command in flight, so a command longer than it does not
// end residency under itself. On Apple9 and later nothing of this runs: the
// heartbeat requests the set as upstream does.
class Residency final {
public:
  // A one-thread kernel that writes one word of its buffer 0
  // (kernels/shared/residency.metal).
  static constexpr std::string_view kKickPipeline = "residency_kick";

  using Busy = ResidencyBusy;

  // A nonempty `busy` lets the heartbeat rest while the backend is busy near
  // the working set limit or under memory pressure (Apple7/8); an empty one
  // never rests it.
  Residency(id<MTLDevice> device, id<MTLComputePipelineState> kick,
            double keepAliveSeconds, std::function<Busy()> busy = {})
      : kick_(kick), keepAlive_(keepAliveSeconds), busy_(std::move(busy)) {
    set_ = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                           error:nil];
    kickQueue_ = [device newCommandQueue];
    kickTarget_ = [device newBufferWithLength:sizeof(uint32_t)
                                      options:MTLResourceStorageModePrivate];
    if (!set_ || !kickQueue_ || !kickTarget_)
      throw MetalBackendError("unable to create the Metal residency set");
    queue_ = dispatch_queue_create(
        "splash.metal.residency",
        dispatch_queue_attr_make_with_autorelease_frequency(
            DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM));
    heartbeat_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
    dispatch_source_set_event_handler(heartbeat_, ^{ beat(); });
    dispatch_activate(heartbeat_);
  }

  ~Residency() {
    dispatch_source_cancel(heartbeat_);
    // Runs after any beat or request already queued: they use this object.
    // Metal applies the end at the process's next GPU operation, or frees
    // the set at exit.
    dispatch_sync(queue_, ^{
      std::lock_guard lock(mutex_);
      if (held_) [set_ endResidency];
    });
  }

  Residency(const Residency &) = delete;
  Residency &operator=(const Residency &) = delete;

  // Adds the buffer to the set and restarts the keep-alive: a held set wires
  // it at the commit, and a lapsed one is requested again off the caller's
  // thread (use()).
  void add(id<MTLBuffer> buffer) {
    dispatch_sync(queue_, ^{
      [set_ addAllocation:buffer];
      [set_ commit];
    });
    use();
  }

  void remove(id<MTLBuffer> buffer) {
    dispatch_sync(queue_, ^{
      [set_ removeAllocation:buffer];
      [set_ commit];
    });
  }

  // Marks a command's submission: the keep-alive restarts (use()).
  void command() { use(); }

  // Marks a use. A lapsed set is requested again at once, off the caller's
  // thread, and the heartbeat resumes.
  void use() {
    {
      std::lock_guard lock(mutex_);
      lastUse_ = AwakeClock::now();
      if (held_) return;
      held_ = true;
    }
    dispatch_async(queue_, ^{
      [set_ requestResidency];
      dispatch_source_set_timer(heartbeat_, dispatch_time(DISPATCH_TIME_NOW, kBeat),
                                kBeat, kBeat / 10);
    });
  }

private:
  static constexpr uint64_t kBeat = 500 * NSEC_PER_MSEC;
  static constexpr std::chrono::seconds kQuiet = kResidencyQuiet;

  void beat() {
    // A use (a command's submission) between the sample of busy_ and the
    // lock is one the sample may have missed: the heartbeat rests for it
    // when memory is tight.
    const AwakeClock::time_point useBefore = [&] {
      std::lock_guard lock(mutex_);
      return lastUse_;
    }();
    const Busy busy = busy_ ? busy_() : Busy{};
    bool lapsed, rest;
    {
      std::lock_guard lock(mutex_);
      const AwakeClock::time_point now = AwakeClock::now();
      const bool usedSince = lastUse_ != useBefore;
      if (busy.inFlight) lastUse_ = now;
      lapsed = now - lastUse_ >= keepAlive_;
      held_ = !lapsed;
      rest = busy_ && shouldRestResidencyHeartbeat(busy, now, usedSince);
    }
    if (!lapsed) {
      if (!rest) [set_ requestResidency];
      return;
    }
    dispatch_source_set_timer(heartbeat_, DISPATCH_TIME_FOREVER, 0, 0);
    [set_ endResidency];
    kickResidencyEnd();
  }

  void kickResidencyEnd() {
    id<MTLCommandBuffer> command = [kickQueue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:kick_];
    [encoder setBuffer:kickTarget_ offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [command commit];
  }

  __strong id<MTLComputePipelineState> kick_ = nil;
  __strong id<MTLResidencySet> set_ = nil;
  __strong id<MTLCommandQueue> kickQueue_ = nil;
  __strong id<MTLBuffer> kickTarget_ = nil;
  __strong dispatch_queue_t queue_ = nil;
  __strong dispatch_source_t heartbeat_ = nil;
  const std::chrono::duration<double> keepAlive_;
  const std::function<Busy()> busy_;
  std::mutex mutex_;
  AwakeClock::time_point lastUse_;
  bool held_ = false;
};

#endif

} // namespace splash::metal
