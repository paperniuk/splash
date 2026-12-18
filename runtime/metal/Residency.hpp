#pragma once

#include "AwakeClock.hpp"
#include "MetalBackend.hpp"

#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>

namespace splash::metal {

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
// On Apple7/8 the heartbeat normally rests while the backend is busy: while a
// command is in flight, or for kQuiet after one completed. A request
// makes the whole set resident, buffers no command of the moment uses among
// them, and near the working set limit Metal then evicts what the next
// command needs, which wires it again and evicts the set's. A streamed
// expert command names its store's every chunk, so each request asks for
// the whole store (M1 Max with 32 GB, Qwen4-35B-A3B UD-Q6_K, 24 GiB budget:
// 5.1 tok/s with a request every 500 ms, 42.2 without, on the same request;
// found by @brobert1984, fork issue #128). Between commands, the time the set
// protects against macOS compressing or dropping idle memory, the heartbeat
// requests it as before, and the keep-alive counts from the last beat that
// found a command in flight, so a command longer than it does not end
// residency under itself. On Apple9 and later nothing of this runs: the
// heartbeat requests the set as upstream does.
class Residency final {
public:
  // A one-thread kernel that writes one word of its buffer 0
  // (kernels/shared/residency.metal).
  static constexpr std::string_view kKickPipeline = "residency_kick";

  // What a backend that rests the heartbeat says of its commands, asked from
  // the heartbeat's queue: whether one is in flight, and when the last one
  // completed (the epoch before the first).
  struct Busy {
    bool inFlight = false;
    // A long command with ample headroom can keep its entire set wired.
    bool renew = false;
    AwakeClock::time_point completed;
  };

  // A nonempty `busy` makes the heartbeat rest while the backend is busy
  // (Apple7/8); an empty one never rests it.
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
  // How long after a command completes a resting heartbeat still rests:
  // longer than the host time between the commands of one request, as an
  // image's encode before its prefill, shorter than a client's time between
  // requests. It counts from the completion, so a command longer than it
  // leaves no request in the gap before the next one.
  static constexpr std::chrono::seconds kQuiet{1};

  void beat() {
    // A use (a command's submission) between the sample of busy_ and the
    // lock is one the sample may have missed: the heartbeat rests for it.
    const AwakeClock::time_point useBefore = [&] {
      std::lock_guard lock(mutex_);
      return lastUse_;
    }();
    const Busy busy = busy_ ? busy_() : Busy{};
    bool lapsed, recent, usedSince;
    {
      std::lock_guard lock(mutex_);
      const AwakeClock::time_point now = AwakeClock::now();
      usedSince = lastUse_ != useBefore;
      if (busy.inFlight) lastUse_ = now;
      lapsed = now - lastUse_ >= keepAlive_;
      held_ = !lapsed;
      recent = now - busy.completed < kQuiet;
    }
    if (!lapsed) {
      if (!busy_ || (!usedSince && (busy.inFlight ? busy.renew : !recent))) [set_ requestResidency];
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

} // namespace splash::metal
