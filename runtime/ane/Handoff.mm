#import "ane/Handoff.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace splash::ane {
namespace {

constexpr auto kRaiseInterval = std::chrono::milliseconds(10);

enum class Phase : uint8_t { Queued, Started, Succeeded, Failed };
// `started`: when the event was seen to reach `ready`; `ran`: from then, or the last job's report if later, to its own.
struct Job final {
  Phase phase = Phase::Queued;
  AwakeClock::time_point started{};
  AwakeClock::duration ran{};
};

} // namespace

struct Handoff::State final : std::enable_shared_from_this<State> {
  State(std::array<metal::SharedEvent, kLanes> events, AwakeClock::duration bound, bool raisesAgain, Join join)
      : events(std::move(events)), bound(bound), raisesAgain(raisesAgain), join(join), raises(join == Join::Metal) {}

  // Raises the events to the highest values allocated, for host joins once the command has drained. Under `mutex`.
  void raise() const {
    if (!raises) return;
    for (uint32_t lane = 0; lane < kLanes; ++lane) events[lane].signal(values[lane]);
  }
  // Again every kRaiseInterval while a command holds jobs, or after a host join's while the agent does: a signal under
  // way undoes a raise for good, and the GPU, or a job queued ahead, would wait for a job that never runs. Once where
  // not `raisesAgain`. Under `mutex`.
  void keepRaised() {
    raise();
    if (!raisesAgain || !raises || raising || (join == Join::Host ? outstanding.empty() : jobs.empty())) return;
    raising = true;
    const std::weak_ptr<State> state = weak_from_this();
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, std::chrono::nanoseconds(kRaiseInterval).count()),
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                     const std::shared_ptr<State> held = state.lock();
                     if (!held) return;
                     std::lock_guard lock(held->mutex);
                     held->raising = false;
                     held->keepRaised();
                   });
  }
  // Keeps the first reason. Under `mutex`.
  void retire(std::string why) {
    if (!retired) {
      retired = true;
      reason = std::move(why);
    }
    keepRaised();
    changed.notify_all();
  }
  // Under `mutex`.
  void fail(Phase &phase, std::string why) {
    phase = Phase::Failed;
    retire(std::move(why));
  }

  static void reached(std::shared_ptr<State> state, uint64_t id) noexcept {
    {
      std::lock_guard lock(state->mutex);
      const auto job = state->jobs.find(id);
      if (job == state->jobs.end() || job->second.phase != Phase::Queued) return;
      job->second.phase = Phase::Started;
      job->second.started = AwakeClock::now();
    }
    // dispatch_time counts mach absolute time, which stops while the Mac sleeps, as AwakeClock does.
    const auto bound = std::chrono::duration_cast<std::chrono::nanoseconds>(state->bound).count();
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, bound), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^{
                     expired(state, id);
                   });
  }
  static void expired(const std::shared_ptr<State> &state, uint64_t id) noexcept {
    try {
      std::lock_guard lock(state->mutex);
      const auto job = state->jobs.find(id);
      if (job != state->jobs.end() && job->second.phase == Phase::Started)
        state->fail(job->second.phase, "an evaluation did not complete within " + secondsText(state->bound) + " s");
    } catch (...) {
    }
  }
  // Only a job's first report counts.
  static void reported(const std::shared_ptr<State> &state, uint64_t id, bool success) noexcept {
    try {
      std::lock_guard lock(state->mutex);
      if (!state->outstanding.erase(id)) return;
      state->changed.notify_all();
      const auto found = state->jobs.find(id);
      if (found == state->jobs.end()) return;
      Job &job = found->second;
      if (job.phase == Phase::Failed) return;
      if (!success) {
        state->fail(job.phase, "an evaluation failed");
        return;
      }
      const AwakeClock::time_point now = AwakeClock::now();
      if (job.phase == Phase::Started) job.ran = now - std::max(job.started, state->lastReport);
      state->lastReport = now;
      job.phase = Phase::Succeeded;
    } catch (...) {
    }
  }

  std::mutex mutex;
  std::condition_variable changed;
  const std::array<metal::SharedEvent, kLanes> events;
  const AwakeClock::duration bound;
  // Apple7/8 (M1/M2) only, until upstream takes incoai/splash#1539; later GPUs keep upstream's single raise.
  const bool raisesAgain;
  const Join join;
  // Whether raise() may: from the start for Metal waits, for host joins from the end of the command that failed.
  bool raises;
  // The highest value of each event allocated.
  std::array<uint64_t, kLanes> values{};
  AwakeClock::time_point lastReport{};
  // The jobs of the command queued last, until finish() or cancel().
  std::unordered_map<uint64_t, Job> jobs;
  // Started and not reported, of any command.
  std::unordered_set<uint64_t> outstanding;
  uint64_t lastJob = 0;
  bool retired = false, raising = false;
  std::string reason;
};

Handoff::Handoff(metal::MetalBackend &backend, AwakeClock::duration bound, Join join)
    : backend_(backend),
      state_(std::make_shared<State>(std::array{backend.newSharedEvent(), backend.newSharedEvent()}, bound,
                                     backend.capabilities().isApple7Or8(), join)) {}

Handoff::~Handoff() {
  try {
    cancel("the handoff ended");
  } catch (...) {
  }
}

const metal::SharedEvent &Handoff::event(uint32_t lane) const { return state_->events.at(lane); }

uint64_t Handoff::next(uint32_t lane) {
  std::lock_guard lock(state_->mutex);
  const uint64_t value = ++state_->values.at(lane);
  if (state_->retired && state_->join == Join::Metal) state_->events[lane].signal(value);
  return value;
}

void Handoff::queue(uint64_t ready, uint64_t done, const Start &start, uint32_t lane) {
  const metal::SharedEvent &event = state_->events.at(lane);
  uint64_t id = 0;
  {
    std::lock_guard lock(state_->mutex);
    id = state_->join == Join::Host ? done : ++state_->lastJob;
    if (state_->retired) {
      state_->jobs.emplace(id, Job{Phase::Failed});
      if (state_->raisesAgain) state_->keepRaised();
      return;
    }
    state_->jobs.emplace(id, Job{});
    state_->outstanding.insert(id);
  }
  std::string failure;
  try {
    start(event, ready, done, [state = state_, id](bool success) { State::reported(state, id, success); });
    event.notify(ready, [state = state_, id] { State::reached(state, id); });
    return;
  } catch (const std::exception &error) {
    failure = std::string("an evaluation could not start: ") + error.what();
  } catch (...) {
    failure = "an evaluation could not start";
  }
  std::lock_guard lock(state_->mutex);
  state_->outstanding.erase(id);
  state_->fail(state_->jobs.at(id).phase, std::move(failure));
}

std::function<bool()> Handoff::hostJoin(uint64_t done) const {
  return [state = state_, done] {
    std::unique_lock lock(state->mutex);
    const auto settled = [&] {
      const auto job = state->jobs.find(done);
      return state->retired || (job != state->jobs.end() && job->second.phase == Phase::Succeeded);
    };
    if (!state->changed.wait_until(lock, AwakeClock::now() + state->bound, settled))
      state->fail(state->jobs[done].phase, "an evaluation did not report before its host join timed out");
    return !state->retired;
  };
}

std::optional<Handoff::Ran> Handoff::finish() {
  State &state = *state_;
  std::unique_lock lock(state.mutex);
  const auto settled = [&] {
    bool succeeded = true;
    for (const auto &[id, job] : state.jobs) {
      if (job.phase == Phase::Failed) return true;
      succeeded &= job.phase == Phase::Succeeded;
    }
    return succeeded;
  };
  if (!state.changed.wait_until(lock, AwakeClock::now() + state.bound, settled))
    for (auto &[id, job] : state.jobs)
      if (job.phase != Phase::Succeeded)
        state.fail(job.phase, "an evaluation did not report within " + secondsText(state.bound) + " s of its command");
  std::optional<Ran> ran = Ran{};
  for (const auto &[id, job] : state.jobs) {
    if (job.phase != Phase::Succeeded) {
      ran.reset();
      break;
    }
    ran->total += job.ran;
    ran->longest = std::max(ran->longest, job.ran);
  }
  if (state.retired && state.join == Join::Host) {
    state.raises = true;
    state.keepRaised();
  }
  state.jobs.clear();
  return ran;
}

void Handoff::cancel(std::string reason) {
  State &state = *state_;
  std::unique_lock lock(state.mutex);
  // A partially encoded command can still have a producer running. Its
  // backend keeps those buffers and its submission alive after the throw.
  if (!backend_.commandInFlight()) state.raises = true;
  state.retire(std::move(reason));
  state.jobs.clear();
  if (!state.raisesAgain) {
    state.changed.wait_until(lock, AwakeClock::now() + state.bound, [&] { return state.outstanding.empty(); });
    return;
  }
  // Jobs may wait for a raise that was undone, as the GPU may.
  for (const auto end = AwakeClock::now() + state.bound; !state.outstanding.empty() && AwakeClock::now() < end;
       state.raise())
    state.changed.wait_until(lock, std::min(end, AwakeClock::now() + kRaiseInterval),
                             [&] { return state.outstanding.empty(); });
}

void Handoff::retire(std::string reason) {
  std::lock_guard lock(state_->mutex);
  state_->retire(std::move(reason));
}

bool Handoff::retired() const {
  std::lock_guard lock(state_->mutex);
  return state_->retired;
}

bool Handoff::idle() const {
  std::lock_guard lock(state_->mutex);
  return state_->outstanding.empty();
}

std::string Handoff::reason() const {
  std::lock_guard lock(state_->mutex);
  return state_->reason;
}

} // namespace splash::ane
