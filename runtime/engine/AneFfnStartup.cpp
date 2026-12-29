#include "engine/AneFfnStartup.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"
#include "ane/Program.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::engine {
namespace {

namespace ane_ffn = ops::ane_ffn;
using Calibration = ane_ffn::Calibration;
using Kind = AneFfnOutcome::Kind;

// How much longer than this start's a recalled calibration's timings may read before the start calibrates again.
constexpr double kBusier = 0.1;
// The least units a calibrated split may take, as calibration times two shares.
constexpr uint32_t kCalibratedUnits = 2;

std::string grouped(uint32_t tokens) {
  std::string digits = std::to_string(tokens);
  for (size_t at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
  return digits;
}

uint32_t contextOf(const EngineMemoryPlanResult &result) {
  return result.plan ? result.plan->maximumContextTokens() : 0;
}

// Why the split does not run on `model`, whatever the memory plan holds; none when it may run.
std::optional<std::pair<Kind, std::string>> notRunning(const AneFfnModel &model, const AneFfnSetting &setting) {
  if (!model.dense) return std::pair{Kind::Unsupported, std::string("the target's FFN layers are not all dense")};
  if (!setting.enabled) return std::pair{Kind::Off, std::string("as given")};
  if (!model.unsupported.empty()) return std::pair{Kind::Unsupported, model.unsupported};
  if (!setting.given && model.units <= kCalibratedUnits)
    return std::pair{Kind::Unsupported, std::string("its FFN has too few channels to calibrate a split")};
  if (std::optional<std::string> reason = model.unavailable()) return std::pair{Kind::Unsupported, std::move(*reason)};
  return std::nullopt;
}

// Asked for neither a share nor a context: half of the units, as few gain nothing, and half the GPU alone's context.
struct Least final {
  uint32_t units, context;
};
Least leastOf(const AneFfnModel &model, const AneFfnSetting &setting, uint32_t requestedTokens, uint32_t without) {
  if (setting.given)
    return {ane_ffn::nearestUnits(setting.given->share, model.units), std::max<uint32_t>(requestedTokens, 1)};
  if (requestedTokens) return {kCalibratedUnits, requestedTokens};
  return {std::max(kCalibratedUnits, model.units / 2), std::max<uint32_t>((without + 1) / 2, 1)};
}

// Logs nothing for a model not all dense, or for a context refused the GPU alone too, which the start reports.
void logOutcome(const AneFfnOutcome &outcome, const AneFfnModel &model, const AneFfnSetting &setting,
                RequestedContext requested) {
  const std::string context = !requested.tokens && outcome.context != outcome.contextWithout
                                  ? "; context " + grouped(outcome.context) + " tokens (" +
                                        grouped(outcome.contextWithout) + " with --disable-ane)"
                                  : "";
  switch (outcome.kind) {
  case Kind::Off:
    if (model.dense && model.unsupported.empty()) logLine("The GPU runs the prefill FFN alone, ", outcome.reason, ".");
    return;
  case Kind::Unsupported:
    if (model.dense) logLine("The GPU runs the prefill FFN alone: ", outcome.reason, ".");
    return;
  case Kind::NoGain:
    logLine("The GPU runs the prefill FFN alone: ", outcome.reason, context, ".");
    return;
  case Kind::Refused:
    if (requested.tokens > outcome.contextWithout) return;
    if (requested.relaunch)
      logLine("Neural Engine FFN split off: ", outcome.reason, ".");
    else if (requested.tokens && outcome.context)
      logWarning("Neural Engine FFN split off: ", outcome.reason, ", and ",
                 setting.given ? "the given share" : "any split", " leaves at most ", grouped(outcome.context),
                 " tokens; pass --max-context ", outcome.context,
                 " or less to run it, or --disable-ane, which also silences this line.");
    else
      logWarning("Neural Engine FFN split off: ", outcome.reason, "; --disable-ane silences this line.");
    return;
  case Kind::Unavailable:
    logWarning("Neural Engine FFN split unavailable (", outcome.reason, "); the GPU runs the prefill FFN alone",
               context, ". --disable-ane silences this line.");
    return;
  case Kind::Split:
    logLine("Neural Engine FFN split ", outcome.reason, context, ".");
    return;
  case Kind::Pending:
    return;
  }
}

std::string fixed(double value) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(1) << value;
  return text.str();
}

std::string secondsSince(AwakeClock::time_point started) {
  std::ostringstream text;
  text << std::fixed << std::setprecision(1) << std::chrono::duration<double>(AwakeClock::now() - started).count()
       << " s";
  return text.str();
}

// "at share ... (how in seconds)".
std::string splitReason(const AneFfnPrepared &prepared, ops::AneFfn::Shares shares, ops::AneFfn::Rows rows,
                        uint32_t units, bool given, const std::string &timed, const std::string &how) {
  std::ostringstream reason;
  reason << std::fixed << std::setprecision(2) << "at " << (given ? "the given share " : "share ");
  if (rows.oneStep)
    reason << static_cast<double>(shares.oneStep) / units << " for chunks of " << rows.oneStep << " rows or more";
  if (rows.oneStep && rows.twoSteps) reason << " and ";
  if (rows.twoSteps)
    reason << static_cast<double>(shares.twoSteps) / units << " in two steps from " << rows.twoSteps << " rows";
  reason << timed << ", " << fixed(100.0 * prepared.verified.error)
         << "% from the GPU alone on the Neural Engine's part (" << how << ")";
  return reason.str();
}

// Why `step` failed, or none; rethrows a cancelled start, an interrupted wait for the ANE and a stopped backend.
std::optional<std::string> failed(const AneFfnModel &model, const std::function<bool()> &cancelled,
                                  const std::function<void()> &step, bool &refused) {
  try {
    step();
    return std::nullopt;
  } catch (const ane::Interrupted &) {
    throw;
  } catch (const std::exception &error) {
    if ((cancelled && cancelled()) || !model.healthy()) throw;
    refused = dynamic_cast<const ane::Refused *>(&error);
    return error.what();
  }
}

void limitChannels(const AneFfnModel &model, uint32_t &most) {
  most = ops::AneFfn::limitedUnits(model.units);
  logLine("The Neural Engine refused the FFN split's functions of more than ", grouped(ops::AneFfn::kMostAneChannels),
          " channels; the split takes ", most, " of its ", model.units, " units at most.");
}

// `step`, which compiles a split that gives the ANE `aneUnits` within
// `most`, run again with `most` the units within ops::AneFfn::kMostAneChannels
// where the Neural Engine refuses it and those were more, before the refusal
// counts: functions of more compile on some Macs only.
template <class Step> auto withinLimit(const AneFfnModel &model, uint32_t &most, uint32_t aneUnits, const Step &step) {
  try {
    return step();
  } catch (const ane::Refused &) {
    if (model.simdgroupMma || std::min(aneUnits, most) <= ops::AneFfn::limitedUnits(model.units)) throw;
  }
  limitChannels(model, most);
  return step();
}

// Whether a start can take the record: units the plan holds, and least rows its functions hold.
bool takeable(const Calibration &record, uint32_t maxAneUnits, bool mma) {
  const ops::AneFfn::Shares shares{record.aneUnits, record.twoStepUnits};
  return shares.most() <= maxAneUnits &&
         (!record.aneUnits || (!record.minimumRows && record.twoStepUnits) ||
          (record.minimumRows >= ops::AneFfn::minimumFunctionRows(mma) &&
           record.minimumRows < (record.twoStepUnits ? ops::AneFfn::twoStepRows(mma) : ops::AneFfn::kMaximumRows + 1)));
}

AneFfnStart decide(const AneFfnModel &model, const AneFfnSetting &setting, RequestedContext requested,
                   const std::function<EngineMemoryPlanResult(uint64_t)> &planMemory,
                   const std::function<bool()> &cancelled) {
  const uint32_t without = contextOf(planMemory(0));
  const auto gpuAlone = [&](Kind kind, std::string reason, uint32_t context) {
    AneFfnStart start;
    start.outcome = {kind, std::move(reason), context, without};
    start.requested = requested;
    return start;
  };
  if (std::optional<std::pair<Kind, std::string>> off = notRunning(model, setting))
    return gpuAlone(off->first, std::move(off->second), without);
  const std::optional<uint32_t> given =
      setting.given ? std::optional(ane_ffn::nearestUnits(setting.given->share, model.units)) : std::nullopt;
  // Whether a command of two steps queues no more evaluations than the Neural Engine holds in flight.
  const bool twoSteps = ops::AneFfn::fits(model.layers, ops::AneFfn::Steps::Two);
  const bool mma = model.simdgroupMma;
  const uint32_t givenRows = setting.given
                                 ? setting.given->minimumRows.value_or(mma ? 256 : ops::AneFfn::kMinimumRows)
                                 : 0;
  if (given && (givenRows < ops::AneFfn::minimumFunctionRows(mma) || givenRows > ops::AneFfn::kMaximumRows ||
                (!mma && twoSteps && givenRows >= ops::AneFfn::kTwoStepRows)))
    throw std::invalid_argument("ANE FFN split has no function of " + std::to_string(givenRows) + " rows");

  // The split's memory comes out of the KV cache.
  const Least least = leastOf(model, setting, requested.tokens, without);
  const auto planWith = [&](uint32_t aneUnits) { return planMemory(model.plannedBytes(aneUnits)); };
  const auto contextWith = [&](uint32_t aneUnits) { return contextOf(planWith(aneUnits)); };
  // The most units in [low, high] whose plan holds the least context; low's must.
  const auto most = [&](uint32_t low, uint32_t high) {
    while (low < high) {
      const uint32_t middle = low + (high - low + 1) / 2;
      if (contextWith(middle) >= least.context)
        low = middle;
      else
        high = middle - 1;
    }
    return low;
  };
  if (const uint32_t leaves = contextWith(least.units); leaves < least.context) {
    if (!requested.tokens)
      return gpuAlone(Kind::Refused, given ? "it leaves no memory for context" : "it leaves less than half of the context",
                      without);
    const std::string asked = requested.relaunch
                                  ? "the first engine's context of " + grouped(requested.tokens) + " tokens"
                                  : "--max-context " + std::to_string(requested.tokens);
    return gpuAlone(Kind::Refused,
                    requested.tokens > without ? "the GPU alone does not hold " + asked + " either"
                                               : asked + " cannot be held with it",
                    leaves);
  }
  const uint32_t maxAneUnits = given ? least.units : most(least.units, model.units - 1);
  const auto planned = [&](uint32_t aneUnits, Kind kind, std::string reason) {
    EngineMemoryPlanResult plan = planWith(aneUnits);
    if (!plan.plan) throw std::logic_error("the memory plan does not hold the split it chose");
    AneFfnStart start;
    start.outcome = {kind, std::move(reason), contextOf(plan), without};
    start.plan = std::move(plan.plan);
    start.requested = requested;
    return start;
  };

  // One step from the given rows, two at the same share from kTwoStepRows.
  if (given) {
    logLine("Setting up the Neural Engine FFN split (splash serve --disable-ane keeps the FFN on the GPU).");
    const auto started = AwakeClock::now();
    const uint32_t pipelineRows =
        !twoSteps ? 0 : mma ? std::max(givenRows, 2 * ops::AneFfn::kMmaMinimumRows) : ops::AneFfn::kTwoStepRows;
    ops::AneFfn::Rows rows{givenRows == pipelineRows ? 0 : givenRows, pipelineRows};
    uint32_t units = *given;
    const auto shares = [&] { return ops::AneFfn::Shares{rows.oneStep ? units : 0, rows.twoSteps ? units : 0}; };
    AneFfnPrepared prepared;
    bool refused = false;
    const auto prepare = [&] { return model.prepare(shares(), rows, false); };
    std::optional<std::string> reason =
        failed(model, cancelled, [&] { prepared = withinLimit(model, units, units, prepare); }, refused);
    // On Apple7/8 the given share stays fixed when the split switches to one step.
    if (reason && mma && rows.twoSteps) {
      logWarning("Neural Engine FFN split cannot run two steps (", *reason, "); its chunks run one at a time.");
      rows = {givenRows, 0};
      reason = failed(model, cancelled, [&] { prepared = prepare(); }, refused);
    }
    if (reason) return gpuAlone(Kind::Unavailable, *reason, contextWith(*given));
    AneFfnStart start = planned(*given, Kind::Split,
                                splitReason(prepared, shares(), rows, model.units, true, "",
                                            "set up in " + secondsSince(started)));
    start.split = std::move(prepared.split);
    return start;
  }
  // One refusal calibrates again; two in a row keep the FFN on the GPU (ane_ffn::Calibration).
  std::optional<Calibration> calibration = setting.recalibrate ? std::nullopt : model.recall(maxAneUnits);
  if (calibration && !takeable(*calibration, maxAneUnits, mma)) calibration.reset();
  if (calibration && !calibration->aneUnits && calibration->refusals != 1)
    return gpuAlone(Kind::Unavailable, calibration->withoutSplit(), without);
  AneFfnStart start = planned(maxAneUnits, Kind::Pending, "set up once the engine has prefilled a full chunk");
  start.maxAneUnits = maxAneUnits;
  start.calibration = std::move(calibration);
  return start;
}

} // namespace

AneFfnSetting AneFfnSetting::fromGiven(std::optional<double> share, std::optional<uint32_t> minimumRows) {
  if (!share) {
    if (minimumRows) throw std::invalid_argument("ANE FFN least chunk rows given without a share");
    return {};
  }
  if (*share == 0.0) return {.enabled = false};
  return {.given = Given{*share, minimumRows}};
}

AneFfnStart startAneFfn(const AneFfnModel &model, const AneFfnSetting &setting, RequestedContext requested,
                        const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory,
                        const std::function<bool()> &cancelled) {
  AneFfnStart start = decide(model, setting, requested, planMemory, cancelled);
  logOutcome(start.outcome, model, setting, requested);
  return start;
}

AneFfnFinished finishAneFfn(const AneFfnModel &model, const AneFfnStart &start, double prefillMilliseconds,
                            const std::function<bool()> &cancelled) {
  if (start.outcome.kind != Kind::Pending) throw std::logic_error("the Neural Engine split was not left to set up");
  const uint32_t maxAneUnits = start.maxAneUnits;
  const bool mma = model.simdgroupMma;
  const std::optional<Calibration> &calibration = start.calibration;
  logLine("Setting up the Neural Engine FFN split (splash serve --disable-ane keeps the FFN on the GPU).");
  const auto started = AwakeClock::now();
  const auto finished = [&](Kind kind, std::string reason, std::unique_ptr<ops::AneFfn> split = {}) {
    AneFfnFinished result{std::move(split), start.outcome};
    result.outcome.kind = kind;
    result.outcome.reason = std::move(reason);
    logOutcome(result.outcome, model, {}, start.requested);
    return result;
  };
  // What the next start does once this one tried to remember `record`.
  const auto keep = [&](const Calibration &record) {
    return Calibration::nextStart(model.remember(maxAneUnits, record) ? record : calibration);
  };
  const auto sharesOf = [](const Calibration &record) {
    return ops::AneFfn::Shares{record.aneUnits, record.twoStepUnits};
  };
  const auto rowsOf = [mma](const Calibration &record) {
    return ops::AneFfn::Rows{record.minimumRows, record.twoStepUnits ? ops::AneFfn::twoStepRows(mma) : 0};
  };
  const auto take = [&](AneFfnPrepared &prepared, const Calibration &record) {
    if (!prepared.split) return;
    prepared.split->setRows(rowsOf(record));
    prepared.split->setBreaker(ane_ffn::Breaker(record.gpu, record.mixer));
  };
  const auto serve = [&](AneFfnPrepared prepared, const Calibration &record, const std::string &timed,
                         const std::string &how) {
    std::string reason = splitReason(prepared, sharesOf(record), rowsOf(record), model.units, false, timed,
                                     how + " in " + secondsSince(started));
    return finished(Kind::Split, std::move(reason), std::move(prepared.split));
  };
  bool refusal = false;
  const auto failure = [&](const std::function<void()> &step) { return failed(model, cancelled, step, refusal); };
  try {
    // The rest of the prefill's layer of a full chunk on the GPU alone, beside its FFN layer.
    const double layerNow = prefillMilliseconds / model.layers;
    const auto mixerBeside = [&](double gpuAlone) { return std::max(0.0, layerNow - gpuAlone); };
    // A calibration taken on a busier Mac than this one is now does not serve. Load only lengthens a timing, so one
    // shorter than now is a quieter Mac's and serves; but load on the FFN alone shortens the mixer beside it.
    std::string readings;
    const auto quiet = [&](const std::string &what, double then, double now, double pace = 1.0) {
      const std::string reading = "its " + what + ' ' + fixed(then) + " ms, " + fixed(now) + " now";
      readings += ", " + reading;
      if (then <= (1.0 + kBusier) * pace * now) return true;
      logLine("The Neural Engine FFN split's calibration was taken on a busier Mac (", reading,
              "); the start calibrates it again.");
      return false;
    };
    const auto quietGpu = [&] {
      const double then = calibration->alone, now = model.timeAlone();
      const double layerThen = calibration->gpu[1].milliseconds + calibration->mixer;
      // The GPU's clock falls with its heat, for the prefill and the FFN alike.
      return quiet("FFN on the GPU alone", then, now, std::max(1.0, layerThen / layerNow)) &&
             quiet("mixer", layerThen - then, mixerBeside(std::min(then, now)));
    };
    if (calibration && calibration->aneUnits && quietGpu()) {
      // Refusals count in a row: a split that serves clears them, another failure keeps the calibration.
      AneFfnPrepared prepared;
      if (const auto reason =
              failure([&] { prepared = model.prepare(sharesOf(*calibration), rowsOf(*calibration), false); }))
        return finished(Kind::Unavailable, "its remembered share's split was not prepared: " + *reason + "; " +
                                               keep(refusal ? ane_ffn::refused(calibration) : *calibration));
      if (quiet("check on the Neural Engine", calibration->verified, prepared.verified.milliseconds)) {
        if (Calibration served = *calibration; std::exchange(served.refusals, 0)) model.remember(maxAneUnits, served);
        take(prepared, *calibration);
        return serve(std::move(prepared), *calibration, "", "set up as calibrated before" + readings);
      }
    }

    ane_ffn::Timings timings = model.time(maxAneUnits);
    timings.mixer = mixerBeside(timings.gpuAlone);
    // Lowered where the Neural Engine refuses more (withinLimit).
    uint32_t most = maxAneUnits;
    const auto within = [&](uint32_t aneUnits) { return std::min(aneUnits, most); };
    const auto choice = [&](const ane_ffn::Model &fitted, double alone) {
      return ane_ffn::choose(fitted, alone, model.units, most);
    };
    const std::string layer = " ms per " + std::to_string(ops::AneFfn::kMaximumRows) + "-row FFN layer";
    unsigned gaveWay = 0; // two steps the Neural Engine refused: a start of no gain keeps them (Calibration)
    const auto noGain = [&](std::string reason) {
      return finished(Kind::NoGain, std::move(reason) + " (calibrated in " + secondsSince(started) + "; " +
          (gaveWay ? keep(ane_ffn::refused(calibration)) : "the next start calibrates again") + ")");
    };
    const ane_ffn::Model fitted = ane_ffn::fit(timings.low, timings.high);
    const std::optional<uint32_t> first = choice(fitted, timings.gpuAlone);
    // Two steps overlap one half's evaluation with the other's mixer, so they compare with a whole layer.
    const ane_ffn::Model pipelined = ane_ffn::twoSteps(fitted, timings);
    const double pipelinedAlone = timings.gpuAlone + timings.mixer;
    const auto twoStepTime = [&](uint32_t share) { return pipelined(static_cast<double>(share) / model.units); };
    std::optional<uint32_t> two = ops::AneFfn::fits(model.layers, ops::AneFfn::Steps::Two)
                                      ? choice(pipelined, pipelinedAlone) : std::nullopt;
    if (!first && !two)
      return noGain("no Neural Engine split beats its " + fixed(timings.gpuAlone) + layer + " by enough");
    // The one-step functions serve where their chunks gain even if only two steps' fit chose the units.
    const uint32_t units = first ? *first : *two;
    const auto sharesAt = [&](uint32_t aneUnits) {
      return ops::AneFfn::Shares{within(aneUnits), within(two.value_or(0))};
    };
    const auto anyRows = [&] {
      return ops::AneFfn::Rows{ops::AneFfn::minimumFunctionRows(mma), two ? ops::AneFfn::twoStepRows(mma) : 0};
    };
    const auto timedSplit = [&](uint32_t aneUnits) {
      AneFfnPrepared split = withinLimit(model, most, std::max(aneUnits, two.value_or(0)),
                                         [&] { return model.prepare(sharesAt(aneUnits), anyRows(), true); });
      if (split.chunks.functions.empty()) throw std::logic_error("the split's chunks were not timed");
      return split;
    };
    // A refit that fails or slows any chunk keeps the first units. Timed first, so that no two splits are held.
    const auto refitting = [&](const char *failed, const auto &step) {
      if (const std::optional<std::string> reason = failure(step))
        logLine("The Neural Engine FFN split's refitted share was not ", failed, " (", *reason,
                "); its first share serves.");
    };
    std::optional<uint32_t> refitted;
    if (first)
      refitting("found", [&] {
        const ane_ffn::Timing at = withinLimit(model, most, units, [&] { return model.timeAt(within(units)); });
        refitted = choice(ane_ffn::refit(fitted, at.share, at.split), at.alone);
      });
    const auto shareOf = [&](uint32_t aneUnits) {
      std::ostringstream text;
      text << std::fixed << std::setprecision(2) << static_cast<double>(aneUnits) / model.units;
      return text.str();
    };
    AneFfnPrepared prepared;
    const auto fittedTwo = two;
    const auto givingWay = mma && first && two ? AwakeClock::now() : AwakeClock::time_point{};
    std::string refusedFor;
    for (;;) {
      try {
        prepared = timedSplit(units);
        break;
      } catch (const ane::Refused &error) {
        if (!mma || (cancelled && cancelled()) || !model.healthy()) throw;
        if (!first || !two) {
          // Try the channel cap once after the two-step give-way has run its course.
          if (sharesAt(units).most() <= ops::AneFfn::limitedUnits(model.units)) throw;
          limitChannels(model, most);
          continue;
        }
        refusedFor = secondsSince(givingWay);
        ++gaveWay;
        const std::string at = shareOf(*two);
        uint32_t lower = *two - 1;
        while (lower >= units && !ane_ffn::gainsEnough(twoStepTime(lower), pipelinedAlone))
          --lower;
        if (lower >= units) two = lower;
        else two.reset();
        logLine("Neural Engine FFN split at share ", shareOf(units), " with two steps at ", at,
                " was refused (", error.what(), "); ",
                two ? "two steps try " + shareOf(*two) : std::string("one step tries alone"), ".");
      }
    }
    if (gaveWay)
      logLine("Neural Engine FFN split's two steps gave way ", gaveWay, gaveWay == 1 ? " time" : " times", ", ",
              shareOf(*fittedTwo), " to ", two ? shareOf(*two) : std::string("one step alone"), ", refused for ",
              refusedFor, ".");
    uint32_t chosen = units;
    std::optional<std::string> unprepared;
    if (refitted && within(*refitted) != within(units)) {
      const ane_ffn::ChunkTimings firstChunks = std::move(prepared.chunks);
      prepared.split.reset();
      std::optional<AneFfnPrepared> candidate;
      refitting("prepared", [&] { candidate = timedSplit(*refitted); });
      if (candidate && ane_ffn::slowerNowhere(candidate->chunks, firstChunks)) {
        prepared = std::move(*candidate);
        chosen = *refitted;
      } else {
        candidate.reset();
        unprepared = failure([&] { prepared = model.prepare(sharesAt(units), anyRows(), false); });
        prepared.chunks = firstChunks;
      }
    }
    const ane_ffn::ChunkTimings &chunks = prepared.chunks;
    const ane_ffn::ChunkTimings::Function &largest = chunks.functions.front();
    const std::string timed = fixed(largest.split) + " ms per " + std::to_string(largest.rows) +
                              "-row FFN layer against " + fixed(ane_ffn::gpuAlone(chunks.gpu)(largest.rows)) +
                              " on the GPU alone";
    // Each kind serves only where it gains; one step only below the commands two steps take.
    std::optional<uint32_t> least = ane_ffn::minimumRows(chunks);
    if (two && least && *least >= ops::AneFfn::twoStepRows(mma)) least.reset();
    if (!least && !two) return noGain("no chunk of the Neural Engine split beats it by enough, " + timed);
    // The refusals recalled stay in the record until its split serves.
    Calibration made{within(chosen), least.value_or(0), chunks.gpu, calibration ? calibration->refusals : 0,
                     within(two.value_or(0)), mixerBeside(chunks.gpu[1].milliseconds),
                     std::max(timings.low.alone, timings.gpuAlone),
                     prepared.verified.milliseconds};
    if (unprepared)
      return finished(Kind::Unavailable, "its calibrated share's split was not prepared again: " + *unprepared + "; " +
                                             keep(refusal ? ane_ffn::refused(calibration, made) : made));
    take(prepared, made);
    const std::string pipelinedTimed =
        two ? "; two steps " + fixed(twoStepTime(within(*two))) + " ms per " +
                  std::to_string(ops::AneFfn::kMaximumRows) + "-row layer by the fit against " +
                  fixed(pipelinedAlone)
            : std::string();
    AneFfnFinished result = serve(std::move(prepared), made, ": " + timed + pipelinedTimed, "calibrated");
    made.refusals = 0;
    model.remember(maxAneUnits, made);
    return result;
  } catch (const ane::Interrupted &) {
    throw;
  } catch (const std::exception &error) {
    if ((cancelled && cancelled()) || !model.healthy()) throw;
    if (!dynamic_cast<const ane::Refused *>(&error)) return finished(Kind::Unavailable, error.what());
    return finished(Kind::Unavailable, error.what() + ("; " + keep(ane_ffn::refused(calibration))));
  }
}

bool aneFfnRefused(const AneFfnModel &model, const AneFfnSetting &setting, uint32_t requestedContextTokens,
                   const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory) {
  if (notRunning(model, setting)) return false;
  const Least least = leastOf(model, setting, requestedContextTokens, contextOf(planMemory(0)));
  return contextOf(planMemory(model.plannedBytes(least.units))) < least.context;
}

} // namespace splash::engine
