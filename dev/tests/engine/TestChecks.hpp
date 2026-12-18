#pragma once

// Checks that throw a message naming what failed.

#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

namespace splash::test {

inline void require(bool value, std::string_view message) {
  if (!value) throw std::runtime_error(std::string(message));
}

// The cases a test skipped because shader validation cannot compile their
// pipelines (unlessUnvalidatable), by pipeline, and whether skipping is on.
struct ValidationSkips {
  bool on = false;
  int cases = 0;
  std::map<std::string, int> pipelines;
};
inline ValidationSkips &validationSkips() {
  static ValidationSkips skips;
  return skips;
}

// Turns skipping on for a test whose device is Apple7/8 (`apple7Or8`, its
// DeviceCapabilities::isApple7Or8) under MTL_SHADER_VALIDATION=1, and only
// there. On Apple7/8 under macOS 27.3 (Xcode 27.2), validation's instrumented
// compile cannot fold the constants of MPP's software matmul2d ("expression
// could not be resolved to a constant at device compile time"): 1,923 of
// 1.8.2-m1's 6,101 kernels build only without validation on an M1 Pro, while
// an M3 Ultra builds all of them with it.
inline void skipUnvalidatableOn(bool apple7Or8) {
  const char *validation = std::getenv("MTL_SHADER_VALIDATION");
  validationSkips().on = apple7Or8 && validation && std::string_view(validation) == "1";
}

// Whether `error` is shader validation failing to compile a pipeline where
// skipping is on (skipUnvalidatableOn); any other failure is not.
inline bool unvalidatable(const std::exception &error) {
  return validationSkips().on &&
         std::string_view(error.what()).find("could not be resolved to a constant at device compile time") !=
             std::string_view::npos;
}

// Notes a case `what` that shader validation stopped (unvalidatable): its
// pipeline is named on stdout the first time, and at exit how many cases each
// such pipeline skipped.
inline void noteUnvalidatable(std::string_view what, const std::exception &error) {
  ValidationSkips &skips = validationSkips();
  if (skips.pipelines.empty())
    std::atexit([] {
      const ValidationSkips &skipped = validationSkips();
      std::printf("shader validation could not compile %zu pipeline(s); cases skipped:", skipped.pipelines.size());
      for (const auto &[pipeline, cases] : skipped.pipelines) std::printf(" %s x%d", pipeline.c_str(), cases);
      std::printf("\n");
    });
  const std::string_view message(error.what());
  constexpr std::string_view kNamed = "Metal pipeline ";
  const size_t at = message.find(kNamed);
  const std::string pipeline =
      at == std::string_view::npos
          ? std::string(what)
          : std::string(message.substr(at + kNamed.size(), message.find(':', at) - at - kNamed.size()));
  ++skips.cases;
  if (skips.pipelines[pipeline]++ == 0) {
    std::printf("SKIP %.*s: shader validation cannot compile %s here; its cases are skipped\n", int(what.size()),
                what.data(), pipeline.c_str());
    std::fflush(stdout);
  }
}

// Runs one case of a Metal test, skipping it where shader validation cannot
// compile a pipeline it needs (unvalidatable, noteUnvalidatable); the test's
// other cases still run, validated. Whether the case ran.
template <class F> bool unlessUnvalidatable(std::string_view what, F run) {
  try {
    run();
    return true;
  } catch (const std::exception &error) {
    if (!unvalidatable(error)) throw;
    noteUnvalidatable(what, error);
    return false;
  }
}

// A test's word for success (`word`, "PASS" or "passed"), saying how many cases
// it skipped under validation if any (unlessUnvalidatable), so a skip never
// reads as a plain pass.
inline std::string passed(std::string_view word = "PASS") {
  const int cases = validationSkips().cases;
  return std::string(word) +
         (cases ? ", " + std::to_string(cases) + " case" + (cases == 1 ? "" : "s") + " skipped under validation" : "");
}

// How many times slower this build runs than the tests' own (-O2, no
// sanitizer), as measured on the cache's suites on m64 at rc/1.7.4:
// ThreadSanitizer ran persistent-cache in 9.0 s against 0.3 s and
// engine-cache in 46 s against 1.7 s; AddressSanitizer with UBSan in 1.4 s
// and 6.8 s.
inline constexpr double kBuildSlowdown =
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    30.0;
#elif __has_feature(address_sanitizer)
    5.0;
#else
    1.0;
#endif
#else
    1.0;
#endif

// A wall-clock bound set in the tests' own build, as this build holds it: a
// sanitizer build scales time bounds by its measured slowdown
// (kBuildSlowdown), never by a bound of a test's own.
inline constexpr double timeBound(double milliseconds) noexcept { return milliseconds * kBuildSlowdown; }

// run must fail with an error whose message contains expected, so that an
// unrelated failure does not count as the rejection.
template <class F> void rejects(F run, std::string_view expected, const std::string &message) {
  try {
    run();
  } catch (const std::exception &error) {
    if (std::string_view(error.what()).find(expected) != std::string_view::npos) return;
    throw std::runtime_error(message + ": failed with \"" + error.what() + "\", not \"" + std::string(expected) +
                             "\"");
  }
  throw std::runtime_error(message);
}

} // namespace splash::test
