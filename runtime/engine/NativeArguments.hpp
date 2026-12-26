#pragma once

#include "engine/Engine.hpp"
#include "engine/RuntimeResources.hpp"

#include <cstdint>
#include <stdexcept>

namespace splash::engine {

class UsageError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class ModelRootError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The serve-native command line; server/server.py `_native_command` writes it.
struct NativeArguments final {
  // Its model is as served for maxContext (model::servedFor); an empty cacheRoot stands for
  // ~/Library/Caches/Splash/prefix-cache.
  RuntimeResourcesConfig resources{.cacheDisk = {.automatic = true}};
  // Zero for auto.
  uint32_t maxContext = 0;
  SchedulerConfig scheduling;
  // Apple7/8's prefill bounds (EngineConfig); 0 contended rows for the GPU family's default.
  double prefillCommandMilliseconds = kDefaultPrefillCommandMilliseconds;
  bool prefillBoundPerBuffer = EngineConfig{}.prefillBoundPerBuffer;
  uint32_t contendedPrefillRows = 0;
  uint32_t gpuSharePercent = 100;
  bool preventIdleSleep = true;
};

// Also inspects the model root. Throws UsageError or ModelRootError. Only `apple7Or8` takes the options of that family.
[[nodiscard]] NativeArguments parseNativeArguments(int argc, const char *const *argv, bool apple7Or8);

} // namespace splash::engine
