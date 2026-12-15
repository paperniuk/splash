#pragma once

#include "engine/RuntimeResources.hpp"
#include "model/ElasticPool.hpp"
#include <memory>
#include <string_view>
#include <utility>

namespace splash::model { class AdapterExecutionView; }
namespace splash::engine {
// Available only in the separately linked instrumented Bootstrap object.
struct RegistryInstrumentation {
  static std::shared_ptr<const model::AdapterExecutionView> pin(std::string_view path, std::string_view version);
  static std::shared_ptr<const model::AdapterExecutionView> loaded(std::string_view path);
  static std::shared_ptr<ops::AneFfn> lease(const model::AdapterExecutionView &view);
  static model::PoolState state();
  static uint64_t release(uint64_t bytes);
  static void idle();
  static void collect();
  static size_t tombstones();
  static void beforeOptional(std::function<void()> callback);
  static void afterOptional(std::function<void()> callback);
  static void beforePublication(std::function<void(unsigned)> callback);
  static void beforeResidentValidation(std::function<void()> callback);
  static void beforeAnePlanning(std::function<void(unsigned)> callback);
  static void preparationBackend(std::function<void(metal::MetalBackend &)> callback);
  static void beforeAneWork(std::function<void()> callback);
  static void afterOptionalOom(std::function<void()> callback);
  static uint64_t gpuPreparationBytes();
  static uint64_t providerCalls();
  static std::string providerVersion();
  static uint64_t optionalDenials();
  static uint64_t optionalPreparationBytes();
  static std::pair<uint64_t, uint64_t> arrowAdmissionBytes();
};
class RegistryTestAccess {
public:
  static void install(RuntimeResources &resources, std::unique_ptr<ops::AneFfn> split) {
    resources.aneFfn_ = std::move(split);
    resources.aneFfnPending_.reset();
  }
  static void markPending(RuntimeResources &resources) { resources.aneFfnPending_.emplace(); }
};
}
