#include "engine/Bootstrap.hpp"
#include "StderrLine.hpp"
#include "model/AdapterExecution.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/ElasticPool.hpp"
#include "model/ModelPools.hpp"
#include "model/WeightStore.hpp"
#include "metal/abi/ExecutionGeometry.h"
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
#include "../../dev/tests/engine/RegistryInstrumentation.hpp"
#endif

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <sstream>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>

namespace splash::engine {
namespace {
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
std::function<void()> beforeOptionalAdmission;
std::function<void()> afterOptionalAdmission;
std::function<void(unsigned)> beforePublicationAllocation;
std::function<void(unsigned)> beforeAnePlanning;
std::function<void()> beforeResidentValidation;
std::function<void(metal::MetalBackend &)> onPreparationBackend;
std::function<void()> beforeAneWork;
std::function<void()> afterOptionalOom;
uint64_t instrumentedProviderCalls = 0;
uint64_t instrumentedOptionalDenials = 0;
std::string instrumentedProviderVersion;
uint64_t instrumentedArrowResidentEstimate = 0;
uint64_t instrumentedArrowPreparationEstimate = 0;
uint64_t instrumentedOptionalPreparationBytes = 0;
uint64_t instrumentedGpuPreparationBytes = 0;
#endif

struct ArrowPackage final {
  std::vector<std::filesystem::path> tasks;
  std::vector<std::filesystem::path> general;
  std::map<std::filesystem::path, std::string> sourceFiles;
  uint32_t topK = 0;
  float temperature = 1.0F;
  std::optional<int64_t> seed;
};

// A router owns no weights or model/tokenizer changes: all inference updates
// come from the manifest sources. Reject rather than silently ignore additions.
bool arrowHasValue(id value) {
  if (!value || value == [NSNull null]) return false;
  if ([value isKindOfClass:[NSNumber class]] &&
      CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) return [value boolValue];
  if ([value isKindOfClass:[NSArray class]] || [value isKindOfClass:[NSDictionary class]])
    return [value count] != 0;
  if ([value isKindOfClass:[NSString class]]) return [value length] != 0;
  return true;
}

void validateArrowContents(const std::filesystem::path &package, NSDictionary *adapter,
                           NSDictionary *sources, NSDictionary *route) {
  for (const auto &entry : std::filesystem::directory_iterator(package)) {
    const std::string name = entry.path().filename().string();
    const bool metadata = name == "adapter_config.json" || name == "splash_arrow_sources.json" ||
        name == "README.md" || name == "LICENSE" || name == "LICENSE.md" || name == ".gitattributes";
    if (!metadata || entry.is_symlink() || !entry.is_regular_file())
      throw std::invalid_argument("unsupported Arrow router asset: " + name);
  }
  static NSSet<NSString *> *manifestFields = [NSSet setWithArray:@[
      @"format", @"task_adapters", @"general_adapters"]];
  static NSSet<NSString *> *routeFields = [NSSet setWithArray:@[
      @"top_k", @"router_temperature", @"use_gks", @"rng_seed"]];
  for (id key in sources)
    if (![key isKindOfClass:[NSString class]] || ![manifestFields containsObject:key])
      throw std::invalid_argument("unknown Arrow source manifest field");
  for (id key in route)
    if (![key isKindOfClass:[NSString class]] || ![routeFields containsObject:key])
      throw std::invalid_argument("unknown Arrow router configuration field");

  // These are descriptive or training-only PEFT fields. They do not supply
  // router weights; each source's own config governs its factors.
  static NSSet<NSString *> *metadataFields = [NSSet setWithArray:@[
      @"peft_type", @"peft_version", @"task_type", @"auto_mapping",
      @"base_model_name_or_path", @"revision", @"inference_mode", @"r",
      @"target_modules", @"lora_alpha", @"lora_dropout", @"megatron_core",
      @"init_lora_weights", @"arrow_config"]];
  static NSSet<NSString *> *neutralFields = [NSSet setWithArray:@[
      @"exclude_modules", @"layers_to_transform", @"layers_pattern",
      @"fan_in_fan_out", @"use_rslora", @"modules_to_save", @"rank_pattern",
      @"alpha_pattern", @"megatron_config", @"trainable_token_indices",
      @"loftq_config", @"eva_config", @"corda_config", @"astra_config",
      @"lora_ga_config", @"use_dora", @"velora_config", @"alora_invocation_tokens",
      @"use_qalora", @"qalora_group_size", @"monteclora_config",
      @"layer_replication", @"runtime_config", @"lora_bias", @"target_parameters",
      @"use_bdlora", @"kasa_config", @"ensure_weight_tying"]];
  for (id key in adapter) {
    if (![key isKindOfClass:[NSString class]])
      throw std::invalid_argument("invalid Arrow adapter configuration field");
    if ([metadataFields containsObject:key]) continue;
    if ([key isEqualToString:@"alora_invocation_tokens"] && adapter[key] != [NSNull null])
      throw std::invalid_argument("Arrow router alora_invocation_tokens needs an inference implementation");
    if ([key isEqualToString:@"bias"]) {
      if (arrowHasValue(adapter[key]) && ![adapter[key] isEqual:@"none"])
        throw std::invalid_argument("Arrow router bias needs an inference implementation");
    } else if ([key isEqualToString:@"runtime_config"] && arrowHasValue(adapter[key])) {
      id runtime = adapter[key];
      if (![runtime isKindOfClass:[NSDictionary class]] ||
          [(NSDictionary *)runtime count] != 1 ||
          ![(NSDictionary *)runtime objectForKey:@"ephemeral_gpu_offload"] ||
          CFGetTypeID((__bridge CFTypeRef)runtime[@"ephemeral_gpu_offload"]) != CFBooleanGetTypeID())
        throw std::invalid_argument("unsupported Arrow runtime_config");
      // Offloading changes placement, not the router computation.
    } else if ([neutralFields containsObject:key]) {
      // PEFT's default qalora_group_size is inert when use_qalora is false.
      if ([key isEqualToString:@"qalora_group_size"] && !arrowHasValue(adapter[@"use_qalora"]))
        continue;
      if (arrowHasValue(adapter[key]))
        throw std::invalid_argument("unsupported Arrow router configuration: " +
                                    std::string([key UTF8String]));
    } else {
      throw std::invalid_argument("unknown Arrow adapter configuration: " + std::string([key UTF8String]));
    }
  }
  for (NSString *field in @[@"r", @"lora_alpha", @"lora_dropout"]) {
    id value = adapter[field];
    if (!value || value == [NSNull null]) continue;
    if (![value isKindOfClass:[NSNumber class]] ||
        CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID() ||
        !std::isfinite([value doubleValue]) ||
        ([field isEqualToString:@"lora_dropout"] &&
            ([value doubleValue] < 0 || [value doubleValue] > 1)) ||
        ([field isEqualToString:@"r"] &&
            ([value doubleValue] <= 0 || std::floor([value doubleValue]) != [value doubleValue])))
      throw std::invalid_argument("invalid Arrow adapter configuration: " + std::string(field.UTF8String));
  }
  id targets = adapter[@"target_modules"];
  if (targets && targets != [NSNull null]) {
    if ([targets isKindOfClass:[NSArray class]]) {
      for (id target in targets)
        if (![target isKindOfClass:[NSString class]])
          throw std::invalid_argument("Arrow target_modules must contain strings");
    } else if (![targets isKindOfClass:[NSString class]]) {
      throw std::invalid_argument("Arrow target_modules must be a string or array");
    }
  }
  id inference = adapter[@"inference_mode"];
  if (inference && inference != [NSNull null] &&
      (![inference isKindOfClass:[NSNumber class]] ||
       CFGetTypeID((__bridge CFTypeRef)inference) != CFBooleanGetTypeID()))
    throw std::invalid_argument("Arrow inference_mode must be boolean");
  if (arrowHasValue(adapter[@"task_type"]) && ![adapter[@"task_type"] isEqual:@"CAUSAL_LM"])
    throw std::invalid_argument("Arrow task_type needs a compatible model task");
  id init = adapter[@"init_lora_weights"];
  if (init && init != [NSNull null] &&
      !([init isKindOfClass:[NSNumber class]] &&
        CFGetTypeID((__bridge CFTypeRef)init) == CFBooleanGetTypeID()) &&
      !([init isKindOfClass:[NSString class]] &&
        [@[@"gaussian", @"eva", @"orthogonal", @"mica", @"nora"] containsObject:init]))
    throw std::invalid_argument("Arrow initialization needs transformed base weights");
}

std::optional<ArrowPackage> readArrowPackage(const std::filesystem::path &package) {
  if (!std::filesystem::is_directory(package)) return {};
  const auto manifest = package / "splash_arrow_sources.json";
  if (!std::filesystem::exists(manifest)) return {};
  const auto config = package / "adapter_config.json";
  ArrowPackage result;
  const auto object = [&](const std::filesystem::path &path) -> NSDictionary * {
    if (std::filesystem::is_symlink(path) || !std::filesystem::is_regular_file(path) ||
        std::filesystem::file_size(path) > (1u << 20))
      throw std::invalid_argument("Arrow configuration must be a small regular file: " + path.string());
    NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!data) throw std::invalid_argument("cannot read Arrow configuration: " + path.string());
    id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![parsed isKindOfClass:[NSDictionary class]])
      throw std::invalid_argument("Arrow configuration must be a JSON object: " + path.string());
    result.sourceFiles[path] = model::weightDigest(std::span<const uint8_t>(
        static_cast<const uint8_t *>(data.bytes), data.length));
    return static_cast<NSDictionary *>(parsed);
  };
  NSDictionary *sources = object(manifest), *adapter = object(config);
  if (![sources[@"format"] isEqual:@"splash-arrow-v1"] ||
      ![adapter[@"peft_type"] isEqual:@"LORA"] ||
      ![adapter[@"arrow_config"] isKindOfClass:[NSDictionary class]])
    throw std::invalid_argument("Arrow package needs a PEFT Arrow router and splash-arrow-v1 source manifest");
  NSDictionary *route = adapter[@"arrow_config"];
  validateArrowContents(package, adapter, sources, route);
  id top = route[@"top_k"];
  if (top && top != [NSNull null] && (![top isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)top) == CFBooleanGetTypeID()))
    throw std::invalid_argument("Arrow top_k must be an integer");
  const double topValue = top && top != [NSNull null] && [top isKindOfClass:[NSNumber class]] ?
      [top doubleValue] : 3;
  if (!std::isfinite(topValue) || topValue < 1 || topValue > LORA_ARROW_MAX_TASKS ||
      std::floor(topValue) != topValue)
    throw std::invalid_argument("Arrow top_k is out of range");
  result.topK = static_cast<uint32_t>(topValue);
  id temperature = route[@"router_temperature"];
  if (temperature && temperature != [NSNull null] &&
      (![temperature isKindOfClass:[NSNumber class]] ||
       CFGetTypeID((__bridge CFTypeRef)temperature) == CFBooleanGetTypeID()))
    throw std::invalid_argument("Arrow router_temperature must be numeric");
  const double temperatureValue = temperature && temperature != [NSNull null] &&
      [temperature isKindOfClass:[NSNumber class]] ? [temperature doubleValue] : 1.0;
  if (!std::isfinite(temperatureValue) || temperatureValue <= 0 ||
      temperatureValue > std::numeric_limits<float>::max())
    throw std::invalid_argument("Arrow router_temperature must be positive and finite");
  result.temperature = static_cast<float>(temperatureValue);
  id gks = route[@"use_gks"];
  if (gks && gks != [NSNull null] &&
      (![gks isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)gks) != CFBooleanGetTypeID()))
    throw std::invalid_argument("Arrow use_gks must be boolean");
  const bool useGks = gks && gks != [NSNull null] && [gks boolValue];
  id seed = route[@"rng_seed"];
  if (seed && seed != [NSNull null]) {
    if (![seed isKindOfClass:[NSNumber class]] ||
        CFGetTypeID((__bridge CFTypeRef)seed) == CFBooleanGetTypeID())
      throw std::invalid_argument("Arrow rng_seed must be an integer");
    const double number = [seed doubleValue];
    if (!std::isfinite(number) || std::floor(number) != number ||
        number < -9007199254740991.0 || number > 9007199254740991.0)
      throw std::invalid_argument("Arrow rng_seed exceeds exact integer range");
    result.seed = static_cast<int64_t>(number);
  }
  const auto root = std::filesystem::canonical(package.parent_path());
  const auto paths = [&](NSString *field, std::vector<std::filesystem::path> &out) {
    id names = sources[field];
    if (![names isKindOfClass:[NSArray class]])
      throw std::invalid_argument("Arrow source manifest needs an array for " + std::string(field.UTF8String));
    for (id name in names) {
      const char *utf8 = [name isKindOfClass:[NSString class]] ? [name UTF8String] : nullptr;
      if (!utf8 || !*utf8 || std::filesystem::path(utf8).is_absolute())
        throw std::invalid_argument("Arrow task path must be relative to its adapter root");
      const auto path = std::filesystem::canonical(root / utf8);
      const auto relative = path.lexically_relative(root);
      if (relative.empty() || *relative.begin() == ".." || !std::filesystem::is_directory(path))
        throw std::invalid_argument("Arrow task path escapes its adapter root");
      out.push_back(path);
    }
  };
  paths(@"task_adapters", result.tasks);
  if (result.tasks.empty() || result.tasks.size() > LORA_ARROW_MAX_TASKS ||
      result.topK > result.tasks.size())
    throw std::invalid_argument("Arrow needs at least top_k task adapters");
  if (sources[@"general_adapters"] && sources[@"general_adapters"] != [NSNull null])
    paths(@"general_adapters", result.general);
  if (useGks != !result.general.empty())
    throw std::invalid_argument("Arrow use_gks and general adapter paths disagree");
  return result;
}

// macOS counts the memory Metal frees as available only a moment later, 0.5
// to 1 s after Metal's own count drops on a 24 GB Mac mini. A start's last
// check of the host's reserve waits up to this long, checking again at this
// interval, for what the start gave back: the lanes its warmups left idle
// and the state of a warmup the host refused.
constexpr auto kMemoryReleaseWait = std::chrono::seconds(2);
constexpr auto kMemoryReleasePoll = std::chrono::milliseconds(100);

// Native request admission keeps one immutable GPU snapshot per local PEFT
// directory. A changed directory publishes a new version while old requests
// retain their previous shared view. The governor admits every GPU allocation
// in one transaction and inactive versions leave first under pressure.
class RuntimeAdapterRegistry final : public model::ElasticPool,
                                     public std::enable_shared_from_this<RuntimeAdapterRegistry> {
public:
  RuntimeAdapterRegistry(metal::MetalBackend &backend, MemoryGovernor &governor,
                         const model::LoadedModel &base, model::RuntimeModel &runtime,
                         model::QwenTargetDimensions dimensions,
                         std::optional<uint32_t> physicalLayerCount,
                         std::string baseFingerprint, std::string modelLayoutFingerprint,
                         RuntimeResources &resources, const std::filesystem::path &modelRoot,
                         protocol::ProtocolLimits limits)
      : backend_(backend), governor_(governor), dimensions_(dimensions), physicalLayerCount_(physicalLayerCount),
        baseFingerprint_(std::move(baseFingerprint)),
        modelLayoutFingerprint_(std::move(modelLayoutFingerprint)), base_(base), runtime_(runtime),
        resources_(resources), limits_(limits) {
    NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:
        (modelRoot / "config.json").c_str()]];
    if (data) baseConfigJSON_.assign(static_cast<const char *>(data.bytes), data.length);
    NSData *assembly = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:
        (modelRoot / "model.json").c_str()]];
    if (assembly) installedAssemblyJSON_.assign(static_cast<const char *>(assembly.bytes), assembly.length);
  }
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
  std::shared_ptr<const model::AdapterExecutionView> loadedForTest(std::string_view path) const {
    const auto found = loaded_.find(std::string(path));
    return found == loaded_.end() ? nullptr : found->second;
  }
#endif

  class Preparation;
  std::unique_ptr<AdapterPrepareOperation> startPreparation(std::string_view path,
                                                            std::function<void()> notifier);

  std::shared_ptr<const model::AdapterExecutionView> resolve(std::string_view raw,
                                                              std::string_view expectedVersion = {}) {
    for (auto entry = retired_.begin(); entry != retired_.end();)
      if (entry->view.expired()) entry = retired_.erase(entry);
      else ++entry;
    const std::filesystem::path requested(raw);
    if (!requested.is_absolute()) throw std::invalid_argument("LoRA adapter path must be absolute");
    auto pinExpected = [&](const std::string &path,
                           std::shared_ptr<const model::AdapterExecutionView> view) {
      if (!expectedVersion.empty()) {
        if (view->versionId() != expectedVersion)
          throw std::invalid_argument("registered LoRA adapter content changed; register it again");
        const auto key = std::pair{path, std::string(expectedVersion)};
        prepared_[key] = view;
        if (!unselected_.contains(key)) selected_.insert(key);
      }
      return view;
    };
    if (!expectedVersion.empty()) {
      const auto key = std::pair{std::string(raw), std::string(expectedVersion)};
      if (const auto pinned = prepared_.find(key); pinned != prepared_.end())
        return pinned->second;
    }
    const std::string path = std::filesystem::canonical(requested).string();
    const auto arrow = readArrowPackage(path);
    if (auto found = loaded_.find(path); found != loaded_.end()) {
      try {
        found->second->checkSourceUnchanged();
        return pinExpected(path, found->second);
      } catch (const model::WeightStoreError &) {
        if (found->second.use_count() > 1) {
          retired_.push_back({path, found->second});
          needsCollection_ = true;
        }
        loaded_.erase(found);
      }
    }
    // A version retired by an alias switch may still be resident. Reuse its
    // immutable GPU view if the local package still has the same content.
    for (auto found = prepared_.lower_bound({path, ""});
         found != prepared_.end() && found->first.first == path; ++found) {
      if (!expectedVersion.empty() && found->second->versionId() != expectedVersion) continue;
      try {
        found->second->checkSourceUnchanged();
        loaded_[path] = found->second;
        // This snapshot is active again. Keeping its old retirement marker
        // would count the same GPU allocation twice in pool state and status.
        const auto *reused = found->second.get();
        std::erase_if(retired_, [reused](const Retired &entry) {
          const auto view = entry.view.lock();
          return !view || view.get() == reused;
        });
        return pinExpected(path, found->second);
      } catch (const model::WeightStoreError &) {
        continue;
      }
    }
    auto staged = stage(path, arrow, expectedVersion);
    auto &[source, taskSources, generalSources, version, estimated, preparationPeak, vocabulary] = staged;
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
    if (arrow) {
      instrumentedArrowResidentEstimate = estimated;
      instrumentedArrowPreparationEstimate = preparationPeak;
    }
#endif
    for (uint32_t attempt = 0; attempt < 2; ++attempt) {
      if (attempt) evictInactive();
      std::shared_ptr<model::AdapterExecutionView> view;
      const uint64_t arenaBytes = runtime_.additionalVocabularyBytes(vocabulary);
      if (arenaBytes > std::numeric_limits<uint64_t>::max() - preparationPeak)
        throw std::invalid_argument("LoRA adapter and vocabulary arena size overflow");
      const ClaimId claim = governor_.ledger().open({.cls = ClaimClass::Growth});
      metal::AllocationResult result;
      try {
        {
          MemoryGovernor::Scope scope(governor_, claim);
          result = governor_.allocationAdmission()(preparationPeak + arenaBytes, [&] {
            auto prepareVocabulary = runtime_.prepareVocabulary(vocabulary);
            runtime_.commitVocabulary(vocabulary, prepareVocabulary ? prepareVocabulary(backend_) : nullptr);
            view = arrow ? std::make_shared<model::AdapterExecutionView>(
                    backend_, taskSources, generalSources, arrow->topK, arrow->temperature, arrow->seed,
                    version, arrow->sourceFiles) :
                std::make_shared<model::AdapterExecutionView>(backend_, source, &base_);
            if (view->residentBytes() > estimated)
              throw std::invalid_argument("LoRA adapter exceeded its memory admission size");
            // Reject a package edited during the upload itself before its
            // version can become visible to an alias or a request.
            view->checkSourceUnchanged();
          });
        }
        governor_.ledger().close(claim);
      } catch (...) {
        if (arenaBytes) static_cast<void>(runtime_.releaseVocabulary(vocabulary));
        governor_.ledger().close(claim);
        throw;
      }
      if (result && view) {
        try {
          prepareOptionalAne(*view);
          view->checkSourceUnchanged();
        } catch (...) {
          if (arenaBytes) static_cast<void>(runtime_.releaseVocabulary(vocabulary));
          throw;
        }
        loaded_[path] = view;
        if (vocabulary > dimensions_.vocabularySize)
          knownVocabularies_.insert(vocabulary);
        return pinExpected(path, view);
      }
      // Admission may run the allocation callback before a later Metal
      // allocation is refused. That callback can reserve the vocabulary
      // arena even though no adapter version was published.
      if (arenaBytes) static_cast<void>(runtime_.releaseVocabulary(vocabulary));
    }
    throw std::invalid_argument("LoRA adapter exceeds available memory");
  }
  // This path must never fall back to allocation or backend submissions.
  // A pinned request keeps resolve()'s exact-snapshot semantics, even if
  // the files have since changed. Unpinned selections must still validate
  // the source before reusing a resident snapshot.
  std::shared_ptr<const model::AdapterExecutionView> resident(std::string_view raw,
                                                               std::string_view version,
                                                               bool select) {
    if (!version.empty()) {
      const auto found = prepared_.find({std::string(raw), std::string(version)});
      if (found != prepared_.end()) return found->second;
    }
    const std::filesystem::path requested(raw);
    if (!requested.is_absolute()) return {};
    std::error_code error;
    const auto canonical = std::filesystem::canonical(requested, error);
    if (error) return {};
    const std::string path = canonical.string();
    if (!loaded_.contains(path)) {
      const auto first = prepared_.lower_bound({path, ""});
      if (first == prepared_.end() || first->first.first != path) return {};
    }
    try {
      // resolve() validates the package envelope even for resident views.
      static_cast<void>(readArrowPackage(path));
    } catch (const std::exception &) {
      return {};
    }
    auto use = [&](const std::shared_ptr<const model::AdapterExecutionView> &view)
        -> std::shared_ptr<const model::AdapterExecutionView> {
      if (!version.empty() && view->versionId() != version) return {};
      try {
        view->checkSourceUnchanged();
      } catch (const std::exception &) {
        return {};
      }
      auto result = view;
      loaded_[path] = result;
      std::erase_if(retired_, [&](const Retired &entry) {
        const auto old = entry.view.lock();
        return !old || old.get() == result.get();
      });
      if (select || !version.empty()) {
        const auto key = std::pair{path, result->versionId()};
        prepared_[key] = result;
        if (select) {
          selected_.insert(key);
          unselected_.erase(key);
        } else if (!unselected_.contains(key)) selected_.insert(key);
      }
      return result;
    };
    if (const auto found = loaded_.find(path); found != loaded_.end())
      if (auto view = use(found->second)) return view;
    for (auto found = prepared_.lower_bound({path, ""});
         found != prepared_.end() && found->first.first == path; ++found)
      if (auto view = use(found->second)) return view;
    return {};
  }


  std::shared_ptr<const model::AdapterExecutionView> prepare(std::string_view path) {
    auto view = resolve(path);
    auto key = std::pair{std::filesystem::canonical(std::filesystem::path(path)).string(),
                         view->versionId()};
    prepared_[key] = view;
    selected_.insert(key);
    unselected_.erase(key);
    return view;
  }

  [[nodiscard]] model::PoolState state() const override {
    model::PoolState result{.name = "adapters"};
    for (const auto &entry : residentViews()) {
      const uint64_t bytes = entry.view->residentBytes();
      result.currentBytes += bytes;
      if (entry.selected || entry.externallyHeld()) result.floorBytes += bytes;
      else result.releaseUnits.push_back(bytes);
    }
    if (adaptedAne_) {
      const uint64_t bytes = adaptedAne_->allocatedBytes();
      result.currentBytes += bytes;
      const auto hasAne = [](const auto &entry) { return bool(entry.second->aneLoraFactors()); };
      const bool retiredAne = std::ranges::any_of(retired_, [](const Retired &entry) {
        const auto view = entry.view.lock();
        return view && view->aneLoraFactors();
      });
      if (adaptedAne_.use_count() > 1 || std::ranges::any_of(loaded_, hasAne) ||
          std::ranges::any_of(prepared_, hasAne) || retiredAne)
        result.floorBytes += bytes;
      else
        result.releaseUnits.push_back(bytes);
    }
    result.capBytes = result.currentBytes;
    if (!result.releaseUnits.empty()) result.releaseUnitBytes = result.releaseUnits.front();
    result.rebuildOnly = true;
    return result;
  }

  [[nodiscard]] uint64_t release(uint64_t bytes) override {
    uint64_t freed = 0;
    if (!bytes) return 0;
    for (const auto &entry : residentViews()) {
      if (freed >= bytes) break;
      if (entry.selected || entry.externallyHeld()) continue;
      const auto *view = entry.view.get();
      std::erase_if(prepared_, [view](const auto &item) { return item.second.get() == view; });
      std::erase_if(loaded_, [view](const auto &item) { return item.second.get() == view; });
      freed += entry.view->residentBytes();
    }
    std::erase_if(retired_, [](const Retired &entry) { return entry.view.expired(); });
    pruneUnselected();
    for (auto entry = knownVocabularies_.begin(); entry != knownVocabularies_.end();) {
      const uint32_t vocabulary = *entry;
      if (preparingVocabularies_.contains(vocabulary)) { ++entry; continue; }
      const auto hasVocabulary = [vocabulary](const auto &view) {
        return view && view->vocabularySize() == vocabulary;
      };
      const bool live = std::ranges::any_of(loaded_, [&](const auto &item) {
        return hasVocabulary(item.second);
      }) || std::ranges::any_of(prepared_, [&](const auto &item) {
        return hasVocabulary(item.second);
      }) || std::ranges::any_of(retired_, [&](const Retired &item) {
        return hasVocabulary(item.view.lock());
      });
      if (live) { ++entry; continue; }
      freed += runtime_.releaseVocabulary(vocabulary);
      entry = knownVocabularies_.erase(entry);
    }
    // Keep a warm compatible program while any adapter that can use it is
    // still resident; ordinary unload of another adapter must not discard it.
    const auto hasAne = [](const auto &entry) { return bool(entry.second->aneLoraFactors()); };
    const bool retiredAne = std::ranges::any_of(retired_, [](const Retired &entry) {
      const auto view = entry.view.lock();
      return view && view->aneLoraFactors();
    });
    if (freed < bytes && adaptedAne_ && adaptedAne_.use_count() == 1 &&
        !std::ranges::any_of(loaded_, hasAne) && !std::ranges::any_of(prepared_, hasAne) && !retiredAne) {
      freed += adaptedAne_->allocatedBytes();
      adaptedAneStopped_ = adaptedAneStopped_ || adaptedAne_->retired();
      adaptedAne_.reset();
    }
    return freed;
  }

  [[nodiscard]] metal::AllocationResult grow(const metal::AllocationAdmission &) override { return {}; }

  // The command takes an owning lease; idle release and pool eviction happen
  // only between commands, and may never unload a leased program.
  [[nodiscard]] std::shared_ptr<ops::AneFfn> adaptedAne(const model::AdapterExecutionView &view) {
    const auto &factors = view.aneLoraFactors();
    const ops::AneFfn *base = resources_.aneFfnConfiguration();
    if (adaptedAne_ && adaptedAne_->retired()) adaptedAneStopped_ = true;
    if (!factors || !adaptedAne_ || !base || base->retired() || adaptedAneStopped_ ||
        factors->units.oneStep != base->shares().oneStep || factors->units.twoSteps != base->shares().twoSteps ||
        adaptedAne_->rows().oneStep != base->rows().oneStep ||
        adaptedAne_->rows().twoSteps != base->rows().twoSteps)
      return {};
    return adaptedAne_;
  }

  void releaseIdleAne() {
    if (adaptedAne_ && adaptedAne_.use_count() == 1) {
      static_cast<void>(adaptedAne_->release());
      if (adaptedAne_->retired()) adaptedAneStopped_ = true;
    }
  }
  [[nodiscard]] uint64_t adaptedAneBytes() const noexcept {
    return adaptedAne_ ? adaptedAne_->allocatedBytes() : 0;
  }

  void collectInactive() {
    if (!needsCollection_) return;
    static_cast<void>(release(std::numeric_limits<uint64_t>::max()));
    needsCollection_ = std::ranges::any_of(prepared_, [&](const auto &entry) {
      return unselected_.contains(entry.first);
    }) || !retired_.empty();
  }

  void unload(std::string_view path, std::string_view version) {
    if (version.empty()) {
      for (const auto &[key, _] : prepared_)
        if (key.first == path) unselected_.insert(key);
    } else unselected_.insert({std::string(path), std::string(version)});
    for (auto it = selected_.begin(); it != selected_.end();)
      if (it->first == path && (version.empty() || it->second == version))
        it = selected_.erase(it);
      else ++it;
    auto found = loaded_.find(std::string(path));
    if (found != loaded_.end() &&
        (version.empty() || found->second->versionId() == version)) {
      if (found->second.use_count() > 1) {
        retired_.push_back({found->first, found->second});
        needsCollection_ = true;
      }
      loaded_.erase(found);
    }
    static_cast<void>(release(std::numeric_limits<uint64_t>::max()));
    needsCollection_ = needsCollection_ ||
        std::ranges::any_of(prepared_, [&](const auto &entry) {
          return unselected_.contains(entry.first);
        }) || !retired_.empty();
  }

#ifdef SPLASH_REGISTRY_INSTRUMENTATION
  [[nodiscard]] size_t tombstoneCount() const { return unselected_.size(); }
#endif

  [[nodiscard]] std::vector<AdapterResidentSnapshot> snapshot() const {
    std::vector<AdapterResidentSnapshot> result;
    for (const auto &entry : residentViews())
      result.push_back({entry.path, entry.view->versionId(), entry.view->residentBytes(),
                        entry.selected, entry.externallyHeld()});
    return result;
  }

private:
  struct StagedAdapter {
    std::shared_ptr<model::PeftAdapter> source;
    std::vector<std::shared_ptr<const model::PeftAdapter>> taskSources, generalSources;
    std::string version;
    uint64_t estimated, preparationPeak;
    uint32_t vocabulary;
  };

  StagedAdapter stage(const std::string &path, const std::optional<ArrowPackage> &arrow,
                      std::string_view expectedVersion) const {
    const auto vision = base_.vision.tensors.blocks.empty()
        ? std::optional<ops::VisionLayout>{}
        : std::optional<ops::VisionLayout>{base_.vision.tensors.layout};
    std::shared_ptr<model::PeftAdapter> source;
    std::vector<std::shared_ptr<const model::PeftAdapter>> taskSources, generalSources;
    std::string version;
    uint64_t estimated = 0, preparationPeak = 0, hostPeak = 0;
    if (arrow) {
      for (const auto &task : arrow->tasks)
        taskSources.push_back(std::make_shared<model::PeftAdapter>(
            task, dimensions_, baseFingerprint_, vision, modelLayoutFingerprint_, baseConfigJSON_, physicalLayerCount_,
            installedAssemblyJSON_));
      for (const auto &general : arrow->general)
        generalSources.push_back(std::make_shared<model::PeftAdapter>(
            general, dimensions_, baseFingerprint_, vision, modelLayoutFingerprint_, baseConfigJSON_, physicalLayerCount_,
            installedAssemblyJSON_));
      std::string identity = "arrow:" + baseFingerprint_ + ":";
      for (const auto &[file, digest] : arrow->sourceFiles)
        identity += file.string() + ":" + digest + ";";
      for (const auto &task : taskSources) identity += task->versionId() + ";";
      for (const auto &general : generalSources) identity += general->versionId() + ";";
      version = model::weightDigest(identity);
      const auto reserve = [](uint64_t bytes) {
        constexpr uint64_t unit = 64 * 1024;
        if (bytes > std::numeric_limits<uint64_t>::max() - (unit - 1))
          throw std::invalid_argument("Arrow allocation size overflow");
        return (bytes + unit - 1) & ~(unit - 1);
      };
      const auto multiply = [](uint64_t a, uint64_t b) {
        if (b && a > std::numeric_limits<uint64_t>::max() / b)
          throw std::invalid_argument("Arrow allocation size overflow");
        return a * b;
      };
      const auto add = [](uint64_t a, uint64_t b) {
        if (a > std::numeric_limits<uint64_t>::max() - b)
          throw std::invalid_argument("Arrow allocation size overflow");
        return a + b;
      };
      uint64_t transient = 0, scratch = 0;
      for (const auto &pair : taskSources.front()->pairs()) {
        const uint64_t a = multiply(multiply(pair.rank, pair.input), sizeof(float));
        const uint64_t b = multiply(multiply(pair.rank, pair.output), sizeof(float));
        estimated = add(estimated, add(add(reserve(multiply(taskSources.size(), a)),
                                           reserve(multiply(taskSources.size(), b))),
                                       reserve(multiply(multiply(taskSources.size(), pair.input), sizeof(float)))));
        transient = std::max(transient, multiply(add(taskSources.size(), generalSources.size()),
                                                add(reserve(a), reserve(b))));
        scratch = std::max(scratch, reserve(multiply(multiply(multiply(
            taskSources.front()->scratchRows(), taskSources.size()), uint64_t{pair.rank} + 1), sizeof(float))));
        // prepareArrow retains mean and decoded A/B together, plus its Gram
        // matrix and two input/rank vectors while constructing a prototype.
        const uint64_t matrices = multiply(2, add(a, b));
        const uint64_t gram = multiply(multiply(pair.rank, pair.rank), sizeof(double));
        const uint64_t vectors = multiply(multiply(2, add(pair.input, pair.rank)), sizeof(double));
        hostPeak = std::max(hostPeak, add(add(matrices, gram), vectors));
      }
      for (const uint64_t bytes : {
               transient, scratch, reserve(taskSources.front()->densePrefillWorkspaceBytes()),
               reserve(taskSources.front()->decodeWorkspaceBytes()),
               reserve(taskSources.front()->decodeDenseWorkspaceBytes()),
               multiply(2, reserve(taskSources.front()->decodeLogitsBytes())),
               reserve(taskSources.front()->decodeFloatWorkspaceBytes()),
               reserve(taskSources.front()->decodeProjectionWorkspaceBytes()),
               reserve(taskSources.front()->decodeIndexerWorkspaceBytes()),
               reserve(taskSources.front()->decodeOutputWorkspaceBytes()),
               reserve(taskSources.front()->decodeInputWorkspaceBytes()),
               reserve(taskSources.front()->decodeNormWorkspaceBytes()),
               reserve(taskSources.front()->decodeFullHeadInputBytes()),
               reserve(taskSources.front()->decodeFlashInputBytes()),
               reserve(taskSources.front()->decodeFlashOutputBytes()),
               reserve(taskSources.front()->decodeIndexerInputBytes()),
               reserve(taskSources.front()->decodeIndexerKeyBytes()),
               reserve(taskSources.front()->decodeFinalHiddenBytes()),
               reserve(taskSources.front()->decodeResidualBytes()),
               reserve(taskSources.front()->decodeEmbeddingTokenBytes()),
               reserve(taskSources.front()->decodeEmbeddingOutputBytes()),
               reserve(taskSources.front()->prefillNormOutputBytes())})
        estimated = add(estimated, bytes);
    } else {
      source = std::make_shared<model::PeftAdapter>(
          path, dimensions_, baseFingerprint_, vision, modelLayoutFingerprint_, baseConfigJSON_, physicalLayerCount_,
          installedAssemblyJSON_);
      version = source->versionId();
      estimated = source->estimatedResidentBytes();
      preparationPeak = model::estimatedAdapterPreparationPeakBytes(*source, base_);
    }
    if (arrow) {
      // Host temporaries are simultaneous with the uploaded sources and
      // completed Metal matrices accounted above.
      if (estimated > std::numeric_limits<uint64_t>::max() - hostPeak)
        throw std::invalid_argument("Arrow allocation size overflow");
      preparationPeak = estimated + hostPeak;
    }
    // A retired request may arrive after eviction. Check the package's
    // identity before reserving memory or uploading a changed replacement.
    if (!expectedVersion.empty() && version != expectedVersion)
      throw std::invalid_argument("registered LoRA adapter content changed; register it again");
    uint32_t vocabulary = source ? source->vocabularySize() : dimensions_.vocabularySize;
    for (const auto &task : taskSources) vocabulary = std::max(vocabulary, task->vocabularySize());
    for (const auto &general : generalSources) vocabulary = std::max(vocabulary, general->vocabularySize());
    if (!vocabularyFitsMask(vocabulary, limits_))
      throw std::invalid_argument("LoRA adapter vocabulary exceeds negotiated mask capacity");
    return {std::move(source), std::move(taskSources), std::move(generalSources),
            std::move(version), estimated, preparationPeak, vocabulary};
  }

  using View = model::AdapterExecutionView;
  struct ResidentView {
    std::string path;
    std::shared_ptr<const View> view;
    long registryOwners = 0;
    bool selected = false;
    // This record holds one temporary reference in addition to registry owners.
    [[nodiscard]] bool externallyHeld() const { return view.use_count() > registryOwners + 1; }
  };

  [[nodiscard]] std::vector<ResidentView> residentViews() const {
    std::vector<ResidentView> result;
    auto add = [&](const std::string &path, const std::shared_ptr<const View> &view,
                   bool strong, bool selected) {
      auto it = std::ranges::find_if(result, [&](const ResidentView &entry) {
        return entry.view.get() == view.get();
      });
      if (it == result.end()) {
        result.push_back({path, view, 0, false});
        it = std::prev(result.end());
      }
      if (strong) ++it->registryOwners;
      it->selected = it->selected || selected;
    };
    for (const auto &[path, view] : loaded_)
      add(path, view, true, selected_.contains({path, view->versionId()}));
    for (const auto &[key, view] : prepared_)
      add(key.first, view, true, selected_.contains(key));
    for (const auto &entry : retired_)
      if (auto view = entry.view.lock())
        add(entry.path, view, false, selected_.contains({entry.path, view->versionId()}));
    return result;
  }

  void pruneUnselected() {
    std::erase_if(unselected_, [&](const auto &key) {
      if (selected_.contains(key) || prepared_.contains(key)) return false;
      const auto loaded = loaded_.find(key.first);
      if (loaded != loaded_.end() && loaded->second->versionId() == key.second) return false;
      return !std::ranges::any_of(retired_, [&](const Retired &entry) {
        const auto view = entry.view.lock();
        return view && entry.path == key.first && view->versionId() == key.second;
      });
    });
  }

  // Each reservation is independent of the already admitted GPU adapter.
  // A refusal therefore leaves a useful, unmodified execution view.
  [[nodiscard]] bool admitOptional(uint64_t bytes, const std::function<void()> &allocate) {
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
    if (beforeOptionalAdmission) beforeOptionalAdmission();
#endif
    const ClaimId claim = governor_.ledger().open({.cls = ClaimClass::Growth});
    try {
      metal::AllocationResult result;
      {
        MemoryGovernor::Scope scope(governor_, claim);
        result = governor_.allocationAdmission()(bytes, allocate);
      }
      governor_.ledger().close(claim);
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
      if (!result) ++instrumentedOptionalDenials;
#endif
      return static_cast<bool>(result);
    } catch (...) {
      governor_.ledger().close(claim);
      throw;
    }
  }

  void prepareOptionalAne(model::AdapterExecutionView &view) {
    const ops::AneFfn *baseSplit = resources_.aneFfnConfiguration();
    if (!baseSplit || baseSplit->retired() || adaptedAneStopped_) return;
    try {
      const auto layers = model::aneFfnLayers(base_);
      if (layers.empty() || ops::AneFfn::unsupported(layers)) return;
      std::vector<ops::AneFfn::LoraLayer> factors;
      factors.reserve(layers.size());
      constexpr std::array projections{model::PeftProjection::DenseGate, model::PeftProjection::DenseUp,
                                       model::PeftProjection::DenseDown};
      for (uint32_t layer = 0; layer < layers.size(); ++layer) {
        ops::AneFfn::LoraLayer group{};
        for (size_t projection = 0; projection < projections.size(); ++projection) {
          const model::PeftKey key{layer, projections[projection], 0};
          const auto *matrix = view.find(key);
          if (!matrix || view.findDenseOverride(key) || matrix->rank != 32 ||
              matrix->aType != 1 || matrix->bType != 1 || matrix->bias || matrix->baseBias ||
              matrix->doraFactor || matrix->arrow || matrix->blockDiagonalA != 1 ||
              matrix->blockDiagonalB != 1 || matrix->qaloraGroupSize)
            return;
          group[projection] = *matrix;
        }
        factors.push_back(std::move(group));
      }
      const auto shares = baseSplit->shares();
      const auto rows = baseSplit->rows();
      std::shared_ptr<const ops::AneFfn::LoraFactors> bundle;
      const uint64_t factorBytes = ops::AneFfn::plannedLoraBytes(layers, shares, 32);
      const uint64_t packingBytes = ops::AneFfn::plannedLoraPackingBytes(layers, shares, 32);
      if (factorBytes > std::numeric_limits<uint64_t>::max() - packingBytes)
        throw std::invalid_argument("ANE LoRA preparation size overflow");
      if (!admitOptional(factorBytes + packingBytes, [&] {
            bundle = ops::AneFfn::prepareLora(backend_, layers, shares, factors);
            if (!bundle || bundle->residentBytes() > factorBytes)
              throw std::invalid_argument("ANE LoRA factors exceeded their admission size");
          }) || !bundle)
        return;
      if (adaptedAne_ && adaptedAne_->retired()) {
        adaptedAneStopped_ = true;
        return;
      }
      if (adaptedAne_ && (adaptedAne_->shares().oneStep != shares.oneStep ||
          adaptedAne_->shares().twoSteps != shares.twoSteps ||
          adaptedAne_->rows().oneStep != rows.oneStep || adaptedAne_->rows().twoSteps != rows.twoSteps)) {
        if (adaptedAne_.use_count() != 1) return;
        adaptedAne_.reset();
      }
      if (!adaptedAne_) {
        const uint64_t programBytes = ops::AneFfn::plannedBytes(layers, shares, 32);
        std::shared_ptr<ops::AneFfn> program;
        if (!admitOptional(ops::AneFfn::plannedConstructionPeakBytes(layers, shares, 32), [&] {
              program = std::make_shared<ops::AneFfn>(backend_, resources_.aneFfnLinear(), layers, shares, rows,
                                                       resources_.interrupted(), std::nullopt, 32);
              if (program->allocatedBytes() > programBytes)
                throw std::invalid_argument("ANE LoRA program exceeded its admission size");
            }) || !program)
          return;
        program->setBreakerFrom(*baseSplit);
        adaptedAne_ = std::move(program);
      }
      view.attachAneLoraFactors(std::move(bundle));
    } catch (const ane::Interrupted &) {
      throw;
    } catch (const std::exception &error) {
      // ANE is an optional optimization. Preserve cancellation and device
      // failures while leaving an otherwise valid adapter on the GPU.
      if ((resources_.interrupted() && resources_.interrupted()()) || !backend_.healthy()) throw;
      logLine("Neural Engine LoRA preparation unavailable; using the GPU: ", error.what());
    }
  }
  void evictInactive() { static_cast<void>(release(std::numeric_limits<uint64_t>::max())); }
  metal::MetalBackend &backend_;
  MemoryGovernor &governor_;
  model::QwenTargetDimensions dimensions_;
  std::optional<uint32_t> physicalLayerCount_;
  std::string baseFingerprint_;
  std::string modelLayoutFingerprint_;
  std::string baseConfigJSON_;
  std::string installedAssemblyJSON_;
  const model::LoadedModel &base_;
  model::RuntimeModel &runtime_;
  RuntimeResources &resources_;
  protocol::ProtocolLimits limits_;
  std::shared_ptr<ops::AneFfn> adaptedAne_;
  bool adaptedAneStopped_ = false;
  std::set<uint32_t> knownVocabularies_;
  std::set<uint32_t> preparingVocabularies_;
  bool needsCollection_ = false;
  std::map<std::string, std::shared_ptr<const model::AdapterExecutionView>> loaded_;
  std::map<std::pair<std::string, std::string>,
           std::shared_ptr<const model::AdapterExecutionView>> prepared_;
  std::set<std::pair<std::string, std::string>> selected_;
  std::set<std::pair<std::string, std::string>> unselected_;
  struct Retired { std::string path; std::weak_ptr<const model::AdapterExecutionView> view; };
  std::vector<Retired> retired_;
};

class RuntimeAdapterRegistry::Preparation final : public AdapterPrepareOperation {
  struct Lookup {
    std::string path;
    std::optional<ArrowPackage> arrow;
    std::shared_ptr<const model::AdapterExecutionView> resident;
  };
  struct Input {
    std::string path;
    std::optional<ArrowPackage> arrow;
    StagedAdapter staged;
    std::vector<ops::SwiGluProjections> layers;
    bool aneEligible = false;
  };
  struct Product {
    std::shared_ptr<model::AdapterExecutionView> view;
    std::unique_ptr<model::PreparedVocabulary> vocabulary;
    model::AdapterAnePreparation ane;
  };
public:
  Preparation(std::shared_ptr<RuntimeAdapterRegistry> registry, std::string path,
              std::function<void()> notifier)
      : registry_(std::move(registry)), notifier_(std::move(notifier)) {
    std::vector<std::pair<std::string, std::weak_ptr<const model::AdapterExecutionView>>> candidates;
    for (const auto &[key, view] : registry_->loaded_) candidates.emplace_back(key, view);
    for (const auto &[key, view] : registry_->prepared_) candidates.emplace_back(key.first, view);
    lookup_ = launch([path = std::move(path), candidates = std::move(candidates)]() mutable {
      const std::filesystem::path requested(path);
      if (!requested.is_absolute()) throw std::invalid_argument("LoRA adapter path must be absolute");
      path = std::filesystem::canonical(requested).string();
      auto arrow = readArrowPackage(path);
      for (const auto &[candidatePath, weak] : candidates) {
        if (candidatePath != path) continue;
        auto view = weak.lock();
        if (!view) continue;
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
        if (beforeResidentValidation) beforeResidentValidation();
#endif
        try {
          view->checkSourceUnchanged();
          return Lookup{std::move(path), std::move(arrow), view};
        } catch (const std::exception &) {
        }
      }
      return Lookup{std::move(path), std::move(arrow), {}};
    });
  }

  bool needsWeights() const override { return lookupDone_; }

  void startMetadata() {
    if (!registry_->resources_.releasableMemory().acquireLease())
      throw std::runtime_error("base weights are not resident for LoRA preparation");
    leased_ = true;
    try {
      const bool discoverAne = registry_->resources_.aneFfnConfiguration() != nullptr;
      metadata_ = launch([registry = registry_, path = std::move(lookupResult_->path),
                          arrow = std::move(lookupResult_->arrow), discoverAne]() mutable {
        auto staged = registry->stage(path, arrow, {});
        std::vector<ops::SwiGluProjections> layers;
        bool eligible = false;
        if (!arrow && discoverAne) {
          try {
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
            if (beforeAnePlanning) beforeAnePlanning(0);
#endif
            layers = model::aneFfnLayers(registry->base_);
            eligible = !layers.empty() && model::adapterAneEligible(*staged.source, layers.size()) &&
                       !ops::AneFfn::unsupported(layers);
          } catch (const std::bad_alloc &) {
            layers.clear();
          }
        }
        return Input{std::move(path), std::move(arrow), std::move(staged), std::move(layers), eligible};
      });
    } catch (...) {
      registry_->resources_.releasableMemory().releaseLease();
      leased_ = false;
      throw;
    }
  }

  ~Preparation() override {
    if (thread_.joinable()) thread_.join();
    reservation_.reset();
    if (vocabularyPinned_) registry_->preparingVocabularies_.erase(vocabulary_);
    if (vocabularyPinned_) registry_->needsCollection_ = true;
    if (leased_ && (!worker_ || worker_->healthy() || completedWorkerOom_))
      registry_->resources_.releasableMemory().releaseLease();
  }

  std::optional<std::shared_ptr<const model::AdapterExecutionView>> poll() override {
    using namespace std::chrono_literals;
    if (!lookupDone_) {
      if (lookup_.wait_for(0s) != std::future_status::ready) return std::nullopt;
      thread_.join();
      lookupResult_ = lookup_.get();
      if (auto view = lookupResult_->resident) {
        const auto &path = lookupResult_->path;
        registry_->loaded_[path] = view;
        std::erase_if(registry_->retired_, [&](const Retired &entry) {
          const auto old = entry.view.lock();
          return !old || old.get() == view.get();
        });
        const auto key = std::pair{path, view->versionId()};
        registry_->prepared_[key] = view;
        registry_->selected_.insert(key);
        registry_->unselected_.erase(key);
        return view;
      }
      lookupDone_ = true;
      return std::nullopt;
    }
    if (!metadataStarted_) {
      startMetadata();
      metadataStarted_ = true;
      return std::nullopt;
    }
    if (!started_) {
      if (metadata_.wait_for(0s) != std::future_status::ready) return std::nullopt;
      thread_.join();
      input_ = metadata_.get();
      auto &staged = input_->staged;
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
      if (input_->arrow) {
        instrumentedArrowResidentEstimate = staged.estimated;
        instrumentedArrowPreparationEstimate = staged.preparationPeak;
      }
#endif
      vocabulary_ = staged.vocabulary;
      registry_->preparingVocabularies_.insert(vocabulary_);
      vocabularyPinned_ = true;
      const uint64_t arenaBytes = registry_->runtime_.additionalVocabularyBytes(vocabulary_);
      if (arenaBytes > std::numeric_limits<uint64_t>::max() - staged.preparationPeak)
        throw std::invalid_argument("LoRA adapter and vocabulary arena size overflow");
      registry_->runtime_.commitVocabulary(vocabulary_, {});
      if (vocabulary_ > registry_->dimensions_.vocabularySize)
        registry_->knownVocabularies_.insert(vocabulary_);
      uint64_t peak = staged.preparationPeak + arenaBytes;
      auto vocabularyPlan = registry_->runtime_.prepareVocabulary(vocabulary_);
      worker_ = std::shared_ptr<metal::MetalBackend>(registry_->backend_.makePreparationBackend());
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
      if (onPreparationBackend) onPreparationBackend(*worker_);
#endif

      std::vector<ops::SwiGluProjections> layers;
      ops::AneFfn::Shares shares{};
      ops::AneFfn::Rows rows{};
      bool makeProgram = false, useAne = false;
      const auto *baseSplit = registry_->resources_.aneFfnConfiguration();
      if (input_->aneEligible && baseSplit && !baseSplit->retired() && !registry_->adaptedAneStopped_) {
        layers = std::move(input_->layers);
        if (!layers.empty()) {
          shares = baseSplit->shares();
          rows = baseSplit->rows();
          const auto &existing = registry_->adaptedAne_;
          useAne = !existing || (!existing->retired() &&
              existing->shares().oneStep == shares.oneStep && existing->shares().twoSteps == shares.twoSteps &&
              existing->rows().oneStep == rows.oneStep && existing->rows().twoSteps == rows.twoSteps);
          makeProgram = !existing;
        }
      }
      uint64_t optionalBytes = 0;
      if (useAne) {
        try {
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
          if (beforeAnePlanning) beforeAnePlanning(1);
#endif
          const uint64_t factorBytes = ops::AneFfn::plannedLoraBytes(layers, shares, 32);
          const uint64_t packingBytes = ops::AneFfn::plannedLoraPackingBytes(layers, shares, 32);
          const uint64_t constructionBytes = makeProgram
              ? ops::AneFfn::plannedConstructionPeakBytes(layers, shares, 32) : 0;
          const uint64_t scratch = std::max(packingBytes, constructionBytes);
          if (factorBytes > std::numeric_limits<uint64_t>::max() - scratch ||
              peak > std::numeric_limits<uint64_t>::max() - factorBytes - scratch)
            useAne = false;
          else
            optionalBytes = factorBytes + scratch;
        } catch (const std::invalid_argument &) {
          useAne = false;
        } catch (const std::bad_alloc &) {
          useAne = false;
        }
      }
      const ClaimId claim = registry_->governor_.ledger().open({.cls = ClaimClass::Growth});
      try {
        MemoryGovernor::Scope scope(registry_->governor_, claim);
        if (useAne) {
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
          instrumentedGpuPreparationBytes = peak;
#endif
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
          if (beforeOptionalAdmission) beforeOptionalAdmission();
#endif
          reservation_ = registry_->governor_.reservePreparation(peak + optionalBytes, *worker_);
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
          if (!reservation_) ++instrumentedOptionalDenials;
          if (afterOptionalAdmission) afterOptionalAdmission();
#endif
        }
        if (!reservation_) {
          useAne = false;
          for (unsigned attempt = 0; attempt != 2 && !reservation_; ++attempt) {
            if (attempt) registry_->evictInactive();
            reservation_ = registry_->governor_.reservePreparation(peak, *worker_);
          }
        } else {
          peak += optionalBytes;
        }
      } catch (...) {
        registry_->governor_.ledger().close(claim);
        throw;
      }
      registry_->governor_.ledger().close(claim);
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
      instrumentedOptionalPreparationBytes = useAne ? optionalBytes : 0;
#endif
      if (!reservation_) throw std::invalid_argument("LoRA adapter exceeds available memory");
      auto registry = registry_;
      auto worker = worker_;
      auto *input = &*input_;
      const auto *linear = useAne ? &registry_->resources_.aneFfnLinear() : nullptr;
      auto interrupted = registry_->resources_.interrupted();
      product_ = launch(
          [registry, worker, input, vocabularyPlan = std::move(vocabularyPlan), layers = std::move(layers),
           shares, rows, makeProgram, useAne, linear, interrupted, completedWorkerOom = &completedWorkerOom_]() mutable {
          Product result;
          if (vocabularyPlan) result.vocabulary = vocabularyPlan(*worker);
          const auto &stage = input->staged;
          result.view = input->arrow ? std::make_shared<model::AdapterExecutionView>(
              *worker, stage.taskSources, stage.generalSources, input->arrow->topK, input->arrow->temperature,
              input->arrow->seed, stage.version, input->arrow->sourceFiles) :
              std::make_shared<model::AdapterExecutionView>(*worker, stage.source, &registry->base_);
          if (result.view->residentBytes() > stage.estimated)
            throw std::invalid_argument("LoRA adapter exceeded its memory admission size");
          if (useAne) {
            try {
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
              if (beforeAneWork) beforeAneWork();
#endif
              result.ane = model::prepareAdapterAne(worker, *result.view, layers, shares, rows,
                                                    *linear, interrupted, makeProgram);
            } catch (const ane::Interrupted &) {
              throw;
            } catch (const metal::MetalAllocationError &error) {
              if ((interrupted && interrupted()) || !worker->healthy()) throw;
              logLine("Neural Engine LoRA preparation unavailable; using the GPU: ", error.what());
            } catch (const metal::MetalBackendError &error) {
              if (!error.outOfMemory() || (interrupted && interrupted())) throw;
              *completedWorkerOom = true;
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
              if (afterOptionalOom) afterOptionalOom();
#endif
              logLine("Neural Engine LoRA preparation unavailable; using the GPU: ", error.what());
            } catch (const std::exception &error) {
              if ((interrupted && interrupted()) || !worker->healthy()) throw;
              logLine("Neural Engine LoRA preparation unavailable; using the GPU: ", error.what());
            }
          }
          result.view->checkSourceUnchanged();
          return result;
      });
      started_ = true;
      return std::nullopt;
    }
    if (product_.wait_for(0s) != std::future_status::ready) return std::nullopt;
    thread_.join();
    Product product;
    try {
      product = product_.get();
    } catch (const metal::MetalBackendError &error) {
      if (error.outOfMemory()) {
        completedWorkerOom_ = true;
        throw std::invalid_argument(error.what());
      }
      throw;
    } catch (const std::exception &error) {
      if (!worker_->healthy() && !completedWorkerOom_) throw metal::MetalBackendError(error.what());
      throw;
    } catch (...) {
      if (!worker_->healthy() && !completedWorkerOom_) throw metal::MetalBackendError("adapter preparation backend failed");
      throw;
    }
    const auto key = std::pair{input_->path, product.view->versionId()};
    // Allocate every publication node before changing any observable registry
    // state. Node insertion and shared_ptr replacement below do not allocate.
    decltype(registry_->loaded_) loaded;
    decltype(registry_->prepared_) prepared;
    decltype(registry_->selected_) selected;
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
    if (beforePublicationAllocation) beforePublicationAllocation(0);
#endif
    loaded.emplace(input_->path, product.view);
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
    if (beforePublicationAllocation) beforePublicationAllocation(1);
#endif
    prepared.emplace(key, product.view);
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
    if (beforePublicationAllocation) beforePublicationAllocation(2);
#endif
    selected.insert(key);
    auto previous = registry_->loaded_.find(input_->path);
    const bool retire = previous != registry_->loaded_.end() && previous->second.use_count() > 1;
    std::optional<RuntimeAdapterRegistry::Retired> retired;
    if (retire) {
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
      if (beforePublicationAllocation) beforePublicationAllocation(3);
#endif
      retired.emplace(RuntimeAdapterRegistry::Retired{previous->first, previous->second});
      registry_->retired_.reserve(registry_->retired_.size() + 1);
    }
    registry_->runtime_.commitVocabulary(vocabulary_, std::move(product.vocabulary));
    if (product.ane.factors) {
      const auto *base = registry_->resources_.aneFfnConfiguration();
      if (product.ane.program && !registry_->adaptedAne_) {
        if (base) product.ane.program->setBreakerFrom(*base);
        registry_->adaptedAne_ = std::move(product.ane.program);
      }
      const auto &program = registry_->adaptedAne_;
      if (base && !base->retired() && program && !program->retired() &&
          program->shares().oneStep == product.ane.factors->units.oneStep &&
          program->shares().twoSteps == product.ane.factors->units.twoSteps &&
          program->rows().oneStep == base->rows().oneStep && program->rows().twoSteps == base->rows().twoSteps)
        product.view->attachAneLoraFactors(std::move(product.ane.factors));
    }
    if (retired) {
      registry_->retired_.push_back(std::move(*retired));
      registry_->needsCollection_ = true;
    }
    if (previous == registry_->loaded_.end())
      registry_->loaded_.insert(loaded.extract(loaded.begin()));
    else
      previous->second = product.view;
    auto inserted = registry_->prepared_.insert(prepared.extract(prepared.begin()));
    if (!inserted.inserted) inserted.position->second = product.view;
    registry_->selected_.insert(selected.extract(selected.begin()));
    registry_->unselected_.erase(key);
    return std::shared_ptr<const model::AdapterExecutionView>(std::move(product.view));
  }

private:
  template <class Work>
  auto launch(Work work) -> std::future<std::invoke_result_t<Work>> {
    using Result = std::invoke_result_t<Work>;
    std::promise<Result> promise;
    auto result = promise.get_future();
    thread_ = std::thread([work = std::move(work), promise = std::move(promise), notify = notifier_]() mutable {
      @autoreleasepool {
        try {
          promise.set_value(work());
        } catch (...) {
          promise.set_exception(std::current_exception());
        }
        if (notify) notify();
      }
    });
    return result;
  }

  std::shared_ptr<RuntimeAdapterRegistry> registry_;
  std::function<void()> notifier_;
  std::future<Lookup> lookup_;
  std::optional<Lookup> lookupResult_;
  std::future<Input> metadata_;
  std::future<Product> product_;
  std::optional<Input> input_;
  std::shared_ptr<metal::MetalBackend> worker_;
  std::thread thread_;
  std::unique_ptr<MemoryGovernor::PreparationReservation> reservation_;
  uint32_t vocabulary_ = 0;
  bool lookupDone_ = false, metadataStarted_ = false;
  bool vocabularyPinned_ = false, leased_ = false, started_ = false, completedWorkerOom_ = false;
};

std::unique_ptr<AdapterPrepareOperation> RuntimeAdapterRegistry::startPreparation(
    std::string_view path, std::function<void()> notifier) {
  return std::make_unique<Preparation>(shared_from_this(), std::string(path), std::move(notifier));
}

#ifdef SPLASH_REGISTRY_INSTRUMENTATION
std::weak_ptr<RuntimeAdapterRegistry> instrumentedRegistry;
#endif

RuntimeBootstrapReport reportForPlan(const EngineMemoryPlan &plan) {
  RuntimeBootstrapReport report;
  report.budgetDescription = plan.breakdown().describe();
  return report;
}

RuntimeBootstrapReport
reportForResourceFailure(const RuntimeResourcesError &error) {
  RuntimeBootstrapReport report;
  report.resourceStage = error.stage();
  report.resourceFailure = error.failure();
  report.message = error.commandOutOfMemory() ? startMemoryRefusal(error.what()) : error.what();
  report.budgetDescription = error.budgetDescription();
  report.shortfall = error.shortfall();
  report.commandFailed = error.commandFailed();
  report.commandOutOfMemory = error.commandOutOfMemory();
  return report;
}

[[noreturn]] void fail(RuntimeBootstrapReport report,
                       RuntimeBootstrapStage stage, std::string message) {
  report.stage = stage;
  report.message = report.commandOutOfMemory ? startMemoryRefusal(message) : std::move(message);
  throw RuntimeBootstrapError(std::move(report));
}

} // namespace

#ifdef SPLASH_REGISTRY_INSTRUMENTATION
std::shared_ptr<const model::AdapterExecutionView> RegistryInstrumentation::pin(std::string_view path, std::string_view version) {
  auto registry = instrumentedRegistry.lock();
  if (!registry) throw std::logic_error("registry is not alive");
  return registry->resolve(path, version);
}
std::shared_ptr<const model::AdapterExecutionView> RegistryInstrumentation::loaded(std::string_view path) {
  auto registry = instrumentedRegistry.lock();
  if (!registry) throw std::logic_error("registry is not alive");
  return registry->loadedForTest(path);
}
std::shared_ptr<ops::AneFfn> RegistryInstrumentation::lease(const model::AdapterExecutionView &view) {
  auto registry = instrumentedRegistry.lock();
  if (!registry) throw std::logic_error("registry is not alive");
  auto split = registry->adaptedAne(view);
  if (split) split->restore();
  return split && !split->retired() ? split : nullptr;
}
model::PoolState RegistryInstrumentation::state() {
  auto registry = instrumentedRegistry.lock();
  if (!registry) throw std::logic_error("registry is not alive");
  return registry->state();
}
uint64_t RegistryInstrumentation::release(uint64_t bytes) {
  auto registry = instrumentedRegistry.lock();
  if (!registry) throw std::logic_error("registry is not alive");
  return registry->release(bytes);
}
void RegistryInstrumentation::collect() {
  auto registry = instrumentedRegistry.lock();
  if (!registry) throw std::logic_error("registry is not alive");
  registry->collectInactive();
}
size_t RegistryInstrumentation::tombstones() {
  auto registry = instrumentedRegistry.lock();
  if (!registry) throw std::logic_error("registry is not alive");
  return registry->tombstoneCount();
}
void RegistryInstrumentation::idle() {
  auto registry = instrumentedRegistry.lock();
  if (!registry) throw std::logic_error("registry is not alive");
  registry->releaseIdleAne();
}
void RegistryInstrumentation::beforeOptional(std::function<void()> callback) {
  beforeOptionalAdmission = std::move(callback);
}
void RegistryInstrumentation::afterOptional(std::function<void()> callback) {
  afterOptionalAdmission = std::move(callback);
}
void RegistryInstrumentation::beforeResidentValidation(std::function<void()> callback) {
  ::splash::engine::beforeResidentValidation = std::move(callback);
}
void RegistryInstrumentation::beforePublication(std::function<void(unsigned)> callback) {
  beforePublicationAllocation = std::move(callback);
}
void RegistryInstrumentation::beforeAnePlanning(std::function<void(unsigned)> callback) {
  ::splash::engine::beforeAnePlanning = std::move(callback);
}
void RegistryInstrumentation::preparationBackend(std::function<void(metal::MetalBackend &)> callback) {
  onPreparationBackend = std::move(callback);
}
void RegistryInstrumentation::beforeAneWork(std::function<void()> callback) {
  ::splash::engine::beforeAneWork = std::move(callback);
}
void RegistryInstrumentation::afterOptionalOom(std::function<void()> callback) {
  ::splash::engine::afterOptionalOom = std::move(callback);
}
uint64_t RegistryInstrumentation::gpuPreparationBytes() { return instrumentedGpuPreparationBytes; }
uint64_t RegistryInstrumentation::providerCalls() { return instrumentedProviderCalls; }
std::string RegistryInstrumentation::providerVersion() { return instrumentedProviderVersion; }
uint64_t RegistryInstrumentation::optionalDenials() { return instrumentedOptionalDenials; }
uint64_t RegistryInstrumentation::optionalPreparationBytes() { return instrumentedOptionalPreparationBytes; }
std::pair<uint64_t, uint64_t> RegistryInstrumentation::arrowAdmissionBytes() {
  return {instrumentedArrowResidentEstimate, instrumentedArrowPreparationEstimate};
}
#endif

std::string_view runtimeBootstrapStageName(RuntimeBootstrapStage stage) {
  switch (stage) {
  case RuntimeBootstrapStage::ResourceAssembly:
    return "resource_assembly";
  case RuntimeBootstrapStage::ModelCreation:
    return "model_creation";
  case RuntimeBootstrapStage::MaximumPrefill:
    return "maximum_prefill";
  case RuntimeBootstrapStage::PrefillRowClasses:
    return "prefill_row_classes";
  case RuntimeBootstrapStage::DecodeWarmup:
    return "decode_warmup";
  case RuntimeBootstrapStage::CompositeStateRestore:
    return "composite_state_restore";
  case RuntimeBootstrapStage::AneFfnSetUp:
    return "ane_ffn_set_up";
  case RuntimeBootstrapStage::MemoryAudit:
    return "memory_audit";
  case RuntimeBootstrapStage::Ready:
    return "ready";
  }
  return "unknown";
}

std::string RuntimeBootstrapReport::describe() const {
  std::ostringstream out;
  out << (stage == RuntimeBootstrapStage::Ready ? "runtime bootstrap ready"
                                                : "runtime bootstrap failed")
      << " [" << runtimeBootstrapStageName(stage);
  if (resourceStage)
    out << '/' << runtimeResourceStageName(*resourceStage);
  out << "]: " << message;
  if (!memoryAudit.message.empty()) {
    out << '\n' << memoryAudit.describe();
  }
  if (!budgetDescription.empty())
    out << '\n' << budgetDescription;
  return out.str();
}

RuntimeBootstrapError::RuntimeBootstrapError(RuntimeBootstrapReport report)
    : std::runtime_error(report.describe()), report_(std::move(report)) {}

RuntimeBootstrapError::RuntimeBootstrapError(const RuntimeResourcesError &error)
    : RuntimeBootstrapError(reportForResourceFailure(error)) {}

std::optional<StartupRetryWindow::Clock::time_point>
StartupRetryWindow::retryUntil(const RuntimeBootstrapReport &failure,
                               Clock::time_point now) {
  if (failure.resourceFailure != RuntimeResourceFailure::HostCapacity &&
      failure.resourceFailure != RuntimeResourceFailure::DriverAllocation)
    return std::nullopt;
  const std::pair reached{failure.stage, failure.resourceStage};
  if (!deadline_ || reached > reached_) {
    deadline_ = now + length_;
    reached_ = reached;
  }
  if (now >= *deadline_)
    return std::nullopt;
  return deadline_;
}

protocol::ProtocolLimits protocolLimitsFor(
    const model::ModelCapabilities &capabilities, uint32_t maxContext) noexcept {
  protocol::ProtocolLimits limits;
  limits.maxPromptTokens = maxContext;
  limits.maxLogicalOutputTokens = maxContext;
  limits.maxTokenBatch = model::ExecutionLimits::maximumStepTokens;
  // A mask row at a lane's anchor and after each of its verify rows' tokens.
  limits.maxSimulationTokens = model::ExecutionLimits::targetVerifyRows;
  limits.maxMaskWords = std::max<uint32_t>(
      1U << 20,
      model::maskWordsPerToken(capabilities.vocabularySize) *
          (model::ExecutionLimits::targetVerifyRows + 1));
  limits.imagePatchPixels = capabilities.imagePatchPixels;
  return limits;
}

protocol::ReadyEvent readyEventFor(const model::ModelDescriptor &model,
                                   const EngineConfig &engine,
                                   const protocol::ProtocolLimits &limits, uint32_t lanes) {
  const std::span<const uint32_t> stops = std::visit(
      [](const auto &layout) { return layout.stopTokens.tokens(); }, model.target);
  return {.maxConcurrentRequests = lanes,
          .maxContextTokens = engine.maxContext,
          .vision = engine.maxImagePatches != 0,
          .vocabularySize = model.capabilities.vocabularySize,
          .stopTokens = {stops.begin(), stops.end()},
          .maskRows = limits.maxSimulationTokens + 1};
}

protocol::StartFailedEvent startFailedEvent(const RuntimeBootstrapReport &report) {
  using Kind = protocol::StartFailureKind;
  Kind kind = Kind::Internal;
  // A command that failed classes the start whatever its stage:
  // CommandMemory for want of GPU memory, else Internal. Neither the model's
  // files, a setting nor the budget refused it.
  if (report.commandFailed)
    kind = report.commandOutOfMemory ? Kind::CommandMemory : Kind::Internal;
  else if (report.shortfall)
    // A context refusal names the context its plan holds, at least one token.
    kind = report.shortfall->planContextTokens ? Kind::ContextBudget : Kind::MemoryBudget;
  else if (report.resourceFailure == RuntimeResourceFailure::HostCapacity)
    kind = Kind::HostMemory;
  else if (report.resourceFailure == RuntimeResourceFailure::DriverAllocation)
    kind = Kind::DriverAllocation;
  else if (report.resourceFailure == RuntimeResourceFailure::EngineCapacity)
    // The budget refused an allocation; no plan numbers.
    kind = Kind::MemoryBudget;
  else if (report.resourceStage)
    switch (*report.resourceStage) {
    case RuntimeResourceStage::Configuration:
      kind = Kind::Configuration;
      break;
    case RuntimeResourceStage::CapabilityValidation:
      kind = Kind::Device;
      break;
    case RuntimeResourceStage::ModelLoading:
      kind = Kind::Model;
      break;
    case RuntimeResourceStage::MemoryPlanning:
      kind = Kind::MemoryBudget;
      break;
    case RuntimeResourceStage::BackendCreation:
    case RuntimeResourceStage::StorageAllocation:
      break;
    }
  return {kind, report.shortfall.value_or(protocol::StartShortfall{}), report.message};
}

ServingRuntime::ServingRuntime(std::unique_ptr<RuntimeResources> resources,
                               std::unique_ptr<model::RuntimeModel> modelRuntime,
                               std::unique_ptr<NativeRuntime> nativeLoop,
                               protocol::ReadyEvent ready,
                               RuntimeBootstrapReport report,
                               std::function<double()> loopMaxTick)
    : resources_(std::move(resources)), model_(std::move(modelRuntime)),
      nativeLoop_(std::move(nativeLoop)),
      memoryControl_(resources_->memoryGovernor(), resources_->backend(),
                     *nativeLoop_),
      ready_(std::move(ready)), report_(std::move(report)), loopMaxTick_(std::move(loopMaxTick)) {
  sampleThermalState();
  // The runtime owns the loop and is never moved, so the loop never calls
  // a runtime that is gone.
  nativeLoop_->serveStatus([this] { return statusJson(); });
}

ServingRuntime::~ServingRuntime() {
  // Refuse new commands before the loop, the model and the resources they
  // reach are destroyed.
  resources_->backend().stop();
}

void ServingRuntime::announceReady() {
  // The per-operation guard RuntimeResources installed is only for startup:
  // once Ready, the engine meets memory pressure between its ticks, and the
  // backend counts each pipeline the warmups did not create.
  resources_->backend().setOperationGuard({});
  resources_->backend().beginServing();
  nativeLoop_->announceReady(ready_);
  resources_->beginServing();
}

std::string ServingRuntime::statusJson() {
  // Status can arrive during GPU work; allocation/command boundaries and
  // the safe-point pressure monitor already refresh the cached sample.
  metal::MetalBackend &backend = resources_->backend();
  const bool healthy = backend.healthy();
  StatusSample sample{.engine = nativeLoop_->statusSnapshot(),
                      .resourceWait = nativeLoop_->resourceWaitSnapshot(),
                      .weights = nativeLoop_->weightsSnapshot(),
                      .metrics = nativeLoop_->metricsSnapshot(),
                      .telemetry = model_->telemetry(),
                      .adapters = nativeLoop_->adapterStatusSnapshot(),
                      .metalMemory = backend.memoryStats(),
                      .metalHealthy = healthy,
                      .metalFailureReason = healthy ? std::string{} : backend.unhealthyReason(),
                      .pipelinesCreatedWhileServing = backend.pipelinesCreatedWhileServing(),
                      .memoryGovernor = resources_->memoryGovernor().snapshot(),
                      .aneFfn = resources_->aneFfnSnapshot(),
                      .thermalState = thermalState_.state(),
                      .loopMaxTickMilliseconds = loopMaxTick_(),
                      .streamedTable = resources_->streamedTableStats(),
                      .streamedExperts = resources_->streamedExpertStats()};
  sample.cacheDamage = model::slotFileDamage();
  if (std::optional<KvSpillSnapshot> spill = resources_->kvSpillSnapshot())
    sample.kvSpill = StatusSample::KvSpill{.cache = std::move(*spill),
                                           .blockCache = resources_->kvBlockCacheStats(),
                                           .historyStream = resources_->kvHistoryStreamStats()};
  return runtimeStatusJson({.plan = resources_->memoryPlan(),
                            .cacheIdentity = resources_->cacheIdentity(),
                            .warmup = report_.warmup,
                            .memoryAudit = report_.memoryAudit,
                            .baseLoadGeneration = resources_->baseLoadGeneration()},
                           sample);
}

void ServingRuntime::sampleThermalState() {
  const std::string transition = thermalState_.update(queryThermalState());
  if (!transition.empty())
    logLine(transition);
}

RuntimeBootstrapReport ServingRuntime::requireWarmup(
    const EngineMemoryPlan &memoryPlan, std::span<const uint32_t> prefillRowClasses,
    model::RuntimeModel &modelRuntime, KvPool &kvPool, WarmupProgress progress,
    ActualMemoryReporter memoryReporter, const std::function<uint32_t(double)> &setUp) {
  RuntimeBootstrapReport report = reportForPlan(memoryPlan);
  // Its steps: the prefill of the most rows, one of each row class, each
  // decode width, the state restore and, where given, the split's set-up,
  // each counted done as it ends.
  protocol::WarmingEvent warming{.steps = static_cast<uint32_t>(prefillRowClasses.size()) +
                                          memoryPlan.breakdown().maximumBatchWidth + 2 + (setUp ? 1 : 0)};
  progress(warming);
  const auto ended = [&] {
    ++warming.stepsDone;
    progress(warming);
  };
  auto run = [&](RuntimeBootstrapStage stage, WarmupStepStatus &status,
                 auto &&operation, bool optional = false) {
    model::WarmupStepResult result;
    const std::string name(runtimeBootstrapStageName(stage));
    try {
      result = operation();
    } catch (const metal::MetalAllocationError &error) {
      if (optional) {
        status = WarmupStepStatus::MemoryLimited;
        ended();
        return model::WarmupStepResult{};
      }
      report.resourceFailure = resourceAllocationFailure(error.failure());
      fail(report, stage, name + " threw: " + error.what());
    } catch (const metal::MetalBackendError &error) {
      report.commandFailed = true;
      report.commandOutOfMemory = error.outOfMemory();
      fail(report, stage, name + " threw: " + error.what());
    } catch (const std::exception &error) {
      fail(report, stage, name + " threw: " + error.what());
    } catch (...) {
      fail(report, stage, name + " threw an unknown exception");
    }
    if (!(result.wallSeconds > 0.0) || !std::isfinite(result.wallSeconds)) {
      std::string message = name + " did not complete a real measured path";
      if (!result.detail.empty())
        message += ": " + result.detail;
      fail(report, stage, std::move(message));
    }
    status = WarmupStepStatus::Complete;
    ended();
    return result;
  };

  double mostRowsMilliseconds = 0.0;
  {
    const KvPool::RunwayHold runway(kvPool);
    model::WarmupStepResult maximumPrefill =
        run(RuntimeBootstrapStage::MaximumPrefill, report.warmup.maximumPrefill,
            [&] {
              const double before = modelRuntime.telemetry().totalPrefillGpuSeconds;
              model::WarmupStepResult result = modelRuntime.warmupPrefill(model::ExecutionLimits::prefillTokenBudget);
              mostRowsMilliseconds = 1000.0 * (modelRuntime.telemetry().totalPrefillGpuSeconds - before);
              return result;
            });
    report.warmup.maximumPrefillDetail = maximumPrefill.detail;
    // A pipeline is created the first time a dispatch names it, so a class of
    // prefill chunk no warmup ran would create its kernels while its request
    // waited: 19 s cold for the 27B's first 17-row chunk on a 16-core Apple9
    // plan. A class needs no memory the prefill of the most rows did not, and
    // is required as that one is.
    for (const uint32_t rows : prefillRowClasses)
      run(RuntimeBootstrapStage::PrefillRowClasses, report.warmup.prefillRowClasses,
          [&] { return modelRuntime.warmupPrefill(rows); });
    const auto &budget = memoryPlan.breakdown();
    // Startup exercises only widths that fit this budget. This is not a
    // serving concurrency limit: the engine still admits lanes dynamically.
    const uint32_t affordableWidth = static_cast<uint32_t>(std::min<uint64_t>(
        budget.maximumBatchWidth,
        (budget.dynamicBudgetBytes -
         uint64_t{kvPool.runwayPages()} * budget.kvPageBytes) /
            budget.laneStateBytes));
    for (uint32_t width = 1; width <= budget.maximumBatchWidth; ++width) {
      WarmupStepStatus &status = report.warmup.decodeBatches[width - 1];
      if (width > affordableWidth ||
          (width > 1 && report.warmup.decodeBatches[width - 2] ==
                            WarmupStepStatus::MemoryLimited)) {
        status = WarmupStepStatus::MemoryLimited;
        ended();
      } else {
        run(RuntimeBootstrapStage::DecodeWarmup, status,
            [&] { return modelRuntime.warmupDecodeBatch(width); }, width > 1);
      }
      // The engine still admits a width memory kept from its warmup, whose
      // first cycle would create its kernels while its requests waited (a
      // cold 48- or 64-row tile took 0.9-1.6 s on a 24 GB M6): its cycles'
      // pipelines are created here, with no step run and no lane of its own
      // (RuntimeModel::prepareDecodeBatch). Where that fails the width
      // creates them as it serves, as it did without it.
      if (status != WarmupStepStatus::MemoryLimited)
        continue;
      try {
        static_cast<void>(modelRuntime.prepareDecodeBatch(width));
      } catch (const std::exception &error) {
        logWarning("The decode pipelines of ", width, " lanes were not created at the start: ", error.what());
      }
    }
    run(RuntimeBootstrapStage::CompositeStateRestore,
        report.warmup.compositeStateRestore,
        [&] { return modelRuntime.warmupCompositeStateRestore(); }, true);
  }

  const auto audit = [&] {
    ActualMemoryReport actual;
    try {
      actual = memoryReporter();
    } catch (const metal::MetalAllocationError &error) {
      report.resourceFailure = resourceAllocationFailure(error.failure());
      fail(report, RuntimeBootstrapStage::MemoryAudit,
           std::string("actual memory reporting failed: ") + error.what());
    } catch (const std::exception &error) {
      fail(report, RuntimeBootstrapStage::MemoryAudit,
           std::string("actual memory reporting failed: ") + error.what());
    } catch (...) {
      fail(report, RuntimeBootstrapStage::MemoryAudit,
           "actual memory reporting failed with an unknown exception");
    }
    report.memoryAudit = auditActualMemory(memoryPlan, actual);
    if (!report.memoryAudit.valid) {
      fail(report, RuntimeBootstrapStage::MemoryAudit,
           report.memoryAudit.describe());
    }
  };
  audit();
  // The split a start left to set up joins last, at the least memory the
  // engine holds (1.7.0's joined before the KV pool and warmup): the audit
  // above gave back what the engine does not keep idle, and runs again after
  // it so that it sees the split.
  if (setUp) {
    WarmupStepStatus status = WarmupStepStatus::Pending;
    run(RuntimeBootstrapStage::AneFfnSetUp, status, [&] {
      const auto started = AwakeClock::now();
      if (const uint32_t rows = setUp(mostRowsMilliseconds)) {
        const KvPool::RunwayHold runway(kvPool, (rows + kv::kPageTokens - 1) / kv::kPageTokens *
                                                    memoryPlan.model().targetKvLayout.blockPages());
        return modelRuntime.warmupPrefill(rows);
      }
      // A set-up that left the GPU alone took at least the clock's tick (1 ns), even where the clock read none.
      return model::WarmupStepResult{"the GPU alone", std::max(millisecondsSince(started) / 1000.0, 1e-9), {}};
    }, true);
    audit();
  }
  report.stage = RuntimeBootstrapStage::Ready;
  report.message = "required warmup paths and memory audit passed";
  return report;
}

std::unique_ptr<ServingRuntime> ServingRuntime::start(
    RuntimeBootstrapConfig config,
    NativeRuntime::ByteSink output,
    std::function<double()> loopMaxTick) {
  if (!loopMaxTick)
    throw std::invalid_argument("the serving runtime was given no measure of its loop's ticks");
  std::unique_ptr<RuntimeResources> resources;
  try {
    resources = RuntimeResources::create(config.resources, config.nativeLoop.engine.maxContext);
  } catch (const RuntimeResourcesError &error) {
    throw RuntimeBootstrapError(error);
  }
  auto &engineConfig = config.nativeLoop.engine;
  if (!engineConfig.contendedPrefillRows)
    engineConfig.contendedPrefillRows =
        defaultContendedFloorRows(resources->backend().capabilities().appleGpuFamily);

  RuntimeBootstrapReport base = reportForPlan(resources->memoryPlan());
  const uint32_t planContext =
      resources->memoryPlan().maximumContextTokens();
  if (!planContext) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         "memory plan cannot hold one model token");
  }
  const uint32_t relaunchContext = config.resources.relaunchContext;
  if (relaunchContext) {
    // A relaunch, planned as the server's first engine was, for
    // --max-context or the automatic context, serves the context that
    // engine served, which its split left. A plan that holds less, as when
    // this Mac's memory budget shrank, has the relaunch serve that, and the
    // server adopts it from Ready (server/runtime.py).
    if (relaunchContext > planContext)
      logLine("The memory plan holds ", planContext, " tokens of context, less than the ",
              relaunchContext, " the server's first engine served.");
    config.nativeLoop.engine.maxContext = std::min(relaunchContext, planContext);
  } else if (!config.nativeLoop.engine.maxContext) {
    // The automatic context, which the plan holds and every start of the
    // model on this Mac that takes its calibration serves alike
    // (AneFfnOutcome::context).
    config.nativeLoop.engine.maxContext = resources->aneFfnOutcome().context;
  } else if (config.nativeLoop.engine.maxContext > planContext) {
    // --max-memory sets the budget only below this Mac's own; the SSD cache's
    // room bounds a context whose KV spills (ContextBounds::bound).
    const auto &budget = resources->memoryPlan().breakdown();
    const protocol::ShortfallBound bound =
        budget.contextBounds.bound() == "disk"
            ? protocol::ShortfallBound::Disk
            : memoryBound(budget.configuredMemoryLimitBytes, budget.hardBudgetBytes);
    base.shortfall = protocol::StartShortfall{.bound = bound, .planContextTokens = planContext};
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         "--max-context " + std::to_string(config.nativeLoop.engine.maxContext) +
             " exceeds the " + std::to_string(planContext) + " tokens the model and " +
             (bound == protocol::ShortfallBound::Disk        ? "the SSD cache's room for its KV"
              : bound == protocol::ShortfallBound::MaxMemory ? "--max-memory"
                                                             : "this Mac's memory") +
             " allow; omit it or pass at most " + std::to_string(planContext));
  }
  config.nativeLoop.engine.vocabularySize =
      config.resources.model.capabilities.vocabularySize;
  // Images are admitted up to the server's pixel cap; a model without vision
  // admits none.
  config.nativeLoop.engine.maxImagePatches =
      config.resources.model.hasVision() ? config.resources.maximumImagePatches
                                         : 0;
  // An image start whose vision memory and prompt cannot fit together spills,
  // or else is refused before it takes any (Engine::imagesFit).
  if (config.nativeLoop.engine.maxImagePatches)
    config.nativeLoop.engine.residentTokensBeside = [plan = resources->memoryPlan()](uint64_t bytes) {
      return plan.residentTokensBeside(bytes);
    };

  std::unique_ptr<model::RuntimeModel> modelRuntime;
  try {
    // The plan's fixed bytes already proved the arenas' sum fits.
    const auto &budget = resources->memoryPlan().breakdown();
    // Admission reports a refusal by its failure alone. One raised while the
    // runtime allocates keeps its own message, which says what to do.
    std::string refusal;
    const metal::AllocationResult arenas =
        resources->memoryGovernor().allocationAdmission()(
            budget.sharedPrefillBytes + budget.sharedDecodeBytes, [&] {
              try {
                modelRuntime = model::createRuntime(resources->modelContext());
              } catch (const metal::MetalAllocationError &error) {
                refusal = error.what();
                throw;
              }
            });
    if (!arenas) {
      throw metal::MetalAllocationError(
          refusal.empty() ? std::string("unable to admit model arenas: ") +
                                metal::allocationFailureName(arenas.failure)
                          : refusal,
          arenas.failure);
    }
  } catch (const metal::MetalAllocationError &error) {
    base.resourceFailure = resourceAllocationFailure(error.failure());
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         std::string("modelRuntime creation failed: ") + error.what());
  } catch (const std::exception &error) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         std::string("modelRuntime creation failed: ") + error.what());
  } catch (...) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         "modelRuntime creation failed with an unknown exception");
  }
  // The parser and engine consume the same resolved ceiling. In automatic
  // mode it cannot be known until resource planning has measured the device.
  const protocol::ProtocolLimits limits = protocolLimitsFor(
      config.resources.model.capabilities, config.nativeLoop.engine.maxContext);
  const protocol::ReadyEvent ready =
      readyEventFor(config.resources.model, config.nativeLoop.engine, limits,
                    resources->memoryPlan().breakdown().maximumBatchWidth);
  std::unique_ptr<NativeRuntime> nativeLoop;
  try {
    connectToGovernor(config.nativeLoop.engine, resources->memoryGovernor());
    // The model's pools join the ledger, which ranks them after the sources
    // the engine registers as it is built (the cache, then the engine's own
    // victims), and the ledger logs each decision it makes.
    MemoryLedger &ledger = resources->memoryGovernor().ledger();
    for (model::ElasticPool *pool : modelRuntime->pools()) {
      if (dynamic_cast<model::ExpertStorePool *>(pool))
        ledger.addPool(*pool, [owner = resources.get()] { return !owner->releasableMemory().leased(); });
      else
        ledger.addPool(*pool);
    }
    ledger.setDecisionLog([](std::string_view line) { logLine(line); });
    config.nativeLoop.engine.spill = resources->spillConfig();
    config.nativeLoop.engine.weights = WeightResidencyConfig{
        .weights = &resources->releasableMemory(),
        .admit = resources->memoryGovernor().allocationAdmission(),
        .idleReleaseMilliseconds = 1000.0 * config.resources.idleReleaseSeconds};
    config.nativeLoop.engineFailed = [owner = resources.get()] { owner->engineFailed(); };
    const model::QwenTargetDimensions adapterDimensions = std::visit(
        [](const auto &layout) -> model::QwenTargetDimensions { return layout; },
        config.resources.model.target);
    const auto physicalLayerCount = std::visit([](const auto &layout) -> std::optional<uint32_t> {
      if constexpr (std::is_same_v<std::decay_t<decltype(layout)>, model::Qwen4ExpLayout>)
        return layout.weightLayers();
      return std::nullopt;
    }, config.resources.model.target);
    auto adapters = std::make_shared<RuntimeAdapterRegistry>(
        resources->backend(), resources->memoryGovernor(), resources->modelContext().model,
        *modelRuntime,
        adapterDimensions, physicalLayerCount,
        resources->cacheIdentity().targetModelSha256,
        resources->cacheIdentity().modelLayoutSha256, *resources, config.resources.modelRoot, limits);
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
    instrumentedRegistry = adapters;
#endif
    ledger.addPool(*adapters);
    const std::weak_ptr<RuntimeAdapterRegistry> weakAdapters = adapters;
    modelRuntime->setAdaptedAneFfnProvider([weakAdapters](const model::AdapterExecutionView &view) {
      const auto registry = weakAdapters.lock();
#ifdef SPLASH_REGISTRY_INSTRUMENTATION
      ++instrumentedProviderCalls;
      instrumentedProviderVersion = view.versionId();
#endif
      return registry ? registry->adaptedAne(view) : nullptr;
    });
    resources->setAdaptedAneCallbacks(
        [weakAdapters] { if (const auto registry = weakAdapters.lock()) registry->releaseIdleAne(); },
        [weakAdapters] { const auto registry = weakAdapters.lock(); return registry ? registry->adaptedAneBytes() : 0; });
    config.nativeLoop.resolveAdapter = [adapters](std::string_view path, std::string_view version) {
      return adapters->resolve(path, version);
    };
    config.nativeLoop.prepareAdapter = [adapters](std::string_view path) {
      return adapters->prepare(path);
    };
    config.nativeLoop.startPrepareAdapter = [adapters](std::string_view path, std::function<void()> notifier) {
      return adapters->startPreparation(path, std::move(notifier));
    };
    config.nativeLoop.resolveResidentAdapter = [adapters](std::string_view path, std::string_view version) {
      return adapters->resident(path, version, false);
    };
    config.nativeLoop.unloadAdapter = [adapters](std::string_view path, std::string_view version) {
      adapters->unload(path, version);
    };
    config.nativeLoop.adapterSnapshot = [adapters] { return adapters->snapshot(); };
    config.nativeLoop.collectAdapters = [adapters] { adapters->collectInactive(); };
    nativeLoop = std::make_unique<NativeRuntime>(
        config.nativeLoop, resources->cache(),
        *modelRuntime, std::move(output), limits);
  } catch (const metal::MetalAllocationError &error) {
    base.resourceFailure = resourceAllocationFailure(error.failure());
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         std::string("native loop creation failed: ") + error.what());
  } catch (const std::exception &error) {
    fail(std::move(base), RuntimeBootstrapStage::ModelCreation,
         std::string("native loop creation failed: ") + error.what());
  }

  RuntimeResources *resourcesPointer = resources.get();
  model::RuntimeModel *modelPointer = modelRuntime.get();
  NativeRuntime *loopPointer = nativeLoop.get();
  // A split left to set up joins as the warmup's last step, with the GPU time
  // of its prefill of a full chunk on the GPU alone, which gives the mixer;
  // a prefill of the least rows it takes creates its kernels.
  std::function<uint32_t(double)> aneFfn;
  if (resources->aneFfnPending())
    aneFfn = [resourcesPointer, modelPointer, loopPointer](double gpuMilliseconds) {
      resourcesPointer->finishAneFfn(gpuMilliseconds, *modelPointer);
      loopPointer->refreshCommandLimits();
      return resourcesPointer->aneFfnMinimumRows();
    };
  RuntimeBootstrapReport report = requireWarmup(
      resources->memoryPlan(), modelRuntime->prefillRowClasses(), *modelRuntime, resources->kvPool(),
      [loopPointer](const protocol::WarmingEvent &event) { loopPointer->announceWarming(event); },
      [resourcesPointer, modelPointer] {
        // Audit every attempted warmup before reclaiming idle buffers.
        // Wider batches and cache memory grow on demand after Ready.
        ActualMemoryReport report = resourcesPointer->actualMemoryReport(
            modelPointer->actualRuntimeMemory());
        // Keep what the first request starts from: one lane's state buffers
        // and one empty KV extent. No cache data is evicted.
        while (modelPointer->releaseIdleBuffer(true)) {
        }
        static_cast<void>(resourcesPointer->cache().releaseEmptyExtents(true));
        // The last check of the host's reserve before Ready weighs what the
        // engine serves with, not the lanes the optional warmups left idle.
        const auto deadline = AwakeClock::now() + kMemoryReleaseWait;
        for (;;) {
          try {
            resourcesPointer->backend().checkOperation();
            break;
          } catch (const metal::MetalAllocationError &) {
            if (AwakeClock::now() >= deadline)
              throw;
          }
          std::this_thread::sleep_for(kMemoryReleasePoll);
        }
        return report;
      },
      aneFfn);
  // The precision the runtime runs at, once warmup has planned every class of
  // chunk and step: how the target's 16-bit projections loaded, then its KV
  // cache, cached states and activations.
  const DeviceCapabilities &device = resources->backend().capabilities();
  logLine("Runtime precision on GPU family ", device.appleGpuFamily, " with ", device.gpuCoreCount, " cores: weights ",
          config.resources.weights == model::gguf::Float16Weights::Q8_0 ? "auto, 16-bit projections as Q8_0"
                                                                        : "original, as their files store them",
          " (--weights), KV cache ", kv::formatName(resources->cacheIdentity().kvLayout.format),
          " (--kv-format), cached states ",
          resources->cacheIdentity().cachedStates, " (--cached-states), activations ",
          modelRuntime->activationsDescription(config.nativeLoop.engine.maxContext), " (--activations)",
          resources->aneFfnMinimumRows() ? "; the Neural Engine FFN split multiplies its share in int8" : "", ".");
  // The pools start at their floors and grow before Ready into the room the
  // host's rule for growth leaves (MemoryGovernor::growToTargets), which
  // serving's control passes keep to, at macOS's pressure now: a warning that
  // began during the start holds them at their floors.
  resources->memoryGovernor().growToTargets(nativeLoop->monotonicMilliseconds(),
                                            config.resources.memoryPressure ? config.resources.memoryPressure()
                                                                            : MemoryPressure::Normal);

  return std::unique_ptr<ServingRuntime>(
      new ServingRuntime(std::move(resources), std::move(modelRuntime), std::move(nativeLoop), ready,
                         std::move(report), std::move(loopMaxTick)));
}

} // namespace splash::engine
