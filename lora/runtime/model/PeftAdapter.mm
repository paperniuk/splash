#include "model/PeftAdapter.hpp"
#include "model/AdapterGraphConfig.hpp"
#include "model/WeightStore.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/LoRA.h"
#include "metal/abi/GDN.h"

#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <ranges>
#include <regex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>

namespace splash::model {
namespace {

[[noreturn]] void invalid(std::string_view reason) {
  throw WeightStoreError("PEFT adapter: " + std::string(reason));
}

bool isNull(id value) { return !value || value == [NSNull null]; }

bool boolean(NSDictionary *object, NSString *key, bool fallback = false) {
  id value = object[key];
  if (isNull(value)) return fallback;
  if (![value isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID())
    invalid(std::string(key.UTF8String) + " must be a boolean");
  return [value boolValue];
}

double finiteNumber(NSDictionary *object, NSString *key) {
  id value = object[key];
  if (![value isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    invalid(std::string(key.UTF8String) + " must be numeric");
  const double number = [value doubleValue];
  if (!std::isfinite(number)) invalid(std::string(key.UTF8String) + " must be finite");
  return number;
}

double positive(NSDictionary *object, NSString *key) {
  const double number = finiteNumber(object, key);
  if (number <= 0) invalid(std::string(key.UTF8String) + " must be positive");
  return number;
}

std::string text(id value, std::string_view field) {
  if (![value isKindOfClass:[NSString class]]) invalid(std::string(field) + " must be a string");
  const char *utf8 = [value UTF8String];
  if (!utf8) invalid(std::string(field) + " is invalid UTF-8");
  return utf8;
}

NSDictionary *pattern(NSDictionary *config, NSString *field) {
  id value = config[field];
  if (isNull(value)) return @{};
  if (![value isKindOfClass:[NSDictionary class]]) invalid(std::string(field.UTF8String) + " must be an object");
  return value;
}

bool hasValue(NSDictionary *config, NSString *field) {
  id value = config[field];
  if (isNull(value)) return false;
  if ([value isKindOfClass:[NSNumber class]] &&
      CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID()) return [value boolValue];
  if ([value isKindOfClass:[NSArray class]] || [value isKindOfClass:[NSDictionary class]])
    return [value count] != 0;
  if ([value isKindOfClass:[NSString class]]) return [value length] != 0;
  return true;
}

void validateConfigFields(NSDictionary *config) {
  // Keep this list explicit: PEFT may add fields whose inference semantics
  // Splash does not yet know. Unknown keys must not be silently accepted.
  static NSSet<NSString *> *known = [NSSet setWithArray:@[
      @"peft_type", @"peft_version", @"task_type", @"auto_mapping",
      @"base_model_name_or_path", @"revision", @"inference_mode", @"r",
      @"target_modules", @"exclude_modules", @"lora_alpha", @"lora_dropout",
      @"fan_in_fan_out", @"bias", @"use_rslora", @"modules_to_save",
      @"init_lora_weights", @"layers_to_transform", @"layers_pattern",
      @"rank_pattern", @"alpha_pattern", @"megatron_config", @"megatron_core",
      @"trainable_token_indices", @"loftq_config", @"eva_config", @"corda_config",
      @"astra_config", @"lora_ga_config", @"use_dora", @"velora_config",
      @"alora_invocation_tokens", @"use_qalora", @"qalora_group_size",
      @"monteclora_config", @"layer_replication", @"runtime_config", @"lora_bias",
      @"target_parameters", @"use_bdlora", @"arrow_config", @"kasa_config",
      @"ensure_weight_tying"]];
  for (id key in config) {
    if (![key isKindOfClass:[NSString class]]) invalid("config field name must be a string");
    if (![known containsObject:key]) invalid("unknown config field: " + text(key, "config field"));
  }
  if (hasValue(config, @"task_type") && text(config[@"task_type"], "task_type") != "CAUSAL_LM")
    invalid("task_type needs a compatible model task");
  static_cast<void>(boolean(config, @"inference_mode"));
  if (hasValue(config, @"peft_version")) static_cast<void>(text(config[@"peft_version"], "peft_version"));
  if (hasValue(config, @"lora_dropout")) {
    id dropout = config[@"lora_dropout"];
    if (![dropout isKindOfClass:[NSNumber class]] ||
        CFGetTypeID((__bridge CFTypeRef)dropout) == CFBooleanGetTypeID() ||
        !std::isfinite([dropout doubleValue]) || [dropout doubleValue] < 0 || [dropout doubleValue] > 1)
      invalid("lora_dropout must be in [0,1]");
  }
  for (NSString *field in @[@"megatron_config", @"lora_ga_config", @"velora_config",
                            @"monteclora_config", @"kasa_config"]) {
    if (hasValue(config, field)) invalid(std::string(field.UTF8String) + " needs an inference implementation");
  }
  id runtime = config[@"runtime_config"];
  if (!isNull(runtime)) {
    if (![runtime isKindOfClass:[NSDictionary class]]) invalid("runtime_config must be an object");
    for (id key in (NSDictionary *)runtime)
      if (![key isKindOfClass:[NSString class]] || ![key isEqualToString:@"ephemeral_gpu_offload"])
        invalid("unknown runtime_config field");
    static_cast<void>(boolean(runtime, @"ephemeral_gpu_offload"));
  }
}

void requireOrdinaryInitialization(NSDictionary *config) {
  id value = config[@"init_lora_weights"];
  if (isNull(value) || ([value isKindOfClass:[NSNumber class]] &&
                        CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())) return;
  const std::string method = text(value, "init_lora_weights");
  if (method == "gaussian" || method == "eva" || method == "orthogonal" ||
      method == "mica" || method == "nora") return;
  invalid("init_lora_weights=" + method +
          " needs verified conversion or its transformed base weights");
}

std::string canonicalPatternKey(std::string key) {
  if (key.starts_with("base_model.model.")) key.erase(0, sizeof("base_model.model.") - 1);
  if (key.starts_with("model.")) key.erase(0, sizeof("model.") - 1);
  if (key.starts_with("language_model.")) key.erase(0, sizeof("language_model.") - 1);
  if (key.starts_with("layers.")) return "model.language_model." + key;
  return key;
}

// PEFT parameter selectors match complete module path components at the tail.
bool parameterTargetMatches(std::string_view module, std::string_view selector) {
  return !selector.empty() && (module == selector ||
      (module.size() > selector.size() && module.ends_with(selector) &&
       module[module.size() - selector.size() - 1] == '.'));
}

bool selectorMatches(id selector, const std::string &module, const char *field) {
  if (isNull(selector)) return false;
  if ([selector isKindOfClass:[NSString class]]) {
    const std::string expression = text(selector, field);
    if (std::string_view(field) == "target_modules" && expression == "all-linear")
      return module != "lm_head" && !module.ends_with(".embed_tokens") && !module.ends_with(".lm_head");
    try {
      return std::regex_match(module, std::regex(expression));
    } catch (const std::regex_error &) {
      invalid(std::string(field) + " contains an invalid regular expression");
    }
  }
  for (id item in (NSArray *)selector)
    if (parameterTargetMatches(module, text(item, field))) return true;
  return false;
}

void validateAdapterIndex(const std::filesystem::path &directory, const SafetensorsCheckpoint &checkpoint) {
  const auto indexPath = directory / "adapter_model.safetensors.index.json";
  std::error_code error;
  if (!std::filesystem::exists(indexPath, error)) {
    if (error) invalid("cannot inspect adapter safetensors index");
  } else {
    const auto size = std::filesystem::file_size(indexPath, error);
    if (error || size > (uint64_t{256} << 20)) invalid("adapter safetensors index is unreadable or too large");
    NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:indexPath.c_str()]];
    id index = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![index isKindOfClass:[NSDictionary class]] ||
        ![index[@"weight_map"] isKindOfClass:[NSDictionary class]])
      invalid("invalid adapter safetensors index");
    NSDictionary *map = index[@"weight_map"];
    for (id key in map) {
      const std::string name = text(key, "index tensor name");
      const std::string shard = text(map[key], "index shard name");
      const SourceTensor *tensor = checkpoint.find(name);
      if (!tensor || tensor->file->path().filename() != shard)
        invalid("adapter safetensors index references missing or misplaced tensor: " + name);
    }
    for (const std::string &name : checkpoint.tensorNames())
      if (!map[[NSString stringWithUTF8String:name.c_str()]])
        invalid("adapter safetensors index omits tensor: " + name);
  }
  static const std::regex numbered(R"(^adapter_model-([0-9]+)-of-([0-9]+)\.safetensors$)");
  std::set<unsigned long> seen;
  unsigned long total = 0;
  for (const auto &entry : std::filesystem::directory_iterator(directory)) {
    std::smatch match;
    const std::string name = entry.path().filename().string();
    if (!std::regex_match(name, match, numbered)) continue;
    unsigned long part, count;
    try { part = std::stoul(match[1]); count = std::stoul(match[2]); }
    catch (const std::exception &) { invalid("invalid adapter shard numbering: " + name); }
    if (!count || count > 1024 || !part || part > count || (total && total != count) ||
        !seen.insert(part).second)
      invalid("invalid adapter shard numbering: " + name);
    total = count;
  }
  if (total && seen.size() != total) invalid("missing declared adapter shard");
}

// NSJSONSerialization does not retain object member order. Read the two pattern
// objects from the already validated JSON text, retaining Python dict ordering.
class PatternJsonOrder final {
 public:
  explicit PatternJsonOrder(std::string_view json) : json_(json) {}
  std::vector<std::pair<std::string, std::string>> keys(std::string_view field) {
    pos_ = 0;
    std::vector<std::pair<std::string, std::string>> result;
    whitespace(); ++pos_; // root object (validated by Foundation)
    whitespace();
    while (json_[pos_] != '}') {
      const std::string name = string();
      whitespace(); ++pos_; whitespace(); // colon
      if (name == field && json_[pos_] == '{') {
        result.clear(); ++pos_; whitespace();
        while (json_[pos_] != '}') {
          std::string key = string();
          whitespace(); ++pos_; whitespace();
          const size_t valueStart = pos_;
          skipValue();
          const std::string value(json_.substr(valueStart, pos_ - valueStart));
          const auto existing = std::find_if(result.begin(), result.end(), [&](const auto &entry) {
            return entry.first == key;
          });
          if (existing == result.end()) result.emplace_back(std::move(key), value);
          else existing->second = value;
          whitespace();
          if (json_[pos_] == ',') { ++pos_; whitespace(); } else break;
        }
        ++pos_;
      } else {
        if (name == field) {
          result.clear();
          if (json_.substr(pos_, 4) != "null") invalid(std::string(field) + " must be an object");
        }
        skipValue();
      }
      whitespace();
      if (json_[pos_] == ',') { ++pos_; whitespace(); } else break;
    }
    return result;
  }
 private:
  void whitespace() { while (pos_ < json_.size() && (json_[pos_] == ' ' || json_[pos_] == '\n' ||
      json_[pos_] == '\r' || json_[pos_] == '\t')) ++pos_; }
  std::string string() {
    const size_t start = pos_++;
    while (pos_ < json_.size()) {
      if (json_[pos_] == '\\') { pos_ += 2; continue; }
      if (json_[pos_++] == '"') break;
    }
    // Foundation decodes escapes and Unicode exactly as it decoded the config.
    const std::string encoded = "[" + std::string(json_.substr(start, pos_ - start)) + "]";
    NSData *bytes = [NSData dataWithBytes:encoded.data() length:encoded.size()];
    id decoded = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:nil];
    if (![decoded isKindOfClass:[NSArray class]] || [decoded count] != 1)
      invalid("invalid pattern key in adapter_config.json");
    return text(decoded[0], "pattern key");
  }
  void skipValue() {
    whitespace();
    if (json_[pos_] == '"') { static_cast<void>(string()); return; }
    if (json_[pos_] == '{' || json_[pos_] == '[') {
      const char close = json_[pos_++] == '{' ? '}' : ']';
      whitespace();
      while (json_[pos_] != close) {
        if (json_[pos_] == ':' || json_[pos_] == ',') ++pos_;
        else skipValue();
        whitespace();
      }
      ++pos_; return;
    }
    while (pos_ < json_.size() && json_[pos_] != ',' && json_[pos_] != '}' &&
           json_[pos_] != ']' && json_[pos_] != ' ' && json_[pos_] != '\n' &&
           json_[pos_] != '\r' && json_[pos_] != '\t') ++pos_;
  }
  std::string_view json_;
  size_t pos_ = 0;
};

struct OrderedPattern final {
  struct Entry { __strong NSRegularExpression *regex; __strong id value; };
  std::vector<Entry> entries;
  OrderedPattern(NSString *field, PatternJsonOrder &order) {
    for (const auto &[key, rawValue] : order.keys(field.UTF8String)) {
      if (key.empty()) invalid("empty pattern key");
      // ICU supports the common PEFT regex constructs, including lookbehind
      // and scoped flags. Reject Python-only syntax whose meaning differs.
      for (size_t i = 0; i < key.size(); ++i) {
        if (key[i] == '\\' && i + 1 < key.size()) {
          if (std::string_view("ZNU").find(key[i + 1]) != std::string_view::npos)
            invalid("unsupported Python regex escape in rank/alpha pattern: " + key);
          ++i;
        } else if (key.compare(i, 3, "(?P") == 0 || key.compare(i, 3, "(?#") == 0 ||
                   key.compare(i, 3, "(?(") == 0) {
          invalid("unsupported Python regex construct in rank/alpha pattern: " + key);
        }
      }
      const std::string source = "(?:.*\\.)?(?:" + key + ")$";
      NSString *expression = [NSString stringWithUTF8String:source.c_str()];
      NSError *error = nil;
      NSRegularExpression *compiled = [NSRegularExpression regularExpressionWithPattern:expression
                                                                                 options:0 error:&error];
      if (!compiled || error) invalid("invalid rank/alpha regex pattern: " + key);
      const std::string wrappedValue = "[" + rawValue + "]";
      NSData *valueData = [NSData dataWithBytes:wrappedValue.data() length:wrappedValue.size()];
      id decoded = [NSJSONSerialization JSONObjectWithData:valueData options:0 error:nil];
      if (![decoded isKindOfClass:[NSArray class]] || [decoded count] != 1)
        invalid("invalid rank/alpha pattern value: " + key);
      entries.push_back({compiled, decoded[0]});
    }
  }
  id parameterFor(const std::string &module) const {
    NSString *subject = [NSString stringWithUTF8String:module.c_str()];
    NSRange range = NSMakeRange(0, subject.length);
    for (const auto &entry : entries) {
      NSTextCheckingResult *match = [entry.regex firstMatchInString:subject options:NSMatchingAnchored range:range];
      if (match && NSEqualRanges(match.range, range)) return entry.value;
    }
    return nil;
  }
};

struct ProjectionShape final {
  PeftProjection projection;
  uint32_t input;
  uint32_t output;
  uint32_t expert = 0;
};

struct VisionProjectionShape final {
  PeftKey key;
  uint32_t input;
  uint32_t output;
};

VisionProjectionShape visionProjectionFor(std::string_view module,
                                          const QwenTargetDimensions &target,
                                          const ops::VisionLayout &vision) {
  const size_t prefix = module.find("visual.") != std::string_view::npos
      ? module.find("visual.") + 7 : module.find("vision_tower.") != std::string_view::npos
      ? module.find("vision_tower.") + sizeof("vision_tower.") - 1 : std::string_view::npos;
  if (prefix == std::string_view::npos) invalid("unmapped vision module: " + std::string(module));
  module.remove_prefix(prefix);
  const uint32_t last = target.layers + 1 + vision.depth;
  if (module == "patch_embed.proj")
    return {{last, PeftProjection::VisionPatch, 0}, vision.patchDimension, vision.hiddenSize};
  if (module == "merger.linear_fc1")
    return {{last, PeftProjection::VisionMergerUp, 0}, vision.mergedHiddenSize, vision.mergedHiddenSize};
  if (module == "merger.linear_fc2")
    return {{last, PeftProjection::VisionMergerDown, 0}, vision.mergedHiddenSize, vision.outputHiddenSize};
  static const std::regex blockPattern(
      R"(^blocks\.([0-9]+)\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)$)");
  std::cmatch match;
  const std::string name(module);
  if (!std::regex_match(name.c_str(), match, blockPattern))
    invalid("unmapped vision projection: " + std::string(module));
  const unsigned long block = std::stoul(match[1]);
  if (block >= vision.depth) invalid("vision block index is out of range: " + std::string(module));
  const uint32_t layer = target.layers + 1 + static_cast<uint32_t>(block);
  const std::string projection = match[2];
  if (projection == "attn.qkv")
    return {{layer, PeftProjection::VisionQkv, 0}, vision.hiddenSize, 3 * vision.hiddenSize};
  if (projection == "attn.proj")
    return {{layer, PeftProjection::VisionAttentionOutput, 0}, vision.hiddenSize, vision.hiddenSize};
  if (projection == "mlp.linear_fc1")
    return {{layer, PeftProjection::VisionMlpUp, 0}, vision.hiddenSize, vision.intermediateSize};
  return {{layer, PeftProjection::VisionMlpDown, 0}, vision.intermediateSize, vision.hiddenSize};
}

struct VisionSavedShape final {
  VisionSavedKey key;
  uint32_t width;
  uint32_t input;
  bool norm;
};

VisionSavedShape visionSavedFor(std::string_view module, bool weight,
                               const QwenTargetDimensions &target,
                               const ops::VisionLayout &vision) {
  const size_t prefix = module.find("visual.") != std::string_view::npos
      ? module.find("visual.") + 7 : module.find("vision_tower.") != std::string_view::npos
      ? module.find("vision_tower.") + sizeof("vision_tower.") - 1 : std::string_view::npos;
  if (prefix == std::string_view::npos) invalid("unmapped vision module: " + std::string(module));
  const std::string_view local = module.substr(prefix);
  if (local == "merger.norm")
    return {{vision.depth, weight ? VisionSavedTensor::MergerNormWeight :
        VisionSavedTensor::MergerNormBias}, vision.hiddenSize, 0, true};
  static const std::regex blockNorm(R"(^blocks\.([0-9]+)\.(norm1|norm2)$)");
  std::cmatch match;
  const std::string name(local);
  if (std::regex_match(name.c_str(), match, blockNorm)) {
    const unsigned long block = std::stoul(match[1]);
    if (block >= vision.depth) invalid("vision norm block is out of range: " + std::string(module));
    const bool first = match[2] == "norm1";
    return {{static_cast<uint32_t>(block), first
        ? (weight ? VisionSavedTensor::Norm1Weight : VisionSavedTensor::Norm1Bias)
        : (weight ? VisionSavedTensor::Norm2Weight : VisionSavedTensor::Norm2Bias)},
        vision.hiddenSize, 0, true};
  }
  const VisionProjectionShape projection = visionProjectionFor(module, target, vision);
  const uint32_t block = projection.key.layer == target.layers + 1 + vision.depth
      ? vision.depth : projection.key.layer - target.layers - 1;
  VisionSavedTensor kind{};
  switch (projection.key.projection) {
    case PeftProjection::VisionPatch: kind = weight ? VisionSavedTensor::PatchWeight : VisionSavedTensor::PatchBias; break;
    case PeftProjection::VisionQkv: kind = weight ? VisionSavedTensor::QkvWeight : VisionSavedTensor::QkvBias; break;
    case PeftProjection::VisionAttentionOutput: kind = weight ? VisionSavedTensor::AttentionOutputWeight : VisionSavedTensor::AttentionOutputBias; break;
    case PeftProjection::VisionMlpUp: kind = weight ? VisionSavedTensor::MlpUpWeight : VisionSavedTensor::MlpUpBias; break;
    case PeftProjection::VisionMlpDown: kind = weight ? VisionSavedTensor::MlpDownWeight : VisionSavedTensor::MlpDownBias; break;
    case PeftProjection::VisionMergerUp: kind = weight ? VisionSavedTensor::MergerUpWeight : VisionSavedTensor::MergerUpBias; break;
    case PeftProjection::VisionMergerDown: kind = weight ? VisionSavedTensor::MergerDownWeight : VisionSavedTensor::MergerDownBias; break;
    default: invalid("unmapped saved vision projection: " + std::string(module));
  }
  return {{block, kind}, projection.output, projection.input, false};
}

ProjectionShape projectionFor(std::string_view module, uint32_t layer,
                              const QwenTargetDimensions &d) {
  const uint32_t hidden = d.hiddenSize;
  const bool attention = d.isFullAttentionLayer(layer);
  const uint32_t gdnOut = d.gdnValueHeads * d.gdnHeadDimension;
  const uint32_t attentionQ = d.attentionWidth * (d.attentionGate ? 2 : 1);
  const uint32_t attentionKv = d.attentionKvHeads * d.attentionHeadDimension;
  if (d.hyperConnected()) {
    const uint32_t streams = d.streamWidth();
    if (module == "hc_attn_down" || module == "attn_hyper_connection.input_mix_weight_down")
      return {PeftProjection::HyperAttentionDown, streams, d.hyperRank};
    if (module == "hc_attn_up" || module == "attn_hyper_connection.input_mix_weight_up")
      return {PeftProjection::HyperAttentionUp, d.hyperRank, streams};
    if (module == "hc_ffn_down" || module == "ffn_hyper_connection.input_mix_weight_down")
      return {PeftProjection::HyperFfnDown, streams, d.hyperRank};
    if (module == "hc_ffn_up" || module == "ffn_hyper_connection.input_mix_weight_up")
      return {PeftProjection::HyperFfnUp, d.hyperRank, streams};
    if (layer == d.pleLayer) {
      if (module == "ple_key" || module == "ple.key_proj")
        return {PeftProjection::PleKey, d.pleWidth(), streams};
      if (module == "ple_value" || module == "ple.value_proj")
        return {PeftProjection::PleValue, d.pleWidth(), hidden};
    }
    if (attention && d.hasIndexer()) {
      if (module == "indexer.q_proj" || module == "self_attn.indexer.q_proj")
        return {PeftProjection::QsaQuery, hidden, d.indexerHeads * d.indexerHeadDimension};
      if (module == "indexer.k_proj" || module == "self_attn.indexer.k_proj")
        return {PeftProjection::QsaKey, hidden, d.indexerHeadDimension};
    }
  }
  if (module == "self_attn.q_proj" && attention) return {PeftProjection::AttentionQ, hidden, attentionQ};
  if (module == "self_attn.k_proj" && attention) return {PeftProjection::AttentionK, hidden, attentionKv};
  if (module == "self_attn.v_proj" && attention) return {PeftProjection::AttentionV, hidden, attentionKv};
  if (module == "self_attn.o_proj" && attention) return {PeftProjection::AttentionOutput, d.attentionWidth, hidden};
  if (module == "linear_attn.in_proj_qkv" && !attention)
    return {PeftProjection::GdnQkv, hidden, d.convolutionDimension};
  if (module == "linear_attn.in_proj_z" && !attention)
    return {PeftProjection::GdnZ, hidden, gdnOut};
  if (module == "linear_attn.in_proj_b" && !attention)
    return {PeftProjection::GdnB, hidden, d.gdnValueHeads};
  if (module == "linear_attn.in_proj_a" && !attention)
    return {PeftProjection::GdnA, hidden, d.gdnValueHeads};
  if (module == "linear_attn.out_proj" && !attention)
    return {PeftProjection::GdnOutput, gdnOut, hidden};
  if (!d.isMoeLayer(layer)) {
    if (module == "mlp.gate_proj") return {PeftProjection::DenseGate, hidden, d.intermediateSize};
    if (module == "mlp.up_proj") return {PeftProjection::DenseUp, hidden, d.intermediateSize};
    if (module == "mlp.down_proj") return {PeftProjection::DenseDown, d.intermediateSize, hidden};
  } else {
    if (module == "mlp.gate" || module == "mlp.router")
      return {PeftProjection::Router, hidden, d.experts};
    if (module == "mlp.shared_expert_gate" && d.sharedExpertGate)
      return {PeftProjection::SharedScalarGate, hidden, 1};
    const uint32_t sharedWidth = d.sharedExpertSlices * d.expertIntermediateSize;
    if (module == "mlp.shared_expert.gate_proj") return {PeftProjection::SharedGate, hidden, sharedWidth};
    if (module == "mlp.shared_expert.up_proj") return {PeftProjection::SharedUp, hidden, sharedWidth};
    if (module == "mlp.shared_expert.down_proj") return {PeftProjection::SharedDown, sharedWidth, hidden};
    static const std::regex expertPattern(R"(^mlp\.experts\.([0-9]+)\.(gate_proj|up_proj|down_proj)$)");
    std::cmatch parts;
    const std::string name(module);
    if (std::regex_match(name.c_str(), parts, expertPattern)) {
      const unsigned long expert = std::stoul(parts[1]);
      if (expert >= d.experts) invalid("expert index is out of range: " + name);
      const std::string part = parts[2];
      if (part == "gate_proj") return {PeftProjection::ExpertGate, hidden, d.expertIntermediateSize,
                                       static_cast<uint32_t>(expert)};
      if (part == "up_proj") return {PeftProjection::ExpertUp, hidden, d.expertIntermediateSize,
                                     static_cast<uint32_t>(expert)};
      return {PeftProjection::ExpertDown, d.expertIntermediateSize, hidden,
              static_cast<uint32_t>(expert)};
    }
  }
  invalid("unsupported projection or wrong layer type: " + std::string(module));
}

ProjectionShape finalHyperProjectionFor(std::string_view module, const QwenTargetDimensions &d) {
  if (!d.hyperConnected()) invalid("final hyper-connection target needs a hyper-connected base");
  if (module == "output_hc_down" || module == "final_hyper_connection.input_mix_weight_down")
    return {PeftProjection::HyperFinalDown, d.streamWidth(), d.hyperRank};
  if (module == "output_hc_up" || module == "final_hyper_connection.input_mix_weight_up")
    return {PeftProjection::HyperFinalUp, d.hyperRank, d.streamWidth()};
  invalid("unknown final hyper-connection projection: " + std::string(module));
}

ProjectionShape packedProjectionFor(std::string_view module, uint32_t layer,
                                    const QwenTargetDimensions &d) {
  if (!d.isMoeLayer(layer)) invalid("packed expert target is outside a MoE layer");
  if (module == "mlp.experts.down_proj" || module == "ffn_down_exps")
    return {PeftProjection::ExpertDown, d.expertIntermediateSize, d.hiddenSize};
  if (module == "mlp.experts.gate_proj" || module == "ffn_gate_exps")
    return {PeftProjection::ExpertGate, d.hiddenSize, d.expertIntermediateSize};
  if (module == "mlp.experts.up_proj" || module == "ffn_up_exps")
    return {PeftProjection::ExpertUp, d.hiddenSize, d.expertIntermediateSize};
  if (module == "mlp.experts.gate_up_proj" || module == "ffn_gate_up_exps")
    return {PeftProjection::ExpertGateUp, d.hiddenSize, 2 * d.expertIntermediateSize};
  invalid("unmapped packed expert target: " + std::string(module));
}

bool supportedFactorType(const std::string &type) {
  return type == "F32" || type == "F16" || type == "BF16";
}

struct HalfPair final {
  const SourceTensor *a = nullptr;
  const SourceTensor *b = nullptr;
  const SourceTensor *bias = nullptr;
  const SourceTensor *baseBias = nullptr;
  const SourceTensor *magnitude = nullptr;
  std::string module;
  std::string patternModule;
  uint32_t layer = 0;
};

uint32_t boundedInteger(id value, std::string_view field, uint32_t maximum) {
  if (![value isKindOfClass:[NSNumber class]] ||
      CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    invalid(std::string(field) + " must be an integer");
  const double number = [value doubleValue];
  if (!std::isfinite(number) || number < 1 || number > maximum || std::floor(number) != number)
    invalid(std::string(field) + " is out of range");
  return static_cast<uint32_t>(number);
}

struct BdLoraRules final {
  uint32_t blocks = 1;
  bool strict = false;
  std::vector<std::string> aPatterns, bPatterns;

  static BdLoraRules read(NSDictionary *config) {
    BdLoraRules result;
    id saved = config[@"use_bdlora"];
    if (isNull(saved) || ([saved isKindOfClass:[NSNumber class]] &&
                          CFGetTypeID((__bridge CFTypeRef)saved) == CFBooleanGetTypeID() &&
                          ![saved boolValue])) return result;
    if (![saved isKindOfClass:[NSDictionary class]]) invalid("use_bdlora must be an object");
    NSDictionary *rules = saved;
    for (id key in rules)
      if (![key isKindOfClass:[NSString class]] ||
          ![@[@"target_modules_bd_a", @"target_modules_bd_b", @"nblocks", @"match_strict"] containsObject:key])
        invalid("unknown use_bdlora field");
    result.blocks = isNull(rules[@"nblocks"]) ? 1 : boundedInteger(rules[@"nblocks"], "use_bdlora.nblocks", 4096);
    result.strict = boolean(rules, @"match_strict", true);
    const auto readPatterns = [&](NSString *field, std::vector<std::string> &destination) {
      id list = rules[field];
      if (isNull(list)) return;
      if (![list isKindOfClass:[NSArray class]])
        invalid(std::string(field.UTF8String) + " must be an array");
      for (id value in list) {
        const std::string pattern = text(value, field.UTF8String);
        if (pattern.empty()) invalid("empty BD-LoRA target pattern");
        destination.push_back(pattern);
      }
    };
    readPatterns(@"target_modules_bd_a", result.aPatterns);
    readPatterns(@"target_modules_bd_b", result.bPatterns);
    return result;
  }

  std::pair<uint32_t, uint32_t> factorBlocks(const std::string &module, bool enforceStrict = true) const {
    const auto matches = [&](const std::vector<std::string> &patterns) {
      return std::ranges::any_of(patterns, [&](const std::string &pattern) {
        return module.find(pattern) != std::string::npos;
      });
    };
    const bool a = matches(aPatterns), b = matches(bPatterns);
    if (a && b) invalid("BD-LoRA target matches both A and B patterns: " + module);
    if (enforceStrict && strict && !a && !b)
      invalid("BD-LoRA target matches neither A nor B pattern: " + module);
    return {a ? blocks : 1, b ? blocks : 1};
  }
};

std::string fileDigest(const WeightSource &source) {
  CC_SHA256_CTX state{};
  CC_SHA256_Init(&state);
  std::vector<uint8_t> chunk(1 << 20);
  for (uint64_t offset = 0; offset < source.bytes();) {
    const size_t count = static_cast<size_t>(std::min<uint64_t>(chunk.size(), source.bytes() - offset));
    source.readFile(offset, std::span(chunk).first(count));
    CC_SHA256_Update(&state, chunk.data(), static_cast<CC_LONG>(count));
    offset += count;
  }
  std::array<uint8_t, CC_SHA256_DIGEST_LENGTH> digest{};
  CC_SHA256_Final(digest.data(), &state);
  return digestHex(digest);
}

std::string bindingDigest(const std::filesystem::path &path, const std::string &installed,
                          const std::string &modelLayout, bool *hasModelLayout) {
  std::error_code error;
  const auto bytes = std::filesystem::file_size(path, error);
  if (error || bytes > 4096)
    invalid("splash_base_binding.json is required with the installed target_model_sha256");
  NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
  if (!data) invalid("cannot read splash_base_binding.json");
  id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
  if (![parsed isKindOfClass:[NSDictionary class]] || ([parsed count] != 1 && [parsed count] != 2) ||
      ![parsed[@"target_model_sha256"] isKindOfClass:[NSString class]])
    invalid("splash_base_binding.json needs target_model_sha256 and optional model_layout_sha256");
  const std::string declared = text(parsed[@"target_model_sha256"], "target_model_sha256");
  if (declared.size() != 64 || !std::all_of(declared.begin(), declared.end(), [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
      })) invalid("target_model_sha256 must be a lowercase SHA-256 digest");
  if (declared != installed) invalid("adapter base binding does not match the installed target_model_sha256");
  *hasModelLayout = [parsed count] == 2;
  if (*hasModelLayout) {
    if (![parsed[@"model_layout_sha256"] isKindOfClass:[NSString class]])
      invalid("splash_base_binding.json has an unknown or invalid field");
    const std::string declaredLayout = text(parsed[@"model_layout_sha256"], "model_layout_sha256");
    if (modelLayout.empty() || declaredLayout != modelLayout)
      invalid("adapter model_layout_sha256 does not match the installed model assembly");
  }
  return weightDigest(std::span<const uint8_t>(static_cast<const uint8_t *>(data.bytes), data.length));
}

std::string ggufModule(std::string_view name) {
  if (name == "attn_q") return "self_attn.q_proj";
  if (name == "attn_k") return "self_attn.k_proj";
  if (name == "attn_v") return "self_attn.v_proj";
  if (name == "attn_output") return "self_attn.o_proj";
  if (name == "attn_qkv") return "linear_attn.in_proj_qkv";
  if (name == "attn_gate") return "linear_attn.in_proj_z";
  if (name == "ssm_beta") return "linear_attn.in_proj_b";
  if (name == "ssm_alpha") return "linear_attn.in_proj_a";
  if (name == "ssm_out") return "linear_attn.out_proj";
  if (name == "ffn_gate") return "mlp.gate_proj";
  if (name == "ffn_up") return "mlp.up_proj";
  if (name == "ffn_down") return "mlp.down_proj";
  if (name == "ffn_gate_shexp") return "mlp.shared_expert.gate_proj";
  if (name == "ffn_up_shexp") return "mlp.shared_expert.up_proj";
  if (name == "ffn_down_shexp") return "mlp.shared_expert.down_proj";
  if (name == "ffn_gate_inp") return "mlp.gate";
  if (name == "hc_attn_down" || name == "hc_attn_up" ||
      name == "hc_ffn_down" || name == "hc_ffn_up" ||
      name == "ple_key" || name == "ple_value" ||
      name == "indexer.q_proj" || name == "indexer.k_proj") return std::string(name);
  return {};
}

std::string ggufPackedModule(std::string_view name) {
  if (name == "ffn_down_exps") return "mlp.experts.down_proj";
  if (name == "ffn_gate_exps") return "mlp.experts.gate_proj";
  if (name == "ffn_up_exps") return "mlp.experts.up_proj";
  if (name == "ffn_gate_up_exps") return "mlp.experts.gate_up_proj";
  return {};
}

std::map<std::string, std::string> checkPackageAssets(const std::filesystem::path &directory,
                                                      std::string_view format) {
  bool hasSafetensors = false;
  std::map<std::string, std::string> tokenizerAssets;
  for (const auto &entry : std::filesystem::directory_iterator(directory))
    hasSafetensors |= entry.path().extension() == ".safetensors";
  const auto record = [&](const std::filesystem::path &file) {
    const auto relative = file.lexically_relative(directory).generic_string();
    if (std::filesystem::is_symlink(file) || !std::filesystem::is_regular_file(file))
      invalid("tokenizer asset must be a regular package file: " + relative);
    std::error_code error;
    const uint64_t bytes = std::filesystem::file_size(file, error);
    if (error || bytes > (128u << 20)) invalid("tokenizer asset is unreadable or too large: " + relative);
    NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:file.c_str()]];
    if (!data) invalid("cannot read tokenizer asset: " + relative);
    tokenizerAssets.emplace(relative, weightDigest(std::span<const uint8_t>(
        static_cast<const uint8_t *>(data.bytes), data.length)));
  };
  for (const auto &entry : std::filesystem::directory_iterator(directory)) {
    const std::string name = entry.path().filename().string();
    if (name == "adapter_model.bin" && !hasSafetensors)
      invalid("legacy adapter_model.bin requires dev/tools/convert_peft_bin.py in a PyTorch environment");
    if (name == "head" || name == "lm_head.safetensors")
      invalid(std::string(format) + " package contains separate head weights requiring a task-head path");
    if (name == "generation_config.json")
      invalid("adapter generation_config.json needs request-scoped generation defaults");
    if (name == "preprocessor_config.json" || name == "processor_config.json" ||
        name == "image_processor_config.json")
      invalid("adapter contains a processor asset requiring a request-scoped vision processor: " + name);
    if (name == "tokenizer" && entry.is_directory()) {
      if (entry.is_symlink()) invalid("tokenizer directory cannot be a symlink");
      for (const auto &asset : std::filesystem::recursive_directory_iterator(entry.path())) {
        if (asset.is_symlink()) invalid("tokenizer asset cannot be a symlink");
        if (asset.is_directory()) continue;
        record(asset.path());
      }
      continue;
    }
    if (name.starts_with("tokenizer") || name == "special_tokens_map.json" ||
        name == "added_tokens.json" || name == "vocab.json" || name == "merges.txt" ||
        name == "chat_template.jinja" || name.ends_with(".model")) {
      record(entry.path());
      continue;
    }
  }
  if (std::filesystem::exists(directory / "config.json"))
    record(directory / "config.json");
  return tokenizerAssets;
}

std::string tokenizerAssetIdentity(const std::map<std::string, std::string> &assets) {
  if (assets.empty()) return {};
  std::string joined;
  for (const auto &[path, digest] : assets)
    joined += path + ":" + digest + "\n";
  return ":tokenizer:" + weightDigest(joined);
}

} // namespace

namespace {
void requireFiniteFactor(std::span<const uint8_t> bytes, std::string_view dtype) {
  const size_t width = dtype == "F32" ? 4 : (dtype == "F16" || dtype == "BF16") ? 2 : 0;
  if (!width || bytes.size() % width) invalid("adapter factor has unsupported dtype or size");
  for (size_t offset = 0; offset < bytes.size(); offset += width) {
    if (width == 4) {
      uint32_t bits;
      std::memcpy(&bits, bytes.data() + offset, sizeof(bits));
      if ((bits & 0x7f800000u) == 0x7f800000u) invalid("adapter factor contains non-finite values");
    } else {
      uint16_t bits;
      std::memcpy(&bits, bytes.data() + offset, sizeof(bits));
      const uint16_t exponent = dtype == "F16" ? 0x7c00u : 0x7f80u;
      if ((bits & exponent) == exponent) invalid("adapter factor contains non-finite values");
    }
  }
}
} // namespace

void readAdapterFactor(const SourceTensor &tensor, bool transpose, std::span<uint8_t> destination) {
  if (destination.size() != adapterFactorBytes(tensor)) invalid("adapter factor destination size mismatch");
  if (tensor.dtype == "Q8_0") {
    if (transpose && tensor.shape.size() != 2)
      invalid("transposed Q8_0 adapter factor must be 2D");
    std::vector<uint8_t> saved(tensor.bytes);
    tensor.read(0, saved);
    float *out = reinterpret_cast<float *>(destination.data());
    const uint64_t rows = tensor.shape.size() == 1 ? 1 : tensor.shape[0];
    const uint64_t columns = tensor.shape.size() == 1 ? tensor.shape[0] : tensor.shape[1];
    for (size_t block = 0; block < saved.size() / 34; ++block) {
      uint16_t bits;
      std::memcpy(&bits, saved.data() + block * 34, sizeof(bits));
      const float scale = static_cast<float>(std::bit_cast<__fp16>(bits));
      if (!std::isfinite(scale)) invalid("Q8_0 adapter factor has non-finite scale");
      for (size_t value = 0; value < 32; ++value) {
        const uint64_t source = block * 32 + value;
        const uint64_t target = transpose ? (source % columns) * rows + source / columns : source;
        out[target] = scale * static_cast<int8_t>(saved[block * 34 + 2 + value]);
      }
    }
    return;
  }
  if (!transpose) {
    tensor.read(0, destination);
    requireFiniteFactor(destination, tensor.dtype);
    return;
  }
  if (tensor.shape.size() != 2) invalid("transposed adapter factor must be 2D");
  const uint32_t element = tensor.dtype == "F32" ? 4 :
                           (tensor.dtype == "F16" || tensor.dtype == "BF16") ? 2 : 0;
  if (!element) invalid("transposed adapter factor has unsupported dtype");
  const uint64_t rows = tensor.shape[0], columns = tensor.shape[1];
  std::vector<uint8_t> saved(tensor.bytes);
  tensor.read(0, saved);
  requireFiniteFactor(saved, tensor.dtype);
  for (uint64_t row = 0; row < rows; ++row)
    for (uint64_t column = 0; column < columns; ++column)
      std::memcpy(destination.data() + (column * rows + row) * element,
                  saved.data() + (row * columns + column) * element, element);
}

void readFlatPeftExpertB(const SourceTensor &tensor, uint32_t output, uint32_t rank,
                         uint32_t experts, std::span<uint8_t> destination) {
  const uint64_t element = tensor.dtype == "F32" ? 4 :
                           (tensor.dtype == "F16" || tensor.dtype == "BF16") ? 2 : 0;
  const uint64_t columns = uint64_t{rank} * experts;
  if (!element || !output || !rank || !experts ||
      tensor.shape != std::vector<uint64_t>{output, columns} ||
      columns > std::numeric_limits<uint64_t>::max() / output / element ||
      tensor.bytes != columns * output * element || destination.size() != tensor.bytes)
    invalid("packed PEFT expert B shape or destination differs");

  // Bound host staging independently of the factor size. Reading contiguous
  // source chunks also avoids a small file read for each expert element.
  constexpr size_t chunkBytes = 64 * 1024;
  std::vector<uint8_t> chunk(std::min<uint64_t>(chunkBytes, tensor.bytes));
  for (uint64_t offset = 0; offset < tensor.bytes;) {
    const size_t count = static_cast<size_t>(std::min<uint64_t>(chunk.size(), tensor.bytes - offset));
    tensor.read(offset, {chunk.data(), count});
    requireFiniteFactor({chunk.data(), count}, tensor.dtype);
    for (size_t i = 0; i < count; i += element) {
      const uint64_t source = (offset + i) / element;
      const uint64_t expert = source % experts;
      const uint64_t outputRank = source / experts;
      const uint64_t target = expert * uint64_t{output} * rank + outputRank;
      std::memcpy(destination.data() + target * element, chunk.data() + i, element);
    }
    offset += count;
  }
}

uint64_t adapterFactorBytes(const SourceTensor &tensor) {
  if (tensor.dtype != "Q8_0") return tensor.bytes;
  if ((tensor.shape.size() != 1 && tensor.shape.size() != 2 && tensor.shape.size() != 3) ||
      std::any_of(tensor.shape.begin(), tensor.shape.end(), [](uint64_t d) { return d == 0; }) ||
      tensor.shape.back() % 32)
    invalid("Q8_0 adapter factor has invalid row shape");
  uint64_t elements = 1;
  for (const uint64_t dimension : tensor.shape) {
    if (dimension > std::numeric_limits<uint64_t>::max() / elements / 4)
      invalid("Q8_0 adapter factor size overflow");
    elements *= dimension;
  }
  if (tensor.bytes != elements / 32 * 34) invalid("Q8_0 adapter factor byte count mismatch");
  return elements * 4;
}

std::string_view adapterFactorType(const SourceTensor &tensor) {
  return tensor.dtype == "Q8_0" ? "F32" : std::string_view(tensor.dtype);
}

PeftAdapter::PeftAdapter(const std::filesystem::path &directory,
                         const QwenTargetDimensions &target,
                         std::string baseFingerprint,
                         std::optional<ops::VisionLayout> vision,
                         std::string modelLayoutFingerprint,
                         std::string_view baseConfigJSON,
                         std::optional<uint32_t> physicalLayerCount,
                         std::string_view installedAssemblyJSON)
    : directory_(directory),
      target_(target),
      vision_(std::move(vision)),
      baseFingerprint_(baseFingerprint),
      modelLayoutFingerprint_(std::move(modelLayoutFingerprint)),
      expertCount_(target.experts), sharedSlices_(target.sharedExpertSlices),
      scratchRows_(SPLASH_PREFILL_TOKEN_BUDGET), vocabularySize_(target.vocabularySize) {
  const uint32_t layerCount = physicalLayerCount.value_or(target.layers);
  if (!layerCount || layerCount > target.layers) invalid("invalid physical layer count");
  if (vision_ && vision_->outputHiddenSize != target.hiddenSize)
    invalid("vision merger output width does not match the language model");
  if (target.experts) {
    const auto shape = target.moeBlockShape();
    scratchRows_ = std::max(scratchRows_,
                            std::max(ops::moeMaximumTiles(SPLASH_PREFILL_TOKEN_BUDGET, shape, 8) * 8,
                                     ops::moeMaximumTiles(SPLASH_PREFILL_TOKEN_BUDGET, shape, 32) * 32));
    if (shape.sharedSlices != 2)
      scratchRows_ = std::max(scratchRows_,
                              ops::moeMaximumTiles(SPLASH_PREFILL_TOKEN_BUDGET, shape, 64) * 64);
  }
  if (baseFingerprint.empty()) invalid("base fingerprint is required");
  bindingPath_ = directory.extension() == ".gguf" ?
      std::filesystem::path(directory.string() + ".splash-base.json") :
      directory / "splash_base_binding.json";
  std::error_code bindingError;
  const auto bindingStatus = std::filesystem::symlink_status(bindingPath_, bindingError);
  if (bindingError && bindingError != std::errc::no_such_file_or_directory)
    invalid("cannot inspect splash_base_binding.json");
  const bool hasBinding = std::filesystem::exists(bindingStatus);
  if (hasBinding || directory.extension() == ".gguf")
    bindingDigest_ = bindingDigest(bindingPath_, baseFingerprint_, modelLayoutFingerprint_,
                                   &hasModelLayoutBinding_);
  if (directory.extension() == ".gguf") {
    sourceFormat_ = AdapterSourceFormat::Gguf;
    gguf_ = std::make_unique<OpenGguf>(std::vector<std::filesystem::path>{directory});
    const GgufFile &file = gguf_->file();
    const auto &metadata = file.metadata();
    for (const std::string &key : file.metadataKeys())
      if (key.starts_with("adapter.") && key != "adapter.type" &&
          key != "adapter.lora.alpha" && key != "adapter.lora_alpha" &&
          key != "adapter.alora.invocation_tokens")
        invalid("unknown GGUF adapter metadata: " + key);
      else if (key.starts_with("tokenizer."))
        invalid("GGUF adapter contains tokenizer metadata requiring vocabulary binding: " + key);
    if (metadata.stringValue("general.type") != "adapter" ||
        metadata.stringValue("adapter.type") != "lora") invalid("GGUF is not a LoRA adapter");
    const std::string architecture = metadata.architecture();
    const std::string expected = target.hyperConnected() ? "qwen4exp" :
        target.ffnKind == QwenFfnKind::SparseMoe ? "qwen35moe" : "qwen35";
    if (architecture != expected) invalid("GGUF adapter architecture does not match installed target");
    const auto dottedAlpha = metadata.floatValue("adapter.lora.alpha");
    const auto underscoredAlpha = metadata.floatValue("adapter.lora_alpha");
    if (dottedAlpha && underscoredAlpha && *dottedAlpha != *underscoredAlpha)
      invalid("conflicting GGUF LoRA alpha values");
    const auto alpha = dottedAlpha.value_or(underscoredAlpha.value_or(0));
    if (!std::isfinite(alpha) || alpha < 0) invalid("GGUF LoRA alpha is invalid");
    if (file.metadataKeys().contains("adapter.alora.invocation_tokens")) {
      const auto saved = file.numericArray("adapter.alora.invocation_tokens");
      if (!saved || saved->empty())
        invalid("GGUF aLoRA invocation tokens must be a nonempty numeric array");
      for (double number : *saved) {
        if (!std::isfinite(number) || number < 0 || number >= target.vocabularySize ||
            std::floor(number) != number)
          invalid("GGUF aLoRA invocation token exceeds the installed vocabulary");
        invocationTokens_.push_back(static_cast<uint32_t>(number));
      }
    }
    static const std::regex namePattern(R"(^blk\.([0-9]+)\.([a-z0-9_.]+)\.weight\.lora_([ab])$)");
    static const std::regex finalHyperPattern(R"(^(output_hc_(?:down|up))\.weight\.lora_([ab])$)");
    static const std::regex biasPattern(R"(^blk\.([0-9]+)\.([a-z0-9_.]+)\.bias$)");
    static const std::regex fullRouterPattern(R"(^blk\.([0-9]+)\.ffn_gate_inp\.weight$)");
    static const std::regex scalarGatePattern(R"(^blk\.([0-9]+)\.ffn_gate_inp_shexp\.weight$)");
    static const std::regex hyperInjectPattern(R"(^blk\.([0-9]+)\.(hc_attn|hc_ffn)_inject\.weight$)");
    static const std::regex fullIndexerPattern(
        R"(^blk\.([0-9]+)\.indexer\.(q_proj|k_proj)\.weight$)");
    static const std::regex fullDensePattern(R"(^blk\.([0-9]+)\.ffn_(gate|up|down)\.weight$)");
    static const std::regex fullExpertPattern(
        R"(^blk\.([0-9]+)\.(ffn_(?:gate|up|down)(?:_exps|_shexp)|ffn_gate_up_exps)\.weight$)");
    static const std::regex fullOutputPattern(R"(^blk\.([0-9]+)\.(attn_output|ssm_out)\.weight$)");
    static const std::regex fullAttentionInputPattern(R"(^blk\.([0-9]+)\.attn_(q|k|v)\.weight$)");
    static const std::regex fullGdnInputPattern(
        R"(^blk\.([0-9]+)\.(attn_qkv|attn_gate|ssm_beta|ssm_alpha)\.weight$)");
    static const std::regex fullFlashPattern(
        R"(^blk\.([0-9]+)\.(hc_attn_down|hc_attn_up|hc_ffn_down|hc_ffn_up|ple_key|ple_value)\.weight$)");
    static const std::regex fullFinalHyperPattern(R"(^(output_hc_(?:down|up))\.weight$)");
    static const std::regex finalHyperBiasPattern(R"(^(output_hc_(?:down|up))\.bias$)");
    std::map<PeftKey, HalfPair> halves;
    HalfPair embedding, head;
    ggufTensors_.reserve(file.tensors().size());
    for (const GgufTensor &tensor : file.tensors()) {
      std::smatch fullExpertMatch;
      if (std::regex_match(tensor.name, fullExpertMatch, fullExpertPattern)) {
        const unsigned long savedLayer = std::stoul(fullExpertMatch[1]);
        if (savedLayer >= layerCount || !target.isMoeLayer(static_cast<uint32_t>(savedLayer)))
          invalid("GGUF full expert targets a layer without MoE: " + tensor.name);
        const std::string saved = fullExpertMatch[2];
        const bool packed = saved.ends_with("_exps");
        const std::string module = packed ? ggufPackedModule(saved) : ggufModule(saved);
        const ProjectionShape shape = packed ?
            packedProjectionFor(module, static_cast<uint32_t>(savedLayer), target) :
            projectionFor(module, static_cast<uint32_t>(savedLayer), target);
        const uint32_t packedFormat = tensor.type == ggml::kF32 || tensor.type == ggml::kF16 ||
            tensor.type == ggml::kBF16 ? GGUF_FMT_COUNT :
            tensor.type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(tensor.type);
        if (tensor.dims.size() != (packed ? 3u : 2u) ||
            tensor.dims[0] != shape.input || tensor.dims[1] != shape.output ||
            (packed && tensor.dims[2] != target.experts) ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && packedFormat == GGUF_FMT_COUNT) ||
            packedFormat == GGUF_FMT_PQ20 ||
            (packedFormat != GGUF_FMT_COUNT &&
             !ops::QuantizedSegment::rowBytes(packedFormat, shape.input)))
          invalid("GGUF full expert shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
            packed ? std::vector<uint64_t>{target.experts, shape.output, shape.input} :
                     std::vector<uint64_t>{shape.output, shape.input},
            tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        if (packedFormat == GGUF_FMT_COUNT) static_cast<void>(adapterFactorBytes(*stored));
        const PeftKey key{static_cast<uint32_t>(savedLayer), shape.projection,
                          packed ? std::numeric_limits<uint32_t>::max() : 0};
        if (!expertOverrides_.emplace(key, stored).second)
          invalid("duplicate GGUF full expert: " + tensor.name);
        if (packedFormat != GGUF_FMT_COUNT) expertPackedFormats_.emplace(key, packedFormat);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch fullFlashMatch;
      const bool fullLayerFlash = std::regex_match(tensor.name, fullFlashMatch, fullFlashPattern);
      const bool fullFinalFlash = !fullLayerFlash &&
          std::regex_match(tensor.name, fullFlashMatch, fullFinalHyperPattern);
      if (fullLayerFlash || fullFinalFlash) {
        const unsigned long savedLayer = fullLayerFlash ? std::stoul(fullFlashMatch[1]) : target.layers;
        if (!target.hyperConnected() || (fullLayerFlash && savedLayer >= layerCount))
          invalid("GGUF full Flash projection targets an incompatible graph: " + tensor.name);
        const std::string module = fullLayerFlash ? fullFlashMatch[2].str() : fullFlashMatch[1].str();
        const ProjectionShape shape = fullFinalFlash ? finalHyperProjectionFor(module, target) :
            projectionFor(module, static_cast<uint32_t>(savedLayer), target);
        const uint32_t packedFormat = tensor.type == ggml::kF32 || tensor.type == ggml::kF16 ||
            tensor.type == ggml::kBF16 ? GGUF_FMT_COUNT :
            tensor.type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(tensor.type);
        if (tensor.rows() != shape.output || tensor.columns() != shape.input ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && packedFormat == GGUF_FMT_COUNT) ||
            packedFormat == GGUF_FMT_PQ20 ||
            (packedFormat != GGUF_FMT_COUNT && !ops::QuantizedSegment::rowBytes(
                 packedFormat, shape.input)))
          invalid("GGUF full Flash projection shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {shape.output, shape.input}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        const PeftKey key{static_cast<uint32_t>(savedLayer), shape.projection, 0};
        if (!flashOverrides_.emplace(key, stored).second)
          invalid("duplicate GGUF full Flash projection: " + tensor.name);
        if (packedFormat != GGUF_FMT_COUNT) flashPackedFormats_.emplace(key, packedFormat);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch fullGdnInputMatch;
      if (std::regex_match(tensor.name, fullGdnInputMatch, fullGdnInputPattern)) {
        const unsigned long savedLayer = std::stoul(fullGdnInputMatch[1]);
        if (savedLayer >= layerCount || target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)))
          invalid("GGUF full GDN input targets a layer without GDN: " + tensor.name);
        const std::string module = ggufModule(fullGdnInputMatch[2].str());
        const ProjectionShape shape = projectionFor(module, static_cast<uint32_t>(savedLayer), target);
        const uint32_t packedFormat = tensor.type == ggml::kF32 || tensor.type == ggml::kF16 ||
            tensor.type == ggml::kBF16 ? GGUF_FMT_COUNT :
            tensor.type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(tensor.type);
        if (tensor.rows() != shape.output || tensor.columns() != shape.input ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && packedFormat == GGUF_FMT_COUNT) ||
            packedFormat == GGUF_FMT_PQ20 ||
            (packedFormat != GGUF_FMT_COUNT && !ops::QuantizedSegment::rowBytes(
                 packedFormat, shape.input)))
          invalid("GGUF full GDN input shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {shape.output, shape.input}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        const PeftKey key{static_cast<uint32_t>(savedLayer), shape.projection, 0};
        if (!gdnInputOverrides_.emplace(key, stored).second)
          invalid("duplicate GGUF full GDN input: " + tensor.name);
        if (packedFormat != GGUF_FMT_COUNT) gdnInputPackedFormats_.emplace(key, packedFormat);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch fullAttentionInputMatch;
      if (std::regex_match(tensor.name, fullAttentionInputMatch, fullAttentionInputPattern)) {
        const unsigned long savedLayer = std::stoul(fullAttentionInputMatch[1]);
        if (savedLayer >= layerCount || !target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)))
          invalid("GGUF full attention input targets a layer without attention: " + tensor.name);
        const std::string module = "self_attn." + fullAttentionInputMatch[2].str() + "_proj";
        const ProjectionShape shape = projectionFor(module, static_cast<uint32_t>(savedLayer), target);
        const uint32_t packedFormat = tensor.type == ggml::kF32 || tensor.type == ggml::kF16 ||
            tensor.type == ggml::kBF16 ? GGUF_FMT_COUNT :
            tensor.type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(tensor.type);
        if (tensor.rows() != shape.output || tensor.columns() != shape.input ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && packedFormat == GGUF_FMT_COUNT) ||
            packedFormat == GGUF_FMT_PQ20 ||
            (packedFormat != GGUF_FMT_COUNT && !ops::QuantizedSegment::rowBytes(
                 packedFormat, shape.input)))
          invalid("GGUF full attention input shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {shape.output, shape.input}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        const PeftKey key{static_cast<uint32_t>(savedLayer), shape.projection, 0};
        if (!attentionInputOverrides_.emplace(key, stored).second)
          invalid("duplicate GGUF full attention input: " + tensor.name);
        if (packedFormat != GGUF_FMT_COUNT)
          attentionInputPackedFormats_.emplace(key, packedFormat);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch fullOutputMatch;
      if (std::regex_match(tensor.name, fullOutputMatch, fullOutputPattern)) {
        const unsigned long savedLayer = std::stoul(fullOutputMatch[1]);
        const bool attention = fullOutputMatch[2] == "attn_output";
        if (savedLayer >= layerCount ||
            target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)) != attention)
          invalid("GGUF full mixer output targets a layer without its operation: " + tensor.name);
        const ProjectionShape shape = projectionFor(attention ? "self_attn.o_proj" : "linear_attn.out_proj",
                                                    static_cast<uint32_t>(savedLayer), target);
        const uint32_t packedFormat = tensor.type == ggml::kF32 || tensor.type == ggml::kF16 ||
            tensor.type == ggml::kBF16 ? GGUF_FMT_COUNT :
            tensor.type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(tensor.type);
        if (tensor.rows() != shape.output || tensor.columns() != shape.input ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && packedFormat == GGUF_FMT_COUNT) ||
            packedFormat == GGUF_FMT_PQ20 ||
            (packedFormat != GGUF_FMT_COUNT && !ops::QuantizedSegment::rowBytes(
                 packedFormat, shape.input)))
          invalid("GGUF full mixer output shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {shape.output, shape.input}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        const PeftKey key{static_cast<uint32_t>(savedLayer), shape.projection, 0};
        if (!outputOverrides_.emplace(key, stored).second)
          invalid("duplicate GGUF full mixer output: " + tensor.name);
        if (packedFormat != GGUF_FMT_COUNT) outputPackedFormats_.emplace(key, packedFormat);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch fullDenseMatch;
      if (std::regex_match(tensor.name, fullDenseMatch, fullDensePattern)) {
        const unsigned long savedLayer = std::stoul(fullDenseMatch[1]);
        if (savedLayer >= layerCount || target.isMoeLayer(static_cast<uint32_t>(savedLayer)))
          invalid("GGUF full dense FFN targets a layer without a dense FFN: " + tensor.name);
        const std::string module = "mlp." + fullDenseMatch[2].str() + "_proj";
        const ProjectionShape shape = projectionFor(module, static_cast<uint32_t>(savedLayer), target);
        const uint32_t packedFormat = tensor.type == ggml::kF32 || tensor.type == ggml::kF16 ||
            tensor.type == ggml::kBF16 ? GGUF_FMT_COUNT :
            tensor.type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(tensor.type);
        if (tensor.rows() != shape.output || tensor.columns() != shape.input ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && packedFormat == GGUF_FMT_COUNT) ||
            packedFormat == GGUF_FMT_PQ20 ||
            (packedFormat != GGUF_FMT_COUNT && !ops::QuantizedSegment::rowBytes(
                 packedFormat, shape.input)))
          invalid("GGUF full dense FFN shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {shape.output, shape.input}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        const PeftKey key{static_cast<uint32_t>(savedLayer), shape.projection, 0};
        if (!denseOverrides_.emplace(key, stored).second)
          invalid("duplicate GGUF full dense FFN: " + tensor.name);
        if (packedFormat != GGUF_FMT_COUNT) densePackedFormats_.emplace(key, packedFormat);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch fullIndexerMatch;
      if (std::regex_match(tensor.name, fullIndexerMatch, fullIndexerPattern)) {
        const unsigned long savedLayer = std::stoul(fullIndexerMatch[1]);
        if (architecture != "qwen4exp" || savedLayer >= layerCount ||
            !target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)) || !target.hasIndexer())
          invalid("GGUF full indexer targets a layer without QSA: " + tensor.name);
        const bool query = fullIndexerMatch[2] == "q_proj";
        const uint32_t output = (query ? target.indexerHeads : 1) * target.indexerHeadDimension;
        if (tensor.rows() != output || tensor.columns() != target.hiddenSize ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
          invalid("GGUF full indexer shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {output, target.hiddenSize}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        const PeftKey key{static_cast<uint32_t>(savedLayer),
                          query ? PeftProjection::QsaQuery : PeftProjection::QsaKey, 0};
        if (!indexerOverrides_.emplace(key, stored).second)
          invalid("duplicate GGUF full indexer: " + tensor.name);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch hyperInjectMatch;
      if (std::regex_match(tensor.name, hyperInjectMatch, hyperInjectPattern)) {
        const unsigned long savedLayer = std::stoul(hyperInjectMatch[1]);
        if (architecture != "qwen4exp" || savedLayer >= layerCount ||
            !target.hyperConnections)
          invalid("GGUF hyper injection targets a layer without hyper connections: " + tensor.name);
        if (tensor.rows() != target.hyperConnections ||
            tensor.columns() != target.streamWidth() ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
          invalid("GGUF hyper injection shape or dtype differs from installed target: " + tensor.name);
        const AdapterVector kind = hyperInjectMatch[2] == "hc_attn" ?
            AdapterVector::HyperAttentionInject : AdapterVector::HyperFfnInject;
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {uint64_t{target.hyperConnections} * target.streamWidth()},
                                tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        if (!vectorOverrides_.emplace(AdapterVectorKey{static_cast<uint32_t>(savedLayer), kind}, stored).second)
          invalid("duplicate GGUF hyper injection: " + tensor.name);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch scalarGateMatch;
      if (std::regex_match(tensor.name, scalarGateMatch, scalarGatePattern)) {
        const unsigned long savedLayer = std::stoul(scalarGateMatch[1]);
        if (savedLayer >= layerCount || !target.isMoeLayer(static_cast<uint32_t>(savedLayer)) ||
            !target.sharedExpertGate)
          invalid("GGUF shared scalar gate targets a layer without its operation: " + tensor.name);
        if (tensor.rows() != 1 || tensor.columns() != target.hiddenSize ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
          invalid("GGUF shared scalar gate shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {target.hiddenSize}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        if (!vectorOverrides_.emplace(AdapterVectorKey{static_cast<uint32_t>(savedLayer),
                                                       AdapterVector::SharedScalarGate}, stored).second)
          invalid("duplicate GGUF shared scalar gate: " + tensor.name);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch fullRouterMatch;
      if (std::regex_match(tensor.name, fullRouterMatch, fullRouterPattern)) {
        const unsigned long savedLayer = std::stoul(fullRouterMatch[1]);
        if (savedLayer >= layerCount || !target.isMoeLayer(static_cast<uint32_t>(savedLayer)))
          invalid("GGUF full router targets a layer without a router: " + tensor.name);
        if (tensor.rows() != target.experts || tensor.columns() != target.hiddenSize ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
          invalid("GGUF full router shape or dtype differs from installed target: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {target.experts, target.hiddenSize}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        if (!routerOverrides_.emplace(static_cast<uint32_t>(savedLayer), stored).second)
          invalid("duplicate GGUF full router: " + tensor.name);
        weightBytes_ += tensor.bytes;
        continue;
      }
      static const std::regex vectorPattern(
          R"(^blk\.([0-9]+)\.(ple_conv1d\.weight|ssm_conv1d\.weight|ssm_a|ssm_dt\.bias)$)");
      std::smatch vectorMatch;
      if (std::regex_match(tensor.name, vectorMatch, vectorPattern)) {
        const unsigned long layer = std::stoul(vectorMatch[1]);
        if (layer >= layerCount) invalid("GGUF vector layer is out of range: " + tensor.name);
        const std::string saved = vectorMatch[2];
        const AdapterVector kind = saved == "ple_conv1d.weight" ? AdapterVector::PleConvolution :
            saved == "ssm_conv1d.weight" ? AdapterVector::GdnConvolution :
            saved == "ssm_a" ? AdapterVector::GdnDecay : AdapterVector::GdnTimeBias;
        if (kind == AdapterVector::PleConvolution ?
            (architecture != "qwen4exp" || layer != target.pleLayer) : target.isFullAttentionLayer(layer))
          invalid("GGUF vector targets a layer without its operation: " + tensor.name);
        const uint64_t width = kind == AdapterVector::PleConvolution ?
            uint64_t{target.streamWidth()} * target.pleConvolutionTaps :
            kind == AdapterVector::GdnConvolution ?
            uint64_t{target.convolutionDimension} * SPLASH_GDN_CONVOLUTION_TAPS : target.gdnValueHeads;
        if (tensor.elements() != width ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
          invalid("GGUF vector shape or dtype mismatch: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {width}, tensor.offset, tensor.bytes});
        static_cast<void>(adapterFactorBytes(ggufTensors_.back()));
        if (!vectorOverrides_.emplace(AdapterVectorKey{static_cast<uint32_t>(layer), kind},
                                      &ggufTensors_.back()).second)
          invalid("duplicate GGUF vector: " + tensor.name);
        weightBytes_ += tensor.bytes;
        continue;
      }
      // GGUF adapters may replace an RMS scale directly alongside LoRA
      // factors. Keep these as per-request weights; the installed base is
      // shared by other requests and must never be modified.
      std::optional<AdapterNormKey> normKey;
      if (tensor.name == "output_norm.weight")
        normKey = AdapterNormKey{target.layers, AdapterNorm::Final};
      else if (tensor.name == "output_hc_norm.weight")
        normKey = AdapterNormKey{target.layers, AdapterNorm::HyperFinal};
      else {
        static const std::regex normPattern(
            R"(^blk\.([0-9]+)\.(attn_norm|post_attention_norm|attn_q_norm|attn_k_norm|ssm_norm|hc_attn_norm|hc_ffn_norm|indexer\.q_norm|indexer\.k_norm|ple_norm_key|ple_norm_query|ple_norm_conv)\.weight$)");
        std::smatch normMatch;
        if (std::regex_match(tensor.name, normMatch, normPattern)) {
          const unsigned long layer = std::stoul(normMatch[1]);
          if (layer >= layerCount) invalid("GGUF norm layer is out of range: " + tensor.name);
          const std::string saved = normMatch[2];
          const AdapterNorm kind = saved == "attn_norm" ? AdapterNorm::MixerInput :
              saved == "post_attention_norm" ? AdapterNorm::PostAttention :
              saved == "attn_q_norm" ? AdapterNorm::AttentionQuery :
              saved == "attn_k_norm" ? AdapterNorm::AttentionKey :
              saved == "ssm_norm" ? AdapterNorm::GdnOutput :
              saved == "hc_attn_norm" ? AdapterNorm::HyperAttention :
              saved == "hc_ffn_norm" ? AdapterNorm::HyperFfn :
              saved == "indexer.q_norm" ? AdapterNorm::IndexerQuery :
              saved == "indexer.k_norm" ? AdapterNorm::IndexerKey :
              saved == "ple_norm_key" ? AdapterNorm::PleKey :
              saved == "ple_norm_query" ? AdapterNorm::PleQuery : AdapterNorm::PleConvolution;
          if (kind == AdapterNorm::GdnOutput && target.isFullAttentionLayer(layer))
            invalid("GGUF GDN norm targets an attention layer: " + tensor.name);
          if ((kind == AdapterNorm::AttentionQuery || kind == AdapterNorm::AttentionKey) &&
              !target.isFullAttentionLayer(layer))
            invalid("GGUF attention norm targets a GDN layer: " + tensor.name);
          if ((kind == AdapterNorm::PleKey || kind == AdapterNorm::PleQuery ||
               kind == AdapterNorm::PleConvolution) && layer != target.pleLayer)
            invalid("GGUF PLE norm targets a layer without PLE: " + tensor.name);
          if ((kind == AdapterNorm::IndexerQuery || kind == AdapterNorm::IndexerKey) &&
              !target.isFullAttentionLayer(layer))
            invalid("GGUF indexer norm targets a layer without QSA: " + tensor.name);
          normKey = AdapterNormKey{static_cast<uint32_t>(layer), kind};
        }
      }
      if (normKey) {
        const bool flashOnly = normKey->kind == AdapterNorm::HyperAttention ||
            normKey->kind == AdapterNorm::HyperFfn || normKey->kind == AdapterNorm::HyperFinal ||
            normKey->kind == AdapterNorm::IndexerQuery || normKey->kind == AdapterNorm::IndexerKey ||
            normKey->kind == AdapterNorm::PleKey || normKey->kind == AdapterNorm::PleQuery ||
            normKey->kind == AdapterNorm::PleConvolution;
        const bool hybridOnly = normKey->kind == AdapterNorm::MixerInput ||
            normKey->kind == AdapterNorm::PostAttention || normKey->kind == AdapterNorm::Final;
        if ((architecture == "qwen4exp" && hybridOnly) || (architecture != "qwen4exp" && flashOnly))
          invalid("GGUF standalone norm is not mapped for this target: " + tensor.name);
        const uint32_t width = normKey->kind == AdapterNorm::AttentionQuery ||
                               normKey->kind == AdapterNorm::AttentionKey ? target.attentionHeadDimension :
                               normKey->kind == AdapterNorm::IndexerQuery ||
                               normKey->kind == AdapterNorm::IndexerKey ? target.indexerHeadDimension :
                               normKey->kind == AdapterNorm::GdnOutput ? target.gdnHeadDimension :
                               flashOnly ? target.streamWidth() : target.hiddenSize;
        if (tensor.elements() != width ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 && tensor.type != ggml::kBF16 &&
             tensor.type != ggml::kQ8_0))
          invalid("GGUF RMS norm shape or dtype mismatch: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {width}, tensor.offset, tensor.bytes});
        static_cast<void>(adapterFactorBytes(ggufTensors_.back()));
        if (!normOverrides_.emplace(*normKey, &ggufTensors_.back()).second)
          invalid("duplicate GGUF RMS norm: " + tensor.name);
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch biasMatch;
      const bool outputBias = tensor.name == "output.bias";
      const bool finalHyperBias = std::regex_match(tensor.name, biasMatch, finalHyperBiasPattern);
      const bool layerBias = !finalHyperBias && std::regex_match(tensor.name, biasMatch, biasPattern);
      if (outputBias || finalHyperBias || layerBias) {
        const unsigned long savedLayer = layerBias ? std::stoul(biasMatch[1]) : target.layers;
        if (layerBias && savedLayer >= layerCount)
          invalid("GGUF bias layer is out of range: " + tensor.name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string saved = outputBias ? "output" :
            std::string(biasMatch[finalHyperBias ? 1 : 2]);
        const bool packed = !outputBias && !finalHyperBias && saved.ends_with("_exps");
        const std::string module = outputBias ? "lm_head" :
            finalHyperBias ? saved : packed ? ggufPackedModule(saved) : ggufModule(saved);
        if (module.empty()) invalid("unmapped GGUF projection bias: " + tensor.name);
        const ProjectionShape shape = outputBias ?
            ProjectionShape{PeftProjection::OutputHead, target.hiddenSize, target.vocabularySize} :
            finalHyperBias ? finalHyperProjectionFor(module, target) :
            packed ? packedProjectionFor(module, layer, target) : projectionFor(module, layer, target);
        if (tensor.dims.size() != (packed ? 2u : 1u) ||
            tensor.dims[0] != shape.output ||
            (packed && tensor.dims[1] != target.experts) ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
          invalid("GGUF projection bias shape or dtype mismatch: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                packed ? std::vector<uint64_t>{target.experts, shape.output} :
                                         std::vector<uint64_t>{shape.output},
                                tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        HalfPair &half = outputBias ? head : halves[{layer, shape.projection, shape.expert}];
        if (half.baseBias || (!half.module.empty() && half.module != module))
          invalid("duplicate GGUF logical projection bias: " + tensor.name);
        half.module = module;
        half.layer = layer;
        half.baseBias = stored;
        weightBytes_ += tensor.bytes;
        continue;
      }
      if (tensor.name == "token_embd.weight" || tensor.name == "output.weight") {
        const uint32_t packedFormat = tensor.type == ggml::kF32 || tensor.type == ggml::kF16 ||
            tensor.type == ggml::kBF16 ? GGUF_FMT_COUNT :
            tensor.type == ggml::kNVFP4 ? GGUF_FMT_NVFP4 : gguf_format_of(tensor.type);
        if (tensor.rows() != target.vocabularySize || tensor.columns() != target.hiddenSize ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && packedFormat == GGUF_FMT_COUNT) ||
            packedFormat == GGUF_FMT_PQ20 ||
            (packedFormat != GGUF_FMT_COUNT && !ops::QuantizedSegment::rowBytes(
                 packedFormat, target.hiddenSize)))
          invalid("GGUF full vocabulary weight shape or dtype differs from installed target: " + tensor.name);
        if (tensor.name == "output.weight" && packedFormat != GGUF_FMT_COUNT &&
            target.vocabularySize % 8)
          invalid("GGUF packed output head needs a vocabulary divisible by eight: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                {target.vocabularySize, target.hiddenSize}, tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        if (tensor.name == "token_embd.weight") {
          if (embeddingOverride_) invalid("duplicate GGUF full embedding weight");
          embeddingOverride_ = stored;
          embeddingPackedFormat_ = packedFormat;
        } else {
          if (headOverride_) invalid("duplicate GGUF full output-head weight");
          headOverride_ = stored;
          headPackedFormat_ = packedFormat;
        }
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch finalMatch;
      if (std::regex_match(tensor.name, finalMatch, finalHyperPattern)) {
        const std::string module = finalMatch[1];
        const bool a = finalMatch[2] == "a";
        const ProjectionShape shape = finalHyperProjectionFor(module, target);
        if (tensor.dims.size() != 2 ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 && tensor.type != ggml::kBF16 &&
             tensor.type != ggml::kQ8_0))
          invalid("GGUF final hyper-connection factor layout mismatch: " + tensor.name);
        const uint64_t rank = tensor.dims[a ? 1 : 0];
        if (!rank || rank > 4096 || tensor.dims[a ? 0 : 1] != (a ? shape.input : shape.output))
          invalid("GGUF final hyper-connection factor shape mismatch: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                a ? std::vector<uint64_t>{rank, shape.input} :
                                    std::vector<uint64_t>{shape.output, rank},
                                tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        static_cast<void>(adapterFactorBytes(*stored));
        HalfPair &half = halves[{target.layers, shape.projection, 0}];
        if (a ? half.a != nullptr : half.b != nullptr)
          invalid("duplicate GGUF final hyper-connection factor: " + tensor.name);
        half.module = module;
        half.layer = target.layers;
        (a ? half.a : half.b) = stored;
        weightBytes_ += tensor.bytes;
        continue;
      }
      if (tensor.name == "token_embd.weight.lora_a" || tensor.name == "token_embd.weight.lora_b") {
        const bool a = tensor.name.ends_with("lora_a");
        if (tensor.dims.size() != 2 ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
          invalid("GGUF embedding LoRA needs 2D supported factors: " + tensor.name);
        const uint64_t rank = a ? tensor.dims[1] : tensor.dims[0];
        if (!rank || rank > 4096 || tensor.dims[a ? 0 : 1] !=
            (a ? target.vocabularySize : target.hiddenSize))
          invalid("GGUF embedding LoRA factor shape mismatch: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                a ? std::vector<uint64_t>{rank, target.vocabularySize} :
                                    std::vector<uint64_t>{target.hiddenSize, rank},
                                tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        if (a ? embedding.a != nullptr : embedding.b != nullptr)
          invalid("duplicate GGUF embedding factor: " + tensor.name);
        (a ? embedding.a : embedding.b) = stored;
        weightBytes_ += tensor.bytes;
        continue;
      }
      if (tensor.name == "output.weight.lora_a" || tensor.name == "output.weight.lora_b") {
        const bool a = tensor.name.ends_with("lora_a");
        if (tensor.dims.size() != 2 ||
            (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
             tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
          invalid("GGUF output-head LoRA needs 2D supported factors: " + tensor.name);
        const uint64_t rank = tensor.dims[a ? 1 : 0];
        if (!rank || rank > 4096 || tensor.dims[a ? 0 : 1] !=
            (a ? target.hiddenSize : target.vocabularySize))
          invalid("GGUF output-head LoRA factor shape mismatch: " + tensor.name);
        ggufTensors_.push_back({&file.source(tensor.file), ggmlTypeName(tensor.type),
                                a ? std::vector<uint64_t>{rank, target.hiddenSize} :
                                    std::vector<uint64_t>{target.vocabularySize, rank},
                                tensor.offset, tensor.bytes});
        const SourceTensor *stored = &ggufTensors_.back();
        if (a ? head.a != nullptr : head.b != nullptr)
          invalid("duplicate GGUF output-head factor: " + tensor.name);
        (a ? head.a : head.b) = stored;
        weightBytes_ += tensor.bytes;
        continue;
      }
      std::smatch match;
      if (!std::regex_match(tensor.name, match, namePattern)) {
        if (tensor.name.starts_with("token_embd.") || tensor.name.starts_with("output."))
          invalid("GGUF vocabulary embedding or output-head LoRA needs a vocabulary operation: " + tensor.name);
        invalid("unmapped GGUF tensor: " + tensor.name);
      }
      const unsigned long layerValue = std::stoul(match[1]);
      if (layerValue >= layerCount) invalid("GGUF layer index is out of range: " + tensor.name);
      const std::string saved = match[2];
      const bool packed = saved.ends_with("_exps");
      const std::string module = packed ? ggufPackedModule(saved) : ggufModule(saved);
      if (module.empty()) {
        if (saved.find("_exps") != std::string::npos)
          invalid("unknown GGUF packed routed-expert projection: " + tensor.name);
        if (saved.find("norm") != std::string::npos)
          invalid("GGUF normalization LoRA needs a normalization operation: " + tensor.name);
        if (saved.starts_with("ffn_gate_inp"))
          invalid("GGUF router LoRA needs a router operation: " + tensor.name);
        invalid("unmapped GGUF projection: " + tensor.name);
      }
      const ProjectionShape shape = packed ?
          packedProjectionFor(module, static_cast<uint32_t>(layerValue), target) :
          projectionFor(module, static_cast<uint32_t>(layerValue), target);
      if (tensor.dims.size() != (packed ? 3u : 2u) ||
          (tensor.type != ggml::kF32 && tensor.type != ggml::kF16 &&
           tensor.type != ggml::kBF16 && tensor.type != ggml::kQ8_0))
        invalid("GGUF factor needs a supported float layout: " + tensor.name);
      const bool a = match[3] == "a";
      const uint64_t rank = a ? tensor.dims[1] : tensor.dims[0];
      if (!rank || rank > 4096 || tensor.dims[a ? 0 : 1] != (a ? shape.input : shape.output) ||
          (packed && tensor.dims[2] != target.experts))
        invalid("GGUF factor shape mismatch: " + tensor.name);
      const PeftKey key{static_cast<uint32_t>(layerValue), shape.projection, shape.expert};
      HalfPair &half = halves[key];
      if (!half.module.empty() && half.module != module) invalid("duplicate GGUF logical projection: " + tensor.name);
      half.module = module;
      half.layer = key.layer;
      SourceTensor source{&file.source(tensor.file), ggmlTypeName(tensor.type),
                          packed ? (a ? std::vector<uint64_t>{target.experts, rank, shape.input} :
                                         std::vector<uint64_t>{target.experts, shape.output, rank}) :
                                   (a ? std::vector<uint64_t>{rank, shape.input} :
                                        std::vector<uint64_t>{shape.output, rank}),
                          tensor.offset, tensor.bytes};
      ggufTensors_.push_back(std::move(source));
      const SourceTensor *stored = &ggufTensors_.back();
      static_cast<void>(adapterFactorBytes(*stored));
      if (a ? half.a != nullptr : half.b != nullptr) invalid("duplicate GGUF factor: " + tensor.name);
      (a ? half.a : half.b) = stored;
      weightBytes_ += tensor.bytes;
    }
    if (halves.empty() && !embedding.a && !embedding.b && !embeddingOverride_ &&
        routerOverrides_.empty() && indexerOverrides_.empty() && denseOverrides_.empty() &&
        expertOverrides_.empty() &&
        outputOverrides_.empty() && attentionInputOverrides_.empty() && gdnInputOverrides_.empty() &&
        flashOverrides_.empty() &&
        !head.a && !head.b && !head.baseBias && !headOverride_ &&
        normOverrides_.empty() && vectorOverrides_.empty())
      invalid("GGUF adapter has no mapped tensors");
    if (embeddingOverride_ && (embedding.a || embedding.b))
      invalid("GGUF full embedding weight conflicts with embedding LoRA factors");
    if (headOverride_ && (head.a || head.b))
      invalid("GGUF full output-head weight conflicts with output-head LoRA factors");
    for (const auto &[key, tensor] : expertOverrides_) {
      (void)tensor;
      if (key.projection != PeftProjection::ExpertGateUp) continue;
      if (expertOverrides_.contains({key.layer, PeftProjection::ExpertGate, key.expert}) ||
          expertOverrides_.contains({key.layer, PeftProjection::ExpertUp, key.expert}))
        invalid("GGUF fused gate/up full expert conflicts with separate full expert weights");
    }
    for (const auto &[key, half] : halves)
      if (key.projection == PeftProjection::Router && routerOverrides_.contains(key.layer) &&
          (half.a || half.b))
        invalid("GGUF full router conflicts with LoRA factors on the same projection");
    for (const auto &[key, half] : halves)
      if (indexerOverrides_.contains(key) && (half.a || half.b))
        invalid("GGUF full indexer conflicts with LoRA factors on the same projection");
    for (const auto &[key, half] : halves)
      if (denseOverrides_.contains(key) && (half.a || half.b || half.baseBias))
        invalid("GGUF full dense FFN conflicts with LoRA factors or bias on the same projection");
    for (const auto &[key, half] : halves)
      if ((expertOverrides_.contains(key) ||
           expertOverrides_.contains({key.layer, key.projection, std::numeric_limits<uint32_t>::max()}) ||
           ((key.projection == PeftProjection::ExpertGate ||
             key.projection == PeftProjection::ExpertUp) &&
            expertOverrides_.contains({key.layer, PeftProjection::ExpertGateUp,
                                       std::numeric_limits<uint32_t>::max()})) ||
           (key.projection == PeftProjection::ExpertGateUp &&
            (expertOverrides_.contains({key.layer, PeftProjection::ExpertGate,
                                        std::numeric_limits<uint32_t>::max()}) ||
             expertOverrides_.contains({key.layer, PeftProjection::ExpertUp,
                                        std::numeric_limits<uint32_t>::max()})))) &&
          (half.a || half.b || half.baseBias))
        invalid("GGUF full expert conflicts with LoRA factors or bias on the same projection");
    for (const auto &[key, half] : halves)
      if (outputOverrides_.contains(key) && (half.a || half.b || half.baseBias))
        invalid("GGUF full mixer output conflicts with LoRA factors or bias on the same projection");
    for (const auto &[key, half] : halves)
      if (attentionInputOverrides_.contains(key) && (half.a || half.b || half.baseBias))
        invalid("GGUF full attention input conflicts with LoRA factors or bias on the same projection");
    for (const auto &[key, half] : halves) {
      if (gdnInputOverrides_.contains(key) && (half.a || half.b || half.baseBias))
        invalid("GGUF full GDN input conflicts with LoRA factors or bias on the same projection");
      if (flashOverrides_.contains(key) && (half.a || half.b || half.baseBias))
        invalid("GGUF full Flash projection conflicts with LoRA factors or bias on the same projection");
    }
    const bool hasFactors = embedding.a || embedding.b || head.a || head.b ||
        std::any_of(halves.begin(), halves.end(), [](const auto &entry) {
          return entry.second.a || entry.second.b;
        });
    if (hasFactors && alpha <= 0)
      invalid("GGUF LoRA alpha is missing or invalid");
    if (!invocationTokens_.empty() && (!normOverrides_.empty() || !vectorOverrides_.empty() ||
                                      !routerOverrides_.empty() || !indexerOverrides_.empty() ||
                                      !denseOverrides_.empty() || !expertOverrides_.empty() ||
                                      !outputOverrides_.empty() ||
                                      !attentionInputOverrides_.empty() || !gdnInputOverrides_.empty() ||
                                      !flashOverrides_.empty()))
      invalid("GGUF aLoRA base-prefix reuse cannot gate standalone tensor overrides");
    if (!invocationTokens_.empty() && (embedding.a || embedding.b || embeddingOverride_ ||
        head.a || head.b || head.baseBias || headOverride_ ||
        std::any_of(halves.begin(), halves.end(), [](const auto &entry) { return entry.second.baseBias; })))
      invalid("GGUF aLoRA base-prefix reuse needs only gated linear LoRA factors");
    for (const auto &[key, half] : halves) {
      if (!half.a && !half.b && half.baseBias) {
        const bool packed = half.baseBias->shape.size() == 2;
        const auto shape = half.layer == target.layers ? finalHyperProjectionFor(half.module, target) :
                           packed ? packedProjectionFor(half.module, half.layer, target) :
                                    projectionFor(half.module, half.layer, target);
        PeftPair pair{key, nullptr, nullptr, 0, shape.input, shape.output, 0, half.module};
        pair.baseBias = half.baseBias;
        if (packed) {
          pair.packedLayout = PackedExpertLayout::ExpertMajor;
          pair.packedExperts = target.experts;
        }
        pairs_.push_back(std::move(pair));
        continue;
      }
      if (!half.a || !half.b || half.a->shape.size() != half.b->shape.size() ||
          (half.a->shape.size() == 2 && half.a->shape[0] != half.b->shape[1]) ||
          (half.a->shape.size() == 3 && half.a->shape[1] != half.b->shape[2]))
        invalid("incomplete GGUF LoRA pair: " + half.module);
      const bool packed = half.a->shape.size() == 3;
      if (packed && !invocationTokens_.empty())
        invalid("GGUF aLoRA does not support packed routed-expert factors");
      const auto projectionShape = half.layer == target.layers ? finalHyperProjectionFor(half.module, target) :
                                   packed ? packedProjectionFor(half.module, half.layer, target) :
                                            projectionFor(half.module, half.layer, target);
      const uint32_t rank = static_cast<uint32_t>(half.a->shape[packed ? 1 : 0]);
      pairs_.push_back({key, half.a, half.b, rank, projectionShape.input, projectionShape.output,
                        static_cast<float>(alpha / rank), "model.language_model.layers." +
                        std::to_string(half.layer) + "." + half.module, false, false,
                        packed ? PackedExpertLayout::ExpertMajor : PackedExpertLayout::None,
                        packed ? target.experts : 0});
      pairs_.back().baseBias = half.baseBias;
    }
    if (embedding.a || embedding.b) {
      if (!embedding.a || !embedding.b || embedding.a->shape[0] != embedding.b->shape[1])
        invalid("incomplete GGUF embedding LoRA pair");
      const uint32_t rank = static_cast<uint32_t>(embedding.a->shape[0]);
      pairs_.push_back({{target.layers, PeftProjection::TokenEmbedding, 0},
                        embedding.a, embedding.b, rank, target.vocabularySize, target.hiddenSize,
                        static_cast<float>(alpha / rank), "model.language_model.embed_tokens",
                        true, true});
    }
    if (head.a || head.b || head.baseBias) {
      if (!head.a && !head.b && head.baseBias) {
        PeftPair pair{{target.layers, PeftProjection::OutputHead, 0}, nullptr, nullptr,
                      0, target.hiddenSize, target.vocabularySize, 0, "output.weight"};
        pair.baseBias = head.baseBias;
        pairs_.push_back(std::move(pair));
      } else {
      if (!head.a || !head.b || head.a->shape[0] != head.b->shape[1])
        invalid("incomplete GGUF output-head LoRA pair");
      const uint32_t rank = static_cast<uint32_t>(head.a->shape[0]);
      pairs_.push_back({{target.layers, PeftProjection::OutputHead, 0}, head.a, head.b,
                        rank, target.hiddenSize, target.vocabularySize,
                        static_cast<float>(alpha / rank), "output.weight"});
      pairs_.back().baseBias = head.baseBias;
      }
    }
    finalizePairs();
    versionId_ = weightDigest(baseFingerprint + ":" + bindingDigest_ + ":gguf:" + fileDigest(file.source()));
    return;
  }
  tokenizerAssetDigests_ = checkPackageAssets(directory, "adapter");
  checkpoint_ = std::make_unique<SafetensorsCheckpoint>(directory);
  const auto path = directory / "adapter_config.json";
  std::error_code sizeError;
  const auto size = std::filesystem::file_size(path, sizeError);
  if (sizeError || size > (1 << 20)) invalid("adapter_config.json is missing or too large");
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!data) invalid("cannot read adapter_config.json");
    id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![parsed isKindOfClass:[NSDictionary class]]) invalid("adapter_config.json must be an object");
    NSDictionary *config = parsed;
    validateAdapterIndex(directory, *checkpoint_);
    if (!isNull(config[@"fine_tune_type"])) {
      if (!hasBinding) invalid("MLX adapter requires splash_base_binding.json");
      sourceFormat_ = AdapterSourceFormat::MlxSafetensors;
      const std::string fineTune = text(config[@"fine_tune_type"], "fine_tune_type");
      if (fineTune != "lora" && fineTune != "dora")
        invalid("MLX fine_tune_type=" + fineTune + " needs a supported inference implementation");
      const bool useDora = fineTune == "dora";
      for (id key in config)
        if (![key isKindOfClass:[NSString class]] ||
            ![@[@"fine_tune_type", @"num_layers", @"lora_parameters", @"source",
                @"per_tensor_rank", @"note"] containsObject:key])
          invalid("unknown MLX adapter config field: " + text(key, "config field"));
      if (![config[@"lora_parameters"] isKindOfClass:[NSDictionary class]])
        invalid("MLX lora_parameters must be an object");
      NSDictionary *parameters = config[@"lora_parameters"];
      for (id key in parameters)
        if (![key isKindOfClass:[NSString class]] ||
            ![@[@"rank", @"scale", @"dropout", @"keys"] containsObject:key])
          invalid("unknown MLX lora_parameters field: " + text(key, "parameter field"));
      const uint32_t rank = boundedInteger(parameters[@"rank"], "MLX rank", 4096);
      const double scale = positive(parameters, @"scale");
      if (hasValue(parameters, @"dropout")) {
        id dropout = parameters[@"dropout"];
        if (![dropout isKindOfClass:[NSNumber class]] ||
            CFGetTypeID((__bridge CFTypeRef)dropout) == CFBooleanGetTypeID() ||
            !std::isfinite([dropout doubleValue]) || [dropout doubleValue] < 0 || [dropout doubleValue] >= 1)
          invalid("MLX dropout must be in [0,1)");
      }
      if (hasValue(config, @"source")) static_cast<void>(text(config[@"source"], "MLX source"));
      if (hasValue(config, @"note")) static_cast<void>(text(config[@"note"], "MLX note"));
      id configuredLayers = config[@"num_layers"];
      if (![configuredLayers isKindOfClass:[NSNumber class]] ||
          CFGetTypeID((__bridge CFTypeRef)configuredLayers) == CFBooleanGetTypeID() ||
          [configuredLayers doubleValue] < 0 || [configuredLayers doubleValue] > layerCount ||
          std::floor([configuredLayers doubleValue]) != [configuredLayers doubleValue])
        invalid("MLX num_layers must be an integer from 0 through the installed layer count");
      const uint32_t selectedLayers = [configuredLayers unsignedIntValue] == 0 ?
          layerCount : [configuredLayers unsignedIntValue];
      if (!isNull(parameters[@"keys"]) && ![parameters[@"keys"] isKindOfClass:[NSArray class]])
        invalid("MLX keys must be an array when present");
      std::set<std::string> keys;
      for (id key in parameters[@"keys"]) keys.insert(text(key, "MLX key"));
      const bool inferredKeys = isNull(parameters[@"keys"]);
      if (!inferredKeys && keys.empty()) invalid("MLX keys cannot be empty");
      NSDictionary *effective = pattern(config, @"per_tensor_rank");
      std::set<std::string> rankTargets;
      const auto validateRank = [&](const std::string &module) {
        if (!effective.count) return;
        id declared = effective[[NSString stringWithUTF8String:module.c_str()]];
        if (!declared) invalid("MLX per_tensor_rank missing target: " + module);
        boundedInteger(declared, "MLX per_tensor_rank", rank);
        rankTargets.insert(module);
      };
      static const std::regex mlxKey(
          R"(^(?:(?:language_model\.)?model\.|language_model\.)?layers\.([0-9]+)\.(.+)\.(?:lora_([ab])|(m))$)");
      static const std::regex mlxEmbeddingKey(
          R"(^(?:(?:language_model\.)?model\.|language_model\.)?embed_tokens\.(?:lora_([ab])|(m))$)");
      static const std::regex mlxHeadKey(
          R"(^(?:(?:language_model\.)?model\.|language_model\.)?lm_head\.(?:lora_([ab])|(m))$)");
      static const std::regex mlxFinalHyperKey(
          R"(^(?:(?:language_model\.)?model\.|language_model\.)?(final_hyper_connection\.input_mix_weight_(?:down|up)|output_hc_(?:down|up))\.(?:lora_([ab])|(m))$)");
      std::map<PeftKey, HalfPair> halves;
      HalfPair embedding, head;
      for (const std::string &name : checkpoint_->tensorNames()) {
        std::smatch match;
        if (std::regex_match(name, match, mlxEmbeddingKey)) {
          if (!inferredKeys && !keys.contains("embed_tokens") &&
              !keys.contains("language_model.model.embed_tokens") &&
              !keys.contains("model.embed_tokens"))
            invalid("MLX embedding tensor is outside configured keys: " + name);
          const SourceTensor *tensor = checkpoint_->find(name);
          if (match[2].matched) {
            if (!useDora || embedding.magnitude ||
                tensor->shape != std::vector<uint64_t>{target.vocabularySize} ||
                !supportedFactorType(tensor->dtype))
              invalid("MLX embedding DoRA magnitude mismatch: " + name);
            embedding.magnitude = tensor;
            weightBytes_ += tensor->bytes;
            continue;
          }
          const bool a = match[1] == "a";
          if (tensor->shape != (a ? std::vector<uint64_t>{target.vocabularySize, rank} :
                                    std::vector<uint64_t>{rank, target.hiddenSize}) ||
              !supportedFactorType(tensor->dtype))
            invalid("MLX embedding LoRA factor shape or dtype mismatch: " + name);
          if (a ? embedding.a != nullptr : embedding.b != nullptr)
            invalid("duplicate MLX embedding factor: " + name);
          (a ? embedding.a : embedding.b) = tensor;
          weightBytes_ += tensor->bytes;
          continue;
        }
        if (std::regex_match(name, match, mlxHeadKey)) {
          if (!inferredKeys && !keys.contains("lm_head") &&
              !keys.contains("language_model.model.lm_head") &&
              !keys.contains("model.lm_head"))
            invalid("MLX output-head tensor is outside configured keys: " + name);
          const SourceTensor *tensor = checkpoint_->find(name);
          if (match[2].matched) {
            if (!useDora || head.magnitude ||
                tensor->shape != std::vector<uint64_t>{target.vocabularySize} ||
                !supportedFactorType(tensor->dtype))
              invalid("MLX output-head DoRA magnitude mismatch: " + name);
            head.magnitude = tensor;
            weightBytes_ += tensor->bytes;
            continue;
          }
          const bool a = match[1] == "a";
          if (tensor->shape != (a ? std::vector<uint64_t>{target.hiddenSize, rank} :
                                    std::vector<uint64_t>{rank, target.vocabularySize}) ||
              !supportedFactorType(tensor->dtype))
            invalid("MLX output-head LoRA factor shape or dtype mismatch: " + name);
          if (a ? head.a != nullptr : head.b != nullptr)
            invalid("duplicate MLX output-head factor: " + name);
          (a ? head.a : head.b) = tensor;
          weightBytes_ += tensor->bytes;
          continue;
        }
        if (std::regex_match(name, match, mlxFinalHyperKey)) {
          const std::string module = match[1];
          const ProjectionShape shape = finalHyperProjectionFor(module, target);
          if (!inferredKeys && !keys.contains(module) &&
              !keys.contains("language_model.model." + module) && !keys.contains("model." + module))
            invalid("MLX final hyper-connection tensor is outside configured keys: " + name);
          const SourceTensor *tensor = checkpoint_->find(name);
          HalfPair &half = halves[{target.layers, shape.projection, 0}];
          if (match[3].matched) {
            if (!useDora || half.magnitude ||
                tensor->shape != std::vector<uint64_t>{shape.output} ||
                !supportedFactorType(tensor->dtype))
              invalid("MLX final hyper-connection DoRA magnitude mismatch: " + name);
            half.module = module;
            half.layer = target.layers;
            half.magnitude = tensor;
            weightBytes_ += tensor->bytes;
            continue;
          }
          const bool a = match[2] == "a";
          if (tensor->shape != (a ? std::vector<uint64_t>{shape.input, rank} :
                                    std::vector<uint64_t>{rank, shape.output}) ||
              !supportedFactorType(tensor->dtype))
            invalid("MLX final hyper-connection factor shape or dtype mismatch: " + name);
          if (a ? half.a != nullptr : half.b != nullptr)
            invalid("duplicate MLX final hyper-connection factor: " + name);
          half.module = module;
          half.layer = target.layers;
          (a ? half.a : half.b) = tensor;
          weightBytes_ += tensor->bytes;
          continue;
        }
        if (!std::regex_match(name, match, mlxKey)) {
          if (name.find("embed_tokens") != std::string::npos || name.find("lm_head") != std::string::npos)
            invalid("MLX embedding or output-head LoRA needs a vocabulary operation: " + name);
          invalid("unmapped MLX tensor: " + name);
        }
        const unsigned long layerValue = std::stoul(match[1]);
        if (layerValue >= layerCount) invalid("MLX layer index is out of range: " + name);
        const std::string module = match[2];
        const std::string fullModule = "language_model.model.layers." +
            std::to_string(layerValue) + "." + module;
        const std::string oldFullModule = "model.layers." +
            std::to_string(layerValue) + "." + module;
        const bool localKey = !inferredKeys && keys.contains(module);
        const bool globalKey = !inferredKeys &&
            (keys.contains(fullModule) || keys.contains(oldFullModule));
        if (!globalKey &&
            (layerValue < layerCount - selectedLayers || (!inferredKeys && !localKey)))
          invalid("MLX tensor is outside configured keys or selected layers: " + name);
        const SourceTensor *tensor = checkpoint_->find(name);
        const bool packed = module.starts_with("mlp.experts.") &&
            module.find('.', sizeof("mlp.experts.") - 1) == std::string::npos;
        const ProjectionShape shape = packed ?
            packedProjectionFor(module, static_cast<uint32_t>(layerValue), target) :
            projectionFor(module, static_cast<uint32_t>(layerValue), target);
        const PeftKey key{static_cast<uint32_t>(layerValue), shape.projection, shape.expert};
        HalfPair &half = halves[key];
        if (!half.module.empty() && half.module != module) invalid("duplicate MLX logical projection: " + name);
        half.module = module;
        half.layer = key.layer;
        if (match[4].matched) {
          if (!useDora || packed || half.magnitude ||
              tensor->shape != std::vector<uint64_t>{shape.output} ||
              !supportedFactorType(tensor->dtype))
            invalid("MLX DoRA magnitude shape or target mismatch: " + name);
          half.magnitude = tensor;
          weightBytes_ += tensor->bytes;
          continue;
        }
        const bool a = match[3] == "a";
        const std::vector<uint64_t> expected = packed ?
            (a ? std::vector<uint64_t>{target.experts, rank, shape.input} :
                 std::vector<uint64_t>{target.experts, shape.output, rank}) :
            (a ? std::vector<uint64_t>{shape.input, rank} :
                 std::vector<uint64_t>{rank, shape.output});
        if (tensor->shape != expected)
          invalid("MLX factor shape mismatch: " + name);
        if (tensor->dtype != "F32" && tensor->dtype != "F16" && tensor->dtype != "BF16")
          invalid("unsupported MLX factor dtype: " + name);
        if (a ? half.a != nullptr : half.b != nullptr) invalid("duplicate MLX factor: " + name);
        (a ? half.a : half.b) = tensor;
        weightBytes_ += tensor->bytes;
      }
      if (halves.empty() && !embedding.a && !embedding.b && !embedding.magnitude &&
          !head.a && !head.b && !head.magnitude)
        invalid("MLX adapter has no mapped LoRA tensors");
      for (const auto &[key, half] : halves) {
        if (!half.a || !half.b) invalid("incomplete MLX LoRA pair: " + half.module);
        if (static_cast<bool>(half.magnitude) != useDora)
          invalid("MLX fine_tune_type and saved magnitude disagree: " + half.module);
        const std::string module = half.layer == target.layers ?
            "language_model.model." + half.module :
            "language_model.model.layers." + std::to_string(half.layer) + "." + half.module;
        validateRank(module);
        const bool packed = half.a->shape.size() == 3;
        const ProjectionShape shape = half.layer == target.layers ? finalHyperProjectionFor(half.module, target) :
                                      packed ? packedProjectionFor(half.module, half.layer, target) :
                                               projectionFor(half.module, half.layer, target);
        pairs_.push_back({key, half.a, half.b, rank, shape.input, shape.output,
                          static_cast<float>(scale), module, !packed, !packed,
                          packed ? PackedExpertLayout::ExpertMajor : PackedExpertLayout::None,
                          packed ? target.experts : 0});
        pairs_.back().magnitude = half.magnitude;
      }
      if (embedding.a || embedding.b || embedding.magnitude) {
        if (!embedding.a || !embedding.b) invalid("incomplete MLX embedding LoRA pair");
        if (static_cast<bool>(embedding.magnitude) != useDora)
          invalid("MLX embedding fine_tune_type and saved magnitude disagree");
        validateRank("language_model.model.embed_tokens");
        pairs_.push_back({{target.layers, PeftProjection::TokenEmbedding, 0},
                          embedding.a, embedding.b, rank, target.vocabularySize, target.hiddenSize,
                          static_cast<float>(scale), "language_model.model.embed_tokens"});
        pairs_.back().magnitude = embedding.magnitude;
        pairs_.back().embeddingDoraPerToken = useDora;
      }
      if (head.a || head.b || head.magnitude) {
        if (!head.a || !head.b) invalid("incomplete MLX output-head LoRA pair");
        if (static_cast<bool>(head.magnitude) != useDora)
          invalid("MLX output-head fine_tune_type and saved magnitude disagree");
        validateRank("language_model.model.lm_head");
        pairs_.push_back({{target.layers, PeftProjection::OutputHead, 0},
                          head.a, head.b, rank, target.hiddenSize, target.vocabularySize,
                          static_cast<float>(scale), "language_model.model.lm_head", true, true});
        pairs_.back().magnitude = head.magnitude;
      }
      if (effective.count != rankTargets.size())
        invalid("MLX per_tensor_rank contains unknown targets");
      validateAdapterGraphConfig(directory, target, vocabularySize_, baseConfigJSON);
      finalizePairs();
      configDigest_ = weightDigest(std::span<const uint8_t>(static_cast<const uint8_t *>(data.bytes), data.length));
      versionId_ = weightDigest(baseFingerprint + ":" + bindingDigest_ + ":mlx:" + configDigest_ + ":" +
                                checkpoint_->contentDigest() + tokenizerAssetIdentity(tokenizerAssetDigests_));
      return;
    }
    validateConfigFields(config);
    if (text(config[@"peft_type"], "peft_type") != "LORA") invalid("only PEFT LORA is supported");
    if (hasValue(config, @"base_model_name_or_path"))
      static_cast<void>(text(config[@"base_model_name_or_path"], "base_model_name_or_path"));
    if (!hasBinding) {
      NSData *assemblyData = [NSData dataWithBytes:installedAssemblyJSON.data()
                                           length:installedAssemblyJSON.size()];
      id assembly = [NSJSONSerialization JSONObjectWithData:assemblyData options:0 error:nil];
      id sources = [assembly isKindOfClass:[NSDictionary class]] ? assembly[@"sources"] : nil;
      id targetSource = [sources isKindOfClass:[NSDictionary class]] ? sources[@"target"] : nil;
      if (![targetSource isKindOfClass:[NSDictionary class]] ||
          !hasValue(config, @"base_model_name_or_path") || !hasValue(config, @"revision") ||
          ![targetSource[@"repo"] isKindOfClass:[NSString class]] ||
          ![targetSource[@"revision"] isKindOfClass:[NSString class]])
        invalid("PEFT adapter needs an exact installed repository and revision or splash_base_binding.json");
      const std::string repo = text(targetSource[@"repo"], "installed target repository");
      const std::string revision = text(targetSource[@"revision"], "installed target revision");
      static const std::regex repoPattern(R"(^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$)");
      if (!std::regex_match(repo, repoPattern) || revision.size() != 40 ||
          !std::all_of(revision.begin(), revision.end(), [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
          }) || text(config[@"base_model_name_or_path"], "base_model_name_or_path") != repo ||
          text(config[@"revision"], "revision") != revision)
        invalid("PEFT adapter repository or immutable revision does not match the installed target");
    }
    requireOrdinaryInitialization(config);
    for (NSString *field in @[@"loftq_config", @"corda_config", @"astra_config"])
      if (hasValue(config, field))
        invalid(std::string(field.UTF8String) + " needs verified base transformation or conversion");
    if (hasValue(config, @"revision")) static_cast<void>(text(config[@"revision"], "revision"));
    for (NSString *field in @[@"arrow_config"]) {
      if (hasValue(config, field)) invalid(std::string(field.UTF8String) + " needs an inference implementation");
    }
    if (!isNull(config[@"alora_invocation_tokens"])) {
      id saved = config[@"alora_invocation_tokens"];
      if (![saved isKindOfClass:[NSArray class]] || [saved count] == 0)
        invalid("alora_invocation_tokens must be a nonempty token list");
      for (id item in saved) {
        if (![item isKindOfClass:[NSNumber class]] ||
            CFGetTypeID((__bridge CFTypeRef)item) == CFBooleanGetTypeID())
          invalid("aLoRA invocation token must be an integer");
        const double number = [item doubleValue];
        if (!std::isfinite(number) || number < 0 || number >= target.vocabularySize || std::floor(number) != number)
          invalid("aLoRA invocation token exceeds the installed vocabulary");
        invocationTokens_.push_back(static_cast<uint32_t>(number));
      }
      if (hasValue(config, @"task_type") && text(config[@"task_type"], "task_type") != "CAUSAL_LM")
        invalid("aLoRA requires task_type=CAUSAL_LM");
    }
    // Splash's supported target descriptors require untied input and output
    // vocabulary weights. PEFT treats ensure_weight_tying=true as a warning
    // on an untied base, leaving explicitly saved token rows independent.
    static_cast<void>(boolean(config, @"ensure_weight_tying"));
    if (hasValue(config, @"trainable_token_indices")) {
      const auto parseIndices = [&](id saved, std::vector<uint32_t> &indices) {
        if (![saved isKindOfClass:[NSArray class]] || [saved count] == 0)
          invalid("trainable_token_indices must be a nonempty token list");
        std::set<uint32_t> unique;
        for (id index : saved) {
          if (![index isKindOfClass:[NSNumber class]] ||
              CFGetTypeID((__bridge CFTypeRef)index) == CFBooleanGetTypeID())
            invalid("trainable token index must be an integer");
          const double value = [index doubleValue];
          if (!std::isfinite(value) || value < 0 ||
              value >= std::numeric_limits<uint32_t>::max() || std::floor(value) != value)
            invalid("trainable token index is outside the supported token range");
          const uint32_t token = static_cast<uint32_t>(value);
          if (!unique.insert(token).second) invalid("duplicate trainable token index");
          indices.push_back(token);
        }
      };
      id saved = config[@"trainable_token_indices"];
      if ([saved isKindOfClass:[NSDictionary class]]) {
        NSDictionary *targets = saved;
        if (targets.count == 0 || targets.count > 2)
          invalid("trainable_token_indices needs one or two vocabulary targets");
        for (id module in targets) {
          const std::string name = canonicalPatternKey(text(module, "trainable token module"));
          if (name == "embed_tokens" || name.ends_with(".embed_tokens")) {
            if (!trainableTokenIndices_.empty()) invalid("duplicate trainable embedding target");
            parseIndices(targets[module], trainableTokenIndices_);
          } else if (name == "lm_head" || name.ends_with(".lm_head")) {
            if (!trainableHeadIndices_.empty()) invalid("duplicate trainable output-head target");
            parseIndices(targets[module], trainableHeadIndices_);
          } else invalid("trainable_token_indices target needs vocabulary-row operation: " + name);
        }
      } else parseIndices(saved, trainableTokenIndices_);
    }
    // PEFT transposes the base weight for fan-in/out storage; its forward
    // factors remain B(Ax). Splash maps the logical projection, not its disk
    // orientation, and validates the saved factor shapes below.
    static_cast<void>(boolean(config, @"fan_in_fan_out"));
    const BdLoraRules bdLora = BdLoraRules::read(config);
    const bool loraBias = boolean(config, @"lora_bias");
    const bool useDora = boolean(config, @"use_dora");
    const bool useQalora = boolean(config, @"use_qalora");
    const uint32_t qaloraGroupSize = isNull(config[@"qalora_group_size"]) ? 16 :
        boundedInteger(config[@"qalora_group_size"], "qalora_group_size", 4096);
    // PEFT trains this variant through GPTQ Linear layers, but its saved
    // forward update is pooled-input B(Ax) added to the installed base result.
    // The explicit target fingerprint above binds the base whose result this
    // package will modify; factor shapes below validate the pooled width.
    const std::string biasMode = isNull(config[@"bias"]) ? "none" : text(config[@"bias"], "bias");
    if (biasMode != "none" && biasMode != "all" && biasMode != "lora_only")
      invalid("unsupported PEFT bias mode: " + biasMode);
    std::set<std::string> modulesToSave;
    std::set<std::string> normModulesToSave;
    std::set<std::string> convolutionModulesToSave;
    std::set<std::string> routerModulesToSave;
    std::set<std::string> scalarGateModulesToSave;
    std::set<std::string> indexerModulesToSave;
    std::set<std::string> denseModulesToSave;
    std::set<std::string> expertModulesToSave;
    std::set<std::string> outputModulesToSave;
    std::set<std::string> attentionInputModulesToSave;
    std::set<std::string> gdnInputModulesToSave;
    std::set<std::string> flashModulesToSave;
    std::set<std::string> visionModulesToSave;
    if (!isNull(config[@"modules_to_save"])) {
      if (![config[@"modules_to_save"] isKindOfClass:[NSArray class]])
        invalid("modules_to_save must be an array");
      std::set<std::string> resolvedModules;
      for (id item in config[@"modules_to_save"]) {
        const std::string selector = canonicalPatternKey(text(item, "modules_to_save entry"));
        if (selector.find('.') != std::string::npos) {
          if (!resolvedModules.insert(selector).second)
            invalid("duplicate modules_to_save target: " + selector);
          continue;
        }
        std::set<std::string> matches;
        const auto add = [&](const std::string &module) {
          if (parameterTargetMatches(module, selector)) matches.insert(module);
        };
        add("embed_tokens");
        add("lm_head");
        if (!target.hyperConnected()) {
          add("norm");
          add("input_layernorm");
          add("post_attention_layernorm");
        }
        const bool attention = target.fullAttentionPeriod && layerCount >= target.fullAttentionPeriod;
        const bool gdn = layerCount > (target.fullAttentionPeriod ? layerCount / target.fullAttentionPeriod : 0);
        if (attention) {
          for (const char *leaf : {"q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"})
            add(std::string("self_attn.") + leaf);
          if (target.hasIndexer())
            for (const char *leaf : {"q_proj", "k_proj"}) add(std::string("indexer.") + leaf);
        }
        if (gdn)
          for (const char *leaf : {"conv1d", "norm", "out_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"})
            add(std::string("linear_attn.") + leaf);
        if (target.ffnKind == QwenFfnKind::Dense || target.leadingDenseLayers)
          for (const char *leaf : {"gate_proj", "up_proj", "down_proj"}) add(std::string("mlp.") + leaf);
        if (target.ffnKind == QwenFfnKind::SparseMoe && layerCount > target.leadingDenseLayers) {
          add("mlp.gate");
          if (target.sharedExpertGate) add("mlp.shared_expert_gate");
          for (const char *leaf : {"gate_proj", "up_proj", "down_proj"}) {
            if (target.sharedExpertSlices) add(std::string("mlp.shared_expert.") + leaf);
            for (uint32_t expert = 0; expert < target.experts; ++expert)
              add("mlp.experts." + std::to_string(expert) + "." + leaf);
          }
        }
        if (target.hyperConnected()) {
          for (const char *leaf : {"input_mix_weight_down", "input_mix_weight_up"})
            for (const char *family : {"attn", "ffn", "final"})
              add(std::string(family) + "_hyper_connection." + leaf);
          if (target.pleWidth())
            for (const char *leaf : {"key_proj", "value_proj"}) add(std::string("ple.") + leaf);
        }
        if (vision_) {
          for (const char *module : {"patch_embed.proj", "merger.norm", "merger.linear_fc1", "merger.linear_fc2"})
            add(module);
          for (uint32_t block = 0; block < vision_->depth; ++block)
            for (const char *module : {"norm1", "norm2", "attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"})
              add("blocks." + std::to_string(block) + "." + module);
        }
        if (matches.empty()) matches.insert(selector);
        for (const auto &module : matches)
          if (!resolvedModules.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
      }
      for (const std::string &module : resolvedModules) {
        const bool embedding = module == "embed_tokens" || module.ends_with(".embed_tokens");
        const bool head = module == "lm_head" || module.ends_with(".lm_head");
        const bool norm = module.ends_with("norm") || module.ends_with("layernorm") ||
            module.ends_with(".norm1") || module.ends_with(".norm2");
        const bool convolution = module.ends_with("linear_attn.conv1d");
        const bool router = module.ends_with("mlp.gate") || module.ends_with("mlp.router");
        const bool scalarGate = module.ends_with("mlp.shared_expert_gate");
        const bool indexer = module.ends_with("indexer.q_proj") || module.ends_with("indexer.k_proj");
        const bool dense = module.ends_with("mlp.gate_proj") || module.ends_with("mlp.up_proj") ||
            module.ends_with("mlp.down_proj");
        const bool expert = module == "mlp.experts" || module.ends_with(".mlp.experts") ||
            module.find(".mlp.experts.") != std::string::npos ||
            module.starts_with("mlp.experts.") ||
            module.find(".mlp.shared_expert.") != std::string::npos ||
            module.starts_with("mlp.shared_expert.");
        const bool attentionOutput = module.ends_with("self_attn.o_proj") ||
            module.ends_with("linear_attn.out_proj");
        const bool attentionInput = module.ends_with("self_attn.q_proj") ||
            module.ends_with("self_attn.k_proj") || module.ends_with("self_attn.v_proj");
        const bool gdnInput = module.ends_with("linear_attn.in_proj_qkv") ||
            module.ends_with("linear_attn.in_proj_z") ||
            module.ends_with("linear_attn.in_proj_b") ||
            module.ends_with("linear_attn.in_proj_a");
        const bool flash = module.ends_with("_hyper_connection.input_mix_weight_down") ||
            module.ends_with("_hyper_connection.input_mix_weight_up") ||
            module.ends_with("ple.key_proj") || module.ends_with("ple.value_proj");
        const bool visionProjection = module.ends_with("patch_embed.proj") ||
            module.ends_with("attn.qkv") || module.ends_with("attn.proj") ||
            module.ends_with("mlp.linear_fc1") || module.ends_with("mlp.linear_fc2") ||
            module.ends_with("merger.linear_fc1") || module.ends_with("merger.linear_fc2");
        if (!embedding && !head && !norm && !convolution && !router && !scalarGate &&
            !indexer && !dense && !expert && !attentionOutput && !attentionInput && !gdnInput && !flash &&
            !visionProjection)
          invalid("modules_to_save target needs a full-module operation: " + module);
        if (expert) {
          if (!expertModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save expert target: " + module);
          continue;
        }
        if (flash) {
          if (!target.hyperConnected() || !flashModulesToSave.insert(module).second)
            invalid("duplicate or incompatible Flash modules_to_save target: " + module);
          continue;
        }
        if (visionProjection) {
          if (!visionModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (convolution) {
          if (!convolutionModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (router) {
          if (!routerModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (scalarGate) {
          if (!scalarGateModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (indexer) {
          if (!indexerModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (dense) {
          if (!denseModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (attentionOutput) {
          if (!outputModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (attentionInput) {
          if (!attentionInputModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (gdnInput) {
          if (!gdnInputModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (norm) {
          if (!normModulesToSave.insert(module).second)
            invalid("duplicate modules_to_save target: " + module);
          continue;
        }
        if (!modulesToSave.insert(embedding ? "embed_tokens" : "lm_head").second)
          invalid("duplicate modules_to_save target: " + module);
      }
    }
    if (hasValue(config, @"layer_replication"))
      invalid("layer_replication needs a replicated base graph");
    std::set<std::string> targetParameters;
    if (hasValue(config, @"target_parameters")) {
      id saved = config[@"target_parameters"];
      if (![saved isKindOfClass:[NSArray class]]) invalid("target_parameters must be an array");
      for (id value in saved) {
        const std::string targetName = canonicalPatternKey(text(value, "target_parameters entry"));
        constexpr std::array<std::string_view, 4> expertParameters{
            "mlp.experts.down_proj", "mlp.experts.gate_up_proj",
            "mlp.experts.gate_proj", "mlp.experts.up_proj"};
        if (std::ranges::none_of(expertParameters, [&](std::string_view module) {
              return parameterTargetMatches(module, targetName) || parameterTargetMatches(targetName, module);
            }))
          invalid("unmapped target_parameters entry: " + targetName);
        targetParameters.insert(targetName);
      }
    }
    if (!isNull(config[@"target_modules"]) &&
        ![config[@"target_modules"] isKindOfClass:[NSString class]] &&
        ![config[@"target_modules"] isKindOfClass:[NSArray class]])
      invalid("target_modules must be a string or array");
    // Validate selector syntax and check saved module factors against it below.
    for (NSString *field in @[@"target_modules", @"exclude_modules", @"layers_pattern"]) {
      id saved = config[field];
      if (isNull(saved)) continue;
      if ([saved isKindOfClass:[NSString class]]) {
        static_cast<void>(text(saved, field.UTF8String));
      } else if ([saved isKindOfClass:[NSArray class]]) {
        for (id entry in (NSArray *)saved) static_cast<void>(text(entry, field.UTF8String));
      } else invalid(std::string(field.UTF8String) + " must be a string or array of strings");
    }
    if (!isNull(config[@"layers_to_transform"])) {
      id saved = config[@"layers_to_transform"];
      NSArray *values = [saved isKindOfClass:[NSArray class]] ? saved : @[saved];
      for (id entry in values) {
        if (![entry isKindOfClass:[NSNumber class]] ||
            CFGetTypeID((__bridge CFTypeRef)entry) == CFBooleanGetTypeID() ||
            !std::isfinite([entry doubleValue]) || [entry doubleValue] < 0 ||
            [entry doubleValue] >= layerCount ||
            std::floor([entry doubleValue]) != [entry doubleValue])
          invalid("layers_to_transform contains an invalid layer index");
      }
    }
    const double baseRankNumber = positive(config, @"r");
    if (std::floor(baseRankNumber) != baseRankNumber || baseRankNumber > 4096) invalid("invalid rank");
    const uint32_t baseRank = static_cast<uint32_t>(baseRankNumber);
    const double baseAlpha = finiteNumber(config, @"lora_alpha");
    const bool rsLora = boolean(config, @"use_rslora");
    PatternJsonOrder patternOrder(std::string_view(static_cast<const char *>(data.bytes), data.length));
    const OrderedPattern ranks(@"rank_pattern", patternOrder);
    const OrderedPattern alphas(@"alpha_pattern", patternOrder);
    static const std::regex keyPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(.+)\.lora_([AB])\.weight$)");
    static const std::regex visionPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(visual|vision_tower)\.(.+)\.lora_([AB])\.weight$)");
    static const std::regex visionBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(visual|vision_tower)\.(.+)\.lora_B\.bias$)");
    static const std::regex visionSavedPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(visual|vision_tower)\.(.+?)\.(?:modules_to_save\.(?:default\.)?)?(weight|bias)$)");
    static const std::regex visionBaseBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(visual|vision_tower)\.(.+)\.base_layer\.bias$)");
    static const std::regex linearBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(.+)\.lora_B\.bias$)");
    static const std::regex baseBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(.+)\.base_layer\.bias$)");
    static const std::regex standaloneBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(.+)\.bias$)");
    static const std::regex magnitudePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(.+)\.lora_magnitude_vector(?:\.weight)?$)");
    static const std::regex embeddingPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?embed_tokens\.lora_embedding_([AB])(?:\.weight)?$)");
    static const std::regex embeddingOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?embed_tokens\.(?:base_layer\.|modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex headOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?lm_head\.(?:base_layer\.|modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex trainableTokenPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?embed_tokens\.token_adapter\.trainable_tokens_delta$)");
    static const std::regex trainableHeadPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?lm_head\.token_adapter\.trainable_tokens_delta$)");
    static const std::regex embeddingMagnitudePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?embed_tokens\.lora_magnitude_vector(?:\.weight)?$)");
    static const std::regex headPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?lm_head\.lora_([AB])(?:\.weight)?$)");
    static const std::regex headBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?lm_head\.lora_B\.bias$)");
    static const std::regex headBaseBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?lm_head\.base_layer\.bias$)");
    static const std::regex headStandaloneBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?lm_head\.(?:modules_to_save\.(?:default\.)?)?bias$)");
    static const std::regex headMagnitudePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?lm_head\.lora_magnitude_vector(?:\.weight)?$)");
    static const std::regex finalHyperPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?(final_hyper_connection\.input_mix_weight_(?:down|up)|output_hc_(?:down|up))\.lora_([AB])(?:\.weight)?$)");
    static const std::regex finalHyperBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?(final_hyper_connection\.input_mix_weight_(?:down|up)|output_hc_(?:down|up))\.lora_B\.bias$)");
    static const std::regex finalHyperBaseBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?(final_hyper_connection\.input_mix_weight_(?:down|up)|output_hc_(?:down|up))\.base_layer\.bias$)");
    static const std::regex finalHyperMagnitudePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?(final_hyper_connection\.input_mix_weight_(?:down|up)|output_hc_(?:down|up))\.lora_magnitude_vector(?:\.weight)?$)");
    static const std::regex layerNormPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(input_layernorm|post_attention_layernorm|self_attn\.q_norm|self_attn\.k_norm|linear_attn\.norm)\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex finalNormPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?norm\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex gdnConvolutionPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.linear_attn\.conv1d\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex routerOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(mlp\.(?:gate|router))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex routerOverrideBiasPattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(mlp\.(?:gate|router))\.modules_to_save\.(?:default\.)?bias$)");
    static const std::regex scalarGateOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.mlp\.shared_expert_gate\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex indexerOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.((?:self_attn\.)?indexer\.(?:q_proj|k_proj))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex denseOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(mlp\.(?:gate_proj|up_proj|down_proj))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex expertOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(mlp\.(?:experts\.[0-9]+|shared_expert)\.(?:gate_proj|up_proj|down_proj))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex packedExpertOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.mlp\.experts\.(?:modules_to_save\.(?:default\.)?)?(gate_up_proj|gate_proj|up_proj|down_proj)(?:\.weight)?$)");
    static const std::regex outputOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.((?:self_attn|linear_attn)\.(?:o_proj|out_proj))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex attentionInputOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(self_attn\.(?:q_proj|k_proj|v_proj))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex gdnInputOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.(linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_b|in_proj_a))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex flashOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?layers\.([0-9]+)\.((?:attn|ffn)_hyper_connection\.input_mix_weight_(?:down|up)|ple\.(?:key_proj|value_proj))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    static const std::regex finalFlashOverridePattern(
        R"(^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?(final_hyper_connection\.input_mix_weight_(?:down|up))\.(?:modules_to_save\.(?:default\.)?)?weight$)");
    std::map<PeftKey, HalfPair> halves;
    std::map<std::pair<uint32_t, std::string>, HalfPair> packedHalves;
    HalfPair embedding, head;
    bool wrappedEmbeddingBase = false, wrappedHeadBase = false;
    std::set<std::string> usedNormModules;
    std::set<std::string> usedConvolutionModules;
    std::set<std::string> usedRouterModules;
    std::set<std::string> usedScalarGateModules;
    std::set<std::string> usedIndexerModules;
    std::set<std::string> usedDenseModules;
    std::set<std::string> usedExpertModules;
    std::set<std::string> usedFlashModules;
    std::set<std::string> usedOutputModules;
    std::set<std::string> usedAttentionInputModules;
    std::set<std::string> usedGdnInputModules;
    std::set<std::string> usedVisionModules;
    std::set<std::string> fullVisionModules;
    std::map<std::string, uint32_t> visionNormCounts;
    std::map<std::string, uint32_t> visionProjectionCounts;
    std::map<std::string, uint32_t> languageNormCounts;
    std::map<std::string, uint32_t> convolutionCounts;
    std::map<std::string, uint32_t> routerCounts;
    std::map<std::string, uint32_t> scalarGateCounts;
    std::map<std::string, uint32_t> indexerCounts;
    std::map<std::string, uint32_t> denseCounts;
    std::map<std::string, uint32_t> expertCounts;
    std::map<std::string, uint32_t> outputCounts;
    std::map<std::string, uint32_t> attentionInputCounts;
    std::map<std::string, uint32_t> gdnInputCounts;
    std::map<std::string, uint32_t> flashCounts;
    std::map<std::string, unsigned> selectedFactorHalves;
    const auto tensorNames = checkpoint_->tensorNames();
    peftVectorTensors_.reserve(tensorNames.size());
    for (const std::string &name : tensorNames) {
      const auto factorAt = name.find(".lora_");
      if (factorAt != std::string::npos &&
          (name.compare(factorAt, 7, ".lora_A") == 0 ||
           name.compare(factorAt, 7, ".lora_B") == 0 ||
           name.compare(factorAt, 17, ".lora_embedding_A") == 0 ||
           name.compare(factorAt, 17, ".lora_embedding_B") == 0)) {
        std::string module = name.substr(0, factorAt);
        if (module.starts_with("base_model.model."))
          module.erase(0, sizeof("base_model.model.") - 1);
        if (name.ends_with(".lora_A.weight") || name.ends_with(".lora_embedding_A") ||
            name.ends_with(".lora_embedding_A.weight"))
          selectedFactorHalves[canonicalPatternKey(module)] |= 1;
        else if (name.ends_with(".lora_B.weight") || name.ends_with(".lora_embedding_B") ||
                 name.ends_with(".lora_embedding_B.weight"))
          selectedFactorHalves[canonicalPatternKey(module)] |= 2;
        const bool parameterFactor = !targetParameters.empty() &&
            (module.ends_with(".mlp.experts") || module.ends_with(".mlp.experts.base_layer") ||
             module.ends_with(".mlp.experts.down_proj") || module.ends_with(".mlp.experts.gate_up_proj") ||
             module.ends_with(".mlp.experts.gate_proj") || module.ends_with(".mlp.experts.up_proj"));
        if (!parameterFactor) {
          if (selectorMatches(config[@"exclude_modules"], module, "exclude_modules"))
            invalid("saved LoRA factor conflicts with exclude_modules: " + name);
          id targets = config[@"target_modules"];
          if (!isNull(targets) && !selectorMatches(targets, module, "target_modules"))
            invalid("saved LoRA factor conflicts with target_modules: " + name);
          id layers = config[@"layers_to_transform"];
          if (hasValue(config, @"layers_to_transform") && ![targets isKindOfClass:[NSString class]]) {
            id patterns = config[@"layers_pattern"];
            NSArray *patternList = isNull(patterns) ? @[] :
                ([patterns isKindOfClass:[NSArray class]] ? patterns : @[patterns]);
            std::smatch layerMatch;
            bool matched = false;
            if ([patternList count] == 0) {
              static const std::regex defaultLayer(R"(^.*\.[^.]+\.([0-9]+)\..*$)");
              matched = std::regex_match(module, layerMatch, defaultLayer);
            } else {
              for (id patternValue in patternList) {
                const std::string expression = "^.*\\." + text(patternValue, "layers_pattern") + "\\.([0-9]+)\\..*$";
                try { matched = std::regex_match(module, layerMatch, std::regex(expression)); }
                catch (const std::regex_error &) { invalid("layers_pattern contains an invalid regular expression"); }
                if (matched) break;
              }
            }
            NSArray *indices = [layers isKindOfClass:[NSArray class]] ? layers : @[layers];
            bool selected = false;
            if (matched) {
              const std::string index = layerMatch[1];
              for (NSNumber *entry in indices)
                if (index == std::to_string([entry unsignedLongLongValue])) selected = true;
            }
            if (!selected) invalid("saved LoRA factor conflicts with layer selectors: " + name);
          }
        }
      }
      std::smatch match;
      const bool layerFlash = std::regex_match(name, match, flashOverridePattern);
      const bool finalFlash = !layerFlash && std::regex_match(name, match, finalFlashOverridePattern);
      if (layerFlash || finalFlash) {
        const unsigned long savedLayer = layerFlash ? std::stoul(match[1]) : target.layers;
        if (!target.hyperConnected() || (layerFlash && savedLayer >= layerCount))
          invalid("PEFT full Flash projection targets an incompatible graph: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = match[layerFlash ? 2 : 1];
        const std::string fullModule = layerFlash ?
            "model.language_model.layers." + std::to_string(layer) + "." + module :
            "model.language_model." + module;
        const auto selected = std::find_if(flashModulesToSave.begin(), flashModulesToSave.end(),
            [&](const std::string &selector) { return fullModule.ends_with(selector); });
        if (selected == flashModulesToSave.end())
          invalid("PEFT full Flash projection needs modules_to_save selection: " + name);
        const ProjectionShape shape = finalFlash ? finalHyperProjectionFor(module, target) :
            projectionFor(module, layer, target);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{shape.output, shape.input} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT full Flash projection shape or dtype differs from installed target: " + name);
        if (!flashOverrides_.emplace(PeftKey{layer, shape.projection, 0}, tensor).second)
          invalid("duplicate PEFT full Flash projection: " + name);
        usedFlashModules.insert(*selected);
        ++flashCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, gdnInputOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)))
          invalid("PEFT full GDN input targets a layer without GDN: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = match[2];
        const std::string fullModule = "model.language_model.layers." + std::to_string(layer) + "." + module;
        const auto selected = std::find_if(gdnInputModulesToSave.begin(),
            gdnInputModulesToSave.end(), [&](const std::string &selector) {
              return fullModule.ends_with(selector);
            });
        if (selected == gdnInputModulesToSave.end())
          invalid("PEFT full GDN input needs modules_to_save selection: " + name);
        const ProjectionShape shape = projectionFor(module, layer, target);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{shape.output, shape.input} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT full GDN input shape or dtype differs from installed target: " + name);
        if (!gdnInputOverrides_.emplace(PeftKey{layer, shape.projection, 0}, tensor).second)
          invalid("duplicate PEFT full GDN input: " + name);
        usedGdnInputModules.insert(*selected);
        ++gdnInputCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, attentionInputOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || !target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)))
          invalid("PEFT full attention input targets a layer without attention: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = match[2];
        const std::string fullModule = "model.language_model.layers." + std::to_string(layer) + "." + module;
        const auto selected = std::find_if(attentionInputModulesToSave.begin(),
            attentionInputModulesToSave.end(), [&](const std::string &selector) {
              return fullModule.ends_with(selector);
            });
        if (selected == attentionInputModulesToSave.end())
          invalid("PEFT full attention input needs modules_to_save selection: " + name);
        const ProjectionShape shape = projectionFor(module, layer, target);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{shape.output, shape.input} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT full attention input shape or dtype differs from installed target: " + name);
        if (!attentionInputOverrides_.emplace(PeftKey{layer, shape.projection, 0}, tensor).second)
          invalid("duplicate PEFT full attention input: " + name);
        usedAttentionInputModules.insert(*selected);
        ++attentionInputCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, outputOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        const bool attention = match[2] == "self_attn.o_proj";
        if (savedLayer >= layerCount ||
            target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)) != attention)
          invalid("PEFT full mixer output targets a layer without its operation: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = match[2];
        const std::string fullModule = "model.language_model.layers." + std::to_string(layer) + "." + module;
        const auto selected = std::find_if(outputModulesToSave.begin(), outputModulesToSave.end(),
            [&](const std::string &selector) { return fullModule.ends_with(selector); });
        if (selected == outputModulesToSave.end())
          invalid("PEFT full attention output needs modules_to_save selection: " + name);
        const ProjectionShape shape = projectionFor(module, layer, target);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{shape.output, shape.input} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT full attention output shape or dtype differs from installed target: " + name);
        if (!outputOverrides_.emplace(PeftKey{layer, shape.projection, 0}, tensor).second)
          invalid("duplicate PEFT full attention output: " + name);
        usedOutputModules.insert(*selected);
        ++outputCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, packedExpertOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || !target.isMoeLayer(static_cast<uint32_t>(savedLayer)))
          invalid("PEFT packed full expert targets a layer without MoE: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string fullModule = "model.language_model.layers." + std::to_string(layer) +
                                       ".mlp.experts";
        const auto selected = std::find_if(expertModulesToSave.begin(), expertModulesToSave.end(),
            [&](const std::string &selector) { return fullModule.ends_with(selector); });
        if (selected == expertModulesToSave.end())
          invalid("PEFT packed full expert needs modules_to_save=mlp.experts: " + name);
        const ProjectionShape shape = packedProjectionFor(
            "mlp.experts." + match[2].str(), layer, target);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{target.experts, shape.output, shape.input} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT packed full expert shape or dtype differs from installed target: " + name);
        if (!expertOverrides_.emplace(PeftKey{layer, shape.projection,
                                             std::numeric_limits<uint32_t>::max()}, tensor).second)
          invalid("duplicate PEFT packed full expert: " + name);
        usedExpertModules.insert(*selected);
        ++expertCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, expertOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || !target.isMoeLayer(static_cast<uint32_t>(savedLayer)))
          invalid("PEFT full expert targets a layer without MoE: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = match[2];
        const std::string fullModule = "model.language_model.layers." + std::to_string(layer) + "." + module;
        const auto selected = std::find_if(expertModulesToSave.begin(), expertModulesToSave.end(),
            [&](const std::string &selector) { return fullModule.ends_with(selector); });
        if (selected == expertModulesToSave.end())
          invalid("PEFT full expert needs modules_to_save selection: " + name);
        const ProjectionShape shape = projectionFor(module, layer, target);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{shape.output, shape.input} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT full expert shape or dtype differs from installed target: " + name);
        if (!expertOverrides_.emplace(PeftKey{layer, shape.projection, shape.expert}, tensor).second)
          invalid("duplicate PEFT full expert: " + name);
        usedExpertModules.insert(*selected);
        ++expertCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, denseOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || target.isMoeLayer(static_cast<uint32_t>(savedLayer)))
          invalid("PEFT full dense FFN targets a layer without a dense FFN: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = match[2];
        const std::string fullModule = "model.language_model.layers." + std::to_string(layer) + "." + module;
        const auto selected = std::find_if(denseModulesToSave.begin(), denseModulesToSave.end(),
            [&](const std::string &selector) { return fullModule.ends_with(selector); });
        if (selected == denseModulesToSave.end())
          invalid("PEFT full dense FFN needs modules_to_save selection: " + name);
        const ProjectionShape shape = projectionFor(module, layer, target);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{shape.output, shape.input} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT full dense FFN shape or dtype differs from installed target: " + name);
        if (!denseOverrides_.emplace(PeftKey{layer, shape.projection, 0}, tensor).second)
          invalid("duplicate PEFT full dense FFN: " + name);
        usedDenseModules.insert(*selected);
        ++denseCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, indexerOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount ||
            !target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)) || !target.hasIndexer())
          invalid("PEFT full indexer targets a layer without QSA: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = match[2];
        const std::string fullModule = "model.language_model.layers." + std::to_string(layer) + "." + module;
        const auto selected = std::find_if(indexerModulesToSave.begin(), indexerModulesToSave.end(),
            [&](const std::string &selector) { return fullModule.ends_with(selector); });
        if (selected == indexerModulesToSave.end())
          invalid("PEFT full indexer needs modules_to_save selection: " + name);
        const ProjectionShape shape = projectionFor(module, layer, target);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{shape.output, shape.input} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT full indexer shape or dtype differs from installed target: " + name);
        if (!indexerOverrides_.emplace(PeftKey{layer, shape.projection, 0}, tensor).second)
          invalid("duplicate PEFT full indexer: " + name);
        usedIndexerModules.insert(*selected);
        ++indexerCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, routerOverrideBiasPattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || !target.isMoeLayer(static_cast<uint32_t>(savedLayer)))
          invalid("PEFT saved router bias targets a layer without a router: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = "model.language_model.layers." + std::to_string(layer) + "." + match[2].str();
        const bool selected = std::ranges::any_of(routerModulesToSave,
            [&](const std::string &selector) { return module.ends_with(selector); });
        if (!selected) invalid("PEFT saved router bias needs modules_to_save selection: " + name);
        HalfPair &half = halves[{layer, PeftProjection::Router, 0}];
        if (half.baseBias || (!half.module.empty() && half.module != match[2].str()))
          invalid("duplicate PEFT saved router bias: " + name);
        half.module = match[2];
        half.layer = layer;
        half.baseBias = checkpoint_->find(name);
        weightBytes_ += half.baseBias->bytes;
        continue;
      }
      if (std::regex_match(name, match, scalarGateOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || !target.isMoeLayer(static_cast<uint32_t>(savedLayer)) ||
            !target.sharedExpertGate)
          invalid("PEFT shared scalar gate targets a layer without its operation: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = "model.language_model.layers." + std::to_string(layer) +
                                   ".mlp.shared_expert_gate";
        const auto selected = std::find_if(scalarGateModulesToSave.begin(), scalarGateModulesToSave.end(),
            [&](const std::string &selector) { return module.ends_with(selector); });
        if (selected == scalarGateModulesToSave.end())
          invalid("PEFT shared scalar gate needs modules_to_save selection: " + name);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{1, target.hiddenSize} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT shared scalar gate shape or dtype differs from installed target: " + name);
        peftVectorTensors_.push_back(*tensor);
        peftVectorTensors_.back().shape = {target.hiddenSize};
        if (!vectorOverrides_.emplace(AdapterVectorKey{layer, AdapterVector::SharedScalarGate},
                                      &peftVectorTensors_.back()).second)
          invalid("duplicate PEFT shared scalar gate: " + name);
        usedScalarGateModules.insert(*selected);
        ++scalarGateCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, routerOverridePattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || !target.isMoeLayer(static_cast<uint32_t>(savedLayer)))
          invalid("PEFT saved router targets a layer without a router: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = "model.language_model.layers." + std::to_string(layer) + "." + match[2].str();
        const auto selected = std::find_if(routerModulesToSave.begin(), routerModulesToSave.end(),
            [&](const std::string &selector) { return module.ends_with(selector); });
        if (selected == routerModulesToSave.end())
          invalid("PEFT saved router needs modules_to_save selection: " + name);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{target.experts, target.hiddenSize} ||
            !supportedFactorType(tensor->dtype))
          invalid("PEFT saved router shape or dtype differs from installed target: " + name);
        if (!routerOverrides_.emplace(layer, tensor).second)
          invalid("duplicate PEFT saved router: " + name);
        usedRouterModules.insert(*selected);
        ++routerCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, visionBiasPattern)) {
        if (!vision_) invalid("vision LoRA bias needs a loaded vision tower: " + name);
        const std::string module = "model." + match[1].str() + "." + match[2].str();
        const VisionProjectionShape shape = visionProjectionFor(module, target, *vision_);
        HalfPair &half = halves[shape.key];
        if (half.bias || (!half.module.empty() && half.module != module))
          invalid("duplicate logical vision LoRA bias: " + name);
        half.module = module;
        half.layer = shape.key.layer;
        half.bias = checkpoint_->find(name);
        weightBytes_ += half.bias->bytes;
        continue;
      }
      const bool wrappedVisionBias = std::regex_match(name, match, visionBaseBiasPattern);
      if (wrappedVisionBias || (name.find(".lora_") == std::string::npos &&
                                std::regex_match(name, match, visionSavedPattern))) {
        if (!vision_) invalid("saved vision tensor needs a loaded vision tower: " + name);
        const std::string module = "model." + match[1].str() + "." + match[2].str();
        const bool weight = !wrappedVisionBias && match[3] == "weight";
        const VisionSavedShape shape = visionSavedFor(module, weight, target, *vision_);
        const auto selected = std::find_if(normModulesToSave.begin(), normModulesToSave.end(),
            [&](const std::string &selector) { return module.ends_with(selector); });
        const auto selectedVision = std::find_if(visionModulesToSave.begin(), visionModulesToSave.end(),
            [&](const std::string &selector) { return module.ends_with(selector); });
        if (shape.norm && weight && selected == normModulesToSave.end())
          invalid("PEFT saved vision norm needs modules_to_save selection: " + name);
        if (!shape.norm && weight && selectedVision == visionModulesToSave.end())
          invalid("PEFT saved full vision projection needs modules_to_save selection: " + name);
        if (!weight && selected == normModulesToSave.end() &&
            selectedVision == visionModulesToSave.end() &&
            (biasMode == "none" || (!wrappedVisionBias && biasMode != "all")))
          invalid("saved vision bias needs bias=all or a selected norm module: " + name);
        if (shape.norm && wrappedVisionBias)
          invalid("vision norm has no LoRA base_layer bias: " + name);
        const SourceTensor *tensor = checkpoint_->find(name);
        const std::vector<uint64_t> expected = !weight || shape.norm
            ? std::vector<uint64_t>{shape.width}
            : shape.key.kind == VisionSavedTensor::PatchWeight
            ? std::vector<uint64_t>{shape.width, 3, 2, vision_->patchSize, vision_->patchSize}
            : std::vector<uint64_t>{shape.width, shape.input};
        if (tensor->shape != expected || !supportedFactorType(tensor->dtype))
          invalid("saved vision tensor shape or dtype differs from installed target: " + name);
        if (!visionOverrides_.emplace(shape.key, tensor).second)
          invalid("duplicate saved vision tensor: " + name);
        if (shape.norm && weight) {
          usedNormModules.insert(*selected);
          ++visionNormCounts[*selected];
        }
        if (!shape.norm && weight) {
          usedVisionModules.insert(*selectedVision);
          ++visionProjectionCounts[*selectedVision];
          fullVisionModules.insert(module);
        }
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, gdnConvolutionPattern)) {
        const unsigned long savedLayer = std::stoul(match[1]);
        if (savedLayer >= layerCount || target.isFullAttentionLayer(static_cast<uint32_t>(savedLayer)))
          invalid("PEFT GDN convolution targets a layer without GDN: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string fullModule = "model.language_model.layers." + std::to_string(layer) +
            ".linear_attn.conv1d";
        const auto selected = std::find_if(convolutionModulesToSave.begin(), convolutionModulesToSave.end(),
            [&](const std::string &selector) { return fullModule.ends_with(selector); });
        if (selected == convolutionModulesToSave.end())
          invalid("PEFT saved GDN convolution needs modules_to_save selection: " + name);
        const SourceTensor *tensor = checkpoint_->find(name);
        if (!supportedFactorType(tensor->dtype) || tensor->shape != std::vector<uint64_t>{
                target.convolutionDimension, 1, SPLASH_GDN_CONVOLUTION_TAPS})
          invalid("PEFT saved GDN convolution shape or dtype differs from installed target: " + name);
        peftVectorTensors_.push_back(*tensor);
        peftVectorTensors_.back().shape = {
            uint64_t{target.convolutionDimension} * SPLASH_GDN_CONVOLUTION_TAPS};
        if (!vectorOverrides_.emplace(AdapterVectorKey{layer, AdapterVector::GdnConvolution},
                                      &peftVectorTensors_.back()).second)
          invalid("duplicate PEFT saved GDN convolution: " + name);
        usedConvolutionModules.insert(*selected);
        ++convolutionCounts[*selected];
        weightBytes_ += tensor->bytes;
        continue;
      }
      const bool finalNorm = std::regex_match(name, match, finalNormPattern);
      if (finalNorm || std::regex_match(name, match, layerNormPattern)) {
        const unsigned long savedLayer = finalNorm ? target.layers : std::stoul(match[1]);
        if (!finalNorm && savedLayer >= layerCount)
          invalid("PEFT norm layer is out of range: " + name);
        const uint32_t layer = static_cast<uint32_t>(savedLayer);
        const std::string module = finalNorm ? "norm" : std::string(match[2]);
        const std::string fullModule = finalNorm ? "model.language_model.norm" :
            "model.language_model.layers." + std::to_string(layer) + "." + module;
        const auto selected = std::find_if(normModulesToSave.begin(), normModulesToSave.end(),
            [&](const std::string &selector) { return parameterTargetMatches(fullModule, selector); });
        if (selected == normModulesToSave.end())
          invalid("PEFT saved norm needs modules_to_save selection: " + name);
        const AdapterNorm kind = finalNorm ? AdapterNorm::Final :
            module == "input_layernorm" ? AdapterNorm::MixerInput :
            module == "post_attention_layernorm" ? AdapterNorm::PostAttention :
            module == "self_attn.q_norm" ? AdapterNorm::AttentionQuery :
            module == "self_attn.k_norm" ? AdapterNorm::AttentionKey : AdapterNorm::GdnOutput;
        if (target.hyperConnected() && (kind == AdapterNorm::MixerInput ||
            kind == AdapterNorm::PostAttention || kind == AdapterNorm::Final))
          invalid("PEFT standalone norm is not mapped for this target: " + name);
        if (!finalNorm && ((kind == AdapterNorm::GdnOutput && target.isFullAttentionLayer(layer)) ||
            ((kind == AdapterNorm::AttentionQuery || kind == AdapterNorm::AttentionKey) &&
             !target.isFullAttentionLayer(layer))))
          invalid("PEFT saved norm targets the wrong mixer: " + name);
        const uint32_t width = kind == AdapterNorm::AttentionQuery || kind == AdapterNorm::AttentionKey ?
            target.attentionHeadDimension : kind == AdapterNorm::GdnOutput ?
            target.gdnHeadDimension : target.hiddenSize;
        const SourceTensor *tensor = checkpoint_->find(name);
        if (tensor->shape != std::vector<uint64_t>{width} || !supportedFactorType(tensor->dtype))
          invalid("PEFT saved norm shape or dtype differs from installed target: " + name);
        if (!normOverrides_.emplace(AdapterNormKey{layer, kind}, tensor).second)
          invalid("duplicate PEFT saved norm: " + name);
        for (const std::string &selector : normModulesToSave) {
          if (parameterTargetMatches(fullModule, selector)) {
            usedNormModules.insert(selector);
            ++languageNormCounts[selector];
          }
        }
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, embeddingOverridePattern)) {
        wrappedEmbeddingBase = name.ends_with(".base_layer.weight");
        if (embeddingOverride_) invalid("duplicate PEFT embedding full-weight override: " + name);
        embeddingOverride_ = checkpoint_->find(name);
        if (embeddingOverride_->shape.size() != 2 ||
            embeddingOverride_->shape[0] < target.vocabularySize ||
            embeddingOverride_->shape[0] > std::numeric_limits<uint32_t>::max() ||
            embeddingOverride_->shape[1] != target.hiddenSize ||
            !supportedFactorType(embeddingOverride_->dtype))
          invalid("PEFT embedding full-weight shape or dtype is invalid: " + name);
        weightBytes_ += embeddingOverride_->bytes;
        continue;
      }
      if (std::regex_match(name, match, headOverridePattern)) {
        wrappedHeadBase = name.ends_with(".base_layer.weight");
        if (headOverride_) invalid("duplicate PEFT output-head full-weight override: " + name);
        headOverride_ = checkpoint_->find(name);
        if (headOverride_->shape.size() != 2 ||
            headOverride_->shape[0] < target.vocabularySize ||
            headOverride_->shape[0] > std::numeric_limits<uint32_t>::max() ||
            headOverride_->shape[1] != target.hiddenSize ||
            !supportedFactorType(headOverride_->dtype))
          invalid("PEFT output-head full-weight shape or dtype is invalid: " + name);
        weightBytes_ += headOverride_->bytes;
        continue;
      }
      if (std::regex_match(name, match, trainableTokenPattern)) {
        if (trainableTokenRows_ || trainableTokenIndices_.empty())
          invalid("unexpected or duplicate trainable token rows: " + name);
        trainableTokenRows_ = checkpoint_->find(name);
        if (trainableTokenRows_->shape !=
                std::vector<uint64_t>{trainableTokenIndices_.size(), target.hiddenSize} ||
            !supportedFactorType(trainableTokenRows_->dtype))
          invalid("trainable token row shape or dtype differs from config and installed embedding: " + name);
        weightBytes_ += trainableTokenRows_->bytes;
        continue;
      }
      if (std::regex_match(name, match, trainableHeadPattern)) {
        if (trainableHeadRows_ || trainableHeadIndices_.empty())
          invalid("unexpected or duplicate trainable output-head rows: " + name);
        trainableHeadRows_ = checkpoint_->find(name);
        if (trainableHeadRows_->shape !=
                std::vector<uint64_t>{trainableHeadIndices_.size(), target.hiddenSize} ||
            !supportedFactorType(trainableHeadRows_->dtype))
          invalid("trainable output-head row shape or dtype differs from config and installed head: " + name);
        weightBytes_ += trainableHeadRows_->bytes;
        continue;
      }
      if (std::regex_match(name, match, headBiasPattern)) {
        if (head.bias) invalid("duplicate PEFT output-head LoRA bias: " + name);
        head.bias = checkpoint_->find(name);
        weightBytes_ += head.bias->bytes;
        continue;
      }
      const bool wrappedHeadBias = std::regex_match(name, match, headBaseBiasPattern);
      if (wrappedHeadBias || std::regex_match(name, match, headStandaloneBiasPattern)) {
        if ((wrappedHeadBias && biasMode == "none") ||
            (!wrappedHeadBias && biasMode != "all" && !modulesToSave.contains("lm_head")) ||
            head.baseBias)
          invalid("unexpected or duplicate PEFT output-head base bias: " + name);
        head.baseBias = checkpoint_->find(name);
        weightBytes_ += head.baseBias->bytes;
        continue;
      }
      if (std::regex_match(name, match, headMagnitudePattern)) {
        if (!useDora || head.magnitude) invalid("unexpected or duplicate PEFT output-head DoRA magnitude: " + name);
        head.magnitude = checkpoint_->find(name);
        weightBytes_ += head.magnitude->bytes;
        continue;
      }
      if (std::regex_match(name, match, finalHyperBiasPattern)) {
        const std::string module = match[1];
        const ProjectionShape shape = finalHyperProjectionFor(module, target);
        HalfPair &half = halves[{target.layers, shape.projection, 0}];
        if (half.bias) invalid("duplicate PEFT final hyper-connection LoRA bias: " + name);
        half.module = module;
        half.layer = target.layers;
        half.bias = checkpoint_->find(name);
        weightBytes_ += half.bias->bytes;
        continue;
      }
      if (std::regex_match(name, match, finalHyperBaseBiasPattern)) {
        if (biasMode == "none") invalid("saved base bias conflicts with bias=none: " + name);
        const std::string module = match[1];
        const ProjectionShape shape = finalHyperProjectionFor(module, target);
        HalfPair &half = halves[{target.layers, shape.projection, 0}];
        if (half.baseBias || (!half.module.empty() && half.module != module))
          invalid("duplicate PEFT final hyper-connection base bias: " + name);
        half.module = module;
        half.layer = target.layers;
        half.baseBias = checkpoint_->find(name);
        weightBytes_ += half.baseBias->bytes;
        continue;
      }
      if (std::regex_match(name, match, finalHyperMagnitudePattern)) {
        if (!useDora) invalid("DoRA magnitude conflicts with use_dora=false: " + name);
        const std::string module = match[1];
        const ProjectionShape shape = finalHyperProjectionFor(module, target);
        HalfPair &half = halves[{target.layers, shape.projection, 0}];
        if (half.magnitude || (!half.module.empty() && half.module != module))
          invalid("duplicate PEFT final hyper-connection DoRA magnitude: " + name);
        half.module = module;
        half.layer = target.layers;
        half.magnitude = checkpoint_->find(name);
        weightBytes_ += half.magnitude->bytes;
        continue;
      }
      if (std::regex_match(name, match, linearBiasPattern)) {
        const unsigned long layerValue = std::stoul(match[1]);
        if (layerValue >= layerCount) invalid("layer index is out of range: " + name);
        const uint32_t layer = static_cast<uint32_t>(layerValue);
        const std::string module = match[2];
        const ProjectionShape shape = projectionFor(module, layer, target);
        HalfPair &half = halves[{layer, shape.projection, shape.expert}];
        if (half.bias || (!half.module.empty() && half.module != module))
          invalid("duplicate logical LoRA bias: " + name);
        half.module = module;
        half.layer = layer;
        half.bias = checkpoint_->find(name);
        weightBytes_ += half.bias->bytes;
        continue;
      }
      const bool wrappedBaseBias = std::regex_match(name, match, baseBiasPattern);
      if (wrappedBaseBias || std::regex_match(name, match, standaloneBiasPattern)) {
        if (biasMode == "none") invalid("saved base bias conflicts with bias=none: " + name);
        if (!wrappedBaseBias && biasMode != "all")
          invalid("saved standalone bias requires bias=all: " + name);
        const unsigned long layerValue = std::stoul(match[1]);
        if (layerValue >= layerCount) invalid("layer index is out of range: " + name);
        const uint32_t layer = static_cast<uint32_t>(layerValue);
        const std::string module = match[2];
        const ProjectionShape shape = projectionFor(module, layer, target);
        HalfPair &half = halves[{layer, shape.projection, shape.expert}];
        if (half.baseBias || (!half.module.empty() && half.module != module))
          invalid("duplicate logical base bias: " + name);
        half.module = module;
        half.layer = layer;
        half.baseBias = checkpoint_->find(name);
        weightBytes_ += half.baseBias->bytes;
        continue;
      }
      if (std::regex_match(name, match, magnitudePattern)) {
        if (!useDora) invalid("DoRA magnitude conflicts with use_dora=false: " + name);
        const unsigned long layerValue = std::stoul(match[1]);
        if (layerValue >= layerCount) invalid("layer index is out of range: " + name);
        const uint32_t layer = static_cast<uint32_t>(layerValue);
        const std::string module = match[2];
        const ProjectionShape shape = projectionFor(module, layer, target);
        HalfPair &half = halves[{layer, shape.projection, shape.expert}];
        if (half.magnitude || (!half.module.empty() && half.module != module))
          invalid("duplicate logical DoRA magnitude: " + name);
        half.module = module;
        half.layer = layer;
        half.magnitude = checkpoint_->find(name);
        weightBytes_ += half.magnitude->bytes;
        continue;
      }
      if (std::regex_match(name, match, embeddingPattern)) {
        const bool a = match[1] == "A";
        const SourceTensor *tensor = checkpoint_->find(name);
        if (a ? embedding.a != nullptr : embedding.b != nullptr)
          invalid("duplicate PEFT embedding factor: " + name);
        embedding.patternModule = name.substr(0, name.find(".lora_embedding_"));
        if (embedding.patternModule.starts_with("base_model.model."))
          embedding.patternModule.erase(0, sizeof("base_model.model.") - 1);
        (a ? embedding.a : embedding.b) = tensor;
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, embeddingMagnitudePattern)) {
        if (!useDora || embedding.magnitude)
          invalid("unexpected or duplicate PEFT embedding DoRA magnitude: " + name);
        embedding.magnitude = checkpoint_->find(name);
        weightBytes_ += embedding.magnitude->bytes;
        continue;
      }
      if (std::regex_match(name, match, headPattern)) {
        const bool a = match[1] == "A";
        const SourceTensor *tensor = checkpoint_->find(name);
        if (a ? head.a != nullptr : head.b != nullptr)
          invalid("duplicate PEFT output-head factor: " + name);
        head.patternModule = name.substr(0, name.find(".lora_"));
        if (head.patternModule.starts_with("base_model.model."))
          head.patternModule.erase(0, sizeof("base_model.model.") - 1);
        (a ? head.a : head.b) = tensor;
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, finalHyperPattern)) {
        const std::string module = match[1];
        const bool a = match[2] == "A";
        const ProjectionShape shape = finalHyperProjectionFor(module, target);
        HalfPair &half = halves[{target.layers, shape.projection, 0}];
        if (a ? half.a != nullptr : half.b != nullptr)
          invalid("duplicate PEFT final hyper-connection factor: " + name);
        half.module = module;
        half.patternModule = name.substr(0, name.find(".lora_"));
        if (half.patternModule.starts_with("base_model.model."))
          half.patternModule.erase(0, sizeof("base_model.model.") - 1);
        half.layer = target.layers;
        const SourceTensor *tensor = checkpoint_->find(name);
        (a ? half.a : half.b) = tensor;
        weightBytes_ += tensor->bytes;
        continue;
      }
      if (std::regex_match(name, match, visionPattern)) {
        if (!vision_) invalid("vision LoRA target needs a loaded vision tower: " + name);
        const std::string module = "model." + match[1].str() + "." + match[2].str();
        const VisionProjectionShape shape = visionProjectionFor(module, target, *vision_);
        HalfPair &half = halves[shape.key];
        if (!half.module.empty() && half.module != module)
          invalid("duplicate logical vision projection: " + name);
        half.module = module;
        half.patternModule = name.substr(0, name.find(".lora_"));
        if (half.patternModule.starts_with("base_model.model."))
          half.patternModule.erase(0, sizeof("base_model.model.") - 1);
        half.layer = shape.key.layer;
        const bool a = match[3] == "A";
        if (a ? half.a != nullptr : half.b != nullptr)
          invalid("duplicate vision A/B tensor: " + name);
        const SourceTensor *tensor = checkpoint_->find(name);
        (a ? half.a : half.b) = tensor;
        weightBytes_ += tensor->bytes;
        scratchRows_ = std::max(scratchRows_, ops::kMaximumImagePatches);
        continue;
      }
      if (!std::regex_match(name, match, keyPattern)) invalid("unmapped tensor: " + name);
      const unsigned long layerValue = std::stoul(match[1]);
      if (layerValue >= layerCount) invalid("layer index is out of range: " + name);
      const uint32_t layer = static_cast<uint32_t>(layerValue);
      const std::string module = match[2];
      const SourceTensor *tensor = checkpoint_->find(name);
      const bool a = match[3] == "A";
      if (module == "mlp.experts" || module == "mlp.experts.base_layer" ||
          module == "mlp.experts.down_proj" || module == "mlp.experts.gate_up_proj" ||
          module == "mlp.experts.gate_proj" || module == "mlp.experts.up_proj") {
        if (targetParameters.empty()) invalid("packed PEFT expert tensor needs target_parameters: " + name);
        HalfPair &half = packedHalves[{layer, module}];
        half.module = module;
        half.patternModule = name.substr(0, name.find(".lora_"));
        if (half.patternModule.starts_with("base_model.model."))
          half.patternModule.erase(0, sizeof("base_model.model.") - 1);
        half.layer = layer;
        if (a ? half.a != nullptr : half.b != nullptr) invalid("duplicate packed A/B tensor: " + name);
        (a ? half.a : half.b) = tensor;
        weightBytes_ += tensor->bytes;
        continue;
      }
      const ProjectionShape shape = projectionFor(module, layer, target);
      const PeftKey key{layer, shape.projection, shape.expert};
      HalfPair &half = halves[key];
      if (!half.module.empty() && half.module != module) invalid("duplicate logical projection: " + name);
      half.module = module;
      half.patternModule = name.substr(0, name.find(".lora_"));
      if (half.patternModule.starts_with("base_model.model."))
        half.patternModule.erase(0, sizeof("base_model.model.") - 1);
      half.layer = layer;
      if (a ? half.a != nullptr : half.b != nullptr) invalid("duplicate A/B tensor: " + name);
      (a ? half.a : half.b) = tensor;
      weightBytes_ += tensor->bytes;
    }
    const auto extendFor = [&](const std::vector<uint32_t> &indices) {
      for (const uint32_t index : indices)
        vocabularySize_ = std::max(vocabularySize_, index + 1);
    };
    if (embeddingOverride_)
      vocabularySize_ = std::max(vocabularySize_, static_cast<uint32_t>(embeddingOverride_->shape[0]));
    if (headOverride_)
      vocabularySize_ = std::max(vocabularySize_, static_cast<uint32_t>(headOverride_->shape[0]));
    extendFor(trainableTokenIndices_);
    extendFor(trainableHeadIndices_);
    const auto coversExtension = [&](const SourceTensor *full, const std::vector<uint32_t> &indices) {
      if (full) return full->shape[0] == vocabularySize_;
      const uint64_t extra = uint64_t{vocabularySize_} - target.vocabularySize;
      if (indices.size() < extra) return false;
      const std::set<uint32_t> saved(indices.begin(), indices.end());
      for (uint32_t token = target.vocabularySize; token < vocabularySize_; ++token)
        if (!saved.contains(token)) return false;
      return true;
    };
    if (vocabularySize_ > target.vocabularySize &&
        (!coversExtension(embeddingOverride_, trainableTokenIndices_) ||
         !coversExtension(headOverride_, trainableHeadIndices_)))
      invalid("expanded vocabulary needs a saved embedding and output row for every added token");
    if ((wrappedEmbeddingBase && (!embedding.a || !embedding.b)) ||
        (wrappedHeadBase && (!head.a || !head.b)))
      invalid("wrapped vocabulary base weight needs its LoRA factor pair");
    if ((embedding.magnitude && (embeddingOverride_ || vocabularySize_ > target.vocabularySize)) ||
        (head.magnitude && (headOverride_ || vocabularySize_ > target.vocabularySize)))
      invalid("vocabulary DoRA needs the installed base used for magnitude preparation");
    if (vocabularySize_ > target.vocabularySize &&
        std::ranges::none_of(tokenizerAssetDigests_, [](const auto &asset) { return asset.first != "config.json"; }))
      invalid("expanded vocabulary needs a tokenizer in the adapter package");
    validateAdapterGraphConfig(directory, target, vocabularySize_, baseConfigJSON);
    if ([config[@"target_modules"] isKindOfClass:[NSArray class]]) {
      static const std::regex exactLayer(R"((?:^|\.)(?:layers|blocks)\.[0-9]+\..+)");
      const bool selectsLayers = hasValue(config, @"layers_to_transform");
      for (id value in (NSArray *)config[@"target_modules"]) {
        const std::string selector = text(value, "target_modules");
        if (!selectsLayers && !std::regex_search(selector, exactLayer)) continue;
        const std::string canonical = canonicalPatternKey(selector);
        const bool complete = std::ranges::any_of(selectedFactorHalves, [&](const auto &entry) {
          return entry.second == 3 && parameterTargetMatches(entry.first, canonical);
        });
        if (!complete) invalid("explicit target_modules selector is missing a LoRA factor pair: " + selector);
      }
    }
    if (halves.empty() && packedHalves.empty() && normOverrides_.empty() && vectorOverrides_.empty() && visionOverrides_.empty() && routerOverrides_.empty() && indexerOverrides_.empty() && denseOverrides_.empty() && expertOverrides_.empty() && outputOverrides_.empty() && attentionInputOverrides_.empty() && gdnInputOverrides_.empty() && flashOverrides_.empty() && !embedding.a && !embedding.b && !embeddingOverride_ && !headOverride_ && !trainableTokenRows_ && !trainableHeadRows_ &&
        !head.a && !head.b && !head.bias && !head.baseBias && !head.magnitude)
      invalid("adapter has no LoRA tensors");
    if (usedNormModules != normModulesToSave)
      invalid("modules_to_save names a norm without a saved full weight");
    for (const auto &[key, tensor] : visionOverrides_) {
      (void)tensor;
      VisionSavedTensor bias{};
      switch (key.kind) {
        case VisionSavedTensor::PatchWeight: bias = VisionSavedTensor::PatchBias; break;
        case VisionSavedTensor::QkvWeight: bias = VisionSavedTensor::QkvBias; break;
        case VisionSavedTensor::AttentionOutputWeight: bias = VisionSavedTensor::AttentionOutputBias; break;
        case VisionSavedTensor::MlpUpWeight: bias = VisionSavedTensor::MlpUpBias; break;
        case VisionSavedTensor::MlpDownWeight: bias = VisionSavedTensor::MlpDownBias; break;
        case VisionSavedTensor::MergerUpWeight: bias = VisionSavedTensor::MergerUpBias; break;
        case VisionSavedTensor::MergerDownWeight: bias = VisionSavedTensor::MergerDownBias; break;
        case VisionSavedTensor::Norm1Weight: bias = VisionSavedTensor::Norm1Bias; break;
        case VisionSavedTensor::Norm2Weight: bias = VisionSavedTensor::Norm2Bias; break;
        case VisionSavedTensor::MergerNormWeight: bias = VisionSavedTensor::MergerNormBias; break;
        default: continue;
      }
      if (!visionOverrides_.contains({key.block, bias}))
        invalid("saved vision module needs both weight and bias");
    }
    if (usedConvolutionModules != convolutionModulesToSave)
      invalid("modules_to_save names a GDN convolution without a saved full weight");
    if (usedRouterModules != routerModulesToSave)
      invalid("modules_to_save names a router without a saved full weight");
    if (usedScalarGateModules != scalarGateModulesToSave)
      invalid("modules_to_save names a shared scalar gate without a saved full weight");
    if (usedIndexerModules != indexerModulesToSave)
      invalid("modules_to_save names a QSA indexer without a saved full weight");
    if (usedDenseModules != denseModulesToSave)
      invalid("modules_to_save names a dense FFN without a saved full weight");
    if (usedExpertModules != expertModulesToSave)
      invalid("modules_to_save names an expert without a saved full weight");
    for (const std::string &selector : expertModulesToSave) {
      if (selector == "mlp.experts" || selector.ends_with(".mlp.experts")) {
        for (uint32_t layer = 0; layer < layerCount; ++layer) {
          if (!target.isMoeLayer(layer)) continue;
          const std::string fullModule = "model.language_model.layers." +
                                         std::to_string(layer) + ".mlp.experts";
          if (!fullModule.ends_with(selector)) continue;
          const auto contains = [&](PeftProjection projection) {
            return expertOverrides_.contains({layer, projection,
                                              std::numeric_limits<uint32_t>::max()});
          };
          if (!contains(PeftProjection::ExpertDown) ||
              !(contains(PeftProjection::ExpertGateUp) ||
                (contains(PeftProjection::ExpertGate) && contains(PeftProjection::ExpertUp))) ||
              (contains(PeftProjection::ExpertGateUp) &&
               (contains(PeftProjection::ExpertGate) || contains(PeftProjection::ExpertUp))))
            invalid("modules_to_save packed experts need complete gate/up/down weights: " + selector);
        }
        continue;
      }
      const uint32_t expected = selector.find("layers.") != std::string::npos ? 1 :
          layerCount - target.leadingDenseLayers;
      if (expertCounts[selector] != expected)
        invalid("modules_to_save expert is missing selected layer weights: " + selector);
    }
    for (const auto &[key, tensor] : expertOverrides_) {
      (void)tensor;
      if (key.expert == std::numeric_limits<uint32_t>::max()) continue;
      if (expertOverrides_.contains({key.layer, key.projection,
                                     std::numeric_limits<uint32_t>::max()}) ||
          ((key.projection == PeftProjection::ExpertGate ||
            key.projection == PeftProjection::ExpertUp) &&
           expertOverrides_.contains({key.layer, PeftProjection::ExpertGateUp,
                                      std::numeric_limits<uint32_t>::max()})))
        invalid("PEFT packed full expert conflicts with an individual full expert");
    }
    if (usedOutputModules != outputModulesToSave)
      invalid("modules_to_save names an attention output without a saved full weight");
    if (usedAttentionInputModules != attentionInputModulesToSave)
      invalid("modules_to_save names an attention input without a saved full weight");
    if (usedGdnInputModules != gdnInputModulesToSave)
      invalid("modules_to_save names a GDN input without a saved full weight");
    if (usedFlashModules != flashModulesToSave)
      invalid("modules_to_save names a Flash projection without a saved full weight");
    for (const std::string &selector : flashModulesToSave) {
      const uint32_t expected = selector.find("layers.") != std::string::npos ||
          selector.find("final_hyper_connection") != std::string::npos ||
          selector.find("ple.") != std::string::npos ? 1 : layerCount;
      if (flashCounts[selector] != expected)
        invalid("modules_to_save Flash projection is missing selected layer weights: " + selector);
    }
    for (const std::string &selector : routerModulesToSave) {
      const uint32_t expected = selector.find("layers.") != std::string::npos ? 1 :
          layerCount - target.leadingDenseLayers;
      if (routerCounts[selector] != expected)
        invalid("modules_to_save router is missing selected layer weights: " + selector);
    }
    for (const std::string &selector : scalarGateModulesToSave) {
      const uint32_t expected = selector.find("layers.") != std::string::npos ? 1 :
          layerCount - target.leadingDenseLayers;
      if (scalarGateCounts[selector] != expected)
        invalid("modules_to_save shared scalar gate is missing selected layer weights: " + selector);
    }
    for (const std::string &selector : indexerModulesToSave) {
      const uint32_t expected = selector.find("layers.") != std::string::npos ? 1 :
          target.fullAttentionPeriod ? layerCount / target.fullAttentionPeriod : 0;
      if (indexerCounts[selector] != expected)
        invalid("modules_to_save QSA indexer is missing selected layer weights: " + selector);
    }
    for (const std::string &selector : denseModulesToSave) {
      const uint32_t expected = selector.find("layers.") != std::string::npos ? 1 :
          target.ffnKind == QwenFfnKind::Dense ? layerCount : target.leadingDenseLayers;
      if (denseCounts[selector] != expected)
        invalid("modules_to_save dense FFN is missing selected layer weights: " + selector);
    }
    for (const std::string &selector : outputModulesToSave) {
      const uint32_t expected = selector.find("layers.") != std::string::npos ? 1 :
          selector.ends_with("self_attn.o_proj") ?
              (target.fullAttentionPeriod ? layerCount / target.fullAttentionPeriod : 0) :
              layerCount - (target.fullAttentionPeriod ? layerCount / target.fullAttentionPeriod : 0);
      if (outputCounts[selector] != expected)
        invalid("modules_to_save attention output is missing selected layer weights: " + selector);
    }
    for (const std::string &selector : attentionInputModulesToSave) {
      const uint32_t expected = selector.find("layers.") != std::string::npos ? 1 :
          (target.fullAttentionPeriod ? layerCount / target.fullAttentionPeriod : 0);
      if (attentionInputCounts[selector] != expected)
        invalid("modules_to_save attention input is missing selected layer weights: " + selector);
    }
    for (const std::string &selector : gdnInputModulesToSave) {
      const uint32_t expected = selector.find("layers.") != std::string::npos ? 1 :
          layerCount - (target.fullAttentionPeriod ? layerCount / target.fullAttentionPeriod : 0);
      if (gdnInputCounts[selector] != expected)
        invalid("modules_to_save GDN input is missing selected layer weights: " + selector);
    }
    const auto selectedLayers = [&](const std::string &selector, bool attention) {
      if (selector.find("layers.") != std::string::npos) return uint32_t{1};
      uint32_t count = 0;
      for (uint32_t layer = 0; layer < layerCount; ++layer)
        if (target.isFullAttentionLayer(layer) == attention) ++count;
      return count;
    };
    for (const std::string &selector : convolutionModulesToSave)
      if (convolutionCounts[selector] != selectedLayers(selector, false))
        invalid("modules_to_save GDN convolution is missing selected layer weights: " + selector);
    for (const std::string &selector : normModulesToSave) {
      uint32_t expected = 0;
      if (selector.ends_with("input_layernorm") || selector.ends_with("post_attention_layernorm"))
        expected = selector.find("layers.") != std::string::npos ? 1 : layerCount;
      else if (selector.ends_with("self_attn.q_norm") || selector.ends_with("self_attn.k_norm"))
        expected = selectedLayers(selector, true);
      else if (selector.ends_with("linear_attn.norm"))
        expected = selectedLayers(selector, false);
      if (expected && languageNormCounts[selector] != expected)
        invalid("modules_to_save language norm is missing selected layer weights: " + selector);
    }
    if (usedVisionModules != visionModulesToSave)
      invalid("modules_to_save names a vision projection without a saved full weight");
    for (const std::string &selector : visionModulesToSave) {
      const bool single = selector.find("blocks.") != std::string::npos ||
          selector.find("patch_embed.") != std::string::npos ||
          selector.find("merger.") != std::string::npos;
      const uint32_t expected = single ? 1 : vision_->depth;
      if (visionProjectionCounts[selector] != expected)
        invalid("modules_to_save vision projection is missing selected block weights: " + selector);
    }
    for (const std::string &selector : normModulesToSave) {
      const bool blockNorm = selector.ends_with("norm1") || selector.ends_with("norm2");
      const bool mergerNorm = selector.ends_with("merger.norm");
      if (!blockNorm && !mergerNorm) continue;
      const uint32_t expected = mergerNorm || selector.find("blocks.") != std::string::npos
          ? 1 : vision_ ? vision_->depth : 0;
      if (visionNormCounts[selector] != expected)
        invalid("modules_to_save vision norm is missing selected block weights: " + selector);
    }
    for (const auto &[key, half] : halves) {
      (void)key;
      if (fullVisionModules.contains(half.module) && (half.a || half.b))
        invalid("modules_to_save vision projection conflicts with LoRA factors on the same module");
      if (key.projection == PeftProjection::Router && routerOverrides_.contains(key.layer) &&
          (half.a || half.b || half.bias || half.magnitude))
        invalid("modules_to_save router conflicts with LoRA factors on the same module");
      if (indexerOverrides_.contains(key) && (half.a || half.b || half.bias || half.magnitude))
        invalid("modules_to_save QSA indexer conflicts with LoRA factors on the same module");
      if (denseOverrides_.contains(key) && (half.a || half.b || half.bias || half.baseBias || half.magnitude))
        invalid("modules_to_save dense FFN conflicts with LoRA factors or bias on the same module");
      if ((expertOverrides_.contains(key) ||
           expertOverrides_.contains({key.layer, key.projection,
                                      std::numeric_limits<uint32_t>::max()}) ||
           ((key.projection == PeftProjection::ExpertGate ||
             key.projection == PeftProjection::ExpertUp) &&
            expertOverrides_.contains({key.layer, PeftProjection::ExpertGateUp,
                                       std::numeric_limits<uint32_t>::max()}))) &&
          (half.a || half.b || half.bias || half.baseBias || half.magnitude))
        invalid("modules_to_save full expert conflicts with LoRA factors or bias on the same module");
      if (outputOverrides_.contains(key) && (half.a || half.b || half.bias || half.baseBias || half.magnitude))
        invalid("modules_to_save attention output conflicts with LoRA factors or bias on the same module");
      if (attentionInputOverrides_.contains(key) && (half.a || half.b || half.bias || half.baseBias || half.magnitude))
        invalid("modules_to_save attention input conflicts with LoRA factors or bias on the same module");
      if (gdnInputOverrides_.contains(key) && (half.a || half.b || half.bias || half.baseBias || half.magnitude))
        invalid("modules_to_save GDN input conflicts with LoRA factors or bias on the same module");
      if (flashOverrides_.contains(key) && (half.a || half.b || half.bias || half.baseBias || half.magnitude))
        invalid("modules_to_save Flash projection conflicts with LoRA factors or bias on the same module");
    }
    if (modulesToSave.contains("embed_tokens") && !embeddingOverride_)
      invalid("modules_to_save names embed_tokens but its full weight is absent");
    if (modulesToSave.contains("lm_head") && !headOverride_)
      invalid("modules_to_save names lm_head but its full weight is absent");
    if (modulesToSave.contains("embed_tokens") && (embedding.a || embedding.b))
      invalid("modules_to_save embed_tokens conflicts with LoRA factors on the same module");
    if (modulesToSave.contains("lm_head") && (head.a || head.b))
      invalid("modules_to_save lm_head conflicts with LoRA factors on the same module");
    if (!trainableTokenIndices_.empty() && !trainableTokenRows_)
      invalid("trainable_token_indices names rows absent from the saved adapter");
    if (!trainableHeadIndices_.empty() && !trainableHeadRows_)
      invalid("trainable_token_indices names output-head rows absent from the saved adapter");
    if (embedding.magnitude && (embeddingOverride_ || trainableTokenRows_))
      invalid("embedding DoRA norm needs the saved full or trainable-token base rows");
    if (head.magnitude && (headOverride_ || trainableHeadRows_))
      invalid("output-head DoRA norm needs the saved full or trainable-token base rows");
    if (!invocationTokens_.empty()) {
      if (biasMode != "none" || loraBias || useDora || !normOverrides_.empty() || !vectorOverrides_.empty() || !visionOverrides_.empty() || !routerOverrides_.empty() || !indexerOverrides_.empty() || !denseOverrides_.empty() || !expertOverrides_.empty() || !outputOverrides_.empty() || !attentionInputOverrides_.empty() || !gdnInputOverrides_.empty() || !flashOverrides_.empty() || embeddingOverride_ || headOverride_ ||
          trainableTokenRows_ || trainableHeadRows_ || embedding.a || embedding.b)
        invalid("aLoRA base-prefix reuse needs only gated linear LoRA factors");
      if (!targetParameters.empty() || useQalora || hasValue(config, @"use_bdlora"))
        invalid("aLoRA needs ordinary Linear targets without another LoRA variant");
    }
    pairs_.reserve(halves.size() + packedHalves.size() + (embedding.a ? 1 : 0) + (head.a ? 1 : 0));
    for (const auto &[key, half] : halves) {
      const bool visionPair = isVisionProjection(key.projection);
      const VisionProjectionShape visionShape = visionPair
          ? visionProjectionFor(half.module, target, *vision_) : VisionProjectionShape{};
      const ProjectionShape shape = visionPair
          ? ProjectionShape{key.projection, visionShape.input, visionShape.output}
          : half.layer == target.layers ? finalHyperProjectionFor(half.module, target)
                                       : projectionFor(half.module, half.layer, target);
      const std::string fullModule = visionPair ? half.module : half.layer == target.layers ?
          "model.language_model." + half.module :
          "model.language_model.layers." + std::to_string(half.layer) + "." + half.module;
      if (!half.a && !half.b && half.baseBias && !half.bias && !half.magnitude &&
          (biasMode == "all" || (key.projection == PeftProjection::Router &&
                                 routerOverrides_.contains(key.layer)))) {
        if (half.baseBias->shape != std::vector<uint64_t>{shape.output} ||
            !supportedFactorType(half.baseBias->dtype))
          invalid("standalone base bias shape or dtype mismatch for " + fullModule);
        PeftPair pair{key, nullptr, nullptr, 0, shape.input, shape.output, 0, fullModule};
        pair.baseBias = half.baseBias;
        pairs_.push_back(std::move(pair));
        continue;
      }
      if (!half.a || !half.b) invalid("missing A or B tensor for " + half.module);
      if (static_cast<bool>(half.bias) != loraBias)
        invalid("lora_bias setting and saved B bias disagree for " + half.module);
      if (static_cast<bool>(half.magnitude) != useDora)
        invalid("use_dora setting and saved magnitude disagree for " + half.module);
      id rankValue = ranks.parameterFor(half.patternModule);
      id alphaValue = alphas.parameterFor(half.patternModule);
      uint32_t rank = baseRank;
      if (rankValue) {
        NSDictionary *temporary = @{@"r": rankValue};
        const double value = positive(temporary, @"r");
        if (std::floor(value) != value || value > 4096) invalid("invalid rank pattern for " + half.module);
        rank = static_cast<uint32_t>(value);
      }
      double alpha = baseAlpha;
      if (alphaValue) alpha = finiteNumber(@{@"alpha": alphaValue}, @"alpha");
      const auto [aBlocks, bBlocks] = bdLora.factorBlocks(fullModule);
      if (rank % aBlocks || shape.input % aBlocks || rank % bBlocks || shape.output % bBlocks)
        invalid("BD-LoRA block count does not divide target dimensions: " + fullModule);
      if (key.projection == PeftProjection::SharedScalarGate &&
          (aBlocks != 1 || bBlocks != 1 || useQalora || useDora || loraBias || half.baseBias))
        invalid("shared scalar gate supports ordinary bias-free LoRA only: " + fullModule);
      const bool qaloraShape = useQalora && shape.input % qaloraGroupSize == 0 &&
          half.a->shape == std::vector<uint64_t>{rank, shape.input / qaloraGroupSize};
      if (useQalora && !qaloraShape)
        invalid("QALoRA target needs a pooled A factor: " + fullModule);
      if (qaloraShape && (aBlocks != 1 || bBlocks != 1 || useDora || loraBias))
        invalid("QALoRA pooled factors cannot combine with BD-LoRA, DoRA, or lora_bias: " + fullModule);
      const bool patchConv = key.projection == PeftProjection::VisionPatch && vision_ &&
          half.a->shape == std::vector<uint64_t>{rank, 3, 2, vision_->patchSize, vision_->patchSize} &&
          half.b->shape == std::vector<uint64_t>{shape.output, rank, 1, 1, 1} &&
          aBlocks == 1 && bBlocks == 1 && !qaloraShape;
      if (!patchConv &&
          (half.a->shape != (qaloraShape ? std::vector<uint64_t>{rank, shape.input / qaloraGroupSize} :
                                             std::vector<uint64_t>{rank, shape.input / aBlocks}) ||
           half.b->shape != std::vector<uint64_t>{shape.output, rank / bBlocks}))
        invalid("A/B shape mismatch for " + fullModule);
      if (!supportedFactorType(half.a->dtype) || !supportedFactorType(half.b->dtype))
        invalid("unsupported LoRA dtype for " + fullModule);
      if (half.bias && (half.bias->shape != std::vector<uint64_t>{shape.output} ||
                        !supportedFactorType(half.bias->dtype)))
        invalid("LoRA B bias shape or dtype mismatch for " + fullModule);
      if (half.baseBias && (half.baseBias->shape != std::vector<uint64_t>{shape.output} ||
                            !supportedFactorType(half.baseBias->dtype)))
        invalid("trained base bias shape or dtype mismatch for " + fullModule);
      if (half.magnitude && (half.magnitude->shape != std::vector<uint64_t>{shape.output} ||
                             !supportedFactorType(half.magnitude->dtype)))
        invalid("DoRA magnitude shape or dtype mismatch for " + fullModule);
      const double scale = alpha / (rsLora ? std::sqrt(static_cast<double>(rank)) : static_cast<double>(rank));
      PeftPair pair{key, half.a, half.b, rank, shape.input, shape.output,
                    static_cast<float>(scale), fullModule};
      pair.blockDiagonalA = aBlocks;
      pair.blockDiagonalB = bBlocks;
      pair.loraBias = half.bias;
      pair.baseBias = half.baseBias;
      pair.magnitude = half.magnitude;
      pair.qaloraGroupSize = qaloraShape ? qaloraGroupSize : 0;
      pairs_.push_back(std::move(pair));
    }
    std::set<std::string> usedTargets;
    for (const auto &[sourceKey, half] : packedHalves) {
      static_cast<void>(sourceKey);
      if (useQalora) invalid("QALoRA requires Linear modules, not packed target_parameters");
      if (useDora) invalid("DoRA on packed target_parameters needs expert magnitude mapping");
      if (!half.a || !half.b) invalid("missing packed A or B tensor for " + half.module);
      if (half.a->shape.size() != 2 || half.b->shape.size() != 2)
        invalid("packed PEFT expert factors must be 2D: " + half.module);
      std::string targetModule;
      const uint64_t output = half.b->shape[0];
      if (half.module != "mlp.experts" && half.module != "mlp.experts.base_layer")
        targetModule = half.module;
      else if (output == target.hiddenSize) targetModule = "mlp.experts.down_proj";
      else if (output == uint64_t{2} * target.expertIntermediateSize)
        targetModule = "mlp.experts.gate_up_proj";
      else invalid("packed PEFT expert output shape does not identify a projection: " + half.module);
      if (half.module == "mlp.experts.base_layer" && targetModule != "mlp.experts.gate_up_proj")
        invalid("packed base_layer does not hold fused gate/up factors");
      const ProjectionShape shape = packedProjectionFor(targetModule, half.layer, target);
      if (half.a->shape[1] != shape.input || output != shape.output)
        invalid("packed PEFT expert factor shape mismatch: " + half.module);
      const std::string fullModule = "model.language_model.layers." + std::to_string(half.layer) + "." + targetModule;
      const auto [aBlocks, bBlocks] = bdLora.factorBlocks(fullModule, false);
      if (aBlocks != 1 || bBlocks != 1)
        invalid("BD-LoRA block factors cannot target packed expert parameters: " + fullModule);
      std::string patternModule = half.patternModule;
      patternModule.replace(patternModule.size() - half.module.size(), half.module.size(), targetModule);
      id rankValue = ranks.parameterFor(patternModule);
      id alphaValue = alphas.parameterFor(patternModule);
      const uint32_t rank = rankValue ? boundedInteger(rankValue, "packed PEFT rank", 4096) : baseRank;
      const double alpha = alphaValue ? finiteNumber(@{@"alpha": alphaValue}, @"alpha") : baseAlpha;
      if (half.a->shape[0] != uint64_t{target.experts} * rank ||
          half.b->shape[1] != uint64_t{target.experts} * rank ||
          !supportedFactorType(half.a->dtype) || !supportedFactorType(half.b->dtype))
        invalid("packed PEFT expert rank or dtype mismatch: " + half.module);
      bool declared = false;
      for (const std::string &value : targetParameters)
        if (parameterTargetMatches(fullModule, value)) { usedTargets.insert(value); declared = true; }
      if (!declared) invalid("packed PEFT tensor has no matching target_parameters entry: " + half.module);
      const double scale = alpha / (rsLora ? std::sqrt(double(rank)) : double(rank));
      pairs_.push_back({{half.layer, shape.projection, 0}, half.a, half.b, rank, shape.input, shape.output,
                        static_cast<float>(scale), fullModule, false, false,
                        PackedExpertLayout::FlatPeft, target.experts});
    }
    if (usedTargets.size() != targetParameters.size())
      invalid("target_parameters names no saved packed expert target");
    if (embedding.a || embedding.b || embedding.magnitude) {
      if (useQalora) invalid("QALoRA does not apply to token embedding factors");
      if (!embedding.a || !embedding.b) invalid("incomplete PEFT embedding LoRA pair");
      if (static_cast<bool>(embedding.magnitude) != useDora)
        invalid("use_dora setting and saved embedding magnitude disagree");
      const std::string fullModule = "model.language_model.embed_tokens";
      id rankValue = ranks.parameterFor(embedding.patternModule);
      id alphaValue = alphas.parameterFor(embedding.patternModule);
      const uint32_t rank = rankValue ? boundedInteger(rankValue, "embedding rank", 4096) : baseRank;
      const double alpha = alphaValue ? finiteNumber(@{@"alpha": alphaValue}, @"alpha") : baseAlpha;
      if (embedding.a->shape != std::vector<uint64_t>{rank, vocabularySize_} ||
          embedding.b->shape != std::vector<uint64_t>{target.hiddenSize, rank} ||
          !supportedFactorType(embedding.a->dtype) || !supportedFactorType(embedding.b->dtype))
        invalid("PEFT embedding LoRA factor shape or dtype mismatch");
      if (embedding.magnitude &&
          (embedding.magnitude->shape != std::vector<uint64_t>{target.hiddenSize} ||
           !supportedFactorType(embedding.magnitude->dtype)))
        invalid("PEFT embedding DoRA magnitude shape or dtype mismatch");
      const double scale = alpha / (rsLora ? std::sqrt(double(rank)) : double(rank));
      pairs_.push_back({{target.layers, PeftProjection::TokenEmbedding, 0},
                        embedding.a, embedding.b, rank, vocabularySize_, target.hiddenSize,
                        static_cast<float>(scale), fullModule, true, true});
      pairs_.back().magnitude = embedding.magnitude;
    }
    if (head.a || head.b || head.bias || head.baseBias || head.magnitude) {
      if (!head.a && !head.b && head.baseBias && !head.bias && !head.magnitude &&
          (biasMode == "all" || modulesToSave.contains("lm_head"))) {
        if (head.baseBias->shape != std::vector<uint64_t>{vocabularySize_} ||
            !supportedFactorType(head.baseBias->dtype))
          invalid("standalone output-head bias shape or dtype mismatch");
        PeftPair pair{{target.layers, PeftProjection::OutputHead, 0}, nullptr, nullptr,
                      0, target.hiddenSize, vocabularySize_, 0, "model.language_model.lm_head"};
        pair.baseBias = head.baseBias;
        pairs_.push_back(std::move(pair));
      } else {
      if (!head.a || !head.b) invalid("incomplete PEFT output-head LoRA pair");
      if (static_cast<bool>(head.bias) != loraBias)
        invalid("lora_bias setting and saved output-head B bias disagree");
      if (static_cast<bool>(head.magnitude) != useDora)
        invalid("use_dora setting and saved output-head magnitude disagree");
      const std::string fullModule = "model.language_model.lm_head";
      id rankValue = ranks.parameterFor(head.patternModule);
      id alphaValue = alphas.parameterFor(head.patternModule);
      const uint32_t rank = rankValue ? boundedInteger(rankValue, "output-head rank", 4096) : baseRank;
      const double alpha = alphaValue ? finiteNumber(@{@"alpha": alphaValue}, @"alpha") : baseAlpha;
      const auto [aBlocks, bBlocks] = bdLora.factorBlocks(fullModule);
      if (rank % aBlocks || target.hiddenSize % aBlocks ||
          rank % bBlocks || vocabularySize_ % bBlocks)
        invalid("BD-LoRA block count does not divide output-head dimensions");
      const bool qaloraShape = useQalora && target.hiddenSize % qaloraGroupSize == 0 &&
          head.a->shape == std::vector<uint64_t>{rank, target.hiddenSize / qaloraGroupSize};
      if (useQalora && !qaloraShape)
        invalid("QALoRA output head needs a pooled A factor");
      if (qaloraShape && (aBlocks != 1 || bBlocks != 1 || useDora || loraBias))
        invalid("QALoRA output-head factors cannot combine with BD-LoRA, DoRA, or lora_bias");
      if (head.a->shape != (qaloraShape ? std::vector<uint64_t>{rank, target.hiddenSize / qaloraGroupSize} :
                                           std::vector<uint64_t>{rank, target.hiddenSize / aBlocks}) ||
          head.b->shape != std::vector<uint64_t>{vocabularySize_, rank / bBlocks} ||
          !supportedFactorType(head.a->dtype) || !supportedFactorType(head.b->dtype))
        invalid("PEFT output-head LoRA factor shape or dtype mismatch");
      if (head.bias && (head.bias->shape != std::vector<uint64_t>{vocabularySize_} ||
                        !supportedFactorType(head.bias->dtype)))
        invalid("PEFT output-head LoRA bias shape or dtype mismatch");
      if (head.baseBias && (head.baseBias->shape != std::vector<uint64_t>{vocabularySize_} ||
                            !supportedFactorType(head.baseBias->dtype)))
        invalid("PEFT output-head trained base bias shape or dtype mismatch");
      if (head.magnitude && (head.magnitude->shape != std::vector<uint64_t>{vocabularySize_} ||
                             !supportedFactorType(head.magnitude->dtype)))
        invalid("PEFT output-head DoRA magnitude shape or dtype mismatch");
      const double scale = alpha / (rsLora ? std::sqrt(double(rank)) : double(rank));
      PeftPair pair{{target.layers, PeftProjection::OutputHead, 0}, head.a, head.b,
                    rank, target.hiddenSize, vocabularySize_,
                    static_cast<float>(scale), fullModule};
      pair.blockDiagonalA = aBlocks;
      pair.blockDiagonalB = bBlocks;
      pair.loraBias = head.bias;
      pair.baseBias = head.baseBias;
      pair.magnitude = head.magnitude;
      pair.qaloraGroupSize = qaloraShape ? qaloraGroupSize : 0;
      pairs_.push_back(std::move(pair));
      }
    }
    if (!invocationTokens_.empty() && (!visionOverrides_.empty() || std::ranges::any_of(pairs_, [](const PeftPair &pair) {
          return isVisionProjection(pair.key.projection);
        })))
      invalid("aLoRA invocation cannot gate vision encoding before the prompt boundary");
    if (!hasModelLayoutBinding_ && (!visionOverrides_.empty() || std::ranges::any_of(pairs_, [](const PeftPair &pair) {
          return isVisionProjection(pair.key.projection);
        })))
      invalid("vision LoRA needs model_layout_sha256 binding for the installed vision tower");
    for (const PeftPair &pair : pairs_) {
      if (pair.packedLayout == PackedExpertLayout::None) continue;
      for (const auto &[key, tensor] : expertOverrides_) {
        (void)tensor;
        if (key.layer != pair.key.layer) continue;
        const auto p = pair.key.projection, q = key.projection;
        if (p == q || (p == PeftProjection::ExpertGateUp &&
                       (q == PeftProjection::ExpertGate || q == PeftProjection::ExpertUp)) ||
                      (q == PeftProjection::ExpertGateUp &&
                       (p == PeftProjection::ExpertGate || p == PeftProjection::ExpertUp)))
          invalid("PEFT full expert conflicts with packed LoRA factors");
      }
    }
    finalizePairs();
    // A content identity changes for any config, weight shard or installed
    // base revision. The open checkpoint is checked after hashing the files.
    configDigest_ = weightDigest(
        std::span<const uint8_t>(static_cast<const uint8_t *>(data.bytes), data.length));
    versionId_ = weightDigest(baseFingerprint + ":" + bindingDigest_ + ":" + configDigest_ + ":" +
                              checkpoint_->contentDigest() + tokenizerAssetIdentity(tokenizerAssetDigests_));
  }
}

void PeftAdapter::finalizePairs() {
  std::sort(pairs_.begin(), pairs_.end(), [](const PeftPair &a, const PeftPair &b) {
    return a.key < b.key;
  });
  index_.clear();
  std::set<PeftKey> logical;
  for (size_t at = 0; at < pairs_.size(); ++at) {
    const PeftPair &pair = pairs_[at];
    if (!std::isfinite(pair.scale))
      invalid("non-finite effective LoRA scale for " + pair.module);
    if (pair.key.projection == PeftProjection::SharedScalarGate &&
        (!pair.rank || pair.magnitude || pair.loraBias || pair.baseBias ||
         pair.blockDiagonalA != 1 || pair.blockDiagonalB != 1 || pair.qaloraGroupSize))
      invalid("shared scalar gate supports ordinary bias-free LoRA only: " + pair.module);
    const auto insert = [&](PeftProjection projection, uint32_t expert) {
      if (!logical.insert({pair.key.layer, projection, expert}).second)
        invalid("two adapter factors target the same logical projection: " + pair.module);
    };
    if (pair.packedLayout != PackedExpertLayout::None) {
      for (uint32_t expert = 0; expert < pair.packedExperts; ++expert) {
        if (pair.key.projection == PeftProjection::ExpertGateUp) {
          insert(PeftProjection::ExpertGate, expert);
          insert(PeftProjection::ExpertUp, expert);
        } else insert(pair.key.projection, expert);
      }
    } else {
      insert(pair.key.projection, pair.key.expert);
      index_.emplace(pair.key, at);
    }
  }
}

const PeftPair *PeftAdapter::find(PeftKey key) const noexcept {
  const auto found = index_.find(key);
  return found == index_.end() ? nullptr : &pairs_[found->second];
}

uint64_t PeftAdapter::fullExpertWorkspaceBytes() const noexcept {
  const bool needed = std::ranges::any_of(expertOverrides_, [](const auto &item) {
    const auto p = item.first.projection;
    return p == PeftProjection::ExpertGate || p == PeftProjection::ExpertUp ||
           p == PeftProjection::ExpertGateUp || p == PeftProjection::SharedGate ||
           p == PeftProjection::SharedUp;
  });
  if (!needed) return 0;
  const uint64_t elements = uint64_t{scratchRows_} * target_.expertIntermediateSize;
  constexpr uint64_t bytesPerElement = 2 * sizeof(uint16_t);
  return elements > std::numeric_limits<uint64_t>::max() / bytesPerElement ?
      std::numeric_limits<uint64_t>::max() : elements * bytesPerElement;
}

uint64_t PeftAdapter::densePrefillWorkspaceBytes() const noexcept {
  const bool needed = !denseOverrides_.empty() ||
      std::ranges::any_of(pairs_, [](const PeftPair &pair) { return isDenseFfnProjection(pair.key.projection); });
  if (!needed) return 0;
  // Packed input, residual, output, up and gate/FP32 down accumulator, including row-tile padding.
  return (uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} + 128u) *
         (uint64_t{3} * target_.hiddenSize + target_.intermediateSize +
          std::max(uint64_t{target_.intermediateSize}, uint64_t{2} * target_.hiddenSize)) * sizeof(uint16_t);
}

uint64_t PeftAdapter::decodeWorkspaceBytes() const noexcept {
  uint32_t width = 0;
  for (const PeftPair &pair : pairs_)
    width = std::max(width, pair.key.projection == PeftProjection::TokenEmbedding ?
        target_.hiddenSize : std::max(pair.input, pair.output));
  if (!normOverrides_.empty() || !denseOverrides_.empty())
    width = std::max({width, target_.hiddenSize, target_.intermediateSize});
  if (vocabularySize_ > target_.vocabularySize || embeddingOverride_ || trainableTokenRows_ || headOverride_ ||
      trainableHeadRows_ || !normOverrides_.empty() || !indexerOverrides_.empty())
    width = std::max(width, target_.hiddenSize);
  return width ? uint64_t{2} * (SPLASH_TARGET_VERIFY_ROWS + 128u) * width * sizeof(uint16_t) +
                     uint64_t{SPLASH_TARGET_VERIFY_ROWS} * sizeof(uint32_t) : 0;
}

uint64_t PeftAdapter::decodeDenseWorkspaceBytes() const noexcept {
  const bool needed = !denseOverrides_.empty() ||
      std::ranges::any_of(normOverrides_, [](const auto &item) { return item.first.kind == AdapterNorm::PostAttention; }) ||
      std::ranges::any_of(pairs_, [](const PeftPair &pair) { return isDenseFfnProjection(pair.key.projection); });
  return needed ? uint64_t{SPLASH_TARGET_VERIFY_ROWS + 128u} *
      (uint64_t{3} * target_.hiddenSize + target_.intermediateSize +
       std::max(uint64_t{target_.intermediateSize}, uint64_t{2} * target_.hiddenSize)) * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::decodeLogitsBytes() const noexcept {
  const bool needed = vocabularySize_ > target_.vocabularySize || headOverride_ || trainableHeadRows_ ||
      std::ranges::any_of(normOverrides_, [](const auto &item) { return item.first.kind == AdapterNorm::Final; }) ||
      std::ranges::any_of(pairs_, [](const PeftPair &pair) { return pair.key.projection == PeftProjection::OutputHead; });
  return needed ? uint64_t{SPLASH_TARGET_VERIFY_ROWS + 64u} * vocabularySize_ * sizeof(float) : 0;
}

uint64_t PeftAdapter::decodeFloatWorkspaceBytes() const noexcept {
  uint32_t width = 0;
  for (const PeftPair &pair : pairs_)
    if (pair.key.projection == PeftProjection::QsaQuery || pair.key.projection == PeftProjection::QsaKey ||
        pair.key.projection == PeftProjection::AttentionOutput || pair.key.projection == PeftProjection::GdnOutput)
      width = std::max(width, pair.output);
  if (!routerOverrides_.empty() || std::ranges::any_of(pairs_, [](const PeftPair &pair) {
        return pair.key.projection == PeftProjection::Router;
      }))
    width = std::max(width, target_.moeBlockShape().routerWidth());
  return uint64_t{SPLASH_TARGET_VERIFY_ROWS} * width * sizeof(float);
}

uint64_t PeftAdapter::decodeProjectionWorkspaceBytes() const noexcept {
  uint32_t width = 0;
  const auto include = [&](const auto &overrides) {
    for (const auto &[key, tensor] : overrides) {
      (void)key;
      if (tensor->shape.size() == 2)
        width = std::max<uint32_t>(width, std::max(tensor->shape[0], tensor->shape[1]));
    }
  };
  include(flashOverrides_);
  include(attentionInputOverrides_);
  include(gdnInputOverrides_);
  include(outputOverrides_);
  uint64_t bytes = uint64_t{3} * 256u * width * sizeof(uint16_t);
  if (!attentionInputOverrides_.empty() || !gdnInputOverrides_.empty())
    bytes = std::max(bytes, uint64_t{256} * (target_.hiddenSize + target_.packedFullWidth) * sizeof(uint16_t));
  if (!gdnInputOverrides_.empty())
    bytes = std::max(bytes, uint64_t{256} * (target_.hiddenSize + 2 * uint64_t{target_.packedGdnWidth}) *
                                sizeof(uint16_t));
  return bytes;
}

uint64_t PeftAdapter::decodeIndexerWorkspaceBytes() const noexcept {
  uint32_t width = 0;
  for (const auto &[key, tensor] : indexerOverrides_) {
    (void)key;
    if (tensor->shape.size() == 2) width = std::max<uint32_t>(width, tensor->shape[0]);
  }
  if (!indexerOverrides_.empty())
    width = std::max(width, target_.indexerHeadDimension * (target_.indexerHeads + 1));
  return uint64_t{SPLASH_TARGET_VERIFY_ROWS} * width * sizeof(float);
}

uint64_t PeftAdapter::decodeOutputWorkspaceBytes() const noexcept {
  const bool needed = !outputOverrides_.empty() || std::ranges::any_of(pairs_, [](const PeftPair &pair) {
    return pair.key.projection == PeftProjection::AttentionOutput || pair.key.projection == PeftProjection::GdnOutput;
  });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.hiddenSize * sizeof(float) : 0;
}

uint64_t PeftAdapter::decodeInputWorkspaceBytes() const noexcept {
  const bool needed = !routerOverrides_.empty() || !attentionInputOverrides_.empty() || !gdnInputOverrides_.empty() ||
      std::ranges::any_of(pairs_, [](const PeftPair &pair) {
        return pair.key.projection <= PeftProjection::GdnA || pair.key.projection == PeftProjection::Router;
      });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.hiddenSize * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::decodeNormWorkspaceBytes() const noexcept {
  const bool needed = std::ranges::any_of(normOverrides_, [](const auto &item) {
    return item.first.kind == AdapterNorm::PostAttention;
  });
  return needed ? uint64_t{2} * SPLASH_TARGET_VERIFY_ROWS * target_.hiddenSize * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::decodeFullHeadInputBytes() const noexcept {
  return decodeLogitsBytes() ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.hiddenSize * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::decodeFlashInputBytes() const noexcept {
  uint32_t width = 0;
  for (const PeftPair &pair : pairs_)
    if (pair.key.projection >= PeftProjection::HyperAttentionDown &&
        pair.key.projection <= PeftProjection::PleValue)
      width = std::max(width, pair.input);
  for (const auto &[key, tensor] : flashOverrides_) {
    (void)key;
    if (tensor->shape.size() == 2) width = std::max<uint32_t>(width, tensor->shape[1]);
  }
  return uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * width * sizeof(uint16_t);
}

uint64_t PeftAdapter::decodeFlashOutputBytes() const noexcept {
  uint32_t width = 0;
  for (const PeftPair &pair : pairs_)
    if (pair.key.projection >= PeftProjection::HyperAttentionDown &&
        pair.key.projection <= PeftProjection::PleValue)
      width = std::max(width, pair.output);
  for (const auto &[key, tensor] : flashOverrides_) {
    (void)key;
    if (tensor->shape.size() == 2) width = std::max<uint32_t>(width, tensor->shape[0]);
  }
  return uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * width * sizeof(uint16_t);
}

uint64_t PeftAdapter::decodeIndexerInputBytes() const noexcept {
  const bool needed = !indexerOverrides_.empty() || std::ranges::any_of(pairs_, [](const PeftPair &pair) {
    return pair.key.projection == PeftProjection::QsaQuery || pair.key.projection == PeftProjection::QsaKey;
  });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.hiddenSize * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::decodeIndexerKeyBytes() const noexcept {
  const bool needed = indexerOverrides_.contains({0, PeftProjection::QsaKey, 0}) ||
      std::ranges::any_of(indexerOverrides_, [](const auto &item) { return item.first.projection == PeftProjection::QsaKey; }) ||
      std::ranges::any_of(pairs_, [](const PeftPair &pair) { return pair.key.projection == PeftProjection::QsaKey; });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.indexerHeadDimension * sizeof(float) : 0;
}

uint64_t PeftAdapter::decodeFinalHiddenBytes() const noexcept {
  const bool needed = std::ranges::any_of(normOverrides_, [](const auto &item) {
    return item.first.kind == AdapterNorm::Final;
  });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.hiddenSize * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::decodeResidualBytes() const noexcept {
  const bool needed = !denseOverrides_.empty() || std::ranges::any_of(normOverrides_, [](const auto &item) {
    return item.first.kind == AdapterNorm::PostAttention;
  }) || std::ranges::any_of(pairs_, [](const PeftPair &pair) { return isDenseFfnProjection(pair.key.projection); });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.hiddenSize * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::decodeEmbeddingTokenBytes() const noexcept {
  const bool needed = embeddingOverride_ || trainableTokenRows_ || std::ranges::any_of(pairs_, [](const PeftPair &pair) {
    return pair.key.projection == PeftProjection::TokenEmbedding;
  });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * sizeof(uint32_t) : 0;
}

uint64_t PeftAdapter::decodeEmbeddingOutputBytes() const noexcept {
  const bool needed = embeddingOverride_ || trainableTokenRows_ || std::ranges::any_of(pairs_, [](const PeftPair &pair) {
    return pair.key.projection == PeftProjection::TokenEmbedding;
  });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.hiddenSize * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::prefillNormOutputBytes() const noexcept {
  const bool needed = std::ranges::any_of(normOverrides_, [](const auto &item) {
    return item.first.kind == AdapterNorm::PostAttention;
  });
  return needed ? uint64_t{SPLASH_PREFILL_TOKEN_BUDGET} * target_.hiddenSize * sizeof(uint16_t) : 0;
}

uint64_t PeftAdapter::estimatedResidentBytes() const {
  // Metal's allocatedSize may round a requested buffer beyond its length.
  // Reserve each buffer at 64 KiB granularity; reject any unexpected larger
  // allocation before publishing its view to the engine.
  const auto reserve = [](uint64_t bytes) {
    constexpr uint64_t unit = 64 * 1024;
    if (bytes > std::numeric_limits<uint64_t>::max() - (unit - 1))
      invalid("adapter allocation size overflow");
    return (bytes + unit - 1) & ~(unit - 1);
  };
  uint64_t total = 0, layerBytes = 0;
  uint32_t layer = std::numeric_limits<uint32_t>::max(), maxRank = 0;
  bool expert = false;
  const auto add = [&](uint64_t bytes) {
    if (bytes > std::numeric_limits<uint64_t>::max() - total)
      invalid("adapter resident size overflow");
    total += bytes;
  };
  const auto finishLayer = [&] {
    if (!layerBytes) return;
    add(reserve(layerBytes));
    if (expert)
      add(reserve(uint64_t{3} * (expertCount_ + sharedSlices_) * sizeof(LoRAExpertEntry)));
    layerBytes = 0;
    expert = false;
  };
  for (const PeftPair &pair : pairs_) {
    if (pair.key.layer != layer) {
      finishLayer();
      layer = pair.key.layer;
    }
    for (uint64_t bytes : {pair.a ? adapterFactorBytes(*pair.a) : uint64_t{0},
                           pair.b ? adapterFactorBytes(*pair.b) : uint64_t{0},
                           pair.loraBias ? adapterFactorBytes(*pair.loraBias) : uint64_t{0},
                           pair.baseBias ? adapterFactorBytes(*pair.baseBias) : uint64_t{0},
                           pair.magnitude ? uint64_t{pair.embeddingDoraPerToken ? pair.input : pair.output} * sizeof(float) : uint64_t{0}}) {
      if (bytes > std::numeric_limits<uint64_t>::max() - 255)
        invalid("adapter layer size overflow");
      const uint64_t aligned = (bytes + 255) & ~uint64_t{255};
      if (aligned > std::numeric_limits<uint64_t>::max() - layerBytes)
        invalid("adapter layer size overflow");
      layerBytes += aligned;
    }
    if (adapterPairNeedsScratch(pair)) maxRank = std::max(maxRank, pair.rank);
    switch (pair.key.projection) {
      case PeftProjection::ExpertGate: case PeftProjection::ExpertUp: case PeftProjection::ExpertDown:
      case PeftProjection::ExpertGateUp:
      case PeftProjection::SharedGate: case PeftProjection::SharedUp: case PeftProjection::SharedDown:
        expert = true;
        break;
      default: break;
    }
  }
  finishLayer();
  if (embeddingOverride_) add(reserve(embeddingPackedFormat_ != GGUF_FMT_COUNT ?
                                      embeddingOverride_->bytes : adapterFactorBytes(*embeddingOverride_)));
  if (headOverride_) add(reserve(headPackedFormat_ != GGUF_FMT_COUNT ?
                                 headOverride_->bytes : adapterFactorBytes(*headOverride_)));
  for (const auto &[layer, tensor] : routerOverrides_) {
    (void)layer;
    add(reserve(tensor->dtype == "F16" ? uint64_t{target_.experts} * target_.hiddenSize * 4 :
                adapterFactorBytes(*tensor)));
  }
  for (const auto &[key, tensor] : indexerOverrides_) {
    (void)key;
    add(reserve(tensor->dtype == "F16" ? tensor->shape[0] * tensor->shape[1] * 4 :
                adapterFactorBytes(*tensor)));
  }
  for (const auto &[key, tensor] : denseOverrides_) {
    add(reserve(tensor->dtype == "F16" ? tensor->shape[0] * tensor->shape[1] * 4 :
                densePackedFormat(key) != GGUF_FMT_COUNT ? tensor->bytes :
                adapterFactorBytes(*tensor)));
  }
  for (auto first = expertOverrides_.begin(); first != expertOverrides_.end();) {
    const uint32_t layer = first->first.layer;
    uint64_t bytes = 0;
    while (first != expertOverrides_.end() && first->first.layer == layer) {
      const uint64_t length = expertPackedFormat(first->first) == GGUF_FMT_COUNT ?
          adapterFactorBytes(*first->second) : first->second->bytes;
      if (length > std::numeric_limits<uint64_t>::max() - 255 - bytes)
        invalid("adapter full expert layer size overflow");
      bytes += (length + 255) & ~uint64_t{255};
      ++first;
    }
    add(reserve(bytes));
    add(reserve(uint64_t{3} * (expertCount_ + sharedSlices_) * sizeof(MoeFullExpertEntry)));
  }
  for (const auto &[key, tensor] : outputOverrides_) {
    add(reserve(tensor->dtype == "F16" ? tensor->shape[0] * tensor->shape[1] * 4 :
                outputPackedFormat(key) != GGUF_FMT_COUNT ? tensor->bytes :
                adapterFactorBytes(*tensor)));
  }
  for (const auto &[key, tensor] : attentionInputOverrides_) {
    add(reserve(tensor->dtype == "F16" ? tensor->shape[0] * tensor->shape[1] * 4 :
                attentionInputPackedFormat(key) != GGUF_FMT_COUNT ? tensor->bytes :
                adapterFactorBytes(*tensor)));
  }
  for (const auto &[key, tensor] : gdnInputOverrides_) {
    const uint64_t rows = key.projection == PeftProjection::GdnB ||
                                  key.projection == PeftProjection::GdnA ?
                              (tensor->shape[0] + 63) / 64 * 64 : tensor->shape[0];
    const uint32_t format = gdnInputPackedFormat(key);
    add(reserve(tensor->dtype == "F16" ? rows * tensor->shape[1] * 4 :
                format != GGUF_FMT_COUNT ? rows * ops::QuantizedSegment::rowBytes(
                    format, static_cast<uint32_t>(tensor->shape[1])) :
                rows * tensor->shape[1] * (tensor->dtype == "F32" ? 4 : 2)));
  }
  for (const auto &[key, tensor] : flashOverrides_) {
    add(reserve(tensor->dtype == "F16" ? tensor->shape[0] * tensor->shape[1] * 4 :
                flashPackedFormat(key) != GGUF_FMT_COUNT ? tensor->bytes :
                adapterFactorBytes(*tensor)));
  }
  if (trainableTokenRows_) {
    add(reserve(adapterFactorBytes(*trainableTokenRows_)));
    add(reserve(trainableTokenIndices_.size() * sizeof(uint32_t) * 2));
  }
  if (trainableHeadRows_) {
    add(reserve(adapterFactorBytes(*trainableHeadRows_)));
    add(reserve(trainableHeadIndices_.size() * sizeof(uint32_t) * 2));
  }
  if (!normOverrides_.empty()) {
    uint64_t bytes = 0;
    for (const auto &[key, tensor] : normOverrides_) {
      (void)key;
      const uint64_t length = (uint64_t{tensor->shape[0]} * sizeof(float) + 255) & ~uint64_t{255};
      if (length > std::numeric_limits<uint64_t>::max() - bytes)
        invalid("adapter norm resident size overflow");
      bytes += length;
    }
    add(reserve(bytes));
  }
  if (!vectorOverrides_.empty()) {
    uint64_t bytes = 0;
    for (const auto &[key, tensor] : vectorOverrides_) {
      const uint64_t length = (uint64_t{tensor->shape[0]} * adapterVectorElementBytes(key.kind) + 255) &
                              ~uint64_t{255};
      if (length > std::numeric_limits<uint64_t>::max() - bytes)
        invalid("adapter vector resident size overflow");
      bytes += length;
    }
    add(reserve(bytes));
  }
  for (const PeftPair &pair : pairs_)
    if (pair.key.projection == PeftProjection::SharedScalarGate)
      add(reserve(uint64_t{pair.input} * sizeof(float)));
  if (!visionOverrides_.empty()) {
    uint64_t bytes = 0;
    for (const auto &[key, tensor] : visionOverrides_) {
      const uint64_t elements = visionSavedPhysicalElements(key, *tensor, *vision_);
      const uint64_t length = (elements * sizeof(uint16_t) + 255) & ~uint64_t{255};
      if (length > std::numeric_limits<uint64_t>::max() - bytes)
        invalid("saved vision tensor resident size overflow");
      bytes += length;
    }
    add(reserve(bytes));
  }
  add(reserve(uint64_t{scratchRows_} * maxRank * sizeof(float) * adapterScratchPlanes(pairs_)));
  add(reserve(densePrefillWorkspaceBytes()));
  add(reserve(fullExpertWorkspaceBytes()));
  add(reserve(decodeWorkspaceBytes()));
  add(reserve(decodeDenseWorkspaceBytes()));
  add(reserve(decodeFloatWorkspaceBytes()));
  add(reserve(decodeProjectionWorkspaceBytes()));
  add(reserve(decodeIndexerWorkspaceBytes()));
  add(reserve(decodeOutputWorkspaceBytes()));
  add(reserve(decodeInputWorkspaceBytes()));
  add(reserve(decodeNormWorkspaceBytes()));
  add(reserve(decodeFullHeadInputBytes()));
  add(reserve(decodeFlashInputBytes()));
  add(reserve(decodeFlashOutputBytes()));
  add(reserve(decodeIndexerInputBytes()));
  add(reserve(decodeIndexerKeyBytes()));
  add(reserve(decodeFinalHiddenBytes()));
  add(reserve(decodeResidualBytes()));
  add(reserve(decodeEmbeddingTokenBytes()));
  add(reserve(decodeEmbeddingOutputBytes()));
  add(reserve(prefillNormOutputBytes()));
  add(reserve(decodeLogitsBytes()));
  add(reserve(decodeLogitsBytes()));
  return total;
}

void PeftAdapter::checkUnchanged() const {
  if (bindingDigest_.empty()) {
    std::error_code error;
    const auto status = std::filesystem::symlink_status(bindingPath_, error);
    if ((error && error != std::errc::no_such_file_or_directory) || std::filesystem::exists(status))
      invalid("splash_base_binding.json changed while loaded");
  } else {
    NSData *binding = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:bindingPath_.c_str()]];
    if (!binding || weightDigest(std::span<const uint8_t>(static_cast<const uint8_t *>(binding.bytes), binding.length)) !=
                        bindingDigest_)
      invalid("splash_base_binding.json changed while loaded");
  }
  if (gguf_) {
    try {
      gguf_->checkUnchanged();
    } catch (const std::runtime_error &error) {
      invalid(error.what());
    }
    const WeightSource &source = gguf_->file().source();
    struct stat opened{}, current{};
    if (fstat(source.descriptor(), &opened) || stat(source.path().c_str(), &current) ||
        opened.st_dev != current.st_dev || opened.st_ino != current.st_ino)
      invalid("GGUF adapter was replaced while loaded");
    return;
  }
  try {
    checkpoint_->checkUnchanged();
    checkpoint_->checkFileIdentities();
  } catch (const std::runtime_error &error) {
    // The native registry recognizes WeightStoreError as changed source and
    // creates a new version instead of reusing this GPU view.
    invalid(error.what());
  }
  validateAdapterIndex(directory_, *checkpoint_);
  const auto configPath = directory_ / "adapter_config.json";
  NSData *config = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:configPath.c_str()]];
  if (!config || weightDigest(std::span<const uint8_t>(static_cast<const uint8_t *>(config.bytes), config.length)) !=
                     configDigest_)
    invalid("adapter_config.json changed while loaded");
  if (checkPackageAssets(directory_, "adapter") != tokenizerAssetDigests_)
    invalid("tokenizer assets changed while loaded");
}

} // namespace splash::model
