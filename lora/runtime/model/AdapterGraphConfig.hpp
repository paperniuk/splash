#pragma once

// Included by PeftAdapter.mm. Compare declared graph semantics with the
// immutable source configuration captured when the registry was constructed.
#include "model/QwenHybridLayout.hpp"
#include "model/WeightStore.hpp"
#import <Foundation/Foundation.h>
#include <filesystem>
#include <functional>
#include <string_view>

namespace splash::model {
inline void validateAdapterGraphConfig(const std::filesystem::path &directory,
                                       const QwenTargetDimensions &target,
                                       uint32_t vocabularySize,
                                       std::string_view baseJSON) {
  const auto path = directory / "config.json";
  if (!std::filesystem::exists(path)) return;
  auto parse = [](NSData *data) -> NSDictionary * {
    id object = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr] : nil;
    if (![object isKindOfClass:[NSDictionary class]])
      throw WeightStoreError("adapter graph config must be a JSON object");
    return object;
  };
  NSDictionary *declared = parse([NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]]);
  NSDictionary *base = baseJSON.empty() ? nil : parse([NSData dataWithBytes:baseJSON.data() length:baseJSON.size()]);
  NSSet *ignored = [NSSet setWithArray:@[@"_name_or_path", @"transformers_version", @"torch_dtype", @"dtype", @"quantization_config", @"quantization"]];
  NSDictionary *known = @{@"hidden_size": @(target.hiddenSize), @"num_hidden_layers": @(target.layers),
    @"num_attention_heads": @(target.attentionQueryHeads), @"num_key_value_heads": @(target.attentionKvHeads),
    @"head_dim": @(target.attentionHeadDimension), @"max_position_embeddings": @(target.nativeContextTokens),
    @"vocab_size": @(vocabularySize), @"rope_theta": @(target.rotaryTheta), @"hidden_act": @"silu",
    @"attention_bias": @(false), @"tie_word_embeddings": @(false),
    @"attn_output_gate": @(target.attentionGate), @"intermediate_size": @(target.intermediateSize),
    @"partial_rotary_factor": @(target.attentionHeadDimension ? (2.0 * target.rotaryPairs / target.attentionHeadDimension) : 0.0),
    @"num_experts": @(target.experts), @"num_experts_per_tok": @(target.expertsPerToken)};
  std::function<void(NSDictionary *, NSDictionary *, NSString *)> compare;
  compare = [&](NSDictionary *candidate, NSDictionary *installed, NSString *prefix) {
    const bool textLevel = [prefix isEqualToString:@"config"] ||
                           [prefix isEqualToString:@"config.text_config"];
    const bool ropeLevel = [prefix isEqualToString:@"config.rope_parameters"] ||
                           [prefix isEqualToString:@"config.text_config.rope_parameters"];
    for (NSString *key in candidate) {
      if (textLevel && [ignored containsObject:key]) continue;
      id value = candidate[key];
      NSString *name = [prefix stringByAppendingFormat:@".%@", key];
      id expected = installed[key];
      if ([prefix isEqualToString:@"config"] && !expected &&
          [installed[@"text_config"] isKindOfClass:[NSDictionary class]])
        expected = installed[@"text_config"][key];
      if ([prefix isEqualToString:@"config"] && [key isEqualToString:@"text_config"] && !expected)
        expected = installed;
      // Transformers accepts both names for the default RoPE type.
      if (ropeLevel && !expected && [key isEqualToString:@"type"]) expected = installed[@"rope_type"];
      if (ropeLevel && !expected && [key isEqualToString:@"rope_type"]) expected = installed[@"type"];
      if (textLevel && [key isEqualToString:@"vocab_size"]) expected = @(vocabularySize);
      if (!expected && (textLevel || (ropeLevel &&
          ([key isEqualToString:@"rope_theta"] || [key isEqualToString:@"partial_rotary_factor"]))))
        expected = known[key];
      if (ropeLevel && !expected && ([key isEqualToString:@"rope_type"] || [key isEqualToString:@"type"])) expected = @"default";
      if ([value isKindOfClass:[NSDictionary class]]) {
        if (!expected && ![key isEqualToString:@"text_config"] && ![key isEqualToString:@"rope_parameters"])
          throw WeightStoreError(std::string("adapter graph config cannot be validated: ") + name.UTF8String);
        if (expected && ![expected isKindOfClass:[NSDictionary class]])
          throw WeightStoreError(std::string("adapter graph config differs: ") + name.UTF8String);
        compare(value, expected, name);
      } else if (!expected || ![value isEqual:expected]) {
        throw WeightStoreError(std::string("adapter graph config differs or cannot be validated: ") + name.UTF8String);
      }
    }
  };
  compare(declared, base, @"config");
}
} // namespace splash::model
