#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "model/PeftAdapter.hpp"
#include "model/AdapterPreparationBudget.hpp"
#include "model/Qwen3_8.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightStore.hpp"
#include "model/GgufFile.hpp"

#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace splash::model;
using splash::test::rejects;
using splash::test::require;
namespace {
void shard(const std::filesystem::path &path, std::string_view header, size_t bytes = 16) {
  const uint64_t length = header.size();
  std::vector<uint8_t> file(sizeof length);
  std::memcpy(file.data(), &length, sizeof length);
  file.insert(file.end(), header.begin(), header.end());
  for (size_t i = 0; i < bytes; ++i) file.push_back(static_cast<uint8_t>(i + 1));
  splash::test::writeFile(path, file);
}
constexpr auto valid = R"({"a":{"dtype":"U32","shape":[2,2],"data_offsets":[0,16]}})";

void peftShard(const std::filesystem::path &path, bool baseBias = false) {
  constexpr uint64_t aBytes = 5120 * 4, bBytes = 17408 * 4, biasBytes = 17408 * 4;
  const std::string module = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
  const std::string header =
      "{\"" + module + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,5120],\"data_offsets\":[0," +
      std::to_string(aBytes) + "]},\"" + module +
      "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[17408,1],\"data_offsets\":[" +
      std::to_string(aBytes) + "," + std::to_string(aBytes + bBytes) + "]}" +
      (baseBias ? ",\"" + module + "base_layer.bias\":{\"dtype\":\"F32\",\"shape\":[17408],\"data_offsets\":[" +
                  std::to_string(aBytes + bBytes) + "," + std::to_string(aBytes + bBytes + biasBytes) + "]}" : "") + "}";
  const uint64_t length = header.size();
  std::vector<uint8_t> file(sizeof length);
  std::memcpy(file.data(), &length, sizeof length);
  file.insert(file.end(), header.begin(), header.end());
  file.resize(file.size() + aBytes + bBytes + (baseBias ? biasBytes : 0));
  splash::test::writeFile(path, file);
}
void mlxDoraShard(const std::filesystem::path &path, bool magnitude = true) {
  constexpr uint64_t aBytes = 5120 * 4, bBytes = 17408 * 4, mBytes = 17408 * 4;
  const std::string module = "model.layers.0.mlp.gate_proj.";
  const std::string header =
      "{\"" + module + "lora_a\":{\"dtype\":\"F32\",\"shape\":[5120,1],\"data_offsets\":[0," +
      std::to_string(aBytes) + "]},\"" + module +
      "lora_b\":{\"dtype\":\"F32\",\"shape\":[1,17408],\"data_offsets\":[" +
      std::to_string(aBytes) + "," + std::to_string(aBytes + bBytes) + "]}" +
      (magnitude ? ",\"" + module + "m\":{\"dtype\":\"F32\",\"shape\":[17408],\"data_offsets\":[" +
                   std::to_string(aBytes + bBytes) + "," + std::to_string(aBytes + bBytes + mBytes) + "]}" : "") + "}";
  const uint64_t length = header.size();
  std::vector<uint8_t> file(sizeof length);
  std::memcpy(file.data(), &length, sizeof length);
  file.insert(file.end(), header.begin(), header.end());
  file.resize(file.size() + aBytes + bBytes + (magnitude ? mBytes : 0));
  splash::test::writeFile(path, file);
}
}
int main() {
  try {
    const splash::test::TemporaryDirectory directory("splash-safetensors-checkpoint");
    const std::filesystem::path &root = directory.path();
    shard(root / "model.safetensors", valid);
    SafetensorsCheckpoint source(root);
    require(source.tensorNames() == std::vector<std::string>{"a"}, "tensor enumeration changed");
    require(source.require("a").shape == std::vector<uint64_t>({2, 2}), "shape changed");
    std::array<uint8_t, 4> data{};
    source.require("a").read(7, data);
    require(data == std::array<uint8_t, 4>{8, 9, 10, 11}, "bounded slice differs");
    rejects([&] { source.require("a").read(14, data); }, "source tensor read is out of bounds",
            "out-of-bounds read accepted");
    rejects([&] { (void)source.require("missing"); }, "missing source tensor: missing", "missing tensor accepted");
    // Rewriting a shard in place, even with the same content, writes the
    // file the checkpoint holds.
    shard(root / "model.safetensors", valid);
    rejects([&] { source.checkUnchanged(); }, "written while the model is loaded", "written source accepted");
    SafetensorsCheckpoint stable(root);
    shard(root / "extra.safetensors", valid);
    rejects([&] { stable.checkUnchanged(); }, "safetensors shard set changed while loaded",
            "added shard did not change the checkpoint");
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "duplicate source tensor: a",
            "duplicate tensor accepted");
    std::filesystem::remove(root / "extra.safetensors");
    shard(root / "replacement.safetensors", valid);
    std::filesystem::rename(root / "replacement.safetensors", root / "model.safetensors");
    rejects([&] { stable.checkFileIdentities(); }, "safetensors shard was replaced while loaded",
            "a replaced shard path reused the old adapter snapshot");
    {
      namespace gguf = splash::test::gguf;
      const auto adapter = root / "alora.gguf";
      const std::string fingerprint(64, 'a');
      splash::test::writeFile(adapter.string() + ".splash-base.json",
                              "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      const std::vector<gguf::Key> keys{
          gguf::stringKey("general.type", "adapter"),
          gguf::stringKey("adapter.type", "lora"),
          gguf::stringKey("general.architecture", "qwen35"),
          gguf::float32Key("adapter.lora.alpha", 1.0F),
          gguf::int32ArrayKey("adapter.alora.invocation_tokens", {7, 8})};
      const std::vector<gguf::Tensor> tensors{
          {"blk.3.attn_output.weight.lora_a", {6144, 1}, ggml::kF32,
           gguf::Bytes(6144 * sizeof(float))},
          {"blk.3.attn_output.weight.lora_b", {1, 5120}, ggml::kF32,
           gguf::Bytes(5120 * sizeof(float))}};
      splash::test::writeFile(adapter, gguf::file(keys, tensors));
      const PeftAdapter loaded(adapter, Qwen3_8Layout{}, fingerprint);
      require(loaded.invocationTokens() == std::vector<uint32_t>({7, 8}),
              "GGUF aLoRA invocation tokens were not imported");
      const auto originalTime = std::filesystem::last_write_time(adapter);
      auto rewritten = gguf::file(keys, tensors);
      rewritten.back() ^= 1;
      splash::test::writeFile(adapter, rewritten);
      std::filesystem::last_write_time(adapter, originalTime);
      try {
        loaded.checkUnchanged();
        throw std::runtime_error("in-place GGUF rewrite was accepted");
      } catch (const WeightStoreError &) {
      }
      const PeftAdapter changedAdapter(adapter, Qwen3_8Layout{}, fingerprint);
      require(loaded.versionId() != changedAdapter.versionId(),
              "preserved-mtime GGUF rewrite kept the old version");
      const auto badBiasAdapter = root / "bad-layer.gguf";
      splash::test::writeFile(badBiasAdapter.string() + ".splash-base.json",
                              "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      const std::vector<gguf::Tensor> badBias{
          {"blk.4294967296.attn_output.bias", {5120}, ggml::kF32, gguf::Bytes(5120 * sizeof(float))}};
      splash::test::writeFile(badBiasAdapter, gguf::file(keys, badBias));
      rejects([&] { PeftAdapter invalid(badBiasAdapter, Qwen3_8Layout{}, fingerprint); },
              "GGUF bias layer is out of range", "wrapped GGUF bias layer was accepted");
      const auto embeddingAdapter = root / "q8-embedding.gguf";
      splash::test::writeFile(embeddingAdapter.string() + ".splash-base.json",
                              "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      const std::vector<gguf::Key> embeddingKeys{
          gguf::stringKey("general.type", "adapter"),
          gguf::stringKey("adapter.type", "lora"),
          gguf::stringKey("general.architecture", "qwen35"),
          gguf::float32Key("adapter.lora.alpha", 1.0F)};
      const std::vector<gguf::Tensor> embeddingTensors{
          {"token_embd.weight.lora_a", {248320, 1}, ggml::kQ8_0,
           gguf::Bytes(248320 / 32 * 34)},
          {"token_embd.weight.lora_b", {1, 5120}, ggml::kF32,
           gguf::Bytes(5120 * sizeof(float))}};
      splash::test::writeFile(embeddingAdapter, gguf::file(embeddingKeys, embeddingTensors));
      const PeftAdapter quantized(embeddingAdapter, Qwen3_8Layout{}, fingerprint);
      require(quantized.pairs().size() == 1 &&
              quantized.pairs().front().key.projection == PeftProjection::TokenEmbedding &&
              quantized.pairs().front().transposeA,
              "GGUF Q8_0 embedding LoRA did not import its transposed factor");
      const auto headAdapter = root / "q8-head.gguf";
      splash::test::writeFile(headAdapter.string() + ".splash-base.json",
                              "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      const std::vector<gguf::Key> headKeys{
          gguf::stringKey("general.type", "adapter"),
          gguf::stringKey("adapter.type", "lora"),
          gguf::stringKey("general.architecture", "qwen35"),
          gguf::float32Key("adapter.lora.alpha", 32.0F)};
      const std::vector<gguf::Tensor> headTensors{
          {"output.weight.lora_a", {32, 32}, ggml::kQ8_0, gguf::Bytes(32 * 34)},
          {"output.weight.lora_b", {32, 32}, ggml::kQ8_0, gguf::Bytes(32 * 34)}};
      splash::test::writeFile(headAdapter, gguf::file(headKeys, headTensors));
      QwenTargetDimensions tinyHead;
      tinyHead.layers = 1;
      tinyHead.hiddenSize = 32;
      tinyHead.vocabularySize = 32;
      const PeftAdapter quantizedHead(headAdapter, tinyHead, fingerprint);
      require(quantizedHead.pairs().size() == 1 &&
              quantizedHead.pairs().front().key.projection == PeftProjection::OutputHead &&
              adapterFactorBytes(*quantizedHead.pairs().front().b) == 32 * 32 * sizeof(float),
              "GGUF Q8_0 output-head LoRA did not import its F32 resident factor");
    }
    {
      namespace gguf = splash::test::gguf;
      const auto path = root / "loop.gguf";
      const std::string fingerprint(64, 'b');
      splash::test::writeFile(path.string() + ".splash-base.json",
                              "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      const std::vector<gguf::Key> keys{
          gguf::stringKey("general.type", "adapter"),
          gguf::stringKey("adapter.type", "lora"),
          gguf::stringKey("general.architecture", "qwen4exp"),
          gguf::float32Key("adapter.lora.alpha", 1.0F)};
      QwenTargetDimensions target;
      target.layers = 40;
      target.hiddenSize = target.vocabularySize = target.attentionWidth = 32;
      target.fullAttentionPeriod = 1;
      target.hyperConnections = 1;
      const auto tensors = [](uint32_t layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".attn_output.weight.lora_";
        return std::vector<gguf::Tensor>{
            {prefix + "a", {32, 1}, ggml::kF32, gguf::Bytes(32 * sizeof(float))},
            {prefix + "b", {1, 32}, ggml::kF32, gguf::Bytes(32 * sizeof(float))},
            {"output.weight.lora_a", {32, 1}, ggml::kF32, gguf::Bytes(32 * sizeof(float))},
            {"output.weight.lora_b", {1, 32}, ggml::kF32, gguf::Bytes(32 * sizeof(float))}};
      };
      splash::test::writeFile(path, gguf::file(keys, tensors(3)));
      const PeftAdapter validLoop(path, target, fingerprint, {}, {}, {}, 4);
      require(validLoop.find({3, PeftProjection::AttentionOutput, 0}) &&
              validLoop.find({40, PeftProjection::OutputHead, 0}),
              "looped target lost its physical layer or runtime global sentinel");
      splash::test::writeFile(path, gguf::file(keys, tensors(4)));
      rejects([&] { PeftAdapter invalidLoop(path, target, fingerprint, {}, {}, {}, 4); },
              "GGUF layer index is out of range", "phantom loop application layer was accepted");
      target.ffnKind = QwenFfnKind::SparseMoe;
      target.experts = 2;
      target.expertsPerToken = 1;
      target.expertIntermediateSize = 32;
      for (bool fusedFactor : {false, true}) {
        const std::string full = fusedFactor ? "ffn_gate_exps" : "ffn_gate_up_exps";
        const std::string factor = fusedFactor ? "ffn_gate_up_exps" : "ffn_gate_exps";
        const uint32_t fullRows = fusedFactor ? 32 : 64;
        const uint32_t factorRows = fusedFactor ? 64 : 32;
        const std::vector<gguf::Tensor> conflict{
            {"blk.0." + full + ".weight", {32, fullRows, 2}, ggml::kF32,
             gguf::Bytes(32 * fullRows * 2 * sizeof(float))},
            {"blk.0." + factor + ".weight.lora_a", {32, 1, 2}, ggml::kF32,
             gguf::Bytes(32 * 2 * sizeof(float))},
            {"blk.0." + factor + ".weight.lora_b", {1, factorRows, 2}, ggml::kF32,
             gguf::Bytes(factorRows * 2 * sizeof(float))}};
        splash::test::writeFile(path, gguf::file(keys, conflict));
        rejects([&] { PeftAdapter invalidConflict(path, target, fingerprint, {}, {}, {}, 4); },
                "GGUF full expert conflicts", "overlapping fused and separate expert weights accepted");
      }
    }
    {
      const auto path = root / "q8-factor.bin";
      std::vector<uint8_t> blocks(2 * 34);
      for (uint32_t block = 0; block < 2; ++block) {
        blocks[block * 34] = 0;
        blocks[block * 34 + 1] = 0x3c; // F16 scale 1
        for (uint32_t value = 0; value < 32; ++value)
          blocks[block * 34 + 2 + value] = static_cast<uint8_t>(block * 32 + value);
      }
      splash::test::writeFile(path, blocks);
      WeightSource source(path);
      const SourceTensor tensor{&source, "Q8_0", {2, 32}, 0, blocks.size()};
      std::vector<uint8_t> transposed(adapterFactorBytes(tensor));
      readAdapterFactor(tensor, true, transposed);
      const auto *values = reinterpret_cast<const float *>(transposed.data());
      for (uint32_t column = 0; column < 32; ++column)
        require(values[column * 2] == float(column) && values[column * 2 + 1] == float(column + 32),
                "transposed Q8_0 adapter factor changed its logical rows");
    }
    {
      for (const auto &[type, bits, width] :
           std::initializer_list<std::tuple<std::string_view, uint32_t, size_t>>{
               {"F32", 0x7f800001u, 4}, {"F16", 0x7c00u, 2}, {"BF16", 0xff80u, 2}}) {
        const auto path = root / (std::string(type) + "-nonfinite.bin");
        std::vector<uint8_t> bytes(4 * width);
        std::memcpy(bytes.data() + width, &bits, width);
        splash::test::writeFile(path, bytes);
        WeightSource weights(path);
        const SourceTensor tensor{&weights, std::string(type), {2, 2}, 0, bytes.size()};
        std::vector<uint8_t> result(bytes.size());
        for (bool transpose : {false, true})
          rejects([&] { readAdapterFactor(tensor, transpose, result); }, "non-finite",
                  "non-finite factor was accepted");
        rejects([&] { readFlatPeftExpertB(tensor, 2, 1, 2, result); }, "non-finite",
                "non-finite packed expert factor was accepted");
      }
    }
    {
      AdapterPreparationBudget budget;
      budget.add(100, 20, false);
      budget.add(200, 50, false);
      budget.add(400, 30, true); // streamed expert flushes the accumulated graph
      budget.add(250, 10, false);
      budget.nextLayer();
      budget.add(500, 80, false);
      require(budget.peak(1000) == 1780,
              "adapter preparation peak missed graph lifetime or host scratch");
      rejects([&] { static_cast<void>(budget.peak(UINT64_MAX)); },
              "adapter preparation size overflow", "adapter peak overflow was accepted");
    }
    {
      // Cross the staging-chunk boundary and check the exact permutation for
      // both PEFT element widths, including nonuniform element bit patterns.
      constexpr uint32_t outputs = 67, rank = 37, experts = 17;
      for (const auto &[type, element] : std::initializer_list<std::pair<std::string_view, uint32_t>>{
               {"BF16", 2}, {"F16", 2}, {"F32", 4}}) {
        const auto path = root / (std::string(type) + "-packed-b.bin");
        std::vector<uint8_t> source(uint64_t{outputs} * rank * experts * element);
        for (size_t i = 0; i < source.size(); i += element)
          source[i] = static_cast<uint8_t>((i * 29 + i / 7) % 251);
        splash::test::writeFile(path, source);
        WeightSource weights(path);
        const SourceTensor tensor{&weights, std::string(type), {outputs, uint64_t{rank} * experts}, 0, source.size()};
        std::vector<uint8_t> result(source.size());
        readFlatPeftExpertB(tensor, outputs, rank, experts, result);
        for (uint32_t e = 0; e < experts; ++e)
          for (uint32_t o = 0; o < outputs; ++o)
            for (uint32_t r = 0; r < rank; ++r) {
              const size_t from = ((uint64_t{o} * rank + r) * experts + e) * element;
              const size_t to = ((uint64_t{e} * outputs + o) * rank + r) * element;
              require(std::memcmp(source.data() + from, result.data() + to, element) == 0,
                      "packed PEFT expert factor permutation changed bits");
            }
        rejects([&] { readFlatPeftExpertB(tensor, outputs, rank, experts + 1, result); },
                "packed PEFT expert B shape or destination differs", "invalid packed PEFT shape was accepted");
      }
    }
    for (const auto &[header, error] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
             {R"({"a":{"dtype":"U32","shape":[2,2],"data_offsets":[0,15]}})", "safetensors data range is invalid"},
             {R"({"a":{"dtype":"U32","shape":[2,2],"data_offsets":[1,17]}})", "safetensors data range is invalid"},
             {R"({"a":{"dtype":"U32","shape":[true,4],"data_offsets":[0,16]}})",
              "safetensors metadata requires an integer"},
             {R"({"a":{"dtype":"U32","shape":[1,1,1,1,1,1,1,1,4],"data_offsets":[0,16]}})",
              "source tensor metadata exceeds bounds"},
             {R"({"a":{"dtype":"U32","shape":[4503599627370496,4096],"data_offsets":[0,16]}})",
              "source tensor size overflows"},
             {R"({"a":{"dtype":"U32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"U32","shape":[2],"data_offsets":[8,16]}})",
              "overlapping source tensors"},
             {R"({"a":{"dtype":"FP4","shape":[4],"data_offsets":[0,16]}})", "unsupported safetensors dtype: FP4"}}) {
      shard(root / "model.safetensors", header);
      rejects([&] { SafetensorsCheckpoint invalid(root); }, error,
              "malformed tensor accepted: " + std::string(header));
    }
    shard(root / "model.safetensors", valid, 8);
    rejects([&] { SafetensorsCheckpoint invalid(root); }, "safetensors data range is invalid",
            "truncated tensor accepted");
    // A part of an installed model that is absent, or holds no shard, is a
    // weight error that names its directory, never the filesystem's.
    std::filesystem::create_directories(root / "empty");
    for (const auto &[part, error] : std::initializer_list<std::pair<std::filesystem::path, std::string>>{
             {root / "vision", "no safetensors weights in " + (root / "vision").string() + ": "},
             {root / "empty", "no safetensors weights in " + (root / "empty").string()}}) {
      try {
        SafetensorsCheckpoint missing(part);
        throw std::runtime_error("a source without shards was read: " + part.string());
      } catch (const WeightStoreError &refused) {
        require(std::string_view(refused.what()).find(error) != std::string_view::npos,
                "a source without shards was refused as \"" + std::string(refused.what()) + "\"");
      }
    }

    // The adapter registry can reload a directory after a writer changes a
    // shard in place, because its source check reports WeightStoreError.
    const splash::test::TemporaryDirectory adapterDirectory("splash-peft-source-refresh");
    const auto adapterPath = adapterDirectory.path();
    const std::string fingerprint(64, 'a');
    splash::test::writeFile(adapterPath / "splash_base_binding.json",
                            "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","base_model_name_or_path":"Qwen3.8-27B","target_modules":["gate_proj"],"r":1,"lora_alpha":1})");
    const auto weightsPath = adapterPath / "adapter_model.safetensors";
    peftShard(weightsPath);
    {
      const std::string settings = R"("peft_type":"LORA","r":1,"lora_alpha":1)";
      const auto checkConfig = [&](const std::string &selectors, std::string_view diagnostic) {
        splash::test::writeFile(adapterPath / "adapter_config.json", "{" + settings + "," + selectors + "}");
        rejects([&] { PeftAdapter invalid(adapterPath, Qwen3_8Layout{}, fingerprint); },
                diagnostic, "contradictory PEFT selector was accepted");
      };
      checkConfig(R"("target_modules":["up_proj"])", "conflicts with target_modules");
      checkConfig(R"("target_modules":["gate_proj"],"exclude_modules":["mlp.gate_proj"])",
                  "conflicts with exclude_modules");
      checkConfig(R"("target_modules":["gate_proj"],"layers_to_transform":[1])",
                  "conflicts with layer selectors");
      checkConfig(R"("target_modules":["gate_proj"],"layers_to_transform":[0],"layers_pattern":"blocks")",
                  "conflicts with layer selectors");
      splash::test::writeFile(adapterPath / "adapter_config.json",
          "{" + settings + R"(,"target_modules":["gate_proj"],"layers_to_transform":[0],"layers_pattern":"layers"})");
      PeftAdapter selected(adapterPath, Qwen3_8Layout{}, fingerprint);
      splash::test::writeFile(adapterPath / "adapter_config.json",
          "{" + settings + R"(,"target_modules":".*gate_proj","layers_to_transform":[1]})");
      PeftAdapter regexSelected(adapterPath, Qwen3_8Layout{}, fingerprint);
      splash::test::writeFile(adapterPath / "adapter_config.json",
          "{" + settings + R"(,"target_modules":["gate_proj"]})");
      const auto index = adapterPath / "adapter_model.safetensors.index.json";
      const std::string module = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
      splash::test::writeFile(index, "{\"weight_map\":{\"" + module +
          "lora_A.weight\":\"adapter_model.safetensors\",\"" + module +
          "lora_B.weight\":\"adapter_model.safetensors\",\"missing.lora_A.weight\":\"missing.safetensors\","
          "\"missing.lora_B.weight\":\"missing.safetensors\"}}");
      rejects([&] { PeftAdapter invalid(adapterPath, Qwen3_8Layout{}, fingerprint); },
              "index references missing or misplaced tensor", "incomplete indexed adapter was accepted");
      splash::test::writeFile(index, "{\"weight_map\":{\"" + module +
          "lora_A.weight\":\"adapter_model.safetensors\",\"" + module +
          "lora_B.weight\":\"adapter_model.safetensors\"}}");
      PeftAdapter indexed(adapterPath, Qwen3_8Layout{}, fingerprint);
      std::filesystem::remove(index);
      const auto numbered = adapterPath / "adapter_model-00001-of-00002.safetensors";
      std::filesystem::rename(weightsPath, numbered);
      rejects([&] { PeftAdapter invalid(adapterPath, Qwen3_8Layout{}, fingerprint); },
              "missing declared adapter shard", "incomplete numbered adapter was accepted");
      std::filesystem::rename(numbered, weightsPath);
    }
    PeftAdapter first(adapterPath, Qwen3_8Layout{}, fingerprint);
    const auto originalTime = std::filesystem::last_write_time(weightsPath);
    std::vector<uint8_t> changed = splash::test::readFile(weightsPath);
    changed.back() = 1;
    splash::test::writeFile(weightsPath, changed);
    std::filesystem::last_write_time(weightsPath, originalTime);
    rejects([&] { first.checkUnchanged(); }, "PEFT adapter: weight source was written",
            "an in-place adapter edit did not trigger version refresh");
    PeftAdapter second(adapterPath, Qwen3_8Layout{}, fingerprint);
    require(first.versionId() != second.versionId(), "an in-place adapter edit kept the old version");
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1e39})");
    rejects([&] { PeftAdapter invalidScale(adapterPath, Qwen3_8Layout{}, fingerprint); },
            "non-finite effective LoRA scale", "FP32-overflowing PEFT scale was accepted");
    {
      QwenTargetDimensions tiny = Qwen3_8Layout{};
      tiny.hiddenSize = 4;
      tiny.vocabularySize = 6;
      const std::string prefix = "base_model.model.lm_head.lora_";
      shard(weightsPath, "{\"" + prefix + "A.weight\":{\"dtype\":\"F32\",\"shape\":[1,4],\"data_offsets\":[0,16]},\"" +
            prefix + "B.weight\":{\"dtype\":\"F32\",\"shape\":[6,1],\"data_offsets\":[16,40]}}", 40);
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","target_modules":["lm_head"],"r":1,"lora_alpha":1,"alpha_pattern":{"^model\\.language_model\\.lm_head$":8,"^lm_head$":2}})");
      PeftAdapter exactHead(adapterPath, tiny, fingerprint);
      require(exactHead.pairs().front().scale == 2, "PEFT head pattern matched an invented module alias");
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","target_modules":["gate_proj"],"modules_to_save":["input_layernorm"],"r":1,"lora_alpha":1})");
      shard(weightsPath, R"({"base_model.model.model.language_model.layers.4294967296.input_layernorm.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})");
      rejects([&] { PeftAdapter invalidLayer(adapterPath, tiny, fingerprint); },
              "PEFT norm layer is out of range", "wrapped PEFT norm layer was accepted");
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","target_modules":["gate_proj"],"modules_to_save":["linear_attn.conv1d"],"r":1,"lora_alpha":1})");
      shard(weightsPath, R"({"base_model.model.model.language_model.layers.4294967296.linear_attn.conv1d.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})");
      rejects([&] { PeftAdapter invalidLayer(adapterPath, tiny, fingerprint); },
              "PEFT GDN convolution targets a layer without GDN", "wrapped PEFT convolution layer was accepted");
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","modules_to_save":["unknown_proj"],"r":1,"lora_alpha":1})");
      shard(weightsPath, R"({"base_model.model.model.language_model.layers.0.self_attn.unknown_proj.modules_to_save.default.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}})", 64);
      rejects([&] { PeftAdapter unsupported(adapterPath, tiny, fingerprint); },
              "modules_to_save target needs a full-module operation",
              "unsupported saved module leaf selector was accepted");
      tiny.layers = 1;
      tiny.hyperConnections = 2;
      tiny.hyperRank = 2;
      const std::string finalWeight = R"({"base_model.model.model.language_model.final_hyper_connection.input_mix_weight_down.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[0,64]}})";
      shard(weightsPath, finalWeight, 64);
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","modules_to_save":["input_mix_weight_down"],"r":1,"lora_alpha":1})");
      rejects([&] { PeftAdapter missingFamilies(adapterPath, tiny, fingerprint); },
              "modules_to_save names a Flash projection without a saved full weight",
              "bare hyperconnection selector accepted missing layer families");
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","modules_to_save":["final_hyper_connection.input_mix_weight_down"],"r":1,"lora_alpha":1})");
      PeftAdapter qualifiedHyper(adapterPath, tiny, fingerprint);
      shard(weightsPath,
          R"({"base_model.model.model.language_model.final_hyper_connection.input_mix_weight_down.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[0,64]},"base_model.model.model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[64,128]},"base_model.model.model.language_model.layers.0.ffn_hyper_connection.input_mix_weight_down.weight":{"dtype":"F32","shape":[2,8],"data_offsets":[128,192]}})", 192);
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","modules_to_save":["input_mix_weight_down"],"r":1,"lora_alpha":1})");
      PeftAdapter completeHyper(adapterPath, tiny, fingerprint);
    }
    {
      QwenTargetDimensions tiny = Qwen3_8Layout{};
      tiny.layers = 1;
      tiny.hiddenSize = 4;
      tiny.ffnKind = QwenFfnKind::SparseMoe;
      tiny.experts = 2;
      tiny.expertsPerToken = 1;
      tiny.expertIntermediateSize = 4;
      const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.experts.";
      shard(weightsPath,
          R"({"base_model.model.model.language_model.layers.0.mlp.experts.0.gate_proj.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}})", 64);
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","modules_to_save":["gate_proj"],"r":1,"lora_alpha":1})");
      rejects([&] { PeftAdapter missingExperts(adapterPath, tiny, fingerprint); },
              "modules_to_save names an expert without a saved full weight",
              "bare expert projection accepted missing experts");
      const std::string header =
          "{\"" + prefix + "down_proj.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,32]},\"" +
          prefix + "down_proj.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[4,2],\"data_offsets\":[32,64]},\"" +
          prefix + "1.down_proj.weight\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[64,128]}}";
      shard(weightsPath, header, 128);
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","target_parameters":["mlp.experts.down_proj"],"modules_to_save":["model.language_model.layers.0.mlp.experts.1.down_proj"],"r":1,"lora_alpha":1})");
      rejects([&] { PeftAdapter conflict(adapterPath, tiny, fingerprint); },
              "PEFT full expert conflicts with packed LoRA factors",
              "packed factor overlapping an individual expert was accepted");
      std::string disjoint = header;
      const auto expertName = disjoint.find("1.down_proj.weight");
      disjoint.replace(expertName, sizeof("1.down_proj.weight") - 1, "1.gate_proj.weight");
      shard(weightsPath, disjoint, 128);
      splash::test::writeFile(adapterPath / "adapter_config.json",
          R"({"peft_type":"LORA","target_parameters":["mlp.experts.down_proj"],"modules_to_save":["model.language_model.layers.0.mlp.experts.1.gate_proj"],"r":1,"lora_alpha":1})");
      PeftAdapter disjointExpert(adapterPath, tiny, fingerprint);
      require(!disjointExpert.expertOverrides().empty() && !disjointExpert.pairs().empty(),
              "disjoint full expert and packed factor were not retained");
      for (const auto &expert : {"0", "1"}) {
        for (const auto &projection : {"gate_proj", "up_proj"}) {
          const std::string fusedHeader =
              "{\"" + prefix + "gate_up_proj.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,32]},\"" +
              prefix + "gate_up_proj.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[8,2],\"data_offsets\":[32,96]},\"" +
              prefix + expert + "." + projection + ".weight\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[96,160]}}";
          shard(weightsPath, fusedHeader, 160);
          splash::test::writeFile(adapterPath / "adapter_config.json",
              "{\"peft_type\":\"LORA\",\"target_parameters\":[\"mlp.experts.gate_up_proj\"],\"modules_to_save\":[\"model.language_model.layers.0.mlp.experts." +
              std::string(expert) + "." + projection + "\"],\"r\":1,\"lora_alpha\":1}");
          rejects([&] { PeftAdapter conflict(adapterPath, tiny, fingerprint); },
                  "PEFT full expert conflicts with packed LoRA factors",
                  "fused packed gate/up factor overlapping an individual expert was accepted");
        }
      }
    }
    peftShard(weightsPath, true);
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","base_model_name_or_path":"Qwen3.8-27B","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"bias":"lora_only"})");
    PeftAdapter trainedBias(adapterPath, Qwen3_8Layout{}, fingerprint);
    require(trainedBias.pairs().size() == 1 && trainedBias.pairs().front().baseBias,
            "trained PEFT base bias was not imported");
    require(trainedBias.weightBytes() == 5120 * 4 + 2 * 17408 * 4,
            "trained PEFT base bias was omitted from weight accounting");
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","base_model_name_or_path":"Qwen3.8-27B","target_modules":["gate_proj"],"exclude_modules":["up_proj"],"layers_to_transform":[0],"layers_pattern":"layers","r":1,"lora_alpha":1,"lora_dropout":1,"bias":"lora_only"})");
    PeftAdapter selectedLayers(adapterPath, Qwen3_8Layout{}, fingerprint);
    require(selectedLayers.pairs().size() == 1,
            "training-only PEFT layer selectors changed the saved inference pair");
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","base_model_name_or_path":"Qwen3.8-27B","target_modules":["gate_proj"],"layers_to_transform":[-1],"r":1,"lora_alpha":1,"bias":"lora_only"})");
    rejects([&] { PeftAdapter invalidSelector(adapterPath, Qwen3_8Layout{}, fingerprint); },
            "layers_to_transform contains an invalid layer index", "invalid PEFT layer selector was accepted");
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","base_model_name_or_path":"Qwen3.8-27B","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"bias":"none"})");
    rejects([&] { PeftAdapter wrongBias(adapterPath, Qwen3_8Layout{}, fingerprint); },
            "saved base bias conflicts with bias=none", "contradictory PEFT bias config was accepted");
    const auto standaloneBiasPath = adapterPath / "standalone-bias.safetensors";
    const std::string standaloneBiasName =
        "base_model.model.model.language_model.layers.0.mlp.up_proj.bias";
    shard(standaloneBiasPath,
          "{\"" + standaloneBiasName + "\":{\"dtype\":\"F32\",\"shape\":[17408],"
          "\"data_offsets\":[0,69632]}}", 69632);
    std::filesystem::remove(weightsPath);
    std::filesystem::rename(standaloneBiasPath, weightsPath);
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","base_model_name_or_path":"Qwen3.8-27B","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"bias":"all"})");
    PeftAdapter standaloneBias(adapterPath, Qwen3_8Layout{}, fingerprint);
    require(standaloneBias.pairs().size() == 1 && standaloneBias.pairs().front().rank == 0 &&
            standaloneBias.pairs().front().baseBias && !standaloneBias.pairs().front().a,
            "PEFT bias=all standalone projection was not imported");
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","base_model_name_or_path":"Qwen3.8-27B","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"bias":"lora_only"})");
    rejects([&] { PeftAdapter invalidStandalone(adapterPath, Qwen3_8Layout{}, fingerprint); },
            "saved standalone bias requires bias=all", "standalone bias accepted under bias=lora_only");
    shard(weightsPath,
          R"({"base_model.model.model.language_model.lm_head.bias":{"dtype":"F32","shape":[248320],"data_offsets":[0,993280]}})",
          993280);
    splash::test::writeFile(adapterPath / "adapter_config.json",
                            R"({"peft_type":"LORA","base_model_name_or_path":"Qwen3.8-27B","target_modules":["q_proj"],"r":1,"lora_alpha":1,"bias":"all"})");
    PeftAdapter standaloneHeadBias(adapterPath, Qwen3_8Layout{}, fingerprint);
    require(standaloneHeadBias.pairs().size() == 1 &&
            standaloneHeadBias.pairs().front().key.projection == PeftProjection::OutputHead &&
            standaloneHeadBias.pairs().front().rank == 0 && standaloneHeadBias.pairs().front().baseBias,
            "PEFT bias=all standalone output-head bias was not imported");
    const splash::test::TemporaryDirectory mlxDirectory("splash-mlx-dora-import");
    const auto mlxPath = mlxDirectory.path();
    splash::test::writeFile(mlxPath / "splash_base_binding.json",
                            "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    splash::test::writeFile(mlxPath / "adapter_config.json",
                            R"({"fine_tune_type":"dora","num_layers":0,"lora_parameters":{"rank":1,"scale":1,"keys":["mlp.gate_proj"]}})");
    mlxDoraShard(mlxPath / "adapters.safetensors");
    PeftAdapter mlxDora(mlxPath, Qwen3_8Layout{}, fingerprint);
    require(mlxDora.sourceFormat() == AdapterSourceFormat::MlxSafetensors &&
            mlxDora.pairs().size() == 1 && mlxDora.pairs().front().magnitude,
            "MLX DoRA magnitude was not imported");
    require(mlxDora.weightBytes() == 5120 * 4 + 2 * 17408 * 4,
            "MLX DoRA magnitude was omitted from weight accounting");
    splash::test::writeFile(mlxPath / "adapter_config.json",
                            R"({"fine_tune_type":"dora","num_layers":0,"lora_parameters":{"rank":1,"scale":1e39,"keys":["mlp.gate_proj"]}})");
    rejects([&] { PeftAdapter invalidScale(mlxPath, Qwen3_8Layout{}, fingerprint); },
            "non-finite effective LoRA scale", "FP32-overflowing MLX scale was accepted");
    mlxDoraShard(mlxPath / "adapters.safetensors", false);
    rejects([&] { PeftAdapter missingMagnitude(mlxPath, Qwen3_8Layout{}, fingerprint); },
            "fine_tune_type and saved magnitude disagree", "MLX DoRA without magnitude was accepted");
    splash::test::writeFile(mlxPath / "adapter_config.json",
                            R"({"fine_tune_type":"lora","num_layers":0,"lora_parameters":{"rank":1,"scale":1,"keys":["mlp.gate_proj"]}})");
    mlxDoraShard(mlxPath / "adapters.safetensors");
    rejects([&] { PeftAdapter contradictoryMagnitude(mlxPath, Qwen3_8Layout{}, fingerprint); },
            "MLX DoRA magnitude shape or target mismatch", "MLX LoRA with magnitude was accepted");
    mlxDoraShard(mlxPath / "adapters.safetensors", false);
    const auto mlxConfig = [&](const std::string &ranks) {
      splash::test::writeFile(mlxPath / "adapter_config.json",
          "{\"fine_tune_type\":\"lora\",\"num_layers\":0,\"lora_parameters\":{\"rank\":1,\"scale\":1},\"per_tensor_rank\":" + ranks + "}");
    };
    mlxConfig(R"({"language_model.model.layers.0.mlp.gate_proj":1})");
    PeftAdapter validRanks(mlxPath, Qwen3_8Layout{}, fingerprint);
    mlxConfig(R"({"language_model.model.layers.0.mlp.up_proj":1})");
    rejects([&] { PeftAdapter missingRank(mlxPath, Qwen3_8Layout{}, fingerprint); },
            "MLX per_tensor_rank missing target", "unrelated rank target was accepted");
    mlxConfig(R"({"language_model.model.layers.0.mlp.gate_proj":1,"unknown":1})");
    rejects([&] { PeftAdapter extraRank(mlxPath, Qwen3_8Layout{}, fingerprint); },
            "MLX per_tensor_rank contains unknown targets", "extra rank target was accepted");
    QwenTargetDimensions tinyMlx = Qwen3_8Layout{};
    tinyMlx.hiddenSize = 4;
    tinyMlx.vocabularySize = 6;
    shard(mlxPath / "adapters.safetensors",
          R"({"model.embed_tokens.lora_a":{"dtype":"F32","shape":[6,1],"data_offsets":[0,24]},"model.embed_tokens.lora_b":{"dtype":"F32","shape":[1,4],"data_offsets":[24,40]},"model.lm_head.lora_a":{"dtype":"F32","shape":[4,1],"data_offsets":[40,56]},"model.lm_head.lora_b":{"dtype":"F32","shape":[1,6],"data_offsets":[56,80]}})", 80);
    mlxConfig(R"({"language_model.model.embed_tokens":1,"language_model.model.lm_head":1})");
    PeftAdapter validVocabularyRanks(mlxPath, tinyMlx, fingerprint);
    for (const auto *ranks : {
             R"({"language_model.model.embed_tokens":0,"language_model.model.lm_head":1})",
             R"({"language_model.model.embed_tokens":1,"language_model.model.lm_head":2})"}) {
      mlxConfig(ranks);
      rejects([&] { PeftAdapter invalidVocabularyRank(mlxPath, tinyMlx, fingerprint); },
              "MLX per_tensor_rank is out of range", "invalid vocabulary rank was accepted");
    }
    std::cout << "safetensors checkpoint: bounded reads, metadata, written and malformed sources PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
