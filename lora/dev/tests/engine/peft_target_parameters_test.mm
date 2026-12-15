#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/PeftAdapter.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace splash;

int main() {
  try {
    const test::TemporaryDirectory root("splash-peft-parameter-selector");
    const std::string fingerprint(64, 'b');
    model::QwenTargetDimensions target;
    target.layers = 2; target.hiddenSize = 6; target.ffnKind = model::QwenFfnKind::SparseMoe;
    target.experts = 2; target.expertsPerToken = 1; target.expertIntermediateSize = 2;
    const auto check = [&](std::string_view label, std::string_view module, uint32_t input, uint32_t output,
                           std::string_view selector, bool shouldAccept) {
      const auto directory = root.path() / label;
      std::filesystem::create_directories(directory);
      test::writeFile(directory / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory / "adapter_config.json", "{\"peft_type\":\"LORA\",\"target_parameters\":[\"" +
                      std::string(selector) + "\"],\"r\":1,\"lora_alpha\":1}");
      const std::string prefix = "base_model.model.model.language_model.layers.0." + std::string(module) + ".";
      const size_t aBytes = 2 * input * sizeof(float), bBytes = output * 2 * sizeof(float);
      const std::string header = "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[2," +
          std::to_string(input) + "],\"data_offsets\":[0," + std::to_string(aBytes) + "]},\"" + prefix +
          "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(output) +
          ",2],\"data_offsets\":[" + std::to_string(aBytes) + "," + std::to_string(aBytes + bBytes) + "]}}";
      const uint64_t headerSize = header.size();
      std::vector<uint8_t> file(sizeof(headerSize) + header.size() + aBytes + bBytes);
      std::memcpy(file.data(), &headerSize, sizeof(headerSize));
      std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
      test::writeFile(directory / "adapter_model.safetensors", file);
      bool accepted = false;
      try { model::PeftAdapter adapter(directory, target, fingerprint); accepted = true; }
      catch (const std::exception &) {}
      test::require(accepted == shouldAccept, std::string(label) + (shouldAccept ? " was rejected" : " was accepted"));
    };
    check("wrong-layer", "mlp.experts.down_proj", 2, 6, "layers.1.mlp.experts.down_proj", false);
    check("right-layer", "mlp.experts.down_proj", 2, 6, "layers.0.mlp.experts.down_proj", true);
    check("right-prefixed-layer", "mlp.experts.down_proj", 2, 6,
          "base_model.model.model.language_model.layers.0.mlp.experts.down_proj", true);
    check("generic", "mlp.experts.down_proj", 2, 6, "mlp.experts.down_proj", true);
    check("generic-short", "mlp.experts.down_proj", 2, 6, "experts.down_proj", true);
    check("wrong-projection", "mlp.experts.down_proj", 2, 6, "mlp.experts.gate_up_proj", false);
    check("mislabeled", "mlp.experts.gate_proj", 2, 6, "mlp.experts.down_proj", false);
    check("fused", "mlp.experts.base_layer", 6, 4, "layers.0.mlp.experts.gate_up_proj", true);
    check("gate", "mlp.experts.gate_proj", 6, 2, "layers.0.mlp.experts.gate_proj", true);
    check("up", "mlp.experts.up_proj", 6, 2, "layers.0.mlp.experts.up_proj", true);
    check("wrong-expert-dotted", "mlp.experts.down_proj", 2, 6, "layers.0.mlp.experts.0.down_proj", false);
    const auto checkHead = [&](std::string_view name, std::string_view selection, bool shouldAccept) {
      const auto directory = root.path() / name;
      std::filesystem::create_directories(directory);
      test::writeFile(directory / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory / "adapter_config.json",
                      "{\"peft_type\":\"LORA\",\"target_modules\":" + std::string(selection) +
                      ",\"r\":1,\"lora_alpha\":1}");
      const std::string header =
          R"({"base_model.model.lm_head.lora_A.weight":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]},"base_model.model.lm_head.lora_B.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[12,20]}})";
      const std::array<float, 5> values{1, 0, 0, 1, 0};
      const uint64_t headerSize = header.size();
      std::vector<uint8_t> file(sizeof(headerSize) + header.size() + sizeof(values));
      std::memcpy(file.data(), &headerSize, sizeof(headerSize));
      std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
      std::memcpy(file.data() + sizeof(headerSize) + header.size(), values.data(), sizeof(values));
      test::writeFile(directory / "adapter_model.safetensors", file);
      model::QwenTargetDimensions dense;
      dense.layers = 1; dense.hiddenSize = 3; dense.intermediateSize = 2; dense.vocabularySize = 2;
      bool accepted = false;
      try { model::PeftAdapter adapter(directory, dense, fingerprint); accepted = true; }
      catch (const std::exception &) {}
      test::require(accepted == shouldAccept, std::string(name) + (shouldAccept ? " was rejected" : " was accepted"));
    };
    checkHead("explicit-head", R"(["lm_head"])", true);
    checkHead("all-linear-head", R"("all-linear")", false);
    // fan_in_fan_out changes the wrapped base storage convention, not the
    // logical PEFT A and B factor orientation for a supported Linear target.
    const auto checkFan = [&](std::string_view name, bool fanInFanOut, bool transposed) {
      const auto directory = root.path() / name;
      std::filesystem::create_directories(directory);
      test::writeFile(directory / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory / "adapter_config.json", std::string("{\"peft_type\":\"LORA\",\"r\":1,") +
                      "\"lora_alpha\":1,\"fan_in_fan_out\":" + (fanInFanOut ? "true}" : "false}"));
      const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
      const std::string header = "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":" +
          (transposed ? "[3,1]" : "[1,3]") + ",\"data_offsets\":[0,12]},\"" + prefix +
          "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[2,1],\"data_offsets\":[12,20]}}";
      const std::array<float, 5> values{1, 2, 3, 2, -1};
      const uint64_t headerSize = header.size();
      std::vector<uint8_t> file(sizeof(headerSize) + header.size() + sizeof(values));
      std::memcpy(file.data(), &headerSize, sizeof(headerSize));
      std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
      std::memcpy(file.data() + sizeof(headerSize) + header.size(), values.data(), sizeof(values));
      test::writeFile(directory / "adapter_model.safetensors", file);
      model::QwenTargetDimensions dense;
      dense.layers = 1; dense.hiddenSize = 3; dense.intermediateSize = 2;
      if (transposed) {
        bool rejected = false;
        try { model::PeftAdapter adapter(directory, dense, fingerprint); }
        catch (const std::exception &) { rejected = true; }
        test::require(rejected, "transposed non-square PEFT factor was accepted");
        return;
      }
      test::writeFile(directory / "config.json", R"({"hidden_size":3})");
      if (fanInFanOut) test::writeFile(directory / "tokenizer_config.json", "{}");
      model::PeftAdapter adapter(directory, dense, fingerprint);
      test::require(adapter.hasNonPairUpdates() == fanInFanOut,
                    "config-only or tokenizer asset classified incorrectly as a non-pair update");
      const auto *pair = adapter.find({0, model::PeftProjection::DenseGate, 0});
      test::require(pair && pair->input == 3 && pair->output == 2 && pair->rank == 1,
                    "non-square PEFT Linear dimensions differ");
      std::array<float, 3> a{};
      std::array<float, 2> b{};
      model::readAdapterFactor(*pair->a, pair->transposeA,
          {reinterpret_cast<uint8_t *>(a.data()), sizeof(a)});
      model::readAdapterFactor(*pair->b, pair->transposeB,
          {reinterpret_cast<uint8_t *>(b.data()), sizeof(b)});
      const float projected = a[0] + 2 * a[1] + 3 * a[2];
      test::require(projected * b[0] * pair->scale == 28 && projected * b[1] * pair->scale == -14,
                    "fan_in_fan_out changed the logical B(Ax) result");
    };
    checkFan("fan-false", false, false);
    checkFan("fan-true", true, false);
    checkFan("fan-invalid-transposed", true, true);
    const auto checkAlpha = [&](std::string_view name, std::string_view alpha,
                                std::string_view pattern, float expected) {
      const auto directory = root.path() / name;
      std::filesystem::create_directories(directory);
      test::writeFile(directory / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory / "adapter_config.json",
                      "{\"peft_type\":\"LORA\",\"r\":1,\"lora_alpha\":" + std::string(alpha) +
                      ",\"alpha_pattern\":" + std::string(pattern) + "}");
      const std::string header =
          R"({"base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]},"base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[12,20]}})";
      const uint64_t headerSize = header.size();
      std::vector<uint8_t> file(sizeof(headerSize) + header.size() + 20);
      std::memcpy(file.data(), &headerSize, sizeof(headerSize));
      std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
      test::writeFile(directory / "adapter_model.safetensors", file);
      model::QwenTargetDimensions dense;
      dense.layers = 1; dense.hiddenSize = 3; dense.intermediateSize = 2;
      model::PeftAdapter adapter(directory, dense, fingerprint);
      const auto *pair = adapter.find({0, model::PeftProjection::DenseGate, 0});
      test::require(pair && pair->scale == expected, std::string(name) + " alpha scale differs");
    };
    checkAlpha("global-zero", "0", "{}", 0);
    checkAlpha("global-negative", "-2", "{}", -2);
    checkAlpha("target-zero", "3", R"({"gate_proj":0})", 0);
    checkAlpha("target-negative", "3", R"({"gate_proj":-2})", -2);
    for (bool rsLora : {false, true}) {
      const auto directory = root.path() / (rsLora ? "rank-four-rs" : "rank-four-standard");
      std::filesystem::create_directories(directory);
      test::writeFile(directory / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory / "adapter_config.json",
                      std::string(R"({"peft_type":"LORA","r":4,"lora_alpha":4,"alpha_pattern":{"gate_proj":8,"up_proj":12},"use_rslora":)") +
                      (rsLora ? "true}" : "false}"));
      const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.";
      const std::string header = "{\"" + prefix + "gate_proj.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[4,3],\"data_offsets\":[0,48]},\"" +
          prefix + "gate_proj.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[48,80]},\"" +
          prefix + "up_proj.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[4,3],\"data_offsets\":[80,128]},\"" +
          prefix + "up_proj.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[128,160]}}";
      const std::array<float, 20> factors{1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1,
                                          1, 2, 3, 4, -1, 1, -1, 1};
      const uint64_t headerSize = header.size();
      std::vector<uint8_t> file(sizeof(headerSize) + header.size() + 2 * sizeof(factors));
      std::memcpy(file.data(), &headerSize, sizeof(headerSize));
      std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
      std::memcpy(file.data() + sizeof(headerSize) + header.size(), factors.data(), sizeof(factors));
      std::memcpy(file.data() + sizeof(headerSize) + header.size() + sizeof(factors), factors.data(), sizeof(factors));
      test::writeFile(directory / "adapter_model.safetensors", file);
      model::QwenTargetDimensions dense;
      dense.layers = 1; dense.hiddenSize = 3; dense.intermediateSize = 2;
      model::PeftAdapter adapter(directory, dense, fingerprint);
      for (const auto &[projection, alpha] : std::array{
               std::pair{model::PeftProjection::DenseGate, 8.0F},
               std::pair{model::PeftProjection::DenseUp, 12.0F}}) {
        const auto *pair = adapter.find({0, projection, 0});
        test::require(pair && pair->rank == 4, "rank-four projection missing");
        std::array<float, 12> a{};
        std::array<float, 8> b{};
        model::readAdapterFactor(*pair->a, pair->transposeA, {reinterpret_cast<uint8_t *>(a.data()), sizeof(a)});
        model::readAdapterFactor(*pair->b, pair->transposeB, {reinterpret_cast<uint8_t *>(b.data()), sizeof(b)});
        std::array<float, 4> ax{};
        for (size_t r = 0; r < 4; ++r)
          for (size_t i = 0; i < 3; ++i) ax[r] += a[r * 3 + i] * float(i + 1);
        float output = 0;
        for (size_t r = 0; r < 4; ++r) output += b[r] * ax[r];
        const float expected = 38 * alpha / (rsLora ? 2 : 4);
        const float wrong = 38 * alpha / (rsLora ? 4 : 2);
        test::require(output * pair->scale == expected && output * pair->scale != wrong,
                      "rank-four per-target scaling differs");
      }
    }
    const auto checkIdentity = [&](std::string_view name, std::string_view base,
                                   std::string_view revision, std::string_view assembly,
                                   bool sidecarMismatch, bool accepted) {
      const auto directory = root.path() / name;
      std::filesystem::create_directories(directory);
      if (sidecarMismatch)
        test::writeFile(directory / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + std::string(64, 'c') + "\"}");
      test::writeFile(directory / "adapter_config.json",
                      "{\"peft_type\":\"LORA\",\"r\":1,\"lora_alpha\":1,"
                      "\"base_model_name_or_path\":\"" + std::string(base) +
                      "\",\"revision\":\"" + std::string(revision) + "\"}");
      const std::string header =
          R"({"base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]},"base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[12,20]}})";
      const uint64_t headerSize = header.size();
      std::vector<uint8_t> file(sizeof(headerSize) + header.size() + 20);
      std::memcpy(file.data(), &headerSize, sizeof(headerSize));
      std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
      test::writeFile(directory / "adapter_model.safetensors", file);
      model::QwenTargetDimensions dense;
      dense.layers = 1; dense.hiddenSize = 3; dense.intermediateSize = 2;
      bool success = false;
      try {
        model::PeftAdapter adapter(directory, dense, fingerprint, {}, {}, {}, std::nullopt, assembly);
        success = adapter.find({0, model::PeftProjection::DenseGate, 0}) != nullptr;
      } catch (const std::exception &) {}
      test::require(success == accepted, std::string(name) + " base identity result differs");
    };
    const std::string revision(40, 'a');
    const std::string assembly = "{\"sources\":{\"target\":{\"repo\":\"owner/model\",\"revision\":\"" +
                                 revision + "\"}}}";
    checkIdentity("exact-identity", "owner/model", revision, assembly, false, true);
    checkIdentity("wrong-repo", "other/model", revision, assembly, false, false);
    checkIdentity("wrong-revision", "owner/model", std::string(40, 'b'), assembly, false, false);
    checkIdentity("missing-revision", "owner/model", "", assembly, false, false);
    checkIdentity("branch-revision", "owner/model", "main",
                  R"({"sources":{"target":{"repo":"owner/model","revision":"main"}}})", false, false);
    checkIdentity("missing-assembly", "owner/model", revision, "", false, false);
    checkIdentity("mismatched-sidecar", "owner/model", revision, assembly, true, false);
    const auto checkMlxGraph = [&](std::string_view name, uint32_t declaredHidden, bool accepted) {
      const auto directory = root.path() / name;
      std::filesystem::create_directories(directory);
      test::writeFile(directory / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory / "adapter_config.json",
                      R"({"fine_tune_type":"lora","num_layers":1,"lora_parameters":{"rank":1,"scale":1,"keys":["mlp.gate_proj"]}})");
      test::writeFile(directory / "config.json", "{\"hidden_size\":" + std::to_string(declaredHidden) + "}");
      const std::string header =
          R"({"model.layers.0.mlp.gate_proj.lora_a":{"dtype":"F32","shape":[3,1],"data_offsets":[0,12]},"model.layers.0.mlp.gate_proj.lora_b":{"dtype":"F32","shape":[1,2],"data_offsets":[12,20]}})";
      const uint64_t headerSize = header.size();
      std::vector<uint8_t> file(sizeof(headerSize) + header.size() + 20);
      std::memcpy(file.data(), &headerSize, sizeof(headerSize));
      std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
      test::writeFile(directory / "adapters.safetensors", file);
      model::QwenTargetDimensions dense;
      dense.layers = 1; dense.hiddenSize = 3; dense.intermediateSize = 2;
      bool success = false;
      try { model::PeftAdapter adapter(directory, dense, fingerprint); success = true; }
      catch (const std::exception &) {}
      test::require(success == accepted, std::string(name) + " graph sidecar result differs");
    };
    checkMlxGraph("mlx-compatible-config", 3, true);
    checkMlxGraph("mlx-incompatible-config", 4, false);
    std::cout << "PEFT target parameter, fan_in_fan_out and graph config checks PASS\n";
    return 0;
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
