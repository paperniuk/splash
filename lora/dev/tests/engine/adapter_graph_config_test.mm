#include "model/AdapterGraphConfig.hpp"
#include <cassert>
#include <fstream>
#include <unistd.h>

using namespace splash::model;
int main() {
  auto dir = std::filesystem::path("build/engine-tests") / ("splash-graph-test-" + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  QwenTargetDimensions target{};
  target.hiddenSize = 8; target.vocabularySize = 10; target.rotaryTheta = 10000;
  const std::string base = R"({"hidden_size":8,"vocab_size":10,"hidden_act":"silu","rope_parameters":{"rope_type":"default","rope_theta":10000},"custom_graph":{"mode":"a"}})";
  auto check = [&](std::string_view config, uint32_t vocab, bool valid, std::string_view installed = {}) {
    std::ofstream file(dir / "config.json"); file << config; file.close();
    bool accepted = true;
    try { validateAdapterGraphConfig(dir, target, vocab, installed.empty() ? base : installed); }
    catch (const WeightStoreError &) { accepted = false; }
    assert(accepted == valid);
  };
  check(R"({"hidden_size":8,"hidden_act":"gelu"})", 10, false);
  check(R"({"rope_parameters":{"rope_theta":20000}})", 10, false);
  check(R"({"custom_graph":{"mode":"b"}})", 10, false);
  check(R"({"hidden_size":8,"vocab_size":12,"rope_parameters":{"type":"default"},"torch_dtype":"float16"})", 12, true);
  check(R"({"vocab_size":12})", 10, false);
  check(R"({"custom_graph":{"hidden_size":8}})", 10, false);
  const std::string wrapped = R"({"text_config":{"hidden_size":8,"rope_parameters":{"rope_type":"default","rope_theta":10000},"custom_graph":{"mode":"a"}}})";
  check(R"({"hidden_size":8,"rope_parameters":{"type":"default"},"custom_graph":{"mode":"a"}})", 10, true, wrapped);
  check(R"({"custom_graph":{"mode":"b"}})", 10, false, wrapped);
  check(R"({"text_config":{"hidden_size":8,"custom_graph":{"mode":"a"}}})", 10, true);
  const std::string implementation = R"({"architectures":["Qwen3_5ForConditionalGeneration"],"auto_map":{"AutoModelForCausalLM":"modeling_qwen.QwenForCausalLM"},"text_config":{"architectures":["Qwen3_5TextModel"]}})";
  check(R"({"architectures":["Qwen3_5ForConditionalGeneration"],"auto_map":{"AutoModelForCausalLM":"modeling_qwen.QwenForCausalLM"}})", 10, true, implementation);
  check(R"({"architectures":["DifferentForCausalLM"]})", 10, false, implementation);
  check(R"({"auto_map":{"AutoModelForCausalLM":"other.DifferentModel"}})", 10, false, implementation);
  check(R"({"text_config":{"architectures":["DifferentTextModel"]}})", 10, false, implementation);
  std::filesystem::remove_all(dir);
}
