#include "EngineHarness.hpp"
#include "TestFiles.hpp"
#include "model/ALoRA.hpp"
#include "model/AdapterExecution.hpp"
#include "model/QwenTarget.hpp"
#include "SyntheticModels.hpp"
#include "engine/RuntimeResources.hpp"
#include "model/Runtime.hpp"
#include <chrono>
#include <thread>
#include <array>
#include <cstring>
#include <iostream>

using namespace splash;
static void testProductionRuntime(const char *metallib) {
  const test::TemporaryDirectory root("splash-alora-runtime");
  const auto planned = test::plannedModel();
  model::Qwen3_6MoeLayout target;
  target.layers = 4;
  target.vocabularySize = planned.target.vocabularySize;
  target.maskToken = 1000;
  target.stopTokens = planned.target.stopTokens;
  target.draftVocabulary = {};
  target.experts = target.expertsPerToken = 8;
  test::writeSyntheticModel(root.path(), target, planned.draft, planned.vision);
  engine::RuntimeResourcesConfig resourcesConfig;
  resourcesConfig.metallibPath = metallib;
  resourcesConfig.modelRoot = root.path();
  resourcesConfig.model = model::makeModelDescriptor("alora-synthetic", target, planned.draft, planned.vision,
      model::TargetSource::Safetensors, model::VisionSource::Safetensors);
  resourcesConfig.model.sourceIdentity = "synthetic";
  resourcesConfig.buildId = "alora-synthetic";
  resourcesConfig.lanes = 5;
  resourcesConfig.expertMemory.mode = engine::StreamedSetting::Mode::Off;
  resourcesConfig.aneFfn.enabled = false;
  resourcesConfig.hostMemory = [] {
    return std::optional<engine::HostMemory>({64 * engine::kGiB, 64 * engine::kGiB});
  };
  auto resources = engine::RuntimeResources::create(resourcesConfig, 512);
  test::require(!resources->streamedExpertStats(), "the native fixture did not load resident experts");
  const auto &budget = resources->memoryPlan().breakdown();
  std::unique_ptr<model::RuntimeModel> runtime;
  test::require(static_cast<bool>(resources->memoryGovernor().allocationAdmission()(
      budget.sharedPrefillBytes + budget.sharedDecodeBytes,
      [&] { runtime = model::createRuntime(resources->modelContext()); })),
      "the native fixture's arenas were refused");

  const test::TemporaryDirectory adapterDir("splash-alora-native-adapter");
  const std::string fingerprint(64, 'b');
  test::writeFile(adapterDir.path() / "splash_base_binding.json",
                  "{\"target_model_sha256\":\"" + fingerprint + "\"}");
  test::writeFile(adapterDir.path() / "adapter_config.json",
      R"({"peft_type":"LORA","task_type":"CAUSAL_LM","target_modules":["lm_head"],"r":1,"lora_alpha":1,"alora_invocation_tokens":[1,2]})");
  const std::string prefix = "base_model.model.lm_head.";
  const std::string header = "{\"" + prefix +
      "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,2048],\"data_offsets\":[0,8192]},\"" +
      prefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[1024,1],\"data_offsets\":[8192,12288]}}";
  std::vector<uint8_t> file(sizeof(uint64_t) + header.size() + 12288);
  const uint64_t headerSize = header.size();
  std::memcpy(file.data(), &headerSize, sizeof(headerSize));
  std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
  test::writeFile(adapterDir.path() / "adapter_model.safetensors", file);
  model::QwenTargetDimensions dims;
  dims.layers = 4;
  dims.hiddenSize = 2048;
  dims.vocabularySize = 1024;
  auto source = std::make_shared<model::PeftAdapter>(adapterDir.path(), dims, fingerprint);
  auto adapter = std::make_shared<model::AdapterExecutionView>(resources->backend(), source);
  std::vector<uint32_t> prompt(97, 3);
  prompt[40] = 1;
  prompt[41] = 2;

  // A direct caller cannot bypass the scheduler's boundary contract. The
  // refusal precedes arena writes and leaves the lane usable.
  auto &executor = dynamic_cast<model::Runtime &>(*runtime);
  executor.beginColdRequest({.id = 900, .prompt = prompt, .maxNewTokens = 1, .adapter = adapter}, 0);
  const std::vector<uint32_t> pages{0, 1, 2, 3};
  ModelBatchItem crossing{.requestId = 900, .logicalPosition = 0, .tokenCount = 97,
                          .pageTable = pages, .pageTableRevision = 1};
  crossing.inputTokens = prompt;
  test::rejects([&] {
    static_cast<void>(executor.prefill({.kind = WorkKind::Prefill, .items = {{900, 97}}}, {&crossing, 1}));
  }, "prefill item crosses an aLoRA activation boundary", "direct crossing was accepted");
  executor.end(900);

  engine::EngineConfig config;
  engine::connectToGovernor(config, resources->memoryGovernor());
  config.maxContext = 512;
  config.vocabularySize = 1024;
  test::Events events;
  engine::Engine engine(config, resources->cache(), *runtime, events);
  resources->beginServing();
  for (uint64_t id = 901; id < 906; ++id) {
    auto lanePrompt = prompt;
    lanePrompt[0] = static_cast<uint32_t>(id - 898);
    auto request = test::request(id, lanePrompt);
    request.adapter = adapter;
    request.returnProgress = true;
    engine.submit(std::move(request));
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  while (!test::idle(engine) && std::chrono::steady_clock::now() < deadline) {
    static_cast<void>(engine.tick(0));
    std::this_thread::yield();
  }
  test::require(test::idle(engine) && events.failedCount == 0 && events.completedCount == 5,
                "resident sparse native engine did not complete the crossing prompts");
  for (uint64_t id = 901; id < 906; ++id) {
    const auto &progress = events.progress.at(id);
    test::require(std::ranges::find(progress, 40) != progress.end() && progress.back() == 97,
                  "native scheduler did not commit the activation cut and remaining rows");
  }
}


int main(int argc, char **argv) {
  if (argc != 2) return 2;
  try {
    metal::MetalBackend backend(argv[1]);
    const test::TemporaryDirectory dir("splash-alora-engine");
    const std::string fingerprint(64, 'a');
    test::writeFile(dir.path() / "splash_base_binding.json", "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(dir.path() / "adapter_config.json", R"({"peft_type":"LORA","task_type":"CAUSAL_LM","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"alora_invocation_tokens":[1,2]})");
    const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
    const std::string header = "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,4],\"data_offsets\":[0,16]},\"" + prefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[3,1],\"data_offsets\":[16,28]}}";
    const std::array<float, 7> factors{1, 0, 0, 1, 1, 2, -1};
    std::vector<uint8_t> file(sizeof(uint64_t) + header.size() + sizeof(factors));
    const uint64_t size = header.size();
    std::memcpy(file.data(), &size, sizeof(size));
    std::memcpy(file.data() + sizeof(size), header.data(), header.size());
    std::memcpy(file.data() + sizeof(size) + header.size(), factors.data(), sizeof(factors));
    test::writeFile(dir.path() / "adapter_model.safetensors", file);
    model::QwenTargetDimensions dims;
    dims.layers = 1; dims.hiddenSize = 4; dims.intermediateSize = 3; dims.vocabularySize = 4;
    auto source = std::make_shared<model::PeftAdapter>(dir.path(), dims, fingerprint);
    auto adapter = std::make_shared<model::AdapterExecutionView>(backend, source);
    test::FakeMemory memory(test::FakeMemory::Config{});
    auto governor = test::governorOver(backend, memory, {});
    engine::EngineConfig config;
    engine::connectToGovernor(config, *governor);
    test::EngineHarness h({.pages = 64, .engine = config});
    std::vector<uint32_t> prompt(97, 3);
    prompt[40] = 1; prompt[41] = 2;
    h.engine.submit(h.request(1, prompt));
    h.runUntilIdle();
    test::require(h.cache.lookup(prompt, {}).resumeBoundary() >= 64, "base fixture did not cache its state");
    std::optional<uint32_t> observed;
    h.model.requestObserver = [&](const ModelRequest &request, bool) { observed = request.adapterStartToken; };
    auto adapted = h.request(2, prompt);
    adapted.returnProgress = true;
    adapted.adapter = adapter;
    h.engine.submit(std::move(adapted));
    h.runUntilIdle();
    test::require(observed == 40 && h.events.starts.back() <= 32,
                  "engine admitted aLoRA with activation " + (observed ? std::to_string(*observed) : "unset") + " and boundary " + std::to_string(h.events.starts.back()));
    test::require(std::ranges::find(h.events.progress.at(2), 40) != h.events.progress.at(2).end(),
                  "engine did not commit a command at the activation boundary");
    std::map<uint64_t, std::pair<std::optional<uint32_t>, uint32_t>> admissions;
    h.model.requestObserver = [&](const ModelRequest &request, bool) {
      admissions[request.id] = {request.adapterStartToken, request.restoredTokens};
    };
    auto first = prompt;
    first[63] = 1;
    auto second = first;
    second[64] = 2;
    auto a = h.request(3, first), b = h.request(4, second);
    a.adapter = b.adapter = adapter;
    a.cacheSalt = b.cacheSalt = {19, 23};
    h.engine.submit(std::move(a));
    h.engine.submit(std::move(b));
    h.runUntilIdle();
    test::require(admissions.at(3).first == 40 && admissions.at(4).first == 63 &&
                      admissions.at(4).second == 32,
                  "engine did not share exactly the safe pre-activation page");
    auto absent = h.request(5, std::vector<uint32_t>(97, 3));
    absent.adapter = adapter;
    absent.cacheSalt = {29, 31};
    h.engine.submit(std::move(absent));
    h.runUntilIdle();
    test::require(admissions.at(5).first == UINT32_MAX,
                  "engine did not preserve the absent-invocation sentinel");
    bool resumedGeneratedInvocation = false;
    h.model.requestObserver = [&](const ModelRequest &request, bool resumed) {
      if (request.id == 6 && resumed) {
        test::require(model::aloraActivation(request.prompt, adapter->invocationTokens()) == 96,
                      "replay fixture did not contain a newly generated invocation");
        test::require(request.adapterStartToken == UINT32_MAX,
                      "replay changed the original absent activation");
        resumedGeneratedInvocation = true;
      }
    };
    h.model.decodeFinishes = false;
    h.model.decodeTokens = 1;
    h.model.poisonRequest = 6;
    h.model.poisonToken = 2;
    h.model.beginGrowthBlocked = [&] {
      return h.model.lastBeginId == 7 && h.model.requests.contains(6) &&
             h.model.requests.at(6).resident;
    };
    auto replayPrompt = std::vector<uint32_t>(97, 3);
    replayPrompt.back() = 1;
    auto background = h.request(6, replayPrompt);
    background.adapter = adapter;
    background.priority = engine::RequestPriority::Background;
    background.maxNewTokens = 8;
    background.cacheSalt = {37, 41};
    h.engine.submit(std::move(background));
    h.runUntil([&] { return h.events.outputs.contains(6); }, "replay fixture emitted no token", 1000);
    h.engine.submit(h.request(7, std::vector<uint32_t>(9, 3)));
    h.runUntilIdle();
    test::require(resumedGeneratedInvocation && h.events.failedCount == 0,
                  "request did not resume with its frozen activation");
    testProductionRuntime(argv[1]);
    std::cout << "aLoRA engine admission, shared-prefix, absence and replay checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << "aLoRA engine admission failed: " << error.what() << '\n';
    return 1;
  }
}
