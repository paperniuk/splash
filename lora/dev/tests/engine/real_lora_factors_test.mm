#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestGguf.hpp"
#include "model/AdapterExecution.hpp"
#include "model/Qwen4Exp.hpp"
#include "ops/LoRA.hpp"
#include "metal/abi/LoRA.h"
#include "metal/abi/MoE.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace splash;
namespace {
struct Case {
  std::string id, module;
  uint32_t layer;
  model::PeftProjection projection;
  uint32_t input, output, rank;
  float scale;
  int expert; // -1 ordinary; 512 shared slice; 0..511 routed
};
void write(const std::filesystem::path &path, const void *bytes, size_t count) {
  if (std::filesystem::exists(path)) throw std::runtime_error("refusing to overwrite " + path.string());
  std::ofstream out(path, std::ios::binary);
  out.write(static_cast<const char *>(bytes), count); out.close();
  test::require(bool(out), "cannot write " + path.string());
}
model::QwenTargetDimensions packedDimensions() {
  model::QwenTargetDimensions d;
  d.layers = 1; d.hiddenSize = 2; d.intermediateSize = 2;
  d.ffnKind = model::QwenFfnKind::SparseMoe; d.experts = 2;
  d.expertsPerToken = 1; d.expertIntermediateSize = 2; d.sharedExpertSlices = 0;
  return d;
}

template <class T> std::vector<uint8_t> bytesOf(const T &value) {
  const auto *first = reinterpret_cast<const uint8_t *>(value.data());
  return {first, first + value.size() * sizeof(value[0])};
}

// Check the actual published table offsets and saved factor bytes, including
// unusual 16-bit payloads whose bits would change if converted through float.
void packedControls(metal::MetalBackend &backend, const std::filesystem::path &root) {
  const std::string fingerprint(64, 'b');
  const auto flat = [&](std::string_view name, bool gateUp, uint32_t rank,
                        std::string_view type, const std::vector<uint8_t> &bBytes) {
    const auto path = root / name;
    std::filesystem::create_directories(path);
    const std::string binding = "{\"target_model_sha256\":\"" + fingerprint + "\"}";
    const std::string projection = gateUp ? "gate_up_proj" : "down_proj";
    const std::string config = "{\"peft_type\":\"LORA\",\"target_parameters\":[\"mlp.experts." + projection +
        "\"],\"r\":" + std::to_string(rank) + ",\"lora_alpha\":" + std::to_string(rank) + "}";
    write(path / "splash_base_binding.json", binding.data(), binding.size());
    write(path / "adapter_config.json", config.data(), config.size());
    const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.experts." + projection + ".";
    const size_t aBytes = 2 * rank * 2 * sizeof(float);
    const std::string header = "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[" +
        std::to_string(2 * rank) + ",2],\"data_offsets\":[0," + std::to_string(aBytes) + "]},\"" +
        prefix + "lora_B.weight\":{\"dtype\":\"" + std::string(type) + "\",\"shape\":[" +
        std::to_string(gateUp ? 4 : 2) + "," + std::to_string(2 * rank) + "],\"data_offsets\":[" +
        std::to_string(aBytes) + "," + std::to_string(aBytes + bBytes.size()) + "]}}";
    const uint64_t headerSize = header.size();
    std::vector<uint8_t> file(sizeof(headerSize) + headerSize + aBytes + bBytes.size());
    std::memcpy(file.data(), &headerSize, sizeof(headerSize));
    std::memcpy(file.data() + sizeof(headerSize), header.data(), headerSize);
    std::memcpy(file.data() + sizeof(headerSize) + headerSize + aBytes, bBytes.data(), bBytes.size());
    write(path / "adapter_model.safetensors", file.data(), file.size());
    auto source = std::make_shared<model::PeftAdapter>(path, packedDimensions(), fingerprint);
    return std::make_unique<model::AdapterExecutionView>(backend, source);
  };
  const std::array<float, 4> rankOneSource{10,20,30,40};
  auto rankOne = flat("rank-one", false, 1, "F32", bytesOf(rankOneSource));
  const auto *oneLayer = rankOne->expertLayer(0);
  test::require(oneLayer && oneLayer->maxRank == 1, "rank-one flat PEFT mapping missing");
  const auto *oneEntries = static_cast<const LoRAExpertEntry *>(oneLayer->entries.contents());
  const auto *oneWeights = static_cast<const uint8_t *>(oneLayer->weights.contents());
  const std::array<std::array<float, 2>, 2> rankOneExpected{{{{10,30}},{{20,40}}}};
  for (size_t expert = 0; expert < 2; ++expert) {
    const auto &entry = oneEntries[4 + expert];
    test::require(entry.rank == 1 && entry.bRowStride == 1 &&
        std::memcmp(oneWeights + entry.bOffset, rankOneExpected[expert].data(), sizeof(rankOneExpected[expert])) == 0,
        "rank-one flat PEFT B changed");
  }
  const std::array<uint16_t, 16> sourceBits{0x0001,0x8000,0x3f80,0x7b01,0x1234,0x7a01,0xfb80,0x3555,
                                             0x0002,0x8001,0x4000,0xfb01,0x5678,0xfa01,0x7b80,0x3c00};
  const std::array<std::array<uint16_t, 8>, 2> expectedBits{{
      {{0x0001,0x3f80,0x1234,0xfb80,0x0002,0x4000,0x5678,0x7b80}},
      {{0x8000,0x7b01,0x7a01,0x3555,0x8001,0xfb01,0xfa01,0x3c00}}}};
  for (const std::string type : {"BF16", "F16"}) {
    auto view = flat(type, true, 2, type, bytesOf(sourceBits));
    const auto *layer = view->expertLayer(0);
    test::require(layer && layer->maxRank == 2 && layer->factorMask == 3, "packed gate/up layer missing");
    const auto *entries = static_cast<const LoRAExpertEntry *>(layer->entries.contents());
    const auto *weights = static_cast<const uint8_t *>(layer->weights.contents());
    for (size_t expert = 0; expert < 2; ++expert)
      for (size_t projection = 0; projection < 2; ++projection) {
        const auto &entry = entries[projection * 2 + expert];
        test::require(entry.rank == 2 && entry.bRowStride == 2 && entry.bType == (type == "BF16" ? 1u : 2u) &&
            std::memcmp(weights + entry.bOffset, expectedBits[expert].data() + projection * 4, 4 * sizeof(uint16_t)) == 0,
            type + " packed gate/up B bits or split offset changed");
      }
  }
  // GGUF's 3D factors already use [expert, output, rank], and its packed
  // base bias has its own offsets independent of B's repacking.
  std::filesystem::create_directories(root);
  const auto gguf = root / "expert-major.gguf";
  const std::string binding = "{\"target_model_sha256\":\"" + fingerprint + "\"}";
  write(gguf.string() + ".splash-base.json", binding.data(), binding.size());
  const std::array<float, 8> a{1,0,0,1,1,0,0,1};
  const std::array<float, 8> b{10,30,1,3,20,40,2,4};
  const std::array<float, 4> bias{1,2,3,4};
  const auto file = test::gguf::file(
      {test::gguf::stringKey("general.architecture", "qwen35moe"),
       test::gguf::stringKey("general.type", "adapter"),
       test::gguf::stringKey("adapter.type", "lora"),
       test::gguf::float32Key("adapter.lora.alpha", 2)},
      {{"blk.0.ffn_gate_exps.weight.lora_a", {2,2,2}, model::ggml::kF32, bytesOf(a)},
       {"blk.0.ffn_gate_exps.weight.lora_b", {2,2,2}, model::ggml::kF32, bytesOf(b)},
       {"blk.0.ffn_gate_exps.bias", {2,2}, model::ggml::kF32, bytesOf(bias)}});
  write(gguf, file.data(), file.size());
  auto source = std::make_shared<model::PeftAdapter>(gguf, packedDimensions(), fingerprint);
  model::AdapterExecutionView view(backend, source);
  const auto *layer = view.expertLayer(0);
  test::require(layer && layer->maxRank == 2, "3D expert-major mapping missing");
  const auto *entries = static_cast<const LoRAExpertEntry *>(layer->entries.contents());
  const auto *weights = static_cast<const uint8_t *>(layer->weights.contents());
  for (size_t expert = 0; expert < 2; ++expert) {
    const auto &entry = entries[expert];
    test::require(entry.rank == 2 && entry.bRowStride == 2 && entry.hasBaseBias &&
        std::memcmp(weights + entry.bOffset, b.data() + expert * 4, 4 * sizeof(float)) == 0 &&
        std::memcmp(weights + entry.baseBiasOffset, bias.data() + expert * 2, 2 * sizeof(float)) == 0,
        "3D expert-major factor or base bias changed");
  }
  std::cout << "rank-one, gate/up 16-bit and 3D expert-major controls passed\n";
}
// PEFT ParamWrapper's B is [output, rank, expert]; A is [expert, rank, input].
// This fixture exercises its real loader and the production ordinary and fused kernels.
void packedRankTwo(metal::MetalBackend &backend, const std::filesystem::path &directory) {
  std::filesystem::create_directories(directory);
  const std::string fingerprint(64, 'b');
  const std::string binding = "{\"target_model_sha256\":\"" + fingerprint + "\"}";
  const std::string config = R"({"peft_type":"LORA","target_parameters":["mlp.experts.down_proj"],"r":2,"lora_alpha":2})";
  write(directory / "splash_base_binding.json", binding.data(), binding.size());
  write(directory / "adapter_config.json", config.data(), config.size());
  const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.experts.down_proj.";
  const std::string header = "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[4,2],\"data_offsets\":[0,32]},\"" +
      prefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[32,64]}}";
  const std::array<float, 16> factors{1,0,0,1, 1,0,0,1, 10,20,30,40, 1,2,3,4};
  const uint64_t headerSize = header.size();
  std::vector<uint8_t> file(sizeof(headerSize) + header.size() + sizeof(factors));
  std::memcpy(file.data(), &headerSize, sizeof(headerSize));
  std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
  std::memcpy(file.data() + sizeof(headerSize) + header.size(), factors.data(), sizeof(factors));
  write(directory / "adapter_model.safetensors", file.data(), file.size());
  model::QwenTargetDimensions dimensions;
  dimensions.layers = 1; dimensions.hiddenSize = 2; dimensions.intermediateSize = 2;
  dimensions.ffnKind = model::QwenFfnKind::SparseMoe; dimensions.experts = 2;
  dimensions.expertsPerToken = 1; dimensions.expertIntermediateSize = 2; dimensions.sharedExpertSlices = 0;
  auto source = std::make_shared<model::PeftAdapter>(directory, dimensions, fingerprint);
  model::AdapterExecutionView view(backend, source);
  const auto *layer = view.expertLayer(0);
  test::require(layer && layer->maxRank == 2, "missing packed rank-two expert layer");
  const auto input = test::sharedBuffer(backend, 8), output = test::sharedBuffer(backend, 8), scratch = test::sharedBuffer(backend, 16);
  const auto tiles = test::sharedBuffer(backend, 2 * sizeof(MoeTileDescriptor));
  const auto count = test::sharedBuffer(backend, sizeof(MoeTileCount));
  const auto routes = test::sharedBuffer(backend, 2 * sizeof(uint32_t));
  auto *x = static_cast<uint16_t *>(input.contents());
  for (uint32_t row = 0; row < 2; ++row) { x[2 * row] = test::floatToBf16(1); x[2 * row + 1] = test::floatToBf16(2); }
  const std::array<MoeTileDescriptor, 2> descriptors{{{0,1,0,0},{1,1,1,0}}};
  std::memcpy(tiles.contents(), descriptors.data(), sizeof(descriptors));
  std::memset(count.contents(), 0, count.sizeBytes()); static_cast<MoeTileCount *>(count.contents())->tiles = 2;
  const std::array<uint32_t, 2> routeIds{0,1}; std::memcpy(routes.contents(), routeIds.data(), sizeof(routeIds));
  const auto check = [&] {
    const auto *y = static_cast<const uint16_t *>(output.contents());
    const std::array<float, 4> expected{70,7,100,10};
    for (size_t i = 0; i < expected.size(); ++i)
      test::require(test::bf16ToFloat(y[i]) == expected[i], "rank-two packed expert output at " + std::to_string(i) + " got " + std::to_string(test::bf16ToFloat(y[i])) + " expected " + std::to_string(expected[i]));
  };
  std::memset(output.contents(), 0, output.sizeBytes());
  const LoRAExpertParams ordinary{1,1,2,0,2,2,2,2,0,2,0};
  metal::CommandGraph graph;
  graph.add("lora_expert_down", {input,tiles,count,routes,layer->weights,layer->entries,scratch},ordinary,{1,2,1});
  graph.add("lora_expert_up", {scratch,tiles,count,routes,layer->weights,layer->entries,output},ordinary,{1,2,1});
  (void)backend.submitCommandAsync(graph.dispatches()).wait(); check(); std::cout << "ordinary passed\n";
  std::memset(output.contents(), 0, output.sizeBytes());
  MoeLoraFuseParams params{};
  params.base.input_size = 2; params.base.output_size = 2; params.base.experts = 2;
  params.base.tiles = MOE_TILES_ALL; params.base.routes_per_row = 1;
  params.groupedRoutesAddress = 0; params.laneRowsAddress = 1; params.ownerAddressBase = 2;
  params.ownerCount = 1; params.maxGroupedRows = 2; params.presentMask = 1;
  params.rowBegin[0] = 0; params.rowEnd[0] = 2; params.rankStride[0] = 2;
  auto addresses = std::make_shared<std::vector<metal::MetalBuffer>>(
      std::initializer_list<metal::MetalBuffer>{routes,routes,layer->weights,layer->entries,view.scratch()});
  metal::CommandGraph fused;
  fused.add("lora_expert_down_ax_fused", {input,tiles,count},params,{1,2,1},{256,1,1}); fused.addresses(addresses,true);
  fused.add("lora_expert_down_apply_fused", {input,output,tiles,count},params,{1,2,1},{256,1,1}); fused.addresses(addresses);
  (void)backend.submitCommandAsync(fused.dispatches()).wait(); check();
  std::cout << "rank-two packed PEFT expert ordinary and fused kernels passed\n";
  packedControls(backend, directory / "controls");
}
void fusedHeretic(metal::MetalBackend &backend, const std::filesystem::path &directory) {
  const auto sourcePath = std::filesystem::current_path() / "build/lora-functional/flash/adapters/heretic";
  auto source = std::make_shared<model::PeftAdapter>(sourcePath, model::Qwen4ExpLayout{},
      "03fc8167a9bbdb672b9996b7b873e04f8d8fa9190cf885f2ee568d355a0a4c15");
  test::require(source->pairs().size() == 144, "full Heretic import count differs");
  model::AdapterExecutionView view(backend, source);
  const auto *layer = view.expertLayer(0);
  test::require(layer && layer->maxRank == 1 && (layer->factorMask & 4), "missing packed expert down layer");
  const auto *entries = static_cast<const LoRAExpertEntry *>(layer->entries.contents());
  for (uint32_t expert : {17u, 511u}) {
    const auto &e = entries[2 * 513 + expert];
    test::require(e.rank == 1 && e.inputSize == 640 && e.outputSize == 2560 && e.bRowStride == 1 &&
                  e.aType == 1 && e.bType == 1 && e.scale == 1, "packed expert entry mismatch");
  }
  std::filesystem::create_directories(directory);
  const auto input = test::sharedBuffer(backend, 2 * 640 * 2), grouped = test::sharedBuffer(backend, 2 * 2560 * 2);
  const auto residual = test::sharedBuffer(backend, 2560 * 2), combined = test::sharedBuffer(backend, 2560 * 2);
  const auto tiles = test::sharedBuffer(backend, 2 * sizeof(MoeTileDescriptor));
  const auto count = test::sharedBuffer(backend, sizeof(MoeTileCount));
  const auto routes = test::sharedBuffer(backend, 2 * sizeof(uint32_t));
  const auto weights = test::sharedBuffer(backend, 2 * sizeof(float));
  auto *x = static_cast<uint16_t *>(input.contents());
  for (uint32_t i = 0; i < 2 * 640; ++i) x[i] = test::floatToBf16(float(int(i % 31) - 15) / 32.0F);
  std::memset(grouped.contents(), 0, grouped.sizeBytes());
  std::memset(residual.contents(), 0, residual.sizeBytes());
  std::memset(combined.contents(), 0, combined.sizeBytes());
  const std::array<MoeTileDescriptor, 2> descriptors{{{17,1,0,0},{511,1,1,0}}};
  std::memcpy(tiles.contents(), descriptors.data(), sizeof(descriptors));
  std::memset(count.contents(), 0, count.sizeBytes()); static_cast<MoeTileCount *>(count.contents())->tiles = 2;
  const std::array<uint32_t, 2> routeIds{0,1}; const std::array<float,2> routeWeights{0.25F,0.625F};
  std::memcpy(routes.contents(), routeIds.data(), sizeof(routeIds));
  std::memcpy(weights.contents(), routeWeights.data(), sizeof(routeWeights));
  write(directory / "input.bf16", input.contents(), input.sizeBytes());
  write(directory / "base.bf16", grouped.contents(), grouped.sizeBytes());
  write(directory / "residual.bf16", residual.contents(), residual.sizeBytes());
  write(directory / "routes.u32", routes.contents(), routes.sizeBytes());
  write(directory / "weights.f32", weights.contents(), weights.sizeBytes());
  MoeLoraFuseParams params{};
  params.base.input_size = 2560; params.base.output_size = 640; params.base.experts = 512;
  params.base.tiles = MOE_TILES_ALL; params.base.routes_per_row = 2;
  params.groupedRoutesAddress = 0; params.laneRowsAddress = 1; params.ownerAddressBase = 2;
  params.ownerCount = 1; params.maxGroupedRows = 2; params.sharedSlices = 1; params.presentMask = 1;
  params.rowBegin[0] = 0; params.rowEnd[0] = 1; params.rankStride[0] = 1;
  auto addresses = std::make_shared<std::vector<metal::MetalBuffer>>(
      std::initializer_list<metal::MetalBuffer>{routes, routes, layer->weights, layer->entries, view.scratch()});
  metal::CommandGraph graph;
  graph.add("lora_expert_down_ax_fused", {input, tiles, count}, params, {1,2,1}, {256,1,1});
  graph.addresses(addresses, true);
  graph.add("lora_expert_down_apply_fused", {input, grouped, tiles, count}, params, {1,2,1}, {256,1,1});
  graph.addresses(addresses);
  graph.add("moe_combine", {grouped, routes, weights, residual, combined}, MoeCombineParams{1,2560,2}, {1,10,1});
  (void)backend.submitCommandAsync(graph.dispatches()).wait();
  write(directory / "grouped.bf16", grouped.contents(), grouped.sizeBytes());
  write(directory / "combined.bf16", combined.contents(), combined.sizeBytes());
  const std::string manifest = "{\"adapter_path\":\"" + sourcePath.string() +
      "\",\"module\":\"base_model.model.model.language_model.layers.0.mlp.experts\","
      "\"expert_ids\":[17,511],\"route_weights\":[0.25,0.625],\"rank\":1,\"scale\":1,"
      "\"input_shape\":[2,640],\"grouped_shape\":[2,2560],\"combined_shape\":[2560],"
      "\"input_dtype\":\"BF16\",\"output_dtype\":\"BF16\",\"base\":\"zero\","
      "\"limitation\":\"standalone production fused LoRA and combine, not quantized base or whole MoE dispatch\"}\n";
  write(directory / "manifest.json", manifest.data(), manifest.size());
  std::cout << "Heretic fused expert and combine captured\n";
}
void run(metal::MetalBackend &backend, const std::filesystem::path &directory) {
  using P = model::PeftProjection;
  const std::filesystem::path root = std::filesystem::current_path();
  const auto codex = root / "build/lora-functional/qwen4/adapters/codex";
  const auto pi = root / "build/lora-functional/qwen4/adapters/pi";
  const auto heretic = root / "build/lora-functional/flash/adapters/heretic";
  auto a = std::make_shared<model::PeftAdapter>(codex, model::kQwen4_35BLayout,
      "c18d46d96a7be213c6395152e7ec6f2739f5270b35eb7ab4bc3a93945bf45edd");
  auto b = std::make_shared<model::PeftAdapter>(pi, model::kQwen4_35BLayout,
      "c18d46d96a7be213c6395152e7ec6f2739f5270b35eb7ab4bc3a93945bf45edd");
  auto f = std::make_shared<model::PeftAdapter>(heretic, model::Qwen4ExpLayout{},
      "03fc8167a9bbdb672b9996b7b873e04f8d8fa9190cf885f2ee568d355a0a4c15");
  test::require(a->pairs().size() == 40 && b->pairs().size() == 2 && f->pairs().size() == 144,
                "complete adapter pair counts differ from pinned packages");
  model::AdapterExecutionView av(backend, a), bv(backend, b), fv(backend, f);
  const std::vector<Case> cases{
    {"codex_q", "base_model.model.model.language_model.layers.39.self_attn.q_proj", 39,P::AttentionQ,2048,8192,32,2,-1},
    {"codex_k", "base_model.model.model.language_model.layers.39.self_attn.k_proj", 39,P::AttentionK,2048,512,32,2,-1},
    {"codex_v", "base_model.model.model.language_model.layers.39.self_attn.v_proj", 39,P::AttentionV,2048,512,32,2,-1},
    {"codex_o", "base_model.model.model.language_model.layers.39.self_attn.o_proj", 39,P::AttentionOutput,4096,2048,32,2,-1},
    {"pi_q", "base_model.model.model.layers.39.self_attn.q_proj", 39,P::AttentionQ,2048,8192,8,2,-1},
    {"pi_v", "base_model.model.model.layers.39.self_attn.v_proj", 39,P::AttentionV,2048,512,8,2,-1},
    {"heretic_gdn", "base_model.model.model.language_model.layers.0.linear_attn.out_proj", 0,P::GdnOutput,6144,2560,1,1,-1},
    {"heretic_attn", "base_model.model.model.language_model.layers.3.self_attn.o_proj", 3,P::AttentionOutput,6144,2560,1,1,-1},
    {"heretic_shared", "base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj", 0,P::SharedDown,640,2560,1,1,512},
    {"heretic_expert_0", "base_model.model.model.language_model.layers.0.mlp.experts", 0,P::ExpertDown,640,2560,1,1,0},
    {"heretic_expert_17", "base_model.model.model.language_model.layers.0.mlp.experts", 0,P::ExpertDown,640,2560,1,1,17},
    {"heretic_expert_257", "base_model.model.model.language_model.layers.0.mlp.experts", 0,P::ExpertDown,640,2560,1,1,257},
    {"heretic_expert_511", "base_model.model.model.language_model.layers.0.mlp.experts", 0,P::ExpertDown,640,2560,1,1,511},
  };
  std::filesystem::create_directories(directory);
  const auto manifestPath = directory / "manifest.json";
  test::require(!std::filesystem::exists(manifestPath), "output manifest already exists");
  std::ofstream manifest(manifestPath);
  test::require(bool(manifest), "cannot create manifest");
  manifest << "{\"cases\":[\n";
  for (size_t i = 0; i < cases.size() * 2; ++i) {
    const Case &c = cases[i / 2];
    const std::string id = c.id + (i % 2 ? "_base" : "_zero");
    const bool isA = c.id.starts_with("codex"), isB = c.id.starts_with("pi");
    const auto &view = isA ? av : isB ? bv : fv;
    const auto &src = isA ? codex : isB ? pi : heretic;
    const auto x = test::sharedBuffer(backend, uint64_t{c.input} * 2);
    const auto guarded = test::sharedBuffer(backend, uint64_t{c.output + 16} * 2);
    auto *guards = static_cast<uint16_t *>(guarded.contents());
    std::fill_n(guards, c.output + 16, uint16_t{0x5a5a});
    const auto y = backend.view(guarded, 16, uint64_t{c.output} * 2);
    const auto scratch = test::sharedBuffer(backend, uint64_t{c.rank} * 4);
    auto *xv = static_cast<uint16_t *>(x.contents());
    for (uint32_t k = 0; k < c.input; ++k)
      xv[k] = test::floatToBf16(float(int(k % 31) - 15) / 32.0F);
    std::fill_n(static_cast<uint16_t *>(y.contents()), c.output, test::floatToBf16(i % 2 ? 0.25F : 0.0F));
    const std::string inputFile = id + ".input.bf16", baseFile = id + ".base.bf16", outputFile = id + ".output.bf16";
    write(directory/inputFile, x.contents(), x.sizeBytes());
    write(directory/baseFile, y.contents(), y.sizeBytes());
    metal::CommandGraph graph;
    if (c.expert < 0) {
      const auto *m = view.find({c.layer,c.projection,0});
      test::require(m && m->input == c.input && m->output == c.output && m->rank == c.rank && m->scale == c.scale &&
                    m->aType == (isA || isB ? 0u : 1u) && m->bType == (isA || isB ? 0u : 1u),
                    "ordinary mapped LoRA missing or has unexpected shape/type " + c.id);
      ops::addLoRA(graph, x, *m, y, scratch, 1, c.input, c.output);
      (void)backend.submitCommandAsync(graph.dispatches()).wait();
    } else {
      const auto *layer = view.expertLayer(c.layer);
      test::require(layer && (layer->factorMask & 4) && layer->maxRank == 1, "missing real expert factors");
      const auto *table = static_cast<const LoRAExpertEntry *>(layer->entries.contents());
      const auto &entry = table[2 * 513 + c.expert];
      test::require(entry.rank == 1 && entry.inputSize == 640 && entry.outputSize == 2560 && entry.scale == 1 &&
                    entry.aType == 1 && entry.bType == 1 && entry.bRowStride == 1,
                    "expert mapping dimensions or packed B stride differ");
      const auto tiles = test::sharedBuffer(backend, sizeof(MoeTileDescriptor));
      const auto counts = test::sharedBuffer(backend, sizeof(MoeTileCount));
      const auto routes = test::sharedBuffer(backend, sizeof(uint32_t));
      *static_cast<MoeTileDescriptor *>(tiles.contents()) = {uint32_t(c.expert),1,0,0};
      std::memset(counts.contents(), 0, counts.sizeBytes()); static_cast<MoeTileCount *>(counts.contents())->tiles = 1;
      *static_cast<uint32_t *>(routes.contents()) = 0;
      const LoRAExpertParams params{1,1,512,1,2,1,640,2560,0,1,0};
      graph.add("lora_expert_down", {x,tiles,counts,routes,layer->weights,layer->entries,scratch},params,{1,1,1});
      graph.add("lora_expert_up", {scratch,tiles,counts,routes,layer->weights,layer->entries,y},params,{1,1,1});
      (void)backend.submitCommandAsync(graph.dispatches()).wait();
    }
    for (uint32_t guard = 0; guard < 8; ++guard)
      test::require(guards[guard] == 0x5a5a && guards[8 + c.output + guard] == 0x5a5a, "LoRA wrote outside target slice");
    write(directory/outputFile, y.contents(), y.sizeBytes());
    manifest << "{\"id\":" << std::quoted(id) << ",\"adapter_path\":" << std::quoted(src.string())
             << ",\"module\":" << std::quoted(c.module) << ",\"expert_id\":";
    if (c.expert < 0 || c.expert == 512) manifest << "null"; else manifest << c.expert;
    manifest << ",\"input_size\":" << c.input << ",\"output_size\":" << c.output << ",\"rank\":" << c.rank
             << ",\"scale\":" << c.scale << ",\"output_stride\":" << c.output << ",\"output_offset\":0,\"guard_elements_each_side\":8,\"input_dtype\":\"BF16\",\"base_dtype\":\"BF16\",\"output_dtype\":\"BF16\","
             << "\"input_file\":" << std::quoted(inputFile) << ",\"base_file\":" << std::quoted(baseFile)
             << ",\"output_file\":" << std::quoted(outputFile) << "}" << (i+1 == cases.size() * 2 ? "\n" : ",\n");
    std::cout << "real factor capture " << id << " captured\n";
  }
  manifest << "]}\n"; manifest.close();test::require(bool(manifest), "cannot write manifest");
}
}
int main(int argc,char **argv) {
  try { if (argc != 3 && argc != 4) throw std::invalid_argument("usage: real-lora-factors METALLIB EMPTY_OUTPUT_DIR [fused-heretic]");
    metal::MetalBackend backend(argv[1]);
    if (argc == 4) { if (std::string_view(argv[3]) == "packed-rank-two") packedRankTwo(backend,argv[2]);
      else if (std::string_view(argv[3]) == "fused-heretic") fusedHeretic(backend,argv[2]);
      else throw std::invalid_argument("unknown scope"); }
    else run(backend,argv[2]); return 0;
  } catch (const std::exception &e) {std::cerr << "real-lora-factors: " << e.what() << '\n';return 1;}
}
