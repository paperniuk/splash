#include "LinearNumerics.hpp"
#include "AneProgramFixture.hpp"
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/DenseLinear.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/LoRA.hpp"
#include "ops/LogitFinish.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/NgramEmbedding.hpp"
#include "ops/RowCopy.hpp"
#include "ops/Vision.hpp"
#include "model/AdapterExecution.hpp"
#include "model/ModelFactory.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/Qwen4ExpTarget.hpp"
#include "model/QwenTarget.hpp"
#include "metal/abi/LoRA.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/GDN.h"
#include "metal/abi/MoE.h"
#include "metal/abi/QuantFormat.h"
#include "metal/abi/Vision.h"
#include "metal/abi/VerifyTree.h"

#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

using namespace splash;

namespace splash::model {
class Qwen4ExpTargetTestAccess final {
public:
  static Qwen4Scratch ple(Qwen4ExpTarget &target, metal::CommandGraph &graph,
                          const QwenTargetPrefillBuffers &buffers,
                          std::span<const QwenTargetPrefillSequence> owners,
                          const QwenTargetDecodeBuffers &decode, metal::MetalBuffer streams,
                          metal::MetalBuffer indices, metal::MetalBuffer convolution, uint32_t layer) {
    SpilledKvReads spilled;
    QwenTarget::PrefillStep base{graph, buffers, owners, decode.step.rows, {}, spilled};
    base.decode = &decode;
    base.layer = layer;
    Qwen4ExpTarget::PrefillStep step{std::move(base)};
    step.scratch = target.steps_.verifyScratch(decodeStorageRows(target.geometry_.lanes));
    step.scratch.streams = std::move(streams);
    step.scratch.pleIndices = std::move(indices);
    step.scratch.pleConvolution = std::move(convolution);
    target.addPle(step, layer);
    return step.scratch;
  }
  static void capturePle(Qwen4ExpTarget &target, metal::CommandGraph &graph, Qwen4Scratch scratch,
                         uint32_t first, metal::MetalBuffer before, metal::MetalBuffer captured, uint32_t rows) {
    target.addCaptureHistory(graph, scratch, first, std::move(before),
                             {.row = rows, .auxiliary = std::move(captured)});
  }

  static Qwen4Scratch qsa(Qwen4ExpTarget &target, metal::CommandGraph &graph,
                          const QwenTargetPrefillBuffers &buffers,
                          std::span<const QwenTargetPrefillSequence> owners,
                          const QwenTargetDecodeBuffers &decode, const Qwen4IndexerWeights &indexer) {
    SpilledKvReads spilled;
    QwenTarget::PrefillStep base{graph, buffers, owners, decode.step.rows, {}, spilled};
    base.decode = &decode;
    base.layer = 3;
    Qwen4ExpTarget::PrefillStep step{std::move(base)};
    step.scratch = target.steps_.verifyScratch(decodeStorageRows(target.geometry_.lanes));
    const std::array<uint32_t, 3> positions{};
    for (uint32_t lane = 0; lane < positions.size(); ++lane)
      target.steps_.prepareVerifyLane(lane, 0, owners[lane].request);
    step.laneBlocks = target.steps_.verifyBlocks(positions);
    const std::array<uint32_t, 1> offsets{};
    step.indexOffsets = offsets;
    static_cast<void>(target.addDecodeQsa(step, indexer));
    return step.scratch;
  }

  static void mix(Qwen4ExpTarget &target, metal::CommandGraph &graph,
                  const QwenTargetPrefillBuffers &buffers,
                  std::span<const QwenTargetPrefillSequence> owners,
                  const QwenTargetDecodeBuffers &decode, metal::MetalBuffer streams,
                  const Qwen4HyperWeights &weights, metal::MetalBuffer output,
                  bool finalMix = false, uint32_t finalLayer = 0) {
    SpilledKvReads spilled;
    QwenTarget::PrefillStep base{graph, buffers, owners, decode.step.rows, {}, spilled};
    base.decode = &decode;
    Qwen4ExpTarget::PrefillStep step{std::move(base)};
    if (finalMix) step.layer = finalLayer;
    step.scratch = target.steps_.verifyScratch(decodeStorageRows(target.geometry_.lanes));
    step.scratch.streams = std::move(streams);
    target.addMix(step, weights, std::move(output), false,
                  finalMix ? PeftProjection::HyperFinalDown : PeftProjection::HyperAttentionDown,
                  finalMix ? PeftProjection::HyperFinalUp : PeftProjection::HyperAttentionUp);
  }
};
}

namespace {
class DensePrefillHarness final : public model::QwenTarget {
public:
  DensePrefillHarness(const model::QwenTargetWeightsBase &weights, const model::QwenTargetGeometry &geometry,
                      metal::MetalBackend &backend, const ops::ExecutionPlans &plans)
      : QwenTarget(weights, geometry, backend, plans) {}

  void dense(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
             std::span<const model::QwenTargetPrefillSequence> sequences, uint32_t rows,
             std::span<const uint32_t> readRows, const ops::NormWeights &norm,
             ops::SwiGluProjections ffn, metal::MetalBuffer residual, metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, rows, {}, spilled};
    step.readRows.assign(readRows.begin(), readRows.end());
    addPrefillDenseFfn(step, 0, norm, ffn, std::move(residual), std::move(output));
  }

  void decodeHead(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                  std::span<const model::QwenTargetPrefillSequence> sequences,
                  const model::QwenTargetDecodeBuffers &decode, const ops::NormWeights &norm,
                  metal::MetalBuffer hidden, metal::MetalBuffer finalHidden, metal::MetalBuffer logits) const {
    addNormalizedHead(graph, operators_.decodeLinear(), norm, std::move(hidden), std::move(finalHidden),
                      std::move(logits), decode.step.rows, buffers.linearScratch, buffers.laneRows,
                      decode.step.laneCap, sequences);
  }

  void decodeMixerNorm(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                       std::span<const model::QwenTargetPrefillSequence> sequences,
                       const model::QwenTargetDecodeBuffers &decode, const ops::NormWeights &norm,
                       metal::MetalBuffer input) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, decode.step.rows, {}, spilled};
    step.decode = &decode;
    addMixerNorm(step, std::move(input), norm, ops::LinearInput::Plain);
  }

  void hostHead(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                std::span<const model::QwenTargetPrefillSequence> owners, const ops::NormWeights &norm,
                metal::MetalBuffer hidden, metal::MetalBuffer normalized, metal::MetalBuffer logits) const {
    addNormalizedHead(graph, operators_.linear(), norm, std::move(hidden), std::move(normalized),
                      std::move(logits), static_cast<uint32_t>(owners.size()), buffers.linearScratch,
                      {}, 1, owners, true);
  }

  ops::MoeBuffers decodeMoeRouting(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                                    std::span<const model::QwenTargetPrefillSequence> owners,
                                    const model::QwenTargetDecodeBuffers &decode, const ops::NormWeights &norm,
                                    const ops::BlockMoeWeights &weights, ops::MoePlan plan,
                                    metal::MetalBuffer residual, metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, owners, decode.step.rows, {}, spilled};
    step.decode = &decode;
    step.moe = std::move(plan);
    addPrefillMoeRouting(step, norm, weights, std::move(residual), std::move(output));
    return step.ffn;
  }

  void decodeDense(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                   std::span<const model::QwenTargetPrefillSequence> sequences,
                   const model::QwenTargetDecodeBuffers &decode, const ops::NormWeights &norm,
                   ops::SwiGluProjections ffn, metal::MetalBuffer residual, metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, decode.step.rows, {}, spilled};
    step.decode = &decode;
    addPrefillDenseFfn(step, 0, norm, ffn, std::move(residual), std::move(output));
  }

  void decodeProjection(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                        std::span<const model::QwenTargetPrefillSequence> sequences,
                        const model::QwenTargetDecodeBuffers &decode, metal::MetalBuffer input,
                        metal::MetalBuffer output, uint32_t width) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, decode.step.rows, {}, spilled};
    step.decode = &decode;
    step.layer = 0;
    addPrefillLoRA(step, model::PeftProjection::DenseGate, std::move(input), width,
                   std::move(output), width);
  }

  void decodeSavedInput(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                        std::span<const model::QwenTargetPrefillSequence> sequences,
                        const model::QwenTargetDecodeBuffers &decode, const ops::Projection &base,
                        metal::MetalBuffer input, metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, decode.step.rows, {}, spilled};
    step.decode = &decode;
    const std::array kinds{model::PeftProjection::AttentionQ, model::PeftProjection::AttentionK,
                           model::PeftProjection::AttentionV};
    const std::array offsets{0u, 256u, 512u, 768u};
    if (!addSelectedInputProjection(step, base, input, output, kinds, offsets, true))
      throw std::logic_error("saved input fixture did not select its projection");
  }

  void decodeSavedGdnInput(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                           std::span<const model::QwenTargetPrefillSequence> sequences,
                           const model::QwenTargetDecodeBuffers &decode, const ops::Projection &base,
                           metal::MetalBuffer input, metal::MetalBuffer output, uint32_t heads = 4) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, decode.step.rows, {}, spilled};
    step.decode = &decode;
    const std::array kinds{model::PeftProjection::GdnQkv, model::PeftProjection::GdnZ,
                           model::PeftProjection::GdnB, model::PeftProjection::GdnA};
    const std::array offsets{0u, 512u, 768u, 768u + heads, 768u + 2 * heads};
    if (!addSelectedInputProjection(step, base, input, output, kinds, offsets, false))
      throw std::logic_error("saved GDN input fixture did not select its projection");
  }

  void decodeSavedGdnOutput(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                            std::span<const model::QwenTargetPrefillSequence> sequences,
                            const model::QwenTargetDecodeBuffers &decode, const ops::Projection &base,
                            metal::MetalBuffer input, metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, decode.step.rows, {}, spilled};
    step.decode = &decode;
    if (!addSelectedOutputProjection(step, model::PeftProjection::GdnOutput, base, input, output,
                                     {64, 2, 4}))
      throw std::logic_error("saved GDN output fixture did not select its projection");
  }

  void gdnOutputLoRA(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                     std::span<const model::QwenTargetPrefillSequence> sequences,
                     metal::MetalBuffer input, metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, 1, {}, spilled};
    addPrefillLoRA(step, model::PeftProjection::GdnOutput, std::move(input), 256,
                   std::move(output), 256, 0, {64, 2, 4});
  }

  void decodeSavedBeta(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                       std::span<const model::QwenTargetPrefillSequence> sequences,
                       const model::QwenTargetDecodeBuffers &decode, metal::MetalBuffer input,
                       metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, decode.step.rows, {}, spilled};
    step.decode = &decode;
    addSavedProjection(step, model::PeftProjection::GdnB, input, output, 16, 4);
  }

  void decodeSavedOutput(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                         std::span<const model::QwenTargetPrefillSequence> sequences,
                         const model::QwenTargetDecodeBuffers &decode, const ops::Projection &base,
                         metal::MetalBuffer input, metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, decode.step.rows, {}, spilled};
    step.decode = &decode;
    step.layer = 0;
    if (!addSelectedOutputProjection(step, model::PeftProjection::AttentionOutput, base, input, output))
      throw std::logic_error("saved output fixture did not select its projection");
  }

  void mixerOutputFloat(metal::CommandGraph &graph, const model::QwenTargetPrefillBuffers &buffers,
                        std::span<const model::QwenTargetPrefillSequence> sequences, uint32_t rows,
                        model::PeftProjection kind, const ops::Projection &base,
                        metal::MetalBuffer input, metal::MetalBuffer output) const {
    model::SpilledKvReads spilled;
    PrefillStep step{graph, buffers, sequences, rows, {}, spilled};
    const auto plan = operators_.linear().accumulatorPlan(base, rows);
    addMixerOutputProjectionFloat(step, kind, base, std::move(input), std::move(output), plan, {});
  }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &,
      std::span<const model::QwenTargetPrefillChunk>, const kv::PageStorage &,
      model::SpilledKvReads &, model::QwenPrefillLayers, ops::AneFfn *) override {
    throw std::logic_error("dense fixture does not run a full target");
  }
  void addHeadBatch(metal::CommandGraph &, metal::MetalBuffer, metal::MetalBuffer,
                    metal::MetalBuffer, uint32_t, ops::LinearScratch) const override {
    throw std::logic_error("dense fixture does not run a head");
  }
};
}

int main(int argc, char **argv) {
  if (argc != 2 && argc != 4) return 2;
  try {
    metal::MetalBackend backend(argv[1]);
    if (argc == 4 && std::string_view(argv[2]) == "--production-ane-event") {
      test::AneSum sum(backend);
      ane::Program program(sum.mil("production_event"), {}, {std::chrono::seconds(120), {}});
      std::mt19937 random(17);
      sum.fill(random);
      test::require(sum.evaluate(program, sum.bind(program, "production_event"), std::chrono::seconds(10)) == true &&
                        sum.summed(), "production ANE ordinary event failed");
      std::cout << "production ANE ordinary event PASS\n";
      return 0;
    }
    // The first token has no update, despite nonzero factors. Rounding its
    // projection before cancellation against the residual loses the result.
    {
      const auto x = test::sharedBuffer(backend, 2 * sizeof(uint16_t));
      const auto a = test::sharedBuffer(backend, sizeof(uint16_t));
      const auto b = test::sharedBuffer(backend, sizeof(uint16_t));
      const auto base = test::sharedBuffer(backend, 2 * sizeof(float));
      const auto residual = test::sharedBuffer(backend, 2 * sizeof(uint16_t));
      const auto result = test::sharedBuffer(backend, 2 * sizeof(uint16_t));
      auto *tokens = static_cast<uint16_t *>(x.contents());
      tokens[0] = 0;
      tokens[1] = test::floatToBf16(1.0F);
      *static_cast<uint16_t *>(a.contents()) = test::floatToBf16(1.0F);
      *static_cast<uint16_t *>(b.contents()) = test::floatToBf16(0x1p-8F);
      std::fill_n(static_cast<float *>(base.contents()), 2, 1.0F + 0x1p-9F);
      std::fill_n(static_cast<uint16_t *>(residual.contents()), 2, test::floatToBf16(-1.0F));
      const ops::LoRAMatrices factors{.a = a, .b = b, .input = 1, .output = 1,
          .rank = 1, .aType = 1, .bType = 1, .scale = 1.0F, .bias = {}, .baseBias = {}, .doraFactor = {}};
      metal::CommandGraph graph;
      ops::addLoRAFloatOutput(graph, x, factors, base, {}, 0, 2, 1, 1);
      ops::addLoRAResidual(graph, base, residual, result, 2);
      static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      const auto *actual = static_cast<const uint16_t *>(result.contents());
      test::require(actual[0] == test::floatToBf16(0x1p-9F) && actual[1] == test::floatToBf16(0x1.8p-8F),
                    "adapted residual lost precision or applied the update more than once");
      std::cout << "LoRA zero/nonzero residual cancellation PASS\n";
    }
    // Device lane layouts select packed rows without host readback.
    {
      constexpr uint32_t lanes = 8, laneCap = 10, totalRows = 80, width = 4;
      const auto layout = test::sharedBuffer(backend, lanes * sizeof(SplashLaneRows));
      const auto source = test::sharedBuffer(backend, totalRows * width * sizeof(uint16_t));
      const auto stage = test::sharedBuffer(backend, laneCap * width * sizeof(uint16_t));
      const auto destination = test::sharedBuffer(backend, (totalRows * width + 16) * sizeof(uint16_t));
      auto *sourceValues = static_cast<uint16_t *>(source.contents());
      for (uint32_t index = 0; index < totalRows * width; ++index) sourceValues[index] = uint16_t(index + 1);
      for (uint32_t pass = 0; pass < 2; ++pass) {
        auto *deviceRows = static_cast<SplashLaneRows *>(layout.contents());
        uint32_t first = 0;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          const uint32_t count = pass ? laneCap : (lane < 3 ? std::array<uint32_t, 3>{3, 1, 2}[lane] : 1);
          deviceRows[lane] = {first, count};
          first += count;
        }
        std::fill_n(static_cast<uint16_t *>(destination.contents()), totalRows * width + 16, uint16_t{0xa5a5});
        metal::CommandGraph lanesGraph;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          ops::RowCopy::lane(lanesGraph, source, stage, layout, totalRows, lane, laneCap, width, 0, width, true);
          ops::RowCopy::lane(lanesGraph, destination, stage, layout, totalRows, lane, laneCap, width, 0, width, false);
        }
        static_cast<void>(backend.submitCommandAsync(lanesGraph.dispatches()).wait());
        const auto *actual = static_cast<const uint16_t *>(destination.contents());
        for (uint32_t index = 0; index < totalRows * width + 16; ++index)
          test::require(actual[index] == (index < first * width ? sourceValues[index] : uint16_t{0xa5a5}),
                        "device lane copy changed ownership, tail or guard");
      }
      std::cout << "device lane ownership staging PASS\n";
    }
    {
      constexpr uint32_t lanes = 3, rows = 6, cap = 3, width = 4;
      ops::DraftSelectorBuffers selector;
      const uint32_t treeRows = lanes * SPLASH_TARGET_VERIFY_ROWS;
      selector.treeTokens = test::sharedBuffer(backend, treeRows * sizeof(uint32_t));
      selector.trees = test::sharedBuffer(backend, treeRows * sizeof(ops::TreeRow));
      selector.treeScores = test::sharedBuffer(backend, treeRows * 2 * sizeof(float));
      selector.treeSizes = test::sharedBuffer(backend, lanes * sizeof(uint32_t));
      selector.inputTokens = test::sharedBuffer(backend, rows * sizeof(uint32_t));
      selector.treeRows = test::sharedBuffer(backend, rows * sizeof(ops::TreeRow));
      selector.laneRows = test::sharedBuffer(backend, lanes * sizeof(SplashLaneRows));
      selector.verifySources = test::sharedBuffer(backend, rows * sizeof(uint32_t));
      auto *sizes = static_cast<uint32_t *>(selector.treeSizes.contents());
      auto *trees = static_cast<ops::TreeRow *>(selector.trees.contents());
      auto *scores = static_cast<float *>(selector.treeScores.contents());
      auto *tokens = static_cast<uint32_t *>(selector.treeTokens.contents());
      auto source = test::sharedBuffer(backend, rows * width * sizeof(uint16_t));
      auto staged = test::sharedBuffer(backend, cap * width * sizeof(uint16_t));
      auto output = test::sharedBuffer(backend, (rows * width + 8) * sizeof(uint16_t));
      for (uint32_t row = 0; row < rows * width; ++row)
        static_cast<uint16_t *>(source.contents())[row] = uint16_t(row + 1);
      for (uint32_t pass = 0; pass < 2; ++pass) {
        std::fill_n(static_cast<uint16_t *>(output.contents()), rows * width + 8, uint16_t{0x5a5a});
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          sizes[lane] = pass && lane == 1 ? 1 : 3;
          for (uint32_t row = 0; row < 3; ++row) {
            const uint32_t at = lane * SPLASH_TARGET_VERIFY_ROWS + row;
            trees[at] = {row ? (1u << (row + 1)) - 1 : 1u,
                         static_cast<uint16_t>(row ? row - 1 : SPLASH_TREE_ROOT), static_cast<uint16_t>(row)};
            tokens[at] = 100 * lane + row;
            scores[2 * at + 1] = row == 1 ? float(3 - lane) : float(3 - lane) * 0.1F;
          }
        }
        metal::CommandGraph graph;
        ops::DraftSelector::addVerifyRows(graph, selector, {lanes, rows, cap});
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          ops::RowCopy::lane(graph, source, staged, selector.laneRows, rows, lane, cap, width, 0, width, true);
          ops::RowCopy::lane(graph, output, staged, selector.laneRows, rows, lane, cap, width, 0, width, false);
        }
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        const auto *selected = static_cast<const SplashLaneRows *>(selector.laneRows.contents());
        const auto *actual = static_cast<const uint16_t *>(output.contents());
        uint32_t live = 0;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
          test::require(selected[lane].first == live && selected[lane].rows <= cap,
                        "selector lane layout was not packed");
          live += selected[lane].rows;
        }
        if (pass) test::require(selected[1].rows == 1, "selector did not change the live layout");
        for (uint32_t index = 0; index < rows * width + 8; ++index)
          test::require(actual[index] == (index < live * width ? uint16_t(index + 1) : uint16_t{0x5a5a}),
                        "same-command selector layout changed row ownership or guards");
      }
    }
    {
      constexpr uint32_t rows = 6, vocabulary = 8;
      auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
      auto *lanes = static_cast<SplashLaneRows *>(layout.contents());
      lanes[0] = {0, 3}; lanes[1] = {3, 1}; lanes[2] = {4, 2};
      auto logits = test::sharedBuffer(backend, (rows * vocabulary + 8) * sizeof(float));
      auto *values = static_cast<float *>(logits.contents());
      std::fill_n(values, rows * vocabulary + 8, 2.0F);
      metal::CommandGraph graph;
      ops::LogitFinish::addLane(graph, logits, layout, vocabulary, rows, 0, 3, {2.0F, 5});
      ops::LogitFinish::addLane(graph, logits, layout, vocabulary, rows, 1, 3, {2.0F, 5, 6, 8});
      ops::LogitFinish::addLane(graph, logits, layout, vocabulary, rows, 2, 3, {2.0F, 6});
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t tokens = row < 3 ? 5 : row == 3 ? 5 : 6;
        for (uint32_t token = 0; token < vocabulary; ++token) {
          const float actual = values[row * vocabulary + token];
          const bool valid = token < tokens || (row == 3 && token >= 6);
          test::require(valid ? std::abs(actual - 2.0F * std::tanh(1.0F)) < 1e-6F :
                                        std::isinf(actual) && actual < 0,
                        "lane logit finish changed ownership, softcap, or tail");
        }
      }
      for (uint32_t index = rows * vocabulary; index < rows * vocabulary + 8; ++index)
        test::require(values[index] == 2.0F, "lane logit finish changed its guard");
      std::fill_n(values, vocabulary, 2.0F);
      metal::CommandGraph hostGraph;
      ops::LogitFinish::add(hostGraph, logits, vocabulary, 1, {0.0F, 5, 6, 8});
      static_cast<void>(backend.submitCommandAsync(hostGraph.dispatches()).wait());
      for (uint32_t token = 0; token < vocabulary; ++token)
        test::require(token == 5 ? std::isinf(values[token]) && values[token] < 0 : values[token] == 2.0F,
                      "host logit finish did not preserve padding between base and added tokens");
    }
    constexpr uint32_t rows = 3, inputSize = 4, outputSize = 3, rank = 2;
    constexpr uint32_t outputStride = 7, outputOffset = 2;
    const std::array<float, rank * inputSize> a{1, 0, 1, 0, 0, 1, 0, 1};
    const std::array<float, outputSize * rank> b{1, 0, 0, 1, 1, -1};
    const std::array<float, rows * inputSize> x{1, 2, 3, 4, -1, 2, 1, 0, 3, -2, 0, 1};
    const auto input = test::sharedBuffer(backend, x.size() * 2);
    const auto output = test::sharedBuffer(backend, rows * outputStride * 2);
    const auto scratch = test::sharedBuffer(backend, rows * rank * sizeof(float));
    ops::LoRAMatrices weights;
    weights.a = test::sharedBuffer(backend, sizeof(a));
    weights.b = test::sharedBuffer(backend, sizeof(b));
    std::memcpy(weights.a.contents(), a.data(), sizeof(a));
    std::memcpy(weights.b.contents(), b.data(), sizeof(b));
    weights.input = inputSize;
    weights.output = outputSize;
    weights.rank = rank;
    weights.scale = 0.5F;
    auto *inputData = static_cast<uint16_t *>(input.contents());
    auto *outputData = static_cast<uint16_t *>(output.contents());
    for (uint32_t i = 0; i < x.size(); ++i) inputData[i] = test::floatToBf16(x[i]);
    for (uint32_t i = 0; i < rows * outputStride; ++i) outputData[i] = test::floatToBf16(10.0F);
    metal::CommandGraph graph;
    ops::addLoRA(graph, input, weights, output, {}, rows, inputSize, outputStride, outputOffset);
    test::require(graph.dispatches().size() == 1, "small-rank LoRA should use one fused dispatch");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    for (uint32_t row = 0; row < rows; ++row) {
      const float ax0 = x[row * inputSize] + x[row * inputSize + 2];
      const float ax1 = x[row * inputSize + 1] + x[row * inputSize + 3];
      const std::array<float, outputSize> delta{ax0, ax1, ax0 - ax1};
      for (uint32_t col = 0; col < outputStride; ++col) {
        const float expected = test::bf16ToFloat(test::floatToBf16(
            10.0F + (col >= outputOffset && col < outputOffset + outputSize
                         ? 0.5F * delta[col - outputOffset] : 0.0F)));
        const float actual = test::bf16ToFloat(outputData[row * outputStride + col]);
        test::require(actual == expected, "LoRA output differs from independent reference");
      }
    }
    std::cout << "LoRA low-rank Metal projection: 3 rows, fused slice and base preservation PASS\n";

    // Compare the stored factors' product with an independent double-precision
    // reference over a partial tile, including untouched columns and a guard.
    constexpr uint32_t oracleRows = 17;
    constexpr uint32_t guardBytes = 256;
    constexpr uint16_t sentinel = 0xa5a5;
    const auto oracleInput = test::sharedBuffer(backend, oracleRows * inputSize * sizeof(uint16_t));
    const uint64_t oracleBytes = oracleRows * outputStride * sizeof(uint16_t);
    const auto oracleBacking = test::sharedBuffer(backend, oracleBytes + guardBytes);
    const auto oracleOutput = backend.view(oracleBacking, 0, oracleBytes);
    auto *oracleInputData = static_cast<uint16_t *>(oracleInput.contents());
    auto *oracleOutputData = static_cast<uint16_t *>(oracleBacking.contents());
    for (uint32_t row = 0; row < oracleRows; ++row)
      for (uint32_t column = 0; column < inputSize; ++column)
        oracleInputData[row * inputSize + column] =
            test::floatToBf16(float(int32_t((row + column) % 7) - 3) * 0.25F);
    std::fill_n(oracleOutputData, oracleRows * outputStride, test::floatToBf16(2.0F));
    std::fill_n(oracleOutputData + oracleRows * outputStride, guardBytes / sizeof(uint16_t), sentinel);
    metal::CommandGraph oracleGraph;
    ops::addLoRA(oracleGraph, oracleInput, weights, oracleOutput, {}, oracleRows,
                 inputSize, outputStride, outputOffset);
    static_cast<void>(backend.submitCommandAsync(oracleGraph.dispatches()).wait());
    const auto *storedA = static_cast<const float *>(weights.a.contents());
    const auto *storedB = static_cast<const float *>(weights.b.contents());
    for (uint32_t row = 0; row < oracleRows; ++row) {
      std::array<double, rank> product{};
      for (uint32_t r = 0; r < rank; ++r)
        for (uint32_t k = 0; k < inputSize; ++k)
          product[r] += double(storedA[r * inputSize + k]) *
                        test::bf16ToFloat(oracleInputData[row * inputSize + k]);
      for (uint32_t column = 0; column < outputStride; ++column) {
        double expected = 2.0;
        if (column >= outputOffset && column < outputOffset + outputSize)
          for (uint32_t r = 0; r < rank; ++r)
            expected += double(weights.scale) * storedB[(column - outputOffset) * rank + r] * product[r];
        test::require(oracleOutputData[row * outputStride + column] == test::floatToBf16(float(expected)),
                      "partial-tile LoRA differs from stored-factor reference or changed another slice");
      }
    }
    for (uint32_t i = 0; i < guardBytes / sizeof(uint16_t); ++i)
      test::require(oracleOutputData[oracleRows * outputStride + i] == sentinel,
                    "partial-tile LoRA wrote beyond its output buffer");
    ops::LoRAMatrices zeroWeights = weights;
    zeroWeights.b = test::sharedBuffer(backend, sizeof(b));
    std::memset(zeroWeights.b.contents(), 0, sizeof(b));
    std::fill_n(oracleOutputData, oracleRows * outputStride, test::floatToBf16(2.0F));
    metal::CommandGraph zeroGraph;
    ops::addLoRA(zeroGraph, oracleInput, zeroWeights, oracleOutput, {}, oracleRows,
                 inputSize, outputStride, outputOffset);
    static_cast<void>(backend.submitCommandAsync(zeroGraph.dispatches()).wait());
    for (uint32_t i = 0; i < oracleRows * outputStride; ++i)
      test::require(oracleOutputData[i] == test::floatToBf16(2.0F),
                    "zero-factor LoRA changed the base output");
    std::cout << "LoRA partial-tile stored-factor reference and output guard PASS\n";

    ops::LoRAMatrices wideRank = weights;
    wideRank.rank = 33;
    wideRank.a = test::sharedBuffer(backend, wideRank.rank * inputSize * sizeof(float));
    wideRank.b = test::sharedBuffer(backend, wideRank.rank * outputSize * sizeof(float));
    std::fill_n(static_cast<float *>(wideRank.a.contents()), wideRank.rank * inputSize, 0.0F);
    std::fill_n(static_cast<float *>(wideRank.b.contents()), wideRank.rank * outputSize, 0.0F);
    static_cast<float *>(wideRank.a.contents())[0] = 1.0F;
    static_cast<float *>(wideRank.b.contents())[0] = 1.0F;
    const auto wideOutput = test::sharedBuffer(backend, outputSize * sizeof(uint16_t));
    const auto wideScratch = test::sharedBuffer(backend, wideRank.rank * sizeof(float));
    std::fill_n(static_cast<uint16_t *>(wideOutput.contents()), outputSize, test::floatToBf16(10));
    metal::CommandGraph wideGraph;
    ops::addLoRA(wideGraph, input, wideRank, wideOutput, wideScratch, 1, inputSize, outputSize);
    test::require(wideGraph.dispatches().size() == 2, "larger-rank LoRA lost its staged route");
    static_cast<void>(backend.submitCommandAsync(wideGraph.dispatches()).wait());
    test::require(static_cast<uint16_t *>(wideOutput.contents())[0] == test::floatToBf16(10.5F),
                  "staged LoRA fallback changed its result");

    const std::array<float, 2> arrowA0{1, 0}, arrowA1{0, 1};
    const std::array<float, 2> arrowB0{1, 2}, arrowB1{3, -1};
    const std::array<float, 4> arrowX{4, 1, 1, 4};
    std::array<ops::LoRAMatrices, 2> arrowTasks;
    for (uint32_t task = 0; task < arrowTasks.size(); ++task) {
      auto &factor = arrowTasks[task];
      factor.input = factor.output = 2;
      factor.rank = 1;
      factor.scale = task ? 0.5F : 1.0F;
      factor.a = test::sharedBuffer(backend, sizeof(arrowA0));
      factor.b = test::sharedBuffer(backend, sizeof(arrowB0));
      std::memcpy(factor.a.contents(), task ? arrowA1.data() : arrowA0.data(), sizeof(arrowA0));
      std::memcpy(factor.b.contents(), task ? arrowB1.data() : arrowB0.data(), sizeof(arrowB0));
    }
    const ops::ArrowMatrices arrow = ops::prepareArrow(backend, arrowTasks, {}, 1, 1.0F);
    const auto arrowInput = test::sharedBuffer(backend, arrowX.size() * sizeof(uint16_t));
    const auto arrowOutput = test::sharedBuffer(backend, arrowX.size() * sizeof(uint16_t));
    const auto arrowScratch = test::sharedBuffer(backend, 2 * 2 * (1 + 1) * sizeof(float));
    for (uint32_t i = 0; i < arrowX.size(); ++i) {
      static_cast<uint16_t *>(arrowInput.contents())[i] = test::floatToBf16(arrowX[i]);
      static_cast<uint16_t *>(arrowOutput.contents())[i] = test::floatToBf16(10);
    }
    metal::CommandGraph arrowGraph;
    ops::addArrow(arrowGraph, arrowInput, arrow, arrowOutput, arrowScratch, 2, 2, 2);
    static_cast<void>(backend.submitCommandAsync(arrowGraph.dispatches()).wait());
    const std::array<float, 4> arrowExpected{14, 18, 16, 8};
    for (uint32_t i = 0; i < arrowExpected.size(); ++i)
      test::require(static_cast<uint16_t *>(arrowOutput.contents())[i] ==
                    test::floatToBf16(arrowExpected[i]), "Arrow top-k routing differs from reference");
    std::cout << "Arrow two-task top-k Metal routing PASS\n";

    const auto arrowBoth = ops::prepareArrow(backend, arrowTasks, {}, 2, 1.0F);
    ops::LoRAMatrices arrowFloatPair;
    arrowFloatPair.input = arrowFloatPair.output = 2;
    arrowFloatPair.rank = 1;
    arrowFloatPair.arrow = std::make_shared<ops::ArrowMatrices>(arrowBoth);
    const auto arrowFloatInput = test::sharedBuffer(backend, 2 * sizeof(uint16_t));
    const auto arrowFloatOutput = test::sharedBuffer(backend, 2 * sizeof(float));
    const auto arrowFloatScratch = test::sharedBuffer(backend, 2 * 2 * sizeof(float));
    std::fill_n(static_cast<uint16_t *>(arrowFloatInput.contents()), 2, test::floatToBf16(1));
    std::fill_n(static_cast<float *>(arrowFloatOutput.contents()), 2, 10.0F);
    metal::CommandGraph arrowFloatGraph;
    ops::addLoRAFloatOutput(arrowFloatGraph, arrowFloatInput, arrowFloatPair,
                            arrowFloatOutput, arrowFloatScratch, 0, 1, 2, 2);
    static_cast<void>(backend.submitCommandAsync(arrowFloatGraph.dispatches()).wait());
    test::require(static_cast<float *>(arrowFloatOutput.contents())[0] == 11.25F &&
                  static_cast<float *>(arrowFloatOutput.contents())[1] == 10.75F,
                  "Arrow top-two float-output routing differs from weighted reference");
    std::cout << "Arrow top-two F32 output routing PASS\n";

    ops::LoRAMatrices arrowGdnTask;
    arrowGdnTask.input = 4;
    arrowGdnTask.output = arrowGdnTask.rank = 1;
    arrowGdnTask.scale = 1;
    arrowGdnTask.a = test::sharedBuffer(backend, 4 * sizeof(float));
    arrowGdnTask.b = test::sharedBuffer(backend, sizeof(float));
    const std::array<float, 4> logicalGdnA{0, 1, 0, 0};
    std::memcpy(arrowGdnTask.a.contents(), logicalGdnA.data(), sizeof(logicalGdnA));
    *static_cast<float *>(arrowGdnTask.b.contents()) = 1;
    const std::array<ops::LoRAMatrices, 1> arrowGdnTasks{arrowGdnTask};
    const auto arrowGdn = ops::prepareArrow(backend, arrowGdnTasks, {}, 1, 1);
    const auto arrowGdnInput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const auto arrowGdnOutput = test::sharedBuffer(backend, sizeof(uint16_t));
    const auto arrowGdnScratch = test::sharedBuffer(backend, 2 * sizeof(float));
    std::fill_n(static_cast<uint16_t *>(arrowGdnInput.contents()), 4, test::floatToBf16(0));
    static_cast<uint16_t *>(arrowGdnInput.contents())[2] = test::floatToBf16(4);
    *static_cast<uint16_t *>(arrowGdnOutput.contents()) = test::floatToBf16(10);
    metal::CommandGraph arrowGdnGraph;
    ops::addArrow(arrowGdnGraph, arrowGdnInput, arrowGdn, arrowGdnOutput,
                  arrowGdnScratch, 1, 4, 1, 0, 0, {1, 2, 4});
    static_cast<void>(backend.submitCommandAsync(arrowGdnGraph.dispatches()).wait());
    test::require(*static_cast<uint16_t *>(arrowGdnOutput.contents()) == test::floatToBf16(14),
                  "Arrow GDN input was not mapped to logical head order");
    std::cout << "Arrow GDN input head order PASS\n";

    std::vector<float> prismA(2 * 1024, 0.0F);
    prismA[0] = 1.0F;
    prismA[1024 + 1] = 2.0F;
    std::array<int8_t, 1024> prismSigns;
    prismSigns.fill(1);
    prismSigns[0] = -1;
    const auto rotatedA = ops::rotateDoraA(
        {reinterpret_cast<const uint8_t *>(prismA.data()), prismA.size() * sizeof(float)},
        0, 2, 1024, prismSigns);
    for (uint32_t column = 0; column < 1024; ++column)
      test::require(rotatedA[column] == -1.0F / 32.0F &&
                    rotatedA[1024 + column] == (column & 1 ? -2.0F : 2.0F) / 32.0F,
                    "Prism DoRA A rotation differs from signed Hadamard basis");
    double rotatedNorm = 0, originalNorm = 0;
    for (uint32_t column = 0; column < 1024; ++column) {
      const double rotatedWeight = (column == 0 ? 3.0 : 0.0) + 2.0 * rotatedA[column];
      const double originalWeight = 3.0 * prismSigns[column] / 32.0 +
                                    (column == 0 ? 2.0 : 0.0);
      rotatedNorm += rotatedWeight * rotatedWeight;
      originalNorm += originalWeight * originalWeight;
    }
    test::require(std::abs(rotatedNorm - originalNorm) < 1e-5,
                  "Prism DoRA rotated-base norm differs from logical forward norm");
    std::cout << "Prism rotated-base DoRA factor and norm mapping PASS\n";

    std::vector<float> compactPrismA(2 * 512, 0.0F);
    compactPrismA[0] = 1.0F;
    compactPrismA[512 + 1] = 2.0F;
    prismSigns.fill(1);
    const auto rotatedBlockA = ops::rotateDoraA(
        {reinterpret_cast<const uint8_t *>(compactPrismA.data()), compactPrismA.size() * sizeof(float)},
        0, 2, 1024, prismSigns, 2);
    for (uint32_t column = 0; column < 1024; ++column) {
      const float second = ((column & 1) != 0) != ((column & 512) != 0)
          ? -2.0F / 32.0F : 2.0F / 32.0F;
      test::require(rotatedBlockA[column] == 1.0F / 32.0F &&
                    rotatedBlockA[1024 + column] == second,
                    "block-diagonal Prism A did not expand before rotation");
    }
    std::vector<float> logicalPrismBase(2 * 1024, 0.0F);
    logicalPrismBase[0] = 3.0F;
    logicalPrismBase[1024 + 513] = -1.0F;
    const auto rotatedBlockBase = ops::rotateDoraA(
        {reinterpret_cast<const uint8_t *>(logicalPrismBase.data()), logicalPrismBase.size() * sizeof(float)},
        0, 2, 1024, prismSigns);
    const auto blockBaseGpu = test::sharedBuffer(backend, rotatedBlockBase.size() * sizeof(float));
    const auto blockAGpu = test::sharedBuffer(backend, rotatedBlockA.size() * sizeof(float));
    const auto blockBGpu = test::sharedBuffer(backend, 2 * sizeof(float));
    const auto blockMagnitude = test::sharedBuffer(backend, 2 * sizeof(float));
    std::memcpy(blockBaseGpu.contents(), rotatedBlockBase.data(), rotatedBlockBase.size() * sizeof(float));
    std::memcpy(blockAGpu.contents(), rotatedBlockA.data(), rotatedBlockA.size() * sizeof(float));
    const std::array<float, 2> blockB{2.0F, 3.0F}, unitMagnitude{1.0F, 1.0F};
    std::memcpy(blockBGpu.contents(), blockB.data(), sizeof(blockB));
    std::memcpy(blockMagnitude.contents(), unitMagnitude.data(), sizeof(unitMagnitude));
    const LoRADoraNormParams blockNormParams{2, 1024, 2, 0, 0, 1.0F,
                                             1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    metal::CommandGraph blockNormGraph;
    blockNormGraph.add("lora_dora_norm",
                       {blockBaseGpu, blockBaseGpu, blockBaseGpu, blockAGpu,
                        blockBGpu, blockBGpu, blockMagnitude, blockBGpu},
                       blockNormParams, {2, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(blockNormGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 2; ++row)
      test::require(std::abs(static_cast<float *>(blockMagnitude.contents())[row] - 0.2F) < 1e-5F,
                    "rotated block-diagonal DoRA norm differs from logical base plus update");
    std::cout << "Prism block-diagonal DoRA rotation and Metal norm PASS\n";

    std::vector<float> logicalBiasBasis(1024, 1.0F);
    const auto rotatedBiasBasis = ops::rotateDoraA(
        {reinterpret_cast<const uint8_t *>(logicalBiasBasis.data()),
         logicalBiasBasis.size() * sizeof(float)}, 0, 1, 1024, prismSigns);
    const auto biasBasisGpu = test::sharedBuffer(backend, rotatedBiasBasis.size() * sizeof(float));
    const auto rotatedBiasBase = test::sharedBuffer(backend, 1024 * sizeof(float));
    const auto zeroBiasA = test::sharedBuffer(backend, 1024 * sizeof(float));
    const auto zeroBiasB = test::sharedBuffer(backend, sizeof(float));
    const auto oneBias = test::sharedBuffer(backend, sizeof(float));
    const auto biasMagnitude = test::sharedBuffer(backend, sizeof(float));
    std::memcpy(biasBasisGpu.contents(), rotatedBiasBasis.data(), rotatedBiasBasis.size() * sizeof(float));
    std::fill_n(static_cast<float *>(rotatedBiasBase.contents()), 1024, 3.0F / 32.0F);
    std::fill_n(static_cast<float *>(zeroBiasA.contents()), 1024, 0.0F);
    *static_cast<float *>(zeroBiasB.contents()) = 0.0F;
    *static_cast<float *>(oneBias.contents()) = 1.0F;
    *static_cast<float *>(biasMagnitude.contents()) = 1.0F;
    const LoRADoraNormParams rotatedBiasParams{1, 1024, 1, 0, 0, 1.0F,
                                               1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0};
    metal::CommandGraph rotatedBiasGraph;
    rotatedBiasGraph.add("lora_dora_norm",
                         {rotatedBiasBase, rotatedBiasBase, rotatedBiasBase,
                          zeroBiasA, zeroBiasB, oneBias, biasMagnitude, biasBasisGpu},
                         rotatedBiasParams, {1, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(rotatedBiasGraph.dispatches()).wait());
    test::require(std::abs(*static_cast<float *>(biasMagnitude.contents()) -
                           1.0F / std::sqrt(1039.0F)) < 1e-6F,
                  "rotated DoRA B bias norm differs from logical unrotated weight");
    std::cout << "Prism DoRA B bias rotated norm PASS\n";

    const std::array<float, outputSize * inputSize> doraBase{
        1, 2, 3, 4, -2, 1, 0, 3, 4, -1, 2, 1};
    const std::array<float, outputSize> magnitudes{4, 5, 6};
    const auto baseRows = test::sharedBuffer(backend, sizeof(doraBase));
    const auto doraFactor = test::sharedBuffer(backend, sizeof(magnitudes));
    std::memcpy(baseRows.contents(), doraBase.data(), sizeof(doraBase));
    std::memcpy(doraFactor.contents(), magnitudes.data(), sizeof(magnitudes));
    const LoRADoraNormParams normParams{outputSize, inputSize, rank, 0, 0, 0.5F,
                                      1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    metal::CommandGraph normGraph;
    normGraph.add("lora_dora_norm", {baseRows, baseRows, baseRows, weights.a, weights.b, weights.b, doraFactor, weights.b},
                  normParams, {outputSize, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(normGraph.dispatches()).wait());
    for (uint32_t col = 0; col < outputSize; ++col) {
      double squared = 0;
      for (uint32_t k = 0; k < inputSize; ++k) {
        double delta = 0;
        for (uint32_t r = 0; r < rank; ++r)
          delta += double(b[col * rank + r]) * a[r * inputSize + k];
        const double value = doraBase[col * inputSize + k] + 0.5 * delta;
        squared += value * value;
      }
      const float actual = static_cast<float *>(doraFactor.contents())[col];
      test::require(std::abs(actual - magnitudes[col] / std::sqrt(squared)) < 1e-5,
                    "DoRA magnitude/base-plus-delta norm differs from independent reference");
    }
    std::cout << "DoRA F32 base-plus-delta row norms PASS\n";

    const auto bf16Rows = test::sharedBuffer(backend, doraBase.size() * sizeof(uint16_t));
    for (size_t i = 0; i < doraBase.size(); ++i)
      static_cast<uint16_t *>(bf16Rows.contents())[i] = test::floatToBf16(doraBase[i]);
    std::memcpy(doraFactor.contents(), magnitudes.data(), sizeof(magnitudes));
    LoRADoraNormParams bf16Params = normParams;
    bf16Params.baseLayout = 1;
    metal::CommandGraph bf16Graph;
    bf16Graph.add("lora_dora_norm", {bf16Rows, bf16Rows, bf16Rows, weights.a, weights.b, weights.b, doraFactor, weights.b},
                  bf16Params, {outputSize, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(bf16Graph.dispatches()).wait());
    for (uint32_t col = 0; col < outputSize; ++col) {
      double squared = 0;
      for (uint32_t k = 0; k < inputSize; ++k) {
        double delta = 0;
        for (uint32_t r = 0; r < rank; ++r)
          delta += double(b[col * rank + r]) * a[r * inputSize + k];
        const double value = doraBase[col * inputSize + k] + 0.5 * delta;
        squared += value * value;
      }
      test::require(std::abs(static_cast<float *>(doraFactor.contents())[col] -
                             magnitudes[col] / std::sqrt(squared)) < 1e-5,
                    "DoRA BF16 base norm differs from independent reference");
    }
    std::cout << "DoRA BF16 base-plus-delta row norms PASS\n";

    // Q4_K planes encode 64 output rows and eight 32-input groups per row.
    // Row zero is all ones: d=1, scale=1, zero minimum, and every code=1.
    constexpr uint32_t quantInput = 256, quantGroups = quantInput / 32;
    const auto plane0 = test::sharedBuffer(backend, quantGroups * QUANT_TILE_ROWS * 16);
    const auto planeMeta = test::sharedBuffer(backend, QUANT_TILE_ROWS * 16);
    std::memset(plane0.contents(), 0, plane0.sizeBytes());
    std::memset(planeMeta.contents(), 0, planeMeta.sizeBytes());
    for (uint32_t group = 0; group < quantGroups; ++group) {
      auto *codes = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(plane0.contents()) +
          quant_tile_index(0, group, quantGroups) * 16);
      for (uint32_t chunk = 0; chunk < 4; ++chunk) codes[chunk] = 0x11111111;
    }
    const std::array<uint8_t, 16> q4Header{0, 0x3c, 0, 0, 1, 1, 1, 1,
                                           0, 0, 0, 0, 1, 1, 1, 1};
    std::memcpy(planeMeta.contents(), q4Header.data(), q4Header.size());
    const auto qA = test::sharedBuffer(backend, quantInput * sizeof(float));
    const auto qB = test::sharedBuffer(backend, sizeof(float));
    const auto qFactor = test::sharedBuffer(backend, sizeof(float));
    std::fill_n(static_cast<float *>(qA.contents()), quantInput, 1.0F);
    *static_cast<float *>(qB.contents()) = 1.0F;
    *static_cast<float *>(qFactor.contents()) = 16.0F;
    const LoRADoraNormParams quantParams{1, quantInput, 1, 0, 0, 1.0F,
                                       1, 1, 2, GGUF_FMT_Q4K, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    metal::CommandGraph quantGraph;
    quantGraph.add("lora_dora_norm", {plane0, plane0, planeMeta, qA, qB, qB, qFactor, qB},
                   quantParams, {1, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(quantGraph.dispatches()).wait());
    test::require(std::abs(*static_cast<float *>(qFactor.contents()) - 0.5F) < 1e-5F,
                  "DoRA quantized base norm differs from Q4_K reference");
    std::cout << "DoRA Q4_K quantized base-plus-delta row norm PASS\n";

    std::array<uint8_t, 144> nativeQ4{};
    std::memcpy(nativeQ4.data(), q4Header.data(), q4Header.size());
    std::fill(nativeQ4.begin() + 16, nativeQ4.end(), uint8_t{0x11});
    const auto nativeRows = test::sharedBuffer(backend, nativeQ4.size());
    std::memcpy(nativeRows.contents(), nativeQ4.data(), nativeQ4.size());
    *static_cast<float *>(qFactor.contents()) = 16;
    LoRADoraNormParams nativeParams = quantParams;
    nativeParams.baseLayout = 3;
    metal::CommandGraph nativeGraph;
    nativeGraph.add("lora_dora_norm", {nativeRows, nativeRows, nativeRows, qA, qB, qB, qFactor, qB},
                    nativeParams, {1, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(nativeGraph.dispatches()).wait());
    test::require(std::abs(*static_cast<float *>(qFactor.contents()) - 0.5F) < 1e-5F,
                  "DoRA native quantized row norm differs from Q4_K reference");
    std::cout << "DoRA Q4_K native-row base-plus-delta norm PASS\n";

    ops::LoRAMatrices doraWeights = weights;
    doraWeights.doraFactor = doraFactor;
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t col = 0; col < outputStride; ++col)
        outputData[row * outputStride + col] = test::floatToBf16(-7.0F);
      for (uint32_t col = 0; col < outputSize; ++col) {
        float base = 0;
        for (uint32_t k = 0; k < inputSize; ++k)
          base += doraBase[col * inputSize + k] * x[row * inputSize + k];
        outputData[row * outputStride + outputOffset + col] = test::floatToBf16(base);
      }
    }
    metal::CommandGraph doraGraph;
    ops::addLoRA(doraGraph, input, doraWeights, output, scratch, rows,
                 inputSize, outputStride, outputOffset);
    static_cast<void>(backend.submitCommandAsync(doraGraph.dispatches()).wait());
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t col = 0; col < outputSize; ++col) {
        float base = 0, delta = 0;
        for (uint32_t k = 0; k < inputSize; ++k)
          base += doraBase[col * inputSize + k] * x[row * inputSize + k];
        for (uint32_t r = 0; r < rank; ++r) {
          float ax = 0;
          for (uint32_t k = 0; k < inputSize; ++k)
            ax += a[r * inputSize + k] * x[row * inputSize + k];
          delta += b[col * rank + r] * ax;
        }
        const float factor = static_cast<float *>(doraFactor.contents())[col];
        const float expected = test::bf16ToFloat(test::floatToBf16((base + 0.5F * delta) * factor));
        const float actual = test::bf16ToFloat(outputData[row * outputStride + outputOffset + col]);
        test::require(actual == expected, "DoRA forward output differs from independent reference");
      }
    }
    std::cout << "DoRA prepared factor forward projection PASS\n";

    const std::array<float, outputSize> doraBbias{1, -2, 3};
    const auto doraBiasBuffer = test::sharedBuffer(backend, sizeof(doraBbias));
    const auto biasedDoraFactor = test::sharedBuffer(backend, sizeof(magnitudes));
    std::memcpy(doraBiasBuffer.contents(), doraBbias.data(), sizeof(doraBbias));
    std::memcpy(biasedDoraFactor.contents(), magnitudes.data(), sizeof(magnitudes));
    LoRADoraNormParams biasedNormParams = normParams;
    biasedNormParams.hasBias = 1;
    metal::CommandGraph biasedNormGraph;
    biasedNormGraph.add("lora_dora_norm",
                        {baseRows, baseRows, baseRows, weights.a, weights.b,
                         doraBiasBuffer, biasedDoraFactor, weights.b},
                        biasedNormParams, {outputSize, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(biasedNormGraph.dispatches()).wait());
    for (uint32_t col = 0; col < outputSize; ++col) {
      double squared = 0;
      for (uint32_t k = 0; k < inputSize; ++k) {
        double delta = doraBbias[col];
        for (uint32_t r = 0; r < rank; ++r)
          delta += double(b[col * rank + r]) * a[r * inputSize + k];
        const double value = doraBase[col * inputSize + k] + 0.5 * delta;
        squared += value * value;
      }
      const float expected = magnitudes[col] / std::sqrt(squared);
      const float actual = static_cast<float *>(biasedDoraFactor.contents())[col];
      test::require(std::abs(actual - expected) < 1e-5F,
                    "DoRA norm omitted saved LoRA B bias");
    }
    std::cout << "DoRA norm with saved LoRA B bias PASS\n";

    ops::LoRAMatrices biased = weights;
    biased.bias = test::sharedBuffer(backend, outputSize * sizeof(float));
    const std::array<float, outputSize> savedBias{2, 4, -2};
    std::memcpy(biased.bias.contents(), savedBias.data(), sizeof(savedBias));
    biased.baseBias = test::sharedBuffer(backend, outputSize * sizeof(float));
    const std::array<float, outputSize> trainedBaseBias{1, -1, 2};
    std::memcpy(biased.baseBias.contents(), trainedBaseBias.data(), sizeof(trainedBaseBias));
    for (uint32_t i = 0; i < rows * outputStride; ++i) outputData[i] = test::floatToBf16(10);
    metal::CommandGraph biasGraph;
    ops::addLoRA(biasGraph, input, biased, output, scratch, rows, inputSize, outputStride, outputOffset);
    static_cast<void>(backend.submitCommandAsync(biasGraph.dispatches()).wait());
    for (uint32_t row = 0; row < rows; ++row) {
      const float ax0 = x[row * inputSize] + x[row * inputSize + 2];
      const float ax1 = x[row * inputSize + 1] + x[row * inputSize + 3];
      const std::array<float, outputSize> delta{ax0, ax1, ax0 - ax1};
      for (uint32_t col = 0; col < outputSize; ++col) {
        const float actual = test::bf16ToFloat(outputData[row * outputStride + outputOffset + col]);
        const float expected = test::bf16ToFloat(test::floatToBf16(10 +
            0.5F * (delta[col] + savedBias[col]) + trainedBaseBias[col]));
        test::require(actual == expected, "LoRA B bias or trained base bias had incorrect scaling");
      }
    }
    std::cout << "LoRA B bias and trained base bias scaling PASS\n";

    const auto floatOutput = test::sharedBuffer(backend, rows * outputSize * sizeof(float));
    auto *floatData = static_cast<float *>(floatOutput.contents());
    for (uint32_t i = 0; i < rows * outputSize; ++i) floatData[i] = 10;
    metal::CommandGraph floatGraph;
    ops::addLoRAFloatOutput(floatGraph, input, weights, floatOutput, {},
                            1, 3, inputSize, outputSize);
    test::require(floatGraph.dispatches().size() == 1,
                  "eligible F32 LoRA projection should use one fused dispatch");
    static_cast<void>(backend.submitCommandAsync(floatGraph.dispatches()).wait());
    for (uint32_t row = 0; row < rows; ++row) {
      const float ax0 = x[row * inputSize] + x[row * inputSize + 2];
      const float ax1 = x[row * inputSize + 1] + x[row * inputSize + 3];
      const std::array<float, outputSize> delta{ax0, ax1, ax0 - ax1};
      for (uint32_t col = 0; col < outputSize; ++col)
        test::require(floatData[row * outputSize + col] ==
                          10 + (row ? 0.5F * delta[col] : 0.0F),
                      "LoRA QSA float output changed the wrong row");
    }
    std::cout << "LoRA QSA float projection row ownership PASS\n";
    std::fill_n(floatData, rows * outputSize, 10.0F);
    const auto wideFloatScratch = test::sharedBuffer(backend, wideRank.rank * sizeof(float));
    metal::CommandGraph wideFloatGraph;
    ops::addLoRAFloatOutput(wideFloatGraph, input, wideRank, floatOutput,
                            wideFloatScratch, 0, 1, inputSize, outputSize);
    test::require(wideFloatGraph.dispatches().size() == 2,
                  "large-rank F32 LoRA projection lost its staged route");
    static_cast<void>(backend.submitCommandAsync(wideFloatGraph.dispatches()).wait());
    test::require(floatData[0] == 10.5F && floatData[outputSize] == 10.0F,
                  "staged F32 LoRA fallback changed its result or another row");
    ops::LoRAMatrices fusedFloatBias = biased;
    const std::array<float, outputSize> fusedFloatDora{2, 1, 0.5F};
    fusedFloatBias.doraFactor = test::sharedBuffer(backend, sizeof(fusedFloatDora));
    std::memcpy(fusedFloatBias.doraFactor.contents(), fusedFloatDora.data(),
                sizeof(fusedFloatDora));
    std::fill_n(floatData, rows * outputSize, 10.0F);
    metal::CommandGraph fusedFloatBiasGraph;
    ops::addLoRAFloatOutput(fusedFloatBiasGraph, input, fusedFloatBias, floatOutput,
                            scratch, 1, rows, inputSize, outputSize);
    test::require(fusedFloatBiasGraph.dispatches().size() == 1,
                  "biased F32 LoRA should keep its fused route");
    static_cast<void>(backend.submitCommandAsync(fusedFloatBiasGraph.dispatches()).wait());
    for (uint32_t row = 0; row < rows; ++row) {
      const float ax0 = x[row * inputSize] + x[row * inputSize + 2];
      const float ax1 = x[row * inputSize + 1] + x[row * inputSize + 3];
      const std::array<float, outputSize> delta{ax0, ax1, ax0 - ax1};
      for (uint32_t col = 0; col < outputSize; ++col) {
        const float expected = row ?
            (10 + 0.5F * (delta[col] + savedBias[col])) * fusedFloatDora[col] +
                trainedBaseBias[col] : 10;
        test::require(floatData[row * outputSize + col] == expected,
                      "fused F32 LoRA changed bias, DoRA, or row ownership order");
      }
    }

    ops::LoRAMatrices biasOnly = weights;
    biasOnly.a = {};
    biasOnly.b = {};
    biasOnly.rank = 0;
    biasOnly.scale = 0;
    biasOnly.baseBias = biased.baseBias;
    for (uint32_t i = 0; i < rows * outputStride; ++i) outputData[i] = test::floatToBf16(10);
    metal::CommandGraph standaloneBiasGraph;
    ops::addLoRA(standaloneBiasGraph, input, biasOnly, output, {}, rows,
                 inputSize, outputStride, outputOffset);
    test::require(standaloneBiasGraph.dispatches().size() == 1,
                  "standalone trained bias should use one update dispatch");
    static_cast<void>(backend.submitCommandAsync(standaloneBiasGraph.dispatches()).wait());
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t col = 0; col < outputStride; ++col) {
        const float expected = 10 + (col >= outputOffset && col < outputOffset + outputSize ?
                                     trainedBaseBias[col - outputOffset] : 0.0F);
        test::require(test::bf16ToFloat(outputData[row * outputStride + col]) == expected,
                      "standalone trained bias changed the wrong projection column");
      }
    std::fill_n(floatData, rows * outputSize, 10.0F);
    metal::CommandGraph standaloneHeadGraph;
    ops::addLoRAFloatOutput(standaloneHeadGraph, input, biasOnly, floatOutput, {},
                            1, rows, inputSize, outputSize);
    test::require(standaloneHeadGraph.dispatches().size() == 1,
                  "standalone output-head bias should use one update dispatch");
    static_cast<void>(backend.submitCommandAsync(standaloneHeadGraph.dispatches()).wait());
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t col = 0; col < outputSize; ++col)
        test::require(floatData[row * outputSize + col] ==
                          10 + (row ? trainedBaseBias[col] : 0.0F),
                      "standalone output-head bias changed the wrong row");
    std::cout << "PEFT bias=all standalone projection and head PASS\n";

    const auto blockOutput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const auto blockScratch = test::sharedBuffer(backend, 2 * sizeof(float));
    const auto runBlock = [&](const std::vector<float> &aFactor,
                              const std::vector<float> &bFactor,
                              uint32_t aBlocks, uint32_t bBlocks,
                              const std::array<float, 4> &expected) {
      ops::LoRAMatrices block;
      block.a = test::sharedBuffer(backend, aFactor.size() * sizeof(float));
      block.b = test::sharedBuffer(backend, bFactor.size() * sizeof(float));
      std::memcpy(block.a.contents(), aFactor.data(), aFactor.size() * sizeof(float));
      std::memcpy(block.b.contents(), bFactor.data(), bFactor.size() * sizeof(float));
      block.input = block.output = 4;
      block.rank = 2;
      block.scale = 1;
      block.blockDiagonalA = aBlocks;
      block.blockDiagonalB = bBlocks;
      auto *values = static_cast<uint16_t *>(blockOutput.contents());
      for (uint32_t i = 0; i < 4; ++i) values[i] = test::floatToBf16(10);
      metal::CommandGraph blockGraph;
      ops::addLoRA(blockGraph, input, block, blockOutput, blockScratch, 1, 4, 4);
      static_cast<void>(backend.submitCommandAsync(blockGraph.dispatches()).wait());
      for (uint32_t i = 0; i < 4; ++i)
        test::require(test::bf16ToFloat(values[i]) == expected[i],
                      "BD-LoRA compact factor differs from dense reference");
    };
    runBlock({1, 0, 0, 1}, {1, 0, 0, 1, 1, 1, 2, -1}, 2, 1, {11, 14, 15, 8});
    runBlock({1, 1, 0, 0, 0, 0, 1, 1}, {2, 3, 4, 5}, 1, 2, {16, 19, 38, 45});
    std::cout << "BD-LoRA compact A and B factor projection PASS\n";

    // Two grouped tiles intentionally put logical expert 1 before expert 0.
    // The delta must follow the descriptor's logical ID, not tile order or
    // any physical slot assignment of quantized base weights.
    const auto groupedInput = test::sharedBuffer(backend, 4 * 2 * sizeof(uint16_t));
    const auto groupedOutput = test::sharedBuffer(backend, 4 * 2 * sizeof(uint16_t));
    const auto tileDescriptors = test::sharedBuffer(backend, 2 * sizeof(MoeTileDescriptor));
    const auto tileCount = test::sharedBuffer(backend, sizeof(MoeTileCount));
    const auto groupedRoutes = test::sharedBuffer(backend, 4 * sizeof(uint32_t));
    const auto rankScratch = test::sharedBuffer(backend, 4 * sizeof(float));
    const auto expertWeights = test::sharedBuffer(backend, 8 * sizeof(uint16_t));
    const auto entries = test::sharedBuffer(backend, 3 * 3 * sizeof(LoRAExpertEntry));
    const std::array<float, 8> expertBytes{1, 0, 1, 1, 0, 1, 2, 3};
    auto *expertValues = static_cast<uint16_t *>(expertWeights.contents());
    for (uint32_t i = 0; i < expertBytes.size(); ++i)
      expertValues[i] = test::floatToBf16(expertBytes[i]);
    auto *expertTable = static_cast<LoRAExpertEntry *>(entries.contents());
    std::memset(expertTable, 0, entries.sizeBytes());
    expertTable[0] = {0, 2 * sizeof(uint16_t), 1, 2, 2, 2, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    expertTable[1] = {4 * sizeof(uint16_t), 6 * sizeof(uint16_t), 1, 2, 2, 2, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const std::array<MoeTileDescriptor, 2> descriptor{{{1, 2, 0, 0}, {0, 2, 2, 0}}};
    MoeTileCount count{};
    count.tiles = 2;
    const std::array<uint32_t, 4> routes{0, 1, 2, 3};
    std::memcpy(tileDescriptors.contents(), descriptor.data(), sizeof(descriptor));
    std::memcpy(tileCount.contents(), &count, sizeof(count));
    std::memcpy(groupedRoutes.contents(), routes.data(), sizeof(routes));
    const std::array<float, 8> groupedX{1, 2, 3, 4, 5, 6, 7, 8};
    auto *groupedInputData = static_cast<uint16_t *>(groupedInput.contents());
    auto *groupedOutputData = static_cast<uint16_t *>(groupedOutput.contents());
    for (uint32_t i = 0; i < groupedX.size(); ++i) {
      groupedInputData[i] = test::floatToBf16(groupedX[i]);
      groupedOutputData[i] = test::floatToBf16(10);
    }
    metal::CommandGraph expertGraph;
    const LoRAExpertParams ep{2, 1, 2, 1, 0, 1, 2, 2, 0, 4, 0};
    expertGraph.add("lora_expert_down",
                    {groupedInput, tileDescriptors, tileCount, groupedRoutes, expertWeights, entries, rankScratch},
                    ep, {1, 2, 1});
    expertGraph.add("lora_expert_up",
                    {rankScratch, tileDescriptors, tileCount, groupedRoutes, expertWeights, entries, groupedOutput},
                    ep, {1, 2, 1});
    static_cast<void>(backend.submitCommandAsync(expertGraph.dispatches()).wait());
    const std::array<float, 8> expectedGrouped{14, 16, 18, 22, 15, 15, 17, 17};
    for (uint32_t i = 0; i < expectedGrouped.size(); ++i)
      test::require(test::bf16ToFloat(groupedOutputData[i]) == expectedGrouped[i],
                    "grouped LoRA used the wrong logical expert");
    std::cout << "LoRA grouped expert logical-ID selection PASS\n";

    // The shared expert uses the table entry immediately after routed IDs.
    // Flash-Next's compact PEFT fixture adapts this expert in every layer.
    expertTable[2] = expertTable[1];
    const std::array<MoeTileDescriptor, 2> sharedDescriptor{{{2, 2, 0, 0}, {0, 2, 2, 0}}};
    std::memcpy(tileDescriptors.contents(), sharedDescriptor.data(), sizeof(sharedDescriptor));
    for (uint32_t i = 0; i < groupedX.size(); ++i)
      groupedOutputData[i] = test::floatToBf16(10);
    static_cast<void>(backend.submitCommandAsync(expertGraph.dispatches()).wait());
    for (uint32_t i = 0; i < 4; ++i)
      test::require(test::bf16ToFloat(groupedOutputData[i]) == expectedGrouped[i],
                    "grouped LoRA omitted the shared expert entry");
    std::cout << "LoRA shared expert table selection PASS\n";

    // A live tile may contain routes belonging to different requests. The
    // batch kernels must select the table and scratch from each route's owner.
    std::memcpy(tileDescriptors.contents(), descriptor.data(), sizeof(descriptor));
    const std::array<uint32_t, 4> mixedRoutes{0, 2, 1, 3};
    std::memcpy(groupedRoutes.contents(), mixedRoutes.data(), sizeof(mixedRoutes));
    const auto secondEntries = test::sharedBuffer(backend, entries.sizeBytes());
    std::memcpy(secondEntries.contents(), entries.contents(), entries.sizeBytes());
    auto *secondTable = static_cast<LoRAExpertEntry *>(secondEntries.contents());
    secondTable[0].scale = 2;
    secondTable[1].scale = 2;
    const auto secondScratch = test::sharedBuffer(backend, rankScratch.sizeBytes());
    for (uint32_t i = 0; i < groupedX.size(); ++i)
      groupedOutputData[i] = test::floatToBf16(10);
    LoRAExpertBatchParams mixed{};
    mixed.tileRows = 2;
    mixed.routesPerRow = 1;
    mixed.experts = 2;
    mixed.sharedSlices = 1;
    mixed.inputSize = 2;
    mixed.outputSize = 2;
    mixed.maxRank = 1;
    mixed.adapterCount = 2;
    mixed.rowBegin[0] = 0;
    mixed.rowEnd[0] = 2;
    mixed.rowBegin[1] = 2;
    mixed.rowEnd[1] = 4;
    mixed.rankStride[0] = mixed.rankStride[1] = 1;
    metal::CommandGraph mixedGraph;
    std::vector<metal::MetalBuffer> downBindings{groupedInput, tileDescriptors, tileCount, groupedRoutes};
    std::vector<metal::MetalBuffer> upBindings{groupedOutput, tileDescriptors, tileCount, groupedRoutes};
    for (uint32_t slot = 0; slot < LORA_EXPERT_MAX_ADAPTERS; ++slot) {
      const auto &table = slot == 1 ? secondEntries : entries;
      const auto &rank = slot == 1 ? secondScratch : rankScratch;
      for (auto *bindings : {&downBindings, &upBindings})
        bindings->insert(bindings->end(), {expertWeights, table, rank});
    }
    mixedGraph.add("lora_expert_down_batch", std::move(downBindings), mixed, {1, 2, 1});
    mixedGraph.add("lora_expert_up_batch", std::move(upBindings), mixed, {1, 2, 1});
    static_cast<void>(backend.submitCommandAsync(mixedGraph.dispatches()).wait());
    const std::array<float, 8> expectedMixed{14, 16, 26, 34, 15, 15, 24, 24};
    for (uint32_t i = 0; i < expectedMixed.size(); ++i)
      test::require(test::bf16ToFloat(groupedOutputData[i]) == expectedMixed[i],
                    "mixed LoRA selected the wrong adapter for route element " + std::to_string(i) +
                        ": expected " + std::to_string(expectedMixed[i]) + " got " +
                        std::to_string(test::bf16ToFloat(groupedOutputData[i])));
    std::cout << "LoRA mixed adapter ownership within live tiles PASS\n";

    // Table16 gate/up reads original token rows while routing still decides
    // the expert tile and adapter owner.
    mixed.sourceInputRows = 1;
    for (uint32_t i = 0; i < groupedX.size(); ++i)
      groupedOutputData[i] = test::floatToBf16(10);
    metal::CommandGraph table16Graph;
    downBindings = {groupedInput, tileDescriptors, tileCount, groupedRoutes};
    upBindings = {groupedOutput, tileDescriptors, tileCount, groupedRoutes};
    for (uint32_t slot = 0; slot < LORA_EXPERT_MAX_ADAPTERS; ++slot) {
      const auto &table = slot == 1 ? secondEntries : entries;
      const auto &rank = slot == 1 ? secondScratch : rankScratch;
      for (auto *bindings : {&downBindings, &upBindings})
        bindings->insert(bindings->end(), {expertWeights, table, rank});
    }
    table16Graph.add("lora_expert_down_batch", std::move(downBindings), mixed, {1, 2, 1});
    table16Graph.add("lora_expert_up_batch", std::move(upBindings), mixed, {1, 2, 1});
    static_cast<void>(backend.submitCommandAsync(table16Graph.dispatches()).wait());
    const std::array<float, 8> expectedTable16{14, 16, 34, 46, 13, 13, 24, 24};
    for (uint32_t i = 0; i < expectedTable16.size(); ++i)
      test::require(test::bf16ToFloat(groupedOutputData[i]) == expectedTable16[i],
                    "Table16 LoRA read the grouped row instead of the original source row");
    std::cout << "LoRA Table16 source-row selection PASS\n";

    const auto bdExpertInput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const auto bdExpertOutput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const auto bdExpertWeights = test::sharedBuffer(backend, 20 * sizeof(float));
    const auto bdExpertEntries = test::sharedBuffer(backend, sizeof(LoRAExpertEntry));
    const auto bdExpertScratch = test::sharedBuffer(backend, 2 * sizeof(float));
    const auto bdDescriptor = test::sharedBuffer(backend, sizeof(MoeTileDescriptor));
    const auto bdCount = test::sharedBuffer(backend, sizeof(MoeTileCount));
    const auto bdRoutes = test::sharedBuffer(backend, sizeof(uint32_t));
    const std::array<float, 20> bdExpertFactors{1, 0, 0, 1, 2, 3, 4, 5,
                                                 1, 2, 3, 4, 1, 1, 1, 1,
                                                 2, 2, 2, 2};
    std::memcpy(bdExpertWeights.contents(), bdExpertFactors.data(), sizeof(bdExpertFactors));
    *static_cast<LoRAExpertEntry *>(bdExpertEntries.contents()) =
        {0, 4 * sizeof(float), 2, 4, 4, 2, 0, 1, 0, 0, 1, 2, 2,
         8 * sizeof(float), 0, 1, 12 * sizeof(float), 0, 1, 0, 0, 0};
    *static_cast<MoeTileDescriptor *>(bdDescriptor.contents()) = {0, 1, 0, 0};
    *static_cast<MoeTileCount *>(bdCount.contents()) = MoeTileCount{};
    static_cast<MoeTileCount *>(bdCount.contents())->tiles = 1;
    *static_cast<uint32_t *>(bdRoutes.contents()) = 0;
    for (uint32_t i = 0; i < 4; ++i) {
      static_cast<uint16_t *>(bdExpertInput.contents())[i] = test::floatToBf16(x[i]);
      static_cast<uint16_t *>(bdExpertOutput.contents())[i] = test::floatToBf16(10);
    }
    metal::CommandGraph bdExpertGraph;
    const LoRAExpertParams bdParams{1, 1, 1, 0, 0, 2, 4, 4, 0, 1, 0};
    bdExpertGraph.add("lora_expert_down",
                      {bdExpertInput, bdDescriptor, bdCount, bdRoutes,
                       bdExpertWeights, bdExpertEntries, bdExpertScratch}, bdParams, {1, 1, 1});
    bdExpertGraph.add("lora_expert_up",
                      {bdExpertScratch, bdDescriptor, bdCount, bdRoutes,
                       bdExpertWeights, bdExpertEntries, bdExpertOutput}, bdParams, {1, 1, 1});
    static_cast<void>(backend.submitCommandAsync(bdExpertGraph.dispatches()).wait());
    const std::array<float, 4> expectedBdExpert{14, 16, 30, 35};
    for (uint32_t i = 0; i < 4; ++i)
      test::require(test::bf16ToFloat(static_cast<uint16_t *>(bdExpertOutput.contents())[i]) == expectedBdExpert[i],
                    "BD-LoRA expert compact factors differ from dense reference");
    std::cout << "BD-LoRA expert factors and two bias modes PASS\n";
    auto *bdDoraEntry = static_cast<LoRAExpertEntry *>(bdExpertEntries.contents());
    bdDoraEntry->doraFactorOffset = 16 * sizeof(float);
    bdDoraEntry->hasDora = 1;
    for (uint32_t i = 0; i < 4; ++i)
      static_cast<uint16_t *>(bdExpertOutput.contents())[i] = test::floatToBf16(10);
    static_cast<void>(backend.submitCommandAsync(bdExpertGraph.dispatches()).wait());
    const std::array<float, 4> expectedBdDora{27, 31, 59, 69};
    for (uint32_t i = 0; i < 4; ++i)
      test::require(test::bf16ToFloat(static_cast<uint16_t *>(bdExpertOutput.contents())[i]) == expectedBdDora[i],
                    "DoRA expert factor did not scale base plus LoRA before trained base bias");
    std::cout << "DoRA expert forward factor and trained bias PASS\n";

    const std::array<float, 12> qaloraExpertFactors{1, 0, 0, 1,
                                                      1, 0, 0, 1, 1, 1, 1, -1};
    const auto qaloraExpertWeights = test::sharedBuffer(backend, sizeof(qaloraExpertFactors));
    const auto qaloraExpertEntries = test::sharedBuffer(backend, sizeof(LoRAExpertEntry));
    std::memcpy(qaloraExpertWeights.contents(), qaloraExpertFactors.data(), sizeof(qaloraExpertFactors));
    auto *qaloraExpertEntry = static_cast<LoRAExpertEntry *>(qaloraExpertEntries.contents());
    *qaloraExpertEntry = {};
    qaloraExpertEntry->aOffset = 0;
    qaloraExpertEntry->bOffset = 4 * sizeof(float);
    qaloraExpertEntry->rank = 2;
    qaloraExpertEntry->inputSize = 4;
    qaloraExpertEntry->outputSize = 4;
    qaloraExpertEntry->aRowStride = 2;
    qaloraExpertEntry->bRowStride = 2;
    qaloraExpertEntry->scale = 0.5F;
    qaloraExpertEntry->blockDiagonalA = 1;
    qaloraExpertEntry->blockDiagonalB = 1;
    qaloraExpertEntry->qaloraGroupSize = 2;
    for (uint32_t i = 0; i < 4; ++i)
      static_cast<uint16_t *>(bdExpertOutput.contents())[i] = test::floatToBf16(10);
    metal::CommandGraph qaloraExpertGraph;
    qaloraExpertGraph.add("lora_expert_down",
                          {bdExpertInput, bdDescriptor, bdCount, bdRoutes,
                           qaloraExpertWeights, qaloraExpertEntries, bdExpertScratch},
                          bdParams, {1, 1, 1});
    qaloraExpertGraph.add("lora_expert_up",
                          {bdExpertScratch, bdDescriptor, bdCount, bdRoutes,
                           qaloraExpertWeights, qaloraExpertEntries, bdExpertOutput},
                          bdParams, {1, 1, 1});
    static_cast<void>(backend.submitCommandAsync(qaloraExpertGraph.dispatches()).wait());
    const std::array<float, 4> expectedQaloraExpert{11.5F, 13.5F, 15, 8};
    for (uint32_t i = 0; i < 4; ++i)
      test::require(test::bf16ToFloat(static_cast<uint16_t *>(bdExpertOutput.contents())[i]) ==
                        expectedQaloraExpert[i],
                    "QALoRA expert pooling differs from PEFT's formula");
    std::cout << "QALoRA pooled expert projection PASS\n";

    const auto standaloneExpertWeights = test::sharedBuffer(backend, 4 * sizeof(float));
    const std::array<float, 4> standaloneExpertBias{1, 2, -1, 3};
    std::memcpy(standaloneExpertWeights.contents(), standaloneExpertBias.data(),
                sizeof(standaloneExpertBias));
    const auto standaloneExpertEntries = test::sharedBuffer(backend, entries.sizeBytes());
    auto *standaloneTable = static_cast<LoRAExpertEntry *>(standaloneExpertEntries.contents());
    std::memset(standaloneTable, 0, standaloneExpertEntries.sizeBytes());
    for (uint32_t expert = 0; expert < 2; ++expert) {
      standaloneTable[expert].baseBiasOffset = expert * 2 * sizeof(float);
      standaloneTable[expert].baseBiasType = 0;
      standaloneTable[expert].hasBaseBias = 1;
    }
    std::memcpy(tileDescriptors.contents(), descriptor.data(), sizeof(descriptor));
    std::memcpy(groupedRoutes.contents(), routes.data(), sizeof(routes));
    std::fill_n(groupedOutputData, groupedX.size(), test::floatToBf16(10));
    metal::CommandGraph standaloneExpertGraph;
    standaloneExpertGraph.add("lora_expert_up",
                              {rankScratch, tileDescriptors, tileCount, groupedRoutes,
                               standaloneExpertWeights, standaloneExpertEntries, groupedOutput},
                              ep, {1, 2, 1});
    static_cast<void>(backend.submitCommandAsync(standaloneExpertGraph.dispatches()).wait());
    const std::array<float, 8> standaloneExpected{9, 13, 9, 13, 11, 12, 11, 12};
    for (uint32_t i = 0; i < standaloneExpected.size(); ++i)
      test::require(test::bf16ToFloat(groupedOutputData[i]) == standaloneExpected[i],
                    "standalone trained bias followed the wrong routed expert");
    std::fill_n(groupedOutputData, groupedX.size(), test::floatToBf16(10));
    LoRAExpertBatchParams standaloneBatch = mixed;
    standaloneBatch.adapterCount = 1;
    standaloneBatch.rowEnd[0] = 4;
    std::vector<metal::MetalBuffer> standaloneBindings{
        groupedOutput, tileDescriptors, tileCount, groupedRoutes};
    for (uint32_t slot = 0; slot < LORA_EXPERT_MAX_ADAPTERS; ++slot)
      standaloneBindings.insert(standaloneBindings.end(),
                                {standaloneExpertWeights, standaloneExpertEntries, rankScratch});
    metal::CommandGraph standaloneBatchGraph;
    standaloneBatchGraph.add("lora_expert_up_batch", std::move(standaloneBindings),
                             standaloneBatch, {1, 2, 1});
    static_cast<void>(backend.submitCommandAsync(standaloneBatchGraph.dispatches()).wait());
    for (uint32_t i = 0; i < standaloneExpected.size(); ++i)
      test::require(test::bf16ToFloat(groupedOutputData[i]) == standaloneExpected[i],
                    "batched standalone bias followed the wrong routed expert");
    std::cout << "PEFT bias=all routed-expert bias PASS\n";

    // PEFT's GDN out projection sees grouped value heads. A GGUF base can
    // present those heads tiled, so its LoRA input must invert that order.
    const auto gdnInput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const auto gdnOutput = test::sharedBuffer(backend, sizeof(uint16_t));
    const auto gdnScratch = test::sharedBuffer(backend, sizeof(float));
    const std::array<float, 4> gdnPhysical{10, 30, 20, 40};
    for (uint32_t i = 0; i < 4; ++i)
      static_cast<uint16_t *>(gdnInput.contents())[i] = test::floatToBf16(gdnPhysical[i]);
    *static_cast<uint16_t *>(gdnOutput.contents()) = test::floatToBf16(0);
    ops::LoRAMatrices gdnWeights;
    gdnWeights.a = test::sharedBuffer(backend, 4 * sizeof(float));
    gdnWeights.b = test::sharedBuffer(backend, sizeof(float));
    const std::array<float, 4> gdnA{0, 1, 0, 0};
    const float gdnB = 1;
    std::memcpy(gdnWeights.a.contents(), gdnA.data(), sizeof(gdnA));
    std::memcpy(gdnWeights.b.contents(), &gdnB, sizeof(gdnB));
    gdnWeights.input = 4;
    gdnWeights.output = gdnWeights.rank = 1;
    gdnWeights.scale = 1;
    metal::CommandGraph gdnGraph;
    ops::addLoRA(gdnGraph, gdnInput, gdnWeights, gdnOutput, gdnScratch, 1, 4, 1, 0,
                 ops::LoRAInputLayout{1, 2, 4});
    static_cast<void>(backend.submitCommandAsync(gdnGraph.dispatches()).wait());
    test::require(test::bf16ToFloat(*static_cast<uint16_t *>(gdnOutput.contents())) == 20,
                  "tiled GDN input was not mapped to PEFT's grouped order");
    std::cout << "LoRA GDN head-order mapping PASS\n";

    const std::array<float, 4> gdnBasePhysical{1, 2, 3, 4};
    const std::array<float, 4> gdnALogical{1, 2, 3, 4};
    const float gdnBValue = 1;
    const auto gdnBaseRows = test::sharedBuffer(backend, sizeof(gdnBasePhysical));
    const auto gdnNormA = test::sharedBuffer(backend, sizeof(gdnALogical));
    const auto gdnNormB = test::sharedBuffer(backend, sizeof(gdnBValue));
    const auto gdnFactor = test::sharedBuffer(backend, sizeof(float));
    std::memcpy(gdnBaseRows.contents(), gdnBasePhysical.data(), sizeof(gdnBasePhysical));
    std::memcpy(gdnNormA.contents(), gdnALogical.data(), sizeof(gdnALogical));
    std::memcpy(gdnNormB.contents(), &gdnBValue, sizeof(gdnBValue));
    *static_cast<float *>(gdnFactor.contents()) = 1;
    const LoRADoraNormParams gdnNormParams{1, 4, 1, 0, 0, 1, 1, 1, 0, 0, 0,
                                          1, 2, 4, 0, 0, 0, 0, 0};
    metal::CommandGraph gdnNormGraph;
    gdnNormGraph.add("lora_dora_norm",
                     {gdnBaseRows, gdnBaseRows, gdnBaseRows, gdnNormA, gdnNormB, gdnNormB, gdnFactor, gdnNormB},
                     gdnNormParams, {1, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(gdnNormGraph.dispatches()).wait());
    test::require(std::abs(*static_cast<float *>(gdnFactor.contents()) -
                           1.0F / std::sqrt(118.0F)) < 1e-6F,
                  "DoRA GDN norm did not map tiled base columns to logical LoRA columns");
    std::cout << "DoRA GDN tiled base norm mapping PASS\n";

    // A complete small PEFT package exercises metadata, installed-base
    // selection, magnitude preparation and the ordinary projection path.
    const test::TemporaryDirectory doraDirectory("splash-dora-adapter");
    const std::string fingerprint(64, 'b');
    test::writeFile(doraDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(doraDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"use_dora":true})");
    const std::string prefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
    const std::string tensorHeader =
        "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,4],\"data_offsets\":[0,16]}," +
        "\"" + prefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[3,1],\"data_offsets\":[16,28]}," +
        "\"" + prefix + "lora_magnitude_vector\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[28,40]}}";
    const std::array<float, 10> savedDoRA{1, 0, 1, 0, 1, 2, -1, 4, 5, 6};
    std::vector<uint8_t> safetensors(sizeof(uint64_t) + tensorHeader.size() + sizeof(savedDoRA));
    const uint64_t headerBytes = tensorHeader.size();
    std::memcpy(safetensors.data(), &headerBytes, sizeof(headerBytes));
    std::memcpy(safetensors.data() + sizeof(headerBytes), tensorHeader.data(), tensorHeader.size());
    std::memcpy(safetensors.data() + sizeof(headerBytes) + tensorHeader.size(),
                savedDoRA.data(), sizeof(savedDoRA));
    test::writeFile(doraDirectory.path() / "adapter_model.safetensors", safetensors);
    model::QwenTargetDimensions small;
    small.layers = 1;
    small.hiddenSize = 4;
    small.intermediateSize = 3;
    model::Qwen3_8Weights installed;
    installed.layers.resize(1);
    const auto installedRows = test::sharedBuffer(backend, sizeof(doraBase));
    std::memcpy(installedRows.contents(), doraBase.data(), sizeof(doraBase));
    ops::BlockWeights installedBlocks;
    installedBlocks.segments.push_back(ops::QuantizedSegment::floats(3, 4, installedRows));
    installed.layers[0].gateProjection = ops::Projection(3, 4, std::move(installedBlocks));
    model::LoadedModel installedBase;
    installedBase.target = std::move(installed);
    auto doraSource = std::make_shared<model::PeftAdapter>(doraDirectory.path(), small, fingerprint);
    model::AdapterExecutionView prepared(backend, doraSource, &installedBase);
    const auto *preparedGate = prepared.find({0, model::PeftProjection::DenseGate, 0});
    test::require(preparedGate && preparedGate->doraFactor,
                  "DoRA package did not prepare a magnitude factor");
    test::require(prepared.residentBytes() <= doraSource->estimatedResidentBytes(),
                  "DoRA magnitude exceeded resident admission");
    for (uint32_t col = 0; col < 3; ++col) {
      double normSquared = 0;
      for (uint32_t k = 0; k < 4; ++k) {
        const double value = doraBase[col * 4 + k] + savedDoRA[4 + col] * savedDoRA[k];
        normSquared += value * value;
      }
      const float expected = savedDoRA[7 + col] / std::sqrt(normSquared);
      const float actual = static_cast<float *>(preparedGate->doraFactor.contents())[col];
      test::require(std::abs(actual - expected) < 1e-5F,
                    "DoRA package prepared the wrong installed-base norm");
    }
    for (bool overflow : {false, true}) {
      auto *base = static_cast<float *>(installedRows.contents());
      for (uint32_t k = 0; k < 4; ++k)
        base[k] = overflow ? 1e30F : -savedDoRA[k] * savedDoRA[4];
      bool rejected = false;
      try {
        model::AdapterExecutionView invalid(backend, doraSource, &installedBase);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      test::require(rejected, overflow ? "overflowed DoRA norm was accepted" :
                                       "zero DoRA norm was accepted");
    }
    std::memcpy(installedRows.contents(), doraBase.data(), sizeof(doraBase));
    std::cout << "DoRA PEFT package installed-base preparation PASS\n";

    // Measure a real rotated DoRA materialization: the graph holds its
    // rotated factor and bias basis together until the layer is submitted.
    {
      constexpr uint32_t width = GGUF_ROTATION_BLOCK, out = 64;
      const test::TemporaryDirectory rotatedDirectory("splash-dora-preparation-peak");
      test::writeFile(rotatedDirectory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(rotatedDirectory.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"use_dora":true,"lora_bias":true})");
      const uint64_t aBytes = uint64_t{width} * sizeof(float), bBytes = out * sizeof(float);
      const std::string h = "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1," +
          std::to_string(width) + "],\"data_offsets\":[0," + std::to_string(aBytes) + "]},\"" + prefix +
          "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[64,1],\"data_offsets\":[" +
          std::to_string(aBytes) + "," + std::to_string(aBytes + bBytes) + "]},\"" + prefix +
          "lora_B.bias\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[" +
          std::to_string(aBytes + bBytes) + "," + std::to_string(aBytes + 2 * bBytes) + "]},\"" + prefix +
          "lora_magnitude_vector\":{\"dtype\":\"F32\",\"shape\":[64],\"data_offsets\":[" +
          std::to_string(aBytes + 2 * bBytes) + "," + std::to_string(aBytes + 3 * bBytes) + "]}}";
      std::vector<uint8_t> file(sizeof(uint64_t) + h.size() + aBytes + 3 * bBytes);
      const uint64_t hBytes = h.size();
      std::memcpy(file.data(), &hBytes, sizeof(hBytes));
      std::memcpy(file.data() + sizeof(hBytes), h.data(), h.size());
      const float one = 1.0F;
      for (uint64_t i = 0; i < (aBytes + 3 * bBytes) / sizeof(float); ++i)
        std::memcpy(file.data() + sizeof(hBytes) + h.size() + i * sizeof(float), &one, sizeof(one));
      test::writeFile(rotatedDirectory.path() / "adapter_model.safetensors", file);
      std::vector<uint8_t> native(uint64_t{out} * (width / 32) * 34, 0);
      for (size_t block = 0; block < native.size() / 34; ++block) {
        native[block * 34 + 1] = 0x3c; // F16 scale 1
        native[block * 34 + 2] = 1;
      }
      const auto packed = gguf_reference::repack(gguf_reference::Q80, native, out, width, nullptr);
      auto upload = [&](const std::vector<uint8_t> &bytes) {
        auto buffer = test::sharedBuffer(backend, bytes.size());
        std::memcpy(buffer.contents(), bytes.data(), bytes.size());
        return buffer;
      };
      ops::BlockWeights blocks;
      blocks.segments.push_back(ops::QuantizedSegment::planes(GGUF_FMT_Q80, out, width,
                                                               upload(packed.w0), {}, upload(packed.meta)));
      auto signs = test::sharedBuffer(backend, width);
      std::memset(signs.contents(), 1, width);
      model::Qwen3_8Weights baseWeights;
      baseWeights.layers.resize(1);
      baseWeights.layers[0].gateProjection = ops::Projection(out, width, std::move(blocks));
      baseWeights.layers[0].gateProjection.rotation.signs = signs;
      model::LoadedModel base;
      base.target = std::move(baseWeights);
      model::QwenTargetDimensions dims;
      dims.layers = 1;
      dims.hiddenSize = width;
      dims.intermediateSize = out;
      auto source = std::make_shared<model::PeftAdapter>(rotatedDirectory.path(), dims, fingerprint);
      const uint64_t resident = source->estimatedResidentBytes();
      const uint64_t peak = model::estimatedAdapterPreparationPeakBytes(*source, base);
      backend.restartPeaks();
      const uint64_t before = backend.memoryStats().allocatedBytes;
      model::AdapterExecutionView view(backend, source, &base);
      const uint64_t observed = backend.memoryStats().peakAllocatedBytes - before;
      const uint64_t hostScratch = 3 * uint64_t{width} * sizeof(float);
      test::require(view.residentBytes() <= resident && peak > resident &&
                        observed > view.residentBytes() && observed + hostScratch <= peak &&
                        observed - view.residentBytes() + hostScratch <= peak - resident,
                    "rotated DoRA preparation exceeded its peak admission");
    }

    // Run the model's dense prefill boundary with interleaved request owners.
    // Zero base matrices make the expected LoRA contribution independent of
    // quantization while exercising the production quantized projection path.
    {
      constexpr uint32_t width = 256, liveRows = 17, storageRows = 128;
      model::QwenTargetDimensions dimensions;
      dimensions.layers = 1;
      dimensions.vocabularySize = width;
      dimensions.hiddenSize = width;
      dimensions.intermediateSize = width;
      dimensions.attentionKvHeads = 1;
      dimensions.attentionHeadDimension = 64;
      const std::array<uint32_t, 1> captures{0};
      model::QwenTargetGeometry geometry(dimensions, captures);
      geometry.kvLayout.attentionLayers = 1;
      geometry.kvLayout.kvHeads = 1;
      geometry.kvLayout.headDimension = 64;
      geometry.prefillProjections.push_back({width, width});
      geometry.decodeProjections.push_back({width, width});
      geometry.gateUpProjections.push_back({width, width});
      model::QwenTargetWeightsBase targetWeights;
      ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);

      std::vector<uint8_t> native(width * (width / 32) * 34, 0);
      const auto packed = gguf_reference::repack(gguf_reference::Q80, native, width, width, nullptr);
      const auto upload = [&](const std::vector<uint8_t> &bytes) {
        auto buffer = test::sharedBuffer(backend, bytes.size());
        std::memcpy(buffer.contents(), bytes.data(), bytes.size());
        return buffer;
      };
      const ops::Projection base(width, width, ops::BlockWeights{{ops::QuantizedSegment::planes(
          GGUF_FMT_Q80, width, width, upload(packed.w0), {}, upload(packed.meta))}});
      targetWeights.logitsProjection = base;
      targetWeights.tokenEmbedding = ops::EmbeddingWeights(width, width,
          ops::StoredRows(upload(native), GGUF_FMT_Q80));
      DensePrefillHarness target(targetWeights, geometry, backend, plans);
      const ops::SwiGluProjections ffn{&base, &base, &base};
      const auto normBuffer = test::sharedBuffer(backend, width * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(normBuffer.contents()), width, test::floatToBf16(1.0F));
      const ops::NormWeights norm{normBuffer};

      std::array<std::shared_ptr<model::PeftAdapter>, 2> sources;
      const test::TemporaryDirectory ownerA("splash-dense-prefill-owner-a");
      const test::TemporaryDirectory ownerB("splash-dense-prefill-owner-b");
      for (uint32_t owner = 0; owner < sources.size(); ++owner) {
        const auto &directory = owner ? ownerB.path() : ownerA.path();
        test::writeFile(directory / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(directory / "adapter_config.json",
                        R"({"peft_type":"LORA","target_modules":["gate_proj","up_proj","down_proj"],"r":1,"lora_alpha":1})");
        std::string header = "{";
        for (uint32_t projection = 0; projection < 3; ++projection) {
          const std::string name = projection == 0 ? "gate_proj" : projection == 1 ? "up_proj" : "down_proj";
          const std::string root = "base_model.model.model.language_model.layers.0.mlp." + name + ".";
          const uint32_t offset = projection * 2 * width * sizeof(float);
          if (projection) header += ",";
          header += "\"" + root + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,256],\"data_offsets\":[" +
                    std::to_string(offset) + "," + std::to_string(offset + width * 4) + "]},";
          header += "\"" + root + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[256,1],\"data_offsets\":[" +
                    std::to_string(offset + width * 4) + "," + std::to_string(offset + 2 * width * 4) + "]}";
        }
        header += "}";
        std::vector<float> factors(6 * width, 0.0F);
        for (uint32_t projection = 0; projection < 3; ++projection) {
          factors[projection * 2 * width] = 1.0F;
          factors[(projection * 2 + 1) * width] = owner ? 0.5F : 1.0F;
        }
        std::vector<uint8_t> file(sizeof(uint64_t) + header.size() + factors.size() * sizeof(float));
        const uint64_t headerSize = header.size();
        std::memcpy(file.data(), &headerSize, sizeof(headerSize));
        std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
        std::memcpy(file.data() + sizeof(headerSize) + header.size(), factors.data(), factors.size() * sizeof(float));
        test::writeFile(directory / "adapter_model.safetensors", file);
        sources[owner] = std::make_shared<model::PeftAdapter>(directory, dimensions, fingerprint);
      }
      model::AdapterExecutionView adapterA(backend, sources[0]), adapterB(backend, sources[1]);
      const test::TemporaryDirectory rankDirectory("splash-decode-rank-scratch");
      test::writeFile(rankDirectory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(rankDirectory.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":33,"lora_alpha":33})");
      const std::string rankPrefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
      const uint64_t rankBytes = uint64_t{33} * width * sizeof(float);
      const std::string rankHeader = "{\"" + rankPrefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[33,256],\"data_offsets\":[0," +
          std::to_string(rankBytes) + "]},\"" + rankPrefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[256,33],\"data_offsets\":[" +
          std::to_string(rankBytes) + "," + std::to_string(2 * rankBytes) + "]}}";
      const uint64_t rankHeaderBytes = rankHeader.size();
      std::vector<uint8_t> rankFile(sizeof(uint64_t) + rankHeaderBytes + 2 * rankBytes, 0);
      std::memcpy(rankFile.data(), &rankHeaderBytes, sizeof(rankHeaderBytes));
      std::memcpy(rankFile.data() + sizeof(rankHeaderBytes), rankHeader.data(), rankHeaderBytes);
      const float rankValue = 1.0F;
      std::memcpy(rankFile.data() + sizeof(rankHeaderBytes) + rankHeaderBytes, &rankValue, sizeof(rankValue));
      std::memcpy(rankFile.data() + sizeof(rankHeaderBytes) + rankHeaderBytes + rankBytes, &rankValue, sizeof(rankValue));
      test::writeFile(rankDirectory.path() / "adapter_model.safetensors", rankFile);
      auto rankSource = std::make_shared<model::PeftAdapter>(rankDirectory.path(), dimensions, fingerprint);
      model::AdapterExecutionView rankView(backend, rankSource);
      std::vector<std::shared_ptr<const model::PeftAdapter>> arrowTasks{sources[0], sources[1]};
      model::AdapterExecutionView decodeArrow(backend, arrowTasks, {}, 1, 1.0F, {}, "decode-arrow", {});
      const auto residual = test::sharedBuffer(backend, storageRows * width * sizeof(uint16_t));
      const auto outputBacking = test::sharedBuffer(backend, (storageRows * width + 128) * sizeof(uint16_t));
      const auto outputRows = backend.view(outputBacking, 0, storageRows * width * sizeof(uint16_t));
      const auto normalized = test::sharedBuffer(backend, storageRows * width * sizeof(uint16_t));
      const auto gate = test::sharedBuffer(backend, storageRows * width * sizeof(uint16_t));
      const auto intermediate = test::sharedBuffer(backend, storageRows * width * sizeof(uint16_t));
      const ops::LinearScratchSize sizes = plans.linear().scratchSize(base.shape(), liveRows);
      const auto allocate = [&](uint64_t bytes) {
        return bytes ? test::sharedBuffer(backend, bytes) : metal::MetalBuffer{};
      };
      const ops::LinearScratch linearScratch{allocate(sizes.input), allocate(sizes.sums),
                                              allocate(sizes.partials), allocate(sizes.counters),
                                              allocate(sizes.rotated)};
      if (linearScratch.counters) std::memset(linearScratch.counters.contents(), 0, sizes.counters);
      model::QwenTargetPrefillBuffers buffers;
      buffers.normalized = normalized;
      buffers.denseGateScratch = gate;
      buffers.denseIntermediate = intermediate;
      buffers.linearScratch = linearScratch;
      const auto fill = [&] {
        std::fill_n(static_cast<uint16_t *>(residual.contents()), storageRows * width, test::floatToBf16(1));
        std::fill_n(static_cast<uint16_t *>(outputBacking.contents()), storageRows * width + 128, uint16_t{0xa5a5});
      };
      const std::array<const model::AdapterExecutionView *, 4> owners{nullptr, &adapterA, &adapterB, &adapterA};
      const std::array<uint32_t, 4> begins{0, 4, 8, 12};
      const std::array<uint32_t, 4> counts{4, 4, 4, 5};
      std::array<model::QwenTargetPrefillSequence, 4> sequences{};
      for (uint32_t i = 0; i < sequences.size(); ++i) {
        sequences[i].rowBegin = begins[i];
        sequences[i].rows = counts[i];
        sequences[i].request.adapter = owners[i];
      }
      {
        constexpr uint32_t decodeRows = 6, decodeCap = 3;
        auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
        laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
        std::array<model::QwenTargetPrefillSequence, 3> decodeSequences{};
        decodeSequences[1].request.adapter = &adapterA;
        decodeSequences[2].request.adapter = &adapterB;
        model::QwenTargetDecodeBuffers decode;
        decode.step = {3, decodeRows, decodeCap};
        auto decodeBuffers = buffers;
        decodeBuffers.laneRows = layout;
        fill();
        std::fill_n(static_cast<uint16_t *>(outputRows.contents()), storageRows * width, test::floatToBf16(10));
        metal::CommandGraph decodeGraph;
        target.decodeProjection(decodeGraph, decodeBuffers, decodeSequences, decode, residual, outputRows, width);
        static_cast<void>(backend.submitCommandAsync(decodeGraph.dispatches()).wait());
        const auto *actual = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = 0; row < decodeRows; ++row) {
          const float increment = row < 3 ? 0.0F : row == 3 ? 1.0F : 0.5F;
          const uint16_t expected = test::floatToBf16(10.0F + increment);
          test::require(actual[row * width] == expected,
                        "decode projection used the wrong lane adapter");
        }
        std::swap(decodeSequences[1].request.adapter, decodeSequences[2].request.adapter);
        fill();
        std::fill_n(static_cast<uint16_t *>(outputRows.contents()), storageRows * width, test::floatToBf16(10));
        metal::CommandGraph swappedGraph;
        target.decodeProjection(swappedGraph, decodeBuffers, decodeSequences, decode, residual, outputRows, width);
        static_cast<void>(backend.submitCommandAsync(swappedGraph.dispatches()).wait());
        const auto *swapped = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = 0; row < decodeRows; ++row) {
          const float increment = row < 3 ? 0.0F : row == 3 ? 0.5F : 1.0F;
          test::require(swapped[row * width] == test::floatToBf16(10.0F + increment),
                        "swapping decode owners changed the wrong lane");
        }
        std::swap(decodeSequences[1].request.adapter, decodeSequences[2].request.adapter);
        // Feed the production projection directly from the selector's device
        // layout, changing that layout on the next command without a readback.
        ops::DraftSelectorBuffers selector;
        constexpr uint32_t treeRows = 3 * SPLASH_TARGET_VERIFY_ROWS;
        selector.treeTokens = test::sharedBuffer(backend, treeRows * sizeof(uint32_t));
        selector.trees = test::sharedBuffer(backend, treeRows * sizeof(ops::TreeRow));
        selector.treeScores = test::sharedBuffer(backend, treeRows * 2 * sizeof(float));
        selector.treeSizes = test::sharedBuffer(backend, 3 * sizeof(uint32_t));
        selector.inputTokens = test::sharedBuffer(backend, decodeRows * sizeof(uint32_t));
        selector.treeRows = test::sharedBuffer(backend, decodeRows * sizeof(ops::TreeRow));
        selector.laneRows = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        selector.verifySources = test::sharedBuffer(backend, decodeRows * sizeof(uint32_t));
        auto *sizes = static_cast<uint32_t *>(selector.treeSizes.contents());
        auto *trees = static_cast<ops::TreeRow *>(selector.trees.contents());
        auto *scores = static_cast<float *>(selector.treeScores.contents());
        auto *tokens = static_cast<uint32_t *>(selector.treeTokens.contents());
        uint32_t firstLaneOneRows = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
          for (uint32_t lane = 0; lane < 3; ++lane) {
            sizes[lane] = pass && lane == 1 ? 1 : 3;
            for (uint32_t row = 0; row < 3; ++row) {
              const uint32_t at = lane * SPLASH_TARGET_VERIFY_ROWS + row;
              trees[at] = {row ? (1u << (row + 1)) - 1 : 1u,
                           static_cast<uint16_t>(row ? row - 1 : SPLASH_TREE_ROOT), static_cast<uint16_t>(row)};
              tokens[at] = 100 * lane + row;
              scores[2 * at + 1] = row == 1 ? float(3 - lane) : float(3 - lane) * 0.1F;
            }
          }
          fill();
          std::fill_n(static_cast<uint16_t *>(outputRows.contents()), storageRows * width, test::floatToBf16(10));
          auto selectedBuffers = decodeBuffers;
          selectedBuffers.laneRows = selector.laneRows;
          metal::CommandGraph selectedGraph;
          ops::DraftSelector::addVerifyRows(selectedGraph, selector, decode.step);
          target.decodeProjection(selectedGraph, selectedBuffers, decodeSequences, decode, residual, outputRows, width);
          static_cast<void>(backend.submitCommandAsync(selectedGraph.dispatches()).wait());
          const auto *selected = static_cast<const SplashLaneRows *>(selector.laneRows.contents());
          const auto *actualSelected = static_cast<const uint16_t *>(outputRows.contents());
          uint32_t live = 0;
          for (uint32_t lane = 0; lane < 3; ++lane) {
            test::require(selected[lane].first == live, "selector did not pack projection rows");
            const float increment = lane == 0 ? 0.0F : lane == 1 ? 1.0F : 0.5F;
            for (uint32_t row = 0; row < selected[lane].rows; ++row)
              test::require(actualSelected[(live + row) * width] == test::floatToBf16(10 + increment),
                            "selector-produced layout chose the wrong projection owner");
            live += selected[lane].rows;
          }
          if (!pass) firstLaneOneRows = selected[1].rows;
          else test::require(selected[1].rows == 1 && selected[1].rows != firstLaneOneRows,
                             "selector did not change projection layout");
          for (uint32_t row = live; row < storageRows; ++row)
            test::require(actualSelected[row * width] == test::floatToBf16(10),
                          "selector projection changed an unused row");
        }
        auto rankOwners = decodeSequences;
        rankOwners[1].request.adapter = &rankView;
        rankOwners[2].request.adapter = &rankView;
        fill();
        std::fill_n(static_cast<uint16_t *>(outputRows.contents()), storageRows * width, test::floatToBf16(10));
        metal::CommandGraph rankDecode;
        target.decodeProjection(rankDecode, decodeBuffers, rankOwners, decode, residual, outputRows, width);
        test::require(std::ranges::any_of(rankDecode.dispatches(), [](const auto &dispatch) {
                        return dispatch.pipelineName == "lora_down";
                      }), "rank-33 decode did not use rank scratch");
        static_cast<void>(backend.submitCommandAsync(rankDecode.dispatches()).wait());
        const auto *rankValues = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = 0; row < decodeRows; ++row)
          test::require(rankValues[row * width] == test::floatToBf16(row < 3 ? 10.0F : 11.0F),
                        "rank-scratch decode did not follow lane ownership");
        auto arrowOwners = decodeSequences;
        arrowOwners[1].request.adapter = &decodeArrow;
        arrowOwners[2].request.adapter = &decodeArrow;
        fill();
        std::fill_n(static_cast<uint16_t *>(outputRows.contents()), storageRows * width, test::floatToBf16(10));
        metal::CommandGraph arrowDecode;
        target.decodeProjection(arrowDecode, decodeBuffers, arrowOwners, decode, residual, outputRows, width);
        static_cast<void>(backend.submitCommandAsync(arrowDecode.dispatches()).wait());
        const auto *arrowValues = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = 0; row < decodeRows; ++row)
          test::require(arrowValues[row * width] == test::floatToBf16(row < 3 ? 10.0F : 11.0F),
                        "Arrow decode did not use the selected owner or task");
        fill();
        metal::CommandGraph denseDecode;
        target.decodeDense(denseDecode, decodeBuffers, decodeSequences, decode, norm, ffn, residual, outputRows);
        static_cast<void>(backend.submitCommandAsync(denseDecode.dispatches()).wait());
        const auto *denseActual = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = 0; row < decodeRows; ++row) {
          const float factor = row < 3 ? 0.0F : row == 3 ? 1.0F : 0.5F;
          const float activated = test::bf16ToFloat(test::floatToBf16(factor * factor / (1.0F + std::exp(-factor))));
          const float expected = 1.0F + factor * activated;
          test::require(std::abs(test::bf16ToFloat(denseActual[row * width]) - expected) < 0.016F,
                        "dense decode FFN used the wrong lane adapter");
        }
      }
      fill();
      metal::CommandGraph mixed;
      target.dense(mixed, buffers, sequences, liveRows, {}, norm, ffn, residual, outputRows);
      static_cast<void>(backend.submitCommandAsync(mixed.dispatches()).wait());
      std::vector<uint16_t> mixedValues(static_cast<uint16_t *>(outputRows.contents()),
                                        static_cast<uint16_t *>(outputRows.contents()) + liveRows * width);
      for (uint32_t i = 0; i < sequences.size(); ++i) {
        fill();
        auto single = sequences[i];
        single.rowBegin = 0;
        single.rows = liveRows;
        metal::CommandGraph isolated;
        target.dense(isolated, buffers, std::span(&single, 1), liveRows, {}, norm, ffn, residual, outputRows);
        static_cast<void>(backend.submitCommandAsync(isolated.dispatches()).wait());
        const auto *values = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = begins[i]; row < begins[i] + counts[i]; ++row)
          for (uint32_t column = 0; column < width; ++column)
            test::require(values[row * width + column] == mixedValues[row * width + column],
                          "mixed dense prefill differs from its isolated owner");
      }
      // Compare a zero-factor adapter with base on the same staged route.
      const test::TemporaryDirectory zeroDirectory("splash-dense-prefill-zero");
      test::writeFile(zeroDirectory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(zeroDirectory.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1})");
      const std::string zeroPrefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
      const std::string zeroHeader = "{\"" + zeroPrefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,256],\"data_offsets\":[0,1024]},\"" +
          zeroPrefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[256,1],\"data_offsets\":[1024,2048]}}";
      const uint64_t zeroHeaderBytes = zeroHeader.size();
      std::vector<uint8_t> zeroFile(sizeof(zeroHeaderBytes) + zeroHeaderBytes + 2 * width * sizeof(float), 0);
      std::memcpy(zeroFile.data(), &zeroHeaderBytes, sizeof(zeroHeaderBytes));
      std::memcpy(zeroFile.data() + sizeof(zeroHeaderBytes), zeroHeader.data(), zeroHeaderBytes);
      test::writeFile(zeroDirectory.path() / "adapter_model.safetensors", zeroFile);
      auto zeroSource = std::make_shared<model::PeftAdapter>(zeroDirectory.path(), dimensions, fingerprint);
      model::AdapterExecutionView zeroView(backend, zeroSource);
      std::array<model::QwenTargetPrefillSequence, 2> zeroSequences{};
      zeroSequences[0].rows = 8;
      zeroSequences[1].rowBegin = 8;
      zeroSequences[1].rows = liveRows - 8;
      zeroSequences[1].request.adapter = &zeroView;
      fill();
      metal::CommandGraph zeroGraph;
      target.dense(zeroGraph, buffers, zeroSequences, liveRows, {}, norm, ffn, residual, outputRows);
      static_cast<void>(backend.submitCommandAsync(zeroGraph.dispatches()).wait());
      const auto *zeroOutput = static_cast<const uint16_t *>(outputRows.contents());
      for (uint32_t row = 1; row < liveRows; ++row)
        for (uint32_t column = 0; column < width; ++column)
          test::require(zeroOutput[row * width + column] == zeroOutput[column],
                        "zero-factor dense adapter changed base output on the staged route");
      const auto rounded = [](float value) { return test::bf16ToFloat(test::floatToBf16(value)); };
      for (uint32_t row = 0; row < liveRows; ++row) {
        const float factor = row < 4 ? 0.0F : row < 8 || row >= 12 ? 1.0F : 0.5F;
        const float activated = rounded(factor * (factor / (1.0F + std::exp(-factor))));
        const float expected = rounded(1.0F + factor * activated);
        test::require(std::abs(test::bf16ToFloat(mixedValues[row * width]) - expected) <= 0.016F,
                      "dense gate/up/down differ from stored-factor SwiGLU reference");
      }
      fill();
      const std::array<uint32_t, 4> compactRows{3, 7, 11, 16};
      metal::CommandGraph compact;
      target.dense(compact, buffers, sequences, liveRows, compactRows, norm, ffn, residual, residual);
      static_cast<void>(backend.submitCommandAsync(compact.dispatches()).wait());
      const auto *compactValues = static_cast<const uint16_t *>(residual.contents());
      for (uint32_t i = 0; i < compactRows.size(); ++i)
        for (uint32_t column = 0; column < width; ++column)
          test::require(compactValues[i * width + column] == mixedValues[compactRows[i] * width + column],
                        "compacted dense prefill changed owner or aliased output");
      for (uint32_t row = compactRows.size(); row < storageRows; ++row)
        for (uint32_t column = 0; column < width; ++column)
          test::require(compactValues[row * width + column] == test::floatToBf16(1),
                        "compacted dense prefill changed an untouched hidden row");
      for (uint32_t i = 0; i < 128; ++i)
        test::require(static_cast<const uint16_t *>(outputBacking.contents())[storageRows * width + i] == 0xa5a5,
                      "dense prefill wrote beyond the output working extent");

      // Isolate each saved projection at the production boundary. Full
      // matrices carry just one nonzero coefficient so their order is visible.
      for (uint32_t replaced = 0; replaced < 3; ++replaced) {
        const test::TemporaryDirectory savedDirectory("splash-dense-prefill-full");
        test::writeFile(savedDirectory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        const std::string name = replaced == 0 ? "gate_proj" : replaced == 1 ? "up_proj" : "down_proj";
        test::writeFile(savedDirectory.path() / "adapter_config.json",
                        "{\"peft_type\":\"LORA\",\"modules_to_save\":[\"mlp." + name +
                        "\"],\"r\":1,\"lora_alpha\":1}");
        const std::string key = "base_model.model.model.language_model.layers.0.mlp." + name +
                                ".modules_to_save.default.weight";
        const uint64_t byteCount = uint64_t{width} * width * sizeof(uint16_t);
        const std::string savedHeader = "{\"" + key + "\":{\"dtype\":\"F16\",\"shape\":[256,256],"
                                        "\"data_offsets\":[0," + std::to_string(byteCount) + "]}}";
        std::vector<uint8_t> savedFile(sizeof(uint64_t) + savedHeader.size() + byteCount, 0);
        const uint64_t savedHeaderBytes = savedHeader.size();
        const __fp16 one = 1;
        std::memcpy(savedFile.data(), &savedHeaderBytes, sizeof(savedHeaderBytes));
        std::memcpy(savedFile.data() + sizeof(savedHeaderBytes), savedHeader.data(), savedHeader.size());
        std::memcpy(savedFile.data() + sizeof(savedHeaderBytes) + savedHeader.size(), &one, sizeof(one));
        test::writeFile(savedDirectory.path() / "adapter_model.safetensors", savedFile);
        const auto savedSource = std::make_shared<model::PeftAdapter>(savedDirectory.path(), dimensions, fingerprint);
        model::AdapterExecutionView savedView(backend, savedSource);
        std::vector<uint8_t> identityNative(native.size(), 0);
        const __fp16 scale = 1;
        std::memcpy(identityNative.data(), &scale, sizeof(scale));
        identityNative[2] = 1;
        const auto identityPacked = gguf_reference::repack(gguf_reference::Q80, identityNative, width, width, nullptr);
        const ops::Projection identity(width, width, ops::BlockWeights{{ops::QuantizedSegment::planes(
            GGUF_FMT_Q80, width, width, upload(identityPacked.w0), {}, upload(identityPacked.meta))}});
        ops::SwiGluProjections savedFfn{&identity, &identity, &identity};
        if (replaced == 0) savedFfn.gate = &base;
        if (replaced == 1) savedFfn.up = &base;
        if (replaced == 2) savedFfn.down = &base;
        auto sequence = sequences[0];
        sequence.rowBegin = 0;
        sequence.rows = liveRows;
        sequence.request.adapter = &savedView;
        fill();
        metal::CommandGraph savedGraph;
        target.dense(savedGraph, buffers, std::span(&sequence, 1), liveRows, {}, norm, savedFfn, residual, outputRows);
        static_cast<void>(backend.submitCommandAsync(savedGraph.dispatches()).wait());
        const float actual = test::bf16ToFloat(static_cast<const uint16_t *>(outputRows.contents())[0]);
        test::require(std::abs(actual - rounded(1.0F + rounded(1.0F / (1.0F + std::exp(-1.0F))))) <= 0.016F,
                      "saved dense projection was not selected before its operation boundary");
      }
      const test::TemporaryDirectory packedDirectory("splash-dense-prefill-packed");
      const auto packedPath = packedDirectory.path() / "adapter.gguf";
      test::writeFile(packedPath.string() + ".splash-base.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::gguf::Bytes packedWeight(width * 144, 0);
      const __fp16 one = 1;
      std::memcpy(packedWeight.data(), &one, sizeof(one));
      packedWeight[4] = 1;
      packedWeight[16] = 1;
      test::writeFile(packedPath, test::gguf::file(
          {test::gguf::stringKey("general.architecture", "qwen35"),
           test::gguf::stringKey("general.type", "adapter"),
           test::gguf::stringKey("adapter.type", "lora")},
          {{"blk.0.ffn_gate.weight", {width, width}, 12, packedWeight}}));
      const auto packedSource = std::make_shared<model::PeftAdapter>(packedPath, dimensions, fingerprint);
      model::AdapterExecutionView packedView(backend, packedSource);
      auto packedSequence = sequences[0];
      packedSequence.rowBegin = 0;
      packedSequence.rows = liveRows;
      packedSequence.request.adapter = &packedView;
      std::vector<uint8_t> packedIdentityNative(native.size(), 0);
      std::memcpy(packedIdentityNative.data(), &one, sizeof(one));
      packedIdentityNative[2] = 1;
      const auto packedIdentity = gguf_reference::repack(gguf_reference::Q80, packedIdentityNative, width, width, nullptr);
      const ops::Projection packedBaseIdentity(width, width, ops::BlockWeights{{ops::QuantizedSegment::planes(
          GGUF_FMT_Q80, width, width, upload(packedIdentity.w0), {}, upload(packedIdentity.meta))}});
      fill();
      metal::CommandGraph packedGraph;
      target.dense(packedGraph, buffers, std::span(&packedSequence, 1), liveRows, {}, norm,
                   {&base, &packedBaseIdentity, &packedBaseIdentity}, residual, outputRows);
      static_cast<void>(backend.submitCommandAsync(packedGraph.dispatches()).wait());
      const float packedActual = test::bf16ToFloat(static_cast<const uint16_t *>(outputRows.contents())[0]);
      test::require(std::abs(packedActual - rounded(1.0F + rounded(1.0F / (1.0F + std::exp(-1.0F))))) <= 0.016F,
                    "packed saved gate was not used in the dense FFN");

      // Full embedding replacement follows the same device-owned lane rows.
      {
        const test::TemporaryDirectory embeddingDirectory("splash-dense-decode-embedding");
        test::writeFile(embeddingDirectory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(embeddingDirectory.path() / "adapter_config.json",
                        R"({"peft_type":"LORA","modules_to_save":["embed_tokens"],"r":1,"lora_alpha":1})");
        const std::string header = R"({"base_model.model.model.embed_tokens.modules_to_save.default.weight":{"dtype":"F32","shape":[256,256],"data_offsets":[0,262144]}})";
        const uint64_t headerBytes = header.size();
        std::vector<uint8_t> file(sizeof(headerBytes) + headerBytes + uint64_t{width} * width * sizeof(float), 0);
        std::memcpy(file.data(), &headerBytes, sizeof(headerBytes));
        std::memcpy(file.data() + sizeof(headerBytes), header.data(), headerBytes);
        const float value = 2.0F;
        std::memcpy(file.data() + sizeof(headerBytes) + headerBytes, &value, sizeof(value));
        test::writeFile(embeddingDirectory.path() / "adapter_model.safetensors", file);
        auto source = std::make_shared<model::PeftAdapter>(embeddingDirectory.path(), dimensions, fingerprint);
        model::AdapterExecutionView embeddingView(backend, source);
        auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
        laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
        auto tokens = test::sharedBuffer(backend, 6 * sizeof(uint32_t));
        std::fill_n(static_cast<uint32_t *>(tokens.contents()), 6, 0);
        std::array<model::QwenTargetRequest, 3> owners{};
        owners[1].adapter = &embeddingView;
        fill();
        metal::CommandGraph embeddingGraph;
        target.addDecodeEmbedding(embeddingGraph, tokens, outputRows, layout, {3, 6, 3}, owners);
        static_cast<void>(backend.submitCommandAsync(embeddingGraph.dispatches()).wait());
        const auto *actual = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = 0; row < 6; ++row)
          test::require(actual[row * width] == test::floatToBf16(row == 3 ? 2.0F : 0.0F),
                        "saved embedding did not follow device lane ownership");
      }

      // Production embedding/head selection with an ordinary rank-one adapter
      // and a sparse adapter that introduces one vocabulary token. Softcapping
      // the resulting logits distinguishes finishing before/after the update.
      {
        const test::TemporaryDirectory lowDirectory("splash-decode-vocabulary-lora");
        test::writeFile(lowDirectory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(lowDirectory.path() / "adapter_config.json",
                        R"({"peft_type":"LORA","target_modules":["embed_tokens","lm_head"],"r":1,"lora_alpha":1})");
        const std::string header =
            R"({"base_model.model.model.embed_tokens.lora_embedding_A":{"dtype":"F32","shape":[1,256],"data_offsets":[0,1024]},"base_model.model.model.embed_tokens.lora_embedding_B":{"dtype":"F32","shape":[256,1],"data_offsets":[1024,2048]},"base_model.model.lm_head.lora_A.weight":{"dtype":"F32","shape":[1,256],"data_offsets":[2048,3072]},"base_model.model.lm_head.lora_B.weight":{"dtype":"F32","shape":[256,1],"data_offsets":[3072,4096]}})";
        const uint64_t headerBytes = header.size();
        std::vector<uint8_t> file(sizeof(headerBytes) + headerBytes + 4096, 0);
        std::memcpy(file.data(), &headerBytes, sizeof(headerBytes));
        std::memcpy(file.data() + sizeof(headerBytes), header.data(), headerBytes);
        const float one = 1.0F;
        for (uint32_t part = 0; part < 4; ++part)
          std::memcpy(file.data() + sizeof(headerBytes) + headerBytes + part * 1024, &one, sizeof(one));
        test::writeFile(lowDirectory.path() / "adapter_model.safetensors", file);
        auto lowSource = std::make_shared<model::PeftAdapter>(lowDirectory.path(), dimensions, fingerprint);
        model::AdapterExecutionView lowView(backend, lowSource);

        const test::TemporaryDirectory sparseDirectory("splash-decode-vocabulary-sparse");
        test::writeFile(sparseDirectory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(sparseDirectory.path() / "adapter_config.json",
                        R"({"peft_type":"LORA","target_modules":[],"r":1,"lora_alpha":1,"trainable_token_indices":{"embed_tokens":[256],"lm_head":[256]}})");
        test::writeFile(sparseDirectory.path() / "tokenizer_config.json", "{}");
        const std::string sparseHeader =
            R"({"base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta":{"dtype":"F32","shape":[1,256],"data_offsets":[0,1024]},"base_model.model.lm_head.token_adapter.trainable_tokens_delta":{"dtype":"F32","shape":[1,256],"data_offsets":[1024,2048]}})";
        const uint64_t sparseHeaderBytes = sparseHeader.size();
        std::vector<uint8_t> sparseFile(sizeof(sparseHeaderBytes) + sparseHeaderBytes + 2048, 0);
        std::memcpy(sparseFile.data(), &sparseHeaderBytes, sizeof(sparseHeaderBytes));
        std::memcpy(sparseFile.data() + sizeof(sparseHeaderBytes), sparseHeader.data(), sparseHeaderBytes);
        const float two = 2.0F;
        std::memcpy(sparseFile.data() + sizeof(sparseHeaderBytes) + sparseHeaderBytes, &two, sizeof(two));
        std::memcpy(sparseFile.data() + sizeof(sparseHeaderBytes) + sparseHeaderBytes + 1024, &two, sizeof(two));
        test::writeFile(sparseDirectory.path() / "adapter_model.safetensors", sparseFile);
        auto sparseSource = std::make_shared<model::PeftAdapter>(sparseDirectory.path(), dimensions, fingerprint);
        model::AdapterExecutionView sparseView(backend, sparseSource);
        test::require(sparseView.vocabularySize() == width + 1, "sparse vocabulary was not extended");
        auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
        laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
        auto tokens = test::sharedBuffer(backend, 6 * sizeof(uint32_t));
        auto *tokenValues = static_cast<uint32_t *>(tokens.contents());
        std::fill_n(tokenValues, 6, 0u);
        tokenValues[4] = tokenValues[5] = width;
        std::array<model::QwenTargetRequest, 3> embedOwners{};
        embedOwners[1].adapter = &lowView;
        embedOwners[2].adapter = &sparseView;
        fill();
        metal::CommandGraph embeddingGraph;
        target.addDecodeEmbedding(embeddingGraph, tokens, outputRows, layout, {3, 6, 3}, embedOwners);
        static_cast<void>(backend.submitCommandAsync(embeddingGraph.dispatches()).wait());
        const auto *embedded = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = 0; row < 6; ++row)
          test::require(embedded[row * width] == test::floatToBf16(row < 3 ? 0 : row == 3 ? 1 : 2),
                        "production vocabulary embedding used the wrong owner or token row");
        auto softGeometry = geometry;
        softGeometry.logitSoftcap = 2.0F;
        DensePrefillHarness softTarget(targetWeights, softGeometry, backend, plans);
        auto baseHeadScratch = test::sharedBuffer(backend, storageRows * width * sizeof(float));
        softTarget.setOutputVocabulary(width + 1, baseHeadScratch);
        auto headBuffers = buffers;
        headBuffers.laneRows = layout;
        model::QwenTargetDecodeBuffers decode;
        decode.step = {3, 6, 3};
        std::array<model::QwenTargetPrefillSequence, 3> headOwners{};
        headOwners[1].request.adapter = &lowView;
        headOwners[2].request.adapter = &sparseView;
        auto logits = test::sharedBuffer(backend, (storageRows * (width + 1) + 8) * sizeof(float));
        auto *values = static_cast<float *>(logits.contents());
        std::fill_n(values, storageRows * (width + 1) + 8, -99.0F);
        fill();
        metal::CommandGraph headGraph;
        softTarget.decodeHead(headGraph, headBuffers, headOwners, decode, norm, residual, normalized, logits);
        static_cast<void>(backend.submitCommandAsync(headGraph.dispatches()).wait());
        for (uint32_t row = 0; row < 6; ++row) {
          const float first = row == 3 ? 2.0F * std::tanh(0.5F) : 0.0F;
          test::require(std::abs(values[row * (width + 1)] - first) < 0.01F,
                        "head LoRA did not precede a single logit finish");
          const float extra = values[row * (width + 1) + width];
          test::require(row >= 4 ? std::abs(extra - 2.0F * std::tanh(1.0F)) < 0.01F :
                                   std::isinf(extra) && extra < 0,
                        "sparse head ownership or expanded vocabulary tail is incorrect");
        }
        for (uint32_t i = 0; i < 8; ++i)
          test::require(values[storageRows * (width + 1) + i] == -99.0F,
                        "expanded production head changed its guard");
      }

      // The selected fused input replaces Q while K and V retain their base weights.
      {
        const test::TemporaryDirectory inputDirectory("splash-decode-input-selection");
        test::writeFile(inputDirectory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(inputDirectory.path() / "adapter_config.json",
                        R"({"peft_type":"LORA","modules_to_save":["q_proj"],"r":1,"lora_alpha":1})");
        const std::string header = R"({"base_model.model.model.language_model.layers.0.self_attn.q_proj.modules_to_save.default.weight":{"dtype":"F32","shape":[256,256],"data_offsets":[0,262144]}})";
        const uint64_t headerBytes = header.size();
        std::vector<uint8_t> file(sizeof(headerBytes) + headerBytes + uint64_t{width} * width * sizeof(float), 0);
        std::memcpy(file.data(), &headerBytes, sizeof(headerBytes));
        std::memcpy(file.data() + sizeof(headerBytes), header.data(), headerBytes);
        const float value = 2.0F;
        std::memcpy(file.data() + sizeof(headerBytes) + headerBytes, &value, sizeof(value));
        test::writeFile(inputDirectory.path() / "adapter_model.safetensors", file);
        auto inputDimensions = dimensions;
        inputDimensions.fullAttentionPeriod = 1;
        inputDimensions.attentionWidth = width;
        inputDimensions.attentionGate = false;
        inputDimensions.attentionKvHeads = 4;
        inputDimensions.packedFullWidth = 3 * width;
        auto source = std::make_shared<model::PeftAdapter>(inputDirectory.path(), inputDimensions, fingerprint);
        model::AdapterExecutionView inputView(backend, source);
        auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
        laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
        std::array<model::QwenTargetPrefillSequence, 3> inputSequences{};
        inputSequences[1].request.adapter = &inputView;
        inputSequences[2].request.adapter = &inputView;
        model::QwenTargetDecodeBuffers decode;
        decode.step = {3, 6, 3};
        auto inputBuffers = buffers;
        inputBuffers.laneRows = layout;
        ops::BlockWeights combined;
        for (uint32_t slice = 0; slice < 3; ++slice) {
          auto segment = base.blocks().segments.front();
          segment.columnOffset = slice * width;
          combined.segments.push_back(segment);
        }
        const ops::Projection fused(3 * width, width, std::move(combined));
        const auto result = test::sharedBuffer(backend, storageRows * 3 * width * sizeof(uint16_t));
        fill();
        metal::CommandGraph inputGraph;
        target.decodeSavedInput(inputGraph, inputBuffers, inputSequences, decode, fused, residual, result);
        static_cast<void>(backend.submitCommandAsync(inputGraph.dispatches()).wait());
        const auto *actual = static_cast<const uint16_t *>(result.contents());
        for (uint32_t row = 0; row < 6; ++row) {
          test::require(actual[row * 3 * width] == test::floatToBf16(row < 3 ? 0.0F : 2.0F),
                        "saved Q projection selected the wrong owner");
          test::require(actual[row * 3 * width + width] == 0 && actual[row * 3 * width + 2 * width] == 0,
                        "saved Q projection changed base K or V");
        }
      }

      // Saved output projection selects the replacement before residual work.
      {
        const test::TemporaryDirectory outputDirectory("splash-decode-output-selection");
        test::writeFile(outputDirectory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(outputDirectory.path() / "adapter_config.json",
                        R"({"peft_type":"LORA","modules_to_save":["o_proj"],"r":1,"lora_alpha":1})");
        const std::string header = R"({"base_model.model.model.language_model.layers.0.self_attn.o_proj.modules_to_save.default.weight":{"dtype":"F32","shape":[256,256],"data_offsets":[0,262144]}})";
        const uint64_t headerBytes = header.size();
        std::vector<uint8_t> file(sizeof(headerBytes) + headerBytes + uint64_t{width} * width * sizeof(float), 0);
        std::memcpy(file.data(), &headerBytes, sizeof(headerBytes));
        std::memcpy(file.data() + sizeof(headerBytes), header.data(), headerBytes);
        const float value = 2.0F;
        std::memcpy(file.data() + sizeof(headerBytes) + headerBytes, &value, sizeof(value));
        test::writeFile(outputDirectory.path() / "adapter_model.safetensors", file);
        auto outputDimensions = dimensions;
        outputDimensions.fullAttentionPeriod = 1;
        outputDimensions.attentionWidth = width;
        auto source = std::make_shared<model::PeftAdapter>(outputDirectory.path(), outputDimensions, fingerprint);
        model::AdapterExecutionView outputView(backend, source);
        auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
        laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
        std::array<model::QwenTargetPrefillSequence, 3> outputSequences{};
        outputSequences[1].request.adapter = &outputView;
        outputSequences[2].request.adapter = &outputView;
        model::QwenTargetDecodeBuffers decode;
        decode.step = {3, 6, 3};
        auto outputBuffers = buffers;
        outputBuffers.laneRows = layout;
        fill();
        metal::CommandGraph outputGraph;
        target.decodeSavedOutput(outputGraph, outputBuffers, outputSequences, decode, base, residual, outputRows);
        static_cast<void>(backend.submitCommandAsync(outputGraph.dispatches()).wait());
        const auto *actual = static_cast<const uint16_t *>(outputRows.contents());
        for (uint32_t row = 0; row < 6; ++row)
          test::require(actual[row * width] == test::floatToBf16(row < 3 ? 0.0F : 2.0F),
                        "saved output projection did not select the lane's weight");
      }

      // A saved output head is selected per device-owned decode lane.
      {
        const test::TemporaryDirectory headDirectory("splash-dense-decode-head");
        test::writeFile(headDirectory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(headDirectory.path() / "adapter_config.json",
                        R"({"peft_type":"LORA","modules_to_save":["lm_head"],"r":1,"lora_alpha":1})");
        const std::string header = R"({"base_model.model.lm_head.modules_to_save.default.weight":{"dtype":"F32","shape":[256,256],"data_offsets":[0,262144]}})";
        const uint64_t headerBytes = header.size();
        std::vector<uint8_t> file(sizeof(headerBytes) + headerBytes + uint64_t{width} * width * sizeof(float), 0);
        std::memcpy(file.data(), &headerBytes, sizeof(headerBytes));
        std::memcpy(file.data() + sizeof(headerBytes), header.data(), headerBytes);
        const float oneHead = 1.0F;
        std::memcpy(file.data() + sizeof(headerBytes) + headerBytes, &oneHead, sizeof(oneHead));
        test::writeFile(headDirectory.path() / "adapter_model.safetensors", file);
        auto source = std::make_shared<model::PeftAdapter>(headDirectory.path(), dimensions, fingerprint);
        model::AdapterExecutionView headView(backend, source);
        auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
        laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
        std::array<model::QwenTargetPrefillSequence, 3> headSequences{};
        headSequences[1].request.adapter = &headView;
        model::QwenTargetDecodeBuffers decode;
        decode.step = {3, 6, 3};
        auto headBuffers = buffers;
        headBuffers.laneRows = layout;
        auto logits = test::sharedBuffer(backend, (storageRows * width + 16) * sizeof(float));
        fill();
        metal::CommandGraph headGraph;
        target.decodeHead(headGraph, headBuffers, headSequences, decode, norm, residual, normalized, logits);
        static_cast<void>(backend.submitCommandAsync(headGraph.dispatches()).wait());
        const auto *actual = static_cast<const float *>(logits.contents());
        for (uint32_t row = 0; row < 6; ++row)
          test::require(std::abs(actual[row * width] - (row == 3 ? 1.0F : 0.0F)) < 0.01F,
                        "saved head did not follow device lane ownership");
        // Two distinct immutable saved heads plus base, reused in non-adjacent lanes.
        const float twoHead = 2.0F;
        std::memcpy(file.data() + sizeof(headerBytes) + headerBytes, &twoHead, sizeof(twoHead));
        test::writeFile(headDirectory.path() / "adapter_model.safetensors", file);
        auto secondHeadSource = std::make_shared<model::PeftAdapter>(headDirectory.path(), dimensions, fingerprint);
        model::AdapterExecutionView secondHeadView(backend, secondHeadSource);
        constexpr uint32_t wideLanes = 8, wideCap = SPLASH_TARGET_VERIFY_ROWS, wideRows = wideLanes * wideCap;
        static_assert(wideRows <= storageRows);
        auto wideLayout = test::sharedBuffer(backend, wideLanes * sizeof(SplashLaneRows));
        auto *wideLaneRows = static_cast<SplashLaneRows *>(wideLayout.contents());
        std::array<model::QwenTargetPrefillSequence, wideLanes> wideSequences{};
        for (uint32_t lane = 0; lane < wideLanes; ++lane) {
          wideLaneRows[lane] = {lane * wideCap, wideCap};
          if (lane % 3 == 1) wideSequences[lane].request.adapter = &headView;
          if (lane % 3 == 2) wideSequences[lane].request.adapter = &secondHeadView;
        }
        model::QwenTargetDecodeBuffers wideDecode;
        wideDecode.step = {wideLanes, wideRows, wideCap};
        headBuffers.laneRows = wideLayout;
        std::fill_n(static_cast<float *>(logits.contents()), storageRows * width + 16, -99.0F);
        fill();
        metal::CommandGraph wideGraph;
        target.decodeHead(wideGraph, headBuffers, wideSequences, wideDecode, norm, residual, normalized, logits);
        static_cast<void>(backend.submitCommandAsync(wideGraph.dispatches()).wait());
        for (uint32_t row = 0; row < wideRows; ++row)
          test::require(std::abs(actual[row * width] - float((row / wideCap) % 3)) < 0.01F,
                        "wide saved head changed lane ownership");
        for (uint32_t row = wideRows; row < storageRows; ++row)
          test::require(actual[row * width] == -99.0F, "wide saved head changed an unused row");
        for (uint32_t i = 0; i < 16; ++i)
          test::require(actual[storageRows * width + i] == -99.0F, "wide saved head changed its guard");
      }

      // Final norm and head selection must follow each live decode lane.
      {
        const test::TemporaryDirectory finalNormDirectory("splash-decode-final-norm");
        const auto finalNormPath = finalNormDirectory.path() / "adapter.gguf";
        test::writeFile(finalNormPath.string() + ".splash-base.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::gguf::Bytes normValues;
        for (uint32_t column = 0; column < width; ++column) test::gguf::append(normValues, 2.0F);
        test::writeFile(finalNormPath, test::gguf::file(
            {test::gguf::stringKey("general.architecture", "qwen35"),
             test::gguf::stringKey("general.type", "adapter"),
             test::gguf::stringKey("adapter.type", "lora")},
            {{"output_norm.weight", {width}, model::ggml::kF32, normValues},
             {"blk.0.attn_norm.weight", {width}, model::ggml::kF32, normValues}}));
        auto finalDimensions = dimensions;
        finalDimensions.layers = 64;
        auto source = std::make_shared<model::PeftAdapter>(finalNormPath, finalDimensions, fingerprint);
        model::AdapterExecutionView finalNormView(backend, source);
        auto headWeights = targetWeights;
        auto headValues = test::sharedBuffer(backend, uint64_t{width} * width * sizeof(float));
        std::fill_n(static_cast<float *>(headValues.contents()), uint64_t{width} * width, 0.0F);
        static_cast<float *>(headValues.contents())[0] = 1.0F;
        headWeights.logitsProjection = ops::Projection(width, width,
            ops::BlockWeights{{ops::QuantizedSegment::floats(width, width, headValues)}});
        headWeights.logitsProjection.destination = ops::FloatOutput::Float32;
        auto finalGeometry = geometry;
        finalGeometry.layers = 64;
        finalGeometry.kvLayout.attentionLayers = 64;
        DensePrefillHarness finalNormTarget(headWeights, finalGeometry, backend, plans);
        auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
        laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
        std::array<model::QwenTargetPrefillSequence, 3> owners{};
        owners[1].request.adapter = &finalNormView;
        model::QwenTargetDecodeBuffers decode;
        decode.step = {3, 6, 3};
        auto headBuffers = buffers;
        headBuffers.laneRows = layout;
        auto logits = test::sharedBuffer(backend, storageRows * width * sizeof(float));
        std::fill_n(static_cast<float *>(logits.contents()), storageRows * width, -99.0F);
        fill();
        metal::CommandGraph mixerGraph;
        finalNormTarget.decodeMixerNorm(mixerGraph, headBuffers, owners, decode, norm, residual);
        static_cast<void>(backend.submitCommandAsync(mixerGraph.dispatches()).wait());
        const auto *mixedNorm = static_cast<const uint16_t *>(normalized.contents());
        for (uint32_t row = 0; row < 6; ++row)
          test::require(mixedNorm[row * width] == test::floatToBf16(row == 3 ? 2.0F : 1.0F),
                        "saved mixer norm did not follow device lane ownership");
        metal::CommandGraph graph;
        finalNormTarget.decodeHead(graph, headBuffers, owners, decode, norm, residual, normalized, logits);
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        const auto *actual = static_cast<const float *>(logits.contents());
        for (uint32_t row = 0; row < 6; ++row)
          test::require(std::abs(actual[row * width] - (row == 3 ? 2.0F : 1.0F)) < 0.01F,
                        "saved final norm did not precede the selected head for its lane");
        for (uint32_t row = 6; row < storageRows; ++row)
          test::require(actual[row * width] == -99.0F, "selected final norm changed an unused head row");

        const auto packedHeadPath = finalNormDirectory.path() / "packed-head.gguf";
        test::writeFile(packedHeadPath.string() + ".splash-base.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        std::vector<uint8_t> headRows(uint64_t{width} * (width / 32) * 34, 0);
        const __fp16 headScale = 1;
        std::memcpy(headRows.data(), &headScale, sizeof(headScale));
        headRows[2] = 2;
        test::writeFile(packedHeadPath, test::gguf::file(
            {test::gguf::stringKey("general.architecture", "qwen35"),
             test::gguf::stringKey("general.type", "adapter"),
             test::gguf::stringKey("adapter.type", "lora")},
            {{"output.weight", {width, width}, model::ggml::kQ8_0, headRows}}));
        auto packedSource = std::make_shared<model::PeftAdapter>(packedHeadPath, finalDimensions, fingerprint);
        model::AdapterExecutionView packedView(backend, packedSource);
        owners[1].request.adapter = &packedView;
        std::fill_n(static_cast<float *>(logits.contents()), storageRows * width, -99.0F);
        metal::CommandGraph packedHeadGraph;
        finalNormTarget.decodeHead(packedHeadGraph, headBuffers, owners, decode, norm, residual, normalized, logits);
        static_cast<void>(backend.submitCommandAsync(packedHeadGraph.dispatches()).wait());
        for (uint32_t row = 0; row < 6; ++row) {
          test::require(std::abs(actual[row * width] - (row == 3 ? 2.0F : 1.0F)) < 0.01F,
                        "packed saved head did not write F32 logits for its selected lane");
          test::require(actual[row * width + 1] == 0.0F,
                        "packed saved head changed an adjacent F32 logit");
        }
        for (uint32_t row = 6; row < storageRows; ++row)
          test::require(actual[row * width] == -99.0F, "packed saved head changed an unused row");

        owners[1].request.adapter = &finalNormView;
        owners[2].request.adapter = &packedView;
        std::fill_n(static_cast<float *>(logits.contents()), storageRows * width, -99.0F);
        metal::CommandGraph hostHeadGraph;
        finalNormTarget.hostHead(hostHeadGraph, headBuffers, owners, norm, residual, normalized, logits);
        static_cast<void>(backend.submitCommandAsync(hostHeadGraph.dispatches()).wait());
        for (uint32_t row = 0; row < 3; ++row)
          test::require(std::abs(actual[row * width] - (row == 0 ? 1.0F : 2.0F)) < 0.01F,
                        "initial or scoring head used another host lane's owner");
        test::require(actual[3 * width] == -99.0F, "host head changed an unused row");
      }

      // A saved norm must follow compact-row ownership, including a request
      // whose adapter has no dense projection of its own.
      const test::TemporaryDirectory normDirectory("splash-dense-prefill-norm");
      const auto savedNormPath = normDirectory.path() / "adapter.gguf";
      test::writeFile(savedNormPath.string() + ".splash-base.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::gguf::Bytes savedNormBytes;
      for (uint32_t i = 0; i < width; ++i) test::gguf::append(savedNormBytes, 2.0F);
      test::writeFile(savedNormPath, test::gguf::file(
          {test::gguf::stringKey("general.architecture", "qwen35"),
           test::gguf::stringKey("general.type", "adapter"),
           test::gguf::stringKey("adapter.type", "lora")},
          {{"blk.0.post_attention_norm.weight", {width}, model::ggml::kF32, savedNormBytes}}));
      auto normDimensions = dimensions;
      normDimensions.layers = 64;
      const auto normSource = std::make_shared<model::PeftAdapter>(savedNormPath, normDimensions, fingerprint);
      model::AdapterExecutionView normView(backend, normSource);
      test::require(!normView.densePrefillWorkspace() &&
                        adapterA.residentBytes() <= sources[0]->estimatedResidentBytes() &&
                        adapterB.residentBytes() <= sources[1]->estimatedResidentBytes(),
                    "dense prefill workspace allocation or admission accounting changed");
      auto normSequences = sequences;
      normSequences[0].request.adapter = &normView;
      fill();
      metal::CommandGraph normGraph;
      target.dense(normGraph, buffers, normSequences, liveRows, compactRows, norm, ffn, residual, residual);
      static_cast<void>(backend.submitCommandAsync(normGraph.dispatches()).wait());
      const auto *normed = static_cast<const uint16_t *>(normalized.contents());
      test::require(normed[0] == test::floatToBf16(2) && normed[width] == test::floatToBf16(1),
                    "compacted post-attention norm used another request's weights");

      {
        constexpr uint32_t experts = 8, intermediateWidth = 64;
        const ops::MoeShape shape{width, experts, 2, intermediateWidth};
        auto routerWeight = test::sharedBuffer(backend, uint64_t{experts} * width * sizeof(float));
        auto scalarWeight = test::sharedBuffer(backend, uint64_t{width} * sizeof(float));
        auto scales = test::sharedBuffer(backend, 3 * experts * sizeof(float));
        auto slots = test::sharedBuffer(backend, experts * sizeof(uint32_t));
        std::fill_n(static_cast<float *>(routerWeight.contents()), experts * width, 0.0F);
        std::fill_n(static_cast<float *>(scalarWeight.contents()), width, 0.0F);
        std::fill_n(static_cast<float *>(scales.contents()), 3 * experts, 1.0F);
        std::fill_n(static_cast<uint32_t *>(slots.contents()), experts, 0);
        static_cast<float *>(routerWeight.contents())[0] = 1.0F;
        const auto makePacked = [&](uint32_t outputWidth, uint32_t inputWidth) {
          std::vector<uint8_t> nativeRows(uint64_t{outputWidth} * (inputWidth / 32) * 34, 0);
          const auto packedRows = gguf_reference::repack(gguf_reference::Q80, nativeRows, outputWidth, inputWidth, nullptr);
          return ops::QuantizedSegment::planes(GGUF_FMT_Q80, outputWidth, inputWidth,
                                                upload(packedRows.w0), {}, upload(packedRows.meta));
        };
        ops::BlockMoeWeights moe;
        moe.router = ops::QuantizedSegment::floats(experts, width, routerWeight);
        moe.sharedScalarGate = ops::QuantizedSegment::floats(1, width, scalarWeight);
        moe.gate.routed = makePacked(intermediateWidth, width);
        moe.up.routed = makePacked(intermediateWidth, width);
        moe.down.routed = makePacked(width, intermediateWidth);
        moe.gate.shared = moe.gate.routed;
        moe.up.shared = moe.up.routed;
        moe.down.shared = moe.down.routed;
        moe.slots = 1;
        moe.slotTable = slots;
        moe.expertScales = scales;
        moe.chunks = ops::residentExpertChunks(moe);
        const auto plan = plans.moe(shape, ops::QuantizedSegment::kFloat32, 6, ops::StepKind::Decode);
        auto moeBuffers = buffers;
        for (const auto &field : ops::kMoeScratchFields) {
          const uint64_t bytes = plan.workspace().*(field.bytes);
          moeBuffers.moe.*(field.buffer) = allocate(bytes);
        }
        auto laneLayout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
        auto *laneRows = static_cast<SplashLaneRows *>(laneLayout.contents());
        laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
        moeBuffers.laneRows = laneLayout;
        std::array<model::QwenTargetPrefillSequence, 3> owners{};
        owners[1].request.adapter = &normView;
        model::QwenTargetDecodeBuffers decode;
        decode.step = {3, 6, 3};
        fill();
        metal::CommandGraph graph;
        const auto routed = target.decodeMoeRouting(graph, moeBuffers, owners, decode, norm, moe, plan,
                                                     residual, outputRows);
        test::require(routed.lanes == 3 && routed.adapterOwners[1] == &normView &&
                          routed.adapterOwners[0] == nullptr && routed.adapterOwners[2] == nullptr,
                      "MoE boundary did not retain ordered lane owners");
        auto selectedRows = test::sharedBuffer(backend, uint64_t{6} * width * sizeof(uint16_t));
        ops::RowCopy::add(graph, routed.input, {0, width, 0}, selectedRows, {0, width, 0}, 6, width);
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        const auto *selectedNorm = static_cast<const uint16_t *>(selectedRows.contents());
        for (uint32_t row = 0; row < 6; ++row)
          test::require(selectedNorm[row * width] == test::floatToBf16(row == 3 ? 2.0F : 1.0F),
                        "MoE post-attention norm did not follow its selected owner");
      }

      // Standalone trained bias and LoRA-B bias must enter before SwiGLU.
      for (bool loraBias : {false, true}) {
        const test::TemporaryDirectory biasDirectory("splash-dense-prefill-bias");
        test::writeFile(biasDirectory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(biasDirectory.path() / "adapter_config.json",
                        loraBias ? R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"lora_bias":true})"
                                 : R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"bias":"all"})");
        const std::string biasPrefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
        std::string biasHeader;
        std::vector<float> biasValues;
        if (loraBias) {
          biasHeader = "{\"" + biasPrefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,256],\"data_offsets\":[0,1024]},\"" +
              biasPrefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[256,1],\"data_offsets\":[1024,2048]},\"" +
              biasPrefix + "lora_B.bias\":{\"dtype\":\"F32\",\"shape\":[256],\"data_offsets\":[2048,3072]}}";
          biasValues.resize(3 * width, 0.0F);
          biasValues[2 * width] = 1.0F;
        } else {
          biasHeader = "{\"" + biasPrefix + "bias\":{\"dtype\":\"F32\",\"shape\":[256],\"data_offsets\":[0,1024]}}";
          biasValues.resize(width, 0.0F);
          biasValues[0] = 1.0F;
        }
        const uint64_t headerBytes = biasHeader.size();
        std::vector<uint8_t> biasFile(sizeof(headerBytes) + headerBytes + biasValues.size() * sizeof(float));
        std::memcpy(biasFile.data(), &headerBytes, sizeof(headerBytes));
        std::memcpy(biasFile.data() + sizeof(headerBytes), biasHeader.data(), headerBytes);
        std::memcpy(biasFile.data() + sizeof(headerBytes) + headerBytes, biasValues.data(), biasValues.size() * sizeof(float));
        test::writeFile(biasDirectory.path() / "adapter_model.safetensors", biasFile);
        auto biasSource = std::make_shared<model::PeftAdapter>(biasDirectory.path(), dimensions, fingerprint);
        model::AdapterExecutionView biasView(backend, biasSource);
        auto biasSequence = sequences[0];
        biasSequence.rowBegin = 0;
        biasSequence.rows = liveRows;
        biasSequence.request.adapter = &biasView;
        fill();
        metal::CommandGraph biasGraph;
        target.dense(biasGraph, buffers, std::span(&biasSequence, 1), liveRows, {}, norm,
                     {&base, &packedBaseIdentity, &packedBaseIdentity}, residual, outputRows);
        static_cast<void>(backend.submitCommandAsync(biasGraph.dispatches()).wait());
        const float actual = test::bf16ToFloat(static_cast<const uint16_t *>(outputRows.contents())[0]);
        test::require(std::abs(actual - rounded(1.0F + rounded(1.0F / (1.0F + std::exp(-1.0F))))) <= 0.016F,
                      "dense prefill bias did not precede SwiGLU");
        auto decodeLayout = test::sharedBuffer(backend, 2 * sizeof(SplashLaneRows));
        auto *decodeRows = static_cast<SplashLaneRows *>(decodeLayout.contents());
        decodeRows[0] = {0, 1}; decodeRows[1] = {1, 2};
        std::array<model::QwenTargetPrefillSequence, 2> decodeOwners{};
        decodeOwners[1].request.adapter = &biasView;
        model::QwenTargetDecodeBuffers decode;
        decode.step = {2, 3, 2};
        auto decodeBuffers = buffers;
        decodeBuffers.laneRows = decodeLayout;
        fill();
        metal::CommandGraph decodeGraph;
        target.decodeDense(decodeGraph, decodeBuffers, decodeOwners, decode, norm,
                           {&base, &packedBaseIdentity, &packedBaseIdentity}, residual, outputRows);
        static_cast<void>(backend.submitCommandAsync(decodeGraph.dispatches()).wait());
        const auto *decodeValues = static_cast<const uint16_t *>(outputRows.contents());
        test::require(decodeValues[0] == test::floatToBf16(1) &&
                      std::abs(test::bf16ToFloat(decodeValues[width]) -
                               rounded(1.0F + rounded(1.0F / (1.0F + std::exp(-1.0F))))) <= 0.016F &&
                      decodeValues[width] == decodeValues[2 * width],
                      "dense decode bias did not follow its owner before SwiGLU");
      }

      // The down DoRA factor acts on the projection before the residual.
      const test::TemporaryDirectory downDirectory("splash-dense-prefill-down-dora");
      test::writeFile(downDirectory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(downDirectory.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","target_modules":["down_proj"],"r":1,"lora_alpha":1,"use_dora":true})");
      const std::string downPrefix = "base_model.model.model.language_model.layers.0.mlp.down_proj.";
      const std::string downHeader = "{\"" + downPrefix +
          "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,256],\"data_offsets\":[0,1024]},\"" +
          downPrefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[256,1],\"data_offsets\":[1024,2048]},\"" +
          downPrefix + "lora_magnitude_vector\":{\"dtype\":\"F32\",\"shape\":[256],\"data_offsets\":[2048,3072]}}";
      std::vector<float> downValues(3 * width, 0.0F);
      downValues[0] = 2.0F;
      std::fill_n(downValues.begin() + width, width, 1.0F);
      std::fill_n(downValues.begin() + 2 * width, width, 1.0F);
      std::vector<uint8_t> downFile(sizeof(uint64_t) + downHeader.size() + downValues.size() * sizeof(float));
      const uint64_t downHeaderBytes = downHeader.size();
      std::memcpy(downFile.data(), &downHeaderBytes, sizeof(downHeaderBytes));
      std::memcpy(downFile.data() + sizeof(downHeaderBytes), downHeader.data(), downHeader.size());
      std::memcpy(downFile.data() + sizeof(downHeaderBytes) + downHeader.size(), downValues.data(),
                  downValues.size() * sizeof(float));
      test::writeFile(downDirectory.path() / "adapter_model.safetensors", downFile);
      std::vector<float> downBaseValues(width * width, 0.0F);
      downBaseValues[0] = 1.0F;
      auto downBaseBuffer = test::sharedBuffer(backend, downBaseValues.size() * sizeof(float));
      std::memcpy(downBaseBuffer.contents(), downBaseValues.data(), downBaseBuffer.sizeBytes());
      const ops::Projection downBase(width, width, ops::BlockWeights{{
          ops::QuantizedSegment::floats(width, width, downBaseBuffer)}});
      model::Qwen3_8Weights downInstalled;
      downInstalled.layers.resize(1);
      downInstalled.layers[0].downProjection = downBase;
      model::LoadedModel downModel;
      downModel.target = std::move(downInstalled);
      const auto downSource = std::make_shared<model::PeftAdapter>(downDirectory.path(), dimensions, fingerprint);
      model::AdapterExecutionView downView(backend, downSource, &downModel);
      const auto *downFactor = downView.find({0, model::PeftProjection::DenseDown, 0});
      test::require(downFactor && downFactor->doraFactor, "down DoRA factor was not prepared");
      const float magnitude = static_cast<const float *>(downFactor->doraFactor.contents())[0];
      test::require(std::abs(magnitude - 1.0F / 3.0F) < 1e-5F, "down DoRA reference factor changed");
      std::vector<uint8_t> identityNative(native.size(), 0);
      std::memcpy(identityNative.data(), &one, sizeof(one));
      identityNative[2] = 1;
      const auto identityPacked = gguf_reference::repack(gguf_reference::Q80, identityNative, width, width, nullptr);
      const ops::Projection identity(width, width, ops::BlockWeights{{ops::QuantizedSegment::planes(
          GGUF_FMT_Q80, width, width, upload(identityPacked.w0), {}, upload(identityPacked.meta))}});
      auto downSequence = sequences[0];
      downSequence.rowBegin = 0;
      downSequence.rows = liveRows;
      downSequence.request.adapter = &downView;
      fill();
      metal::CommandGraph downGraph;
      target.dense(downGraph, buffers, std::span(&downSequence, 1), liveRows, {}, norm,
                   {&identity, &identity, &downBase}, residual, outputRows);
      // The down-only path must retain the gate/up plan's dispatches.
      metal::CommandGraph gateUpGraph;
      const auto &denseLinear = plans.linear();
      denseLinear.add(gateUpGraph, {.input = normalized, .output = intermediate,
                                   .gateScratch = gate, .scratch = linearScratch},
                      identity, denseLinear.plan(identity, liveRows, ops::LinearEpilogue::GateUp,
                                                &identity, liveRows), &identity);
      for (const auto &expectedDispatch : gateUpGraph.dispatches()) {
        const auto count = std::ranges::count_if(downGraph.dispatches(), [&](const auto &dispatch) {
          return dispatch.pipelineName == expectedDispatch.pipelineName;
        });
        test::require(count == 1, "down-only dense prefill changed or repeated a gate/up dispatch");
      }
      static_cast<void>(backend.submitCommandAsync(downGraph.dispatches()).wait());
      const float downActual = test::bf16ToFloat(static_cast<const uint16_t *>(outputRows.contents())[0]);
      const float downExpected = rounded(1.0F + rounded(1.0F / (1.0F + std::exp(-1.0F))));
      test::require(std::abs(downActual - downExpected) <= 0.016F,
                    "down DoRA scaled the residual or missed its projection update");
      auto doraLayout = test::sharedBuffer(backend, 2 * sizeof(SplashLaneRows));
      auto *doraRows = static_cast<SplashLaneRows *>(doraLayout.contents());
      doraRows[0] = {0, 1}; doraRows[1] = {1, 2};
      std::array<model::QwenTargetPrefillSequence, 2> doraOwners{};
      doraOwners[1].request.adapter = &downView;
      model::QwenTargetDecodeBuffers doraDecode;
      doraDecode.step = {2, 3, 2};
      auto doraBuffers = buffers;
      doraBuffers.laneRows = doraLayout;
      fill();
      metal::CommandGraph doraGraph;
      target.decodeDense(doraGraph, doraBuffers, doraOwners, doraDecode, norm,
                         {&identity, &identity, &downBase}, residual, outputRows);
      static_cast<void>(backend.submitCommandAsync(doraGraph.dispatches()).wait());
      const auto *doraValues = static_cast<const uint16_t *>(outputRows.contents());
      for (uint32_t row = 0; row < 3; ++row)
        test::require(std::abs(test::bf16ToFloat(doraValues[row * width]) - downExpected) <= 0.016F,
                      "dense decode DoRA changed the residual or selected the wrong owner");
      std::cout << "Production dense prefill mixed adapter ownership PASS\n";
    }

    std::array<std::shared_ptr<const model::PeftAdapter>, 2> arrowSources;
    const test::TemporaryDirectory arrowDirectory0("splash-arrow-task-0");
    const test::TemporaryDirectory arrowDirectory1("splash-arrow-task-1");
    for (uint32_t task = 0; task < arrowSources.size(); ++task) {
      const auto &directory = task ? arrowDirectory1.path() : arrowDirectory0.path();
      test::writeFile(directory / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory / "adapter_config.json",
                      R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1})");
      const std::string header =
          "{\"" + prefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,4],\"data_offsets\":[0,16]}," +
          "\"" + prefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[3,1],\"data_offsets\":[16,28]}}";
      const std::array<float, 7> values = task ?
          std::array<float, 7>{0, 1, 0, 0, 2, -1, 1} :
          std::array<float, 7>{1, 0, 0, 0, 1, 2, 3};
      std::vector<uint8_t> file(sizeof(uint64_t) + header.size() + sizeof(values));
      const uint64_t headerLength = header.size();
      std::memcpy(file.data(), &headerLength, sizeof(headerLength));
      std::memcpy(file.data() + sizeof(headerLength), header.data(), header.size());
      std::memcpy(file.data() + sizeof(headerLength) + header.size(), values.data(), sizeof(values));
      test::writeFile(directory / "adapter_model.safetensors", file);
      arrowSources[task] = std::make_shared<model::PeftAdapter>(directory, small, fingerprint);
    }
    model::AdapterExecutionView arrowView(backend,
        {arrowSources.begin(), arrowSources.end()}, {}, 1, 1.0F, {}, "test-arrow", {});
    const auto *arrowGate = arrowView.find({0, model::PeftProjection::DenseGate, 0});
    test::require(arrowGate && arrowGate->arrow && arrowView.versionId() == "test-arrow",
                  "Arrow package did not prepare routed task factors");
    const std::array<float, 8> arrowInputs{4, 1, 0, 0, 1, 4, 0, 0};
    const auto arrowRows = test::sharedBuffer(backend, arrowInputs.size() * sizeof(uint16_t));
    const auto arrowResult = test::sharedBuffer(backend, 2 * 3 * sizeof(uint16_t));
    for (uint32_t i = 0; i < arrowInputs.size(); ++i)
      static_cast<uint16_t *>(arrowRows.contents())[i] = test::floatToBf16(arrowInputs[i]);
    std::fill_n(static_cast<uint16_t *>(arrowResult.contents()), 6, test::floatToBf16(10));
    metal::CommandGraph arrowPackageGraph;
    ops::addLoRA(arrowPackageGraph, arrowRows, *arrowGate, arrowResult,
                 arrowView.scratch(), 2, 4, 3);
    static_cast<void>(backend.submitCommandAsync(arrowPackageGraph.dispatches()).wait());
    const std::array<float, 6> arrowPackageExpected{14, 18, 22, 18, 6, 14};
    for (uint32_t i = 0; i < arrowPackageExpected.size(); ++i)
      test::require(static_cast<uint16_t *>(arrowResult.contents())[i] ==
                    test::floatToBf16(arrowPackageExpected[i]), "Arrow package routing differs from reference");
    std::cout << "Arrow two-PEFT-package execution PASS\n";

    const std::array<float, 6> embeddingBase{1, 2, 3, 4, 5, 6};
    const std::array<float, 4> embeddingA{1, 2, -1, 1};
    const std::array<float, 6> embeddingB{1, 0, 1, 0, 1, -1};
    const std::array<float, 2> embeddingMagnitude{6, 7};
    const std::array<uint32_t, 3> embeddingTokens{1, 0, 1};
    const auto tokenBuffer = test::sharedBuffer(backend, sizeof(embeddingTokens));
    const auto embeddingOutput = test::sharedBuffer(backend, embeddingTokens.size() * 3 * sizeof(uint16_t));
    ops::LoRAMatrices embeddingPair;
    embeddingPair.a = test::sharedBuffer(backend, sizeof(embeddingA));
    embeddingPair.b = test::sharedBuffer(backend, sizeof(embeddingB));
    embeddingPair.doraFactor = test::sharedBuffer(backend, sizeof(embeddingMagnitude));
    embeddingPair.input = 2;
    embeddingPair.output = 3;
    embeddingPair.rank = 2;
    embeddingPair.scale = 0.5F;
    embeddingPair.embeddingDoraPerToken = true;
    std::memcpy(tokenBuffer.contents(), embeddingTokens.data(), sizeof(embeddingTokens));
    std::memcpy(embeddingPair.a.contents(), embeddingA.data(), sizeof(embeddingA));
    std::memcpy(embeddingPair.b.contents(), embeddingB.data(), sizeof(embeddingB));
    std::memcpy(embeddingPair.doraFactor.contents(), embeddingMagnitude.data(), sizeof(embeddingMagnitude));
    auto *embeddingValues = static_cast<uint16_t *>(embeddingOutput.contents());
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row)
      for (uint32_t col = 0; col < 3; ++col)
        embeddingValues[row * 3 + col] = test::floatToBf16(embeddingBase[embeddingTokens[row] * 3 + col]);
    metal::CommandGraph embeddingGraph;
    ops::Embedding::addLoRA(embeddingGraph, tokenBuffer, embeddingPair, embeddingOutput, 0, 3);
    test::require(embeddingGraph.dispatches().size() == 1,
                  "MLX DoRA embedding should update each token in one dispatch");
    static_cast<void>(backend.submitCommandAsync(embeddingGraph.dispatches()).wait());
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row) {
      const uint32_t token = embeddingTokens[row];
      std::array<float, 3> adapted{};
      float squared = 0;
      for (uint32_t col = 0; col < 3; ++col) {
        float delta = 0;
        for (uint32_t r = 0; r < 2; ++r)
          delta += embeddingA[token * 2 + r] * embeddingB[r * 3 + col];
        adapted[col] = embeddingBase[token * 3 + col] + 0.5F * delta;
        squared += adapted[col] * adapted[col];
      }
      const float factor = embeddingMagnitude[token] / std::sqrt(squared);
      for (uint32_t col = 0; col < 3; ++col) {
        const float expected = test::bf16ToFloat(test::floatToBf16(adapted[col] * factor));
        test::require(test::bf16ToFloat(embeddingValues[row * 3 + col]) == expected,
                      "MLX DoRA embedding differs from its per-token row norm");
      }
    }
    std::cout << "MLX DoRA embedding per-token row norm PASS\n";

    const std::array<float, 3> peftEmbeddingMagnitude{8, 9, 10};
    const auto embeddingTable = test::sharedBuffer(backend, embeddingBase.size() * sizeof(uint16_t));
    const auto columnFactor = test::sharedBuffer(backend, sizeof(peftEmbeddingMagnitude));
    for (uint32_t i = 0; i < embeddingBase.size(); ++i)
      static_cast<uint16_t *>(embeddingTable.contents())[i] = test::floatToBf16(embeddingBase[i]);
    std::memcpy(columnFactor.contents(), peftEmbeddingMagnitude.data(), sizeof(peftEmbeddingMagnitude));
    const LoRADoraEmbeddingNormParams columnParams{2, 3, 2, 0, 0, 0.5F, GGUF_FMT_BF16};
    metal::CommandGraph columnGraph;
    columnGraph.add("lora_dora_embedding_column_norm",
                    {embeddingTable, embeddingPair.a, embeddingPair.b, columnFactor},
                    columnParams, {3, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(columnGraph.dispatches()).wait());
    std::array<float, 3> expectedColumn{};
    for (uint32_t col = 0; col < 3; ++col) {
      float squared = 0;
      for (uint32_t token = 0; token < 2; ++token) {
        float delta = 0;
        for (uint32_t r = 0; r < 2; ++r)
          delta += embeddingA[token * 2 + r] * embeddingB[r * 3 + col];
        const float value = embeddingBase[token * 3 + col] + 0.5F * delta;
        squared += value * value;
      }
      expectedColumn[col] = peftEmbeddingMagnitude[col] / std::sqrt(squared);
      test::require(std::abs(static_cast<float *>(columnFactor.contents())[col] - expectedColumn[col]) < 1e-5F,
                    "PEFT DoRA embedding vocabulary-axis norm differs");
    }
    embeddingPair.doraFactor = columnFactor;
    embeddingPair.embeddingDoraPerToken = false;
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row)
      for (uint32_t col = 0; col < 3; ++col)
        embeddingValues[row * 3 + col] = test::floatToBf16(embeddingBase[embeddingTokens[row] * 3 + col]);
    metal::CommandGraph peftEmbeddingGraph;
    ops::Embedding::addLoRA(peftEmbeddingGraph, tokenBuffer, embeddingPair, embeddingOutput, 0, 3);
    static_cast<void>(backend.submitCommandAsync(peftEmbeddingGraph.dispatches()).wait());
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row) {
      const uint32_t token = embeddingTokens[row];
      for (uint32_t col = 0; col < 3; ++col) {
        float delta = 0;
        for (uint32_t r = 0; r < 2; ++r)
          delta += embeddingA[token * 2 + r] * embeddingB[r * 3 + col];
        const float value = (embeddingBase[token * 3 + col] + 0.5F * delta) * expectedColumn[col];
        test::require(test::bf16ToFloat(embeddingValues[row * 3 + col]) ==
                          test::bf16ToFloat(test::floatToBf16(value)),
                      "PEFT DoRA embedding forward projection differs");
      }
    }
    std::cout << "PEFT DoRA embedding vocabulary-axis norm and forward projection PASS\n";

    const test::TemporaryDirectory peftEmbeddingDirectory("splash-peft-dora-embedding");
    test::writeFile(peftEmbeddingDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(peftEmbeddingDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["embed_tokens"],"r":2,"lora_alpha":1,"use_dora":true})");
    const std::string embedPrefix = "base_model.model.model.language_model.embed_tokens.";
    const std::string embedHeader =
        "{\"" + embedPrefix + "lora_embedding_A\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}," +
        "\"" + embedPrefix + "lora_embedding_B\":{\"dtype\":\"F32\",\"shape\":[3,2],\"data_offsets\":[16,40]}," +
        "\"" + embedPrefix + "lora_magnitude_vector\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[40,52]}}";
    const std::array<float, 13> embedSaved{1, -1, 2, 1, 1, 0, 0, 1, 1, -1, 8, 9, 10};
    std::vector<uint8_t> embedFile(sizeof(uint64_t) + embedHeader.size() + sizeof(embedSaved));
    const uint64_t embedHeaderBytes = embedHeader.size();
    std::memcpy(embedFile.data(), &embedHeaderBytes, sizeof(embedHeaderBytes));
    std::memcpy(embedFile.data() + sizeof(embedHeaderBytes), embedHeader.data(), embedHeader.size());
    std::memcpy(embedFile.data() + sizeof(embedHeaderBytes) + embedHeader.size(),
                embedSaved.data(), sizeof(embedSaved));
    test::writeFile(peftEmbeddingDirectory.path() / "adapter_model.safetensors", embedFile);
    model::QwenTargetDimensions embedSmall;
    embedSmall.layers = 1;
    embedSmall.hiddenSize = 3;
    embedSmall.vocabularySize = 2;
    model::Qwen3_8Weights embeddedWeights;
    embeddedWeights.tokenEmbedding = ops::EmbeddingWeights(2, 3,
        ops::StoredRows(embeddingTable, GGUF_FMT_BF16));
    model::LoadedModel embeddedBase;
    embeddedBase.target = std::move(embeddedWeights);
    auto peftEmbedding = std::make_shared<model::PeftAdapter>(
        peftEmbeddingDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView preparedEmbedding(backend, peftEmbedding, &embeddedBase);
    const auto *preparedEmbeddingPair = preparedEmbedding.find({1, model::PeftProjection::TokenEmbedding, 0});
    test::require(preparedEmbeddingPair && preparedEmbeddingPair->doraFactor &&
                  !preparedEmbeddingPair->embeddingDoraPerToken,
                  "PEFT embedding package did not prepare a column factor");
    for (uint32_t col = 0; col < 3; ++col)
      test::require(std::abs(static_cast<float *>(preparedEmbeddingPair->doraFactor.contents())[col] -
                             expectedColumn[col]) < 1e-5F,
                    "PEFT embedding package prepared a wrong column factor");
    std::cout << "PEFT DoRA embedding package preparation PASS\n";

    const test::TemporaryDirectory wideVocabularyDirectory("splash-peft-embedding-workspace");
    test::writeFile(wideVocabularyDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(wideVocabularyDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["embed_tokens"],"r":1,"lora_alpha":1})");
    const std::string wideVocabularyHeader =
        "{\"" + embedPrefix + "lora_embedding_A\":{\"dtype\":\"F32\",\"shape\":[1,64],\"data_offsets\":[0,256]}," +
        "\"" + embedPrefix + "lora_embedding_B\":{\"dtype\":\"F32\",\"shape\":[3,1],\"data_offsets\":[256,268]}}";
    std::vector<uint8_t> wideVocabularyFile(sizeof(uint64_t) + wideVocabularyHeader.size() + 268, 0);
    const uint64_t wideVocabularyHeaderBytes = wideVocabularyHeader.size();
    std::memcpy(wideVocabularyFile.data(), &wideVocabularyHeaderBytes, sizeof(uint64_t));
    std::memcpy(wideVocabularyFile.data() + sizeof(uint64_t), wideVocabularyHeader.data(), wideVocabularyHeader.size());
    test::writeFile(wideVocabularyDirectory.path() / "adapter_model.safetensors", wideVocabularyFile);
    auto wideVocabularyTarget = embedSmall;
    wideVocabularyTarget.vocabularySize = 64;
    model::PeftAdapter wideVocabulary(wideVocabularyDirectory.path(), wideVocabularyTarget, fingerprint);
    const uint64_t embeddingWorkspace = uint64_t{2} * (SPLASH_TARGET_VERIFY_ROWS + 128u) *
        wideVocabularyTarget.hiddenSize * sizeof(uint16_t) + uint64_t{SPLASH_TARGET_VERIFY_ROWS} * sizeof(uint32_t);
    test::require(wideVocabulary.decodeWorkspaceBytes() == embeddingWorkspace,
                  "embedding decode workspace scales with vocabulary instead of hidden width");

    const test::TemporaryDirectory wrappedVocabDirectory("splash-peft-wrapped-expanded-vocab");
    test::writeFile(wrappedVocabDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(wrappedVocabDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["embed_tokens","lm_head"],"r":1,"lora_alpha":1})");
    test::writeFile(wrappedVocabDirectory.path() / "tokenizer_config.json", "{}");
    const std::string wrappedHeader =
        R"({"base_model.model.model.language_model.embed_tokens.base_layer.weight":{"dtype":"F32","shape":[3,3],"data_offsets":[0,36]},"base_model.model.model.language_model.lm_head.base_layer.weight":{"dtype":"F32","shape":[3,3],"data_offsets":[36,72]},"base_model.model.model.language_model.embed_tokens.lora_embedding_A":{"dtype":"F32","shape":[1,3],"data_offsets":[72,84]},"base_model.model.model.language_model.embed_tokens.lora_embedding_B":{"dtype":"F32","shape":[3,1],"data_offsets":[84,96]},"base_model.model.model.language_model.lm_head.lora_A.weight":{"dtype":"F32","shape":[1,3],"data_offsets":[96,108]},"base_model.model.model.language_model.lm_head.lora_B.weight":{"dtype":"F32","shape":[3,1],"data_offsets":[108,120]}})";
    const std::array<float, 30> wrappedValues{
        1,0,0, 0,1,0, 0,0,2,  1,0,0, 0,1,0, 0,0,2,
        0,0,1,  0,0,1,  0,0,1,  0,0,1};
    std::vector<uint8_t> wrappedFile(sizeof(uint64_t) + wrappedHeader.size() + sizeof(wrappedValues));
    const uint64_t wrappedHeaderBytes = wrappedHeader.size();
    std::memcpy(wrappedFile.data(), &wrappedHeaderBytes, sizeof(wrappedHeaderBytes));
    std::memcpy(wrappedFile.data() + sizeof(wrappedHeaderBytes), wrappedHeader.data(), wrappedHeader.size());
    std::memcpy(wrappedFile.data() + sizeof(wrappedHeaderBytes) + wrappedHeader.size(),
                wrappedValues.data(), sizeof(wrappedValues));
    test::writeFile(wrappedVocabDirectory.path() / "adapter_model.safetensors", wrappedFile);
    const test::TemporaryDirectory missingTokenizerDirectory("splash-peft-wrapped-no-tokenizer");
    test::writeFile(missingTokenizerDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(missingTokenizerDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["embed_tokens","lm_head"],"r":1,"lora_alpha":1})");
    test::writeFile(missingTokenizerDirectory.path() / "config.json", "{}");
    test::writeFile(missingTokenizerDirectory.path() / "adapter_model.safetensors", wrappedFile);
    bool rejectedMissingTokenizer = false;
    try { static_cast<void>(model::PeftAdapter(missingTokenizerDirectory.path(), embedSmall, fingerprint)); }
    catch (const std::exception &error) {
      rejectedMissingTokenizer = std::string(error.what()).find("needs a tokenizer") != std::string::npos;
    }
    test::require(rejectedMissingTokenizer, "config.json alone was accepted as an expanded tokenizer");
    const test::TemporaryDirectory incompleteVocabDirectory("splash-peft-wrapped-incomplete-vocab");
    test::writeFile(incompleteVocabDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(incompleteVocabDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","r":1,"lora_alpha":1})");
    test::writeFile(incompleteVocabDirectory.path() / "tokenizer_config.json", "{}");
    const std::string incompleteHeader =
        R"({"base_model.model.model.language_model.embed_tokens.weight":{"dtype":"F32","shape":[3,3],"data_offsets":[0,36]}})";
    std::vector<uint8_t> incompleteFile(sizeof(uint64_t) + incompleteHeader.size() + 36);
    const uint64_t incompleteHeaderBytes = incompleteHeader.size();
    std::memcpy(incompleteFile.data(), &incompleteHeaderBytes, sizeof(incompleteHeaderBytes));
    std::memcpy(incompleteFile.data() + sizeof(incompleteHeaderBytes), incompleteHeader.data(), incompleteHeader.size());
    std::memcpy(incompleteFile.data() + sizeof(incompleteHeaderBytes) + incompleteHeader.size(), wrappedValues.data(), 36);
    test::writeFile(incompleteVocabDirectory.path() / "adapter_model.safetensors", incompleteFile);
    bool rejectedIncompleteVocab = false;
    try { static_cast<void>(model::PeftAdapter(incompleteVocabDirectory.path(), embedSmall, fingerprint)); }
    catch (const std::exception &error) {
      rejectedIncompleteVocab = std::string(error.what()).find("saved embedding and output row") != std::string::npos;
    }
    test::require(rejectedIncompleteVocab, "expanded vocabulary without output rows was accepted");
    auto wrappedSource = std::make_shared<model::PeftAdapter>(wrappedVocabDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView wrappedView(backend, wrappedSource);
    const auto *wrappedEmbed = wrappedView.find({1, model::PeftProjection::TokenEmbedding, 0});
    const auto *wrappedHead = wrappedView.find({1, model::PeftProjection::OutputHead, 0});
    test::require(wrappedView.vocabularySize() == 3 && wrappedView.embeddingOverride() &&
                  wrappedView.headOverride() && wrappedEmbed && wrappedHead,
                  "wrapped expanded vocabulary LoRA was not prepared");
    const auto wrappedToken = test::sharedBuffer(backend, sizeof(uint32_t));
    const auto wrappedHidden = test::sharedBuffer(backend, 3 * sizeof(uint16_t));
    const auto wrappedLogits = test::sharedBuffer(backend, 3 * sizeof(float));
    *static_cast<uint32_t *>(wrappedToken.contents()) = 2;
    metal::CommandGraph wrappedGraph;
    ops::Embedding::addFull(wrappedGraph, wrappedToken, wrappedView.embeddingOverride()->weight,
                            wrappedHidden, 1, 3, 3, wrappedView.embeddingOverride()->dtype);
    ops::Embedding::addLoRA(wrappedGraph, wrappedToken, *wrappedEmbed, wrappedHidden, 0, 1);
    ops::addFullHead(wrappedGraph, wrappedHidden, wrappedView.headOverride()->weight,
                     wrappedLogits, 1, 3, 3, wrappedView.headOverride()->dtype);
    ops::addLoRAFloatOutput(wrappedGraph, wrappedHidden, *wrappedHead, wrappedLogits,
                            wrappedView.scratch(), 0, 1, 3, 3);
    static_cast<void>(backend.submitCommandAsync(wrappedGraph.dispatches()).wait());
    test::require(test::bf16ToFloat(static_cast<uint16_t *>(wrappedHidden.contents())[2]) == 3 &&
                  static_cast<float *>(wrappedLogits.contents())[2] == 9,
                  "wrapped expanded vocabulary GPU output differs");

    const test::TemporaryDirectory orderedPatternDirectory("splash-peft-ordered-pattern");
    test::writeFile(orderedPatternDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(orderedPatternDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","r":1,"lora_alpha":1,"use_dora":true,"rank_pattern":{"embed.*":2,"embed_tokens":1},"alpha_pattern":{"embed.*":4,"embed_tokens":99}})");
    test::writeFile(orderedPatternDirectory.path() / "adapter_model.safetensors", embedFile);
    auto orderedPatternSource = std::make_shared<model::PeftAdapter>(
        orderedPatternDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView orderedPatternView(backend, orderedPatternSource, &embeddedBase);
    const auto *orderedPair = orderedPatternView.find({1, model::PeftProjection::TokenEmbedding, 0});
    test::require(orderedPair && orderedPair->rank == 2 && orderedPair->scale == 2.0F,
                  "PEFT ordered regex rank and alpha selection differs");

    test::writeFile(orderedPatternDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","r":1,"lora_alpha":1,"use_dora":true,"rank_pattern":{"embed_tokens":1},"rank_pattern":{"embed.*":1,"embed_tokens":1,"embed.*":2},"alpha_pattern":{"embed.*":1,"embed_tokens":99,"embed.*":4}})");
    auto duplicatePatternSource = std::make_shared<model::PeftAdapter>(
        orderedPatternDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView duplicatePatternView(backend, duplicatePatternSource, &embeddedBase);
    const auto *duplicatePair = duplicatePatternView.find({1, model::PeftProjection::TokenEmbedding, 0});
    test::require(duplicatePair && duplicatePair->rank == 2 && duplicatePair->scale == 2.0F,
                  "duplicate PEFT pattern objects or members lost Python ordering or last value");
    test::writeFile(orderedPatternDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","r":1,"lora_alpha":1,"use_dora":true,"rank_pattern":{"^model\\.language_model\\.embed_tokens$":2},"alpha_pattern":{"^model\\.language_model\\.embed_tokens$":4}})");
    auto anchoredPatternSource = std::make_shared<model::PeftAdapter>(
        orderedPatternDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView anchoredPatternView(backend, anchoredPatternSource, &embeddedBase);
    const auto *anchoredPair = anchoredPatternView.find({1, model::PeftProjection::TokenEmbedding, 0});
    test::require(anchoredPair && anchoredPair->rank == 2 && anchoredPair->scale == 2.0F,
                  "PEFT anchored regex did not match the saved module name");

    const test::TemporaryDirectory mlxEmbeddingDirectory("splash-mlx-dora-embedding");
    test::writeFile(mlxEmbeddingDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(mlxEmbeddingDirectory.path() / "adapter_config.json",
                    R"({"fine_tune_type":"dora","num_layers":0,"lora_parameters":{"rank":2,"scale":0.5,"keys":["embed_tokens"]}})");
    const std::string mlxEmbedPrefix = "model.embed_tokens.";
    const std::string mlxEmbedHeader =
        "{\"" + mlxEmbedPrefix + "lora_a\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}," +
        "\"" + mlxEmbedPrefix + "lora_b\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[16,40]}," +
        "\"" + mlxEmbedPrefix + "m\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[40,48]}}";
    const std::array<float, 12> mlxEmbedSaved{1, 2, -1, 1, 1, 0, 1, 0, 1, -1, 6, 7};
    std::vector<uint8_t> mlxEmbedFile(sizeof(uint64_t) + mlxEmbedHeader.size() + sizeof(mlxEmbedSaved));
    const uint64_t mlxEmbedHeaderBytes = mlxEmbedHeader.size();
    std::memcpy(mlxEmbedFile.data(), &mlxEmbedHeaderBytes, sizeof(mlxEmbedHeaderBytes));
    std::memcpy(mlxEmbedFile.data() + sizeof(mlxEmbedHeaderBytes), mlxEmbedHeader.data(), mlxEmbedHeader.size());
    std::memcpy(mlxEmbedFile.data() + sizeof(mlxEmbedHeaderBytes) + mlxEmbedHeader.size(),
                mlxEmbedSaved.data(), sizeof(mlxEmbedSaved));
    test::writeFile(mlxEmbeddingDirectory.path() / "adapters.safetensors", mlxEmbedFile);
    auto mlxEmbedding = std::make_shared<model::PeftAdapter>(
        mlxEmbeddingDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView preparedMlxEmbedding(backend, mlxEmbedding);
    const auto *preparedMlxPair = preparedMlxEmbedding.find({1, model::PeftProjection::TokenEmbedding, 0});
    test::require(preparedMlxPair && preparedMlxPair->embeddingDoraPerToken &&
                  preparedMlxPair->doraFactor &&
                  static_cast<float *>(preparedMlxPair->doraFactor.contents())[1] == 7,
                  "MLX embedding package did not retain per-token magnitude");
    std::cout << "MLX DoRA embedding package import PASS\n";
    {
      const test::TemporaryDirectory directory("splash-mlx-dora-large-vocabulary");
      test::writeFile(directory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory.path() / "adapter_config.json",
                      R"({"fine_tune_type":"dora","num_layers":0,"lora_parameters":{"rank":1,"scale":1,"keys":["embed_tokens"]}})");
      const std::string header =
          R"({"model.embed_tokens.lora_a":{"dtype":"F32","shape":[128,1],"data_offsets":[0,512]},"model.embed_tokens.lora_b":{"dtype":"F32","shape":[1,3],"data_offsets":[512,524]},"model.embed_tokens.m":{"dtype":"F32","shape":[128],"data_offsets":[524,1036]}})";
      std::vector<uint8_t> file(sizeof(uint64_t) + header.size() + 1036, 0);
      const uint64_t headerSize = header.size();
      std::memcpy(file.data(), &headerSize, sizeof(headerSize));
      std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
      for (uint32_t i = 0; i < 128; ++i) {
        const float magnitude = float(i + 1);
        std::memcpy(file.data() + sizeof(headerSize) + header.size() + 524 + i * sizeof(float),
                    &magnitude, sizeof(magnitude));
      }
      test::writeFile(directory.path() / "adapters.safetensors", file);
      auto dimensions = embedSmall;
      dimensions.vocabularySize = 128;
      auto source = std::make_shared<model::PeftAdapter>(directory.path(), dimensions, fingerprint);
      model::AdapterExecutionView view(backend, source);
      const auto *pair = view.find({1, model::PeftProjection::TokenEmbedding, 0});
      test::require(pair && pair->embeddingDoraPerToken && pair->doraFactor.sizeBytes() == 128 * sizeof(float) &&
                    static_cast<const float *>(pair->doraFactor.contents())[127] == 128,
                    "MLX embedding DoRA did not allocate the full vocabulary magnitude");
    }


    const std::array<float, 6> qaloraA{1, 0, 2, -1, 1, 0};
    const std::array<float, 6> qaloraB{1, 0, 0, 1, 1, -1};
    const std::array<float, 12> qaloraInput{1, 2, 3, 4, 5, 6,
                                             -1, 0, 1, 2, -2, 4};
    const auto qaloraRows = test::sharedBuffer(backend, qaloraInput.size() * sizeof(uint16_t));
    const auto qaloraOutput = test::sharedBuffer(backend, 2 * 3 * sizeof(uint16_t));
    const auto qaloraScratch = test::sharedBuffer(backend, 2 * 2 * sizeof(float));
    ops::LoRAMatrices qaloraPair;
    qaloraPair.a = test::sharedBuffer(backend, sizeof(qaloraA));
    qaloraPair.b = test::sharedBuffer(backend, sizeof(qaloraB));
    qaloraPair.input = 6;
    qaloraPair.output = 3;
    qaloraPair.rank = 2;
    qaloraPair.scale = 0.5F;
    qaloraPair.qaloraGroupSize = 2;
    std::memcpy(qaloraPair.a.contents(), qaloraA.data(), sizeof(qaloraA));
    std::memcpy(qaloraPair.b.contents(), qaloraB.data(), sizeof(qaloraB));
    for (uint32_t i = 0; i < qaloraInput.size(); ++i)
      static_cast<uint16_t *>(qaloraRows.contents())[i] = test::floatToBf16(qaloraInput[i]);
    for (uint32_t i = 0; i < 6; ++i)
      static_cast<uint16_t *>(qaloraOutput.contents())[i] = test::floatToBf16(10);
    metal::CommandGraph qaloraGraph;
    ops::addLoRA(qaloraGraph, qaloraRows, qaloraPair, qaloraOutput, qaloraScratch,
                 2, 6, 3);
    static_cast<void>(backend.submitCommandAsync(qaloraGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 2; ++row) {
      std::array<float, 3> pooled{};
      for (uint32_t feature = 0; feature < 3; ++feature)
        pooled[feature] = (qaloraInput[row * 6 + feature * 2] +
                           qaloraInput[row * 6 + feature * 2 + 1]) * 1.5F;
      std::array<float, 2> low{};
      for (uint32_t r = 0; r < 2; ++r)
        for (uint32_t feature = 0; feature < 3; ++feature)
          low[r] += pooled[feature] * qaloraA[r * 3 + feature];
      for (uint32_t col = 0; col < 3; ++col) {
        float delta = 0;
        for (uint32_t r = 0; r < 2; ++r) delta += qaloraB[col * 2 + r] * low[r];
        const float expected = test::bf16ToFloat(test::floatToBf16(10 + 0.5F * delta));
        test::require(test::bf16ToFloat(static_cast<uint16_t *>(qaloraOutput.contents())[row * 3 + col]) == expected,
                      "QALoRA pooled dense projection differs from PEFT's formula");
      }
    }
    std::cout << "QALoRA pooled dense projection PASS\n";

    const test::TemporaryDirectory qaloraDirectory("splash-qalora-adapter");
    test::writeFile(qaloraDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(qaloraDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"use_qalora":true,"qalora_group_size":2})");
    const std::string qaloraPrefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
    const std::string qaloraHeader =
        "{\"" + qaloraPrefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,2],\"data_offsets\":[0,8]}," +
        "\"" + qaloraPrefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[3,1],\"data_offsets\":[8,20]}}";
    const std::array<float, 5> qaloraSaved{1, 2, 1, 2, -1};
    std::vector<uint8_t> qaloraFile(sizeof(uint64_t) + qaloraHeader.size() + sizeof(qaloraSaved));
    const uint64_t qaloraHeaderBytes = qaloraHeader.size();
    std::memcpy(qaloraFile.data(), &qaloraHeaderBytes, sizeof(qaloraHeaderBytes));
    std::memcpy(qaloraFile.data() + sizeof(qaloraHeaderBytes), qaloraHeader.data(), qaloraHeader.size());
    std::memcpy(qaloraFile.data() + sizeof(qaloraHeaderBytes) + qaloraHeader.size(),
                qaloraSaved.data(), sizeof(qaloraSaved));
    test::writeFile(qaloraDirectory.path() / "adapter_model.safetensors", qaloraFile);
    auto qaloraSource = std::make_shared<model::PeftAdapter>(
        qaloraDirectory.path(), small, fingerprint);
    model::AdapterExecutionView qaloraPrepared(backend, qaloraSource);
    const auto *qaloraSavedPair = qaloraPrepared.find({0, model::PeftProjection::DenseGate, 0});
    test::require(qaloraSavedPair && qaloraSavedPair->qaloraGroupSize == 2,
                  "QALoRA package lost its saved pooling rule");
    const std::array<float, 4> qaloraSavedInput{1, 2, 3, 4};
    const auto qaloraSavedRows = test::sharedBuffer(backend, sizeof(uint16_t) * 4);
    const auto qaloraSavedOutput = test::sharedBuffer(backend, sizeof(uint16_t) * 3);
    for (uint32_t i = 0; i < 4; ++i)
      static_cast<uint16_t *>(qaloraSavedRows.contents())[i] = test::floatToBf16(qaloraSavedInput[i]);
    std::fill_n(static_cast<uint16_t *>(qaloraSavedOutput.contents()), 3, test::floatToBf16(10));
    metal::CommandGraph qaloraSavedGraph;
    ops::addLoRA(qaloraSavedGraph, qaloraSavedRows, *qaloraSavedPair,
                 qaloraSavedOutput, qaloraPrepared.scratch(), 1, 4, 3);
    static_cast<void>(backend.submitCommandAsync(qaloraSavedGraph.dispatches()).wait());
    const std::array<float, 3> qaloraExpected{27, 44, -7};
    for (uint32_t i = 0; i < qaloraExpected.size(); ++i)
      test::require(static_cast<uint16_t *>(qaloraSavedOutput.contents())[i] ==
                    test::floatToBf16(qaloraExpected[i]),
                    "saved QALoRA factors did not apply the pooled update to the bound base");
    std::cout << "QALoRA PEFT package and bound-base pooled update PASS\n";

    const std::string ordinaryQaloraHeader =
        "{\"" + qaloraPrefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,4],\"data_offsets\":[0,16]}," +
        "\"" + qaloraPrefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[3,1],\"data_offsets\":[16,28]}}";
    const std::array<float, 7> ordinaryQaloraSaved{1, 2, 3, 4, 1, 2, -1};
    std::vector<uint8_t> ordinaryQaloraFile(sizeof(uint64_t) + ordinaryQaloraHeader.size() +
                                             sizeof(ordinaryQaloraSaved));
    const uint64_t ordinaryQaloraHeaderBytes = ordinaryQaloraHeader.size();
    std::memcpy(ordinaryQaloraFile.data(), &ordinaryQaloraHeaderBytes, sizeof(uint64_t));
    std::memcpy(ordinaryQaloraFile.data() + sizeof(uint64_t), ordinaryQaloraHeader.data(),
                ordinaryQaloraHeader.size());
    std::memcpy(ordinaryQaloraFile.data() + sizeof(uint64_t) + ordinaryQaloraHeader.size(),
                ordinaryQaloraSaved.data(), sizeof(ordinaryQaloraSaved));
    test::writeFile(qaloraDirectory.path() / "adapter_model.safetensors", ordinaryQaloraFile);
    bool rejectedOrdinaryQalora = false;
    try {
      model::PeftAdapter ordinaryQalora(qaloraDirectory.path(), small, fingerprint);
    } catch (const std::exception &error) {
      rejectedOrdinaryQalora = std::string_view(error.what()).find("pooled A factor") != std::string_view::npos;
    }
    test::require(rejectedOrdinaryQalora, "QALoRA must not admit ordinary unpooled LoRA factors");

    const test::TemporaryDirectory biasOnlyDirectory("splash-standalone-bias-adapter");
    test::writeFile(biasOnlyDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(biasOnlyDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"bias":"all"})");
    const std::string biasOnlyHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.up_proj.bias":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}})";
    const std::array<float, 3> biasOnlySaved{1, -1, 2};
    std::vector<uint8_t> biasOnlyFile(sizeof(uint64_t) + biasOnlyHeader.size() + sizeof(biasOnlySaved));
    const uint64_t biasOnlyHeaderBytes = biasOnlyHeader.size();
    std::memcpy(biasOnlyFile.data(), &biasOnlyHeaderBytes, sizeof(biasOnlyHeaderBytes));
    std::memcpy(biasOnlyFile.data() + sizeof(biasOnlyHeaderBytes), biasOnlyHeader.data(),
                biasOnlyHeader.size());
    std::memcpy(biasOnlyFile.data() + sizeof(biasOnlyHeaderBytes) + biasOnlyHeader.size(),
                biasOnlySaved.data(), sizeof(biasOnlySaved));
    test::writeFile(biasOnlyDirectory.path() / "adapter_model.safetensors", biasOnlyFile);
    auto biasOnlySource = std::make_shared<model::PeftAdapter>(
        biasOnlyDirectory.path(), small, fingerprint);
    model::AdapterExecutionView preparedBiasOnly(backend, biasOnlySource);
    const auto *preparedBias = preparedBiasOnly.find({0, model::PeftProjection::DenseUp, 0});
    test::require(preparedBias && !preparedBias->rank && preparedBias->baseBias &&
                  preparedBiasOnly.residentBytes() <= biasOnlySource->estimatedResidentBytes(),
                  "standalone trained bias was not prepared within admission");
    const auto preparedBiasOutput = test::sharedBuffer(backend, 3 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(preparedBiasOutput.contents()), 3, test::floatToBf16(10));
    metal::CommandGraph preparedBiasGraph;
    ops::addLoRA(preparedBiasGraph, input, *preparedBias, preparedBiasOutput, {}, 1, 4, 3);
    static_cast<void>(backend.submitCommandAsync(preparedBiasGraph.dispatches()).wait());
    for (uint32_t col = 0; col < 3; ++col)
      test::require(test::bf16ToFloat(static_cast<uint16_t *>(preparedBiasOutput.contents())[col]) ==
                        10 + biasOnlySaved[col],
                    "prepared standalone bias did not update the projection");
    std::cout << "PEFT bias=all package preparation and projection PASS\n";

    const test::TemporaryDirectory expertBiasDirectory("splash-expert-bias-adapter");
    test::writeFile(expertBiasDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(expertBiasDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"bias":"all"})");
    const std::string expertBiasHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.experts.0.gate_proj.bias":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
    const std::array<float, 2> expertBiasSaved{1, -2};
    std::vector<uint8_t> expertBiasFile(sizeof(uint64_t) + expertBiasHeader.size() + sizeof(expertBiasSaved));
    const uint64_t expertBiasHeaderBytes = expertBiasHeader.size();
    std::memcpy(expertBiasFile.data(), &expertBiasHeaderBytes, sizeof(expertBiasHeaderBytes));
    std::memcpy(expertBiasFile.data() + sizeof(expertBiasHeaderBytes), expertBiasHeader.data(),
                expertBiasHeader.size());
    std::memcpy(expertBiasFile.data() + sizeof(expertBiasHeaderBytes) + expertBiasHeader.size(),
                expertBiasSaved.data(), sizeof(expertBiasSaved));
    test::writeFile(expertBiasDirectory.path() / "adapter_model.safetensors", expertBiasFile);
    auto smallMoe = small;
    smallMoe.ffnKind = model::QwenFfnKind::SparseMoe;
    smallMoe.experts = 2;
    smallMoe.expertsPerToken = 1;
    smallMoe.expertIntermediateSize = 2;
    auto expertBiasSource = std::make_shared<model::PeftAdapter>(
        expertBiasDirectory.path(), smallMoe, fingerprint);
    model::AdapterExecutionView preparedExpertBias(backend, expertBiasSource);
    const auto *preparedExpert = preparedExpertBias.expertLayer(0);
    test::require(preparedExpert && preparedExpert->maxRank == 0 &&
                  (preparedExpert->projectionMask & 1) && !preparedExpertBias.scratch() &&
                  preparedExpertBias.residentBytes() <= expertBiasSource->estimatedResidentBytes(),
                  "standalone routed-expert bias was not prepared within admission");
    std::cout << "PEFT bias=all expert package preparation PASS\n";

    const test::TemporaryDirectory fullExpertDirectory("splash-full-expert-adapter");
    test::writeFile(fullExpertDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(fullExpertDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["mlp.experts.0.gate_proj"],"r":1,"lora_alpha":1})");
    const std::string fullExpertHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.experts.0.gate_proj.modules_to_save.default.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]}})";
    std::vector<uint16_t> fullExpertValues(2 * 4, 0);
    const __fp16 firstExpertValue = 3, secondExpertValue = 4;
    std::memcpy(&fullExpertValues[0], &firstExpertValue, 2);
    std::memcpy(&fullExpertValues[4], &secondExpertValue, 2);
    std::vector<uint8_t> fullExpertFile(sizeof(uint64_t) + fullExpertHeader.size() + 16);
    const uint64_t fullExpertHeaderBytes = fullExpertHeader.size();
    std::memcpy(fullExpertFile.data(), &fullExpertHeaderBytes, sizeof(fullExpertHeaderBytes));
    std::memcpy(fullExpertFile.data() + sizeof(fullExpertHeaderBytes), fullExpertHeader.data(),
                fullExpertHeader.size());
    std::memcpy(fullExpertFile.data() + sizeof(fullExpertHeaderBytes) + fullExpertHeader.size(),
                fullExpertValues.data(), 16);
    test::writeFile(fullExpertDirectory.path() / "adapter_model.safetensors", fullExpertFile);
    auto fullExpertSource = std::make_shared<model::PeftAdapter>(
        fullExpertDirectory.path(), smallMoe, fingerprint);
    model::AdapterExecutionView fullExpertView(backend, fullExpertSource);
    const auto *fullExpert = fullExpertView.fullExpertLayer(0);
    test::require(fullExpert && (fullExpert->projectionMask & 1) &&
                  fullExpertView.residentBytes() <= fullExpertSource->estimatedResidentBytes(),
                  "full expert override was not prepared within admission");
    auto fullInput = test::sharedBuffer(backend, 2 * 4 * 2);
    auto fullOutput = test::sharedBuffer(backend, 2 * 2 * 2);
    auto fullRoutes = test::sharedBuffer(backend, 2 * sizeof(uint32_t));
    auto fullTiles = test::sharedBuffer(backend, sizeof(MoeTileDescriptor));
    auto fullCount = test::sharedBuffer(backend, sizeof(MoeTileCount));
    std::fill_n(static_cast<uint16_t *>(fullInput.contents()), 2 * 4, uint16_t{0});
    static_cast<uint16_t *>(fullInput.contents())[4] = test::floatToBf16(2);
    std::fill_n(static_cast<uint16_t *>(fullOutput.contents()), 4, test::floatToBf16(9));
    static_cast<uint32_t *>(fullRoutes.contents())[0] = 0;
    static_cast<uint32_t *>(fullRoutes.contents())[1] = 2;
    *static_cast<MoeTileDescriptor *>(fullTiles.contents()) = {0, 2, 0, 0};
    *static_cast<MoeTileCount *>(fullCount.contents()) = MoeTileCount{};
    static_cast<MoeTileCount *>(fullCount.contents())->tiles = 1;
    MoeFullExpertParams fullParams{};
    fullParams.tile_rows = 2;
    fullParams.routes_per_row = 2;
    fullParams.experts = 2;
    fullParams.shared_slices = 1;
    fullParams.input_size = 4;
    fullParams.output_size = 2;
    fullParams.adapter_count = 1;
    fullParams.row_begin[0] = 1;
    fullParams.row_end[0] = 2;
    metal::CommandGraph fullExpertGraph;
    fullExpertGraph.add("moe_full_expert_rows",
        {fullInput, fullRoutes, fullTiles, fullCount, fullOutput,
         fullExpert->weights, fullExpert->entries, fullExpert->weights, fullExpert->entries,
         fullExpert->weights, fullExpert->entries, fullExpert->weights, fullExpert->entries},
        fullParams, {1, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(fullExpertGraph.dispatches()).wait());
    const auto *fullResults = static_cast<const uint16_t *>(fullOutput.contents());
    test::require(fullResults[0] == test::floatToBf16(9) &&
                  fullResults[1] == test::floatToBf16(9) &&
                  fullResults[2] == test::floatToBf16(6) &&
                  fullResults[3] == test::floatToBf16(8),
                  "full expert override changed the wrong request row");
    metal::CommandGraph mixedMaskGraph;
    mixedMaskGraph.add("moe_full_expert_tile_mask",
        {fullTiles, fullCount, fullRoutes, fullExpert->entries, fullExpert->entries,
         fullExpert->entries, fullExpert->entries}, fullParams, {1, 1, 1}, {1, 1, 1});
    static_cast<void>(backend.submitCommandAsync(mixedMaskGraph.dispatches()).wait());
    test::require(static_cast<MoeTileDescriptor *>(fullTiles.contents())->full_override_mask == 0,
                  "mixed full expert tile suppressed the installed base rows");
    fullParams.row_begin[0] = 0;
    metal::CommandGraph completeMaskGraph;
    completeMaskGraph.add("moe_full_expert_tile_mask",
        {fullTiles, fullCount, fullRoutes, fullExpert->entries, fullExpert->entries,
         fullExpert->entries, fullExpert->entries}, fullParams, {1, 1, 1}, {1, 1, 1});
    static_cast<void>(backend.submitCommandAsync(completeMaskGraph.dispatches()).wait());
    test::require(static_cast<MoeTileDescriptor *>(fullTiles.contents())->full_override_mask == 1,
                  "complete full expert tile did not suppress its redundant base pass");
    fullParams.row_begin[0] = 1;
    std::cout << "PEFT full expert mixed-row override PASS\n";
    test::writeFile(fullExpertDirectory.path() / "chat_template.jinja", "{{ messages }}");
    test::rejects([&] { fullExpertSource->checkUnchanged(); },
                  "tokenizer assets changed", "new tokenizer asset did not invalidate the old version");
    auto retokenizedExpertSource = std::make_shared<model::PeftAdapter>(
        fullExpertDirectory.path(), smallMoe, fingerprint);
    test::require(retokenizedExpertSource->versionId() != fullExpertSource->versionId(),
                  "tokenizer assets were omitted from the adapter version identity");
    std::cout << "PEFT tokenizer asset version identity PASS\n";

    const test::TemporaryDirectory packedExpertDirectory("splash-packed-full-expert");
    test::writeFile(packedExpertDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(packedExpertDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["mlp.experts"],"r":1,"lora_alpha":1})");
    const std::string packedExpertPrefix =
        "base_model.model.model.language_model.layers.0.mlp.experts.modules_to_save.default.";
    const std::string packedExpertHeader =
        "{\"" + packedExpertPrefix + "gate_up_proj\":{\"dtype\":\"F16\",\"shape\":[2,4,4],\"data_offsets\":[0,64]}," +
        "\"" + packedExpertPrefix + "down_proj\":{\"dtype\":\"F16\",\"shape\":[2,4,2],\"data_offsets\":[64,96]}}";
    std::vector<uint8_t> packedExpertFile(sizeof(uint64_t) + packedExpertHeader.size() + 96, 0);
    const uint64_t packedExpertHeaderBytes = packedExpertHeader.size();
    std::memcpy(packedExpertFile.data(), &packedExpertHeaderBytes, sizeof(packedExpertHeaderBytes));
    std::memcpy(packedExpertFile.data() + sizeof(packedExpertHeaderBytes), packedExpertHeader.data(),
                packedExpertHeader.size());
    test::writeFile(packedExpertDirectory.path() / "adapter_model.safetensors", packedExpertFile);
    auto packedExpertSource = std::make_shared<model::PeftAdapter>(
        packedExpertDirectory.path(), smallMoe, fingerprint);
    model::AdapterExecutionView packedExpertView(backend, packedExpertSource);
    const auto *packedExpert = packedExpertView.fullExpertLayer(0);
    test::require(packedExpert && packedExpert->projectionMask == 7 &&
                  packedExpertView.residentBytes() <= packedExpertSource->estimatedResidentBytes(),
                  "PEFT packed full experts did not prepare complete gate/up/down weights");
    std::cout << "PEFT packed full expert module preparation PASS\n";

    const auto ggufFullExpertPath = fullExpertDirectory.path() / "saved-experts.gguf";
    test::writeFile(ggufFullExpertPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    std::vector<uint16_t> ggufFullExpertValues(2 * 2 * 4, 0);
    const __fp16 ggufFirst = 5, ggufSecond = 6;
    std::memcpy(&ggufFullExpertValues[0], &ggufFirst, 2);
    std::memcpy(&ggufFullExpertValues[4], &ggufSecond, 2);
    test::gguf::Bytes ggufExpertBytes(ggufFullExpertValues.size() * 2);
    std::memcpy(ggufExpertBytes.data(), ggufFullExpertValues.data(), ggufExpertBytes.size());
    test::writeFile(ggufFullExpertPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate_exps.weight", {4, 2, 2}, model::ggml::kF16, ggufExpertBytes}}));
    auto ggufFullExpertSource = std::make_shared<model::PeftAdapter>(
        ggufFullExpertPath, smallMoe, fingerprint);
    model::AdapterExecutionView ggufFullExpertView(backend, ggufFullExpertSource);
    const auto *ggufFullExpert = ggufFullExpertView.fullExpertLayer(0);
    test::require(ggufFullExpert && (ggufFullExpert->projectionMask & 1) &&
                  ggufFullExpertView.residentBytes() <= ggufFullExpertSource->estimatedResidentBytes(),
                  "GGUF packed full expert was not prepared within admission");
    std::fill_n(static_cast<uint16_t *>(fullOutput.contents()), 4, test::floatToBf16(9));
    metal::CommandGraph ggufFullExpertGraph;
    ggufFullExpertGraph.add("moe_full_expert_rows",
        {fullInput, fullRoutes, fullTiles, fullCount, fullOutput,
         ggufFullExpert->weights, ggufFullExpert->entries,
         ggufFullExpert->weights, ggufFullExpert->entries,
         ggufFullExpert->weights, ggufFullExpert->entries,
         ggufFullExpert->weights, ggufFullExpert->entries},
        fullParams, {1, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(ggufFullExpertGraph.dispatches()).wait());
    test::require(fullResults[0] == test::floatToBf16(9) &&
                  fullResults[1] == test::floatToBf16(9) &&
                  fullResults[2] == test::floatToBf16(10) &&
                  fullResults[3] == test::floatToBf16(12),
                  "GGUF packed full expert changed the wrong request row");
    std::cout << "GGUF F16 packed full expert mixed-row override PASS\n";

    const auto q4ExpertPath = fullExpertDirectory.path() / "saved-experts-q4k.gguf";
    test::writeFile(q4ExpertPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q4ExpertBytes(4 * 144, 0);
    for (uint32_t outputRow = 0; outputRow < 2; ++outputRow) {
      const size_t at = outputRow * 144;
      q4ExpertBytes[at + 0] = 0;
      q4ExpertBytes[at + 1] = 0x3c; // Q4_K d = 1, dmin = 0.
      q4ExpertBytes[at + 4] = 1;
      q4ExpertBytes[at + 16] = static_cast<uint8_t>(outputRow + 1);
    }
    test::writeFile(q4ExpertPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate_exps.weight", {256, 2, 2}, 12, q4ExpertBytes}}));
    auto q4Moe = smallMoe;
    q4Moe.hiddenSize = 256;
    auto q4Source = std::make_shared<model::PeftAdapter>(q4ExpertPath, q4Moe, fingerprint);
    model::AdapterExecutionView q4View(backend, q4Source);
    const auto *q4Expert = q4View.fullExpertLayer(0);
    test::require(q4Expert && q4View.residentBytes() <= q4Source->estimatedResidentBytes(),
                  "GGUF Q4_K full expert was not retained in its packed allocation");
    auto q4Input = test::sharedBuffer(backend, 256 * 2);
    auto q4Output = test::sharedBuffer(backend, 2 * 2);
    std::fill_n(static_cast<uint16_t *>(q4Input.contents()), 256, uint16_t{0});
    std::fill_n(static_cast<uint16_t *>(q4Output.contents()), 2, uint16_t{0});
    static_cast<uint16_t *>(q4Input.contents())[0] = test::floatToBf16(2);
    *static_cast<MoeTileDescriptor *>(fullTiles.contents()) = {0, 1, 0, 0};
    static_cast<uint32_t *>(fullRoutes.contents())[0] = 0;
    fullParams.input_size = 256;
    fullParams.adapter_count = 1;
    fullParams.row_begin[0] = 0;
    fullParams.row_end[0] = 1;
    metal::CommandGraph q4Graph;
    q4Graph.add("moe_full_expert_rows",
        {q4Input, fullRoutes, fullTiles, fullCount, q4Output,
         q4Expert->weights, q4Expert->entries, q4Expert->weights, q4Expert->entries,
         q4Expert->weights, q4Expert->entries, q4Expert->weights, q4Expert->entries},
        fullParams, {1, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(q4Graph.dispatches()).wait());
    const auto *q4Results = static_cast<const uint16_t *>(q4Output.contents());
    test::require(q4Results[0] == test::floatToBf16(2) &&
                  q4Results[1] == test::floatToBf16(4),
                  "GGUF Q4_K full expert produced incorrect packed-row output");
    std::cout << "GGUF Q4_K native full expert output PASS\n";

    const auto sharedExpertPath = fullExpertDirectory.path() / "saved-shared-expert.gguf";
    test::writeFile(sharedExpertPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    std::array<uint16_t, 8> sharedExpertValues{};
    const __fp16 sharedFirst = 3, sharedSecond = 4;
    std::memcpy(&sharedExpertValues[0], &sharedFirst, 2);
    std::memcpy(&sharedExpertValues[4], &sharedSecond, 2);
    test::gguf::Bytes sharedExpertBytes(sizeof(sharedExpertValues));
    std::memcpy(sharedExpertBytes.data(), sharedExpertValues.data(), sharedExpertBytes.size());
    test::writeFile(sharedExpertPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_up_shexp.weight", {4, 2}, model::ggml::kF16, sharedExpertBytes}}));
    auto sharedSource = std::make_shared<model::PeftAdapter>(sharedExpertPath, smallMoe, fingerprint);
    model::AdapterExecutionView sharedView(backend, sharedSource);
    const auto *sharedExpert = sharedView.fullExpertLayer(0);
    test::require(sharedExpert && sharedView.residentBytes() <= sharedSource->estimatedResidentBytes(),
                  "GGUF full shared expert was not prepared within admission");
    *static_cast<MoeTileDescriptor *>(fullTiles.contents()) = {2, 1, 0, 0};
    static_cast<uint32_t *>(fullRoutes.contents())[0] = 3; // Row 1, shared route.
    std::fill_n(static_cast<uint16_t *>(fullOutput.contents()), 4, test::floatToBf16(9));
    fullParams.input_size = 4;
    fullParams.projection = 1;
    fullParams.row_begin[0] = 1;
    fullParams.row_end[0] = 2;
    metal::CommandGraph sharedGraph;
    sharedGraph.add("moe_full_expert_rows",
        {fullInput, fullRoutes, fullTiles, fullCount, fullOutput,
         sharedExpert->weights, sharedExpert->entries, sharedExpert->weights, sharedExpert->entries,
         sharedExpert->weights, sharedExpert->entries, sharedExpert->weights, sharedExpert->entries},
        fullParams, {1, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(sharedGraph.dispatches()).wait());
    test::require(fullResults[0] == test::floatToBf16(6) &&
                  fullResults[1] == test::floatToBf16(8) &&
                  fullResults[2] == test::floatToBf16(9) &&
                  fullResults[3] == test::floatToBf16(9),
                  "GGUF full shared expert wrote the wrong grouped route");
    std::cout << "GGUF full shared expert output PASS\n";

    const auto fusedExpertPath = fullExpertDirectory.path() / "saved-fused-expert.gguf";
    test::writeFile(fusedExpertPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    std::array<uint16_t, 32> fusedExpertValues{};
    for (uint32_t outputRow = 0; outputRow < 4; ++outputRow) {
      const __fp16 value = static_cast<__fp16>(outputRow + 3);
      std::memcpy(&fusedExpertValues[outputRow * 4], &value, 2);
    }
    test::gguf::Bytes fusedExpertBytes(sizeof(fusedExpertValues));
    std::memcpy(fusedExpertBytes.data(), fusedExpertValues.data(), fusedExpertBytes.size());
    test::writeFile(fusedExpertPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate_up_exps.weight", {4, 4, 2}, model::ggml::kF16, fusedExpertBytes}}));
    auto fusedSource = std::make_shared<model::PeftAdapter>(fusedExpertPath, smallMoe, fingerprint);
    model::AdapterExecutionView fusedView(backend, fusedSource);
    const auto *fusedExpert = fusedView.fullExpertLayer(0);
    test::require(fusedExpert && (fusedExpert->projectionMask & 3) == 3 &&
                  fusedView.residentBytes() <= fusedSource->estimatedResidentBytes(),
                  "GGUF fused full expert did not prepare both projections");
    *static_cast<MoeTileDescriptor *>(fullTiles.contents()) = {0, 1, 0, 0};
    static_cast<uint32_t *>(fullRoutes.contents())[0] = 2;
    for (uint32_t projection = 0; projection < 2; ++projection) {
      fullParams.projection = projection;
      std::fill_n(static_cast<uint16_t *>(fullOutput.contents()), 4, test::floatToBf16(9));
      metal::CommandGraph fusedGraph;
      fusedGraph.add("moe_full_expert_rows",
          {fullInput, fullRoutes, fullTiles, fullCount, fullOutput,
           fusedExpert->weights, fusedExpert->entries, fusedExpert->weights, fusedExpert->entries,
           fusedExpert->weights, fusedExpert->entries, fusedExpert->weights, fusedExpert->entries},
          fullParams, {1, 1, 1}, {256, 1, 1});
      static_cast<void>(backend.submitCommandAsync(fusedGraph.dispatches()).wait());
      test::require(fullResults[0] == test::floatToBf16(2 * (3 + projection * 2)) &&
                    fullResults[1] == test::floatToBf16(2 * (4 + projection * 2)) &&
                    fullResults[2] == test::floatToBf16(9) &&
                    fullResults[3] == test::floatToBf16(9),
                    "GGUF fused full expert gate/up half produced incorrect output");
    }
    std::cout << "GGUF fused full expert gate/up output PASS\n";

    const test::TemporaryDirectory aloraDirectory("splash-alora-adapter");
    test::writeFile(aloraDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(aloraDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","task_type":"CAUSAL_LM","target_modules":["gate_proj"],"r":1,"lora_alpha":1,"alora_invocation_tokens":[1,2]})");
    const std::string aloraPrefix = "base_model.model.model.language_model.layers.0.mlp.gate_proj.";
    const std::string aloraHeader =
        "{\"" + aloraPrefix + "lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[1,4],\"data_offsets\":[0,16]}," +
        "\"" + aloraPrefix + "lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[3,1],\"data_offsets\":[16,28]}}";
    const std::array<float, 7> aloraSaved{1, 0, 0, 1, 1, 2, -1};
    std::vector<uint8_t> aloraFile(sizeof(uint64_t) + aloraHeader.size() + sizeof(aloraSaved));
    const uint64_t aloraHeaderBytes = aloraHeader.size();
    std::memcpy(aloraFile.data(), &aloraHeaderBytes, sizeof(aloraHeaderBytes));
    std::memcpy(aloraFile.data() + sizeof(aloraHeaderBytes), aloraHeader.data(), aloraHeader.size());
    std::memcpy(aloraFile.data() + sizeof(aloraHeaderBytes) + aloraHeader.size(),
                aloraSaved.data(), sizeof(aloraSaved));
    test::writeFile(aloraDirectory.path() / "adapter_model.safetensors", aloraFile);
    auto aloraSmall = small;
    aloraSmall.vocabularySize = 4;
    auto aloraSource = std::make_shared<model::PeftAdapter>(aloraDirectory.path(), aloraSmall, fingerprint);
    model::AdapterExecutionView preparedALora(backend, aloraSource);
    test::require(preparedALora.invocationTokens() == std::vector<uint32_t>{1, 2} &&
                  preparedALora.find({0, model::PeftProjection::DenseGate, 0}) &&
                  preparedALora.residentBytes() <= aloraSource->estimatedResidentBytes(),
                  "aLoRA invocation and linear factors were not prepared");
    std::cout << "aLoRA package invocation and factor preparation PASS\n";

    // Standalone GGUF RMS scales must stay request-local and widen exactly to
    // F32 before the same norm operator that serves the installed base.
    const test::TemporaryDirectory ggufNormDirectory("splash-gguf-norm-adapter");
    const auto ggufNormPath = ggufNormDirectory.path() / "adapter.gguf";
    test::writeFile(ggufNormPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes inputNormData, postNormData, finalNormData;
    const std::array<float, 4> inputNormValues{1, 2, 3, 4};
    const std::array<float, 4> postNormValues{4, 3, 2, 1};
    const std::array<float, 4> finalNormValues{0.5F, 1.5F, 2.5F, 3.5F};
    for (float value : inputNormValues) test::gguf::append(inputNormData, value);
    for (float value : postNormValues) test::gguf::append(postNormData, test::floatToBf16(value));
    for (float value : finalNormValues) {
      const __fp16 half = value;
      uint16_t bits;
      std::memcpy(&bits, &half, sizeof(bits));
      test::gguf::append(finalNormData, bits);
    }
    test::writeFile(ggufNormPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora"),
         test::gguf::float32Key("adapter.lora.alpha", 1)},
        {{"blk.0.attn_norm.weight", {4}, model::ggml::kF32, inputNormData},
         {"blk.0.post_attention_norm.weight", {4}, model::ggml::kBF16, postNormData},
         {"blk.3.attn_q_norm.weight", {4}, model::ggml::kF32, inputNormData},
         {"blk.3.attn_k_norm.weight", {4}, model::ggml::kBF16, postNormData},
         {"blk.0.ssm_norm.weight", {4}, model::ggml::kF16, finalNormData},
         {"output_norm.weight", {4}, model::ggml::kF16, finalNormData}}));
    auto normSmall = small;
    normSmall.layers = 64;
    normSmall.fullAttentionPeriod = 4;
    normSmall.attentionHeadDimension = 4;
    normSmall.gdnHeadDimension = 4;
    auto normSource = std::make_shared<model::PeftAdapter>(ggufNormPath, normSmall, fingerprint);
    model::AdapterExecutionView normView(backend, normSource);
    const auto *inputNorm = normView.findNorm({0, model::AdapterNorm::MixerInput});
    const auto *postNorm = normView.findNorm({0, model::AdapterNorm::PostAttention});
    const auto *finalNorm = normView.findNorm({64, model::AdapterNorm::Final});
    const auto *queryNorm = normView.findNorm({3, model::AdapterNorm::AttentionQuery});
    const auto *keyNorm = normView.findNorm({3, model::AdapterNorm::AttentionKey});
    const auto *gdnNorm = normView.findNorm({0, model::AdapterNorm::GdnOutput});
    test::require(inputNorm && postNorm && finalNorm && queryNorm && keyNorm && gdnNorm &&
                  normView.residentBytes() <= normSource->estimatedResidentBytes(),
                  "GGUF norm-only adapter was not prepared within admission");
    for (size_t i = 0; i < 4; ++i)
      test::require(static_cast<const float *>(inputNorm->buffer.contents())[i] == inputNormValues[i] &&
                    static_cast<const float *>(postNorm->buffer.contents())[i] == postNormValues[i] &&
                    static_cast<const float *>(finalNorm->buffer.contents())[i] == finalNormValues[i] &&
                    static_cast<const float *>(queryNorm->buffer.contents())[i] == inputNormValues[i] &&
                    static_cast<const float *>(keyNorm->buffer.contents())[i] == postNormValues[i] &&
                    static_cast<const float *>(gdnNorm->buffer.contents())[i] == finalNormValues[i],
                    "GGUF RMS norm dtype widening changed its scale");
    const auto normInput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const auto normOutput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    auto *normInputValues = static_cast<uint16_t *>(normInput.contents());
    for (size_t i = 0; i < 4; ++i) normInputValues[i] = test::floatToBf16(1);
    metal::CommandGraph overrideGraph;
    ops::Normalization::addRms(overrideGraph, normInput, *postNorm, normOutput, 4, 1);
    static_cast<void>(backend.submitCommandAsync(overrideGraph.dispatches()).wait());
    for (size_t i = 0; i < 4; ++i)
      test::require(std::abs(test::bf16ToFloat(static_cast<uint16_t *>(normOutput.contents())[i]) -
                             postNormValues[i]) < 0.02F,
                    "GGUF adapter RMS norm kernel ignored its override scale");
    std::cout << "GGUF standalone RMS norm import, widening and Metal execution PASS\n";

    const test::TemporaryDirectory ggufBiasDirectory("splash-gguf-bias-adapter");
    const auto ggufBiasPath = ggufBiasDirectory.path() / "adapter.gguf";
    test::writeFile(ggufBiasPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    const auto floatBytes = [](std::initializer_list<float> values) {
      test::gguf::Bytes bytes;
      for (float value : values) test::gguf::append(bytes, value);
      return bytes;
    };
    test::writeFile(ggufBiasPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora"),
         test::gguf::float32Key("adapter.lora.alpha", 2)},
        {{"blk.0.ffn_gate.bias", {3}, model::ggml::kF32, floatBytes({1, 2, 3})},
         {"blk.0.ffn_up.bias", {3}, model::ggml::kF32, floatBytes({0.5F, -1, 2})},
         {"blk.0.ffn_up.weight.lora_a", {4, 1}, model::ggml::kF32,
          floatBytes({1, 0, 0, 0})},
         {"blk.0.ffn_up.weight.lora_b", {1, 3}, model::ggml::kF32,
          floatBytes({1, 1, 1})}}));
    auto ggufBiasSource = std::make_shared<model::PeftAdapter>(ggufBiasPath, normSmall, fingerprint);
    model::AdapterExecutionView ggufBiasView(backend, ggufBiasSource);
    const auto *gateBias = ggufBiasView.find({0, model::PeftProjection::DenseGate, 0});
    const auto *upWithBias = ggufBiasView.find({0, model::PeftProjection::DenseUp, 0});
    test::require(gateBias && gateBias->rank == 0 && gateBias->baseBias &&
                  upWithBias && upWithBias->rank == 1 && upWithBias->baseBias &&
                  ggufBiasView.residentBytes() <= ggufBiasSource->estimatedResidentBytes(),
                  "GGUF standalone or factor-associated projection bias was not prepared");
    const auto biasInput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const auto gateOutput = test::sharedBuffer(backend, 3 * sizeof(uint16_t));
    const auto upOutput = test::sharedBuffer(backend, 3 * sizeof(uint16_t));
    auto *biasInputValues = static_cast<uint16_t *>(biasInput.contents());
    for (uint32_t i = 0; i < 4; ++i) biasInputValues[i] = test::floatToBf16(i == 0 ? 3 : 0);
    std::fill_n(static_cast<uint16_t *>(gateOutput.contents()), 3, test::floatToBf16(0));
    std::fill_n(static_cast<uint16_t *>(upOutput.contents()), 3, test::floatToBf16(0));
    metal::CommandGraph ggufBiasGraph;
    ops::addLoRA(ggufBiasGraph, biasInput, *gateBias, gateOutput, {}, 1, 4, 3, 0);
    ops::addLoRA(ggufBiasGraph, biasInput, *upWithBias, upOutput, {}, 1, 4, 3, 0);
    static_cast<void>(backend.submitCommandAsync(ggufBiasGraph.dispatches()).wait());
    for (uint32_t i = 0; i < 3; ++i)
      test::require(test::bf16ToFloat(static_cast<uint16_t *>(gateOutput.contents())[i]) == float(i + 1) &&
                    test::bf16ToFloat(static_cast<uint16_t *>(upOutput.contents())[i]) ==
                        std::array<float, 3>{6.5F, 5, 8}[i],
                    "GGUF projection bias was scaled with LoRA or applied to the wrong output");
    const auto ggufBiasOnlyPath = ggufBiasDirectory.path() / "bias-only.gguf";
    test::writeFile(ggufBiasOnlyPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(ggufBiasOnlyPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate.bias", {3}, model::ggml::kF32, floatBytes({1, 2, 3})}}));
    auto ggufBiasOnlySource = std::make_shared<model::PeftAdapter>(
        ggufBiasOnlyPath, normSmall, fingerprint);
    model::AdapterExecutionView ggufBiasOnlyView(backend, ggufBiasOnlySource);
    test::require(ggufBiasOnlyView.find({0, model::PeftProjection::DenseGate, 0}) &&
                  ggufBiasOnlyView.residentBytes() <= ggufBiasOnlySource->estimatedResidentBytes(),
                  "GGUF package with only a projection bias required LoRA alpha or rank storage");
    std::cout << "GGUF bias-only and LoRA-plus-bias projection PASS\n";

    const auto ggufPackedBiasPath = ggufBiasDirectory.path() / "packed-expert-bias.gguf";
    test::writeFile(ggufPackedBiasPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(ggufPackedBiasPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate_exps.bias", {2, 2}, model::ggml::kF32,
          floatBytes({1, 2, -1, 3})},
         {"blk.0.ffn_down_exps.bias", {4, 2}, model::ggml::kF32,
          floatBytes({1, 2, 3, 4, -1, -2, -3, -4})}}));
    auto ggufPackedTarget = smallMoe;
    ggufPackedTarget.layers = 40;
    ggufPackedTarget.sharedExpertSlices = 1;
    auto ggufPackedBiasSource = std::make_shared<model::PeftAdapter>(
        ggufPackedBiasPath, ggufPackedTarget, fingerprint);
    model::AdapterExecutionView ggufPackedBiasView(backend, ggufPackedBiasSource);
    const auto *packedBiasLayer = ggufPackedBiasView.expertLayer(0);
    test::require(packedBiasLayer && packedBiasLayer->projectionMask == 5 &&
                  packedBiasLayer->maxRank == 0 && !ggufPackedBiasView.scratch() &&
                  ggufPackedBiasView.residentBytes() <= ggufPackedBiasSource->estimatedResidentBytes(),
                  "GGUF packed expert biases were not prepared without rank scratch");
    const auto *packedBiasEntries = static_cast<const LoRAExpertEntry *>(packedBiasLayer->entries.contents());
    test::require(packedBiasEntries[0].hasBaseBias && packedBiasEntries[1].hasBaseBias &&
                  packedBiasEntries[1].baseBiasOffset - packedBiasEntries[0].baseBiasOffset ==
                      2 * sizeof(float) &&
                  packedBiasEntries[7].baseBiasOffset - packedBiasEntries[6].baseBiasOffset ==
                      4 * sizeof(float),
                  "GGUF packed bias did not address the logical expert axis");
    std::fill_n(groupedOutputData, groupedX.size(), test::floatToBf16(10));
    metal::CommandGraph ggufPackedBiasGraph;
    ggufPackedBiasGraph.add("lora_expert_up",
        {rankScratch, tileDescriptors, tileCount, groupedRoutes,
         packedBiasLayer->weights, packedBiasLayer->entries, groupedOutput},
        ep, {1, 2, 1});
    static_cast<void>(backend.submitCommandAsync(ggufPackedBiasGraph.dispatches()).wait());
    for (uint32_t i = 0; i < standaloneExpected.size(); ++i)
      test::require(test::bf16ToFloat(groupedOutputData[i]) == standaloneExpected[i],
                    "GGUF packed bias applied to the wrong routed expert");
    std::cout << "GGUF packed routed-expert biases PASS\n";

    const auto ggufFusedBiasPath = ggufBiasDirectory.path() / "fused-expert-bias.gguf";
    test::writeFile(ggufFusedBiasPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(ggufFusedBiasPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate_up_exps.bias", {4, 2}, model::ggml::kF32,
          floatBytes({1, 2, 3, 4, -1, -2, -3, -4})}}));
    auto ggufFusedBiasSource = std::make_shared<model::PeftAdapter>(
        ggufFusedBiasPath, ggufPackedTarget, fingerprint);
    model::AdapterExecutionView ggufFusedBiasView(backend, ggufFusedBiasSource);
    const auto *fusedBiasLayer = ggufFusedBiasView.expertLayer(0);
    test::require(fusedBiasLayer && fusedBiasLayer->projectionMask == 3 &&
                  ggufFusedBiasView.residentBytes() <= ggufFusedBiasSource->estimatedResidentBytes(),
                  "GGUF fused routed-expert bias was not prepared");
    const auto *fusedBiasEntries = static_cast<const LoRAExpertEntry *>(fusedBiasLayer->entries.contents());
    test::require(fusedBiasEntries[3].baseBiasOffset - fusedBiasEntries[0].baseBiasOffset ==
                      2 * sizeof(float) &&
                  fusedBiasEntries[1].baseBiasOffset - fusedBiasEntries[0].baseBiasOffset ==
                      4 * sizeof(float),
                  "GGUF fused gate/up bias did not split its saved rows");
    for (uint32_t projection = 0; projection < 2; ++projection) {
      std::fill_n(groupedOutputData, groupedX.size(), test::floatToBf16(10));
      LoRAExpertParams fusedParams = ep;
      fusedParams.projection = projection;
      metal::CommandGraph fusedBiasGraph;
      fusedBiasGraph.add("lora_expert_up",
          {rankScratch, tileDescriptors, tileCount, groupedRoutes,
           fusedBiasLayer->weights, fusedBiasLayer->entries, groupedOutput},
          fusedParams, {1, 2, 1});
      static_cast<void>(backend.submitCommandAsync(fusedBiasGraph.dispatches()).wait());
      const std::array<float, 8> expected = projection == 0
          ? std::array<float, 8>{9, 8, 9, 8, 11, 12, 11, 12}
          : std::array<float, 8>{7, 6, 7, 6, 13, 14, 13, 14};
      for (uint32_t i = 0; i < expected.size(); ++i)
        test::require(test::bf16ToFloat(groupedOutputData[i]) == expected[i],
                      "GGUF fused gate/up bias followed the wrong half or expert");
    }
    std::cout << "GGUF fused gate/up expert biases PASS\n";

    const auto ggufPackedWithFactorsPath = ggufBiasDirectory.path() / "packed-expert-factors-bias.gguf";
    test::writeFile(ggufPackedWithFactorsPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(ggufPackedWithFactorsPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora"),
         test::gguf::float32Key("adapter.lora.alpha", 1)},
        {{"blk.0.ffn_gate_exps.bias", {2, 2}, model::ggml::kF32,
          floatBytes({1, 2, -1, 3})},
         {"blk.0.ffn_gate_exps.weight.lora_a", {4, 1, 2}, model::ggml::kF32,
          floatBytes({1, 0, 0, 0, 1, 0, 0, 0})},
         {"blk.0.ffn_gate_exps.weight.lora_b", {1, 2, 2}, model::ggml::kF32,
          floatBytes({1, 1, 1, 1})}}));
    auto ggufPackedFactorsSource = std::make_shared<model::PeftAdapter>(
        ggufPackedWithFactorsPath, ggufPackedTarget, fingerprint);
    model::AdapterExecutionView ggufPackedFactorsView(backend, ggufPackedFactorsSource);
    const auto *packedFactorsLayer = ggufPackedFactorsView.expertLayer(0);
    test::require(packedFactorsLayer && packedFactorsLayer->maxRank == 1 &&
                  packedFactorsLayer->projectionMask == 1 &&
                  ggufPackedFactorsView.residentBytes() <= ggufPackedFactorsSource->estimatedResidentBytes(),
                  "GGUF packed factors and biases were not prepared together");
    const auto packedInput = test::sharedBuffer(backend, 4 * 4 * sizeof(uint16_t));
    const auto packedScratch = test::sharedBuffer(backend, 4 * sizeof(float));
    auto *packedInputValues = static_cast<uint16_t *>(packedInput.contents());
    std::fill_n(packedInputValues, 16, test::floatToBf16(0));
    for (uint32_t row = 0; row < 4; ++row)
      packedInputValues[row * 4] = test::floatToBf16(1);
    std::fill_n(groupedOutputData, groupedX.size(), test::floatToBf16(10));
    LoRAExpertParams packedParams = ep;
    packedParams.inputSize = 4;
    metal::CommandGraph packedFactorsGraph;
    packedFactorsGraph.add("lora_expert_down",
        {packedInput, tileDescriptors, tileCount, groupedRoutes,
         packedFactorsLayer->weights, packedFactorsLayer->entries, packedScratch},
        packedParams, {1, 2, 1});
    packedFactorsGraph.add("lora_expert_up",
        {packedScratch, tileDescriptors, tileCount, groupedRoutes,
         packedFactorsLayer->weights, packedFactorsLayer->entries, groupedOutput},
        packedParams, {1, 2, 1});
    static_cast<void>(backend.submitCommandAsync(packedFactorsGraph.dispatches()).wait());
    for (uint32_t i = 0; i < standaloneExpected.size(); ++i)
      test::require(test::bf16ToFloat(groupedOutputData[i]) == standaloneExpected[i] + 1,
                    "GGUF packed expert bias was scaled or lost beside factors");
    std::cout << "GGUF packed factors with expert biases PASS\n";

    const auto ggufFullPath = ggufBiasDirectory.path() / "full-vocabulary.gguf";
    test::writeFile(ggufFullPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    auto fullVocabularyTarget = normSmall;
    fullVocabularyTarget.vocabularySize = 3;
    test::writeFile(ggufFullPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"token_embd.weight", {4, 3}, model::ggml::kF32,
          floatBytes({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})},
         {"output.weight", {4, 3}, model::ggml::kF32,
          floatBytes({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})},
         {"output.bias", {3}, model::ggml::kF32, floatBytes({0, 1, 2})}}));
    auto ggufFullSource = std::make_shared<model::PeftAdapter>(
        ggufFullPath, fullVocabularyTarget, fingerprint);
    model::AdapterExecutionView ggufFullView(backend, ggufFullSource);
    const auto *ggufEmbedding = ggufFullView.embeddingOverride();
    const auto *ggufHead = ggufFullView.headOverride();
    const auto *ggufHeadBias = ggufFullView.find({fullVocabularyTarget.layers,
        model::PeftProjection::OutputHead, 0});
    test::require(ggufEmbedding && ggufHead && ggufHeadBias && !ggufHeadBias->rank &&
                  ggufFullView.residentBytes() <= ggufFullSource->estimatedResidentBytes(),
                  "GGUF full vocabulary weights and head bias were not prepared");
    const auto ggufToken = test::sharedBuffer(backend, sizeof(uint32_t));
    const auto ggufEmbeddingOutput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    *static_cast<uint32_t *>(ggufToken.contents()) = 2;
    metal::CommandGraph ggufFullGraph;
    ops::Embedding::addFull(ggufFullGraph, ggufToken, ggufEmbedding->weight,
                            ggufEmbeddingOutput, 1, 3, 4, ggufEmbedding->dtype);
    static_cast<void>(backend.submitCommandAsync(ggufFullGraph.dispatches()).wait());
    for (uint32_t i = 0; i < 4; ++i)
      test::require(test::bf16ToFloat(static_cast<const uint16_t *>(ggufEmbeddingOutput.contents())[i]) ==
                        float(i + 9), "GGUF full embedding rows changed during upload");
    const auto ggufHeadInput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const auto ggufLogits = test::sharedBuffer(backend, 3 * sizeof(float));
    for (uint32_t i = 0; i < 4; ++i)
      static_cast<uint16_t *>(ggufHeadInput.contents())[i] = test::floatToBf16(i == 0 ? 1 : 0);
    metal::CommandGraph ggufHeadGraph;
    ops::addFullHead(ggufHeadGraph, ggufHeadInput, ggufHead->weight, ggufLogits, 1, 3, 4, ggufHead->dtype);
    ops::addLoRAFloatOutput(ggufHeadGraph, ggufHeadInput, *ggufHeadBias, ggufLogits, {}, 0, 1, 4, 3);
    static_cast<void>(backend.submitCommandAsync(ggufHeadGraph.dispatches()).wait());
    for (uint32_t i = 0; i < 3; ++i)
      test::require(static_cast<const float *>(ggufLogits.contents())[i] == float(i * 5 + 1),
                    "GGUF full output head or saved bias changed its logits");
    std::cout << "GGUF full embedding and output-head overrides PASS\n";

    normSmall.convolutionDimension = 8;
    normSmall.gdnKeyHeads = 1;
    normSmall.gdnValueHeads = 1;
    const test::TemporaryDirectory peftNormDirectory("splash-peft-norm-adapter");
    test::writeFile(peftNormDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(peftNormDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["layers.0.input_layernorm","layers.0.linear_attn.norm","layers.0.linear_attn.conv1d"],"r":1,"lora_alpha":1})");
    const std::string peftNormHeader =
        R"({"base_model.model.model.language_model.layers.0.input_layernorm.modules_to_save.default.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"base_model.model.model.language_model.layers.0.linear_attn.norm.modules_to_save.default.weight":{"dtype":"F32","shape":[4],"data_offsets":[16,32]},"base_model.model.model.language_model.layers.0.linear_attn.conv1d.modules_to_save.default.weight":{"dtype":"F32","shape":[8,1,4],"data_offsets":[32,160]}})";
    std::array<float, 32> peftConvolutionValues{};
    for (uint32_t i = 0; i < peftConvolutionValues.size(); ++i)
      peftConvolutionValues[i] = float(i + 1);
    std::vector<uint8_t> peftNormFile(sizeof(uint64_t) + peftNormHeader.size() +
                                      32 + sizeof(peftConvolutionValues));
    const uint64_t peftNormHeaderBytes = peftNormHeader.size();
    std::memcpy(peftNormFile.data(), &peftNormHeaderBytes, sizeof(peftNormHeaderBytes));
    std::memcpy(peftNormFile.data() + sizeof(peftNormHeaderBytes), peftNormHeader.data(), peftNormHeader.size());
    std::memcpy(peftNormFile.data() + sizeof(peftNormHeaderBytes) + peftNormHeader.size(),
                inputNormValues.data(), 16);
    std::memcpy(peftNormFile.data() + sizeof(peftNormHeaderBytes) + peftNormHeader.size() + 16,
                postNormValues.data(), 16);
    std::memcpy(peftNormFile.data() + sizeof(peftNormHeaderBytes) + peftNormHeader.size() + 32,
                peftConvolutionValues.data(), sizeof(peftConvolutionValues));
    test::writeFile(peftNormDirectory.path() / "adapter_model.safetensors", peftNormFile);
    auto peftNormSource = std::make_shared<model::PeftAdapter>(peftNormDirectory.path(), normSmall, fingerprint);
    model::AdapterExecutionView peftNormView(backend, peftNormSource);
    test::require(peftNormView.findNorm({0, model::AdapterNorm::MixerInput}) &&
                  peftNormView.findNorm({0, model::AdapterNorm::GdnOutput}) &&
                  peftNormView.findVector({0, model::AdapterVector::GdnConvolution}) &&
                  peftNormView.residentBytes() <= peftNormSource->estimatedResidentBytes(),
                  "PEFT modules_to_save RMS norms and GDN convolution were not prepared");
    test::require(static_cast<const float *>(peftNormView.findNorm(
                      {0, model::AdapterNorm::MixerInput})->buffer.contents())[0] == 2.0F &&
                  static_cast<const float *>(peftNormView.findNorm(
                      {0, model::AdapterNorm::GdnOutput})->buffer.contents())[0] == 4.0F,
                  "PEFT centered and direct RMS norm representations were conflated");
    const auto *peftConvolution = static_cast<const uint16_t *>(peftNormView.findVector(
        {0, model::AdapterVector::GdnConvolution})->contents());
    for (uint32_t i = 0; i < peftConvolutionValues.size(); ++i)
      test::require(peftConvolution[i] == test::floatToBf16(peftConvolutionValues[i]),
                    "PEFT GDN convolution changed its saved channel order or exact value");
    std::cout << "PEFT saved RMS norms and GDN convolution preparation PASS\n";

    {
      const test::TemporaryDirectory directory("splash-peft-norm-selector-boundaries");
      test::writeFile(directory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","modules_to_save":["norm","post_attention_layernorm"],"r":1,"lora_alpha":1})");
      const std::string header =
          R"({"base_model.model.model.language_model.norm.modules_to_save.default.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"base_model.model.model.language_model.layers.0.post_attention_layernorm.modules_to_save.default.weight":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}})";
      const uint64_t size = header.size();
      std::vector<uint8_t> file(sizeof(size) + size + 32);
      std::memcpy(file.data(), &size, sizeof(size));
      std::memcpy(file.data() + sizeof(size), header.data(), size);
      std::memcpy(file.data() + sizeof(size) + size, inputNormValues.data(), 16);
      std::memcpy(file.data() + sizeof(size) + size + 16, postNormValues.data(), 16);
      test::writeFile(directory.path() / "adapter_model.safetensors", file);
      auto dimensions = normSmall;
      dimensions.layers = 1;
      dimensions.fullAttentionPeriod = 1;
      auto source = std::make_shared<model::PeftAdapter>(directory.path(), dimensions, fingerprint);
      model::AdapterExecutionView view(backend, source);
      test::require(view.findNorm({dimensions.layers, model::AdapterNorm::Final}) &&
                    view.findNorm({0, model::AdapterNorm::PostAttention}),
                    "component-aware norm selectors did not retain both saved operations");
    }

    {
      const test::TemporaryDirectory directory("splash-peft-exact-target-pair");
      test::writeFile(directory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      const std::string header =
          R"({"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[1,4],"data_offsets":[0,16]},"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[4,1],"data_offsets":[16,32]}})";
      const uint64_t size = header.size();
      std::vector<uint8_t> file(sizeof(size) + size + 32);
      std::memcpy(file.data(), &size, sizeof(size));
      std::memcpy(file.data() + sizeof(size), header.data(), size);
      test::writeFile(directory.path() / "adapter_model.safetensors", file);
      auto dimensions = normSmall;
      dimensions.layers = 1;
      dimensions.fullAttentionPeriod = 1;
      for (const std::string_view config : {
              R"({"peft_type":"LORA","target_modules":["layers.0.self_attn.q_proj","layers.0.self_attn.k_proj"],"r":1,"lora_alpha":1})",
              R"({"peft_type":"LORA","target_modules":["q_proj","k_proj"],"layers_to_transform":[0],"r":1,"lora_alpha":1})"}) {
        test::writeFile(directory.path() / "adapter_config.json", config);
        bool rejected = false;
        try {
          static_cast<void>(model::PeftAdapter(directory.path(), dimensions, fingerprint));
        } catch (const std::exception &error) {
          rejected = std::string(error.what()).find("missing a LoRA factor pair: ") != std::string::npos;
        }
        test::require(rejected, "missing explicitly selected K factor pair was admitted");
      }
    }

    {
      const test::TemporaryDirectory directory("splash-peft-resident-index");
      test::writeFile(directory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","modules_to_save":["layers.0.input_layernorm","layers.0.linear_attn.norm","layers.0.linear_attn.conv1d"],"r":1,"lora_alpha":1})");
      test::writeFile(directory.path() / "adapter_model.safetensors", peftNormFile);
      const std::string prefix = "base_model.model.model.language_model.layers.0.";
      const auto index = [&](const std::string &shard) {
        return "{\"weight_map\":{\"" + prefix + "input_layernorm.modules_to_save.default.weight\":\"" + shard +
            "\",\"" + prefix + "linear_attn.norm.modules_to_save.default.weight\":\"adapter_model.safetensors\",\"" +
            prefix + "linear_attn.conv1d.modules_to_save.default.weight\":\"adapter_model.safetensors\"}}";
      };
      const auto indexPath = directory.path() / "adapter_model.safetensors.index.json";
      test::writeFile(indexPath, index("adapter_model.safetensors"));
      model::PeftAdapter source(directory.path(), normSmall, fingerprint);
      test::writeFile(indexPath, index("missing.safetensors"));
      test::rejects([&] { source.checkUnchanged(); },
                    "index references missing or misplaced tensor",
                    "resident adapter accepted a changed invalid shard index");
    }

    // These hybrid norms have no corresponding operation in the hyper-connected graph.
    for (const std::string module : {"layers.0.input_layernorm", "layers.0.post_attention_layernorm", "norm"}) {
      const test::TemporaryDirectory wrongGraphDirectory("splash-peft-wrong-graph-norm");
      test::writeFile(wrongGraphDirectory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(wrongGraphDirectory.path() / "adapter_config.json",
                      "{\"peft_type\":\"LORA\",\"modules_to_save\":[\"" + module +
                      "\"],\"r\":1,\"lora_alpha\":1}");
      const std::string header = "{\"base_model.model.model.language_model." + module +
          ".modules_to_save.default.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
      std::vector<uint8_t> bytes(sizeof(uint64_t) + header.size() + 16);
      const uint64_t headerSize = header.size();
      std::memcpy(bytes.data(), &headerSize, sizeof(headerSize));
      std::memcpy(bytes.data() + sizeof(headerSize), header.data(), header.size());
      std::memcpy(bytes.data() + sizeof(headerSize) + header.size(), inputNormValues.data(), 16);
      test::writeFile(wrongGraphDirectory.path() / "adapter_model.safetensors", bytes);
      auto flashTarget = normSmall;
      flashTarget.hyperConnections = 2;
      bool rejected = false;
      try {
        static_cast<void>(model::PeftAdapter(wrongGraphDirectory.path(), flashTarget, fingerprint));
      } catch (const std::exception &error) {
        const std::string message = error.what();
        rejected = message.find("norm is not mapped for this target") != std::string::npos ||
            (module == "norm" &&
             message.find("saved norm needs modules_to_save selection") != std::string::npos);
      }
      test::require(rejected, "PEFT hybrid norm accepted for hyper-connected graph: " + module);
    }

    const test::TemporaryDirectory incompleteNormDirectory("splash-peft-incomplete-norm-modules");
    test::writeFile(incompleteNormDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(incompleteNormDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["input_layernorm","linear_attn.norm","linear_attn.conv1d"],"r":1,"lora_alpha":1})");
    test::writeFile(incompleteNormDirectory.path() / "adapter_model.safetensors", peftNormFile);
    bool rejectedIncompleteNorm = false;
    try {
      static_cast<void>(model::PeftAdapter(incompleteNormDirectory.path(), normSmall, fingerprint));
    } catch (const std::exception &error) {
      rejectedIncompleteNorm = std::string(error.what()).find("missing selected layer weights") !=
          std::string::npos;
    }
    test::require(rejectedIncompleteNorm,
                  "broad modules_to_save selector accepted partial language norm or convolution layers");

    model::QwenTargetDimensions routerTarget;
    routerTarget.layers = 1;
    routerTarget.hiddenSize = 256;
    routerTarget.ffnKind = model::QwenFfnKind::SparseMoe;
    routerTarget.experts = 8;
    routerTarget.expertsPerToken = 1;
    routerTarget.expertIntermediateSize = 64;
    const test::TemporaryDirectory fullRouterDirectory("splash-peft-full-router");
    test::writeFile(fullRouterDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(fullRouterDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["mlp.gate"],"r":1,"lora_alpha":1})");
    const std::string fullRouterHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.gate.modules_to_save.default.weight":{"dtype":"F16","shape":[8,256],"data_offsets":[0,4096]}})";
    std::vector<uint16_t> savedRouter(8 * 256, 0);
    for (uint32_t expert = 0; expert < 8; ++expert) {
      const __fp16 value = __fp16(20 + expert);
      std::memcpy(&savedRouter[expert * 256], &value, sizeof(value));
    }
    std::vector<uint8_t> fullRouterFile(sizeof(uint64_t) + fullRouterHeader.size() + 4096);
    const uint64_t fullRouterHeaderBytes = fullRouterHeader.size();
    std::memcpy(fullRouterFile.data(), &fullRouterHeaderBytes, sizeof(fullRouterHeaderBytes));
    std::memcpy(fullRouterFile.data() + sizeof(fullRouterHeaderBytes),
                fullRouterHeader.data(), fullRouterHeader.size());
    std::memcpy(fullRouterFile.data() + sizeof(fullRouterHeaderBytes) + fullRouterHeader.size(),
                savedRouter.data(), 4096);
    test::writeFile(fullRouterDirectory.path() / "adapter_model.safetensors", fullRouterFile);
    auto fullRouterSource = std::make_shared<model::PeftAdapter>(
        fullRouterDirectory.path(), routerTarget, fingerprint);
    auto twoRouterLayers = routerTarget;
    twoRouterLayers.layers = 2;
    bool rejectedIncompleteRouter = false;
    try {
      static_cast<void>(model::PeftAdapter(fullRouterDirectory.path(), twoRouterLayers, fingerprint));
    } catch (const std::exception &error) {
      rejectedIncompleteRouter = std::string(error.what()).find(
          "router is missing selected layer weights") != std::string::npos;
    }
    test::require(rejectedIncompleteRouter,
                  "broad saved-router selector accepted a partial MoE layer set");
    model::AdapterExecutionView fullRouterView(backend, fullRouterSource);
    const ops::QuantizedSegment *savedRouterRows = fullRouterView.findRouterOverride(0);
    test::require(savedRouterRows && savedRouterRows->formatId == ops::QuantizedSegment::kFloat32 &&
                  fullRouterView.residentBytes() <= fullRouterSource->estimatedResidentBytes(),
                  "saved F16 router was not widened and admitted");
    test::require(*static_cast<const float *>(savedRouterRows->plane0.contents()) == 20.0F,
                  "saved F16 router first weight changed during preparation");
    const auto routerInput = test::sharedBuffer(backend, 3 * 256 * sizeof(uint16_t));
    const auto routerBaseBuffer = test::sharedBuffer(backend, 8 * 256 * sizeof(float));
    const auto routerScalarBuffer = test::sharedBuffer(backend, 256 * sizeof(float));
    const auto routerScores = test::sharedBuffer(backend, 3 * SPLASH_MOE_EXPERT_SLOTS * sizeof(float));
    const auto routerSelected = test::sharedBuffer(backend, 3 * 2 * sizeof(uint32_t));
    const auto routerRouting = test::sharedBuffer(backend, 3 * 2 * sizeof(float));
    std::fill_n(static_cast<uint16_t *>(routerInput.contents()), 3 * 256, uint16_t{0});
    std::fill_n(static_cast<float *>(routerBaseBuffer.contents()), 8 * 256, 0.0F);
    std::fill_n(static_cast<float *>(routerScalarBuffer.contents()), 256, 0.0F);
    std::fill_n(static_cast<float *>(routerScores.contents()), 3 * SPLASH_MOE_EXPERT_SLOTS, -99.0F);
    for (uint32_t row = 0; row < 3; ++row)
      static_cast<uint16_t *>(routerInput.contents())[row * 256] = test::floatToBf16(1);
    for (uint32_t expert = 0; expert < 8; ++expert)
      static_cast<float *>(routerBaseBuffer.contents())[expert * 256] = float(expert + 1);
    const auto baseRouter = ops::QuantizedSegment::rows(
        ops::QuantizedSegment::kFloat32, 8, 256, routerBaseBuffer);
    const auto scalarGate = ops::QuantizedSegment::rows(
        ops::QuantizedSegment::kFloat32, 1, 256, routerScalarBuffer);
    const ops::MoeShape routerShape{.hiddenSize = 256, .experts = 8, .expertsPerToken = 1,
                                     .expertIntermediateSize = 64};
    const std::array routerRanges{ops::MoeAdapterRange{&fullRouterView, 1, 2}};
    metal::CommandGraph mixedRouterGraph;
    ops::MoE::addRoutes(mixedRouterGraph, routerInput, baseRouter, scalarGate, metal::MetalBuffer{}, routerScores,
                        routerSelected, routerRouting, 3, routerShape,
                        ops::FloatTile::Simdgroup, 0, routerRanges);
    test::require(mixedRouterGraph.dispatches().size() == 4,
                  "mixed saved router projected unused base lanes");
    static_cast<void>(backend.submitCommandAsync(mixedRouterGraph.dispatches()).wait());
    const auto *mixedScores = static_cast<const float *>(routerScores.contents());
    for (uint32_t row = 0; row < 3; ++row)
      for (uint32_t expert = 0; expert < 8; ++expert)
        if (mixedScores[row * routerShape.routerWidth() + expert] !=
            float((row == 1 ? 20 : 1) + expert))
          throw std::runtime_error("mixed saved router row " + std::to_string(row) +
                                   " expert " + std::to_string(expert) + " got " +
                                   std::to_string(mixedScores[row * routerShape.routerWidth() + expert]));
    const std::array allRouterRange{ops::MoeAdapterRange{&fullRouterView, 0, 3}};
    metal::CommandGraph allRouterGraph;
    ops::MoE::addRoutes(allRouterGraph, routerInput, baseRouter, scalarGate, metal::MetalBuffer{}, routerScores,
                        routerSelected, routerRouting, 3, routerShape,
                        ops::FloatTile::Simdgroup, 0, allRouterRange);
    test::require(allRouterGraph.dispatches().size() == 2,
                  "all-override saved router still projected the base router");
    static_cast<void>(backend.submitCommandAsync(allRouterGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 3; ++row)
      for (uint32_t expert = 0; expert < 8; ++expert)
        test::require(mixedScores[row * routerShape.routerWidth() + expert] == float(20 + expert),
                      "all-override saved router used the installed base weight");
    const test::TemporaryDirectory biasedRouterDirectory("splash-peft-biased-router");
    test::writeFile(biasedRouterDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(biasedRouterDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["mlp.gate"],"r":1,"lora_alpha":1})");
    const std::string biasedRouterHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.gate.modules_to_save.default.weight":{"dtype":"F16","shape":[8,256],"data_offsets":[0,4096]},"base_model.model.model.language_model.layers.0.mlp.gate.modules_to_save.default.bias":{"dtype":"F32","shape":[8],"data_offsets":[4096,4128]}})";
    std::vector<uint8_t> biasedRouterFile(sizeof(uint64_t) + biasedRouterHeader.size() + 4096 + 32);
    const uint64_t biasedRouterHeaderBytes = biasedRouterHeader.size();
    std::memcpy(biasedRouterFile.data(), &biasedRouterHeaderBytes, sizeof(biasedRouterHeaderBytes));
    std::memcpy(biasedRouterFile.data() + sizeof(biasedRouterHeaderBytes),
                biasedRouterHeader.data(), biasedRouterHeader.size());
    std::memcpy(biasedRouterFile.data() + sizeof(biasedRouterHeaderBytes) + biasedRouterHeader.size(),
                savedRouter.data(), 4096);
    const std::array<float, 8> savedRouterBias{1, 1, 1, 1, 1, 1, 1, 1};
    std::memcpy(biasedRouterFile.data() + sizeof(biasedRouterHeaderBytes) + biasedRouterHeader.size() + 4096,
                savedRouterBias.data(), 32);
    test::writeFile(biasedRouterDirectory.path() / "adapter_model.safetensors", biasedRouterFile);
    auto biasedRouterSource = std::make_shared<model::PeftAdapter>(
        biasedRouterDirectory.path(), routerTarget, fingerprint);
    model::AdapterExecutionView biasedRouterView(backend, biasedRouterSource);
    test::require(biasedRouterView.findRouterOverride(0) &&
                  biasedRouterView.find({0, model::PeftProjection::Router, 0}) &&
                  biasedRouterView.residentBytes() <= biasedRouterSource->estimatedResidentBytes(),
                  "saved full router and bias were not prepared together");
    const std::array biasedRouterRange{ops::MoeAdapterRange{&biasedRouterView, 0, 3}};
    metal::CommandGraph biasedRouterGraph;
    ops::MoE::addRoutes(biasedRouterGraph, routerInput, baseRouter, scalarGate, metal::MetalBuffer{}, routerScores,
                        routerSelected, routerRouting, 3, routerShape,
                        ops::FloatTile::Simdgroup, 0, biasedRouterRange);
    test::require(biasedRouterGraph.dispatches().size() == 3,
                  "saved full router bias caused a base projection");
    static_cast<void>(backend.submitCommandAsync(biasedRouterGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 3; ++row)
      for (uint32_t expert = 0; expert < 8; ++expert)
        test::require(mixedScores[row * routerShape.routerWidth() + expert] == float(21 + expert),
                      "saved full router bias changed or missed the router score");
    const auto prefillInput = test::sharedBuffer(backend, 32 * 256 * sizeof(uint16_t));
    const auto prefillScores = test::sharedBuffer(
        backend, 32 * routerShape.routerWidth() * sizeof(float));
    const auto prefillSelected = test::sharedBuffer(backend, 32 * 2 * sizeof(uint32_t));
    const auto prefillRouting = test::sharedBuffer(backend, 32 * 2 * sizeof(float));
    std::fill_n(static_cast<uint16_t *>(prefillInput.contents()), 32 * 256, uint16_t{0});
    for (uint32_t row = 0; row < 32; ++row)
      static_cast<uint16_t *>(prefillInput.contents())[row * 256] = test::floatToBf16(1);
    const std::array prefillRouterRange{ops::MoeAdapterRange{&fullRouterView, 16, 32}};
    metal::CommandGraph prefillRouterGraph;
    ops::MoE::addRoutes(prefillRouterGraph, prefillInput, baseRouter, scalarGate, metal::MetalBuffer{},
                        prefillScores, prefillSelected, prefillRouting, 32, routerShape,
                        ops::FloatTile::NeuralAccelerator, 0, prefillRouterRange);
    static_cast<void>(backend.submitCommandAsync(prefillRouterGraph.dispatches()).wait());
    const auto *prefillScoreValues = static_cast<const float *>(prefillScores.contents());
    for (uint32_t row : {0u, 15u, 16u, 31u})
      for (uint32_t expert = 0; expert < 8; ++expert)
        test::require(prefillScoreValues[row * routerShape.routerWidth() + expert] ==
                          float((row < 16 ? 1 : 20) + expert),
                      "saved router neural-accelerator prefill row offset changed its score");
    const auto ggufRouterPath = fullRouterDirectory.path() / "saved-router.gguf";
    test::writeFile(ggufRouterPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q8Router(8 * 8 * 34, 0);
    const __fp16 oneHalf = __fp16(1);
    for (uint32_t expert = 0; expert < 8; ++expert) {
      for (uint32_t block = 0; block < 8; ++block)
        std::memcpy(q8Router.data() + (expert * 8 + block) * 34, &oneHalf, sizeof(oneHalf));
      q8Router[(expert * 8) * 34 + 2] = static_cast<uint8_t>(20 + expert);
    }
    test::writeFile(ggufRouterPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate_inp.weight", {256, 8}, model::ggml::kQ8_0, q8Router}}));
    auto ggufRouterSource = std::make_shared<model::PeftAdapter>(
        ggufRouterPath, routerTarget, fingerprint);
    model::AdapterExecutionView ggufRouterView(backend, ggufRouterSource);
    test::require(ggufRouterView.findRouterOverride(0) &&
                  ggufRouterView.residentBytes() <= ggufRouterSource->estimatedResidentBytes(),
                  "GGUF Q8_0 full router was not decoded and admitted");
    const std::array ggufRouterRange{ops::MoeAdapterRange{&ggufRouterView, 0, 32}};
    metal::CommandGraph ggufRouterGraph;
    ops::MoE::addRoutes(ggufRouterGraph, prefillInput, baseRouter, scalarGate, metal::MetalBuffer{},
                        prefillScores, prefillSelected, prefillRouting, 32, routerShape,
                        ops::FloatTile::NeuralAccelerator, 0, ggufRouterRange);
    test::require(ggufRouterGraph.dispatches().size() == 2,
                  "GGUF full router unnecessarily projected the installed base");
    static_cast<void>(backend.submitCommandAsync(ggufRouterGraph.dispatches()).wait());
    for (uint32_t row : {0u, 31u})
      for (uint32_t expert = 0; expert < 8; ++expert)
        test::require(prefillScoreValues[row * routerShape.routerWidth() + expert] == float(20 + expert),
                      "GGUF Q8_0 full router changed its decoded score");
    std::cout << "PEFT F16 and GGUF Q8_0 full routers, mixed-row Metal routing PASS\n";

    const test::TemporaryDirectory scalarGateDirectory("splash-peft-scalar-gate");
    test::writeFile(scalarGateDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(scalarGateDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["mlp.shared_expert_gate"],"r":1,"lora_alpha":1})");
    const std::string scalarGateHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.shared_expert_gate.modules_to_save.default.weight":{"dtype":"F16","shape":[1,256],"data_offsets":[0,512]}})";
    std::array<uint16_t, 256> savedScalarGate{};
    const __fp16 twoHalf = __fp16(2);
    std::memcpy(&savedScalarGate[0], &twoHalf, sizeof(twoHalf));
    std::vector<uint8_t> scalarGateFile(sizeof(uint64_t) + scalarGateHeader.size() + 512);
    const uint64_t scalarGateHeaderBytes = scalarGateHeader.size();
    std::memcpy(scalarGateFile.data(), &scalarGateHeaderBytes, sizeof(scalarGateHeaderBytes));
    std::memcpy(scalarGateFile.data() + sizeof(scalarGateHeaderBytes),
                scalarGateHeader.data(), scalarGateHeader.size());
    std::memcpy(scalarGateFile.data() + sizeof(scalarGateHeaderBytes) + scalarGateHeader.size(),
                savedScalarGate.data(), 512);
    test::writeFile(scalarGateDirectory.path() / "adapter_model.safetensors", scalarGateFile);
    auto scalarGateSource = std::make_shared<model::PeftAdapter>(
        scalarGateDirectory.path(), routerTarget, fingerprint);
    bool rejectedIncompleteScalarGate = false;
    try {
      static_cast<void>(model::PeftAdapter(
          scalarGateDirectory.path(), twoRouterLayers, fingerprint));
    } catch (const std::exception &error) {
      rejectedIncompleteScalarGate = std::string(error.what()).find(
          "shared scalar gate is missing selected layer weights") != std::string::npos;
    }
    test::require(rejectedIncompleteScalarGate,
                  "broad shared scalar gate selector accepted a partial MoE layer set");
    model::AdapterExecutionView scalarGateView(backend, scalarGateSource);
    const auto *savedScalar = scalarGateView.findVector({0, model::AdapterVector::SharedScalarGate});
    test::require(savedScalar && *static_cast<const float *>(savedScalar->contents()) == 2.0F &&
                  scalarGateView.residentBytes() <= scalarGateSource->estimatedResidentBytes(),
                  "PEFT saved shared scalar gate was not widened and admitted");
    const std::array scalarGateRange{ops::MoeAdapterRange{&scalarGateView, 1, 2}};
    metal::CommandGraph scalarGateGraph;
    ops::MoE::addRoutes(scalarGateGraph, routerInput, baseRouter, scalarGate, metal::MetalBuffer{}, routerScores,
                        routerSelected, routerRouting, 3, routerShape,
                        ops::FloatTile::Simdgroup, 0, scalarGateRange);
    test::require(scalarGateGraph.dispatches().size() == 4,
                  "mixed scalar gate lost its per-row route selection");
    static_cast<void>(backend.submitCommandAsync(scalarGateGraph.dispatches()).wait());
    const auto *scalarRouteWeights = static_cast<const float *>(routerRouting.contents());
    for (uint32_t row = 0; row < 3; ++row) {
      const float expected = 1.0F / (1.0F + std::exp(row == 1 ? -2.0F : 0.0F));
      test::require(std::abs(scalarRouteWeights[row * 2 + 1] - expected) < 1e-6F,
                    "mixed saved shared scalar gate used the wrong row weight");
    }
    std::cout << "PEFT saved shared scalar gate mixed-row Metal routing PASS\n";

    const test::TemporaryDirectory scalarLoRADirectory("splash-peft-scalar-lora");
    test::writeFile(scalarLoRADirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(scalarLoRADirectory.path() / "adapter_config.json",
        R"({"peft_type":"LORA","target_modules":["mlp.shared_expert_gate"],"modules_to_save":["mlp.shared_expert_gate"],"r":2,"lora_alpha":1})");
    const std::string scalarLoRAHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.shared_expert_gate.modules_to_save.default.weight":{"dtype":"F16","shape":[1,256],"data_offsets":[0,512]},"base_model.model.model.language_model.layers.0.mlp.shared_expert_gate.lora_A.weight":{"dtype":"F32","shape":[2,256],"data_offsets":[512,2560]},"base_model.model.model.language_model.layers.0.mlp.shared_expert_gate.lora_B.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[2560,2568]}})";
    std::vector<uint8_t> scalarLoRAFile(sizeof(uint64_t) + scalarLoRAHeader.size() + 2568, 0);
    const uint64_t scalarLoRAHeaderBytes = scalarLoRAHeader.size();
    std::memcpy(scalarLoRAFile.data(), &scalarLoRAHeaderBytes, sizeof(scalarLoRAHeaderBytes));
    std::memcpy(scalarLoRAFile.data() + sizeof(uint64_t), scalarLoRAHeader.data(), scalarLoRAHeader.size());
    auto *scalarLoRAData = scalarLoRAFile.data() + sizeof(uint64_t) + scalarLoRAHeader.size();
    std::memcpy(scalarLoRAData, savedScalarGate.data(), 512);
    const float a0 = 2.0F, a1 = 4.0F, b0 = 3.0F, b1 = -1.0F;
    std::memcpy(scalarLoRAData + 512, &a0, sizeof(float));
    std::memcpy(scalarLoRAData + 512 + 256 * sizeof(float), &a1, sizeof(float));
    std::memcpy(scalarLoRAData + 2560, &b0, sizeof(float));
    std::memcpy(scalarLoRAData + 2564, &b1, sizeof(float));
    test::writeFile(scalarLoRADirectory.path() / "adapter_model.safetensors", scalarLoRAFile);
    auto scalarLoRASource = std::make_shared<model::PeftAdapter>(
        scalarLoRADirectory.path(), routerTarget, fingerprint);
    model::AdapterExecutionView scalarLoRAView(backend, scalarLoRASource);
    const auto *scalarLoRA = scalarLoRAView.findVector({0, model::AdapterVector::SharedScalarGate});
    test::require(scalarLoRA && *static_cast<const float *>(scalarLoRA->contents()) == 3.0F &&
                  scalarLoRAView.residentBytes() <= scalarLoRASource->estimatedResidentBytes(),
                  "shared scalar LoRA did not apply scaled rank factors to saved weight");
    const std::array scalarLoRARange{ops::MoeAdapterRange{&scalarLoRAView, 1, 2}};
    metal::CommandGraph scalarLoRAGraph;
    ops::MoE::addRoutes(scalarLoRAGraph, routerInput, baseRouter, scalarGate, metal::MetalBuffer{}, routerScores,
                        routerSelected, routerRouting, 3, routerShape,
                        ops::FloatTile::Simdgroup, 0, scalarLoRARange);
    static_cast<void>(backend.submitCommandAsync(scalarLoRAGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 3; ++row) {
      const float expected = 1.0F / (1.0F + std::exp(row == 1 ? -3.0F : 0.0F));
      test::require(std::abs(scalarRouteWeights[row * 2 + 1] - expected) < 1e-6F,
                    "shared scalar LoRA routed the wrong owner or applied correction after sigmoid");
    }

    const test::TemporaryDirectory arrowScalarDirectory("splash-arrow-scalar-gate");
    test::writeFile(arrowScalarDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(arrowScalarDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["mlp.shared_expert_gate"],"r":2,"lora_alpha":1})");
    const std::string arrowScalarHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.shared_expert_gate.lora_A.weight":{"dtype":"F32","shape":[2,256],"data_offsets":[0,2048]},"base_model.model.model.language_model.layers.0.mlp.shared_expert_gate.lora_B.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[2048,2056]}})";
    std::vector<uint8_t> arrowScalarFile(sizeof(uint64_t) + arrowScalarHeader.size() + 2056);
    const uint64_t arrowScalarHeaderBytes = arrowScalarHeader.size();
    std::memcpy(arrowScalarFile.data(), &arrowScalarHeaderBytes, sizeof(uint64_t));
    std::memcpy(arrowScalarFile.data() + sizeof(uint64_t), arrowScalarHeader.data(), arrowScalarHeader.size());
    std::memcpy(arrowScalarFile.data() + sizeof(uint64_t) + arrowScalarHeader.size(), scalarLoRAData + 512, 2056);
    test::writeFile(arrowScalarDirectory.path() / "adapter_model.safetensors", arrowScalarFile);
    auto arrowScalarSource = std::make_shared<model::PeftAdapter>(
        arrowScalarDirectory.path(), routerTarget, fingerprint);
    bool rejectedArrowScalar = false;
    try {
      model::AdapterExecutionView unsupported(backend, {arrowScalarSource}, {}, 1, 1.0F, {}, "scalar-arrow", {});
    } catch (const std::invalid_argument &error) {
      rejectedArrowScalar = std::string(error.what()).find("shared expert scalar gate") != std::string::npos;
    }
    test::require(rejectedArrowScalar, "Arrow silently accepted a shared expert scalar gate update");

    // The decode selector owns its packed rows on the device. Exercise eight
    // permuted lanes, repeated versions and both router forms together.
    const test::TemporaryDirectory laneRouterDirectory("splash-peft-lane-router");
    test::writeFile(laneRouterDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(laneRouterDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["mlp.gate"],"r":1,"lora_alpha":1})");
    const std::string laneRouterHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.gate.lora_A.weight":{"dtype":"F32","shape":[1,256],"data_offsets":[0,1024]},"base_model.model.model.language_model.layers.0.mlp.gate.lora_B.weight":{"dtype":"F32","shape":[8,1],"data_offsets":[1024,1056]}})";
    std::array<float, 264> laneRouterFactors{};
    laneRouterFactors[0] = 1.0F;
    std::fill(laneRouterFactors.begin() + 256, laneRouterFactors.end(), 5.0F);
    std::vector<uint8_t> laneRouterFile(sizeof(uint64_t) + laneRouterHeader.size() + sizeof(laneRouterFactors));
    const uint64_t laneHeaderBytes = laneRouterHeader.size();
    std::memcpy(laneRouterFile.data(), &laneHeaderBytes, sizeof(laneHeaderBytes));
    std::memcpy(laneRouterFile.data() + sizeof(laneHeaderBytes), laneRouterHeader.data(), laneRouterHeader.size());
    std::memcpy(laneRouterFile.data() + sizeof(laneHeaderBytes) + laneRouterHeader.size(),
                laneRouterFactors.data(), sizeof(laneRouterFactors));
    test::writeFile(laneRouterDirectory.path() / "adapter_model.safetensors", laneRouterFile);
    auto laneRouterSource = std::make_shared<model::PeftAdapter>(laneRouterDirectory.path(), routerTarget, fingerprint);
    model::AdapterExecutionView laneRouterView(backend, laneRouterSource);
    test::require(laneRouterView.find({0, model::PeftProjection::Router, 0}) &&
                      laneRouterView.residentBytes() <= laneRouterSource->estimatedResidentBytes(),
                  "router LoRA or its lane workspace was not admitted");
    constexpr uint32_t laneRowCount = 9;
    const auto laneInput = test::sharedBuffer(backend, laneRowCount * 256 * sizeof(uint16_t));
    const auto laneScores = test::sharedBuffer(backend, laneRowCount * SPLASH_MOE_EXPERT_SLOTS * sizeof(float));
    const auto laneSelected = test::sharedBuffer(backend, laneRowCount * 2 * sizeof(uint32_t));
    const auto laneWeights = test::sharedBuffer(backend, laneRowCount * 2 * sizeof(float));
    const auto laneLayout = test::sharedBuffer(backend, 8 * sizeof(SplashLaneRows));
    std::fill_n(static_cast<uint16_t *>(laneInput.contents()), laneRowCount * 256, uint16_t{0});
    for (uint32_t row = 0; row < laneRowCount; ++row)
      static_cast<uint16_t *>(laneInput.contents())[row * 256] = test::floatToBf16(1);
    const std::array<SplashLaneRows, 8> laneRows{{{4, 2}, {0, 1}, {8, 1}, {1, 1},
                                                 {7, 1}, {2, 1}, {6, 1}, {3, 1}}};
    std::memcpy(laneLayout.contents(), laneRows.data(), sizeof(laneRows));
    ops::MoeBuffers laneOwners{};
    laneOwners.lanes = 8;
    laneOwners.laneRows = laneLayout;
    laneOwners.adapterOwners = {nullptr, &fullRouterView, &laneRouterView, &scalarGateView,
                                &fullRouterView, nullptr, &laneRouterView, &scalarGateView};
    metal::CommandGraph laneGraph;
    ops::MoE::addRoutes(laneGraph, laneInput, baseRouter, scalarGate, metal::MetalBuffer{}, laneScores,
                        laneSelected, laneWeights, laneRowCount, routerShape, ops::FloatTile::Simdgroup,
                        0, {}, &laneOwners);
    static_cast<void>(backend.submitCommandAsync(laneGraph.dispatches()).wait());
    const auto *laneScoreValues = static_cast<const float *>(laneScores.contents());
    const auto *laneWeightValues = static_cast<const float *>(laneWeights.contents());
    const auto *laneSelectedValues = static_cast<const uint32_t *>(laneSelected.contents());
    for (uint32_t lane = 0; lane < laneRows.size(); ++lane) {
      for (uint32_t r = 0; r < laneRows[lane].rows; ++r) {
        const uint32_t row = laneRows[lane].first + r;
        const float offset = lane == 1 || lane == 4 ? 20.0F : lane == 2 || lane == 6 ? 6.0F : 1.0F;
        for (uint32_t expert = 0; expert < 8; ++expert)
          test::require(std::abs(laneScoreValues[row * routerShape.routerWidth() + expert] -
                                 (offset + expert)) < 1e-5F,
                        "device-lane router selected the wrong adapter");
        const float expectedScalar = 1.0F / (1.0F + std::exp(lane == 3 || lane == 7 ? -2.0F : 0.0F));
        test::require(laneSelectedValues[row * 2] == 7 && laneSelectedValues[row * 2 + 1] == 8 &&
                          std::abs(laneWeightValues[row * 2 + 1] - expectedScalar) < 1e-6F,
                      "device-lane shared gate or selected experts changed");
      }
    }
    std::cout << "MoE device-lane router and scalar owners PASS\n";
    const auto ggufScalarPath = scalarGateDirectory.path() / "saved-scalar-gate.gguf";
    test::writeFile(ggufScalarPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q8Scalar(8 * 34, 0);
    for (uint32_t block = 0; block < 8; ++block)
      std::memcpy(q8Scalar.data() + block * 34, &oneHalf, sizeof(oneHalf));
    q8Scalar[2] = 4;
    test::writeFile(ggufScalarPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35moe"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate_inp_shexp.weight", {256, 1}, model::ggml::kQ8_0, q8Scalar}}));
    auto ggufScalarSource = std::make_shared<model::PeftAdapter>(
        ggufScalarPath, routerTarget, fingerprint);
    model::AdapterExecutionView ggufScalarView(backend, ggufScalarSource);
    test::require(ggufScalarView.findVector({0, model::AdapterVector::SharedScalarGate}) &&
                  ggufScalarView.residentBytes() <= ggufScalarSource->estimatedResidentBytes(),
                  "GGUF Q8_0 shared scalar gate was not decoded and admitted");
    const std::array ggufScalarRange{ops::MoeAdapterRange{&ggufScalarView, 0, 3}};
    metal::CommandGraph ggufScalarGraph;
    ops::MoE::addRoutes(ggufScalarGraph, routerInput, baseRouter, scalarGate, metal::MetalBuffer{}, routerScores,
                        routerSelected, routerRouting, 3, routerShape,
                        ops::FloatTile::Simdgroup, 0, ggufScalarRange);
    test::require(ggufScalarGraph.dispatches().size() == 2,
                  "all-override shared scalar gate retained an unnecessary selection dispatch");
    static_cast<void>(backend.submitCommandAsync(ggufScalarGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 3; ++row)
      test::require(std::abs(scalarRouteWeights[row * 2 + 1] -
                             1.0F / (1.0F + std::exp(-4.0F))) < 1e-6F,
                    "GGUF Q8_0 shared scalar gate changed its route weight");
    std::cout << "GGUF Q8_0 shared scalar gate all-row Metal routing PASS\n";

    auto indexerTarget = routerTarget;
    indexerTarget.fullAttentionPeriod = 1;
    indexerTarget.hyperConnections = 4;
    indexerTarget.hyperRank = 32;
    indexerTarget.indexerHeads = 2;
    indexerTarget.indexerHeadDimension = 8;
    const test::TemporaryDirectory indexerDirectory("splash-full-qsa-indexer");
    test::writeFile(indexerDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(indexerDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["indexer.q_proj"],"r":1,"lora_alpha":1})");
    const std::string indexerHeader =
        R"({"base_model.model.model.language_model.layers.0.indexer.q_proj.modules_to_save.default.weight":{"dtype":"F16","shape":[16,256],"data_offsets":[0,8192]}})";
    std::vector<uint16_t> indexerQueryValues(16 * 256, 0);
    for (uint32_t output = 0; output < 16; ++output) {
      const __fp16 value = __fp16(10 + output);
      std::memcpy(&indexerQueryValues[output * 256], &value, sizeof(value));
    }
    std::vector<uint8_t> indexerFile(sizeof(uint64_t) + indexerHeader.size() + 8192);
    const uint64_t indexerHeaderBytes = indexerHeader.size();
    std::memcpy(indexerFile.data(), &indexerHeaderBytes, sizeof(indexerHeaderBytes));
    std::memcpy(indexerFile.data() + sizeof(indexerHeaderBytes), indexerHeader.data(), indexerHeader.size());
    std::memcpy(indexerFile.data() + sizeof(indexerHeaderBytes) + indexerHeader.size(),
                indexerQueryValues.data(), 8192);
    test::writeFile(indexerDirectory.path() / "adapter_model.safetensors", indexerFile);
    auto indexerSource = std::make_shared<model::PeftAdapter>(
        indexerDirectory.path(), indexerTarget, fingerprint);
    auto twoIndexerLayers = indexerTarget;
    twoIndexerLayers.layers = 2;
    bool rejectedIncompleteIndexer = false;
    try {
      static_cast<void>(model::PeftAdapter(indexerDirectory.path(), twoIndexerLayers, fingerprint));
    } catch (const std::exception &error) {
      rejectedIncompleteIndexer = std::string(error.what()).find(
          "QSA indexer is missing selected layer weights") != std::string::npos;
    }
    test::require(rejectedIncompleteIndexer,
                  "broad full-indexer selector accepted a partial attention layer set");
    auto bareTarget = indexerTarget;
    bareTarget.attentionWidth = 32;
    bareTarget.attentionGate = false;
    bareTarget.attentionKvHeads = 1;
    bareTarget.attentionHeadDimension = 16;
    for (const bool query : {true, false}) {
      const std::string leaf = query ? "q_proj" : "k_proj";
      for (const unsigned families : {1u, 2u, 3u}) {
        const test::TemporaryDirectory directory("splash-bare-indexed-selector");
        test::writeFile(directory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(directory.path() / "adapter_config.json",
                        "{\"peft_type\":\"LORA\",\"modules_to_save\":[\"" + leaf +
                            "\"],\"r\":1,\"lora_alpha\":1}");
        std::string header = "{";
        uint64_t bytes = 0;
        const auto tensor = [&](std::string_view module, uint32_t rows) {
          if (bytes) header += ',';
          const uint64_t end = bytes + uint64_t{rows} * bareTarget.hiddenSize * sizeof(uint16_t);
          header += "\"base_model.model.model.language_model.layers.0." + std::string(module) + "." +
              leaf + ".modules_to_save.default.weight\":{\"dtype\":\"F16\",\"shape\":[" +
              std::to_string(rows) + "," + std::to_string(bareTarget.hiddenSize) + "],\"data_offsets\":[" +
              std::to_string(bytes) + "," + std::to_string(end) + "]}";
          bytes = end;
        };
        if (families & 1) tensor("self_attn", query ? 32 : 16);
        if (families & 2) tensor("indexer", query ? 16 : 8);
        header += '}';
        const uint64_t headerSize = header.size();
        std::vector<uint8_t> file(sizeof(headerSize) + headerSize + bytes);
        std::memcpy(file.data(), &headerSize, sizeof(headerSize));
        std::memcpy(file.data() + sizeof(headerSize), header.data(), headerSize);
        test::writeFile(directory.path() / "adapter_model.safetensors", file);
        if (families == 3) {
          auto source = std::make_shared<model::PeftAdapter>(directory.path(), bareTarget, fingerprint);
          model::AdapterExecutionView view(backend, source);
          test::require(view.findAttentionInputOverride(
                            {0, query ? model::PeftProjection::AttentionQ : model::PeftProjection::AttentionK, 0}) &&
                        view.findIndexerOverride(
                            {0, query ? model::PeftProjection::QsaQuery : model::PeftProjection::QsaKey, 0}),
                        "bare " + leaf + " did not prepare both replacement families");
        } else {
          const std::string_view missing = families == 1 ? "indexer without a saved full weight" :
              "attention input without a saved full weight";
          bool rejected = false;
          try {
            static_cast<void>(model::PeftAdapter(directory.path(), bareTarget, fingerprint));
          } catch (const std::exception &error) {
            rejected = std::string_view(error.what()).find(missing) != std::string_view::npos;
          }
          test::require(rejected, "bare " + leaf + " did not reject the missing " + std::string(missing));
        }
      }
    }
    model::AdapterExecutionView indexerView(backend, indexerSource);
    const ops::QuantizedSegment *savedQuery = indexerView.findIndexerOverride(
        {0, model::PeftProjection::QsaQuery, 0});
    test::require(savedQuery && savedQuery->formatId == ops::QuantizedSegment::kFloat32 &&
                  indexerView.residentBytes() <= indexerSource->estimatedResidentBytes(),
                  "PEFT F16 full QSA query was not widened and admitted");
    const auto ggufIndexerPath = indexerDirectory.path() / "saved-indexer.gguf";
    test::writeFile(ggufIndexerPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q8Indexer(8 * 8 * 34, 0);
    for (uint32_t output = 0; output < 8; ++output) {
      for (uint32_t block = 0; block < 8; ++block)
        std::memcpy(q8Indexer.data() + (output * 8 + block) * 34, &oneHalf, sizeof(oneHalf));
      q8Indexer[(output * 8) * 34 + 2] = static_cast<uint8_t>(20 + output);
    }
    test::writeFile(ggufIndexerPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen4exp"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.indexer.k_proj.weight", {256, 8}, model::ggml::kQ8_0, q8Indexer}}));
    auto ggufIndexerSource = std::make_shared<model::PeftAdapter>(
        ggufIndexerPath, indexerTarget, fingerprint);
    model::AdapterExecutionView ggufIndexerView(backend, ggufIndexerSource);
    const ops::QuantizedSegment *savedKey = ggufIndexerView.findIndexerOverride(
        {0, model::PeftProjection::QsaKey, 0});
    test::require(savedKey && savedKey->formatId == ops::QuantizedSegment::kFloat32 &&
                  ggufIndexerView.residentBytes() <= ggufIndexerSource->estimatedResidentBytes(),
                  "GGUF Q8_0 full QSA key was not decoded and admitted");
    const auto indexerInput = test::sharedBuffer(backend, 3 * 256 * sizeof(uint16_t));
    const auto indexerQueryOutput = test::sharedBuffer(backend, 3 * 16 * sizeof(float));
    const auto indexerKeyOutput = test::sharedBuffer(backend, 3 * 8 * sizeof(float));
    std::fill_n(static_cast<uint16_t *>(indexerInput.contents()), 3 * 256, uint16_t{0});
    std::fill_n(static_cast<float *>(indexerQueryOutput.contents()), 3 * 16, -99.0F);
    std::fill_n(static_cast<float *>(indexerKeyOutput.contents()), 3 * 8, -99.0F);
    static_cast<uint16_t *>(indexerInput.contents())[256] = test::floatToBf16(1);
    const std::array<ops::FloatProjection, 2> savedIndexerProjections{
        ops::FloatProjection{savedQuery, indexerQueryOutput, 16, 0, ops::FloatTile::Simdgroup},
        ops::FloatProjection{savedKey, indexerKeyOutput, 8, 0, ops::FloatTile::Simdgroup}};
    metal::CommandGraph indexerGraph;
    ops::addGgufFloat(indexerGraph, indexerInput, savedIndexerProjections,
                      1, ops::FloatOutput::Float32, 1);
    test::require(indexerGraph.dispatches().size() == 1,
                  "saved QSA query and key lost their shared float projection dispatch");
    static_cast<void>(backend.submitCommandAsync(indexerGraph.dispatches()).wait());
    const auto *queryValues = static_cast<const float *>(indexerQueryOutput.contents());
    const auto *keyValues = static_cast<const float *>(indexerKeyOutput.contents());
    for (uint32_t output = 0; output < 16; ++output)
      test::require(queryValues[16 + output] == float(10 + output),
                    "saved PEFT QSA query row differs from its F16 matrix");
    for (uint32_t output = 0; output < 8; ++output)
      test::require(keyValues[8 + output] == float(20 + output),
                    "saved GGUF QSA key row differs from its Q8_0 matrix");
    test::require(queryValues[0] == -99.0F && queryValues[32] == -99.0F &&
                  keyValues[0] == -99.0F && keyValues[16] == -99.0F,
                  "saved QSA projection wrote outside its selected row");
    std::cout << "PEFT F16 and GGUF Q8_0 full QSA indexer row projection PASS\n";

    auto flashProjectionTarget = indexerTarget;
    flashProjectionTarget.hyperRank = 64;
    const test::TemporaryDirectory flashProjectionDirectory("splash-full-flash-projection");
    test::writeFile(flashProjectionDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(flashProjectionDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["attn_hyper_connection.input_mix_weight_down"],"r":1,"lora_alpha":1})");
    const std::string flashProjectionHeader =
        R"({"base_model.model.model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.modules_to_save.default.weight":{"dtype":"F16","shape":[64,1024],"data_offsets":[0,131072]}})";
    std::vector<uint16_t> flashProjectionValues(64 * 1024, 0);
    const __fp16 flashProjectionValue = __fp16(5);
    std::memcpy(flashProjectionValues.data(), &flashProjectionValue, 2);
    std::vector<uint8_t> flashProjectionFile(sizeof(uint64_t) + flashProjectionHeader.size() + 131072);
    const uint64_t flashProjectionHeaderBytes = flashProjectionHeader.size();
    std::memcpy(flashProjectionFile.data(), &flashProjectionHeaderBytes, 8);
    std::memcpy(flashProjectionFile.data() + 8, flashProjectionHeader.data(), flashProjectionHeader.size());
    std::memcpy(flashProjectionFile.data() + 8 + flashProjectionHeader.size(),
                flashProjectionValues.data(), 131072);
    test::writeFile(flashProjectionDirectory.path() / "adapter_model.safetensors", flashProjectionFile);
    test::writeFile(flashProjectionDirectory.path() / "adapter_model.bin", std::vector<uint8_t>{});
    auto flashProjectionSource = std::make_shared<model::PeftAdapter>(
        flashProjectionDirectory.path(), flashProjectionTarget, fingerprint);
    model::AdapterExecutionView flashProjectionView(backend, flashProjectionSource);
    const ops::Projection *savedFlashDown = flashProjectionView.findFlashOverride(
        {0, model::PeftProjection::HyperAttentionDown, 0});
    test::require(savedFlashDown && savedFlashDown->outputSize == 64 &&
                  flashProjectionView.residentBytes() <= flashProjectionSource->estimatedResidentBytes(),
                  "PEFT F16 full hyper down was not prepared within admission");
    auto twoFlashLayers = flashProjectionTarget;
    twoFlashLayers.layers = 2;
    bool rejectedPartialFlash = false;
    try {
      static_cast<void>(model::PeftAdapter(flashProjectionDirectory.path(), twoFlashLayers, fingerprint));
    } catch (const std::exception &error) {
      rejectedPartialFlash = std::string(error.what()).find(
          "Flash projection is missing selected layer weights") != std::string::npos;
    }
    test::require(rejectedPartialFlash,
                  "broad full-hyper selector accepted a partial layer set");
    const auto flashInput = test::sharedBuffer(backend, 1024 * sizeof(uint16_t));
    const auto flashOutput = test::sharedBuffer(backend, 64 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(flashInput.contents()), 1024, uint16_t{0});
    static_cast<uint16_t *>(flashInput.contents())[0] = test::floatToBf16(1);
    metal::CommandGraph flashProjectionGraph;
    ops::addGgufFloat(flashProjectionGraph, flashInput,
                      savedFlashDown->blocks().segments.front(), flashOutput,
                      1, 64, 0, ops::FloatOutput::BFloat16, ops::FloatTile::Simdgroup);
    static_cast<void>(backend.submitCommandAsync(flashProjectionGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(flashOutput.contents())[0] == test::floatToBf16(5),
                  "PEFT full hyper down projection changed its saved value");
    const auto ggufFlashPath = flashProjectionDirectory.path() / "saved-hyper-q4k.gguf";
    test::writeFile(ggufFlashPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q4Hyper(64 * 576, 0);
    test::writeFile(ggufFlashPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen4exp"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.hc_attn_down.weight", {1024, 64}, 12, q4Hyper}}));
    auto ggufFlashSource = std::make_shared<model::PeftAdapter>(
        ggufFlashPath, flashProjectionTarget, fingerprint);
    model::AdapterExecutionView ggufFlashView(backend, ggufFlashSource);
    const ops::Projection *savedQ4Hyper = ggufFlashView.findFlashOverride(
        {0, model::PeftProjection::HyperAttentionDown, 0});
    test::require(savedQ4Hyper && savedQ4Hyper->blocks().segments.front().formatId == GGUF_FMT_Q4K &&
                  ggufFlashView.residentBytes() <= ggufFlashSource->estimatedResidentBytes(),
                  "GGUF Q4_K full hyper down was not kept packed within admission");
    std::cout << "PEFT F16 and GGUF Q4_K full Flash hyper projection PASS\n";
    auto pleProjectionTarget = flashProjectionTarget;
    pleProjectionTarget.fullAttentionPeriod = 2;
    pleProjectionTarget.pleLayer = 0;
    pleProjectionTarget.pleNgram = 2;
    pleProjectionTarget.pleHeadsPerNgram = 1;
    pleProjectionTarget.pleHeadDimension = 64;
    const test::TemporaryDirectory pleProjectionDirectory("splash-full-ple-projection");
    test::writeFile(pleProjectionDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(pleProjectionDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["ple.key_proj"],"r":1,"lora_alpha":1})");
    const std::string pleProjectionHeader =
        R"({"base_model.model.model.language_model.layers.0.ple.key_proj.modules_to_save.default.weight":{"dtype":"F16","shape":[1024,64],"data_offsets":[0,131072]}})";
    std::vector<uint8_t> pleProjectionFile(sizeof(uint64_t) + pleProjectionHeader.size() + 131072, 0);
    const uint64_t pleProjectionHeaderBytes = pleProjectionHeader.size();
    std::memcpy(pleProjectionFile.data(), &pleProjectionHeaderBytes, 8);
    std::memcpy(pleProjectionFile.data() + 8, pleProjectionHeader.data(), pleProjectionHeader.size());
    test::writeFile(pleProjectionDirectory.path() / "adapter_model.safetensors", pleProjectionFile);
    auto pleProjectionSource = std::make_shared<model::PeftAdapter>(
        pleProjectionDirectory.path(), pleProjectionTarget, fingerprint);
    model::AdapterExecutionView pleProjectionView(backend, pleProjectionSource);
    const ops::Projection *savedPleKey = pleProjectionView.findFlashOverride(
        {0, model::PeftProjection::PleKey, 0});
    test::require(savedPleKey && savedPleKey->inputSize == 64 && savedPleKey->outputSize == 1024 &&
                  pleProjectionView.residentBytes() <= pleProjectionSource->estimatedResidentBytes(),
                  "PEFT full PLE key projection was not prepared within admission");
    std::cout << "PEFT F16 full PLE key projection preparation PASS\n";

    model::QwenTargetDimensions denseTarget;
    denseTarget.layers = 1;
    denseTarget.hiddenSize = 256;
    denseTarget.intermediateSize = 8;
    const test::TemporaryDirectory denseDirectory("splash-full-dense-ffn");
    test::writeFile(denseDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(denseDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["mlp.gate_proj"],"r":1,"lora_alpha":1})");
    const std::string denseHeader =
        R"({"base_model.model.model.language_model.layers.0.mlp.gate_proj.modules_to_save.default.weight":{"dtype":"F16","shape":[8,256],"data_offsets":[0,4096]}})";
    std::vector<uint16_t> denseGateValues(8 * 256, 0);
    for (uint32_t output = 0; output < 8; ++output) {
      const __fp16 value = __fp16(10 + output);
      std::memcpy(&denseGateValues[output * 256], &value, sizeof(value));
    }
    std::vector<uint8_t> denseFile(sizeof(uint64_t) + denseHeader.size() + 4096);
    const uint64_t denseHeaderBytes = denseHeader.size();
    std::memcpy(denseFile.data(), &denseHeaderBytes, sizeof(denseHeaderBytes));
    std::memcpy(denseFile.data() + sizeof(denseHeaderBytes), denseHeader.data(), denseHeader.size());
    std::memcpy(denseFile.data() + sizeof(denseHeaderBytes) + denseHeader.size(),
                denseGateValues.data(), 4096);
    test::writeFile(denseDirectory.path() / "adapter_model.safetensors", denseFile);
    auto denseSource = std::make_shared<model::PeftAdapter>(denseDirectory.path(), denseTarget, fingerprint);
    model::AdapterExecutionView denseView(backend, denseSource);
    const ops::Projection *savedGate = denseView.findDenseOverride(
        {0, model::PeftProjection::DenseGate, 0});
    test::require(savedGate && denseView.hasDenseLayers() &&
                  denseView.residentBytes() <= denseSource->estimatedResidentBytes(),
                  "PEFT F16 full dense gate was not prepared or admitted");
    auto twoDenseLayers = denseTarget;
    twoDenseLayers.layers = 2;
    bool rejectedIncompleteDense = false;
    try {
      static_cast<void>(model::PeftAdapter(denseDirectory.path(), twoDenseLayers, fingerprint));
    } catch (const std::exception &error) {
      rejectedIncompleteDense = std::string(error.what()).find(
          "dense FFN is missing selected layer weights") != std::string::npos;
    }
    test::require(rejectedIncompleteDense, "broad full-dense selector accepted a partial layer set");
    const auto ggufDensePath = denseDirectory.path() / "saved-dense.gguf";
    test::writeFile(ggufDensePath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q8Dense(8 * 8 * 34, 0);
    for (uint32_t output = 0; output < 8; ++output) {
      for (uint32_t block = 0; block < 8; ++block)
        std::memcpy(q8Dense.data() + (output * 8 + block) * 34, &oneHalf, sizeof(oneHalf));
      q8Dense[(output * 8) * 34 + 2] = static_cast<uint8_t>(20 + output);
    }
    test::writeFile(ggufDensePath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_up.weight", {256, 8}, model::ggml::kQ8_0, q8Dense}}));
    auto ggufDenseSource = std::make_shared<model::PeftAdapter>(ggufDensePath, denseTarget, fingerprint);
    model::AdapterExecutionView ggufDenseView(backend, ggufDenseSource);
    const ops::Projection *denseSavedUp = ggufDenseView.findDenseOverride(
        {0, model::PeftProjection::DenseUp, 0});
    test::require(denseSavedUp &&
                  denseSavedUp->blocks().segments.front().formatId == GGUF_FMT_Q80 &&
                  ggufDenseView.residentBytes() <= ggufDenseSource->estimatedResidentBytes(),
                  "GGUF Q8_0 full dense up lost its packed format or admission");
    const auto denseInput = test::sharedBuffer(backend, 3 * 256 * sizeof(uint16_t));
    const auto denseGateOutput = test::sharedBuffer(backend, 3 * 8 * sizeof(uint16_t));
    const auto denseUpOutput = test::sharedBuffer(backend, 3 * 8 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(denseInput.contents()), 3 * 256, uint16_t{0});
    static_cast<uint16_t *>(denseInput.contents())[256] = test::floatToBf16(1);
    const std::array<ops::FloatProjection, 2> savedDenseProjections{
        ops::FloatProjection{&savedGate->blocks().segments.front(), denseGateOutput, 8, 0,
                             ops::FloatTile::Simdgroup},
        ops::FloatProjection{&denseSavedUp->blocks().segments.front(), denseUpOutput, 8, 0,
                             ops::FloatTile::Simdgroup}};
    metal::CommandGraph denseGraph;
    ops::addGgufFloat(denseGraph, denseInput, savedDenseProjections,
                      1, ops::FloatOutput::BFloat16, 1);
    static_cast<void>(backend.submitCommandAsync(denseGraph.dispatches()).wait());
    for (uint32_t output = 0; output < 8; ++output) {
      test::require(static_cast<uint16_t *>(denseGateOutput.contents())[8 + output] ==
                        test::floatToBf16(float(10 + output)),
                    "PEFT full dense gate changed its selected row");
      test::require(static_cast<uint16_t *>(denseUpOutput.contents())[8 + output] ==
                        test::floatToBf16(float(20 + output)),
                    "GGUF full dense up changed its selected row");
    }
    const auto denseResidual = test::sharedBuffer(backend, 3 * 8 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(denseResidual.contents()), 3 * 8, test::floatToBf16(2));
    metal::CommandGraph denseResidualGraph;
    ops::addLoRAResidual(denseResidualGraph, denseUpOutput, denseResidual, 3 * 8);
    static_cast<void>(backend.submitCommandAsync(denseResidualGraph.dispatches()).wait());
    for (uint32_t output = 0; output < 8; ++output)
      test::require(static_cast<uint16_t *>(denseUpOutput.contents())[8 + output] ==
                        test::floatToBf16(float(22 + output)),
                    "saved dense down residual changed its projected row");
    std::cout << "PEFT F16 and GGUF Q8_0 full dense FFN projection PASS\n";
    const auto ggufQ4DensePath = denseDirectory.path() / "saved-dense-q4k.gguf";
    test::writeFile(ggufQ4DensePath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q4Dense(8 * 144, 0);
    test::writeFile(ggufQ4DensePath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ffn_gate.weight", {256, 8}, 12, q4Dense}}));
    auto q4DenseSource = std::make_shared<model::PeftAdapter>(ggufQ4DensePath, denseTarget, fingerprint);
    model::AdapterExecutionView q4DenseView(backend, q4DenseSource);
    const ops::Projection *q4DenseGate = q4DenseView.findDenseOverride(
        {0, model::PeftProjection::DenseGate, 0});
    test::require(q4DenseGate && q4DenseGate->blocks().segments.front().formatId == GGUF_FMT_Q4K &&
                  q4DenseView.residentBytes() <= q4DenseSource->estimatedResidentBytes(),
                  "GGUF Q4_K full dense gate was not kept packed within admission");
    metal::CommandGraph q4DenseGraph;
    ops::addGgufFloat(q4DenseGraph, denseInput, q4DenseGate->blocks().segments.front(),
                      denseGateOutput, 1, 8, 0, ops::FloatOutput::BFloat16,
                      ops::FloatTile::Simdgroup, 1);
    static_cast<void>(backend.submitCommandAsync(q4DenseGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(denseGateOutput.contents())[8] == 0,
                  "GGUF Q4_K full dense gate changed a zero packed row");
    const auto realisticQ4 = test::sharedBuffer(backend, 64 * 144);
    std::fill_n(static_cast<uint8_t *>(realisticQ4.contents()), 64 * 144, uint8_t{0});
    const ops::Projection realisticDense(64, 256, ops::BlockWeights{{
        ops::QuantizedSegment::rows(GGUF_FMT_Q4K, 64, 256, realisticQ4)}});
    const ops::Linear denseLinear(backend.capabilities(), ops::Int8Activations::Off,
                                  ops::StepKind::Prefill);
    const ops::LinearPlan densePlan = denseLinear.plan(realisticDense, 1,
        ops::LinearEpilogue::None);
    const auto densePlanInput = test::sharedBuffer(backend,
        uint64_t{densePlan.storageRows()} * 256 * sizeof(uint16_t));
    const auto densePlanOutput = test::sharedBuffer(backend,
        uint64_t{densePlan.storageRows()} * 64 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(densePlanInput.contents()),
                uint64_t{densePlan.storageRows()} * 256, test::floatToBf16(1));
    const ops::LinearScratchSize denseScratchSize = densePlan.scratchSize();
    const ops::LinearScratch denseScratch{
        denseScratchSize.input ? test::sharedBuffer(backend, denseScratchSize.input) : metal::MetalBuffer{},
        denseScratchSize.sums ? test::sharedBuffer(backend, denseScratchSize.sums) : metal::MetalBuffer{},
        denseScratchSize.partials ? test::sharedBuffer(backend, denseScratchSize.partials) : metal::MetalBuffer{},
        denseScratchSize.counters ? test::sharedBuffer(backend, denseScratchSize.counters) : metal::MetalBuffer{}};
    metal::CommandGraph densePlanGraph;
    denseLinear.add(densePlanGraph, {.input = densePlanInput, .output = densePlanOutput, .scratch = denseScratch},
                    realisticDense, densePlan);
    static_cast<void>(backend.submitCommandAsync(densePlanGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(densePlanOutput.contents())[0] == 0,
                  "packed full dense projection failed through the production linear plan");
    std::cout << "GGUF Q4_K full dense FFN BF16 projection PASS\n";

    auto attentionOutputTarget = denseTarget;
    attentionOutputTarget.fullAttentionPeriod = 1;
    attentionOutputTarget.attentionWidth = 256;
    const test::TemporaryDirectory attentionOutputDirectory("splash-full-attention-output");
    test::writeFile(attentionOutputDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(attentionOutputDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["self_attn.o_proj"],"r":1,"lora_alpha":1})");
    const std::string attentionOutputHeader =
        R"({"base_model.model.model.language_model.layers.0.self_attn.o_proj.modules_to_save.default.weight":{"dtype":"F16","shape":[256,256],"data_offsets":[0,131072]}})";
    std::vector<uint16_t> attentionOutputValues(256 * 256, 0);
    const __fp16 savedOutputValue = __fp16(10);
    std::memcpy(attentionOutputValues.data(), &savedOutputValue, sizeof(savedOutputValue));
    std::vector<uint8_t> attentionOutputFile(sizeof(uint64_t) + attentionOutputHeader.size() + 131072);
    const uint64_t attentionOutputHeaderBytes = attentionOutputHeader.size();
    std::memcpy(attentionOutputFile.data(), &attentionOutputHeaderBytes,
                sizeof(attentionOutputHeaderBytes));
    std::memcpy(attentionOutputFile.data() + sizeof(attentionOutputHeaderBytes),
                attentionOutputHeader.data(), attentionOutputHeader.size());
    std::memcpy(attentionOutputFile.data() + sizeof(attentionOutputHeaderBytes) +
                attentionOutputHeader.size(), attentionOutputValues.data(), 131072);
    test::writeFile(attentionOutputDirectory.path() / "adapter_model.safetensors", attentionOutputFile);
    auto attentionOutputSource = std::make_shared<model::PeftAdapter>(
        attentionOutputDirectory.path(), attentionOutputTarget, fingerprint);
    model::AdapterExecutionView attentionOutputView(backend, attentionOutputSource);
    const ops::Projection *savedAttentionOutput = attentionOutputView.findOutputOverride(
        {0, model::PeftProjection::AttentionOutput, 0});
    test::require(savedAttentionOutput &&
                  attentionOutputView.residentBytes() <= attentionOutputSource->estimatedResidentBytes(),
                  "PEFT F16 full attention output was not prepared within admission");
    auto twoAttentionLayers = attentionOutputTarget;
    twoAttentionLayers.layers = 2;
    bool rejectedIncompleteOutput = false;
    try {
      static_cast<void>(model::PeftAdapter(attentionOutputDirectory.path(),
                                           twoAttentionLayers, fingerprint));
    } catch (const std::exception &error) {
      rejectedIncompleteOutput = std::string(error.what()).find(
          "attention output is missing selected layer weights") != std::string::npos;
    }
    test::require(rejectedIncompleteOutput,
                  "broad full-attention-output selector accepted a partial layer set");
    const ops::Linear outputLinear(backend.capabilities(), ops::Int8Activations::Off,
                                  ops::StepKind::Prefill);
    const ops::LinearPlan savedOutputPlan = outputLinear.plan(
        *savedAttentionOutput, 1, ops::LinearEpilogue::None);
    const auto savedOutputInput = test::sharedBuffer(backend,
        uint64_t{savedOutputPlan.storageRows()} * 256 * sizeof(uint16_t));
    const auto savedOutputRows = test::sharedBuffer(backend,
        uint64_t{savedOutputPlan.storageRows()} * 256 * sizeof(uint16_t));
    const auto savedOutputResidual = test::sharedBuffer(backend,
        uint64_t{savedOutputPlan.storageRows()} * 256 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(savedOutputInput.contents()),
                uint64_t{savedOutputPlan.storageRows()} * 256, uint16_t{0});
    std::fill_n(static_cast<uint16_t *>(savedOutputResidual.contents()),
                uint64_t{savedOutputPlan.storageRows()} * 256, test::floatToBf16(2));
    static_cast<uint16_t *>(savedOutputInput.contents())[0] = test::floatToBf16(1);
    const ops::LinearScratchSize outputScratchSize = savedOutputPlan.scratchSize();
    const ops::LinearScratch outputScratch{
        outputScratchSize.input ? test::sharedBuffer(backend, outputScratchSize.input) : metal::MetalBuffer{},
        outputScratchSize.sums ? test::sharedBuffer(backend, outputScratchSize.sums) : metal::MetalBuffer{},
        outputScratchSize.partials ? test::sharedBuffer(backend, outputScratchSize.partials) : metal::MetalBuffer{},
        outputScratchSize.counters ? test::sharedBuffer(backend, outputScratchSize.counters) : metal::MetalBuffer{}};
    metal::CommandGraph fullOutputGraph;
    outputLinear.add(fullOutputGraph, {.input = savedOutputInput, .output = savedOutputRows, .scratch = outputScratch},
                     *savedAttentionOutput, savedOutputPlan);
    ops::addLoRAResidual(fullOutputGraph, savedOutputRows, savedOutputResidual, 256);
    static_cast<void>(backend.submitCommandAsync(fullOutputGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(savedOutputRows.contents())[0] == test::floatToBf16(12) &&
                  static_cast<const uint16_t *>(savedOutputRows.contents())[1] == test::floatToBf16(2),
                  "saved PEFT attention output did not add its residual after projection");
    std::cout << "PEFT F16 full attention output projection and residual PASS\n";
    const auto ggufAttentionOutputPath = attentionOutputDirectory.path() / "saved-output-q4k.gguf";
    test::writeFile(ggufAttentionOutputPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q4AttentionOutput(256 * 144, 0);
    test::writeFile(ggufAttentionOutputPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.attn_output.weight", {256, 256}, 12, q4AttentionOutput}}));
    auto q4AttentionOutputSource = std::make_shared<model::PeftAdapter>(
        ggufAttentionOutputPath, attentionOutputTarget, fingerprint);
    model::AdapterExecutionView q4AttentionOutputView(backend, q4AttentionOutputSource);
    const ops::Projection *savedQ4AttentionOutput = q4AttentionOutputView.findOutputOverride(
        {0, model::PeftProjection::AttentionOutput, 0});
    test::require(savedQ4AttentionOutput &&
                  savedQ4AttentionOutput->blocks().segments.front().formatId == GGUF_FMT_Q4K &&
                  q4AttentionOutputView.residentBytes() <= q4AttentionOutputSource->estimatedResidentBytes(),
                  "GGUF Q4_K full attention output was not kept packed within admission");
    metal::CommandGraph q4AttentionOutputGraph;
    ops::addGgufFloat(q4AttentionOutputGraph, savedOutputInput,
                      savedQ4AttentionOutput->blocks().segments.front(), savedOutputRows,
                      1, 256, 0, ops::FloatOutput::BFloat16, ops::FloatTile::Simdgroup);
    static_cast<void>(backend.submitCommandAsync(q4AttentionOutputGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(savedOutputRows.contents())[0] == 0,
                  "GGUF Q4_K full attention output changed a zero packed row");
    std::cout << "GGUF Q4_K full attention output projection PASS\n";

    auto gdnOutputTarget = attentionOutputTarget;
    gdnOutputTarget.fullAttentionPeriod = 0;
    gdnOutputTarget.gdnValueHeads = 4;
    gdnOutputTarget.gdnKeyHeads = 2;
    gdnOutputTarget.gdnHeadDimension = 64;
    const test::TemporaryDirectory gdnOutputDirectory("splash-full-gdn-output");
    test::writeFile(gdnOutputDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(gdnOutputDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["linear_attn.out_proj"],"r":1,"lora_alpha":1})");
    const std::string gdnOutputHeader =
        R"({"base_model.model.model.language_model.layers.0.linear_attn.out_proj.modules_to_save.default.weight":{"dtype":"F16","shape":[256,256],"data_offsets":[0,131072]}})";
    std::vector<uint16_t> gdnOutputValues(256 * 256, 0);
    for (uint32_t head = 0; head < 4; ++head) {
      const __fp16 value = __fp16(head + 1);
      std::memcpy(&gdnOutputValues[head * 64], &value, sizeof(value));
    }
    std::vector<uint8_t> gdnOutputFile(sizeof(uint64_t) + gdnOutputHeader.size() + 131072);
    const uint64_t gdnOutputHeaderBytes = gdnOutputHeader.size();
    std::memcpy(gdnOutputFile.data(), &gdnOutputHeaderBytes, sizeof(gdnOutputHeaderBytes));
    std::memcpy(gdnOutputFile.data() + sizeof(gdnOutputHeaderBytes),
                gdnOutputHeader.data(), gdnOutputHeader.size());
    std::memcpy(gdnOutputFile.data() + sizeof(gdnOutputHeaderBytes) + gdnOutputHeader.size(),
                gdnOutputValues.data(), 131072);
    test::writeFile(gdnOutputDirectory.path() / "adapter_model.safetensors", gdnOutputFile);
    model::Qwen3_8Weights tiledGdnWeights;
    tiledGdnWeights.layers.resize(1);
    model::QwenGdnWeights tiledGdn;
    tiledGdn.outputHeadOrder = ops::GdnHeadOrder::Tiled;
    tiledGdnWeights.layers[0].mixer = std::move(tiledGdn);
    model::LoadedModel tiledGdnBase;
    tiledGdnBase.target = std::move(tiledGdnWeights);
    auto gdnOutputSource = std::make_shared<model::PeftAdapter>(
        gdnOutputDirectory.path(), gdnOutputTarget, fingerprint);
    model::AdapterExecutionView gdnOutputView(backend, gdnOutputSource, &tiledGdnBase);
    const ops::Projection *savedGdnOutput = gdnOutputView.findOutputOverride(
        {0, model::PeftProjection::GdnOutput, 0});
    test::require(savedGdnOutput &&
                  gdnOutputView.residentBytes() <= gdnOutputSource->estimatedResidentBytes(),
                  "PEFT F16 full GDN output was not prepared within admission");
    const auto *physicalGdn = static_cast<const float *>(
        savedGdnOutput->blocks().segments.front().plane0.contents());
    test::require(physicalGdn[0] == 1 && physicalGdn[64] == 3 &&
                  physicalGdn[128] == 2 && physicalGdn[192] == 4,
                  "PEFT full GDN output did not map grouped columns to tiled heads");
    const auto gdnOutputInput = test::sharedBuffer(backend, 256 * sizeof(uint16_t));
    const auto gdnOutputResult = test::sharedBuffer(backend, 256 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(gdnOutputInput.contents()), 256, uint16_t{0});
    static_cast<uint16_t *>(gdnOutputInput.contents())[64] = test::floatToBf16(1);
    metal::CommandGraph gdnOutputGraph;
    ops::addGgufFloat(gdnOutputGraph, gdnOutputInput,
                      savedGdnOutput->blocks().segments.front(), gdnOutputResult,
                      1, 256, 0, ops::FloatOutput::BFloat16, ops::FloatTile::Simdgroup);
    static_cast<void>(backend.submitCommandAsync(gdnOutputGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(gdnOutputResult.contents())[0] ==
                      test::floatToBf16(3),
                  "PEFT full GDN output changed its physical head projection");
    {
      const std::array<uint32_t, 1> capture{0};
      model::QwenTargetGeometry geometry(gdnOutputTarget, capture);
      geometry.kvLayout.attentionLayers = 1;
      geometry.kvLayout.kvHeads = gdnOutputTarget.attentionKvHeads;
      geometry.kvLayout.headDimension = gdnOutputTarget.attentionHeadDimension;
      geometry.prefillProjections.push_back({256, 256});
      geometry.decodeProjections.push_back({256, 256});
      geometry.gateUpProjections.push_back({256, 256});
      model::QwenTargetWeightsBase weights;
      ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
      DensePrefillHarness target(weights, geometry, backend, plans);
      const auto zero = test::sharedBuffer(backend, 256 * 256 * sizeof(float));
      std::fill_n(static_cast<float *>(zero.contents()), 256 * 256, 0.0F);
      const ops::Projection base(256, 256, ops::BlockWeights{{ops::QuantizedSegment::floats(256, 256, zero)}});
      auto layout = test::sharedBuffer(backend, 2 * sizeof(SplashLaneRows));
      auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
      laneRows[0] = {0, 1}; laneRows[1] = {1, 2};
      std::array<model::QwenTargetPrefillSequence, 2> owners{};
      owners[1].request.adapter = &gdnOutputView;
      model::QwenTargetDecodeBuffers decode;
      decode.step = {2, 3, 2};
      model::QwenTargetPrefillBuffers buffers;
      buffers.laneRows = layout;
      const auto size = plans.decodeLinear().scratchSize(base.shape(), 3);
      const auto allocate = [&](uint64_t bytes) { return bytes ? test::sharedBuffer(backend, bytes) : metal::MetalBuffer{}; };
      buffers.linearScratch = {allocate(size.input), allocate(size.sums), allocate(size.partials),
                               allocate(size.counters), allocate(size.rotated)};
      auto input = test::sharedBuffer(backend, 128 * 256 * sizeof(uint16_t));
      auto output = test::sharedBuffer(backend, 128 * 256 * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(input.contents()), 128 * 256, uint16_t{0});
      for (uint32_t row = 0; row < 3; ++row)
        static_cast<uint16_t *>(input.contents())[row * 256 + 64] = test::floatToBf16(float(row + 1));
      metal::CommandGraph graph;
      target.decodeSavedGdnOutput(graph, buffers, owners, decode, base, input, output);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *actual = static_cast<const uint16_t *>(output.contents());
      for (uint32_t row = 0; row < 3; ++row)
        test::require(actual[row * 256] == test::floatToBf16(row ? 3.0F * float(row + 1) : 0.0F),
                      "saved GDN output used the wrong physical head order");
    }
    {
      constexpr uint32_t width = 256, rows = 4, storageRows = 256;
      const std::array<uint32_t, 1> capture{0};
      model::QwenTargetGeometry geometry(gdnOutputTarget, capture);
      geometry.kvLayout.attentionLayers = 1;
      geometry.kvLayout.kvHeads = gdnOutputTarget.attentionKvHeads;
      geometry.kvLayout.headDimension = gdnOutputTarget.attentionHeadDimension;
      geometry.prefillProjections.push_back({width, width});
      geometry.decodeProjections.push_back({width, width});
      geometry.gateUpProjections.push_back({width, width});
      model::QwenTargetWeightsBase weights;
      ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
      DensePrefillHarness target(weights, geometry, backend, plans);
      auto baseWeights = test::sharedBuffer(backend, width * width * sizeof(float));
      std::fill_n(static_cast<float *>(baseWeights.contents()), width * width, 0.0F);
      static_cast<float *>(baseWeights.contents())[0] = 5.0F;
      const ops::Projection base(width, width,
          ops::BlockWeights{{ops::QuantizedSegment::floats(width, width, baseWeights)}});
      const auto size = plans.linear().scratchSize(base.shape(), storageRows);
      const auto allocate = [&](uint64_t bytes) {
        return bytes ? test::sharedBuffer(backend, bytes) : metal::MetalBuffer{};
      };
      model::QwenTargetPrefillBuffers buffers;
      buffers.linearScratch = {allocate(size.input), allocate(size.sums), allocate(size.partials),
                               allocate(size.counters), allocate(size.rotated)};
      if (buffers.linearScratch.counters)
        std::memset(buffers.linearScratch.counters.contents(), 0, size.counters);
      auto input = test::sharedBuffer(backend, storageRows * width * sizeof(uint16_t));
      auto output = test::sharedBuffer(backend, storageRows * width * sizeof(float));
      std::fill_n(static_cast<uint16_t *>(input.contents()), storageRows * width, uint16_t{0});
      for (uint32_t row = 0; row < rows; ++row) {
        auto *values = static_cast<uint16_t *>(input.contents()) + row * width;
        values[0] = values[64] = test::floatToBf16(float(row + 1));
      }
      const auto verify = [&](model::PeftProjection kind, const model::AdapterExecutionView &view,
                              float savedFactor, bool mixed) {
        std::array<model::QwenTargetPrefillSequence, 2> owners{};
        owners[0].rowBegin = 0; owners[0].rows = 2;
        owners[1].rowBegin = 2; owners[1].rows = 2;
        owners[0].request.adapter = mixed ? nullptr : &view;
        owners[1].request.adapter = &view;
        std::fill_n(static_cast<float *>(output.contents()), storageRows * width, -99.0F);
        metal::CommandGraph graph;
        target.mixerOutputFloat(graph, buffers, owners, rows, kind, base, input, output);
        test::require(graph.dispatches().size() == (mixed ? 6 : 1),
                      "FP32 mixer output dispatched an extra projection or lost its direct path");
        static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
        const auto *actual = static_cast<const float *>(output.contents());
        for (uint32_t row = 0; row < rows; ++row) {
          const float factor = mixed && row < 2 ? 5.0F : savedFactor;
          test::require(std::abs(actual[row * width] - factor * float(row + 1)) < 0.01F,
                        "FP32 mixer output selected the wrong physical row or weight");
          test::require(std::abs(actual[row * width + 1]) < 0.01F,
                        "FP32 mixer output changed an unrelated column");
        }
        test::require(actual[rows * width] == -99.0F, "FP32 mixer output changed an unused row");
      };
      for (bool mixed : {false, true}) {
        verify(model::PeftProjection::AttentionOutput, attentionOutputView, 10.0F, mixed);
        verify(model::PeftProjection::GdnOutput, gdnOutputView, 4.0F, mixed);
      }
      std::cout << "FP32 mixer output replacement: attention and GDN homogeneous and mixed PASS\n";
    }
    std::cout << "PEFT F16 full GDN output tiled-head projection PASS\n";
    {
      // GGUF's output A already uses physical tiled columns, unlike PEFT.
      const auto factorPath = gdnOutputDirectory.path() / "factor-gdn-output.gguf";
      const auto fullPath = gdnOutputDirectory.path() / "full-gdn-output.gguf";
      const auto metadata = std::vector{
          test::gguf::stringKey("general.architecture", "qwen35"),
          test::gguf::stringKey("general.type", "adapter"),
          test::gguf::stringKey("adapter.type", "lora"),
          test::gguf::float32Key("adapter.lora.alpha", 1)};
      std::vector<float> a(256, 0), b(256, 0), full(256 * 256, 0);
      a[64] = b[0] = full[64] = 1;
      const auto bytes = [](const std::vector<float> &values) {
        test::gguf::Bytes result(values.size() * sizeof(float));
        std::memcpy(result.data(), values.data(), result.size());
        return result;
      };
      for (const auto &path : {factorPath, fullPath})
        test::writeFile(path.string() + ".splash-base.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(factorPath, test::gguf::file(metadata,
          {{"blk.0.ssm_out.weight.lora_a", {256, 1}, model::ggml::kF32, bytes(a)},
           {"blk.0.ssm_out.weight.lora_b", {1, 256}, model::ggml::kF32, bytes(b)}}));
      test::writeFile(fullPath, test::gguf::file(metadata,
          {{"blk.0.ssm_out.weight", {256, 256}, model::ggml::kF32, bytes(full)}}));
      auto factors = std::make_shared<model::PeftAdapter>(factorPath, gdnOutputTarget, fingerprint);
      auto replacement = std::make_shared<model::PeftAdapter>(fullPath, gdnOutputTarget, fingerprint);
      model::AdapterExecutionView factorView(backend, factors), fullView(backend, replacement);
      const auto *fullProjection = fullView.findOutputOverride({0, model::PeftProjection::GdnOutput, 0});
      test::require(fullProjection != nullptr, "GGUF full GDN output missing");
      const std::array<uint32_t, 1> capture{0};
      model::QwenTargetGeometry geometry(gdnOutputTarget, capture);
      geometry.kvLayout.attentionLayers = 1;
      geometry.kvLayout.kvHeads = gdnOutputTarget.attentionKvHeads;
      geometry.kvLayout.headDimension = gdnOutputTarget.attentionHeadDimension;
      geometry.prefillProjections.push_back({256, 256});
      geometry.decodeProjections.push_back({256, 256});
      geometry.gateUpProjections.push_back({256, 256});
      model::QwenTargetWeightsBase weights;
      ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
      DensePrefillHarness target(weights, geometry, backend, plans);
      model::QwenTargetPrefillBuffers buffers;
      std::array<model::QwenTargetPrefillSequence, 1> owners{};
      owners[0].request.adapter = &factorView;
      owners[0].rows = 1;
      auto input = test::sharedBuffer(backend, 256 * sizeof(uint16_t));
      auto factorOutput = test::sharedBuffer(backend, 256 * sizeof(uint16_t));
      auto fullOutput = test::sharedBuffer(backend, 256 * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(input.contents()), 256, uint16_t{0});
      std::fill_n(static_cast<uint16_t *>(factorOutput.contents()), 256, uint16_t{0});
      static_cast<uint16_t *>(input.contents())[64] = test::floatToBf16(1);
      metal::CommandGraph graph;
      target.gdnOutputLoRA(graph, buffers, owners, input, factorOutput);
      ops::addGgufFloat(graph, input, fullProjection->blocks().segments.front(), fullOutput,
                        1, 256, 0, ops::FloatOutput::BFloat16, ops::FloatTile::Simdgroup);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *actual = static_cast<const uint16_t *>(factorOutput.contents());
      const auto *expected = static_cast<const uint16_t *>(fullOutput.contents());
      test::require(expected[0] == test::floatToBf16(1) &&
                    std::equal(actual, actual + 256, expected),
                    "GGUF GDN output factors differ from equivalent full native projection");
    }
    {
      gdnOutputValues[0] = 0x7c00;
      std::memcpy(gdnOutputFile.data() + sizeof(gdnOutputHeaderBytes) + gdnOutputHeader.size(),
                  gdnOutputValues.data(), 131072);
      test::writeFile(gdnOutputDirectory.path() / "adapter_model.safetensors", gdnOutputFile);
      bool rejected = false;
      try {
        auto invalid = std::make_shared<model::PeftAdapter>(gdnOutputDirectory.path(), gdnOutputTarget, fingerprint);
        model::AdapterExecutionView view(backend, invalid, &tiledGdnBase);
      } catch (const std::exception &error) {
        rejected = std::string_view(error.what()).find("non-finite") != std::string_view::npos;
      }
      test::require(rejected, "nonfinite F16 saved GDN output was accepted");
    }
    const auto ggufGdnOutputPath = gdnOutputDirectory.path() / "saved-gdn-output-q4k.gguf";
    test::writeFile(ggufGdnOutputPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q4GdnOutput(256 * 144, 0);
    test::writeFile(ggufGdnOutputPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ssm_out.weight", {256, 256}, 12, q4GdnOutput}}));
    auto q4GdnOutputSource = std::make_shared<model::PeftAdapter>(
        ggufGdnOutputPath, gdnOutputTarget, fingerprint);
    model::AdapterExecutionView q4GdnOutputView(backend, q4GdnOutputSource);
    const ops::Projection *savedQ4GdnOutput = q4GdnOutputView.findOutputOverride(
        {0, model::PeftProjection::GdnOutput, 0});
    test::require(savedQ4GdnOutput &&
                  savedQ4GdnOutput->blocks().segments.front().formatId == GGUF_FMT_Q4K &&
                  q4GdnOutputView.residentBytes() <= q4GdnOutputSource->estimatedResidentBytes(),
                  "GGUF Q4_K full GDN output was not kept packed within admission");

    auto attentionInputTarget = attentionOutputTarget;
    attentionInputTarget.attentionKvHeads = 1;
    attentionInputTarget.attentionHeadDimension = 64;
    attentionInputTarget.packedFullWidth = 640;
    const test::TemporaryDirectory attentionInputDirectory("splash-full-attention-input");
    test::writeFile(attentionInputDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(attentionInputDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["self_attn.q_proj"],"r":1,"lora_alpha":1})");
    const std::string attentionInputHeader =
        R"({"base_model.model.model.language_model.layers.0.self_attn.q_proj.modules_to_save.default.weight":{"dtype":"F16","shape":[512,256],"data_offsets":[0,262144]}})";
    std::vector<uint16_t> attentionInputValues(512 * 256, 0);
    const __fp16 savedQueryValue = __fp16(7);
    std::memcpy(attentionInputValues.data(), &savedQueryValue, sizeof(savedQueryValue));
    std::vector<uint8_t> attentionInputFile(sizeof(uint64_t) + attentionInputHeader.size() + 262144);
    const uint64_t attentionInputHeaderBytes = attentionInputHeader.size();
    std::memcpy(attentionInputFile.data(), &attentionInputHeaderBytes,
                sizeof(attentionInputHeaderBytes));
    std::memcpy(attentionInputFile.data() + sizeof(attentionInputHeaderBytes),
                attentionInputHeader.data(), attentionInputHeader.size());
    std::memcpy(attentionInputFile.data() + sizeof(attentionInputHeaderBytes) +
                attentionInputHeader.size(), attentionInputValues.data(), 262144);
    test::writeFile(attentionInputDirectory.path() / "adapter_model.safetensors", attentionInputFile);
    auto attentionInputSource = std::make_shared<model::PeftAdapter>(
        attentionInputDirectory.path(), attentionInputTarget, fingerprint);
    model::AdapterExecutionView attentionInputView(backend, attentionInputSource);
    const ops::Projection *savedQueryProjection = attentionInputView.findAttentionInputOverride(
        {0, model::PeftProjection::AttentionQ, 0});
    test::require(savedQueryProjection &&
                  attentionInputView.residentBytes() <= attentionInputSource->estimatedResidentBytes(),
                  "PEFT F16 full Q projection was not prepared within admission");
    auto twoAttentionInputLayers = attentionInputTarget;
    twoAttentionInputLayers.layers = 2;
    bool rejectedIncompleteAttentionInput = false;
    try {
      static_cast<void>(model::PeftAdapter(attentionInputDirectory.path(),
                                           twoAttentionInputLayers, fingerprint));
    } catch (const std::exception &error) {
      rejectedIncompleteAttentionInput = std::string(error.what()).find(
          "attention input is missing selected layer weights") != std::string::npos;
    }
    test::require(rejectedIncompleteAttentionInput,
                  "broad full-Q selector accepted a partial attention layer set");
    const auto ggufAttentionInputPath = attentionInputDirectory.path() / "saved-key-q4k.gguf";
    test::writeFile(ggufAttentionInputPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::gguf::Bytes q4AttentionKey(64 * 144, 0);
    test::writeFile(ggufAttentionInputPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.attn_k.weight", {256, 64}, 12, q4AttentionKey}}));
    auto q4AttentionInputSource = std::make_shared<model::PeftAdapter>(
        ggufAttentionInputPath, attentionInputTarget, fingerprint);
    model::AdapterExecutionView q4AttentionInputView(backend, q4AttentionInputSource);
    const ops::Projection *savedKeyProjection = q4AttentionInputView.findAttentionInputOverride(
        {0, model::PeftProjection::AttentionK, 0});
    test::require(savedKeyProjection &&
                  savedKeyProjection->blocks().segments.front().formatId == GGUF_FMT_Q4K &&
                  q4AttentionInputView.residentBytes() <= q4AttentionInputSource->estimatedResidentBytes(),
                  "GGUF Q4_K full K projection was not kept packed within admission");
    const auto attentionInputRows = test::sharedBuffer(backend, 256 * sizeof(uint16_t));
    const auto queryRows = test::sharedBuffer(backend, 512 * sizeof(uint16_t));
    const auto keyRowsSaved = test::sharedBuffer(backend, 64 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(attentionInputRows.contents()), 256, uint16_t{0});
    static_cast<uint16_t *>(attentionInputRows.contents())[0] = test::floatToBf16(1);
    metal::CommandGraph attentionInputGraph;
    ops::addGgufFloat(attentionInputGraph, attentionInputRows,
                      savedQueryProjection->blocks().segments.front(), queryRows,
                      1, 512, 0, ops::FloatOutput::BFloat16, ops::FloatTile::Simdgroup);
    ops::addGgufFloat(attentionInputGraph, attentionInputRows,
                      savedKeyProjection->blocks().segments.front(), keyRowsSaved,
                      1, 64, 0, ops::FloatOutput::BFloat16, ops::FloatTile::Simdgroup);
    static_cast<void>(backend.submitCommandAsync(attentionInputGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(queryRows.contents())[0] == test::floatToBf16(7) &&
                  static_cast<const uint16_t *>(keyRowsSaved.contents())[0] == 0,
                  "saved PEFT Q or GGUF K attention projection changed its row");
    std::cout << "PEFT F16 Q and GGUF Q4_K K full attention input projections PASS\n";

    auto gdnInputTarget = gdnOutputTarget;
    gdnInputTarget.convolutionDimension = 512;
    gdnInputTarget.attentionWidth = 256;
    gdnInputTarget.packedGdnWidth = 832;
    const test::TemporaryDirectory gdnInputDirectory("splash-full-gdn-input");
    test::writeFile(gdnInputDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(gdnInputDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","modules_to_save":["linear_attn.in_proj_b"],"r":1,"lora_alpha":1})");
    const std::string gdnInputHeader =
        R"({"base_model.model.model.language_model.layers.0.linear_attn.in_proj_b.modules_to_save.default.weight":{"dtype":"F16","shape":[4,256],"data_offsets":[0,2048]}})";
    std::vector<uint16_t> gdnInputValues(4 * 256, 0);
    const __fp16 betaValue = __fp16(9);
    std::memcpy(gdnInputValues.data(), &betaValue, 2);
    std::vector<uint8_t> gdnInputFile(sizeof(uint64_t) + gdnInputHeader.size() + 2048);
    const uint64_t gdnInputHeaderBytes = gdnInputHeader.size();
    std::memcpy(gdnInputFile.data(), &gdnInputHeaderBytes, sizeof(gdnInputHeaderBytes));
    std::memcpy(gdnInputFile.data() + sizeof(gdnInputHeaderBytes),
                gdnInputHeader.data(), gdnInputHeader.size());
    std::memcpy(gdnInputFile.data() + sizeof(gdnInputHeaderBytes) +
                gdnInputHeader.size(), gdnInputValues.data(), 2048);
    test::writeFile(gdnInputDirectory.path() / "adapter_model.safetensors", gdnInputFile);
    auto gdnInputSource = std::make_shared<model::PeftAdapter>(
        gdnInputDirectory.path(), gdnInputTarget, fingerprint);
    model::AdapterExecutionView gdnInputView(backend, gdnInputSource);
    const ops::Projection *savedBeta = gdnInputView.findGdnInputOverride(
        {0, model::PeftProjection::GdnB, 0});
    test::require(savedBeta && savedBeta->outputSize == 64 &&
                  gdnInputView.residentBytes() <= gdnInputSource->estimatedResidentBytes(),
                  "PEFT full GDN beta input was not padded within admission");
    {
      const test::TemporaryDirectory invalidBeta("splash-invalid-padded-beta");
      test::writeFile(invalidBeta.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(invalidBeta.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","modules_to_save":["linear_attn.in_proj_b"],"r":1,"lora_alpha":1})");
      gdnInputValues.back() = 0x7c00;
      std::memcpy(gdnInputFile.data() + sizeof(gdnInputHeaderBytes) + gdnInputHeader.size(),
                  gdnInputValues.data(), 2048);
      test::writeFile(invalidBeta.path() / "adapter_model.safetensors", gdnInputFile);
      bool rejected = false;
      try {
        auto invalid = std::make_shared<model::PeftAdapter>(invalidBeta.path(), gdnInputTarget, fingerprint);
        model::AdapterExecutionView view(backend, invalid);
      } catch (const std::exception &error) {
        rejected = std::string_view(error.what()).find("non-finite") != std::string_view::npos;
      }
      test::require(rejected, "nonfinite F16 padded GDN projection was accepted");
    }
    const ops::Linear betaLinear(backend.capabilities(), ops::Int8Activations::Off,
                                  ops::StepKind::Prefill);
    const ops::LinearPlan betaPlan = betaLinear.plan(*savedBeta, 1, ops::LinearEpilogue::None);
    const auto betaInput = test::sharedBuffer(backend,
        uint64_t{betaPlan.storageRows()} * 256 * sizeof(uint16_t));
    const auto betaOutput = test::sharedBuffer(backend,
        uint64_t{betaPlan.storageRows()} * 64 * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(betaInput.contents()),
                uint64_t{betaPlan.storageRows()} * 256, uint16_t{0});
    static_cast<uint16_t *>(betaInput.contents())[0] = test::floatToBf16(1);
    const ops::LinearScratchSize betaScratchSize = betaPlan.scratchSize();
    const ops::LinearScratch betaScratch{
        betaScratchSize.input ? test::sharedBuffer(backend, betaScratchSize.input) : metal::MetalBuffer{},
        betaScratchSize.sums ? test::sharedBuffer(backend, betaScratchSize.sums) : metal::MetalBuffer{},
        betaScratchSize.partials ? test::sharedBuffer(backend, betaScratchSize.partials) : metal::MetalBuffer{},
        betaScratchSize.counters ? test::sharedBuffer(backend, betaScratchSize.counters) : metal::MetalBuffer{}};
    metal::CommandGraph betaGraph;
    betaLinear.add(betaGraph, {.input = betaInput, .output = betaOutput, .scratch = betaScratch},
                   *savedBeta, betaPlan);
    static_cast<void>(backend.submitCommandAsync(betaGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(betaOutput.contents())[0] == test::floatToBf16(9) &&
                  static_cast<const uint16_t *>(betaOutput.contents())[4] == 0,
                  "PEFT full GDN beta projection did not preserve padded rows");
    {
      const std::array<uint32_t, 1> capture{0};
      model::QwenTargetGeometry betaGeometry(gdnInputTarget, capture);
      betaGeometry.kvLayout.attentionLayers = 1;
      betaGeometry.kvLayout.kvHeads = gdnInputTarget.attentionKvHeads;
      betaGeometry.kvLayout.headDimension = gdnInputTarget.attentionHeadDimension;
      betaGeometry.prefillProjections.push_back({256, 256});
      betaGeometry.decodeProjections.push_back({256, 256});
      betaGeometry.gateUpProjections.push_back({256, 256});
      model::QwenTargetWeightsBase betaWeights;
      ops::ExecutionPlans betaPlans(backend.capabilities(), ops::Int8Activations::Off);
      DensePrefillHarness betaTarget(betaWeights, betaGeometry, backend, betaPlans);
      auto layout = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
      auto *laneRows = static_cast<SplashLaneRows *>(layout.contents());
      laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
      std::array<model::QwenTargetPrefillSequence, 3> sequences{};
      sequences[1].request.adapter = &gdnInputView;
      sequences[2].request.adapter = &gdnInputView;
      model::QwenTargetDecodeBuffers decode;
      decode.step = {3, 6, 3};
      model::QwenTargetPrefillBuffers buffers;
      buffers.laneRows = layout;
      const ops::Linear decodeLinear(backend.capabilities(), ops::Int8Activations::Off, ops::StepKind::Decode);
      const auto decodeScratchSize = decodeLinear.plan(*savedBeta, 3, ops::LinearEpilogue::None, nullptr, 6).scratchSize();
      buffers.linearScratch = {
          decodeScratchSize.input ? test::sharedBuffer(backend, decodeScratchSize.input) : metal::MetalBuffer{},
          decodeScratchSize.sums ? test::sharedBuffer(backend, decodeScratchSize.sums) : metal::MetalBuffer{},
          decodeScratchSize.partials ? test::sharedBuffer(backend, decodeScratchSize.partials) : metal::MetalBuffer{},
          decodeScratchSize.counters ? test::sharedBuffer(backend, decodeScratchSize.counters) : metal::MetalBuffer{}};
      auto input = test::sharedBuffer(backend, 128 * 256 * sizeof(uint16_t));
      auto output = test::sharedBuffer(backend, (6 * 16 + 16) * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(input.contents()), 128 * 256, uint16_t{0});
      for (uint32_t row = 0; row < 6; ++row)
        static_cast<uint16_t *>(input.contents())[row * 256] = test::floatToBf16(float(row + 1));
      std::fill_n(static_cast<uint16_t *>(output.contents()), 6 * 16 + 16, uint16_t{0x5a5a});
      metal::CommandGraph graph;
      betaTarget.decodeSavedBeta(graph, buffers, sequences, decode, input, output);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *actual = static_cast<const uint16_t *>(output.contents());
      for (uint32_t row = 0; row < 6; ++row)
        for (uint32_t column = 0; column < 16; ++column) {
          const uint16_t expected = row >= 3 && column >= 4 && column < 8
              ? test::floatToBf16(column == 4 ? 9.0F * float(row + 1) : 0.0F) : uint16_t{0x5a5a};
          test::require(actual[row * 16 + column] == expected,
                        "padded saved beta changed another packed slice or lane");
        }
      for (uint32_t index = 6 * 16; index < 6 * 16 + 16; ++index)
        test::require(actual[index] == uint16_t{0x5a5a}, "saved beta changed its output guard");
      const auto zeroWeights = test::sharedBuffer(backend, uint64_t{512} * 256 * sizeof(float));
      std::fill_n(static_cast<float *>(zeroWeights.contents()), 512 * 256, 0.0F);
      ops::BlockWeights combined;
      for (const auto [offset, width] : std::array<std::pair<uint32_t, uint32_t>, 3>{{{0, 512}, {512, 256}, {768, 64}}}) {
        auto segment = ops::QuantizedSegment::floats(width, 256, zeroWeights);
        segment.columnOffset = offset;
        combined.segments.push_back(segment);
      }
      const ops::Projection fused(832, 256, std::move(combined));
      auto packed = test::sharedBuffer(backend, (6 * 832 + 16) * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(packed.contents()), 6 * 832 + 16, uint16_t{0x5a5a});
      metal::CommandGraph selectedGraph;
      betaTarget.decodeSavedGdnInput(selectedGraph, buffers, sequences, decode, fused, input, packed);
      static_cast<void>(backend.submitCommandAsync(selectedGraph.dispatches()).wait());
      const auto *selected = static_cast<const uint16_t *>(packed.contents());
      for (uint32_t row = 0; row < 6; ++row) {
        for (uint32_t column = 0; column < 776; ++column) {
          const float expected = row >= 3 && column == 768 ? 9.0F * float(row + 1) : 0.0F;
          test::require(selected[row * 832 + column] == test::floatToBf16(expected),
                        "selected GDN input changed an owner or projection slice");
        }
        for (uint32_t column = 776; column < 832; ++column)
          test::require(selected[row * 832 + column] == uint16_t{0x5a5a},
                        "selected GDN input changed padding");
      }
      for (uint32_t index = 6 * 832; index < 6 * 832 + 16; ++index)
        test::require(selected[index] == uint16_t{0x5a5a}, "selected GDN input changed its guard");

      const test::TemporaryDirectory wideBetaDirectory("splash-wide-gdn-beta");
      test::writeFile(wideBetaDirectory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(wideBetaDirectory.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","modules_to_save":["linear_attn.in_proj_b"],"r":1,"lora_alpha":1})");
      const std::string wideHeader =
          R"({"base_model.model.model.language_model.layers.0.linear_attn.in_proj_b.modules_to_save.default.weight":{"dtype":"F16","shape":[8,256],"data_offsets":[0,4096]}})";
      std::vector<uint8_t> wideFile(sizeof(uint64_t) + wideHeader.size() + 4096, 0);
      const uint64_t wideHeaderBytes = wideHeader.size();
      std::memcpy(wideFile.data(), &wideHeaderBytes, sizeof(wideHeaderBytes));
      std::memcpy(wideFile.data() + sizeof(wideHeaderBytes), wideHeader.data(), wideHeader.size());
      const __fp16 wideValue = __fp16(9);
      std::memcpy(wideFile.data() + sizeof(wideHeaderBytes) + wideHeader.size(), &wideValue, sizeof(wideValue));
      test::writeFile(wideBetaDirectory.path() / "adapter_model.safetensors", wideFile);
      auto wideTarget = gdnInputTarget;
      wideTarget.gdnValueHeads = 8;
      auto wideSource = std::make_shared<model::PeftAdapter>(wideBetaDirectory.path(), wideTarget, fingerprint);
      model::AdapterExecutionView wideView(backend, wideSource);
      sequences[1].request.adapter = &wideView;
      sequences[2].request.adapter = &wideView;
      auto *baseWeights = static_cast<float *>(zeroWeights.contents());
      for (uint32_t col = 8; col < 16; ++col) baseWeights[col * 256] = 2.0F;
      std::fill_n(static_cast<uint16_t *>(packed.contents()), 6 * 832 + 16, uint16_t{0x5a5a});
      metal::CommandGraph wideGraph;
      betaTarget.decodeSavedGdnInput(wideGraph, buffers, sequences, decode, fused, input, packed, 8);
      uint32_t partialProjections = 0;
      for (const auto &dispatch : wideGraph.dispatches())
        if (dispatch.pipelineName == "gguf_float_f32_bf16" && dispatch.threadgroups.x == 1)
          ++partialProjections;
      test::require(partialProjections == 2, "selected wide GDN input did not project only base alpha for each adapted lane");
      static_cast<void>(backend.submitCommandAsync(wideGraph.dispatches()).wait());
      for (uint32_t row = 0; row < 6; ++row) {
        for (uint32_t column = 768; column < 784; ++column) {
          const float value = column >= 776 ? 2.0F : (row >= 3 && column == 768 ? 9.0F : 0.0F);
          test::require(selected[row * 832 + column] == test::floatToBf16(value * float(row + 1)),
                        "selected wide beta or base alpha differs from its stored-weight reference");
        }
        for (uint32_t column = 784; column < 832; ++column)
          test::require(selected[row * 832 + column] == uint16_t{0x5a5a},
                        "selected wide GDN input changed padding");
      }
      for (uint32_t index = 6 * 832; index < 6 * 832 + 16; ++index)
        test::require(selected[index] == uint16_t{0x5a5a}, "selected wide GDN input changed its guard");

      std::vector<uint8_t> nativeAb(64 * 8 * 34, 0);
      const __fp16 scale = 1;
      for (uint32_t row = 8; row < 16; ++row) {
        std::memcpy(nativeAb.data() + row * 8 * 34, &scale, sizeof(scale));
        nativeAb[row * 8 * 34 + 2] = 2;
      }
      const auto packedAb = gguf_reference::repack(gguf_reference::Q80, nativeAb, 64, 256, nullptr);
      const auto uploadAb = [&](const std::vector<uint8_t> &bytes) {
        auto buffer = test::sharedBuffer(backend, bytes.size());
        std::memcpy(buffer.contents(), bytes.data(), bytes.size());
        return buffer;
      };
      ops::BlockWeights packedWeights;
      for (const auto [offset, width] : std::array<std::pair<uint32_t, uint32_t>, 2>{{{0, 512}, {512, 256}}}) {
        auto segment = ops::QuantizedSegment::floats(width, 256, zeroWeights);
        segment.columnOffset = offset;
        packedWeights.segments.push_back(segment);
      }
      auto packedSegment = ops::QuantizedSegment::planes(GGUF_FMT_Q80, 64, 256,
                                                           uploadAb(packedAb.w0), {}, uploadAb(packedAb.meta));
      packedSegment.columnOffset = 768;
      packedWeights.segments.push_back(packedSegment);
      const ops::Projection packedFused(832, 256, std::move(packedWeights));
      const auto packedSize = betaPlans.decodeLinear().scratchSize(packedFused.shape(), 6);
      const auto allocatePacked = [&](uint64_t bytes) {
        return bytes ? test::sharedBuffer(backend, bytes) : metal::MetalBuffer{};
      };
      buffers.linearScratch = {allocatePacked(packedSize.input), allocatePacked(packedSize.sums),
                               allocatePacked(packedSize.partials), allocatePacked(packedSize.counters),
                               allocatePacked(packedSize.rotated)};
      std::fill_n(static_cast<uint16_t *>(packed.contents()), 6 * 832 + 16, uint16_t{0x5a5a});
      metal::CommandGraph packedGraph;
      betaTarget.decodeSavedGdnInput(packedGraph, buffers, sequences, decode, packedFused, input, packed, 8);
      uint32_t packedSlices = 0;
      for (const auto &dispatch : packedGraph.dispatches())
        if (dispatch.pipelineName == "lora_packed_projection" && dispatch.threadgroups.x == 8)
          ++packedSlices;
      test::require(packedSlices == 2, "packed GDN base alpha was not selected per adapted lane");
      static_cast<void>(backend.submitCommandAsync(packedGraph.dispatches()).wait());
      for (uint32_t row = 0; row < 6; ++row) {
        for (uint32_t column = 768; column < 784; ++column) {
          const float value = column >= 776 ? 2.0F : (row >= 3 && column == 768 ? 9.0F : 0.0F);
          test::require(selected[row * 832 + column] == test::floatToBf16(value * float(row + 1)),
                        "packed selected GDN projection differs from stored Q8 weights");
        }
        for (uint32_t column = 784; column < 832; ++column)
          test::require(selected[row * 832 + column] == uint16_t{0x5a5a},
                        "packed selected GDN input changed padding");
      }
      for (uint32_t index = 6 * 832; index < 6 * 832 + 16; ++index)
        test::require(selected[index] == uint16_t{0x5a5a}, "packed selected GDN input changed its guard");

      // Exercise the selected float alpha slice through the production path,
      // with a CPU Walsh-Hadamard reference for the base input rotation.
      {
        constexpr uint32_t width = GGUF_ROTATION_BLOCK;
        const test::TemporaryDirectory directory("splash-rotated-float-gdn");
        test::writeFile(directory.path() / "splash_base_binding.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        test::writeFile(directory.path() / "adapter_config.json",
                        R"({"peft_type":"LORA","modules_to_save":["linear_attn.in_proj_b"],"r":1,"lora_alpha":1})");
        const std::string header =
            R"({"base_model.model.model.language_model.layers.0.linear_attn.in_proj_b.modules_to_save.default.weight":{"dtype":"F16","shape":[8,1024],"data_offsets":[0,16384]}})";
        std::vector<uint8_t> file(sizeof(uint64_t) + header.size() + 16384, 0);
        const uint64_t headerSize = header.size();
        std::memcpy(file.data(), &headerSize, sizeof(headerSize));
        std::memcpy(file.data() + sizeof(headerSize), header.data(), header.size());
        const __fp16 savedWeight = __fp16(3);
        std::memcpy(file.data() + sizeof(headerSize) + header.size(), &savedWeight, sizeof(savedWeight));
        test::writeFile(directory.path() / "adapter_model.safetensors", file);
        auto dimensions = wideTarget;
        dimensions.hiddenSize = width;
        auto source = std::make_shared<model::PeftAdapter>(directory.path(), dimensions, fingerprint);
        model::AdapterExecutionView view(backend, source);
        std::array<model::QwenTargetPrefillSequence, 1> selectedSequence{};
        selectedSequence[0].request.adapter = &view;
        auto rowLayout = test::sharedBuffer(backend, sizeof(SplashLaneRows));
        *static_cast<SplashLaneRows *>(rowLayout.contents()) = {0, 1};
        model::QwenTargetDecodeBuffers oneRow;
        oneRow.step = {1, 1, 1};
        model::QwenTargetPrefillBuffers rotatedBuffers;
        rotatedBuffers.laneRows = rowLayout;
        auto weightRows = test::sharedBuffer(backend, uint64_t{512} * width * sizeof(float));
        std::fill_n(static_cast<float *>(weightRows.contents()), 512 * width, 0.0F);
        for (uint32_t column = 8; column < 16; ++column) {
          auto *weights = static_cast<float *>(weightRows.contents()) + column * width;
          weights[0] = float(column - 7);
          weights[1] = -0.5F;
        }
        ops::BlockWeights floatSegments;
        for (const auto [offset, columns] : std::array<std::pair<uint32_t, uint32_t>, 3>{{{0, 512}, {512, 256}, {768, 64}}}) {
          auto segment = ops::QuantizedSegment::floats(columns, width, weightRows);
          segment.columnOffset = offset;
          floatSegments.segments.push_back(segment);
        }
        ops::Projection projection(832, width, std::move(floatSegments));
        auto signs = test::sharedBuffer(backend, width);
        auto *signValues = static_cast<int8_t *>(signs.contents());
        for (uint32_t i = 0; i < width; ++i) signValues[i] = i % 3 ? 1 : -1;
        auto values = test::sharedBuffer(backend, 128 * width * sizeof(uint16_t));
        std::fill_n(static_cast<uint16_t *>(values.contents()), 128 * width, uint16_t{0});
        auto *inputValues = static_cast<uint16_t *>(values.contents());
        inputValues[0] = test::floatToBf16(2.0F);
        inputValues[1] = test::floatToBf16(1.0F);
        std::vector<float> reference(width, 0.0F);
        reference[0] = 2.0F * signValues[0];
        reference[1] = float(signValues[1]);
        for (uint32_t stride = 1; stride < width; stride *= 2)
          for (uint32_t start = 0; start < width; start += 2 * stride)
            for (uint32_t i = 0; i < stride; ++i) {
              const float x = reference[start + i], y = reference[start + stride + i];
              reference[start + i] = x + y;
              reference[start + stride + i] = x - y;
            }
        for (float &value : reference) value /= 32.0F;
        const auto scratchSize = betaPlans.decodeLinear().scratchSize(projection.shape(), 1);
        const auto allocate = [&](uint64_t bytes) {
          return bytes ? test::sharedBuffer(backend, bytes) : metal::MetalBuffer{};
        };
        rotatedBuffers.linearScratch = {allocate(scratchSize.input), allocate(scratchSize.sums),
                                        allocate(scratchSize.partials), allocate(scratchSize.counters),
                                        test::sharedBuffer(backend, 128 * width * sizeof(uint16_t))};
        auto result = test::sharedBuffer(backend, (832 + 16) * sizeof(uint16_t));
        for (bool rotated : {false, true}) {
          projection.rotation.signs = rotated ? signs : metal::MetalBuffer{};
          std::fill_n(static_cast<uint16_t *>(result.contents()), 832 + 16, uint16_t{0x5a5a});
          metal::CommandGraph command;
          betaTarget.decodeSavedGdnInput(command, rotatedBuffers, selectedSequence, oneRow,
                                         projection, values, result, 8);
          static_cast<void>(backend.submitCommandAsync(command.dispatches()).wait());
          const auto *actualRows = static_cast<const uint16_t *>(result.contents());
          for (uint32_t column = 0; column < 8; ++column) {
            const float expected = rotated ? float(column + 1) * reference[0] - 0.5F * reference[1]
                                           : float(column + 1) * 2.0F - 0.5F;
            test::require(actualRows[776 + column] == test::floatToBf16(expected),
                          "rotated float GDN alpha differs from CPU reference");
            test::require(actualRows[768 + column] == test::floatToBf16(column == 0 ? 6.0F : 0.0F),
                          "float GDN saved beta changed its logical head order");
          }
          for (uint32_t column = 784; column < 848; ++column)
            test::require(actualRows[column] == uint16_t{0x5a5a}, "float GDN changed padding or guard");
        }
        std::cout << "Rotated float GDN partial projection CPU reference PASS\n";
      }

      // Q4_K has a second coefficient layout from Q8 and exercises the
      // packed kernel's per-format metadata indexing.
      std::mt19937 q4Random(91);
      const auto nativeQ4 = gguf_reference::makeNative(gguf_reference::Q4K, 64, 256, q4Random);
      std::vector<float> q4Stored;
      const auto packedQ4 = gguf_reference::repack(gguf_reference::Q4K, nativeQ4, 64, 256, nullptr, &q4Stored);
      auto q4Plane = uploadAb(packedQ4.w0);
      auto q4Meta = uploadAb(packedQ4.meta);
      auto q4Result = test::sharedBuffer(backend, 16 * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(q4Result.contents()), 16, uint16_t{0x5a5a});
      metal::CommandGraph q4Graph;
      q4Graph.add("lora_packed_projection", {input, q4Plane, q4Meta, q4Meta, q4Result},
                  LoRAPackedProjectionParams{1, 256, 8, 8, GGUF_FMT_Q4K}, {8, 1, 1}, {128, 1, 1});
      static_cast<void>(backend.submitCommandAsync(q4Graph.dispatches()).wait());
      for (uint32_t column = 0; column < 16; ++column) {
        const uint16_t expected = column < 8 ? test::floatToBf16(q4Stored[(column + 8) * 256]) : uint16_t{0x5a5a};
        test::require(static_cast<const uint16_t *>(q4Result.contents())[column] == expected,
                      "packed Q4_K GDN slice changed its stored value or guard");
      }

      // Rotation occurs before packed weight multiplication, as in the
      // installed projection. A one-hot input transforms to 1/32 in each column.
      constexpr uint32_t rotatedWidth = GGUF_ROTATION_BLOCK;
      std::vector<uint8_t> rotatedNative(64 * (rotatedWidth / 32) * 34, 0);
      for (uint32_t row = 8; row < 16; ++row) {
        std::memcpy(rotatedNative.data() + row * (rotatedWidth / 32) * 34, &scale, sizeof(scale));
        rotatedNative[row * (rotatedWidth / 32) * 34 + 2] = 2;
      }
      const auto rotatedPacked = gguf_reference::repack(gguf_reference::Q80, rotatedNative, 64, rotatedWidth, nullptr);
      auto rotatedInput = test::sharedBuffer(backend, rotatedWidth * sizeof(uint16_t));
      auto rotatedScratch = test::sharedBuffer(backend, rotatedWidth * sizeof(uint16_t));
      auto signs = test::sharedBuffer(backend, rotatedWidth);
      auto rotatedOutput = test::sharedBuffer(backend, (8 + 8) * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(rotatedInput.contents()), rotatedWidth, uint16_t{0});
      static_cast<uint16_t *>(rotatedInput.contents())[0] = test::floatToBf16(1);
      std::fill_n(static_cast<int8_t *>(signs.contents()), rotatedWidth, int8_t{1});
      std::fill_n(static_cast<uint16_t *>(rotatedOutput.contents()), 16, uint16_t{0x5a5a});
      auto rotatedPlane = uploadAb(rotatedPacked.w0);
      auto rotatedMeta = uploadAb(rotatedPacked.meta);
      metal::CommandGraph rotatedGraph;
      rotatedGraph.add("gguf_rotate", {rotatedInput, signs, rotatedScratch}, GgufRotationParams{rotatedWidth},
                       {1, 1, 1}, {GGUF_ROTATION_THREADS, 1, 1});
      rotatedGraph.add("lora_packed_projection", {rotatedScratch, rotatedPlane, rotatedMeta, rotatedMeta, rotatedOutput},
                       LoRAPackedProjectionParams{1, rotatedWidth, 8, 8, GGUF_FMT_Q80}, {8, 1, 1}, {128, 1, 1});
      static_cast<void>(backend.submitCommandAsync(rotatedGraph.dispatches()).wait());
      for (uint32_t column = 0; column < 16; ++column)
        test::require(static_cast<const uint16_t *>(rotatedOutput.contents())[column] ==
                          (column < 8 ? test::floatToBf16(0.0625F) : uint16_t{0x5a5a}),
                      "rotated packed GDN slice changed its reference or guard");
    }
    std::cout << "PEFT F16 full GDN beta padded projection PASS\n";
    const auto ggufGdnInputPath = gdnInputDirectory.path() / "saved-beta.gguf";
    test::writeFile(ggufGdnInputPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    std::vector<float> ggufBeta(4 * 256, 0.0F);
    for (uint32_t head = 0; head < 4; ++head) ggufBeta[head * 256] = float(head + 1);
    test::gguf::Bytes ggufBetaBytes(ggufBeta.size() * sizeof(float));
    std::memcpy(ggufBetaBytes.data(), ggufBeta.data(), ggufBetaBytes.size());
    test::writeFile(ggufGdnInputPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.ssm_beta.weight", {256, 4}, 0, ggufBetaBytes}}));
    auto ggufGdnInputSource = std::make_shared<model::PeftAdapter>(
        ggufGdnInputPath, gdnInputTarget, fingerprint);
    model::AdapterExecutionView ggufGdnInputView(backend, ggufGdnInputSource);
    const ops::Projection *ggufSavedBeta = ggufGdnInputView.findGdnInputOverride(
        {0, model::PeftProjection::GdnB, 0});
    test::require(ggufSavedBeta && ggufSavedBeta->outputSize == 64 &&
                  ggufGdnInputView.residentBytes() <= ggufGdnInputSource->estimatedResidentBytes(),
                  "GGUF full GDN beta input was not padded within admission");
    const float *groupedBeta = static_cast<const float *>(
        ggufSavedBeta->blocks().segments.front().plane0.contents());
    test::require(groupedBeta[0] == 1 && groupedBeta[256] == 3 &&
                  groupedBeta[512] == 2 && groupedBeta[768] == 4 && groupedBeta[1024] == 0,
                  "GGUF full GDN beta rows did not map tiled to grouped order");
    std::cout << "GGUF full GDN beta grouped-head preparation PASS\n";
    {
      const auto factorPath = gdnInputDirectory.path() / "beta-factor.gguf";
      test::writeFile(factorPath.string() + ".splash-base.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      std::vector<float> factorA(256, 0.0F);
      factorA[0] = 1;
      test::gguf::Bytes aBytes(factorA.size() * sizeof(float));
      std::memcpy(aBytes.data(), factorA.data(), aBytes.size());
      const auto bBytes = floatBytes({1, 2, 3, 4});
      test::writeFile(factorPath, test::gguf::file(
          {test::gguf::stringKey("general.architecture", "qwen35"),
           test::gguf::stringKey("general.type", "adapter"),
           test::gguf::stringKey("adapter.type", "lora"),
           test::gguf::float32Key("adapter.lora.alpha", 1)},
          {{"blk.0.ssm_beta.weight.lora_a", {256, 1}, model::ggml::kF32, aBytes},
           {"blk.0.ssm_beta.weight.lora_b", {1, 4}, model::ggml::kF32, bBytes}}));
      auto source = std::make_shared<model::PeftAdapter>(factorPath, gdnInputTarget, fingerprint);
      model::AdapterExecutionView view(backend, source);
      const auto *pair = view.find({0, model::PeftProjection::GdnB, 0});
      test::require(pair, "GGUF beta LoRA factor was not prepared");
      auto factorOutput = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(factorOutput.contents()), 4, uint16_t{0});
      const auto plan = betaLinear.plan(*ggufSavedBeta, 1, ops::LinearEpilogue::None);
      metal::CommandGraph graph;
      betaLinear.add(graph, {.input = betaInput, .output = betaOutput, .scratch = betaScratch},
                     *ggufSavedBeta, plan);
      ops::addLoRA(graph, betaInput, *pair, factorOutput, view.scratch(), 1, 256, 4, 0);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *saved = static_cast<const uint16_t *>(betaOutput.contents());
      const auto *factor = static_cast<const uint16_t *>(factorOutput.contents());
      for (uint32_t head = 0; head < 4; ++head)
        test::require(saved[head] == factor[head] &&
                      factor[head] == test::floatToBf16(std::array<float, 4>{1, 3, 2, 4}[head]),
                      "equivalent GGUF beta replacement and LoRA head differ");
    }
    {
      struct GdnFactorCase {
        const char *name;
        model::PeftProjection projection;
        uint32_t outputs, from, headRows;
      };
      const std::array cases{
          GdnFactorCase{"ssm_alpha", model::PeftProjection::GdnA, 4, 0, 1},
          GdnFactorCase{"attn_gate", model::PeftProjection::GdnZ, 256, 0, 64},
          GdnFactorCase{"attn_qkv", model::PeftProjection::GdnQkv, 512, 256, 64}};
      for (const auto &item : cases) {
        const auto path = gdnInputDirectory.path() / (std::string(item.name) + "-factor.gguf");
        test::writeFile(path.string() + ".splash-base.json",
                        "{\"target_model_sha256\":\"" + fingerprint + "\"}");
        std::vector<float> a(256, 0.0F), b(item.outputs);
        a[0] = 1;
        for (uint32_t i = 0; i < item.outputs; ++i) b[i] = float(i + 1);
        test::gguf::Bytes aBytes(a.size() * sizeof(float)), bBytes(b.size() * sizeof(float));
        std::memcpy(aBytes.data(), a.data(), aBytes.size());
        std::memcpy(bBytes.data(), b.data(), bBytes.size());
        const std::string prefix = std::string("blk.0.") + item.name + ".weight";
        test::writeFile(path, test::gguf::file(
            {test::gguf::stringKey("general.architecture", "qwen35"),
             test::gguf::stringKey("general.type", "adapter"),
             test::gguf::stringKey("adapter.type", "lora"),
             test::gguf::float32Key("adapter.lora.alpha", 1)},
            {{prefix + ".lora_a", {256, 1}, model::ggml::kF32, aBytes},
             {prefix + ".lora_b", {1, item.outputs}, model::ggml::kF32, bBytes}}));
        auto source = std::make_shared<model::PeftAdapter>(path, gdnInputTarget, fingerprint);
        model::AdapterExecutionView view(backend, source);
        const auto *pair = view.find({0, item.projection, 0});
        test::require(pair, "GGUF GDN LoRA factor was not prepared");
        const auto *actual = static_cast<const float *>(pair->b.contents());
        for (uint32_t i = 0; i < item.outputs; ++i) {
          const uint32_t local = i - std::min(i, item.from);
          const uint32_t head = local / item.headRows;
          const uint32_t sourceRow = i < item.from ? i :
              item.from + ((head % 2) * 2 + head / 2) * item.headRows + local % item.headRows;
          test::require(actual[i] == float(sourceRow + 1), "GGUF GDN LoRA output head order differs");
        }
      }
    }
    const auto ggufQkvPath = gdnInputDirectory.path() / "saved-qkv.gguf";
    test::writeFile(ggufQkvPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    std::vector<float> ggufQkv(512 * 256, 0.0F);
    for (uint32_t head = 0; head < 4; ++head)
      ggufQkv[(256 + head * 64) * 256] = float(head + 1);
    test::gguf::Bytes ggufQkvBytes(ggufQkv.size() * sizeof(float));
    std::memcpy(ggufQkvBytes.data(), ggufQkv.data(), ggufQkvBytes.size());
    test::writeFile(ggufQkvPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.attn_qkv.weight", {256, 512}, 0, ggufQkvBytes}}));
    auto ggufQkvSource = std::make_shared<model::PeftAdapter>(
        ggufQkvPath, gdnInputTarget, fingerprint);
    model::AdapterExecutionView ggufQkvView(backend, ggufQkvSource);
    const ops::Projection *savedQkv = ggufQkvView.findGdnInputOverride(
        {0, model::PeftProjection::GdnQkv, 0});
    test::require(savedQkv && ggufQkvView.residentBytes() <= ggufQkvSource->estimatedResidentBytes(),
                  "GGUF full GDN QKV input was not prepared within admission");
    const float *groupedQkv = static_cast<const float *>(
        savedQkv->blocks().segments.front().plane0.contents());
    test::require(groupedQkv[256 * 256] == 1 && groupedQkv[320 * 256] == 3 &&
                  groupedQkv[384 * 256] == 2 && groupedQkv[448 * 256] == 4,
                  "GGUF full GDN QKV value rows did not map tiled to grouped order");
    std::cout << "GGUF full GDN QKV grouped-head preparation PASS\n";

    const test::TemporaryDirectory flashNormDirectory("splash-flash-norm-adapter");
    const auto flashNormPath = flashNormDirectory.path() / "adapter.gguf";
    test::writeFile(flashNormPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    const model::Qwen4ExpLayout flashLayout;
    const auto ones = [](uint32_t width, float value) {
      test::gguf::Bytes bytes;
      for (uint32_t i = 0; i < width; ++i) test::gguf::append(bytes, value);
      return bytes;
    };
    const auto q8Ones = [](uint32_t width) {
      test::gguf::Bytes bytes;
      for (uint32_t block = 0; block < width / 32; ++block) {
        test::gguf::append<uint16_t>(bytes, 0x3c00);
        bytes.insert(bytes.end(), 32, uint8_t{1});
      }
      return bytes;
    };
    const auto ggufQ8FullPath = flashNormDirectory.path() / "full-vocabulary-q8.gguf";
    test::writeFile(ggufQ8FullPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    auto q8FullTarget = normSmall;
    q8FullTarget.hiddenSize = 32;
    q8FullTarget.vocabularySize = 8;
    auto q8FullRows = q8Ones(256);
    q8FullRows[34 + 2] = 2;
    test::writeFile(ggufQ8FullPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"token_embd.weight", {32, 8}, model::ggml::kQ8_0, q8FullRows},
         {"output.weight", {32, 8}, model::ggml::kQ8_0, q8FullRows}}));
    auto q8FullSource = std::make_shared<model::PeftAdapter>(ggufQ8FullPath, q8FullTarget, fingerprint);
    model::AdapterExecutionView q8FullView(backend, q8FullSource);
    const auto *q8Embedding = q8FullView.embeddingOverride();
    const auto *q8Head = q8FullView.headOverride();
    test::require(q8Embedding && q8Head && q8Embedding->packedFormat == GGUF_FMT_Q80 &&
                  q8Head->packedFormat == GGUF_FMT_Q80 &&
                  q8FullView.residentBytes() <= q8FullSource->estimatedResidentBytes(),
                  "GGUF Q8_0 full vocabulary rows were not kept packed within admission");
    for (const auto *weight : {q8Embedding, q8Head}) {
      const auto *values = static_cast<const uint8_t *>(weight->weight.contents());
      test::require(weight->weight.sizeBytes() == q8FullRows.size() &&
                    values[2] == 1 && values[34 + 2] == 2,
                    "GGUF Q8_0 full vocabulary rows changed during packed upload");
    }
    const auto q8Token = test::sharedBuffer(backend, sizeof(uint32_t));
    const auto q8Hidden = test::sharedBuffer(backend, 32 * sizeof(uint16_t));
    *static_cast<uint32_t *>(q8Token.contents()) = 1;
    const ops::EmbeddingWeights q8SavedTable(8, 32,
        ops::StoredRows(q8Embedding->weight, q8Embedding->packedFormat));
    metal::CommandGraph q8VocabularyGraph;
    ops::Embedding::add(q8VocabularyGraph, q8Token, q8SavedTable, q8Hidden, 1);
    const auto q8HeadInput = test::sharedBuffer(backend, 32 * sizeof(uint16_t));
    const auto q8Logits = test::sharedBuffer(backend, 8 * sizeof(float));
    std::fill_n(static_cast<uint16_t *>(q8HeadInput.contents()), 32, uint16_t{0});
    static_cast<uint16_t *>(q8HeadInput.contents())[0] = test::floatToBf16(1);
    const ops::QuantizedSegment q8SavedHead = ops::QuantizedSegment::rows(
        q8Head->packedFormat, 8, 32, q8Head->weight);
    ops::addGgufFloat(q8VocabularyGraph, q8HeadInput, q8SavedHead, q8Logits, 1, 8, 0,
                      ops::FloatOutput::Float32, ops::FloatTile::Simdgroup);
    static_cast<void>(backend.submitCommandAsync(q8VocabularyGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(q8Hidden.contents())[0] == test::floatToBf16(2) &&
                  static_cast<const uint16_t *>(q8Hidden.contents())[31] == test::floatToBf16(1) &&
                  static_cast<const float *>(q8Logits.contents())[0] == 1 &&
                  static_cast<const float *>(q8Logits.contents())[1] == 2,
                  "GGUF Q8_0 packed full vocabulary operations changed decoded values");
    std::cout << "GGUF Q8_0 full vocabulary weight preparation PASS\n";
    const auto ggufQ4FullPath = flashNormDirectory.path() / "full-vocabulary-q4k.gguf";
    test::writeFile(ggufQ4FullPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    auto q4FullTarget = q8FullTarget;
    q4FullTarget.hiddenSize = 256;
    test::gguf::Bytes q4FullRows(8 * 144, 0);
    test::writeFile(ggufQ4FullPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen35"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"token_embd.weight", {256, 8}, 12, q4FullRows},
         {"output.weight", {256, 8}, 12, q4FullRows}}));
    auto q4FullSource = std::make_shared<model::PeftAdapter>(ggufQ4FullPath, q4FullTarget, fingerprint);
    model::AdapterExecutionView q4FullView(backend, q4FullSource);
    test::require(q4FullView.embeddingOverride() && q4FullView.headOverride() &&
                  q4FullView.embeddingOverride()->packedFormat == GGUF_FMT_Q4K &&
                  q4FullView.headOverride()->packedFormat == GGUF_FMT_Q4K &&
                  q4FullView.residentBytes() <= q4FullSource->estimatedResidentBytes(),
                  "GGUF Q4_K full vocabulary rows were not admitted in packed form");
    const auto q4Hidden = test::sharedBuffer(backend, 256 * sizeof(uint16_t));
    const auto q4HeadInput = test::sharedBuffer(backend, 256 * sizeof(uint16_t));
    const auto q4Logits = test::sharedBuffer(backend, 8 * sizeof(float));
    std::fill_n(static_cast<uint16_t *>(q4HeadInput.contents()), 256, test::floatToBf16(1));
    const ops::EmbeddingWeights q4SavedTable(8, 256, ops::StoredRows(
        q4FullView.embeddingOverride()->weight, GGUF_FMT_Q4K));
    const ops::QuantizedSegment q4SavedHead = ops::QuantizedSegment::rows(
        GGUF_FMT_Q4K, 8, 256, q4FullView.headOverride()->weight);
    metal::CommandGraph q4VocabularyGraph;
    ops::Embedding::add(q4VocabularyGraph, q8Token, q4SavedTable, q4Hidden, 1);
    ops::addGgufFloat(q4VocabularyGraph, q4HeadInput, q4SavedHead, q4Logits, 1, 8, 0,
                      ops::FloatOutput::Float32, ops::FloatTile::Simdgroup);
    static_cast<void>(backend.submitCommandAsync(q4VocabularyGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(q4Hidden.contents())[0] == 0 &&
                  static_cast<const float *>(q4Logits.contents())[0] == 0,
                  "GGUF Q4_K full vocabulary operations changed zero packed rows");
    std::cout << "GGUF Q4_K packed full vocabulary operations PASS\n";
    const auto headValues = [](uint32_t width) {
      test::gguf::Bytes bytes;
      for (uint32_t i = 0; i < width; ++i) test::gguf::append(bytes, float(i + 1));
      return bytes;
    };
    auto gdnConvolutionData = q8Ones(flashLayout.convolutionDimension * SPLASH_GDN_CONVOLUTION_TAPS);
    const uint32_t keyRows = flashLayout.convolutionDimension -
        flashLayout.gdnValueHeads * flashLayout.gdnHeadDimension;
    const uint32_t changedChannel = keyRows + flashLayout.gdnHeadDimension * flashLayout.gdnKeyHeads;
    const uint32_t changedElement = changedChannel * SPLASH_GDN_CONVOLUTION_TAPS;
    gdnConvolutionData[(changedElement / 32) * 34 + 2 + changedElement % 32] = 2;
    test::writeFile(flashNormPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen4exp"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.hc_attn_norm.weight", {flashLayout.streamWidth()}, model::ggml::kF32,
          ones(flashLayout.streamWidth(), 1)},
         {"blk.0.hc_ffn_norm.weight", {flashLayout.streamWidth()}, model::ggml::kF32,
          ones(flashLayout.streamWidth(), 2)},
         {"output_hc_norm.weight", {flashLayout.streamWidth()}, model::ggml::kF32,
          ones(flashLayout.streamWidth(), 3)},
         {"blk.1.ple_norm_key.weight", {flashLayout.streamWidth()}, model::ggml::kF32,
          ones(flashLayout.streamWidth(), 4)},
         {"blk.1.ple_norm_query.weight", {flashLayout.streamWidth()}, model::ggml::kF32,
          ones(flashLayout.streamWidth(), 4)},
         {"blk.1.ple_norm_conv.weight", {flashLayout.streamWidth()}, model::ggml::kF32,
          ones(flashLayout.streamWidth(), 4)},
         {"blk.1.ple_conv1d.weight", {uint64_t{flashLayout.streamWidth()} * flashLayout.pleConvolutionTaps},
          model::ggml::kQ8_0, q8Ones(flashLayout.streamWidth() * flashLayout.pleConvolutionTaps)},
         {"blk.3.attn_q_norm.weight", {flashLayout.attentionHeadDimension}, model::ggml::kF32,
          ones(flashLayout.attentionHeadDimension, 5)},
         {"blk.3.indexer.q_norm.weight", {flashLayout.indexerHeadDimension}, model::ggml::kQ8_0,
          q8Ones(flashLayout.indexerHeadDimension)},
         {"blk.3.indexer.k_norm.weight", {flashLayout.indexerHeadDimension}, model::ggml::kF32,
          ones(flashLayout.indexerHeadDimension, 6)},
         {"blk.0.ssm_norm.weight", {flashLayout.gdnHeadDimension}, model::ggml::kF32,
          ones(flashLayout.gdnHeadDimension, 6)},
         {"blk.0.ssm_conv1d.weight", {uint64_t{flashLayout.convolutionDimension} * SPLASH_GDN_CONVOLUTION_TAPS},
          model::ggml::kQ8_0, gdnConvolutionData},
         {"blk.0.ssm_a", {flashLayout.gdnValueHeads}, model::ggml::kF32,
          headValues(flashLayout.gdnValueHeads)},
         {"blk.0.ssm_dt.bias", {flashLayout.gdnValueHeads}, model::ggml::kF32,
          headValues(flashLayout.gdnValueHeads)}}));
    auto flashNormSource = std::make_shared<model::PeftAdapter>(flashNormPath, flashLayout, fingerprint);
    model::AdapterExecutionView flashNormView(backend, flashNormSource);
    test::require(flashNormView.findNorm({0, model::AdapterNorm::HyperAttention}) &&
                  flashNormView.findNorm({0, model::AdapterNorm::HyperFfn}) &&
                  flashNormView.findNorm({48, model::AdapterNorm::HyperFinal}) &&
                  flashNormView.findNorm({1, model::AdapterNorm::PleKey}) &&
                  flashNormView.findNorm({1, model::AdapterNorm::PleQuery}) &&
                  flashNormView.findNorm({1, model::AdapterNorm::PleConvolution}) &&
                  flashNormView.findNorm({3, model::AdapterNorm::AttentionQuery}) &&
                  flashNormView.findNorm({3, model::AdapterNorm::IndexerQuery}) &&
                  flashNormView.findNorm({3, model::AdapterNorm::IndexerKey}) &&
                  flashNormView.findNorm({0, model::AdapterNorm::GdnOutput}) &&
                  flashNormView.findVector({1, model::AdapterVector::PleConvolution}) &&
                  flashNormView.findVector({0, model::AdapterVector::GdnConvolution}) &&
                  flashNormView.findVector({0, model::AdapterVector::GdnDecay}) &&
                  flashNormView.findVector({0, model::AdapterVector::GdnTimeBias}) &&
                  flashNormView.residentBytes() <= flashNormSource->estimatedResidentBytes(),
                  "Flash-Next GGUF norm targets were not prepared");
    test::require(static_cast<const float *>(flashNormView.findNorm(
                      {3, model::AdapterNorm::IndexerQuery})->buffer.contents())[0] == 1.0F,
                  "Q8_0 GGUF norm did not widen its saved block");
    test::require(static_cast<const float *>(flashNormView.findVector(
                      {1, model::AdapterVector::PleConvolution})->contents())[0] == 1.0F,
                  "Q8_0 GGUF PLE convolution did not widen its saved block");
    const auto *preparedConv = static_cast<const uint16_t *>(flashNormView.findVector(
        {0, model::AdapterVector::GdnConvolution})->contents());
    const auto *preparedDecay = static_cast<const float *>(flashNormView.findVector(
        {0, model::AdapterVector::GdnDecay})->contents());
    const auto *preparedTimeBias = static_cast<const uint16_t *>(flashNormView.findVector(
        {0, model::AdapterVector::GdnTimeBias})->contents());
    test::require(preparedConv[(keyRows + flashLayout.gdnHeadDimension) * SPLASH_GDN_CONVOLUTION_TAPS] ==
                      test::floatToBf16(2) &&
                  preparedDecay[1] == 17.0F && preparedDecay[3] == 2.0F &&
                  preparedTimeBias[1] == test::floatToBf16(17),
                  "GGUF GDN saved vectors lost their grouped-head order or BF16 values");
    const uint32_t streamWidth = flashLayout.streamWidth();
    const auto hyperInput = test::sharedBuffer(backend, 3ull * streamWidth * sizeof(float));
    const auto hyperOutput = test::sharedBuffer(backend, 3ull * streamWidth * sizeof(uint16_t));
    std::fill_n(static_cast<float *>(hyperInput.contents()), 3ull * streamWidth, 1.0F);
    const auto hyperNormTile = ops::KernelCalibration::of(backend.capabilities()).simdgroupMma
        ? ops::HyperNormTile::QuartersMma : ops::HyperNormTile::Quarters;
    metal::CommandGraph hyperGraph;
    const ops::HyperShape hyperShape{flashLayout.hiddenSize, flashLayout.hyperConnections, flashLayout.hyperRank};
    for (uint32_t first = 0; first < 3; ++first) {
      const model::AdapterNormKey normKey = first == 0 ? model::AdapterNormKey{0, model::AdapterNorm::HyperAttention} :
          first == 1 ? model::AdapterNormKey{0, model::AdapterNorm::HyperFfn} :
                       model::AdapterNormKey{48, model::AdapterNorm::HyperFinal};
      ops::HyperConnection::addNorm(hyperGraph,
          backend.view(hyperInput, uint64_t{first} * streamWidth * sizeof(float), streamWidth * sizeof(float)),
          *flashNormView.findNorm(normKey),
          {}, backend.view(hyperOutput, uint64_t{first} * streamWidth * sizeof(uint16_t),
                           streamWidth * sizeof(uint16_t)), {}, hyperShape, 1, hyperNormTile);
    }
    static_cast<void>(backend.submitCommandAsync(hyperGraph.dispatches()).wait());
    test::require(static_cast<uint16_t *>(hyperOutput.contents())[0] == test::floatToBf16(1) &&
                  static_cast<uint16_t *>(hyperOutput.contents())[streamWidth] == test::floatToBf16(2) &&
                  static_cast<uint16_t *>(hyperOutput.contents())[2 * streamWidth] == test::floatToBf16(3),
                  "Flash-Next mixed-lane hyper norm used the wrong adapter scale");
    {
      auto layout = flashLayout;
      layout.layers = 4;
      layout.hyperRank = 64;
      layout.indexerTopBlocks = 2;
      layout.experts = 8;
      layout.expertsPerToken = 2;
      layout.expertIntermediateSize = 64;
      model::Qwen4ExpWeights targetWeights;
      targetWeights.layout = layout;
      targetWeights.layers.resize(4);
      targetWeights.layers[3].mixer = model::QwenAttentionWeights{};
      const std::array<uint32_t, 1> captures{0};
      model::QwenTargetGeometry geometry(layout, captures);
      geometry.stateLayout = layout.gdnStateLayout();
      geometry.kvLayout = layout.kvLayout();
      geometry.prefillProjections.push_back({64, 10240});
      geometry.decodeProjections.push_back({64, 10240});
      geometry.gateUpProjections.push_back({64, 2560});
      ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);
      model::Qwen4ExpTarget target(targetWeights, geometry, backend, plans, 1);
      const uint32_t streamWidth = layout.streamWidth();
      auto norm = test::sharedBuffer(backend, uint64_t{streamWidth} * sizeof(float));
      auto downWeights = test::sharedBuffer(backend, uint64_t{layout.hyperRank} * streamWidth * sizeof(float));
      auto upWeights = test::sharedBuffer(backend, uint64_t{streamWidth} * layout.hyperRank * sizeof(float));
      auto injection = test::sharedBuffer(backend, uint64_t{layout.hyperConnections} * streamWidth * sizeof(float));
      std::fill_n(static_cast<float *>(norm.contents()), streamWidth, 0.5F);
      std::fill_n(static_cast<float *>(downWeights.contents()), uint64_t{layout.hyperRank} * streamWidth, 0.0F);
      std::fill_n(static_cast<float *>(upWeights.contents()), uint64_t{streamWidth} * layout.hyperRank, 0.0F);
      std::fill_n(static_cast<float *>(injection.contents()), uint64_t{layout.hyperConnections} * streamWidth, 0.0F);
      static_cast<float *>(downWeights.contents())[0] = 4.0F;
      for (uint32_t stream = 0; stream < layout.hyperConnections; ++stream)
        static_cast<float *>(upWeights.contents())[uint64_t{stream * layout.hiddenSize} * layout.hyperRank] = 1.0F;
      model::Qwen4HyperWeights hyper{{norm, true},
          ops::Projection(layout.hyperRank, streamWidth,
                          ops::BlockWeights{{ops::QuantizedSegment::floats(layout.hyperRank, streamWidth, downWeights)}}),
          ops::Projection(streamWidth, layout.hyperRank,
                          ops::BlockWeights{{ops::QuantizedSegment::floats(streamWidth, layout.hyperRank, upWeights)}}),
          injection};
      auto lanes = test::sharedBuffer(backend, 3 * sizeof(SplashLaneRows));
      auto *laneRows = static_cast<SplashLaneRows *>(lanes.contents());
      laneRows[0] = {0, 3}; laneRows[1] = {3, 1}; laneRows[2] = {4, 2};
      std::array<model::QwenTargetPrefillSequence, 3> owners{};
      owners[1].request.adapter = &flashNormView;
      model::QwenTargetDecodeBuffers decode;
      decode.step = {3, 6, 3};
      model::QwenTargetPrefillBuffers buffers;
      buffers.laneRows = lanes;
      auto downScratch = plans.decodeLinear().scratchSize(hyper.down.shape(), 6);
      downScratch.include(plans.decodeLinear().scratchSize(hyper.up.shape(), 6));
      const auto allocate = [&](uint64_t bytes) { return bytes ? test::sharedBuffer(backend, bytes) : metal::MetalBuffer{}; };
      buffers.linearScratch = {allocate(downScratch.input), allocate(downScratch.sums), allocate(downScratch.partials),
                               allocate(downScratch.counters), allocate(downScratch.rotated)};
      auto streams = test::sharedBuffer(backend, uint64_t{6} * streamWidth * sizeof(float));
      auto output = test::sharedBuffer(backend, (uint64_t{6} * layout.hiddenSize + 16) * sizeof(uint16_t));
      std::fill_n(static_cast<float *>(streams.contents()), uint64_t{6} * streamWidth, 1.0F);
      std::fill_n(static_cast<uint16_t *>(output.contents()), uint64_t{6} * layout.hiddenSize + 16, uint16_t{0x5a5a});
      metal::CommandGraph graph;
      model::Qwen4ExpTargetTestAccess::mix(target, graph, buffers, owners, decode, streams, hyper, output);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      const auto *actual = static_cast<const uint16_t *>(output.contents());
      const float baseLow = 0.5F / (1.0F + std::exp(-0.5F));
      const float savedLow = 1.0F / (1.0F + std::exp(-1.0F));
      for (uint32_t row = 0; row < 6; ++row) {
        const float normalized = row == 3 ? 1.0F : 0.5F;
        const float low = row == 3 ? savedLow : baseLow;
        const float selectedGate = test::bf16ToFloat(test::floatToBf16(low));
        const float expected = normalized / (1.0F + std::exp(-selectedGate));
        test::require(std::abs(test::bf16ToFloat(actual[row * layout.hiddenSize]) - expected) < 0.02F,
                      "Flash hyper mix row " + std::to_string(row) + " actual " +
                          std::to_string(test::bf16ToFloat(actual[row * layout.hiddenSize])) +
                          " expected " + std::to_string(expected));
      }
      for (uint32_t i = 0; i < 16; ++i)
        test::require(actual[uint64_t{6} * layout.hiddenSize + i] == uint16_t{0x5a5a},
                      "Flash hyper mix changed its output guard");

      // Final mixing uses a different logical layer and saved norm than the
      // attention mix, even with the same mixed owner layout.
      std::fill_n(static_cast<uint16_t *>(output.contents()), uint64_t{6} * layout.hiddenSize + 16, uint16_t{0x5a5a});
      metal::CommandGraph finalMixGraph;
      model::Qwen4ExpTargetTestAccess::mix(target, finalMixGraph, buffers, owners, decode,
                                         streams, hyper, output, true, flashLayout.layers);
      static_cast<void>(backend.submitCommandAsync(finalMixGraph.dispatches()).wait());
      for (uint32_t row = 0; row < 6; ++row) {
        const float normalized = row == 3 ? 3.0F : 0.5F;
        const float low = normalized / (1.0F + std::exp(-normalized));
        const float selectedGate = test::bf16ToFloat(test::floatToBf16(low));
        const float expected = normalized / (1.0F + std::exp(-selectedGate));
        test::require(std::abs(test::bf16ToFloat(actual[row * layout.hiddenSize]) - expected) < 0.03F,
                      "Flash final mix selected the wrong lane norm");
      }
      for (uint32_t i = 0; i < 16; ++i)
        test::require(actual[uint64_t{6} * layout.hiddenSize + i] == uint16_t{0x5a5a},
                      "Flash final mix changed its output guard");

      // PLE convolution uses the saved taps only for the selected lane,
      // and its captured history contains that lane's convolution inputs.
      const ops::NgramShape pleShape{layout.hiddenSize, layout.hyperConnections,
                                      layout.pleConvolutionTaps, layout.pleNgram};
      auto pleInput = test::sharedBuffer(backend, uint64_t{6} * streamWidth * sizeof(uint16_t));
      auto pleGated = test::sharedBuffer(backend, uint64_t{6} * streamWidth * sizeof(float));
      auto pleStreams = test::sharedBuffer(backend, uint64_t{6} * streamWidth * sizeof(float));
      auto baseTaps = test::sharedBuffer(backend, uint64_t{streamWidth} * layout.pleConvolutionTaps * sizeof(float));
      std::fill_n(static_cast<uint16_t *>(pleInput.contents()), uint64_t{6} * streamWidth, uint16_t{0});
      std::fill_n(static_cast<float *>(pleGated.contents()), uint64_t{6} * streamWidth, 0.0F);
      std::fill_n(static_cast<float *>(pleStreams.contents()), uint64_t{6} * streamWidth, 0.0F);
      std::fill_n(static_cast<float *>(baseTaps.contents()), uint64_t{streamWidth} * layout.pleConvolutionTaps, 0.0F);
      for (uint32_t row = 0; row < 6; ++row)
        static_cast<uint16_t *>(pleInput.contents())[row * streamWidth] = test::floatToBf16(float(row + 1));
      std::array<metal::MetalBuffer, 3> pleBefore, pleAfter;
      for (uint32_t lane = 0; lane < 3; ++lane) {
        pleBefore[lane] = test::sharedBuffer(backend, layout.pleHistoryBytes());
        pleAfter[lane] = test::sharedBuffer(backend, layout.pleHistoryBytes());
        std::fill_n(static_cast<uint16_t *>(pleBefore[lane].contents()), layout.pleHistoryBytes() / 2,
                    test::floatToBf16(0.5F));
      }
      model::Qwen4Scratch captureScratch;
      captureScratch.pleConvolution = pleInput;
      auto captured = test::sharedBuffer(backend, layout.pleHistoryBytes());
      metal::CommandGraph pleGraph;
      for (uint32_t lane = 0; lane < 3; ++lane) {
        const auto *saved = lane == 1 ? flashNormView.findVector({1, model::AdapterVector::PleConvolution}) : nullptr;
        ops::NgramEmbedding::addConvolution(pleGraph, pleInput, pleBefore, pleAfter,
                                           saved ? *saved : baseTaps, pleGated, pleStreams, pleShape,
                                           lanes, {3, 6, 3}, {}, lane, 1);
      }
      model::Qwen4ExpTargetTestAccess::capturePle(target, pleGraph, captureScratch, 3, pleBefore[1], captured, 1);
      static_cast<void>(backend.submitCommandAsync(pleGraph.dispatches()).wait());
      const auto *pleActual = static_cast<const float *>(pleStreams.contents());
      const float pleSum = 4.0F + 3.0F * 0.5F;
      test::require(std::abs(pleActual[3 * streamWidth] - pleSum / (1.0F + std::exp(-pleSum))) < 0.001F,
                    "saved PLE convolution did not affect its selected lane");
      for (uint32_t row : {0u, 1u, 2u, 4u, 5u})
        test::require(pleActual[row * streamWidth] == 0.0F, "saved PLE convolution changed another lane");
      const auto *history = static_cast<const uint16_t *>(captured.contents());
      test::require(history[(pleShape.history() - 1) * streamWidth] == test::floatToBf16(4.0F) &&
                    history[(pleShape.history() - 2) * streamWidth] == test::floatToBf16(0.5F),
                    "PLE capture did not retain the selected lane's input history");

      auto pleTree = test::sharedBuffer(backend, 6 * sizeof(ops::TreeRow));
      auto *pleTreeRows = static_cast<ops::TreeRow *>(pleTree.contents());
      pleTreeRows[0] = {1, SPLASH_TREE_ROOT, 0};
      pleTreeRows[1] = {3, 0, 1};
      pleTreeRows[2] = {5, 0, 1};
      pleTreeRows[3] = {1, SPLASH_TREE_ROOT, 0};
      pleTreeRows[4] = {1, SPLASH_TREE_ROOT, 0};
      pleTreeRows[5] = {3, 0, 1};
      std::fill_n(static_cast<float *>(pleStreams.contents()), uint64_t{6} * streamWidth, 0.0F);
      auto paths = test::sharedBuffer(backend, 3 * sizeof(uint32_t));
      auto *pathValues = static_cast<uint32_t *>(paths.contents());
      pathValues[0] = 5; pathValues[1] = 1; pathValues[2] = 3;
      metal::CommandGraph pleTreeGraph;
      for (uint32_t lane = 0; lane < 3; ++lane) {
        const auto *saved = lane == 0 ? flashNormView.findVector({1, model::AdapterVector::PleConvolution}) : nullptr;
        ops::NgramEmbedding::addConvolution(pleTreeGraph, pleInput, pleBefore, {},
                                           saved ? *saved : baseTaps, pleGated, pleStreams, pleShape,
                                           lanes, {3, 6, 3}, pleTree, lane, 1);
      }
      ops::NgramEmbedding::addCommit(pleTreeGraph, pleInput, pleBefore, pleAfter, paths, pleShape,
                                     lanes, {3, 6, 3});
      static_cast<void>(backend.submitCommandAsync(pleTreeGraph.dispatches()).wait());
      const float branchSum = 3.0F + 3.0F * 0.5F;
      test::require(std::abs(pleActual[2 * streamWidth] - branchSum / (1.0F + std::exp(-branchSum))) < 0.001F,
                    "saved PLE convolution did not follow the selected branch");
      const auto *committed = static_cast<const uint16_t *>(pleAfter[0].contents());
      test::require(committed[(pleShape.history() - 2) * streamWidth] == test::floatToBf16(1.0F) &&
                    committed[(pleShape.history() - 1) * streamWidth] == test::floatToBf16(3.0F),
                    "PLE commit did not retain the selected branch history");

      // Exercise owner selection at the production PLE boundary, including
      // saved normalization and convolution before the stateful consumer.
      const uint32_t pleWidth = layout.pleWidth();
      auto table = test::sharedBuffer(backend, q8Ones(layout.pleHeadDimension).size());
      const auto tableBytes = q8Ones(layout.pleHeadDimension);
      std::memcpy(table.contents(), tableBytes.data(), tableBytes.size());
      targetWeights.pleTable = ops::EmbeddingWeights(1, layout.pleHeadDimension,
                                                      ops::StoredRows(table, GGUF_FMT_Q80));
      auto pleKeyWeights = test::sharedBuffer(backend, uint64_t{streamWidth} * pleWidth * sizeof(float));
      auto valueWeights = test::sharedBuffer(backend, uint64_t{layout.hiddenSize} * pleWidth * sizeof(float));
      std::fill_n(static_cast<float *>(pleKeyWeights.contents()), uint64_t{streamWidth} * pleWidth, 0.0F);
      std::fill_n(static_cast<float *>(valueWeights.contents()), uint64_t{layout.hiddenSize} * pleWidth, 0.0F);
      for (uint32_t c = 0; c < layout.hiddenSize; ++c)
        static_cast<float *>(valueWeights.contents())[uint64_t{c} * pleWidth] = 1.0F;
      auto pleNorm = test::sharedBuffer(backend, uint64_t{streamWidth} * sizeof(float));
      std::fill_n(static_cast<float *>(pleNorm.contents()), streamWidth, 1.0F);
      targetWeights.layers[1].ple = model::Qwen4PleWeights{
          ops::Projection(streamWidth, pleWidth, ops::BlockWeights{{ops::QuantizedSegment::floats(streamWidth, pleWidth, pleKeyWeights)}}),
          ops::Projection(layout.hiddenSize, pleWidth, ops::BlockWeights{{ops::QuantizedSegment::floats(layout.hiddenSize, pleWidth, valueWeights)}}),
          {pleNorm, true}, {pleNorm, true}, {pleNorm, true}, baseTaps};
      auto pleIndices = test::sharedBuffer(backend, uint64_t{6} * layout.pleHeads() * sizeof(uint32_t));
      std::fill_n(static_cast<uint32_t *>(pleIndices.contents()), uint64_t{6} * layout.pleHeads(), 0u);
      auto productionStreams = test::sharedBuffer(backend, uint64_t{6} * streamWidth * sizeof(float));
      auto productionConvolution = test::sharedBuffer(backend, uint64_t{6} * streamWidth * sizeof(uint16_t));
      std::fill_n(static_cast<float *>(productionStreams.contents()), uint64_t{6} * streamWidth, 1.0F);
      auto pleScratchSize = plans.decodeLinear().scratchSize(targetWeights.layers[1].ple->key.shape(), 6);
      pleScratchSize.include(plans.decodeLinear().scratchSize(targetWeights.layers[1].ple->value.shape(), 6));
      buffers.linearScratch = {allocate(pleScratchSize.input), allocate(pleScratchSize.sums),
                               allocate(pleScratchSize.partials), allocate(pleScratchSize.counters),
                               allocate(pleScratchSize.rotated)};
      for (uint32_t lane = 0; lane < owners.size(); ++lane) owners[lane].auxiliaryIn = pleBefore[lane];
      decode.tree = pleTree;
      metal::CommandGraph productionPleGraph;
      const auto productionPle = model::Qwen4ExpTargetTestAccess::ple(
          target, productionPleGraph, buffers, owners, decode, productionStreams, pleIndices, productionConvolution, 1);
      static_cast<void>(backend.submitCommandAsync(productionPleGraph.dispatches()).wait());
      const auto *pleConv = static_cast<const uint16_t *>(productionPle.pleConvolution.contents());
      const auto *pleResult = static_cast<const float *>(productionStreams.contents());
      for (uint32_t row = 0; row < 6; ++row) {
        const float expectedNorm = row == 3 ? 4.0F : 1.0F;
        test::require(std::abs(test::bf16ToFloat(pleConv[uint64_t{row} * streamWidth]) - expectedNorm) < 0.04F,
                      "production PLE selected the wrong convolution norm");
        const float sum = row == 3 ? 5.5F : 0.0F;
        const float expected = 1.5F + sum / (1.0F + std::exp(-sum));
        test::require(std::abs(pleResult[uint64_t{row} * streamWidth] - expected) < 0.05F,
                      "production PLE selected the wrong convolution taps or history");
      }

      // The production QSA path applies a saved F32 query projection before
      // its lane-owned norm, RoPE and tree pooling.
      const test::TemporaryDirectory qsaDirectory("splash-flash-qsa-production");
      const auto qsaPath = qsaDirectory.path() / "adapter.gguf";
      test::writeFile(qsaPath.string() + ".splash-base.json",
                      "{\"target_model_sha256\":\"" + fingerprint + "\"}");
      const uint32_t queryWidth = layout.indexerHeads * layout.indexerHeadDimension;
      test::gguf::Bytes queryRows(uint64_t{queryWidth} * layout.hiddenSize * sizeof(float), 0);
      const float queryCoefficient = 2.0F;
      std::memcpy(queryRows.data(), &queryCoefficient, sizeof(queryCoefficient));
      test::gguf::Bytes keyRows(uint64_t{layout.indexerHeadDimension} * layout.hiddenSize * sizeof(float), 0);
      const float keyCoefficient = 3.0F;
      std::memcpy(keyRows.data(), &keyCoefficient, sizeof(keyCoefficient));
      test::writeFile(qsaPath, test::gguf::file(
          {test::gguf::stringKey("general.architecture", "qwen4exp"),
           test::gguf::stringKey("general.type", "adapter"),
           test::gguf::stringKey("adapter.type", "lora")},
          {{"blk.3.indexer.q_proj.weight", {layout.hiddenSize, queryWidth}, model::ggml::kF32, queryRows},
           {"blk.3.indexer.k_proj.weight", {layout.hiddenSize, layout.indexerHeadDimension},
            model::ggml::kF32, keyRows}}));
      auto qsaSource = std::make_shared<model::PeftAdapter>(qsaPath, layout, fingerprint);
      model::AdapterExecutionView qsaView(backend, qsaSource);
      owners[1].request.adapter = &qsaView;
      auto queryWeights = test::sharedBuffer(backend, uint64_t{queryWidth} * layout.hiddenSize * sizeof(float));
      auto keyWeights = test::sharedBuffer(backend, uint64_t{layout.indexerHeadDimension} * layout.hiddenSize * sizeof(float));
      auto queryNorm = test::sharedBuffer(backend, uint64_t{layout.indexerHeadDimension} * sizeof(float));
      std::fill_n(static_cast<float *>(queryWeights.contents()), uint64_t{queryWidth} * layout.hiddenSize, 0.0F);
      std::fill_n(static_cast<float *>(keyWeights.contents()), uint64_t{layout.indexerHeadDimension} * layout.hiddenSize, 0.0F);
      std::fill_n(static_cast<float *>(queryNorm.contents()), layout.indexerHeadDimension, 1.0F);
      static_cast<float *>(queryWeights.contents())[0] = 1.0F;
      static_cast<float *>(keyWeights.contents())[0] = 1.0F;
      model::Qwen4IndexerWeights indexer{
          ops::Projection(queryWidth, layout.hiddenSize, ops::BlockWeights{{
              ops::QuantizedSegment::floats(queryWidth, layout.hiddenSize, queryWeights)}}),
          ops::Projection(layout.indexerHeadDimension, layout.hiddenSize, ops::BlockWeights{{
              ops::QuantizedSegment::floats(layout.indexerHeadDimension, layout.hiddenSize, keyWeights)}}),
          {queryNorm, true}, {queryNorm, true}};
      auto indexInput = test::sharedBuffer(backend, uint64_t{6} * layout.hiddenSize * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(indexInput.contents()), uint64_t{6} * layout.hiddenSize, uint16_t{0});
      for (uint32_t row = 0; row < 6; ++row)
        static_cast<uint16_t *>(indexInput.contents())[row * layout.hiddenSize] = test::floatToBf16(float(row + 1));
      metal::CommandGraph copyInput;
      ops::RowCopy::add(copyInput, indexInput, {0, layout.hiddenSize, 0}, qsaView.decodeIndexerInput(),
                        {0, layout.hiddenSize, 0}, 6, layout.hiddenSize);
      static_cast<void>(backend.submitCommandAsync(copyInput.dispatches()).wait());
      buffers.normalized = indexInput;
      buffers.ropeCos = test::sharedBuffer(backend, uint64_t{6} * layout.rotaryPairs * sizeof(float));
      buffers.ropeSin = test::sharedBuffer(backend, uint64_t{6} * layout.rotaryPairs * sizeof(float));
      buffers.ropeInverseFrequencies = test::sharedBuffer(backend, uint64_t{layout.rotaryPairs} * sizeof(float));
      std::fill_n(static_cast<float *>(buffers.ropeCos.contents()), uint64_t{6} * layout.rotaryPairs, 1.0F);
      std::fill_n(static_cast<float *>(buffers.ropeSin.contents()), uint64_t{6} * layout.rotaryPairs, 0.0F);
      std::fill_n(static_cast<float *>(buffers.ropeInverseFrequencies.contents()), layout.rotaryPairs, 0.0F);
      decode.tree = test::sharedBuffer(backend, 6 * sizeof(ops::TreeRow));
      auto *treeRows = static_cast<ops::TreeRow *>(decode.tree.contents());
      for (uint32_t row = 0; row < 6; ++row) treeRows[row] = {1, SPLASH_TREE_ROOT, 0};
      for (auto &owner : owners) {
        owner.request.rotary = [](uint64_t position) {
          return std::array<uint32_t, 3>{static_cast<uint32_t>(position), 0, 0};
        };
        owner.auxiliaryIn = test::sharedBuffer(backend, layout.pleHistoryBytes() + layout.indexerPendingBytes());
        std::memset(owner.auxiliaryIn.contents(), 0, owner.auxiliaryIn.sizeBytes());
        owner.indexTable = test::sharedBuffer(backend, 4096);
      }
      metal::CommandGraph qsaGraph;
      const auto qsaScratch = model::Qwen4ExpTargetTestAccess::qsa(target, qsaGraph, buffers, owners, decode, indexer);
      static_cast<void>(backend.submitCommandAsync(qsaGraph.dispatches()).wait());
      const auto *rawQueries = static_cast<const float *>(qsaScratch.indexerQuery.contents());
      const auto *projectedQueries = static_cast<const uint16_t *>(qsaScratch.qsaQueries.contents());
      for (uint32_t row = 0; row < 6; ++row) {
        const float expected = float(row + 1) * (row == 3 ? 2.0F : 1.0F);
        test::require(rawQueries[row * queryWidth] == expected,
                      "QSA saved query projection did not follow its owner");
        test::require(std::abs(test::bf16ToFloat(projectedQueries[row * queryWidth]) -
                               std::sqrt(float(layout.indexerHeadDimension))) < 0.1F,
                      "QSA selected query was not normalized before its tree consumer");
      }
      // Commit the production-projected keys on different accepted branches.
      // Pending state must retain each lane's selected rows in path order.
      std::array<metal::MetalBuffer, 3> pendingIn, pendingOut, indexTables;
      for (uint32_t lane = 0; lane < 3; ++lane) {
        pendingIn[lane] = test::sharedBuffer(backend, layout.indexerPendingBytes());
        pendingOut[lane] = test::sharedBuffer(backend, layout.indexerPendingBytes());
        indexTables[lane] = owners[lane].indexTable;
        std::memset(pendingIn[lane].contents(), 0, pendingIn[lane].sizeBytes());
        std::memset(pendingOut[lane].contents(), 0x5a, pendingOut[lane].sizeBytes());
      }
      auto accepted = test::sharedBuffer(backend, 3 * sizeof(uint32_t));
      auto *acceptedPaths = static_cast<uint32_t *>(accepted.contents());
      acceptedPaths[0] = 5; acceptedPaths[1] = 1; acceptedPaths[2] = 3;
      const std::array<uint32_t, 3> anchors{};
      metal::CommandGraph commitGraph;
      ops::BlockIndexer::addCommit(commitGraph,
          {qsaScratch.qsaKeys, qsaScratch.qsaBlockKeys, 1, qsaScratch.keyLayerRows,
           accepted, lanes, anchors, pendingIn, pendingOut, indexTables, 0});
      static_cast<void>(backend.submitCommandAsync(commitGraph.dispatches()).wait());
      const auto *keys = static_cast<const uint16_t *>(qsaScratch.qsaKeys.contents());
      test::require(keys[3 * layout.indexerHeadDimension] == test::floatToBf16(12.0F),
                    "QSA saved key did not reach the committed lane");
      const std::array<std::array<uint32_t, 2>, 3> expectedRows{{{{0, 2}}, {{3, 3}}, {{4, 5}}}};
      for (uint32_t lane = 0; lane < 3; ++lane) {
        const auto *pending = static_cast<const uint16_t *>(pendingOut[lane].contents());
        const uint32_t count = lane == 1 ? 1 : 2;
        for (uint32_t row = 0; row < count; ++row)
          for (uint32_t column = 0; column < layout.indexerHeadDimension; ++column)
            test::require(pending[row * layout.indexerHeadDimension + column] ==
                              keys[expectedRows[lane][row] * layout.indexerHeadDimension + column],
                          "QSA commit retained another lane or branch's key");
      }
      std::cout << "Flash-Next mixed-owner QSA path commit PASS\n";
    }
    std::cout << "Flash-Next GGUF norms, GDN/PLE vectors and mixed-lane hyper norm PASS\n";

    const test::TemporaryDirectory hyperInjectDirectory("splash-flash-hyper-inject");
    const auto hyperInjectPath = hyperInjectDirectory.path() / "adapter.gguf";
    test::writeFile(hyperInjectPath.string() + ".splash-base.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    const uint32_t hyperWidth = flashLayout.streamWidth();
    test::gguf::Bytes q8HyperInject(uint64_t{flashLayout.hyperConnections} *
                                    hyperWidth / 32 * 34, 0);
    for (uint32_t block = 0; block < q8HyperInject.size() / 34; ++block)
      std::memcpy(q8HyperInject.data() + block * 34, &oneHalf, sizeof(oneHalf));
    for (uint32_t stream = 0; stream < flashLayout.hyperConnections; ++stream)
      q8HyperInject[(uint64_t{stream} * hyperWidth / 32) * 34 + 2] = 4;
    test::writeFile(hyperInjectPath, test::gguf::file(
        {test::gguf::stringKey("general.architecture", "qwen4exp"),
         test::gguf::stringKey("general.type", "adapter"),
         test::gguf::stringKey("adapter.type", "lora")},
        {{"blk.0.hc_attn_inject.weight", {hyperWidth, flashLayout.hyperConnections},
          model::ggml::kQ8_0, q8HyperInject}}));
    auto hyperInjectSource = std::make_shared<model::PeftAdapter>(
        hyperInjectPath, flashLayout, fingerprint);
    model::AdapterExecutionView hyperInjectView(backend, hyperInjectSource);
    const auto *savedInject = hyperInjectView.findVector(
        {0, model::AdapterVector::HyperAttentionInject});
    test::require(savedInject &&
                  hyperInjectView.residentBytes() <= hyperInjectSource->estimatedResidentBytes() &&
                  *static_cast<const float *>(savedInject->contents()) == 4.0F,
                  "GGUF Q8_0 hyper injection was not decoded and admitted");
    const auto hyperStreams = test::sharedBuffer(backend, uint64_t{hyperWidth} * sizeof(float));
    const auto hyperScale = test::sharedBuffer(backend, uint64_t{hyperWidth} * sizeof(float));
    const auto baseInject = test::sharedBuffer(
        backend, uint64_t{flashLayout.hyperConnections} * hyperWidth * sizeof(float));
    const auto hyperNormalized = test::sharedBuffer(backend, uint64_t{hyperWidth} * sizeof(uint16_t));
    const auto hyperWeights = test::sharedBuffer(
        backend, flashLayout.hyperConnections * sizeof(float));
    std::fill_n(static_cast<float *>(hyperStreams.contents()), hyperWidth, 1.0F);
    std::fill_n(static_cast<float *>(hyperScale.contents()), hyperWidth, 1.0F);
    std::fill_n(static_cast<float *>(baseInject.contents()),
                uint64_t{flashLayout.hyperConnections} * hyperWidth, 0.0F);
    const ops::HyperShape savedHyperShape{flashLayout.hiddenSize, flashLayout.hyperConnections,
                                          flashLayout.hyperRank};
    metal::CommandGraph baseInjectGraph;
    ops::HyperConnection::addNorm(baseInjectGraph, hyperStreams, {hyperScale, true},
                                  baseInject, hyperNormalized, hyperWeights, savedHyperShape, 1, hyperNormTile);
    static_cast<void>(backend.submitCommandAsync(baseInjectGraph.dispatches()).wait());
    const float baseInjectionWeight = *static_cast<const float *>(hyperWeights.contents());
    metal::CommandGraph savedInjectGraph;
    ops::HyperConnection::addNorm(savedInjectGraph, hyperStreams, {hyperScale, true},
                                  *savedInject, hyperNormalized, hyperWeights, savedHyperShape, 1, hyperNormTile);
    static_cast<void>(backend.submitCommandAsync(savedInjectGraph.dispatches()).wait());
    const float expectedInjectionWeight = 2.0F / (1.0F + std::exp(-1.0F));
    test::require(std::abs(baseInjectionWeight - 1.0F) < 1e-6F &&
                  std::abs(*static_cast<const float *>(hyperWeights.contents()) -
                           expectedInjectionWeight) < 1e-5F,
                  "saved Flash-Next hyper injection did not change its stream weight");
    std::cout << "GGUF Q8_0 Flash-Next hyper injection Metal operation PASS\n";

    const test::TemporaryDirectory fullEmbeddingDirectory("splash-full-embedding");
    test::writeFile(fullEmbeddingDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(fullEmbeddingDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":[],"r":1,"lora_alpha":1,"modules_to_save":["embed_tokens"]})");
    const std::string fullHeader =
        R"({"base_model.model.model.language_model.embed_tokens.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}})";
    std::vector<uint8_t> fullFile(sizeof(uint64_t) + fullHeader.size() + sizeof(embeddingBase));
    const uint64_t fullHeaderBytes = fullHeader.size();
    std::memcpy(fullFile.data(), &fullHeaderBytes, sizeof(fullHeaderBytes));
    std::memcpy(fullFile.data() + sizeof(fullHeaderBytes), fullHeader.data(), fullHeader.size());
    std::memcpy(fullFile.data() + sizeof(fullHeaderBytes) + fullHeader.size(),
                embeddingBase.data(), sizeof(embeddingBase));
    test::writeFile(fullEmbeddingDirectory.path() / "adapter_model.safetensors", fullFile);
    auto fullSource = std::make_shared<model::PeftAdapter>(
        fullEmbeddingDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView preparedFull(backend, fullSource);
    const auto *full = preparedFull.embeddingOverride();
    test::require(full && full->vocabulary == 2 && full->hidden == 3 && full->dtype == 0 &&
                  preparedFull.residentBytes() <= fullSource->estimatedResidentBytes(),
                  "full embedding override was not prepared within admission");
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row)
      for (uint32_t col = 0; col < 3; ++col)
        embeddingValues[row * 3 + col] = test::floatToBf16(-1);
    metal::CommandGraph fullGraph;
    ops::Embedding::addFull(fullGraph, tokenBuffer, full->weight, embeddingOutput,
                            3, full->vocabulary, full->hidden, full->dtype);
    static_cast<void>(backend.submitCommandAsync(fullGraph.dispatches()).wait());
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row)
      for (uint32_t col = 0; col < 3; ++col)
        test::require(test::bf16ToFloat(embeddingValues[row * 3 + col]) ==
                          embeddingBase[embeddingTokens[row] * 3 + col],
                      "full embedding override gather differs from saved weight");
    std::cout << "PEFT full embedding override import and gather PASS\n";

    const test::TemporaryDirectory fullHeadDirectory("splash-full-head");
    test::writeFile(fullHeadDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(fullHeadDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","r":1,"lora_alpha":1,"modules_to_save":["lm_head"]})");
    const std::string headHeader =
        R"({"base_model.model.model.language_model.lm_head.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"base_model.model.model.language_model.lm_head.modules_to_save.bias":{"dtype":"F32","shape":[2],"data_offsets":[24,32]}})";
    const std::array<float, 2> savedHeadBias{1, -2};
    std::vector<uint8_t> headFile(sizeof(uint64_t) + headHeader.size() +
                                  sizeof(embeddingBase) + sizeof(savedHeadBias));
    const uint64_t headHeaderBytes = headHeader.size();
    std::memcpy(headFile.data(), &headHeaderBytes, sizeof(headHeaderBytes));
    std::memcpy(headFile.data() + sizeof(headHeaderBytes), headHeader.data(), headHeader.size());
    std::memcpy(headFile.data() + sizeof(headHeaderBytes) + headHeader.size(),
                embeddingBase.data(), sizeof(embeddingBase));
    std::memcpy(headFile.data() + sizeof(headHeaderBytes) + headHeader.size() + sizeof(embeddingBase),
                savedHeadBias.data(), sizeof(savedHeadBias));
    test::writeFile(fullHeadDirectory.path() / "adapter_model.safetensors", headFile);
    auto fullHeadSource = std::make_shared<model::PeftAdapter>(
        fullHeadDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView preparedHead(backend, fullHeadSource);
    const auto *headWeight = preparedHead.headOverride();
    const auto *headBias = preparedHead.find({embedSmall.layers, model::PeftProjection::OutputHead, 0});
    test::require(headWeight && headWeight->vocabulary == 2 && headWeight->hidden == 3 &&
                  headBias && !headBias->rank && headBias->baseBias &&
                  preparedHead.residentBytes() <= fullHeadSource->estimatedResidentBytes(),
                  "full output-head and saved bias were not prepared within admission");
    const std::array<float, 9> headInputs{1, 2, 3, 2, -1, 0, 0, 1, -1};
    const auto headInput = test::sharedBuffer(backend, headInputs.size() * sizeof(uint16_t));
    const auto headOutput = test::sharedBuffer(backend, 3 * 2 * sizeof(float));
    for (uint32_t i = 0; i < headInputs.size(); ++i)
      static_cast<uint16_t *>(headInput.contents())[i] = test::floatToBf16(headInputs[i]);
    metal::CommandGraph headGraph;
    ops::addFullHead(headGraph, headInput, headWeight->weight, headOutput, 3, 2, 3, headWeight->dtype);
    ops::addLoRAFloatOutput(headGraph, headInput, *headBias, headOutput, {}, 0, 3, 3, 2);
    static_cast<void>(backend.submitCommandAsync(headGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 3; ++row)
      for (uint32_t column = 0; column < 2; ++column) {
        float expected = 0;
        for (uint32_t feature = 0; feature < 3; ++feature)
          expected += headInputs[row * 3 + feature] * embeddingBase[column * 3 + feature];
        test::require(std::abs(static_cast<float *>(headOutput.contents())[row * 2 + column] -
                               (expected + savedHeadBias[column])) < 1e-5F,
                      "full output-head projection or saved module bias differs from saved weight");
      }
    const auto widerHeadOutput = test::sharedBuffer(backend, 3 * 4 * sizeof(float));
    std::fill_n(static_cast<float *>(widerHeadOutput.contents()), 12, -99.0F);
    metal::CommandGraph widerHeadGraph;
    ops::addFullHead(widerHeadGraph, headInput, headWeight->weight,
                     widerHeadOutput, 3, 2, 3, headWeight->dtype, 4);
    static_cast<void>(backend.submitCommandAsync(widerHeadGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 3; ++row) {
      for (uint32_t column = 0; column < 2; ++column)
        test::require(std::abs(static_cast<float *>(widerHeadOutput.contents())[row * 4 + column] -
                               (static_cast<float *>(headOutput.contents())[row * 2 + column] -
                                savedHeadBias[column])) < 1e-5F,
                      "full output-head strided row differs from saved weights");
      test::require(static_cast<float *>(widerHeadOutput.contents())[row * 4 + 2] == -99.0F &&
                    static_cast<float *>(widerHeadOutput.contents())[row * 4 + 3] == -99.0F,
                    "full output-head strided row overwrote adjacent vocabulary columns");
    }
    const std::array<uint16_t, 6> halfHead{0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600};
    const auto compactHeadWeight = test::sharedBuffer(backend, sizeof(halfHead));
    for (uint32_t dtype : {1U, 2U}) {
      for (uint32_t i = 0; i < halfHead.size(); ++i)
        static_cast<uint16_t *>(compactHeadWeight.contents())[i] =
            dtype == 1 ? test::floatToBf16(embeddingBase[i]) : halfHead[i];
      metal::CommandGraph compactHeadGraph;
      ops::addFullHead(compactHeadGraph, headInput, compactHeadWeight, headOutput, 3, 2, 3, dtype);
      static_cast<void>(backend.submitCommandAsync(compactHeadGraph.dispatches()).wait());
      for (uint32_t row = 0; row < 3; ++row)
        for (uint32_t column = 0; column < 2; ++column) {
          float expected = 0;
          for (uint32_t feature = 0; feature < 3; ++feature)
            expected += headInputs[row * 3 + feature] * embeddingBase[column * 3 + feature];
          test::require(std::abs(static_cast<float *>(headOutput.contents())[row * 2 + column] - expected) < 1e-5F,
                        "compact full output-head projection differs from saved weight");
        }
    }
    std::cout << "PEFT full output-head override import and F32/BF16/F16 projection PASS\n";

    const test::TemporaryDirectory expandedDirectory("splash-expanded-vocabulary");
    test::writeFile(expandedDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(expandedDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","r":1,"lora_alpha":1,"modules_to_save":["embed_tokens","lm_head"]})");
    test::writeFile(expandedDirectory.path() / "tokenizer_config.json", "{}");
    const std::string expandedHeader =
        R"({"base_model.model.model.language_model.embed_tokens.weight":{"dtype":"F32","shape":[3,3],"data_offsets":[0,36]},"base_model.model.model.language_model.lm_head.weight":{"dtype":"F32","shape":[3,3],"data_offsets":[36,72]}})";
    const std::array<float, 9> expandedWeights{1, 0, 0, 0, 1, 0, 0, 0, 2};
    std::vector<uint8_t> expandedFile(sizeof(uint64_t) + expandedHeader.size() +
                                       2 * sizeof(expandedWeights));
    const uint64_t expandedHeaderBytes = expandedHeader.size();
    std::memcpy(expandedFile.data(), &expandedHeaderBytes, sizeof(expandedHeaderBytes));
    std::memcpy(expandedFile.data() + sizeof(expandedHeaderBytes), expandedHeader.data(), expandedHeader.size());
    std::memcpy(expandedFile.data() + sizeof(expandedHeaderBytes) + expandedHeader.size(),
                expandedWeights.data(), sizeof(expandedWeights));
    std::memcpy(expandedFile.data() + sizeof(expandedHeaderBytes) + expandedHeader.size() +
                    sizeof(expandedWeights), expandedWeights.data(), sizeof(expandedWeights));
    test::writeFile(expandedDirectory.path() / "adapter_model.safetensors", expandedFile);
    auto expandedSource = std::make_shared<model::PeftAdapter>(
        expandedDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView expandedView(backend, expandedSource);
    test::require(expandedView.vocabularySize() == 3 &&
                  expandedView.embeddingOverride() && expandedView.headOverride(),
                  "expanded PEFT vocabulary was not bound to both saved tables");
    const auto expandedToken = test::sharedBuffer(backend, sizeof(uint32_t));
    *static_cast<uint32_t *>(expandedToken.contents()) = 2;
    const auto expandedEmbedding = test::sharedBuffer(backend, 3 * sizeof(uint16_t));
    const auto expandedLogits = test::sharedBuffer(backend, 4 * sizeof(float));
    std::fill_n(static_cast<float *>(expandedLogits.contents()), 4, -99.0F);
    metal::CommandGraph expandedGraph;
    ops::Embedding::addFull(expandedGraph, expandedToken,
                            expandedView.embeddingOverride()->weight, expandedEmbedding,
                            1, 3, 3, expandedView.embeddingOverride()->dtype);
    ops::addFullHead(expandedGraph, expandedEmbedding, expandedView.headOverride()->weight,
                     expandedLogits, 1, 3, 3, expandedView.headOverride()->dtype, 4);
    ops::fillHeadTail(expandedGraph, expandedLogits, 1, 4, 3);
    static_cast<void>(backend.submitCommandAsync(expandedGraph.dispatches()).wait());
    const auto *expandedOutput = static_cast<const float *>(expandedLogits.contents());
    test::require(test::bf16ToFloat(static_cast<const uint16_t *>(expandedEmbedding.contents())[2]) == 2 &&
                  expandedOutput[0] == 0 && expandedOutput[1] == 0 && expandedOutput[2] == 4 &&
                  std::isinf(expandedOutput[3]) && expandedOutput[3] < 0,
                  "expanded PEFT token gather or strided output head is incorrect");
    *static_cast<uint32_t *>(expandedToken.contents()) = 4;
    std::fill_n(static_cast<uint16_t *>(expandedEmbedding.contents()), 3, uint16_t{0x5a5a});
    metal::CommandGraph outOfRangeEmbedding;
    ops::Embedding::addFull(outOfRangeEmbedding, expandedToken, expandedView.embeddingOverride()->weight,
                            expandedEmbedding, 1, 3, 3, expandedView.embeddingOverride()->dtype);
    static_cast<void>(backend.submitCommandAsync(outOfRangeEmbedding.dispatches()).wait());
    for (uint32_t column = 0; column < 3; ++column)
      test::require(static_cast<const uint16_t *>(expandedEmbedding.contents())[column] ==
                        test::floatToBf16(expandedWeights[column]),
                    "full embedding did not initialize an out-of-range token from row zero");
    *static_cast<uint32_t *>(expandedToken.contents()) = 2;
    std::cout << "PEFT expanded vocabulary import, gather, head and tail PASS\n";

    const test::TemporaryDirectory sparseExpandedDirectory("splash-expanded-token-rows");
    test::writeFile(sparseExpandedDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(sparseExpandedDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":[],"r":1,"lora_alpha":1,"trainable_token_indices":{"embed_tokens":[2],"lm_head":[2]}})");
    test::writeFile(sparseExpandedDirectory.path() / "tokenizer_config.json", "{}");
    const std::string sparseExpandedHeader =
        R"({"base_model.model.model.language_model.embed_tokens.token_adapter.trainable_tokens_delta":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]},"base_model.model.model.language_model.lm_head.token_adapter.trainable_tokens_delta":{"dtype":"F32","shape":[1,3],"data_offsets":[12,24]}})";
    const std::array<float, 3> addedRow{0, 0, 2};
    std::vector<uint8_t> sparseExpandedFile(sizeof(uint64_t) + sparseExpandedHeader.size() +
                                             2 * sizeof(addedRow));
    const uint64_t sparseExpandedHeaderBytes = sparseExpandedHeader.size();
    std::memcpy(sparseExpandedFile.data(), &sparseExpandedHeaderBytes,
                sizeof(sparseExpandedHeaderBytes));
    std::memcpy(sparseExpandedFile.data() + sizeof(sparseExpandedHeaderBytes),
                sparseExpandedHeader.data(), sparseExpandedHeader.size());
    std::memcpy(sparseExpandedFile.data() + sizeof(sparseExpandedHeaderBytes) +
                    sparseExpandedHeader.size(), addedRow.data(), sizeof(addedRow));
    std::memcpy(sparseExpandedFile.data() + sizeof(sparseExpandedHeaderBytes) +
                    sparseExpandedHeader.size() + sizeof(addedRow), addedRow.data(), sizeof(addedRow));
    test::writeFile(sparseExpandedDirectory.path() / "adapter_model.safetensors", sparseExpandedFile);
    auto sparseExpandedSource = std::make_shared<model::PeftAdapter>(
        sparseExpandedDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView sparseExpandedView(backend, sparseExpandedSource);
    const auto *addedEmbedding = sparseExpandedView.sparseEmbeddingOverride();
    const auto *addedHead = sparseExpandedView.sparseHeadOverride();
    test::require(sparseExpandedView.vocabularySize() == 3 && addedEmbedding && addedHead,
                  "expanded trainable-token rows were not prepared");
    std::fill_n(static_cast<uint16_t *>(expandedEmbedding.contents()), 3, test::floatToBf16(-1));
    std::fill_n(static_cast<float *>(expandedLogits.contents()), 4, -99.0F);
    metal::CommandGraph sparseExpandedGraph;
    ops::Embedding::addSparse(sparseExpandedGraph, expandedToken, addedEmbedding->rows,
                              addedEmbedding->tokenToRow, expandedEmbedding,
                              0, 1, addedEmbedding->count, 3, addedEmbedding->dtype);
    ops::addSparseHead(sparseExpandedGraph, expandedEmbedding, addedHead->rows,
                       addedHead->tokenToRow, expandedLogits,
                       0, 1, addedHead->count, 4, 3, addedHead->dtype);
    static_cast<void>(backend.submitCommandAsync(sparseExpandedGraph.dispatches()).wait());
    test::require(test::bf16ToFloat(static_cast<const uint16_t *>(expandedEmbedding.contents())[2]) == 2 &&
                  static_cast<const float *>(expandedLogits.contents())[2] == 4,
                  "expanded trainable-token input or output row is incorrect");
    std::cout << "PEFT expanded trainable-token input and output rows PASS\n";

    // A mixed batch projects only compact base lanes, then scatters F32 logits
    // in descending order so an in-place destination cannot erase a later source.
    const auto mixedLogits = test::sharedBuffer(backend, 4 * 3 * sizeof(float));
    const std::array<float, 12> compactValues{10, 11, 12, 20, 21, 22,
                                               -1, -1, -1, -2, -2, -2};
    std::memcpy(mixedLogits.contents(), compactValues.data(), sizeof(compactValues));
    metal::CommandGraph mixedHeadGraph;
    ops::RowCopy::addFloat(mixedHeadGraph, mixedLogits, {1, 3, 0}, mixedLogits, {3, 3, 0}, 1, 3);
    ops::RowCopy::addFloat(mixedHeadGraph, mixedLogits, {0, 3, 0}, mixedLogits, {1, 3, 0}, 1, 3);
    static_cast<void>(backend.submitCommandAsync(mixedHeadGraph.dispatches()).wait());
    const float *mixedHeadRows = static_cast<const float *>(mixedLogits.contents());
    for (uint32_t column = 0; column < 3; ++column)
      test::require(mixedHeadRows[3 + column] == compactValues[column] &&
                    mixedHeadRows[9 + column] == compactValues[3 + column],
                    "mixed-head base logits scatter corrupted a compact source row");
    std::cout << "Mixed full-head F32 base-logit scatter PASS\n";

    const test::TemporaryDirectory sparseDirectory("splash-trainable-tokens");
    test::writeFile(sparseDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(sparseDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":[],"r":1,"lora_alpha":1,"trainable_token_indices":[1]})");
    const std::string sparseHeader =
        R"({"base_model.model.model.language_model.embed_tokens.token_adapter.trainable_tokens_delta":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]}})";
    const std::array<float, 3> sparseValues{7, 8, 9};
    std::vector<uint8_t> sparseFile(sizeof(uint64_t) + sparseHeader.size() + sizeof(sparseValues));
    const uint64_t sparseHeaderBytes = sparseHeader.size();
    std::memcpy(sparseFile.data(), &sparseHeaderBytes, sizeof(sparseHeaderBytes));
    std::memcpy(sparseFile.data() + sizeof(sparseHeaderBytes), sparseHeader.data(), sparseHeader.size());
    std::memcpy(sparseFile.data() + sizeof(sparseHeaderBytes) + sparseHeader.size(),
                sparseValues.data(), sizeof(sparseValues));
    test::writeFile(sparseDirectory.path() / "adapter_model.safetensors", sparseFile);
    auto sparseSource = std::make_shared<model::PeftAdapter>(sparseDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView preparedSparse(backend, sparseSource);
    const auto *sparse = preparedSparse.sparseEmbeddingOverride();
    test::require(sparse && sparse->count == 1 && sparse->hidden == 3 &&
                  preparedSparse.residentBytes() <= sparseSource->estimatedResidentBytes(),
                  "trainable token rows were not prepared within admission");
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row)
      for (uint32_t col = 0; col < 3; ++col)
        embeddingValues[row * 3 + col] =
            test::floatToBf16(embeddingBase[embeddingTokens[row] * 3 + col]);
    metal::CommandGraph sparseGraph;
    ops::Embedding::addSparse(sparseGraph, tokenBuffer, sparse->rows, sparse->tokenToRow,
                              embeddingOutput, 0, 3, sparse->count, sparse->hidden, sparse->dtype);
    static_cast<void>(backend.submitCommandAsync(sparseGraph.dispatches()).wait());
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row)
      for (uint32_t col = 0; col < 3; ++col)
        test::require(test::bf16ToFloat(embeddingValues[row * 3 + col]) ==
                          (embeddingTokens[row] == 1 ? sparseValues[col] : embeddingBase[col]),
                      "trainable token row replacement differs from PEFT's saved values");
    std::cout << "PEFT trainable token row import and replacement PASS\n";

    const test::TemporaryDirectory unorderedTokensDirectory("splash-unordered-trainable-tokens");
    test::writeFile(unorderedTokensDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(unorderedTokensDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":[],"r":1,"lora_alpha":1,"trainable_token_indices":[1,0]})");
    const std::string unorderedHeader =
        R"({"base_model.model.model.language_model.embed_tokens.token_adapter.trainable_tokens_delta":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}})";
    const std::array<float, 6> unorderedValues{7, 8, 9, 10, 11, 12};
    std::vector<uint8_t> unorderedFile(sizeof(uint64_t) + unorderedHeader.size() + sizeof(unorderedValues));
    const uint64_t unorderedHeaderBytes = unorderedHeader.size();
    std::memcpy(unorderedFile.data(), &unorderedHeaderBytes, sizeof(unorderedHeaderBytes));
    std::memcpy(unorderedFile.data() + sizeof(unorderedHeaderBytes), unorderedHeader.data(), unorderedHeader.size());
    std::memcpy(unorderedFile.data() + sizeof(unorderedHeaderBytes) + unorderedHeader.size(),
                unorderedValues.data(), sizeof(unorderedValues));
    test::writeFile(unorderedTokensDirectory.path() / "adapter_model.safetensors", unorderedFile);
    auto unorderedSource = std::make_shared<model::PeftAdapter>(
        unorderedTokensDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView preparedUnordered(backend, unorderedSource);
    const auto *unordered = preparedUnordered.sparseEmbeddingOverride();
    test::require(unordered && unordered->count == 2, "unordered token row map was not prepared");
    metal::CommandGraph unorderedGraph;
    ops::Embedding::addSparse(unorderedGraph, tokenBuffer, unordered->rows, unordered->tokenToRow,
                              embeddingOutput, 0, 3, unordered->count, unordered->hidden, unordered->dtype);
    static_cast<void>(backend.submitCommandAsync(unorderedGraph.dispatches()).wait());
    for (uint32_t row = 0; row < embeddingTokens.size(); ++row)
      for (uint32_t col = 0; col < 3; ++col)
        test::require(test::bf16ToFloat(embeddingValues[row * 3 + col]) ==
                          unorderedValues[(embeddingTokens[row] == 1 ? 0 : 1) * 3 + col],
                      "trainable token row map lost saved-row order");
    std::cout << "PEFT unordered trainable token indices PASS\n";

    const test::TemporaryDirectory sparseHeadDirectory("splash-trainable-head");
    test::writeFile(sparseHeadDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(sparseHeadDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":[],"r":1,"lora_alpha":1,"ensure_weight_tying":true,"trainable_token_indices":{"lm_head":[1]}})");
    const std::string sparseHeadHeader =
        R"({"base_model.model.model.language_model.lm_head.token_adapter.trainable_tokens_delta":{"dtype":"F32","shape":[1,3],"data_offsets":[0,12]}})";
    const std::array<float, 3> sparseHeadValues{1, 0, -1};
    std::vector<uint8_t> sparseHeadFile(sizeof(uint64_t) + sparseHeadHeader.size() + sizeof(sparseHeadValues));
    const uint64_t sparseHeadHeaderBytes = sparseHeadHeader.size();
    std::memcpy(sparseHeadFile.data(), &sparseHeadHeaderBytes, sizeof(sparseHeadHeaderBytes));
    std::memcpy(sparseHeadFile.data() + sizeof(sparseHeadHeaderBytes),
                sparseHeadHeader.data(), sparseHeadHeader.size());
    std::memcpy(sparseHeadFile.data() + sizeof(sparseHeadHeaderBytes) + sparseHeadHeader.size(),
                sparseHeadValues.data(), sizeof(sparseHeadValues));
    test::writeFile(sparseHeadDirectory.path() / "adapter_model.safetensors", sparseHeadFile);
    auto sparseHeadSource = std::make_shared<model::PeftAdapter>(
        sparseHeadDirectory.path(), embedSmall, fingerprint);
    model::AdapterExecutionView preparedSparseHead(backend, sparseHeadSource);
    const auto *sparseHead = preparedSparseHead.sparseHeadOverride();
    test::require(sparseHead && sparseHead->count == 1 && sparseHead->hidden == 3 &&
                  preparedSparseHead.residentBytes() <= sparseHeadSource->estimatedResidentBytes(),
                  "trainable output-head rows were not prepared within admission");
    metal::CommandGraph sparseHeadGraph;
    ops::addSparseHead(sparseHeadGraph, headInput, sparseHead->rows, sparseHead->tokenToRow,
                       headOutput, 0, 3, sparseHead->count, 2, 3, sparseHead->dtype);
    static_cast<void>(backend.submitCommandAsync(sparseHeadGraph.dispatches()).wait());
    for (uint32_t row = 0; row < 3; ++row) {
      float original = 0, replaced = 0;
      for (uint32_t feature = 0; feature < 3; ++feature) {
        original += headInputs[row * 3 + feature] * embeddingBase[feature];
        replaced += headInputs[row * 3 + feature] * sparseHeadValues[feature];
      }
      const float *actual = static_cast<float *>(headOutput.contents()) + row * 2;
      test::require(std::abs(actual[0] - original) < 1e-5F &&
                    std::abs(actual[1] - replaced) < 1e-5F,
                    "trainable output-head row replacement differs from saved values");
    }
    std::cout << "PEFT trainable output-head row import and replacement PASS\n";

    const test::TemporaryDirectory visionDirectory("splash-peft-vision-lora");
    test::writeFile(visionDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint +
                    "\",\"model_layout_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(visionDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["patch_embed.proj","attn.qkv","merger.linear_fc1","merger.linear_fc2"],"modules_to_save":["merger.norm","blocks.0.attn.proj"],"r":1,"lora_alpha":1,"lora_bias":true,"bias":"all"})");
    std::string visionHeader = "{";
    std::vector<float> visionData;
    const auto visionTensor = [&](std::string name, std::string shape, size_t elements,
                                  float firstValue = 0.0F) {
      if (visionData.size()) visionHeader += ",";
      const size_t begin = visionData.size() * sizeof(float);
      visionData.resize(visionData.size() + elements, 0.0F);
      visionData[begin / sizeof(float)] = firstValue;
      visionHeader += "\"base_model.model.model.visual." + name +
          "\":{\"dtype\":\"F32\",\"shape\":" + shape +
          ",\"data_offsets\":[" + std::to_string(begin) + "," +
          std::to_string(visionData.size() * sizeof(float)) + "]}";
    };
    visionTensor("patch_embed.proj.lora_A.weight", "[1,3,2,16,16]", 1536);
    visionTensor("patch_embed.proj.lora_B.weight", "[1152,1,1,1,1]", 1152);
    visionTensor("patch_embed.proj.lora_B.bias", "[1152]", 1152);
    visionTensor("blocks.0.attn.qkv.lora_A.weight", "[1,1152]", 1152);
    visionTensor("blocks.0.attn.qkv.lora_B.weight", "[3456,1]", 3456);
    visionTensor("blocks.0.attn.qkv.lora_B.bias", "[3456]", 3456);
    visionTensor("blocks.0.attn.proj.modules_to_save.default.weight",
                 "[1152,1152]", 1152 * 1152, 1.0F);
    visionTensor("blocks.0.attn.proj.modules_to_save.default.bias", "[1152]", 1152, 3.0F);
    visionTensor("blocks.0.mlp.linear_fc1.bias", "[4304]", 4304, 3.0F);
    visionTensor("merger.linear_fc1.lora_A.weight", "[1,4608]", 4608);
    visionTensor("merger.linear_fc1.lora_B.weight", "[4608,1]", 4608);
    visionTensor("merger.linear_fc1.lora_B.bias", "[4608]", 4608);
    visionTensor("merger.linear_fc2.lora_A.weight", "[1,4608]", 4608, 1.0F);
    visionTensor("merger.linear_fc2.lora_B.weight", "[2048,1]", 2048, 1.0F);
    visionTensor("merger.linear_fc2.lora_B.bias", "[2048]", 2048, 1.0F);
    visionTensor("merger.linear_fc2.bias", "[2048]", 2048, 2.0F);
    visionTensor("merger.norm.modules_to_save.default.weight", "[1152]", 1152, 2.0F);
    visionTensor("merger.norm.modules_to_save.default.bias", "[1152]", 1152, 1.0F);
    visionHeader += "}";
    std::vector<uint8_t> visionFile(sizeof(uint64_t) + visionHeader.size() + visionData.size() * sizeof(float));
    const uint64_t visionHeaderBytes = visionHeader.size();
    std::memcpy(visionFile.data(), &visionHeaderBytes, sizeof(visionHeaderBytes));
    std::memcpy(visionFile.data() + sizeof(visionHeaderBytes), visionHeader.data(), visionHeader.size());
    std::memcpy(visionFile.data() + sizeof(visionHeaderBytes) + visionHeader.size(),
                visionData.data(), visionData.size() * sizeof(float));
    test::writeFile(visionDirectory.path() / "adapter_model.safetensors", visionFile);
    ops::VisionLayout visionLayout;
    visionLayout.outputHiddenSize = 2048;
    model::QwenTargetDimensions visionTarget = embedSmall;
    visionTarget.hiddenSize = visionLayout.outputHiddenSize;
    auto visionSource = std::make_shared<model::PeftAdapter>(
        visionDirectory.path(), visionTarget, fingerprint, visionLayout, fingerprint);
    test::require(visionSource->pairs().size() == 4,
                  "vision patch, block, and merger factors were not all imported");
    model::AdapterExecutionView preparedVision(backend, visionSource);
    const auto *visionMergerDown = preparedVision.findVision(
        visionLayout.depth, model::PeftProjection::VisionMergerDown);
    const auto *savedVisionBias = preparedVision.findVisionOverride(
        {visionLayout.depth, model::VisionSavedTensor::MergerDownBias});
    const auto *savedMlpBias = preparedVision.findVisionOverride(
        {0, model::VisionSavedTensor::MlpUpBias});
    const auto *savedNormWeight = preparedVision.findVisionOverride(
        {visionLayout.depth, model::VisionSavedTensor::MergerNormWeight});
    const auto *savedNormBias = preparedVision.findVisionOverride(
        {visionLayout.depth, model::VisionSavedTensor::MergerNormBias});
    const auto *savedAttentionWeight = preparedVision.findVisionOverride(
        {0, model::VisionSavedTensor::AttentionOutputWeight});
    const auto *savedAttentionBias = preparedVision.findVisionOverride(
        {0, model::VisionSavedTensor::AttentionOutputBias});
    test::require(preparedVision.hasVisionLayers() &&
                  preparedVision.findVision(visionLayout.depth, model::PeftProjection::VisionPatch) &&
                  preparedVision.findVision(0, model::PeftProjection::VisionQkv) &&
                  preparedVision.findVision(visionLayout.depth, model::PeftProjection::VisionMergerUp) &&
                  visionMergerDown && visionMergerDown->bias &&
                  savedVisionBias && savedMlpBias && savedNormWeight && savedNormBias &&
                  savedAttentionWeight && savedAttentionBias &&
                  static_cast<const uint16_t *>(savedVisionBias->contents())[0] == test::floatToBf16(2.0F) &&
                  savedMlpBias->sizeBytes() == visionLayout.paddedIntermediateSize * sizeof(uint16_t) &&
                  static_cast<const uint16_t *>(savedMlpBias->contents())[0] == test::floatToBf16(3.0F) &&
                  static_cast<const uint16_t *>(savedMlpBias->contents())[visionLayout.intermediateSize] == 0 &&
                  preparedVision.residentBytes() <= visionSource->estimatedResidentBytes(),
                  "vision factors were not prepared at their operation boundaries");
    std::cout << "PEFT vision patch, block, and merger import and preparation PASS\n";

    {
      const test::TemporaryDirectory directory("splash-peft-vision-tower-spelling");
      test::writeFile(directory.path() / "splash_base_binding.json",
                      "{\"target_model_sha256\":\"" + fingerprint +
                      "\",\"model_layout_sha256\":\"" + fingerprint + "\"}");
      test::writeFile(directory.path() / "adapter_config.json",
                      R"({"peft_type":"LORA","target_modules":["patch_embed.proj","attn.qkv","merger.linear_fc1","merger.linear_fc2"],"modules_to_save":["merger.norm","blocks.0.attn.proj"],"r":1,"lora_alpha":1,"lora_bias":true,"bias":"all"})");
      std::string header = visionHeader;
      for (size_t pos = 0; (pos = header.find(".visual.", pos)) != std::string::npos;) {
        header.replace(pos, sizeof(".visual.") - 1, ".vision_tower.");
        pos += sizeof(".vision_tower.") - 1;
      }
      const uint64_t size = header.size();
      std::vector<uint8_t> file(sizeof(size) + size + visionData.size() * sizeof(float));
      std::memcpy(file.data(), &size, sizeof(size));
      std::memcpy(file.data() + sizeof(size), header.data(), size);
      std::memcpy(file.data() + sizeof(size) + size, visionData.data(), visionData.size() * sizeof(float));
      test::writeFile(directory.path() / "adapter_model.safetensors", file);
      auto source = std::make_shared<model::PeftAdapter>(
          directory.path(), visionTarget, fingerprint, visionLayout, fingerprint);
      model::AdapterExecutionView view(backend, source);
      const auto *saved = view.findVisionOverride({0, model::VisionSavedTensor::AttentionOutputBias});
      test::require(view.findVision(0, model::PeftProjection::VisionQkv) && saved &&
                    static_cast<const uint16_t *>(saved->contents())[0] ==
                        static_cast<const uint16_t *>(savedAttentionBias->contents())[0],
                    "vision_tower spelling changed factor or saved replacement mapping");
    }

    const test::TemporaryDirectory incompleteVisionDirectory("splash-peft-incomplete-vision-modules");
    test::writeFile(incompleteVisionDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint +
                    "\",\"model_layout_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(incompleteVisionDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","target_modules":["patch_embed.proj","attn.qkv","merger.linear_fc1","merger.linear_fc2"],"modules_to_save":["merger.norm","attn.proj"],"r":1,"lora_alpha":1,"lora_bias":true,"bias":"all"})");
    test::writeFile(incompleteVisionDirectory.path() / "adapter_model.safetensors", visionFile);
    bool rejectedIncompleteVision = false;
    try {
      static_cast<void>(model::PeftAdapter(incompleteVisionDirectory.path(), visionTarget,
                                           fingerprint, visionLayout, fingerprint));
    } catch (const std::exception &error) {
      rejectedIncompleteVision = std::string(error.what()).find("missing selected block weights") !=
          std::string::npos;
    }
    test::require(rejectedIncompleteVision,
                  "broad modules_to_save selector accepted a partial vision block set");

    const auto savedGemmInput = test::sharedBuffer(
        backend, ops::DenseLinear::paddedRows(64) * visionLayout.hiddenSize * sizeof(uint16_t));
    const auto savedGemmOutput = test::sharedBuffer(
        backend, 64 * visionLayout.hiddenSize * sizeof(uint16_t));
    std::memset(savedGemmInput.contents(), 0, savedGemmInput.sizeBytes());
    std::memset(savedGemmOutput.contents(), 0, savedGemmOutput.sizeBytes());
    static_cast<uint16_t *>(savedGemmInput.contents())[0] = test::floatToBf16(2.0F);
    metal::CommandGraph savedGemmGraph;
    ops::DenseLinear dense(backend.capabilities());
    dense.add(savedGemmGraph, ops::DenseWeights{*savedAttentionWeight, *savedAttentionBias},
              visionLayout.hiddenSize, visionLayout.hiddenSize, savedGemmInput, savedGemmOutput, 64);
    static_cast<void>(backend.submitCommandAsync(savedGemmGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(savedGemmOutput.contents())[0] ==
                  test::floatToBf16(5.0F),
                  "saved full vision projection did not replace weight and bias");

    const auto visionNormInput = test::sharedBuffer(backend, visionLayout.hiddenSize * sizeof(float));
    const auto visionNormOutput = test::sharedBuffer(backend, visionLayout.hiddenSize * sizeof(uint16_t));
    auto *normValues = static_cast<float *>(visionNormInput.contents());
    for (uint32_t i = 0; i < visionLayout.hiddenSize; ++i)
      normValues[i] = i & 1 ? 3.0F : 1.0F;
    metal::CommandGraph savedNormGraph;
    ops::Normalization::addLayer(savedNormGraph, visionNormInput,
                                 ops::LayerNormWeights{*savedNormWeight, *savedNormBias},
                                 visionNormOutput, visionLayout.hiddenSize, 1, SPLASH_VISION_NORM_EPSILON);
    static_cast<void>(backend.submitCommandAsync(savedNormGraph.dispatches()).wait());
    test::require(std::abs(test::bf16ToFloat(
        static_cast<const uint16_t *>(visionNormOutput.contents())[0]) + 1.0F) < 0.02F,
        "saved vision norm weight and bias did not replace the installed values");

    // A two-by-two patch grid exercises the actual encoder and merger with
    // one adapted output, using shared zero weights across all 27 blocks.
    ops::VisionWeights syntheticVision;
    syntheticVision.layout = visionLayout;
    const auto zeroVisionWeights = test::sharedBuffer(
        backend, uint64_t{visionLayout.mergedHiddenSize} * visionLayout.mergedHiddenSize * sizeof(uint16_t));
    std::memset(zeroVisionWeights.contents(), 0, zeroVisionWeights.sizeBytes());
    const auto zeroVisionBias = test::sharedBuffer(backend, visionLayout.mergedHiddenSize * sizeof(uint16_t));
    std::memset(zeroVisionBias.contents(), 0, zeroVisionBias.sizeBytes());
    const auto oneVisionBias = test::sharedBuffer(backend, visionLayout.mergedHiddenSize * sizeof(uint16_t));
    const auto oneVisionNorm = test::sharedBuffer(backend, visionLayout.hiddenSize * sizeof(uint16_t));
    std::fill_n(static_cast<uint16_t *>(oneVisionBias.contents()), visionLayout.mergedHiddenSize,
                test::floatToBf16(1.0F));
    std::fill_n(static_cast<uint16_t *>(oneVisionNorm.contents()), visionLayout.hiddenSize,
                test::floatToBf16(1.0F));
    const ops::DenseWeights zeroAffine{zeroVisionWeights, zeroVisionBias};
    const ops::LayerNormWeights unitNorm{oneVisionNorm, zeroVisionBias};
    syntheticVision.patchEmbedding = zeroAffine;
    syntheticVision.positionTable = zeroVisionWeights;
    syntheticVision.blocks.assign(visionLayout.depth,
        ops::VisionBlock{unitNorm, zeroAffine, zeroAffine, unitNorm, zeroAffine, zeroAffine});
    syntheticVision.mergerNorm = unitNorm;
    syntheticVision.mergerUpProjection = {zeroVisionWeights, oneVisionBias};
    syntheticVision.mergerDownProjection = zeroAffine;
    ops::Vision visionEncoder(backend, syntheticVision, 4);
    const ops::ImageGrid tinyGrid{2, 2};
    const auto tinyPixels = test::sharedBuffer(backend, tinyGrid.pixelBytes(visionLayout.patchSize));
    std::memset(tinyPixels.contents(), 127, tinyPixels.sizeBytes());
    const uint64_t tinyEmbeddingBytes = uint64_t{tinyGrid.mergedTokens()} *
        visionLayout.outputHiddenSize * sizeof(uint16_t);
    const auto baseVisionOutput = test::sharedBuffer(backend, tinyEmbeddingBytes);
    const auto adaptedVisionOutput = test::sharedBuffer(backend, tinyEmbeddingBytes);
    metal::CommandGraph baseVisionGraph;
    visionEncoder.encode(baseVisionGraph, tinyGrid, tinyPixels, baseVisionOutput);
    static_cast<void>(backend.submitCommandAsync(baseVisionGraph.dispatches()).wait());
    metal::CommandGraph adaptedVisionGraph;
    visionEncoder.encode(adaptedVisionGraph, tinyGrid, tinyPixels, adaptedVisionOutput,
                         &preparedVision);
    static_cast<void>(backend.submitCommandAsync(adaptedVisionGraph.dispatches()).wait());
    const auto *baseVisionValues = static_cast<const uint16_t *>(baseVisionOutput.contents());
    const auto *adaptedVisionValues = static_cast<const uint16_t *>(adaptedVisionOutput.contents());
    test::require(baseVisionValues[0] == test::floatToBf16(0.0F) &&
                  test::bf16ToFloat(adaptedVisionValues[0]) > 2.5F &&
                  adaptedVisionValues[1] == baseVisionValues[1],
                  "vision adapter was not applied at the merger output");
    std::cout << "Vision encoder applied LoRA to image embeddings PASS\n";

    const test::TemporaryDirectory visionBiasDirectory("splash-peft-vision-bias-only");
    test::writeFile(visionBiasDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint +
                    "\",\"model_layout_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(visionBiasDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","r":1,"lora_alpha":1,"bias":"all"})");
    std::vector<uint16_t> standaloneVisionBias(visionLayout.outputHiddenSize, 0);
    standaloneVisionBias[0] = test::floatToBf16(2.0F);
    const std::string biasName = "base_model.model.model.visual.merger.linear_fc2.bias";
    const std::string biasHeader = "{\"" + biasName + "\":{\"dtype\":\"BF16\",\"shape\":[" +
        std::to_string(visionLayout.outputHiddenSize) + "],\"data_offsets\":[0," +
        std::to_string(standaloneVisionBias.size() * sizeof(uint16_t)) + "]}}";
    std::vector<uint8_t> biasFile(sizeof(uint64_t) + biasHeader.size() +
                                  standaloneVisionBias.size() * sizeof(uint16_t));
    const uint64_t biasHeaderBytes = biasHeader.size();
    std::memcpy(biasFile.data(), &biasHeaderBytes, sizeof(biasHeaderBytes));
    std::memcpy(biasFile.data() + sizeof(biasHeaderBytes), biasHeader.data(), biasHeader.size());
    std::memcpy(biasFile.data() + sizeof(biasHeaderBytes) + biasHeader.size(),
                standaloneVisionBias.data(), standaloneVisionBias.size() * sizeof(uint16_t));
    test::writeFile(visionBiasDirectory.path() / "adapter_model.safetensors", biasFile);
    auto standaloneVisionSource = std::make_shared<model::PeftAdapter>(
        visionBiasDirectory.path(), visionTarget, fingerprint, visionLayout, fingerprint);
    model::AdapterExecutionView standaloneVision(backend, standaloneVisionSource);
    test::require(standaloneVisionSource->pairs().empty() && standaloneVision.hasVisionLayers() &&
                  standaloneVision.residentBytes() <= standaloneVisionSource->estimatedResidentBytes(),
                  "standalone vision bias was not admitted as an adapter version");
    const auto biasOnlyVisionOutput = test::sharedBuffer(backend, tinyEmbeddingBytes);
    metal::CommandGraph biasOnlyVisionGraph;
    visionEncoder.encode(biasOnlyVisionGraph, tinyGrid, tinyPixels, biasOnlyVisionOutput,
                         &standaloneVision);
    static_cast<void>(backend.submitCommandAsync(biasOnlyVisionGraph.dispatches()).wait());
    test::require(static_cast<const uint16_t *>(biasOnlyVisionOutput.contents())[0] ==
                  test::floatToBf16(2.0F),
                  "standalone saved vision bias did not replace the merger output bias");
    std::cout << "PEFT standalone vision bias image encoding PASS\n";

    const test::TemporaryDirectory paddedVisionDirectory("splash-peft-vision-padded-modules");
    test::writeFile(paddedVisionDirectory.path() / "splash_base_binding.json",
                    "{\"target_model_sha256\":\"" + fingerprint +
                    "\",\"model_layout_sha256\":\"" + fingerprint + "\"}");
    test::writeFile(paddedVisionDirectory.path() / "adapter_config.json",
                    R"({"peft_type":"LORA","r":1,"lora_alpha":1,"modules_to_save":["blocks.0.mlp.linear_fc1","blocks.0.mlp.linear_fc2"]})");
    ops::VisionLayout tinyVisionLayout = visionLayout;
    tinyVisionLayout.hiddenSize = 4;
    tinyVisionLayout.intermediateSize = 6;
    tinyVisionLayout.paddedIntermediateSize = 8;
    tinyVisionLayout.mergedHiddenSize = 16;
    std::string paddedHeader = "{";
    std::vector<float> paddedData;
    const auto paddedTensor = [&](const std::string &name, const std::string &shape,
                                  const std::vector<float> &values) {
      if (!paddedData.empty()) paddedHeader += ",";
      const size_t begin = paddedData.size() * sizeof(float);
      paddedData.insert(paddedData.end(), values.begin(), values.end());
      paddedHeader += "\"base_model.model.model.visual.blocks.0.mlp." + name +
          "\":{\"dtype\":\"F32\",\"shape\":" + shape +
          ",\"data_offsets\":[" + std::to_string(begin) + "," +
          std::to_string(paddedData.size() * sizeof(float)) + "]}";
    };
    std::vector<float> upSaved(24, 0.0F), downSaved(24, 0.0F);
    upSaved[0] = 1.0F;
    upSaved[23] = 2.0F;
    downSaved[0] = 3.0F;
    downSaved[11] = 4.0F;
    paddedTensor("linear_fc1.modules_to_save.default.weight", "[6,4]", upSaved);
    paddedTensor("linear_fc1.modules_to_save.default.bias", "[6]", {1.0F, 0, 0, 0, 0, 0});
    paddedTensor("linear_fc2.modules_to_save.default.weight", "[4,6]", downSaved);
    paddedTensor("linear_fc2.modules_to_save.default.bias", "[4]", {2.0F, 0, 0, 0});
    paddedHeader += "}";
    std::vector<uint8_t> paddedFile(sizeof(uint64_t) + paddedHeader.size() + paddedData.size() * sizeof(float));
    const uint64_t paddedHeaderBytes = paddedHeader.size();
    std::memcpy(paddedFile.data(), &paddedHeaderBytes, sizeof(paddedHeaderBytes));
    std::memcpy(paddedFile.data() + sizeof(paddedHeaderBytes), paddedHeader.data(), paddedHeader.size());
    std::memcpy(paddedFile.data() + sizeof(paddedHeaderBytes) + paddedHeader.size(),
                paddedData.data(), paddedData.size() * sizeof(float));
    test::writeFile(paddedVisionDirectory.path() / "adapter_model.safetensors", paddedFile);
    auto paddedVisionSource = std::make_shared<model::PeftAdapter>(
        paddedVisionDirectory.path(), visionTarget, fingerprint, tinyVisionLayout, fingerprint);
    model::AdapterExecutionView paddedVision(backend, paddedVisionSource);
    const auto *savedUp = paddedVision.findVisionOverride({0, model::VisionSavedTensor::MlpUpWeight});
    const auto *savedUpBias = paddedVision.findVisionOverride({0, model::VisionSavedTensor::MlpUpBias});
    const auto *savedDown = paddedVision.findVisionOverride({0, model::VisionSavedTensor::MlpDownWeight});
    const auto *savedDownBias = paddedVision.findVisionOverride({0, model::VisionSavedTensor::MlpDownBias});
    test::require(savedUp && savedUpBias && savedDown && savedDownBias &&
                  savedUp->sizeBytes() == 8 * 4 * sizeof(uint16_t) &&
                  savedDown->sizeBytes() == 4 * 8 * sizeof(uint16_t) &&
                  static_cast<const uint16_t *>(savedUp->contents())[23] == test::floatToBf16(2.0F) &&
                  static_cast<const uint16_t *>(savedUp->contents())[24] == 0 &&
                  static_cast<const uint16_t *>(savedDown->contents())[13] == test::floatToBf16(4.0F) &&
                  static_cast<const uint16_t *>(savedDown->contents())[6] == 0 &&
                  paddedVision.residentBytes() <= paddedVisionSource->estimatedResidentBytes(),
                  "saved vision MLP matrices did not retain padded physical layout");
    std::cout << "PEFT saved vision MLP full-module padding PASS\n";

    const auto activation = test::sharedBuffer(backend, 4 * sizeof(uint16_t));
    const std::array<float, 4> activationInput{0.0F, 1.0F, -1.0F, 2.0F};
    for (size_t i = 0; i < activationInput.size(); ++i)
      static_cast<uint16_t *>(activation.contents())[i] = test::floatToBf16(activationInput[i]);
    metal::CommandGraph activationGraph;
    activationGraph.add("vision_gelu_tanh", {activation}, uint32_t{4}, {1, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(activationGraph.dispatches()).wait());
    for (size_t i = 0; i < activationInput.size(); ++i) {
      const float x = activationInput[i];
      const float expected = 0.5F * x *
          (1.0F + std::tanh(0.7978845608028654F * (x + 0.044715F * x * x * x)));
      test::require(std::abs(test::bf16ToFloat(static_cast<uint16_t *>(activation.contents())[i]) - expected) < 0.02F,
                    "adapted vision GELU differs from its preactivation reference");
    }
    for (size_t i = 0; i < activationInput.size(); ++i)
      static_cast<uint16_t *>(activation.contents())[i] = test::floatToBf16(activationInput[i]);
    metal::CommandGraph mergerActivationGraph;
    mergerActivationGraph.add("vision_gelu_erf", {activation}, uint32_t{4}, {1, 1, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(mergerActivationGraph.dispatches()).wait());
    for (size_t i = 0; i < activationInput.size(); ++i) {
      const float x = activationInput[i];
      const float expected = 0.5F * x * (1.0F + std::erf(x * 0.7071067811865476F));
      test::require(std::abs(test::bf16ToFloat(static_cast<uint16_t *>(activation.contents())[i]) - expected) < 0.02F,
                    "adapted merger GELU differs from its preactivation reference");
    }
    std::cout << "Vision and merger LoRA preactivation GELU Metal paths PASS\n";

    if (argc == 4) {
      const uint64_t before = backend.memoryStats().allocatedBytes;
      auto source = std::make_shared<model::PeftAdapter>(argv[2], model::Qwen4ExpLayout{}, argv[3]);
      uint64_t actual = 0;
      {
        model::AdapterExecutionView view(backend, source);
        actual = backend.memoryStats().allocatedBytes - before;
        test::require(actual == view.residentBytes(), "adapter resident bytes differ from Metal accounting");
        test::require(actual <= source->estimatedResidentBytes(), "adapter exceeds memory admission");
      }
      test::require(backend.memoryStats().allocatedBytes == before, "adapter buffers stayed resident after release");
      std::cout << "LoRA real adapter resident admission and release PASS ("
                << actual << " actual / " << source->estimatedResidentBytes() << " reserved bytes)\n";
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
