// A DFlash draft's head and selection on the device (model::DFlashDraft::
// addHead and addSelection), from the layers' last hidden rows to each lane's
// tree, over a small vocabulary head of 4-bit weights: a lane's candidates,
// their scores and its tree are bit for bit those of a step of that lane
// alone, whatever lanes run beside it, where the step's rows keep the lane's
// tiles (sameTiles); its anchor's query row, which proposes nothing, is read by
// neither and computes no logits: the head runs seven rows a lane.
//
//   draft-head METALLIB
#include "MoeFixture.hpp"
#include "TestChecks.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "model/DFlashDraft.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/ExecutionPlans.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using moe_fixture::bfloatBuffer;
using moe_fixture::zeros;
using ops::DraftVocabulary;
using test::require;

constexpr uint32_t kWidth = 2048, kVocabulary = 8192, kRank = SPLASH_DRAFT_SELECTOR_RANK;
constexpr uint32_t kQueryRows = SPLASH_DRAFT_QUERY_ROWS, kPositions = SPLASH_DRAFT_PROPOSAL_TOKENS;
constexpr uint32_t kBlock = SPLASH_TARGET_VERIFY_ROWS, kRanked = kPositions * SPLASH_DRAFT_CANDIDATES;
constexpr DraftVocabulary kNarrow{2048, 7936}, kSubset{4096, 7936};

// A draft of no layers' weights but its final norm's, its selector's and its
// codebooks', and its target's head, all of random values.
struct Draft final {
  model::DFlashDraftWeights weights;
  ops::Projection head;

  explicit Draft(MetalBackend &backend) {
    weights.layout.layers = 2;
    weights.layout.hiddenSize = kWidth;
    weights.layout.vocabularySize = kVocabulary;
    weights.layout.selectorRank = kRank;
    weights.finalNorm = {bfloatBuffer(backend, moe_fixture::activations(kWidth), "final norm")};
    weights.selectorProjection = projection(backend, kRank);
    weights.predecessorCodebook =
        bfloatBuffer(backend, moe_fixture::activations(uint64_t{kVocabulary} * kRank), "predecessor codebook");
    weights.successorCodebook =
        bfloatBuffer(backend, moe_fixture::activations(uint64_t{kVocabulary} * kRank), "successor codebook");
    head = projection(backend, kVocabulary);
    head.destination = ops::FloatOutput::Float32;
  }

private:
  static ops::Projection projection(MetalBackend &backend, uint32_t outputs) {
    const auto tensor = moe_fixture::quantized(backend, gguf_reference::Fmt(GGUF_FMT_AF4G64), outputs, kWidth);
    return ops::Projection(outputs, kWidth, ops::BlockWeights{{tensor.segment}});
  }
};

// What a step leaves of its lanes' proposals.
struct Proposals final {
  ops::DraftSelectorBuffers buffers;
  CommandGraph graph;

  template <class T> [[nodiscard]] const T *of(const MetalBuffer &buffer, uint32_t lane, uint32_t stride) const {
    return static_cast<const T *>(buffer.contents()) + uint64_t{lane} * stride;
  }
};

// A step of `lanes` (each a lane's hidden query rows and the tokens it read,
// its anchor the last), through the draft's head and its selector.
struct Lane final {
  std::vector<float> hidden;
  std::vector<uint32_t> tokens;
};

Proposals run(MetalBackend &backend, const ops::ExecutionPlans &plans, const Draft &draft, std::span<const Lane> lanes) {
  const uint32_t count = uint32_t(lanes.size());
  const model::DFlashDraft drafting(draft.weights, backend, plans, draft.head, kSubset, {.tokens = kVocabulary},
                                    ops::StopTokens{}, kNarrow);
  std::vector<float> hidden;
  std::vector<uint32_t> lengths(count, 64);
  std::vector<std::span<const uint32_t>> tokens;
  std::vector<ops::DraftTreeLane> trees;
  for (const Lane &lane : lanes) {
    hidden.insert(hidden.end(), lane.hidden.begin(), lane.hidden.end());
    tokens.push_back(std::span(lane.tokens).first(lane.tokens.size() - 1));
    trees.push_back({lane.tokens.back(), kBlock - 1, 0, SPLASH_TREE_CHILDREN});
  }
  // Room for the rows of the plans' whole tiles.
  const uint32_t rows = std::max(count * kQueryRows, 16U) * 2;
  hidden.resize(uint64_t{rows} * kWidth);
  model::DFlashDecodeBuffers buffers;
  buffers.hidden[0] = bfloatBuffer(backend, hidden, "draft hidden");
  buffers.normalized = zeros(backend, uint64_t{rows} * kWidth * 2, "draft normalized");
  buffers.finalHidden = zeros(backend, uint64_t{rows} * kWidth * 2, "draft final hidden");
  buffers.logits = zeros(backend, uint64_t{rows} * kVocabulary * 4, "draft logits");
  buffers.selectorHidden = zeros(backend, uint64_t{rows} * kRank * 2, "draft selector hidden");
  ops::LinearScratchSize scratch = plans.decodeLinear().scratchSize(draft.head.shape(), rows);
  scratch.include(plans.draftLinear().scratchSize(draft.weights.selectorProjection.shape(), rows));
  buffers.linearScratch = {.input = zeros(backend, scratch.input, "linear input"),
                           .sums = zeros(backend, scratch.sums, "linear sums"),
                           .partials = zeros(backend, scratch.partials, "linear partials"),
                           .counters = zeros(backend, scratch.counters, "linear counters")};
  const auto workspace = ops::DraftSelector::workspace(count * kPositions);
  const uint64_t treeRows = uint64_t{count} * kBlock;
  Proposals result{.buffers = {buffers.logits,
                               zeros(backend, workspace.partialIdsBytes, "partial ids"),
                               zeros(backend, workspace.partialValuesBytes, "partial values"),
                               zeros(backend, workspace.candidatesBytes, "candidates"),
                               zeros(backend, workspace.unaryBytes, "unary"),
                               buffers.selectorHidden,
                               zeros(backend, uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * 4, "chain tokens"),
                               zeros(backend, uint64_t{count} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * 4,
                                     "chain rates"),
                               zeros(backend, treeRows * 4, "tree tokens"),
                               zeros(backend, treeRows * sizeof(ops::TreeRow), "tree rows"),
                               zeros(backend, treeRows * 8, "tree scores"),
                               zeros(backend, uint64_t{count} * 4, "tree sizes"),
                               zeros(backend, treeRows * SPLASH_TREE_CHILDREN, "tree draws"),
                               zeros(backend, treeRows * SPLASH_DRAFT_CANDIDATES * 4, "tree next"),
                               zeros(backend, treeRows * 4, "tree caps"),
                               {}, {}, {}, {}},
                   .graph = {}};
  const model::DFlashDraftStep step = drafting.step(lengths, tokens, trees);
  drafting.addHead(result.graph, buffers, step);
  drafting.addSelection(result.graph, result.buffers, step);
  static_cast<void>(backend.submitCommandAsync(result.graph.dispatches()).wait());
  return result;
}

// Lane `index` of a step: hidden rows of its own, its anchor's at NaN, after
// text that lies in the narrower subset.
Lane laneOf(uint32_t index) {
  Lane lane{moe_fixture::activations(uint64_t{kQueryRows} * kWidth), std::vector<uint32_t>(80, 5 + index)};
  std::fill_n(lane.hidden.begin(), kWidth, std::numeric_limits<float>::quiet_NaN());
  return lane;
}

// Whether the head and the selector's projection run the rows of `lanes` lanes
// on the tiles they run one lane's on, each of which gives a row the same bits
// at any rows: Apple9's register tile holds 32 rows, and the selector's
// projection runs the prefill tile past 64 on Apple10 and Apple11.
bool sameTiles(const ops::ExecutionPlans &plans, const Draft &draft, uint32_t lanes) {
  const auto same = [&](const ops::Linear &linear, const ops::Projection &projection) {
    const auto tile = [&](uint32_t rows) { return linear.plan(projection, rows).configuration().tile; };
    return tile(kPositions) == tile(lanes * kPositions);
  };
  return same(plans.decodeLinear(), draft.head) && same(plans.draftLinear(), draft.weights.selectorProjection);
}

void requireAsAlone(MetalBackend &backend, const ops::ExecutionPlans &plans, const Draft &draft,
                    std::span<const Lane> lanes) {
  if (!sameTiles(plans, draft, uint32_t(lanes.size()))) return;
  const Proposals step = run(backend, plans, draft, lanes);
  for (uint32_t lane = 0; lane < lanes.size(); ++lane) {
    const Proposals alone = run(backend, plans, draft, lanes.subspan(lane, 1));
    const auto same = [&](MetalBuffer ops::DraftSelectorBuffers::*member, uint32_t bytes) {
      return !std::memcmp(step.of<uint8_t>(step.buffers.*member, lane, bytes),
                          alone.of<uint8_t>(alone.buffers.*member, 0, bytes), bytes);
    };
    const std::string label = "lane " + std::to_string(lane) + " of " + std::to_string(lanes.size());
    const float *scores = step.of<float>(step.buffers.unary, lane, kRanked);
    require(std::all_of(scores, scores + kRanked, [](float score) { return std::isfinite(score); }),
            label + " scored its candidates from its anchor's row");
    require(same(&ops::DraftSelectorBuffers::candidates, kRanked * 4) &&
                same(&ops::DraftSelectorBuffers::unary, kRanked * 4),
            label + " does not keep the candidates it keeps alone");
    require(same(&ops::DraftSelectorBuffers::treeSizes, 4) && same(&ops::DraftSelectorBuffers::treeTokens, kBlock * 4) &&
                same(&ops::DraftSelectorBuffers::treeScores, kBlock * 8),
            label + " does not grow the tree it grows alone");
  }
}

// The dispatches of `graph` that bind the first plane of `head`, the target's
// head or a view of its rows.
std::vector<const metal::ComputeDispatch *> headDispatches(const CommandGraph &graph, const ops::Projection &head) {
  const MetalBuffer &plane = head.blocks().segments.front().plane0;
  std::vector<const metal::ComputeDispatch *> reading;
  for (const metal::ComputeDispatch &dispatch : graph.dispatches())
    if (std::ranges::any_of(dispatch.buffers, [&](const auto &binding) { return binding.buffer.sameView(plane); }))
      reading.push_back(&dispatch);
  return reading;
}

// Whether a step's graph runs `head` over `rows` activation rows: in the
// kernels, grids and parameters the head alone takes for them
// (ops::Linear::addHead).
bool runsRows(MetalBackend &backend, const ops::ExecutionPlans &plans, const CommandGraph &step,
              const ops::Projection &head, uint32_t rows) {
  const ops::Linear &linear = plans.decodeLinear();
  const uint64_t stored = linear.headStorageRows(rows, head.shape());
  const ops::LinearScratchSize scratch = linear.scratchSize(head.shape(), uint32_t(stored));
  CommandGraph alone;
  (void)linear.addHead(alone, backend,
                       {.input = zeros(backend, stored * kWidth * 2, "head input"),
                        .output = zeros(backend, stored * head.outputSize * 4, "head output"),
                        .scratch = {.input = zeros(backend, scratch.input, "linear input"),
                                    .sums = zeros(backend, scratch.sums, "linear sums"),
                                    .partials = zeros(backend, scratch.partials, "linear partials"),
                                    .counters = zeros(backend, scratch.counters, "linear counters")}},
                       head, rows);
  return std::ranges::equal(headDispatches(step, head), headDispatches(alone, head), [](const auto *a, const auto *b) {
    return a->pipelineName == b->pipelineName && a->threadgroups.x == b->threadgroups.x &&
           a->threadgroups.y == b->threadgroups.y && a->threadgroups.z == b->threadgroups.z &&
           std::ranges::equal(a->bytes, b->bytes, [](const auto &x, const auto &y) {
             return x.sizeBytes == y.sizeBytes && !std::memcmp(x.data, y.data, x.sizeBytes);
           });
  });
}

std::vector<Lane> lanesOf(uint32_t count) {
  std::vector<Lane> lanes;
  for (uint32_t lane = 0; lane < count; ++lane) lanes.push_back(laneOf(lane));
  return lanes;
}

void lanesProposeAsAlone(MetalBackend &backend, const ops::ExecutionPlans &plans, const Draft &draft) {
  for (const uint32_t count : {1U, 2U, 4U, 5U, 9U}) requireAsAlone(backend, plans, draft, lanesOf(count));
  // The head runs the proposal rows alone, seven a lane, in a step of one plan
  // and of several; an anchor's row beside them would be seen in nine lanes'
  // 72 on every device's tile.
  const std::array<ops::Projection::RowRange, 2> narrow = kNarrow.rows(kVocabulary);
  const ops::Projection head =
      draft.head.rows(backend, {narrow[0], narrow[1]}).plannedAs(kSubset.columns(kVocabulary));
  for (const uint32_t count : {9U, 16U, 20U, uint32_t{SPLASH_MAXIMUM_BATCH_WIDTH}}) {
    const Proposals step = run(backend, plans, draft, lanesOf(count));
    require(runsRows(backend, plans, step.graph, head, count * kPositions) &&
                !runsRows(backend, plans, step.graph, head, count * kQueryRows),
            "the head of " + std::to_string(count) + " lanes does not run their proposal rows alone");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: draft-head METALLIB");
    MetalBackend backend(argv[1]);
    const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::On);
    const Draft draft(backend);
    lanesProposeAsAlone(backend, plans, draft);
    std::cout << "draft head: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft head: FAIL: " << error.what() << '\n';
    return 1;
  }
}
