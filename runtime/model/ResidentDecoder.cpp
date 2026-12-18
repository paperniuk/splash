#include "model/ResidentDecoder.hpp"

#include "AwakeClock.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace splash::model {
namespace {

constexpr uint32_t kRows = NemoChonkModel::defaultChunkRows;
constexpr uint32_t kEnd = 2, kTools = 5, kCall = 9, kArgs = 32, kThink = 34, kEndThink = 35, kText = 1000;

class Step final : public ModelBatchTicket {
public:
  Step(uint64_t requestId, NemoChonkModel &model, ModelTelemetry &metrics)
      : model(model), telemetry(metrics) {
    result.requestId = requestId;
  }

  bool ready() const noexcept override { return !pending || pending->ticket.ready(); }

  std::vector<ModelStepResult> wait() override {
    double gpu = 0.0;
    if (pending) {
      gpu = model.finishChunk(*pending).gpuSeconds;
      pending.reset();
    }
    if (finish) finish(result);
    timing.wallMilliseconds = awakeMilliseconds() - started;
    if (result.consumedPromptTokens) {
      telemetry.targetPrefillRows += result.consumedPromptTokens;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpu;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000.0;
    } else {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpu;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000.0;
    }
    return {std::move(result)};
  }

  CommandSample sample() const noexcept override { return timing; }

  NemoChonkModel &model;
  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  CommandSample timing;
  std::optional<NemoPendingCommand> pending;
  ModelStepResult result;
  std::function<void(ModelStepResult &)> finish;
};

} // namespace

struct ResidentDecoder::Sequence final {
  explicit Sequence(const ModelRequest &request)
      : sampling(request.sampling),
        random(sampling.seed),
        constrained(request.constraint == ConstraintMode::TokenMask),
        ignoreEos((request.flags & RequestIgnoreEndOfSequence) != 0),
        tools(std::ranges::find(request.prompt, kTools) != request.prompt.end()),
        thinking(!request.prompt.empty() && request.prompt.back() == kThink),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained = false;
  bool ignoreEos = false;
  bool tools = false;
  bool thinking = false;
  std::optional<ThinkingBudget> budget;
  uint32_t prefill = 0;
  uint32_t limit = 0;
  uint32_t generated = 0;
  std::vector<uint32_t> mask;
  std::vector<uint32_t> scoreTokens;
  std::unordered_map<uint32_t, uint32_t> counts;

  void accept(uint32_t token, ModelStepResult &result) {
    if (token == kEndThink || (thinking && budget && (token == budget->end.back() || token == budget->alsoEnds)))
      thinking = false;
    if (sampling.presencePenalty != 0.0F || sampling.frequencyPenalty != 0.0F || sampling.repetitionPenalty != 1.0F)
      ++counts[token];
    result.outputTokens.push_back(token);
    ++generated;
  }

  std::optional<uint32_t> sample(std::span<const float> logits) {
    auto allowed = [&](uint32_t id) {
      return !constrained || (mask[id / 32] & (1u << (id % 32))) != 0;
    };
    if (thinking && budget && generated >= budget->tokens) {
      const uint32_t token = budget->end.at(generated - budget->tokens);
      return allowed(token) ? std::optional{token} : std::nullopt;
    }
    const auto &p = sampling;
    struct Candidate {
      uint32_t id;
      double score;
    };
    std::vector<Candidate> candidates;
    if (p.temperature != 0.0F) candidates.reserve(logits.size());
    Candidate best{0, -INFINITY};
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
          !(tools && !thinking && (id == kCall || id == kArgs))) {
        continue;
      }
      if (!allowed(id)) continue;
      double score = logits[id];
      if (!std::isfinite(score)) throw std::runtime_error("nonfinite target logits");
      if (const auto it = counts.find(id); it != counts.end()) {
        score = score > 0.0 ? score / p.repetitionPenalty : score * p.repetitionPenalty;
        score -= p.presencePenalty + static_cast<double>(it->second) * p.frequencyPenalty;
      }
      if (score > best.score) best = {id, score};
      if (p.temperature != 0.0F) candidates.push_back({id, score});
    }
    if (!std::isfinite(best.score)) return std::nullopt;
    if (p.temperature == 0.0F) return best.id;
    auto higher = [](const Candidate &a, const Candidate &b) {
      return a.score == b.score ? a.id < b.id : a.score > b.score;
    };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0.0;
    for (auto &token : candidates) {
      const double weight = std::exp((token.score - best.score) / p.temperature);
      if (weight >= p.minP) total += weight;
      token.score = total;
    }
    auto last = std::lower_bound(candidates.begin(), candidates.end(), total * p.topP,
                                 [](const Candidate &token, double value) { return token.score < value; });
    if (last == candidates.end()) --last;
    const double draw = std::generate_canonical<double, 53>(random) * last->score;
    auto chosen = std::upper_bound(candidates.begin(), last, draw,
                                   [](double value, const Candidate &token) { return value < token.score; });
    return chosen->id;
  }
};

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 bool aneEnabled)
    : pages_(NemoChonkModel::pageCount(context)),
      model_(backend, directory, NemoChonkModel::optionsForServing(context, aneEnabled)) {}

ResidentDecoder::~ResidentDecoder() = default;

uint64_t ResidentDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? NemoChonkModel::pageBytes() : 0;
}

metal::AllocationResult ResidentDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (extent || allocated_ || form != kv::PageForm::Full) throw std::logic_error("invalid target extent");
  allocated_ = true;
  return {};
}

void ResidentDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_) throw std::logic_error("invalid target extent");
  allocated_ = false;
}

void ResidentDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!allocated_ || weightMemory().released()) throw std::logic_error("copy of a released target page");
  for (const auto &copy : copies) model_.copyPage(copy.from, copy.to);
}

void ResidentDecoder::clearPages(std::span<const uint32_t> pages) {
  if (!allocated_ || weightMemory().released()) throw std::logic_error("clear of a released target page");
  for (const auto page : pages) model_.clearPage(page);
}

CommandLimits ResidentDecoder::commandLimits() const noexcept {
  return {.commandRows = kRows, .lanes = 1};
}

CommandWork ResidentDecoder::prefillWork(std::span<const PrefillLane> lanes, uint32_t, uint32_t) const {
  CommandWork work;
  const uint64_t topK = model_.config().idxTopK ? uint64_t{model_.config().idxTopK} : 2048ULL;
  for (const PrefillLane &lane : lanes) {
    // 32/40 layers are O(1) GDP and 8/40 DSA layers are capped at top_k keys per row,
    // so prefill time scales linearly with rows rather than quadratically with position.
    work.attentionPairs += uint64_t{lane.rows} * topK;
  }
  work.layerAttentionPairs = work.attentionPairs;
  return work;
}

uint32_t ResidentDecoder::prefillCommandBuffers() const noexcept {
  // ANE offload splits each prefill chunk into >100 short hostBeside command buffers;
  // GPU-only 512-row chunks run in ~1.1s, well within the display-stall budget.
  return (model_.aneMixer() || model_.aneFfn()) ? 8u : 2u;
}

uint32_t ResidentDecoder::prefillTailAlignment() const noexcept {
  return (model_.aneMixer() || model_.aneFfn()) ? 256u : 128u;
}

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  sequences_.emplace(request.id, std::make_unique<Sequence>(request));
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  if (active_ != id) throw std::logic_error("unknown resident sequence");
  active_.reset();
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  auto &sequence = *sequences_.at(request.id);
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  model_.reset();
  active_ = request.id;
  return {.lane = 0};
}

void ResidentDecoder::end(uint64_t id) {
  if (active_ == id) active_.reset();
  sequences_.erase(id);
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t, uint32_t, std::shared_ptr<const CompositeState>,
                                                            bool, std::function<void()>) {
  throw std::logic_error("a resident recurrent state cannot be restored from KV alone");
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  if (active_ != id || !sequences_.at(id)->constrained || words.size() != NemoChonkModel::vocabulary / 32)
    return "invalid mask for one target row";
  sequences_.at(id)->mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                          std::function<void()> completion) {
  if (items.size() != 1 || active_ != items.front().requestId || items.front().logicalPosition != model_.length())
    throw std::logic_error("unexpected target sequence position");
  const auto &item = items.front();
  auto &s = *sequences_.at(item.requestId);
  auto step = std::make_unique<Step>(item.requestId, model_, telemetry_);
  auto &result = step->result;
  if (plan.kind == WorkKind::Prefill) {
    result.consumedPromptTokens = item.tokenCount;
    const bool last = model_.length() + item.tokenCount == s.prefill;
    const PrefillLane lane{model_.length(), item.tokenCount};
    step->timing.work = prefillWork({&lane, 1}, 0, 1);
    step->pending = model_.submitChunk(item.inputTokens, last, item.pageTable, std::move(completion));
    if (last && !s.scoreTokens.empty()) {
      step->finish = [this, &s](ModelStepResult &r) {
        const auto logits = model_.logits();
        for (uint32_t token : s.scoreTokens) r.scoreLogits.push_back(logits[token]);
        r.finished = true;
      };
    } else if (last && s.constrained && s.mask.empty()) {
      result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
    return step;
  }
  if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
  const auto token = s.sample(model_.logits());
  s.mask.clear();
  if (!token) {
    result.failure = "no token satisfies the output constraint";
  } else if (*token == kEnd) {
    result.finished = true;
  } else {
    s.accept(*token, result);
    if (s.generated == s.limit) {
      result.outputTokensWithoutKv = 1;
    } else {
      step->pending = model_.submitChunk(result.outputTokens, true, item.pageTable, std::move(completion));
      if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
  }
  return step;
}

} // namespace splash::model
