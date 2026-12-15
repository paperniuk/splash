#include "ops/LogitFinish.hpp"

#include "metal/abi/LogitFinish.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {

void LogitFinish::add(metal::CommandGraph &graph, metal::MetalBuffer logits, uint32_t vocabulary, uint32_t rows,
                      LogitFinishValues values) {
  if (!rows || !values.tokens || values.tokens > vocabulary || values.extraBegin > values.extraEnd ||
      values.extraEnd > vocabulary || values.softcap < 0.0f)
    throw std::invalid_argument("invalid logit finish");
  requireBytes(logits, uint64_t{rows} * vocabulary * sizeof(float), "logit finish logits");
  graph.add("logit_finish", {std::move(logits)}, LogitFinishParams{rows, vocabulary, values.tokens, values.extraBegin, values.extraEnd, values.softcap},
            {(vocabulary + LOGIT_FINISH_THREADS - 1) / LOGIT_FINISH_THREADS, rows, 1}, {LOGIT_FINISH_THREADS, 1, 1});
}

void LogitFinish::addLane(metal::CommandGraph &graph, metal::MetalBuffer logits, metal::MetalBuffer laneRows,
                          uint32_t vocabulary, uint32_t rows, uint32_t lane, uint32_t laneCap,
                          LogitFinishValues values) {
  if (!rows || !laneCap || !values.tokens || values.tokens > vocabulary || values.extraBegin > values.extraEnd ||
      values.extraEnd > vocabulary || values.softcap < 0.0f)
    throw std::invalid_argument("invalid lane logit finish");
  requireBytes(logits, uint64_t{rows} * vocabulary * sizeof(float), "lane logit finish logits");
  requireBytes(laneRows, uint64_t{lane + 1} * sizeof(SplashLaneRows), "lane logit finish layout");
  graph.add("logit_finish_lane", {std::move(logits), std::move(laneRows)},
            LogitFinishLaneParams{rows, vocabulary, values.tokens, values.extraBegin, values.extraEnd,
                                  lane, laneCap, values.softcap},
            {(vocabulary + LOGIT_FINISH_THREADS - 1) / LOGIT_FINISH_THREADS, laneCap, 1},
            {LOGIT_FINISH_THREADS, 1, 1});
}

} // namespace splash::ops
