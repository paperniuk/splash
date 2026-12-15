#pragma once

// Parameters of the logit finish (kernels/shared/logit_finish.metal,
// ops/LogitFinish.cpp): what a model's head does to its fp32 logits after its
// projection, before anything reads them.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define LOGIT_FINISH_THREADS 256u

// `rows` rows of `vocabulary` logits: those of the first `tokens` tokens
// become softcap * tanh(logit / softcap) (unchanged with a softcap of 0),
// An optional range [extraBegin, extraEnd) also contains valid adapter tokens.
// All other columns are set to -infinity so sampling cannot select padding.
struct LogitFinishParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t tokens;
  uint32_t extraBegin, extraEnd;
  float softcap;
};

static_assert(sizeof(LogitFinishParams) == 24, "logit finish parameters are 24 bytes on both sides");

// A lane's finish uses the same device-produced packed row layout as decode.
struct LogitFinishLaneParams {
  uint32_t rows, vocabulary, tokens, extraBegin, extraEnd, lane, laneCap;
  float softcap;
};
static_assert(sizeof(LogitFinishLaneParams) == 32, "lane logit finish parameters are 32 bytes");
