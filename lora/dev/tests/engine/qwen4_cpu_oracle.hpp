#pragma once
#include <cstdint>

namespace splash::model {
bool referenceEnabled();
bool referenceAttentionHasOutput(uint32_t layer);
bool referenceHasProjection(uint32_t layer, const char *projection);
void referenceUpdateTiled(uint32_t layer, const char *projection, uint16_t *input, uint16_t *output,
                          uint32_t rows, uint32_t inputSize, uint32_t outputSize,
                          uint32_t headDimension, uint32_t keyHeads, uint32_t valueHeads);
void referenceAttentionUpdate(uint32_t layer, const char *projection, uint16_t *input,
                              uint16_t *output, uint32_t rows, uint32_t inputSize,
                              uint32_t outputSize, uint32_t outputStride, uint32_t outputOffset);
void referenceExpertUpdate(uint32_t layer, const char *projection, const uint16_t *input,
                           float *output, uint32_t rows, uint32_t inputSize, uint32_t outputSize,
                           const uint32_t *rowIds);
}
