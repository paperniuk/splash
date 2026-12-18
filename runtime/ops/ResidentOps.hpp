#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/MoE.h"
#include "metal/abi/NemoChonk.h"
#include "ops/MoE.hpp"

#include <cstdint>

namespace splash::ops {

// Compute-graph dispatch helpers for resident hybrid models (wide residual,
// Gated Delta Product, Dynamic Sparse Attention, biased latent MoE, clamped
// ReLU^2, and parallel argmax).
namespace resident {

void addWideInitReadRms(metal::CommandGraph &graph, const metal::MetalBuffer &embed, const metal::MetalBuffer &streams,
                        const metal::MetalBuffer &readW, const metal::MetalBuffer &normW,
                        const metal::MetalBuffer &normOut, const metal::MetalBuffer &shortcutReadW,
                        const metal::MetalBuffer &shortcutNormW, const metal::MetalBuffer &shortcutOut,
                        const NemoWideReadParams &params);

void addWideWriteReadRms(metal::CommandGraph &graph, const metal::MetalBuffer &streams,
                         const metal::MetalBuffer &update, const metal::MetalBuffer &addBuf,
                         const metal::MetalBuffer &mixW, const metal::MetalBuffer &writeW,
                         const metal::MetalBuffer &readW, const metal::MetalBuffer &normW,
                         const metal::MetalBuffer &normOut, const metal::MetalBuffer &shortcutReadW,
                         const metal::MetalBuffer &shortcutNormW, const metal::MetalBuffer &shortcutOut,
                         const NemoWideReadParams &params);

void addWideWrite(metal::CommandGraph &graph, const metal::MetalBuffer &streams, const metal::MetalBuffer &update,
                  const metal::MetalBuffer &mixW, const metal::MetalBuffer &writeW, const NemoWideWriteParams &params);

void addGdpDecodeFused(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                       const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                       const metal::MetalBuffer &normW, const metal::MetalBuffer &convState,
                       const metal::MetalBuffer &ssmState, const metal::MetalBuffer &out, const NemoGdpParams &params);

void addGdpPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                   const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                   const metal::MetalBuffer &normW, const metal::MetalBuffer &convState,
                   const metal::MetalBuffer &ssmState, const metal::MetalBuffer &convOut,
                   const metal::MetalBuffer &betaBuf, const metal::MetalBuffer &decayBuf,
                   const metal::MetalBuffer &outF32, const metal::MetalBuffer &outGated, const NemoGdpParams &params);

void addDsaWriteCache(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &ikRaw,
                      const metal::MetalBuffer &kNormW, const metal::MetalBuffer &kNormB,
                      const metal::MetalBuffer &kCache, const metal::MetalBuffer &kScales,
                      const metal::MetalBuffer &vCache, const metal::MetalBuffer &vScales,
                      const metal::MetalBuffer &ikCache, const metal::MetalBuffer &ikScales,
                      const metal::MetalBuffer &pageTable, const NemoDsaWriteParams &params);

void addLayerNorm(metal::CommandGraph &graph, const metal::MetalBuffer &in, const metal::MetalBuffer &weight,
                  const metal::MetalBuffer &bias, const metal::MetalBuffer &out, const NemoNormParams &params);

void addDsaIndexerChunk(metal::CommandGraph &graph, const metal::MetalBuffer &iq, const metal::MetalBuffer &ikCache,
                        const metal::MetalBuffer &ikScales, const metal::MetalBuffer &iw,
                        const metal::MetalBuffer &scores, const metal::MetalBuffer &pageTable,
                        const metal::MetalBuffer &topkScratch, const metal::MetalBuffer &topk,
                        const NemoDsaIndexerParams &params);

void addDsaMqaDecode(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                     const metal::MetalBuffer &kScales, const metal::MetalBuffer &vCache,
                     const metal::MetalBuffer &vScales, const metal::MetalBuffer &topk,
                     const metal::MetalBuffer &partialM, const metal::MetalBuffer &partialL,
                     const metal::MetalBuffer &partialO, const metal::MetalBuffer &pageTable,
                     const metal::MetalBuffer &out, const NemoDsaMqaParams &params);

void addDsaMqaPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                      const metal::MetalBuffer &kScales, const metal::MetalBuffer &vCache,
                      const metal::MetalBuffer &vScales, const metal::MetalBuffer &topk, const metal::MetalBuffer &out,
                      const metal::MetalBuffer &pageTable, const NemoDsaMqaParams &params);

void addClampedRelu2(metal::CommandGraph &graph, const metal::MetalBuffer &buf, const NemoClampedRelu2Params &params);

void addBiasedRouteAndGroup(metal::CommandGraph &graph, const MoeScratch &scratch, const metal::MetalBuffer &bias,
                            const metal::MetalBuffer &slotTable, const MoeBiasedRouteParams &routeParams,
                            const MoeGroupParams &groupParams);

void addLatentExperts(metal::CommandGraph &graph, const metal::MetalBuffer &latent, const MoeScratch &scratch,
                      const metal::MetalBuffer &slotTable, const metal::MetalBuffer &expertScales,
                      const ExpertChunks &chunks, const metal::MetalBuffer &routedNorm,
                      const metal::MetalBuffer &normedOut, uint32_t rows, uint32_t tileRows, uint32_t maxTiles,
                      uint32_t latentDim, uint32_t expertFfn, uint32_t experts, uint32_t expertsPerToken,
                      uint32_t upFmt, uint32_t dnFmt, float rmsEps, bool useMmaMoe);

void addArgmaxF32(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &partials,
                  uint32_t vocab, uint32_t allowMask, uint32_t groups);

} // namespace resident
} // namespace splash::ops
