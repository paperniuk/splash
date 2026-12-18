#include "ops/ResidentOps.hpp"

#include "metal/abi/Gguf.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>

namespace splash::ops::resident {

void addWideInitReadRms(metal::CommandGraph &graph, const metal::MetalBuffer &embed, const metal::MetalBuffer &streams,
                        const metal::MetalBuffer &readW, const metal::MetalBuffer &normW,
                        const metal::MetalBuffer &normOut, const metal::MetalBuffer &shortcutReadW,
                        const metal::MetalBuffer &shortcutNormW, const metal::MetalBuffer &shortcutOut,
                        const NemoWideReadParams &params) {
  graph.add("nemo_wide_residual_init_read_rms",
            {embed, streams, readW, normW, normOut, shortcutReadW, shortcutNormW, shortcutOut}, params,
            {params.rows, 1, 1}, {256, 1, 1});
}

void addWideWriteReadRms(metal::CommandGraph &graph, const metal::MetalBuffer &streams,
                         const metal::MetalBuffer &update, const metal::MetalBuffer &addBuf,
                         const metal::MetalBuffer &mixW, const metal::MetalBuffer &writeW,
                         const metal::MetalBuffer &readW, const metal::MetalBuffer &normW,
                         const metal::MetalBuffer &normOut, const metal::MetalBuffer &shortcutReadW,
                         const metal::MetalBuffer &shortcutNormW, const metal::MetalBuffer &shortcutOut,
                         const NemoWideReadParams &params) {
  graph.add("nemo_wide_residual_write_read_rms",
            {streams, update, addBuf, mixW, writeW, readW, normW, normOut, shortcutReadW, shortcutNormW, shortcutOut},
            params, {params.rows, 1, 1}, {256, 1, 1});
}

void addWideWrite(metal::CommandGraph &graph, const metal::MetalBuffer &streams, const metal::MetalBuffer &update,
                  const metal::MetalBuffer &mixW, const metal::MetalBuffer &writeW, const NemoWideWriteParams &params) {
  graph.add("nemo_wide_residual_write", {streams, update, mixW, writeW}, params, {params.rows, 1, 1}, {256, 1, 1});
}

void addGdpDecodeFused(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                       const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                       const metal::MetalBuffer &normW, const metal::MetalBuffer &convState,
                       const metal::MetalBuffer &ssmState, const metal::MetalBuffer &out, const NemoGdpParams &params) {
  graph.add("nemo_gdp_decode_fused", {qkvg, ba, convW, aLog, dtB, normW, convState, ssmState, out}, params,
            {params.heads, 1, 1}, {32, 8, 1});
}

void addGdpPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &qkvg, const metal::MetalBuffer &ba,
                   const metal::MetalBuffer &convW, const metal::MetalBuffer &aLog, const metal::MetalBuffer &dtB,
                   const metal::MetalBuffer &normW, const metal::MetalBuffer &convState,
                   const metal::MetalBuffer &ssmState, const metal::MetalBuffer &convOut,
                   const metal::MetalBuffer &betaBuf, const metal::MetalBuffer &decayBuf,
                   const metal::MetalBuffer &outF32, const metal::MetalBuffer &outGated, const NemoGdpParams &params) {
  graph.add("nemo_gdp_conv_silu", {qkvg, convW, convState, convOut}, params,
            {(params.conv_channels + 255) / 256, 1, 1}, {256, 1, 1});
  graph.add("nemo_gdp_prep_qk_gb", {convOut, ba, aLog, dtB, betaBuf, decayBuf}, params,
            {params.heads, params.tokens, 1}, {32, 4, 1});
  graph.add("nemo_gdp_scan", {convOut, betaBuf, decayBuf, ssmState, outF32}, params,
            {params.heads, params.val_dim / 16, 1}, {32, 4, 1});
  graph.add("nemo_gdp_gate_norm", {outF32, qkvg, normW, outGated}, params, {params.heads, params.tokens, 1},
            {params.val_dim, 1, 1});
}

void addDsaWriteCache(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &ikRaw,
                      const metal::MetalBuffer &kNormW, const metal::MetalBuffer &kNormB,
                      const metal::MetalBuffer &kCache, const metal::MetalBuffer &kScales,
                      const metal::MetalBuffer &vCache, const metal::MetalBuffer &vScales,
                      const metal::MetalBuffer &ikCache, const metal::MetalBuffer &ikScales,
                      const metal::MetalBuffer &pageTable, const NemoDsaWriteParams &params) {
  graph.add("nemo_dsa_write_cache",
            {qkv, ikRaw, kNormW, kNormB, kCache, kScales, vCache, vScales, ikCache, ikScales, pageTable}, params,
            {params.rows, 1, 1}, {128, 1, 1});
}

void addLayerNorm(metal::CommandGraph &graph, const metal::MetalBuffer &in, const metal::MetalBuffer &weight,
                  const metal::MetalBuffer &bias, const metal::MetalBuffer &out, const NemoNormParams &params) {
  graph.add("nemo_layernorm_bf16", {in, weight, bias, out}, params, {params.rows, 1, 1}, {256, 1, 1});
}

void addDsaIndexerChunk(metal::CommandGraph &graph, const metal::MetalBuffer &iq, const metal::MetalBuffer &ikCache,
                        const metal::MetalBuffer &ikScales, const metal::MetalBuffer &iw,
                        const metal::MetalBuffer &scores, const metal::MetalBuffer &pageTable,
                        const metal::MetalBuffer &topkScratch, const metal::MetalBuffer &topk,
                        const NemoDsaIndexerParams &params) {
  if (params.q_rows >= 8u) {
    graph.add("nemo_dsa_indexer_scores_prefill", {iq, ikCache, ikScales, iw, scores, pageTable}, params,
              {(params.kv_len + 31u) / 32u, (params.q_rows + 15u) / 16u, 1}, {32, 4, 1});
  } else {
    graph.add("nemo_dsa_indexer_scores", {iq, ikCache, ikScales, iw, scores, pageTable}, params,
              {(params.kv_len + 127u) / 128u, params.q_rows, 1}, {32, 4, 1});
  }
  if (params.q_rows == 1u) {
    const uint32_t n = params.first_pos + 1u;
    const uint32_t groups = std::clamp((n + 1023u) / 1024u, 1u, 64u);
    for (uint32_t pass = 0; pass < 3u; ++pass) {
      const NemoDsaTopkPassParams tp{params.first_pos, params.top_k, groups, pass};
      graph.add("nemo_dsa_topk_decode_hist", {scores, topkScratch}, tp, {groups, 1, 1}, {256, 1, 1});
      graph.add("nemo_dsa_topk_decode_step", {topkScratch}, tp, {1, 1, 1}, {256, 1, 1});
    }
    const NemoDsaTopkPassParams gp{params.first_pos, params.top_k, groups, 0u};
    graph.add("nemo_dsa_topk_decode_gather_gt", {scores, topkScratch, topk}, gp, {groups, 1, 1}, {256, 1, 1});
    graph.add("nemo_dsa_topk_decode_gather_eq", {scores, topkScratch, topk}, gp, {groups, 1, 1}, {256, 1, 1});
  } else {
    graph.add("nemo_dsa_indexer_topk", {scores, topk}, params, {params.q_rows, 1, 1}, {256, 1, 1});
  }
}

void addDsaMqaDecode(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                     const metal::MetalBuffer &kScales, const metal::MetalBuffer &vCache,
                     const metal::MetalBuffer &vScales, const metal::MetalBuffer &topk,
                     const metal::MetalBuffer &partialM, const metal::MetalBuffer &partialL,
                     const metal::MetalBuffer &partialO, const metal::MetalBuffer &pageTable,
                     const metal::MetalBuffer &out, const NemoDsaMqaParams &params) {
  graph.add("nemo_dsa_mqa_decode_split",
            {qkv, kCache, kScales, vCache, vScales, topk, partialM, partialL, partialO, pageTable}, params,
            {params.splits, 1, params.q_rows}, {32, 16, 1});
  graph.add("nemo_dsa_mqa_decode_reduce", {partialM, partialL, partialO, out}, params,
            {params.n_heads, params.q_rows, 1}, {256, 1, 1});
}

void addDsaMqaPrefill(metal::CommandGraph &graph, const metal::MetalBuffer &qkv, const metal::MetalBuffer &kCache,
                      const metal::MetalBuffer &kScales, const metal::MetalBuffer &vCache,
                      const metal::MetalBuffer &vScales, const metal::MetalBuffer &topk, const metal::MetalBuffer &out,
                      const metal::MetalBuffer &pageTable, const NemoDsaMqaParams &params) {
  graph.add("nemo_dsa_mqa_prefill", {qkv, kCache, kScales, vCache, vScales, topk, out, pageTable}, params,
            {1, 1, params.q_rows}, {32, 4, 1});
}

void addClampedRelu2(metal::CommandGraph &graph, const metal::MetalBuffer &buf, const NemoClampedRelu2Params &params) {
  graph.add("nemo_clamped_relu2_bf16", {buf}, params, {(params.count + 1023) / 1024, 1, 1}, {256, 1, 1});
}

void addBiasedRouteAndGroup(metal::CommandGraph &graph, const MoeScratch &scratch, const metal::MetalBuffer &bias,
                            const metal::MetalBuffer &slotTable, const MoeBiasedRouteParams &routeParams,
                            const MoeGroupParams &groupParams) {
  graph.add("moe_route_select_f32_e512_sigmoid_biased_s0",
            {scratch.groupedInput, bias, scratch.selectedExperts, scratch.routingWeights}, routeParams,
            {groupParams.rows, 1, 1}, {SPLASH_MOE_WIDE_EXPERT_SLOTS, 1, 1});
  graph.add("moe_group_routes_e512_s0",
            {scratch.selectedExperts, scratch.tileDescriptors, scratch.tileCount, scratch.groupedRoutes,
             scratch.routeRows, slotTable, scratch.expertSlots},
            groupParams, {1, 1, 1}, {SPLASH_MOE_WIDE_EXPERT_SLOTS, 1, 1});
}

void addLatentExperts(metal::CommandGraph &graph, const metal::MetalBuffer &latent, const MoeScratch &scratch,
                      const metal::MetalBuffer &slotTable, const metal::MetalBuffer &expertScales,
                      const ExpertChunks &chunks, const metal::MetalBuffer &routedNorm,
                      const metal::MetalBuffer &normedOut, uint32_t rows, uint32_t tileRows, uint32_t maxTiles,
                      uint32_t latentDim, uint32_t expertFfn, uint32_t experts, uint32_t expertsPerToken,
                      uint32_t upFmt, uint32_t dnFmt, float rmsEps, bool useMmaMoe) {
  const uint32_t upCols = expertFfn / GGUF_TILE_COLUMNS;
  const uint32_t dnCols = latentDim / GGUF_TILE_COLUMNS;

  graph.add("moe_gather_rows",
            {latent, scratch.groupedRoutes, scratch.tileDescriptors, scratch.tileCount, scratch.groupedInput},
            MoeGatherParams{latentDim, expertsPerToken}, {maxTiles, latentDim / 256, 1}, {256, 1, 1});

  const std::string prefix = (useMmaMoe ? "moe_expert_gguf_mma_m" : "moe_expert_gguf_m") + std::to_string(tileRows);
  const std::array<uint32_t, 2> upFmts{upFmt, upFmt};
  const std::array<uint32_t, 2> dnFmts{dnFmt, dnFmt};

  graph.add(prefix + "_up_relu2_s0",
            {scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount, slotTable, slotTable, slotTable,
             scratch.expertIntermediate, slotTable, expertScales},
            MoeGgufExpertParams{latentDim, expertFfn, experts, upFmt, upFmt, experts, experts, MOE_TILES_ALL},
            {upCols, maxTiles, 1}, metal::IndirectGrid{scratch.tileCount, offsetof(MoeTileCount, gate_up_grid)},
            {GGUF_STAGED_THREADS, 1, 1});
  graph.specialize(upFmts);
  graph.addresses(chunks.planes());

  graph.add(prefix + "_down_s0",
            {scratch.expertIntermediate, scratch.tileDescriptors, scratch.tileCount, slotTable, slotTable, slotTable,
             scratch.expertOutput, slotTable, expertScales},
            MoeGgufExpertParams{expertFfn, latentDim, experts, dnFmt, dnFmt, experts, experts, MOE_TILES_ALL},
            {dnCols, maxTiles, 1}, metal::IndirectGrid{scratch.tileCount, offsetof(MoeTileCount, down_grid)},
            {GGUF_STAGED_THREADS, 1, 1});
  graph.specialize(dnFmts);
  graph.addresses(chunks.planes());

  graph.add("nemo_moe_combine_rmsnorm",
            {scratch.expertOutput, scratch.routeRows, scratch.routingWeights, routedNorm, normedOut},
            NemoMoeCombineNormParams{rows, latentDim, expertsPerToken, rmsEps}, {rows, 1, 1}, {256, 1, 1});
}

void addArgmaxF32(metal::CommandGraph &graph, const metal::MetalBuffer &logits, const metal::MetalBuffer &partials,
                  uint32_t vocab, uint32_t allowMask, uint32_t groups) {
  graph.add("nemo_argmax_f32", {logits, partials}, NemoArgmaxParams{vocab, allowMask}, {groups, 1, 1}, {256, 1, 1});
}

} // namespace splash::ops::resident
