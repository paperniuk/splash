#include "model/NemoChonk.hpp"

#include "StderrLine.hpp"
#include "ane/Program.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "metal/abi/NemoChonk.h"
#include "metal/abi/QuantFormat.h"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "ops/Embedding.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::model {
namespace {

constexpr uint64_t kAlign = 256;
constexpr uint32_t kMaxDecodeSplits = 32;
constexpr uint32_t kDsaDecodeRowCutoff = 32;
constexpr uint32_t kArgmaxGroups = 32;

uint64_t alignUp(uint64_t v, uint64_t align = kAlign) noexcept {
  return (v + align - 1) & ~(align - 1);
}

uint32_t requireU32(const GgufFile &file, std::string_view key) {
  if (const auto v = file.metadata().integerValue(key)) return static_cast<uint32_t>(*v);
  if (const auto arr = file.numericArray(key)) {
    uint32_t best = 0;
    for (double d : *arr) {
      if (d > 0.0) best = std::max(best, static_cast<uint32_t>(d));
    }
    if (best > 0) return best;
  }
  throw std::runtime_error("missing NemoChonk GGUF key: " + std::string(key));
}

float requireF32(const GgufMetadata &meta, std::string_view key, float fallback) {
  const auto v = meta.floatValue(key);
  return v ? static_cast<float>(*v) : fallback;
}

gguf::TensorRows makeTensorRows(const GgufFile &file, const GgufTensor &t) {
  gguf::TensorRows r;
  r.name = t.name;
  r.type = t.type;
  r.offset = t.offset;
  r.rows = t.rows();
  const GgmlTypeTraits *traits = ggmlTypeTraits(t.type);
  if (!traits) throw std::runtime_error("unsupported ggml type for " + t.name);
  r.rowBytes = (t.columns() / traits->blockElements) * traits->blockBytes;
  r.file = &file.source(t.file);
  r.first = 0;
  r.windows = 1;
  r.window = 0;
  return r;
}

// Helper to incrementally pack copies and repacks into one gguf::Image buffer.
struct ImagePacker final {
  gguf::Image plan;
  uint64_t cursor = 0;

  struct CopySlice final {
    uint64_t offset = 0;
    uint64_t bytes = 0;
  };
  struct RepackSlice final {
    uint32_t format = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t p0Off = 0, p0Bytes = 0;
    uint64_t p1Off = 0, p1Bytes = 0;
    uint64_t metaOff = 0, metaBytes = 0;
  };

  CopySlice addCopy(const GgufFile &file, const GgufTensor &t, uint64_t reserveBytes = 0) {
    cursor = alignUp(cursor);
    const uint64_t dst = cursor;
    const gguf::TensorRows src = makeTensorRows(file, t);
    const uint64_t copyLen = src.rows * src.rowBytes;
    const uint64_t totalLen = std::max(copyLen, reserveBytes);
    plan.copies.push_back(gguf::Copy{dst, src, gguf::Conversion::None});
    cursor += totalLen;
    return {dst, totalLen};
  }

  RepackSlice addRepack(const GgufFile &file, std::span<const GgufTensor *const> sources, uint32_t paddedRows = 0) {
    if (sources.empty()) throw std::invalid_argument("empty repack sources");
    const uint32_t fmt = gguf_format_of(sources[0]->type);
    if (fmt >= GGUF_FMT_COUNT) throw std::runtime_error("unsupported quantized type for " + sources[0]->name);
    const uint64_t cols = sources[0]->columns();
    uint64_t totalRows = 0;
    std::vector<gguf::TensorRows> rowsVec;
    rowsVec.reserve(sources.size());
    for (const GgufTensor *t : sources) {
      if (t->type != sources[0]->type || t->columns() != cols)
        throw std::runtime_error("mismatched fused repack tensor: " + t->name);
      rowsVec.push_back(makeTensorRows(file, *t));
      totalRows += t->rows();
    }
    const uint64_t finalRows = paddedRows ? std::max<uint64_t>(paddedRows, totalRows) : totalRows;
    if (finalRows % QUANT_TILE_ROWS)
      throw std::runtime_error("repack rows not aligned to QUANT_TILE_ROWS for " + sources[0]->name);

    const GgufPlaneBytes pb = ggufPlaneBytes(kQuantFormats[fmt], finalRows, cols);
    RepackSlice s;
    s.format = fmt;
    s.rows = static_cast<uint32_t>(finalRows);
    s.cols = static_cast<uint32_t>(cols);
    s.p0Bytes = pb.plane0;
    s.p1Bytes = pb.plane1;
    s.metaBytes = pb.meta;

    cursor = alignUp(cursor);
    s.p0Off = cursor;
    cursor += pb.plane0;

    if (pb.plane1) {
      cursor = alignUp(cursor);
      s.p1Off = cursor;
      cursor += pb.plane1;
    } else {
      s.p1Off = 0;
    }

    cursor = alignUp(cursor);
    s.metaOff = cursor;
    cursor += pb.meta;

    plan.repacks.push_back(gguf::Repack{fmt, finalRows, cols, s.p0Off, s.p1Off, s.metaOff, std::move(rowsVec)});
    return s;
  }

  metal::MetalBuffer finalize(metal::MetalBackend &backend, std::string_view label) {
    plan.bytes = alignUp(std::max<uint64_t>(cursor, kAlign), 4096);
    plan.residentBytes = plan.bytes;
    metal::MetalBuffer buf = backend.allocateBuffer(plan.bytes, metal::BufferStorage::Shared, label);
    writeGgufImage(backend, buf, plan);
    return buf;
  }
};

ops::QuantizedSegment segmentOf(const metal::MetalBackend &backend, const metal::MetalBuffer &img,
                                const ImagePacker::RepackSlice &s) {
  metal::MetalBuffer p0 = backend.view(img, s.p0Off, s.p0Bytes);
  metal::MetalBuffer p1 = s.p1Bytes ? backend.view(img, s.p1Off, s.p1Bytes) : metal::MetalBuffer{};
  metal::MetalBuffer meta = backend.view(img, s.metaOff, s.metaBytes);
  return ops::QuantizedSegment::planes(s.format, s.rows, s.cols, std::move(p0), std::move(p1), std::move(meta));
}

ops::Projection projectionOf(const metal::MetalBackend &backend, const metal::MetalBuffer &img,
                             const ImagePacker::RepackSlice &s,
                             ops::FloatOutput dest = ops::FloatOutput::BFloat16) {
  ops::BlockWeights bw;
  bw.segments.push_back(segmentOf(backend, img, s));
  ops::Projection p(s.rows, s.cols, std::move(bw));
  p.destination = dest;
  return p;
}

} // namespace

NemoChonkModel::NemoChonkModel(metal::MetalBackend &backend, const std::filesystem::path &ggufPath,
                               NemoChonkOptions options)
    : backend_(backend),
      options_(options),
      linearPrefill_(backend.capabilities(), options.int8Activations, ops::StepKind::Prefill),
      linearDecode_(backend.capabilities(), options.int8Activations, ops::StepKind::Decode),
      useMmaMoe_(backend.capabilities().isApple7Or8()) {
  loadWeights(ggufPath);
  allocateStateAndScratch();
  initAneMixer();
  initAneFfn();
  reset();
}

NemoChonkModel::~NemoChonkModel() = default;

void NemoChonkModel::loadWeights(const std::filesystem::path &ggufPath) {
  OpenGguf open({ggufPath});
  const GgufFile &file = open.file();
  const GgufMetadata &meta = file.metadata();

  if (meta.architecture() != "nemochonk")
    throw std::runtime_error("expected nemochonk GGUF architecture, got: " + meta.architecture());

  config_.blocks = requireU32(file, "nemochonk.block_count");
  config_.hidden = requireU32(file, "nemochonk.embedding_length");
  config_.vocab = requireU32(file, "nemochonk.vocab_size");
  config_.denseFfn = requireU32(file, "nemochonk.feed_forward_length");
  config_.attnHeads = requireU32(file, "nemochonk.attention.head_count");
  config_.headDim = requireU32(file, "nemochonk.attention.key_length");
  config_.idxHeads = requireU32(file, "nemochonk.attention.indexer.head_count");
  config_.idxDim = requireU32(file, "nemochonk.attention.indexer.key_length");
  config_.idxTopK = requireU32(file, "nemochonk.attention.indexer.top_k");
  config_.ssmHeads = requireU32(file, "nemochonk.ssm.group_count");
  config_.ssmKeyDim = requireU32(file, "nemochonk.ssm.state_size");
  config_.ssmInner = requireU32(file, "nemochonk.ssm.inner_size");
  config_.ssmValDim = config_.ssmInner / config_.ssmHeads;
  config_.ssmConvK = requireU32(file, "nemochonk.ssm.conv_kernel");
  config_.householder = 3;
  config_.experts = requireU32(file, "nemochonk.expert_count");
  config_.expertsPerToken = requireU32(file, "nemochonk.expert_used_count");
  config_.moeLatent = requireU32(file, "nemochonk.moe_latent_size");
  config_.rmsEps = requireF32(meta, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
  config_.lnEps = requireF32(meta, "nemochonk.attention.layer_norm_epsilon", 1e-6f);
  config_.routedScale = requireF32(meta, "nemochonk.expert_weights_scale", 3.16f);
  config_.reluClamp = 16.0f;

  // Global weights: token_embd (raw Q8_0 rows), output_norm, hc_head_read, output (repacked Q8_0).
  {
    ImagePacker gp;
    const GgufTensor &tok = file.require("token_embd.weight");
    const GgufTensor &outNorm = file.require("output_norm.weight");
    const GgufTensor &headRead = file.require("hc_head_read.weight");
    const GgufTensor &lm = file.require("output.weight");

    const auto tokSlice = gp.addCopy(file, tok);
    const auto outNormSlice = gp.addCopy(file, outNorm);
    const auto headReadSlice = gp.addCopy(file, headRead);
    const std::array<const GgufTensor *, 1> lmSrc{&lm};
    const auto lmSlice = gp.addRepack(file, lmSrc);

    globalImage_ = gp.finalize(backend_, "nemochonk/global");
    weightBytes_ += globalImage_.allocatedBytes();

    const uint32_t tokFmt = gguf_format_of(tok.type);
    tokenEmbd_ = ops::EmbeddingWeights{
        config_.vocab, config_.hidden,
        ops::StoredRows{backend_.view(globalImage_, tokSlice.offset, tokSlice.bytes), tokFmt}};
    outputNorm_ = backend_.view(globalImage_, outNormSlice.offset, outNormSlice.bytes);
    hcHeadRead_ = backend_.view(globalImage_, headReadSlice.offset, headReadSlice.bytes);
    lmHead_ = projectionOf(backend_, globalImage_, lmSlice, ops::FloatOutput::Float32);
  }

  // Shared MoE constants (identity slot table [0..511], scales = 1.0f).
  slotTable_ = backend_.allocateBuffer(uint64_t{config_.experts} * sizeof(uint32_t),
                                       metal::BufferStorage::Shared, "nemochonk/moe-slots");
  auto *slotsPtr = static_cast<uint32_t *>(slotTable_.contents());
  for (uint32_t e = 0; e < config_.experts; ++e) slotsPtr[e] = e;

  expertScales_ = backend_.allocateBuffer(uint64_t{3} * config_.experts * sizeof(float),
                                          metal::BufferStorage::Shared, "nemochonk/moe-scales");
  auto *scalesPtr = static_cast<float *>(expertScales_.contents());
  std::fill(scalesPtr, scalesPtr + 3 * config_.experts, 1.0f);

  layers_.resize(config_.blocks);
  uint32_t nextDsa = 0, nextGdp = 0;

  for (uint32_t i = 0; i < config_.blocks; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerWeights &l = layers_[i];
    l.isDsa = file.find(p + "indexer.attn_k.weight") != nullptr;
    l.hasDenseFfn = file.find(p + "ffn_up.weight") != nullptr;
    l.hasMoe = file.find(p + "ffn_up_exps.weight") != nullptr;
    if (l.isDsa) l.dsaIndex = nextDsa++;
    else l.gdpIndex = nextGdp++;

    ImagePacker lp;
    const auto attnNormS = lp.addCopy(file, file.require(p + "attn_norm.weight"));
    const auto hcAttnReadS = lp.addCopy(file, file.require(p + "hc_attn_read.weight"));
    const auto hcAttnWriteS = lp.addCopy(file, file.require(p + "hc_attn_write.weight"));
    const auto hcAttnMixS = lp.addCopy(file, file.require(p + "hc_attn_mix.weight"));

    ImagePacker::RepackSlice qkvgS{}, baS{}, woS{};
    ImagePacker::CopySlice convS{}, ssmAS{}, ssmDtBS{}, ssmNormS{};

    ImagePacker::RepackSlice dsaQkvS{}, dsaWoS{}, idxQBS{}, idxKS{};
    ImagePacker::CopySlice idxProjS{}, idxQNormWS{}, idxQNormBS{}, idxKNormWS{}, idxKNormBS{};

    if (!l.isDsa) {
      const GgufTensor &wq = file.require(p + "attn_q.weight");
      const GgufTensor &wk = file.require(p + "attn_k.weight");
      const GgufTensor &wv = file.require(p + "attn_v.weight");
      const GgufTensor &wg = file.require(p + "attn_gate.weight");
      const std::array<const GgufTensor *, 4> qkvgSrc{&wq, &wk, &wv, &wg};
      qkvgS = lp.addRepack(file, qkvgSrc);

      const GgufTensor &sb = file.require(p + "ssm_beta.weight");
      const GgufTensor &sa = file.require(p + "ssm_alpha.weight");
      const std::array<const GgufTensor *, 2> baSrc{&sb, &sa};
      const uint32_t baPadded = static_cast<uint32_t>(
          ((sb.rows() + sa.rows() + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS) * QUANT_TILE_ROWS);
      baS = lp.addRepack(file, baSrc, baPadded);

      const GgufTensor &woT = file.require(p + "attn_output.weight");
      const std::array<const GgufTensor *, 1> woSrc{&woT};
      woS = lp.addRepack(file, woSrc);

      convS = lp.addCopy(file, file.require(p + "ssm_conv1d.weight"));
      ssmAS = lp.addCopy(file, file.require(p + "ssm_a.weight"));
      ssmDtBS = lp.addCopy(file, file.require(p + "ssm_dt.bias"));
      ssmNormS = lp.addCopy(file, file.require(p + "ssm_norm.weight"));
    } else {
      const GgufTensor &wq = file.require(p + "attn_q.weight");
      const GgufTensor &wk = file.require(p + "attn_k.weight");
      const GgufTensor &wv = file.require(p + "attn_v.weight");
      const std::array<const GgufTensor *, 3> qkvSrc{&wq, &wk, &wv};
      dsaQkvS = lp.addRepack(file, qkvSrc);

      const GgufTensor &woT = file.require(p + "attn_output.weight");
      const std::array<const GgufTensor *, 1> woSrc{&woT};
      dsaWoS = lp.addRepack(file, woSrc);

      const GgufTensor &iqbT = file.require(p + "indexer.attn_q_b.weight");
      const std::array<const GgufTensor *, 1> iqbSrc{&iqbT};
      idxQBS = lp.addRepack(file, iqbSrc);

      const GgufTensor &ikT = file.require(p + "indexer.attn_k.weight");
      const std::array<const GgufTensor *, 1> ikSrc{&ikT};
      idxKS = lp.addRepack(file, ikSrc);

      // Pad indexer.proj from 4 rows to 8 rows for addGgufFloat (requires n % 8 == 0).
      const GgufTensor &ipT = file.require(p + "indexer.proj.weight");
      idxProjS = lp.addCopy(file, ipT, uint64_t{8} * config_.hidden * sizeof(float));

      idxQNormWS = lp.addCopy(file, file.require(p + "indexer.q_norm.weight"));
      idxQNormBS = lp.addCopy(file, file.require(p + "indexer.q_norm.bias"));
      idxKNormWS = lp.addCopy(file, file.require(p + "indexer.k_norm.weight"));
      idxKNormBS = lp.addCopy(file, file.require(p + "indexer.k_norm.bias"));
    }

    ImagePacker::CopySlice ffnNormS{}, hcFfnReadS{}, hcFfnWriteS{}, hcFfnMixS{};
    ImagePacker::RepackSlice ffnUpS{}, ffnDownS{};
    ImagePacker::CopySlice hcMoeReadS{}, preExpNormS{}, routedNormS{}, expProbsBS{}, routerS{};
    ImagePacker::RepackSlice latDownS{}, latUpS{}, shUpS{}, shDownS{}, upExpsS{}, downExpsS{};

    if (l.hasDenseFfn || l.hasMoe) {
      ffnNormS = lp.addCopy(file, file.require(p + "ffn_norm.weight"));
      hcFfnReadS = lp.addCopy(file, file.require(p + "hc_ffn_read.weight"));
      hcFfnWriteS = lp.addCopy(file, file.require(p + "hc_ffn_write.weight"));
      hcFfnMixS = lp.addCopy(file, file.require(p + "hc_ffn_mix.weight"));
    }

    if (l.hasDenseFfn) {
      const GgufTensor &upT = file.require(p + "ffn_up.weight");
      const GgufTensor &dnT = file.require(p + "ffn_down.weight");
      const std::array<const GgufTensor *, 1> upSrc{&upT}, dnSrc{&dnT};
      ffnUpS = lp.addRepack(file, upSrc);
      ffnDownS = lp.addRepack(file, dnSrc);
    }

    if (l.hasMoe) {
      hcMoeReadS = lp.addCopy(file, file.require(p + "hc_moe_read.weight"));
      preExpNormS = lp.addCopy(file, file.require(p + "ffn_pre_exp_norm.weight"));
      routedNormS = lp.addCopy(file, file.require(p + "ffn_routed_norm.weight"));
      expProbsBS = lp.addCopy(file, file.require(p + "exp_probs_b.bias"));
      routerS = lp.addCopy(file, file.require(p + "ffn_gate_inp.weight"));

      const GgufTensor &ldT = file.require(p + "ffn_latent_down.weight");
      const GgufTensor &luT = file.require(p + "ffn_latent_up.weight");
      const GgufTensor &suT = file.require(p + "ffn_up_shexp.weight");
      const GgufTensor &sdT = file.require(p + "ffn_down_shexp.weight");
      const GgufTensor &ueT = file.require(p + "ffn_up_exps.weight");
      const GgufTensor &deT = file.require(p + "ffn_down_exps.weight");
      if (!config_.moeExpertFfn) config_.moeExpertFfn = static_cast<uint32_t>(ueT.dims.at(1));

      const std::array<const GgufTensor *, 1> ldSrc{&ldT}, luSrc{&luT}, suSrc{&suT}, sdSrc{&sdT},
          ueSrc{&ueT}, deSrc{&deT};
      latDownS = lp.addRepack(file, ldSrc);
      latUpS = lp.addRepack(file, luSrc);
      shUpS = lp.addRepack(file, suSrc);
      shDownS = lp.addRepack(file, sdSrc);
      upExpsS = lp.addRepack(file, ueSrc);
      downExpsS = lp.addRepack(file, deSrc);
    }

    l.image = lp.finalize(backend_, "nemochonk/layer-" + std::to_string(i));
    weightBytes_ += l.image.allocatedBytes();

    const auto viewC = [&](const ImagePacker::CopySlice &s) {
      return backend_.view(l.image, s.offset, s.bytes);
    };
    l.attnNorm = viewC(attnNormS);
    l.hcAttnRead = viewC(hcAttnReadS);
    l.hcAttnWrite = viewC(hcAttnWriteS);
    l.hcAttnMix = viewC(hcAttnMixS);

    if (!l.isDsa) {
      l.qkvg = projectionOf(backend_, l.image, qkvgS);
      l.ba = projectionOf(backend_, l.image, baS);
      l.wo = projectionOf(backend_, l.image, woS);
      l.ssmConv1d = viewC(convS);
      l.ssmA = viewC(ssmAS);
      l.ssmDtB = viewC(ssmDtBS);
      l.ssmNorm = viewC(ssmNormS);
    } else {
      l.dsaQkv = projectionOf(backend_, l.image, dsaQkvS);
      l.dsaWo = projectionOf(backend_, l.image, dsaWoS);
      l.indexerQB = projectionOf(backend_, l.image, idxQBS);
      l.indexerK = projectionOf(backend_, l.image, idxKS);
      l.indexerProj = ops::QuantizedSegment::floats(8, config_.hidden, viewC(idxProjS));
      l.idxQNormW = viewC(idxQNormWS);
      l.idxQNormB = viewC(idxQNormBS);
      l.idxKNormW = viewC(idxKNormWS);
      l.idxKNormB = viewC(idxKNormBS);
    }

    if (l.hasDenseFfn || l.hasMoe) {
      l.ffnNorm = viewC(ffnNormS);
      l.hcFfnRead = viewC(hcFfnReadS);
      l.hcFfnWrite = viewC(hcFfnWriteS);
      l.hcFfnMix = viewC(hcFfnMixS);
    }
    if (l.hasDenseFfn) {
      l.ffnUp = projectionOf(backend_, l.image, ffnUpS);
      l.ffnDown = projectionOf(backend_, l.image, ffnDownS);
    }
    if (l.hasMoe) {
      l.hcMoeRead = viewC(hcMoeReadS);
      l.ffnPreExpNorm = viewC(preExpNormS);
      l.ffnRoutedNorm = viewC(routedNormS);
      l.expProbsB = viewC(expProbsBS);
      l.router = ops::QuantizedSegment::floats(config_.experts, config_.hidden, viewC(routerS));
      l.latentDown = projectionOf(backend_, l.image, latDownS);
      l.latentUp = projectionOf(backend_, l.image, latUpS);
      l.sharedUp = projectionOf(backend_, l.image, shUpS);
      l.sharedDown = projectionOf(backend_, l.image, shDownS);
      l.routedUp = segmentOf(backend_, l.image, upExpsS);
      l.routedDown = segmentOf(backend_, l.image, downExpsS);

      // Build ExpertChunks pointing projection 0 & 1 to routedUp, projection 2 to routedDown.
      std::vector<metal::MetalBuffer> planes{
          l.routedUp.plane0, l.routedUp.plane1Slot(), l.routedUp.meta,
          l.routedUp.plane0, l.routedUp.plane1Slot(), l.routedUp.meta,
          l.routedDown.plane0, l.routedDown.plane1Slot(), l.routedDown.meta};
      l.expertChunks = ops::ExpertChunks::of(std::move(planes), config_.experts, config_.experts,
                                             config_.experts, l.routedUp, l.routedUp, l.routedDown);
    }
  }

  gdpStates_.resize(nextGdp);
  dsaStates_.resize(nextDsa);
}

void NemoChonkModel::allocateStateAndScratch() {
  const auto allocState = [&](uint64_t bytes, const std::string &label) {
    metal::MetalBuffer b = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    stateBytes_ += b.allocatedBytes();
    return b;
  };
  const auto allocScratch = [&](uint64_t bytes, const std::string &label) {
    metal::MetalBuffer b = backend_.allocateBuffer(std::max<uint64_t>(bytes, 256),
                                                   metal::BufferStorage::Shared, label);
    scratchBytes_ += b.allocatedBytes();
    return b;
  };

  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;

  for (size_t i = 0; i < gdpStates_.size(); ++i) {
    gdpStates_[i].convState = allocState(uint64_t{config_.ssmConvK - 1} * convChannels * sizeof(float),
                                         "nemochonk/gdp-conv-state-" + std::to_string(i));
    gdpStates_[i].ssmState = allocState(uint64_t{config_.ssmHeads} * config_.ssmValDim *
                                            config_.ssmKeyDim * sizeof(float),
                                        "nemochonk/gdp-ssm-state-" + std::to_string(i));
  }
  for (size_t i = 0; i < dsaStates_.size(); ++i) {
    dsaStates_[i].kCache = allocState(uint64_t{options_.maxSeqLen} * config_.headDim * sizeof(uint16_t),
                                      "nemochonk/dsa-k-cache-" + std::to_string(i));
    dsaStates_[i].vCache = allocState(uint64_t{options_.maxSeqLen} * config_.headDim * sizeof(uint16_t),
                                      "nemochonk/dsa-v-cache-" + std::to_string(i));
    dsaStates_[i].ikCache = allocState(uint64_t{options_.maxSeqLen} * config_.idxDim * sizeof(uint16_t),
                                       "nemochonk/dsa-ik-cache-" + std::to_string(i));
  }

  // Compute maximum storage rows and LinearScratch across all projections at decode (1) and prefill (maxChunk).
  const uint32_t maxChunk = options_.maxChunkRows;
  uint32_t maxStoreRows = maxChunk;
  ops::LinearScratchSize linSz{};
  const auto accountProj = [&](const ops::Projection &proj, bool includePrefill) {
    const ops::ProjectionShape sh = proj.shape();
    maxStoreRows = std::max(maxStoreRows, linearDecode_.storageRows(1, sh));
    linSz.include(linearDecode_.scratchSize(sh, 1));
    if (includePrefill) {
      maxStoreRows = std::max(maxStoreRows, linearPrefill_.storageRows(maxChunk, sh));
      linSz.include(linearPrefill_.scratchSize(sh, maxChunk));
      linSz.include(linearPrefill_.prefillSplitScratchSize(sh, maxChunk));
    }
  };
  accountProj(lmHead_, false);
  for (const LayerWeights &l : layers_) {
    if (!l.isDsa) {
      accountProj(l.qkvg, true);
      accountProj(l.ba, true);
      accountProj(l.wo, true);
    } else {
      accountProj(l.dsaQkv, true);
      accountProj(l.dsaWo, true);
      accountProj(l.indexerQB, true);
      accountProj(l.indexerK, true);
    }
    if (l.hasDenseFfn) {
      accountProj(l.ffnUp, true);
      accountProj(l.ffnDown, true);
    }
    if (l.hasMoe) {
      accountProj(l.latentDown, true);
      accountProj(l.latentUp, true);
      accountProj(l.sharedUp, true);
      accountProj(l.sharedDown, true);
    }
  }
  const uint32_t lmRows = linearDecode_.storageRows(1, lmHead_.shape());

  tokensBuf_ = allocScratch(uint64_t{maxChunk} * sizeof(uint32_t), "nemochonk/tokens");
  streams_ = allocScratch(uint64_t{maxChunk} * 3 * config_.hidden * sizeof(float), "nemochonk/streams");
  normOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/norm-out");
  shortcutOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/shortcut-out");
  subUpdate_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/sub-update");
  routedOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/routed-out");
  lastNormOut_ = allocScratch(uint64_t{std::max(lmRows, 8u)} * config_.hidden * sizeof(uint16_t), "nemochonk/last-norm");
  logitsF32_ = allocScratch(uint64_t{lmRows} * config_.vocab * sizeof(float), "nemochonk/logits-f32");
  argmaxBuf_ = allocScratch(uint64_t{kArgmaxGroups} * sizeof(NemoArgmaxPartial), "nemochonk/argmax");

  // GDP scratch.
  qkvg_ = allocScratch(uint64_t{maxStoreRows} * qkvgStride * sizeof(uint16_t), "nemochonk/gdp-qkvg");
  ba_ = allocScratch(uint64_t{maxStoreRows} * 128 * sizeof(uint16_t), "nemochonk/gdp-ba");
  convOut_ = allocScratch(uint64_t{maxChunk} * convChannels * sizeof(float), "nemochonk/gdp-conv-out");
  gdpBeta_ = allocScratch(uint64_t{maxChunk} * config_.householder * config_.ssmHeads * sizeof(float), "nemochonk/gdp-beta");
  gdpDecay_ = allocScratch(uint64_t{maxChunk} * config_.ssmHeads * sizeof(float), "nemochonk/gdp-decay");
  gdpOutF32_ = allocScratch(uint64_t{maxChunk} * config_.ssmInner * sizeof(float), "nemochonk/gdp-out-f32");
  gdpGated_ = allocScratch(uint64_t{maxStoreRows} * config_.ssmInner * sizeof(uint16_t), "nemochonk/gdp-gated");

  // DSA scratch.
  const uint32_t dsaQkvCols = config_.attnHeads * config_.headDim + 2 * config_.headDim;
  dsaQkv_ = allocScratch(uint64_t{maxStoreRows} * dsaQkvCols * sizeof(uint16_t), "nemochonk/dsa-qkv");
  dsaIqIn_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/dsa-iq-in");
  dsaIq_ = allocScratch(uint64_t{maxStoreRows} * config_.idxHeads * config_.idxDim * sizeof(uint16_t), "nemochonk/dsa-iq");
  dsaIkRaw_ = allocScratch(uint64_t{maxStoreRows} * config_.idxDim * sizeof(uint16_t), "nemochonk/dsa-ik-raw");
  dsaIw_ = allocScratch(uint64_t{maxChunk} * 8 * sizeof(float), "nemochonk/dsa-iw");
  dsaScores_ = allocScratch(uint64_t{maxChunk} * options_.maxSeqLen * sizeof(float), "nemochonk/dsa-scores");
  dsaTopk_ = allocScratch(uint64_t{maxChunk} * config_.idxTopK * sizeof(uint32_t), "nemochonk/dsa-topk");
  const uint64_t maxDecodePartialSlots = uint64_t{kDsaDecodeRowCutoff} * kMaxDecodeSplits * config_.attnHeads;
  dsaPartialM_ = allocScratch(maxDecodePartialSlots * sizeof(float), "nemochonk/dsa-partial-m");
  dsaPartialL_ = allocScratch(maxDecodePartialSlots * sizeof(float), "nemochonk/dsa-partial-l");
  dsaPartialO_ = allocScratch(maxDecodePartialSlots * config_.headDim * sizeof(float), "nemochonk/dsa-partial-o");
  dsaAttnOut_ = allocScratch(uint64_t{maxStoreRows} * config_.attnHeads * config_.headDim * sizeof(uint16_t),
                             "nemochonk/dsa-attn-out");

  // Dense FFN & MoE scratch.
  const uint32_t maxInter = std::max(config_.denseFfn, config_.moeExpertFfn);
  denseInter_ = allocScratch(uint64_t{maxStoreRows} * maxInter * sizeof(uint16_t), "nemochonk/dense-inter");
  moeLatent_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-latent");
  moeRouted_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-routed");
  moeNormed_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-normed");
  zeroLatent_ = allocScratch(uint64_t{maxChunk} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-zero-latent");
  std::memset(zeroLatent_.contents(), 0, zeroLatent_.sizeBytes());
  zeroHidden_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/zero-hidden");
  std::memset(zeroHidden_.contents(), 0, zeroHidden_.sizeBytes());

  const uint64_t maxRoutes = uint64_t{maxChunk} * config_.expertsPerToken;
  const uint32_t maxTileRows = 32;
  const uint32_t maxTiles = static_cast<uint32_t>(std::min<uint64_t>(maxRoutes / 8 + config_.experts, maxRoutes));
  const uint64_t matmulRows = maxRoutes + maxTileRows - 1;
  const uint64_t scoreBytes = uint64_t{maxChunk} * SPLASH_MOE_WIDE_EXPERT_SLOTS * sizeof(float);
  const uint64_t groupedInBytes = std::max(scoreBytes, matmulRows * config_.moeLatent * sizeof(uint16_t));

  moeScratch_.selectedExperts = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-selected");
  moeScratch_.routingWeights = allocScratch(maxRoutes * sizeof(float), "nemochonk/moe-weights");
  moeScratch_.tileDescriptors = allocScratch(uint64_t{maxTiles} * sizeof(MoeTileDescriptor), "nemochonk/moe-tiles");
  moeScratch_.tileCount = allocScratch(sizeof(MoeTileCount), "nemochonk/moe-tile-count");
  moeScratch_.groupedRoutes = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-grouped-routes");
  moeScratch_.routeRows = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-route-rows");
  moeScratch_.expertSlots = allocScratch(uint64_t{config_.experts} * sizeof(uint32_t), "nemochonk/moe-expert-slots");
  moeScratch_.groupedInput = allocScratch(groupedInBytes, "nemochonk/moe-grouped-input");
  moeScratch_.expertIntermediate = allocScratch(matmulRows * config_.moeExpertFfn * sizeof(uint16_t),
                                                "nemochonk/moe-intermediate");
  moeScratch_.expertOutput = allocScratch(maxRoutes * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-output");

  linearScratch_.input = allocScratch(linSz.input, "nemochonk/lin-input");
  linearScratch_.sums = allocScratch(linSz.sums, "nemochonk/lin-sums");
  linearScratch_.partials = allocScratch(linSz.partials, "nemochonk/lin-partials");
  linearScratch_.counters = allocScratch(linSz.counters, "nemochonk/lin-counters");
  std::memset(linearScratch_.counters.contents(), 0, linearScratch_.counters.sizeBytes());
}

void NemoChonkModel::initAneMixer() {
  if (!options_.aneMixer) return;
  if (const auto why = ane::unavailable()) {
    logWarning("NemoChonk ANE mixer disabled (", *why, ")");
    return;
  }
  constexpr uint32_t kAneBlockWidth = 4608;
  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;
  const uint32_t dsaQkvStride = config_.attnHeads * config_.headDim + 2 * config_.headDim;

  if (qkvgStride % kAneBlockWidth != 0 || dsaQkvStride != kAneBlockWidth) return;

  std::vector<ops::NemoAneMixerLayer> specs(layers_.size());
  uint32_t totalBlocks = 0;
  for (size_t i = 0; i < layers_.size(); ++i) {
    const LayerWeights &l = layers_[i];
    if (!l.isDsa) {
      const uint32_t blocks = std::min(l.hasMoe ? options_.aneGdpMoeBlocks : options_.aneGdpDenseBlocks,
                                       qkvgStride / kAneBlockWidth);
      if (blocks > 0) {
        specs[i] = {&l.qkvg.blocks().segments.front(), qkvgStride, blocks};
        totalBlocks += blocks;
      }
    } else if (l.hasMoe && options_.aneDsaMoe) {
      specs[i] = {&l.dsaQkv.blocks().segments.front(), dsaQkvStride, 1u};
      totalBlocks += 1u;
    }
  }
  if (!totalBlocks) return;

  aneMixer_ = std::make_unique<ops::AneNemoMixer>(backend_, specs, kAneBlockWidth, options_.aneMinRows,
                                                  options_.maxChunkRows);
}

void NemoChonkModel::initAneFfn() {
  if (!options_.aneFfn || !options_.aneFfnBlockCols) return;
  if (const auto why = ane::unavailable()) {
    logWarning("NemoChonk ANE FFN disabled (", *why, ")");
    return;
  }
  const uint32_t blockCols = options_.aneFfnBlockCols;
  std::vector<ops::NemoAneFfnLayer> specs(layers_.size());
  uint32_t totalBlocks = 0;
  for (size_t i = 0; i < layers_.size(); ++i) {
    const LayerWeights &l = layers_[i];
    if (l.hasDenseFfn && options_.aneDenseFfnBlocks > 0) {
      const uint32_t maxBlocks = (config_.denseFfn - 64u) / blockCols;
      const uint32_t blocks = std::min(options_.aneDenseFfnBlocks, maxBlocks);
      if (blocks > 0 && (config_.denseFfn - blocks * blockCols) % 64u == 0) {
        specs[i] = {&l.ffnUp, &l.ffnDown, blocks};
        totalBlocks += blocks;
      }
    } else if (l.hasMoe && options_.aneSharedFfnBlocks > 0) {
      const uint32_t maxBlocks = (config_.moeExpertFfn - 64u) / blockCols;
      const uint32_t blocks = std::min(options_.aneSharedFfnBlocks, maxBlocks);
      if (blocks > 0 && (config_.moeExpertFfn - blocks * blockCols) % 64u == 0) {
        specs[i] = {&l.sharedUp, &l.sharedDown, blocks};
        totalBlocks += blocks;
      }
    }
  }
  if (!totalBlocks) return;

  aneFfn_ = std::make_unique<ops::AneNemoFfn>(backend_, specs, blockCols, config_.reluClamp, options_.aneMinRows,
                                              options_.maxChunkRows);
}

void NemoChonkModel::addShortcutMoe(metal::CommandGraph &graph, const LayerWeights &l, uint32_t rows) const {
  const uint32_t H = config_.hidden;
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;

  const ops::FloatTile rTile = lin.ggufFloatTile(rows, config_.experts, ops::QuantizedSegment::kFloat32);
  ops::addGgufFloat(graph, shortcutOut_, l.router, moeScratch_.groupedInput, rows,
                    SPLASH_MOE_WIDE_EXPERT_SLOTS, 0, ops::FloatOutput::Float32, rTile);
  graph.add("moe_route_select_f32_e512_sigmoid_biased_s0",
            {moeScratch_.groupedInput, l.expProbsB, moeScratch_.selectedExperts, moeScratch_.routingWeights},
            MoeBiasedRouteParams{{rows, H, config_.experts, config_.expertsPerToken}, config_.routedScale},
            {rows, 1, 1}, {SPLASH_MOE_WIDE_EXPERT_SLOTS, 1, 1});

  const uint32_t tileRows = (rows > 32) ? 32u : 8u;
  const uint32_t upCols = config_.moeExpertFfn / GGUF_TILE_COLUMNS;
  const uint32_t dnCols = config_.moeLatent / GGUF_TILE_COLUMNS;
  const uint32_t maxTiles = static_cast<uint32_t>(std::min<uint64_t>(
      uint64_t{rows} * config_.expertsPerToken / tileRows + config_.experts,
      uint64_t{rows} * config_.expertsPerToken));

  graph.add("moe_group_routes_e512_s0",
            {moeScratch_.selectedExperts, moeScratch_.tileDescriptors, moeScratch_.tileCount,
             moeScratch_.groupedRoutes, moeScratch_.routeRows, slotTable_, moeScratch_.expertSlots},
            MoeGroupParams{rows, config_.expertsPerToken, tileRows, config_.experts, upCols, dnCols, 0, 0, 0},
            {1, 1, 1}, {SPLASH_MOE_WIDE_EXPERT_SLOTS, 1, 1});

  addLinear(graph, shortcutOut_, l.latentDown, moeLatent_, rows);
  graph.add("moe_gather_rows",
            {moeLatent_, moeScratch_.groupedRoutes, moeScratch_.tileDescriptors, moeScratch_.tileCount,
             moeScratch_.groupedInput},
            MoeGatherParams{config_.moeLatent, config_.expertsPerToken},
            {maxTiles, config_.moeLatent / 256, 1}, {256, 1, 1});

  const std::string prefix = (useMmaMoe_ ? "moe_expert_gguf_mma_m" : "moe_expert_gguf_m") +
                             std::to_string(tileRows);
  const uint32_t upFmt = l.routedUp.formatId;
  const uint32_t dnFmt = l.routedDown.formatId;
  const std::array<uint32_t, 2> upFmts{upFmt, upFmt};
  const std::array<uint32_t, 2> dnFmts{dnFmt, dnFmt};

  graph.add(prefix + "_up_relu2_s0",
            {moeScratch_.groupedInput, moeScratch_.tileDescriptors, moeScratch_.tileCount,
             slotTable_, slotTable_, slotTable_, moeScratch_.expertIntermediate, slotTable_, expertScales_},
            MoeGgufExpertParams{config_.moeLatent, config_.moeExpertFfn, config_.experts,
                                upFmt, upFmt, config_.experts, config_.experts, MOE_TILES_ALL},
            {upCols, maxTiles, 1},
            metal::IndirectGrid{moeScratch_.tileCount, offsetof(MoeTileCount, gate_up_grid)},
            {GGUF_STAGED_THREADS, 1, 1});
  graph.specialize(upFmts);
  graph.addresses(l.expertChunks.planes());

  graph.add(prefix + "_down_s0",
            {moeScratch_.expertIntermediate, moeScratch_.tileDescriptors, moeScratch_.tileCount,
             slotTable_, slotTable_, slotTable_, moeScratch_.expertOutput, slotTable_, expertScales_},
            MoeGgufExpertParams{config_.moeExpertFfn, config_.moeLatent, config_.experts,
                                dnFmt, dnFmt, config_.experts, config_.experts, MOE_TILES_ALL},
            {dnCols, maxTiles, 1},
            metal::IndirectGrid{moeScratch_.tileCount, offsetof(MoeTileCount, down_grid)},
            {GGUF_STAGED_THREADS, 1, 1});
  graph.specialize(dnFmts);
  graph.addresses(l.expertChunks.planes());

  // Fused weighted combine + RMSNorm (no zeroLatent read, no moeRouted intermediate write).
  graph.add("nemo_moe_combine_rmsnorm",
            {moeScratch_.expertOutput, moeScratch_.routeRows, moeScratch_.routingWeights,
             l.ffnRoutedNorm, moeNormed_},
            NemoMoeCombineNormParams{rows, config_.moeLatent, config_.expertsPerToken, config_.rmsEps},
            {rows, 1, 1}, {256, 1, 1});
  addLinear(graph, moeNormed_, l.latentUp, routedOut_, rows);
}

void NemoChonkModel::reset() {
  for (GdpState &s : gdpStates_) {
    std::memset(s.convState.contents(), 0, s.convState.sizeBytes());
    std::memset(s.ssmState.contents(), 0, s.ssmState.sizeBytes());
  }
  position_ = 0;
}

ops::PreparedInput NemoChonkModel::addLinear(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                             const ops::Projection &proj, const metal::MetalBuffer &output,
                                             uint32_t rows, ops::PreparedInput prepared) const {
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;
  const ops::LinearPlan plan = lin.plan(proj, rows);
  ops::LinearBuffers bufs;
  bufs.input = input;
  bufs.output = output;
  bufs.scratch = linearScratch_;
  bufs.prepared = std::move(prepared);
  return lin.add(graph, std::move(bufs), proj, plan);
}

NemoChonkStepStats NemoChonkModel::runChunk(std::span<const uint32_t> tokens, bool computeLogits) {
  const uint32_t rows = static_cast<uint32_t>(tokens.size());
  if (!rows || rows > options_.maxChunkRows)
    throw std::invalid_argument("invalid NemoChonk chunk rows");
  if (position_ + rows > options_.maxSeqLen)
    throw std::runtime_error("NemoChonk sequence exceeds maxSeqLen");

  std::memcpy(tokensBuf_.contents(), tokens.data(), uint64_t{rows} * sizeof(uint32_t));

  const bool useAneMixer = aneMixer_ && aneMixer_->offloads(rows) && aneMixer_->begin();
  const bool useAneFfn = aneFfn_ && aneFfn_->offloads(rows) && aneFfn_->begin();
  metal::CommandGraph graph((useAneMixer || useAneFfn) ? 2048 : 1024);
  const uint32_t H = config_.hidden;
  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;
  const uint32_t dsaQkvStride = config_.attnHeads * config_.headDim + 2 * config_.headDim;
  const uint32_t kvLen = position_ + rows;
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;

  try {
    // 1. Token embeddings -> fused init + layer 0 pre-mixer wide residual read + RMSNorm.
    ops::Embedding::add(graph, tokensBuf_, tokenEmbd_, subUpdate_, rows);
    {
      const LayerWeights &l0 = layers_[0];
      graph.add("nemo_wide_residual_init_read_rms",
                {subUpdate_, streams_, l0.hcAttnRead, l0.attnNorm, normOut_,
                 l0.hasMoe ? l0.hcMoeRead : l0.hcAttnRead,
                 l0.hasMoe ? l0.ffnPreExpNorm : l0.attnNorm,
                 shortcutOut_},
                NemoWideReadParams{rows, H, config_.rmsEps, l0.hasMoe ? 1u : 0u, 0u},
                {rows, 1, 1}, {256, 1, 1});
    }

    // 2. Run all 40 layers with fused wide-residual write+read boundaries and optional ANE mixer/FFN offload.
    for (uint32_t il = 0; il < config_.blocks; ++il) {
      const LayerWeights &l = layers_[il];
      const bool aneLayer = useAneMixer && aneMixer_->offloadsLayer(il);
      bool shortcutMoeRan = false;

      if (!l.isDsa) {
        // GDP mixer.
        const GdpState &st = gdpStates_[l.gdpIndex];
        if (aneLayer) {
          aneMixer_->start(graph, il, normOut_, rows);
          // Concurrently on GPU while ANE computes offloaded qkvg [4608, 3072] blocks:
          // run any remaining GPU qkvg columns + ba, plus the ENTIRE Shortcut MoE on MoE layers!
          ops::PreparedInput prep{};
          if (const auto &gp = aneMixer_->gpuProjection(il)) {
            prep = addLinear(graph, normOut_, *gp, qkvg_, rows);
          }
          addLinear(graph, normOut_, l.ba, ba_, rows, prep);
          if (l.hasMoe) {
            addShortcutMoe(graph, l, rows);
            shortcutMoeRan = true;
          }
          aneMixer_->join(graph, qkvg_);
        } else {
          const ops::PreparedInput prep = addLinear(graph, normOut_, l.qkvg, qkvg_, rows);
          addLinear(graph, normOut_, l.ba, ba_, rows, prep);
        }

        const NemoGdpParams gp{rows, config_.ssmHeads, config_.ssmKeyDim, config_.ssmValDim,
                               config_.householder, config_.ssmConvK, convChannels, qkvgStride, 128, config_.rmsEps};
        if (rows == 1) {
          graph.add("nemo_gdp_decode_fused",
                    {qkvg_, ba_, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm, st.convState, st.ssmState, gdpGated_},
                    gp, {config_.ssmHeads, 1, 1}, {32, 8, 1});
        } else {
          graph.add("nemo_gdp_conv_silu", {qkvg_, l.ssmConv1d, st.convState, convOut_}, gp,
                    {(convChannels + 255) / 256, 1, 1}, {256, 1, 1});
          graph.add("nemo_gdp_prep_qk_gb", {convOut_, ba_, l.ssmA, l.ssmDtB, gdpBeta_, gdpDecay_}, gp,
                    {config_.ssmHeads, rows, 1}, {32, 4, 1});
          graph.add("nemo_gdp_scan", {convOut_, gdpBeta_, gdpDecay_, st.ssmState, gdpOutF32_}, gp,
                    {config_.ssmHeads, config_.ssmValDim / 16, 1}, {32, 4, 1});
          graph.add("nemo_gdp_gate_norm", {gdpOutF32_, qkvg_, l.ssmNorm, gdpGated_}, gp,
                    {config_.ssmHeads, rows, 1}, {config_.ssmValDim, 1, 1});
        }
        addLinear(graph, gdpGated_, l.wo, subUpdate_, rows);
      } else {
        // DSA sparse MQA mixer.
        const DsaState &st = dsaStates_[l.dsaIndex];
        if (aneLayer) {
          aneMixer_->start(graph, il, normOut_, rows);
          // Concurrently on GPU while ANE computes dsaQkv [4608, 3072]:
          // run indexerK + the ENTIRE Shortcut MoE on DSA+MoE layers!
          addLinear(graph, normOut_, l.indexerK, dsaIkRaw_, rows);
          if (l.hasMoe) {
            addShortcutMoe(graph, l, rows);
            shortcutMoeRan = true;
          }
          aneMixer_->join(graph, dsaQkv_);
        } else {
          const ops::PreparedInput prep = addLinear(graph, normOut_, l.dsaQkv, dsaQkv_, rows);
          addLinear(graph, normOut_, l.indexerK, dsaIkRaw_, rows, prep);
        }

        graph.add("nemo_dsa_write_cache",
                  {dsaQkv_, dsaIkRaw_, l.idxKNormW, l.idxKNormB, st.kCache, st.vCache, st.ikCache},
                  NemoDsaWriteParams{rows, position_, dsaQkvStride, config_.headDim, config_.idxDim, config_.lnEps},
                  {rows, 1, 1}, {128, 1, 1});

        if (kvLen > config_.idxTopK) {
          graph.add("nemo_layernorm_bf16", {normOut_, l.idxQNormW, l.idxQNormB, dsaIqIn_},
                    NemoNormParams{rows, H, config_.lnEps}, {rows, 1, 1}, {256, 1, 1});
          addLinear(graph, dsaIqIn_, l.indexerQB, dsaIq_, rows);

          const ops::FloatTile iwTile = lin.ggufFloatTile(rows, 8, ops::QuantizedSegment::kFloat32);
          ops::addGgufFloat(graph, normOut_, l.indexerProj, dsaIw_, rows, 8, 0, ops::FloatOutput::Float32, iwTile);

          const float weightScale = 1.0f / std::sqrt(float(config_.idxDim * config_.idxHeads));
          const NemoDsaIndexerParams idxP{rows, position_, kvLen, config_.idxTopK, config_.idxHeads,
                                          config_.idxDim, options_.maxSeqLen, 8, weightScale};
          graph.add("nemo_dsa_indexer_scores", {dsaIq_, st.ikCache, dsaIw_, dsaScores_}, idxP,
                    {(kvLen + 31) / 32, rows, 1}, {32, 4, 1});
          graph.add("nemo_dsa_indexer_topk", {dsaScores_, dsaTopk_}, idxP, {rows, 1, 1}, {256, 1, 1});
        }

        const float attnScale = 1.0f / std::sqrt(float(config_.headDim));
        if (rows < kDsaDecodeRowCutoff) {
          const uint32_t effKeys = std::min(kvLen, config_.idxTopK);
          const uint32_t splits = std::clamp((effKeys + 15u) / 16u, 1u, kMaxDecodeSplits);
          const NemoDsaMqaParams mqaP{rows, position_, kvLen, config_.idxTopK, config_.attnHeads,
                                      config_.headDim, dsaQkvStride, splits, attnScale};
          graph.add("nemo_dsa_mqa_decode_split",
                    {dsaQkv_, st.kCache, st.vCache, dsaTopk_, dsaPartialM_, dsaPartialL_, dsaPartialO_},
                    mqaP, {splits, 1, rows}, {32, 16, 1});
          graph.add("nemo_dsa_mqa_decode_reduce",
                    {dsaPartialM_, dsaPartialL_, dsaPartialO_, dsaAttnOut_},
                    mqaP, {config_.attnHeads, rows, 1}, {256, 1, 1});
        } else {
          const NemoDsaMqaParams mqaP{rows, position_, kvLen, config_.idxTopK, config_.attnHeads,
                                      config_.headDim, dsaQkvStride, 1, attnScale};
          graph.add("nemo_dsa_mqa_prefill",
                    {dsaQkv_, st.kCache, st.vCache, dsaTopk_, dsaAttnOut_},
                    mqaP, {1, 1, rows}, {32, 4, 1});
        }
        addLinear(graph, dsaAttnOut_, l.dsaWo, subUpdate_, rows);
      }

      if (!l.hasDenseFfn && !l.hasMoe) {
        // No FFN in this block: fuse mixer write directly with next block's pre-mixer read (+ shortcut).
        if (il + 1 < config_.blocks) {
          const LayerWeights &nxt = layers_[il + 1];
          graph.add("nemo_wide_residual_write_read_rms",
                    {streams_, subUpdate_, subUpdate_, l.hcAttnMix, l.hcAttnWrite,
                     nxt.hcAttnRead, nxt.attnNorm, normOut_,
                     nxt.hasMoe ? nxt.hcMoeRead : nxt.hcAttnRead,
                     nxt.hasMoe ? nxt.ffnPreExpNorm : nxt.attnNorm,
                     shortcutOut_},
                    NemoWideReadParams{rows, H, config_.rmsEps, nxt.hasMoe ? 1u : 0u, 0u},
                    {rows, 1, 1}, {256, 1, 1});
        } else {
          graph.add("nemo_wide_residual_write", {streams_, subUpdate_, l.hcAttnMix, l.hcAttnWrite},
                    NemoWideWriteParams{rows, H}, {rows, 1, 1}, {256, 1, 1});
        }
        continue;
      }

      // Fuse mixer write + FFN pre-norm read.
      graph.add("nemo_wide_residual_write_read_rms",
                {streams_, subUpdate_, subUpdate_, l.hcAttnMix, l.hcAttnWrite,
                 l.hcFfnRead, l.ffnNorm, normOut_, l.hcFfnRead, l.ffnNorm, normOut_},
                NemoWideReadParams{rows, H, config_.rmsEps, 0u, 0u},
                {rows, 1, 1}, {256, 1, 1});

      bool routedFused = false;
      const bool aneFfnLayer =
          useAneFfn && aneFfn_->offloadsLayer(il) &&
          linearPrefill_.plan(aneFfn_->gpuDown(il), rows, ops::LinearEpilogue::Residual).configuration().splits == 1;

      if (l.hasDenseFfn) {
        if (aneFfnLayer) {
          aneFfn_->start(graph, il, normOut_, rows);
          const uint32_t gpuCols = aneFfn_->gpuChannels(il);
          addLinear(graph, normOut_, aneFfn_->gpuUp(il), denseInter_, rows);
          const uint64_t count = uint64_t{rows} * gpuCols;
          graph.add("nemo_clamped_relu2_bf16", {denseInter_},
                    NemoClampedRelu2Params{count, config_.reluClamp, 1.0f / config_.reluClamp},
                    {(count + 1023) / 1024, 1, 1}, {256, 1, 1});
          linearPrefill_.addResidualProjection(graph, denseInter_, aneFfn_->gpuDown(il), zeroHidden_, subUpdate_,
                                               rows, linearScratch_);
          aneFfn_->join(graph, subUpdate_);
        } else {
          addLinear(graph, normOut_, l.ffnUp, denseInter_, rows);
          const uint64_t count = uint64_t{rows} * config_.denseFfn;
          graph.add("nemo_clamped_relu2_bf16", {denseInter_},
                    NemoClampedRelu2Params{count, config_.reluClamp, 1.0f / config_.reluClamp},
                    {(count + 1023) / 1024, 1, 1}, {256, 1, 1});
          addLinear(graph, denseInter_, l.ffnDown, subUpdate_, rows);
        }
      } else {
        if (!shortcutMoeRan) {
          addShortcutMoe(graph, l, rows);
        }
        // Shared expert on post-mixer normOut_.
        if (aneFfnLayer) {
          aneFfn_->start(graph, il, normOut_, rows);
          const uint32_t gpuCols = aneFfn_->gpuChannels(il);
          addLinear(graph, normOut_, aneFfn_->gpuUp(il), denseInter_, rows);
          const uint64_t shCount = uint64_t{rows} * gpuCols;
          graph.add("nemo_clamped_relu2_bf16", {denseInter_},
                    NemoClampedRelu2Params{shCount, config_.reluClamp, 1.0f / config_.reluClamp},
                    {(shCount + 1023) / 1024, 1, 1}, {256, 1, 1});
          // Fuse routedOut_ residual directly into the GPU leading-inputs down projection;
          // ANE join then adds the remaining channel partial into subUpdate_.
          linearPrefill_.addResidualProjection(graph, denseInter_, aneFfn_->gpuDown(il), routedOut_, subUpdate_,
                                               rows, linearScratch_);
          aneFfn_->join(graph, subUpdate_);
          routedFused = true;
        } else {
          addLinear(graph, normOut_, l.sharedUp, denseInter_, rows);
          const uint64_t shCount = uint64_t{rows} * config_.moeExpertFfn;
          graph.add("nemo_clamped_relu2_bf16", {denseInter_},
                    NemoClampedRelu2Params{shCount, config_.reluClamp, 1.0f / config_.reluClamp},
                    {(shCount + 1023) / 1024, 1, 1}, {256, 1, 1});
          addLinear(graph, denseInter_, l.sharedDown, subUpdate_, rows);
        }
      }

      // Fuse FFN write (+ optional MoE routedOut_ add if not already fused into sharedDown) with next read.
      const uint32_t hasAdd = (l.hasMoe && !routedFused) ? 1u : 0u;
      if (il + 1 < config_.blocks) {
        const LayerWeights &nxt = layers_[il + 1];
        graph.add("nemo_wide_residual_write_read_rms",
                  {streams_, subUpdate_, hasAdd ? routedOut_ : subUpdate_, l.hcFfnMix, l.hcFfnWrite,
                   nxt.hcAttnRead, nxt.attnNorm, normOut_,
                   nxt.hasMoe ? nxt.hcMoeRead : nxt.hcAttnRead,
                   nxt.hasMoe ? nxt.ffnPreExpNorm : nxt.attnNorm,
                   shortcutOut_},
                  NemoWideReadParams{rows, H, config_.rmsEps, nxt.hasMoe ? 1u : 0u, hasAdd},
                  {rows, 1, 1}, {256, 1, 1});
      } else if (computeLogits) {
        // Final layer (il == 39): only row (rows - 1) needs the head readout!
        const uint64_t lastOff = uint64_t{rows - 1} * 3 * H * sizeof(float);
        const uint64_t lastUpdOff = uint64_t{rows - 1} * H * sizeof(uint16_t);
        const metal::MetalBuffer lastStream = backend_.view(streams_, lastOff, uint64_t{3} * H * sizeof(float));
        const metal::MetalBuffer lastUpd = backend_.view(subUpdate_, lastUpdOff, uint64_t{H} * sizeof(uint16_t));
        const metal::MetalBuffer lastAdd =
            hasAdd ? backend_.view(routedOut_, lastUpdOff, uint64_t{H} * sizeof(uint16_t)) : lastUpd;
        graph.add("nemo_wide_residual_write_read_rms",
                  {lastStream, lastUpd, lastAdd, l.hcFfnMix, l.hcFfnWrite,
                   hcHeadRead_, outputNorm_, lastNormOut_, hcHeadRead_, outputNorm_, lastNormOut_},
                  NemoWideReadParams{1, H, config_.rmsEps, 0u, hasAdd},
                  {1, 1, 1}, {256, 1, 1});
      }
    }

    // 3. LM head + GPU argmax (only on the final token of this call).
    if (computeLogits) {
      addLinear(graph, lastNormOut_, lmHead_, logitsF32_, 1);
      graph.add("nemo_argmax_f32", {logitsF32_, argmaxBuf_}, config_.vocab, {kArgmaxGroups, 1, 1}, {256, 1, 1});
    }
  } catch (const std::exception &e) {
    if (useAneMixer) aneMixer_->cancelPending(e.what());
    if (useAneFfn) aneFfn_->cancelPending(e.what());
    throw;
  } catch (...) {
    if (useAneMixer) aneMixer_->cancelPending("exception while encoding NemoChonk command");
    if (useAneFfn) aneFfn_->cancelPending("exception while encoding NemoChonk command");
    throw;
  }

  if (useAneMixer && aneMixer_->hasJobs()) aneMixer_->enqueuePending();
  if (useAneFfn && aneFfn_->hasJobs()) aneFfn_->enqueuePending();
  const metal::CommandTiming t = backend_.submitCommandAsync(graph.command()).wait();
  const bool okMixer = !useAneMixer || aneMixer_->finish(t);
  const bool okFfn = !useAneFfn || aneFfn_->finish(t);
  if (!okMixer) {
    throw std::runtime_error("NemoChonk ANE mixer failed: " + aneMixer_->reason());
  }
  if (!okFfn) {
    throw std::runtime_error("NemoChonk ANE FFN failed: " + aneFfn_->reason());
  }
  position_ += rows;
  return {t.gpuSeconds, t.wallSeconds};
}

NemoChonkStepStats NemoChonkModel::prefill(std::span<const uint32_t> tokens) {
  if (tokens.empty()) throw std::invalid_argument("empty prefill token span");
  NemoChonkStepStats total{};
  size_t off = 0;
  while (off < tokens.size()) {
    const size_t n = std::min<size_t>(options_.maxChunkRows, tokens.size() - off);
    const bool last = (off + n == tokens.size());
    const NemoChonkStepStats st = runChunk(tokens.subspan(off, n), last);
    total.gpuSeconds += st.gpuSeconds;
    total.wallSeconds += st.wallSeconds;
    off += n;
  }
  return total;
}

NemoChonkStepStats NemoChonkModel::decode(uint32_t token) {
  return runChunk({&token, 1}, true);
}

std::span<const float> NemoChonkModel::logits() const noexcept {
  return {static_cast<const float *>(logitsF32_.contents()), config_.vocab};
}

uint32_t NemoChonkModel::argmaxToken() const noexcept {
  const auto *parts = static_cast<const NemoArgmaxPartial *>(argmaxBuf_.contents());
  float bestV = -std::numeric_limits<float>::infinity();
  uint32_t bestI = 0;
  for (uint32_t g = 0; g < kArgmaxGroups; ++g) {
    if (parts[g].val > bestV || (parts[g].val == bestV && parts[g].idx < bestI)) {
      bestV = parts[g].val;
      bestI = parts[g].idx;
    }
  }
  return bestI;
}

} // namespace splash::model
