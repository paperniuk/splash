#include "ops/CpuRelativeAttention.hpp"

#include "metal/abi/RelativeAttention.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

namespace splash::ops {
namespace {

constexpr uint32_t kHeads = CpuRelativeAttention::kKvHeads;
constexpr uint32_t kGroup = SPLASH_RELATIVE_ATTENTION_GROUP;
constexpr uint32_t kD = CpuRelativeAttention::kHeadDimension;
constexpr uint32_t kWidth = CpuRelativeAttention::kQueryHeads * kD;
constexpr uint32_t kStates = SPLASH_RELATIVE_ATTENTION_STATES;
constexpr uint32_t kExtent = SPLASH_RELATIVE_ATTENTION_EXTENT;
constexpr uint32_t kPage = kv::kPageTokens;
constexpr uint32_t kTile = 32;
constexpr uint32_t kBlockPages = 4;
constexpr uint32_t kBlock = kBlockPages * kPage;
constexpr uint32_t kTaskTiles = (CpuRelativeAttention::kTaskRows * kGroup + kTile - 1) / kTile;
constexpr uint32_t kBiasLead = kTile / kGroup + 2;
constexpr uint32_t kBiasRows = kExtent + kBiasLead + 2;
constexpr uint64_t kProjectionStride = RelativeAttention::kProjectionStride;
constexpr uint32_t kGateOffset = SPLASH_RELATIVE_ATTENTION_GATE_OFFSET;
constexpr uint32_t kStateOffset = SPLASH_RELATIVE_ATTENTION_STATE_OFFSET;
constexpr uint32_t kSinkOffset = SPLASH_RELATIVE_ATTENTION_SINK_OFFSET;

// Matches the GPU tile's 1/sqrt(128) score scaling and shifts bf16 probabilities
// into fp16's normal range (avoiding underflow for small probabilities * valueScale).
constexpr float kScoreScale = 0.08838834764831845f;
constexpr float kProbabilityScale = 64.0f;

// Initial Auto share (conservative enough not to stall a 32-core GPU on chunk 1).
constexpr double kInitialAutoShare = 0.15;
constexpr double kMinimumAutoShare = 0.04;
constexpr double kMaximumAutoShare = 0.50;
constexpr double kResumeMarginSeconds = 5e-4;
constexpr double kAutoTargetHeadroom = 0.92;

// ---- AMX (Apple M1/M2 matrix coprocessor) -----------------------------------

template <uint32_t Op> inline void amx(uint64_t value) noexcept {
  asm volatile(".word (0x00201000 | (%0 << 5) | 0%1 - ((0%1 >> 4) * 6))"
               :
               : "i"(Op), "r"(value)
               : "memory");
}
inline void amxSet() noexcept { asm volatile("nop\nnop\nnop\n.word 0x00201220" ::: "memory"); }
inline void amxClear() noexcept { asm volatile("nop\nnop\nnop\n.word 0x00201221" ::: "memory"); }
inline void loadX(const void *p) noexcept { amx<0>(reinterpret_cast<uint64_t>(p)); }
inline void loadY(const void *p) noexcept { amx<1>(reinterpret_cast<uint64_t>(p)); }
inline void storeZPair(void *p, uint32_t row) noexcept {
  amx<5>(reinterpret_cast<uint64_t>(p) | (uint64_t{row * 2} << 56) | (1ull << 62));
}
constexpr uint64_t kFmaFirst = (1ull << 62) | (1ull << 27);
constexpr uint64_t kFmaNext = 1ull << 62;
inline void fma16(uint64_t mode) noexcept { amx<15>(mode); }

// ---- NEON helpers -----------------------------------------------------------

inline float32x4_t expNonPositive(float32x4_t x) noexcept {
  const uint32x4_t underflow = vcltq_f32(x, vdupq_n_f32(-87.0f));
  x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504f));
  float32x4_t r = vfmsq_n_f32(x, n, 0.693359375f);
  r = vfmsq_n_f32(r, n, -2.12194440e-4f);
  float32x4_t y = vdupq_n_f32(1.0f / 720);
  y = vfmaq_f32(vdupq_n_f32(1.0f / 120), y, r);
  y = vfmaq_f32(vdupq_n_f32(1.0f / 24), y, r);
  y = vfmaq_f32(vdupq_n_f32(1.0f / 6), y, r);
  y = vfmaq_f32(vdupq_n_f32(0.5f), y, r);
  y = vfmaq_f32(vdupq_n_f32(1.0f), y, r);
  y = vfmaq_f32(vdupq_n_f32(1.0f), y, r);
  const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  y = vmulq_f32(y, vreinterpretq_f32_s32(e));
  return vbslq_f32(underflow, vdupq_n_f32(0.0f), y);
}

inline float32x4_t roundBf16(float32x4_t x) noexcept {
  uint32x4_t u = vreinterpretq_u32_f32(x);
  const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
  u = vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7fff), lsb));
  return vreinterpretq_f32_u32(vandq_u32(u, vdupq_n_u32(0xffff0000u)));
}

inline uint16_t toBf16(float x) noexcept {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if (x != x) return 0x7fc0;
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float fromBf16(uint16_t x) noexcept {
  const uint32_t u = uint32_t{x} << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float bf16Round(float x) noexcept { return fromBf16(toBf16(x)); }

inline float clipFactor(float squares, float clip) noexcept {
  return std::min(clip / (std::sqrt(squares) + SPLASH_RELATIVE_ATTENTION_CLIP_EPSILON), 1.0f);
}

inline float logScaleOf(uint32_t position) noexcept {
  return 1.0f + SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA *
                    std::log(std::max(float(position + 1) / SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR, 1.0f));
}

inline void transpose8(const int8x8_t *in, int8x8_t *out) noexcept {
  const int8x8x2_t a = vzip_s8(in[0], in[1]), b = vzip_s8(in[2], in[3]);
  const int8x8x2_t c = vzip_s8(in[4], in[5]), d = vzip_s8(in[6], in[7]);
  const int16x4x2_t e0 = vzip_s16(vreinterpret_s16_s8(a.val[0]), vreinterpret_s16_s8(b.val[0]));
  const int16x4x2_t e1 = vzip_s16(vreinterpret_s16_s8(a.val[1]), vreinterpret_s16_s8(b.val[1]));
  const int16x4x2_t e2 = vzip_s16(vreinterpret_s16_s8(c.val[0]), vreinterpret_s16_s8(d.val[0]));
  const int16x4x2_t e3 = vzip_s16(vreinterpret_s16_s8(c.val[1]), vreinterpret_s16_s8(d.val[1]));
  const int32x2x2_t f0 = vzip_s32(vreinterpret_s32_s16(e0.val[0]), vreinterpret_s32_s16(e2.val[0]));
  const int32x2x2_t f1 = vzip_s32(vreinterpret_s32_s16(e0.val[1]), vreinterpret_s32_s16(e2.val[1]));
  const int32x2x2_t f2 = vzip_s32(vreinterpret_s32_s16(e1.val[0]), vreinterpret_s32_s16(e3.val[0]));
  const int32x2x2_t f3 = vzip_s32(vreinterpret_s32_s16(e1.val[1]), vreinterpret_s32_s16(e3.val[1]));
  out[0] = vreinterpret_s8_s32(f0.val[0]);
  out[1] = vreinterpret_s8_s32(f0.val[1]);
  out[2] = vreinterpret_s8_s32(f1.val[0]);
  out[3] = vreinterpret_s8_s32(f1.val[1]);
  out[4] = vreinterpret_s8_s32(f2.val[0]);
  out[5] = vreinterpret_s8_s32(f2.val[1]);
  out[6] = vreinterpret_s8_s32(f3.val[0]);
  out[7] = vreinterpret_s8_s32(f3.val[1]);
}

inline float16x8_t widen(int8x8_t codes) noexcept { return vcvtq_f16_s16(vmovl_s8(codes)); }

void packKeys(const int8_t *keys, __fp16 *panel) noexcept {
  for (uint32_t tb = 0; tb < kPage / 8; ++tb)
    for (uint32_t db = 0; db < kD / 8; ++db) {
      int8x8_t rows[8], columns[8];
      for (uint32_t i = 0; i < 8; ++i) rows[i] = vld1_s8(keys + (tb * 8 + i) * kD + db * 8);
      transpose8(rows, columns);
      for (uint32_t m = 0; m < 8; ++m)
        vst1q_f16(reinterpret_cast<float16_t *>(panel + (db * 8 + m) * kPage + tb * 8), widen(columns[m]));
    }
}

void packValues(const int8_t *values, __fp16 *panel) noexcept {
  for (uint32_t tb = 0; tb < kPage / 8; ++tb)
    for (uint32_t db = 0; db < kD / 8; ++db) {
      int8x8_t rows[8], columns[8];
      for (uint32_t i = 0; i < 8; ++i) rows[i] = vld1_s8(values + (db * 8 + i) * kPage + tb * 8);
      transpose8(rows, columns);
      for (uint32_t m = 0; m < 8; ++m)
        vst1q_f16(reinterpret_cast<float16_t *>(panel + (tb * 8 + m) * kD + db * 8), widen(columns[m]));
    }
}

// ---- Pages & aligned buffers ------------------------------------------------

struct PageRef final {
  const int8_t *keys = nullptr;
  const float *keyScales = nullptr;
  const int8_t *values = nullptr;
  const float *valueScales = nullptr;
};

void resolvePages(const CpuRelativeAttention::Rows &in, uint32_t pages, std::vector<PageRef> &result) {
  std::vector<const kv::HostExtent *> extents;
  extents.reserve(in.extents.size());
  for (const kv::HostExtent &extent : in.extents) extents.push_back(&extent);
  std::sort(extents.begin(), extents.end(),
            [](const kv::HostExtent *a, const kv::HostExtent *b) { return a->gpuAddress < b->gpuAddress; });
  result.resize(pages);
  const uint64_t pagesInExtent = in.layer.extent_pages;
  if (!pagesInExtent) throw std::invalid_argument("CPU attention KV layer has zero extent pages");
  const uint64_t regionBytes = pagesInExtent * 2 * (in.dataBytes + in.scaleBytes);
  for (uint32_t page = 0; page < pages; ++page) {
    const SplashKvPage entry = in.pageTable[page];
    if (!entry) throw std::invalid_argument("a CPU attention page is absent");
    const kv::HostExtent *extent = nullptr;
    uint64_t baseOffset = 0, index = 0;
    if (pagesInExtent == 1) {
      auto at = std::upper_bound(extents.begin(), extents.end(), entry,
                                 [](uint64_t a, const kv::HostExtent *e) { return a < e->gpuAddress; });
      if (at == extents.begin()) throw std::invalid_argument("a CPU attention page is in no host extent");
      extent = *(--at);
      baseOffset = entry - extent->gpuAddress;
    } else {
      const uint64_t address = entry & ~uint64_t{SPLASH_KV_PAGE_INDEX_MASK};
      index = entry & SPLASH_KV_PAGE_INDEX_MASK;
      if (index >= pagesInExtent) throw std::invalid_argument("a CPU attention page index exceeds its extent");
      const auto at = std::lower_bound(extents.begin(), extents.end(), address,
                                       [](const kv::HostExtent *e, uint64_t a) { return e->gpuAddress < a; });
      if (at == extents.end() || (*at)->gpuAddress != address)
        throw std::invalid_argument("a CPU attention page is in no host extent");
      extent = *at;
    }
    const uint64_t layerOffset = baseOffset + in.layer.offset;
    if (!extent->contents || layerOffset > extent->sizeBytes || regionBytes > extent->sizeBytes - layerOffset)
      throw std::invalid_argument("a CPU attention page lies outside its host extent");
    const std::byte *region = extent->contents + layerOffset;
    result[page] = {reinterpret_cast<const int8_t *>(region + index * in.dataBytes),
                    reinterpret_cast<const float *>(region + pagesInExtent * in.dataBytes + index * in.scaleBytes),
                    reinterpret_cast<const int8_t *>(region + pagesInExtent * (in.dataBytes + in.scaleBytes) +
                                                     index * in.dataBytes),
                    reinterpret_cast<const float *>(region + pagesInExtent * (2 * in.dataBytes + in.scaleBytes) +
                                                    index * in.scaleBytes)};
  }
}

struct Aligned final {
  void operator()(void *p) const noexcept { std::free(p); }
};
template <class T> using Buffer = std::unique_ptr<T[], Aligned>;

template <class T> Buffer<T> allocate(size_t count) {
  const size_t bytes = (count * sizeof(T) + 127) / 128 * 128;
  void *memory = std::aligned_alloc(128, bytes);
  if (!memory) throw std::bad_alloc();
  return Buffer<T>(static_cast<T *>(memory));
}

struct Tile final {
  Buffer<__fp16> queries = allocate<__fp16>(kD * kTile);
  Buffer<float> accumulator = allocate<float>(kTile * kD);
  Buffer<float> bias = allocate<float>(size_t{kBiasRows} * kTile);
  alignas(16) float states[kTile * kStates]{};
  alignas(16) float maximum[kTile]{}, sum[kTile]{};
  alignas(16) uint32_t position[kTile]{};
  uint32_t valid = 0;
  uint32_t first = 0;
  bool biasReady = false;
};

struct Worker final {
  Buffer<__fp16> keyPanel = allocate<__fp16>(size_t{kBlockPages} * kD * kPage);
  Buffer<__fp16> valuePanel = allocate<__fp16>(size_t{kBlock} * kD);
  Buffer<float> scores = allocate<float>(size_t{kBlock} * kTile);
  Buffer<__fp16> probabilities = allocate<__fp16>(size_t{kBlock} * kTile);
  Buffer<float> product = allocate<float>(kTile * kTile);
  Buffer<float> rowBias = allocate<float>(kExtent);
  alignas(16) float keyScale[kBlock]{}, valueScale[kBlock]{};
  std::vector<Tile> tiles = std::vector<Tile>(kTaskTiles);
};

// ---- Kernel compute (all noexcept inside dispatch_apply_f) ------------------

struct Context final {
  const CpuRelativeAttention::Rows &in;
  const std::vector<PageRef> &pages;
  const std::vector<float> &biasByState;
  std::vector<Worker> &workers;
  std::atomic<uint32_t> next{0};
  uint32_t rowBlocks = 0;
  uint32_t tasks = 0;
};

void buildBias(Worker &w, Tile &tile, const Context &ctx, uint32_t fused0) noexcept {
  const CpuRelativeAttention::Rows &in = ctx.in;
  std::memset(tile.bias.get(), 0, size_t{kBiasRows} * kTile * sizeof(float));
  for (uint32_t i = 0; i < tile.valid; ++i) {
    const uint32_t f = fused0 + i, row = f / kGroup;
    const float *states = tile.states + size_t{i} * kStates;
    for (uint32_t e = 0; e < kExtent; e += 4) {
      float32x4_t sum = vdupq_n_f32(0.0f);
      for (uint32_t k = 0; k < kStates; ++k)
        sum = vfmaq_n_f32(sum, vld1q_f32(ctx.biasByState.data() + size_t{k} * kExtent + e), states[k]);
      vst1q_f32(w.rowBias.get() + e, sum);
    }
    const uint32_t lead = in.committed + row - tile.position[0];
    for (uint32_t e = 0; e < kExtent; ++e) tile.bias[size_t{e + kBiasLead - lead} * kTile + i] = w.rowBias[e];
  }
  tile.biasReady = true;
}

void scoreTile(const __fp16 *queries, const __fp16 *keys, uint32_t tiles, float *scores) noexcept {
  for (uint32_t n = 0; n < tiles; ++n) {
    const __fp16 *panel = keys + size_t{n} * kD * kPage;
    uint64_t mode = kFmaFirst;
    for (uint32_t d = 0; d < kD; ++d) {
      loadX(queries + d * kTile);
      loadY(panel + d * kPage);
      fma16(mode);
      mode = kFmaNext;
    }
    float *to = scores + size_t{n} * kPage * kTile;
    for (uint32_t t = 0; t < kPage; ++t) storeZPair(to + t * kTile, t);
  }
}

template <bool Biased, bool Masked>
void scaleScores(Worker &w, const Tile &tile, uint32_t first, uint32_t keys, float32x4_t *maximum) noexcept {
  const float32x4_t none = vdupq_n_f32(-INFINITY);
  for (uint32_t q = 0; q < kTile / 4; ++q) maximum[q] = none;
  for (uint32_t t = 0; t < keys; ++t) {
    float *row = w.scores.get() + size_t{t} * kTile;
    const uint32_t key = first + t;
    const float *bias = nullptr;
    if constexpr (Biased) {
      const int64_t shifted = int64_t{tile.position[0]} - key + kBiasLead;
      if (shifted >= 0 && shifted < kBiasRows) bias = tile.bias.get() + size_t{static_cast<uint32_t>(shifted)} * kTile;
    }
    for (uint32_t q = 0; q < kTile / 4; ++q) {
      float32x4_t s = vmulq_n_f32(vmulq_n_f32(vld1q_f32(row + 4 * q), w.keyScale[t]), kScoreScale);
      if constexpr (Biased)
        if (bias) s = vaddq_f32(s, vld1q_f32(bias + 4 * q));
      if constexpr (Masked) s = vbslq_f32(vcleq_u32(vdupq_n_u32(key), vld1q_u32(tile.position + 4 * q)), s, none);
      vst1q_f32(row + 4 * q, s);
      maximum[q] = vmaxq_f32(maximum[q], s);
    }
  }
}

void softmaxAndValues(Worker &w, Tile &tile, uint32_t keys, const float32x4_t *blockMaximum) noexcept {
  const float32x4_t none = vdupq_n_f32(-INFINITY), zero = vdupq_n_f32(0.0f);
  float32x4_t next[kTile / 4], safe[kTile / 4], sums[kTile / 4];
  alignas(16) float factor[kTile];
  for (uint32_t q = 0; q < kTile / 4; ++q) {
    const float32x4_t previous = vld1q_f32(tile.maximum + 4 * q);
    next[q] = vmaxq_f32(previous, blockMaximum[q]);
    const uint32x4_t unchanged = vorrq_u32(vceqq_f32(next[q], none), vceqq_f32(next[q], previous));
    const float32x4_t scale = expNonPositive(vsubq_f32(previous, next[q]));
    vst1q_f32(factor + 4 * q, vbslq_f32(unchanged, vdupq_n_f32(1.0f), scale));
    safe[q] = vbslq_f32(vceqq_f32(next[q], none), zero, next[q]);
    vst1q_f32(tile.maximum + 4 * q, next[q]);
    sums[q] = zero;
  }
  for (uint32_t t = 0; t < keys; ++t) {
    const float *row = w.scores.get() + size_t{t} * kTile;
    const float32x4_t valueScale = vdupq_n_f32(w.valueScale[t]);
    for (uint32_t q = 0; q < kTile / 4; q += 2) {
      float16x4_t half[2];
      for (uint32_t k = 0; k < 2; ++k) {
        const float32x4_t s = vld1q_f32(row + 4 * (q + k));
        const float32x4_t p = expNonPositive(vsubq_f32(s, safe[q + k]));
        sums[q + k] = vaddq_f32(sums[q + k], p);
        const float32x4_t scaled = vmulq_n_f32(roundBf16(vmulq_f32(p, valueScale)), kProbabilityScale);
        const uint32x4_t seen = vcgtq_f32(s, none);
        half[k] = vcvt_f16_f32(vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(scaled), seen)));
      }
      vst1q_f16(reinterpret_cast<float16_t *>(w.probabilities.get() + size_t{t} * kTile + 4 * q),
                vcombine_f16(half[0], half[1]));
    }
  }
  for (uint32_t q = 0; q < kTile / 4; ++q)
    vst1q_f32(tile.sum + 4 * q,
              vaddq_f32(vmulq_f32(vld1q_f32(tile.sum + 4 * q), vld1q_f32(factor + 4 * q)), sums[q]));
  for (uint32_t slice = 0; slice < kD / kTile; ++slice) {
    uint64_t mode = kFmaFirst;
    for (uint32_t t = 0; t < keys; ++t) {
      loadX(w.valuePanel.get() + size_t{t} * kD + slice * kTile);
      loadY(w.probabilities.get() + size_t{t} * kTile);
      fma16(mode);
      mode = kFmaNext;
    }
    for (uint32_t i = 0; i < kTile; ++i) storeZPair(w.product.get() + size_t{i} * kTile, i);
    for (uint32_t i = 0; i < tile.valid; ++i) {
      float *acc = tile.accumulator.get() + size_t{i} * kD + slice * kTile;
      const float *add = w.product.get() + size_t{i} * kTile;
      const float32x4_t f = vdupq_n_f32(factor[i]);
      for (uint32_t j = 0; j < kTile; j += 4)
        vst1q_f32(acc + j, vfmaq_f32(vld1q_f32(add + j), vld1q_f32(acc + j), f));
    }
  }
}

void finishRows(const Tile &tile, const Context &ctx, uint32_t head, uint32_t fused0, uint16_t *hidden) noexcept {
  const CpuRelativeAttention::Rows &in = ctx.in;
  for (uint32_t i = 0; i < tile.valid; ++i) {
    const uint32_t f = fused0 + i, row = f / kGroup, queryHead = head * kGroup + f % kGroup;
    const uint16_t *proj = in.projection + uint64_t{row} * kProjectionStride;
    const float sink = fromBf16(proj[kSinkOffset + queryHead]);
    const float maximum = std::max(tile.maximum[i], sink);
    const float weight = tile.maximum[i] == -INFINITY ? 0.0f : std::exp(tile.maximum[i] - maximum);
    const float weighted = weight * tile.sum[i];
    const float denominator = weighted + std::exp(sink - maximum);
    const float *accumulator = tile.accumulator.get() + size_t{i} * kD;
    const uint16_t *gates = proj + kGateOffset + queryHead * kD;
    uint16_t *out = hidden + uint64_t{row} * kWidth + queryHead * kD;
    for (uint32_t d = 0; d < kD; ++d) {
      const uint32_t slice = d / kTile, lane = d % kTile;
      const float value = accumulator[slice * kTile + (lane % 2 ? kTile / 2 : 0) + lane / 2];
      const float numerator = weight * value / kProbabilityScale;
      const float quotient = bf16Round(denominator > 0.0f ? numerator / denominator : 0.0f);
      const float gate = 1.0f / (1.0f + std::exp2(-1.44269504089f * fromBf16(gates[d])));
      out[d] = toBf16(quotient * gate);
    }
  }
}

void stageTile(Tile &tile, const CpuRelativeAttention::Rows &in, uint32_t head) noexcept {
  for (uint32_t i = 0; i < kTile; ++i) {
    const bool valid = i < tile.valid;
    const uint32_t f = tile.first + std::min(i, tile.valid - 1), row = f / kGroup;
    tile.position[i] = in.committed + row;
    tile.maximum[i] = -INFINITY;
    tile.sum[i] = 0.0f;
    // Lane i of a query panel: pair stores put rows 0..15 at even lanes, 16..31 at odd.
    const uint32_t lane = i < 16 ? 2 * i : 2 * (i - 16) + 1;
    if (!valid) {
      for (uint32_t d = 0; d < kD; ++d) tile.queries[d * kTile + lane] = static_cast<__fp16>(0.0f);
      continue;
    }
    const uint32_t queryHead = head * kGroup + f % kGroup;
    const uint16_t *proj = in.projection + uint64_t{row} * kProjectionStride;
    const float *qScale = in.queryScale + uint64_t{queryHead} * kD;
    const float *rScale = in.relativeScale + uint64_t{queryHead} * kStates;
    const float logScale = logScaleOf(in.committed + row);

    float q[kD], qSq = 0.0f;
    for (uint32_t d = 0; d < kD; ++d) {
      q[d] = fromBf16(proj[queryHead * kD + d]) * qScale[d];
      qSq += q[d] * q[d];
    }
    const float qClip = clipFactor(qSq, SPLASH_RELATIVE_ATTENTION_QK_CLIP);
    for (uint32_t d = 0; d < kD; ++d)
      tile.queries[d * kTile + lane] = static_cast<__fp16>(bf16Round(bf16Round(q[d] * qClip) * logScale));

    float st[kStates], sSq = 0.0f;
    for (uint32_t k = 0; k < kStates; ++k) {
      st[k] = fromBf16(proj[kStateOffset + queryHead * kStates + k]) * rScale[k];
      sSq += st[k] * st[k];
    }
    const float sClip = clipFactor(sSq, SPLASH_RELATIVE_ATTENTION_STATE_CLIP);
    float *dst = tile.states + size_t{i} * kStates;
    for (uint32_t k = 0; k < kStates; ++k) dst[k] = bf16Round(bf16Round(st[k] * sClip) * logScale);
  }
}

void runTask(Worker &w, const Context &ctx, uint32_t head, uint32_t rowBlock) noexcept {
  const CpuRelativeAttention::Rows &in = ctx.in;
  const uint32_t row0 = rowBlock * CpuRelativeAttention::kTaskRows;
  const uint32_t rows = std::min(CpuRelativeAttention::kTaskRows, in.rows - row0);
  const uint32_t fused0 = row0 * kGroup, fusedCount = rows * kGroup;
  const uint32_t tiles = (fusedCount + kTile - 1) / kTile;
  const uint32_t last = in.committed + row0 + rows - 1;
  for (uint32_t index = 0; index < tiles; ++index) {
    Tile &tile = w.tiles[index];
    tile.first = fused0 + index * kTile;
    tile.valid = std::min(kTile, fusedCount - index * kTile);
    tile.biasReady = false;
    std::memset(tile.accumulator.get(), 0, kTile * kD * sizeof(float));
    stageTile(tile, in, head);
  }
  const uint32_t keys = last + 1;
  for (uint32_t first = 0; first < keys; first += kBlock) {
    const uint32_t pages = std::min(kBlockPages, (keys - first + kPage - 1) / kPage), count = pages * kPage;
    for (uint32_t n = 0; n < pages; ++n) {
      const PageRef &page = ctx.pages[first / kPage + n];
      packKeys(page.keys + head * kPage * kD, w.keyPanel.get() + size_t{n} * kD * kPage);
      packValues(page.values + head * kD * kPage, w.valuePanel.get() + size_t{n} * kPage * kD);
      std::memcpy(w.keyScale + n * kPage, page.keyScales + head * kPage, kPage * sizeof(float));
      std::memcpy(w.valueScale + n * kPage, page.valueScales + head * kPage, kPage * sizeof(float));
    }
    for (uint32_t index = 0; index < tiles; ++index) {
      Tile &tile = w.tiles[index];
      const uint32_t lowest = tile.position[0];
      const bool masked = first + count - 1 > lowest;
      const bool biased = uint64_t{first} + count - 1 + kExtent > lowest;
      if (biased && !tile.biasReady) buildBias(w, tile, ctx, tile.first);
      scoreTile(tile.queries.get(), w.keyPanel.get(), pages, w.scores.get());
      float32x4_t maximum[kTile / 4];
      if (biased)
        masked ? scaleScores<true, true>(w, tile, first, count, maximum)
               : scaleScores<true, false>(w, tile, first, count, maximum);
      else
        masked ? scaleScores<false, true>(w, tile, first, count, maximum)
               : scaleScores<false, false>(w, tile, first, count, maximum);
      softmaxAndValues(w, tile, count, maximum);
    }
  }
  for (uint32_t index = 0; index < tiles; ++index) finishRows(w.tiles[index], ctx, head, w.tiles[index].first, in.hidden);
}

void work(void *raw, size_t workerIndex) noexcept {
  Context &ctx = *static_cast<Context *>(raw);
  Worker &worker = ctx.workers[workerIndex];
  amxSet();
  for (uint32_t task = ctx.next.fetch_add(1, std::memory_order_relaxed); task < ctx.tasks;
       task = ctx.next.fetch_add(1, std::memory_order_relaxed)) {
    // Later row blocks attend the most keys: schedule them first.
    runTask(worker, ctx, task % kHeads, ctx.rowBlocks - 1 - task / kHeads);
  }
  amxClear();
}

} // namespace

struct CpuRelativeAttention::Pool final {
  std::vector<Worker> workers;
  std::vector<PageRef> pages;
  std::vector<float> biasByState;

  explicit Pool(uint32_t threads) : workers(threads), biasByState(size_t{kStates} * kExtent) {}
};

CpuRelativeAttention::CpuRelativeAttention(CpuAttentionSetting setting)
    : threads_(std::clamp(setting.threads ? setting.threads : defaultThreads(), 1u, 16u)),
      adaptive_(setting.adaptive),
      share_(setting.adaptive ? kInitialAutoShare : std::clamp(setting.share, 0.0, kMaximumShare)) {
  pool_ = std::make_unique<Pool>(threads_);
}

CpuRelativeAttention::~CpuRelativeAttention() = default;

bool CpuRelativeAttention::available() noexcept {
  uint32_t family = 0, sme = 0;
  size_t size = sizeof(family);
  if (sysctlbyname("hw.cpufamily", &family, &size, nullptr, 0)) return false;
  size = sizeof(sme);
  if (!sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &size, nullptr, 0) && sme) return false;
  constexpr uint32_t kM1 = 0x1b588bb3, kM2 = 0xda33d83d;
  return family == kM1 || family == kM2;
}

uint32_t CpuRelativeAttention::defaultThreads() noexcept {
  uint32_t pCores = 0;
  size_t size = sizeof(pCores);
  if (sysctlbyname("hw.perflevel0.physicalcpu", &pCores, &size, nullptr, 0) || !pCores) {
    size = sizeof(pCores);
    if (sysctlbyname("hw.physicalcpu", &pCores, &size, nullptr, 0) || !pCores) return 6;
  }
  // Use all physical P-cores (avoiding E-cores): packing + NEON softmax scale
  // across every P-core while Auto keeps a headroom margin so Metal is never stalled.
  return std::clamp(pCores, 1u, 16u);
}

uint32_t CpuRelativeAttention::rowsFor(double share, uint32_t committed, uint32_t rows) noexcept {
  if (share <= 0.0 || committed < kMinimumHistory || rows < kMinimumRows) return 0;
  const double c = committed, target = share * rows * (c + rows / 2.0);
  const double taken = -c + std::sqrt(c * c + 2.0 * target);
  const uint32_t align = RelativeAttention::kSkipRowAlignment;
  return std::min(static_cast<uint32_t>(taken) / align * align, (rows - 1) / align * align);
}

uint32_t CpuRelativeAttention::selectRows(uint32_t committed, uint32_t rows) noexcept {
  if (committed < kMinimumHistory || rows < kMinimumRows) return 0;
  const uint32_t taken = rowsFor(currentShare(), committed, rows);
  if (taken) {
    zeroChunks_.store(0, std::memory_order_relaxed);
    return taken;
  }
  if (!adaptive_) return 0;
  if (zeroChunks_.fetch_add(1, std::memory_order_relaxed) % kAutoProbeInterval == kAutoProbeInterval - 1)
    return RelativeAttention::kSkipRowAlignment;
  return 0;
}

CpuRelativeAttention::Difference CpuRelativeAttention::compare(const uint16_t *expected, const uint16_t *actual,
                                                               uint64_t count) noexcept {
  const auto order = [](uint16_t bits) {
    return bits & 0x8000 ? 0x8000 - int32_t{bits & 0x7fff} : 0x8000 + int32_t{bits};
  };
  Difference result;
  double squares = 0.0, norm = 0.0;
  uint64_t far = 0;
  for (uint64_t i = 0; i < count; ++i) {
    const auto steps = static_cast<uint32_t>(std::abs(order(expected[i]) - order(actual[i])));
    result.largestSteps = std::max(result.largestSteps, steps);
    far += steps >= 2;
    const double a = fromBf16(expected[i]), b = fromBf16(actual[i]);
    squares += (a - b) * (a - b);
    norm += a * a;
  }
  result.relative = norm > 0.0 ? std::sqrt(squares / norm) : 0.0;
  result.farShare = count ? double(far) / double(count) : 0.0;
  return result;
}

void CpuRelativeAttention::observeLayer(Chunk &chunk, const metal::HostStepTiming &timing) noexcept {
  if (!chunk.layers || chunk.observed >= chunk.layers) return;
  chunk.pickupSeconds += timing.pickupSeconds;
  chunk.workSeconds += timing.workSeconds;
  chunk.resumeSeconds += timing.resumeSeconds;
  if (++chunk.observed < chunk.layers) return;
  const double count = double(chunk.observed);
  observe(chunk.appliedShare, {.pickupSeconds = chunk.pickupSeconds / count,
                               .workSeconds = chunk.workSeconds / count,
                               .resumeSeconds = chunk.resumeSeconds / count});
}

void CpuRelativeAttention::observe(double appliedShare, const metal::HostStepTiming &timing) noexcept {
  if (!adaptive_ || appliedShare <= 0.0 || timing.workSeconds <= 1e-4) return;
  const double current = share_.load(std::memory_order_relaxed);
  double next = current;
  if (timing.resumeSeconds > kResumeMarginSeconds) {
    // CPU finished before GPU beside dispatches: estimate balanced share from both rates.
    const double cpu = timing.pickupSeconds + timing.workSeconds;
    const double gpu = cpu + timing.resumeSeconds;
    const double rCpu = appliedShare / cpu;
    const double rGpu = (1.0 - appliedShare) / gpu;
    const double balanced = rCpu / (rCpu + rGpu);
    next = std::clamp(0.5 * current + 0.5 * (kAutoTargetHeadroom * balanced), 0.0, kMaximumAutoShare);
  } else {
    // GPU waited on CPU (resume collapsed to wake latency): back off while
    // keeping a small floor so Auto recovers after transient host CPU load.
    next = std::max(current * 0.80, kMinimumAutoShare);
  }
  share_.store(next, std::memory_order_relaxed);
}

void CpuRelativeAttention::run(const Rows &in) {
  if (!in.rows) return;
  const uint32_t pages = (in.committed + in.rows + kPage - 1) / kPage;
  if (!in.projection || !in.queryScale || !in.relativeScale || !in.biasTable || !in.pageTable || !in.hidden ||
      in.pageTableEntries < pages || !in.dataBytes || !in.scaleBytes)
    throw std::invalid_argument("invalid CPU attention rows");
  resolvePages(in, pages, pool_->pages);
  for (uint32_t distance = 0; distance < kExtent; ++distance) {
    const uint64_t row = uint64_t{SPLASH_RELATIVE_ATTENTION_TABLE_TOP - distance} * kStates;
    const uint64_t lowRow = uint64_t{SPLASH_RELATIVE_ATTENTION_TABLE_ROWS} * kStates + row;
    for (uint32_t k = 0; k < kStates; ++k) {
      float value = fromBf16(in.biasTable[row + k]);
      if (in.biasLow) value += fromBf16(in.biasTable[lowRow + k]);
      pool_->biasByState[size_t{k} * kExtent + distance] = value;
    }
  }
  Context ctx{in, pool_->pages, pool_->biasByState, pool_->workers};
  ctx.rowBlocks = (in.rows + kTaskRows - 1) / kTaskRows;
  ctx.tasks = ctx.rowBlocks * kHeads;
  const uint32_t activeThreads = std::max(1u, std::min(threads_, ctx.tasks));
  dispatch_apply_f(activeThreads, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, work);
}

} // namespace splash::ops
