#include "TestChecks.hpp"
#include "metal/abi/KvExtent.h"
#include "metal/abi/RelativeAttention.h"
#include "ops/CpuRelativeAttention.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RelativeAttention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// CPU relative attention (ops::CpuRelativeAttention) with no GPU: tests 1.9.2's
// raw projection staging (queryScale, relativeScale, L2 clip, log scale > 8K),
// descending bf16 bias table (high and low), extent_pages == 1 and multi-page
// extents, bounds checks, thread-count determinism, and Auto share feedback.

namespace {

using namespace splash;
using ops::CpuAttentionSetting;
using ops::CpuRelativeAttention;
using ops::RelativeAttention;
using test::rejects;
using test::require;

constexpr uint32_t kQueryHeads = CpuRelativeAttention::kQueryHeads;
constexpr uint32_t kKvHeads = CpuRelativeAttention::kKvHeads;
constexpr uint32_t kGroup = SPLASH_RELATIVE_ATTENTION_GROUP;
constexpr uint32_t kD = CpuRelativeAttention::kHeadDimension;
constexpr uint32_t kStates = SPLASH_RELATIVE_ATTENTION_STATES;
constexpr uint32_t kExtent = SPLASH_RELATIVE_ATTENTION_EXTENT;
constexpr uint32_t kPage = kv::kPageTokens;
constexpr uint64_t kProjectionStride = RelativeAttention::kProjectionStride;
constexpr uint32_t kGateOffset = SPLASH_RELATIVE_ATTENTION_GATE_OFFSET;
constexpr uint32_t kStateOffset = SPLASH_RELATIVE_ATTENTION_STATE_OFFSET;
constexpr uint32_t kSinkOffset = SPLASH_RELATIVE_ATTENTION_SINK_OFFSET;
constexpr std::array kSinks{-9.0f, 0.0f, 12.4f, 60.0f};

uint16_t toBf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  u = u + 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float fromBf16(uint16_t bits) {
  const uint32_t u = uint32_t{bits} << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
float bf16(float x) { return fromBf16(toBf16(x)); }
double ulpBf16(double x) {
  if (x == 0.0) return 0.0;
  int exp;
  std::frexp(std::fabs(x), &exp);
  return std::ldexp(1.0, exp - 8);
}

struct Random final {
  std::mt19937_64 engine{12345};
  float unit() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(engine); }
};

struct Case final {
  uint32_t committed = 0, rows = 0;
  std::vector<uint16_t> projection;
  std::vector<float> queryScale, relativeScale, biasFloat;
  std::vector<uint16_t> biasTable;
  bool biasLow = false;
  uint32_t extentPages = 0;
  bool mixed = false;
  std::vector<std::vector<std::byte>> extents;
  std::vector<kv::HostExtent> hosts;
  std::vector<SplashKvPage> table;
  SplashKvLayer layer{};
  uint64_t dataBytes = 0, scaleBytes = 0;
  std::vector<uint32_t> slots;

  [[nodiscard]] std::byte *tensor(uint32_t token, uint32_t which) {
    const uint32_t page = slots[token / kPage];
    const uint32_t extent = mixed ? page : page / extentPages;
    const uint32_t index = mixed ? 0 : page % extentPages;
    const uint64_t offset = splash_kv_offset(extentPages, static_cast<uint32_t>(dataBytes),
                                             static_cast<uint32_t>(scaleBytes), 0, which, index);
    return extents[extent].data() + offset;
  }
};

Case makeCase(Random &random, uint32_t committed, uint32_t rows, bool fineBias, bool singlePageExtent) {
  Case data;
  data.committed = committed;
  data.rows = rows;
  data.mixed = singlePageExtent;
  const uint32_t pages = (committed + rows + kPage - 1) / kPage;
  kv::Layout layout{.attentionLayers = 1, .kvHeads = kKvHeads, .headDimension = kD, .format = kv::Format::Int8};
  data.dataBytes = layout.dataBytesPerLayerPage();
  data.scaleBytes = layout.scaleBytesPerLayerPage();
  data.extentPages = singlePageExtent ? 1U : (std::max(3U, (pages + 3) / 3) | 1U);
  const uint32_t extentCount = singlePageExtent ? pages : (pages + data.extentPages - 1) / data.extentPages;
  data.layer = splash_kv_layer(data.extentPages, static_cast<uint32_t>(data.dataBytes),
                               static_cast<uint32_t>(data.scaleBytes), 0);
  const uint64_t extentSize = uint64_t{data.extentPages} * layout.bytesPerLayerPage();
  for (uint32_t e = 0; e < extentCount; ++e) {
    data.extents.emplace_back(extentSize, std::byte{0});
    data.hosts.push_back({0x100000000ull + uint64_t{e} * 0x4000000ull, data.extents.back().data(), extentSize});
  }
  data.slots.resize(pages);
  std::iota(data.slots.begin(), data.slots.end(), 0U);
  std::shuffle(data.slots.begin(), data.slots.end(), random.engine);
  for (const uint32_t slot : data.slots) {
    if (singlePageExtent)
      data.table.push_back(data.hosts[slot].gpuAddress);
    else
      data.table.push_back(
          splash_kv_page_entry(data.hosts[slot / data.extentPages].gpuAddress, slot % data.extentPages));
  }
  for (uint32_t token = 0; token < pages * kPage; ++token) {
    const bool written = token < committed + rows;
    auto *keys = reinterpret_cast<int8_t *>(data.tensor(token, SPLASH_KV_KEYS));
    auto *kScales = reinterpret_cast<float *>(data.tensor(token, SPLASH_KV_KEY_SCALES));
    auto *values = reinterpret_cast<int8_t *>(data.tensor(token, SPLASH_KV_VALUES));
    auto *vScales = reinterpret_cast<float *>(data.tensor(token, SPLASH_KV_VALUE_SCALES));
    const uint32_t place = token % kPage;
    for (uint32_t h = 0; h < kKvHeads; ++h) {
      kScales[splash_kv_scale_element(h, place)] = written ? 0.02f * (1.0f + float((token + h) % 7) / 16.0f) : std::nanf("");
      vScales[splash_kv_scale_element(h, place)] = written ? 0.008f * (1.0f + float((token * 3 + h) % 11) / 16.0f) : std::nanf("");
      for (uint32_t d = 0; d < kD; ++d) {
        keys[splash_kv_key_element(h, place, d, kD)] = written ? static_cast<int8_t>(std::lround(127.0f * random.unit())) : int8_t{127};
        values[splash_kv_value_element(h, place, d, kD)] = written ? static_cast<int8_t>(std::lround(127.0f * random.unit())) : int8_t{127};
      }
    }
  }

  data.projection.assign(uint64_t{rows} * kProjectionStride, 0x7fc0);
  for (uint32_t r = 0; r < rows; ++r) {
    uint16_t *row = data.projection.data() + uint64_t{r} * kProjectionStride;
    for (uint32_t h = 0; h < kQueryHeads; ++h) {
      const float amp = 1.0f + float(h % 3);
      for (uint32_t d = 0; d < kD; ++d) {
        row[h * kD + d] = toBf16(amp * random.unit());
        row[kGateOffset + h * kD + d] = toBf16(2.0f * random.unit());
      }
      for (uint32_t k = 0; k < kStates; ++k) row[kStateOffset + h * kStates + k] = toBf16(2.0f * random.unit());
      row[kSinkOffset + h] = toBf16(kSinks[(h + r) % kSinks.size()]);
    }
  }
  data.queryScale.resize(kQueryHeads * kD);
  for (uint32_t h = 0; h < kQueryHeads; ++h)
    for (uint32_t d = 0; d < kD; ++d)
      data.queryScale[h * kD + d] = 0.4f + 0.15f * float(h % 8) + 0.1f * random.unit();
  data.relativeScale.resize(kQueryHeads * kStates);
  for (uint32_t h = 0; h < kQueryHeads; ++h)
    for (uint32_t k = 0; k < kStates; ++k)
      data.relativeScale[h * kStates + k] = 0.5f + 0.4f * float(h % 6) + 0.1f * random.unit();
  data.biasFloat.resize(kExtent * kStates);
  for (float &v : data.biasFloat) {
    const float raw = 0.6f * random.unit();
    v = fineBias ? raw : bf16(raw);
  }
  data.biasTable.resize(RelativeAttention::kBiasTableValues);
  data.biasLow = RelativeAttention::writeBiasTable(data.biasFloat, data.biasTable);
  require(data.biasLow == fineBias, "biasLow flag did not match fineBias");
  return data;
}

CpuRelativeAttention::Rows rowsOf(const Case &data, std::vector<uint16_t> &hidden) {
  return {.projection = data.projection.data(),
          .queryScale = data.queryScale.data(),
          .relativeScale = data.relativeScale.data(),
          .biasTable = data.biasTable.data(),
          .biasLow = data.biasLow,
          .pageTable = data.table.data(),
          .pageTableEntries = static_cast<uint32_t>(data.table.size()),
          .layer = data.layer,
          .extents = data.hosts,
          .dataBytes = data.dataBytes,
          .scaleBytes = data.scaleBytes,
          .committed = data.committed,
          .rows = data.rows,
          .hidden = hidden.data()};
}

double checkAgainstFp64(Case &data, const std::vector<uint16_t> &output, const std::string &what) {
  const double invSqrtD = 1.0 / std::sqrt(double(kD));
  double largestRatio = 0.0;
  std::vector<uint32_t> checked;
  for (uint32_t r : {0U, 1U, 31U, 32U, data.rows / 2, data.rows - 1})
    if (r < data.rows && std::ranges::find(checked, r) == checked.end()) checked.push_back(r);

  for (const uint32_t r : checked) {
    const uint32_t pos = data.committed + r;
    const double logScale = 1.0 + double(SPLASH_RELATIVE_ATTENTION_LOG_SCALE_ALPHA) *
                                      std::log(std::max(double(pos + 1) / SPLASH_RELATIVE_ATTENTION_LOG_SCALE_FLOOR, 1.0));
    const uint16_t *proj = data.projection.data() + uint64_t{r} * kProjectionStride;
    for (uint32_t qh = 0; qh < kQueryHeads; ++qh) {
      const uint32_t kh = qh / kGroup;
      std::array<double, kD> q{};
      double qSq = 0.0;
      for (uint32_t d = 0; d < kD; ++d) {
        q[d] = double(fromBf16(proj[qh * kD + d])) * data.queryScale[qh * kD + d];
        qSq += q[d] * q[d];
      }
      const double qClip = std::min(double(SPLASH_RELATIVE_ATTENTION_QK_CLIP) / (std::sqrt(qSq) + 1e-6), 1.0);
      for (uint32_t d = 0; d < kD; ++d) q[d] = bf16(float(bf16(float(q[d] * qClip)) * logScale));

      std::array<double, kStates> st{};
      double sSq = 0.0;
      for (uint32_t k = 0; k < kStates; ++k) {
        st[k] = double(fromBf16(proj[kStateOffset + qh * kStates + k])) * data.relativeScale[qh * kStates + k];
        sSq += st[k] * st[k];
      }
      const double sClip = std::min(double(SPLASH_RELATIVE_ATTENTION_STATE_CLIP) / (std::sqrt(sSq) + 1e-6), 1.0);
      for (uint32_t k = 0; k < kStates; ++k) st[k] = bf16(float(bf16(float(st[k] * sClip)) * logScale));

      const double sink = fromBf16(proj[kSinkOffset + qh]);
      std::vector<double> scores(pos + 1);
      double maxScore = sink;
      for (uint32_t tok = 0; tok <= pos; ++tok) {
        const uint32_t place = tok % kPage;
        const auto *keys = reinterpret_cast<const int8_t *>(data.tensor(tok, SPLASH_KV_KEYS));
        const auto *kScales = reinterpret_cast<const float *>(data.tensor(tok, SPLASH_KV_KEY_SCALES));
        double dot = 0.0;
        for (uint32_t d = 0; d < kD; ++d) dot += q[d] * double(keys[splash_kv_key_element(kh, place, d, kD)]);
        double score = dot * double(kScales[splash_kv_scale_element(kh, place)]) * invSqrtD;
        const uint32_t dist = pos - tok;
        if (dist < kExtent) {
          for (uint32_t k = 0; k < kStates; ++k) score += st[k] * data.biasFloat[dist * kStates + k];
        }
        scores[tok] = score;
        maxScore = std::max(maxScore, score);
      }
      double denom = std::exp(sink - maxScore);
      std::array<double, kD> num{}, mass{};
      for (uint32_t tok = 0; tok <= pos; ++tok) {
        const double p = std::exp(scores[tok] - maxScore);
        denom += p;
        const uint32_t place = tok % kPage;
        const auto *values = reinterpret_cast<const int8_t *>(data.tensor(tok, SPLASH_KV_VALUES));
        const auto *vScales = reinterpret_cast<const float *>(data.tensor(tok, SPLASH_KV_VALUE_SCALES));
        const double pv = p * double(vScales[splash_kv_scale_element(kh, place)]);
        for (uint32_t d = 0; d < kD; ++d) {
          const double v = double(values[splash_kv_value_element(kh, place, d, kD)]);
          num[d] += pv * v;
          mass[d] += pv * std::fabs(v);
        }
      }
      for (uint32_t d = 0; d < kD; ++d) {
        const double exactRow = num[d] / denom;
        const double gate = 1.0 / (1.0 + std::exp(-double(fromBf16(proj[kGateOffset + qh * kD + d]))));
        const double exact = exactRow * gate;
        const double actual = fromBf16(output[(uint64_t{r} * kQueryHeads + qh) * kD + d]);
        const double bound = gate * (mass[d] / denom / 256.0 + ulpBf16(exactRow)) + ulpBf16(exact);
        const double err = std::fabs(actual - exact);
        require(std::isfinite(actual) && err <= bound,
                what + ": row " + std::to_string(r) + " head " + std::to_string(qh) + " d " + std::to_string(d) +
                    " error " + std::to_string(err) + " > bound " + std::to_string(bound));
        largestRatio = std::max(largestRatio, bound > 0.0 ? err / bound : 0.0);
      }
    }
  }
  return largestRatio;
}

void checkControllerAndRowsFor() {
  require(CpuRelativeAttention::defaultThreads() >= 1 && CpuRelativeAttention::defaultThreads() <= 16,
          "defaultThreads out of range");
  // Alignment to 32 query rows (= 3 GPU parts of 32 fused rows).
  require(CpuRelativeAttention::rowsFor(0.0, 16384, 2048) == 0, "share 0 must yield 0 rows");
  require(CpuRelativeAttention::rowsFor(0.3, 4096, 2048) == 0, "below kMinimumHistory must yield 0 rows");
  require(CpuRelativeAttention::rowsFor(0.3, 16384, 256) == 0, "below kMinimumRows must yield 0 rows");
  const uint32_t r = CpuRelativeAttention::rowsFor(0.25, 16384, 2048);
  require(r > 0 && r < 2048 && r % RelativeAttention::kSkipRowAlignment == 0,
          "rowsFor must align to 32 rows");

  // Default setting is Off; Auto must be requested explicitly.
  const CpuAttentionSetting off{};
  require(!off.enabled() && !off.adaptive && off.share == 0.0, "default CpuAttentionSetting must be Off");

  // Auto controller increases share when GPU dominates (resume > 0.5ms) and backs off when CPU dominates (resume ~ 0).
  CpuRelativeAttention autoCpu({.adaptive = true});
  const double initial = autoCpu.currentShare();
  require(initial > 0.05 && initial < 0.30, "unexpected initial Auto share");
  autoCpu.observe(initial, {.pickupSeconds = 0.0002, .workSeconds = 0.010, .resumeSeconds = 0.040});
  const double raised = autoCpu.currentShare();
  require(raised > initial, "Auto share should increase when GPU waits on nothing (resume large)");
  for (int i = 0; i < 6; ++i)
    autoCpu.observe(autoCpu.currentShare(), {.pickupSeconds = 0.0002, .workSeconds = 0.050, .resumeSeconds = 0.0001});
  require(autoCpu.currentShare() < raised && autoCpu.currentShare() >= 0.04,
          "Auto share should back off while keeping self-healing floor");

  // Fixed share ignores observations.
  CpuRelativeAttention fixedCpu({.share = 0.25, .threads = 2});
  fixedCpu.observe(0.25, {.pickupSeconds = 0.0, .workSeconds = 0.050, .resumeSeconds = 0.0});
  require(fixedCpu.currentShare() == 0.25, "Fixed share must stay constant");

  // One chunk with 8 full layers counts as a single backoff report (not 8x backoff to the floor).
  {
    CpuRelativeAttention chunkCpu({.adaptive = true, .threads = 1});
    const double start = chunkCpu.currentShare();
    const uint32_t firstRows = chunkCpu.selectRows(16384, 512);
    require(firstRows == 64, "expected 64 initial rows on 512-row chunk");
    const double applied = double(firstRows) * (16384.0 + firstRows / 2.0) / (512.0 * (16384.0 + 256.0));
    CpuRelativeAttention::Chunk chunk{.appliedShare = applied, .layers = 8};
    for (uint32_t layer = 0; layer < 7; ++layer) {
      chunkCpu.observeLayer(chunk, {.pickupSeconds = 0.0002, .workSeconds = 0.050, .resumeSeconds = 0.0001});
      require(chunkCpu.currentShare() == start, "observeLayer must wait for all full layers in the chunk");
    }
    chunkCpu.observeLayer(chunk, {.pickupSeconds = 0.0002, .workSeconds = 0.050, .resumeSeconds = 0.0001});
    require(std::fabs(chunkCpu.currentShare() - start * 0.80) < 1e-12,
            "8-layer chunk must apply exactly one backoff step");
    require(chunkCpu.selectRows(16896, 512) == 32, "next 512-row chunk must stay non-zero after one overshoot");

    // Repeated overshoots reach the 0.04 floor (0 rows on 512-row chunks), then Auto periodically probes 32 rows.
    for (int i = 0; i < 6; ++i)
      chunkCpu.observe(chunkCpu.currentShare(), {.pickupSeconds = 0.0002, .workSeconds = 0.050, .resumeSeconds = 0.0001});
    require(CpuRelativeAttention::rowsFor(chunkCpu.currentShare(), 16384, 512) == 0,
            "floor share should round to 0 rows on a 512-row chunk");
    // Ineligible chunks do not advance the probe counter.
    for (uint32_t i = 0; i < CpuRelativeAttention::kAutoProbeInterval * 2; ++i)
      require(chunkCpu.selectRows(4096, 512) == 0 && chunkCpu.selectRows(16384, 256) == 0,
              "ineligible chunks must return 0 without probing");
    for (uint32_t i = 1; i < CpuRelativeAttention::kAutoProbeInterval; ++i)
      require(chunkCpu.selectRows(16384, 512) == 0, "Auto should stay at 0 rows between probes");
    const uint32_t probeRows = chunkCpu.selectRows(16384, 512);
    require(probeRows == RelativeAttention::kSkipRowAlignment, "Auto must probe one aligned block to recover");
    const double probeApplied = double(probeRows) * (16384.0 + probeRows / 2.0) / (512.0 * (16384.0 + 256.0));
    chunkCpu.observe(probeApplied, {.pickupSeconds = 0.0002, .workSeconds = 0.004, .resumeSeconds = 0.040});
    require(chunkCpu.selectRows(16896, 512) >= RelativeAttention::kSkipRowAlignment,
            "Auto must recover from zero rows after a clean probe");
  }

  // A small fixed share that rounds to 0 rows never probes.
  {
    CpuRelativeAttention tinyFixed({.share = 0.04, .adaptive = false, .threads = 1});
    for (uint32_t i = 0; i < CpuRelativeAttention::kAutoProbeInterval * 2; ++i)
      require(tinyFixed.selectRows(16384, 512) == 0, "Fixed share must never probe when rowsFor is 0");
  }
}

void checkBoundsAndErrors() {
  Random random;
  Case data = makeCase(random, 64, 32, false, false);
  std::vector<uint16_t> out(uint64_t{data.rows} * kQueryHeads * kD, 0);
  CpuRelativeAttention cpu({.share = 0.25, .threads = 2});

  // Page index >= extent_pages must throw.
  Case badIndex = data;
  badIndex.table[0] = splash_kv_page_entry(badIndex.hosts[0].gpuAddress, badIndex.extentPages);
  rejects([&] { cpu.run(rowsOf(badIndex, out)); }, "exceeds its extent", "out-of-bounds page index accepted");

  // Truncated extent sizeBytes must throw.
  Case badSize = data;
  badSize.hosts[0].sizeBytes = 64;
  rejects([&] { cpu.run(rowsOf(badSize, out)); }, "outside its host extent", "truncated extent accepted");

  // Absent page entry must throw.
  Case absent = data;
  absent.table[0] = SPLASH_KV_PAGE_ABSENT;
  rejects([&] { cpu.run(rowsOf(absent, out)); }, "absent", "absent page accepted");
}

} // namespace

int main() {
  try {
    checkControllerAndRowsFor();
    checkBoundsAndErrors();
    if (!CpuRelativeAttention::available()) {
      std::cout << "cpu-attention: AMX not present on this CPU, skipping AMX kernel checks PASS\n";
      return 0;
    }
    Random random;
    // 1. Short history + fine bias (bf16 high+low) + multi-page extents + thread determinism.
    {
      Case data = makeCase(random, 1050, 96, true, false);
      std::vector<uint16_t> first;
      for (const uint32_t threads : {1U, 4U, 6U, 8U}) {
        std::vector<uint16_t> out(uint64_t{data.rows} * kQueryHeads * kD, 0xbeef);
        CpuRelativeAttention cpu({.share = 0.3, .threads = threads});
        cpu.run(rowsOf(data, out));
        if (first.empty()) {
          const double ratio = checkAgainstFp64(data, out, "fine-bias 1050");
          std::cout << "cpu-attention fine-bias 1050 (96 rows): max error " << ratio << "x bound PASS\n";
          first = std::move(out);
        } else {
          require(out == first, "CPU attention bits depended on thread count");
        }
      }
    }
    // 2. Past 8192 (log scale > 1) + single-page extents (extent_pages == 1).
    {
      Case data = makeCase(random, 8220, 64, false, true);
      std::vector<uint16_t> out(uint64_t{data.rows} * kQueryHeads * kD, 0xbeef);
      CpuRelativeAttention cpu({.share = 0.3, .threads = 4});
      cpu.run(rowsOf(data, out));
      const double ratio = checkAgainstFp64(data, out, "log-scale 8220 extent_pages=1");
      std::cout << "cpu-attention log-scale 8220 extent_pages=1 (64 rows): max error " << ratio << "x bound PASS\n";
    }
    std::cout << "cpu-attention PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "cpu-attention FAIL: " << error.what() << "\n";
    return 1;
  }
}
