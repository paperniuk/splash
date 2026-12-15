#pragma once

#include "AneMixerReplay.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::test::mixer_replay {

inline void compare(const std::array<model::mixer_replay::Trace, 4> &traces,
                    uint32_t rows, uint32_t hidden, uint32_t firstRows) {
  using model::mixer_replay::Record;
  constexpr uint32_t token = 255, channel = 3994;
  const auto require = [](bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error("mixer replay: " + message);
  };
  require(rows == 256 && hidden > channel && firstRows == 128,
          "expected the 256-position, 128+128 probe with channel 3994");
  const uint64_t bytes = uint64_t(rows) * hidden * sizeof(uint16_t);
  const std::vector<std::pair<uint32_t, uint32_t>> gpuTiles{{0, rows}};
  const std::vector<std::pair<uint32_t, uint32_t>> splitTiles{{0, firstRows},
                                                             {firstRows, rows - firstRows}};
  const auto validate = [&](const Record &record, const auto &tiles, const std::string &name) {
    require(record.tiles == tiles, name + " logical tile schedule mismatch");
    for (const auto *buffer : {&record.input, &record.residual, &record.normalized}) {
      require(buffer->contents() && buffer->sizeBytes() == bytes,
              name + " missing or incorrectly sized BF16 history");
    }
    for (const auto *buffer : {&record.coldConvolution, &record.coldRecurrent}) {
      require(buffer->contents() && buffer->sizeBytes(), name + " missing cold state capture");
    }
  };
  const char *names[] = {"gpu-A", "gpu-Z", "split-A", "split-Z"};
  for (size_t i = 0; i < traces.size(); ++i) {
    validate(traces[i].natural, i < 2 ? gpuTiles : splitTiles, names[i]);
    if (i >= 2) {
      validate(traces[i].crossed, splitTiles, std::string(names[i]) + " crossed");
      require(bool(traces[i].crossed.handoffConvolution) &&
                  traces[i].crossed.handoffConvolution.sizeBytes() &&
                  bool(traces[i].crossed.handoffRecurrent) &&
                  traces[i].crossed.handoffRecurrent.sizeBytes(),
              std::string(names[i]) + " crossed missing state handoff buffers");
    }
  }
  const auto equalBytes = [&](const metal::MetalBuffer &a, const metal::MetalBuffer &b,
                              const std::string &label) {
    require(a.sizeBytes() == b.sizeBytes() &&
                std::memcmp(a.contents(), b.contents(), a.sizeBytes()) == 0, label);
  };
  const Record &cold = traces[0].natural;
  for (size_t i = 0; i < traces.size(); ++i) {
    const auto checkCold = [&](const Record &record, const std::string &name) {
      equalBytes(cold.coldConvolution, record.coldConvolution, name + " cold convolution differs");
      equalBytes(cold.coldRecurrent, record.coldRecurrent, name + " cold recurrent differs");
    };
    checkCold(traces[i].natural, names[i]);
    if (i >= 2) {
      checkCold(traces[i].crossed, std::string(names[i]) + " crossed");
      equalBytes(traces[i - 2].natural.input, traces[i].crossed.input,
                 std::string(names[i]) + " crossed input differs from GPU history");
    }
  }
  const auto row = [&](const metal::MetalBuffer &buffer) {
    return static_cast<const uint16_t *>(buffer.contents()) + uint64_t(token) * hidden;
  };
  const auto value = [](uint16_t bits) {
    return double(std::bit_cast<float>(uint32_t(bits) << 16));
  };
  const auto reportDifference = [&](const char *label, const metal::MetalBuffer &a,
                                    const metal::MetalBuffer &b) {
    const auto *left = row(a), *right = row(b);
    double sum = 0, probe = 0;
    for (uint32_t c = 0; c < hidden; ++c) {
      const double d = value(left[c]) - value(right[c]);
      require(std::isfinite(d), std::string(label) + " contains non-finite values");
      sum += d * d;
      if (c == channel) probe = d;
    }
    std::cout << "mixer replay token=" << token << ' ' << label
              << " rms=" << std::sqrt(sum / hidden) << " channel3994=" << probe << '\n';
  };
  std::cout << std::setprecision(17);
  reportDifference("input gpu A-Z", traces[0].natural.input, traces[1].natural.input);
  reportDifference("input split A-Z", traces[2].natural.input, traces[3].natural.input);
  reportDifference("input split-gpu A", traces[2].natural.input, traces[0].natural.input);
  reportDifference("input split-gpu Z", traces[3].natural.input, traces[1].natural.input);

  const auto decompose = [&](const char *label, metal::MetalBuffer Record::*member) {
    const auto *ga = row(traces[0].natural.*member), *gz = row(traces[1].natural.*member);
    const auto *sa = row(traces[2].natural.*member), *sz = row(traces[3].natural.*member);
    const auto *ca = row(traces[2].crossed.*member), *cz = row(traces[3].crossed.*member);
    // These are vector differences, not differences between their RMS magnitudes.
    std::array<double, 5> squares{}, probe{};
    for (uint32_t c = 0; c < hidden; ++c) {
      const double g = value(ga[c]) - value(gz[c]);
      const double s = value(sa[c]) - value(sz[c]);
      const double crossed = value(ca[c]) - value(cz[c]);
      const std::array<double, 5> v{g, s, crossed, crossed - g, s - crossed};
      for (size_t i = 0; i < v.size(); ++i) {
        require(std::isfinite(v[i]), std::string(label) + " contains non-finite values");
        squares[i] += v[i] * v[i];
        if (c == channel) probe[i] = v[i];
      }
      const double lhs = s - g, rhs = v[3] + v[4];
      const double scale = std::abs(s) + std::abs(g) + 2 * std::abs(crossed);
      require(std::abs(lhs - rhs) <= 8 * std::numeric_limits<double>::epsilon() * scale,
              std::string(label) + " elementwise decomposition failed");
    }
    const char *parts[] = {"G", "S", "C", "C-G", "S-C"};
    std::cout << "mixer replay token=" << token << ' ' << label;
    for (size_t i = 0; i < squares.size(); ++i) {
      std::cout << ' ' << parts[i] << "_rms=" << std::sqrt(squares[i] / hidden)
                << ' ' << parts[i] << "_channel3994=" << probe[i];
    }
    std::cout << " dominant_rms=" << (squares[3] > squares[4] ? "C-G" :
                                          squares[4] > squares[3] ? "S-C" : "tie")
              << '\n';
  };
  decompose("residual", &Record::residual);
  decompose("normalized", &Record::normalized);
}

} // namespace splash::test::mixer_replay
