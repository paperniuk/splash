#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

namespace splash::test::ane_replay {

enum Case { GpuA, GpuZ, SplitA, SplitZ, GpuBase, SplitBase, Count };

struct Sample {
  float gateBase = NAN, gate = NAN, upBase = NAN, up = NAN, swiglu = NAN;
  float gpuRank = NAN, aneRank = NAN, rank = NAN, intermediateScale = NAN, tokenScale = NAN;
  std::array<float, 2> downBase{NAN, NAN}, anePartial{NAN, NAN}, correction{NAN, NAN},
      downUpdated{NAN, NAN}, joined{NAN, NAN};
};

inline void compare(const std::array<Sample, 6> &cases, float firstInput,
                    const std::array<float, 2> &residual, float probeWeight) {
  const auto bf = [](float x) { return bf16ToFloat(floatToBf16(x)); };
  const auto bits = [](float x) { return std::bit_cast<uint32_t>(x); };
  const auto same = [&](float a, float b) { return bits(a) == bits(b); };
  const auto print = [&](const char *name, float value) {
    std::cout << ' ' << name << '=' << std::setprecision(9) << value << "/0x"
              << std::hex << bits(value) << std::dec;
  };
  const char *names[] = {"gpu-A", "gpu-Z", "split-A", "split-Z", "gpu-base", "split-base"};
  const auto verify = [&](const char *name, size_t i, float actual, float expected) {
    if (!std::isfinite(expected)) {
      std::cout << "layer 9 " << names[i] << ' ' << name << " ambiguous reference\n";
      return;
    }
    if (same(actual, expected)) return;
    std::ostringstream out;
    out << "layer 9 " << names[i] << ' ' << name << " mismatch: actual=" << actual
        << "/0x" << std::hex << bits(actual) << " expected=0x" << bits(expected);
    require(false, out.str());
  };
  const auto verifyEither = [&](const char *name, size_t i, float actual, float a, float b) {
    if (!same(a, b)) {
      std::cout << "layer 9 " << names[i] << ' ' << name << " separate/FMA alternatives";
      print("separate", a); print("fma", b); std::cout << '\n';
    }
    if (same(actual, a) || same(actual, b)) return;
    verify(name, i, actual, a);
  };
  std::cout << "layer 9 matched-input replay";
  print("input", firstInput); print("residual0", residual[0]); print("residual3994", residual[1]);
  if (std::isfinite(probeWeight)) print("installed_down_weight_3994_0", probeWeight);
  else std::cout << " installed_down_weight_3994_0=unavailable";
  std::cout << '\n';
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto &s = cases[i];
    std::cout << "layer 9 " << names[i];
    if (i < GpuBase) {
      print("gate_base", s.gateBase); print("gate", s.gate); print("up_base", s.upBase);
      print("up", s.up); print("swiglu", s.swiglu); print("gpu_rank", s.gpuRank);
      print("ane_rank", s.aneRank); print("rank", s.rank);
      print("intermediate_scale", s.intermediateScale); print("token_scale", s.tokenScale);
    }
    for (size_t c = 0; c < 2; ++c) {
      std::cout << " channel=" << (c ? 3994 : 0);
      if (i < GpuBase) {
        print("down_base", s.downBase[c]); print("ane_partial", s.anePartial[c]);
        print("correction", s.correction[c]); print("down_updated", s.downUpdated[c]);
      }
      print("joined", s.joined[c]);
    }
    std::cout << '\n';
  }
  for (size_t i = 0; i < GpuBase; ++i) {
    const auto &s = cases[i];
    const bool split = i >= SplitA;
    const float b = (i == GpuA || i == SplitA) ? 0.125F : 0.0F;
    const float gateDelta = (firstInput * 0.25F) * b;
    verifyEither("gate", i, s.gate, bf(s.gateBase + gateDelta),
                 bf(std::fma(firstInput * 0.25F, b, s.gateBase)));
    verifyEither("up", i, s.up, bf(s.upBase + gateDelta),
                 bf(std::fma(firstInput * 0.25F, b, s.upBase)));
    const float activation = float(double(s.up) * (double(s.gate) / (1.0 + std::exp(-double(s.gate)))));
    const float wiggle = std::numeric_limits<float>::epsilon() * 4 * std::abs(activation);
    const float low = bf(activation - wiggle), high = bf(activation + wiggle);
    verify("swiglu", i, s.swiglu, same(low, high) ? bf(activation) : NAN);
    const float gpuRank = s.swiglu * 0.25F;
    if (split) {
      verify("GPU rank", i, s.gpuRank, gpuRank);
      require(s.aneRank == 0.0F, "layer 9 nonzero ANE trailing rank");
      verify("rank", i, s.rank, gpuRank);
    } else {
      verify("rank", i, s.rank, gpuRank);
    }
    for (size_t c = 0; c < 2; ++c) {
      const float correction = c == 0 ? s.rank * b : 0.0F;
      if (split) {
        verify("correction", i, s.correction[c] == 0 ? 0.0F : s.correction[c],
               correction == 0 ? 0.0F : correction);
        const float scale = s.intermediateScale * s.tokenScale;
        const float separate = bf((s.downBase[c] + s.anePartial[c] * scale) + correction);
        const float contracted = bf(std::fma(s.anePartial[c], scale, s.downBase[c]) + correction);
        verifyEither("join", i, s.joined[c], separate, contracted);
      } else {
        const float updated = s.downBase[c] + correction;
        verifyEither("down update", i, s.downUpdated[c], updated,
                     std::fma(s.rank, c == 0 ? b : 0.0F, s.downBase[c]));
        verify("join", i, s.joined[c], bf(s.downUpdated[c] + residual[c]));
      }
    }
  }
  for (size_t c = 0; c < 2; ++c) {
    verify("ANE partial invariant", SplitA, cases[SplitA].anePartial[c], cases[SplitZ].anePartial[c]);
  }
  verify("ANE intermediate scale invariant", SplitA, cases[SplitA].intermediateScale, cases[SplitZ].intermediateScale);
  verify("ANE token scale invariant", SplitA, cases[SplitA].tokenScale, cases[SplitZ].tokenScale);
  for (size_t c = 0; c < 2; ++c) {
    const double gpu = double(cases[GpuA].joined[c]) - cases[GpuZ].joined[c];
    const double split = double(cases[SplitA].joined[c]) - cases[SplitZ].joined[c];
    std::cout << std::setprecision(12) << "layer 9 channel=" << (c ? 3994 : 0)
              << " rank-zero baseline gpu=" << cases[GpuBase].joined[c]
              << " split=" << cases[SplitBase].joined[c]
              << " baseline_split_minus_gpu=" << double(cases[SplitBase].joined[c]) - cases[GpuBase].joined[c]
              << " adapter_effect_gpu=" << gpu << " adapter_effect_split=" << split
              << " effect_split_minus_gpu=" << split - gpu << '\n';
  }
  for (size_t i : {size_t(GpuA), size_t(SplitA)}) {
    const auto &a = cases[i], &z = cases[i + 1];
    std::cout << std::setprecision(12) << "layer 9 " << names[i]
              << " channel=3994 direct_correction=0 stored_swiglu_delta=" << double(a.swiglu) - z.swiglu
              << " stored_down_base_delta=" << double(a.downBase[1]) - z.downBase[1];
    if (std::isfinite(probeWeight))
      std::cout << " weight_times_stored_swiglu_delta=" << double(probeWeight) * (double(a.swiglu) - z.swiglu);
    else std::cout << " weight_times_stored_swiglu_delta=unavailable";
    std::cout << " (the split leading partial has already folded in its rounded residual)\n";
  }
}

} // namespace splash::test::ane_replay
