#pragma once

// Two adjacent trailing channels start equal. The down row subtracts them,
// exposing a small correction without a large base value at the final BF16 store.
void smallTrailingDeltaWitness(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t width = 1024;
  const uint32_t rows = AneFfn::minimumFunctionRows(linear.calibration().simdgroupMma);
  const auto matrix = [&](std::initializer_list<std::tuple<uint32_t, uint32_t, int>> entries) {
    constexpr uint32_t blockBytes = 34;
    std::vector<uint8_t> native(uint64_t{width} * (width / 32) * blockBytes, 0);
    for (const auto &[row, column, value] : entries) {
      const uint64_t block = (uint64_t{row} * (width / 32) + column / 32) * blockBytes;
      native[block + 1] = 0x3c; // little-endian FP16 scale 1
      native[block + 2 + column % 32] = static_cast<uint8_t>(value);
    }
    const auto packed = gguf_reference::repack(gguf_reference::Q80, native, width, width, nullptr);
    return Projection(width, width, BlockWeights{{QuantizedSegment::planes(
        GGUF_FMT_Q80, width, width, upload(backend, packed.w0), {}, upload(backend, packed.meta))}});
  };
  const auto gate = matrix({{width - 2, 0, 2}, {width - 1, 0, 2}});
  const auto up = matrix({{width - 2, 0, 1}, {width - 1, 0, 1}});
  const auto down = matrix({{0, width - 2, 1}, {0, width - 1, -1}});
  const std::array<SwiGluProjections, 1> layers{{{&gate, &up, &down}}};
  constexpr AneFfn::Shares shares{1, 1};
  const AneFfn::Rows crossovers{rows, 2 * rows};
  AneFfn base(backend, linear, layers, shares, crossovers, nullptr);
  AneFfn adapted(backend, linear, layers, shares, crossovers, nullptr, std::nullopt, kLoraRank);
  auto size = linear.scratchSize({width, width}, rows);
  size.include(AneFfn::prefillScratchSize(linear, {width, width}, rows));
  const auto buffer = [&](uint64_t bytes) { return bytes ? test::sharedBuffer(backend, bytes) : MetalBuffer{}; };
  const uint64_t tile = uint64_t{rows} * width * sizeof(uint16_t);
  const PrefillFfnBuffers ffn{buffer(tile), buffer(tile), buffer(tile),
      {.input = buffer(size.input), .sums = buffer(size.sums), .partials = buffer(size.partials),
       .counters = buffer(size.counters), .rotated = buffer(size.rotated)}};
  const auto residual = filled(backend, tile, 0), output = buffer(tile);
  const auto runLayer = [&](AneFfn &split, std::shared_ptr<const AneFfn::LoraFactors> factors, float x) {
    std::memset(ffn.normalized.contents(), 0, tile);
    auto *input = static_cast<uint16_t *>(ffn.normalized.contents());
    for (uint32_t row = 0; row < rows; ++row) input[uint64_t{row} * width] = floatToBf16(x);
    if (!split.begin(AneFfn::Steps::One, std::move(factors)))
      throw std::runtime_error("small trailing delta ANE program unavailable");
    const auto before = split.served();
    CommandGraph graph;
    split.add(graph, 0, ffn, residual, output, rows);
    split.join(graph);
    const auto timing = split.commit(graph, {}).wait();
    if (!split.finish(timing) || split.served().commands != before.commands + 1 ||
        split.served().evaluations != before.evaluations + 1)
      throw std::runtime_error("small trailing delta did not run one ANE evaluation");
    const auto *values = contents<uint16_t>(output);
    return std::array{bf16ToFloat(values[0]), bf16ToFloat(values[1])};
  };
  const auto factors = [&](float g, float u, bool routeDown = false, bool mixedRanks = false) {
    AneFfn::LoraLayer layer;
    for (uint32_t p = 0; p < layer.size(); ++p) {
      std::vector<uint16_t> a(uint64_t{kLoraRank} * width, 0), b(a.size(), 0);
      a[p == 2 ? width - 2 : 0] = floatToBf16(1.0f);
      if (p != 2) b[uint64_t{width - 2} * kLoraRank] = floatToBf16(p == 0 ? g : u);
      if (p == 2 && routeDown) {
        a[width - 1] = floatToBf16(-1.0f);
        b[kLoraRank] = floatToBf16(2.0f); // rank 0 to output column 1
      }
      if (p == 2 && mixedRanks) {
        a[width - 2] = floatToBf16(0x1p12f);
        a[width + width - 2] = floatToBf16(0x1p-12f);
        b[kLoraRank + 1] = floatToBf16(0x1p12f);
      }
      layer[p] = {.a = upload(backend, a), .b = upload(backend, b), .input = width, .output = width,
                  .rank = kLoraRank, .aType = 1, .bType = 1, .scale = p == 2 ? 0.25f : 1.0f,
                  .bias = {}, .baseBias = {}, .doraFactor = {}};
    }
    return AneFfn::prepareLora(backend, layers, shares, std::span(&layer, 1));
  };
  const auto baseline = runLayer(base, {}, 1.0f);
  const auto zero = factors(0, 0);
  if (baseline != std::array{0.0f, 0.0f} || runLayer(adapted, zero, 1.0f) != baseline)
    fail("zero B changed the base ANE subtraction");
  const auto silu = [](double x) { return x / (1 + std::exp(-x)); };
  // Exact stored weights and a one-coordinate input: the reference is the
  // scalar difference of the unrounded SwiGLUs. Allow 1/32 relative error for
  // FP16 evaluation and the native operand scales, not an absolute floor that
  // can admit an omitted small update. Cancellation above removes base drift.
  for (const auto &[x, g, u, routeDown] :
       {std::tuple{1.0f, 0x1p-11f, 0.0f, false}, std::tuple{1.0f, -0x1p-11f, 0.0f, false},
        std::tuple{1.0f, 0.0f, 0x1p-11f, false}, std::tuple{1.0f, 0.5f, 0.5f, true},
        std::tuple{8.0f, -4.0f, 0.0f, false}}) {
    const double expected = silu((2.0 + g) * x) * (1.0 + u) * x - silu(2.0 * x) * x;
    const auto actual = runLayer(adapted, factors(g, u, routeDown), x);
    if (!(std::abs(actual[0] - expected) <= std::abs(expected) / 32))
      fail("small trailing delta differs from scalar SwiGLU: gate=" + std::to_string(g) +
           " up=" + std::to_string(u) + " expected=" + std::to_string(expected) +
           " actual=" + std::to_string(actual[0]));
    const double expectedDown = routeDown ? 0.5 * expected : 0.0;
    if (!(std::abs(actual[1] - expectedDown) <= std::abs(expectedDown) / 32))
      fail("small trailing delta lost the down rank or applied its scale incorrectly");
  }
  // A shared peak normalizes the small row by 2^-12 and rounds its codes to
  // zero under the row-scale floor; its independent B makes that loss visible.
  const double mixedExpected = 0.25 * silu(2.0);
  const auto mixed = runLayer(adapted, factors(0, 0, false, true), 1.0f);
  if (!(std::abs(mixed[1] - mixedExpected) <= std::abs(mixedExpected) / 32))
    fail("trailing down rank normalization masked a small row");
  if (runLayer(adapted, zero, 1.0f) != baseline)
    fail("zero B retained a previous native delta");
  section("separately scaled trailing ANE delta preserves small signed and combined updates");
}

// Included inside the ANE test's anonymous namespace, after its forward helpers.
// Each case has exactly one nonzero projection, wholly in the ANE channel
// partition. GPU references consume the original BF16 factors, independently
// of the split's rotation, packing and MIL staging.
void trailingLoraWitness(MetalBackend &backend, const Linear &linear, const Model &model,
                         const Chunk &buffers, AneFfn &split, const LoraLayers &source) {
  constexpr uint32_t count = AneFfn::kMinimumRows;
  constexpr uint32_t boundary = kIntermediate - kAneUnits * ANE_FFN_INTERMEDIATE_BLOCK;
  const auto factors = [&](uint32_t projection, float sign) {
    LoraLayers result = source;
    for (uint32_t layer = 0; layer < kLayers; ++layer) {
      for (uint32_t p = 0; p < 3; ++p) {
        auto &f = result[layer][p];
        const auto *originalA = contents<uint16_t>(source[layer][p].a);
        const auto *originalB = contents<uint16_t>(source[layer][p].b);
        std::vector<uint16_t> a(uint64_t{f.rank} * f.input, 0);
        std::vector<uint16_t> b(uint64_t{f.output} * f.rank, 0);
        if (layer == 0 && p == projection) {
          for (uint32_t r = 0; r < f.rank; ++r)
            for (uint32_t i = p == 2 ? boundary : 0; i < f.input; ++i)
              a[uint64_t{r} * f.input + i] = originalA[uint64_t{r} * f.input + i];
          for (uint32_t o = p == 2 ? 0 : boundary; o < f.output; ++o)
            for (uint32_t r = 0; r < f.rank; ++r)
              b[uint64_t{o} * f.rank + r] = floatToBf16(sign * bf16ToFloat(originalB[uint64_t{o} * f.rank + r]));
        }
        f.a = upload(backend, a);
        f.b = upload(backend, b);
      }
    }
    return result;
  };
  const auto distance = [](const Forward &a, const Forward &a0, const Forward &b, const Forward &b0) {
    double sum = 0;
    for (size_t i = 0; i < a.bits.size(); ++i) {
      const double d = (double(a[i]) - a0[i]) - (double(b[i]) - b0[i]);
      if (!std::isfinite(d)) return std::numeric_limits<double>::infinity();
      sum += d * d;
    }
    return std::sqrt(sum / a.bits.size());
  };
  for (uint32_t p = 0; p < 3; ++p) {
    const auto positive = factors(p, 1.0f), negative = factors(p, -1.0f), zero = factors(p, 0.0f);
    const auto posPrepared = AneFfn::prepareLora(backend, model.layers, kShares, positive);
    const auto negPrepared = AneFfn::prepareLora(backend, model.layers, kShares, negative);
    const auto zeroPrepared = AneFfn::prepareLora(backend, model.layers, kShares, zero);
    const Forward gpuZero = loraGpuForward(backend, linear, model, zero, buffers, count);
    const Forward gpuPositive = loraGpuForward(backend, linear, model, positive, buffers, count);
    const Forward gpuNegative = loraGpuForward(backend, linear, model, negative, buffers, count);
    const auto before = split.served();
    const Forward aneZero = forward(backend, linear, model, &split, buffers, count, zeroPrepared);
    const Forward anePositive = forward(backend, linear, model, &split, buffers, count, posPrepared);
    const Forward aneNegative = forward(backend, linear, model, &split, buffers, count, negPrepared);
    const auto after = split.served();
    if (!aneZero.usable || !anePositive.usable || !aneNegative.usable ||
        after.commands != before.commands + 3 || after.evaluations <= before.evaluations)
      fail("trailing-only ANE witness did not serve all three commands");
    const double wrong = distance(gpuPositive, gpuZero, gpuNegative, gpuZero);
    for (const auto &[gpu, ane, other] : {std::tuple{&gpuPositive, &anePositive, &aneNegative},
                                          std::tuple{&gpuNegative, &aneNegative, &anePositive}}) {
      const double omitted = distance(*gpu, gpuZero, gpuZero, gpuZero);
      const double bound = std::min(omitted, wrong) * 0.25;
      const double error = distance(*ane, aneZero, *gpu, gpuZero);
      const double wrongAne = distance(*other, aneZero, *gpu, gpuZero);
      if (!(std::isfinite(bound) && bound > 0 && error < bound && wrongAne > bound))
        fail("trailing-only ANE projection " + std::to_string(p) +
             " failed effect/omission/sign controls: error=" + std::to_string(error) +
             " bound=" + std::to_string(bound) + " wrong=" + std::to_string(wrongAne));
    }
  }
  section("trailing-only ANE gate/up/down signed effect witnesses");
  smallTrailingDeltaWitness(backend, linear);
}
