#pragma once

// gguf-projection's cases of the tiles Apple7/8 alone run. The test includes this after its own helpers, in its
// namespace, so that the rest of it stays upstream's.

// Run both grids on the same GPU and with the same unsplit plan. Compare the
// raw BF16 words, including the padding, after the hyper-connection low step.
void orderedColumns(MetalBackend &backend) {
  if (!backend.capabilities().isApple7Or8()) return;
  DeviceCapabilities device = backend.capabilities();
  device.gpuCoreCount = 38;
  const Linear wide(device, Int8Activations::Off, StepKind::Decode);
  device.gpuCoreCount = 8;
  const Linear reference(device, Int8Activations::Off, StepKind::Decode);
  constexpr uint32_t N = 256, K = 8192, columns = N + kPadding;
  uint32_t cases = 0;
  for (const Fmt f : tileFormats(LinearTile::GgufColumn)) {
    if (!testedFormat(f)) continue;
    const Tensor w = tensor(backend, f, N, K);
    const Projection down = projection({&w}, columns);
    for (const Inputs kind : {Inputs::Dense, Inputs::Sparse}) {
      const auto x = activations(kind, GGUF_COLUMN_ROWS, K);
      for (uint32_t rows : {1u, 2u}) {
        const auto input = storageRows(x, K, rows, kLaneRows);
        const auto plan = wide.plan(down, rows, LinearEpilogue::HyperLow);
        const std::string label = std::string(fmtName(f)) + " ordered columns, " + std::to_string(rows) + " rows";
        const auto apply = [&](const Linear &linear) {
          return run(backend, linear, plan, down, nullptr, input, {}, kPoisonNaN, N, label);
        };
        const Outcome expected = apply(reference), actual = apply(wide);
        if (expected.pipelines != std::vector<std::string>{"gguf_column_l"} ||
            actual.pipelines != std::vector<std::string>{"gguf_column_l_ordered"})
          fail(label + " did not exercise both grids");
        if (expected.output != actual.output) fail(label + " differs from the original reduction");
        ++cases;
      }
    }
  }
  // On 16 cores the first segment fills the grid exactly. Only the second
  // takes the ordered kernel, writing at column 512 in both rows.
  {
    device.gpuCoreCount = 16;
    const Linear mixed(device, Int8Activations::Off, StepKind::Decode);
    const Tensor first = tensor(backend, Q80, 2 * N, K), second = tensor(backend, Q4K, N, K);
    const uint32_t covered = first.N + second.N;
    const Projection down = projection({&first, &second}, covered + kPadding);
    const auto plan = mixed.plan(down, 2, LinearEpilogue::HyperLow);
    const auto input = storageRows(activations(Inputs::Dense, 2, K), K, 2, kLaneRows);
    const auto apply = [&](const Linear &linear) {
      return run(backend, linear, plan, down, nullptr, input, {}, kPoisonNaN, covered, "two HyperLow segments");
    };
    const Outcome expected = apply(reference), actual = apply(mixed);
    if (expected.pipelines != std::vector<std::string>{"gguf_column_l", "gguf_column_l"})
      fail("two HyperLow segments did not use the original grid for the reference");
    if (actual.pipelines != std::vector<std::string>{"gguf_column_l", "gguf_column_l_ordered"})
      fail("16 groups on 16 cores must keep the original grid and 8 groups must use the ordered grid");
    if (expected.output != actual.output) fail("two HyperLow segments differ from the original reduction");
    ++cases;
  }
  // The original grid also handles incomplete lane groups, explicit K
  // partitions and Apple9+ devices, even when the projection is narrow.
  device.appleGpuFamily = 9;
  device.gpuCoreCount = 38;
  const Linear apple9(device, Int8Activations::Off, StepKind::Decode);
  const auto fallback = [&](const Linear &linear, uint32_t k, uint32_t splits, const char *label) {
    const Tensor w = tensor(backend, Q80, N, k);
    const Projection down = projection({&w}, columns);
    const auto input = storageRows(activations(Inputs::Dense, 1, k), k, 1, kLaneRows);
    const auto plan = Linear::plan({{columns, k}, 1, LinearEpilogue::HyperLow},
                                   {.tile = LinearTile::GgufColumn, .splits = splits}, FloatOutput::BFloat16);
    const auto out = run(backend, linear, plan, down, nullptr, input, {}, kPoisonNaN, N, label);
    if (out.pipelines != std::vector<std::string>{"gguf_column_l"}) fail(label);
  };
  fallback(wide, 2304, 1, "uneven groups used the ordered grid");
  fallback(wide, K, 2, "split projection used the ordered grid");
  fallback(apple9, K, 1, "Apple9 used the ordered grid");
  section("ordered columns: " + std::to_string(cases) + " BF16 output buffers match the original bitwise");
}

// Gate/up of 33 to 64 rows on the tile the policy picks (Linear::plan) for a short prefill chunk (a decode step's of
// 33 to 56 rows: decodePasses): on Apple7/8 the 64-row MMA prefill tile, whose up pass reads the gate its own pass writes
// first, not a stale gate scratch (here NaN).
void policyGateUp(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t K = 1024, N = 256;
  const uint32_t columns = N + kPadding;
  const Tensor g = tensor(backend, Q4K, N, K), u = tensor(backend, Q5K, N, K);
  const Projection gate = projection({&g}, columns), up = projection({&u}, columns);
  for (const uint32_t rows : {33u, 48u, 52u, 61u, 64u}) {
    const LinearWorkload wl{{columns, K}, rows, LinearEpilogue::GateUp};
    const LinearPlan plan = linear.plan(wl, up, &gate);
    const std::vector<float> x = activations(Inputs::Dense, rows, K);
    const LinearTile tile = plan.configuration().tile;
    const std::string label = "policy gate/up " + std::to_string(rows) + " rows on the " +
                              (tile == LinearTile::GgufPrefill ? "prefill" : tileName(tile)) + " tile";
    const Outcome out = run(backend, linear, plan, up, &gate, storageRows(x, K, rows, plan.storageRows()), {},
                            kPoisonNaN, N, label);
    checkValues(out, within(products({&u}, columns, x, rows), true), within(products({&g}, columns, x, rows), true),
                {}, wl, rows, N, label);
  }
  section("gate/up of 33-64 rows on the policy's tile, within fp64");
}

// Plain fp32 destination (the logits head) of 33 to 64 rows on the tile the policy picks (Linear::plan) for a prefill
// chunk, as four lanes' 16-row decode steps run it (three lanes': decodePasses): on Apple7/8 the 64-row MMA prefill tile, both split (narrow grid) and
// unsplit (wide grid, as the 248320-column vocabulary head runs).
void policyFloatOutput(MetalBackend &backend, const Linear &linear) {
  const auto check = [&](Fmt f, uint32_t N, uint32_t K, std::span<const uint32_t> rowCounts, bool expectUnsplit) {
    const uint32_t columns = N + kPadding;
    const Tensor w = tensor(backend, f, N, K);
    Projection p = projection({&w}, columns);
    p.destination = FloatOutput::Float32;
    for (const uint32_t rows : rowCounts) {
      const LinearPlan f32Plan = linear.plan(p, rows);
      if (expectUnsplit && f32Plan.configuration().splits != 1)
        fail("policy fp32 " + std::string(fmtName(f)) + " " + std::to_string(N) + "x" + std::to_string(K) +
             " unexpectedly split");
      const LinearPlan bf16Plan = Linear::plan(f32Plan.workload(), f32Plan.configuration(), FloatOutput::BFloat16);
      const std::vector<float> x = activations(Inputs::Dense, rows, K);
      const std::vector<uint16_t> stored = storageRows(x, K, rows, bf16Plan.storageRows());
      const std::string label = "policy fp32 " + std::string(fmtName(f)) + " " + std::to_string(N) + "x" +
                                std::to_string(K) + " " + std::to_string(rows) + " rows S=" +
                                std::to_string(f32Plan.configuration().splits);
      const Outcome bf16 = run(backend, linear, bf16Plan, p, nullptr, stored, {}, kPoisonNaN, N, label + " bf16");
      floatOutput(backend, linear, f32Plan, p, stored, bf16, within(products({&w}, columns, x, rows), true), N, label);
    }
  };
  constexpr uint32_t rows[] = {33u, 48u, 64u};
  // Narrow grid (splits > 1 on Apple7/8) in both head formats (27B Q6_K, Flash-Next Q5_K).
  check(Q6K, 256, 1024, rows, false);
  check(Q5K, 256, 1024, rows, false);
  // Wide grid (splits == 1 on Apple7/8, as the vocabulary head runs).
  check(Q6K, 20480, 256, rows, true);
  check(Q5K, 20480, 256, rows, true);
  section("fp32 destination of 33-64 rows on the policy's tile (split and unsplit), within fp64");
}

// Apple7/8's decode steps of 33 to 56 rows run two plans where decodePassRows takes the unit (LinearPlan::passes):
// the register tile's of 32 rows, then the plan of the rest's rows, the column tile at one or two (8-row register tile
// for a two-format gate/up pair). Checks residual, one- and two-format gate/up (including 40-row storage at 33/34),
// fp32 head across 33-56 and 64-row chunked 97-120 rows, mixed quantized + F32 plain projection (27B GDN input shape)
// at 33/34/40 rows, sideBySide at 40 rows, and refused cases (same- and mixed-format segmented BF16 residual, and a
// float-only projection) staying on one plan and matching fp64.
void decodePasses(MetalBackend &backend, const Linear &steps) {
  constexpr uint32_t K = 1024, N = 256;
  const uint32_t columns = N + kPadding;
  const Tensor q4 = tensor(backend, Q4K, N, K), q4Gate = tensor(backend, Q4K, N, K), q5 = tensor(backend, Q5K, N, K),
               q6 = tensor(backend, Q6K, N, K);
  const Projection down = projection({&q4}, columns), gate = projection({&q4Gate}, columns),
                   up = projection({&q5}, columns), head = projection({&q6}, columns);
  Projection logits = head;
  logits.destination = FloatOutput::Float32;
  // Rows [first, first + count) of `values` of `width` columns.
  const auto part = [](const std::vector<float> &values, uint32_t width, uint32_t first, uint32_t count) {
    return std::vector<float>(values.begin() + uint64_t{first} * width,
                              values.begin() + uint64_t{first + count} * width);
  };
  for (const uint32_t rows : {33u, 34u, 40u, 41u, 48u, 49u, 56u}) {
    const std::vector<float> x = activations(Inputs::Dense, rows, K), residual = residuals(rows, columns);
    const auto check = [&](const Projection &p, LinearEpilogue epilogue, const Projection *pair,
                           const std::vector<const Tensor *> &weights, const Tensor *gateWeights,
                           const std::string &what) {
      const LinearWorkload wl{{columns, K}, rows, epilogue};
      const LinearPlan plan = steps.plan(wl, p, pair);
      const std::span<const LinearPlan> passes = plan.passes();
      const std::string label = "decode passes " + what + " " + std::to_string(rows) + " rows";
      const uint32_t rest = rows - kMaximumRegisterRows;
      const bool expectColumn = rest <= GGUF_COLUMN_ROWS && (epilogue != LinearEpilogue::GateUp || &p == &down);
      if (passes.size() != 2 || passes[0].configuration().tile != LinearTile::GgufRegister ||
          passes[0].workload().rows != kMaximumRegisterRows || passes[1].workload().rows != rest ||
          expectColumn != (passes[1].configuration().tile == LinearTile::GgufColumn) ||
          plan.storageRows() > steps.storageRows(rows, p.shape()) ||
          (&p == &up && epilogue == LinearEpilogue::GateUp && rows <= 40 && plan.storageRows() != 40)) {
        fail(label + ": not the register tile's 32-row plan and the rest's");
        return Outcome{};
      }
      const std::vector<uint16_t> aux = storageRows(residual, columns, rows, plan.storageRows());
      const Outcome out =
          run(backend, steps, plan, p, pair, storageRows(x, K, rows, plan.storageRows()), aux, kPoisonNaN, N, label);
      // A one-pass pair writes no gate rows to check its outputs against: its passes alone are checked by their own
      // sections (registerOneGateUpPass, columnTile), and bitwise below.
      if (epilogue != LinearEpilogue::GateUp || !out.gate.empty())
        checkValues(out, within(products(weights, columns, x, rows), false),
                    gateWeights ? within(products({gateWeights}, columns, x, rows), false) : Want{}, aux, wl, rows, N,
                    label);
      uint32_t first = 0;
      for (const LinearPlan &pass : passes) {
        const uint32_t count = pass.workload().rows;
        const Outcome alone =
            run(backend, steps, pass, p, pair, storageRows(part(x, K, first, count), K, count, pass.storageRows()),
                storageRows(part(residual, columns, first, count), columns, count, pass.storageRows()), kPoisonNaN, N,
                label + " pass of " + std::to_string(count) + " rows alone");
        if (!sameRows(out.output, first, alone.output, 0, count, columns) ||
            (!alone.gate.empty() && !sameRows(out.gate, first, alone.gate, 0, count, columns)))
          fail(label + ": the rows from " + std::to_string(first) + " differ from their pass alone");
        first += count;
      }
      return out;
    };
    check(down, LinearEpilogue::Residual, nullptr, {&q4}, nullptr, "Q4_K residual");
    check(down, LinearEpilogue::GateUp, &gate, {&q4}, &q4Gate, "Q4_K gate/up");
    check(up, LinearEpilogue::GateUp, &gate, {&q5}, &q4Gate, "Q4_K gate Q5_K up");
    const Outcome bf16 = check(head, LinearEpilogue::None, nullptr, {&q6}, nullptr, "Q6_K head");
    const LinearPlan f32 = steps.plan(logits, rows);
    if (!bf16.output.empty())
      floatOutput(backend, steps, f32, logits, storageRows(x, K, rows, f32.storageRows()), bf16,
                  within(products({&q6}, columns, x, rows), false), N,
                  "decode passes Q6_K fp32 head " + std::to_string(rows) + " rows");
  }
  // Segmented BF16 residual (same-format Q4_K+Q4_K and mixed-format Q4_K+Q5_K) at 40 rows stays on one MMA prefill
  // plan, applies the residual, and matches fp64.
  {
    constexpr uint32_t kRows = 40;
    const uint32_t segCols = 2 * N + kPadding;
    const std::vector<float> x = activations(Inputs::Dense, kRows, K), residual = residuals(kRows, segCols);
    for (const auto &[parts, what] : {std::pair{std::vector<const Tensor *>{&q4, &q4Gate}, "Q4_K+Q4_K residual"},
                                      std::pair{std::vector<const Tensor *>{&q4, &q5}, "Q4_K+Q5_K residual"}}) {
      const Projection p = projection(parts, segCols);
      const LinearWorkload wl{{segCols, K}, kRows, LinearEpilogue::Residual};
      const LinearPlan plan = steps.plan(wl, p);
      const std::string label = std::string("decode passes refused ") + what + " 40 rows";
      if (!plan.passes().empty() || plan.configuration().tile != LinearTile::GgufPrefill ||
          !plan.configuration().mmaPrefill) {
        fail(label + ": segmented residual did not stay on the MMA prefill tile");
        continue;
      }
      const std::vector<uint16_t> aux = storageRows(residual, segCols, kRows, plan.storageRows());
      const Outcome out =
          run(backend, steps, plan, p, nullptr, storageRows(x, K, kRows, plan.storageRows()), aux, kPoisonNaN, 2 * N,
              label);
      checkValues(out, within(products(parts, segCols, x, kRows), true), {}, aux, wl, kRows, 2 * N, label);
    }
  }
  // Float-only projection at 40 rows stays on one plan and matches fp64; plain mixed quantized + F32 projection (27B
  // GDN input: Q4_K + Q4_K + F32) at 33, 34 and 40 rows splits (column tile + F32 on the 33-34 tail), within fp64 and
  // bitwise each pass alone.
  {
    constexpr uint32_t kFloatCols = 64;
    const std::vector<float> fw = activations(Inputs::Dense, kFloatCols, K);
    std::vector<uint8_t> fbytes(fw.size() * sizeof(float));
    std::memcpy(fbytes.data(), fw.data(), fbytes.size());
    const MetalBuffer fbuf = upload(backend, fbytes);
    const auto floatDots = [&](const std::vector<float> &x, uint32_t rows, uint32_t stride, uint32_t offset,
                               std::vector<Dot> &dots) {
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < kFloatCols; ++c)
          dots[uint64_t{r} * stride + offset + c] = dot(x.data() + uint64_t{r} * K, fw.data() + uint64_t{c} * K, K);
    };
    {
      constexpr uint32_t kRows = 40;
      const Projection floatOnly(kFloatCols, K, BlockWeights{{QuantizedSegment::floats(kFloatCols, K, fbuf)}});
      const LinearWorkload wl{{kFloatCols, K}, kRows, LinearEpilogue::None};
      const LinearPlan plan = steps.plan(wl, floatOnly);
      if (!plan.passes().empty()) fail("decode passes float-only 40 rows: split into passes");
      const std::vector<float> x = activations(Inputs::Dense, kRows, K);
      const Outcome out = run(backend, steps, plan, floatOnly, nullptr, storageRows(x, K, kRows, plan.storageRows()),
                              {}, kPoisonNaN, kFloatCols, "decode passes float-only 40 rows");
      std::vector<Dot> dots(uint64_t{kRows} * kFloatCols);
      floatDots(x, kRows, kFloatCols, 0, dots);
      checkValues(out, within(dots, false), {}, {}, wl, kRows, kFloatCols, "decode passes float-only 40 rows");
    }
    {
      // Two quantized + two F32 segments (four segments total, two quantized): addGguf dispatches the float segments
      // before entering the column/register tile, so all 33/34/40 rows split and match fp64 and each pass alone.
      const uint32_t gdnCols = 2 * N + 2 * kFloatCols + kPadding;
      BlockWeights weights;
      QuantizedSegment s0 = q4.segment, s1 = q4Gate.segment, s2 = QuantizedSegment::floats(kFloatCols, K, fbuf),
                       s3 = QuantizedSegment::floats(kFloatCols, K, fbuf);
      s0.columnOffset = 0;
      s1.columnOffset = N;
      s2.columnOffset = 2 * N;
      s3.columnOffset = 2 * N + kFloatCols;
      weights.segments = {s0, s1, s2, s3};
      const Projection gdn(gdnCols, K, std::move(weights));
      for (const uint32_t rows : {33u, 34u, 40u}) {
        const LinearWorkload wl{{gdnCols, K}, rows, LinearEpilogue::None};
        const LinearPlan plan = steps.plan(wl, gdn);
        const std::span<const LinearPlan> passes = plan.passes();
        const std::string label = "decode passes q4k+q4k+f32+f32 " + std::to_string(rows) + " rows";
        const uint32_t rest = rows - kMaximumRegisterRows;
        if (passes.size() != 2 || (rest <= GGUF_COLUMN_ROWS) != (passes[1].configuration().tile == LinearTile::GgufColumn)) {
          fail(label + ": unexpected passes");
          continue;
        }
        const std::vector<float> x = activations(Inputs::Dense, rows, K);
        const Outcome out = run(backend, steps, plan, gdn, nullptr, storageRows(x, K, rows, plan.storageRows()), {},
                                kPoisonNaN, 2 * N + 2 * kFloatCols, label);
        std::vector<Dot> dots = products({&q4, &q4Gate}, gdnCols, x, rows);
        floatDots(x, rows, gdnCols, 2 * N, dots);
        floatDots(x, rows, gdnCols, 2 * N + kFloatCols, dots);
        checkValues(out, within(dots, false), {}, {}, wl, rows, 2 * N + 2 * kFloatCols, label);
        uint32_t first = 0;
        for (const LinearPlan &pass : passes) {
          const uint32_t count = pass.workload().rows;
          const Outcome alone =
              run(backend, steps, pass, gdn, nullptr, storageRows(part(x, K, first, count), K, count, pass.storageRows()),
                  {}, kPoisonNaN, 2 * N + 2 * kFloatCols, label + " pass of " + std::to_string(count) + " rows alone");
          if (!sameRows(out.output, first, alone.output, 0, count, gdnCols))
            fail(label + ": the rows from " + std::to_string(first) + " differ from their pass alone");
          first += count;
        }
      }
    }
  }
  // Side-by-side projection (two same-format tensors, planOutputs = N) at 40 rows: two passes, each tensor's columns
  // bitwise equal to its own 40-row plan.
  {
    constexpr uint32_t kRows = 40;
    const Projection a = projection({&q4}, N), b = projection({&q4Gate}, N);
    const std::array<const Projection *, 2> parts{&a, &b};
    const std::optional<Projection> both = Projection::sideBySide(parts);
    if (!both) {
      fail("decode passes sideBySide: Projection::sideBySide returned nullopt");
    } else {
      const LinearPlan plan = steps.plan(*both, kRows);
      if (plan.passes().size() != 2) fail("decode passes sideBySide 40 rows: did not split into 2 passes");
      const std::vector<float> x = activations(Inputs::Dense, kRows, K);
      const std::vector<uint16_t> input = storageRows(x, K, kRows, plan.storageRows());
      const Outcome out = run(backend, steps, plan, *both, nullptr, input, {}, kPoisonNaN, 2 * N,
                              "decode passes sideBySide 40 rows");
      uint32_t offset = 0;
      for (const Projection *p : parts) {
        const LinearPlan own = steps.plan(*p, kRows);
        const Outcome alone = run(backend, steps, own, *p, nullptr, input, {}, kPoisonNaN, N,
                                  "decode passes sideBySide 40 rows alone");
        for (uint32_t r = 0; r < kRows; ++r)
          if (!std::equal(alone.output.begin() + uint64_t{r} * N, alone.output.begin() + uint64_t{r + 1} * N,
                          out.output.begin() + uint64_t{r} * 2 * N + offset)) {
            fail("decode passes sideBySide 40 rows: a tensor's columns differ from its own plan");
            break;
          }
        offset += N;
      }
    }
  }
  // Head 64-row chunking at 97-120 rows: chunk 0 (64 rows) stays on MMA prefill; chunk 1 (33-56 rows) splits into two
  // passes, within fp64 and bitwise each pass alone.
  for (const uint32_t total : {97u, 98u, 104u, 112u, 120u}) {
    const uint32_t tailRows = total - kMaximumDecodeTileRows;
    const LinearPlan firstChunk = steps.plan(logits, kMaximumDecodeTileRows);
    const LinearPlan tailF32 = steps.plan(logits, tailRows), tailBf16 = steps.plan(head, tailRows);
    const std::string label = "decode passes head " + std::to_string(total) + " rows (tail " +
                              std::to_string(tailRows) + ")";
    if (!firstChunk.passes().empty() || tailF32.passes().size() != 2 || tailBf16.passes().size() != 2) {
      fail(label + ": unexpected chunk passes");
      continue;
    }
    const std::vector<float> x = activations(Inputs::Dense, tailRows, K);
    const std::vector<uint16_t> stored = storageRows(x, K, tailRows, tailBf16.storageRows());
    const Outcome bf16 = run(backend, steps, tailBf16, head, nullptr, stored, {}, kPoisonNaN, N, label + " bf16");
    floatOutput(backend, steps, tailF32, logits, stored, bf16, within(products({&q6}, columns, x, tailRows), false), N,
                label);
  }
  section("decode passes (Apple7/8): steps of 33-56 rows, residual, one- and two-format gate/up (40-row storage at "
          "33/34), fp32 head (33-56 and 97-120 chunked), q4k+q4k+f32 plain (33/34/40), sideBySide (40), and refused "
          "segmented residual / float-only (40), within fp64 and bitwise each pass alone");
}

// Gate/up in one pass on Apple7/8's register tile (LinearConfig::oneGateUpPass with fp32Table): every format it takes
// at [768, 2048], 1-4 lanes, and Q4_K and MLX 4-bit at the 27B's [17408, 5120], 1 and 4 lanes, at every K split the
// tile takes, bitwise the gate and up passes, whatever the partials held before. `linear` is Apple7/8's.
void registerOneGateUpPass(MetalBackend &backend, const Linear &linear) {
  uint32_t mostSplits = 1;
  const auto pairs = [&](Fmt f, uint32_t N, uint32_t K, uint32_t columns, std::span<const uint32_t> lanes) {
    const Tensor g = tensor(backend, f, N, K), u = tensor(backend, f, N, K);
    const Projection gate = projection({&g}, columns), up = projection({&u}, columns);
    const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, K);
    for (const uint32_t splits : kSplits) {
      if (K / 256 < splits) continue;
      mostSplits = std::max(mostSplits, splits);
      for (const uint32_t l : lanes) {
        const LinearWorkload wl = decode({columns, K}, l, LinearEpilogue::GateUp);
        LinearConfig c = own({.tile = LinearTile::GgufRegister, .splits = splits});
        const LinearPlan twoPasses = Linear::plan(wl, c, FloatOutput::BFloat16);
        c.oneGateUpPass = true;
        const LinearPlan onePass = Linear::plan(wl, c, FloatOutput::BFloat16);
        const std::string label = std::string(fmtName(f)) + " " + std::to_string(N) + "x" + std::to_string(K) +
                                  " S=" + std::to_string(splits) + " L=" + std::to_string(l);
        const std::vector<uint16_t> rows = storageRows(x, K, wl.rows, onePass.storageRows());
        const Outcome two = run(backend, linear, twoPasses, up, &gate, rows, {}, kPoisonNaN, N, label + " two passes");
        const Outcome one = run(backend, linear, onePass, up, &gate, rows, {}, kPoisonFinite, N, label);
        if (!sameRows(one.output, 0, two.output, 0, wl.rows, columns)) fail(label + ": differs from the two passes");
      }
    }
  };
  constexpr uint32_t kAllLanes[] = {1, 2, 3, 4}, kEndLanes[] = {1, kMaximumLanes};
  const std::vector<Fmt> formats = tileFormats(LinearTile::GgufRegister);
  for (const Fmt f : formats) pairs(f, 768, kDecodeInputs, 768 + kPadding, kAllLanes);
  for (const Fmt f : {Q4K, Fmt(GGUF_FMT_AF4G64)}) pairs(f, 17408, 5120, 17408, kEndLanes);
  section("register one-pass gate/up (Apple7/8): " + std::to_string(formats.size()) + " formats at 768x" +
          std::to_string(kDecodeInputs) + ", 1-4 lanes, and Q4_K and MLX 4-bit at 17408x5120, 1 and 4 lanes, S 1-" +
          std::to_string(mostSplits) + ", bitwise the two passes");
}

// Apple7/8's Q4_K kernels of at most eight rows (LinearConfig::eightRowQ4k), at 3 to 8 rows and every K split: one
// tensor into bf16 and fp32 rows, a fused projection and a one-pass gate/up. They give the register tile's bits.
void eightRowQ4K(MetalBackend &backend, const Linear &linear) {
  uint32_t runs = 0;
  const auto check = [&](const Projection &p, const std::vector<const Tensor *> &parts, const Projection *gate,
                         uint32_t K, const std::string &what) {
    const uint32_t columns = p.outputSize, covered = segmentColumns(parts);
    const std::vector<float> x = activations(Inputs::Dense, GGUF_TABLE16_ROWS, K);
    const std::vector<Dot> dots = products(parts, columns, x, GGUF_TABLE16_ROWS);
    const Want want = within(dots, false);
    for (const uint32_t splits : kSplits)
      for (uint32_t rows = 3; rows <= 8; ++rows) {
        if (K / 256 < splits) continue;
        const LinearWorkload w{{columns, K}, rows, gate ? LinearEpilogue::GateUp : LinearEpilogue::None};
        LinearConfig c = own({.tile = LinearTile::GgufRegister, .splits = splits});
        c.oneGateUpPass = gate;
        const LinearPlan tile = Linear::plan(w, c, FloatOutput::BFloat16);
        c.eightRowQ4k = true;
        const LinearPlan eight = Linear::plan(w, c, FloatOutput::BFloat16);
        const std::string label =
            what + " K=" + std::to_string(K) + " S=" + std::to_string(splits) + " rows " + std::to_string(rows);
        const std::vector<uint16_t> input = storageRows(x, K, rows, eight.storageRows());
        const Outcome a = run(backend, linear, tile, p, gate, input, {}, kPoisonNaN, covered, label + " tile"),
                      b = run(backend, linear, eight, p, gate, input, {}, kPoisonFinite, covered, label);
        const auto ran = [](const Outcome &o, const char *name) {
          return std::ranges::any_of(o.pipelines, [&](const std::string &q) { return q.starts_with(name); });
        };
        if (!ran(b, "gguf_decode_sgf_q4k_r8_")) fail(label + ": other kernels ran");
        if (!sameRows(a.output, 0, b.output, 0, rows, columns)) fail(label + ": differs from the register tile");
        if (!gate)
          floatOutput(backend, linear, Linear::plan(w, c, FloatOutput::Float32), p, input, b, want, covered, label);
        ++runs;
      }
  };
  for (const uint32_t K : {2048u, 6656u}) {
    const Tensor a = tensor(backend, Q4K, 512, K), b = tensor(backend, Q4K, 256, K), c = tensor(backend, Q4K, 256, K);
    check(projection({&a}, 512 + kPadding), {&a}, nullptr, K, "one");
    check(projection({&a, &b, &c}, 1024 + kPadding), {&a, &b, &c}, nullptr, K, "fused");
    const Tensor g = tensor(backend, Q4K, 512, K);
    const Projection gate = projection({&g}, 512 + kPadding);
    check(projection({&a}, 512 + kPadding), {&a}, &gate, K, "gate/up");
  }
  section("eight-row Q4_K (Apple7/8): " + std::to_string(runs) +
          " plans, bitwise the register tile");
}

// Apple7/8 split-K 64-row prefill tiles (gguf_prefill_mma_split_*): Flash-Next's Q8_0 320x10240 shape and
// 1024x1024 across Q8_0, Q4_K, AF4G64 and all three epilogues at S in {2, 4, 8, 16}, partial 64-row tail tiles
// (136 and 168 rows), 3-segment multi-format None chunks, bit-exact lastRows (1 and 4), finite and NaN partial
// poisoning, unwritten rows beyond the active simdgroups, and zeroed counters.
void prefillSplit(MetalBackend &backend, const Linear &linear) {
  const auto checkShape = [&](const Projection &p, const std::vector<const Tensor *> &parts, uint32_t K,
                              LinearEpilogue epilogue, std::span<const uint32_t> chunkRows,
                              std::span<const uint32_t> splitsList, uint32_t poison, bool checkFused) {
    const uint32_t covered = segmentColumns(parts), columns = p.outputSize;
    const auto workload = [&](uint32_t rows) {
      return LinearWorkload{{columns, K}, rows, epilogue};
    };
    const uint32_t maxRows = *std::max_element(chunkRows.begin(), chunkRows.end());
    const uint32_t maxStorage =
        Linear::plan(workload(maxRows), own({.tile = LinearTile::GgufPrefill, .splits = 2}), FloatOutput::BFloat16)
            .storageRows();
    const std::vector<float> x = activations(Inputs::Dense, maxStorage, K);
    const std::vector<float> auxiliary = epilogue == LinearEpilogue::Residual
        ? residuals(maxStorage, columns) : activations(Inputs::Dense, maxStorage, columns);
    const std::vector<uint16_t> aux = storageRows(auxiliary, columns, maxStorage, maxStorage);
    const std::vector<Dot> dots = products(parts, columns, x, maxRows);
    const std::string baseLabel = std::to_string(columns) + "x" + std::to_string(K) + " " + epilogueName(epilogue);
    for (const uint32_t chunk : chunkRows) {
      for (const uint32_t splits : splitsList) {
        const LinearConfig cfg = own({.tile = LinearTile::GgufPrefill, .splits = splits});
        const LinearWorkload w = workload(chunk);
        const LinearPlan plan = Linear::plan(w, cfg, FloatOutput::BFloat16);
        const uint32_t storage = plan.storageRows();
        const std::string name = baseLabel + " R=" + std::to_string(chunk) + " S=" + std::to_string(splits);
        const std::vector<uint16_t> chunkAux(aux.begin(), aux.begin() + uint64_t{storage} * columns);
        const Outcome out =
            run(backend, linear, plan, p, nullptr, storageRows(x, K, chunk, storage), chunkAux, poison, covered, name);
        checkValues(out, within(dots, true), {}, chunkAux, w, chunk, covered, name);
        const uint32_t written = (chunk + 31) / 32 * 32;
        if (!std::all_of(out.output.begin() + uint64_t{written} * columns, out.output.end(),
                         [](uint16_t v) { return v == kUnwritten; }))
          fail(name + ": simdgroups past the chunk wrote trailing rows");
        for (const uint32_t lastN : {1U, 4U}) {
          const LinearPlan part = Linear::plan(workload(lastN), cfg, FloatOutput::BFloat16);
          const auto last = [&](const std::vector<float> &values, uint32_t width) {
            const auto end = values.begin() + uint64_t{chunk} * width;
            return storageRows(std::vector<float>(end - uint64_t{lastN} * width, end), width, lastN,
                               part.storageRows());
          };
          const std::string own = name + ", its last " + std::to_string(lastN);
          const Outcome alone =
              run(backend, linear, part, p, nullptr, last(x, K), last(auxiliary, columns), kPoisonFinite, covered, own);
          if (!sameRows(alone.output, 0, out.output, chunk - lastN, lastN, columns))
            fail(own + ": differs from the chunk's");
        }
        if (checkFused) {
          if (out.pipelines.size() != parts.size())
            fail(name + ": expected " + std::to_string(parts.size()) + " segment dispatches, got " +
                 std::to_string(out.pipelines.size()));
          uint32_t offset = 0;
          for (const Tensor *t : parts) {
            const LinearPlan ownPlan =
                Linear::plan({{t->N, K}, chunk, epilogue}, cfg, FloatOutput::BFloat16);
            const Outcome segOut = run(backend, linear, ownPlan, projection({t}, t->N), nullptr,
                                       storageRows(x, K, chunk, ownPlan.storageRows()), chunkAux, poison, t->N,
                                       name + " seg");
            for (uint32_t r = 0; r < chunk; ++r)
              if (!std::equal(segOut.output.begin() + uint64_t{r} * t->N,
                              segOut.output.begin() + uint64_t{r + 1} * t->N,
                              out.output.begin() + uint64_t{r} * columns + offset))
                fail(name + ": segment columns differ from single-segment dispatch");
            offset += t->N;
          }
        }
      }
    }
  };
  constexpr uint32_t kAllSplits[] = {2, 4, 8, 16};
  constexpr uint32_t kHcRows[] = {128, 136, 168, 384};
  {
    const Tensor w = tensor(backend, Q80, 320, 10240);
    const Projection p = projection({&w}, w.N);
    checkShape(p, {&w}, 10240, LinearEpilogue::None, kHcRows, kAllSplits, kPoisonNaN, false);
    constexpr uint32_t kFiniteCheckRows[] = {136};
    constexpr uint32_t kFiniteCheckSplits[] = {4, 16};
    checkShape(p, {&w}, 10240, LinearEpilogue::None, kFiniteCheckRows, kFiniteCheckSplits, kPoisonFinite, false);
  }
  constexpr uint32_t kTileRows[] = {136, 168};
  for (const Fmt f : {Q80, Q4K, Fmt(GGUF_FMT_AF4G64)}) {
    const Tensor w = tensor(backend, f, 1024, 1024);
    const Projection p = projection({&w}, w.N);
    for (const LinearEpilogue e : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate})
      checkShape(p, {&w}, 1024, e, kTileRows, kAllSplits,
                 e == LinearEpilogue::UpWithGate ? kPoisonFinite : kPoisonNaN, false);
  }
  {
    const Tensor s0 = tensor(backend, Q80, 256, 1024), s1 = tensor(backend, Q4K, 256, 1024),
                 s2 = tensor(backend, Fmt(GGUF_FMT_AF4G64), 256, 1024);
    const std::vector<const Tensor *> parts{&s0, &s1, &s2};
    constexpr uint32_t kFusedRows[] = {136};
    constexpr uint32_t kFusedSplits[] = {4};
    checkShape(projection(parts, segmentColumns(parts) + kPadding), parts, 1024, LinearEpilogue::None, kFusedRows,
               kFusedSplits, kPoisonNaN, true);
  }
  section("prefill split-K (Apple7/8): Q8_0 320x10240 at 128/136/168/384 rows and Q8_0/Q4_K/AF4G64 1024x1024 at "
          "plain/residual/up-with-gate + 3-segment chunk, S 2-16, last 1/4 rows bitwise, NaN and finite poison, "
          "unwritten tail rows, counters reset to 0");
}

// The vocabulary head runs on the MMA prefill tiles past 56 rows of a decode
// step (decodePasses below them). Check both stores through the production
// planner with a segmented projection.
void mmaFloatOutput(MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::Off, StepKind::Decode);
  constexpr uint32_t kInputs = 4096, kRows = 60;
  const Tensor a = tensor(backend, Q4K, 256, kInputs), b = tensor(backend, Fmt(GGUF_FMT_AF4G64), 256, kInputs);
  const std::vector<const Tensor *> parts{&a, &b};
  const uint32_t covered = segmentColumns(parts);
  Projection p = projection(parts, covered + kPadding);
  const auto x = activations(Inputs::Dense, kRows, kInputs);
  const auto inputs = storageRows(x, kInputs, kRows, kRows);
  const auto dots = products(parts, p.outputSize, x, kRows);
  p.destination = FloatOutput::Float32;
  const LinearPlan policy = linear.plan(p, kRows);
  for (const uint32_t splits : {1U, 4U}) {
    LinearConfig config = policy.configuration();
    config.splits = splits;
    const LinearPlan bf16 = Linear::plan(policy.workload(), config, FloatOutput::BFloat16);
    const LinearPlan fp32 = Linear::plan(policy.workload(), config, p.destination);
    const std::string label = "MMA vocabulary head, S " + std::to_string(splits);
    const Outcome out = run(backend, linear, bf16, p, nullptr, inputs, {}, kPoisonNaN, covered, label);
    floatOutput(backend, linear, fp32, p, inputs, out, within(dots, true), covered, label);
  }
}
