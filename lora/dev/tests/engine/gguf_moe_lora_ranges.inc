// Exercise production resident/loaded dispatch with synthetic slot residency.
// All expert tensors are already resident in this fixture; the stream stub
// partitions routing and the loaded table points to those same real tensors.
int adaptedExpertRanges(MetalBackend &backend, Model &fixture, Buffers &b, const MoePlan &plan,
                        const splash::model::AdapterExecutionView *owner) {
  struct PartitionedStream final : splash::ops::MoeExpertStream {
    void addLoad(CommandGraph &, std::span<const splash::ops::MoeLoadPart>, uint32_t,
                 const std::function<void()> &) const override {}
  } stream;
  constexpr uint32_t rows = 8;
  std::array<uint32_t, kExperts> slots{};
  for (uint32_t e = 0; e < kExperts; ++e) slots[e] = e;
  auto loadedSlots = upload(backend, slots.data(), sizeof(slots), "lora-range-loaded-slots");
  b.moe.lanes = rows;
  b.moe.adapterOwners.fill(owner);
  CommandGraph initialRouting;
  MoE::addRouting(initialRouting, b.moe, fixture.weights, plan);
  static_cast<void>(backend.submitCommandAsync(initialRouting.dispatches()).wait());
  const auto *selected = static_cast<const uint32_t *>(b.moe.scratch.selectedExperts.contents());
  uint32_t otherExpert = kExperts;
  for (uint32_t row = 0; row < rows && otherExpert == kExperts; ++row)
    for (uint32_t route = 0; route < kTopK; ++route) {
      const uint32_t expert = selected[row * kRoutes + route];
      if (expert && expert < kExperts) { otherExpert = expert; break; }
    }
  require(otherExpert < kExperts, "adapted streamed fixture must select a second routed expert");
  for (uint32_t reverse = 0; reverse < 2; ++reverse) {
  for (uint32_t e = 0; e < kExperts; ++e) slots[e] = e;
  slots[reverse ? otherExpert : 0] = MOE_SLOT_ABSENT;
  BlockMoeWeights weights = fixture.weights;
  weights.slotTable = upload(backend, slots.data(), sizeof(slots), "lora-range-resident-slots");
  weights.loadSlotTable = loadedSlots;
  weights.stream = &stream;
  b.moe.lanes = rows;
  b.moe.adapterOwners.fill(owner);
  constexpr uint16_t guard = 0x7f7f;
  auto *intermediateBits = static_cast<uint16_t *>(b.moe.scratch.expertIntermediate.contents());
  auto *downBits = static_cast<uint16_t *>(b.moe.scratch.expertOutput.contents());
  const size_t intermediateCount = b.moe.scratch.expertIntermediate.sizeBytes() / sizeof(uint16_t);
  const size_t downCount = b.moe.scratch.expertOutput.sizeBytes() / sizeof(uint16_t);
  std::fill_n(intermediateBits, intermediateCount, guard);
  std::fill_n(downBits, downCount, guard);
  CommandGraph routing;
  MoE::addRouting(routing, b.moe, weights, plan, false, 0, {});
  static_cast<void>(backend.submitCommandAsync(routing.dispatches()).wait());
  const auto *count = static_cast<const MoeTileCount *>(b.moe.scratch.tileCount.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(b.moe.scratch.tileDescriptors.contents());
  require(count->resident > 0 && count->resident < count->tiles,
          "adapted streamed fixture must have resident and loaded tiles");
  const uint32_t residentCount = count->resident, allCount = count->tiles;
  std::vector<MoeTileDescriptor> descriptors(tiles, tiles + allCount);
  const auto expectedBegin = reverse ? descriptors.begin() : descriptors.begin() + residentCount;
  const auto expectedEnd = reverse ? descriptors.begin() + residentCount : descriptors.end();
  require(std::any_of(expectedBegin, expectedEnd, [](const auto &tile) { return tile.expert == 0; }),
          "adapted streamed fixture must put expert zero in the requested range");
  CommandGraph resident;
  MoE::addResident(resident, b.moe, weights, plan, 0, {});
  static_cast<void>(backend.submitCommandAsync(resident.dispatches()).wait());
  for (uint32_t t = 0; t < allCount; ++t) {
    const auto tile = descriptors[t];
    for (uint32_t r = 0; r < tile.rows; ++r) {
      const size_t row = tile.first_row + r;
      for (uint32_t c = 0; c < kIntermediate; ++c)
        require((intermediateBits[row * kIntermediate + c] == guard) == (t >= residentCount),
                "resident gate/up writes crossed the streamed tile range");
      for (uint32_t c = 0; c < kHidden; ++c)
        require((downBits[row * kHidden + c] == guard) == (t >= residentCount),
                "resident down writes crossed the streamed tile range");
    }
  }
  const std::vector<uint16_t> residentIntermediate(intermediateBits, intermediateBits + intermediateCount);
  const std::vector<uint16_t> residentDown(downBits, downBits + downCount);
  CommandGraph loaded;
  MoE::addRouted(loaded, b.moe, weights, plan, nullptr, 0, {});
  static_cast<void>(backend.submitCommandAsync(loaded.dispatches()).wait());
  const auto *hidden = reinterpret_cast<const __bf16 *>(intermediateBits);
  const auto *down = reinterpret_cast<const __bf16 *>(downBits);
  for (uint32_t t = 0; t < allCount; ++t) {
    const auto tile = descriptors[t];
    for (uint32_t r = 0; r < tile.rows; ++r) {
      const size_t row = tile.first_row + r;
      for (uint32_t c = 0; c < kIntermediate; ++c)
        require(t < residentCount ? intermediateBits[row * kIntermediate + c] == residentIntermediate[row * kIntermediate + c]
                                  : intermediateBits[row * kIntermediate + c] != guard,
                "loaded gate/up writes crossed the streamed tile range");
      for (uint32_t c = 0; c < kHidden; ++c)
        require(t < residentCount ? downBits[row * kHidden + c] == residentDown[row * kHidden + c]
                                  : downBits[row * kHidden + c] != guard,
                "loaded down writes crossed the streamed tile range");
      if (tile.expert == 0) {
        const float expected = bf16(upFactor(1.5f) * gateFactor(0.75f));
        for (uint32_t c = 0; c < kIntermediate; ++c)
          require(std::fabs(float(hidden[row * kIntermediate + c]) - expected) < 0.03f,
                  "loaded saved gate/up differs from reference");
        for (uint32_t c = 0; c < kHidden; ++c)
          require(float(down[row * kHidden + c]) == float(hidden[row * kIntermediate]),
                  "loaded saved down differs from reference");
      }
    }
  }
  }
  std::cout << "adapted MoE resident/loaded range dispatch: PASS\n";
  return 0;
}
