// How a size of an expert store lays its slots out in chunks (model/ExpertChunkLayout.hpp).
#include "TestChecks.hpp"
#include "TestRegistry.hpp"
#include "model/ExpertChunkLayout.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

using splash::model::alignWeightOffset;
using splash::model::ExpertChunkLayout;
using splash::model::ExpertSlotPlanes;
using splash::model::kExpertElasticChunkBytes;
using splash::model::kWeightFileAlignment;
using splash::model::streamedExpertChunkLayout;
using splash::model::wholeExpertChunkLayout;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr std::string_view testArea = "expert-chunk-layout";

// The 35B's Q4_K experts, 512 x 2048 gate and up and 2048 x 512 down: every
// plane fills whole regions.
constexpr ExpertSlotPlanes kWhole{{{524288, 0, 65536}, {524288, 0, 65536}, {524288, 0, 65536}}};
// Q5_K gate and up of 640 x 256 and a Q8_0 down of 256 x 640: plane1 fills
// whole regions four slots at a time and meta eight at a time.
constexpr ExpertSlotPlanes kEighths{{{81920, 20480, 10240}, {81920, 20480, 10240}, {163840, 0, 10240}}};
constexpr std::pair<ExpertSlotPlanes, const char *> kLayouts[] = {{kWhole, "whole"}, {kEighths, "eighths"}};

// The fewest slots whose every plane fills whole regions.
uint64_t alignedSlotsOf(const ExpertSlotPlanes &planes) {
  for (uint64_t slots = 1;; ++slots) {
    bool whole = true;
    for (const auto &projection : planes)
      for (const uint64_t plane : projection) whole = whole && slots * plane % kWeightFileAlignment == 0;
    if (whole) return slots;
  }
}

uint64_t alignDown(uint64_t value, uint64_t alignment) { return value / alignment * alignment; }
uint64_t alignUp(uint64_t value, uint64_t alignment) { return alignDown(value + alignment - 1, alignment); }

// The bytes of a chunk of `slots` slots: each plane in a region of its own.
uint64_t chunkBytes(const ExpertSlotPlanes &planes, uint64_t slots) {
  uint64_t bytes = 0;
  for (const auto &projection : planes)
    for (const uint64_t plane : projection) bytes += alignWeightOffset(slots * plane);
  return bytes;
}

// The rules of every layout: 1 to MOE_EXPERT_MAX_CHUNKS chunks of at most `largest` bytes, whole regions in all but the
// last, together the bytes of one chunk of all the slots.
ExpertChunkLayout checked(const ExpertChunkLayout &layout, const ExpertSlotPlanes &planes, uint32_t slots,
                          uint64_t largest, const std::string &what) {
  require(layout.slots == slots && layout.floorSlots > 0 && layout.chunkSlots > 0 && layout.chunks >= 1 &&
              layout.chunks <= MOE_EXPERT_MAX_CHUNKS && layout.floorChunks >= 1 &&
              layout.floorChunks <= layout.chunks,
          what + ": " + std::to_string(layout.chunks) + " chunks, " + std::to_string(layout.floorChunks) +
              " of the floor, or a floor or elastic chunks of no slots");
  require(layout.chunks > 1 || (layout.floorSlots == slots && layout.chunkSlots == slots),
          what + ": a size of one chunk has other floor or chunk slots than its own");
  const uint64_t group = alignedSlotsOf(planes);
  uint64_t held = 0, bytes = 0;
  for (uint32_t chunk = 0; chunk < layout.chunks; ++chunk) {
    const uint64_t slotsOfChunk = layout.held(chunk);
    require(slotsOfChunk > 0 && slotsOfChunk <= (chunk ? layout.chunkSlots : layout.floorSlots),
            what + ": chunk " + std::to_string(chunk) + " holds no slots or more than its share");
    require(chunk + 1 == layout.chunks || slotsOfChunk % group == 0,
            what + ": chunk " + std::to_string(chunk) + " of " + std::to_string(slotsOfChunk) +
                " slots does not fill whole regions");
    require(chunkBytes(planes, slotsOfChunk) <= largest,
            what + ": chunk " + std::to_string(chunk) + " takes more than the largest buffer");
    require(layout.first(chunk) == held, what + ": chunk " + std::to_string(chunk) + " starts elsewhere");
    held += slotsOfChunk;
    bytes += chunkBytes(planes, slotsOfChunk);
  }
  require(layout.first(layout.chunks) == slots, what + ": the chunks end elsewhere than at the slots");
  require(held == slots, what + ": the chunks hold " + std::to_string(held) + " slots");
  require(bytes == chunkBytes(planes, slots), what + ": the chunks take other bytes than one chunk of their slots");
  return layout;
}

// The floor of an automatic store.
uint32_t floorOf(uint32_t slots) { return static_cast<uint32_t>(0.85 * slots); }

ExpertChunkLayout streamed(const ExpertSlotPlanes &planes, uint32_t slots, uint32_t minimum, uint64_t largest,
                           const std::string &what, uint64_t elasticBytes = kExpertElasticChunkBytes) {
  return checked(streamedExpertChunkLayout(planes, slots, floorOf(slots), minimum, largest, elasticBytes), planes,
                 slots, largest, what);
}

TEST(FloorShareAndElasticChunks) {
  for (const auto &[planes, name] : kLayouts) {
    const uint32_t slots = planes == kWhole ? 8193 : 32771;
    const uint64_t group = alignedSlotsOf(planes);
    const ExpertChunkLayout layout = streamed(planes, slots, 512, UINT64_MAX, name);
    require(layout.floorSlots == alignDown(floorOf(slots), group) && layout.floorChunks == 1,
            std::string(name) + ": the floor is not the floor share rounded down to whole regions in one chunk");
    require(chunkBytes(planes, layout.chunkSlots) <= kExpertElasticChunkBytes &&
                chunkBytes(planes, layout.chunkSlots + group) > kExpertElasticChunkBytes && layout.chunks >= 3 &&
                (slots - layout.floorSlots) % layout.chunkSlots,
            std::string(name) + ": the elastic chunks take other bytes than about the target, or the last is whole");
  }
}

TEST(ElasticChunkBytes) {
  for (const auto &[planes, name] : kLayouts) {
    const uint32_t slots = 4099;
    const uint64_t group = alignedSlotsOf(planes);
    const ExpertChunkLayout layout =
        streamed(planes, slots, 512, UINT64_MAX, name, chunkBytes(planes, alignUp(slots / 16, group)));
    require(layout.floorSlots == alignDown(floorOf(slots), group) &&
                layout.chunkSlots == alignUp(slots / 16, group) && layout.chunks == 4 &&
                (slots - layout.floorSlots) % layout.chunkSlots,
            std::string(name) + ": elastic chunks of a sixteenth of the slots are not what they hold, or the last "
                                "is whole");
  }
}

// At least the minimum in whole regions, at most the slots.
TEST(FloorMinimum) {
  for (const auto &[planes, name] : kLayouts) {
    const uint64_t group = alignedSlotsOf(planes);
    const ExpertChunkLayout raised = streamed(planes, 4096, 3999, UINT64_MAX, name);
    require(raised.floorSlots == alignUp(3999, group) && raised.chunks == 2 &&
                raised.chunkSlots == 4096 - raised.floorSlots,
            std::string(name) + ": a floor below the minimum, or the rest not in one elastic chunk");
    const ExpertChunkLayout all = streamed(planes, 515, 515, UINT64_MAX, name);
    require(all.chunks == 1, std::string(name) + ": a size of its minimum's slots takes elastic chunks");
  }
  require(streamed(kEighths, 3, 1, UINT64_MAX, "3 slots").chunks == 1 &&
              streamed(kWhole, 16, 16, UINT64_MAX, "16 slots").chunks == 1,
          "a size of fewer slots than a floor's group or minimum takes more than one chunk");
}

// A largest buffer below the floor: further floor chunks hold the rest of it.
TEST(FloorCap) {
  for (const auto &[planes, name] : kLayouts) {
    const uint32_t slots = 4096;
    const uint64_t group = alignedSlotsOf(planes);
    const uint64_t largest = chunkBytes(planes, 300) + 1;
    const ExpertChunkLayout capped = streamed(planes, slots, 2048, largest, name);
    const uint64_t floor = alignDown(floorOf(slots), group);
    require(capped.floorSlots == alignDown(300, group) && capped.chunkSlots == capped.floorSlots,
            std::string(name) + ": a floor or elastic chunk under a largest buffer takes less than it holds");
    require(capped.first(capped.floorChunks) >= floor && capped.first(capped.floorChunks - 1) < floor,
            std::string(name) + ": " + std::to_string(capped.floorChunks) +
                " chunks are not the fewest that hold the floor");
  }
}

TEST(FloorsAskedFor) {
  for (const auto &[planes, name] : kLayouts) {
    const uint32_t slots = 4099;
    const uint64_t group = alignedSlotsOf(planes);
    const std::string what = std::string(name) + ", a floor of half the slots";
    const ExpertChunkLayout half = checked(
        streamedExpertChunkLayout(planes, slots, slots / 2, 512, UINT64_MAX, chunkBytes(planes, alignUp(256, group))),
        planes, slots, UINT64_MAX, what);
    require(half.floorSlots == alignDown(slots / 2, group) && half.floorChunks == 1 &&
                half.chunkSlots == alignUp(256, group) &&
                half.chunks == 1 + (slots - half.floorSlots + half.chunkSlots - 1) / half.chunkSlots,
            what + ": the floor or the elastic chunks above it are not what was asked for");
    const ExpertChunkLayout all = checked(
        streamedExpertChunkLayout(planes, slots, slots, 512, UINT64_MAX, kExpertElasticChunkBytes),
        planes,
        slots, UINT64_MAX, std::string(name) + ", a floor of every slot");
    require(all.chunks == 1 && all.floorChunks == 1,
            std::string(name) + ": a floor of every slot takes elastic chunks");
    const ExpertChunkLayout raised = checked(
        streamedExpertChunkLayout(planes, slots, 100, 512, UINT64_MAX, kExpertElasticChunkBytes),
        planes,
        slots, UINT64_MAX, std::string(name) + ", a floor below a block's experts");
    require(raised.floorSlots == alignUp(512, group) && raised.floorChunks == 1,
            std::string(name) + ": a floor below a block's experts is not raised to them");
  }
}

// A loan adds whole chunks to the floor, nearly all it may take, beside a floor of half the slots or of all; without it
// the size keeps its own floor and, but for the odd slots of its last chunk, its own slots.
TEST(Loans) {
  for (const auto &[planes, name] : kLayouts)
    for (const uint32_t floor : {2048u, 4096u}) {
      const uint64_t group = alignedSlotsOf(planes), loan = 1400;
      const ExpertChunkLayout layout = streamedExpertChunkLayout(planes, 4096, floor, 512, UINT64_MAX,
                                                                 chunkBytes(planes, 512), loan);
      const uint64_t lent = uint64_t{layout.loanChunks} * layout.chunkSlots;
      const std::string what = std::string(name) + ", a loan beside a floor of " + std::to_string(floor);
      checked(layout, planes, static_cast<uint32_t>(4096 + lent), UINT64_MAX, what);
      const ExpertChunkLayout own = layout.withoutLoan();
      require(lent <= loan && lent > loan * 9 / 10 && layout.first(layout.floorChunks) == floor + lent &&
                  own.first(own.floorChunks) == floor && own.first(own.chunks) <= 4096 &&
                  own.first(own.chunks) + own.chunks * group > 4096,
              what + ": lends " + std::to_string(lent) + " slots, and " + std::to_string(own.first(own.chunks)) +
                  " stay without it");
      const ExpertChunkLayout more = checked(layout.withLoanChunk(), planes, layout.slots + layout.chunkSlots,
                                             UINT64_MAX, what + " and a chunk more");
      require(more.withoutLoan().chunks == own.chunks && more.withoutLoan().floorChunks == own.floorChunks,
              what + ": a chunk more changes what stays without it");
    }
  // Whole regions of eight slots would leave four of the twelve above the floor behind.
  require(!streamedExpertChunkLayout(kEighths, 524, 512, 512, UINT64_MAX, UINT64_MAX / 2, 16).loanChunks,
          "eighths: a loan cut the slots above the floor short");
  // Chunks of 248 slots, cut from 255 for whole regions, hold the 10,239 above the floor in 42, not 40.
  const ExpertChunkLayout full = streamedExpertChunkLayout(kEighths, 11263, 1024, 512, UINT64_MAX,
                                                           chunkBytes(kEighths, 256), 1500);
  checked(full, kEighths, 11263 + full.loanSlots(), UINT64_MAX, "eighths, a loan beside 42 chunks");
  require(full.chunkSlots == 248 && full.loanChunks == 5 && full.chunks == MOE_EXPERT_MAX_CHUNKS,
          "eighths: a loan did not take the chunks that 42 and the floor's leave");
  // Beside a cap of every expert a loan raises the floor alone.
  const ExpertChunkLayout every = streamedExpertChunkLayout(kEighths, 4096, 2048, 512, UINT64_MAX,
                                                            chunkBytes(kEighths, 512), 1400, 4096);
  checked(every, kEighths, 4096, UINT64_MAX, "eighths, a loan beside a cap of every expert");
  require(every.loanChunks && every.first(every.floorChunks) == 2048 + every.loanSlots() &&
              every.withoutLoan().chunks == every.chunks,
          "eighths: a loan changed a cap of every expert");
  // 91 slots make two chunks of 45 and one of a single slot, which a loan of all of them takes too.
  const ExpertChunkLayout odd =
      streamedExpertChunkLayout(kWhole, 2048, 1957, 256, UINT64_MAX, chunkBytes(kWhole, 46), 91, 2048);
  checked(odd, kWhole, 2048, UINT64_MAX, "a loan of every slot above the floor");
  require(odd.floorChunks == odd.chunks && odd.loanSlots() == 91 && odd.withoutLoan().floorChunks == 1,
          "a loan of every slot above the floor leaves some of them outside it");
}

// Beside few slots above the floor or a small loan, chunks are still of the smallest size asked for.
TEST(SmallestChunks) {
  for (const auto &[planes, name] : kLayouts)
    for (const uint32_t above : {4u, 24u, 100u})
      for (const uint32_t loan : {0u, 8u, 60u}) {
        const uint32_t slots = 512 + above;
        const std::string what =
            std::string(name) + ", " + std::to_string(above) + " slots and a loan of " + std::to_string(loan);
        const ExpertChunkLayout layout = streamedExpertChunkLayout(planes, slots, 512, 512, UINT64_MAX,
                                                                   kExpertElasticChunkBytes, loan, 2048, 20);
        checked(layout, planes, slots + layout.loanSlots(), UINT64_MAX, what);
        require(layout.floorSlots == 512 && layout.chunkSlots >= 20 && layout.loanSlots() <= loan,
                what + ": a chunk of " + std::to_string(layout.chunkSlots) + " slots, or more lent than the loan");
      }
}

// Slots that would take more than 47 elastic chunks take 47 larger ones.
TEST(LargerElasticChunks) {
  const uint32_t slots = 200000;
  const ExpertChunkLayout layout = streamed(kWhole, slots, 512, UINT64_MAX, "330 GiB");
  const uint64_t rest = slots - layout.floorSlots;
  require(chunkBytes(kWhole, layout.chunkSlots) > kExpertElasticChunkBytes &&
              layout.chunkSlots == (rest + MOE_EXPERT_MAX_CHUNKS - 2) / (MOE_EXPERT_MAX_CHUNKS - 1) &&
              layout.chunks == MOE_EXPERT_MAX_CHUNKS,
          "330 GiB: the elastic chunks are not the fewest slots that take 47 chunks");
}

// The smallest buffer that holds the size in 48 chunks is taken, a byte less refused.
TEST(TooManyChunks) {
  for (const auto &[planes, name] : kLayouts)
    for (const uint32_t slots : {515u, 20000u}) {
      const std::string what = std::string(name) + ", " + std::to_string(slots) + " slots";
      const uint64_t fewest = alignUp((slots + MOE_EXPERT_MAX_CHUNKS - 1) / MOE_EXPERT_MAX_CHUNKS,
                                      alignedSlotsOf(planes));
      const uint64_t largest = chunkBytes(planes, fewest);
      const ExpertChunkLayout layout = streamed(planes, slots, 1, largest, what);
      require(layout.floorSlots == fewest && layout.chunkSlots == fewest &&
                  layout.chunks == (slots + fewest - 1) / fewest &&
                  (slots != 20000 || layout.chunks == MOE_EXPERT_MAX_CHUNKS),
              what + ": the floor and elastic chunks under the smallest largest buffer of at most 48 chunks are "
                     "not what it holds");
      const std::string expected = "takes more than " + std::to_string(MOE_EXPERT_MAX_CHUNKS) +
                                   " of the device's largest buffers";
      const auto under = [&](uint64_t buffer) {
        static_cast<void>(
            streamedExpertChunkLayout(planes, slots, floorOf(slots), 1, buffer, kExpertElasticChunkBytes));
      };
      rejects([&] { under(largest - 1); }, expected,
              what + ": a largest buffer a byte short of the smallest of at most 48 chunks was taken");
      rejects([&] { under(chunkBytes(planes, slots) / 60); }, expected,
              what + ": a largest buffer of a sixtieth of the size was taken");
    }
}

// A size of one block keeps every expert in its floor chunk alone, taken
// under a largest buffer of its bytes exactly and refused a byte less.
// A capped layout (floorChunkBytes, as Apple7/8 cap the floor chunk): checked
// as every layout is, its floor ending exactly where floor chunk
// `floorChunks` ends, so the slots above a floor below the slots stay
// elastic, unless it is the uncapped layout, which a size takes where capped
// chunks would not fit.
ExpertChunkLayout cappedLayout(const ExpertSlotPlanes &planes, uint32_t slots, uint32_t floor, uint64_t largest,
                               uint64_t cap, const std::string &what) {
  const ExpertChunkLayout layout = checked(
      streamedExpertChunkLayout(planes, slots, floor, 512, largest, kExpertElasticChunkBytes, 0, UINT64_MAX, 1, cap),
      planes, slots, largest, what);
  const ExpertChunkLayout uncapped =
      streamedExpertChunkLayout(planes, slots, floor, 512, largest, kExpertElasticChunkBytes);
  const bool asUncapped = layout.floorSlots == uncapped.floorSlots && layout.chunkSlots == uncapped.chunkSlots &&
                          layout.chunks == uncapped.chunks && layout.floorChunks == uncapped.floorChunks;
  const uint64_t kept = floor >= slots ? slots : alignDown(floor, alignedSlotsOf(planes));
  require(asUncapped || layout.first(layout.floorChunks) == std::max<uint64_t>(kept, std::min<uint64_t>(512, slots)),
          what + ": the floor's " + std::to_string(layout.floorChunks) + " chunks end at slot " +
              std::to_string(layout.first(layout.floorChunks)) + ", not at the floor of " + std::to_string(kept));
  return layout;
}

// A floor chunk capped at about kExpertElasticChunkBytes, as Apple7/8 cap
// it: a floor above the cap lies in a floor chunk of at most the cap and
// whole elastic chunks after it, ending where one of them ends, so the
// slots above it stay elastic (1,024 slots of the 35B's experts with an 85%
// floor keep 154 slots to give back); a floor of every slot is floor chunks
// alone, the first of the cap (UD-IQ4_XS on a 32 GB M1 Max made one floor
// chunk of 15 GiB, fork issue #128). A cap below one group of slots still
// holds one, a cap of zero or above the floor is the uncapped layout, and a
// cap never refuses a size the uncapped layout takes: where its chunks would
// not fit, the size takes the uncapped layout.
TEST(FloorChunkCap) {
  for (const auto &[planes, name] : kLayouts) {
    const uint64_t group = alignedSlotsOf(planes);
    const uint64_t capSlots = kExpertElasticChunkBytes / chunkBytes(planes, group) * group;
    for (const uint32_t slots : {1024u, 8193u, 32771u, static_cast<uint32_t>(3 * capSlots + 7)}) {
      const std::string what = std::string(name) + ", " + std::to_string(slots) + " slots, floor chunk capped";
      const ExpertChunkLayout uncapped = streamed(planes, slots, 512, UINT64_MAX, what);
      const ExpertChunkLayout capped =
          cappedLayout(planes, slots, floorOf(slots), UINT64_MAX, kExpertElasticChunkBytes, what);
      const uint64_t floor = alignDown(floorOf(slots), group);
      if (floor <= capSlots) {
        require(capped.floorSlots == uncapped.floorSlots && capped.chunks == uncapped.chunks,
                what + ": a floor within the cap is not the uncapped layout");
        continue;
      }
      require(capped.first(capped.floorChunks) == floor && capped.chunks > capped.floorChunks,
              what + ": the floor does not end where a chunk ends, or no elastic chunk is left");
      require(capped.floorSlots <= std::max<uint64_t>(capSlots, capped.chunkSlots) &&
                  (capped.floorSlots <= capSlots || capped.floorChunks == 1),
              what + ": the floor chunk holds " + std::to_string(capped.floorSlots) + " slots, above the cap");
      const ExpertChunkLayout everySlot =
          cappedLayout(planes, slots, slots, UINT64_MAX, kExpertElasticChunkBytes, what + ", floor of every slot");
      require(everySlot.chunks > 1 && everySlot.floorChunks == everySlot.chunks &&
                  everySlot.floorSlots == std::min<uint64_t>(capSlots, slots),
              what + ": a floor of every slot is not floor chunks alone after a chunk of the cap");
    }
    const uint32_t slots = 8193;
    const std::string what = std::string(name) + ", floor chunk capped";
    const ExpertChunkLayout tiny = cappedLayout(planes, slots, slots, UINT64_MAX, 1, what + ", cap of one byte");
    require(tiny.floorSlots == alignUp(slots / 47, group) || tiny.floorSlots == group,
            what + ": a cap below one group does not hold one group: " + std::to_string(tiny.floorSlots));
    const ExpertChunkLayout guests = checked(
        streamedExpertChunkLayout(planes, slots, slots, 512, UINT64_MAX, 1, 0, UINT64_MAX, 1024, chunkBytes(planes, 512)),
        planes, slots, UINT64_MAX, what + ", chunks of 1024 slots or more");
    require(guests.floorSlots < slots && guests.chunkSlots >= 1024,
            what + ": a capped floor's chunks hold " + std::to_string(guests.chunkSlots) + " slots, fewer than asked");
    const ExpertChunkLayout uncapped = streamed(planes, slots, 512, UINT64_MAX, what);
    const ExpertChunkLayout none = checked(
        streamedExpertChunkLayout(planes, slots, floorOf(slots), 512, UINT64_MAX, kExpertElasticChunkBytes,
                                  0, UINT64_MAX, 1, 0),
        planes, slots, UINT64_MAX, what + ", cap of zero");
    require(none.floorSlots == uncapped.floorSlots && none.chunks == uncapped.chunks &&
                none.chunkSlots == uncapped.chunkSlots && none.floorChunks == uncapped.floorChunks,
            what + ": a cap of zero is not the uncapped layout");
    // Near MOE_EXPERT_MAX_CHUNKS buffers of a largest buffer of two caps: a
    // size the uncapped layout takes, the capped one takes too.
    const uint64_t largest = chunkBytes(planes, 2 * capSlots);
    const uint64_t largestSlots = largest / chunkBytes(planes, group) * group;
    for (uint64_t count = MOE_EXPERT_MAX_CHUNKS * largestSlots - 4 * group;
         count <= MOE_EXPERT_MAX_CHUNKS * largestSlots + group; count += group / 2 + 1)
      for (const bool every : {false, true}) {
        const uint32_t sized = static_cast<uint32_t>(count);
        const uint32_t floor = every ? sized : floorOf(sized);
        bool fits = true;
        try {
          static_cast<void>(streamedExpertChunkLayout(planes, sized, floor, 512, largest, kExpertElasticChunkBytes));
        } catch (const std::invalid_argument &) {
          fits = false;
        }
        if (!fits) continue;
        static_cast<void>(cappedLayout(planes, sized, floor, largest, kExpertElasticChunkBytes,
                                       what + ", " + std::to_string(sized) + " slots near the chunk limit"));
      }
  }
}

TEST(OneBlockSizes) {
  for (const auto &[planes, name] : kLayouts)
    for (const uint32_t slots : {3u, 259u, 512u}) {
      const std::string what = std::string(name) + ", one block of " + std::to_string(slots) + " slots";
      const uint64_t bytes = chunkBytes(planes, slots);
      const ExpertChunkLayout layout =
          checked(wholeExpertChunkLayout(planes, slots, bytes), planes, slots, bytes, what);
      require(layout.chunks == 1, what + ": takes more than its floor chunk");
      rejects([&] { static_cast<void>(wholeExpertChunkLayout(planes, slots, bytes - 1)); },
              "more than the device's largest buffer", what + ": taken under a largest buffer a byte short of it");
    }
}

} // namespace

int main(int argc, char **argv) { return splash::test::runTests("expert-chunk-layout", argc, argv); }
