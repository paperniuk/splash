#include "ops/RowCopy.hpp"

#include "metal/abi/RowCopy.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;

// The bytes from a buffer's start to the end of `rows` rows of `width`
// values of `region`, which the copy reads or writes.
uint64_t regionBytes(RowRegion region, uint32_t rows, uint32_t width, uint32_t elementBytes) {
  return rowBytes(uint64_t{region.row} + rows, region.stride, uint64_t{region.column} + width,
                  elementBytes);
}

void addCopy(metal::CommandGraph &graph, metal::MetalBuffer source,
             RowRegion from, metal::MetalBuffer destination, RowRegion to,
             uint32_t rows, uint32_t width, uint32_t elementBytes, const char *kernel) {
  if (!rows || !width || from.column + uint64_t{width} > from.stride ||
      to.column + uint64_t{width} > to.stride)
    throw std::invalid_argument("invalid row copy");
  requireBytes(source, regionBytes(from, rows, width, elementBytes), "row copy source");
  requireBytes(destination, regionBytes(to, rows, width, elementBytes), "row copy destination");
  const RowCopyParams params{rows,        width,     from.row,
                             from.stride, from.column, to.row,
                             to.stride,   to.column};
  graph.add(kernel, {std::move(source), std::move(destination)},
            params, {(uint64_t{rows} * width + kThreads - 1) / kThreads, 1, 1},
            {kThreads, 1, 1});
}

} // namespace

void RowCopy::add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width) {
  addCopy(graph, std::move(source), from, std::move(destination), to,
          rows, width, 2, "copy_rows_bf16");
}

void RowCopy::lane(metal::CommandGraph &graph, metal::MetalBuffer packed, metal::MetalBuffer staged,
                   metal::MetalBuffer lanes, uint32_t rows, uint32_t lane, uint32_t laneCap,
                   uint32_t stride, uint32_t column, uint32_t width, bool gather) {
  if (!rows || !laneCap || !width || column + uint64_t{width} > stride)
    throw std::invalid_argument("invalid lane row copy");
  requireBytes(packed, uint64_t{rows} * stride * 2, "lane copy packed rows");
  requireBytes(staged, uint64_t{laneCap} * width * 2, "lane copy staged rows");
  requireBytes(lanes, uint64_t{lane + 1} * sizeof(SplashLaneRows), "lane copy layout");
  const LaneRowCopyParams params{rows, width, lane, laneCap, stride, column, uint32_t{gather}};
  graph.add("copy_lane_rows_bf16", {std::move(packed), std::move(staged), std::move(lanes)}, params,
            {(uint64_t{laneCap} * width + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void RowCopy::laneFloat(metal::CommandGraph &graph, metal::MetalBuffer packed, metal::MetalBuffer staged,
                        metal::MetalBuffer lanes, uint32_t rows, uint32_t lane, uint32_t laneCap,
                        uint32_t stride, uint32_t column, uint32_t width, bool gather) {
  if (!rows || !laneCap || !width || column + uint64_t{width} > stride)
    throw std::invalid_argument("invalid float lane row copy");
  requireBytes(packed, uint64_t{rows} * stride * sizeof(float), "float lane packed rows");
  requireBytes(staged, uint64_t{laneCap} * width * sizeof(float), "float lane staged rows");
  requireBytes(lanes, uint64_t{lane + 1} * sizeof(SplashLaneRows), "float lane layout");
  const LaneRowCopyParams params{rows, width, lane, laneCap, stride, column, uint32_t{gather}};
  graph.add("copy_lane_rows_f32", {std::move(packed), std::move(staged), std::move(lanes)}, params,
            {(uint64_t{laneCap} * width + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void RowCopy::laneTokens(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer staged,
                         metal::MetalBuffer lanes, uint32_t rows, uint32_t lane, uint32_t laneCap) {
  if (!rows || !laneCap) throw std::invalid_argument("invalid lane token copy");
  requireBytes(tokens, uint64_t{rows} * sizeof(uint32_t), "lane token input");
  requireBytes(staged, uint64_t{laneCap} * sizeof(uint32_t), "lane token staging");
  requireBytes(lanes, uint64_t{lane + 1} * sizeof(SplashLaneRows), "lane token layout");
  const LaneTokenCopyParams params{rows, lane, laneCap};
  graph.add("gather_lane_tokens", {std::move(tokens), std::move(staged), std::move(lanes)}, params,
            {(laneCap + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void RowCopy::addFloat(metal::CommandGraph &graph, metal::MetalBuffer source,
                       RowRegion from, metal::MetalBuffer destination, RowRegion to,
                       uint32_t rows, uint32_t width) {
  addCopy(graph, std::move(source), from, std::move(destination), to,
          rows, width, 4, "copy_rows_f32");
}

} // namespace splash::ops
