#pragma once

// Linked only into the instrumented native trace executable.
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model::pleCapture {
struct State {
  std::mutex mutex;
  uint64_t position = 0, tableOffset = 0, fileOffset = 0;
  std::string version;
  uint32_t token = 0, head = 0, row = 0, rowBytes = 0, width = 0;
  uint32_t ngram = 0, headsPerNgram = 0, eos = 0;
  std::vector<uint32_t> history, vocabularies, offsets;
  std::vector<uint64_t> multipliers;
  std::vector<uint8_t> rowData;
  bool prepared = false, selected = false, done = false;
};
inline State state;
inline std::filesystem::path directory() {
  const char *path = std::getenv("SPLASH_TEST_PLE_CAPTURE_DIR");
  if (!path || !*path) return {};
  std::filesystem::path dir(path);
  if (!dir.is_absolute() || !std::filesystem::is_directory(dir))
    throw std::runtime_error("SPLASH_TEST_PLE_CAPTURE_DIR must be an existing absolute directory");
  return dir;
}
inline bool armed(const std::filesystem::path &dir) {
  return !dir.empty() && std::filesystem::exists(dir / "armed") && !std::filesystem::exists(dir / "ple.json");
}
inline void prepare(uint64_t position, std::span<const uint32_t> history, std::string_view version) {
  const auto dir = directory();
  if (!armed(dir)) return;
  std::lock_guard lock(state.mutex);
  if (state.done) return;
  state.position = position;
  state.version = version;
  state.history.assign(history.begin(), history.begin() + position);
  state.prepared = true;
}
inline void begin(uint32_t token, uint32_t ngram, uint32_t headsPerNgram, uint32_t eos,
                  std::span<const uint64_t> multipliers, std::span<const uint32_t> vocabularies,
                  std::span<const uint32_t> offsets, uint32_t width, bool singleLane) {
  std::lock_guard lock(state.mutex);
  state.selected = false;
  if (!singleLane || !state.prepared || state.done || !armed(directory())) { state.prepared = false; return; }
  state.token = token; state.ngram = ngram; state.headsPerNgram = headsPerNgram; state.eos = eos;
  state.width = width;
  state.multipliers.assign(multipliers.begin(), multipliers.end());
  state.vocabularies.assign(vocabularies.begin(), vocabularies.end());
  state.offsets.assign(offsets.begin(), offsets.end());
}
inline void missing(std::span<const uint32_t> ids, std::span<const uint32_t> slots,
                    std::span<const uint32_t> unique, std::span<const uint32_t> missing,
                    std::span<const uint8_t> rows, uint32_t rowBytes, uint64_t tableOffset) {
  std::lock_guard lock(state.mutex);
  if (!state.prepared || state.done || missing.empty()) return;
  const uint32_t slot = missing.front();
  size_t head = 0;
  while (head < slots.size() && slots[head] != slot) ++head;
  if (head >= ids.size() || head >= state.vocabularies.size()) return;
  state.head = static_cast<uint32_t>(head); state.row = unique[slot]; state.rowBytes = rowBytes;
  state.tableOffset = tableOffset; state.fileOffset = tableOffset + uint64_t{state.row} * rowBytes;
  state.rowData.assign(rows.begin() + uint64_t{slot} * rowBytes, rows.begin() + uint64_t{slot + 1} * rowBytes);
  state.selected = true;
}
inline void finish(const void *data, size_t bytes) {
  std::lock_guard lock(state.mutex);
  if (!state.selected || state.done) return;
  const auto dir = directory();
  const size_t offset = uint64_t{state.head} * state.width * sizeof(uint16_t);
  if (!data || offset + uint64_t{state.width} * 2 > bytes) throw std::runtime_error("PLE capture gather buffer too small");
  const auto binary = [&](const char *name, const void *p, size_t n) {
    std::ofstream out(dir / name, std::ios::binary | std::ios::trunc);
    out.write(static_cast<const char *>(p), static_cast<std::streamsize>(n));
    out.close();
    if (!out) throw std::runtime_error("cannot write PLE capture");
  };
  binary("ple.row", state.rowData.data(), state.rowData.size());
  binary("ple.head.bf16", static_cast<const uint8_t *>(data) + offset, state.width * 2);
  std::ofstream out(dir / "ple.json", std::ios::trunc);
  const auto array = [&](const auto &values) { out << '['; bool comma = false; for (auto v : values) { if (comma) out << ','; out << v; comma = true; } out << ']'; };
  out << "{\"stage\":\"decode\",\"position\":" << state.position << ",\"token\":" << state.token << ",\"history\":"; array(state.history);
  out << ",\"head\":" << state.head << ",\"row\":" << state.row << ",\"row_bytes\":" << state.rowBytes
      << ",\"table_offset\":" << state.tableOffset << ",\"file_offset\":" << state.fileOffset
      << ",\"width\":" << state.width << ",\"ngram\":" << state.ngram << ",\"heads_per_ngram\":" << state.headsPerNgram
      << ",\"eos\":" << state.eos << ",\"adapter_version\":\"" << state.version << "\",\"multipliers\":";
  array(state.multipliers); out << ",\"vocabularies\":"; array(state.vocabularies); out << ",\"offsets\":"; array(state.offsets); out << "}\n";
  out.close(); if (!out) throw std::runtime_error("cannot write PLE capture manifest");
  state.done = true; state.prepared = false;
}
}
