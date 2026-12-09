#include "model/SafetensorsTarget.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <pthread/qos.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unordered_map>
#include <vector>

#include <unistd.h>

namespace splash::model {
namespace {

struct MappedFile final {
  const uint8_t *data = nullptr;
  uint64_t size = 0;
};

struct AffineShard final {
  uint64_t firstRow = 0;
  uint64_t rows = 0;
  const uint8_t *codes = nullptr;
  const uint8_t *scales = nullptr;
  const uint8_t *biases = nullptr;
};

struct WarmSpan final {
  const uint8_t *data = nullptr;
  uint64_t bytes = 0;
};

// The native rows of a table that streams from a checkpoint, its shards'
// rows in order (the copies of its image), as one file of rows back to back
// that SparseRowStore reads: each read builds whole rows (readRepackRows, or
// a zero-allocation cached mmap fast-path for MLX affine shards) from their
// codes, scales and biases, or from E4M3 values and the table's scale.
class TableReader final : public RowReader {
public:
  TableReader(gguf::Repack table, std::shared_ptr<const void> planned, const SafetensorsCheckpoint &checkpoint)
      : table_(std::move(table)), planned_(std::move(planned)), checkpoint_(checkpoint),
        format_(kQuantFormats[table_.format]), rowBytes_(ggufRowBytes(format_, table_.columns)) {
    buildFastAffine();
  }
  ~TableReader() override {
    stop_.store(true, std::memory_order_relaxed);
    if (warmer_.joinable()) warmer_.join();
    for (const auto &[source, mapped] : mappedFiles_) {
      (void)source;
      if (mapped.data != nullptr) ::munmap(const_cast<uint8_t *>(mapped.data), size_t(mapped.size));
    }
  }
  void read(uint64_t offset, std::span<uint8_t> bytes) override {
    if (offset % rowBytes_ || bytes.size() % rowBytes_)
      throw SparseRowError("a streamed table is read by whole rows");
    const uint64_t first = offset / rowBytes_, count = bytes.size() / rowBytes_;
    if (fastAffine_ && first <= totalRows_ && count <= totalRows_ - first) {
      readFastAffine(first, count, bytes.data());
      return;
    }
    readRepackRows(table_, first, count, bytes.data());
  }
  void checkUnchanged() override { checkpoint_.checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return table_.rows * rowBytes_; }

private:
  const MappedFile *mapSource(const WeightSource *source) {
    if (source == nullptr) return nullptr;
    if (const auto it = mappedFiles_.find(source); it != mappedFiles_.end())
      return it->second.data != nullptr ? &it->second : nullptr;
    MappedFile mapped{};
    const int fd = ::open(source->path().c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
      struct stat st{};
      if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        const std::array<int64_t, 5> current{int64_t(st.st_dev), int64_t(st.st_ino), int64_t(st.st_size),
                                             st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec};
        if (current == source->identity()) {
          void *ptr = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
          if (ptr != MAP_FAILED) {
            mapped = {static_cast<const uint8_t *>(ptr), uint64_t(st.st_size)};
            (void)::posix_madvise(const_cast<uint8_t *>(mapped.data), size_t(mapped.size), POSIX_MADV_RANDOM);
          }
        }
      }
      ::close(fd);
    }
    auto [inserted, ok] = mappedFiles_.emplace(source, mapped);
    (void)ok;
    return inserted->second.data != nullptr ? &inserted->second : nullptr;
  }

  void buildFastAffine() {
    if (table_.format >= GGUF_FMT_COUNT || !quant_affine_format(table_.format) || table_.sources.empty() ||
        format_.block_bytes <= 4 || rowBytes_ % format_.block_bytes != 0)
      return;
    codeBytes_ = format_.block_bytes - 4;
    groups_ = rowBytes_ / format_.block_bytes;
    std::vector<AffineShard> built;
    std::vector<WarmSpan> warmSpans;
    uint64_t rowCursor = 0;
    for (const gguf::TensorRows &src : table_.sources) {
      if (gguf_format_of(src.type) != table_.format || !src.safetensors.codes || !src.safetensors.scales ||
          !src.safetensors.biases || src.safetensors.bfloat16 || src.ggufNvfp4RowBytes || src.float16RowBytes ||
          src.float8RowBytes || src.scale.rowsPerValue || src.order.from != UINT64_MAX || src.order.reversed ||
          src.windows != 1 || src.window != 0 || src.rowBytes != rowBytes_)
        return;
      const auto pointerFor = [&](const SourceTensor *t, uint64_t elemBytes) -> const uint8_t * {
        if (!t || !t->file) return nullptr;
        const MappedFile *mapped = mapSource(t->file);
        if (!mapped) return nullptr;
        const uint64_t baseOffset = t->file->dataOffset() + t->offset;
        if (baseOffset > mapped->size || t->bytes > mapped->size - baseOffset) return nullptr;
        if (src.first > src.first + src.rows) return nullptr;
        const uint64_t needEnd = (src.first + src.rows) * groups_;
        if (needEnd > std::numeric_limits<uint64_t>::max() / elemBytes || needEnd * elemBytes > t->bytes)
          return nullptr;
        return mapped->data + baseOffset + src.first * groups_ * elemBytes;
      };
      const uint8_t *codes = pointerFor(src.safetensors.codes, codeBytes_);
      const uint8_t *scales = pointerFor(src.safetensors.scales, 2);
      const uint8_t *biases = pointerFor(src.safetensors.biases, 2);
      if (!codes || !scales || !biases) return;
      built.push_back({rowCursor, src.rows, codes, scales, biases});
      warmSpans.push_back({codes, src.rows * groups_ * codeBytes_});
      warmSpans.push_back({scales, src.rows * groups_ * 2});
      warmSpans.push_back({biases, src.rows * groups_ * 2});
      rowCursor += src.rows;
    }
    if (rowCursor != table_.rows) return;
    shards_ = std::move(built);
    totalRows_ = rowCursor;
    fastAffine_ = true;

    const uint64_t totalPleBytes = totalRows_ * rowBytes_;
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (totalPleBytes >= (256ULL << 20) &&
        ::sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 &&
        memsize >= (48ULL << 30) && totalPleBytes <= memsize / 3 &&
        std::getenv("SPLASH_NO_PLE_WARM") == nullptr) {
      warmer_ = std::thread([spans = std::move(warmSpans), this] {
        (void)::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        constexpr uint64_t kChunk = 32ULL << 20;
        const size_t page = static_cast<size_t>(std::max<long>(4096, ::sysconf(_SC_PAGESIZE)));
        for (const WarmSpan &span : spans) {
          for (uint64_t pos = 0; pos < span.bytes && !stop_.load(std::memory_order_relaxed); pos += kChunk) {
            const size_t n = size_t(std::min<uint64_t>(kChunk, span.bytes - pos));
            const uintptr_t raw = reinterpret_cast<uintptr_t>(span.data + pos);
            const uintptr_t aligned = raw & ~(uintptr_t(page) - 1);
            const size_t alignedLen = size_t(raw - aligned) + n;
            (void)::posix_madvise(reinterpret_cast<void *>(aligned), alignedLen, POSIX_MADV_WILLNEED);
            uint64_t sum = 0;
            for (size_t p = 0; p < n && !stop_.load(std::memory_order_relaxed); p += page)
              sum += span.data[pos + p];
            warmSink_.fetch_add(sum, std::memory_order_relaxed);
          }
        }
      });
    }
  }

  void readFastAffine(uint64_t first, uint64_t count, uint8_t *to) const {
    const uint64_t blockBytes = format_.block_bytes;
    uint64_t rowOffset = 0;
    for (const AffineShard &shard : shards_) {
      if (first >= shard.firstRow + shard.rows) continue;
      if (first + count <= shard.firstRow) break;
      const uint64_t begin = std::max(first, shard.firstRow), end = std::min(first + count, shard.firstRow + shard.rows);
      for (uint64_t globalRow = begin; globalRow < end; ++globalRow, ++rowOffset) {
        const uint64_t r = globalRow - shard.firstRow;
        const uint64_t groupBase = r * groups_;
        const uint8_t *scales = shard.scales + groupBase * 2;
        const uint8_t *biases = shard.biases + groupBase * 2;
        const uint8_t *codes = shard.codes + groupBase * codeBytes_;
        uint8_t *out = to + rowOffset * rowBytes_;
        for (uint64_t b = 0; b < groups_; ++b, out += blockBytes) {
          std::memcpy(out, scales + 2 * b, 2);
          std::memcpy(out + 2, biases + 2 * b, 2);
          std::memcpy(out + 4, codes + b * codeBytes_, codeBytes_);
        }
      }
    }
  }

  gguf::Repack table_;
  std::shared_ptr<const void> planned_; // holds the checkpoint
  const SafetensorsCheckpoint &checkpoint_;
  const QuantFormat &format_;
  uint64_t rowBytes_;
  uint64_t codeBytes_ = 0;
  uint64_t groups_ = 0;
  uint64_t totalRows_ = 0;
  bool fastAffine_ = false;
  std::unordered_map<const WeightSource *, MappedFile> mappedFiles_;
  std::vector<AffineShard> shards_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> warmSink_{0};
  std::thread warmer_;
};

} // namespace

SafetensorsTargetLoader::SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                                 const std::filesystem::path &directory,
                                                 const SafetensorsTargetPlan &plan, SparseRowStoreOptions table,
                                                 ExpertStoreOptions experts, gguf::Float16Weights weights)
    : SafetensorsTargetLoader(backend, images, std::make_shared<Planned>(directory), plan, std::move(table),
                              experts, weights) {}

SafetensorsTargetLoader::SafetensorsTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                                 std::shared_ptr<Planned> planned, const SafetensorsTargetPlan &plan,
                                                 SparseRowStoreOptions table, ExpertStoreOptions experts,
                                                 gguf::Float16Weights weights)
    : TargetImages(backend, images, std::shared_ptr<std::vector<gguf::Image>>(planned, &planned->images),
                   [planned] { planned->checkpoint.checkUnchanged(); }, plan.layerImages, plan.firstMoeLayer,
                   std::move(table), experts, weights),
      planned_(std::move(planned)) {
  gguf::PlanOptions options = readingValues(planOptions());
  options.requantizeAf8ToAf4 = true;
  SafetensorsTargetPlan::Images plannedImages = plan.images(planned_->checkpoint, options);
  planned_->images = std::move(plannedImages.images);
  float32Norms_ = plannedImages.float32Norms;
}

std::optional<TargetImages::StreamedTable> SafetensorsTargetLoader::streamTable() const {
  const gguf::Image *plan = tablePlan();
  if (!plan || !plan->streamedRows) return std::nullopt;
  const gguf::StreamedRows &rows = *plan->streamedRows;
  const QuantFormat &format = kQuantFormats[rows.format];
  gguf::Repack table;
  table.format = rows.format;
  table.rows = rows.rows;
  table.columns = rows.rowBytes / format.block_bytes * format.block_elements;
  for (const gguf::Copy &copy : plan->copies) table.sources.push_back(copy.source);
  planned_->checkpoint.checkUnchanged();
  return StreamedTable{
      std::make_shared<SparseRowStore>(SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, 0},
                                       std::make_unique<TableReader>(std::move(table), planned_, planned_->checkpoint),
                                       tableOptions()),
      rows.format, tableRecord(*plan)};
}

} // namespace splash::model
